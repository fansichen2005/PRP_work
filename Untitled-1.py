import cv2
import numpy as np
import sys
import os
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt

# ========== 导入依赖 ==========
from paddleocr import PaddleOCR
from sklearn.linear_model import RANSACRegressor
from scipy import stats

# ========== 主程序 ==========
class TransparentContainerScaleDetector:
    def __init__(self, lang='en', use_gpu=False):
        """
        初始化透明容器刻度检测器
        
        Args:
            lang: 语言，'ch'为中文，'en'为英文
            use_gpu: 是否使用GPU加速
        """
        print("初始化PaddleOCR模型...")
        self.ocr = PaddleOCR(
            use_angle_cls=True,  # 启用方向分类
            lang=lang,           # 语言
            use_gpu=use_gpu,     # GPU加速
            show_log=False       # 关闭详细日志
        )
        print("PaddleOCR模型初始化完成")
        
    # ========== 1. 图像预处理 ==========
    def preprocess_image(self, image_path: str, 
                        enhance_contrast: bool = True,
                        reduce_glare: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        图像预处理：增强对比度，减少反光
        
        Args:
            image_path: 图像路径
            enhance_contrast: 是否增强对比度
            reduce_glare: 是否减少反光
        
        Returns:
            original_img: 原始图像
            processed_img: 处理后的图像
            enhanced_img: 增强后的图像
        """
        # 读取图像
        original_img = cv2.imread(image_path)
        if original_img is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        
        # 转换为灰度图
        gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        
        # 减少反光：使用背景估计和减法
        if reduce_glare:
            # 估计背景（使用大核模糊）
            background = cv2.medianBlur(gray, 51)
            # 减去背景，突出前景
            glare_reduced = cv2.subtract(gray, background)
            glare_reduced = cv2.normalize(glare_reduced, None, 0, 255, cv2.NORM_MINMAX)
        else:
            glare_reduced = gray.copy()
        
        # 增强对比度
        if enhance_contrast:
            # 使用CLAHE（对比度受限的自适应直方图均衡化）
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            contrast_enhanced = clahe.apply(glare_reduced)
            
            # 进一步锐化以增强边缘
            kernel = np.array([[-1, -1, -1],
                              [-1,  9, -1],
                              [-1, -1, -1]])
            sharpened = cv2.filter2D(contrast_enhanced, -1, kernel)
        else:
            sharpened = glare_reduced.copy()
        
        # 降噪
        denoised = cv2.bilateralFilter(sharpened, 9, 75, 75)
        
        # 二值化（自适应阈值）
        binary = cv2.adaptiveThreshold(denoised, 255, 
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 11, 2)
        
        return original_img, binary, contrast_enhanced if enhance_contrast else glare_reduced
    
    # ========== 2. 刻度线检测 ==========
    def detect_scale_lines(self, processed_img: np.ndarray, 
                          min_line_length: int = 30,
                          max_line_gap: int = 10) -> List[Dict]:
        """
        检测刻度线：使用边缘检测和霍夫变换
        
        Args:
            processed_img: 预处理后的图像
            min_line_length: 最小线段长度
            max_line_gap: 最大线段间隙
        
        Returns:
            刻度线列表，每个元素包含坐标和位置信息
        """
        # 边缘检测
        edges = cv2.Canny(processed_img, 50, 150, apertureSize=3)
        
        # 霍夫变换检测直线
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 
                               threshold=50,
                               minLineLength=min_line_length,
                               maxLineGap=max_line_gap)
        
        scale_lines = []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # 计算线段长度和角度
                length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                
                # 筛选刻度线：接近水平或垂直的线段
                # 水平刻度线：角度接近0°或180°
                # 垂直刻度线：角度接近90°或-90°
                if abs(angle) < 15 or abs(angle) > 165:  # 水平线
                    center_y = (y1 + y2) / 2
                    scale_lines.append({
                        'type': 'horizontal',
                        'coords': (x1, y1, x2, y2),
                        'center': (int((x1 + x2) / 2), int(center_y)),
                        'position': center_y,  # 用于排序和拟合
                        'length': length,
                        'angle': angle
                    })
                elif 75 < abs(angle) < 105:  # 垂直线
                    center_x = (x1 + x2) / 2
                    scale_lines.append({
                        'type': 'vertical',
                        'coords': (x1, y1, x2, y2),
                        'center': (int(center_x), int((y1 + y2) / 2)),
                        'position': center_x,  # 用于排序和拟合
                        'length': length,
                        'angle': angle
                    })
        
        # 按位置排序
        if scale_lines:
            if scale_lines[0]['type'] == 'horizontal':
                scale_lines.sort(key=lambda x: x['position'])
            else:
                scale_lines.sort(key=lambda x: x['position'])
        
        return scale_lines
    
    # ========== 3. 数字识别（OCR） ==========
    def extract_numbers_with_ocr(self, original_img: np.ndarray, 
                                scale_lines: List[Dict],
                                confidence_threshold: float = 0.7) -> List[Dict]:
        """
        使用PaddleOCR识别刻度数字
        
        Args:
            original_img: 原始图像
            scale_lines: 检测到的刻度线
            confidence_threshold: 置信度阈值
        
        Returns:
            识别的数字列表，包含文本、置信度、位置和边界框
        """
        # 使用OCR识别文本
        result = self.ocr.ocr(original_img, cls=True)
        
        numbers_data = []
        
        if result and result[0]:
            for line in result[0]:
                points, (text, confidence) = line
                
                # 只处理可能是数字的文本
                cleaned_text = text.strip().replace(',', '').replace('.', '')
                
                if cleaned_text.replace('-', '').isdigit() and confidence >= confidence_threshold:
                    try:
                        # 尝试转换为数字
                        value = float(text.replace(',', ''))
                        
                        # 计算边界框中心
                        x_coords = [p[0] for p in points]
                        y_coords = [p[1] for p in points]
                        center_x = sum(x_coords) / len(x_coords)
                        center_y = sum(y_coords) / len(y_coords)
                        
                        # 确定数字类型（基于附近刻度线的方向）
                        num_type = self._determine_number_type(center_x, center_y, scale_lines)
                        
                        numbers_data.append({
                            'text': text,
                            'value': value,
                            'confidence': confidence,
                            'center': (center_x, center_y),
                            'position': center_y if num_type == 'horizontal' else center_x,
                            'bbox': points,
                            'type': num_type
                        })
                    except ValueError:
                        continue
        
        print(f"OCR识别到 {len(numbers_data)} 个数字刻度")
        return numbers_data
    
    def _determine_number_type(self, center_x: float, center_y: float, 
                              scale_lines: List[Dict]) -> str:
        """根据位置确定数字类型（水平或垂直刻度）"""
        if not scale_lines:
            return 'horizontal'  # 默认
        
        # 检查最近的刻度线类型
        min_distance = float('inf')
        closest_type = 'horizontal'
        
        for line in scale_lines:
            line_center = line['center']
            distance = np.sqrt((center_x - line_center[0])**2 + 
                              (center_y - line_center[1])**2)
            
            if distance < min_distance:
                min_distance = distance
                closest_type = line['type']
        
        return closest_type
    
    # ========== 4. 关联数字与刻度线 ==========
    def associate_numbers_with_lines(self, numbers_data: List[Dict], 
                                    scale_lines: List[Dict],
                                    max_association_distance: float = 50.0) -> List[Dict]:
        """
        将识别到的数字与检测到的刻度线进行关联
        
        Args:
            numbers_data: OCR识别的数字
            scale_lines: 检测到的刻度线
            max_association_distance: 最大关联距离
        
        Returns:
            关联后的刻度线列表，包含数字信息
        """
        # 如果没有刻度线或数字，返回空列表
        if not scale_lines or not numbers_data:
            return []
        
        # 为每条刻度线初始化
        for line in scale_lines:
            line['associated_number'] = None
            line['number_confidence'] = 0.0
            line['distance_to_number'] = float('inf')
        
        # 为每个数字找到最近的刻度线
        for number in numbers_data:
            min_distance = float('inf')
            best_line_idx = -1
            
            for idx, line in enumerate(scale_lines):
                # 确保数字和刻度线类型匹配
                if number['type'] != line['type']:
                    continue
                
                # 计算距离（基于位置）
                distance = abs(number['position'] - line['position'])
                
                if distance < min_distance and distance < max_association_distance:
                    min_distance = distance
                    best_line_idx = idx
            
            # 关联数字到刻度线
            if best_line_idx >= 0:
                line = scale_lines[best_line_idx]
                
                # 如果这条线已经有数字，选择置信度更高的
                if line['associated_number'] is None or number['confidence'] > line['number_confidence']:
                    line['associated_number'] = number['value']
                    line['number_confidence'] = number['confidence']
                    line['distance_to_number'] = min_distance
                    line['number_data'] = number
        
        # 筛选出有关联数字的刻度线
        associated_lines = [line for line in scale_lines if line['associated_number'] is not None]
        
        print(f"成功关联 {len(associated_lines)} 个数字到刻度线")
        return associated_lines
    
    # ========== 5. 刻度均匀性验证与校正 ==========
    def validate_and_correct_scales(self, associated_lines: List[Dict],
                                   use_ransac: bool = True,
                                   outlier_threshold: float = 2.0) -> Dict:
        """
        利用检测到的刻度线和数字进行线性拟合，验证刻度均匀性
        
        Args:
            associated_lines: 关联了数字的刻度线
            use_ransac: 是否使用RANSAC回归（抗异常值）
            outlier_threshold: 异常值阈值（标准差的倍数）
        
        Returns:
            包含拟合模型和校正结果的字典
        """
        if len(associated_lines) < 2:
            raise ValueError(f"至少需要2个关联了数字的刻度线，当前只有 {len(associated_lines)} 个")
        
        # 准备数据
        positions = np.array([line['position'] for line in associated_lines]).reshape(-1, 1)
        values = np.array([line['associated_number'] for line in associated_lines])
        confidences = np.array([line['number_confidence'] for line in associated_lines])
        
        # 根据置信度分配权重
        weights = confidences / confidences.sum()
        
        # 线性拟合
        if use_ransac and len(associated_lines) >= 3:
            # 使用RANSAC回归（抗异常值）
            model = RANSACRegressor(random_state=42, min_samples=2)
            model.fit(positions, values)
            
            # 获取inlier掩码
            inlier_mask = model.inlier_mask_
            outliers = values[~inlier_mask]
            
            print(f"RANSAC回归 - 内点: {sum(inlier_mask)} 个, 异常值: {len(outliers)} 个")
        else:
            # 使用加权线性回归
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
            model.fit(positions, values, sample_weight=weights)
            inlier_mask = np.ones_like(values, dtype=bool)
        
        # 计算预测值和残差
        predicted_values = model.predict(positions)
        residuals = values - predicted_values
        
        # 检测统计异常值
        if len(residuals) >= 3:
            z_scores = np.abs(stats.zscore(residuals))
            statistical_outliers = z_scores > outlier_threshold
        else:
            statistical_outliers = np.zeros_like(residuals, dtype=bool)
        
        # 合并异常值检测结果
        all_outliers = statistical_outliers
        if use_ransac:
            all_outliers = all_outliers | (~inlier_mask)
        
        # 校正异常值
        corrected_values = values.copy()
        for i, is_outlier in enumerate(all_outliers):
            if is_outlier:
                corrected_values[i] = predicted_values[i]
        
        # 计算拟合优度
        ss_res = np.sum((values - predicted_values) ** 2)
        ss_tot = np.sum((values - np.mean(values)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        print(f"线性拟合结果: R² = {r_squared:.4f}")
        print(f"刻度方程: y = {model.coef_[0]:.4f} * x + {model.intercept_:.4f}")
        
        # 计算刻度间距
        if len(positions) >= 2:
            position_diff = np.diff(positions.flatten())
            value_diff = np.diff(corrected_values)
            
            # 避免除零
            non_zero_mask = position_diff != 0
            if np.any(non_zero_mask):
                scales_per_unit = value_diff[non_zero_mask] / position_diff[non_zero_mask]
                avg_scale_per_unit = np.mean(scales_per_unit)
                print(f"平均刻度密度: {avg_scale_per_unit:.4f} 单位/像素")
        
        return {
            'model': model,
            'positions': positions,
            'original_values': values,
            'predicted_values': predicted_values,
            'corrected_values': corrected_values,
            'outliers': all_outliers,
            'r_squared': r_squared,
            'weights': weights
        }
    
    def interpolate_missing_scales(self, all_scale_lines: List[Dict],
                                  fitted_model: any,
                                  scale_type: str) -> List[Dict]:
        """
        对未识别数字的刻度进行插值
        
        Args:
            all_scale_lines: 所有检测到的刻度线
            fitted_model: 拟合的线性模型
            scale_type: 刻度类型（'horizontal' 或 'vertical'）
        
        Returns:
            包含插值后数值的刻度线列表
        """
        completed_scales = []
        
        for line in all_scale_lines:
            position = line['position']
            
            # 使用模型预测刻度值
            predicted_value = fitted_model.predict([[position]])[0]
            
            # 四舍五入到合适的小数位数
            if abs(predicted_value) < 1:
                # 小数值，保留2位小数
                formatted_value = round(predicted_value, 2)
            elif abs(predicted_value) < 10:
                # 中等值，保留1位小数
                formatted_value = round(predicted_value, 1)
            else:
                # 大值，取整数
                formatted_value = round(predicted_value)
            
            # 创建新的刻度线信息
            completed_line = line.copy()
            completed_line['predicted_value'] = formatted_value
            
            # 如果有关联的数字，标记为已识别
            if 'associated_number' in line and line['associated_number'] is not None:
                completed_line['value'] = line['associated_number']
                completed_line['source'] = 'ocr'
                completed_line['confidence'] = line['number_confidence']
            else:
                completed_line['value'] = formatted_value
                completed_line['source'] = 'interpolated'
                completed_line['confidence'] = 0.5  # 插值置信度
            
            completed_scales.append(completed_line)
        
        # 按位置排序
        completed_scales.sort(key=lambda x: x['position'])
        
        return completed_scales
    
    # ========== 可视化 ==========
    def visualize_results(self, original_img: np.ndarray,
                         all_scale_lines: List[Dict],
                         completed_scales: List[Dict],
                         numbers_data: List[Dict],
                         output_path: Optional[str] = None,
                         show_plot: bool = True) -> np.ndarray:
        """
        可视化识别结果
        
        Args:
            original_img: 原始图像
            all_scale_lines: 所有刻度线
            completed_scales: 完成的刻度线（包含数值）
            numbers_data: OCR识别的数字
            output_path: 输出图像路径
            show_plot: 是否显示图像
        
        Returns:
            可视化图像
        """
        # 创建副本用于绘制
        viz_img = original_img.copy()
        
        # 颜色定义
        colors = {
            'scale_line': (0, 255, 0),      # 绿色：刻度线
            'associated_scale': (0, 0, 255), # 红色：关联了数字的刻度线
            'ocr_box': (255, 0, 0),         # 蓝色：OCR识别框
            'outlier': (0, 255, 255),       # 黄色：异常值
            'text': (255, 255, 255),        # 白色：文本
        }
        
        # 1. 绘制所有刻度线
        for line in all_scale_lines:
            x1, y1, x2, y2 = line['coords']
            color = colors['associated_scale'] if line.get('associated_number') else colors['scale_line']
            thickness = 2 if line.get('associated_number') else 1
            cv2.line(viz_img, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        
        # 2. 绘制OCR识别框和文本
        for number in numbers_data:
            # 绘制边界框
            bbox = np.array(number['bbox'], dtype=np.int32)
            cv2.polylines(viz_img, [bbox], True, colors['ocr_box'], 2)
            
            # 绘制文本
            center_x, center_y = number['center']
            text = f"{number['text']}({number['confidence']:.2f})"
            cv2.putText(viz_img, text, (int(center_x), int(center_y - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors['text'], 1)
        
        # 3. 绘制刻度值
        for scale in completed_scales:
            center = scale['center']
            value = scale['value']
            source = scale.get('source', 'unknown')
            
            # 不同来源使用不同颜色
            if source == 'ocr':
                text_color = colors['associated_scale']
            elif scale.get('outlier', False):
                text_color = colors['outlier']
            else:
                text_color = colors['scale_line']
            
            # 绘制刻度值
            if scale['type'] == 'horizontal':
                # 水平刻度：在右侧显示数值
                text_pos = (center[0] + 10, center[1])
            else:
                # 垂直刻度：在上方显示数值
                text_pos = (center[0], center[1] - 10)
            
            value_text = f"{value:.1f}" if isinstance(value, float) else f"{value}"
            cv2.putText(viz_img, value_text, text_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        
        # 4. 添加图例
        legend_y = 30
        for label, color in [
            ("刻度线", colors['scale_line']),
            ("关联刻度", colors['associated_scale']),
            ("OCR识别", colors['ocr_box']),
            ("OCR数字", colors['text'])
        ]:
            cv2.putText(viz_img, label, (10, legend_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            legend_y += 25
        
        # 5. 保存结果
        if output_path:
            cv2.imwrite(output_path, viz_img)
            print(f"结果已保存到: {output_path}")
        
        # 6. 显示图像
        if show_plot:
            plt.figure(figsize=(15, 10))
            plt.imshow(cv2.cvtColor(viz_img, cv2.COLOR_BGR2RGB))
            plt.title("透明容器刻度识别结果")
            plt.axis('off')
            plt.tight_layout()
            plt.show()
        
        return viz_img
    
    # ========== 主流程 ==========
    def detect_and_recognize_scales(self, image_path: str,
                                   output_dir: str = "./results",
                                   visualize: bool = True) -> Dict:
        """
        完整的刻度检测与识别流程
        
        Args:
            image_path: 输入图像路径
            output_dir: 输出目录
            visualize: 是否可视化结果
        
        Returns:
            包含所有结果的字典
        """
        print(f"\n{'='*50}")
        print(f"开始处理: {image_path}")
        print(f"{'='*50}")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 图像预处理
        print("\n1. 图像预处理...")
        original_img, processed_img, enhanced_img = self.preprocess_image(image_path)
        
        # 保存预处理结果
        preprocess_path = os.path.join(output_dir, "preprocessed.jpg")
        cv2.imwrite(preprocess_path, processed_img)
        print(f"   预处理图像已保存: {preprocess_path}")
        
        # 2. 刻度线检测
        print("\n2. 刻度线检测...")
        scale_lines = self.detect_scale_lines(processed_img)
        print(f"   检测到 {len(scale_lines)} 条刻度线")
        
        # 3. 数字识别（OCR）
        print("\n3. 数字识别（OCR）...")
        numbers_data = self.extract_numbers_with_ocr(original_img, scale_lines)
        
        # 4. 关联数字与刻度线
        print("\n4. 关联数字与刻度线...")
        associated_lines = self.associate_numbers_with_lines(numbers_data, scale_lines)
        
        # 5. 刻度均匀性验证与校正
        print("\n5. 刻度均匀性验证与校正...")
        try:
            fitting_result = self.validate_and_correct_scales(associated_lines)
            
            # 6. 插值缺失刻度
            print("\n6. 插值缺失刻度...")
            completed_scales = self.interpolate_missing_scales(
                scale_lines, 
                fitting_result['model'],
                scale_lines[0]['type'] if scale_lines else 'horizontal'
            )
            
            print(f"   完成 {len(completed_scales)} 个刻度的识别与插值")
            
            # 标记异常值
            if 'outliers' in fitting_result:
                outlier_indices = np.where(fitting_result['outliers'])[0]
                for idx in outlier_indices:
                    if idx < len(completed_scales):
                        completed_scales[idx]['outlier'] = True
            
            # 7. 可视化结果
            if visualize:
                print("\n7. 生成可视化结果...")
                viz_path = os.path.join(output_dir, "result_visualization.jpg")
                self.visualize_results(
                    original_img, 
                    scale_lines, 
                    completed_scales, 
                    numbers_data,
                    viz_path
                )
            
            # 8. 保存结果到文本文件
            print("\n8. 保存结果...")
            result_path = os.path.join(output_dir, "scale_results.txt")
            with open(result_path, 'w', encoding='utf-8') as f:
                f.write("刻度识别结果\n")
                f.write("="*50 + "\n")
                f.write(f"图像: {image_path}\n")
                f.write(f"检测到刻度线: {len(scale_lines)} 条\n")
                f.write(f"OCR识别数字: {len(numbers_data)} 个\n")
                f.write(f"成功关联: {len(associated_lines)} 个\n")
                f.write(f"拟合R²值: {fitting_result['r_squared']:.4f}\n\n")
                
                f.write("刻度详情:\n")
                f.write("-"*50 + "\n")
                for i, scale in enumerate(completed_scales):
                    source = scale.get('source', 'unknown')
                    outlier = " (异常值)" if scale.get('outlier', False) else ""
                    confidence = f", 置信度: {scale.get('confidence', 0):.2f}" if 'confidence' in scale else ""
                    f.write(f"{i+1:3d}. 位置: {scale['position']:7.1f}, "
                           f"值: {scale['value']:6.2f}, "
                           f"来源: {source}{outlier}{confidence}\n")
            
            print(f"   结果已保存到: {result_path}")
            
            # 返回所有结果
            return {
                'original_image': original_img,
                'processed_image': processed_img,
                'scale_lines': scale_lines,
                'numbers_data': numbers_data,
                'associated_lines': associated_lines,
                'fitting_result': fitting_result,
                'completed_scales': completed_scales,
                'output_dir': output_dir
            }
            
        except ValueError as e:
            print(f"错误: {e}")
            print("刻度识别失败，请检查图像质量或调整参数")
            return None

# ========== 使用示例 ==========
def main():
    """主函数：使用示例"""
    import argparse
    
    parser = argparse.ArgumentParser(description='透明容器刻度识别系统')
    parser.add_argument('--image', type=str, required=True, help='输入图像路径')
    parser.add_argument('--output', type=str, default='./results', help='输出目录')
    parser.add_argument('--lang', type=str, default='en', choices=['ch', 'en'], help='OCR语言')
    parser.add_argument('--gpu', action='store_true', help='使用GPU加速')
    
    args = parser.parse_args()
    
    # 创建检测器
    detector = TransparentContainerScaleDetector(lang=args.lang, use_gpu=args.gpu)
    
    # 执行检测
    results = detector.detect_and_recognize_scales(
        image_path=args.image,
        output_dir=args.output,
        visualize=True
    )
    
    if results:
        print(f"\n{'='*50}")
        print("刻度识别完成！")
        print(f"{'='*50}")
        
        # 打印摘要
        print(f"检测到的刻度线: {len(results['scale_lines'])} 条")
        print(f"OCR识别数字: {len(results['numbers_data'])} 个")
        print(f"成功关联: {len(results['associated_lines'])} 个")
        print(f"拟合R²值: {results['fitting_result']['r_squared']:.4f}")
        
        # 打印前10个刻度
        print(f"\n前10个刻度值:")
        for i, scale in enumerate(results['completed_scales'][:10]):
            source = scale.get('source', 'unknown')
            outlier = " (异常值)" if scale.get('outlier', False) else ""
            print(f"  {i+1:2d}. {scale['value']:6.2f} [{source}]{outlier}")
        
        if len(results['completed_scales']) > 10:
            print(f"  ... 共 {len(results['completed_scales'])} 个刻度")
        
        print(f"\n详细结果已保存到: {results['output_dir']}")
    else:
        print("识别失败，请检查输入图像或调整参数")

if __name__ == "__main__":
    # 直接运行示例（如果没有命令行参数）
    if len(sys.argv) == 1:
        print("透明容器刻度识别系统")
        print("="*50)
        
        # 检查示例图像是否存在
        sample_image = "C:/Users/fansi/Desktop/sample_container.jpg"  # 替换为您的图像路径
        
        if os.path.exists(sample_image):
            # 使用示例图像
            detector = TransparentContainerScaleDetector(lang='en', use_gpu=False)
            detector.detect_and_recognize_scales(
                image_path=sample_image,
                output_dir="./results",
                visualize=True
            )
        else:
            print(f"请提供图像路径，或将要识别的图像命名为 '{sample_image}'")
            print("\n使用方法:")
            print("  1. 将图像放在程序目录下")
            print("  2. 运行: python scale_detector.py --image 您的图像.jpg")
            print("  3. 或者修改代码中的 sample_image 变量")
    else:
        # 使用命令行参数
        main()