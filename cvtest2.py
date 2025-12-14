import cv2
import numpy as np
import paddleocr
from paddleocr import PaddleOCR
import matplotlib.pyplot as plt
from scipy import stats
import re
from typing import List, Tuple, Dict, Optional
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TransparentContainerScaleRecognizer:
    """透明容器刻度识别器"""
    
    def __init__(self, lang='ch'):
        """初始化OCR引擎"""
        self.ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
        self.scales = {}  # 存储位置和刻度值的映射
        self.container_roi = None  # 容器感兴趣区域
        self.linear_model = None  # 线性模型参数
        
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """图像预处理：增强对比度，提取容器区域"""
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 转换为灰度图
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 自适应直方图均衡化（增强对比度）
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # 高斯模糊去噪
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)
        
        # 边缘检测（用于找到容器轮廓）
        edges = cv2.Canny(blurred, 50, 150)
        
        # 查找轮廓
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 找到最大的轮廓（假设是容器）
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # 扩展一点边界
            padding = 20
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(img.shape[1] - x, w + 2 * padding)
            h = min(img.shape[0] - y, h + 2 * padding)
            
            self.container_roi = (x, y, w, h)
            
            # 裁剪容器区域
            roi_img = img[y:y+h, x:x+w]
            
            # 对ROI区域再次增强
            roi_gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
            roi_enhanced = clahe.apply(roi_gray)
            
            # 二值化（尝试多种方法）
            _, binary = cv2.threshold(roi_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # 形态学操作去除噪点
            kernel = np.ones((2, 2), np.uint8)
            binary_cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary_cleaned = cv2.morphologyEx(binary_cleaned, cv2.MORPH_OPEN, kernel)
            
            # 返回预处理后的图像和原图ROI
            return {
                'original': img,
                'roi_original': roi_img,
                'enhanced': roi_enhanced,
                'binary': binary_cleaned,
                'container_bbox': (x, y, w, h)
            }
        
        return {
            'original': img,
            'roi_original': img,
            'enhanced': enhanced,
            'binary': blurred,
            'container_bbox': None
        }
    
    def extract_scale_numbers(self, processed_img: Dict) -> List[Dict]:
        """使用OCR提取刻度数字和位置"""
        results = []
        
        # 使用PaddleOCR识别文字
        # 在二值化图像上识别效果更好
        ocr_result = self.ocr.ocr(processed_img['binary'], cls=True)
        
        if ocr_result and ocr_result[0]:
            for line in ocr_result[0]:
                # line结构: [[[x1,y1],[x2,y2],[x3,y3],[x4,y4]], (text, confidence)]
                bbox = line[0]
                text = line[1][0]
                confidence = line[1][1]
                
                # 只保留数字（可能包含ml, L等单位）
                # 提取数字部分
                numbers = re.findall(r'[-+]?\d*\.?\d+', text)
                if numbers:
                    # 计算边界框的中心位置（对于垂直刻度，我们关心y坐标）
                    center_x = np.mean([point[0] for point in bbox])
                    center_y = np.mean([point[1] for point in bbox])
                    
                    # 假设最大的数字是刻度值（如果识别出多个数字）
                    scale_value = max([float(num) for num in numbers])
                    
                    # 检查是否有单位标识
                    if 'ml' in text.lower() or '毫升' in text:
                        unit = 'ml'
                    elif 'l' in text.lower() or '升' in text:
                        unit = 'L'
                        scale_value *= 1000  # 转换为毫升
                    else:
                        unit = 'unknown'
                    
                    results.append({
                        'bbox': bbox,
                        'center': (center_x, center_y),
                        'value': scale_value,
                        'unit': unit,
                        'text': text,
                        'confidence': confidence
                    })
                    
                    logger.info(f"识别到刻度: {text}, 值: {scale_value}, 位置: ({center_x:.1f}, {center_y:.1f})")
        
        # 如果没有识别到刻度，尝试在增强图像上识别
        if not results:
            ocr_result = self.ocr.ocr(processed_img['enhanced'], cls=True)
            if ocr_result and ocr_result[0]:
                for line in ocr_result[0]:
                    bbox = line[0]
                    text = line[1][0]
                    confidence = line[1][1]
                    
                    numbers = re.findall(r'[-+]?\d*\.?\d+', text)
                    if numbers:
                        center_x = np.mean([point[0] for point in bbox])
                        center_y = np.mean([point[1] for point in bbox])
                        scale_value = max([float(num) for num in numbers])
                        
                        results.append({
                            'bbox': bbox,
                            'center': (center_x, center_y),
                            'value': scale_value,
                            'text': text,
                            'confidence': confidence
                        })
        
        # 按y坐标排序（从上到下）
        results.sort(key=lambda x: x['center'][1])
        
        return results
    
    def find_key_scales(self, scales: List[Dict]) -> Tuple[Dict, Dict]:
        """找到关键参考刻度（最低和最高值）"""
        if len(scales) < 2:
            raise ValueError("至少需要识别到两个刻度")
        
        # 按刻度值排序
        sorted_by_value = sorted(scales, key=lambda x: x['value'])
        
        # 找到最小值和最大值
        min_scale = sorted_by_value[0]
        max_scale = sorted_by_value[-1]
        
        # 如果可能，也找一些中间点作为验证
        mid_scales = []
        if len(scales) > 3:
            mid_idx = len(sorted_by_value) // 2
            mid_scales.append(sorted_by_value[mid_idx])
        
        logger.info(f"关键刻度: 最小值={min_scale['value']}, 最大值={max_scale['value']}")
        
        return min_scale, max_scale, mid_scales
    
    def build_linear_model(self, min_scale: Dict, max_scale: Dict, 
                          mid_scales: List[Dict] = None) -> Dict:
        """建立线性模型：刻度值 = a * 位置 + b"""
        # 提取位置和值
        y_min = min_scale['center'][1]
        y_max = max_scale['center'][1]
        v_min = min_scale['value']
        v_max = max_scale['value']
        
        # 计算线性参数
        # 注意：y坐标从上到下增加，而刻度值从下到上增加（如果容器底部是0）
        # 所以我们需要反向映射
        a = (v_max - v_min) / (y_min - y_max)  # y_min对应v_max，y_max对应v_min
        b = v_max - a * y_min
        
        model = {
            'a': a,
            'b': b,
            'v_min': v_min,
            'v_max': v_max,
            'y_min': y_min,
            'y_max': y_max,
            'type': 'linear'
        }
        
        # 如果有中间刻度，验证模型
        if mid_scales:
            errors = []
            for scale in mid_scales:
                y = scale['center'][1]
                predicted = a * y + b
                actual = scale['value']
                error = abs(predicted - actual)
                errors.append(error)
            
            avg_error = np.mean(errors)
            model['mid_scale_error'] = avg_error
            logger.info(f"中间刻度验证平均误差: {avg_error:.2f}")
        
        return model
    
    def predict_scale_at_position(self, y_position: float, model: Dict) -> float:
        """根据模型预测某位置的刻度值"""
        if model['type'] == 'linear':
            return model['a'] * y_position + model['b']
        else:
            raise ValueError(f"未知模型类型: {model['type']}")
    
    def verify_scales_with_model(self, scales: List[Dict], model: Dict, 
                                tolerance: float = 5.0) -> Tuple[bool, float, List[Dict]]:
        """用线性模型验证所有刻度，返回验证结果"""
        errors = []
        valid_scales = []
        outliers = []
        
        for scale in scales:
            y_pos = scale['center'][1]
            actual_value = scale['value']
            predicted_value = self.predict_scale_at_position(y_pos, model)
            
            error = abs(predicted_value - actual_value)
            relative_error = error / actual_value * 100 if actual_value != 0 else 100
            
            scale['predicted'] = predicted_value
            scale['error'] = error
            scale['relative_error'] = relative_error
            
            if error <= tolerance:
                valid_scales.append(scale)
                errors.append(error)
            else:
                outliers.append(scale)
                logger.warning(f"刻度异常: 实际={actual_value}, 预测={predicted_value:.2f}, 误差={error:.2f}")
        
        if errors:
            avg_error = np.mean(errors)
            max_error = max(errors) if errors else 0
            accuracy = len(valid_scales) / len(scales) * 100
            
            logger.info(f"验证结果: 平均误差={avg_error:.2f}, 最大误差={max_error:.2f}, 准确率={accuracy:.1f}%")
            
            # 如果离群点太多，可能需要调整模型
            if len(outliers) > len(valid_scales) / 2:
                logger.warning("离群点过多，模型可能需要调整")
                return False, avg_error, outliers
            
            return True, avg_error, outliers
        else:
            logger.error("没有刻度通过验证")
            return False, 0, outliers
    
    def refine_model_with_all_points(self, scales: List[Dict], initial_model: Dict) -> Dict:
        """使用所有点通过最小二乘法优化模型"""
        # 收集所有点的位置和值
        y_positions = []
        values = []
        
        for scale in scales:
            y_positions.append(scale['center'][1])
            values.append(scale['value'])
        
        y_positions = np.array(y_positions)
        values = np.array(values)
        
        # 使用最小二乘法拟合线性模型
        # 注意：刻度值和位置可能是反比关系（如果0刻度在底部）
        # 我们让数据决定方向
        slope, intercept, r_value, p_value, std_err = stats.linregress(y_positions, values)
        
        # 计算R²值
        r_squared = r_value ** 2
        
        logger.info(f"最小二乘法拟合: 斜率={slope:.4f}, 截距={intercept:.2f}, R²={r_squared:.4f}")
        
        refined_model = {
            'a': slope,
            'b': intercept,
            'v_min': min(values),
            'v_max': max(values),
            'y_min': min(y_positions),
            'y_max': max(y_positions),
            'r_squared': r_squared,
            'type': 'linear_least_squares'
        }
        
        return refined_model
    
    def segment_and_predict_scales(self, min_scale: Dict, max_scale: Dict, 
                                  model: Dict, num_segments: int = 10) -> List[Dict]:
        """在最小和最大刻度之间均匀分段，预测中间刻度"""
        y_min = min_scale['center'][1]
        y_max = max_scale['center'][1]
        
        # 生成均匀分布的位置
        y_positions = np.linspace(y_min, y_max, num_segments)
        
        predicted_scales = []
        for i, y_pos in enumerate(y_positions):
            value = self.predict_scale_at_position(y_pos, model)
            
            # 找到最接近的标准刻度值（如10的倍数）
            rounded_value = round(value / 10) * 10
            
            predicted_scales.append({
                'position': y_pos,
                'predicted_value': value,
                'rounded_value': rounded_value,
                'segment_index': i
            })
        
        return predicted_scales
    
    def visualize_results(self, processed_img: Dict, scales: List[Dict], 
                         model: Dict, predicted_scales: List[Dict] = None,
                         outliers: List[Dict] = None):
        """可视化识别结果"""
        img_display = processed_img['roi_original'].copy()
        
        # 绘制识别的刻度
        for scale in scales:
            bbox = scale['bbox']
            center = scale['center']
            value = scale['value']
            
            # 绘制边界框
            pts = np.array(bbox, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(img_display, [pts], True, (0, 255, 0), 2)
            
            # 绘制中心点和刻度值
            cv2.circle(img_display, (int(center[0]), int(center[1])), 5, (0, 0, 255), -1)
            cv2.putText(img_display, f"{value}", 
                       (int(center[0]) + 10, int(center[1]) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # 绘制最小和最大刻度线
        min_scale = min(scales, key=lambda x: x['value'])
        max_scale = max(scales, key=lambda x: x['value'])
        
        cv2.line(img_display, 
                (0, int(min_scale['center'][1])), 
                (img_display.shape[1], int(min_scale['center'][1])), 
                (255, 0, 0), 2)
        cv2.putText(img_display, f"Min: {min_scale['value']}", 
                   (10, int(min_scale['center'][1]) - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        cv2.line(img_display, 
                (0, int(max_scale['center'][1])), 
                (img_display.shape[1], int(max_scale['center'][1])), 
                (255, 0, 255), 2)
        cv2.putText(img_display, f"Max: {max_scale['value']}", 
                   (10, int(max_scale['center'][1]) - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        
        # 绘制预测的刻度
        if predicted_scales:
            for pred in predicted_scales:
                y_pos = int(pred['position'])
                cv2.line(img_display, 
                        (0, y_pos), 
                        (img_display.shape[1], y_pos), 
                        (0, 255, 255), 1)
                cv2.putText(img_display, f"{pred['rounded_value']}", 
                           (img_display.shape[1] - 100, y_pos - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # 标记离群点
        if outliers:
            for outlier in outliers:
                center = outlier['center']
                cv2.circle(img_display, (int(center[0]), int(center[1])), 8, (0, 0, 255), -1)
                cv2.putText(img_display, "Outlier", 
                           (int(center[0]) + 15, int(center[1]) + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # 显示图像
        plt.figure(figsize=(15, 10))
        plt.imshow(cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB))
        plt.title("透明容器刻度识别结果")
        plt.axis('off')
        plt.show()
        
        # 显示模型信息
        print("\n" + "="*50)
        print("刻度识别模型信息:")
        print(f"模型类型: {model.get('type', 'unknown')}")
        print(f"线性方程: value = {model['a']:.4f} * position + {model['b']:.2f}")
        print(f"刻度范围: {model['v_min']} 到 {model['v_max']}")
        if 'r_squared' in model:
            print(f"模型拟合度 R²: {model['r_squared']:.4f}")
        print("="*50)
    
    def recognize_scales(self, image_path: str, tolerance: float = 5.0) -> Dict:
        """主函数：识别透明容器刻度"""
        logger.info(f"开始处理图像: {image_path}")
        
        # 1. 图像预处理
        processed_img = self.preprocess_image(image_path)
        logger.info("图像预处理完成")
        
        # 2. 提取刻度数字
        scales = self.extract_scale_numbers(processed_img)
        
        if len(scales) < 2:
            logger.error(f"识别到的刻度太少: {len(scales)}，需要至少2个")
            return None
        
        logger.info(f"识别到 {len(scales)} 个刻度")
        
        # 3. 找到关键刻度
        try:
            min_scale, max_scale, mid_scales = self.find_key_scales(scales)
        except ValueError as e:
            logger.error(e)
            return None
        
        # 4. 建立线性模型
        initial_model = self.build_linear_model(min_scale, max_scale, mid_scales)
        
        # 5. 验证刻度一致性
        is_valid, avg_error, outliers = self.verify_scales_with_model(
            scales, initial_model, tolerance
        )
        
        # 6. 使用所有点优化模型
        if is_valid and len(scales) >= 3:
            refined_model = self.refine_model_with_all_points(scales, initial_model)
            model = refined_model
        else:
            model = initial_model
        
        # 7. 均匀分段预测
        predicted_scales = self.segment_and_predict_scales(
            min_scale, max_scale, model, num_segments=20
        )
        
        # 8. 可视化结果
        self.visualize_results(processed_img, scales, model, predicted_scales, outliers)
        
        # 9. 返回结果
        result = {
            'success': is_valid,
            'model': model,
            'scales': scales,
            'predicted_scales': predicted_scales,
            'outliers': outliers,
            'average_error': avg_error,
            'container_roi': processed_img['container_bbox']
        }
        
        return result


# 使用示例
def main():
    """主程序示例"""
    # 初始化识别器
    recognizer = TransparentContainerScaleRecognizer(lang='ch')
    
    # 图像路径（请替换为你的图像路径）
    image_path = "transparent_container.jpg"  # 你的透明容器图像
    
    try:
        # 识别刻度
        result = recognizer.recognize_scales(image_path, tolerance=3.0)
        
        if result and result['success']:
            print("\n✅ 刻度识别成功!")
            print(f"识别到 {len(result['scales'])} 个有效刻度")
            print(f"平均误差: {result['average_error']:.2f}")
            
            # 输出预测的刻度
            print("\n预测的均匀刻度:")
            for pred in result['predicted_scales']:
                print(f"位置: {pred['position']:.1f}, 预测值: {pred['predicted_value']:.1f}, 建议值: {pred['rounded_value']}")
        else:
            print("\n❌ 刻度识别存在问题")
            if result:
                print(f"离群点数量: {len(result['outliers'])}")
    
    except Exception as e:
        print(f"处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


# 测试函数（用于模拟数据）
def test_with_simulation():
    """使用模拟数据测试算法"""
    print("使用模拟数据测试算法...")
    
    # 创建模拟的刻度数据
    # 假设容器高度为1000像素，刻度从0到100ml
    np.random.seed(42)
    
    # 真实线性关系：value = -0.1 * y + 100（y从上到下增加，value从下到上减少）
    y_positions = np.array([50, 150, 250, 350, 450, 550, 650, 750, 850, 950])
    true_values = -0.1 * y_positions + 100
    
    # 添加一些随机噪声
    noisy_values = true_values + np.random.normal(0, 1, len(true_values))
    
    # 创建模拟的刻度数据
    simulated_scales = []
    for i, (y, v) in enumerate(zip(y_positions, noisy_values)):
        simulated_scales.append({
            'bbox': [[0, y-10], [100, y-10], [100, y+10], [0, y+10]],
            'center': (50, y),
            'value': round(v, 1),
            'text': f"{round(v, 1)}ml",
            'confidence': 0.95
        })
    
    print(f"模拟了 {len(simulated_scales)} 个刻度点")
    
    # 模拟处理流程
    recognizer = TransparentContainerScaleRecognizer(lang='ch')
    
    # 找到关键刻度
    min_scale, max_scale, mid_scales = recognizer.find_key_scales(simulated_scales)
    print(f"最小刻度: {min_scale['value']} at y={min_scale['center'][1]}")
    print(f"最大刻度: {max_scale['value']} at y={max_scale['center'][1]}")
    
    # 建立线性模型
    model = recognizer.build_linear_model(min_scale, max_scale, mid_scales)
    print(f"线性模型: value = {model['a']:.4f} * y + {model['b']:.2f}")
    
    # 验证模型
    is_valid, avg_error, outliers = recognizer.verify_scales_with_model(
        simulated_scales, model, tolerance=2.0
    )
    
    print(f"验证结果: 有效={is_valid}, 平均误差={avg_error:.2f}, 离群点={len(outliers)}")
    
    # 优化模型
    refined_model = recognizer.refine_model_with_all_points(simulated_scales, model)
    print(f"优化后模型: value = {refined_model['a']:.4f} * y + {refined_model['b']:.2f}")
    print(f"R²值: {refined_model['r_squared']:.4f}")


if __name__ == "__main__":
    # 运行模拟测试
    test_with_simulation()
    
    print("\n" + "="*60)
    print("注意: 要使用真实图像，请将图像路径替换为你的图像文件路径")
    print("并取消main()函数的注释")
    print("="*60)
    
    # 取消下面这行的注释以使用真实图像
    # main()