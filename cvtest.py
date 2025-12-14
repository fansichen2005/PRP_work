import cv2
import numpy as np
import paddleocr
from sklearn.linear_model import RANSACRegressor
from collections import defaultdict
import matplotlib.pyplot as plt

class ContainerScaleDetector:
    def __init__(self, lang='en'):
        """初始化OCR模型"""
        self.ocr = paddleocr.PaddleOCR(use_angle_cls=True, lang=lang)
        
    def preprocess_image(self, image_path):
        """图像预处理 - 增强对比度，减少反光"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
            
        # 转换为灰度图
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 使用CLAHE增强对比度
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # 高斯模糊去噪
        blurred = cv2.GaussianBlur(enhanced, (3,3), 0)
        
        return img, blurred, enhanced
    
    def detect_scale_lines(self, image):
        """使用霍夫变换检测刻度线"""
        # 边缘检测
        edges = cv2.Canny(image, 50, 150, apertureSize=3)
        
        # 霍夫直线检测
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                               minLineLength=30, maxLineGap=10)
        
        scale_lines = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                
                # 筛选可能是刻度线的线段（接近水平或垂直）
                angle = np.abs(np.arctan2(y2-y1, x2-x1) * 180 / np.pi)
                if (angle < 15 or angle > 165) and length > 20:  # 接近水平
                    scale_lines.append({
                        'coords': (x1, y1, x2, y2),
                        'center_y': (y1 + y2) / 2,
                        'length': length
                    })
                elif (75 < angle < 105) and length > 15:  # 接近垂直
                    scale_lines.append({
                        'coords': (x1, y1, x2, y2),
                        'center_x': (x1 + x2) / 2,
                        'length': length
                    })
        
        # 按位置排序
        if scale_lines and 'center_y' in scale_lines[0]:
            scale_lines.sort(key=lambda x: x['center_y'])
        elif scale_lines and 'center_x' in scale_lines[0]:
            scale_lines.sort(key=lambda x: x['center_x'])
            
        return scale_lines
    
    def extract_numbers_with_ocr(self, image_path):
        """使用PaddleOCR提取数字和位置"""
        result = self.ocr.ocr(image_path, cls=True)
        
        numbers_data = []
        if result and result[0]:
            for line in result[0]:
                points, (text, confidence) = line
                
                # 只处理数字
                if text.replace('.', '').replace('-', '').isdigit():
                    # 计算边界框中心
                    x_coords = [p[0] for p in points]
                    y_coords = [p[1] for p in points]
                    center_x = sum(x_coords) / len(x_coords)
                    center_y = sum(y_coords) / len(y_coords)
                    
                    numbers_data.append({
                        'text': text,
                        'confidence': confidence,
                        'center_x': center_x,
                        'center_y': center_y,
                        'bbox': points
                    })
        
        return numbers_data
    
    def associate_numbers_with_lines(self, numbers_data, scale_lines, max_distance=50):
        """将数字与最近的刻度线关联"""
        associations = []
        
        for number in numbers_data:
            best_line = None
            min_distance = float('inf')
            
            for line in scale_lines:
                if 'center_y' in line:  # 水平刻度线
                    distance = abs(number['center_y'] - line['center_y'])
                else:  # 垂直刻度线
                    distance = abs(number['center_x'] - line['center_x'])
                
                if distance < min_distance and distance < max_distance:
                    min_distance = distance
                    best_line = line
            
            if best_line:
                associations.append({
                    'number': float(number['text']),
                    'confidence': number['confidence'],
                    'line_position': best_line['center_y'] if 'center_y' in best_line else best_line['center_x'],
                    'line_data': best_line,
                    'number_data': number
                })
        
        return associations
    
    def select_best_reference_pair(self, associations):
        """选择最佳的基准刻度对"""
        if len(associations) < 2:
            raise ValueError("至少需要两个刻度数字才能建立基准")
        
        # 按置信度排序
        sorted_associations = sorted(associations, key=lambda x: x['confidence'], reverse=True)
        
        # 尝试找到数值差较大的高置信度对
        best_pair = None
        best_score = -1
        
        for i in range(min(5, len(sorted_associations))):
            for j in range(i+1, min(10, len(sorted_associations))):
                a1, a2 = sorted_associations[i], sorted_associations[j]
                
                # 计算评分：置信度 + 数值差 + 位置差
                confidence_score = (a1['confidence'] + a2['confidence']) / 2
                value_diff = abs(a1['number'] - a2['number'])
                position_diff = abs(a1['line_position'] - a2['line_position'])
                
                # 避免除零
                if position_diff == 0:
                    continue
                    
                score = confidence_score * min(value_diff, 10) * min(position_diff, 100)
                
                if score > best_score:
                    best_score = score
                    best_pair = (a1, a2)
        
        return best_pair
    
    def build_scale_model(self, associations):
        """使用RANSAC建立刻度位置-数值的线性模型"""
        if len(associations) < 2:
            raise ValueError("需要至少两个刻度点来建立模型")
        
        positions = np.array([a['line_position'] for a in associations]).reshape(-1, 1)
        values = np.array([a['number'] for a in associations])
        
        # 使用RANSAC回归抵抗异常值
        ransac = RANSACRegressor(random_state=42)
        ransac.fit(positions, values)
        
        return ransac
    
    def complete_missing_scales(self, scale_lines, model, is_horizontal=True):
        """补全缺失的刻度数值"""
        completed_scales = []
        
        for line in scale_lines:
            position = line['center_y'] if is_horizontal else line['center_x']
            predicted_value = model.predict([[position]])[0]
            
            completed_scales.append({
                'line': line,
                'position': position,
                'value': round(predicted_value, 2),  # 保留两位小数
                'is_predicted': True
            })
        
        return completed_scales
    
    def visualize_results(self, original_img, associations, completed_scales, output_path=None):
        """可视化识别结果"""
        img_with_results = original_img.copy()
        
        # 绘制刻度线
        for scale in completed_scales:
            line = scale['line']
            color = (0, 255, 0) if scale.get('is_predicted', False) else (0, 0, 255)
            x1, y1, x2, y2 = line['coords']
            cv2.line(img_with_results, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # 标注数值
            position = scale['position']
            if 'center_y' in line:  # 水平刻度
                cv2.putText(img_with_results, f"{scale['value']}", 
                           (int(x2)+5, int(position)), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:  # 垂直刻度
                cv2.putText(img_with_results, f"{scale['value']}", 
                           (int(position), int(y2)+15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 绘制OCR识别的数字框
        for assoc in associations:
            bbox = assoc['number_data']['bbox']
            points = np.array(bbox, dtype=np.int32)
            cv2.polylines(img_with_results, [points], True, (255, 0, 0), 2)
            cv2.putText(img_with_results, f"{assoc['number']}({assoc['confidence']:.2f})", 
                       (int(assoc['number_data']['center_x']), int(assoc['number_data']['center_y'])), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        if output_path:
            cv2.imwrite(output_path, img_with_results)
        
        return img_with_results
    
    def detect_scales(self, image_path, output_viz_path=None):
        """主函数：检测容器刻度"""
        try:
            # 1. 图像预处理
            original_img, processed_img, enhanced_img = self.preprocess_image(image_path)
            
            # 2. 检测刻度线
            scale_lines = self.detect_scale_lines(processed_img)
            print(f"检测到 {len(scale_lines)} 条刻度线")
            
            # 3. OCR识别数字
            numbers_data = self.extract_numbers_with_ocr(image_path)
            print(f"OCR识别到 {len(numbers_data)} 个数字")
            
            if not numbers_data:
                raise ValueError("未识别到任何数字刻度")
            
            # 4. 关联数字与刻度线
            associations = self.associate_numbers_with_lines(numbers_data, scale_lines)
            print(f"成功关联 {len(associations)} 个数字到刻度线")
            
            if len(associations) < 2:
                raise ValueError("关联的数字刻度太少，无法建立模型")
            
            # 5. 选择基准对并建立模型
            ref_pair = self.select_best_reference_pair(associations)
            print(f"选择基准刻度: {ref_pair[0]['number']} 和 {ref_pair[1]['number']}")
            
            model = self.build_scale_model(associations)
            
            # 6. 补全所有刻度
            is_horizontal = 'center_y' in scale_lines[0] if scale_lines else True
            completed_scales = self.complete_missing_scales(scale_lines, model, is_horizontal)
            
            # 7. 标记实际识别的刻度
            for assoc in associations:
                for scale in completed_scales:
                    if scale['position'] == assoc['line_position']:
                        scale['is_predicted'] = False
                        scale['value'] = assoc['number']  # 使用实际识别值
                        scale['confidence'] = assoc['confidence']
                        break
            
            # 8. 可视化结果
            viz_img = self.visualize_results(original_img, associations, completed_scales, output_viz_path)
            
            return {
                'completed_scales': completed_scales,
                'associations': associations,
                'scale_lines': scale_lines,
                'model': model,
                'visualization': viz_img
            }
            
        except Exception as e:
            print(f"检测过程中出错: {e}")
            return None

# 使用示例
if __name__ == "__main__":
    detector = ContainerScaleDetector()
    
    # 检测图像中的刻度
    result = detector.detect_scales( "C:/Users/fansi/Desktop/example2.jpg", "output_visualization.jpg")
    
    if result:
        print("\n=== 刻度识别结果 ===")
        for scale in result['completed_scales']:
            status = "预测" if scale.get('is_predicted', False) else "识别"
            print(f"位置: {scale['position']:.1f}, 数值: {scale['value']}, 状态: {status}")
        
        # 显示可视化结果
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(result['visualization'], cv2.COLOR_BGR2RGB))
        plt.title("刻度识别结果 - 绿色:预测刻度, 红色:识别刻度, 蓝色:OCR区域")
        plt.axis('off')
        plt.show()