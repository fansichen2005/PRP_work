import cv2
import numpy as np
from paddleocr import PaddleOCR
from typing import List, Tuple, Optional
import re
import reprlib
import os

class ContainerScaleRecognizer:
    def __init__(self, lang: str = 'ch', use_gpu: bool = False):
        """
        初始化OCR引擎
        Args:
            lang: 语言类型，'ch'中文，'en'英文
            use_gpu: 是否使用GPU加速
        """
        # 只使用基本参数，避免版本兼容问题
        try:
            # 尝试新版参数
            self.ocr = PaddleOCR(
                use_textline_orientation=True,
                lang=lang,
                gpu=use_gpu
            )
        except Exception as e:
            # 如果失败，尝试旧版参数
            try:
                self.ocr = PaddleOCR(
                    use_textline_orientation=True,
                    lang=lang,
                    use_gpu=use_gpu
                )
            except Exception:
                # 如果都失败，使用最基本配置
                self.ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=lang
                )
        
        print("PaddleOCR引擎初始化完成")
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        图像预处理：增强对比度，提高文字识别率[citation:2]
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 使用CLAHE增强对比度（适用于光照不均的刻度图像）
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # 二值化
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def recognize_all_scales(self, image_path: str, debug: bool = False) -> List[dict]:
        """
        识别图像中所有刻度文本及其位置
        Returns:
            List of dictionaries with bbox, text, confidence, center
        """
        # 使用原始图像进行OCR；兼容不同版本的PaddleOCR返回格式
        result = None
        # 尝试几种常见接口名（predict / ocr）并选择第一个有效结果
        try:
            result = self.ocr.predict(image_path)
        except Exception:
            try:
                result = self.ocr.ocr(image_path)
            except Exception:
                try:
                    img = cv2.imread(image_path)
                    result = self.ocr.ocr(img)
                except Exception:
                    result = None
        
        scales = []
        if not result:
            print("OCR 未返回结果或调用失败")
            return scales

        # 兼容多种返回结构：有些版本返回 [ [[bbox, (text, score)], ...] ]，
        # 有些返回直接是 [[bbox, (text, score)], ...]
        candidates = None
        if isinstance(result, (list, tuple)) and len(result) > 0:
            # 当第一个元素本身是检测列表时，选择它
            if isinstance(result[0], (list, tuple)) and result and (len(result) == 1 or not isinstance(result[0][0], (list, tuple))):
                candidates = result[0]
            else:
                # 可能就是直接的列表
                candidates = result

        if not candidates:
            print("无法解析OCR结果结构，返回类型:", type(result))
            if debug:
                print("RAW OCR result:", reprlib.repr(result))
            return scales

        for line in candidates:
            try:
                # 解析单条OCR输出，兼容不同格式
                points, text, confidence = self._parse_ocr_line(line)
            except Exception as e:
                # 跳过无法解析的行
                if debug:
                    print(f"跳过一条OCR行（解析失败）: {e}; line={reprlib.repr(line)}")
                else:
                    print(f"跳过一条OCR行（解析失败）: {e}")
                continue

            # 手动添加置信度过滤和刻度文本检查
            if confidence is not None and confidence < 0.5:
                continue
            if not self._is_scale_text(text):
                continue

            # 计算文本框中心点（用于排序和距离计算）
            center_x = np.mean([p[0] for p in points])
            center_y = np.mean([p[1] for p in points])

            scales.append({
                'bbox': points,
                'text': text,
                'confidence': confidence if confidence is not None else 1.0,
                'center': (center_x, center_y)
            })
        
        print(f"识别到 {len(scales)} 个刻度文本")
        return scales

    def _parse_ocr_line(self, line):
        """
        解析 PaddleOCR 的单条输出，返回 (points, text, confidence)
        支持多种格式：
        - [points, (text, score)]
        - [points, text]
        - ((points,), (text, score)) 等
        """
        if not line:
            raise ValueError("空行")

        # 更宽松地处理多个可能的结构：list/tuple/dict/nested
        def extract_from_dict(d: dict):
            # possible keys for bbox
            box_keys = ['box', 'bbox', 'points', 'poly', 'polys', 'polygon']
            text_keys = ['text', 'ocr_text', 'transcription', 'label', 'gt_text']
            score_keys = ['score', 'confidence', 'prob', 'probability']

            pts = None
            txt = None
            score = None

            for k in box_keys:
                if k in d:
                    pts = d[k]
                    break

            for k in text_keys:
                if k in d:
                    txt = d[k]
                    break

            for k in score_keys:
                if k in d:
                    score = d[k]
                    break

            return pts, txt, score

        # If nested list of items, try to parse each sub-item
        if isinstance(line, (list, tuple)) and len(line) > 0:
            # If first element is itself a list/tuple and second is text/score, treat as normal
            if len(line) >= 2 and not isinstance(line[0], (list, tuple, dict)):
                # unlikely but fallback
                pass

            # Try common pattern: [box, (text, score)]
            if len(line) >= 2 and (isinstance(line[0], (list, tuple, np.ndarray))):
                points = line[0]
                info = line[1]
                # normalize points
                if hasattr(points, 'tolist'):
                    try:
                        points = points.tolist()
                    except Exception:
                        pass

                # info may be (text, score) or text str
                text = None
                confidence = None
                if isinstance(info, (list, tuple)) and len(info) >= 1:
                    text = info[0]
                    if len(info) > 1:
                        try:
                            confidence = float(info[1])
                        except Exception:
                            confidence = None
                elif isinstance(info, dict):
                    pts_d, txt_d, score_d = extract_from_dict(info)
                    if txt_d is not None:
                        text = txt_d
                    confidence = score_d
                else:
                    text = str(info)

                # build pts
                pts = []
                try:
                    for p in points:
                        if isinstance(p, (list, tuple)) and len(p) >= 2:
                            pts.append((float(p[0]), float(p[1])))
                except Exception:
                    pts = []

                if pts and text is not None:
                    return pts, str(text), confidence

            # If the line is a dict-like inside a list: try each element
            for item in line:
                try:
                    if isinstance(item, dict):
                        pts, txt, score = extract_from_dict(item)
                        if pts is not None and txt is not None:
                            # normalize pts
                            pts_list = []
                            try:
                                for p in pts:
                                    pts_list.append((float(p[0]), float(p[1])))
                            except Exception:
                                pts_list = []
                            if pts_list:
                                return pts_list, str(txt), float(score) if score is not None else None
                    else:
                        # try parse item as [box, (text,score)] recursively
                        if isinstance(item, (list, tuple)):
                            res = None
                            try:
                                res = self._parse_ocr_line(item)
                            except Exception:
                                res = None
                            if res:
                                return res
                except Exception:
                    continue

        # If it's a dict at top level
        if isinstance(line, dict):
            pts, txt, score = extract_from_dict(line)
            if pts is None and 'result' in line:
                # some structures: {'result': [ ... ]}
                return self._parse_ocr_line(line['result'])
            if pts is not None and txt is not None:
                pts_list = []
                try:
                    for p in pts:
                        pts_list.append((float(p[0]), float(p[1])))
                except Exception:
                    pts_list = []
                if pts_list:
                    return pts_list, str(txt), float(score) if score is not None else None

        raise ValueError("不支持的OCR行格式")
    
    def _is_scale_text(self, text: str) -> bool:
        """
        判断文本是否为刻度文本（数字或数字+单位）
        可根据实际容器刻度格式调整
        """
        # 移除可能的中英文单位字符
        cleaned = text.lower()
        units = ['ml', '毫升', 'l', '升', 'cm', 'cm³', 'cc']
        for unit in units:
            cleaned = cleaned.replace(unit, '')
        
        # 检查剩余部分是否主要为数字
        # 匹配纯数字、小数、或带负号的数字
        return bool(re.match(r'^-?\d*\.?\d+$', cleaned.strip()))
    
    def extract_numeric_value(self, text: str) -> Optional[float]:
        """
        从刻度文本中提取数值部分
        例如："10mL" -> 10.0, "25.5" -> 25.5
        """
        # 匹配数字（包括小数和负号）
        match = re.search(r'-?\d+\.?\d*', text)
        if match:
            return float(match.group())
        return None
    
    def find_base_scales(self, scales: List[dict]) -> Tuple[Optional[dict], Optional[dict]]:
        """
        找出两个相距最远的刻度作为基准刻度
        """
        if len(scales) < 2:
            print("错误：至少需要识别出2个刻度")
            return None, None
        
        max_distance = 0
        base1, base2 = None, None
        
        for i in range(len(scales)):
            for j in range(i + 1, len(scales)):
                # 计算两个刻度中心点的欧氏距离
                x1, y1 = scales[i]['center']
                x2, y2 = scales[j]['center']
                distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                
                if distance > max_distance:
                    max_distance = distance
                    base1, base2 = scales[i], scales[j]
        
        if base1 and base2:
            print(f"选择基准刻度: {base1['text']} 和 {base2['text']}, 距离: {max_distance:.1f}像素")
        
        return base1, base2
    
    def create_linear_model(self, base1: dict, base2: dict) -> dict:
        """
        根据两个基准刻度建立线性模型
        假设刻度在图像空间中线性均匀分布
        Returns:
            包含斜率、截距、方向等的模型字典
        """
        # 提取数值
        val1 = self.extract_numeric_value(base1['text'])
        val2 = self.extract_numeric_value(base2['text'])
        
        if val1 is None or val2 is None:
            raise ValueError("无法从基准刻度提取数值")
        
        # 获取位置（使用中心点的y坐标，假设刻度沿垂直方向分布）
        # 如果是水平分布，可以改为使用x坐标
        pos1 = base1['center'][1]  # y坐标
        pos2 = base2['center'][1]
        
        # 计算线性关系：value = slope * position + intercept
        if abs(pos2 - pos1) < 1e-6:
            raise ValueError("两个基准刻度位置太接近")
        
        slope = (val2 - val1) / (pos2 - pos1)
        intercept = val1 - slope * pos1
        
        # 确定方向（数值随位置增加还是减小）
        direction = 'increasing' if val2 > val1 else 'decreasing'
        
        model = {
            'slope': slope,
            'intercept': intercept,
            'pos1': pos1,
            'pos2': pos2,
            'val1': val1,
            'val2': val2,
            'direction': direction,
            'base_scales': [base1, base2]
        }
        
        print(f"建立线性模型: value = {slope:.6f} * position + {intercept:.3f}")
        print(f"方向: {direction}")
        
        return model
    
    def predict_value_from_position(self, model: dict, position: float) -> float:
        """根据位置预测刻度值"""
        return model['slope'] * position + model['intercept']
    
    def validate_and_correct_scales(self, 
                                   scales: List[dict], 
                                   model: dict,
                                   max_error_percent: float = 10.0) -> List[dict]:
        """
        验证所有刻度，并校正误差过大的识别结果
        Args:
            max_error_percent: 最大允许误差百分比
        """
        validated_scales = []
        
        for scale in scales:
            # 提取OCR识别的数值
            ocr_value = self.extract_numeric_value(scale['text'])
            position = scale['center'][1]  # 使用y坐标
            
            # 根据线性模型预测的数值
            predicted_value = self.predict_value_from_position(model, position)
            
            if ocr_value is not None:
                # 计算相对误差
                error_percent = abs(ocr_value - predicted_value) / abs(predicted_value) * 100
                
                # 判断是否接受OCR结果
                if error_percent <= max_error_percent:
                    # 误差在允许范围内，接受OCR结果
                    scale['validated_value'] = ocr_value
                    scale['error_percent'] = error_percent
                    scale['status'] = 'accepted'
                    scale['predicted_value'] = predicted_value
                else:
                    # 误差过大，使用预测值校正
                    scale['validated_value'] = predicted_value
                    scale['error_percent'] = error_percent
                    scale['status'] = 'corrected'
                    scale['predicted_value'] = predicted_value
                    print(f"刻度校正: OCR识别 '{scale['text']}' -> 预测值 {predicted_value:.2f} (误差: {error_percent:.1f}%)")
            else:
                # OCR未能提取数值，使用预测值
                scale['validated_value'] = predicted_value
                scale['error_percent'] = None
                scale['status'] = 'predicted'
                scale['predicted_value'] = predicted_value
                print(f"刻度预测: 位置 {position:.1f} -> 预测值 {predicted_value:.2f}")
            
            validated_scales.append(scale)
        
        return validated_scales
    
    def visualize_results(self, 
                         image_path: str, 
                         scales: List[dict], 
                         model: dict,
                         output_path: str = "result.jpg"):
        """
        可视化识别结果
        """
        # 读取原始图像
        image = cv2.imread(image_path)
        if image is None:
            print("无法读取图像进行可视化")
            return
        
        # 绘制所有刻度框和文本
        for scale in scales:
            # 绘制文本框
            points = np.array(scale['bbox'], dtype=np.int32)
            color = (0, 255, 0) if scale['status'] == 'accepted' else (0, 0, 255)  # 绿色:接受, 红色:校正/预测
            cv2.polylines(image, [points], isClosed=True, color=color, thickness=2)
            
            # 添加文本标签
            label = f"{scale['validated_value']:.1f}"
            if scale['status'] != 'accepted':
                label += "*"
            
            position = (int(scale['center'][0]), int(scale['center'][1]))
            cv2.putText(image, label, position, 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 绘制基准刻度连线
        base1, base2 = model['base_scales']
        cv2.line(image, 
                (int(base1['center'][0]), int(base1['center'][1])),
                (int(base2['center'][0]), int(base2['center'][1])),
                (255, 0, 0), 2)  # 蓝色连线
        
        # 保存结果
        cv2.imwrite(output_path, image)
        print(f"结果已保存至: {output_path}")
        
        return image

# 主执行函数
def recognize_container_scales(image_path: str, output_dir: str = "./results"):
    """
    主函数：执行容器刻度识别全流程
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 初始化识别器
    recognizer = ContainerScaleRecognizer(lang='ch', use_gpu=False)
    
    # 2. 识别所有刻度
    print(f"\n正在处理图像: {image_path}")
    scales = recognizer.recognize_all_scales(image_path)
    
    if len(scales) < 2:
        print("错误：识别到的刻度数量不足，无法建立模型")
        return
    
    # 3. 找到两个基准刻度
    base1, base2 = recognizer.find_base_scales(scales)
    if not base1 or not base2:
        print("错误：无法找到合适的基准刻度")
        return
    
    # 4. 建立线性模型
    model = recognizer.create_linear_model(base1, base2)
    
    # 5. 验证和校正所有刻度
    validated_scales = recognizer.validate_and_correct_scales(scales, model, max_error_percent=15.0)
    
    # 6. 统计结果
    accepted = sum(1 for s in validated_scales if s['status'] == 'accepted')
    corrected = sum(1 for s in validated_scales if s['status'] == 'corrected')
    predicted = sum(1 for s in validated_scales if s['status'] == 'predicted')
    
    print(f"\n=== 识别结果统计 ===")
    print(f"总刻度数: {len(validated_scales)}")
    print(f"直接接受: {accepted}")
    print(f"校正后接受: {corrected}")
    print(f"预测生成: {predicted}")
    
    # 7. 按位置排序并输出最终刻度值
    sorted_scales = sorted(validated_scales, key=lambda x: x['center'][1])  # 按y坐标排序
    print(f"\n=== 最终刻度序列 ===")
    for i, scale in enumerate(sorted_scales):
        status_symbol = '' if scale['status'] == 'accepted' else '*'
        print(f"刻度 {i+1}: 位置 {scale['center'][1]:.1f}, 数值 {scale['validated_value']:.2f}{status_symbol}")
    
    # 8. 可视化结果
    output_path = os.path.join(output_dir, "scale_recognition_result.jpg")
    recognizer.visualize_results(image_path, sorted_scales, model, output_path)
    
    return {
        'model': model,
        'scales': sorted_scales,
        'stats': {'total': len(scales), 'accepted': accepted, 'corrected': corrected, 'predicted': predicted}
    }

# 使用示例
if __name__ == "__main__":
    # 指定你的容器图像路径
    image_path = "C:/Users/fansi/Desktop/OIP-C.jpg"  # 请替换为你的图像路径
    
    # 执行识别
    try:
        results = recognize_container_scales(image_path)
        print("\n刻度识别完成!")
    except Exception as e:
        print(f"执行过程中出现错误: {e}")