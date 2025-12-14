import os
import cv2
import numpy as np
from paddleocr import PaddleOCR
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
from pathlib import Path
import re

class ScaleRecognition:
    def __init__(self):
        """初始化PaddleOCR模型"""
        # 使用中英文模型，识别数字效果更好
        # use_textline_orientation replaces deprecated use_angle_cls
        self.ocr = PaddleOCR(use_textline_orientation=True, lang='ch')
        self.processed_dir = Path.home() / "Desktop" / "processed_picture"
        self.output_dir = Path.home() / "Desktop" / "Final_picture"
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def extract_numeric_value(self, text: str) -> float:
        """从OCR识别文本中提取数值"""
        # 使用正则表达式提取数字（包括小数）
        numbers = re.findall(r"[-+]?\d*\.\d+|\d+", text)
        if numbers:
            try:
                return float(numbers[0])
            except:
                return None
        return None
    
    def recognize_scales(self, image_path: str) -> List[Dict]:
        """识别图像中的刻度线和数值"""
        # Newer paddleocr versions may not accept `cls` in the ocr() call;
        # rely on the OCR object's configuration instead.
        # PaddleOCR may return different result shapes between versions:
        # - [[(box, (text, score)), ...]]
        # - [(box, text, score), ...]
        # Normalize to a flat list of entries first.
        raw_result = self.ocr.ocr(str(image_path))

        if isinstance(raw_result, list) and len(raw_result) > 0 and isinstance(raw_result[0], list):
            entries = raw_result[0]
        else:
            entries = raw_result

        scales = []
        for line in entries:
            if not line:
                continue

            # Parse supported formats
            box = None
            text = None
            confidence = None

            if isinstance(line, (list, tuple)):
                if len(line) == 3:
                    # (box, text, confidence)
                    box, text, confidence = line
                elif len(line) >= 2:
                    box = line[0]
                    second = line[1]
                    if isinstance(second, (list, tuple)) and len(second) == 2:
                        # (box, (text, confidence))
                        text, confidence = second
                    elif isinstance(second, str):
                        # (box, text) or (box, text, conf)
                        text = second
                        if len(line) >= 3:
                            confidence = line[2]
                    else:
                        continue
                else:
                    continue
            else:
                continue

            # Normalize types
            if isinstance(text, bytes):
                try:
                    text = text.decode('utf-8')
                except Exception:
                    text = str(text)

            try:
                confidence = float(confidence) if confidence is not None else 1.0
            except Exception:
                confidence = 1.0

            value = self.extract_numeric_value(text)
            if value is not None and confidence > 0.5:  # 置信度阈值
                # 计算文本框中心点作为刻度位置
                box_array = np.array(box)
                center_y = np.mean(box_array[:, 1])  # y坐标平均值

                scales.append({
                    'value': value,
                    'box': box,
                    'center_y': center_y,
                    'text': text,
                    'confidence': confidence
                })
        
        # 按y坐标排序（假设刻度从上到下或从左到右）
        scales.sort(key=lambda x: x['center_y'])
        return scales
    
    def linear_interpolation(self, scales: List[Dict]) -> List[Dict]:
        """对缺失刻度进行线性插值补全"""
        if len(scales) < 2:
            return scales
        
        # 提取已知刻度的位置和值
        known_positions = [s['center_y'] for s in scales]
        known_values = [s['value'] for s in scales]
        
        # 计算刻度间距（平均间隔）
        positions_diff = np.diff(known_positions)
        values_diff = np.diff(known_values)
        
        # 计算每个间隔内的刻度数（假设均匀分布）
        all_scales = scales.copy()
        
        # 在相邻已知刻度之间进行插值
        for i in range(len(scales) - 1):
            pos1, pos2 = known_positions[i], known_positions[i + 1]
            val1, val2 = known_values[i], known_values[i + 1]
            
            # 计算这两个刻度之间应有的刻度数
            position_gap = pos2 - pos1
            value_gap = val2 - val1
            
            # 估计刻度密度（每像素的刻度值变化）
            if position_gap != 0:
                density = value_gap / position_gap
                
                # 在中间位置添加插值刻度（例如在1/3和2/3处）
                for frac in [0.25, 0.5, 0.75]:
                    interp_pos = pos1 + frac * position_gap
                    interp_val = val1 + frac * value_gap
                    
                    # 检查是否已经有接近的刻度
                    existing_positions = [s['center_y'] for s in all_scales]
                    if not any(abs(p - interp_pos) < 5 for p in existing_positions):
                        # 创建插值刻度
                        interp_box = self.create_interpolated_box(scales[i]['box'], scales[i+1]['box'], frac)
                        all_scales.append({
                            'value': interp_val,
                            'box': interp_box,
                            'center_y': interp_pos,
                            'text': f"{interp_val:.1f}",
                            'confidence': 0.3,  # 插值刻度置信度较低
                            'interpolated': True
                        })
        
        # 重新按位置排序
        all_scales.sort(key=lambda x: x['center_y'])
        return all_scales
    
    def create_interpolated_box(self, box1: List, box2: List, frac: float) -> List:
        """创建插值刻度的边界框"""
        box1_np = np.array(box1)
        box2_np = np.array(box2)
        
        # 线性插值边界框坐标
        interp_box = box1_np + frac * (box2_np - box1_np)
        return interp_box.tolist()
    
    def visualize_results(self, image_path: str, scales: List[Dict], output_path: str):
        """可视化识别结果，用红色框标出刻度值"""
        # 读取图像
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"无法读取图像: {image_path}")
            return
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 绘制所有刻度框和数值
        for scale in scales:
            box = scale['box']
            text = scale['text']
            is_interpolated = scale.get('interpolated', False)
            
            # 将边界框转换为整数坐标
            box_np = np.array(box, dtype=np.int32)
            
            # 绘制边界框
            color = (255, 0, 0) if not is_interpolated else (0, 0, 255)  # 红色框，插值用蓝色
            thickness = 2 if not is_interpolated else 1
            
            # 绘制多边形边界框
            cv2.polylines(img_rgb, [box_np], isClosed=True, color=color, thickness=thickness)
            
            # 在框上方显示文本
            top_left = tuple(box_np[0])
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            text_size = cv2.getTextSize(text, font, font_scale, 1)[0]
            
            # 计算文本位置
            text_x = top_left[0]
            text_y = top_left[1] - 5 if top_left[1] > 20 else top_left[1] + 20
            
            # 绘制文本背景
            cv2.rectangle(img_rgb, 
                         (text_x, text_y - text_size[1]), 
                         (text_x + text_size[0], text_y + 5), 
                         (255, 255, 255), 
                         -1)
            
            # 绘制文本
            cv2.putText(img_rgb, text, (text_x, text_y), 
                       font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
        
        # 保存结果图像
        output_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), output_img)
        
        # 同时显示图像
        plt.figure(figsize=(12, 8))
        plt.imshow(img_rgb)
        plt.title(f"刻度识别结果 - {Path(image_path).name}")
        plt.axis('off')
        plt.show()
    
    def process_single_image(self, image_path: Path):
        """处理单张图像"""
        print(f"正在处理: {image_path.name}")
        
        # 识别刻度
        scales = self.recognize_scales(image_path)
        print(f"识别到 {len(scales)} 个刻度值")
        
        # 显示识别结果
        for scale in scales:
            print(f"  值: {scale['value']}, 位置: {scale['center_y']:.1f}, 置信度: {scale['confidence']:.2f}")
        
        # 线性插值补全
        if len(scales) >= 2:
            all_scales = self.linear_interpolation(scales)
            print(f"插值后共 {len(all_scales)} 个刻度值")
        else:
            all_scales = scales
            print("刻度数量不足，跳过插值")
        
        # 生成输出路径
        output_path = self.output_dir / f"result_{image_path.name}"
        
        # 可视化并保存结果
        self.visualize_results(image_path, all_scales, output_path)
        
        # 保存识别结果到文本文件
        result_txt = self.output_dir / f"result_{image_path.stem}.txt"
        with open(result_txt, 'w', encoding='utf-8') as f:
            f.write(f"图像: {image_path.name}\n")
            f.write(f"识别结果:\n")
            for i, scale in enumerate(all_scales):
                marker = "[插值]" if scale.get('interpolated', False) else "[识别]"
                f.write(f"{i+1:3d}. {marker} 值: {scale['value']:8.2f}, "
                       f"位置: {scale['center_y']:8.1f}, "
                       f"置信度: {scale['confidence']:.2f}\n")
        
        return all_scales
    
    def process_all_images(self):
        """处理文件夹中的所有图像"""
        if not self.processed_dir.exists():
            print(f"错误：目录不存在 - {self.processed_dir}")
            return
        
        # 获取所有图像文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(self.processed_dir.glob(f"*{ext}"))
            image_files.extend(self.processed_dir.glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"在 {self.processed_dir} 中未找到图像文件")
            return
        
        print(f"找到 {len(image_files)} 个图像文件")
        
        # 处理每个图像
        all_results = {}
        for image_file in image_files:
            try:
                scales = self.process_single_image(image_file)
                all_results[image_file.name] = scales
                print("-" * 50)
            except Exception as e:
                print(f"处理 {image_file.name} 时出错: {str(e)}")
        
        return all_results
    
    def generate_summary_report(self, results: Dict):
        """生成总结报告"""
        report_path = self.output_dir / "识别报告.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("刻度识别与插值处理报告\n")
            f.write("=" * 50 + "\n\n")
            
            for img_name, scales in results.items():
                f.write(f"图像: {img_name}\n")
                f.write(f"总刻度数: {len(scales)}\n")
                
                recognized = [s for s in scales if not s.get('interpolated', False)]
                interpolated = [s for s in scales if s.get('interpolated', False)]
                
                f.write(f"  识别刻度: {len(recognized)} 个\n")
                f.write(f"  插值刻度: {len(interpolated)} 个\n")
                
                if len(scales) >= 2:
                    # 计算刻度间距统计
                    positions = [s['center_y'] for s in scales]
                    values = [s['value'] for s in scales]
                    
                    pos_diff = np.diff(positions)
                    val_diff = np.diff(values)
                    
                    f.write(f"  平均位置间隔: {np.mean(pos_diff):.2f} 像素\n")
                    f.write(f"  平均数值间隔: {np.mean(val_diff):.2f}\n")
                    f.write(f"  刻度值范围: {min(values):.2f} - {max(values):.2f}\n")
                
                f.write("\n")
        
        print(f"报告已保存至: {report_path}")

def main():
    """主函数"""
    print("开始刻度识别与插值处理...")
    print(f"输入目录: {Path.home() / 'Desktop' / 'processed_picture'}")
    print(f"输出目录: {Path.home() / 'Desktop' / 'Final_picture'}")
    print("-" * 50)
    
    # 初始化识别器
    recognizer = ScaleRecognition()
    
    # 处理所有图像
    results = recognizer.process_all_images()
    
    # 生成报告
    if results:
        recognizer.generate_summary_report(results)
        print(f"\n处理完成！结果保存在: {recognizer.output_dir}")
    else:
        print("没有处理任何图像")

if __name__ == "__main__":
    main()