from paddleocr import PaddleOCR

'''# 初始化
ocr = PaddleOCR(use_angle_cls=True, lang='ch')

# 测试代码
img_path = '"C:/Users/fansi/Desktop/sample_container.jpg"'  # 准备一个测试图片
result = ocr.ocr(img_path, cls=True)
for line in result:
    print(line)'''