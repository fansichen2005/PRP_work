import cv2
import numpy as np

image_path = r"C:\Users\fansi\Desktop\example1.jpg"
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError("图片读取失败")

# ===============================
# 1️⃣ 灰度化
# ===============================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ===============================
# 2️⃣ CLAHE（局部对比度增强）
# ===============================
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
enhanced = clahe.apply(gray)

# ===============================
# 3️⃣ 高斯模糊（抑制噪声）
# ===============================
blur = cv2.GaussianBlur(enhanced, (5, 5), 0)

# ===============================
# 4️⃣ 自适应阈值（二值化）
# ===============================
binary = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    5
)

# ===============================
# 5️⃣ 形态学闭运算（补全数字）
# ===============================
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
morph = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

# ===============================
# 6️⃣ 显示每一步
# ===============================
cv2.imshow("1 - Gray", gray)
cv2.imshow("2 - CLAHE", enhanced)
cv2.imshow("3 - Blur", blur)
cv2.imshow("4 - Binary", binary)
cv2.imshow("5 - Morph", morph)

cv2.waitKey(0)
cv2.destroyAllWindows()

# 可选：保存最终图
cv2.imwrite(image_path.replace(".jpg", "_preprocessed.jpg"), morph)
from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=False, lang="en")

# 用预处理后的图
ocr_result = ocr.ocr(morph)

print("OCR 结果：")
for item in ocr_result[0]:
    print(item[1][0])
