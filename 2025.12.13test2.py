import cv2
import re
import numpy as np
from paddleocr import PaddleOCR

# ===============================
# 1. 初始化 PaddleOCR
# ===============================
ocr = PaddleOCR(
    use_angle_cls=True,
    lang="en"
)

# ===============================
# 2. 输入你桌面图片路径（这里改！）
# ===============================
image_path = r"C:\Users\fansi\Desktop\example1.jpg"
# mac 示例：
# image_path = "/Users/yourname/Desktop/container.jpg"

# ===============================
# 3. 读取图片
# ===============================
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError("图片路径错误，请检查 image_path")

# ===============================
# 4. OCR 识别
# ===============================
# Remove unsupported `cls` kwarg: `use_angle_cls` is already set in the
# PaddleOCR constructor above. Call `ocr.ocr(image)` without `cls`.
ocr_result = ocr.ocr(image)[0]

# ===============================
# 5. 在图像上绘制识别结果
# ===============================
output = image.copy()

for item in ocr_result:
    box = item[0]

    # PaddleOCR return formats can vary by version:
    # - older: [box, (text, confidence)]
    # - some versions: [box, text]
    # - or dict/list variations. Handle them robustly.
    text_info = item[1]
    text = None
    confidence = None

    if isinstance(text_info, (list, tuple)):
        if len(text_info) >= 1:
            text = text_info[0]
        if len(text_info) >= 2:
            confidence = text_info[1]
    elif isinstance(text_info, dict):
        # common keys: 'text', 'confidence', 'score'
        text = text_info.get("text") or text_info.get("transcription")
        confidence = text_info.get("confidence") or text_info.get("score")
    else:
        # fallback if it's a plain string
        text = text_info

    if text is None:
        continue

    text = str(text).strip()

    # 只标注数字刻度
    if not re.fullmatch(r"\d+", text):
        continue

    box = np.array(box).astype(int)

    # 画检测框
    cv2.polylines(
        output,
        [box],
        isClosed=True,
        color=(0, 255, 0),
        thickness=2
    )

    # 文本位置（左上角）
    x, y = box[0]

    cv2.putText(
        output,
        text,
        (x, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

# ===============================
# 6. 显示 & 保存结果
# ===============================
cv2.imshow("PaddleOCR Scale Recognition", output)

save_path = image_path.replace(".jpg", "_ocr_result.jpg")
cv2.imwrite(save_path, output)

print("结果已保存至：", save_path)

cv2.waitKey(0)
cv2.destroyAllWindows()
