import cv2
import numpy as np
import re
from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang="en")

image_path = r"C:\Users\fansi\Desktop\example2.jpg"
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError("图片读取失败")

h, w = image.shape[:2]
output = image.copy()

# OCR
result = ocr.ocr(image)

if not result or not result[0]:
    raise RuntimeError("OCR 未识别到任何文本")

result = result[0]

scales = []

for item in result:

    # ===============================
    # 1️⃣ 安全解析 box
    # ===============================
    box = None
    text = None
    score = None

    # PaddleOCR 常见格式
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        # 情况：[box, (text, score)]
        if isinstance(item[0], (list, tuple)) and len(item[0]) == 4:
            box = item[0]
            text = item[1][0]
            score = item[1][1]
        else:
            continue

    elif isinstance(item, dict):
        # 情况：dict
        box = item.get("points")
        text = item.get("text") or item.get("transcription")
        score = item.get("score")

    # box 必须是 4 个点
    if box is None or len(box) != 4:
        continue

    try:
        box = np.array(box, dtype=np.float32).astype(int)
    except Exception:
        continue

    # ===============================
    # 2️⃣ 提取数字
    # ===============================
    text = str(text)
    match = re.search(r"\d+", text)
    if not match:
        continue

    value = int(match.group())
    y_center = int(np.mean(box[:, 1]))

    scales.append({
        "value": value,
        "y": y_center,
        "box": box
    })

    # ===============================
    # 3️⃣ 画 OCR 检测结果
    # ===============================
    cv2.polylines(output, [box], True, (0, 255, 0), 2)
    cv2.putText(
        output, str(value),
        (box[0][0], box[0][1] - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 255), 2
    )

if len(scales) < 2:
    raise RuntimeError("有效刻度不足 2 个")

# ===============================
# 4️⃣ 找最远的两个刻度
# ===============================
max_dist = 0
ref_a, ref_b = None, None

for i in range(len(scales)):
    for j in range(i + 1, len(scales)):
        d = abs(scales[i]["y"] - scales[j]["y"])
        if d > max_dist:
            max_dist = d
            ref_a, ref_b = scales[i], scales[j]

if ref_a["value"] > ref_b["value"]:
    ref_a, ref_b = ref_b, ref_a

# 高亮参考点
cv2.circle(output, (w // 2, ref_a["y"]), 6, (0, 0, 255), -1)
cv2.circle(output, (w // 2, ref_b["y"]), 6, (0, 0, 255), -1)

# ===============================
# 5️⃣ 线性预测刻度
# ===============================
step = 10
pixel_per_unit = (ref_b["y"] - ref_a["y"]) / (ref_b["value"] - ref_a["value"])

for v in range(ref_a["value"], ref_b["value"] + 1, step):
    y_pred = int(ref_a["y"] + (v - ref_a["value"]) * pixel_per_unit)

    cv2.line(output, (w // 2 - 40, y_pred), (w // 2 + 40, y_pred), (255, 0, 0), 2)
    cv2.putText(
        output, f"pred {v}",
        (w // 2 + 45, y_pred + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (255, 0, 0), 1
    )

# ===============================
# 6️⃣ 显示 & 保存
# ===============================
save_path = image_path.replace(".jpg", "_final_result.jpg")
cv2.imwrite(save_path, output)

cv2.imshow("Scale Detection & Prediction", output)
print("结果已保存：", save_path)
cv2.waitKey(0)
cv2.destroyAllWindows()
