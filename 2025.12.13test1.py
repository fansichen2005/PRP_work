import cv2
import numpy as np
from paddleocr import PaddleOCR
import re

# -----------------------------
# 1. OCR Initialization
# -----------------------------
ocr = PaddleOCR(
    use_angle_cls=True,
    lang='en',
    det_db_box_thresh=0.3,
    det_db_unclip_ratio=1.5
)

# -----------------------------
# 2. Utility Functions
# -----------------------------
def extract_numeric_scales(ocr_result):
    """
    Extract numeric scale values and their vertical center positions
    """
    scales = []

    for line in ocr_result:
        box = line[0]
        text = line[1][0]
        confidence = line[1][1]

        # Only keep numeric text
        match = re.fullmatch(r"\d+", text)
        if match:
            value = int(text)

            # Compute vertical center of bounding box
            ys = [p[1] for p in box]
            y_center = np.mean(ys)

            scales.append({
                "value": value,
                "y": y_center,
                "confidence": confidence
            })

    return scales


def find_farthest_pair(scales):
    """
    Find two scale markings that are farthest apart vertically
    """
    max_dist = 0
    pair = None

    for i in range(len(scales)):
        for j in range(i + 1, len(scales)):
            dist = abs(scales[i]["y"] - scales[j]["y"])
            if dist > max_dist:
                max_dist = dist
                pair = (scales[i], scales[j])

    return pair


def generate_linear_scale(reference_pair, step):
    """
    Generate expected scale positions assuming linear distribution
    """
    s1, s2 = reference_pair

    if s1["value"] > s2["value"]:
        s1, s2 = s2, s1

    value_range = s2["value"] - s1["value"]
    pixel_range = s2["y"] - s1["y"]

    pixel_per_unit = pixel_range / value_range

    expected = {}
    for v in range(s1["value"], s2["value"] + 1, step):
        expected_y = s1["y"] + (v - s1["value"]) * pixel_per_unit
        expected[v] = expected_y

    return expected


def compute_matching_error(detected_scales, expected_scales):
    """
    Compare detected scales with expected positions
    """
    errors = []

    for s in detected_scales:
        if s["value"] in expected_scales:
            err = abs(s["y"] - expected_scales[s["value"]])
            errors.append(err)

    return np.mean(errors) if errors else float("inf")


# -----------------------------
# 3. Main Pipeline
# -----------------------------
def recognize_container_scale(image_path, scale_step=10, error_threshold=8):
    image = cv2.imread(image_path)
    ocr_result = ocr.ocr(image, cls=True)[0]

    scales = extract_numeric_scales(ocr_result)

    if len(scales) < 2:
        return {
            "success": False,
            "reason": "Not enough scale markings detected"
        }

    reference_pair = find_farthest_pair(scales)
    expected_scales = generate_linear_scale(reference_pair, scale_step)

    error = compute_matching_error(scales, expected_scales)

    return {
        "success": error < error_threshold,
        "mean_error_px": error,
        "detected_scales": scales,
        "expected_scales": expected_scales
    }
result = recognize_container_scale(
    image_path="transparent_container.jpg",
    scale_step=10,
    error_threshold=6
)

if result["success"]:
    print("Scale recognition accepted")
else:
    print("Scale recognition rejected")

print("Mean error (px):", result["mean_error_px"])
