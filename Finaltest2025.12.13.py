# ===============================
# 刻度线检测（主方案）
# ===============================
edges = cv2.Canny(morph, 50, 150)

lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=80,
    minLineLength=40,
    maxLineGap=5
)

scale_lines = []

if lines is not None:
    for l in lines:
        x1, y1, x2, y2 = l[0]

        # 筛选“短 + 水平”的线段
        if abs(y1 - y2) < 4 and abs(x2 - x1) < w * 0.4:
            y = (y1 + y2) // 2
            scale_lines.append(y)
            cv2.line(vis, (x1, y1), (x2, y2), (255, 255, 0), 2)

scale_lines = sorted(scale_lines)

print(f"检测到刻度线数量: {len(scale_lines)}")
if len(scale_lines) >= 2:
    step_pixels = np.median(np.diff(scale_lines))

    for i, y in enumerate(scale_lines):
        cv2.putText(
            vis,
            f"#{i}",
            (20, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            1
        )
else:
    print("刻度线数量不足，无法建模")
