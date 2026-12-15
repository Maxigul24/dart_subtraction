import cv2
import numpy as np

# Throw to evaluate: ("0_empty", "1_dart"), ("1_dart", "2_darts"), or ("2_darts", "3_darts")
BEFORE, AFTER = "2_darts", "3_darts"

SIZE = 600
CX, CY, R = 300, 300, 250  # center (300, 300), outer Double radius = 250 px (= 170 mm)
SECTORS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
COLORS = {"cam1": (255, 100, 0), "cam2": (0, 220, 0), "cam3": (0, 220, 255)}

# Flat top-down board background (using cam1's empty image)
H1 = np.load("H_cam1.npy")
canvas = cv2.warpPerspective(cv2.imread("images/multi_cam/cam1_0_empty.jpg"), H1, (SIZE, SIZE))

# Collect one line equation (nx*x + ny*y = c) from each camera
A, b = [], []

for cam in ["cam1", "cam2", "cam3"]:
    H = np.load(f"H_{cam}.npy")
    img_before = cv2.imread(f"images/multi_cam/{cam}_{BEFORE}.jpg")
    img_after = cv2.imread(f"images/multi_cam/{cam}_{AFTER}.jpg")

    # 1. Subtract images and combine all contours into one point array
    blur_before = cv2.GaussianBlur(img_before, (3, 3), 0)
    blur_after = cv2.GaussianBlur(img_after, (3, 3), 0)
    diff = np.max(cv2.absdiff(blur_before, blur_after), axis=2)
    _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dart = np.vstack(contours)

    # Show step 1 (diff) and step 2 (mask) scaled for laptop screen
    cv2.imshow(f"{cam} - Step 1: diff (press key)", cv2.resize(diff, None, fx=0.55, fy=0.55))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    cv2.imshow(f"{cam} - Step 2: mask (press key)", cv2.resize(mask, None, fx=0.55, fy=0.55))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 2. Fit line in camera view and project 2 points onto the 600x600 top-down board
    vx, vy, x0, y0 = cv2.fitLine(dart, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    p1 = [x0 - vx * 100, y0 - vy * 100]
    p2 = [x0 + vx * 100, y0 + vy * 100]
    q1, q2 = cv2.perspectiveTransform(np.float32([[p1, p2]]), H)[0]

    # Show step 3 (contours + fitLine on camera image)
    cam_vis = img_after.copy()
    cv2.drawContours(cam_vis, contours, -1, (0, 255, 0), 2)
    cv2.line(cam_vis, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), COLORS[cam], 3)
    cv2.imshow(f"{cam} - Step 3: fitLine (press key)", cv2.resize(cam_vis, None, fx=0.55, fy=0.55))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 3. Build unit normal vector (nx, ny) perpendicular to line q1->q2
    dx, dy = q2 - q1
    norm = np.hypot(dx, dy)
    nx, ny = -dy / norm, dx / norm
    c = nx * q1[0] + ny * q1[1]
    A.append([nx, ny])
    b.append(c)

    # Draw this camera's projected line across the top-down board
    ux, uy = dx / norm, dy / norm
    l1 = (int(q1[0] - ux * 600), int(q1[1] - uy * 600))
    l2 = (int(q1[0] + ux * 600), int(q1[1] + uy * 600))
    cv2.line(canvas, l1, l2, COLORS[cam], 2)

    # Show step 4 (top-down board with lines added so far)
    cv2.imshow(f"{cam} - Step 4: top-down line (press key)", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# 4. Least-squares intersection of all 3 lines -> dart tip (tx, ty)
(tx, ty), _, _, _ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)

# 5. Polar coordinates -> official dartboard score (outer Double = 170 mm)
r_mm = np.hypot(tx - CX, ty - CY) / R * 170.0
angle = (np.degrees(np.arctan2(ty - CY, tx - CX)) + 90 + 9) % 360
sector = SECTORS[int(angle // 18)]

if r_mm <= 6.35:
    label, score = "DBULL", 50
elif r_mm <= 15.9:
    label, score = "BULL", 25
elif 99.0 <= r_mm <= 107.0:
    label, score = f"T{sector}", sector * 3
elif 162.0 <= r_mm <= 170.0:
    label, score = f"D{sector}", sector * 2
elif r_mm <= 170.0:
    label, score = f"S{sector}", sector
else:
    label, score = "MISS", 0

print(f"Intersection: ({tx:.1f}, {ty:.1f}) | r = {r_mm:.1f} mm | angle = {angle:.1f} deg -> {label} ({score})")

# 6. Draw intersection point + score and show result
cv2.circle(canvas, (int(tx), int(ty)), 6, (0, 0, 255), -1)
cv2.putText(canvas, f"{label} ({score})", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
cv2.imshow("3-Camera Triangulation", canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
