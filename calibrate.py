import cv2
import numpy as np

# Common 600x600 top-down board: center (300, 300), outer Double radius = 250 px (= 170 mm)
SIZE = 600
CX, CY, R = 300, 300, 250
LABELS = ["20/1", "6/10", "3/19", "11/14"]
DST_ANGLES = np.radians([-81, 9, 99, 189])
DST_PTS = np.float32([[CX + R * np.cos(a), CY + R * np.sin(a)] for a in DST_ANGLES])

SCALE = 0.80  # scale preview down

for cam in ["cam1", "cam2", "cam3"]:
    img = cv2.imread(f"images/multi_cam/{cam}_0_empty.jpg")
    clicked = []
    preview = cv2.resize(img, None, fx=SCALE, fy=SCALE)
    win = f"{cam}: Click 20/1, 6/10, 3/19, 11/14 (outer Double wire)"

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append([x / SCALE, y / SCALE])  # map back to full-res coordinates
            cv2.circle(preview, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(preview, LABELS[len(clicked) - 1], (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow(win, preview)

    cv2.imshow(win, preview)
    cv2.setMouseCallback(win, on_click)
    while len(clicked) < 4:
        if cv2.waitKey(20) == 27:  # ESC to cancel
            raise SystemExit
    cv2.destroyWindow(win)

    # Compute and save homography matrix H
    H = cv2.getPerspectiveTransform(np.float32(clicked), DST_PTS)
    np.save(f"H_{cam}.npy", H)
    print(f"Saved H_{cam}.npy")

    # Quick visual check: warped board should match the green reference circle
    warped = cv2.warpPerspective(img, H, (SIZE, SIZE))
    cv2.circle(warped, (CX, CY), R, (0, 255, 0), 2)
    cv2.circle(warped, (CX, CY), 4, (0, 0, 255), -1)
    cv2.imshow(f"{cam} check (press any key)", warped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
