# 3-Camera Dart Detection & Scoring

Automatische Dart-Erkennung und Punkteberechnung aus 3 schrägen Kameraperspektiven (~120° Abstand) mit OpenCV und NumPy.

## Wie es funktioniert
1. **Kalibrierung (`calibrate.py`):** Pro Kamera einmalig 4 Draht-Schnittpunkte am äußeren Double-Ring anklicken (`20/1`, `6/10`, `3/19`, `11/14`) → berechnet und speichert die Homographie-Matrizen `H_cam1.npy` bis `H_cam3.npy` auf eine gemeinsame `600×600`-Draufsicht.
2. **Bildsubtraktion (`triangulate.py`):** Pro Kamera `GaussianBlur` → `cv2.absdiff(vorher, nachher)` → `threshold` → Konturen des neuen Darts isolieren.
3. **Triangulation:** `cv2.fitLine` legt eine Gerade durch den Dart, `cv2.perspectiveTransform` projiziert alle 3 Geraden in die Draufsicht, `np.linalg.lstsq` berechnet ihren Schnittpunkt (= Einstichstelle).
4. **Scoring:** Polarkoordinaten `(Radius in mm, Winkel)` ab Bullseye bestimmen Ring und Sektor nach offiziellen Dartboard-Maßen (`170 mm` Double-Außenradius).

## Setup & Start
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python calibrate.py    # einmalig 4 Punkte pro Kamera klicken
python triangulate.py  # Wurf in Zeile 5 wählen und Score berechnen
```
