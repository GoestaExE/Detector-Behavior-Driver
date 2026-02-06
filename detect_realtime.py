import cv2
from ultralytics import YOLO
import time

# Load model terlatih
model = YOLO("weights/best.pt")

# Open kamera
cap = cv2.VideoCapture(0)

# Kelas (disesuaikan dari dataset Anda)
classes = ['fokus', 'mengantuk', 'main_hp', 'merokok', 'tidur']

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi
    results = model(frame)[0]

    # Visualisasi hasil
    annotated_frame = results.plot()
    cv2.imshow("Driver Behavior Detection", annotated_frame)

    # Deteksi dan peringatan
    for r in results.boxes.data.tolist():
        x1, y1, x2, y2, conf, cls_id = r
        label = classes[int(cls_id)]
        print(f"Deteksi: {label} dengan confidence: {conf:.2f}")
        if label == "mengantuk" and conf > 0.6:
            print("⚠️ PERINGATAN: PENGEMUDI MENGANTUK!")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
