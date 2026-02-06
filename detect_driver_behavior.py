import cv2
from ultralytics import YOLO
from utils import alert_behavior

model = YOLO("runs/train/hasil_deddos/weights/best.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = model.names[cls_id]

        color = (0, 255, 0) if label == "fokus" else (0, 0, 255) if label == "tidur" else (0, 255, 255) if label == "mengantuk" else (255, 255, 0) if label == "tidak fokus" else (255, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} ({conf:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        alert_behavior(label)

    cv2.imshow("Driver Behavior Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
