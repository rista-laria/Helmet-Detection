from ultralytics import YOLO
import cv2

# Load model .pt
model = YOLO("model/best.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera tidak bisa dibuka")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi
    results = model(frame, conf=0.4)

    # Gambar hasil
    annotated_frame = results[0].plot()

    cv2.imshow("Deteksi Helm (YOLO .pt)", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()