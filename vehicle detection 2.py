import cv2
import torch
import numpy as np
import winsound
import threading
model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True)
model.eval()
cap = cv2.VideoCapture(2)   

vehicle_classes = ['car', 'truck', 'bus', 'motorbike']

print("[INFO] DroidCam Vehicle Detection Started... Press 'q' to quit.")

def play_alarm():
    threading.Thread(
        target=lambda: winsound.PlaySound("alarm_bell.wav", winsound.SND_FILENAME),
        daemon=True
    ).start()

vehicle_in_frame = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] No frame received from DroidCam.")
        break

    results = model(frame)
    detections = results.xyxy[0]

    vehicle_detected = False
    vehicle_boxes = []

    for *xyxy, conf, cls in detections:
        label = model.names[int(cls)]
        if label in vehicle_classes:
            vehicle_detected = True
            vehicle_boxes.append((xyxy, label))

    if vehicle_detected and not vehicle_in_frame:
        play_alarm()
        vehicle_in_frame = True
    elif not vehicle_detected:
        vehicle_in_frame = False

    color_frame = frame.copy()

    if vehicle_detected:
        cv2.putText(color_frame, "VEHICLE DETECTED!", (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    else:
        cv2.putText(color_frame, "NO VEHICLE", (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)

    for (xyxy, label) in vehicle_boxes:
        x1, y1, x2, y2 = map(int, xyxy)
        cv2.rectangle(color_frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(color_frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Vehicle Detection with DroidCam", color_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()