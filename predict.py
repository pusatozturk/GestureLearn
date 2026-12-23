import joblib
import numpy as np
import pandas as pd
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


model = joblib.load("models/gesture_model.joblib")

labels = {0: "FIST", 1: "OPEN", 2: "PEACE"}

print("Model loaded from models/gesture_model.joblib")

base_options = python.BaseOptions(
    model_asset_path="models/hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

while True:
    ret ,frame = cap.read()

    if not ret:
        break
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp = time.monotonic_ns() // 1_000_000

    result = detector.detect_for_video(mp_image, timestamp)
    if(result.hand_landmarks):
        height, width, _ = frame.shape
        points = []
        features = []
        wrist = result.hand_landmarks[0][0]

        for landmark in result.hand_landmarks[0]:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            points.append((x, y))
            
            features.extend([landmark.x - wrist.x, landmark.y - wrist.y, landmark.z - wrist.z])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        for start, end in connections:
            cv2.line(frame, points[start], points[end], (255, 0, 0), 2)

        max_value = max(abs(value) for value in features)
        if max_value > 0:
            features = [value / max_value for value in features]

        input_data = pd.DataFrame([features])
        prediction = model.predict(input_data)[0]
        confidence = model.predict_proba(input_data).max()
        if confidence < 0.7:
            gesture = "UNKNOWN"
        else:
            gesture = f"{labels[prediction]} ({confidence:.2f})"   
             

        cv2.putText(frame, f"Gesture: {gesture}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)    





        
    cv2.imshow("GestureLearn - Prediction", frame)

    if(cv2.waitKey(1) & 0xFF == ord('q')):
        break


cap.release()
cv2.destroyAllWindows()
detector.close()

