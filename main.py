import csv
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time


base_options = python.BaseOptions(
    model_asset_path="models/hand_landmarker.task"
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.VIDEO
)

detector = vision.HandLandmarker.create_from_options(options)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]
cap = cv2.VideoCapture(0)

os.makedirs("data", exist_ok=True)
csv_file = open("data/gestures.csv", "a", newline="")
writer = csv.writer(csv_file)

current_label = None
last_saved = 0
save_interval = 0.2
sample_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb_frame)
    timestamp = time.monotonic_ns() // 1_000_000


    result = detector.detect_for_video(mp_image, timestamp)

    if result.hand_landmarks:
        height, width, _ = frame.shape
        points = []
        features = []
        wrist = result.hand_landmarks[0][0]

        for landmark in result.hand_landmarks[0]:
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))
            features.extend([landmark.x - wrist.x,landmark.y - wrist.y,landmark.z - wrist.z])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
        max_value = max(abs(value) for value in features)

        if max_value > 0:
            features = [value / max_value for value in features]

        for start, end in connections:
            cv2.line(
                frame,
                points[start],
                points[end],
                (255, 255, 255),
                2
            )

    if current_label is None:
        status = "Label: - | 0/1/2: start, s: stop, q: quit"
        color = (0, 0, 255)
    else:
        status = f"Label: {current_label} | Sample: {sample_count}/200"
        color = (0, 255, 0)

    if not result.hand_landmarks:
        status += " | No hand"

    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow("GestureLearn", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key in (ord("0"), ord("1"), ord("2")):
        current_label = int(chr(key))
        sample_count = 0
        print(f"Label {current_label} selected, collection started.")

    elif key == ord("s"):
        current_label = None
        print("Collection stopped.")

    if result.hand_landmarks and current_label is not None:
        now = time.monotonic()

        if now - last_saved >= save_interval:
            writer.writerow(features + [current_label])
            csv_file.flush()

            last_saved = now
            sample_count += 1

            print(f"Label: {current_label} | Sample: {sample_count}/200")

            if sample_count >= 200:
                current_label = None
                print("Collection completed!")

cap.release()
cv2.destroyAllWindows()
csv_file.close()
detector.close()