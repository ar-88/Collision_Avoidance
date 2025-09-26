import cv2
import pyttsx3
import time
import threading
import numpy as np

# Initialize TTS
engine = pyttsx3.init()

def speak_warning(text):
    def speak():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=speak).start()

# Car detector
car_cascade = cv2.CascadeClassifier('cars.xml')

# Load video
cap = cv2.VideoCapture('test_video.mp4')

last_warning_time = 0
car_speeds = {}
prev_positions = {}
frame_rate = cap.get(cv2.CAP_PROP_FPS)
frame_time = 1.0 / frame_rate

font = cv2.FONT_HERSHEY_SIMPLEX

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cars = car_cascade.detectMultiScale(gray, 1.1, 3)

    danger_mode = False
    caution_mode = False
    prediction_mode = False
    current_positions = {}

    for i, (x, y, w, h) in enumerate(cars):
        area = w * h
        car_id = i
        cx, cy = x + w // 2, y + h // 2
        current_positions[car_id] = (cx, cy)

        # Speed estimation
        speed = 0
        if car_id in prev_positions:
            dx = cx - prev_positions[car_id][0]
            dy = cy - prev_positions[car_id][1]
            distance_pixels = np.sqrt(dx*2 + dy*2)
            speed = distance_pixels / frame_time
        car_speeds[car_id] = speed

        # Color mode
        if area > 15000:
            color = (0, 0, 255)
            danger_mode = True
        elif area > 8000:
            color = (0, 255, 255)
            caution_mode = True
        else:
            color = (0, 255, 0)

        label = "Speed: {:.1f}".format(speed)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 5), font, 0.5, color, 1)

        # Draw motion vector (prediction)
        if car_id in prev_positions:
            px, py = prev_positions[car_id]
            cv2.arrowedLine(frame, (px, py), (cx, cy), (255, 0, 255), 2)
            if abs(cx - px) < 15 and abs(cy - py) < 15 and speed > 40:
                prediction_mode = True

    prev_positions = current_positions

    # Tint and messages
    if danger_mode:
        frame[:, :, 2] = cv2.add(frame[:, :, 2], 50)
        message = "Danger! Car very close!"
    elif caution_mode:
        frame[:, :, 1] = cv2.add(frame[:, :, 1], 50)
        message = "Caution! Car nearby!"
    else:
        message = ""

    if prediction_mode:
        cv2.putText(frame, "PREDICTION MODE ACTIVE", (10, 40), font, 0.7, (255, 0, 255), 2)

    # Voice with cooldown
    current_time = time.time()
    if (danger_mode or caution_mode) and (current_time - last_warning_time) > 3:
        speak_warning(message + " Maintain proper distance.")
        last_warning_time = current_time

    cv2.imshow("Collision Avoidance System", frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()