"""
Hand Gesture Volume Control (works with newer MediaPipe versions)
Move your thumb and index finger apart or together in front of the webcam
to raise or lower the system volume. Press Q to quit.
"""

import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------- Settings you can change ----------
MIN_DISTANCE = 40      # fingers this close (or closer) = volume down
MAX_DISTANCE = 180     # fingers this far (or more) = volume up
DOWN_ZONE = 70         # distance below this lowers the volume
UP_ZONE = 150          # distance above this raises the volume
COOLDOWN = 0.12        # seconds between key presses (stops it going too fast)
# ---------------------------------------------

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Pairs of landmark numbers that are joined by a line on the hand
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Download the hand model once, if it is not already in this folder
if not os.path.exists(MODEL_PATH):
    print("Downloading the hand model (one time only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as error:
        print("Could not download the model:", error)
        print("Download it manually from:")
        print(MODEL_URL)
        print("and save it in this folder as hand_landmarker.task")
        raise SystemExit(1)

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
)
detector = vision.HandLandmarker.create_from_options(options)

pyautogui.PAUSE = 0    # no built-in delay, we use our own cooldown

cam = cv2.VideoCapture(0)
start_time = time.time()
last_timestamp = -1
last_press = 0.0

while True:
    ok, frame = cam.read()
    if not ok:
        print("Could not read from the webcam.")
        break

    frame = cv2.flip(frame, 1)          # mirror view, feels natural
    h, w, _ = frame.shape

    # Give the frame to MediaPipe (timestamps must always increase)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = int((time.time() - start_time) * 1000)
    if timestamp <= last_timestamp:
        timestamp = last_timestamp + 1
    last_timestamp = timestamp
    result = detector.detect_for_video(mp_image, timestamp)

    status = "No hand"

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]

        # Draw the hand: lines first, then dots
        points = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
        for point in points:
            cv2.circle(frame, point, 4, (0, 0, 255), -1)

        # Landmark 4 = thumb tip, landmark 8 = index finger tip
        x1, y1 = points[4]
        x2, y2 = points[8]

        # Distance between the two fingertips
        distance = math.hypot(x2 - x1, y2 - y1)

        cv2.circle(frame, (x1, y1), 10, (255, 0, 255), -1)
        cv2.circle(frame, (x2, y2), 10, (255, 0, 255), -1)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # Decide what to do
        now = time.time()
        if distance > UP_ZONE:
            status = "VOLUME UP"
            if now - last_press > COOLDOWN:
                pyautogui.press("volumeup")
                last_press = now
        elif distance < DOWN_ZONE:
            status = "VOLUME DOWN"
            if now - last_press > COOLDOWN:
                pyautogui.press("volumedown")
                last_press = now
        else:
            status = "HOLD"

        # Draw a bar showing how far apart the fingers are (0 to 100 percent)
        percent = (distance - MIN_DISTANCE) / (MAX_DISTANCE - MIN_DISTANCE) * 100
        percent = max(0, min(100, percent))
        bar_top = 100 + int(250 * (1 - percent / 100))
        cv2.rectangle(frame, (30, 100), (65, 350), (255, 255, 255), 2)
        cv2.rectangle(frame, (30, bar_top), (65, 350), (0, 255, 0), -1)
        cv2.putText(frame, f"{int(percent)}%", (20, 385),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, status, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Volume Control", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()
