# Hand Gesture Volume Control

Control your computer's volume with your hand. The webcam tracks your thumb and
index finger in real time. Spread them apart to raise the volume, bring them
together to lower it.

## Features
- Real-time hand tracking using your webcam
- Volume up and volume down from the distance between two fingers
- On-screen status and a bar showing finger distance
- Adjustable sensitivity settings at the top of `main.py`

## How it works
1. OpenCV reads each frame from the webcam.
2. MediaPipe finds 21 landmarks on the hand.
3. The program measures the distance between the thumb tip and index fingertip.
4. PyAutoGUI presses the volume up or volume down key depending on that distance.

## Built with
Python, OpenCV, MediaPipe, PyAutoGUI

## How to run
```bash
pip install -r requirements.txt
python main.py
```
Press **Q** to quit.

## Demo
<video controls src="Screen Recording 2026-12-03 145516.mp4" title="Title"></video>
## Future improvements
- Mute with a fist gesture
- Pause and play gestures
- Smoother volume control by reading the real system volume
