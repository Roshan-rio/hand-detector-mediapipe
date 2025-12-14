# Hand Project — MediaPipe Hand Detector

Simple demo that uses MediaPipe and OpenCV to detect hands and draw bounding boxes/landmarks from webcam.

## Setup (Windows)

1. Create & activate venv:
   python -m venv venv
   .\venv\Scripts\Activate.ps1

2. Install dependencies:
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt

3. Run:
   python mediapipe_hand_detector.py

## Notes
- Press ESC to quit.
- If camera doesn't open, try changing cv2.VideoCapture(0) to another index.
- Keep your virtual environment out of git by ignoring `venv/`.

## License
MIT (or choose your preferred license)