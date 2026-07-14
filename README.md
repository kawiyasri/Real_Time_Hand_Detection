# Real-Time Hand Detection using OpenCV & Python

A lightweight Python application that detects hands in real time from a webcam feed using OpenCV's Haar Cascade Classifier. Detected hands are highlighted with bounding boxes in a live video window.

## Features

- Real-time hand detection using your webcam
- Uses OpenCV's Haar Cascade Classifier (`haarcascade_hand.xml`)
- Draws bounding boxes around detected hands
- Simple, single-file implementation — easy to read and modify
- Includes additional pretrained Haar cascades (face, eye, smile, body, etc.) for experimentation

## Demo

The application opens your default webcam and draws a blue rectangle around any detected hand region in real time.

## Project Structure

```
├── main.py                  # Main application script
├── Haarcascade/              # Pretrained Haar cascade XML files
│   ├── haarcascade_hand.xml  # Cascade used for hand detection
│   ├── haarcascade_frontalface_default.xml
│   ├── haarcascade_eye.xml
│   └── ...                   # Other bundled cascades
└── README.md
```

## Requirements

- Python 3.8 or higher
- A working webcam

### Dependencies

- [opencv-python](https://pypi.org/project/opencv-python/)

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```

2. **(Recommended) Create a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install opencv-python
   ```

## Usage

Run the script from the project's root directory:

```bash
python main.py
```

- A window will open showing your webcam feed with detected hands outlined in blue.
- Press **Esc** to quit the application.

### Using a video file instead of a webcam

Open `main.py` and replace this line:

```python
cap = cv2.VideoCapture(0)
```

with:

```python
cap = cv2.VideoCapture('path/to/your/video.mp4')
```

## How It Works

1. Loads the `haarcascade_hand.xml` classifier.
2. Captures frames continuously from the webcam.
3. Converts each frame to grayscale (Haar cascades operate on grayscale intensity patterns).
4. Runs `detectMultiScale()` on the frame with the following parameters:
   - `scaleFactor=1.15` — controls how much the image size is reduced at each detection scale.
   - `minNeighbors=10` — number of overlapping detections required to confirm a hand (higher values reduce false positives).
   - `minSize=(150, 150)` — minimum object size to detect, filtering out small/noisy detections.
5. Draws a rectangle around each detected hand region.
6. Displays the annotated frame in a live window until **Esc** is pressed.

## Known Limitations

- **Path dependency**: The script loads `haarcascade_hand.xml` using a relative path. Run it from the project root, or update the path in `main.py` to `Haarcascade/haarcascade_hand.xml` if you encounter a file-not-found error.
- **Detection accuracy**: Haar cascades for hands are less robust than modern deep-learning-based solutions (e.g., MediaPipe Hands, YOLO). Expect occasional false positives/negatives, especially with cluttered backgrounds or varying hand poses.
- **Lighting sensitivity**: Performance may degrade in poor or uneven lighting conditions.

## Possible Improvements

- Replace the Haar cascade with a more robust solution such as [MediaPipe Hands](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) for improved accuracy and hand landmark tracking.
- Add FPS counter to monitor performance.
- Add gesture recognition on top of hand detection.
- Support multiple hand tracking with unique IDs.
