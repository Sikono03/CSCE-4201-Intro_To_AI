# CSCE-4201-Intro_To_AI
# Part 1: Dataset & MediaPipe

Prepares WLASL data for the LSTM model: sign selection, train/val/test split,
MediaPipe landmark extraction, and a webcam demo.

## Setup
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt
(MediaPipe is pinned to 0.10.14 because newer releases removed the `mp.solutions` API used here. Use Python 3.9-3.12.)

## Run
1. **Select signs + split videos** (uses WLASL's own train/val/test split):

       python prepare_dataset.py --zip WLASL.zip --n-signs 15
   Or pick signs yourself: `--glosses hello thanks help ...`
   Output: `data/raw/<split>/<sign>/*.mp4`, `data/labels.json`

2. **Extract landmarks:**

       python extract_landmarks.py
   Output: `data/processed/{train,val,test}_X.npy` (N, 30, 225) and `_y.npy`

3. **Webcam test:**

       python webcam_demo.py                      # landmarks + buffer
       python webcam_demo.py --model model.keras  # live prediction (once trained)
   Press `r` to record a sample, `q` to quit.

4. **Tests:** `pytest tests/`

## Data format (for the LSTM)
- Input shape per sample: `(30, 225)` = 30 frames x (75 landmarks x xyz)
- Landmarks: 33 pose + 21 left hand + 21 right hand; missing = zeros
- Normalized: centered on shoulder midpoint, scaled by shoulder width
- Labels: integer index into `data/labels.json`
- Webcam uses the same `landmarks.py` functions, so live and training data match.