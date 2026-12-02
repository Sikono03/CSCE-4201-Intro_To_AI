# CSCE-4201-Intro_To_AI

## Part 1: Dataset & MediaPipe

Prepares the ASL clip dataset for the LSTM model: sign selection,
train/val/test split, MediaPipe landmark extraction, and a webcam demo.

### Dataset
`archive_fastzip.zip` contains 28 clips (`<SIGN>_clipN.avi`), 2 per sign,
for 14 signs: A, B, C, D, E, F, G, H, I, HELLO, NO, SORRY, THANKYOU, YES.

Split (only 2 clips per sign, so clip2 is cut in half by time):
- clip1 -> train
- clip2, first half of frames -> val
- clip2, second half of frames -> test

Each sign therefore has 1 train, 1 val and 1 test sample. This is enough
to test the pipeline, but too small to train a model that generalizes.
Val and test come from the same recording, so accuracy on them will look
better than it would on new signers.

### Setup
MediaPipe 0.10.14 needs Python 3.9-3.12 (not 3.13 or newer). It is pinned
because newer releases removed the `mp.solutions` API used here.

    python -m venv venv
    venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt

If you only have Python 3.13+, install 3.12 first (for example with
`uv python install 3.12`, then `uv venv venv --python 3.12`, then
`uv pip install -r requirements.txt`).

### Run
Run these from the project folder, in order.

1. **Prepare the dataset** (unzip, pick signs from filenames, split):

       python prep_dataset.py --zip archive_fastzip.zip

   Output: `data/raw/{train,val,test}/<SIGN>/*.avi` and `data/labels.json`

2. **Extract landmarks:**

       python extract_landmarks.py

   Output: `data/processed/{train,val,test}_X.npy` with shape (N, 30, 225)
   and `{train,val,test}_y.npy` with integer labels.
   Existing `.npy` files are reused, so delete `data/processed/` to
   force a full re-extraction.

3. **Webcam test:**

       python webcam.py                      # landmarks + 30-frame buffer
       python webcam.py --model model.keras  # live prediction (once trained)

   Click the video window, then press `r` to save a 30-frame sample to
   `data/webcam/` and `q` to quit. Use `--camera 1` if the wrong camera opens.

4. **Tests:**

       python -m pytest test.py

   All 8 tests should pass once step 2 has been run (the data-consistency
   test is skipped before then).

### Data format (for the LSTM)
- Input shape per sample: `(30, 225)` = 30 frames x (75 landmarks x xyz)
- Landmarks: 33 pose + 21 left hand + 21 right hand; missing = zeros
- Normalized: centered on shoulder midpoint, scaled by shoulder width
- Each video is resampled to exactly 30 frames
- Labels: integer index into `data/labels.json` (alphabetical sign names)
- The webcam uses the same `landmarks.py` functions, so live and
  training data match.

### Files
- `landmarks.py` - shared MediaPipe + normalization code
- `prep_dataset.py` - unzip, label from filename, train/val/test split
- `extract_landmarks.py` - videos -> `.npy` arrays
- `webcam.py` - real-time landmark extraction
- `test.py` - unit tests

### Notes
- MediaPipe prints many `W0000` warnings. They are harmless. To hide them
  in PowerShell, run `$env:GLOG_minloglevel = 2` first.