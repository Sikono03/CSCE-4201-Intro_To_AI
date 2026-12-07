# CSCE 4201 · AI-Based ASL Recognition

A real-time ASL desktop app for supported letters, words, and paused sequences. The Qt dashboard shows a webcam or replay preview, hand landmarks, confidence scores, and editable glosses that can be finalized into a sentence.

![Qt ASL Recognition dashboard with camera, confidence, gloss, and sentence panels](results/unified/studio.png)

## Quick start

Use **64-bit Python 3.12**. The requirements files pin MediaPipe, OpenCV, TensorFlow/Keras, PySide6, and the test tools. The dashboard and webcam were verified on an **Apple M2 MacBook Air with Python 3.12.13**. The Windows instructions target x64 PowerShell. Windows dashboard and camera compatibility remain untested.

### macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-gui.txt
```

### Windows (PowerShell)

Install the [Microsoft Visual C++ Redistributable required by TensorFlow on Windows](https://www.tensorflow.org/install/pip#software-requirements).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-gui.txt
```

### Model checkpoints

The repository includes the original [14-label checkpoint](model.keras) and [label map](model.labels.json). Check it with `python webcam.py --preset original --check-model`.

For the full **22-word and 24-letter dashboard**, prepare the research checkpoints locally in `data/research/`. Follow the [five-word BiLSTM guide](docs/demo_guide.md#reproduce-the-five-class-checkpoint), the [17-word LSTM guide](docs/expanded_recognition.md#reproduce-the-expanded-run), and the [desktop setup](docs/unified_recognition.md#reproduce-the-model-and-router). Then reproduce the [pause-first and domain-adapted profiles](docs/paused_recognition.md#reproduce-the-pause-first-experiment) and the [latest alphabet and motion profile](docs/recognition_precision.md#reproduction). Follow the dataset terms linked in those guides.

### Launch and use the dashboard

```bash
python app.py
```

1. Click **Start camera**. If access is blocked, open **Privacy & Security → Camera** in system settings. On macOS, allow the terminal or IDE that launches the app. On Windows, allow desktop apps to access the camera. [macOS camera help](https://support.apple.com/en-us/102437) · [Windows camera help](https://learn.microsoft.com/en-us/windows/apps/develop/camera/camera-privacy-setting).
2. Keep your upper body and hands in view. Lower your hands between signs and wait for each gloss to appear. **Landmarks** starts enabled. **Manual confirmation** lets you review a candidate before accepting it.
3. Review the draft and click **Finalize** to construct a sentence. **Replay video** uses the same recognition pipeline on a local recording. See the [demo guide](docs/demo_guide.md#desktop-demo).

### Run the tests

#### macOS

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q test.py tests
```

#### Windows (PowerShell)

```powershell
python -m pytest -q test.py tests
```

**90 tests passed on macOS.**

## Bahar Ozer · Recognition and dashboard

Developed and evaluated the LSTM and BiLSTM models, unified letter and word recognition, pause-based sequence handling, and the Qt webcam dashboard. Prepared the dashboard’s NLP handoff for Colton’s refiner.

The full profile covers **22 ASL word signs** and **24 experimental static letters** (A–I and K–Y). J and Z need motion data. Accuracy varies by signer and capture conditions, and continuous translation remains unverified.

| Experiment | Key result |
| --- | --- |
| [Original 14-label LSTM](docs/bahar_lstm_evaluation_report.md) | 5/13 correct (38.46%) on the original held-out recordings |
| [Five-word BiLSTM](docs/signer_disjoint_experiment.md#frozen-held-out-test) | 56/59 correct (94.92%) across 11 held-out signers |
| [17-word LSTM](docs/expanded_recognition.md#held-out-recognition-results) | 173/208 correct (83.17%) on usable held-out clips |
| [Domain-adapted pause-first model](docs/paused_recognition.md#domain-adaptation-results) | 24/41 isolated signs and 8/21 exact assembled paused sequences on the PopSign holdout |
| [Updated alphabet routing](docs/recognition_precision.md#validation-and-test-results) | 16/46 exact static letters on fresh ASLLVD video |

## Colton Moore · NLP and text refinement

Converts recognized glosses to English with a rule-based converter and a fine-tuned T5 model, checks that the model kept the meaning of the signs, and compares the two. Full write-up: [NLP and text refinement](docs/nlp_refinement.md).

```bash
python -m pip install -r requirements-nlp.txt
python -m asl_nlp.train                       # one-time T5 fine-tuning, about 25 minutes on CPU
python app.py --refiner asl_nlp:refine        # dashboard with the refiner
python -m asl_nlp ME WANT1 WATER              # signs, rule-based and T5 sentences side by side
python -m pytest -q tests/test_nlp_refinement.py
```

Without the T5 checkpoint the refiner still runs and shows rule-based sentences.

For an offline macOS rehearsal, launch Colton’s refiner with T5 disabled.

```bash
ASL_NLP_T5=off python app.py --refiner asl_nlp:refine
```

In a checkout with the local demo set, choose **Replay video**, open
`data/research/nlp_demo/sequences/me-want-water.mp4`, then click **Finalize**.
The recognizer emits `ME WANT1 WATER`, and the refiner displays “I want water.”

| System | Test sentences matching a reference (169) | Unseen words (30) |
| --- | --- | --- |
| Rule-based converter | 151 (89.3%) | 13 |
| T5, pretrained only | 64 (37.9%) | 2 |
| T5, fine-tuned | 147 (87.0%) | 21 |
| Combined output shown in the dashboard | 161 (95.3%) | 23 |

On the 97 recorded recognizer streams, the refiner produces the intended sentence for 28, up from 15 with the built-in grammar. [Results](docs/nlp_refinement.md#evaluation).

## Sikono Williams Shonibare · Dataset and MediaPipe

Prepares the ASL clip dataset for the LSTM model, including sign selection,
train/val/test splitting, MediaPipe landmark extraction, and a webcam demo.

### Dataset
`archive_fastzip.zip` contains 28 named clips (`<SIGN>_clipN.avi`), 2 per sign,
for 14 signs: A, B, C, D, E, F, G, H, I, HELLO, NO, SORRY, THANKYOU, YES.

With two clips per sign, the workflow splits clip 2 by time.

- clip1 -> train
- clip2, first half of frames -> val
- clip2, second half of frames -> test

Each sign therefore has 1 train, 1 val and 1 test sample. This is enough
to test the pipeline, but too small to train a model that generalizes.
Val and test come from the same recording, so accuracy on them will look
better than it would on new signers.

### Setup
Follow [Quick start](#quick-start). The extractor uses `mp.solutions`.

### Run
Run these from the project folder, in order.

1. Unzip the dataset, pick signs from filenames, and split the clips.

       python prep_dataset.py --zip archive_fastzip.zip

   This writes `data/raw/{train,val,test}/<SIGN>/*.avi` and `data/labels.json`.

2. Extract landmarks.

       python extract_landmarks.py

   This writes `data/processed/{train,val,test}_X.npy` with shape (N, 30, 225)
   and `{train,val,test}_y.npy` with integer labels.
   Existing `.npy` files are reused. Choose a fresh `--out` directory for a full re-extraction.

3. Test the webcam.

       python webcam.py                      # landmarks + 30-frame buffer
       python webcam.py --model model.keras  # live prediction (once trained)

   Click the video window, then press `r` to save a 30-frame sample to
   `data/webcam/` and `q` to quit. Use `--camera 1` if the wrong camera opens.

4. Run the dataset tests.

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
