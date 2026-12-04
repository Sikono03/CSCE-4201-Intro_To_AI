# Automatic ASL recognition desktop application

The desktop now has a pause-first backend. The comparison below preserves the original Qt experiment. See the [recognition reliability follow-up](paused_recognition.md) for the new decoder, replay results, and fresh PopSign evaluation.

## Run the application

From the checkout, activate the existing Python 3.12 environment and install the Qt Widgets runtime once. On another machine, use the [base environment and artifact setup](#reproduce-the-model-and-router).

```bash
source .venv/bin/activate
python -m pip install -r requirements-gui.txt
python app.py
```

Click **Start camera**. If access is denied, open **System Settings → Privacy & Security → Camera**, enable the app hosting your Python process, reopen it if prompted, and retry. **Stop** releases capture. **Replay video** runs a local recording through the same worker as the webcam. You can also start a replay with `python app.py --video /path/to/recording.mp4`. [Apple camera permissions](https://support.apple.com/en-us/102437).

- **Read the result.** The current sign and routing confidence are beside the video. Raw tokens remain in their original order. The letters-and-words panel joins consecutive letters into spelling groups. Use **Space** to separate spelled words.
- **Review acceptance.** Pause with hands out of view to separate signs and intentionally repeat a token. Turn on **Manual confirmation** to accept stable candidates with **Confirm**. **Undo** and **Clear** edit the draft without changing the camera settings.
- **Finalize.** Click **Finalize** or press Return after checking the raw sequence. The basic local grammar leaves English blank when the accepted glosses do not support a clause. **Copy** takes the finalized text or the current spelling and words. The optional **Speak** button uses macOS's `say` when installed.
- **Inspect coverage.** **Supported signs** opens the model vocabulary. **Landmarks** displays MediaPipe points on demand. Original OpenCV presets remain available for comparison and debugging.

After startup the Qt main thread updates widgets and paints the latest available preview. A worker owns the camera, MediaPipe tracker, and model inference. The preview mailbox replaces stale images while accepted tokens are delivered in order. The 640-pixel inference input and up-to-1280-pixel preview have separate resolution limits. Finalizing runs the refiner on a separate thread and discards its result if the draft changed while it ran. [Desktop preview](../results/unified/studio.png) · [Architecture diagram](../results/unified/routing_pipeline.svg).

The optional English interface is `python app.py --refiner colton_module:refine`. The function receives a copy of the ordered gloss and spelling groups. The existing adapter normalizes lexical ME at the beginning of a sequence to I and WANT1 to WANT. A standalone alphabet I stays a spelling result. Mixed drafts containing the isolated letter I retain their raw text in cases where a refiner could mistake it for the pronoun. The local fallback uses the existing small rule grammar and keeps raw tokens if an external call fails or drops explicit negation.

## Coverage and architecture

| Kind | Checkpoints available | Class codes |
|---|---|---|
| Letters | Original course alphabet output slice | A, B, C, D, E, F, G, H, I |
| Expanded words | ASL Citizen hand-motion LSTM | GO, HELP, HOME, HUNGRY, LIKE, LOVE, ME, NEED, NOT, NOTUNDERSTAND, PLEASE, SCHOOL, THIRSTY, UNDERSTAND, WANT1, WATER, YOU |
| Original five words | ASL Citizen hand-motion BiLSTM | HELLO, NO, SORRY, THANKYOU, YES |

The application exposes 31 codes across its three specialists. For letters, the course checkpoint availability and C replay establish prototype coverage. A new signer-independent alphabet test was unavailable. J–Z and the remaining target expressions remain outside this release. The new joint candidate used the same 31 labels and the same available training evidence. It had 24,151 parameters and trained on 319 isolated word clips and nine retained letter recordings, with inverse-frequency class weighting and three training-only augmentations per example. Its selected epoch was 39, with 89.41% accuracy on the 85 existing word-validation clips. There were no independent letter-validation clips for selecting that checkpoint.

**Automatic routing.** Each specialist has a small logistic reliability model fitted on development data. It uses the expert's score and class margin plus hand presence, wrist displacement, handshape change, and bimanual visibility. Letter proposals must satisfy a one-hand geometric stillness gate. Strong expert disagreement or weak evidence leads to abstention. The displayed confidence is an operational routing score. The training fit combined official ASL Citizen validation and unknown-gloss development clips, the original nine letter training clips, and timed segments from the new Épée development actors. Using the old letter training clips to fit the stillness/routing component gives optimistic evidence for letters.

**Temporal acceptance.** The stream evaluates overlapping windows, bridges short tracking gaps, and can cap acceptance at one token per separated segment. Validation favored a 26-frame window, checks every six visible frames, two agreeing proposals, a routing cutoff of 0.50, and no within-segment switching for the hybrid. The automatic desktop path therefore relies on pauses. A repeat can be accepted after the next neutral interval. Manual confirmation is available for ambiguous timing and editing.

## Architecture comparison on a fresh benchmark

Épée v0.4 contributed 23 development streams from three source signers and 24 final streams from three different source signers. The previous four-stream pilot's signers were excluded. The selection uses publisher text and sign-code metadata and separates repeated prompt text across groups. The test included 57 annotated instances of supported lexical codes and 117 annotations outside the vocabulary. The paused variant inserts neutral frames between the publisher's timed spans. The uncut variant preserves the natural frame stream. Both comparisons use the same recordings, reference labels, and coordinate conversion. Neither checks new letter signers. The source's selected body landmarks differ from full live Holistic input. [Épée data and license](https://huggingface.co/datasets/CLERC-DATA/epee).

Both candidates tuned the same cutoff, rolling window, evidence agreement, and transition grid on development clips. The hybrid had 94.57% mean development WER across the two sequence protocols, versus 97.83% for the joint model. The application selection was frozen before opening the new test data.

| Metric on the fresh test | Hybrid | Joint |
|---|---:|---:|
| Correct supported signs with publisher boundaries | 7/57 (12.28%) | 3/57 (5.26%) |
| Rejected out-of-vocabulary spans | 107/117 | 105/117 |
| Exact supported-token sequence, uncut | 0/24 | 0/24 |
| Word error rate, uncut | 91.23% | 91.23% |
| Exact supported-token sequence, assembled pauses | 0/24 | 0/24 |
| Word error rate, assembled pauses | 91.23% | 91.23% |
| M2 median model-and-routing time per window | 91.4 ms | 31.4 ms |

The hybrid's uncut errors included 46 deletions and six substitutions across 57 target tokens. No sequence was accepted exactly. A behavior-preserving early filter reduced inference on windows that cannot produce a letter or contain too little hand evidence. A verification run kept the same decisions and counts and measured 91.4 ms median and 121.3 ms p95 in the hybrid, excluding capture and MediaPipe. The archived initial run records its original timings. The earlier 83.17% isolated-word and 15/97 paused sequence results are separate experiments on ASL Citizen. The new test does not demonstrate a sentence accuracy improvement across those protocols. [Full benchmark and outcomes](../results/unified/benchmark.json) · [Inference verification](../results/unified/inference_verification.json) · [Held-out comparison chart](../results/unified/heldout_comparison.svg).

The desktop launch and capture worker read a 1920 × 1080 physical camera frame and released the camera with **Stop**. A local legacy replay recognized C and produced the spelling result C. On the joined YOU HUNGRY development replay, the desktop hybrid accepted YOU and missed HUNGRY. The former expanded OpenCV preset still has its verified “You are hungry.” replay. The desktop grammar was also checked with a deterministic GUI interaction test. These checks exercise app behavior and do not replace the fresh benchmark.

## Reproduce the model and router

Bahar's local checkout already contains all required artifacts. On another checkout, first follow the [base installation](../README.md#install), [five-class model setup](demo_guide.md#reproduce-the-five-class-checkpoint), and [17-class data and model setup](expanded_recognition.md#reproduce-the-expanded-run). Prepare the course train/test landmark cache with `python dataset.py prepare` if needed. The unified commands preserve existing outputs and require absent output paths for new training runs.

```bash
python -m pip install -r requirements-gui.txt
python unified_data.py
python unified_train.py
python unified_benchmark.py freeze
python unified_benchmark.py evaluate --report data/research/unified_reproduced.json
python app.py
```

The model files remain machine-local. The route records checkpoint hashes and refuses mismatched checkpoints. Research videos, metadata, and weights remain under `data/research/`. The commit includes aggregate outputs, code, and figures. [ASL Citizen research terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/).

The full suite passed 73 tests on the M2, including all 63 previous tests. Run it with `QT_QPA_PLATFORM=offscreen python -m pytest -q test.py tests`.

## Alphabet and vocabulary evidence gap

ASL-HG publishes 36,000 static images from ten volunteers under CC BY 4.0. Its published split description did not establish a usable signer-to-file manifest in the file index accessible for this run. Static captures also cannot evaluate J or Z trajectories. The Surrey/Exeter alphabet archive lists five signer groups for 24 static letters. In the earlier check, a bounded request received 1.8 MB in 30 seconds before timing out, and the mirror reported an unknown license. Studio Galt provides CC0 motion captures that could supply rendering or augmentation research. Its retargeted clips do not establish a real-camera, independent multi-signer alphabet cohort. We did not add or claim classes from these sources. [ASL-HG release](https://data.mendeley.com/datasets/j4y5w2c8w9/1) · [Surrey/Exeter archive](https://empslocal.ex.ac.uk/people/staff/np331/index.php?section=FingerSpellingDataset) · [Studio Galt catalog](https://huggingface.co/datasets/StudioGaltMocap/sign-language-mocap-archive).

## Presentation notes

| Topic | Evidence to show |
|---|---|
| Desktop workflow | Show Start, the separate camera and transcript, and the correction controls. Display the raw sign sequence alongside English. [Screenshot](../results/unified/studio.png) |
| Automatic architecture | Explain why the experts use motion and evidence rather than competing on their raw softmax scores. [Routing diagram](../results/unified/routing_pipeline.svg) |
| Fair comparison | Show both architectures on the same new signers and call out the missed tokens. Keep older ASL Citizen isolated and sequence metrics on their own slide. [Benchmark chart](../results/unified/heldout_comparison.svg) |
| Demo and remaining work | Show the C replay or a live paused sign. Explain the known difficulty with transitions and finish with the need for new camera recordings containing well-annotated sign and letter boundaries. |
