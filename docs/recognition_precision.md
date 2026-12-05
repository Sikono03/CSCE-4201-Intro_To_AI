# Hand shape and word motion in the unified desktop app

The desktop scores completed paused gestures. The Landmarks checkbox starts checked and controls the overlay. Recognition runs on the original camera frame, so the overlay and preview mirror have no effect on prediction. The alphabet and word experts share one automatic route. Manual confirmation is optional. The ordered gloss list still passes to the local refiner or a configured `--refiner module:function`.

## Recognition changes

The previous alphabet gate relied on the course model, which used the same 225 input features as the word model and had one original course recording per letter in training. The first replacement also rejected a letter whenever the second hand was visible too often. On the studio validation set, that proposed the correct letter on only three clips before acceptance. The revised gate identifies the raised hand and permits a resting hand lower in the frame. The alphabet classifier describes the raised hand relative to its wrist and palm, including finger angles, the spacing between fingertips, and palm direction. The route averages the centre of the sign and checks agreement, motion, height relative to the face, and the word model's confidence.

The existing word checkpoint still supplies the default lexical prediction. A targeted expert compares SORRY, ME, HUNGRY and THIRSTY against other signs using the hand shape, the signed wrist and index-tip trajectory, and the tip's distance to the nose. The motion expert must meet a higher evidence threshold to replace candidates outside the four focus words. Routing thresholds are chosen on validation signers, with a guard on the count of correctly recognized other word signs. The checkpoint and source reports from the previous recognition run remain usable.

## Data and independence

- **ASL-HG.** The primary release includes photographs with participant IDs. We used its participant-separated mirror, sampled by original image number, removed identical encoded photos, and used P1–P6 for training, P7–P8 for validation, and P9–P10 for testing. It tests static hand shapes with two held-out participants. J and Z require motion and are excluded from the letter model. [Primary release and CC BY 4.0 terms](https://data.mendeley.com/datasets/j4y5w2c8w9/1) · [Participant-separated data](https://huggingface.co/datasets/juanjodurillo/asl-hg).
- **SignAlphaSet.** The second alphabet fit adds central hand observations from 96 videos across the 24 static letters. Source signer IDs were unavailable, so all SignAlphaSet observations were used exclusively for training. The independent video evaluation uses ASLLVD. [SignAlphaSet release](https://data.mendeley.com/datasets/8fmvr9m98w/3).
- **PopSign v1.0.** Additional HUNGRY, THIRSTY and control word clips come from unused participant IDs in the publisher's game/train archive. The code checks all four prior PopSign partitions for signer and video-hash overlap. The extractor samples the original timeline with a 12 Hz ceiling, holding the last observed track between sampled frames. Both comparisons use the same tracks. The checked PopSign `me.tar` and `sorry.tar` locations return HTTP 404. [PopSign v1.0 publisher](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/).
- **ASLLVD.** Individually annotated Boston University studio videos provide a video-domain check for the alphabet and the four target words. The experiment takes the front view, selects the annotated time interval with four source frames of context, and samples the original 60 Hz frames at 30 Hz. The catalogue variant HUNGRY/WISH is scored as HUNGRY and first-person indexing IX-1p as ME. Validation uses two consultants, and the final test uses different consultants. The video files stay local under the research and educational terms. Identity overlap between publishers could not be verified. [ASLLVD and terms of use](https://www.bu.edu/asllrp/av/dai-asllvd.html#download) · [Neidle, Augustine Opoku, and colleagues, 2022](https://open.bu.edu/handle/2144/45152).
- **ASL Citizen.** The existing official training and validation partitions contributed labelled word tracks. All official videos with the four exact target glosses already appeared in the local source manifests. Official test tracks were kept out of fitting and threshold selection. [Microsoft Research dataset and terms](https://www.microsoft.com/en-us/research/project/asl-citizen/).

## Validation and test results

The motion expert used 428 clips with usable tracks, comprising 27 HUNGRY, 10 ME, 15 SORRY, 26 THIRSTY and 350 examples of other signs. The selected xyz features reached 87.75% balanced accuracy for the five motion-expert outputs on 185 usable validation spans. The selected alphabet expert used 1,412 detected training images from six participants. Adding 368 detected frames from SignAlphaSet improved classification of validation photos from 413/480 to 432/480, but the combined model did not meet the unified routing safeguards on video validation. Validation selected the photo-trained expert. On the two ASLLVD validation signers, correct static letters went from 0/24 to 13/24 and other words stayed at 1/3. Correct focus words rose from 7/15 to 11/15 on ASL Citizen validation and from 9/16 to 12/16 on PopSign validation.

The table compares both frozen desktop routes on matched footage. The ASL Citizen diagnostic uses previously prepared test landmarks from different signers than its training and validation sets. PopSign and ASLLVD use new test footage. Counts include missed signs and clips yielding extra tokens.

| Test set and sign | Previous desktop | Updated desktop |
|---|---:|---:|
| Fresh ASLLVD static letters | 0/46 | **16/46** |
| Fresh ASLLVD A–I subset | 0/17 | **7/17** |
| Fresh ASLLVD K–Y subset | 0/29 | **9/29** |
| Fresh PopSign HUNGRY | 1/4 | **3/4** |
| Fresh PopSign THIRSTY | 3/4 | 3/4 |
| Fresh PopSign other words | 15/24 | 14/24 |
| Fresh ASLLVD target words | 2/13 | 2/13 |
| Fresh ASLLVD other words | 2/12 | 2/12 |
| ASL Citizen diagnostic HUNGRY | 4/12 | **6/12** |
| ASL Citizen diagnostic THIRSTY | 3/11 | **6/11** |
| ASL Citizen diagnostic SORRY | 5/12 | **9/12** |
| ASL Citizen diagnostic ME | 5/13 | 5/13 |
| ASL Citizen diagnostic other words | 137/219 | 133/219 |

On the diagnostic, SORRY misread as ME fell from two clips to zero. ME misread as SORRY stayed at two clips. In the fresh ASLLVD videos, both routes got 0/5 ME, 0/3 SORRY, and 0/3 THIRSTY. Both correctly recognized the two HUNGRY/WISH clips. The updated route read one fresh PopSign NO as N and inserted F inside one HUNGRY recording. The final scores reveal modest regression on the comparison words despite the validation guard. The profile was frozen before these outcomes were read.

The static expert classified 426/480 held-out ASL-HG photos correctly, including undetected hands in the denominator. The lower ASLLVD video accuracy includes segmentation and competition with the word model. The desktop exposes the 24 static letters and the existing 22 word signs. A–I and K–Y are experimental in live video. J and Z need independent motion recordings before inclusion. [Fresh before-and-after results](../results/precision/benchmark.json) · [Historical ASL Citizen test diagnostic](../results/precision/citizen_diagnostic.json).

On the M2, the selected Qt profile opened and released the 1920 × 1080 camera with the landmark overlay enabled. The `YOU HUNGRY` validation replay rendered “You are hungry.” The `ME NEED HELP` replay still emitted `YES NEED HELP` and produced no English sentence. [Camera setup and demo walkthrough](demo_guide.md).

## Reproduction

Prepare the previously selected domain-adapted checkpoint using the [pause-first reproduction guide](paused_recognition.md#domain-adaptation-protocol). In the commands below, `python` is the project environment. PyArrow is needed only to read the research image files. Place the train and test Parquet shards from the participant-separated mirror in `data/research/asl_hg/train.parquet` and `data/research/asl_hg/test.parquet`. Save the SignAlphaSet archive containing the `ASL_dynamic` folder as `data/research/signalpha_archive.zip`.

```bash
python -m pip install 'pyarrow==19.0.1'
python alphabet_data.py train
python alphabet_data.py val
python alphabet_data.py training-videos
python focus_word_data.py
python asllvd_subset.py val
python asllvd_subset.py val --extract
python asllvd_subset.py val --dir data/research/asllvd_pronoun --pronoun-only
python asllvd_subset.py val --dir data/research/asllvd_pronoun --extract
python paused_data.py popsign --corpus data/research/focus_words/train \
  --out data/research/focus_words/train.npz --tracking-fps 12
python paused_data.py popsign --corpus data/research/focus_words/val \
  --out data/research/focus_words/val.npz --tracking-fps 12
python precision_experiment.py train --training-videos
```

Reserve test prediction until the profile exists.

```bash
python alphabet_data.py test
python asllvd_subset.py test
python asllvd_subset.py test --extract
python asllvd_subset.py test --dir data/research/asllvd_pronoun --pronoun-only
python asllvd_subset.py test --dir data/research/asllvd_pronoun --extract
python paused_data.py popsign --corpus data/research/focus_words/test \
  --out data/research/focus_words/test.npz --tracking-fps 12
python precision_experiment.py evaluate --out data/research/precision_reproduction.json
python precision_experiment.py citizen-diagnostic --out data/research/precision_citizen_reproduction.json
QT_QPA_PLATFORM=offscreen python -m pytest -q test.py tests
```

The generated `data/research/precision/profile.json` contains the fitted numeric weights, feature variants and routing thresholds. The desktop verifies the underlying word profile hash. On machines without the new profile, the desktop selects an earlier installed profile.
