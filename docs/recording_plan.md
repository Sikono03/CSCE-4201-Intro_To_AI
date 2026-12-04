# A fresh 14-class signer-disjoint benchmark

The ASL Citizen experiment covers five words. Collect a separate cohort to measure the full vocabulary, especially the nine letter handshapes with no suitable external test cohort.

## Schedule and capture

1. Recruit 12 consenting adult ASL signers and ask a fluent ASL reviewer to confirm the prompts and acceptable sign variants. Assign seven signers to training, two to validation, and three to a final test before recording. An organizer should keep the final videos and labels private while the model is being developed.
2. Ask each signer to perform four isolated takes each of A, B, C, D, E, F, G, H, I, HELLO, NO, SORRY, THANKYOU, and YES. That yields 392 training, 112 validation, and 168 test recordings if all takes pass quality checks. Evenly distribute takes across two sessions or setups. Record each take as a separate clip. Collect new takes for replacements rather than slicing one recording into multiple purportedly independent takes.
3. Use the webcam at about 30 FPS and 720p. Frame the head, shoulders, and hands. Record approximately two to four seconds per sign. Keep the handshapes visible, vary backgrounds and lighting, and avoid mirroring saved footage. Retain natural signing variants and note ambiguous examples for review.
4. Record pseudonymous signer, session, background, intended label, and original recording ID. Store the consent log separately and obtain specific consent for any display or sharing. Keep originals and landmarks in ignored local storage and apply the agreed retention/deletion schedule.

## Import the corpus

Save `clips.csv` next to the videos, for example in `data/research/recorded/`. Assign the split per signer, using `train`, `val`, or `test`. Give different exports or crops of one original the same recording ID. The following row is a format example.

```csv
path,label,signer,recording,split,session,background
videos/p01_A_take1.mp4,A,p01,p01_s1_A_take1,train,s1,plain_wall
```

```bash
python recording_manifest.py --csv data/research/recorded/clips.csv \
  --out data/research/recorded/manifest.json
python research_data.py --labels data/labels.json \
  --manifest data/research/recorded/manifest.json --out data/research/recorded_landmarks
python research_experiment.py tune --data data/research/recorded_landmarks \
  --run data/research/recorded_run
python research_experiment.py evaluate --data data/research/recorded_landmarks \
  --run data/research/recorded_run --report data/research/recorded_report
```

The manifest builder checks complete label coverage and signer/recording overlap. Extraction checks video and landmark hashes. Review near-duplicates and taxonomy separately because hash equality checks only exact matches. Review extraction failures, and report them both as exclusions from classifier-only metrics and as failures in end-to-end metrics. Freeze the validation-selected checkpoint and threshold before scoring the final test. If you change the model in response to those results, recruit a fresh final test cohort.
