# A fresh 14-class signer-disjoint benchmark

The ASL Citizen experiment covers five words. Collect a separate cohort to measure the full vocabulary, especially the nine letter handshapes with no suitable external test cohort.

## Full-vocabulary decision for submission

Keep the original 14-class LSTM available for the demo and report the BiLSTM result on its five validated classes. No reviewed dataset supplies verified independent recordings for all 14 target classes within the current submission work.

| Source | Coverage and independence check |
|---|---|
| ASL Citizen | The published signer-disjoint partitions support the five words. The annotation catalog has no exact entries for standalone A–I. |
| WLASL | The v0.3 catalog has 13 exact gloss matches and lacks C. A full benchmark would still require an independent source for C and verification of downloaded clips and signer IDs. |
| SignAlphaSet v3 | All 28 course clips matched the source archive byte for byte. The remaining 100 distinct additional target-class files lack the signer and source-recording provenance needed for independent splits. |
| MS-ASL | The downloaded class and synonym annotations include `hello`, `no`, `sorry`, `yes`, and `thanks` with synonym `thank you`. They lack a C entry. The gloss `i` does not establish isolated letter-I coverage. |
| Boston University ASLLVD | The catalog describes one to six signers per gloss with multiple synchronized views. Full target coverage and sufficient signers per split remain unverified. Any views from one take must stay together. |

Sources for the added checks are the [MS-ASL annotation release](https://www.microsoft.com/en-us/download/details.aspx?id=100121), [Microsoft MS-ASL class and synonym catalog](https://microsoft.github.io/data-for-society/dataset?d=MS-ASL-American-Sign-Language-Dataset), and [BU ASLLVD overview and access terms](https://www.bu.edu/asllrp/av/dai-asllvd.html). Earlier checks are in the [five-class technical report](signer_disjoint_experiment.md#scope-and-data-sources).

The local training workflow is already in place. The remaining work is collecting or verifying signer-independent recordings for every target class and protecting a fresh final test group. If that cohort is unavailable before submission, present the existing two experiments and use the schedule below for the follow-up.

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

## Extend the benchmark to the full alphabet and paused sentences

- For the alphabet, ask signers to perform the 24 static handshapes and complete J and Z movements as separately recorded takes. Have a fluent ASL signer review the prompts and labels. In the static branch, use individual hand images or one clear frame per take and preserve signer and recording IDs. In the temporal branch, keep complete J and Z clips with the direction and motion visible. Do not extract still frames and use them to score motion recognition.
- Use the same signer partitions across letters and words if you plan to publish a composite score. A manifest built with the intended letter label file can already feed the temporal research pipeline. Benchmark a static handshape MLP separately, using the same signer partitions and CPU budget. An integrated comparison should report static letters and motion letters separately.
- For sentences, record independent held-out signers performing each supported prompt in both the paused task and their fluent rendering. Keep the entire recording, initial neutral frame, inter-sign movement, and end state. Annotate gloss boundaries, repeats, variant forms, and reference meaning. Include a given-name spelling prompt, unknown signs, and at least two negated clauses. Have two reviewers distinguish recognition errors from English changes in polarity, argument roles, and meaning.
- Record additional isolated FOOD, the intended WANT variants, and pronoun variants before adding those labels. Use references selected by fluent signers and keep different gloss codes when they encode meaning or gesture differences.
