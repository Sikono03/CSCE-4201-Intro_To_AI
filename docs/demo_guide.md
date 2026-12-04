# Video Demo Guide and Speaking Notes

## Before recording

1. Open the project in a terminal, create and activate the Python 3.12 environment, and install `requirements.txt`.
2. Verify that `model.keras` and `model.labels.json` are in the project directory.
3. Open the [confusion matrix](../results/confusion_matrix.png) and [metrics](../results/metrics.json) for the results segment.
4. Rehearse with `python webcam.py --model model.keras`. Allow camera access if prompted. Keep your shoulders and signing hand visible. Hold one isolated sign long enough to fill the buffer, and lower your hands between attempts. Use `c` to clear and `q` to close.
5. Keep a prerecorded demonstration ready in case the webcam is unavailable or unstable. The verified example uses the project's held-out HELLO clip.

```bash
demo_dir=$(mktemp -d)
unzip -j archive_fastzip.zip HELLO_clip2.avi -d "$demo_dir"
python predict.py --video "$demo_dir/HELLO_clip2.avi"
```

Only include video of people who have consented to that use. The terminal prediction and the charts can be shown without displaying the underlying clip.

## Speaking notes

> My contribution was the LSTM classifier, its evaluation, and the handoff between landmark extraction and text refinement. MediaPipe turns each isolated clip into 30 frames of pose and hand landmarks. The LSTM reads those frames in order and outputs a score for each of our 14 signs.
>
> I audited the original data split and found that validation and test used halves of the same clips. I rebuilt the evaluation around full recordings and removed one duplicate H test clip. Since there was one training recording per sign, I used a fixed training schedule and reserved the test clips for evaluation.
>
> The LSTM classified 5 of 13 held-out recordings correctly, the same accuracy as the nearest-centroid baseline. One of its errors was a confident D-to-B prediction. Each tested sign had only one test clip, and we had no signer or background labels, so these numbers describe this project dataset.
>
> The webcam interface accumulates stable signs and shows their confidence. The text-refinement interface passes the gloss sequence to a separate component. The demo can show the raw signs without an English refiner. This is an isolated-sign prototype, so the next step is to collect recordings from more signers and evaluate on a separate group.

Show the prediction output first, then point to the diagonal and one error in the confusion matrix. If the live demo fails, use the recorded clip and identify it as a prerecorded example.
