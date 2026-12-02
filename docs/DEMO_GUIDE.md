# One-minute demonstration plan

Use the CNN checkpoint from a completed run and capture the terminal. No web
service, API key or cloud deployment is required.

1. **0--10 seconds:** identify the real-world task and the selected model.
2. **10--25 seconds:** type an ordinary message into the interactive demo and show
   the predicted label, score and frozen threshold.
3. **25--40 seconds:** enter a spam-like message and then an altered version.
4. **40--50 seconds:** show an actual model failure or explain a limitation using
   the recorded error analysis. Do not change examples secretly to hide failures.
5. **50--60 seconds:** explain that the demo is illustrative and point to the
   report's clean and held-out robustness results.

Start:

```bash
python -m sms_robustness demo --artifact runs/main/models/cnn_aug_seed17
```

Optional fixed examples:

```bash
python -m sms_robustness demo --artifact runs/main/models/cnn_aug_seed17 --examples
```

The video itself has not been recorded. Keep it out of git if large, and include
it in the eventual presentation as required by the course.
