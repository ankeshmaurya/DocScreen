# Demo guide

## Before the demo (do this at home, with internet)

1. `pip install -r requirements.txt`
2. `python scripts/warm_models.py` downloads the OCR models once so they work offline.
   If you skip this or it fails, the app still runs but OCR shows "Not checked".
3. Start the app: `.\run_app.bat` in PowerShell (the `.\` is required), or `./run_app.sh`,
   then open http://localhost:8000 (http://127.0.0.1:8000 also works)
4. Try the "Try a sample" menu to confirm everything loads.

If the page is blank, rebuild the UI once: `cd web && npm ci && npm run build`
(the built UI is already included in `web/dist`).

## What to show (about five minutes)

1. Load the genuine sample: verdict "Looks genuine", low risk, evidence coverage shown.
2. Load `splice`: flagged, with the heat map over the pasted area. Use the compare slider.
3. Load `blurry_genuine`: "Retake the photo", no forgery score. This is the design point
   that quality problems are not treated as forgery.
4. Open Research: the measured tables, with unseen-attack and unseen-document drops.
5. Open any module breakdown: "Not checked" with reasons shows the missing-evidence design.

Expected results on the bundled samples (held-out seeds, not used for tuning):

- genuine, aadhaar, passport, driving licence: judged genuine-likely (risk about 0.20 to 0.29).
- splice: likely manipulated. Text replacement and `inpaint_classical` edits: flagged for review.
- photo replaced and copy-move: NOT flagged. Say so; this is a measured weakness.
- blurry genuine: retake the photo.

## Documents to use

Use the bundled samples, your own documents, or mock documents you made. Do not upload
other people's real identity documents. For a small real photo, expect "Retake the photo":
images under about 400 px on the short side are treated as too small to judge.

## What to say honestly

- It is decision support for a human reviewer, not proof of forgery.
- The detector is trained and tested on synthetic documents. It scores AUROC 0.754 there,
  flags about a quarter of genuine synthetic documents, and misses most text and photo
  replacements. Real-photo accuracy is unmeasured.
- The contribution is the evaluation design: unseen attacks, unseen document types, the
  synthetic-to-real gap, and separating bad captures from forgery, plus explainable output.

## Questions you may be asked

- "Why only 0.754?" Low-level statistics cannot catch an edit that reproduces the
  surrounding noise, such as a replaced photo. The proposal expects OCR rules and face/QR
  consistency to cover those; measuring that is the next step.
- "Is it real data?" No. Synthetic documents, no real identity data. A protocol for a small
  mock-document real-capture set is in docs/real_capture_protocol.md.
- "Are the pretrained models used?" Adapters exist; they are off until weights are
  installed and verified (scripts/verify_pretrained.py).

## Regenerate everything

- Demo samples: `python scripts/make_demo_samples.py`
- Detector and experiments (about 15 minutes on CPU): `python scripts/train_patch_forensics.py`
- Recalibrate: `python scripts/recalibrate_patch_forensics.py` then
  `python scripts/calibrate_fusion_threshold.py`
