# Optional pretrained models

The model hub is deliberately optional. Existing evidence modules keep their
interfaces and CPU fallbacks; a missing pretrained model returns explicit
`available=False` evidence rather than silently pretending to run.

| Model | Use | License / restriction | Weights |
|---|---|---|---|
| PaddleOCR 3.x (PP-OCRv5) | OCR and field extraction | Apache-2.0 | Local detection and recognition model directories configured in `configs/default.yaml` |
| PP-DocLayoutV3 | Layout detection | Apache-2.0 | `scripts/download_weights.py pp_doclayoutv3` |
| TruFor | Manipulation localization | **Non-commercial and nonprofit research only**; see the official GRIP-UNINA license | Manual from the official GRIP-UNINA repo |
| NGIML `CASIA2-EffNet-42.pt` | Manipulation localization | Apache-2.0 model card; verify inference-repository terms | Hugging Face `juhenes/ngiml` |
| InsightFace buffalo_l | SCRFD face detection and ArcFace recognition | **Non-commercial research only**; verify upstream model terms | Locally extracted `weights/insightface/models/buffalo_l` |

Weights are stored below `weights/`, which is gitignored. Never commit model
files or credentials. The upload path and `scripts/verify_pretrained.py` use
local assets only; no model downloads are performed automatically. Run the
verification script to test three synthetic demo images and update enable flags.
Only models that load and complete all three inferences are enabled.

## Manual TruFor installation

Download the official TruFor weights from
<https://github.com/grip-unina/TruFor> and place them at:

```text
weights/trufor/trufor.pth
```

Then configure `models.weights.trufor` in `configs/default.yaml`.

The official TruFor repository is not redistributed by docscreen. Install or
clone it separately, and pass its `TruFor_train_test` directory as
`repo_path` (or configure the equivalent in your application). Its license
restricts use, reproduction, and modification to informational and nonprofit
purposes. Do not use TruFor or its weights for commercial screening without
separate permission from GRIP-UNINA.

## NGIML checkpoints

The `juhenes/ngiml` Hugging Face repository currently lists these checkpoint
files:

- `CASIA2-EffNet-42.pt` (selected default, smallest EffNet checkpoint)
- `CASIA2-EffNet+Noise-42.pt`
- `CASIA2-EffNet+Swin-42.pt`
- `CASIA2-Full(mbconv)-42.pt`
- `CASIA2-Full-4.pt`
- `CASIA2-Full-42.pt`
- `CASIA2-Full-420.pt`
- `CASIA2-Swin+Noise-42.pt`
- `CASIA2-Swin-42.pt`
- `CCC-Full-42.pt`
- `TampCOCO-Full-42.pt`

The exact selected filename is recorded in `models.ngiml.checkpoint` in
`configs/default.yaml`; it is not inferred from a model-family name.
Install or clone the companion
<https://github.com/juhenes/ngiml-infer> repository and configure its root in
`models.ngiml.inference_repo` before running inference.

InsightFace buffalo_l weights are restricted to non-commercial research use.
Extract the accepted local archive into the configured
`weights/insightface/models/buffalo_l` directory. The implementation uses
`CPUExecutionProvider`; do not use these model weights for commercial screening
without the applicable upstream permission.

## Status and benchmark

`results/pretrained_status.md` records local loading and three-image CPU smoke-test
status. Missing or failed models remain disabled and display the recorded reason.
The benchmark CLI evaluates one supplied local held-out test manifest, including
attack-specific, printed-mock-card real-capture, and AI-edit rows when present:

```text
python scripts/run_pretrained_benchmark.py data/splits/test.csv
```

All confidence intervals resample complete source-card groups. Missing model weights
or absent evaluation rows are reported as not run; they are not replaced with sample
scores.
