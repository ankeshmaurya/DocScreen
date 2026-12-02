# docscreen

`docscreen` is a Python 3.11 capstone project for SIH26188: multimodal screening
of Indian and international identity documents. It combines independent evidence
modules and presents a risk score to a human reviewer; it is not legal proof.

## Quick start (demo)

```powershell
pip install -r requirements.txt
python scripts/warm_models.py     # optional, needs internet once: caches OCR models
.\run_app.bat                      # PowerShell needs the .\ ; or ./run_app.sh ; then open http://localhost:8000
```

Read `docs/DEMO_GUIDE.md` for the demo script, `docs/status.md` for what is verified
and what is not, and `docs/claims.md` for what you may and may not claim.

## Development

```powershell
python -m pip install -e ".[dev]"
python -m pytest
ruff check .
```

The optional `ml` extra installs the research stack used by future model
experiments. Runtime configuration belongs in `configs/`.

Pretrained model dependencies are not installed by `requirements.txt`.
Install `.[pretrained]` only when PaddleOCR or SHAP is needed. InsightFace is
isolated in `.[insightface]`; on Windows, its upstream source package requires
Microsoft C++ Build Tools with the C++ workload. The core API and frontend do
not require InsightFace to install or run; the face module reports unavailable
when its optional runtime or weights are missing.

Run the frontend browser checks and accessibility audit after starting the API:

```powershell
cd web
npm ci
npm run build
npm run test:e2e
npm run audit:a11y
```

The Lighthouse audit exits with a failure if the accessibility score is below
95. Playwright axe checks cover the bench, research, models, and settings pages.

## API

Install the application dependencies and start the service with:

```powershell
python -m pip install -e ".[ml]"
uvicorn docscreen.api.main:app --reload
```

The `POST /screen` endpoint accepts a JSON image array plus optional OCR,
document-type, code, face, metadata, and presentation-attack fields. It
returns a risk score, confidence, heat map, module evidence, reasons, and a
human-review disclaimer.

## Run the full app

Build and run the FastAPI service and the production React examination bench
together with Docker Compose:

```powershell
docker compose up --build
```

Open <http://localhost:3000/> for the reviewer bench. The API is also
available at <http://localhost:8000/> and serves the production frontend at
`/` when the compiled `web/dist` bundle is present. Research, model cards, and
settings are available from the bench header.

The checked-in UI smoke captures show the intended responsive states:

- [Empty desktop view](docs/screenshots/empty-1440.png)
- [Empty mobile view](docs/screenshots/empty-390.png)
- [Result desktop view](docs/screenshots/genuine-1440.png)
- [Result mobile view](docs/screenshots/genuine-390.png)

## Reviewer dashboard

Start the Streamlit interface with:

```powershell
streamlit run docscreen/app/main.py
```

The dashboard accepts PNG/JPEG uploads, optional OCR text, and a document type.
It displays the fused risk score, confidence, reasons, and evidence-module
breakdown for a human reviewer.

## Dataset layer

Manifests use CSV or JSONL records with `path`, `doc_type`, `label`,
`attack_type`, `source`, `mask_path`, and `split` fields. An optional `group_id`
identifies the original source document and is used to prevent train/test
leakage. Valid attack types are `none`, `quality`, `text_replace`,
`photo_replace`, `copy_move`, `splice`, `inpaint_classical`, `ai_edit`, and
`presentation`. `inpaint_classical` is OpenCV inpainting; `ai_edit` is reserved for
generative edits made by the pinned-model workflow in
[`notebooks/generate_ai_edits.ipynb`](notebooks/generate_ai_edits.ipynb).

The IDNet adapter expects this configurable layout by default:

```text
idnet/
  genuine/
    <doc_type>/
      image files
  forged/
    <doc_type>/
      image files
  masks/                 # optional, same relative layout as image files
```

Build a manifest and create an evaluation split:

```powershell
python scripts/build_manifest.py data/idnet data/processed/idnet.csv
python scripts/make_splits.py data/processed/idnet.csv data/processed/random.csv --protocol random
python scripts/dataset_stats.py data/processed/random.csv
```

The split CLI supports `random`, `document_type`, `attack`, and
`synthetic_real` protocols. Use `--held-out` with the document-type and attack
protocols.

## Attack and capture simulation

Synthetic classical attacks are available in `docscreen.data.attacks`:
`text_replace`, `photo_replace`, `copy_move`, `splice`, and
`inpaint_classical` (OpenCV). Generative `ai_edit` samples are produced only from
procedural mock cards by the GPU notebook
[`notebooks/generate_ai_edits.ipynb`](notebooks/generate_ai_edits.ipynb). Each
classical generator returns `(manipulated_image, binary_mask)`.

The notebook pins two inpainting model revisions, records prompts and seeds, and saves
ground-truth masks. Model weights are large and download only after explicit notebook
opt-in and licence review. Never use it on real people's identity documents.

Capture simulators in `docscreen.data.degrade` cover motion/defocus blur,
glare, perspective warp, JPEG recompression, photocopy, screen capture, and
printed-and-rephotographed effects. Every simulator accepts `severity` in
`[0, 1]`.

Generate forged images and a new manifest from genuine records:

```powershell
python scripts/generate_attacks.py data/processed/genuine.csv data/synthetic/attacks data/processed/attacks.csv --attack splice
```

Run `python -m docscreen.experiments.ai_edit_detection` after generating the local
manifest. It compares generator-A training/testing, held-out generator-B and
classical-only training, and degradation robustness using source-document bootstrap
intervals. Missing input reports `not yet run`; it does not fabricate metrics.

## Preprocessing and quality

The preprocessing layer in `docscreen.preprocessing` applies EXIF orientation
correction, contour-based document detection, homography rectification with a
full-image fallback, working-size resizing while preserving the original, and
illumination normalization.

`QualityModule` measures blur, glare, low resolution, photocopy likelihood, and
screen-recapture/moire likelihood. Its structured `QualityResult` is stored in
`ModuleResult.details`. A poor genuine capture is assigned
`RECAPTURE_NEEDED`, not a forgery verdict. Thresholds live in
`configs/default.yaml` and can be calibrated from genuine images and the
capture degraders:

```powershell
python scripts/calibrate_quality.py data/processed/genuine.csv
```

## OCR and rules baseline

The OCR layer uses a swappable `OCREngine` interface. `EasyOCREngine` caches
EasyOCR readers by language/GPU configuration, while `StaticOCREngine` supports
tests and deterministic rules-only runs. The OCR module classifies document
type, extracts fields, validates document identifiers and dates, and returns
failed rules plus suspicious field regions.

Run the Phase 14 OCR-plus-rules baseline from Python:

```python
from docscreen.ocr import run_ocr_rules_baseline

result = run_ocr_rules_baseline("path/to/document.jpg")
```

## Deep forensic training

The deep forensic model in `docscreen.forensics.deep` uses a six-channel input:
RGB plus three high-pass noise-residual channels. It predicts both a tamper
mask and an image-level tamper logit. When installed, the model uses
`segmentation-models-pytorch`; otherwise a lightweight native U-Net fallback
keeps CPU smoke tests and development environments usable.

Train against any generated protocol split with mixed precision on CUDA,
early stopping, checkpointing, validation temperature scaling, and JSON logs:

```powershell
python -m docscreen.forensics.train `
  --manifest data/processed/attacks.csv `
  --split data/processed/random.csv `
  --output results/deep_forensics.pt `
  --device cpu
```

Pass the random, leave-document-type-out, leave-attack-out, or
synthetic-train/real-test manifest to `--split`. Inference returns a calibrated
image-level score and pixel heatmap through
`docscreen.forensics.infer.infer`. `DeepForensicsModule` loads a checkpoint and
can be registered in the evidence pipeline.

## Layout templates

Layout templates are built from genuine-document annotations. Annotation input
is JSONL with one record per image, containing `path`, `doc_type`, `width`,
`height`, and any of `photo`, `logo`, `text_boxes`, `qr_code`, and `signature`
boxes. Boxes use `[x, y, width, height]` pixels; text boxes may also be
provided as a list. The builder writes one normalized JSON template per
document type:

```powershell
python scripts/build_layout_templates.py `
  --annotations data/processed/layout_annotations.jsonl `
  --output-dir results/layout_templates
```

At inference, `LayoutModule` consumes the matching template and context keys
such as `face_box`, `qr_box`, `signature_box`, and `ocr_result`. It compares
element IoU and centre distance, then checks OCR field font height, alignment,
and spacing. Unknown document types or missing templates return explicit
`available=False` evidence rather than a forged-document score.

## QR and MRZ verification

The codes layer decodes QR payloads with OpenCV and uses `pyzbar` only when
that optional library is installed. Aadhaar-style readable, compressed, and
big-integer payloads are structurally decoded into identity fields and an
optional photo. The implementation deliberately does not validate UIDAI
signatures with real UIDAI keys, so QR results are evidence for review rather
than proof of authenticity.

Passport TD3 and identity-card TD1 MRZ lines are parsed according to ICAO 9303.
Document-number, date-of-birth, expiry, and composite check digits are
verified, then machine-readable fields are compared with OCR fields using
fuzzy name matching and exact number/date matching.

## Face consistency and photo tamper evidence

`FaceModule` detects a printed portrait with MTCNN when `facenet-pytorch` is
available. It accepts a `photo_box` or `face_box` from layout/context as a
deterministic fallback. A reference selfie can be supplied as
`reference_selfie` (an RGB NumPy array) or as precomputed
`photo_embedding`/`reference_embedding` values. Identity similarity is only
reported when a reference is present; without one, the module reports photo
colour, sharpness, noise, and boundary-halo cues instead.

```python
from docscreen.face import FaceModule

result = FaceModule().run(
    document_image,
    {
        "photo_box": (560, 90, 175, 220),
        "reference_selfie": selfie_image,
    },
)
```

## Fusion experiments

The fusion layer converts `ModuleResult` rows into a fixed feature vector
containing each module's score, confidence, availability mask, quality
features, and document-type one-hot fields. It supports validation-tuned
weighted averaging, logistic regression, and optional LightGBM:

```python
from docscreen.fusion import create_fusion_model, extract_features, risk_report

model = create_fusion_model("weighted_average")
features = extract_features(module_results, doc_type="pan")
```

Fusion settings, including the strategy, calibration method, confidence
abstention threshold, weights, and enabled modules for ablation experiments,
are in `configs/default.yaml`. Use the `module_names` argument to
`extract_features()` or `feature_matrix()` to disable any module without
rerunning the other evidence modules.

Cache module outputs before repeated experiments:

```python
from scripts.cache_module_outputs import cache_results

cache_results(rows, labels, "results/module_outputs.json")
```

Train from a cache:

```powershell
python scripts/train_fusion.py `
  --input results/module_outputs.json `
  --output results/fusion.pkl `
  --strategy logistic_regression `
  --calibration platt
```

## Explanation and localization

The explanation layer merges forensic, layout, face, and OCR field heatmaps
and draws labelled suspicious regions:

```python
from docscreen.explain import render_overlay, report_html, ranked_reasons

overlay = render_overlay(document_image, report.module_results)
reasons = ranked_reasons(report.module_results)
report_html(report, "results/report.html", overlay=overlay.image)
```

Reports are JSON-serializable or self-contained HTML and visibly state:
“Decision support only, not legal proof.” A PDF renderer is also available
when Matplotlib is installed.

For RQ4 localization evaluation, use `pointing_game`, `iou`, and `auroc` from
`docscreen.explain.metrics` against a binary ground-truth tamper mask.

## Proposal baselines

The four comparable systems share `fit(manifest_train)` and
`predict_proba(images)`:

- `ResNet50Baseline` / `resnet_clf`
- `MobileNetV2Baseline` / `mobilenet_clf`
- `OCRRules` / `ocr_rules`, reusing the Phase 5 OCR validators
- `Proposed` / `proposed`, the full multimodal pipeline

Run all baselines on a pre-made train/validation/test split:

```powershell
python scripts/train_baselines.py `
  --manifest data/manifest.csv `
  --train data/train.csv `
  --validation data/validation.csv `
  --test data/test.csv `
  --output results/baselines
```

The script also creates manifests for `random_stratified`,
`leave_document_type_out`, `leave_attack_out`, and
`synthetic_train_real_test` with `--protocol` (and `--held-out` where
required). Results include accuracy, model size in MB, and inference time in
milliseconds per image. The vision systems use the same resize, flip, and
illumination augmentation policy and fixed seed.

## Reproducible research experiments

Run the complete proposal evaluation from one YAML command:

```powershell
python -m docscreen.experiments.runner --config configs/experiments.yaml
```

The runner writes `results/<experiment_id>/` with raw JSON/CSV results,
LaTeX-ready tables, bootstrap confidence intervals, ROC/DET and confusion
matrix plots, a plain-language `summary.md`, and reviewer-study CSV
instructions. It executes RQ1 baselines and ablations, RQ2
synthetic-to-real transfer (and the configured real-data mix), RQ3
leave-one-attack-out, unseen-document-type experiments, and RQ4 localization
metrics. Seeds, split manifests, configuration, and metric edge cases are
recorded so the run is reproducible.

## Optional pretrained model hub

Optional pretrained integrations are registered in
[registry.py](docscreen/models_hub/registry.py). They are lazy-loaded and do
not change the existing evidence-module interfaces. Missing or failed weights
produce explicit unavailable evidence.

```powershell
python scripts/download_weights.py paddleocr pp_doclayoutv3 insightface_buffalo_l
```

Install the optional dependencies only when required:

```powershell
pip install -e ".[pretrained]"
```

See [MODELS.md](MODELS.md) for provenance, licenses, restrictions, and manual
TruFor/NGIML weight installation. Model files are stored in the gitignored
`weights/` directory and must never be committed.

## Run the demo

Generate six CPU-only demo samples, including four manipulated images and a
blurry genuine capture:

```powershell
python scripts/make_demo_samples.py
python scripts/run_demo.py
```

The images are written to `data/demo/`. Visual reports and
`results/demo/summary.csv` are written to `results/demo/`. The command also
prints preliminary heat-map IoU and pointing-game results whenever a
ground-truth tamper mask is available. These localization numbers are
illustrative demo metrics, not validated benchmark results.

To run the interactive version:

```powershell
streamlit run docscreen/app/streamlit_app.py
```

## Working prototype API and UI

Start the CPU API:

```powershell
uvicorn docscreen.api.main:app --host 127.0.0.1 --port 8000
```

Upload a PNG/JPEG/WebP to `POST /screen` as the `image` multipart field. An
optional `reference_selfie` and `document_type` can be supplied. The response
contains the risk score, confidence, verdict, module evidence, reasons, and a
base64 PNG overlay. Uploads are processed in memory and are not persisted by
default; files are limited to 10 MiB.

The Streamlit reviewer UI includes progress feedback, the original and
heat-map overlay, quality recapture guidance, module scores, and the model card:

```powershell
streamlit run docscreen/app/streamlit_app.py
```

Run both services with Docker Compose:

```powershell
docker compose up --build
```

The API is at `http://localhost:8000` and the UI is at
`http://localhost:8501`. Limitations are documented in
[MODEL_CARD.md](MODEL_CARD.md).
