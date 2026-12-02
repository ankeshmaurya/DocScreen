# Data and model card

## Safety and execution

The adapters read files already present on the local machine. They do not download
datasets, follow external URLs, or create forged labels unless a local metadata record
explicitly marks an image as forged. Use only procedural mock documents, accepted public
mock datasets, and mock cards printed by the contributor. Never use a real person's
identity document.

Generated evaluation outputs belong under `data/`; do not present them as measured
results until an evaluation has run and its metrics, sample counts, and bootstrap
intervals have been saved under `results/`.

## Dataset records

| Dataset | Source and licence | Labels and grouping | What it can and cannot support |
|---|---|---|---|
| Procedural mock cards | Generated locally by `docscreen/data/synthetic_docs.py` and `docscreen/data/synthetic_dataset.py`. No external dataset is used. Record the repository revision and generator/attack implementation with each experiment. | `genuine` means the unmodified procedural card; `forged` means one of the recorded synthetic attacks. `capture_sheet.csv` records the card ID, document type, label, attack type, and seed. Both versions of a base card share an ID and must remain in one split. | Supports controlled synthetic training and tests of the implemented attacks. It does not establish performance on printed cards, real documents, or attack methods not represented by the generator. |
| Self-captured mock cards | Captured by the contributor from the procedural mock cards printed locally. The contributor must have permission to use the images and must record the capture device and conditions. | `genuine` and `forged` refer to the printed mock-card version. Each physical/source card ID is the split group. `device`, `condition`, `lighting`, and `distance` are capture metadata, not labels. | Supports evaluation on captures of mock documents. It is not evidence about real people's identity documents or the operating population. |
| MIDV-2020 | Obtain the dataset from its publisher or authorized distributor. The user must read and accept the licence terms for the exact release before obtaining or using it. The exact acquisition URL is not pinned in this workspace. The adapter only reads a local folder and never downloads it. | The adapter marks every image `genuine` with attack type `none`, because this use provides no forgery labels. Group IDs are derived from source document identifiers in the folder/file names. | Use only to measure false alarms on genuine mock-document photos and scans. It has no forgery labels and cannot measure forgery detection or support forged-class training. |
| IDNet | Use a locally supplied IDNet release. Record the exact distributor/source, release identifier, licence text or URL, and acceptance date in the experiment record before use; no licence or redistribution rights are assumed by this repository. The exact acquisition URL is not pinned in this workspace. | Per-location metadata must identify each image's label, source document, and fraud pattern. Known patterns are mapped to `attack_type`; unmapped forged patterns fail loudly instead of being guessed. A source document and its template/forgery images share a group. | The targeted IDNet collection has no Indian documents. It can support evaluation only for the document types, locations, and fraud patterns actually identified in its accepted release metadata; it cannot establish Indian-document performance. |

### Local IDNet metadata format

Each location can contain a `metadata.csv` or `metadata.json`. CSV rows use one row per
image with `filename`, `label`, `source_document`, and `fraud_pattern`; `doc_type` and
`mask_path` are optional. JSON can be a list of equivalent records, an object containing
`records` or `images`, or a filename-to-record mapping. Labels must identify genuine or
forged examples. Forged rows need a recognized fraud pattern. Keep the original pattern
in the metadata; unknown values are rejected for review rather than silently relabelled.
The legacy directory-layout option is opt-in and requires forged filenames to identify a
recognized fraud pattern; unknown attacks are not assigned a default class.

`--max-images-per-class` caps the number of images in each `(label, attack_type)` class.
Subsampling is deterministic when the seed is held fixed. The cap does not change group
assignment: all retained images from a source document remain together during splitting.
When subsampling is enabled, the chosen seed is also written on each retained manifest
row. The source dataset itself is not randomized by the adapter.

## Model inventory and seed record

No external model is required to generate the procedural mock cards. The generator and
attack implementation revision is the current repository revision; the per-card seed is
written to `data/real/capture_sheet.csv`. MIDV-2020 uses fixed local files and no random
sampling. IDNet's optional subsampling seed is retained in the manifest.

| Model | Source and recorded version | Licence | Seed / status |
|---|---|---|---|
| Patch LightGBM forensic detector | `docscreen/forensics/patch_model.py`; training implementations are `scripts/train_patch_forensics.py` and `docscreen/experiments/synthetic_to_real.py`; runtime dependency is LightGBM as constrained in `pyproject.toml`. | Repository model; the applicable code and training-data terms are not specified in the model metadata and must be verified before redistribution. | The existing checkpoint metadata does not include its training seed. Treat its seed provenance as incomplete; RQ2 run seeds and the installed LightGBM version are written to its result metadata. |
| PaddleOCR | PaddlePaddle/PaddleOCR 3.x, PP-OCRv5; local detection/recognition model files are configured separately. The verifier records whether the installed runtime and local files load. | Apache-2.0. | Fixed inference weights; no sampling seed. Disabled until three-image local smoke verification passes. No automatic download is performed. |
| PP-DocLayoutV3 | [PaddlePaddle/PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3); model registry records version `1.0`. | Apache-2.0. | Fixed local inference weights; no sampling seed. Disabled until three-image local smoke verification passes. |
| TruFor | Official GRIP-UNINA repository; no release/checkpoint version is pinned in the registry. | Non-commercial and nonprofit research only; see upstream terms. | Fixed inference weights; no sampling seed. Disabled by default. |
| NGIML | `juhenes/ngiml`; configured checkpoint `CASIA2-EffNet-42.pt`. | Apache-2.0 model card; verify inference-repository terms. | Fixed inference weights; no sampling seed. Disabled by default. |
| InsightFace buffalo_l | [InsightFace](https://github.com/deepinsight/insightface); buffalo_l model package, runtime package version is recorded by the local verification/benchmark when installed. | **Non-commercial research only**; verify upstream model terms before any use. | Locally extracted model directory; no sampling seed. Disabled until three-image local smoke verification passes. |

`scripts/verify_pretrained.py` loads and runs the five optional models on three
procedural synthetic demo images without fetching weights. It writes
`results/pretrained_status.md`, including the failure cause, CPU time per image,
and peak process memory. `configs/default.yaml` enables a model only after all
three inferences succeed; missing weights and load errors remain disabled and
are surfaced as not-run status in the Models page. TruFor and InsightFace are
non-commercial/research-restricted; an `ok` runtime status does not grant
commercial-use rights.

On upload, enabled TruFor and NGIML provide optional image scores and heat maps.
InsightFace can compare a detected document portrait with the uploaded reference
selfie and any portrait parsed from the QR payload. PP-DocLayoutV3 is a secondary
signal compared with installed local layout templates. PaddleOCR replaces the OCR
engine only when locally verified and explicitly enabled. These signals do not
become calibrated risk weights merely because their runtime is available.

For any newly trained or fine-tuned model, record the exact model/checkpoint version,
source, licence, and run seed in its result metadata under `results/`. If that metadata
does not exist, report the model evaluation as **not yet run**. Optional pretrained
models above remain off unless explicitly enabled and verified.

## Generative AI-edit data and models

The generator is
[`notebooks/generate_ai_edits.ipynb`](../notebooks/generate_ai_edits.ipynb). It consumes
only procedural cards returned by `docscreen.data.synthetic_docs.make_document`; it has
no input for user-uploaded images. Never use it to create edits of real people's
identity documents. It edits only procedural portraits, blank background regions,
fictional non-official seal placeholders, and synthetic ghost-image placeholders.
Document text is deliberately excluded. The manifest stores each prompt, generation
seed, source-document `group_id`, target region, and model metadata, and the notebook
writes one mask file for each image.

| Generator | Source and immutable revision | Version and licence | Dataset role and limits |
|---|---|---|---|
| A: Stable Diffusion 1.5 Inpainting | [stable-diffusion-v1-5/stable-diffusion-inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting), revision `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb`. | Diffusers `StableDiffusionInpaintPipeline`; checkpoint version is the pinned repository revision. CreativeML Open RAIL-M; review the [model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting). | Training and in-distribution test generator. It is not evidence about real documents or real-world editing. |
| B: SDXL Inpainting 0.1 | [diffusers/stable-diffusion-xl-1.0-inpainting-0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1), revision `115134f363124c53c7d878647567d04daf26e41e`. | Diffusers `StableDiffusionXLInpaintPipeline`; checkpoint version is the pinned repository revision. OpenRAIL++; review the [model card](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1). | Held-out generator test set only. Its source-document seeds are separate from generator A. |

These are model/data licences, not permission to use real documents. Model downloads
are multi-gigabyte and require explicit opt-in in the notebook after licence review.
The installed Diffusers and PyTorch versions, model revisions, prompts and seeds are
written alongside the generated manifest. The model revisions were verified from their
Hugging Face model metadata; confirm the applicable licence terms for your jurisdiction
and usage before generation.

The experiment distinguishes `inpaint_classical` (OpenCV TELEA inpainting) from
`ai_edit` (the two Diffusers generators). It writes
`results/ai_edit_detection/ai_edit_detection_metrics.csv`,
`ai_edit_detection_provenance.csv`, and `summary.md`. Protocols include generator-A
in-distribution testing, generator-B held-out testing, training on classical attacks
only and testing `ai_edit`, plus JPEG, resize, and print-scan robustness. Each metric
has a 95% bootstrap interval resampled over source-document groups. TruFor and NGIML
are optional zero-shot comparators; they run only when local weights have a matching
SHA-256 provenance JSON and their licence is explicitly accepted. The JSON must record
`source`, `version`, `license`, and `sha256`; no weight download is performed by the
runner.

```text
python -m docscreen.experiments.ai_edit_detection
```

Missing generated data produces `not yet run` and no metric CSV. The experiment is
synthetic-only and must not be used to claim detection of edits to real identity
documents.

## Split and reporting requirements

All evaluation splits are assigned by `group_id`; a shared group across train and test
is a fatal error. Use the supported random, held-out document type, held-out attack,
held-out location, and synthetic-train/real-test protocols as appropriate to the
available data. Fit fusion, calibration, and thresholds only on training/validation
data. Report every metric with its sample size and a bootstrap confidence interval, and
include negative results. Missing result files mean a result is not yet run.

## Synthetic-to-real experiment

Run `python -m docscreen.experiments.synthetic_to_real` after locally preparing the
printed-mock-card capture manifest and MIDV-2020 photos/scans. The runner never downloads
data. The CLI requires `--confirm-mock-captures` to attest that capture rows contain
only contributor-printed mock cards. MIDV-2020 licence acceptance is required explicitly
before it is read; the CLI requires `--accept-midv-license`. Missing local inputs produce
a `summary.md` marked **not yet run**, without writing metric CSVs.

The patch LightGBM detector and optional randomly initialized ResNet50 and MobileNetV2
baselines train on procedural synthetic documents, optionally with a capped IDNet
subset. IDNet's accepted release and licence remain the contributor's responsibility.
The image-level logistic-regression score head is fit on synthetic training cards and
may be refit with selected real-capture card groups for the few-shot study. Real captures
are not used to train the patch detector or select thresholds; held-out cards remain
test-only. MIDV-2020 is genuine-only and is used only for false-alarm measurement.

Thresholds are selected on genuine synthetic validation cards only. Synthetic training,
validation, test, real few-shot, and real test groups are checked for leakage. Confidence
intervals resample complete physical/source-card groups; the result CSVs include sample
sizes, valid bootstrap counts, model/library versions, seeds, and the gap-classification
cutoffs. The summary classifies the gap as small, large, or inconclusive from its
card-bootstrap interval; it does not infer a result when data or valid estimates are
missing.

## Fusion-versus-single experiment

Prepare one local manifest containing the approved synthetic examples and contributor-
printed mock-card captures, then compute cached module outputs once:

```text
python scripts/cache_module_outputs.py --manifest data/manifest.csv --output results/fusion_vs_single/module_outputs.json --confirm-mock-captures
python -m docscreen.experiments.fusion_vs_single --confirm-mock-captures
```

The confirmation flag must only be supplied after checking that every contributor
capture is a printed mock card. If the manifest includes MIDV-2020 rows, review and
accept that release's licence before also supplying `--accept-midv-license` to both
commands. The cache uses local EasyOCR weights only and disables model downloads. CNN
checkpoints are never downloaded: pass local ResNet50 and MobileNetV2 checkpoints to
the experiment command to enable fine-tuning; a CNN without its local checkpoint is
explicitly skipped. The Colab entry point is
[`notebooks/train_cnn_baselines.ipynb`](../notebooks/train_cnn_baselines.ipynb); it uses
CUDA when available and skips CNNs on CPU-only runtimes.

The runner writes common group-disjoint train, validation, and test manifests for the
random, held-out-attack, held-out-document-type, and synthetic-train/real-test
protocols. It selects fusion strategies and operating thresholds using validation data,
fits fusion models on training data, and computes metrics and paired comparisons by
resampling complete physical-card groups. LightGBM's logistic fallback is not labelled
or scored as LightGBM. Per-attack and real-capture-condition breakdowns, module
ablations, and LightGBM feature-contribution summaries are saved under
`results/fusion_vs_single/`.

| Model/system | Source and version record | Licence/provenance notes |
|---|---|---|
| ResNet50 and MobileNetV2 | Torchvision architectures with caller-supplied local pretrained checkpoints. The exact package version and checkpoint SHA-256 are recorded in `results/fusion_vs_single/model_provenance.csv`. | Verify the source and licence of each supplied checkpoint before use. They are fine-tuned only on each protocol's synthetic training manifest. |
| Patch forensic detector | `docscreen/forensics/patch_model.py`; the checkpoint metadata must include its synthetic training groups and seeds. The runner excludes the module if this provenance is missing or overlaps the evaluation manifest. | Checkpoint redistribution terms are not specified by the repository; verify them before use. The checkpoint's training seed is recorded in its metadata and the experiment provenance. |
| OCR plus rules | Local EasyOCR inference with DocScreen field-validation rules. The EasyOCR package version is recorded in `model_provenance.csv`; the local OCR weight version may not be exposed by EasyOCR. | Verify the package and local model-weight terms. The cache never downloads OCR weights. |
| Classical forensics and quality | DocScreen implementations using the installed OpenCV version, recorded in `model_provenance.csv`. | Fixed feature extraction; repository and dependency terms apply. |
| Weighted-average, logistic-regression, and LightGBM fusion | DocScreen fusion implementations; dependency versions and the run seed are written to `model_provenance.csv`. | Fusion fitting uses only synthetic training rows. Calibration, strategy selection, and operating thresholds use validation rows only. |

`model_provenance.csv` records the model/checkpoint source, version or hash when
available, licence note, training-data scope, seed, and status. Missing inputs produce
`not yet run` status files and no measured metrics. The experiment does not support a
fusion-superiority claim unless the paired AUROC-difference interval in
`comparisons.csv` supports it; a negative or inconclusive result is reported as such.
