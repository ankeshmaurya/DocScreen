# docscreen project context

- Goal: multimodal screening of Indian/International ID documents (Aadhaar, PAN, passport, driving licence). No single model decides. Output is a risk score (0-1), a confidence (0-1), suspicious-region heat map, and a short list of reasons. It assists a human reviewer and is not legal proof.
- Pipeline: preprocessing -> quality assessment -> [OCR+field validation, image forensics, layout analysis, metadata] -> QR/MRZ verification + face consistency -> multimodal fusion -> risk assessment -> explanation.
- Attack levels: 1 quality (blur, glare, photocopy, screen capture), 2 digital manipulation (text replacement, photo replacement, copy-move, splicing, classical OpenCV inpainting as `inpaint_classical`), 3 presentation attacks (printed/screen shown to camera), 4 generative edits as `ai_edit`.
- Research questions: RQ1 fusion vs single classifier, RQ2 synthetic-to-real generalization, RQ3 unseen-manipulation robustness, RQ4 usefulness of suspicious-region localization. Also unseen-document-type generalization.
- Every evidence module returns the same ModuleResult object (see docscreen/core/schemas.py).
- Rules: full working code only, no placeholder stubs or TODOs, type hints, short docstrings, pytest tests for every module, config in YAML, fixed random seeds, no hardcoded paths.
- Stack: PyTorch, OpenCV, scikit-image, EasyOCR, facenet-pytorch, segmentation-models-pytorch, scikit-learn, LightGBM, FastAPI, Streamlit, pytest.
