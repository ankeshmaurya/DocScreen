# docscreen model card

## Intended use

`docscreen` is a research prototype for multimodal identity-document screening.
It assists a trained human reviewer by combining quality, OCR, forensic, layout,
code, face, metadata, and presentation evidence.

It is **not legal proof**, an identity decision, or a replacement for
document-issuing authority verification.

## Data and training

The prototype is trained and exercised mostly on synthetic document images and
synthetic manipulations. Real-capture performance, especially across cameras,
lighting conditions, countries, and document designs, is not guaranteed.

## Known failure cases

- Blur, glare, occlusion, screen recapture, photocopies, and low resolution
- Unseen document layouts and document types
- OCR errors in small, stylized, multilingual, or damaged text
- QR/MRZ codes that are cropped, compressed, or unsupported
- Missing metadata after messaging-app or social-media re-encoding
- Face detection failures, unusual poses, and poor reference selfies
- AI edits and attacks not represented in training data

Low confidence means that a human must review the document. Poor quality should
trigger recapture rather than a forgery verdict.
