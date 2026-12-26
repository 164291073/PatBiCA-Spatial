# Data preparation protocol

[Dataset and availability](../DATASET.md) · [Reproduction guide](REPRODUCE.md) · [Image audit](../results/cohort/resolution.csv)

## Input fields

The source file is named `Traning_Dataset.csv` in the A07 release. Keep the original spelling and row order. The loader reads the file using GB18030. Each nonempty row corresponds to one patient.

| Field | Required content | Use |
|---|---|---|
| `ID` | Unique integer patient identifier | Pairing, partition checks and alignment of local predictions |
| `Left-Fundus` | Unique JPEG filename | Left-eye image |
| `Right-Fundus` | Unique JPEG filename | Right-eye image |
| `N,D,G,C,A,H,M,O` | Eight binary columns in the [study label order](../DATASET.md) | Patient-level targets |

Age, sex, eye-specific annotations and diagnostic keywords are excluded from model inputs. A positive disease label can refer to either eye or both eyes. The patient-level target does not determine the affected eye.

## Patient split

Use the source row order. First reserve a target 15% for testing with split seed 42. Then reserve a target 15/85 of the remaining patients for validation with seed 43. Keep both eyes together. Training seeds 42, 43 and 44 all share that fixed partition. Model selection and threshold fitting use validation predictions.

The original records had unique patient IDs and image references. For the public release, we also checked for identical JPEG bytes and identical RGB arrays at the original dimensions before preprocessing. This audit did not assess near duplicates or establish whether separate patient IDs could refer to the same person.

## Image preparation and augmentation

The preprocessing code mirrors the right eye horizontally and converts both images to RGB. Each image is resized with bicubic interpolation while preserving the aspect ratio, then centered on a black 384 × 384 pixel canvas.

The [transform](../bica/transforms.py) uses a shared random horizontal flip with probability 0.5 and the same affine parameters for both eyes during training. Rotation is within ±15°, translation within ±4% per axis, scale within 0.92–1.08 and shear within ±4° per axis. The affine operation uses bilinear interpolation. Shared color jitter has probability 0.65, with brightness and contrast factors of 0.85–1.15, saturation of 0.90–1.10 and hue shifts within ±0.02. Each eye independently receives Gaussian blur with probability 0.15 and a radius of 0.1–0.7 pixels. Normalize values in [0, 1] using channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

For validation and internal testing, the model averages probabilities from the original pair and the pair after a horizontal flip of both images. The [validation stress tests](../analysis/robustness.py) introduce unilateral blur or masking separately. Those perturbations do not affect the main internal test results.

## Local checks and privacy

[Local preparation](../scripts/prepare_data.py) verifies the label matrix and split against locked digests. It outputs aggregate counts and a private split file. The split file, predictions and all patient records must stay outside the public release. See the [reproduction guide](REPRODUCE.md).
