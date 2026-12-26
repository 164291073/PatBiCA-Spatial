# BiCA Spatial

**Patient-level multilabel classification from paired fundus photographs**

[Dataset and availability](DATASET.md) · [Data statistics](results/cohort/dataset_statistics.csv) · [Reproduction guide](docs/REPRODUCE.md) · [Eight-model results](results/primary/main.csv) · [Paired statistics](results/paired/secondary_checked.csv)

This repository contains the **BiCA-v6 Spatial** model, two ablations and five bilateral image classification baselines. The study used 5,770 fundus photographs from 2,885 patients. Training, validation and internal test partitions were defined at the patient level.

The data came from enterprise challenge A07 of the 16th China College Students' Service Outsourcing Innovation and Entrepreneurship Competition. The [organizer's announcement](https://fwwb.org.cn/news/show/535) lists the data releases. You can verify the published tables using the aggregate results alone. The repository excludes source images, annotations, patient identifiers, individual split assignments, patient-level predictions and model weights.

## Research question

Two patients can have the same disease labels while their photographs show evidence in different eyes. Does modeling whether two diseases share an eye improve patient-level classification when eye-specific targets are unavailable?

- **Spatial** represents each disease as absent, left only, right only or bilateral. It marginalizes exactly over 16,384 joint assignments. Seven disease labels may coexist. Normal is exclusive.
- **Patient** removes the same-eye versus split-eye interaction from the joint model. It is the closest ablation.
- **Max** uses the maximum disease logits and minimum normal logit across eyes. Five additional shared-encoder baselines average logits across eyes.

The [joint model](bica/joint.py) uses a shared image encoder. The study variants use no diagnostic keywords or eye-level supervision. Eye assignments are latent and have not been validated as localization outputs.

## Internal test results

All methods use the same 430 internal test patients. The single-model column gives the mean and sample standard deviation across training seeds 42, 43 and 44. Other columns use logit averaging over the three runs. Exact match requires every predicted label to agree with the patient's full reference set.

| Method | Single-model mAP | 8-label mAP | 7-disease mAP | Macro-AUROC | Constrained macro-F1 | Exact match |
|---|---:|---:|---:|---:|---:|---:|
| **Spatial** | **0.6828 ± 0.0061** | **0.6924** | 0.6829 | **0.9047** | **0.6564** | **254/430** |
| Patient | 0.6802 ± 0.0013 | 0.6912 | **0.6852** | 0.9020 | 0.6337 | 251/430 |
| Max | 0.6788 ± 0.0070 | 0.6884 | 0.6775 | 0.9018 | 0.6272 | 246/430 |
| Swin-L + Mean | 0.6725 ± 0.0059 | 0.6810 | 0.6727 | 0.8958 | 0.6145 | 242/430 |
| ConvNeXt-B | 0.6687 ± 0.0011 | 0.6780 | 0.6714 | 0.8861 | 0.6228 | 218/430 |
| EfficientNet-B3 | 0.5618 ± 0.0075 | 0.5684 | 0.5614 | 0.8373 | 0.5211 | 181/430 |
| DenseNet-121 | 0.5577 ± 0.0053 | 0.5680 | 0.5551 | 0.8270 | 0.5414 | 167/430 |
| ResNet-50 | 0.4687 ± 0.0106 | 0.5086 | 0.4919 | 0.7940 | 0.4688 | 170/430 |

![Internal eight-label mAP comparison and patient-paired differences](results/primary/comparison.png)

Spatial had the highest observed eight-label mAP. Its difference from Patient was +0.12 percentage points (paired bootstrap 95% interval −0.99 to +1.45). Excluding normal reversed their ranking. Among 88 patients with multiple diseases, Spatial recovered all reference diseases in 34 and exactly matched the label set in 21. These results leave the incremental contribution of the spatial term uncertain. The internal test cohort had been used in earlier development. Generalization to an independent cohort remains untested.

## Reproduce the published summaries

From the repository root with Python 3.11, run the following commands. This route uses only aggregate files and requires no GPU, patient data or pretrained weights.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-analysis.txt
bash run.sh tables
```

The audit rebuilds plots and LaTeX tables, recomputes exact paired tests with Holm correction, and compares 15 derived CSVs to the released references. Continuous-score bootstrap intervals were computed from private predictions and are supplied as aggregates. For training, synthetic tests and the validation stress tests, see the [reproduction guide](docs/REPRODUCE.md).

The released summary files have a [SHA-256 manifest](results/SHA256SUMS). Run `python3 scripts/check_results.py` with the Python standard library to check file integrity and cohort totals.

## Repository guide

| Path | Contents |
|---|---|
| [DATASET.md](DATASET.md) | Data provenance, access conditions, image audit and label counts |
| [Data protocol](docs/DATASET_EN.md) | Input fields, patient split, image transformations and augmentation |
| [results/cohort](results/cohort) | Machine-readable cohort and image summaries |
| [bica](bica) | Spatial, Patient, Max, transforms, training and evaluation |
| [baselines](baselines) | Five mean-fusion models, numerical checks and training recovery |
| [analysis](analysis) | Ensemble comparisons, paired bootstrap, exact tests and validation perturbations |
| [results/source](results/source) | Aggregate inputs for the public audit, including per-epoch baseline metrics |
| [results/primary](results/primary) | Main results, class APs, seed summaries, training diagnostics and figures |
| [results/paired](results/paired) | Paired outcomes, effect estimates, confidence intervals and tables |
| [results/validation](results/validation) | Validation-only perturbation results and v6 checkpoint selection |

Research use only. This repository has no clinical deployment validation. Data access and redistribution remain subject to the data provider's terms.
