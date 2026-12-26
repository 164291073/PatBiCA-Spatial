# Dataset and availability

[Project overview](README.md) · [Data protocol](docs/DATASET_EN.md) · [Data statistics (CSV)](results/cohort/dataset_statistics.csv) · [Manuscript table (LaTeX)](docs/dataset_table_en.tex)

## Provenance and access

The study used data from enterprise challenge A07, *Intelligent Diagnosis of Ocular Diseases Using Fundus Images*, proposed by ArcherMind Technology for the 16th China College Students' Service Outsourcing Innovation and Entrepreneurship Competition. The organizing committee released the training images and annotations on December 26, 2024, and a separate competition validation set on April 3, 2025. See [items 1 and 21 of the official announcement](https://fwwb.org.cn/news/show/535) and the [competition handbook announcement](https://www.fwwb.org.cn/news/show/534).

The competition download links expired after the event, according to the study team. The authors do not redistribute the source images or individual annotations. Researchers seeking to verify the study may request authorized access from the organizing committee or ArcherMind Technology. The data provider decides whether to grant access.

**All three study partitions came from the labeled A07 training release.** The separate competition validation set was excluded. The internal test patients had also been used during earlier project development. The results support internal comparisons only.

## Table 1. Dataset statistics

| Item | Study data and protocol |
|---|---|
| Unit of analysis | One patient with two color fundus photographs, one per eye, and one patient-level multilabel vector. |
| Sample size | 2,885 patients, 2,885 image pairs and 5,770 JPEG files. |
| Annotation records | The source CSV contained 3,501 records. Excluding 616 entirely empty records left 2,885 records with both images available. |
| Native resolution (width x height) | 250 × 188 to 5,184 × 3,456 pixels across 99 distinct size combinations. |
| Categories | Normal (N), diabetes (D), glaucoma (G), cataract (C), age-related macular degeneration (A), hypertension (H), myopia (M) and other diseases or abnormalities (O). |
| Annotation format | Eight binary labels per patient. The seven disease labels can co-occur. N is positive if and only if all seven disease labels are negative. |
| Disease counts | 1,136 normal, 1,199 with one disease, 522 with two and 28 with three. In total, 550 patients (19.06%) had multiple disease labels. |
| Split method | Patient-level iterative multilabel stratification targeted 70% training, 15% validation and 15% internal testing. Both eyes remained together. |
| Actual split | Training 2,018 (69.95%), validation 437 (15.15%) and internal testing 430 (14.90%). |
| Duplicate checks | Patient IDs and filenames were unique. A retrospective audit of all 5,770 images found zero identical files and zero identical RGB arrays at matching dimensions. No patients or images were removed for duplication. Near duplicates were not assessed. |
| Model input | Mirror the right eye horizontally, resize each RGB image while preserving its aspect ratio and center it on a black 384 × 384 pixel canvas. Normalize each channel. |
| Training augmentation | Shared random horizontal flips, affine transforms and color jitter, with independent Gaussian blur per eye. Online augmentation leaves patient counts unchanged. |
| Validation and internal testing | Disable random training transforms and average the predicted probabilities for the original pair and the pair with both images flipped horizontally. |

## Table 2. Patients and images by partition

| Partition | Patients | Share | Images | Normal | One disease | Two | Three | Multiple |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 2,018 | 69.95% | 4,036 | 795 | 840 | 361 | 22 | 383 |
| Validation | 437 | 15.15% | 874 | 171 | 187 | 75 | 4 | 79 |
| Internal test | 430 | 14.90% | 860 | 170 | 172 | 86 | 2 | 88 |
| **Total** | **2,885** | **100%** | **5,770** | **1,136** | **1,199** | **522** | **28** | **550** |

The multiple-disease column combines the two- and three-disease groups. All percentages use patients as the denominator. Download the [partition counts](results/cohort/cohort.csv) and [image resolution audit](results/cohort/resolution.csv).

## Table 3. Positive patients by label

| Code | Challenge category | Train | Validation | Internal test | Total | Share |
|---|---|---:|---:|---:|---:|---:|
| N | Normal | 795 | 171 | 170 | 1,136 | 39.38% |
| D | Diabetes | 367 | 79 | 79 | 525 | 18.20% |
| G | Glaucoma | 151 | 32 | 32 | 215 | 7.45% |
| C | Cataract | 147 | 32 | 32 | 211 | 7.31% |
| A | Age-related macular degeneration | 113 | 24 | 24 | 161 | 5.58% |
| H | Hypertension | 54 | 11 | 12 | 77 | 2.67% |
| M | Myopia | 122 | 26 | 26 | 174 | 6.03% |
| O | Other disease or abnormality | 674 | 145 | 145 | 964 | 33.41% |

Patients can contribute to multiple rows. The category names follow the competition terminology. D and H are provided labels, with no independent confirmation of systemic disease or severity in this analysis. The released training pipeline uses only images and patient-level labels. It excludes age, sex, diagnostic keywords and eye-specific annotations.

See the [data protocol](docs/DATASET_EN.md) for the input schema, split reconstruction, preprocessing and augmentation. The [reproduction guide](docs/REPRODUCE.md) covers training and statistical analysis.
