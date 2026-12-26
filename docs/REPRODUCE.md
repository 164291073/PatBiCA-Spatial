# Reproducing the BiCA Spatial experiments

[Project overview](../README.md) · [Dataset and availability](../DATASET.md) · [Data preparation protocol](DATASET_EN.md)

Run the commands from the repository root. We recommend Linux, Bash and Python 3.11. The public audit runs on a CPU with the included aggregate data. Full training requires authorized access to the labeled A07 data, a CUDA-compatible GPU and pretrained weights.

## 1. Verify the public results

The first command uses only the Python standard library. It checks the result files against the SHA-256 manifest and verifies patient counts and class denominators.

```bash
python3 scripts/check_results.py
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-analysis.txt
bash run.sh tables
```

The [audit script](../scripts/rebuild_results.py) reads three sets of aggregate inputs from [results/source](../results/source). It checks 80 performance records, 1,280 class-level records, 15 baseline training runs and 631 logged epochs. It regenerates figures and LaTeX tables and compares 15 derived CSVs against the released references. The default output directory is `runs/replication/`.

The public inputs support recomputation of two-sided exact McNemar tests from paired counts and Holm correction over 28 comparisons. The published bootstrap intervals for continuous scores come from the original patient-level analysis. Repeating that resampling requires private predictions. Keep Python assertions enabled for all audits.

## 2. Install training dependencies and run synthetic tests

Activate a training environment with a compatible PyTorch and torchvision pair for the local CUDA installation. The first training run uses the timm cache or downloads pretrained weights. The repository does not include those weights.

```bash
python3 -m pip install -r requirements.txt
bash run.sh verify
```

The synthetic CPU tests check exact marginalization, eye swapping, training without diagnostic text, constrained decoding, numerical recovery, training and checkpoint reloading. Recovery tests inject invalid numbers to exercise the fallback logic. Synthetic test outputs are excluded from study results.

The [baseline training log](../results/source/primary/training.csv) records the software and GPU versions used in the original five baseline experiments. The dependency files specify compatible ranges. Changes in package versions, pretrained weights and GPU kernels can affect reproducibility.

## 3. Prepare authorized data

Keep the source data outside the repository. Preserve the original filename `Traning_Dataset.csv`, the order of its rows and all referenced image filenames. The [input specification](DATASET_EN.md) describes the required fields and encoding.

```text
A07/
    Traning_Dataset.csv
    Training_Dataset/
        [5,770 authorized JPEG images]
```

Set these variables for each new terminal session. Choose a fresh private working directory for each independent run.

```bash
export BICA_DATA="$HOME/A07"
export BICA_WORK="$HOME/bica-private-runs"
bash run.sh prepare
```

The defaults are `data/` and `runs/` under the repository root. Keep the entire working directory private. It can contain patient IDs, split assignments, checkpoints, image references, individual predictions and logs.

The [preparation script](../scripts/prepare_data.py) drops the 616 empty records, reconstructs the fixed patient partitions and verifies the label and split digests. It checks the image references, dimensions, JPEG bytes and decoded RGB arrays. A mismatch stops the check. Compare the local summaries with the [cohort counts](../results/cohort/cohort.csv) and [image audit](../results/cohort/resolution.csv).

## 4. Run the GPU experiments

```bash
bash run.sh smoke
bash run.sh all
```

The smoke test runs one ResNet-50 update and one training epoch with Swin-Tiny at 224 pixels. This checks the environment before the full 384-pixel experiments. The `all` command includes data verification and the four stages below. To run the stages individually, use the following commands in order.

| Stage | Command | What it does |
|---|---|---|
| 1 | `bash run.sh bica` | Train Max, Patient and Spatial with three seeds each. Reload selected checkpoints, predict on validation and internal test images, and compare the three models. |
| 2 | `bash run.sh baselines` | Run 15 training jobs across five mean-fusion baselines. Combine their predictions with the nine v6 runs for the eight-model comparison and 10,000 paired patient resamples. |
| 3 | `bash run.sh paired` | Compute secondary endpoints, paired intervals, exact tests and Holm corrections. Generate the main and paired reports. |
| 4 | `bash run.sh robust` | Evaluate the selected v6 checkpoints under unilateral blur and masking in the 437 validation patients. Compute paired intervals. |

Only one training process should write to a given working directory at a time. The v6 runner skips completed model groups and stops when it encounters an incomplete output directory. Move an incomplete group to a private backup location before restarting that group. The five mean-fusion baselines can resume from the last completed epoch. If predictions change, use a fresh work directory to avoid mixing results from different runs. Allow space for weights and temporary checkpoints.

## 5. Training and evaluation protocol

### Models and optimization

All three v6 variants use patient-level targets. The identifiers are `max_no_text`, `patient_no_text` and `spatial_no_text`. The [training code](../bica/run.py) stores seed 42 separately from seeds 43 and 44. All runs share the same patient split. See the [joint model](../bica/joint.py) for the latent eye assignments.

| AdamW parameter group | Initial learning rate before scheduling | Weight decay |
|---|---:|---:|
| Encoder | 1e-5 | 0.05 |
| Classification head | 3e-4 | 0.05 |
| Joint interaction parameters | 3e-3 | 0.03 |

Training uses linear warm-up for the first 8% of planned updates followed by cosine decay. Each microbatch contains two patients. Gradients accumulate over eight microbatches, with the last group adjusted for its actual size. The encoder is frozen for the first five epochs. Training lasts up to 55 epochs. A checkpoint is selected when eight-label validation mAP improves by more than 1e-4. Training stops after 12 epochs without improvement.

The v6 runs used FP16 automatic mixed precision with FP32 joint probability calculations. The five mean-fusion baselines used the numerical recovery implementation. Their logs record BF16 training and FP32 validation and testing. Pretraining sources and numerical precision differ across model families.

### Predictions and metrics

1. Average probabilities across the original pair and a horizontally flipped pair.
2. For the [main eight-model analysis](../baselines/report.py), clip each seed's probabilities to [1e-6, 1 - 1e-6], average logits across all three seeds for each label and convert back to probabilities. Intermediate ensemble files in the training directory average probabilities within each seed group only.
3. Select a separate F1-maximizing threshold for each label on validation data. Constrained decoding selects the highest-scoring set among the 128 legal patient label sets.
4. Compute AP, mAP and AUROC from continuous scores. Exact match requires the complete predicted label set to equal the reference set.

### Paired inference and sensitivity analysis

The internal test partition contains 430 patients, including 88 with multiple disease labels. For each population, draw 10,000 paired patient-level bootstrap samples with replacement. Report marginal 95% percentile intervals. Apply Holm correction jointly across four binary outcomes for each of seven comparators. The internal test patients had been used in earlier development.

The [validation stress tests](../analysis/robustness.py) use three-seed probability averaging and thresholds fitted to clean validation predictions. Perturb one eye at a time using Gaussian blur with a three-pixel radius or by zeroing the entire normalized eye tensor. Score left and right perturbations separately and give them equal weight. The stress tests use validation patients only.
