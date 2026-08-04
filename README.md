# mammo-density

[![CI](https://github.com/AlexandraBraunschweig/Mammo-Density-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/AlexandraBraunschweig/Mammo-Density-Prediction/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

BI-RADS breast density grading from screening mammograms — a fine-tuned ResNet-50, and
an analysis suite that asks whether its headline number means anything.

The model reaches **0.92 macro AUC / 0.77 quadratic kappa** on 5,865 held-out images.
The findings worth reading are elsewhere: it contradicts itself on 17% of breasts when
shown two views of the *same* breast, it falls apart on women with implants, and its
frozen features can tell you which scanner took the picture.

![Four grades of breast density](results/figures/density_classes.png)

```bash
pip install -e ".[train]"
mammo grade path/to/mammogram.png
#  grade    conf  expected  file
#      C    0.85      1.99  path/to/mammogram.png
```

---

## Why breast density

Density is the proportion of fibroglandular ("dense") tissue against fat, reported on
every screening mammogram on a four-point BI-RADS scale. It matters twice over: dense
tissue is an independent risk factor for breast cancer, and it is bright on an X-ray —
the same colour as a tumour — so it *masks* the very cancers it makes more likely. Many
screening programmes use the grade to decide who gets supplemental imaging.

Human readers agree with each other on this scale only moderately, which makes it a good
target for automation and a bad target for chasing accuracy alone.

**Data.** 29,437 images from 5,809 exams, a preprocessed subsample of the
[RSNA screening mammography](https://registry.opendata.aws/rsna-screening-mammography-breast-cancer-detection/)
dataset, downsampled to 128×96 with simplified metadata (laterality, view, age, cancer,
implant, density, scanner id). Splits are patient-wise: 21,204 train / 2,368 val /
5,865 test.

![Dataset composition](results/figures/cohort_composition.png)

The class mix is stable across splits and heavily unbalanced — B and C hold 84% of the
data, D holds 5%. Worth noting for later: only 47% of exams are the textbook four images.

---

## Results

| | image level | **exam level** |
|---|---|---|
| accuracy | 71.4% | **74.4%** |
| balanced accuracy | 74.4% | 76.9% |
| quadratic weighted kappa | 0.772 | **0.791** |
| macro AUC (one-vs-rest) | 0.919 | 0.935 |
| within one grade | 99.7% | 99.9% |

Per class (image level): A 0.94 AUC · B 0.86 · C 0.91 · D 0.97. The middle grades are
the hard ones — B and C are where a radiologist hesitates too.

---

## What the analysis found

### Accuracy is the wrong headline for an ordered scale

BI-RADS is ordinal: mistaking A for B is a shrug, mistaking A for D is a different
category of wrong. Of 1,679 misgraded images, **1,660 are one grade off and 19 are two
or more**. The confusion matrix is essentially tridiagonal.

![Confusion matrix](results/figures/confusion_matrix.png)

The balanced sampler used in training shows up here as a precision/recall trade: the
rare classes A and D get high recall (0.81, 0.77) and poor precision (0.52, 0.49) — the
model reaches for the extremes.

Two decoding rules on the same softmax, no retraining:

| decoding | accuracy | kappa | mean error |
|---|---|---|---|
| `argmax` | 71.4% | 0.772 | 0.290 |
| threshold the posterior mean | **74.0%** | **0.778** | **0.262** |

Reading the output as an expected grade rather than a category is worth **+2.7 accuracy
points for free**.

### The probabilities are already trustworthy

Expected calibration error is **0.021**, and the model runs 1.8 points *under*-confident.
Fitting a temperature on held-out data returns T = 0.83 and makes calibration **worse**
(ECE 0.044) — the `label_smoothing=0.1` used in training already did the job. A rare case
where the correct action is to leave it alone.

![Calibration](results/figures/calibration.png)

Because the confidence is honest, it can drive triage. Deferring the least-confident half
of cases to a radiologist lifts accuracy on the remainder from 71.4% to **81.0%**.

![Selective prediction](results/figures/selective_prediction.png)

### A screening exam is not an image

Checking the metadata first: the density grade is **identical across all four images of
an exam, in 100% of exams**. So the exam is the unit a radiologist reports, and pooling
the four posteriors is legitimate — worth **+3.0 accuracy points**, again for free.

![Aggregation levels](results/figures/aggregation_levels.png)

The same fact gives a reliability measure that needs no extra labels. Two views of one
breast share a ground-truth grade by construction, so any disagreement is pure model
noise:

![Self-consistency](results/figures/self_consistency.png)

The model disagrees with itself on **17% of breasts** (CC vs MLO) and **15% of women**
(left vs right). That is a test-retest failure rate no AUC would ever surface.

### Implants break it

Eighteen subgroups, each with a bootstrap interval. Only one is unambiguously off:

![Subgroup forest plot](results/figures/subgroup_forest.png)

Balanced accuracy on the 287 images with implants is **53.8% (95% CI 45.7–62.8)** against
**75.0%** elsewhere. Mean error nearly doubles, and **11 of the 19 two-grade errors in the
entire test set come from implant cases** — a 12× enrichment over their 4.9% share.

![Implant failure mode](results/figures/implant_failure.png)

The errors are not biased toward fatty or dense (signed bias −0.003); the model simply
becomes unreliable. No implant case in the test set is truly grade D, so it has barely
seen the combination.

Scanner #93 (65.8%) and #210 (81.4%) sit at the ends of a 15-point spread, but with 18
subgroups tested at 95% confidence roughly one false positive is expected — I would not
read a device effect into that without a leave-one-scanner-out experiment.

### The features know things they were never taught

Rather than eyeball a t-SNE, train a linear probe on the frozen 2048-d features for each
metadata attribute and compare against chance:

![Linear probes](results/figures/linear_probes.png)

- **Scanner identity is 60% decodable** (chance 20%). A density model carrying an
  acquisition signature is exactly what breaks on a new device.
- **Laterality sits at 50.1% — precisely chance.** Training flipped images horizontally
  at random, so the network is provably blind to side. A clean fingerprint of an
  augmentation choice, visible in the representation.
- **Cancer is at chance too** (50.0%), as it should be: the model never saw those labels.

The map itself is the cautionary tale:

![Embedding projection](results/figures/embedding_projection.png)

CC and MLO look thoroughly mixed in the t-SNE, yet a linear probe separates them 93% of
the time. **A 2-D projection is evidence of nothing.**

*(The embeddings are verified to be the checkpoint's real penultimate features: pushing
them back through the stored classifier head reproduces the saved predictions to
max |Δp| = 9.3 × 10⁻⁷.)*

### How much of this needed deep learning?

Before CNNs, density was quantified by thresholding: segment the breast, count bright
pixels. `analysis/baseline.py` rebuilds that as 14 intensity statistics per image and
fits gradient-boosted trees on the same split.

![Pixel baseline](results/figures/pixel_baseline.png)

| | accuracy | kappa | macro AUC |
|---|---|---|---|
| 14 pixel statistics + GBM | 57.2% | 0.627 | 0.848 |
| **ResNet-50** | **71.4%** | **0.772** | **0.919** |

Fourteen numbers already reach 0.85 AUC — most of the easy signal is in the histogram —
and the CNN is worth a solid 14 points on top.

One negative result worth keeping: the textbook percent-density feature built on a
**per-image Otsu threshold correlates with the grade at ρ = 0.09**, i.e. not at all. An
adaptive threshold re-centres every breast and cancels the signal it is meant to measure.
Plain 10th-percentile intensity does far better (ρ = −0.49).

### Where the model looks

![Grad-CAM](results/figures/attention_maps.png)

At 128×96 input the deepest block has a 4×3 feature map, so these come from `layer3`
(8×6) and are attention sketches rather than segmentations. On implant cases attention
collects around the prosthesis boundary.

### A caution on the cohort itself

The clinical literature says dense breasts carry higher cancer risk. **This subsample
shows no such association** — odds ratio 1.00 (95% CI 0.78–1.28) for C/D vs A/B, at the
breast level.

![Clinical relationships](results/figures/clinical_relationships.png)

That is not a contradiction, it is a power problem: with 254 cancer-positive breasts the
sample can only detect OR ≥ 1.43 at 80% power, and screening cohorts report roughly
1.2–2.1. The age–density relationship, which needs far less power, comes through exactly
as expected (ρ = −0.26, dense fraction falling steadily with age).

The unit of analysis matters here and is easy to get wrong: density and age are recorded
once per **exam**, cancer once per **breast**. Treating all 29,437 images as independent
would quadruple the apparent sample size and shrink every p-value with it. `mammo.metadata`
exposes `to_breast_level()` and `to_study_level()` so the choice is always explicit.

---

## Running it

```bash
git clone https://github.com/AlexandraBraunschweig/Mammo-Density-Prediction
cd Mammo-Density-Prediction
pip install -e ".[dev]"          # analysis only - no torch needed
pip install -e ".[train,dev]"    # add the deep-learning stack
```

The package deliberately splits along that line: `mammo.metadata`, `mammo.metrics` and
`mammo.plotting` are pure pandas/numpy, so **the evaluation analyses run without torch
installed at all**.

```bash
make analyse        # every analysis, skipping whatever inputs are missing
make test           # 56 tests
make lint
```

**Sections 1–4 above need no download.** They run from the two committed CSVs in about
15 seconds, no images and no GPU, because `pca_and_tsne.csv` already carries the metadata
for exactly the test rows. Everything else needs data:

```bash
make data           # ~285 MB, unzips to 29k PNGs
```

| needs | analyses |
|---|---|
| `meta.csv` (whole-cohort metadata) | `cohort` |
| the image folder | `samples`, `baseline`, `attention` |
| `embeddings.csv` (regenerate with `mammo embed`) | `representation` |
| `best_mammo_model.ckpt` | `attention` |

### Command line

```bash
mammo sweep --backbones resnet50 densenet201 efficientnet_b3   # train, promote the best
mammo train --backbone resnet50 --epochs 50                    # one backbone
mammo train --backbone resnet18 --fast-dev-run                 # check the pipeline in seconds
mammo predict --tta 8                                          # score the test set
mammo embed                                                    # features + PCA/t-SNE
mammo grade image.png --json                                   # single image
mammo analyse --only performance subgroups                     # a subset of the analyses
```

Training is resumable — a sweep takes hours on one GPU and `last.ckpt` is written every
epoch, so a dropped session costs one epoch rather than the run.

### Reproducibility

`mammo predict` regenerates the committed `predictions.csv` to **max |Δp| = 1.5 × 10⁻⁵**
with 100% argmax agreement (the residual is CUDA-vs-MPS float arithmetic), which is what
keeps every number in this README tied to the checkpoint that produced it.

---

## Layout

```
src/mammo/
  config.py            paths, task constants, TrainConfig
  metadata.py          tabular loading at the right unit of observation
  metrics.py           ordinal metrics, calibration, bootstrap intervals
  imaging.py           breast segmentation, handcrafted intensity features
  plotting.py          the shared visual language for every figure
  dataset.py           torch Dataset + Lightning DataModule, augmentation
  models.py            backbones, classifier, TTA and embedding variants
  training.py          single run and multi-backbone sweep
  inference.py         predictions, embeddings, projections, single-image grading
  cli.py               the `mammo` command
analysis/
  samples.py           example images and the preprocessing chain
  cohort.py            who is in the dataset, and what confounds it
  performance.py       ordinal metrics, calibration, deferral
  aggregation.py       image vs breast vs exam scoring, self-consistency
  subgroups.py         subgroup performance with bootstrap intervals
  representation.py    linear probes on the frozen features
  baseline.py          14 handcrafted features vs the CNN
  attention.py         Grad-CAM
tests/                 56 tests, no dataset required
results/
  figures/             every figure in this README
  tables/              the numbers behind them
  metrics.json         all headline numbers in one file
output/mammo-net/
  predictions.csv      test-set posteriors (committed - the analyses need it)
  pca_and_tsne.csv     projections + metadata (committed)
```

## The model

Three ImageNet backbones fine-tuned end to end (ResNet-50, DenseNet-201,
EfficientNet-B3); ResNet-50 won on validation AUC and is used throughout. Adam at 5e-5
with step decay, batch 256, early stopping on validation AUC, best epoch 13.
Cross-entropy with `label_smoothing=0.1` and an imbalanced sampler to counter the 8:1
class skew.

Augmentation: brightness/contrast jitter, Gaussian blur and noise, random erasing,
horizontal flip, affine translation/shear/rotation, and elastic deformation — the last
because breast tissue is genuinely deformed by the compression paddle, differently at
every visit. Flips are horizontal only: a vertical flip would put the pectoral muscle at
the bottom of an MLO view, an orientation that never occurs in screening.

Preprocessing keeps the largest bright connected component, which drops the air gap and
the laterality markers burnt into the corners.

![Preprocessing](results/figures/preprocessing.png)

---

## Where this could go next

**Modelling**
- **An ordinal head** (CORAL/CORN, or regression with learned cut-points) instead of a
  4-way softmax. The confusion matrix is already almost tridiagonal and posterior-mean
  decoding beats argmax — the architecture is fighting the loss.
- **True multi-view fusion**: one model over all four images of an exam with attention
  pooling, rather than averaging posteriors afterwards. Averaging already buys 3 points;
  a joint model should buy more, and would attack the 17% self-disagreement directly.
- **Native resolution.** 128×96 is roughly a postage stamp, and the B-vs-C boundary is a
  texture judgement — exactly what downsampling destroys.
- **Implant-aware training** — implants are 83% decodable from the features already, so
  detect them and route to a separate head, or oversample them heavily.
- **Self-supervised pretraining** (SimCLR/DINO) on all 29k images before fine-tuning;
  ImageNet weights are a strange prior for a grayscale X-ray.

**Evaluation and trust**
- **Leave-one-scanner-out splits.** Every test scanner also appears in training, so the
  current number measures in-distribution accuracy only — and one device contributes 80%
  of all images. The probes say a domain gap is there to be found.

  ![Scanner composition](results/figures/scanner_composition.png)

- **Self-consistency as a first-class metric**, tracked alongside accuracy. It needs no
  labels and maps onto what a radiologist would actually notice.
- **Position against human agreement.** Reader-vs-reader kappa on BI-RADS density is
  commonly ~0.6–0.7; an exam-level 0.79 is worth framing against that rather than against 1.0.

**Clinical questions the metadata supports**
- **Risk modelling** — density + age → cancer. Underpowered here (the power calculation is
  in `analysis/cohort.py`), but the pipeline is the interesting part.
- **Masking**: are cancers harder to detect in dense breasts? That is the actual clinical
  reason density gets reported, and this dataset has both labels.
- **Automated QC**: flag mispositioned MLO views (pectoral muscle not reaching nipple
  level) — an unglamorous, genuinely useful screening-programme task.
- **Scanner drift monitoring**: track the predicted density distribution per device over
  time as a quality-assurance signal, which needs no labels at all.

---

## Data and licence

The RSNA data is **not redistributed here**. It is a public, de-identified research
dataset; `make data` fetches the preprocessed subsample.

Nothing in this repository is a medical device or clinical advice.

Licensed under the [MIT License](LICENSE).

*Acknowledgement: the project grew out of a teaching exercise at Imperial College London,
and the dataset class and Lightning scaffolding started from the skeleton provided there.*
