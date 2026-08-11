# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SECOS (CVPR'26) — Open-world semi-supervised image classification. Given partially labeled data with known classes, the model must classify both known and novel (unseen during labeled training) classes. Uses CLIP dual-model architecture with adapter-based fine-tuning.

## Commands

```bash
# Train on CIFAR-10 with original CLIP models (default)
python train.py --dataset cifar10 --data-root /home/dell/ltl/Data/dataset

# Train on CIFAR-10 with RADIO student + OpenCLIP teacher (recommended)
python train.py --dataset cifar10 --data-root /home/dell/ltl/Data/dataset \
    --model-type adapter_radio

# Key hyperparameters
python train.py --dataset cifar10 --data-root /home/dell/ltl/Data/dataset \
    --model-type adapter_radio \
    --epochs 100 --batch-size 32 --lr 0.001 \
    --lbl-percent 50 --novel-percent 50 \
    --temperature 0.07

```

## Architecture

### Dual-Model Design

Two model types are available via `--model-type`:

| Type | Student | Teacher | File |
|------|---------|---------|------|
| `adapter_openai` (default) | CLIP ViT-B/16 + AdaptFormer | OpenCLIP ViT-H-14 (zero-shot) | `models/adapter_openai.py` |
| `adapter_radio` | C-RADIOv3-B + Projection MLP | OpenCLIP ViT-H-14 (zero-shot) | `models/adapter_radio.py` |
| `adapter_radio_full` | C-RADIOv3-B + Projection MLP | C-RADIOv3-H + Projection MLP | `models/adapter_radio.py` + `models/teacher_radio.py` |

**Original models:**

| Role | Model | File | Frozen? |
|------|-------|------|---------|
| **Student** | CLIP ViT-B/16 + AdaptFormer adapter | `models/adapter_openai.py` | All CLIP weights frozen; only adapter + adapter_proj trained |
| **Teacher** | OpenCLIP ViT-H-14 (zero-shot) | `models/adapter_open_clip.py` | Fully frozen, no adapter used at inference |

**RADIO models:**

| Role | Model | File | Frozen? |
|------|-------|------|---------|
| **Student** | C-RADIOv3-B + Projection MLP | `models/adapter_radio.py` | RADIO + CLIP text frozen; only ProjectionHead trained (~4-8M params) |
| **Teacher** | OpenCLIP ViT-H-14 (zero-shot) | `models/adapter_open_clip.py` | Same as original — preserves zero-shot for pseudo-labels |

The RADIO teacher (`models/teacher_radio.py`, experimental) trains a projection on labeled data (warmup),
then uses it for zero-shot.

### Data Flow (train.py)

1. **Dataset split** (`datasets/datasets.py` → `datasets/cifar.py` etc.): Splits data into labeled (known classes only), unlabeled (all classes), and test sets (known/novel/all)
2. **Pseudo-labeling** (`datasets/datasets.py:get_pseudo_labels`, called from `train.py`): Teacher zero-shot inference on all unlabeled data; top-k confident novel-class predictions become pseudo-labels via `PseudoLabelDataset`. **Deterministic** cached to `datasets/{dataset}`. Cache is skipped for `adapter_radio_full` (warmup-trained teacher varies per run). Delete the pkl to force regeneration.
3. **Training loop** : Student trained with cross-entropy on labeled + pseudo-labeled + unlabeled batches; teacher provides candidate pseudo-labels via intra/inter-class thresholding on-the-fly

### Key Components

- **AdaptFormer** (`adapter_openai.py:81-101`): LayerNorm → Linear(dim→bottle_dim) → GELU → Linear(bottle_dim→dim) with learnable scale; inserted after each ViT transformer block's MLP
- **ImageEncoder** (`adapter_openai.py:137-179`): Wraps ViT visual encoder, replacing transformer blocks with AdapterResidualBlocks that add AdaptFormer residual
- **Text features**: Pre-computed once from GPT-3 generated prompts (`gpt3_prompts/`), averaged per class, stored as `original_text_features`
- **TransformWS224** (`datasets/utils.py`): Each image produces 3 views — origin (resize+crop), weak (RandAug), strong (RandAug)
- **Split files** (`random_splits/`): Pickle files caching labeled/unlabeled splits per dataset

### Candidate Pseudo-label Selection (utils/utils.py)

Three-stage filtering in the training loop:
1. `compute_tau()` — alpha-quantile threshold on max confidences
2. `select_intra_candidate_labels()` — per-sample cumulative confidence threshold
3. `select_inter_candidate_labels()` — per-class beta-quantile threshold
4. `merge_candidate_labels()` — intersection of intra and inter candidates

### Supported Datasets

cifar10, cifar100, svhn, tinyimagenet, oxfordpets, oxfordflowers, aircraft, stanfordcars, imagenet100, herbarium, cub

### Pretrained Models

- **ViT-B-16.pt**: Downloaded by `models/clip/clip.py:_download()` from OpenAI CDN → `./pretrained/ViT-B-16.pt`
- **ViT-H-14**: Downloaded by `open_clip` from HuggingFace `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` → `./pretrained/models--laion--CLIP-ViT-H-14-laion2B-s32B-b79K/`
- **c-radio_v3-b_half.pth.tar**: Downloaded via `models/radio_utils.download_radio_checkpoint()` from HF mirror → `./pretrained/`
- **c-radio_v3-h_half.pth.tar**: Same method → `./pretrained/`
- RADIO source repo at `~/ltl/NVlabs_RADIO_main/`

### RADIO Architecture Details

RADIO is a pure vision model (no text encoder). To integrate with CLIP's text space:
- **Student** (`adapter_radio.py`): RADIO (frozen) → `ProjectionHead(summary_dim, 2048, 512)` (trainable) → CLIP text space
- CLIP text encoder (ViT-B/16) retained for class text prototypes
- `models/radio_utils.py` provides `load_radio()`, `download_radio_checkpoint()`, `ProjectionHead`, `RadioImageEncoder`
- RADIO expects input in [0, 1] range (handled by internal conditioner); resolution adapted to nearest valid multiple of `min_resolution_step`
- **Warning**: `torch.hub.load("NVlabs/RADIO")` requires GitHub access. The project bypasses this by importing `~/ltl/NVlabs_RADIO_main/hubconf.py` directly via `importlib`.

### Input Normalization (数据管道与模型分工)

The data pipeline **always emits [0, 1] tensors** (no Normalize) — normalization is the model's job:
- **CLIP-family models** (adapter_openai, adapter_open_clip, lora, coop): re-apply the dataset stats internally via `dataset_normalize_stats()` (datasets/utils.py) + `_in_mean/_in_std` buffers in `forward`. Input is byte-identical to the original pipeline's normalized input.
- **RADIO models** (adapter_radio, teacher_radio): no project-side normalization — RADIO's internal `InputConditioner` (in `~/ltl/NVlabs_RADIO_main/radio/input_conditioner.py`) applies OpenAI CLIP stats itself.

## Notes

- Conda env: **`LAST-ViT`** (`/home/dell/anaconda3/envs/LAST-ViT`, Python 3.11, PyTorch 2.12). Do NOT use `environment.yml`.
- The code asserts `img_size=224` in args; CIFAR images are upscaled from 32×32 to 224×224.
