# SECOS++: Semantic Capture for Rigorous Classification in Open-World Semi-Supervised Learning++

This work builds on [SECOS](https://github.com/ganchi-huanggua/OSSL-Classification).

Before running the code, make sure you:

1. Download the training datasets under the `datasets` directory.
2. Download CLIP-ViT-H-14-laion2B-s32B-b79K and ViT-B-16.pt released by OpenCLIP, and download `c-radio_v3-b` released by NVlabs together with its [source repository](https://github.com/NVlabs/RADIO).
3. Create a virtual environment and install the corresponding Python libraries (see [environment.yml](environment.yml)).
4. Adjust the paths in `train_script.sh` so that they point to your datasets. The pretrained-model directory is `pretrained`.

To run:

```bash
bash train_script.sh
```

## 1. RADIO Usage

### 1.1 Dependency Check

`models/radio_utils.py` does not implement the RADIO backbone directly. Instead, it loads the model through `hubconf.py` from the local repository, whose path is hard-coded as `RADIO_REPO_DIR = ~/ltl/NVlabs_RADIO_main`. Because `hubconf.py` depends on the entire `radio/` package (about 31 Python files), copying only a few files into `models/` is not enough — the full source must be cloned.

### 1.2 Obtaining the RADIO Source

```bash
cd ~/ltl
git clone https://github.com/NVlabs/RADIO.git NVlabs_RADIO_main
```

If the source is placed elsewhere, update `RADIO_REPO_DIR` accordingly.

### 1.4 Downloading the C-RADIOv3 Weights

Run the following command in the root directory of `OSSL-Classification`:

```bash
python -c "from models.radio_utils import download_radio_checkpoint; download_radio_checkpoint('c-radio_v3-b', 'pretrained')"
```

The weight file is saved to `OSSL-Classification/pretrained/c-radio_v3-b_half.pth.tar` by default.

### 1.5 Switching Model Versions

`train.py` uses `c-radio_v3-b` by default. `load_radio()` also supports `c-radio_v3-h`, but the training entry point does not yet register a `--radio-version-student` CLI argument. To switch, set `args.radio_version_student` before calling `adapter_radio()`, or add the corresponding CLI argument yourself.

## 2. ImageNet-100 (CMC Split) Dataset Download

### 2.1 Data Source

The ImageNet-100 used in the paper is the 100-class split from the CMC paper, consistent with the **SimGCD** paper (the SECOS paper presumably uses the same one).
This project uses [asafaa/imagenet100-cmc](https://huggingface.co/datasets/asafaa/imagenet100-cmc) on HuggingFace.

### 2.2 Download Method

Download with `huggingface_hub` (about 8.5GB):

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'asafaa/imagenet100-cmc', repo_type='dataset',
    local_dir='/path/to/imagenet100_cmc/_zips',
    allow_patterns=['*.zip','Labels.json','selected_synsets.txt','stats.json'],
    max_workers=8,
)
"
```

Unzip and verify (the download is complete when the number of images per class matches `stats.json`):

```bash
cd /path/to/imagenet100_cmc
for z in _zips/*.zip; do unzip -q -o "$z" -d .; done
mv _zips/Labels.json _zips/selected_synsets.txt _zips/stats.json . && rm -rf _zips
```

## 3. Static Pseudo-Labels

After one training run, subsequent runs that do not affect the pseudo-label generation parameters will reuse the cached files. If you need to retrain to produce different experimental results, delete the cache files (e.g. `./datasets/cifar100/pseudo_labels_auto_schema5_lbl50_novel50_split44007.pkl`).

## 4. Source Code Locations of the Improvements in the Paper

- RADIO student architecture: `adapter_radio`/`CLIPRadioAdapter` in `models/adapter_radio.py`, and `RadioImageEncoder`/`AdapterResidualBlock` in `models/radio_utils.py`.
- Top-k pseudo-label generation and caching: `get_pseudo_labels` in `datasets/datasets.py`.
- Candidate sets and teacher/student evidence fusion: `select_intra_candidate_labels`, `select_inter_candidate_labels`, and `select_student_weighted_pseudo_labels` in `utils/utils.py`.
- Supplemental loss integration: `train` in `train.py`.
