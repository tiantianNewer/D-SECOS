# SECOS++: Semantic Capture for Rigorous Classification in Open-World Semi-Supervised Learning++

论文 .改进源于：[SECOS](https://github.com/ganchi-huanggua/OSSL-Classification)

在运行代码前，请确保：

1. 下载datasets目录下的训练数据集
2. 下载OpenCLIP发布的CLIP-ViT-H-14-laion2B-s32B-b79K和ViT-B-16.pt;下载NVlabs发布的c-radio\_v3-b和克隆它的[源码仓库](https://github.com/NVlabs/RADIO)
3. 创建虚拟环境,下载对应的python库（可参考[environment.yml](environment.yml)）
4. 调整train\_script.sh中的路径,指向你的数据集。预训练模型目录为pretrained

如果嫌麻烦，可以让AI帮你搞哦！

运行：

```bash
bash train_script.sh
```

## 1.RADIO 使用说明

### 1.1 依赖判断

`models/radio_utils.py` 没有直接实现 RADIO 主干，而是通过本地仓库的 `hubconf.py` 加载模型，路径由 `RADIO_REPO_DIR` 固定为 `~/ltl/NVlabs_RADIO_main`。由于 `hubconf.py` 依赖整个 `radio/` 包（约 31 个 Python 文件），不能只复制少数文件到 `models/`，必须克隆完整源码。

### 1.2 获取 RADIO 源码

```bash
cd ~/ltl
git clone https://github.com/NVlabs/RADIO.git NVlabs_RADIO_main
```

如果源码放在其他位置，需要同步修改 `RADIO_REPO_DIR`。

### 1.4 下载 C-RADIOv3 权重

在 `OSSL-Classification` 根目录执行：

```bash
python -c "from models.radio_utils import download_radio_checkpoint; download_radio_checkpoint('c-radio_v3-b', 'pretrained')"
```

如果 Hugging Face 无法访问，先设置镜像再执行上述命令：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

权重文件默认保存到 `OSSL-Classification/pretrained/c-radio_v3-b_half.pth.tar`。

### 1.5 切换模型版本

`train.py` 默认使用 `c-radio_v3-b`。`load_radio()` 也支持 `c-radio_v3-h`，但训练入口尚未注册 `--radio-version-student` 命令行参数；如需切换，在调用 `adapter_radio()` 前设置 `args.radio_version_student`，或自行补充对应的 CLI 参数。

## 2. ImageNet-100（CMC 划分）数据集下载

### 2.1 数据源说明

论文使用的 ImageNet-100 是 CMC 论文的 100 类划分,与**SimGCD**论文保持一致（SECOS论文应该也是用的这个）。
本项目使用 HuggingFace 上的 [asafaa/imagenet100-cmc](https://huggingface.co/datasets/asafaa/imagenet100-cmc)

### 2.2 下载方法

服务器无法直连 HuggingFace 时，使用 hf-mirror 镜像下载（约 8.5GB）：

```bash
HF_ENDPOINT=https://hf-mirror.com python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'asafaa/imagenet100-cmc', repo_type='dataset',
    local_dir='/path/to/imagenet100_cmc/_zips',
    allow_patterns=['*.zip','Labels.json','selected_synsets.txt','stats.json'],
    max_workers=8,
)
"
```

解压并核对（每类图片数与 `stats.json` 一致即为完整）：

```bash
cd /path/to/imagenet100_cmc
for z in _zips/*.zip; do unzip -q -o "$z" -d .; done
mv _zips/Labels.json _zips/selected_synsets.txt _zips/stats.json . && rm -rf _zips
```

## 3. 静态伪标签说明

训练一次后，后面不影响伪标签生成参数的训练会复用前面的缓存文件，如果需要重新训练生成不同的实验结果，需要删除缓存文件（如：./datasets/cifar100/pseudo\_labels\_auto\_schema5\_lbl50\_novel50\_split44007.pkl）。

## 4. 论文提到的改进对应源码位置

- RADIO 学生架构：`models/adapter_radio.py` 的 `adapter_radio`/`CLIPRadioAdapter`，`models/radio_utils.py` 的 `RadioImageEncoder`/`AdapterResidualBlock`。
- Top-k 伪标签生成与缓存：`datasets/datasets.py` 的 `get_pseudo_labels`。
- 候选集与教师/学生证据融合：`utils/utils.py` 的 `select_intra_candidate_labels`、`select_inter_candidate_labels` 和 `select_student_weighted_pseudo_labels`。
- supplemental loss 接入：`train.py` 的 `train`。

