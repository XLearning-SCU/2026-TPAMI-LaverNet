# LaverNet: Lightweight All-in-one Video Restoration via Selective Propagation (TPAMI 2026)

Haiyu Zhao, Yiwen Shan, Wangmeng Zuo, Yuanbiao Gou*, and Xi Peng*

[Paper](https://ieeexplore.ieee.org/abstract/document/11774959)

## Installation

```bash
git clone https://github.com/XLearning-SCU/2026-TPAMI-LaverNet.git LaverNet
cd LaverNet

conda create -n lavernet python=3.9 -y
conda activate lavernet
python -m pip install -r requirements.txt
```

## Data and pretrained models

TUD-Common:

- Training data: [DAVIS official website](https://davischallenge.org/davis2016/code.html)
- Test data: [Google Drive](https://drive.google.com/drive/folders/1NIV4YSMhBJfjQu2SNQgvuluTAZDeFXH6?usp=sharing)
- Complete dataset: [Baidu Netdisk](https://pan.baidu.com/s/1IB-FKMA7gyGetY584WLO5Q?pwd=ftud) (extraction code: `ftud`)

TUD-Weather:

- [Dropbox](https://www.dropbox.com/scl/fi/xapi3vyd1vgk9bz19ro3z/TUD_Weather.tar?rlkey=vo31yojur9bw1i3q1k8tugbpe&st=sw6ftyp9&dl=0)
- [Baidu Netdisk](https://pan.baidu.com/s/1Mno75zKaG1_RzVsWBot1WA?pwd=ftud) (extraction code: `ftud`)

The release includes both checkpoints under [pretrain_models/](pretrain_models/): `LaverNet_TUDCommon.pth` for TUD-Common and `LaverNet_TUDWeather.pth` for TUD-Weather.

## Dataset preparation

For TUD-Common, the training loader synthesizes noise, blur, JPEG compression, and video compression online from GT videos in `TUD_Common/train/DAVIS/`. TUD-Weather uses paired LQ and GT videos in `TUD_Weather/train/input/` and `TUD_Weather/train/GT/`. Training sequence lists are included in [data/meta_info/](data/meta_info/).

For paired testing, the LQ and GT roots must contain matching video folders and frame names:

```text
test/
├── LQ/video_001/*.jpg
└── GT/video_001/*.jpg
```

The TUD-Weather test set must retain the following directory structure:

```text
TUD_Weather/test/
├── RainMotion/
│   ├── Main_RainMotion/
│   └── GT_RainMotion/
└── KITTISnow/
    ├── Main_KITTISnow/
    └── GT_KITTISnow/
```

## Testing

TUD-Common:

```bash
python test.py \
  --dataroot-lq /path/to/test/LQ \
  --dataroot-gt /path/to/test/GT
```

TUD-Weather (evaluates RainMotion and KITTISnow separately):

```bash
python test.py \
  --checkpoint pretrain_models/LaverNet_TUDWeather.pth \
  --weather-root /path/to/TUD_Weather/test
```

Add `--save-dir results/<test-name>` to save the restored frames.

## Training

```bash
python train.py --dataset common --root /path/to/TUD_Common --output runs/common
python train.py --dataset weather --root /path/to/TUD_Weather --output runs/weather
```

For two GPUs, set the batch size per GPU with `--batch-size`.

```bash
torchrun --standalone --nproc-per-node=2 train.py --dataset common \
  --root /path/to/TUD_Common --output runs/common_ddp --batch-size 1
```
