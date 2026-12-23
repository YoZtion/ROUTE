# ROUTE: Revealing Image Generator Fingerprints Through Representation Transitions

## 📖 Introduction

This repository contains the official implementation of the paper **"ROUTE: Revealing Image Generator Fingerprints Through Representation Transitions"**.

[![ROUTE framework showing offline RPC-Adapter training, few-shot support adaptation, and two-stage query inference](assets/framework.png)](assets/framework.png)

## 🛠️ Installation

```bash
git clone https://github.com/YoZtion/ROUTE.git
cd ROUTE

conda create -n route python=3.10 -y
conda activate route
pip install -r requirements.txt
```

## 📂 Data Preparation

```text
datasets/
├── GenImage/
│   ├── ADM/
│   │   ├── train/
│   │   │   ├── ai/
│   │   │   └── nature/
│   │   └── val/
│   │       ├── ai/
│   │       └── nature/
│   └── ...
└── WildFake/
    ├── train/
    │   ├── ADM/
    │   ├── coco/
    │   └── ...
    └── test/
        ├── ADM/
        ├── coco/
        ├── imagenet/
        └── ...
```


## 📦 Model Weights

Download `RPC.zip` for training and evaluation. For pretrained evaluation, also download the archive for your dataset. Extract the archives in the repository root.

| Weights | Baidu Netdisk (code `1234`) | Google Drive |
| --- | --- | --- |
| RPC-Adapter | [download](https://pan.baidu.com/s/1bNLWgUpAzfFfZAR1UBML1g?pwd=1234) | [download](https://drive.google.com/file/d/1mCNvHvd5MYuX5Q0Z8M-kP2GPrIOPGYFp/view?usp=sharing) |
| GenImage | [download](https://pan.baidu.com/s/1bQ9Xtg4y4saMz4zb8oCj8Q?pwd=1234) | [download](https://drive.google.com/file/d/1Mdz6OvBv8LHX-LWjabARk0oGzWNoQCd7/view?usp=sharing) |
| WildFake | [download](https://pan.baidu.com/s/1uiUQhKx1Y28IT9kzDjWAgA?pwd=1234) | [download](https://drive.google.com/file/d/1r2OCsWPDquSpDv8c6ZejEVwU0Y991ULm/view?usp=sharing) |


## 📈 Evaluation with Pretrained Models

```bash
python test.py genimage \
  --genimage ./datasets/GenImage

python test.py wildfake \
  --wildfake ./datasets/WildFake
```

## 🚀 Training

### GenImage

```bash
python train.py genimage \
  --genimage ./datasets/GenImage \
  --seed 42 \
  --out runs/genimage
```

### WildFake

```bash
python train.py wildfake \
  --wildfake ./datasets/WildFake \
  --seed 42 \
  --out runs/wildfake
```
