# Reference-State Decoupling Regeneration for Restoring Image Editability

**ICLR 2027 | Official Implementation**

Xiaojing Chen<sup>1</sup>, Lei Yu<sup>1</sup>, Hui Zhang<sup>2</sup>, Xu Zhao<sup>1</sup>, Wan Jiang<sup>2</sup>

<sup>1</sup>Anhui University  
<sup>2</sup>Hefei University of Technology

## Overview

Protective perturbations can severely disrupt downstream image editing while remaining visually similar to clean images. Existing diffusion-based purification methods typically initialize generation from a noised protected image, causing image content and protective perturbations to enter the initial generative state together.

Our diagnostic experiments show that reducing the contribution of the protected image to the initial generative state improves editability restoration while maintaining comparable reconstruction fidelity.

Motivated by this finding, we propose **Reference-State Decoupling Regeneration (RSDR)**, which retains the protected image as a fixed reference while initializing the evolving pixel state from independent Gaussian noise. Time-dependent reference features guide the state trajectory through a lightweight modulation interface, enabling content-preserving regeneration in pixel space.

## Method

![Overview of RSDR](assets/framework.png)

*Overview of the proposed Reference-State Decoupling Regeneration framework.*

- **Reference-State Decoupling:** Explicitly separates state initialization from reference conditioning.
- **Parameter-Efficient Adaptation:** Incorporates time-dependent reference features through AdaLN modulation with only **9,504 trainable parameters**.
- **Mask- and Prompt-Free Purification:** Performs pixel-space regeneration in 25 sampling steps without requiring editing masks or text prompts during purification.

## Results

### Qualitative Results

![Qualitative comparisons](assets/results.png)

*Qualitative comparisons of editability restoration across purification methods.*

### Quantitative Results

Recovery scores reported in the paper on InpaintGuardBench under the seen-mask setting:

| Protection Method | Recovery ↑ |
|---|---:|
| PhotoGuard-Encoder | 0.7381 |
| PhotoGuard-Diffusion | 0.7651 |
| DiffusionGuard | 0.7313 |
| AdvPaint | 0.7850 |
| **Average** | **0.7549** |

RSDR achieves an average Recovery of **0.7549** under the seen-mask setting, outperforming the strongest baseline by **0.2445**, and achieves **0.6924** across unseen mask types.

Further experiments demonstrate its generalization across protection methods, editing masks, and downstream editors. Please refer to the paper for detailed comparisons and ablation studies.

## Installation

Clone the repository:

```bash
git clone https://github.com/Limes-Lab/RSDR.git
cd RSDR
```

Create the environment:

```bash
conda create -n rsdr python=3.10 -y
conda activate rsdr

python -m pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121

python -m pip install -r requirements.txt
```

We recommend Linux and a CUDA-compatible GPU with bfloat16 support.

## Pretrained Models

RSDR uses a frozen DeCo backbone, a Qwen3-1.7B text encoder, and a lightweight trained adapter.

| Model | Download |
|---|---|
| DeCo Backbone | [Hugging Face](https://huggingface.co/zehongma/DeCo/blob/main/t2i_DeCo.ckpt) |
| Qwen3-1.7B | [Hugging Face](https://huggingface.co/Qwen/Qwen3-1.7B) |
| RSDR Adapter (15,000 steps) | [Checkpoint](weights/rsdr_step15000.pt) |

### Download the Backbone

```bash
mkdir -p weights

curl --fail --location --retry 3 \
    https://huggingface.co/zehongma/DeCo/resolve/main/t2i_DeCo.ckpt \
    --output weights/backbone.ckpt
```

### Download the Text Encoder

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3-1.7B",
    local_dir="weights/Qwen3-1.7B"
)
PY
```

The RSDR adapter contains the six trained AdaLN parameter tensors, corresponding to 9,504 trainable parameters.

Organize the model weights as follows:

```text
weights/
├── backbone.ckpt
├── Qwen3-1.7B/
└── rsdr_step15000.pt
```

## Inference

### Single Image

```bash
python infer.py \
    --input /path/to/image.png \
    --output outputs/single
```

### Batch Inference

```bash
python infer.py \
    --input /path/to/images \
    --output outputs/purified
```

### Custom Model Paths

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --input /path/to/images \
    --output outputs/purified \
    --base /path/to/backbone.ckpt \
    --text-encoder /path/to/Qwen3-1.7B \
    --adapter weights/rsdr_step15000.pt
```

### Default Inference Settings

| Configuration | Value |
|---|---|
| Resolution | 512 × 512 |
| State Initialization | Independent Gaussian noise |
| Sampler | Second-order AdamLM |
| Sampling Steps | 25 |
| Time Shift | 3.0 |
| Guidance Scale | 4.0 |
| Text Prompt | Empty |
| Base Seed | 42 |

Input images are resized to the target resolution and processed individually. The inference settings and per-image random seeds are saved in `inference.json`.

For additional options, run:

```bash
python infer.py --help
```

## Training

### Data Preparation

In the paper, task adaptation uses 10,000 images from [FFHQ](https://github.com/NVlabs/ffhq-dataset) for training and 1,000 disjoint images for validation, with a data split seed of 42.

Prepare the training images in a directory. Images are resized and center-cropped to 512 × 512.

Optional captions can be provided through corresponding `.txt` files. The default caption is:

```text
A high-quality photo of a human face.
```

### Train RSDR

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
    --data /path/to/train_images \
    --output outputs/train
```

During adaptation, the pretrained backbone remains frozen, and only the AdaLN projections in three pixel-decoder blocks are optimized. Synthetic Gaussian noise and blur are applied to the reference images. The released trainer uses flow matching and an 8 × 8 YCbCr DCT frequency loss.

### Default Training Settings

| Configuration | Value |
|---|---|
| Resolution | 512 × 512 |
| Trainable Parameters | 9,504 |
| Optimizer | AdamW |
| Learning Rate | 1e-4 |
| Weight Decay | 0.01 |
| Batch Size | 8 |
| Gradient Accumulation Steps | 4 |
| Effective Batch Size | 32 |
| Optimization Steps | 15,000 |
| Gradient Clipping | 1.0 |
| Training Seed | 0 |

These are the default settings of the released training script.

### Memory-Efficient Training

```bash
python train.py \
    --data /path/to/train_images \
    --output outputs/train \
    --batch-size 1 \
    --accumulation 32
```

### Resume Training

```bash
python train.py \
    --data /path/to/train_images \
    --output outputs/train \
    --resume outputs/train/last.pt \
    --steps 20000
```

Use the same data and training configuration when resuming a checkpoint.

### Initialize from the Pretrained Adapter

```bash
python train.py \
    --data /path/to/train_images \
    --output outputs/finetune \
    --adapter weights/rsdr_step15000.pt
```

Training produces lightweight adapter checkpoints, resumable checkpoints, and configuration records.

For additional options, run:

```bash
python train.py --help
```

## Repository Structure

```text
RSDR/
├── assets/
│   ├── framework.png
│   └── results.png
├── weights/
│   └── rsdr_step15000.pt
├── model.py
├── diffusion.py
├── train.py
├── infer.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Reproducibility

This repository provides the core single-device training and inference pipelines of RSDR, together with the original trained adapter.

The released trainer retains the effective flow-matching and frequency-aware optimization objectives. The DINOv2 term recorded in the original training logs contributes zero gradient to the trainable adapter parameters and is omitted from the released trainer.

Validation of this release includes numerical consistency checks, full-resolution CPU inference, and a full-resolution training update. Full-schedule training and CUDA validation remain pending. The original benchmark protocol is described in the paper.

## Responsible Use

This work is intended for research on image protection robustness and authorized image restoration. Users should respect image ownership, privacy, consent, and applicable laws.

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{chen2027rsdr,
    title     = {Reference-State Decoupling Regeneration for Restoring Image Editability},
    author    = {Chen, Xiaojing and Yu, Lei and Zhang, Hui and Zhao, Xu and Jiang, Wan},
    booktitle = {International Conference on Learning Representations},
    year      = {2027}
}
```

## Acknowledgements

Our implementation builds upon [DeCo](https://github.com/Zehong-Ma/DeCo), which acknowledges contributions from [PixNerd](https://github.com/MCG-NJU/PixNerd) and [DDT](https://github.com/MCG-NJU/DDT). We use [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) as the text encoder.

We thank the authors of these projects for making their work publicly available.

## License

The RSDR code is released under the [MIT License](LICENSE). Third-party code, pretrained models, and datasets remain subject to their respective licenses and terms of use.
