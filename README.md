# ABMix

Code for **ABMix: Adaptive and Balanced Cross-Frame Mixing for Self-Supervised Gastrointestinal Endoscopy Classification**.

ABMix is a Siamese self-supervised pre-training objective for endoscopy images. The second view of a frame is mixed (Mixup or CutMix) with a view of a different frame drawn from rare clusters of an online codebook; a momentum target network supplies λ-weighted targets for both frames, and the share of the partner frame grows from easy to hard during training. The encoder, DeepTokenEncoder, follows the CoAtNet-0 layout and starts from ImageNet-1k weights, which are protected during pre-training by frozen batch-normalisation statistics and a one-epoch head warm-up. Fine-tuning (ABMix-FT) uses the same mixing with class-balanced partners.

## Repository layout

```
src/common/     data loading, GPU augmentation and mixing, encoders and heads, utilities
src/data/       builds the uint8 image caches from the HyperKvasir JPEG files
src/ssl/        self-supervised pre-training (SimSiam, intra-image Mixup, BYOL, ABMix and its ablations)
src/ft/         fine-tuning and evaluation on HyperKvasir-labelled (16 or 23 classes, 5-fold or official 2-fold)
src/eval/       frozen-feature probes (k-NN, linear), representation diagnostics, speed benchmark, result tables
weights/        pre-trained encoders (ABMix and the Siamese baselines)
logs/           arguments, training logs and results of every run in the paper
```

## Installation

Python 3.11 and a CUDA GPU are required.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data

1. Download HyperKvasir from https://datasets.simula.no/hyper-kvasir/ and place `labeled-images/` and `unlabeled-images/` in `data/hyperkvasir/`.
2. Put the split files distributed with HyperKvasir (`2_fold_split.csv`, `5_fold_split.csv`) in `data/splits/`.
3. Build the caches (images resized once to 256×256 and stored as uint8 arrays):

```bash
python src/data/prepare_cache.py --only ssl,cls
```

## Usage

All commands run from `src/`. Outputs are written to `runs/`.

Pre-training with ABMix (one A100, about 95 minutes):

```bash
cd src
python ssl/train_ssl.py --name abmix --method abmix --head_warm 1 --epochs 20 --subset 0.5 --bs 128
```

Other objectives: `--method simsiam`, `--method intra_mixup`, `--method byol`. Every component of ABMix is a flag (`--ema`, `--mix`, `--curriculum`, `--balanced`), so each ablation is a single run.

Fine-tuning on fold 0 of the 16-class five-fold protocol, with the attention head:

```bash
python ft/train_cls.py --name abmix_attn_f0 --backbone dte --init ../runs/ssl/abmix/final.pth --fold 0 --head attn
```

Use `--init imagenet` for the ImageNet-initialised encoder without SSL, `--split two` for the official two-fold protocol, `--protocol 23` for all 23 classes and `--label_frac 0.01` for label-efficiency runs.

Frozen-feature evaluation:

```bash
python eval/probe.py --name pr_abmix --backbone dte --init ../runs/ssl/abmix/final.pth
```

`src/eval/aggregate.py` collects the results in `runs/` into the tables of the paper.

## Pre-trained weights

`weights/` contains the DeepTokenEncoder weights after 20 epochs of pre-training (encoder only, float16), for ABMix and the three Siamese baselines of the paper:

| File | Pre-training | Frozen k-NN accuracy (%) |
|---|---|---|
| `abmix_dte.pth` | ABMix | 78.64 |
| `byol_dte.pth` | BYOL | 76.71 |
| `simsiam_dte.pth` | SimSiam | 72.94 |
| `intra_mixup_dte.pth` | SimSiam + intra-image Mixup | 70.16 |

They load directly with `--init`, for example `python ft/train_cls.py --name abmix_attn_f0 --backbone dte --init ../weights/abmix_dte.pth --fold 0 --head attn`.

## Training logs

`logs/` holds the arguments, per-epoch logs and test results of every run reported in the paper; see `logs/README.md`.

## License

MIT, see `LICENSE`.

## Citation

The paper is under review. Citation details will be added after publication.

## Acknowledgements

HyperKvasir is provided by Borgli et al., Scientific Data 7, 283 (2020), under CC BY 4.0. Model definitions use [timm](https://github.com/huggingface/pytorch-image-models).
