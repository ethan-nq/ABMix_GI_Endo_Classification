# ABMix (IMAVIS version)

Code, splits, logs and weights for **Adaptive and Balanced Cross-Frame Mixing for Self-Supervised Representation Learning in Gastrointestinal Endoscopy** (submitted to *Image and Vision Computing*).

ABMix is a BYOL-type self-supervised objective for endoscopy video. Temporal neighbours within a window Δ(t) are the positive pairs; a parameter-free batch-rank gate drops neighbours whose content has changed; anchors and mixing partners are balanced over the clusters of an online codebook without labels; and the second view is mixed (Mixup or CutMix) with a partner whose share grows from easy to hard. ABMix-S trains the compact DTE-N encoder with the same objective against the frozen 100-epoch ABMix encoder.

## Repository layout

```
src/common/     datasets and splits registry, GPU augmentation and mixing, encoders and heads, utilities
src/data/       caches of the five datasets, perceptual hashes, embeddings, leakage-aware splits
src/ssl/        pre-training (ABMix, BYOL, SimCLR, MoCo v3, SimSiam, DINO, Mixup baselines, ablations, ABMix-S)
src/ft/         fine-tuning and evaluation on the grouped folds
src/eval/       frozen-feature probes, speed benchmark, tables of the paper
scripts/        make_jobs.py writes the job lists in jobs/
jobs/           one command per line for every run of the paper
data/splits/    split files (with the near-duplicate groups) and pre-training keep-masks
weights/        released encoders (ABMix DTE, ABMix-S DTE-N)
logs/           arguments, training logs and results of every run
```

## Installation

Python 3.11, a CUDA GPU and `ffmpeg` (for decoding videos) are required.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data

Download the public datasets into `data/`:

| Dataset | Source | Expected path |
|---|---|---|
| HyperKvasir | https://datasets.simula.no/hyper-kvasir/ | `data/hyperkvasir/{labeled-images,unlabeled-images,labeled-videos}` |
| Kvasir-Capsule | https://osf.io/dv2ag/ | `data/raw/kvasir_capsule/{labelled_images,unlabeled_videos}` |
| GastroVision | https://osf.io/84e7f/ | `data/raw/gastrovision/Gastrovision/<class>/` |
| Kvasir v2 | https://datasets.simula.no/kvasir/ | `data/raw/kvasir_v2/kvasir-dataset-v2/<class>/` |
| UCF101 | https://www.crcv.ucf.edu/data/UCF101.php | `data/raw/ucf101/.../UCF-101/` |

Build the 256×256 uint8 caches (run from the repository root):

```bash
python src/data/prepare_cache.py --only ssl,cls          # HyperKvasir images
python src/data/prep_video_frames.py hk_video             # HyperKvasir video frames (pre-training pool)
python src/data/prep_video_frames.py kc_video             # Kvasir-Capsule video frames
python src/data/prep_video_frames.py ucf101
python src/data/prep_labelled.py kv2; python src/data/prep_labelled.py kc; python src/data/prep_labelled.py gv
```

The split files of the paper are in `data/splits/` and are matched to the caches by file name and index. To rebuild them, compute hashes and embeddings (`src/data/hash_cache.py`, `src/data/embed_cache.py`) and run `src/data/make_splits.py`.

## Usage

Every run of the paper is one line of a file in `jobs/`. Run a line from `src/` after removing its `[out=...]` / `[req=...]` prefixes (they mark the output file and the inputs the run needs). Examples:

```bash
cd src
# ABMix, 100 epochs (one A100, about 7 hours including the k-NN monitor)
python ssl/train_ssl.py --name abmix_e100 --method abmix --epochs 100 --samples_per_epoch 64000 --eval_every 10 --save_every 10
# ABMix-S: compact DTE-N against the frozen ABMix encoder
python ssl/train_ssl.py --name abmix_dten_kd_e100 --method abmix --backbone dte_n --kd_teacher ../runs/ssl/abmix_e100/final.pth --kd_backbone dte --epochs 100 --samples_per_epoch 64000 --eval_every 10 --save_every 10
# fine-tuning on HyperKvasir, fold 0
python ft/train_cls.py --name hk_g5_16_abmix_e100_f0 --data hk/g5_16 --fold 0 --backbone dte --init ../runs/ssl/abmix_e100/final.pth
# frozen features on the four endoscopy datasets
python eval/probe.py --name pr_abmix_e100 --backbone dte --init ../runs/ssl/abmix_e100/final.pth --data hk/g5_16,kc/vg2,gv/g5,kv2/g5
```

`python src/eval/aggregate.py` collects `runs/` into the tables of the paper and `runs/summary.json`.

## Pre-trained weights

Encoder only, float16; they load directly with `--init`.

| File | Encoder | Pre-training | Params | Mean fine-tuning macro-F1 (4 datasets) |
|---|---|---|---|---|
| `weights/abmix_dte.pth` | DTE (`--backbone dte`) | ABMix, 100 epochs | 26.7 M | 70.3 |
| `weights/abmix_s_dten.pth` | DTE-N (`--backbone dte_n`) | ABMix-S, 100 epochs | 14.6 M | 70.9 |

Example: `python ft/train_cls.py --name hk_g5_16_abmixs_f0 --data hk/g5_16 --fold 0 --backbone dte_n --init ../weights/abmix_s_dten.pth`.

## Training logs

`logs/` holds the arguments, per-epoch logs and test results of every run reported in the paper; see `logs/README.md`.

## License

MIT, see `LICENSE`. The datasets keep their own licences.

## Citation

The paper is under review. Citation details will be added after publication.

## Acknowledgements

HyperKvasir, Kvasir-Capsule, Kvasir v2 and GastroVision are provided by their authors under open licences; UCF101 by the University of Central Florida. Model definitions use [timm](https://github.com/huggingface/pytorch-image-models).
