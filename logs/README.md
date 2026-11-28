# Training logs

Small artefacts of every run reported in the paper (no checkpoints). Run names match the commands in the main README.

```
ssl/<run>/args.json, log.jsonl     self-supervised pre-training: arguments and per-epoch log (loss, k-NN monitor)
cls/<run>_f<k>/                    fine-tuning on fold k: args.json, log.jsonl, result.json (test metrics, final epoch)
probe/<run>/result.json            frozen-feature evaluation (k-NN, linear probe, effective rank, alignment, uniformity)
analysis/                          McNemar tests, confusion matrices, t-SNE coordinates, BN-statistics experiment
bench/bench_a100.json              parameters, GFLOPs, throughput and latency on one A100
summary.json                       all numbers used in the tables of the paper
```

Pre-training runs: `sim` (SimSiam), `intra` (SimSiam + intra-image Mixup), `byol`, `ours` (ABMix). Ablations: `intra_ema`, `p_mixfix`, `p_mixcur`, `p_mixcurbal` (cumulative path), `ours_noema`, `ours_nobal`, `ours_fixed`, `ours_down`, `ours_cutmix`, `ours_nohw`, `ours_nofbn` (leave one component out), `pilot_*` (initialisation pilot on fold 0).

Fine-tuning names: `c16f_<init>_<variant>` for the 16-class five-fold protocol, `c16t_` / `c23t_` for the official two-fold protocol with 16 / 23 classes, `lf01`-`lf25` for 1-25% of the labels.
