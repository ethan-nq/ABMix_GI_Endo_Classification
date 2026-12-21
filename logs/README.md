# Training logs

Small artefacts of every run reported in the paper (no checkpoints besides `weights/`).

```
ssl/<run>/args.json, log.jsonl      pre-training: arguments and per-epoch log (loss, minutes per epoch, k-NN monitor)
cls/<data>_<run>_f<k>/              fine-tuning on test fold k: args.json, log.jsonl, result.json (test metrics, last epoch)
probe/<run>/result.json             frozen features: k-NN and linear macro-F1 / accuracy per dataset (mean and s.d. over folds)
bench/bench_a100.json               parameters, GFLOPs, throughput and latency on one A100; minutes per pre-training epoch
summary.json                        every number used in the tables of the paper
```

Run names follow the job lists in `jobs/`: `<method>` (20 epochs), `<method>_e100` (100 epochs), `abl_*` (ablations),
`<method>_dten|r50|vits` (other encoders), `*_dten_kd_e100` (compact encoder against the frozen ABMix network;
`abmix_dten_kd_e100` is ABMix-S), `*_kc` / `*_ucf` (pre-training on Kvasir-Capsule videos / UCF101).
Data prefixes: `hk_g5_16` HyperKvasir, `kc_vg2` Kvasir-Capsule, `gv_g5` GastroVision, `kv2_g5` Kvasir v2, `ucf_s1` UCF101.
