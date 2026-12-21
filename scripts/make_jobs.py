#!/usr/bin/env python
"""Generate the job files of the IMAVIS study (run by scripts/job_queue.py from src/).

Outputs
  SSL    runs/ssl/<name>/final.pth                      (pre-training, one per objective / ablation / backbone / pool)
  probe  runs/probe/<name>/result.json                  (frozen features on every labelled set)
  FT     runs/cls/<data>_<init>_<variant>_f<k>/result.json
Every comparison uses the same encoder, pool, augmentation, optimiser and number of updates (SSL), and the same
fine-tuning recipe (40 epochs, AdamW, ABMix-FT); the final epoch is always reported.
"""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JOBS = os.path.join(ROOT, "jobs")
SSL_COMMON = "--epochs 20 --samples_per_epoch 64000 --eval_every 5"

# ---------------------------------------------------------------------------------------------
# pre-training on the HyperKvasir pool (unlabelled images + video frames), DTE encoder
SSL = {
    # objectives (Table: SSL comparison)
    "byol": "--method byol",
    "simsiam": "--method simsiam",
    "simclr": "--method simclr",
    "mocov3": "--method mocov3",
    "dino": "--method dino",
    "mixup": "--method byol --mix both --ratio beta --balanced 0",       # BYOL + random-partner Mixup/CutMix
    "intramix": "--method intramix",                                      # SimSiam + intra-image Mixup
    "abmix": "--method abmix",                                            # ours
    # ablation of ABMix (one component removed or replaced at a time)
    "abl_nocf": "--method abmix --cross_frame 0",
    "abl_nogate": "--method abmix --gate_q 0",
    "abl_noanchor": "--method abmix --bal_anchor 0",
    "abl_nopartner": "--method abmix --balanced 0",
    "abl_nobal": "--method abmix --bal_anchor 0 --balanced 0",
    "abl_nomix": "--method abmix --mix none",
    "abl_ratiofix": "--method abmix --ratio fixed --fixed_r 0.5",
    "abl_gapfix": "--method abmix --gap_curriculum fixed",
    "abl_pairvideo": "--method abmix --pair video",
    "abl_paircluster": "--method abmix --pair cluster",
    # backbones (size / generality)
    "byol_dten": "--method byol --backbone dte_n",
    "abmix_dten": "--method abmix --backbone dte_n",
    "byol_r50": "--method byol --backbone resnet50",
    "abmix_r50": "--method abmix --backbone resnet50",
    "byol_vits": "--method byol --backbone vits16",
    "abmix_vits": "--method abmix --backbone vits16",
}
MAIN = ["abmix", "byol", "simsiam", "simclr", "dino", "mocov3", "mixup", "intramix"]
ABL = [k for k in SSL if k.startswith("abl_")]
BACKBONES = {"dten": "dte_n", "r50": "resnet50", "vits": "vits16"}
# other pools: capsule videos (Kvasir-Capsule) and UCF101 (non-endoscopic video, generality)
POOL_SSL = {
    "byol_kc": "--method byol --pool kc --monitor kc/vg2",
    "abmix_kc": "--method abmix --pool kc --monitor kc/vg2",
    "byol_ucf": "--method byol --pool ucf --monitor ucf/s1",
    "abmix_ucf": "--method abmix --pool ucf --monitor ucf/s1 --gap_min 0.5 --gap_max 3",
}

DATA = {  # labelled set -> folds
    "hk/g5_16": 5, "kc/vg2": 2, "gv/g5": 5, "kv2/g5": 5,
}
SUPERVISED = ["resnet50", "convnextv2t", "effv2s", "swint", "maxvitt", "deit3s", "fastvit"]


def dtag(d):
    return d.replace("/", "_")


def ssl_line(name, flags, req=""):
    r = f"[req={req}] " if req else ""
    return f"[out=runs/ssl/{name}/final.pth] {r}python ssl/train_ssl.py --name {name} {flags} {SSL_COMMON}"


LONG = ["abmix", "byol", "simclr", "mocov3"]


def ssl_line_long(name, flags, req=""):
    r = f"[req={req}] " if req else ""
    return (f"[out=runs/ssl/{name}/final.pth] {r}python ssl/train_ssl.py --name {name} {flags} "
            f"--epochs 100 --samples_per_epoch 64000 --eval_every 10 --save_every 10")


def ckpt(name):
    return f"../runs/ssl/{name}/final.pth"


def ft_line(data, k, init_tag, init, backbone="dte", extra="", epochs=None):
    name = f"{dtag(data)}_{init_tag}_f{k}"
    ep = f" --epochs {epochs}" if epochs else ""
    req = f"[req=runs/ssl/{init_tag}/final.pth] " if init.endswith(".pth") else ""
    return (f"[out=runs/cls/{name}/result.json] {req}python ft/train_cls.py --name {name} --data {data} --fold {k} "
            f"--backbone {backbone} --init {init}{ep} {extra}").strip()


def probe_line(name, init, backbone="dte", data="hk/g5_16,kc/vg2,gv/g5,kv2/g5"):
    req = f"[req=runs/ssl/{name}/final.pth] " if init.endswith(".pth") else ""
    return (f"[out=runs/probe/{name}/result.json] {req}python eval/probe.py --name pr_{name} --backbone {backbone} "
            f"--init {init} --data {data}")


def write(fname, lines):
    with open(os.path.join(JOBS, fname), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{fname}: {len(lines)} jobs")


def main():
    os.makedirs(JOBS, exist_ok=True)
    # 1) pre-training
    write("ssl_main.txt", [ssl_line(n, SSL[n]) for n in MAIN])
    write("ssl_abl.txt", [ssl_line(n, SSL[n]) for n in ABL])
    write("ssl_bb.txt", [ssl_line(n, SSL[n]) for n in SSL if n.endswith(("_dten", "_r50", "_vits"))])
    # other pools start only once their keep-mask exists (capsule videos / UCF101 are prepared separately)
    write("ssl_pool.txt", [ssl_line(n, f, "data/splits/pool_kc_keep.npy" if n.endswith("_kc") else "data/splits/pool_ucf_keep.npy")
                           for n, f in POOL_SSL.items()])

    # 2) frozen-feature probes (cheap: every checkpoint, every labelled set)
    pr = [probe_line("imagenet", "imagenet")]
    pr += [probe_line(n, ckpt(n)) for n in MAIN + ABL]
    for tag, bb in BACKBONES.items():
        pr.append(probe_line(f"imagenet_{tag}", "imagenet", bb))
        pr += [probe_line(f"{m}_{tag}", ckpt(f"{m}_{tag}"), bb) for m in ("byol", "abmix")]
    pr += [probe_line(n, ckpt(n), data="kc/vg2" if n.endswith("_kc") else "ucf/s1") for n in POOL_SSL]
    write("probe.txt", pr)

    # 3) fine-tuning: ImageNet init and every main SSL objective on the four endoscopy sets
    ft = []
    for data, nf in DATA.items():
        for k in range(nf):
            ft.append(ft_line(data, k, "imagenet", "imagenet"))
            ft += [ft_line(data, k, n, ckpt(n)) for n in ("abmix", "byol", "dino", "mocov3", "simclr", "mixup")]
    write("ft_main.txt", ft)
    # supervised architectures (ImageNet init, same recipe)
    write("ft_sup.txt", [ft_line(d, k, s, "imagenet", backbone=s) for d, nf in DATA.items() for k in range(nf)
                         for s in SUPERVISED])
    # ablation checkpoints: HyperKvasir 5-fold
    write("ft_abl.txt", [ft_line("hk/g5_16", k, n, ckpt(n)) for n in ABL for k in range(5)])
    # backbones: all four sets
    bb = []
    for tag, b in BACKBONES.items():
        for d, nf in DATA.items():
            if d == "kc/vg2":  # the capsule set is the most expensive to fine-tune; backbones are compared on the other three
                continue
            for k in range(nf):
                bb.append(ft_line(d, k, f"imagenet_{tag}", "imagenet", backbone=b))
                bb += [ft_line(d, k, f"{m}_{tag}", ckpt(f"{m}_{tag}"), backbone=b) for m in ("byol", "abmix")]
    write("ft_bb.txt", bb)
    # label efficiency (HyperKvasir) and controlled imbalance (Kvasir v2), with the 100-epoch checkpoints
    EFF_INITS = (("imagenet", "imagenet"), ("byol_e100", ckpt("byol_e100")), ("abmix_e100", ckpt("abmix_e100")))
    le = []
    for frac in (0.01, 0.1):
        for k in range(5):
            for tag, init in EFF_INITS:
                name = f"hk_g5_16_{tag}_le{int(frac * 100)}_f{k}"
                req = f"[req=runs/ssl/{tag}/final.pth] " if init.endswith(".pth") else ""
                le.append(f"[out=runs/cls/{name}/result.json] {req}python ft/train_cls.py --name {name} --data hk/g5_16 "
                          f"--fold {k} --init {init} --label_frac {frac}")
    for ir in (10, 50, 100):
        for k in range(5):
            for tag, init in EFF_INITS:
                for mix in ("none", "babmix"):
                    name = f"kv2_g5_{tag}_ir{ir}_{mix}_f{k}"
                    req = f"[req=runs/ssl/{tag}/final.pth] " if init.endswith(".pth") else ""
                    le.append(f"[out=runs/cls/{name}/result.json] {req}python ft/train_cls.py --name {name} --data kv2/g5 "
                              f"--fold {k} --init {init} --imbalance {ir} --mix {mix}")
    write("ft_eff.txt", le)
    # other pools: in-domain capsule pre-training (kc) and the non-endoscopic UCF101 check
    po = []
    for k in range(2):
        po.append(ft_line("kc/vg2", k, "byol_kc", ckpt("byol_kc")))
        po.append(ft_line("kc/vg2", k, "abmix_kc", ckpt("abmix_kc")))
    for tag, init in (("imagenet", "imagenet"), ("byol_ucf", ckpt("byol_ucf")), ("abmix_ucf", ckpt("abmix_ucf"))):
        po.append(ft_line("ucf/s1", 0, tag, init, epochs=10))
    write("ft_pool.txt", po)

    # 4) compact model, pilot (20 epochs, DTE-N; selection on the k-NN monitor of the HyperKvasir training part only):
    #    EMA target (byol_dten / abmix_dten, as in ssl_bb) vs. a frozen DTE v2 ABMix target network, with the ABMix
    #    objective (abmix_dten_kd) or the plain BYOL objective (byol_dten_kd) and the same frozen target
    kd = f"--kd_teacher {ckpt('abmix')} --kd_backbone dte"
    write("pilot_small.txt", [
        ssl_line("abmix_dten_kd", f"--method abmix --backbone dte_n {kd}", req="runs/ssl/abmix/final.pth"),
        ssl_line("abmix_dten", SSL["abmix_dten"]),
        ssl_line("byol_dten_kd", f"--method byol --backbone dte_n {kd}", req="runs/ssl/abmix/final.pth"),
        ssl_line("byol_dten", SSL["byol_dten"]),
    ])
    # 5) long schedule: 100 epochs (6.4 M samples) for ABMix and the strongest baselines, then fine-tuning
    write("ssl_long.txt", [ssl_line_long(f"{n}_e100", SSL[n]) for n in LONG])
    fl = []
    for data, nf in DATA.items():
        for k in range(nf):
            fl += [ft_line(data, k, f"{n}_e100", ckpt(f"{n}_e100")) for n in LONG]
    write("ft_long.txt", fl)
    # 6) compact model, 100 epochs: DTE-N trained against the frozen 100-epoch ABMix DTE v2 network. The pilot (k-NN
    #    monitor, HyperKvasir training part) ranked the BYOL objective first, the ABMix objective second and the EMA
    #    self-target third; all three are run so that the choice can be reported as an ablation.
    kd100 = f"--kd_teacher {ckpt('abmix_e100')} --kd_backbone dte"
    SMALL = {"byol_dten_kd_e100": f"--method byol --backbone dte_n {kd100}",
             "abmix_dten_kd_e100": f"--method abmix --backbone dte_n {kd100}",
             "abmix_dten_e100": SSL["abmix_dten"]}
    write("small_long.txt", [ssl_line_long(n, f, req="runs/ssl/abmix_e100/final.pth" if "_kd" in n else "")
                             for n, f in SMALL.items()])
    fs = []
    for data, nf in DATA.items():
        for k in range(nf):
            fs += [ft_line(data, k, n, ckpt(n), backbone="dte_n") for n in SMALL]
            # ImageNet DTE-N reference on all four sets (the same jobs as in ft_bb; a finished job is skipped)
            fs.append(ft_line(data, k, "imagenet_dten", "imagenet", backbone="dte_n"))
    write("ft_small.txt", fs)
    # frozen-feature probes of the 100-epoch and compact checkpoints
    write("probe_long.txt", [probe_line(f"{n}_e100", ckpt(f"{n}_e100")) for n in LONG]
          + [probe_line(n, ckpt(n), backbone="dte_n") for n in SMALL]
          + [probe_line(n, ckpt(n)) for n in ABL])  # ablation probes (also in probe.txt; [out=] skips duplicates)


if __name__ == "__main__":
    main()
