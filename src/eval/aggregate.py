"""Collect runs/ into LaTeX tables (runs/tables/*.tex) and runs/summary.json (IMAVIS study).

Run names follow scripts/make_jobs.py:
  fine-tuning  runs/cls/<ds>_<split>_<init>[_<variant>]_f<k>/{result.json,test_prob.npy,test_y.npy}
  probes       runs/probe/<name>/result.json
  pre-training runs/ssl/<name>/log.jsonl
  cost         runs/bench/bench_a100.json
Missing runs print as "--", so the tables can be built while the queue is still running.
Statistics: paired bootstrap of the macro-F1 difference on the pooled test predictions of all folds (same resampled
images for both methods, 2,000 resamples), and the Wilcoxon signed-rank test over the fold-level differences of all
test folds of the four endoscopy datasets.
usage: python src/eval/aggregate.py
"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(RUNS, "tables")
DATA = [("hk_g5_16", 5, "HyperKvasir"), ("kc_vg2", 2, "Kvasir-Capsule"), ("gv_g5", 5, "GastroVision"),
        ("kv2_g5", 5, "Kvasir v2")]
PROBE_KEY = {"hk_g5_16": "hk/g5_16", "kc_vg2": "kc/vg2", "gv_g5": "gv/g5", "kv2_g5": "kv2/g5"}
SSL_ROWS = [("imagenet", "ImageNet (no SSL)"), ("simclr", "SimCLR"), ("mocov3", "MoCo v3"), ("byol", "BYOL"),
            ("simsiam", "SimSiam"), ("dino", "DINO"), ("intramix", "Intra-image Mixup"),
            ("mixup", "Inter-image Mixup"), ("abmix", r"\method{} (ours)")]
FT_ROWS = [r for r in SSL_ROWS if r[0] not in ("simsiam", "intramix")]  # fine-tuned objectives
LONG_ROWS = [("simclr", "SimCLR"), ("mocov3", "MoCo v3"), ("byol", "BYOL"), ("abmix", r"\method{} (ours)")]
SUP_ROWS = [("resnet50", "ResNet-50"), ("convnextv2t", "ConvNeXt V2-T"), ("effv2s", "EfficientNetV2-S"),
            ("swint", "Swin-T"), ("maxvitt", "MaxViT-T"), ("deit3s", "DeiT III-S"), ("fastvit", "FastViT-SA12")]
ABL_ROWS = [("abmix", r"\method{} (full)"), ("abl_nocf", "w/o temporal pairs"), ("abl_nogate", "w/o semantic gate"),
            ("abl_noanchor", "w/o balanced anchors"), ("abl_nopartner", "w/o balanced partners"),
            ("abl_nobal", "w/o any balancing"), ("abl_nomix", "w/o mixing"),
            ("abl_ratiofix", r"fixed ratio $r=0.5$"), ("abl_gapfix", r"fixed window $\Delta$"),
            ("abl_pairvideo", "positive: any frame of the video"), ("abl_paircluster", "positive: same cluster")]
SUMMARY = {}
RNG = np.random.default_rng(0)


def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def runs(ds, tag, nf):
    """result.json of every fold of one configuration, or None if any fold is missing."""
    rs = [load(os.path.join(RUNS, "cls", f"{ds}_{tag}_f{k}", "result.json")) for k in range(nf)]
    return rs if all(rs) else None


def preds(ds, tag, nf):
    ys, ps = [], []
    for k in range(nf):
        d = os.path.join(RUNS, "cls", f"{ds}_{tag}_f{k}")
        try:
            ys.append(np.load(os.path.join(d, "test_y.npy")))
            ps.append(np.load(os.path.join(d, "test_prob.npy")).argmax(1))
        except OSError:
            return None
    return np.concatenate(ys), np.concatenate(ps)


def ms(rs, key, scale=100):
    if not rs:
        return None
    v = np.array([r[key] for r in rs], float) * scale
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(m, sd=True, bold=False, under=False, d=1):
    if m is None:
        return "--"
    s = f"{m[0]:.{d}f}" + (f"$\\pm${m[1]:.{d}f}" if sd else "")
    return f"\\textbf{{{s}}}" if bold else (f"\\underline{{{s}}}" if under else s)


def marks(vals):
    """bold best, underline second of a list of (mean, sd) or None."""
    ok = sorted({round(v[0], 6) for v in vals if v is not None}, reverse=True)
    best = ok[0] if ok else None
    second = ok[1] if len(ok) > 1 else None
    return [(v is not None and round(v[0], 6) == best, v is not None and round(v[0], 6) == second) for v in vals]


def macro_f1(y, p, labels):
    """macro-F1 over `labels` (same as sklearn f1_score(average='macro', labels=labels), zero_division=0)."""
    K = int(max(y.max(), p.max(), labels.max())) + 1
    tp = np.bincount(y[y == p], minlength=K)[labels].astype(float)
    ny = np.bincount(y, minlength=K)[labels]
    npred = np.bincount(p, minlength=K)[labels]
    den = ny + npred
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def boot_diff(ds, a, b, nf, n=2000):
    """95% CI of macro-F1(a) - macro-F1(b) (percentage points), paired bootstrap on pooled predictions."""
    pa, pb = preds(ds, a, nf), preds(ds, b, nf)
    if pa is None or pb is None or len(pa[0]) != len(pb[0]) or not np.array_equal(pa[0], pb[0]):
        return None
    y, ya, yb = pa[0], pa[1], pb[1]
    labels = np.unique(y)
    obs = f1_score(y, ya, average="macro", labels=labels) - f1_score(y, yb, average="macro", labels=labels)
    ds_ = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        ds_.append(macro_f1(y[i], ya[i], labels) - macro_f1(y[i], yb[i], labels))
    lo, hi = np.percentile(ds_, [2.5, 97.5])
    return 100 * obs, 100 * lo, 100 * hi


def fold_diffs(a, b, key="macro_f1"):
    out = []
    for ds, nf, _ in DATA:
        ra, rb = runs(ds, a, nf), runs(ds, b, nf)
        if ra is None or rb is None:
            return None
        out += [100 * (x[key] - y[key]) for x, y in zip(ra, rb)]
    return out


def wtest(a, b):
    d = fold_diffs(a, b)
    if d is None or not any(d):
        return None
    return float(np.mean(d)), float(wilcoxon(d).pvalue), int(sum(x > 0 for x in d)), len(d)


def fmtp(p):
    return "--" if p is None else ("$<$0.001" if p < 1e-3 else f"{p:.3f}")


def write(name, lines):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, name + ".tex"), "w").write("\n".join(lines) + "\n")
    print(f"--- {name}\n" + "\n".join(lines[-14:]))


def head(caption, label, cols, spec, wide=True, size=r"\small"):
    env = "table*" if wide else "table"
    return [rf"\begin{{{env}}}[!t]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering" + size,
            rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule", " & ".join(cols) + r" \\", r"\midrule"]


def tail(wide=True):
    return [r"\bottomrule", r"\end{tabular}", r"\end{table*}" if wide else r"\end{table}"]


# ------------------------------------------------------------------------------------------------ tables
def table_ssl_ft():
    """Fine-tuning macro-F1 per dataset for every pre-training objective (DTE encoder)."""
    rows, cells = [], []
    for tag, name in FT_ROWS:
        cells.append([ms(runs(ds, tag, nf), "macro_f1") for ds, nf, _ in DATA])
    means = []
    for c in cells:
        means.append((float(np.mean([v[0] for v in c])), 0.0) if all(c) else None)
    cols_marks = [marks([c[j] for c in cells]) for j in range(len(DATA))] + [marks(means)]
    for i, (tag, name) in enumerate(FT_ROWS):
        r = [fmt(cells[i][j], bold=cols_marks[j][i][0], under=cols_marks[j][i][1]) for j in range(len(DATA))]
        r.append(fmt(means[i], sd=False, bold=cols_marks[-1][i][0], under=cols_marks[-1][i][1]))
        rows.append(f"{name} & " + " & ".join(r) + r" \\")
        SUMMARY.setdefault("ssl_ft", {})[tag] = {"f1": cells[i], "mean": means[i]}
    write("ssl_ft", head("Fine-tuning macro-F1 (\\%, mean$\\pm$s.d.\\ over test folds) of the DTE encoder after "
                         "pre-training with each objective on the same HyperKvasir pool. All runs use the same "
                         "fine-tuning recipe. Best in bold, second underlined.", "tab:ssl_ft",
                         ["Pre-training"] + [n for _, _, n in DATA] + ["Mean"], "l" + "c" * (len(DATA) + 1))
          + rows + tail())


def table_long():
    """20- vs 100-epoch pre-training: fine-tuning macro-F1 per dataset (same recipe, same folds)."""
    ent = [("imagenet", "ImageNet (no SSL)", "--")]
    for tag, name in LONG_ROWS:
        ent += [(tag, name, "20"), (tag + "_e100", "", "100")]
    cells = [[ms(runs(ds, t, nf), "macro_f1") for ds, nf, _ in DATA] for t, _, _ in ent]
    means = [(float(np.mean([v[0] for v in c])), 0.0) if all(c) else None for c in cells]
    mk = [marks([c[j] for c in cells]) for j in range(len(DATA))] + [marks(means)]
    rows = []
    for i, (t, name, ep) in enumerate(ent):
        r = [fmt(cells[i][j], bold=mk[j][i][0], under=mk[j][i][1]) for j in range(len(DATA))]
        r.append(fmt(means[i], sd=False, bold=mk[-1][i][0], under=mk[-1][i][1]))
        rows.append(f"{name} & {ep} & " + " & ".join(r) + r" \\")
        if i == 0:
            rows.append(r"\midrule")
        SUMMARY.setdefault("long", {})[t] = {"f1": cells[i], "mean": means[i]}
    write("long", head("Length of pre-training: fine-tuning macro-F1 (\\%, mean$\\pm$s.d.\\ over test folds) after 20 "
                       "and 100 epochs of pre-training (1.28 M and 6.4 M sampled images) on the HyperKvasir pool. "
                       "Best in bold, second underlined.", "tab:long",
                       ["Pre-training", "Epochs"] + [n for _, _, n in DATA] + ["Mean"], "lc" + "c" * (len(DATA) + 1))
          + rows + tail())


def ssl_last(name, key="knn_f1_hk"):
    f = os.path.join(RUNS, "ssl", name, "log.jsonl")
    if not os.path.exists(f):
        return None
    v = [json.loads(line).get(key) for line in open(f)]
    v = [x for x in v if x is not None]
    return (100 * v[-1], 0.0) if v else None


def table_compact():
    """Compact encoder (DTE-N): ImageNet, own ABMix pre-training, and training against the frozen 100-epoch ABMix
    DTE network with the ABMix or the BYOL objective; the DTE network itself as reference."""
    b = bench()["models"]
    ent = [("imagenet", "DTE", "ImageNet", "enc_dte_v2"),
           ("abmix_e100", "DTE", r"\method{}", "enc_dte_v2"),
           ("imagenet_dten", "DTE-N", "ImageNet", "enc_dte_n"),
           ("abmix_dten_e100", "DTE-N", r"\method{} (EMA target)", "enc_dte_n"),
           ("abmix_dten_kd_e100", "DTE-N", r"\methodS{}", "enc_dte_n"),
           ("byol_dten_kd_e100", "DTE-N", r"\methodS{}, BYOL loss", "enc_dte_n")]
    cells = [[ms(runs(ds, t, nf), "macro_f1") for ds, nf, _ in DATA] for t, _, _, _ in ent]
    means = [(float(np.mean([v[0] for v in c])), 0.0) if all(c) else None for c in cells]
    mk = [marks([c[j] for c in cells]) for j in range(len(DATA))] + [marks(means)]
    rows = []
    for i, (t, enc, name, key) in enumerate(ent):
        cost = b.get(key)
        size = "--" if not cost else f"{cost['params_M']:.1f}"
        knn = ssl_last(t) if t != "imagenet" and t != "imagenet_dten" else None
        r = [fmt(cells[i][j], bold=mk[j][i][0], under=mk[j][i][1]) for j in range(len(DATA))]
        r.append(fmt(means[i], sd=False, bold=mk[-1][i][0], under=mk[-1][i][1]))
        rows.append(f"{enc} & {size} & {name} & {fmt(knn, sd=False)} & " + " & ".join(r) + r" \\")
        if i == 1:
            rows.append(r"\midrule")
        SUMMARY.setdefault("compact", {})[t] = {"f1": cells[i], "mean": means[i], "knn_f1_monitor": knn}
    write("compact", head("Compact encoder. DTE-N pre-trained for 100 epochs with \\method{} and its own EMA target, or "
                          "against the frozen 100-epoch \\method{} DTE network with the \\method{} loss (\\methodS{}) "
                          "or the BYOL loss. $k$-NN: "
                          "macro-F1 (\\%) of the pre-training monitor on the training part of HyperKvasir fold~0; "
                          "other columns: fine-tuning macro-F1 (\\%, mean$\\pm$s.d.\\ over test folds).",
                          "tab:compact", ["Encoder", "Params (M)", "Pre-training", "$k$-NN"]
                          + [n for _, _, n in DATA] + ["Mean"], "llcc" + "c" * (len(DATA) + 1),
                          size=r"\footnotesize")
          + rows + tail())


def table_metrics():
    """Secondary metrics (mean over datasets of the fold means) for the main initialisations."""
    keys = [("acc", "Acc."), ("bal_acc", "Bal. acc."), ("macro_f1", "Macro-F1"), ("macro_auroc", "AUROC"),
            ("macro_auprc", "AUPRC"), ("minority_recall", "Min. recall"), ("minority_f1", "Min. F1")]
    rows = []
    sel = [("imagenet", "ImageNet (no SSL)")] + [(t + "_e100", n) for t, n in LONG_ROWS] + \
          [("imagenet_dten", "DTE-N, ImageNet"), ("abmix_dten_kd_e100", r"DTE-N, \methodS{}")]
    vals = []
    for tag, _ in sel:
        v = []
        for k, _ in keys:
            per = [ms(runs(ds, tag, nf), k) for ds, nf, _ in DATA]
            v.append((float(np.mean([p[0] for p in per])), 0.0) if all(per) else None)
        vals.append(v)
    mk = [marks([v[j] for v in vals]) for j in range(len(keys))]
    for i, (tag, name) in enumerate(sel):
        if i == 1 + len(LONG_ROWS):
            rows.append(r"\midrule")
        rows.append(f"{name} & " + " & ".join(fmt(vals[i][j], sd=False, bold=mk[j][i][0], under=mk[j][i][1])
                                              for j in range(len(keys))) + r" \\")
        SUMMARY.setdefault("metrics", {})[tag] = dict(zip([k for k, _ in keys], vals[i]))
    write("metrics", head("Further metrics (\\%), averaged over the four endoscopy datasets, for the DTE encoder after "
                          "100 epochs of pre-training and for the compact DTE-N. Min.: minority classes "
                          "(the third of the classes with the fewest training images).", "tab:metrics",
                          ["Pre-training"] + [n for _, n in keys], "l" + "c" * len(keys))
          + rows + tail())


def table_stats(suffix="", rows_def=None, out="stats", what=""):
    """ABMix against each other initialisation: per-dataset bootstrap CI and Wilcoxon over all folds."""
    rows = []
    ref = "abmix" + suffix
    for tag, name in rows_def or FT_ROWS:
        if tag == "abmix":
            continue
        t = tag if tag == "imagenet" else tag + suffix
        c = []
        for ds, nf, _ in DATA:
            b = boot_diff(ds, ref, t, nf)
            c.append("--" if b is None else f"{b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}]")
        w = wtest(ref, t)
        c += ["--", "--"] if w is None else [f"{w[2]}/{w[3]}", fmtp(w[1])]
        rows.append(f"{name} & " + " & ".join(c) + r" \\")
        SUMMARY.setdefault(out, {})[t] = {"wilcoxon": w}
    write(out, head(what + "Difference in macro-F1 (percentage points) between \\method{} and each other "
                        "initialisation: observed difference and paired-bootstrap 95\\% confidence interval per "
                        "dataset; number of test folds (of 17) on which \\method{} is better, and the Wilcoxon "
                        "signed-rank $p$-value over these folds.", "tab:" + out,
                        ["\\method{} vs."] + [n for _, _, n in DATA] + ["Folds won", "$p$"], "l" + "c" * (len(DATA) + 2),
                    size=r"\footnotesize")
          + rows + tail())


def table_probe():
    rows, cells = [], []
    names = [("imagenet", "ImageNet (no SSL)")] + SSL_ROWS[1:]
    names += [(t + "_e100", n + ", 100 ep.") for t, n in LONG_ROWS]
    names += [("imagenet_dten", "DTE-N, ImageNet"), ("abmix_dten_e100", r"DTE-N, \method{}"),
              ("abmix_dten_kd_e100", r"DTE-N, \methodS{}")]
    for tag, _ in names:
        r = load(os.path.join(RUNS, "probe", tag, "result.json"))
        c = []
        for ds, _, _ in DATA:
            e = (r or {}).get(PROBE_KEY[ds])
            c += [None if not e else (100 * e["knn_f1"], 100 * e["knn_f1_sd"]),
                  None if not e else (100 * e["lin_f1"], 100 * e["lin_f1_sd"])]
        cells.append(c)
        SUMMARY.setdefault("probe", {})[tag] = r
    mk = [marks([c[j] for c in cells]) for j in range(2 * len(DATA))]
    for i, (tag, name) in enumerate(names):
        if i in (len(SSL_ROWS), len(SSL_ROWS) + len(LONG_ROWS)):
            rows.append(r"\midrule")
        rows.append(f"{name} & " + " & ".join(fmt(cells[i][j], sd=False, bold=mk[j][i][0], under=mk[j][i][1])
                                              for j in range(2 * len(DATA))) + r" \\")
    sub = " & ".join(["$k$-NN & Lin."] * len(DATA))
    h = head("Frozen-feature evaluation: macro-F1 (\\%) of a $k$-NN classifier and of logistic regression on the "
             "features of each pre-trained encoder (mean over test folds). Top: DTE, 20 epochs; middle: DTE, 100 epochs; "
             "bottom: DTE-N.", "tab:probe",
             ["Pre-training"] + [f"\\multicolumn{{2}}{{c}}{{{n}}}" for _, _, n in DATA], "l" + "cc" * len(DATA))
    h.insert(-1, " & " + sub + r" \\")
    write("probe", h + rows + tail())


def bench():
    return load(os.path.join(RUNS, "bench", "bench_a100.json")) or {"models": {}}


def table_sup():
    """Supervised architectures (ImageNet) vs the DTE encoder with ImageNet and ABMix initialisation, with cost."""
    b = bench()["models"]
    ent = [(s, n, s, b.get(s)) for s, n in SUP_ROWS]
    ent += [("imagenet", "DTE, ImageNet", "enc_dte_v2", b.get("enc_dte_v2")),
            ("abmix_e100", r"DTE, \method{} (ours)", "enc_dte_v2", b.get("enc_dte_v2")),
            ("imagenet_dten", "DTE-N, ImageNet", "enc_dte_n", b.get("enc_dte_n")),
            ("abmix_dten_kd_e100", r"DTE-N, \methodS{} (ours)", "enc_dte_n", b.get("enc_dte_n"))]
    cells = [[ms(runs(ds, tag, nf), "macro_f1") for ds, nf, _ in DATA] for tag, _, _, _ in ent]
    mk = [marks([c[j] for c in cells]) for j in range(len(DATA))]
    means = [(float(np.mean([x[0] for x in c])), 0.0) if all(c) else None for c in cells]
    mk_mean = marks(means)
    rows = []
    for i, (tag, name, _, cost) in enumerate(ent):
        if i == len(SUP_ROWS):
            rows.append(r"\midrule")
        c = [fmt(cells[i][j], bold=mk[j][i][0], under=mk[j][i][1]) for j in range(len(DATA))]
        c.append(fmt(means[i], sd=False, bold=mk_mean[i][0], under=mk_mean[i][1]))
        c += ["--"] * 3 if not cost else [f"{cost['params_M']:.1f}", f"{cost['gflops']:.1f}",
                                          f"{cost['throughput_img_s']:.0f}"]
        rows.append(f"{name} & " + " & ".join(c) + r" \\")
        SUMMARY.setdefault("sup", {})[name] = {"f1": cells[i], "cost": cost}
    write("sup", head("Comparison with supervised architectures (ImageNet initialisation, same fine-tuning recipe) "
                      "and with the DTE and DTE-N encoders pre-trained for 100 epochs: macro-F1 (\\%), its mean over "
                      "the four datasets, parameters, GFLOPs for one $224\\times224$ image and inference throughput "
                      "(images/s, batch 128, bfloat16, one A100).", "tab:sup",
                      ["Model"] + [n for _, _, n in DATA] + ["Mean", "Params (M)", "GFLOPs", "img/s"],
                      "l" + "c" * (len(DATA) + 4), size=r"\footnotesize") + rows + tail())


def table_ablation():
    ds, nf = "hk_g5_16", 5
    ref = runs(ds, "abmix", nf)
    probe_keys = ("hk/g5_16", "kc/vg2", "gv/g5", "kv2/g5")
    rows = []
    for k, (tag, name) in enumerate(ABL_ROWS + [("byol", "BYOL (reference)")]):
        if k == len(ABL_ROWS):
            rows.append(r"\midrule")
        f = ms(runs(ds, tag, nf), "macro_f1")
        mr = ms(runs(ds, tag, nf), "minority_recall")
        pr = load(os.path.join(RUNS, "probe", tag, "result.json")) or {}
        e = pr.get("hk/g5_16")
        knn = None if not e else (100 * e["knn_f1"], 0.0)
        ok = all(pk in pr for pk in probe_keys)
        knn_m = (100 * float(np.mean([pr[pk]["knn_f1"] for pk in probe_keys])), 0.0) if ok else None
        lin_m = (100 * float(np.mean([pr[pk]["lin_f1"] for pk in probe_keys])), 0.0) if ok else None
        delta = "--"
        if f and ref and tag != "abmix":
            delta = f"{f[0] - ms(ref, 'macro_f1')[0]:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0")
        rows.append(f"{name} & {fmt(knn, sd=False)} & {fmt(knn_m, sd=False)} & {fmt(lin_m, sd=False)} & {fmt(f)} & "
                    f"{delta} & {fmt(mr)} \\\\")
        SUMMARY.setdefault("ablation", {})[tag] = {"ft_f1": f, "knn_f1": knn, "knn_mean4": knn_m, "lin_mean4": lin_m,
                                                   "minority_recall": mr}
    write("ablation", head("Ablation of \\method{} (20 epochs of pre-training). Frozen features: $k$-NN macro-F1 on "
                           "HyperKvasir, and $k$-NN and linear macro-F1 averaged over the four endoscopy datasets. "
                           "Fine-tuning on HyperKvasir (grouped five-fold): macro-F1, its change with respect to the "
                           "full method, and minority recall (\\%). One component is removed or replaced at a time.",
                           "tab:ablation",
                           ["Variant", "$k$-NN HK", "$k$-NN mean", "Linear mean", "Fine-tuning F1", "$\\Delta$",
                            "Min. recall"], "lcccccc", size=r"\footnotesize") + rows + tail())


def table_backbones():
    sets = [d for d in DATA if d[0] != "kc_vg2"]
    b = bench()["models"]
    rows = []
    for tag, name, key in (("dten", "DTE-N", "enc_dte_n"), ("r50", "ResNet-50", "enc_resnet50"),
                           ("vits", "ViT-S/16", "enc_vits16"), ("", "DTE", "enc_dte_v2")):
        cost = b.get(key)
        for init, iname in (("imagenet", "ImageNet"), ("byol", "BYOL"), ("abmix", r"\method{}")):
            t = (f"{init}_{tag}" if tag else init)
            c = [fmt(ms(runs(ds, t, nf), "macro_f1")) for ds, nf, _ in sets]
            size = f"{cost['params_M']:.1f}" if cost else "--"
            rows.append(f"{name if init == 'imagenet' else ''} & {size if init == 'imagenet' else ''} & {iname} & "
                        + " & ".join(c) + r" \\")
            SUMMARY.setdefault("backbones", {})[t] = c
        rows.append(r"\midrule" if tag else "")
    rows = [r for r in rows if r]
    write("backbones", head("Effect of the encoder: fine-tuning macro-F1 (\\%) with ImageNet, BYOL and \\method{} "
                            "initialisation for four encoders (Kvasir-Capsule omitted for cost).", "tab:backbones",
                            ["Encoder", "Params (M)", "Initialisation"] + [n for _, _, n in sets], "llc" + "c" * len(sets),
                            wide=False) + rows + tail(wide=False))


def table_efficiency():
    rows = []
    for tag, name in (("imagenet", "ImageNet"), ("byol_e100", "BYOL"), ("abmix_e100", r"\method{}")):
        c = [fmt(ms(runs("hk_g5_16", f"{tag}_le{p}", 5), "macro_f1")) for p in (1, 10)]
        c.append(fmt(ms(runs("hk_g5_16", tag, 5), "macro_f1")))
        for ir in (10, 50, 100):
            for mix in ("none", "babmix"):
                c.append(fmt(ms(runs("kv2_g5", f"{tag}_ir{ir}_{mix}", 5), "macro_f1"), sd=False))
        rows.append(f"{name} & " + " & ".join(c) + r" \\")
        SUMMARY.setdefault("efficiency", {})[tag] = c
    h = head("Label efficiency on HyperKvasir (macro-F1, \\%, with 1\\%, 10\\% and 100\\% of each training fold) and "
             "controlled imbalance on Kvasir v2 (macro-F1, \\%, training folds subsampled to imbalance ratio IR, balanced "
             "test folds), fine-tuned without mixing (--) and with ABMix-FT (+).", "tab:efficiency",
             ["", r"\multicolumn{3}{c}{HyperKvasir labels}", r"\multicolumn{6}{c}{Kvasir v2, imbalance ratio}"],
             "l" + "c" * 9)
    h.insert(-1, r" & 1\% & 10\% & 100\% & \multicolumn{2}{c}{IR 10} & \multicolumn{2}{c}{IR 50} & "
                 r"\multicolumn{2}{c}{IR 100} \\")
    h.insert(-1, r" & & & & -- & + & -- & + & -- & + \\")
    write("efficiency", h + rows + tail())


def table_pools():
    rows = []
    for tag, name in (("imagenet", "ImageNet"), ("byol", "BYOL, HyperKvasir pool"), ("abmix", r"\method{}, HyperKvasir pool"),
                      ("byol_kc", "BYOL, capsule pool"), ("abmix_kc", r"\method{}, capsule pool")):
        rows.append(f"{name} & {fmt(ms(runs('kc_vg2', tag, 2), 'macro_f1'))} & "
                    f"{fmt(ms(runs('kc_vg2', tag, 2), 'minority_recall'))} \\\\")
    rows.append(r"\midrule")
    for tag, name in (("imagenet", "ImageNet"), ("byol_ucf", "BYOL, UCF101 pool"), ("abmix_ucf", r"\method{}, UCF101 pool")):
        r = runs("ucf_s1", tag, 1)
        rows.append(f"{name} & {fmt(ms(r, 'acc'), sd=False)} & {fmt(ms(r, 'macro_f1'), sd=False)} \\\\")
    write("pools", head("Pre-training pool. Top: Kvasir-Capsule (patient-grouped two-fold), macro-F1 and minority "
                        "recall (\\%). Bottom: UCF101 split 1, clip accuracy and macro-F1 (\\%).", "tab:pools",
                        ["Initialisation", "Macro-F1 / Acc.", "Min. recall / Macro-F1"], "lcc", wide=False)
          + rows + tail(wide=False))


def ssl_cost():
    out = {}
    d = os.path.join(RUNS, "ssl")
    for name in sorted(os.listdir(d) if os.path.isdir(d) else []):
        f = os.path.join(RUNS, "ssl", name, "log.jsonl")
        if name.startswith(("smoke", "pl_")) or not os.path.exists(f):
            continue
        recs = [json.loads(line) for line in open(f) if '"epoch_min"' in line]
        if recs:
            out[name] = {"epochs": len(recs), "min_per_epoch": float(np.median([r["epoch_min"] for r in recs])),
                         "last_knn_f1": next((r["knn_f1_hk"] for r in reversed(recs) if "knn_f1_hk" in r), None)}
    SUMMARY["ssl_runs"] = out


def main():
    for f in (table_ssl_ft, table_metrics, table_stats, table_long, table_compact, table_probe, table_sup,
              table_ablation, table_backbones, table_efficiency, table_pools, ssl_cost):
        f()
    table_stats("_e100", [("imagenet", "ImageNet (no SSL)")] + LONG_ROWS, "stats_long", "100-epoch pre-training. ")
    json.dump(SUMMARY, open(os.path.join(RUNS, "summary.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
