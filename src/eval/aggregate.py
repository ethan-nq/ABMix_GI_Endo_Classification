"""Collect results (runs/) into LaTeX tables (overleaf/tables/) and a JSON summary (runs/summary.json)."""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import ttest_rel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.utils import ROOT  # noqa: E402

RUNS = os.path.join(ROOT, "runs")
T = os.path.join(ROOT, "overleaf", "tables")
SUMMARY = {}

BASE_NAMES = {"alexnet": "AlexNet", "resnet18": "ResNet-18", "resnet50": "ResNet-50", "mobilenetv2": "MobileNetV2",
              "vgg19": "VGG-19 (BN)", "densenet121": "DenseNet-121", "convnextv2t": "ConvNeXt V2-T",
              "effv2s": "EfficientNetV2-S", "maxvitt": "MaxViT-T", "fastvit": "FastViT-SA12", "deit3s": "DeiT III-S",
              "swint": "Swin-T"}
SSL_NAMES = {"sim": "SimSiam", "intra": "SimSiam + intra-image Mixup", "byol": "BYOL", "ours": r"\method"}


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def folds(tag, n=5):
    """List of per-fold result dicts for runs/cls/<tag>_f{k}; None if any fold is missing."""
    out = [load(os.path.join(RUNS, "cls", f"{tag}_f{k}", "result.json")) for k in range(n)]
    return out if all(o is not None for o in out) else None


def partial(tag, n=5):
    return [o for o in (load(os.path.join(RUNS, "cls", f"{tag}_f{k}", "result.json")) for k in range(n)) if o]


def ms(rs, key, scale=100):
    if not rs:
        return None, None
    v = np.array([r[key] for r in rs]) * scale
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(m, s=None, d=2, bold=False, under=False):
    if m is None:
        return "--"
    t = f"{m:.{d}f}" + (rf"{{\scriptsize$\pm${s:.{d}f}}}" if s is not None else "")
    if bold:
        t = r"\textbf{" + t + "}"
    return t


def ptest(a, b, key):
    if not a or not b or len(a) != len(b) or len(a) < 2:
        return None
    x, y = np.array([r[key] for r in a]), np.array([r[key] for r in b])
    if np.allclose(x, y):
        return 1.0
    return float(ttest_rel(x, y).pvalue)


def fmtp(p):
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def rank_marks(vals):
    """bold for best, underline for second (higher is better); vals may contain None."""
    v = [x if x is not None else -1e9 for x in vals]
    order = np.argsort(v)[::-1]
    best = {int(order[0])} if len(v) else set()
    second = {int(order[1])} if len(v) > 1 else set()
    return best, second


def write(name, lines):
    os.makedirs(T, exist_ok=True)
    open(os.path.join(T, name), "w").write("\n".join(lines) + "\n")


def probe(name):
    return load(os.path.join(RUNS, "probe", name, "result.json"))


def bench():
    b = load(os.path.join(RUNS, "bench", "bench_a100.json"))
    return b["models"] if b else {}


# ---------------------------------------------------------------------------------------------
def table_main():
    B = bench()
    rows = []  # (name, tag, bench key, group)
    for k, n in BASE_NAMES.items():
        rows.append((n, f"c16f_{k}_babmix", k, "sup"))
    rows.append(("DTE (ImageNet)", "c16f_in_babmix", "dte", "sup"))
    for k in ("sim", "intra", "byol"):
        rows.append((f"DTE + {SSL_NAMES[k]}", f"c16f_{k}_babmix", "dte", "ssl"))
    rows.append((r"DTE + \method{} (GAP head)", "c16f_ours_babmix", "dte", "ours"))
    rows.append((r"DTE + \method{} + attn.\ head (ours, final)", "c16f_ours_attn", "dte_attn", "ours"))
    keys = ["weighted_p", "weighted_r", "weighted_spec", "weighted_f1", "acc", "macro_f1", "mcc"]
    data = []
    for name, tag, bk, grp in rows:
        rs = folds(tag)
        data.append((name, tag, bk, grp, rs, {k: ms(rs, k) for k in keys}))
    marks = {k: rank_marks([d[5][k][0] for d in data]) for k in keys}
    L = [r"\begin{table*}[!tp]",
         r"\caption{Classification on HyperKvasir, 16 classes, five-fold cross-validation (mean{\scriptsize$\pm$SD} over the five "
         r"test folds, \%; final epoch, no test-set selection). The first five metrics are weighted averages, as in "
         r"earlier HyperKvasir studies; macro-F1 and MCC weight every class equally. All models are fine-tuned with the same recipe "
         r"(ABMix-FT, 40 epochs). Best in bold. $p$: paired $t$-test of macro-F1 against the final model "
         r"(DTE + \method{} + attention head) over the five folds.}",
         r"\label{tab:cls_main}", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lr ccccc cc c@{}}", r"\toprule",
         r"Model & Params (M) & Precision (\%) & Recall (\%) & Specificity (\%) & F1 (\%) & Accuracy (\%) & macro-F1 (\%) & MCC ($\times$100) & $p$ \\", r"\midrule"]
    ref = folds("c16f_ours_attn")
    prev = None
    summ = {}
    for i, (name, tag, bk, grp, rs, m) in enumerate(data):
        if prev is not None and grp != prev and not (prev == "ssl" and grp == "ours"):
            L.append(r"\midrule")
        prev = grp
        cells = [fmt(*m[k], bold=i in marks[k][0], under=i in marks[k][1]) for k in keys]
        par = f"{B[bk]['params_M']:.1f}" if bk in B else "--"
        p = fmtp(ptest(rs, ref, "macro_f1")) if tag != "c16f_ours_attn" else "--"
        if tag == "c16f_ours_attn":  # final model row is shaded
            L.append(r"\rowcolor{oursred!10}")
        L.append(f"{name} & {par} & " + " & ".join(cells) + f" & {p}" + r" \\")
        summ[tag] = {k: m[k] for k in keys}
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    write("cls_main.tex", L)
    SUMMARY["cls_main"] = summ


def table_ssl():
    rows = [("ImageNet (no SSL)", "imagenet", "c16f_in_babmix"), ("SimSiam", "sim", "c16f_sim_babmix"),
            ("SimSiam + intra-image Mixup", "intra", "c16f_intra_babmix"), ("BYOL", "byol", "c16f_byol_babmix"),
            (r"\method{} (ours)", "ours", "c16f_ours_babmix")]
    L = [r"\begin{table*}[!tp]",
         r"\caption{Quality of the pre-trained DeepTokenEncoder (same budget for every objective). Frozen features: $k$-NN "
         r"and linear probe on the 16-class five-fold split; effective rank (eRank) of the feature matrix, alignment (lower is "
         r"better), uniformity (lower is better) and cosine silhouette of the 16 classes. Fine-tuned: accuracy and macro-F1 "
         r"after ABMix-FT fine-tuning. Mean{\scriptsize$\pm$SD} over five folds (\%).}",
         r"\label{tab:ssl_compare}", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}l cccc cccc cc@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{Frozen features} & \multicolumn{4}{c}{Diagnostics} & \multicolumn{2}{c}{Fine-tuned} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}",
         r"Pre-training & $k$-NN acc (\%) & $k$-NN F1 (\%) & Linear acc (\%) & Linear F1 (\%) & eRank & Align. & Unif. & Silh. & Accuracy (\%) & macro-F1 (\%) \\",
         r"\midrule"]
    cols = []
    for name, pn, tag in rows:
        p = probe(pn)
        rs = folds(tag)
        c = [((p[k] * 100, p[k + "_sd"] * 100) if p else (None, None)) for k in ("knn_acc", "knn_f1", "lin_acc", "lin_f1")]
        c += [((p[k], None) if p else (None, None)) for k in ("eff_rank", "alignment", "uniformity", "silhouette")]
        c += [ms(rs, "acc"), ms(rs, "macro_f1")]
        cols.append(c)
    n = len(cols[0])
    hib = [True] * 4 + [True, False, False, True] + [True, True]
    for i, (name, pn, tag) in enumerate(rows):
        cells = []
        for j in range(n):
            vals = [c[j][0] for c in cols]
            vv = [(v if hib[j] else -v) if v is not None else None for v in vals]
            b, s = rank_marks(vv)
            m, sd = cols[i][j]
            d = 1 if j == 4 else (3 if j in (5, 6, 7) else 2)
            cells.append(fmt(m, sd, d=d, bold=i in b, under=i in s))
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    write("ssl_compare.tex", L)
    SUMMARY["ssl_compare"] = {pn: {"probe": probe(pn), "ft_acc": ms(folds(tag), "acc"), "ft_f1": ms(folds(tag), "macro_f1")}
                              for _, pn, tag in rows}


ABL = [
    ("a", "Cumulative path from intra-image mixing to \\method", [
        ("intra", "SimSiam + intra-image Mixup (cap $0.5\\rightarrow0.1$)"),
        ("intra_ema", "+ EMA target network"),
        ("p_mixfix", "intra $\\rightarrow$ inter-image Mixup, $\\lambda$-weighted targets (fixed cap, uniform)"),
        ("p_mixcur", "+ easy$\\rightarrow$hard curriculum"),
        ("p_mixcurbal", "+ cluster-balanced partners"),
        ("ours", "+ CutMix (Mixup or CutMix) = \\method")]),
    ("b", "Leave one component out of \\method", [
        ("ours_noema", "$-$ EMA target (stop-gradient as in SimSiam)"),
        ("ours_nobal", "$-$ cluster balancing (uniform partners)"),
        ("ours_fixed", "$-$ curriculum (fixed cap $\\rho=0.5$)"),
        ("ours_down", "reversed curriculum (hard$\\rightarrow$easy)"),
        ("ours_cutmix", "CutMix only (no Mixup)"),
        ("ours_nohw", "$-$ head warm-up"),
        ("ours_nofbn", "$-$ frozen BN statistics (BN re-estimated on SSL views)")]),
    ("c", "Reference", [("byol", "BYOL (= \\method{} with $r=0$)"), ("imagenet", "no SSL (ImageNet initialisation)")]),
]


def ft_tag(s):
    return "c16f_in_babmix" if s == "imagenet" else f"c16f_{s}_babmix"


def table_ablation():
    ref = folds("c16f_ours_babmix")
    refp = probe("ours")
    L = [r"\begin{table*}[!tp]",
         r"\caption{Ablation of the pre-training objective (DeepTokenEncoder, ImageNet initialisation, identical budget). "
         r"$k$-NN and linear F1: frozen features; eRank: effective rank; accuracy and macro-F1: after fine-tuning "
         r"(16 classes, five folds, mean{\scriptsize$\pm$SD}, \%). $\Delta$: change of macro-F1 with respect to \method; "
         r"$p$: paired $t$-test over the five folds.}",
         r"\label{tab:ablation_ssl}", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}l l ccc cc cc@{}}", r"\toprule",
         r" & Variant & $k$-NN acc (\%) & Linear F1 (\%) & eRank & Accuracy (\%) & macro-F1 (\%) & $\Delta$ (pp) & $p$ \\", r"\midrule"]
    summ = {}
    for g, title, items in ABL:
        L.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{({g}) {title}}}}} \\")
        for s, desc in items:
            p = probe(s)
            rs = folds(ft_tag(s))
            f1 = ms(rs, "macro_f1")
            r0 = ms(ref, "macro_f1")
            delta = f"{f1[0] - r0[0]:+.2f}" if f1[0] is not None and r0[0] is not None and s != "ours" else "--"
            pv = fmtp(ptest(rs, ref, "macro_f1")) if s != "ours" else "--"
            L.append(f" & {desc} & {fmt(p['knn_acc'] * 100 if p else None)} & {fmt(p['lin_f1'] * 100 if p else None)} & "
                     f"{fmt(p['eff_rank'] if p else None, d=1)} & {fmt(*ms(rs, 'acc'))} & {fmt(*f1)} & {delta} & {pv}" + r" \\")
            summ[s] = {"knn": p and p["knn_acc"], "lin_f1": p and p["lin_f1"], "erank": p and p["eff_rank"],
                       "acc": ms(rs, "acc"), "f1": f1, "p": ptest(rs, ref, "macro_f1")}
        if g != "d":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    write("ablation_ssl.tex", L)
    SUMMARY["ablation_ssl"] = summ


def table_arch():
    rows = [("Single-scale", "scratch", "--", "a1_scratch", "c16f_a1scratch_babmix", "single_scale"),
            ("Single-scale", "scratch", "intra-Mixup", "a1_intra", "c16f_a1_intra_babmix", "single_scale"),
            ("Single-scale", "scratch", r"\method", "a1_ours", "c16f_a1_ours_babmix", "single_scale"),
            ("DTE", "scratch", r"\method", "a2s_ours", "c16f_a2s_ours_babmix", "dte"),
            ("DTE", "ImageNet", "--", "imagenet", "c16f_in_babmix", "dte"),
            ("DTE", "ImageNet", r"\method", "ours", "c16f_ours_babmix", "dte")]
    B = bench()
    L = [r"\begin{table}[t]",
         r"\caption{Encoder and initialisation. Single-scale: hybrid with a convolutional stem and a ViT on one $14\times14$ token grid "
         r"(Section~\ref{sec:impl}); DTE: DeepTokenEncoder; intra-Mixup: SimSiam with intra-image Mixup. $k$-NN: frozen features; accuracy and macro-F1 after fine-tuning (16 classes, five folds, \%).}",
         r"\label{tab:ablation_arch}", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}lllccc@{}}", r"\toprule",
         r"Encoder & Init. & SSL & $k$-NN & Accuracy & macro-F1 \\", r"\midrule"]
    summ = {}
    for enc, init, ssl, pn, tag, bk in rows:
        p = probe(pn)
        rs = folds(tag)
        L.append(f"{enc} ({B[bk]['params_M']:.1f}\\,M) & {init} & {ssl} & {fmt(p['knn_acc'] * 100 if p else None)} & "
                 f"{fmt(*ms(rs, 'acc'))} & {fmt(*ms(rs, 'macro_f1'))}" + r" \\" if bk in B else
                 f"{enc} & {init} & {ssl} & {fmt(p['knn_acc'] * 100 if p else None)} & {fmt(*ms(rs, 'acc'))} & "
                 f"{fmt(*ms(rs, 'macro_f1'))}" + r" \\")
        summ[tag] = {"knn": p and p["knn_acc"], "acc": ms(rs, "acc"), "f1": ms(rs, "macro_f1")}
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write("ablation_arch.tex", L)
    SUMMARY["ablation_arch"] = summ


def table_ft():
    rows = [("ImageNet", "none", "c16f_in_none"), ("ImageNet", "ABMix-FT", "c16f_in_babmix"),
            ("ImageNet", r"ABMix-FT + attn.\ head", "c16f_in_attn"),
            (r"\method", "none", "c16f_ours_none"), (r"\method", "Mixup (random partner)", "c16f_ours_mixup"),
            (r"\method", "ABMix-FT, fixed $\\rho$", "c16f_ours_babmix_fixed"),
            (r"\method", "ABMix-FT, uniform partner ($\\gamma=0$)", "c16f_ours_babmix_uni"),
            (r"\method", "ABMix-FT", "c16f_ours_babmix"),
            (r"\method", r"ABMix-FT + attn.\ head", "c16f_ours_attn")]
    L = [r"\begin{table}[t]",
         r"\caption{Ablation of fine-tuning (16 classes, five folds, \%). Rare-F1: mean F1 of the five smallest classes "
         r"($n<210$).}",
         r"\label{tab:ablation_ft}", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
         r"Init. & Fine-tuning & Accuracy & macro-F1 & Rare-F1 \\", r"\midrule"]
    rare = None
    summ = {}
    for i, (init, ft, tag) in enumerate(rows):
        rs = folds(tag)
        rf = (None, None)
        if rs:
            if rare is None:
                n = np.array(json.load(open(os.path.join(ROOT, "runs", "class_counts16.json")))) \
                    if os.path.exists(os.path.join(ROOT, "runs", "class_counts16.json")) else None
                rare = np.argsort(n)[:5] if n is not None else None
            if rare is not None:
                v = [np.mean(np.array(r["per_class_f1"])[rare]) * 100 for r in rs]
                rf = (float(np.mean(v)), float(np.std(v, ddof=1)))
        if i == 3:
            L.append(r"\midrule")
        L.append(f"{init} & {ft} & {fmt(*ms(rs, 'acc'))} & {fmt(*ms(rs, 'macro_f1'))} & {fmt(*rf)}" + r" \\")
        summ[tag] = {"acc": ms(rs, "acc"), "f1": ms(rs, "macro_f1"), "rare": rf}
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write("ablation_ft.tex", L)
    SUMMARY["ablation_ft"] = summ


def table_two():
    rows = [("DTE (ImageNet)", "in"), ("+ SimSiam", "sim"), ("+ intra-image Mixup", "intra"), ("+ BYOL", "byol"),
            (r"+ \method{} (ours)", "ours")]
    L = [r"\begin{table*}[!tp]",
         r"\caption{Official HyperKvasir two-fold protocol (mean of the two folds, \%).}",
         r"\label{tab:two_fold}", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"{%", r"\begin{tabular}{@{}l ccc ccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{16 classes} & \multicolumn{3}{c}{23 classes} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & Acc. (\%) & macro-F1 (\%) & MCC ($\times$100) & Acc. (\%) & macro-F1 (\%) & MCC ($\times$100) \\", r"\midrule"]
    vals = {}
    for name, s in rows:
        c = []
        for p in (16, 23):
            rs = folds(f"c{p}t_{s}_babmix", 2)
            for k in ("acc", "macro_f1", "mcc"):
                c.append(ms(rs, k)[0])
        vals[s] = c
    cols = list(zip(*vals.values()))
    for i, (name, s) in enumerate(rows):
        cells = []
        for j, v in enumerate(vals[s]):
            b, sec = rank_marks(list(cols[j]))
            cells.append(fmt(v, bold=i in b, under=i in sec))
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    write("two_fold.tex", L)
    SUMMARY["two_fold"] = vals


def table_eff():
    B = bench()
    if not B:
        return
    order = list(BASE_NAMES) + ["dte", "dte_attn"]
    names = dict(BASE_NAMES, single_scale="DTE-intra", dte=r"DTE + \method{} (GAP head)", dte_attn=r"DTE + \method{} + attn.\ head (ours, final)")
    tags = {k: f"c16f_{k}_babmix" for k in BASE_NAMES}
    tags.update(single_scale="c16f_a1scratch_babmix", dte="c16f_ours_babmix", dte_attn="c16f_ours_attn")
    L = [r"\begin{table}[t]",
         r"\caption{Model size and speed on one A100 (bfloat16, $224\times224$): parameters, GFLOPs per image, throughput "
         r"(batch 128) and latency (batch 1), with the 16-class accuracy of Table~\ref{tab:cls_main}. Model names and accuracies are those of "
         r"Table~\ref{tab:cls_main}; speed depends only on the architecture, not on the pre-training.}",
         r"\label{tab:efficiency}", r"\centering", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}lrrrrc@{}}", r"\toprule",
         r"Model & Params (M) & GFLOPs & Throughput (img/s) & Latency (ms) & Acc. (\%) \\", r"\midrule"]
    for k in order:
        if k not in B:
            continue
        b = B[k]
        acc = ms(folds(tags[k]), "acc")[0]
        if k == "dte_attn":  # final model row is shaded
            L.append(r"\rowcolor{oursred!10}")
        L.append(f"{names[k]} & {b['params_M']:.1f} & {b['gflops']:.2f} & {b['throughput_img_s']:,.0f} & "
                 f"{b['latency_ms']:.1f} & {fmt(acc)}".replace(",", "{,}") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write("efficiency.tex", L)
    SUMMARY["bench"] = B


def label_eff():
    out = {}
    for frac in ("01", "05", "10", "25"):
        for s, tag in (("in", f"c16f_in_lf{frac}"), ("byol", f"c16f_byol_lf{frac}"), ("intra", f"c16f_intra_lf{frac}"),
                       ("ours", f"c16f_ours_lf{frac}")):
            rs = folds(tag)
            out.setdefault(s, {})[frac] = {"acc": ms(rs, "acc"), "f1": ms(rs, "macro_f1"),
                                          "p_vs_in": ptest(rs, folds(f"c16f_in_lf{frac}"), "macro_f1")}
    for s, tag in (("in", "c16f_in_babmix"), ("byol", "c16f_byol_babmix"), ("intra", "c16f_intra_babmix"),
                   ("ours", "c16f_ours_babmix")):
        rs = folds(tag)
        out.setdefault(s, {})["100"] = {"acc": ms(rs, "acc"), "f1": ms(rs, "macro_f1"),
                                       "p_vs_in": ptest(rs, folds("c16f_in_babmix"), "macro_f1")}
    SUMMARY["label_eff"] = out


def perclass():
    rs = {k: folds(t) for k, t in (("in", "c16f_in_babmix"), ("intra", "c16f_intra_babmix"), ("ours", "c16f_ours_babmix"))}
    if not all(rs.values()):
        return
    classes = rs["ours"][0]["classes"]
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from viz.plots import SHORT
    L = [r"\begin{table}[h]", r"\caption{Per-class F1 (\%, mean over five folds), 16 classes, DeepTokenEncoder with three "
         r"initialisations (GAP head).}", r"\label{tab:perclass}",
         r"\centering", r"\small", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r"Class & ImageNet (\%) & Intra-image Mixup (\%) & \method{} (\%) \\", r"\midrule"]
    for i, c in enumerate(classes):
        v = [np.mean([r["per_class_f1"][i] for r in rs[k]]) * 100 for k in ("in", "intra", "ours")]
        b = int(np.argmax(v))
        cells = [fmt(x, bold=j == b) for j, x in enumerate(v)]
        L.append(f"{SHORT.get(c, c)} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    write("perclass_supp.tex", L)


def main():
    from common.data import load_split
    try:
        labels, classes, fold, keep = load_split(16, "five")
        json.dump(np.bincount(labels[keep], minlength=len(classes)).tolist(),
                  open(os.path.join(RUNS, "class_counts16.json"), "w"))
    except Exception as e:  # data not present locally
        print("class counts:", e)
    for f in (table_main, table_ssl, table_ablation, table_arch, table_ft, table_two, table_eff, label_eff, perclass):
        try:
            f()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("FAILED", f.__name__, e)
    json.dump(SUMMARY, open(os.path.join(RUNS, "summary.json"), "w"), indent=1, default=str)
    n = len(glob.glob(os.path.join(RUNS, "cls", "*", "result.json")))
    print("tables written; cls results:", n)


if __name__ == "__main__":
    main()
