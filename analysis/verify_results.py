"""Recompute the numbers reported in the paper from the released predictions.

Part 1 recomputes the metrics of every run used in the paper from its prediction files and compares them with
evaluation_long.csv. Part 2 recomputes the numbers quoted in the tables and the text and compares them with the
values reported in the paper. A claim passes when the recomputed value rounds to the printed one.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_statistics as ra  # noqa: E402
import common as fd  # noqa: E402

EV = pd.read_csv(fd.CACHE / "results" / "evaluation_long.csv")
NAMES = ra.NAMES
ALL11 = NAMES + [fd.EXPLORATORY[0]]
RESULTS = []


def check(label, printed, value, decimals=3):
    ok = value is not None and abs(round(float(value), decimals) - printed) <= 10 ** (-decimals) * 0.51
    RESULTS.append((ok, label, printed, value))


def load(run, prot_dir, ts, seed, best=False):
    p = fd.pred_path(fd.RUNS / prot_dir / run / seed, f"pred_{ts}{'_best' if best else ''}")
    if not p.exists():
        return None
    d = pd.read_csv(p)
    if ts == "official":
        d = d[d.image.isin(fd.official_scored())].reset_index(drop=True)
    d = d[d.y_true >= 0].reset_index(drop=True)
    z = d[[f"z_{c}" for c in fd.CLASSES]].to_numpy()
    d["y_pred"] = z.argmax(1)
    return d, z


def metrics(d, z):
    y, p = d.y_true.to_numpy(), d.y_pred.to_numpy()
    cm = np.zeros((8, 8))
    np.add.at(cm, (y, p), 1)
    prob = np.exp(z - z.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    mal = [0, 2, 7]
    return {"macro_f1": ra.f1_from_cm(cm), "bacc": ra.bacc_from_cm(cm), "accuracy": ra.acc_from_cm(cm),
            "macro_auc": roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(8))),
            "mel_sensitivity": cm[0, 0] / cm[0].sum(),
            "malignant_sensitivity": cm[np.ix_(mal, mal)].sum() / cm[mal].sum(), "n": len(y)}


# ------------------------------------------------------------------ part 1
def part1():
    worst, n = {}, 0
    runs = [(p, r, s) for p in ("image", "lesion") for r in ALL11 for s in sorted(x.name for x in (fd.RUNS / p / r).glob("seed*"))]
    runs += [(f"{p}_cv{k}", "CV_R4_SwinV2T", "seed42") for p in ("image", "lesion") for k in range(5)]
    for prot, run, seed in runs:
        for ts in ("test", "official"):
            for best in (False, True):
                got = load(run, prot, ts, seed, best)
                ref = EV[(EV.protocol == prot) & (EV.name == run) & (EV.seed == int(seed[4:])) & (EV.testset == ts)
                         & (~EV.tta) & (EV.variant == ("best_ckpt" if best else "raw"))]
                if got is None or len(ref) != 1:
                    RESULTS.append((False, f"run file or row missing: {prot} {run} {seed} {ts} best={best}", None, len(ref)))
                    continue
                m = metrics(*got)
                for k, v in m.items():
                    worst[k] = max(worst.get(k, 0), abs(v - ref[k].iloc[0]))
                n += 1
    print(f"part 1: {n} run/test-set/checkpoint combinations recomputed from predictions")
    for k, v in worst.items():
        print(f"   largest difference to evaluation_long, {k}: {v:.2e}")
        RESULTS.append((v < 1e-9, f"evaluation_long reproduces {k} of every paper run", 0, v))


# ------------------------------------------------------------------ part 2
def ev_mean(prot, ts, col, names=NAMES, variant="raw"):
    vals = []
    for r in names:
        sel = EV[(EV.protocol == prot) & (EV.name == r) & (EV.testset == ts) & (~EV.tta) & (EV.variant == variant)]
        vals.append(sel[col].mean())
    return float(np.mean(vals)), vals


def part2():
    sp = fd.splits()
    off = ra.OFFICIAL[ra.OFFICIAL.scored & ra.OFFICIAL.known_class]
    # data
    check("training images", 25331, len(sp), 0)
    for src, v in (("BCN20000", 12413), ("HAM10000", 10015), ("MSK", 819)):
        check(f"{src} images", v, int(sp.source.str.contains(src).sum()), 0)
    check("NV images", 12875, int((sp.label == "NV").sum()), 0)
    check("DF images", 239, int((sp.label == "DF").sum()), 0)
    check("patient-extended groups", 13865, sp.group_id.nunique(), 0)
    spr = sp.reset_index(drop=True)
    lg = ra.lesion_groups(spr)
    ls = pd.Series(lg).value_counts()
    check("lesion groups without patient links", 13913, len(ls), 0)
    check("multi-image lesion groups", 5065, int((ls > 1).sum()), 0)
    check("images in multi-image lesion groups", 16483, int(ls[ls > 1].sum()), 0)
    check("share in multi-image lesion groups %", 65.1, 100 * ls[ls > 1].sum() / len(sp), 1)
    check("largest lesion group", 31, int(ls.max()), 0)
    check("images per lesion group", 1.82, len(sp) / len(ls), 2)
    joined = pd.Series(lg).groupby(spr.group_id.values).nunique()
    check("patient-extended groups joining lesion groups", 30, int((joined > 1).sum()), 0)
    check("lesion groups joined by patient links", 78, int(joined[joined > 1].sum()), 0)
    in_train = np.isin(lg[spr.p1_image_level.values == "test"], lg[spr.p1_image_level.values == "train"])
    check("P1 test images sharing a lesion group", 2910, int(in_train.sum()), 0)
    check("P1 test images sharing a lesion group %", 57.4, 100 * in_train.mean(), 1)
    for col in ("p1_image_level", "p2_lesion_level"):
        for part, v in (("train", 17731), ("val", 2533), ("test", 5067)):
            check(f"{col} {part} size", v, int((sp[col] == part).sum()), 0)
    check("official scored known", 5920, len(off), 0)
    check("official Barcelona", 4409, int((off.source == "Hospital Clinic (BCN)").sum()), 0)
    check("official lesions", 2415, off.lesion_id_archive.nunique(), 0)
    for c, v in (("NV", 40.1), ("MEL", 20.8), ("AK", 6.3)):
        check(f"official share {c}", v, 100 * (off.label == c).mean(), 1)
    t2 = sp[sp.p2_lesion_level == "test"]
    for c, v in (("NV", 50.8), ("MEL", 17.8), ("AK", 3.4)):
        check(f"internal share {c}", v, 100 * (t2.label == c).mean(), 1)
    n_same = fd.same_lesion_counts()
    check("leaked P1 test images", 2926, int((n_same > 0).sum()), 0)
    check("P1 test groups", 4190, sp[sp.p1_image_level == "test"].group_id.nunique(), 0)
    check("P2 test groups", 2772, t2.group_id.nunique(), 0)
    v = sp[sp.p2_lesion_level == "val"]
    check("P2 val groups", 1387, v.group_id.nunique(), 0)
    check("P2 val DF", 24, int((v.label == "DF").sum()), 0)
    check("P2 val VASC", 25, int((v.label == "VASC").sum()), 0)
    g1 = len(set(lg[spr.p1_image_level.values == "train"]))
    g2 = len(set(lg[spr.p2_lesion_level.values == "train"]))
    check("more distinct training lesions under P1 %", 12.6, 100 * (g1 / g2 - 1), 1)
    # identical files among leaked images
    md5_train = set(sp.md5_bytes[sp.p1_image_level == "train"].dropna())
    te = sp[sp.p1_image_level == "test"].set_index("image")
    leaked = te.index[te.index.map(n_same) > 0]
    ident = int(te.loc[leaked, "md5_bytes"].isin(md5_train).sum())
    check("leaked test images with an identical training file", 11, ident, 0)
    check("leaked test images with only other photographs", 2915, len(leaked) - ident, 0)

    # Table 5
    tab = fd.macro_f1_table()
    printed = {"R1_ResNet50": (0.677, 0.522, 0.495, 0.506), "R2_EfficientNetV2S": (0.807, 0.611, 0.562, 0.552),
               "R3_ViTS16": (0.805, 0.600, 0.561, 0.545), "R4_SwinV2T": (0.834, 0.644, 0.604, 0.565),
               "R5_ConvNeXtV2T": (0.852, 0.640, 0.604, 0.573), "R6_MaxViTT": (0.849, 0.644, 0.591, 0.585),
               "B1_SwinV2T": (0.852, 0.653, 0.592, 0.579), "B1c_ConvNeXtV2T": (0.836, 0.643, 0.619, 0.578),
               "B2_SwinV2T_GLC": (0.863, 0.656, 0.598, 0.583), "B3_ConvNeXtV2T_GLC": (0.850, 0.647, 0.616, 0.594),
               "C2_ConvNeXtV2T_384_GLC2": (0.867, 0.660, 0.645, 0.617)}
    ci_printed = {"R1_ResNet50": (0.155, 0.106, 0.204, 0.166, 0.104, 0.228),
                  "R2_EfficientNetV2S": (0.197, 0.147, 0.247, 0.186, 0.123, 0.250),
                  "R3_ViTS16": (0.205, 0.154, 0.257, 0.189, 0.126, 0.252),
                  "R4_SwinV2T": (0.190, 0.145, 0.235, 0.152, 0.098, 0.206),
                  "R5_ConvNeXtV2T": (0.213, 0.167, 0.259, 0.182, 0.126, 0.239),
                  "R6_MaxViTT": (0.205, 0.159, 0.252, 0.200, 0.140, 0.261),
                  "B1_SwinV2T": (0.199, 0.155, 0.243, 0.186, 0.134, 0.239),
                  "B1c_ConvNeXtV2T": (0.192, 0.151, 0.234, 0.152, 0.101, 0.203),
                  "B2_SwinV2T_GLC": (0.207, 0.163, 0.251, 0.192, 0.139, 0.245),
                  "B3_ConvNeXtV2T_GLC": (0.204, 0.162, 0.246, 0.182, 0.130, 0.233),
                  "C2_ConvNeXtV2T_384_GLC2": (0.206, 0.163, 0.250, 0.178, 0.124, 0.232)}
    for _, r in tab.iterrows():
        for k, col in enumerate(("P1_test", "P2_test", "P1_official", "P2_official")):
            check(f"Table 4 {r.run} {col}", printed[r.run][k], r[col])
    per = per_model_ci(ALL11)
    for run, vals in ci_printed.items():
        for k, key in enumerate(("infl", "infl_lo", "infl_hi", "did", "did_lo", "did_hi")):
            check(f"Table 4 {run} {key}", vals[k], per[run][key])

    # Table 5
    for label, names, other, scale, best, pv in (
            ("primary", NAMES, "official", 1, False, (0.197, 0.164, 0.230, 0.179, 0.142, 0.215)),
            ("six baselines", NAMES[:6], "official", 1, False, (0.194, 0.159, 0.230, 0.179, 0.138, 0.220)),
            ("four ablation models", NAMES[6:], "official", 1, False, (0.201, 0.165, 0.236, 0.178, 0.138, 0.217)),
            ("Barcelona", NAMES, "official_bcn", 1, False, (0.197, 0.164, 0.230, 0.177, 0.137, 0.217)),
            ("ViDIR", NAMES, "official_vidir", 1, False, (0.197, 0.164, 0.230, 0.196, 0.158, 0.234)),
            ("seed SD tripled", NAMES, "official", 3, False, (0.197, 0.160, 0.233, 0.179, 0.135, 0.223)),
            ("eleven networks", ALL11, "official", 1, False, (0.198, 0.165, 0.231, 0.179, 0.142, 0.215)),
            ("best-validation checkpoints", NAMES, "official", 1, True, (0.192, 0.158, 0.226, 0.173, 0.136, 0.209))):
        r = contrasts_variant(names, other, scale, best)
        got = (r["infl"]["estimate"], *r["infl"]["ci"], r["did"]["estimate"], *r["did"]["ci"])
        for k in range(6):
            check(f"Table 5 {label} [{k}]", pv[k], got[k])

    inf = [ev_mean("image", "test", "macro_f1")[1][i] - ev_mean("lesion", "test", "macro_f1")[1][i] for i in range(10)]
    check("inflation range low", 0.155, min(inf))
    check("inflation range high", 0.213, max(inf))
    p2off = ev_mean("lesion", "official", "macro_f1")[1]
    check("P2 official macro-F1 low", 0.51, min(p2off), 2)
    check("P2 official macro-F1 high", 0.59, max(p2off), 2)
    a1, a2 = ev_mean("image", "test_lesion_agg", "macro_f1")[0], ev_mean("lesion", "test_lesion_agg", "macro_f1")[0]
    check("lesion-aggregated inflation", 0.166, a1 - a2)
    # performance levels quoted in the text: the reference model, ConvNeXtV2-T with GLC
    import reference_model_values as rmv
    rmv.main()
    import json
    R = json.loads((Path(__file__).resolve().parent / "reference_model_values.json").read_text(encoding="utf-8"))
    for key, v in (("bacc_p1_leaked", 0.910), ("bacc_p1_not_leaked", 0.673), ("bacc_p2_test", 0.651),
                   ("common_acc_P1_leaked", 0.919), ("common_acc_P2_leaked", 0.723),
                   ("common_acc_P1_not_leaked", 0.877), ("common_acc_P2_not_leaked", 0.887)):
        check(f"reference model {key}", v, R[key])
    for key, v in (("0", 0.804), ("\u22654", 0.953)):
        check(f"reference model standardised accuracy, {key} same-group images", v, R["dose_standardised_accuracy"][key])
    # rank agreement
    tabm = tab.set_index("run")
    for label, names, prot, tv, pv in (("six baselines P1", NAMES[:6], "P1", 0.87, 0.017),
                                       ("six baselines P2", NAMES[:6], "P2", 0.87, 0.017),
                                       ("ten models P1", NAMES, "P1", 0.47, 0.073),
                                       ("ten models P2", NAMES, "P2", 0.73, 0.002)):
        t, p = stats.kendalltau(tabm.loc[names, f"{prot}_test"], tabm.loc[names, f"{prot}_official"])
        check(f"Kendall tau {label}", tv, t, 2)
        check(f"Kendall p {label}", pv, p, 3)
    # validation dynamics of the reference model, seed 42
    for prot, (v5, v30) in (("P2", (0.598, 0.605)), ("P1", (0.755, 0.851))):
        check(f"validation macro-F1 epoch 5 {prot}", v5, R[f"val_macro_f1_{prot}"]["5"])
        check(f"validation macro-F1 epoch 30 {prot}", v30, R[f"val_macro_f1_{prot}"]["30"])
    # best-validation versus final weights, lesion-level runs
    shared = [r for r in NAMES[6:]] + [fd.EXPLORATORY[0]]
    di, do, better = [], [], 0
    for r in shared:
        for s in fd.seeds(r, "P2"):
            q = lambda ts, v: EV[(EV.protocol == "lesion") & (EV.name == r) & (EV.seed == int(s[4:])) & (EV.testset == ts)
                                 & (~EV.tta) & (EV.variant == v)].macro_f1.iloc[0]
            di.append(q("test", "best_ckpt") - q("test", "raw"))
            do.append(q("official", "best_ckpt") - q("official", "raw"))
            better += do[-1] > 0
    check("best-checkpoint internal change, shared recipe", 0.001, np.mean(di))
    check("best-checkpoint official change, shared recipe", 0.013, np.mean(do))
    check("shared-recipe runs improved on official", 14, better, 0)
    check("shared-recipe lesion-level runs", 15, len(do), 0)
    dp = []
    for r in NAMES[:6]:
        for s in fd.seeds(r, "P2"):
            q = lambda v: EV[(EV.protocol == "lesion") & (EV.name == r) & (EV.seed == int(s[4:])) & (EV.testset == "official")
                             & (~EV.tta) & (EV.variant == v)].macro_f1.iloc[0]
            dp.append(q("best_ckpt") - q("raw"))
    check("best-checkpoint official change, plain recipe", -0.004, np.mean(dp))
    # cross-validation
    cv_checks()


def per_model_ci(names):
    """Per-model intervals: seed variance pooled over the ten main models, and over all eleven for the 384-px row."""
    eleven = ra.contrasts(names=ALL11)["per_model"]   # the original per-model table pools over all eleven
    out = {}
    for run in names:
        r = eleven[run]
        out[run] = {"infl": r["infl"], "infl_lo": r["infl_ci"][0], "infl_hi": r["infl_ci"][1],
                    "did": r["did"], "did_lo": r["did_ci"][0], "did_hi": r["did_ci"][1]}
    return out


def contrasts_variant(names, other, scale, best):
    """ra.contrasts, optionally on the best-validation predictions."""
    if not best:
        return ra.contrasts(other=other, names=names, scale_p1_sd=scale)
    old = fd.predictions

    def best_pred(run, prot, testset, seed="seed42"):
        d = pd.read_csv(fd.pred_path(fd.RUNS / fd.PROTOCOL[prot] / run / seed, f"pred_{testset}_best"))
        if testset == "official":
            d = d[d.image.isin(fd.official_scored())].reset_index(drop=True)
        d["y_pred"] = d[[f"z_{c}" for c in fd.CLASSES]].to_numpy().argmax(1)
        return d
    fd.predictions = best_pred
    ra.CACHE_CM.clear()
    try:
        return ra.contrasts(other=other, names=names, scale_p1_sd=scale)
    finally:
        fd.predictions = old
        ra.CACHE_CM.clear()


def cv_checks():
    sp = fd.splits().set_index("image")
    pooled = {}
    folds = {"image": [], "lesion": []}
    for scheme in ("image", "lesion"):
        parts = []
        for k in range(5):
            d, _ = load("CV_R4_SwinV2T", f"{scheme}_cv{k}", "test", "seed42")
            o, _ = load("CV_R4_SwinV2T", f"{scheme}_cv{k}", "official", "seed42")
            parts.append(d)
            f_int = metrics(d, d[[f"z_{c}" for c in fd.CLASSES]].to_numpy())["macro_f1"]
            f_off = metrics(o, o[[f"z_{c}" for c in fd.CLASSES]].to_numpy())["macro_f1"]
            folds[scheme].append((f_int, f_off))
        pooled[scheme] = pd.concat(parts)
    cm = {}
    for scheme, d in pooled.items():
        m = np.zeros((8, 8))
        np.add.at(m, (d.y_true.values, d.y_pred.values), 1)
        cm[scheme] = ra.f1_from_cm(m)
    check("CV pooled inflation", 0.202, cm["image"] - cm["lesion"])
    infl = [folds["image"][k][0] - folds["lesion"][k][0] for k in range(5)]
    did = [(folds["image"][k][0] - folds["image"][k][1]) - (folds["lesion"][k][0] - folds["lesion"][k][1]) for k in range(5)]
    gap1 = [folds["image"][k][0] - folds["image"][k][1] for k in range(5)]
    gap2 = [folds["lesion"][k][0] - folds["lesion"][k][1] for k in range(5)]
    check("CV mean inflation", 0.203, np.mean(infl))
    check("CV SD inflation", 0.025, np.std(infl, ddof=1))
    check("CV mean DiD", 0.192, np.mean(did))
    check("CV SD DiD", 0.042, np.std(did, ddof=1))
    check("CV image gap mean", 0.229, np.mean(gap1))
    check("CV image gap SD", 0.005, np.std(gap1, ddof=1))
    check("CV lesion gap min", -0.023, min(gap2))
    check("CV lesion gap max", 0.086, max(gap2))
    check("CV lesion gap mean", 0.037, np.mean(gap2))
    check("CV fold 0 among two largest lesion gaps", 1, float(sorted(gap2, reverse=True).index(gap2[0]) < 2), 0)


def part3():
    """Sensitivity analyses written by sensitivity_analyses.py and statistics_results.json."""
    import json
    here = Path(__file__).resolve().parent
    if not (here / "sensitivity_results.json").exists():
        RESULTS.append((False, "run analysis/sensitivity_analyses.py first", None, None))
        return
    S = json.loads((here / "sensitivity_results.json").read_text(encoding="utf-8"))
    P = json.loads((here / "statistics_results.json").read_text(encoding="utf-8"))

    def est_ci(label, printed, r):
        for k, v in enumerate((r["estimate"], *r["ci"])):
            check(f"{label} [{k}]", printed[k], v)

    sv = S["seed_variance"]
    for key, v in (("sd_internal", 0.009), ("sd_official", 0.010), ("sd_gap", 0.014), ("sd_gap_if_independent", 0.013),
                   ("sd_gap_least_favourable", 0.019)):
        check(f"seed {key}", v, sv[key])
    check("seed correlation internal and official", -0.15, sv["correlation"], 2)
    check("degrees of freedom of the seed variance", 12, sv["df"], 0)
    est_ci("Table 5 least favourable seed correlation, DiD", (0.179, 0.141, 0.216), sv["did_least_favourable"])
    est_ci("Table 5 seed 42 under both splits, inflation", (0.195, 0.161, 0.229), S["subsets"]["seed42_both"]["infl"])
    est_ci("Table 5 seed 42 under both splits, DiD", (0.176, 0.138, 0.213), S["subsets"]["seed42_both"]["did"])
    for name, infl, did_ in (("official_test", (0.195, 0.160, 0.229), (0.177, 0.139, 0.214)),
                             ("internal_test", (0.197, 0.163, 0.230), (0.179, 0.142, 0.216)),
                             ("uniform", (0.209, 0.167, 0.251), (0.191, 0.146, 0.237))):
        est_ci(f"Table 5 class distribution of {name}, inflation", infl, S["class_distribution"][name]["infl"])
        est_ci(f"Table 5 class distribution of {name}, DiD", did_, S["class_distribution"][name]["did"])
        check(f"class distribution of {name}, official difference", 0.018, S["class_distribution"][name]["gain"]["estimate"])
    o = S["official_similarity"]
    check("official images with similarity of at least 0.95", 196, o["similarity_ge_0.95"]["removed"], 0)
    check("official difference without them", 0.018, o["similarity_ge_0.95"]["gain"]["estimate"])
    est_ci("DiD without them", (0.178, 0.142, 0.215), o["similarity_ge_0.95"]["did"])
    for key, g, d in (("most_similar_10pct", 0.018, 0.179), ("most_similar_25pct", 0.016, 0.181),
                      ("most_similar_50pct", 0.015, 0.182)):
        check(f"official difference without the {key}", g, o[key]["gain"]["estimate"])
        check(f"DiD without the {key}", d, o[key]["did"]["estimate"])
    t = S["partitions"]
    for key, im, gr in (("image_level_train", 17731, 10951), ("image_level_val", 2533, 2280), ("image_level_test", 5067, 4190),
                        ("lesion_level_train", 17731, 9706), ("lesion_level_val", 2533, 1387), ("lesion_level_test", 5067, 2772)):
        check(f"Table 2 {key} images", im, t[key]["images"], 0)
        check(f"Table 2 {key} groups", gr, t[key]["groups"], 0)
    check("Table 2 image-level validation images with a group in training", 1444, t["image_level_val"]["images_with_group_in_train"], 0)
    check("Table 2 image-level test images with a group in training", 2926, t["image_level_test"]["images_with_group_in_train"], 0)
    check("more training groups under image-level splitting, %", 12.8, t["training_groups_image_over_lesion_pct"], 1)
    e = t["lesion_level_test_exposure"]
    check("lesion-level test images that were used in model development", 1493,
          e["were_validation_images"] + e["were_test_images"], 0)
    check("lesion-level test groups holding such images", 1166, e["groups_holding_such_images"], 0)
    m = t["groups_with_more_than_one_diagnosis"]
    for key, v in (("groups", 16), ("images", 44), ("formed_by_patient_links", 15), ("in_lesion_level_test", 5),
                   ("images_in_lesion_level_test", 12)):
        check(f"groups with more than one diagnosis, {key}", v, m[key], 0)
    check("group-aggregated difference without these groups", 0.166, S["group_aggregated"]["without_mixed_groups"]["difference"])
    cv = S["cross_validation"]
    for key, lo, hi in (("inflation", 0.169, 0.232), ("did", 0.150, 0.249)):
        check(f"cross-validation {key} minimum", lo, cv[key]["min"])
        check(f"cross-validation {key} maximum", hi, cv[key]["max"])
    lo, hi = cv["swinv2t_did_ci_in_main_analysis"]
    check("SE of the SwinV2-T DiD in the main analysis", 0.028, (hi - lo) / 3.92)
    sc = S["official_screen"]
    check("highest similarity of an official image", 0.979, sc["highest_similarity"])
    for thr, v in (("0.97", 2), ("0.96", 38), ("0.95", 196), ("0.93", 900)):
        check(f"official eight-class images with similarity of at least {thr}", v, sc[f"eight_class_images_ge_{thr}"], 0)
    c = P["common_images"]
    for key, v in (("leakfree_did_acc", (-0.010, -0.024, 0.004)), ("leakfree_did_bacc", (-0.059, -0.125, 0.008)),
                   ("leakfree_did_macro_f1", (-0.051, -0.112, 0.011))):
        est_ci(key, v, c[key])
    check("break-even factor of the image-level seed SD, DiD", 20, P["break_even_sd_factor_did"], 0)
    # Table 6, specificities of the reference model
    br = P["binary_rates"]
    for key, vals in (("mel_spec", (0.973, 0.942, 0.928, 0.930)), ("mal_spec", (0.947, 0.893, 0.833, 0.833))):
        for v, cell in zip(vals, ("P1_test", "P2_test", "P1_official", "P2_official")):
            check(f"Table 6 reference model {key} {cell}", v, br[cell][key])
    # Table 1, row of this study: the reference model, ConvNeXtV2-T with GLC
    for prot, ts, acc, mf1 in (("image", "test", 89.5, 0.850), ("lesion", "test", 78.6, 0.647),
                               ("image", "official", 72.2, 0.616), ("lesion", "official", 71.5, 0.594)):
        check(f"Table 1 this study, {prot} {ts} accuracy %", acc, 100 * ev_mean(prot, ts, "accuracy", names=["B3_ConvNeXtV2T_GLC"])[0], 1)
        check(f"Table 1 this study, {prot} {ts} macro-F1", mf1, ev_mean(prot, ts, "macro_f1", names=["B3_ConvNeXtV2T_GLC"])[0])

if __name__ == "__main__":
    part1()
    part2()
    part3()
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(exist_ok=True)
    pd.DataFrame(RESULTS, columns=["passed", "quantity", "reported", "recomputed"]).to_csv(
        out / "verification.csv", index=False)
    bad = [r for r in RESULTS if not r[0]]
    print(f"\n{len(RESULTS)} checks, {len(RESULTS) - len(bad)} passed, {len(bad)} failed")
    for ok, label, printed, value in bad:
        print(f"   FAIL {label}: printed {printed}, recomputed {value}")
