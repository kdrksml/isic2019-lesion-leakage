"""Sensitivity analyses and partition counts reported next to the main contrasts.

1. Seed variance of the internal score, the official score and their within-run gap, and the DiD under the least
   favourable correlation between the two scores.
2. Inflation and DiD with seed 42 under both splits, for the six baselines and for the four ablation models.
3. Inflation, official difference and DiD after rescaling every confusion matrix to one class distribution.
4. Official difference and DiD without the official test images that are most similar to a training image.
5. Images and groups of every partition, overlap with training, exposure of the test partitions to the
   model development on the image-level split, and groups that contain more than one diagnosis.
6. Group-aggregated internal macro-F1 with and without the groups that contain more than one diagnosis.
7. Cross-validation of SwinV2-T: variation of the contrasts across the five partition draws.
8. Counts of the similarity screen of the official test set.

Run: python analysis/sensitivity_analyses.py   (writes analysis/sensitivity_results.json)
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as fd  # noqa: E402
import paired_statistics as ps  # noqa: E402

NAMES = ps.NAMES
f1 = ps.f1_from_cm
OUT = {}


def pack(r):
    return {k: r[k] for k in ("estimate", "se", "ci", "p")}


def point_f1(d):
    cm = np.zeros((ps.NC, ps.NC))
    np.add.at(cm, (d.y_true.values, d.y_pred.values), 1)
    return float(f1(cm))


def did(metric=f1, other="official", names=NAMES, subset=None, gap_var=None, p2_seed42=False):
    """Mean DiD with the seed variance of the within-run gap (or a given gap variance for both protocols)."""
    Ti, To = ps.table(metric, "test", names, subset=subset), ps.table(metric, other, names)
    vg1, vg2 = ps.gap_vars(Ti, To, names) if gap_var is None else (gap_var, gap_var)
    pts, bts, vs = [], [], []
    for run in names:
        i1, i2, o1, o2 = Ti[("P1", run)], Ti[("P2", run)], To[("P1", run)], To[("P2", run)]
        if p2_seed42:
            ci, bi = ps.run_cms(run, "P2", "test", "seed42", subset)
            co, bo = ps.run_cms(run, "P2", other, "seed42")
            i2 = {"pt": float(metric(ci)), "boot": metric(bi), "k": 1}
            o2 = {"pt": float(metric(co)), "boot": metric(bo), "k": 1}
        pts.append((i1["pt"] - o1["pt"]) - (i2["pt"] - o2["pt"]))
        bts.append((i1["boot"] - o1["boot"]) - (i2["boot"] - o2["boot"]))
        vs.append(vg1 / min(i1["k"], o1["k"]) + vg2 / min(i2["k"], o2["k"]))
    return ps.summarise(pts, bts, vs)


# ------------------------------------------------------------------ 1. seed variance components
def seed_variance():
    num = {"int": 0.0, "off": 0.0, "gap": 0.0, "cov": 0.0}
    df = models = 0
    for run in NAMES:
        rows = []
        for s in fd.seeds(run, "P2"):
            ci, _ = ps.run_cms(run, "P2", "test", s)
            co, _ = ps.run_cms(run, "P2", "official", s)
            rows.append((float(f1(ci)), float(f1(co))))
        a = np.array(rows)
        if len(a) < 2:
            continue
        k = len(a) - 1
        num["int"] += np.var(a[:, 0], ddof=1) * k
        num["off"] += np.var(a[:, 1], ddof=1) * k
        num["gap"] += np.var(a[:, 0] - a[:, 1], ddof=1) * k
        num["cov"] += np.cov(a[:, 0], a[:, 1], ddof=1)[0, 1] * k
        df += k
        models += 1
    v = {k: x / df for k, x in num.items()}
    res = {"models_with_replicates": models, "df": df, "sd_internal": math.sqrt(v["int"]), "sd_official": math.sqrt(v["off"]),
           "sd_gap": math.sqrt(v["gap"]), "sd_gap_if_independent": math.sqrt(v["int"] + v["off"]),
           "sd_gap_least_favourable": math.sqrt(v["int"]) + math.sqrt(v["off"]),
           "correlation": v["cov"] / math.sqrt(v["int"] * v["off"])}
    res["did_least_favourable"] = pack(did(gap_var=res["sd_gap_least_favourable"] ** 2))
    OUT["seed_variance"] = res
    print("seed variance", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in res.items() if k != "did_least_favourable"})
    print("DiD, least favourable correlation", ps.fmt(res["did_least_favourable"]))


# ------------------------------------------------------------------ 2. seed 42 under both splits, model subsets
def subsets():
    Ti = ps.table(f1, "test")
    vi1, vi2 = ps.seed_vars(Ti)
    pts, bts, vs = [], [], []
    for run in NAMES:
        c1, b1 = ps.run_cms(run, "P1", "test", "seed42")
        c2, b2 = ps.run_cms(run, "P2", "test", "seed42")
        pts.append(float(f1(c1)) - float(f1(c2)))
        bts.append(f1(b1) - f1(b2))
        vs.append(vi1 + vi2)
    res = {"seed42_both": {"infl": pack(ps.summarise(pts, bts, vs)), "did": pack(did(p2_seed42=True))}}
    for name, names in (("six_baselines", NAMES[:6]), ("four_ablation_models", NAMES[6:])):
        c = ps.contrasts(names=names)
        res[name] = {"infl": pack(c["infl"]), "did": pack(c["did"]), "gain": pack(c["gain"])}
    OUT["subsets"] = res
    for k, v in res.items():
        print(k, "inflation", ps.fmt(v["infl"]), "| DiD", ps.fmt(v["did"]))


# ------------------------------------------------------------------ 3. common class distribution
def class_distribution():
    sp = ps.SPLITS
    off = ps.OFFICIAL[ps.OFFICIAL.scored & ps.OFFICIAL.known_class]
    mixes = {"official_test": off.label.value_counts(normalize=True).reindex(fd.CLASSES).values,
             "internal_test": sp.label[sp.p2_lesion_level == "test"].value_counts(normalize=True).reindex(fd.CLASSES).values,
             "uniform": np.full(ps.NC, 1 / ps.NC)}
    res = {}
    for name, prev in mixes.items():
        metric = lambda cm, p=np.asarray(prev, float): ps.prevalence_f1(cm, p)  # noqa: E731
        c = ps.contrasts(metric=metric)
        res[name] = {"infl": pack(c["infl"]), "gain": pack(c["gain"]), "did": pack(c["did"])}
        print(f"class distribution of {name}: inflation {ps.fmt(c['infl'])} | official {ps.fmt(c['gain'])} | DiD {ps.fmt(c['did'])}")
    OUT["class_distribution"] = res


# ------------------------------------------------------------------ 4. official test without the most similar images
def official_similarity():
    cand = pd.read_csv(fd.CACHE / "audit" / "neardup_official_candidates.csv").set_index("query")
    sim = cand.sim[cand.index.isin(fd.official_scored())]
    Ti = ps.table(f1, "test")
    To_full = ps.table(f1, "official")
    vg1, vg2 = ps.gap_vars(Ti, To_full)
    vo1, vo2 = ps.seed_vars(To_full)
    cuts = [("similarity_ge_0.95", sim.index[sim >= 0.95]), ("similarity_ge_0.93", sim.index[sim >= 0.93])]
    for q in (0.10, 0.25, 0.50):
        cuts.append((f"most_similar_{int(q * 100)}pct", sim.index[sim >= sim.quantile(1 - q)]))
    res = {}
    for label, drop in cuts:
        keep = set(sim.index) - set(drop)
        To = ps.table(f1, "official", subset=keep)
        g, d = ([], [], []), ([], [], [])
        for run in NAMES:
            i1, i2, o1, o2 = Ti[("P1", run)], Ti[("P2", run)], To[("P1", run)], To[("P2", run)]
            g[0].append(o1["pt"] - o2["pt"]), g[1].append(o1["boot"] - o2["boot"]), g[2].append(vo1 / o1["k"] + vo2 / o2["k"])
            d[0].append((i1["pt"] - o1["pt"]) - (i2["pt"] - o2["pt"]))
            d[1].append((i1["boot"] - o1["boot"]) - (i2["boot"] - o2["boot"]))
            d[2].append(vg1 / min(i1["k"], o1["k"]) + vg2 / min(i2["k"], o2["k"]))
        res[label] = {"removed": int(len(drop)), "gain": pack(ps.summarise(*g)), "did": pack(ps.summarise(*d))}
        print(f"official test without {label}: removed {len(drop)}, official {ps.fmt(res[label]['gain'])}, DiD {ps.fmt(res[label]['did'])}")
    OUT["official_similarity"] = res


# ------------------------------------------------------------------ 5. partitions, exposure, mixed diagnoses
def partitions():
    df = ps.SPLITS.reset_index(drop=True)
    res = {}
    for col, name in (("p1_image_level", "image_level"), ("p2_lesion_level", "lesion_level")):
        tr = set(df.group_id[df[col] == "train"])
        for part in ("train", "val", "test"):
            s = df[df[col] == part]
            res[f"{name}_{part}"] = {"images": int(len(s)), "groups": int(s.group_id.nunique()),
                                     "images_with_group_in_train": None if part == "train" else int(s.group_id.isin(tr).sum())}
    res["training_groups_image_over_lesion_pct"] = 100 * (res["image_level_train"]["groups"] / res["lesion_level_train"]["groups"] - 1)
    # model development used the image-level split, so their validation and test images are those of P1
    t = df[df.p2_lesion_level == "test"]
    exposed = t.p1_image_level.isin(["val", "test"])
    g_exposed = set(df.group_id[df.p1_image_level.isin(["val", "test"])])
    res["lesion_level_test_exposure"] = {
        "were_validation_images": int((t.p1_image_level == "val").sum()),
        "were_test_images": int((t.p1_image_level == "test").sum()),
        "groups_holding_such_images": int(t.group_id[exposed].nunique()),
        "images_in_these_groups": int(t.group_id.isin(g_exposed).sum())}
    labels = df.groupby("group_id").label.nunique()
    mixed = set(labels[labels > 1].index)
    t2 = df[(df.p2_lesion_level == "test") & df.group_id.isin(mixed)]
    res["groups_with_more_than_one_diagnosis"] = {
        "groups": len(mixed), "images": int(df.group_id.isin(mixed).sum()),
        "formed_by_patient_links": len(mixed & set(df.group_id[df.patient_id_archive.notna()])),
        "in_lesion_level_test": int(t2.group_id.nunique()), "images_in_lesion_level_test": int(len(t2))}
    OUT["partitions"] = res
    for k, v in res.items():
        print("partitions", k, v)
    return mixed


def group_aggregated(mixed):
    """Mean class probabilities over the test images of a group; the group label is the most frequent image label."""
    def agg_f1(d, drop):
        if drop:
            d = d[~d.group.isin(mixed)]
        z = d[[f"z_{c}" for c in fd.CLASSES]].to_numpy()
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        t = pd.DataFrame(p, columns=fd.CLASSES)
        t["group"], t["y"] = d.group.values, d.y_true.values
        a = t.groupby("group").agg({**{c: "mean" for c in fd.CLASSES}, "y": lambda s: s.mode().iloc[0]})
        cm = np.zeros((ps.NC, ps.NC))
        np.add.at(cm, (a.y.values.astype(int), a[fd.CLASSES].values.argmax(1)), 1)
        return float(f1(cm))
    res = {}
    for drop in (False, True):
        mean = {prot: float(np.mean([np.mean([agg_f1(fd.predictions(r, prot, "test", s), drop) for s in fd.seeds(r, prot)])
                                     for r in NAMES])) for prot in ("P1", "P2")}
        res["without_mixed_groups" if drop else "all_groups"] = {"difference": mean["P1"] - mean["P2"]}
    OUT["group_aggregated"] = res
    print("group aggregated", res)


# ------------------------------------------------------------------ 7. cross-validation across partition draws
def cross_validation():
    scored = fd.official_scored()

    def load(scheme, f, ts):
        run = fd.RUNS / f"{scheme}_cv{f}" / "CV_R4_SwinV2T" / "seed42"
        if not run.exists():                     # grouped fold 0 is the lesion-level split of the main analysis
            run = fd.RUNS / scheme / "R4_SwinV2T" / "seed42"
        d = pd.read_csv(fd.pred_path(run, f"pred_{ts}"))
        if ts == "official":
            d = d[d.image.isin(scored)]
        return d.assign(y_pred=d[[f"z_{c}" for c in fd.CLASSES]].to_numpy().argmax(1))
    rows = []
    for f in range(5):
        r = {"fold": f}
        for scheme, tag in (("image", "P1"), ("lesion", "P2")):
            r[f"{tag}_internal"] = point_f1(load(scheme, f, "test"))
            r[f"{tag}_official"] = point_f1(load(scheme, f, "official"))
        r["inflation"] = r["P1_internal"] - r["P2_internal"]
        r["did"] = r["inflation"] - (r["P1_official"] - r["P2_official"])
        rows.append(r)
    t = pd.DataFrame(rows)
    res = {"folds": rows}
    for k in ("inflation", "did"):
        res[k] = {"mean": float(t[k].mean()), "sd": float(t[k].std(ddof=1)), "min": float(t[k].min()), "max": float(t[k].max())}
        print(f"cross-validation {k}: mean {t[k].mean():.3f}, SD {t[k].std(ddof=1):.3f}, range {t[k].min():.3f} to {t[k].max():.3f}")
    se = (ps.contrasts(names=["R4_SwinV2T"], pool=NAMES)["per_model"]["R4_SwinV2T"])
    res["swinv2t_did_ci_in_main_analysis"] = se["did_ci"]
    OUT["cross_validation"] = res


# ------------------------------------------------------------------ 8. similarity screen of the official test set
def official_screen():
    c = pd.read_csv(fd.CACHE / "audit" / "neardup_official_candidates.csv")
    known = c["query"].isin(fd.official_scored())
    res = {"scored_images": int(len(c)), "eight_class_images": int(known.sum()), "highest_similarity": float(c.sim.max())}
    for thr in (0.93, 0.95, 0.96, 0.97):
        res[f"eight_class_images_ge_{thr}"] = int(((c.sim >= thr) & known).sum())
    OUT["official_screen"] = res
    print("official screen", res)


if __name__ == "__main__":
    seed_variance()
    subsets()
    class_distribution()
    official_similarity()
    mixed_groups = partitions()
    group_aggregated(mixed_groups)
    cross_validation()
    official_screen()
    Path(__file__).with_name("sensitivity_results.json").write_text(
        json.dumps(OUT, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)), encoding="utf-8")
    print("written analysis/sensitivity_results.json")
