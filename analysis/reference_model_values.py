"""Single-model values of the reference model, ConvNeXtV2-T with the shared recipe and GLC, used in the text where a
performance level is quoted (balanced accuracy on leaked and non-leaked test images, accuracy by number of same-group
training images, accuracy on the common test images, validation macro-F1 by epoch).

Run: python analysis/reference_model_values.py   (writes analysis/reference_model_values.json)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as fd  # noqa: E402

REF = "B3_ConvNeXtV2T_GLC"
NC = len(fd.CLASSES)


def bacc(d):
    rec = [np.mean(d.y_pred[d.y_true == k] == k) for k in range(NC) if (d.y_true == k).any()]
    return float(np.mean(rec))


def acc(d):
    return float(np.mean(d.y_pred == d.y_true))


def main():
    out = {}
    n_same = fd.same_lesion_counts()
    p1 = fd.predictions(REF, "P1", "test")                         # one seed, 42, under the image-level split
    leaked = p1.image.map(n_same) > 0
    out["bacc_p1_leaked"] = bacc(p1[leaked])
    out["bacc_p1_not_leaked"] = bacc(p1[~leaked])
    out["bacc_p2_test"] = float(np.mean([bacc(fd.predictions(REF, "P2", "test", s)) for s in fd.seeds(REF, "P2")]))
    out["acc_p2_test"] = float(np.mean([acc(fd.predictions(REF, "P2", "test", s)) for s in fd.seeds(REF, "P2")]))

    # accuracy by number of same-group training images, standardised to the class mix of the P1 test partition
    labels = ["0", "1", "2–3", "≥4"]
    bins = pd.cut(n_same, [-1, 0, 1, 3, np.inf], labels=labels)
    d = p1.set_index("image")
    d["bin"], d["ok"] = bins.reindex(d.index), d.y_pred == d.y_true
    w = d.y_true.value_counts(normalize=True)
    per = d.groupby(["bin", "y_true"], observed=True).ok.mean().unstack()
    std = (per * w).sum(1) / per.notna().mul(w).sum(1)
    out["dose_standardised_accuracy"] = {k: float(std[k]) for k in labels}

    # accuracy on the test images common to both splits, seed 42 under both splits
    sp = fd.splits()
    common = set(sp[(sp.p1_image_level == "test") & (sp.p2_lesion_level == "test")].image)
    leaked_common = common & set(n_same[n_same > 0].index)
    for prot in ("P1", "P2"):
        x = fd.predictions(REF, prot, "test")
        x = x[x.image.isin(common)]
        m = x.image.isin(leaked_common)
        out[f"common_acc_{prot}_leaked"] = acc(x[m])
        out[f"common_acc_{prot}_not_leaked"] = acc(x[~m])

    # validation macro-F1 by epoch, seed 42
    for prot, folder in (("P1", "image"), ("P2", "lesion")):
        h = pd.read_csv(fd.RUNS / folder / REF / "seed42" / "history.csv").set_index("epoch")
        out[f"val_macro_f1_{prot}"] = {int(e): float(v) for e, v in h.val_macro_f1.items()}
    Path(__file__).with_name("reference_model_values.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        if not k.startswith("val_"):
            print(k, json.dumps(v))                     # ASCII output, also on consoles without Unicode
    for prot in ("P1", "P2"):
        v = out[f"val_macro_f1_{prot}"]
        print(prot, "validation macro-F1, epochs 1, 5, 10, 20, 30:", [round(v[e], 3) for e in (1, 5, 10, 20, 30)])


if __name__ == "__main__":
    main()
