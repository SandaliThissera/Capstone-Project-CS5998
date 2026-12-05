"""External validation of the frozen final ensemble on Messidor-2.

Nothing is tuned here: the ensemble weights and the referable-DR cut-off come from the export file
(cut-off chosen on the APTOS validation split). Confidence intervals are a cluster bootstrap over
examination pairs (the two eyes of one examination), because eyes of one patient are correlated.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.test_report import NAMES, metrics_at

PCOLS = [f"p{i}" for i in range(5)]


def cluster_bootstrap(y, probs, groups, cutoff, boots, seed):
    rng = np.random.default_rng(seed)
    ids = pd.unique(groups)
    members = {g: np.where(groups == g)[0] for g in ids}
    est = metrics_at(y, probs, cutoff)
    acc = {k: [] for k in est}
    for _ in range(boots):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        for k, v in metrics_at(y[idx], probs[idx], cutoff).items():
            acc[k].append(v)
    ci = {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in acc.items()}
    return est, ci


def report(df, probs, cutoff, boots, seed, title):
    y = df["grade"].values.astype(int)
    est, ci = cluster_bootstrap(y, probs, df["pair_id"].values, cutoff, boots, seed)
    pos = y >= 2
    flag = probs[:, 2:].sum(1) >= cutoff
    caught, missed = int((flag & pos).sum()), int((~flag & pos).sum())
    fa, nneg = int((flag & ~pos).sum()), int((~pos).sum())
    print(f"\n{title}: {len(df)} images, {df['pair_id'].nunique()} examination pairs; "
          f"referable {int(pos.sum())}, non-referable {nneg}")
    print(f"{'metric':40s} {'estimate':>8s}   95% CI (cluster bootstrap, {boots} resamples)")
    for k in est:
        print(f"{NAMES[k]:40s} {est[k]:8.3f}   {ci[k][0]:.3f} to {ci[k][1]:.3f}")
    print(f"At the fixed cut-off {cutoff:.4f}: caught {caught} of {int(pos.sum())} referable (missed {missed}); "
          f"{fa} false alarms among {nneg} non-referable images.")
    cm = pd.crosstab(pd.Series(y, name="true grade"), pd.Series(probs.argmax(1), name="predicted grade"))
    cm = cm.reindex(index=range(5), columns=range(5), fill_value=0)
    print("\nconfusion matrix (rows true, columns predicted):\n", cm.to_string())
    return {"title": title, "n_images": int(len(df)), "n_pairs": int(df["pair_id"].nunique()),
            "cutoff": float(cutoff),
            "counts": {"referable": int(pos.sum()), "caught": caught, "missed": missed,
                       "non_referable": nneg, "false_alarms": fa},
            "confusion": cm.values.tolist(),
            "metrics": {k: {"estimate": est[k], "ci_low": ci[k][0], "ci_high": ci[k][1]} for k in est}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="export/ensemble.pt (frozen final ensemble)")
    ap.add_argument("--manifest", required=True, help="CSV from src.data.messidor2")
    ap.add_argument("--probs-out", required=True, help="where to save per-image probabilities (Drive, not git)")
    ap.add_argument("--out", default="reports/external_messidor2.json", help="aggregate results only")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse-probs", action="store_true", help="skip inference, reuse --probs-out")
    a = ap.parse_args()

    man = pd.read_csv(a.manifest)
    man = man[man["path"].notna()].reset_index(drop=True)
    po = Path(a.probs_out)
    if a.reuse_probs and po.exists():
        pr = pd.read_csv(po)
        cutoff = float(pr["cutoff"].iloc[0])
    else:
        import cv2
        from tqdm import tqdm
        from src.inference.predictor import Predictor
        pred = Predictor(a.weights, a.device)
        cutoff, rows = pred.cutoff, []
        for _, r in tqdm(man.iterrows(), total=len(man)):
            bgr = cv2.imread(r["path"])
            if bgr is None:
                print("could not read", r["path"])
                continue
            out = pred.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), with_cam=False)
            rows.append({"image_id": r["image_id"], **{f"p{i}": p for i, p in enumerate(out["probs"])}, "cutoff": cutoff})
        pr = pd.DataFrame(rows)
        po.parent.mkdir(parents=True, exist_ok=True)
        pr.to_csv(po, index=False)
        print("saved", po)

    df = man.merge(pr, on="image_id")
    results = []
    main_df = df[df["gradable"] == 1].reset_index(drop=True)
    results.append(report(main_df, main_df[PCOLS].values, cutoff, a.boots, a.seed,
                          "PRIMARY: gradable images only"))
    ung = int((df["gradable"] == 0).sum())
    if ung:
        results.append(report(df, df[PCOLS].values, cutoff, a.boots, a.seed,
                              f"SECONDARY: all images including {ung} ungradable"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print("\nsaved", a.out, "(aggregate numbers only)")


if __name__ == "__main__":
    main()
