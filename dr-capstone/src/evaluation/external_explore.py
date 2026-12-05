"""EXPLORATORY, post hoc: how much of the Messidor-2 drop is the cut-off (calibration shift)?
Not part of the declared protocol; the declared result is the fixed-cut-off one in external_eval.py.
Cut-offs here are chosen on Messidor-2 data, so numbers are labelled exploratory.
"""
import argparse
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

p = argparse.ArgumentParser()
p.add_argument("--manifest", required=True); p.add_argument("--probs", required=True)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
df = pd.read_csv(a.manifest).merge(pd.read_csv(a.probs), on="image_id")
df = df[(df.gradable == 1) & df.grade.notna()].reset_index(drop=True)
y = (df.grade >= 2).values
s = df[[f"p{i}" for i in range(2, 5)]].sum(axis=1).values      # P(grade >= 2)
fixed = float(df.cutoff.iloc[0])
print(f"{len(df)} images; AUC {roc_auc_score(y, s):.3f}; prevalence of referable {y.mean():.3f}")

fpr, tpr, thr = roc_curve(y, s)
print("\nIn-sample operating points (optimistic, chosen on the same data):")
for target in (0.80, 0.90, 0.95):
    i = np.argmax(tpr >= target)
    print(f"  sensitivity >= {target:.2f}: cut-off {thr[i]:.3f}, sensitivity {tpr[i]:.3f}, specificity {1 - fpr[i]:.3f}")

def sens_spec(yt, st, c):
    f = st >= c
    return (f & yt).sum() / max(yt.sum(), 1), (~f & ~yt).sum() / max((~yt).sum(), 1)

def cutoff_for(yt, st, target=0.95):
    f, t, th = roc_curve(yt, st)
    return th[np.argmax(t >= target)]

# 2-fold cross-fit by examination pair: choose the 95%-sensitivity cut-off on one half, apply to the other
rng = np.random.default_rng(a.seed)
res = []
for rep in range(200):
    pairs = df.pair_id.unique(); rng.shuffle(pairs)
    half = set(pairs[: len(pairs) // 2]); m = df.pair_id.isin(half).values
    for tr, te in ((m, ~m), (~m, m)):
        c = cutoff_for(y[tr], s[tr])
        res.append((c, *sens_spec(y[te], s[te], c)))
r = np.array(res)
print(f"\nCross-fitted (cut-off chosen on half the pairs, tested on the other half, 200 random splits):")
print(f"  cut-off median {np.median(r[:,0]):.3f} (range {r[:,0].min():.3f} to {r[:,0].max():.3f}); fixed APTOS cut-off was {fixed:.3f}")
print(f"  sensitivity mean {r[:,1].mean():.3f}; specificity mean {r[:,2].mean():.3f}")
