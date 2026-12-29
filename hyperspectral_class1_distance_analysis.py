"""Distance measures: detection and classification maps for class 1 (Purdue).
Usage: python class1_distance.py   (purdue.mat and groundmap.tif in this folder or ./purdue/)
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"   # many BLAS threads slow down thousands of small 202x202 solves
import time
from pathlib import Path
import numpy as np, scipy.io, tifffile, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT if (ROOT / "purdue.mat").exists() else ROOT / "purdue"
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)

cube = scipy.io.loadmat(DATA / "purdue.mat")["HIM"].astype(float)
gt = tifffile.imread(DATA / "groundmap.tif")
h, w, L = cube.shape
X = cube.reshape(-1, L); lab = gt.ravel(); y = lab == 1; N = len(X)

# Global second-order statistics (no labels needed)
mu = X.mean(0)
K = np.cov(X, rowvar=False)          # covariance matrix
R = X.T @ X / N                      # sample autocorrelation matrix
Ki, Ri = np.linalg.inv(K), np.linalg.inv(R)

def quad(A, M, B):                   # row-wise a^T M b
    return np.einsum("ij,ij->i", A @ M, np.broadcast_to(B, A.shape))

# Bhattacharyya distance: Gaussian of each pixel's 5x5 window vs. class 1.
# Window/class covariances are blended 50/50 with global K (25 samples << 202 bands).
# All target training sets are processed in ONE pass over the image.
def bhattacharyya(trains, half=2):
    mt = np.stack([X[t].mean(0) for t in trains])
    St = np.stack([0.5*np.cov(X[t], rowvar=False) + 0.5*K for t in trains])
    ldt = np.linalg.slogdet(St)[1]; out = np.empty((len(trains), N)); t0 = time.time()
    for r in range(h):
        S, m = [], []
        for c in range(w):
            z = cube[max(r-half,0):r+half+1, max(c-half,0):c+half+1].reshape(-1, L)
            m.append(z.mean(0)); S.append(0.5*np.cov(z, rowvar=False) + 0.5*K)
        S, m = np.stack(S), np.stack(m)
        lds = np.linalg.slogdet(S)[1]
        for k in range(len(trains)):
            C = np.linalg.cholesky((S + St[k]) / 2)      # batch of one image row
            d = (m - mt[k])[..., None]
            u = np.linalg.solve(C, d)[..., 0]
            lda = 2*np.log(np.diagonal(C, axis1=1, axis2=2)).sum(1)
            out[k, r*w:(r+1)*w] = (u*u).sum(1)/8 + 0.5*(lda - 0.5*(lds + ldt[k]))
        if (r+1) % 10 == 0 or r+1 == h:
            print(f"BHAD row {r+1}/{h}  ({time.time()-t0:.0f} s)", flush=True)
    return out

# Returns {name: score}, always "higher = more like class 1"
def scores(train, bhad):             # train: target pixel mask; bhad: its BHAD map
    d = X[train].mean(0)
    s = {}
    cos = X @ d / (np.linalg.norm(X, axis=1) * np.linalg.norm(d))
    s["SAM"] = -np.arccos(np.clip(cos, -1, 1))
    p = X / X.sum(1, keepdims=True); q = d / d.sum()
    s["SID"] = -np.sum((p - q) * np.log(p / q), axis=1)
    xx, dd, xd = (X*X).sum(1), d @ d, X @ d
    s["OPD"] = -np.sqrt(np.maximum(xx - xd**2/dd, 0) + np.maximum(dd - xd**2/xx, 0))
    D = X - d
    s["CMD"] = -quad(D, Ki, D)
    s["RMD"] = -quad(D, Ri, D)
    s["CMFD"] = (X - mu) @ Ki @ (d - mu)
    s["RMFD"] = X @ Ri @ d
    s["BHAD"] = -bhad
    U = np.stack([X[lab == c].mean(0) for c in range(2, 17)], axis=1)
    P = np.eye(L) - U @ np.linalg.pinv(U)
    s["OSP"] = X @ (P @ d) / (d @ P @ d)
    s["CEM"] = X @ Ri @ d / (d @ Ri @ d)
    return s

# Full target set plus 5 random half splits for the hold-out check
rng = np.random.default_rng(0); idx = np.flatnonzero(y)
splits = []
for _ in range(5):
    tr = np.zeros(N, bool); tr[rng.choice(idx, len(idx)//2, replace=False)] = True
    splits.append(tr)
BH = bhattacharyya([y, *splits])

S = scores(y, BH[0])
rows, preds = [], {}
for n, v in S.items():
    pr, rc, th = precision_recall_curve(y, v)
    f1 = 2*pr[:-1]*rc[:-1] / np.maximum(pr[:-1]+rc[:-1], 1e-12)
    pred = v >= th[f1.argmax()]; preds[n] = pred
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fpr, tpr, t2 = roc_curve(y, v); j = v >= t2[(tpr - fpr).argmax()]
    rows.append((n, roc_auc_score(y, v), average_precision_score(y, v), tp, fp, int(y.sum())-tp,
                 tp/max(tp+fp,1), tp/y.sum(), f1.max(), int((j & y).sum()), int((j & ~y).sum())))

# Hold-out check: target signature from half of class 1, tested on the other half
ho = {n: [] for n in S}
for tr, bh in zip(splits, BH[1:]):
    for n, v in scores(tr, bh).items():
        ho[n].append(average_precision_score(y[~tr], v[~tr]))

with open(OUT / "metrics.csv", "w") as f:
    f.write("method,AUC,AP,TP,FP,FN,precision,recall,F1,youden_TP,youden_FP,holdout_AP_mean,holdout_AP_std\n")
    for r in rows:
        line = [*r, np.mean(ho[r[0]]), np.std(ho[r[0]])]
        f.write(",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in line) + "\n")
print((OUT / "metrics.csv").read_text())

# Detection maps (continuous score)
fig, ax = plt.subplots(3, 4, figsize=(12, 9.6), layout="constrained"); ax = ax.ravel()
ax[0].imshow(y.reshape(h, w), cmap="gray"); ax[0].set_title("Ground truth (class 1)")
for a, (n, v) in zip(ax[1:], S.items()):
    lo, hi = np.percentile(v, [1, 99.9])
    a.imshow(v.reshape(h, w), cmap="inferno", vmin=lo, vmax=hi); a.set_title(n)
for a in ax: a.axis("off")
fig.savefig(OUT / "detection_maps.png", dpi=130); plt.close(fig)

# Classification maps (thresholded)
colors = ["#202830", "#2ecc71", "#ff9f1c", "#ff2e93"]
fig, ax = plt.subplots(3, 4, figsize=(12, 9.6), layout="constrained"); ax = ax.ravel()
cmap = ListedColormap(colors)
for a, (n, pred) in zip(ax, [("Ground truth", y), *preds.items()]):
    cat = np.select([y & pred, ~y & pred, y & ~pred], [1, 2, 3], 0)
    a.imshow(cat.reshape(h, w), cmap=cmap, vmin=0, vmax=3, interpolation="nearest"); a.set_title(n)
for a in ax: a.axis("off")
ax[11].legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, ["TN", "TP", "FP", "FN"])], loc="center")
fig.savefig(OUT / "classification_maps.png", dpi=130); plt.close(fig)

plt.figure(figsize=(7, 5))
for n, v in S.items():
    pr, rc, _ = precision_recall_curve(y, v)
    plt.plot(rc, pr, label=f"{n} (AP {average_precision_score(y, v):.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(fontsize=8); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "pr_curves.png", dpi=130)

# Where do false positives come from?
for n, pred in preds.items():
    u, c = np.unique(lab[pred & ~y], return_counts=True)
    print(n, dict(zip(u.tolist(), c.tolist())))

# One set of files per method (same layout as class1_distance_analysis.py)
#   <name>_score_color.png      continuous detection map with colorbar
#   <name>_detection_color.png  thresholded classification map (TN/TP/FP/FN)
#   <name>_score.tif            score values, higher = more like class 1
#   <name>_detection.tif        binary map, 1 = classified as class 1
MAPS = OUT / "color_maps"; MAPS.mkdir(exist_ok=True)
legend = [Patch(color=c, label=l) for c, l in zip(colors, ["TN", "TP", "FP", "FN"])]
for n, v in S.items():
    img, pred = v.reshape(h, w), preds[n]
    tifffile.imwrite(MAPS / f"{n}_score.tif", img.astype(np.float32))
    tifffile.imwrite(MAPS / f"{n}_detection.tif", pred.reshape(h, w).astype(np.uint8))

    f, a = plt.subplots(figsize=(6, 5.5), layout="constrained")
    lo, hi = np.percentile(v, [1, 99.9])
    im = a.imshow(img, cmap="inferno", vmin=lo, vmax=hi, interpolation="nearest")
    a.set_title(f"{n}: class 1 detection map"); a.axis("off")
    f.colorbar(im, ax=a, shrink=.8, label="score (higher = more like class 1)")
    f.savefig(MAPS / f"{n}_score_color.png", dpi=160); plt.close(f)

    f, a = plt.subplots(figsize=(6, 6), layout="constrained")
    cat = np.select([y & pred, ~y & pred, y & ~pred], [1, 2, 3], 0)
    a.imshow(cat.reshape(h, w), cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    a.set_title(f"{n}: class 1 classification map"); a.axis("off")
    f.legend(handles=legend, loc="outside lower center", ncol=4)
    f.savefig(MAPS / f"{n}_detection_color.png", dpi=160); plt.close(f)

plt.imsave(MAPS / "ground_truth.png", np.kron(y.reshape(h, w), np.ones((4, 4))), cmap="gray")
print(f"Per-method maps written to {MAPS}")

# Checks quoted in the report
d = X[y].mean(0)
U = np.stack([X[lab == c].mean(0) for c in range(2, 17)], axis=1)
res = d - U @ (np.linalg.pinv(U) @ d)
print(f"OSP residual ratio: {np.linalg.norm(res) / np.linalg.norm(d):.6f}")

row_med = np.median(-S["CMD"].reshape(h, w), axis=1)   # CMD distance per row
r = row_med.argmin()
print(f"row (1-based): {r+1}, CMD median: {row_med[r]:.2f}, typical: {np.median(row_med):.2f}")

dif = np.abs(np.diff(cube, axis=0)).mean(axis=(1, 2))  # adjacent-row difference
print(f"to row above/below: {dif[r-1]:.2f} {dif[r]:.2f}, image average: {dif.mean():.2f}")