"""Class-1 detection, OSP / CEM, Bhattacharyya and SAM class matrices (Purdue).
Usage: python hyperspectral_class1_distance_analysis.py   (purdue.mat and groundmap.tif in this folder or ./purdue/)
All maps are grayscale and every score is oriented so that BRIGHTER = MORE LIKE THE TARGET.

Decision rule: pixel is T (class 1) if score >= threshold, otherwise F.
  Main threshold : the score that maximises F1 (used for all classification / error maps).
  Reference      : Youden, the score that maximises Pd - Pf.
  Both are chosen with the ground truth, so they are best-case operating points.
Ground truth: class 1 = target; every other pixel, including background 0, = non-target.
"""
from pathlib import Path
import numpy as np, scipy.io, tifffile, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parent
DATA = ROOT if (ROOT / "purdue.mat").exists() else ROOT / "purdue"
OUT = ROOT / "results"
for sub in ("", "detection", "classification", "error"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

cube = scipy.io.loadmat(DATA / "purdue.mat")["HIM"].astype(float)
gt = tifffile.imread(DATA / "groundmap.tif")
h, w, L = cube.shape
X = cube.reshape(-1, L); lab = gt.ravel(); N = len(X)
y = lab == 1                                   # target: class 1
CLASSES = range(1, 17)
means = {c: X[lab == c].mean(0) for c in range(17)}   # 0 = unlabeled background (label 0)

# First-order: sample mean.  Second-order: covariance K and correlation R.
mu = X.mean(0)
K = np.cov(X, rowvar=False)
R = X.T @ X / N
Ki, Ri = np.linalg.inv(K), np.linalg.inv(R)

# ---------------------------------------------------------------- detectors
def quad(D, M):                                # row-wise d^T M d
    return np.einsum("ij,ij->i", D @ M, D)

def distance_scores(d):
    s = {}
    cos = X @ d / (np.linalg.norm(X, axis=1) * np.linalg.norm(d))
    s["SAM"] = -np.arccos(np.clip(cos, -1, 1))             # distances are negated
    p = X / X.sum(1, keepdims=True); q = d / d.sum()
    s["SID"] = -np.sum((p - q) * np.log(p / q), axis=1)
    xx, dd, xd = (X * X).sum(1), d @ d, X @ d
    s["OPD"] = -np.sqrt(np.maximum(xx - xd**2/dd, 0) + np.maximum(dd - xd**2/xx, 0))
    s["RMD"] = -quad(X - d, Ri)
    s["CMD"] = -quad(X - d, Ki)
    s["RMFD"] = X @ Ri @ d                                  # filters: already "larger = target"
    s["CMFD"] = (X - mu) @ Ki @ (d - mu)
    return s

def osp(d, undesired):
    U = np.stack([means[c] for c in undesired], axis=1)
    P = np.eye(L) - U @ np.linalg.pinv(U)                   # project out U
    return X @ (P @ d) / (d @ P @ d)

def cem(d):
    return X @ Ri @ d / (d @ Ri @ d)

# ---------------------------------------------------------------- evaluation
def rates(v, th):
    pred = v >= th                                          # T if score >= threshold, else F
    TP, FP = int((pred & y).sum()), int((pred & ~y).sum())
    FN, TN = int((~pred & y).sum()), int((~pred & ~y).sum())
    return dict(pred=pred, th=th, TP=TP, FP=FP, FN=FN, TN=TN,
                Pd=TP/(TP+FN), Pm=FN/(TP+FN), Pf=FP/(FP+TN),
                precision=TP/max(TP+FP, 1), F1=2*TP/max(2*TP+FP+FN, 1))

def evaluate(v):
    pr, rc, th = precision_recall_curve(y, v)
    f1 = 2*pr[:-1]*rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    best = rates(v, th[f1.argmax()])
    fpr, tpr, t = roc_curve(y, v)
    youden = rates(v, t[(tpr - fpr).argmax()])
    return roc_auc_score(y, v), best, youden

d = means[1]
S = distance_scores(d)
S["OSP (no 0)"] = osp(d, [2, 10])
S["OSP (with 0)"] = osp(d, [2, 10, 0])
S["CEM"] = cem(d)
E = {n: evaluate(v) for n, v in S.items()}

# ---------------------------------------------------------------- maps
def fname(n):
    return n.replace(" (no 0)", "_no0").replace(" (with 0)", "_with0")

def save_gray(path, img, title, label=None, vmin=None, vmax=None):
    f, a = plt.subplots(figsize=(5.5, 5), layout="constrained")
    im = a.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    a.set_title(title); a.axis("off")
    if label: f.colorbar(im, ax=a, shrink=.8, label=label)
    f.savefig(path, dpi=150); plt.close(f)

def clip(v):
    return np.percentile(v, [1, 99.9])

def grid(path, items, cols=4, legend=None):
    rows = int(np.ceil((len(items) + bool(legend)) / cols))
    f, ax = plt.subplots(rows, cols, figsize=(3*cols, 3.1*rows), layout="constrained")
    ax = ax.ravel()
    for a, (title, img, lo, hi) in zip(ax, items):
        a.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest"); a.set_title(title)
    for a in ax: a.axis("off")
    if legend: ax[len(items)].legend(handles=legend, loc="center")
    f.savefig(path, dpi=140); plt.close(f)

GT = ("Ground truth", y.reshape(h, w), 0, 1)
# error map gray levels: TN black, FN dark, FP light, TP white
LEVEL = {"TN": 0.0, "FN": 0.33, "FP": 0.66, "TP": 1.0}
legend = [Patch(facecolor=str(g), edgecolor="black", label=k) for k, g in LEVEL.items()]
det, cls, err = [GT], [GT], [GT]
for n, v in S.items():
    r = E[n][1]; pred = r["pred"]
    img, (lo, hi) = v.reshape(h, w), clip(v)
    e = np.select([y & pred, ~y & pred, y & ~pred], [1.0, 0.66, 0.33], 0.0).reshape(h, w)
    save_gray(OUT/"detection"/f"{fname(n)}.png", img, f"{n}: detection map",
              "score (brighter = more like class 1)", lo, hi)
    save_gray(OUT/"classification"/f"{fname(n)}.png", pred.reshape(h, w), f"{n}: classification (white = T)")
    f, a = plt.subplots(figsize=(5.5, 5.5), layout="constrained")
    a.imshow(e, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.set_title(f"{n}: errors"); a.axis("off")
    f.legend(handles=legend, loc="outside lower center", ncol=4); f.savefig(OUT/"error"/f"{fname(n)}.png", dpi=150); plt.close(f)
    det.append((n, img, lo, hi)); cls.append((n, pred.reshape(h, w), 0, 1)); err.append((n, e, 0, 1))
grid(OUT/"all_detection.png", det)
grid(OUT/"all_classification.png", cls)
grid(OUT/"all_errors.png", err, legend=legend)

# ---------------------------------------------------------------- ROC (Pd vs Pf)
styles, marks = ["-", "--", "-.", ":"], ["o", "s", "^", "D", "v", "x"]
order = sorted(S, key=lambda n: -E[n][0])
f, ax = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
for i, n in enumerate(order):
    fpr, tpr, _ = roc_curve(y, S[n])
    for a in ax:
        a.plot(fpr, tpr, styles[i % 4], lw=1.3, color=str((i % 3)*0.25), marker=marks[i % 6], ms=4,
               markevery=(0.02*(i % 5), 0.12), label=f"{n} (AUC {E[n][0]:.4f})")
for a, t in zip(ax, ["ROC (linear Pf)", "ROC (log Pf)"]):
    a.set_xlabel("Pf"); a.set_ylabel("Pd"); a.set_title(t); a.grid(alpha=.3)
ax[1].set_xscale("log"); ax[1].set_xlim(1e-4, 1); ax[0].legend(fontsize=8, loc="lower right")
f.savefig(OUT/"roc.png", dpi=150); plt.close(f)

# ---------------------------------------------------------------- tables
ranking = sorted(E, key=lambda n: -E[n][0])
with open(OUT/"metrics.csv", "w", encoding="utf-8") as f:
    f.write("rank,method,AUC,threshold_rule,threshold,TP,FP,FN,TN,Pd,Pm,Pf,precision,F1\n")
    for n in ranking:
        auc, a, b = E[n]
        i = 1 + sum(round(E[m][0], 6) > round(auc, 6) for m in E)    # ties share a rank
        for rule, r in (("max_F1", a), ("Youden", b)):
            f.write(f"{i},{n},{auc:.6f},{rule},{r['th']:.6g}," + ",".join(str(r[k]) for k in ("TP","FP","FN","TN"))
                    + "," + ",".join(f"{r[k]:.6f}" for k in ("Pd","Pm","Pf","precision","F1")) + "\n")
with open(OUT/"errors_by_class.csv", "w", encoding="utf-8") as f:
    f.write("method,FN," + ",".join("FP_background0" if c == 0 else f"FP_class{c}" for c in range(17) if c != 1) + "\n")
    for n in S:
        pred = E[n][1]["pred"]
        f.write(f"{n},{E[n][1]['FN']}," + ",".join(str(int((pred & (lab == c)).sum())) for c in range(17) if c != 1) + "\n")

# ---------------------------------------------------------------- CEM classification map, classes 1..16
scores16 = np.stack([cem(means[c]) for c in CLASSES])
pred16 = scores16.argmax(0) + 1
labelled = lab > 0
oa = (pred16[labelled] == lab[labelled]).mean()
per_class = {c: (pred16[lab == c] == c).mean() for c in CLASSES}
f, ax = plt.subplots(1, 3, figsize=(16, 5.5), layout="constrained")
for a, (t, m) in zip(ax, [("Ground truth (0 = background)", lab), ("CEM argmax, all pixels", pred16),
                          (f"CEM argmax, labelled pixels (OA {oa:.1%})", np.where(labelled, pred16, 0))]):
    im = a.imshow(m.reshape(h, w), cmap="gray", vmin=0, vmax=16, interpolation="nearest"); a.set_title(t); a.axis("off")
for c in CLASSES:                                           # number the ground-truth regions
    rr, cc = np.nonzero(gt == c)
    i = np.argmin((rr - np.median(rr))**2 + (cc - np.median(cc))**2)
    ax[0].text(cc[i], rr[i], str(c), ha="center", va="center", fontsize=8,
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="black", lw=.5))
f.colorbar(im, ax=ax, shrink=.8, ticks=range(17), label="class")
f.savefig(OUT/"cem_classification_1to16.png", dpi=150); plt.close(f)

# CEM MAP 1 (detection) and MAP 2 (classification 1..16)
import shutil
shutil.copy(OUT/"detection"/"CEM.png", OUT/"cem_map1_detection.png")
shutil.move(OUT/"cem_classification_1to16.png", OUT/"cem_map2_classification_1to16.png")
with open(OUT/"cem_map2_per_class.csv", "w", encoding="utf-8") as f:
    f.write("class,pixels,correct,accuracy\n" + "".join(
        f"{c},{int((lab == c).sum())},{int((pred16[lab == c] == c).sum())},{per_class[c]:.4f}\n" for c in CLASSES))

# ---------------------------------------------------------------- comparisons for the discussion
def row(name, pred, auc=None):
    TP, FP = int((pred & y).sum()), int((pred & ~y).sum())
    FN = int(y.sum()) - TP
    return (f"{name},{'' if auc is None else f'{auc:.6f}'},{TP},{FP},{FN},{TP/y.sum():.4f},{FN/y.sum():.4f},"
            f"{FP/(~y).sum():.6f},{2*TP/max(2*TP+FP+FN, 1):.4f}\n")

groups = {
    "first vs second order": ["SAM", "SID", "OPD", "RMD", "CMD", "RMFD", "CMFD", "CEM"],
    "OSP vs CEM": ["OSP (no 0)", "OSP (with 0)", "CEM"],
}
with open(OUT/"comparison.csv", "w", encoding="utf-8") as f:
    f.write("item,AUC,TP,FP,FN,Pd,Pm,Pf,F1\n")
    for g, names in groups.items():
        f.write(f"[{g}]\n" + "".join(row(n, E[n][1]["pred"], E[n][0]) for n in names))
    # class 1 from MAP 1 (threshold) vs MAP 2 (argmax over 16 classes)
    f.write("[CEM MAP1 vs MAP2 for class 1]\n")
    f.write(row("MAP1 threshold", E["CEM"][1]["pred"], E["CEM"][0]))
    f.write(row("MAP2 argmax (all pixels)", pred16 == 1))
    f.write(row("MAP2 argmax (labelled pixels only)", (pred16 == 1) & labelled))

# ---------------------------------------------------------------- class-to-class matrices
M = np.stack([means[c] for c in CLASSES])
U = M / np.linalg.norm(M, axis=1, keepdims=True)
SAM = np.degrees(np.arccos(np.clip(U @ U.T, -1, 1))); np.fill_diagonal(SAM, 0)

def bhattacharyya(Z, shrink):
    G = np.cov(Z, rowvar=False)
    m = [Z[lab == c].mean(0) for c in CLASSES]
    C = [(1-shrink)*np.cov(Z[lab == c], rowvar=False) + shrink*G for c in CLASSES]
    ld = [np.linalg.slogdet(c)[1] for c in C]
    B = np.zeros((16, 16))
    for i in range(16):
        for j in range(i+1, 16):
            Cm = (C[i] + C[j]) / 2; dm = m[i] - m[j]
            B[i, j] = B[j, i] = dm @ np.linalg.solve(Cm, dm)/8 + 0.5*(np.linalg.slogdet(Cm)[1] - (ld[i]+ld[j])/2)
    return B

# Classes have 20..2468 samples but there are 202 bands, so class covariances are regularised.
BD = bhattacharyya(X, 0.5)                                  # main: all bands, 50% global covariance
V = np.linalg.eigh(K)[1][:, ::-1][:, :10]
BD_pca = bhattacharyya((X - mu) @ V, 0.0)                   # check: 10 principal components

def save_matrix(M, name, title):
    np.savetxt(OUT/f"{name}.csv", M, delimiter=",", fmt="%.4f",
               header="class," + ",".join(map(str, CLASSES)), comments="")
    # prepend class index column
    rows = (OUT/f"{name}.csv").read_text().splitlines()
    (OUT/f"{name}.csv").write_text("\n".join([rows[0]] + [f"{i},{r}" for i, r in enumerate(rows[1:], 1)]) + "\n")
    f, a = plt.subplots(figsize=(10, 9), layout="constrained")
    shade = np.sqrt(M)                                      # sqrt stretch for display only
    im = a.imshow(shade, cmap="gray_r")                     # brighter = SMALLER distance = more similar
    a.set_xticks(range(16), CLASSES); a.set_yticks(range(16), CLASSES)
    a.set_title(title + "  (brighter = more similar)"); a.set_xlabel("class"); a.set_ylabel("class")
    for i in range(16):
        for j in range(16):
            dark = shade[i, j] > shade.max()/2
            a.text(j, i, f"{M[i, j]:.1f}" if M[i, j] >= 10 else f"{M[i, j]:.2f}", ha="center", va="center",
                   fontsize=6.5, color="black")
    # gray_r maps small values to white, large to black: use white text on dark cells
    for t in a.texts:
        x, yy = t.get_position()
        if shade[int(yy), int(x)] > shade.max()/2: t.set_color("white")
    f.savefig(OUT/f"{name}.png", dpi=150); plt.close(f)

save_matrix(SAM, "matrix_SAM_degrees", "SAM angle (degrees)")
save_matrix(BD, "matrix_Bhattacharyya", "Bhattacharyya distance")

with open(OUT/"similar_classes.csv", "w", encoding="utf-8") as f:
    f.write("measure,rank,class_i,class_j,distance\n")
    for name, M_ in (("SAM_deg", SAM), ("Bhattacharyya", BD), ("Bhattacharyya_PCA10", BD_pca)):
        pairs = sorted((M_[i, j], i+1, j+1) for i in range(16) for j in range(i+1, 16))
        f.write("".join(f"{name},{k},{i},{j},{v:.4f}\n" for k, (v, i, j) in enumerate(pairs[:10], 1)))

# ---------------------------------------------------------------- scan-line diagnostic
# Adapted from class1_distance.py. CMD is stored as a negative squared distance.
# Adjacent-row difference is mean absolute difference over columns and bands.
cmd_row_median = np.median(-S["CMD"].reshape(h, w), axis=1)
row_diff = np.abs(np.diff(cube, axis=0)).mean(axis=(1, 2))
lowest_row = int(np.argmin(cmd_row_median))
with open(OUT/"scanline_diagnostics.csv", "w", encoding="utf-8") as f:
    f.write("row_1based,CMD_squared_median,mean_abs_diff_above,mean_abs_diff_below\n")
    for r in range(h):
        above = f"{row_diff[r-1]:.6f}" if r > 0 else ""
        below = f"{row_diff[r]:.6f}" if r < h-1 else ""
        f.write(f"{r+1},{cmd_row_median[r]:.6f},{above},{below}\n")
print(f"Lowest CMD median row (1-based): {lowest_row+1}, "
      f"CMD median: {cmd_row_median[lowest_row]:.2f}, "
      f"whole-image CMD median: {np.median(-S['CMD']):.2f}")
if lowest_row > 0:
    print(f"Mean absolute difference to row above: {row_diff[lowest_row-1]:.2f}")
if lowest_row < h-1:
    print(f"Mean absolute difference to row below: {row_diff[lowest_row]:.2f}")
print(f"Mean absolute adjacent-row difference, whole image: {row_diff.mean():.2f}")

# ---------------------------------------------------------------- console summary
print((OUT/"metrics.csv").read_text())
print((OUT/"errors_by_class.csv").read_text())
print("CEM 16-class OA", oa, {c: round(float(v), 2) for c, v in per_class.items()})
for name, M_ in (("SAM", SAM), ("BD", BD), ("BD_pca10", BD_pca)):
    pairs = sorted((M_[i, j], i+1, j+1) for i in range(16) for j in range(i+1, 16))
    print(name, "most similar:", [(a, b, round(float(v), 3)) for v, a, b in pairs[:8]])
    print(name, "class 1 nearest:", [(int(j)+1, round(float(M_[0, j]), 3)) for j in np.argsort(M_[0])[1:5]])
for n in ("SAM", "CMD", "CEM", "OSP (no 0)", "OSP (with 0)"):
    p = E[n][1]["pred"]
    print(n, "FN rows/cols", np.argwhere((y & ~p).reshape(h, w)).tolist()[:8], "class1 bbox", np.argwhere(gt==1).min(0), np.argwhere(gt==1).max(0))

# Hold-out check: signature from half of class 1, AUC on the other half vs. non-class-1 pixels
rng = np.random.default_rng(0); idx = np.flatnonzero(y); ho = {}
for _ in range(5):
    tr = np.zeros(N, bool); tr[rng.choice(idx, len(idx)//2, replace=False)] = True
    dt = X[tr].mean(0); s = distance_scores(dt)
    s["OSP (no 0)"] = osp(dt, [2, 10]); s["OSP (with 0)"] = osp(dt, [2, 10, 0]); s["CEM"] = cem(dt)
    for n, v in s.items(): ho.setdefault(n, []).append(roc_auc_score(y[~tr], v[~tr]))
(OUT/"holdout_auc.csv").write_text("method,AUC_mean,AUC_std\n" + "".join(f"{n},{np.mean(a):.6f},{np.std(a):.6f}\n" for n, a in ho.items()))
print((OUT/"holdout_auc.csv").read_text())
