from pathlib import Path
from itertools import product
import itertools, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
feat_dir = root / "data/processed/features_clean"
out = root / "results" / "clean_experiment"
feat_dir.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
SPLITS = ["train", "val", "test"]
COMP = str.maketrans("ACGT", "TGCA")
rc = lambda s: s.translate(COMP)[::-1]

def read_seqs(path):
    seqs = []
    with open(path) as f:
        while True:
            h = f.readline()
            if not h: break
            seqs.append(f.readline().strip().upper())
            f.readline(); f.readline()
    return seqs

def load_features(k):
    paths = {s: feat_dir / f"X_{s}_k{k}.npy" for s in SPLITS}
    if all(p.exists() for p in paths.values()):
        return {s: np.load(p) for s, p in paths.items()}
    canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=k)})
    idx = {x: i for i, x in enumerate(canon)}
    F = {}
    for s in SPLITS:
        r1 = read_seqs(root / f"data/processed/fastq/{s}_R1.fastq")
        r2 = read_seqs(root / f"data/processed/fastq/{s}_R2.fastq")
        X = np.zeros((len(r1), len(canon)), dtype=np.float32)
        for n, (a, b) in enumerate(zip(r1, r2)):
            for seq in (a, b):
                for i in range(len(seq) - k + 1):
                    km = seq[i:i + k]
                    j = idx.get(min(km, rc(km)))
                    if j is not None: X[n, j] += 1
        F[s] = X
        np.save(paths[s], X)
    return F

y = {s: pd.read_csv(root / f"data/processed/labels_aligned/{s}_labels.tsv", sep="\t")["genus_name"].values
     for s in SPLITS}
classes = sorted(set(y["train"]))

grid_rows, best = [], None
for k in [4, 6]:
    F = load_features(k)
    freq = {s: F[s] / F[s].sum(axis=1, keepdims=True) for s in SPLITS}
    for mf, msl in itertools.product(["sqrt", 0.1], [1, 3]):
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=300, max_features=mf, min_samples_leaf=msl,
                                    n_jobs=-1, random_state=42)
        rf.fit(freq["train"], y["train"])
        pv = rf.predict(freq["val"])
        acc, f1 = accuracy_score(y["val"], pv), f1_score(y["val"], pv, average="macro")
        row = dict(k=k, max_features=str(mf), min_samples_leaf=msl,
                   val_acc=round(acc, 4), val_macro_f1=round(f1, 4), seconds=round(time.time() - t0, 1))
        grid_rows.append(row)
        print(row, flush=True)
        if best is None or f1 > best[0]:
            best = (f1, k, mf, msl, rf, freq["test"])

pd.DataFrame(grid_rows).to_csv(out / "rf_validation_grid.csv", index=False)
f1v, k, mf, msl, rf, Xte = best
print(f"\nSELECTED (by validation macro-F1={f1v:.4f}): k={k}, max_features={mf}, min_samples_leaf={msl}")

p = rf.predict(Xte)
print(f"TEST accuracy = {accuracy_score(y['test'], p):.4f}")
print(f"TEST macro-F1 = {f1_score(y['test'], p, average='macro'):.4f}")
print(classification_report(y["test"], p, digits=4))
cm = confusion_matrix(y["test"], p, labels=classes)
print(cm)

pd.DataFrame(classification_report(y["test"], p, output_dict=True)).T.round(4).to_csv(out / "rf_per_class_report.csv")
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(6)); ax.set_xticklabels(classes, rotation=45, ha="right")
ax.set_yticks(range(6)); ax.set_yticklabels(classes)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Random Forest, k{k} frequencies (test)")
fig.colorbar(im); fig.tight_layout()
fig.savefig(out / "confusion_matrix_rf.png", dpi=200)
print("saved to", out)