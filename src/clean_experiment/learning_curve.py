from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
fd = root / "data/processed/features_clean"
out = root / "results/clean_experiment/comparison"
out.mkdir(parents=True, exist_ok=True)
K = 6
X = {s: np.load(fd / f"X_{s}_k{K}.npy") for s in ["train", "val", "test"]}
y = {s: pd.read_csv(root / f"data/processed/labels_aligned/{s}_labels.tsv", sep="\t")["genus_name"].values
     for s in ["train", "val", "test"]}

tf = lambda: TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
MODELS = {
    "Naive Bayes": lambda: Pipeline([("clf", MultinomialNB(alpha=1.0))]),
    "Logistic Regression": lambda: Pipeline([("t", tf()), ("clf", LogisticRegression(C=1, max_iter=1000))]),
    "Linear SVM": lambda: Pipeline([("t", tf()), ("clf", LinearSVC(C=0.1, max_iter=20000, random_state=42))]),
}
rows = []
for frac in [0.1, 0.25, 0.5, 1.0]:
    if frac < 1.0:
        idx, _ = train_test_split(np.arange(len(y["train"])), train_size=frac,
                                  stratify=y["train"], random_state=42)
    else:
        idx = np.arange(len(y["train"]))
    for name, mk in MODELS.items():
        m = mk()
        t0 = time.perf_counter(); m.fit(X["train"][idx], y["train"][idx]); tr = time.perf_counter() - t0
        pv, pt = m.predict(X["val"]), m.predict(X["test"])
        rows.append(dict(model=name, train_fraction=frac, n_train=len(idx), train_s=tr,
                         val_acc=accuracy_score(y["val"], pv), val_macro_f1=f1_score(y["val"], pv, average="macro"),
                         test_acc=accuracy_score(y["test"], pt), test_macro_f1=f1_score(y["test"], pt, average="macro")))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)

df = pd.DataFrame(rows)
df.to_csv(out / "learning_curve.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for name, g in df.groupby("model"):
    ax[0].plot(g["n_train"], g["test_macro_f1"], marker="o", label=name)
    ax[1].plot(g["n_train"], g["train_s"], marker="o", label=name)
ax[0].set_xlabel("Training fragments"); ax[0].set_ylabel("Test macro-F1"); ax[0].set_title("Learning curve (k6)")
ax[1].set_xlabel("Training fragments"); ax[1].set_ylabel("Training time (s)"); ax[1].set_yscale("log")
ax[1].set_title("Training time vs data size")
for a in ax: a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out / "08_learning_curve.png", dpi=200)
print("saved to", out)