import time, warnings
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler, LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")
root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
fd = root / "data/processed/features_clean"
sd = root / "data/processed/other_samples/sample_1"
out = root / "results/clean_experiment/cross_sample"
out.mkdir(parents=True, exist_ok=True)
K = 6
COMP = str.maketrans("ACGTN", "TGCAN")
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

canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=K)})
idx = {x: i for i, x in enumerate(canon)}
def count(r1, r2):
    X = np.zeros((len(r1), len(canon)), dtype=np.float32)
    for n, (a, b) in enumerate(zip(r1, r2)):
        for seq in (a, b):
            for i in range(len(seq) - K + 1):
                j = idx.get(min(seq[i:i + K], rc(seq[i:i + K])))
                if j is not None: X[n, j] += 1
    return X

Xtr = np.load(fd / f"X_train_k{K}.npy"); Xte0 = np.load(fd / f"X_test_k{K}.npy")
ytr_raw = pd.read_csv(root / "data/processed/labels_aligned/train_labels.tsv", sep="\t")["genus_name"].values
yte0_raw = pd.read_csv(root / "data/processed/labels_aligned/test_labels.tsv", sep="\t")["genus_name"].values

t0 = time.perf_counter()
X1 = count(read_seqs(sd / "fastq/test_R1.fastq"), read_seqs(sd / "fastq/test_R2.fastq"))
ext_s = time.perf_counter() - t0
lab1 = pd.read_csv(sd / "labels_aligned/test_labels.tsv", sep="\t")
y1_raw = lab1["genus_name"].values
print(f"sample 1: {X1.shape}, extraction {ext_s:.1f}s")

s0_genomes = set(pd.read_csv(root / "data/processed/selected_fragments.tsv", sep="\t")["genome_id"])
new_mask = ~lab1["genome_id"].isin(s0_genomes).values
print(f"fragments from genomes not in sample 0 set: {new_mask.sum()} of {len(y1_raw)}")

# Encode labels for numeric compatibility across all models
le = LabelEncoder().fit(ytr_raw)
ytr = le.transform(ytr_raw)
yte0 = le.transform(yte0_raw)
y1 = le.transform(y1_raw)
classes = list(le.classes_)

tfidf = lambda: TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
freq = lambda: FunctionTransformer(lambda X: X / np.maximum(X.sum(axis=1, keepdims=True), 1))
MODELS = {  # settings chosen on validation in compare_all.py
    "Naive Bayes": lambda: Pipeline([("clf", MultinomialNB(alpha=1.0))]),
    "Logistic Regression": lambda: Pipeline([("t", tfidf()), ("clf", LogisticRegression(C=1, max_iter=1000))]),
    "Linear SVM": lambda: Pipeline([("t", tfidf()), ("clf", LinearSVC(C=0.1, max_iter=20000, random_state=42))]),
    "MLP": lambda: Pipeline([("f", freq()), ("s", StandardScaler()), ("clf", MLPClassifier(
        hidden_layer_sizes=(256, 128), early_stopping=True, max_iter=200, random_state=0))]),
}

rows, preds = [], {}
for name, mk in MODELS.items():
    m = mk(); t0 = time.perf_counter(); m.fit(Xtr, ytr); tr = time.perf_counter() - t0
    p0 = m.predict(Xte0)
    t0 = time.perf_counter(); p1 = m.predict(X1); ps = time.perf_counter() - t0
    preds[name] = p1
    
    row = dict(model=name, s0_test_acc=accuracy_score(yte0, p0), s0_test_f1=f1_score(yte0, p0, average="macro"),
               s1_acc=accuracy_score(y1, p1), s1_f1=f1_score(y1, p1, average="macro"),
               s1_acc_new_genomes=accuracy_score(y1[new_mask], p1[new_mask]) if new_mask.any() else np.nan,
               train_s=tr, predict_s_sample1=ps)
    rows.append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

df = pd.DataFrame(rows); df.to_csv(out / "cross_sample_results.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5)); xs = np.arange(len(df))
ax.bar(xs - .2, df["s0_test_f1"], .4, label="Sample 0 test (same sample)")
ax.bar(xs + .2, df["s1_f1"], .4, label="Sample 1 (different sample)")
ax.axhline(1 / 6, color="r", ls="--", label="Random")
ax.set_xticks(xs); ax.set_xticklabels(df["model"]); ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1")
ax.set_title("Trained on Sample 0, tested on Sample 1 (k6)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out / "12_cross_sample.png", dpi=200); plt.close(fig)

cm = confusion_matrix(y1, preds["Logistic Regression"], labels=range(len(classes)))
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
for i in range(len(classes)):
    for j in range(len(classes)):
        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Logistic Regression k6, Sample 1")
fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "13_confusion_sample1.png", dpi=200)
print("saved to", out)