import time, tracemalloc, warnings
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")
root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
fd = root / "data/processed/features_clean"
out = root / "results/clean_experiment/extended"
out.mkdir(parents=True, exist_ok=True)
SPLITS = ["train", "val", "test"]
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

meta = {s: pd.read_csv(root / f"data/processed/labels_aligned/{s}_labels.tsv", sep="\t") for s in SPLITS}
y = {s: meta[s]["genus_name"].values for s in SPLITS}
reads = {s: (read_seqs(root / f"data/processed/fastq/{s}_R1.fastq"),
             read_seqs(root / f"data/processed/fastq/{s}_R2.fastq")) for s in SPLITS}
Fk = lambda k: {s: np.load(fd / f"X_{s}_k{k}.npy") for s in SPLITS}
F4, F5, F6 = Fk(4), Fk(5), Fk(6)

tfidf = lambda: TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
freq = lambda: FunctionTransformer(lambda X: X / np.maximum(X.sum(axis=1, keepdims=True), 1))
MODELS = {   # settings chosen on validation in compare_all.py
    "Naive Bayes": lambda: Pipeline([("clf", MultinomialNB(alpha=1.0))]),
    "Logistic Regression": lambda: Pipeline([("t", tfidf()), ("clf", LogisticRegression(C=1, max_iter=1000))]),
    "Linear SVM": lambda: Pipeline([("t", tfidf()), ("clf", LinearSVC(C=0.1, max_iter=20000, random_state=42))]),
}
mf1 = lambda a, b: f1_score(a, b, average="macro")

# ================= A + B: GC-only baseline, random split vs genome-held-out =================
def gc_frac(r1, r2):
    o = []
    for a, b in zip(r1, r2):
        s = a + b
        n = sum(s.count(c) for c in "ACGT")
        o.append((s.count("G") + s.count("C")) / max(n, 1))
    return np.array(o).reshape(-1, 1)

GC = {s: gc_frac(*reads[s]) for s in SPLITS}
cands = dict(MODELS)
cands["GC-content only (GaussianNB)"] = lambda: GaussianNB()
data = {n: {s: F6[s] for s in SPLITS} for n in MODELS}
data["GC-content only (GaussianNB)"] = GC

yall = np.concatenate([y[s] for s in SPLITS])
groups = np.concatenate([meta[s]["genome_id"].values for s in SPLITS])
rows = []
for name, mk in cands.items():
    m = mk().fit(data[name]["train"], y["train"])
    pt = m.predict(data[name]["test"])
    Xall = np.vstack([data[name][s] for s in SPLITS])
    pred = np.empty(len(yall), dtype=object)
    for tr, te in GroupKFold(n_splits=5).split(Xall, yall, groups):
        pred[te] = mk().fit(Xall[tr], yall[tr]).predict(Xall[te])
    rows.append(dict(model=name, random_split_acc=accuracy_score(y["test"], pt), random_split_f1=mf1(y["test"], pt),
                     genome_heldout_acc=accuracy_score(yall, pred), genome_heldout_f1=mf1(yall, pred)))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
hb = pd.DataFrame(rows); hb.to_csv(out / "known_vs_unseen_genomes.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 5)); xs = np.arange(len(hb))
ax.bar(xs - .2, hb["random_split_f1"], .4, label="Known genomes (random split)")
ax.bar(xs + .2, hb["genome_heldout_f1"], .4, label="Unseen genomes (grouped CV)")
ax.axhline(1 / 6, color="r", ls="--", label="Random")
ax.set_xticks(xs); ax.set_xticklabels([m.replace(" (", "\n(") for m in hb["model"]], fontsize=8)
ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.set_title("Known vs unseen genomes (k6)")
fig.tight_layout(); fig.savefig(out / "09_known_vs_unseen.png", dpi=200); plt.close(fig)

# ================= C: read length (truncate both mates to L bases) =================
K = 6
canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=K)})
idx = {x: i for i, x in enumerate(canon)}
def count(r1, r2, L):
    X = np.zeros((len(r1), len(canon)), dtype=np.float32)
    for n, (a, b) in enumerate(zip(r1, r2)):
        for seq in (a[:L], b[:L]):
            for i in range(len(seq) - K + 1):
                j = idx.get(min(seq[i:i + K], rc(seq[i:i + K])))
                if j is not None: X[n, j] += 1
    return X
rl = []
for L in [50, 75, 100, 150]:
    t0 = time.perf_counter(); XL = {s: count(*reads[s], L) for s in SPLITS}; ex = time.perf_counter() - t0
    for name in ["Logistic Regression", "Linear SVM"]:
        m = MODELS[name](); t0 = time.perf_counter(); m.fit(XL["train"], y["train"]); tr = time.perf_counter() - t0
        pv = m.predict(XL["val"]); t0 = time.perf_counter(); pt = m.predict(XL["test"]); ps = time.perf_counter() - t0
        rl.append(dict(model=name, read_length=L, val_f1=mf1(y["val"], pv), test_acc=accuracy_score(y["test"], pt),
                       test_f1=mf1(y["test"], pt), extract_s_30k=ex, train_s=tr, predict_s=ps))
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rl[-1].items()}, flush=True)
rl = pd.DataFrame(rl); rl.to_csv(out / "read_length.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for n, g in rl.groupby("model"):
    ax[0].plot(g["read_length"], g["test_f1"], marker="o", label=n)
ax[0].set_xlabel("Read length per mate (bp)"); ax[0].set_ylabel("Test macro-F1"); ax[0].set_title("Effect of read length (k6)")
ax[0].legend(); ax[0].grid(alpha=.3)
g = rl[rl.model == "Linear SVM"]; ax[1].plot(g["read_length"], g["extract_s_30k"], marker="o", color="tab:green")
ax[1].set_xlabel("Read length per mate (bp)"); ax[1].set_ylabel("Extraction time, 30,000 fragments (s)")
ax[1].set_title("Extraction time vs read length"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(out / "10_read_length.png", dpi=200); plt.close(fig)

# ================= D: memory (tracemalloc peak: Python/NumPy allocations only) =================
MEM = [("Naive Bayes", 6, F6, MODELS["Naive Bayes"]),
       ("Logistic Regression", 6, F6, MODELS["Logistic Regression"]),
       ("Linear SVM", 6, F6, MODELS["Linear SVM"]),
       ("Random Forest", 4, F4, lambda: Pipeline([("f", freq()), ("clf", RandomForestClassifier(
           n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=42))])),
       ("HistGradientBoosting", 5, F5, lambda: Pipeline([("f", freq()), ("clf", HistGradientBoostingClassifier(
           max_iter=200, random_state=42))])),
       ("KNN", 4, F4, lambda: Pipeline([("t", tfidf()), ("clf", KNeighborsClassifier(15, n_jobs=-1))]))]
mem = []
for name, k, F, mk in MEM:
    m = mk(); tracemalloc.start(); m.fit(F["train"], y["train"]); fit_peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    tracemalloc.start(); m.predict(F["test"]); pred_peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    mem.append(dict(model=name, k=k, train_matrix_MB=F["train"].nbytes / 1e6,
                    fit_peak_MB=fit_peak / 1e6, predict_peak_MB=pred_peak / 1e6))
    print({k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in mem[-1].items()}, flush=True)
mem = pd.DataFrame(mem); mem.to_csv(out / "memory.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 4.5)); xs = np.arange(len(mem))
ax.bar(xs - .2, mem["fit_peak_MB"], .4, label="Training peak"); ax.bar(xs + .2, mem["predict_peak_MB"], .4, label="Prediction peak")
ax.set_xticks(xs); ax.set_xticklabels([f"{r.model}\n(k{r.k})" for r in mem.itertuples()], fontsize=8)
ax.set_ylabel("Peak traced memory (MB)"); ax.set_yscale("log"); ax.legend(); ax.set_title("Memory use (Python/NumPy allocations)")
fig.tight_layout(); fig.savefig(out / "11_memory.png", dpi=200); plt.close(fig)

# ================= E: learning curve with the correct Logistic Regression C =================
lc = []
for frac in [0.1, 0.25, 0.5, 1.0]:
    ix = np.arange(len(y["train"])) if frac == 1.0 else train_test_split(
        np.arange(len(y["train"])), train_size=frac, stratify=y["train"], random_state=42)[0]
    for name, mk in MODELS.items():
        m = mk(); t0 = time.perf_counter(); m.fit(F6["train"][ix], y["train"][ix]); tr = time.perf_counter() - t0
        pt = m.predict(F6["test"])
        lc.append(dict(model=name, n_train=len(ix), test_f1=mf1(y["test"], pt), train_s=tr))
lc = pd.DataFrame(lc); lc.to_csv(out / "learning_curve_fixed.csv", index=False); print(lc.round(4).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for n, g in lc.groupby("model"):
    ax[0].plot(g["n_train"], g["test_f1"], marker="o", label=n); ax[1].plot(g["n_train"], g["train_s"], marker="o", label=n)
ax[0].set_xlabel("Training fragments"); ax[0].set_ylabel("Test macro-F1"); ax[0].set_title("Learning curve (k6)")
ax[1].set_xlabel("Training fragments"); ax[1].set_ylabel("Training time (s)"); ax[1].set_yscale("log"); ax[1].set_title("Training time")
for a in ax: a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out / "08_learning_curve_fixed.png", dpi=200)
print("\nAll saved to", out)