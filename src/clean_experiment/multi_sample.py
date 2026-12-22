"""Multi-sample experiments (k6, fixed validation-selected hyperparameters).
A: train on Sample 0 only            -> test on Sample 0 test, Samples 1..5
B: train on Sample 0 + Samples 2, 4  -> test on Sample 0 test, Samples 1, 3, 5
C: curve: S0 -> S0+S2 -> S0+S2+S4    -> test on pooled Samples 3+5
Every result is also split into fragments whose genome / ASV group was seen in the training set vs not.
Run:  python src\\clean_experiment\\multi_sample.py
"""
import argparse, time, warnings
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
args = ap.parse_args()
root = Path(args.root)
out = root / "results/clean_experiment/multi_sample"; out.mkdir(parents=True, exist_ok=True)
K = 6
COMP = str.maketrans("ACGTN", "TGCAN")
rc = lambda s: s.translate(COMP)[::-1]
canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=K)})
idx = {x: i for i, x in enumerate(canon)}
asv = lambda g: np.array([str(x).split(".")[0] for x in g])


def read_seqs(path):
    seqs = []
    with open(path) as f:
        while True:
            h = f.readline()
            if not h: break
            seqs.append(f.readline().strip().upper()); f.readline(); f.readline()
    return seqs


def count(r1, r2):
    X = np.zeros((len(r1), len(canon)), dtype=np.float32)
    for n, (a, b) in enumerate(zip(r1, r2)):
        for seq in (a, b):
            for i in range(len(seq) - K + 1):
                j = idx.get(min(seq[i:i + K], rc(seq[i:i + K])))
                if j is not None: X[n, j] += 1
    return X


D = {}   # name -> (X, y, genome_id)
fd = root / "data/processed/features_clean"
for sp in ["train", "test"]:
    lab = pd.read_csv(root / f"data/processed/labels_aligned/{sp}_labels.tsv", sep="\t")
    D[f"S0_{sp}"] = (np.load(fd / f"X_{sp}_k{K}.npy"), lab.genus_name.values, lab.genome_id.values)
for n in range(1, 6):
    d = root / f"data/processed/other_samples/sample_{n}"
    if not (d / "labels_aligned/test_labels.tsv").exists():
        print(f"sample {n} not found, skipping"); continue
    lab = pd.read_csv(d / "labels_aligned/test_labels.tsv", sep="\t")
    t0 = time.perf_counter()
    X = count(read_seqs(d / "fastq/test_R1.fastq"), read_seqs(d / "fastq/test_R2.fastq"))
    D[f"S{n}"] = (X, lab.genus_name.values, lab.genome_id.values)
    print(f"sample {n}: {X.shape[0]} fragments, features in {time.perf_counter() - t0:.1f}s", flush=True)

tf = lambda: TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
MODELS = {"Logistic Regression": lambda: Pipeline([("t", tf()), ("c", LogisticRegression(C=1, max_iter=1000))]),
          "Linear SVM": lambda: Pipeline([("t", tf()), ("c", LinearSVC(C=0.1, max_iter=20000, random_state=42))])}
cat = lambda names: tuple(np.concatenate([D[n][i] for n in names]) for i in range(3))
met = lambda y, p: (accuracy_score(y, p), f1_score(y, p, average="macro"))


def run(exp, train, tests, rows, pooled=None):
    Xtr, ytr, gtr = cat(train)
    seen_g, seen_a = set(gtr), set(asv(gtr))
    print(f"\n[{exp}] train = {train} ({len(ytr)} fragments, {len(seen_g)} genomes)", flush=True)
    tsets = {t: D[t] for t in tests if t in D}
    if pooled: tsets[pooled[0]] = cat([n for n in pooled[1] if n in D])
    for mname, mk in MODELS.items():
        t0 = time.perf_counter(); m = mk().fit(Xtr, ytr); tr = time.perf_counter() - t0
        for tn, (X, y, g) in tsets.items():
            p = m.predict(X)
            sg = np.array([x in seen_g for x in g]); sa = np.array([x in seen_a for x in asv(g)])
            acc, f1 = met(y, p)
            row = dict(experiment=exp, model=mname, train_sets="+".join(train), test=tn, n=len(y), acc=acc, macro_f1=f1,
                       frac_genomes_seen=sg.mean(), acc_seen_genome=met(y[sg], p[sg])[0] if sg.any() else np.nan,
                       acc_unseen_genome=met(y[~sg], p[~sg])[0] if (~sg).any() else np.nan,
                       n_unseen_genome=int((~sg).sum()),
                       acc_unseen_ASV=met(y[~sa], p[~sa])[0] if (~sa).any() else np.nan,
                       n_unseen_ASV=int((~sa).sum()), train_s=tr)
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                   if k in ("model", "test", "n", "acc", "macro_f1", "frac_genomes_seen", "acc_unseen_genome",
                            "n_unseen_genome", "acc_unseen_ASV", "n_unseen_ASV")}, flush=True)


rows = []
run("A_S0_only", ["S0_train"], ["S0_test", "S1", "S2", "S3", "S4", "S5"], rows)
run("B_S0+S2+S4", ["S0_train", "S2", "S4"], ["S0_test", "S1", "S3", "S5"], rows)
for tr in (["S0_train"], ["S0_train", "S2"], ["S0_train", "S2", "S4"]):
    run("C_curve", tr, [], rows, pooled=("S3+S5", ["S3", "S5"]))
df = pd.DataFrame(rows); df.to_csv(out / "multi_sample_results.csv", index=False)

# ---- plots ----
lr = df[df.model == "Logistic Regression"]
A = lr[lr.experiment == "A_S0_only"].set_index("test"); B = lr[lr.experiment == "B_S0+S2+S4"].set_index("test")
common = [t for t in ["S0_test", "S1", "S3", "S5"] if t in A.index and t in B.index]
fig, ax = plt.subplots(figsize=(8.5, 5)); x = np.arange(len(common))
ax.bar(x - .2, A.loc[common, "macro_f1"], .4, label="Trained on Sample 0 only", color="#4c78a8")
ax.bar(x + .2, B.loc[common, "macro_f1"], .4, label="Trained on Samples 0 + 2 + 4", color="#59a14f")
for i, t in enumerate(common):
    ax.text(i - .2, A.loc[t, "macro_f1"] + .01, f"{A.loc[t, 'macro_f1']:.3f}", ha="center", fontsize=8)
    ax.text(i + .2, B.loc[t, "macro_f1"] + .01, f"{B.loc[t, 'macro_f1']:.3f}", ha="center", fontsize=8)
ax.axhline(1 / 6, color="r", ls="--", label="Random"); ax.set_ylim(0, 1)
ax.set_xticks(x); ax.set_xticklabels(["Sample 0 test" if t == "S0_test" else t.replace("S", "Sample ") for t in common])
ax.set_ylabel("Macro-F1"); ax.set_title("Logistic Regression k6: effect of training on more samples")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "16_multi_sample_bars.png", dpi=200); plt.close(fig)

C = lr[lr.experiment == "C_curve"].reset_index(drop=True)
C["n_train_samples"] = [1, 2, 3][:len(C)]
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(C.n_train_samples, C.macro_f1, marker="o", label="All fragments (Samples 3+5)")
ax.plot(C.n_train_samples, C.acc_unseen_genome, marker="s", label="Accuracy, genome not in training")
ax.plot(C.n_train_samples, C.acc_unseen_ASV, marker="^", label="Accuracy, ASV group not in training")
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["S0", "S0+S2", "S0+S2+S4"]); ax.set_xlabel("Training samples")
ax.set_ylabel("Score on held-out Samples 3+5"); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("Does adding training samples help on new genomes? (LR, k6)")
fig.tight_layout(); fig.savefig(out / "17_multi_sample_curve.png", dpi=200); plt.close(fig)
print("\nsaved to", out)
