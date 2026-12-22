from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
K = 6
COMP = str.maketrans("ACGT", "TGCA")
rc = lambda s: s.translate(COMP)[::-1]
canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=K)})
idx = {x: i for i, x in enumerate(canon)}

def read_seqs(path):
    seqs = []
    with open(path) as f:
        while True:
            h = f.readline()
            if not h: break
            seqs.append(f.readline().strip().upper())
            f.readline(); f.readline()
    return seqs

rows, labs = [], []
for s in ["train", "val", "test"]:
    r1 = read_seqs(root / f"data/processed/fastq/{s}_R1.fastq")
    r2 = read_seqs(root / f"data/processed/fastq/{s}_R2.fastq")
    X = np.zeros((len(r1), len(canon)), dtype=np.float32)
    for n, (a, b) in enumerate(zip(r1, r2)):
        for seq in (a, b):
            for i in range(len(seq) - K + 1):
                km = seq[i:i + K]
                j = idx.get(min(km, rc(km)))
                if j is not None: X[n, j] += 1
    rows.append(X)
    labs.append(pd.read_csv(root / f"data/processed/labels_aligned/{s}_labels.tsv", sep="\t"))
X = np.vstack(rows)
meta = pd.concat(labs, ignore_index=True)
y = meta["genus_name"].values
groups = meta["genome_id"].values

print("fragments per genome, by genus:")
print(meta.groupby(["genus_name", "genome_id"]).size().to_string(), "\n")

pred = np.empty(len(y), dtype=object)
for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
    t = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
    Ttr = t.fit_transform(sparse.csr_matrix(X[tr]))
    Tte = t.transform(sparse.csr_matrix(X[te]))
    m = LinearSVC(C=0.1, max_iter=20000, random_state=42).fit(Ttr, y[tr])
    pred[te] = m.predict(Tte)
    print(f"fold {fold}: held-out genomes={sorted(set(groups[te]))}")
    print(f"   train classes={len(set(y[tr]))}  test n={len(te)}  acc={accuracy_score(y[te], pred[te]):.4f}", flush=True)

print(f"\nPOOLED genome-held-out accuracy = {accuracy_score(y, pred):.4f}")
print(f"POOLED genome-held-out macro-F1 = {f1_score(y, pred, average='macro'):.4f}")
print(classification_report(y, pred, digits=4))
print(confusion_matrix(y, pred, labels=sorted(set(y))))