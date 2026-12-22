from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
K = 4
COMP = str.maketrans("ACGT", "TGCA")

def rc(s):
    return s.translate(COMP)[::-1]

# canonical k-mer index
canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=K)})
idx = {k: i for i, k in enumerate(canon)}
print("canonical k4 features:", len(canon))

def read_seqs(path):
    seqs = []
    with open(path) as f:
        while True:
            h = f.readline()
            if not h:
                break
            seqs.append(f.readline().strip().upper())
            f.readline(); f.readline()
    return seqs

def count_row(seq, row):
    for i in range(len(seq) - K + 1):
        km = seq[i:i + K]
        j = idx.get(min(km, rc(km)))
        if j is not None:  # skips k-mers containing N
            row[j] += 1

def build(split):
    r1 = read_seqs(root / f"data/processed/fastq/{split}_R1.fastq")
    r2 = read_seqs(root / f"data/processed/fastq/{split}_R2.fastq")
    X = np.zeros((len(r1), len(canon)), dtype=np.float32)
    for n, (a, b) in enumerate(zip(r1, r2)):
        count_row(a, X[n]); count_row(b, X[n])
    lab = pd.read_csv(root / f"data/processed/labels_aligned/{split}_labels.tsv", sep="\t")
    return X, lab["genus_name"].values

Xtr, ytr = build("train")
Xva, yva = build("val")
Xte, yte = build("test")
print("shapes:", Xtr.shape, Xva.shape, Xte.shape)

tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
Ttr = tfidf.fit_transform(sparse.csr_matrix(Xtr))   # fit on train only
Tva = tfidf.transform(sparse.csr_matrix(Xva))
Tte = tfidf.transform(sparse.csr_matrix(Xte))

best = None
for C in [0.01, 0.1, 1, 10, 100]:
    m = LinearSVC(C=C, max_iter=20000, random_state=42).fit(Ttr, ytr)
    p = m.predict(Tva)
    acc, f1 = accuracy_score(yva, p), f1_score(yva, p, average="macro")
    print(f"C={C:<6} val acc={acc:.4f}  val macro-F1={f1:.4f}")
    if best is None or f1 > best[0]:
        best = (f1, C)

C = best[1]
print("\nselected C (by validation macro-F1):", C)
final = LinearSVC(C=C, max_iter=20000, random_state=42).fit(Ttr, ytr)
pt = final.predict(Tte)
print(f"\nTEST accuracy = {accuracy_score(yte, pt):.4f}")
print(f"TEST macro-F1 = {f1_score(yte, pt, average='macro'):.4f}")
print(classification_report(yte, pt, digits=4))
print(confusion_matrix(yte, pt, labels=sorted(set(yte))))

out = root / "data/processed/features_clean"
out.mkdir(parents=True, exist_ok=True)
for name, X, y in [("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)]:
    np.save(out / f"X_{name}_k4.npy", X)
    np.save(out / f"y_{name}.npy", y)
print("\nsaved clean k4 counts + labels to", out)