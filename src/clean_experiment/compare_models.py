from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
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

seqs, labels = {}, {}
for s in ["train", "val", "test"]:
    seqs[s] = (read_seqs(root / f"data/processed/fastq/{s}_R1.fastq"),
               read_seqs(root / f"data/processed/fastq/{s}_R2.fastq"))
    labels[s] = pd.read_csv(root / f"data/processed/labels_aligned/{s}_labels.tsv", sep="\t")["genus_name"].values



le = LabelEncoder()
labels["train"] = le.fit_transform(labels["train"])
labels["val"]   = le.transform(labels["val"])
labels["test"]  = le.transform(labels["test"])

def features(k):
    canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=k)})
    idx = {x: i for i, x in enumerate(canon)}
    out = {}
    for s in seqs:
        r1, r2 = seqs[s]
        X = np.zeros((len(r1), len(canon)), dtype=np.float32)
        for n, (a, b) in enumerate(zip(r1, r2)):
            for seq in (a, b):
                for i in range(len(seq) - k + 1):
                    km = seq[i:i + k]
                    j = idx.get(min(km, rc(km)))
                    if j is not None: X[n, j] += 1
        out[s] = X
    return out

results = []   # (val_f1, name, predict_test_fn)

for k in [4, 5, 6, 7]:
    F = features(k)
    t = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
    Ttr = t.fit_transform(sparse.csr_matrix(F["train"]))
    Tva = t.transform(sparse.csr_matrix(F["val"]))
    Tte = t.transform(sparse.csr_matrix(F["test"]))
    best = None
    for C in [0.1, 1, 10]:
        m = LinearSVC(C=C, max_iter=20000, random_state=42).fit(Ttr, labels["train"])
        f1 = f1_score(labels["val"], m.predict(Tva), average="macro")
        if best is None or f1 > best[0]: best = (f1, C, m)
    print(f"k={k} TF-IDF LinearSVC  best C={best[1]}  val macro-F1={best[0]:.4f}", flush=True)
    results.append((best[0], f"LinearSVC TF-IDF k{k} (C={best[1]})", lambda m=best[2], T=Tte: m.predict(T)))

    if k == 6:
        # frequency features for tree / neural models
        freq = {s: F[s] / F[s].sum(axis=1, keepdims=True) for s in F}
        rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=42)
        rf.fit(freq["train"], labels["train"])
        f1 = f1_score(labels["val"], rf.predict(freq["val"]), average="macro")
        print(f"k=6 RandomForest        val macro-F1={f1:.4f}", flush=True)
        results.append((f1, "RandomForest freq k6", lambda m=rf, X=freq["test"]: m.predict(X)))

        sc = StandardScaler().fit(freq["train"])
        mlp = MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                            max_iter=200, random_state=42)
        mlp.fit(sc.transform(freq["train"]), labels["train"])
        f1 = f1_score(labels["val"], mlp.predict(sc.transform(freq["val"])), average="macro")
        print(f"k=6 MLP                 val macro-F1={f1:.4f}", flush=True)
        results.append((f1, "MLP freq k6", lambda m=mlp, s=sc, X=freq["test"]: m.predict(s.transform(X))))

results.sort(key=lambda r: r[0], reverse=True)
print("\nvalidation ranking:")
for r in results: print(f"  {r[0]:.4f}  {r[1]}")

win = results[0]
p = win[2]()
y = labels["test"]
print(f"\nWINNER (by validation): {win[1]}")
print(f"TEST accuracy = {accuracy_score(y, p):.4f}")
print(f"TEST macro-F1 = {f1_score(y, p, average='macro'):.4f}")
print(classification_report(y, p, digits=4))
print(confusion_matrix(y, p, labels=sorted(set(y))))