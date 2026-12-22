from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Paths setup
root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
out = root / "results" / "clean_experiment"
out.mkdir(parents=True, exist_ok=True)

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

F, y = {}, {}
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
    F[s] = X
    y[s] = pd.read_csv(root / f"data/processed/labels_aligned/{s}_labels.tsv", sep="\t")["genus_name"].values

print("features ready:", {k: v.shape for k, v in F.items()}, flush=True)

# Encode string labels into integers for model stability
le = LabelEncoder()
y_encoded = {
    "train": le.fit_transform(y["train"]),
    "val": le.transform(y["val"]),
    "test": le.transform(y["test"])
}
classes = list(le.classes_)
num_classes = len(classes)

rows = []

# 1. Linear SVM, TF-IDF k6 (C=0.1 chosen on validation)
t = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
Ttr = t.fit_transform(sparse.csr_matrix(F["train"]))
Tte = t.transform(sparse.csr_matrix(F["test"]))

svm = LinearSVC(C=0.1, max_iter=20000, random_state=42).fit(Ttr, y_encoded["train"])
p_svm = svm.predict(Tte)

rows.append(dict(
    model="LinearSVC TF-IDF k6", 
    seed=42,
    acc=accuracy_score(y_encoded["test"], p_svm), 
    macro_f1=f1_score(y_encoded["test"], p_svm, average="macro")
))
print(rows[-1], flush=True)

# 2. MLP on k6 frequencies across 5 random seeds
freq = {s: F[s] / F[s].sum(axis=1, keepdims=True) for s in F}
sc = StandardScaler().fit(freq["train"])

cm_sum = np.zeros((num_classes, num_classes), dtype=int)
preds_str = []

for seed in range(5):
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128), 
        early_stopping=True,
        max_iter=200, 
        random_state=seed
    )
    mlp.fit(sc.transform(freq["train"]), y_encoded["train"])
    p = mlp.predict(sc.transform(freq["test"]))
    
    # Store string predictions for classification report
    preds_str.append(le.inverse_transform(p))
    
    # Accumulate confusion matrix using integer label indices
    cm_sum += confusion_matrix(y_encoded["test"], p, labels=range(num_classes))
    
    rows.append(dict(
        model="MLP freq k6", 
        seed=seed,
        acc=accuracy_score(y_encoded["test"], p), 
        macro_f1=f1_score(y_encoded["test"], p, average="macro")
    ))
    print(rows[-1], flush=True)

# Save test metrics
df = pd.DataFrame(rows)
df.to_csv(out / "final_test_runs.csv", index=False)
summ = df.groupby("model")[["acc", "macro_f1"]].agg(["mean", "std"]).round(4)
print("\n", summ)
summ.to_csv(out / "final_summary.csv")

# Per-class classification report (combined across 5 MLP seeds)
all_true = np.concatenate([y["test"]] * 5)
all_pred = np.concatenate(preds_str)
rep = classification_report(all_true, all_pred, digits=4, output_dict=True)
pd.DataFrame(rep).T.round(4).to_csv(out / "mlp_per_class_report.csv")
print("\n", classification_report(all_true, all_pred, digits=4))

# Normalize and render confusion matrix plot
cmn = cm_sum / cm_sum.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)

ax.set_xticks(range(num_classes))
ax.set_xticklabels(classes, rotation=45, ha="right")
ax.set_yticks(range(num_classes))
ax.set_yticklabels(classes)

for i in range(num_classes):
    for j in range(num_classes):
        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                color="white" if cmn[i, j] > 0.5 else "black")

ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("MLP, canonical k6 frequencies (random fragment split, test)")
fig.colorbar(im)
fig.tight_layout()

# Save visual plot and JSON summaries
fig.savefig(out / "confusion_matrix_mlp_k6.png", dpi=200)
json.dump({"classes": classes, "confusion_counts_5_seeds": cm_sum.tolist()},
          open(out / "confusion_matrix_mlp_k6.json", "w"))

print("\nSuccessfully saved all experiment results to:", out)