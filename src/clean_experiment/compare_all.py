import argparse, json, time, warnings, gc
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
ap.add_argument("--ks", type=int, nargs="+", default=[4, 5, 6, 7])
ap.add_argument("--no-cnn", action="store_true")
ap.add_argument("--cnn-seeds", type=int, default=1)
ap.add_argument("--extra-samples", nargs="*", default=[],
                help="folders with fastq/test_R{1,2}.fastq and labels_aligned/test_labels.tsv")
args = ap.parse_args()

root = Path(args.root)
feat_dir = root / "data/processed/features_clean"
out = root / "results/clean_experiment/comparison"
feat_dir.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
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

def count_fragments(r1, r2, k):
    canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=k)})
    idx = {x: i for i, x in enumerate(canon)}
    X = np.zeros((len(r1), len(canon)), dtype=np.float32)
    for n, (a, b) in enumerate(zip(r1, r2)):
        for seq in (a, b):
            for i in range(len(seq) - k + 1):
                j = idx.get(min(seq[i:i + k], rc(seq[i:i + k])))
                if j is not None: X[n, j] += 1
    return sparse.csr_matrix(X, dtype=np.float32)

seqs = {s: (read_seqs(root / f"data/processed/fastq/{s}_R1.fastq"),
            read_seqs(root / f"data/processed/fastq/{s}_R2.fastq")) for s in SPLITS}

y_raw = {s: pd.read_csv(root / f"data/processed/labels_aligned/{s}_labels.tsv", sep="\t")["genus_name"].values
         for s in SPLITS}
classes = sorted(set(y_raw["train"]))
num_classes = len(classes)

# Label encoding for model compatibility
le = LabelEncoder().fit(y_raw["train"])
y = {s: le.transform(y_raw[s]) for s in SPLITS}
N_TEST = len(y["test"])

# ---------- feature extraction (sparse cached with memory protection) ----------
F, EXTRACT = {}, {}
for k in args.ks:
    tfile = feat_dir / f"time_k{k}.json"
    paths = {s: feat_dir / f"X_{s}_k{k}.npz" for s in SPLITS}
    
    # Check for legacy .npy or modern .npz
    npy_paths = {s: feat_dir / f"X_{s}_k{k}.npy" for s in SPLITS}
    
    if tfile.exists() and all(p.exists() for p in paths.values()):
        F[k] = {s: sparse.load_npz(p) for s, p in paths.items()}
        EXTRACT[k] = json.load(open(tfile))["seconds"]
    elif tfile.exists() and all(p.exists() for p in npy_paths.values()):
        F[k] = {s: sparse.csr_matrix(np.load(p), dtype=np.float32) for s, p in npy_paths.items()}
        EXTRACT[k] = json.load(open(tfile))["seconds"]
    else:
        t0 = time.perf_counter()
        F[k] = {s: count_fragments(*seqs[s], k) for s in SPLITS}
        EXTRACT[k] = time.perf_counter() - t0
        for s in SPLITS: sparse.save_npz(paths[s], F[k][s])
        json.dump({"seconds": EXTRACT[k]}, open(tfile, "w"))
        
    print(f"k={k}: {F[k]['train'].shape[1]} features, extraction {EXTRACT[k]:.1f}s "
          f"({EXTRACT[k] / (sum(len(y[s]) for s in SPLITS)) * 1000:.2f} ms/fragment)", flush=True)

# Helper pipelines and density converters
tfidf = lambda: TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)

def sparse_freq(X):
    row_sums = np.array(X.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_sums = sparse.diags(1.0 / row_sums)
    return inv_sums @ X

to_dense = FunctionTransformer(lambda X: X.toarray() if sparse.issparse(X) else X, accept_sparse=True)
freq_transformer = FunctionTransformer(sparse_freq, accept_sparse=True)

# ---------- model specs ----------
SPECS = {
    "Naive Bayes": dict(ks=[4, 5, 6, 7], grid=[dict(a=0.1), dict(a=1.0)],
        make=lambda p: Pipeline([("clf", MultinomialNB(alpha=p["a"]))])),
    "Logistic Regression": dict(ks=[4, 5, 6, 7], grid=[dict(C=1), dict(C=10), dict(C=100)],
        make=lambda p: Pipeline([("t", tfidf()), ("clf", LogisticRegression(C=p["C"], max_iter=1000))])),
    "Linear SVM": dict(ks=[4, 5, 6, 7], grid=[dict(C=0.1), dict(C=1), dict(C=10)],
        make=lambda p: Pipeline([("t", tfidf()), ("clf", LinearSVC(C=p["C"], max_iter=20000, random_state=42))])),
    "Random Forest": dict(ks=[4, 6], grid=[dict()],
        make=lambda p: Pipeline([("f", freq_transformer), ("clf", RandomForestClassifier(
            n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=42))])),
    "HistGradientBoosting": dict(ks=[4, 5], grid=[dict()],
        make=lambda p: Pipeline([("f", freq_transformer), ("dense", to_dense), ("clf", HistGradientBoostingClassifier(
            max_iter=200, random_state=42))])),
    "KNN": dict(ks=[4, 6], grid=[dict(n=15)],
        make=lambda p: Pipeline([("t", tfidf()), ("clf", KNeighborsClassifier(p["n"], n_jobs=-1))])),
    "MLP": dict(ks=[4, 5, 6], grid=[dict()],
        make=lambda p: Pipeline([("f", freq_transformer), ("s", StandardScaler(with_mean=False)), ("clf", MLPClassifier(
            hidden_layer_sizes=(256, 128), early_stopping=True, max_iter=200, random_state=0))])),
}

rows, PREDS, FITTED = [], {}, {}

def record(model, k, val_pred, test_pred, train_s, pred_s, extract_s, n_feat, params):
    row = dict(model=model, k=k, params=str(params), n_features=n_feat,
               val_acc=accuracy_score(y["val"], val_pred),
               val_macro_f1=f1_score(y["val"], val_pred, average="macro"),
               test_acc=accuracy_score(y["test"], test_pred),
               test_macro_f1=f1_score(y["test"], test_pred, average="macro"),
               train_s=train_s, predict_s=pred_s,
               predict_ms_per_1000=pred_s / N_TEST * 1000 * 1000,
               extract_s=extract_s)
    
    test_pred_str = le.inverse_transform(test_pred)
    val_pred_str = le.inverse_transform(val_pred)
    
    for c, v in zip(classes, f1_score(y_raw["test"], test_pred_str, average=None, labels=classes)):
        row[f"f1_{c}"] = v
    rows.append(row); PREDS[(model, str(k))] = test_pred_str
    print(f"{model:22s} k={k!s:3}  val F1={row['val_macro_f1']:.4f}  test acc={row['test_acc']:.4f} "
          f"F1={row['test_macro_f1']:.4f}  train={train_s:.1f}s  predict={pred_s:.2f}s", flush=True)

for name, spec in SPECS.items():
    for k in spec["ks"]:
        if k not in F: continue
        best = None
        for params in spec["grid"]:
            pipe = spec["make"](params)
            t0 = time.perf_counter(); pipe.fit(F[k]["train"], y["train"]); tr = time.perf_counter() - t0
            f1v = f1_score(y["val"], pipe.predict(F[k]["val"]), average="macro")
            if best is None or f1v > best[0]: best = (f1v, params, pipe, tr)
        _, params, pipe, tr = best
        t0 = time.perf_counter(); pt = pipe.predict(F[k]["test"]); ps = time.perf_counter() - t0
        record(name, k, pipe.predict(F[k]["val"]), pt, tr, ps, EXTRACT[k], F[k]["train"].shape[1], params)
        FITTED[(name, k)] = pipe
        gc.collect()

# ---------- CNN on raw reads ----------
if not args.no_cnn:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    L = max(len(s) for sp in SPLITS for pair in seqs[sp] for s in pair)
    LUT = np.full(256, 4, dtype=np.uint8)
    for i, c in enumerate("ACGT"): LUT[ord(c)] = i
    EYE = np.eye(5, dtype=np.float32)[:, :4]
    def encode(ss):
        arr = np.full((len(ss), L), 4, dtype=np.uint8)
        for i, s in enumerate(ss):
            b = np.frombuffer(s.encode(), dtype=np.uint8); arr[i, :len(b)] = LUT[b]
        return EYE[arr]
    t0 = time.perf_counter()
    XC = {s: [encode(seqs[s][0]), encode([rc(x) for x in seqs[s][1]])] for s in SPLITS}
    enc_s = time.perf_counter() - t0

    def build():
        ei = keras.Input((L, 4)); h = ei
        for f, ks_ in [(64, 9), (128, 7), (256, 5)]:
            h = layers.Conv1D(f, ks_, padding="same", activation="relu")(h)
            h = layers.BatchNormalization()(h)
            if f != 256: h = layers.MaxPooling1D(2)(h)
        h = layers.Concatenate()([layers.GlobalMaxPooling1D()(h), layers.GlobalAveragePooling1D()(h)])
        enc = keras.Model(ei, h)
        a, b = keras.Input((L, 4)), keras.Input((L, 4))
        z = layers.Dropout(0.4)(layers.Dense(256, activation="relu")(layers.Concatenate()([enc(a), enc(b)])))
        m = keras.Model([a, b], layers.Dense(num_classes, activation="softmax")(z))
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return m

    for seed in range(args.cnn_seeds):
        keras.utils.set_random_seed(seed)
        m = build()
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
              keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
        t0 = time.perf_counter()
        m.fit(XC["train"], y["train"], validation_data=(XC["val"], y["val"]),
              epochs=60, batch_size=128, callbacks=cb, verbose=0)
        tr = time.perf_counter() - t0
        pv = m.predict(XC["val"], verbose=0).argmax(1)
        t0 = time.perf_counter(); pt = m.predict(XC["test"], verbose=0).argmax(1)
        ps = time.perf_counter() - t0
        record(f"CNN (seed {seed})" if args.cnn_seeds > 1 else "CNN", "raw", pv, pt, tr, ps, enc_s, m.count_params(), {"seed": seed})

# ---------- export tables and plots ----------
df = pd.DataFrame(rows)
df.to_csv(out / "all_results.csv", index=False)
best_per_model = df.loc[df.groupby("model")["val_macro_f1"].idxmax()].sort_values("val_macro_f1", ascending=False)
best_per_model.to_csv(out / "best_per_model.csv", index=False)
print("\nBest configuration per model (chosen by validation macro-F1):")
print(best_per_model[["model", "k", "val_macro_f1", "test_acc", "test_macro_f1",
                      "train_s", "predict_s"]].round(4).to_string(index=False))

lab = lambda r: f"{r.model}\n(k{r.k})" if r.k != "raw" else f"{r.model}\n(raw)"
labels_ = [lab(r) for r in best_per_model.itertuples()]
xs = np.arange(len(labels_))

# 1. k vs validation macro-F1
fig, ax = plt.subplots(figsize=(8, 5))
num = df[df.k != "raw"].copy(); num["k"] = num["k"].astype(int)
for m, g in num.groupby("model"):
    g = g.sort_values("k"); ax.plot(g["k"], g["val_macro_f1"], marker="o", label=m)
ax.set_xlabel("k"); ax.set_ylabel("Validation macro-F1"); ax.set_xticks(sorted(num["k"].unique()))
ax.set_title("Effect of k-mer size"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out / "01_k_vs_val_f1.png", dpi=200); plt.close(fig)

# 2. test accuracy / macro-F1
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(xs - .2, best_per_model["test_acc"], .4, label="Accuracy")
ax.bar(xs + .2, best_per_model["test_macro_f1"], .4, label="Macro-F1")
ax.axhline(1 / 6, color="r", ls="--", label="Random (16.7%)")
ax.set_xticks(xs); ax.set_xticklabels(labels_, fontsize=8); ax.set_ylim(0, 1)
ax.set_title("Test performance (settings chosen on validation)"); ax.legend(); fig.tight_layout()
fig.savefig(out / "02_test_performance.png", dpi=200); plt.close(fig)

# 3. training and prediction time
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].bar(xs, best_per_model["train_s"]); ax[0].set_yscale("log"); ax[0].set_title("Training time (s, log)")
ax[1].bar(xs, best_per_model["predict_s"], color="tab:orange"); ax[1].set_yscale("log")
ax[1].set_title(f"Prediction time on {N_TEST} test fragments (s, log)")
for a in ax: a.set_xticks(xs); a.set_xticklabels(labels_, fontsize=7)
fig.tight_layout(); fig.savefig(out / "03_train_predict_time.png", dpi=200); plt.close(fig)

# 4. efficiency scatter
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(best_per_model["train_s"], best_per_model["test_macro_f1"], s=60)
for r in best_per_model.itertuples():
    ax.annotate(f"{r.model} k{r.k}", (r.train_s, r.test_macro_f1), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Training time (s, log)"); ax.set_ylabel("Test macro-F1")
ax.set_title("Accuracy vs computational cost"); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig(out / "04_efficiency_scatter.png", dpi=200); plt.close(fig)

# 5. feature-extraction time vs k
fig, ax = plt.subplots(figsize=(6, 4))
ks_ = sorted(EXTRACT); ax.bar([str(k) for k in ks_], [EXTRACT[k] for k in ks_])
ax.set_xlabel("k"); ax.set_ylabel("Extraction time, 30,000 fragments (s)")
ax.set_title("Feature-extraction time"); fig.tight_layout()
fig.savefig(out / "05_extraction_time.png", dpi=200); plt.close(fig)

# 6. per-class F1 heatmap
H = best_per_model[[f"f1_{c}" for c in classes]].values
fig, ax = plt.subplots(figsize=(9, 5))
im = ax.imshow(H, cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(num_classes)); ax.set_xticklabels(classes, rotation=30, ha="right")
ax.set_yticks(range(len(labels_))); ax.set_yticklabels([l.replace("\n", " ") for l in labels_], fontsize=8)
for i in range(H.shape[0]):
    for j in range(num_classes): ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
ax.set_title("Per-class test F1"); fig.colorbar(im); fig.tight_layout()
fig.savefig(out / "06_per_class_f1.png", dpi=200); plt.close(fig)

# 7. confusion matrix of winner
w = best_per_model.iloc[0]
cm = confusion_matrix(y_raw["test"], PREDS[(w.model, str(w.k))], labels=classes)
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(num_classes)); ax.set_xticklabels(classes, rotation=45, ha="right")
ax.set_yticks(range(num_classes)); ax.set_yticklabels(classes)
for i in range(num_classes):
    for j in range(num_classes):
        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{w.model} k{w.k} (validation-selected winner)")
fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "07_confusion_winner.png", dpi=200); plt.close(fig)

# ---------- optional: cross-sample evaluation ----------
if args.extra_samples:
    sk = best_per_model[best_per_model.k != "raw"].iloc[0]
    pipe, k = FITTED[(sk.model, int(sk.k))], int(sk.k)
    print(f"\nCross-sample evaluation with {sk.model} k{k} (trained on sample 0 train split)")
    xrows = []
    for d in args.extra_samples:
        d = Path(d)
        r1 = read_seqs(d / "fastq/test_R1.fastq"); r2 = read_seqs(d / "fastq/test_R2.fastq")
        yt = pd.read_csv(d / "labels_aligned/test_labels.tsv", sep="\t")["genus_name"].values
        t0 = time.perf_counter(); X = count_fragments(r1, r2, k); es = time.perf_counter() - t0
        t0 = time.perf_counter