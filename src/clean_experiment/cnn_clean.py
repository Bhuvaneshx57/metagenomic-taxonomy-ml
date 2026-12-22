from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
out = root / "results" / "clean_experiment"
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

raw = {s: (read_seqs(root / f"data/processed/fastq/{s}_R1.fastq"),
           read_seqs(root / f"data/processed/fastq/{s}_R2.fastq")) for s in SPLITS}
labels = {s: pd.read_csv(root / f"data/processed/labels_aligned/{s}_labels.tsv", sep="\t")["genus_name"].values
          for s in SPLITS}
classes = sorted(set(labels["train"]))
c2i = {c: i for i, c in enumerate(classes)}
y = {s: np.array([c2i[c] for c in labels[s]]) for s in SPLITS}

L = max(len(x) for s in SPLITS for pair in raw[s] for x in pair)
print("max read length:", L)

LUT = np.full(256, 4, dtype=np.uint8)
for i, c in enumerate("ACGT"):
    LUT[ord(c)] = i
EYE = np.eye(5, dtype=np.float32)[:, :4]   # index 4 (N / padding) -> all zeros

def encode(seqs):
    arr = np.full((len(seqs), L), 4, dtype=np.uint8)
    for i, s in enumerate(seqs):
        b = np.frombuffer(s.encode(), dtype=np.uint8)
        arr[i, :len(b)] = LUT[b]
    return EYE[arr]   # (n, L, 4)

X = {}
for s in SPLITS:
    r1, r2 = raw[s]
    X[s] = (encode(r1), encode([rc(x) for x in r2]))
print("encoded:", {s: X[s][0].shape for s in SPLITS}, flush=True)

def build_model():
    enc_in = keras.Input((L, 4))
    h = layers.Conv1D(64, 9, padding="same", activation="relu")(enc_in)
    h = layers.BatchNormalization()(h); h = layers.MaxPooling1D(2)(h)
    h = layers.Conv1D(128, 7, padding="same", activation="relu")(h)
    h = layers.BatchNormalization()(h); h = layers.MaxPooling1D(2)(h)
    h = layers.Conv1D(256, 5, padding="same", activation="relu")(h)
    h = layers.BatchNormalization()(h)
    h = layers.Concatenate()([layers.GlobalMaxPooling1D()(h), layers.GlobalAveragePooling1D()(h)])
    encoder = keras.Model(enc_in, h)

    a, b = keras.Input((L, 4)), keras.Input((L, 4))
    z = layers.Concatenate()([encoder(a), encoder(b)])
    z = layers.Dense(256, activation="relu")(z)
    z = layers.Dropout(0.4)(z)
    o = layers.Dense(6, activation="softmax")(z)
    m = keras.Model([a, b], o)
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

rows, preds, hist0 = [], [], None
cm_sum = np.zeros((6, 6), dtype=int)
for seed in range(3):
    keras.utils.set_random_seed(seed)
    m = build_model()
    if seed == 0:
        print("parameters:", m.count_params())
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    h = m.fit(list(X["train"]), y["train"], validation_data=(list(X["val"]), y["val"]),
              epochs=60, batch_size=128, callbacks=cb, verbose=2)
    if seed == 0: hist0 = h.history
    pv = m.predict(list(X["val"]), verbose=0).argmax(1)
    p = m.predict(list(X["test"]), verbose=0).argmax(1)
    preds.append(p)
    cm_sum += confusion_matrix(y["test"], p, labels=range(6))
    row = dict(model="CNN raw reads", seed=seed,
               val_acc=accuracy_score(y["val"], pv), val_macro_f1=f1_score(y["val"], pv, average="macro"),
               test_acc=accuracy_score(y["test"], p), test_macro_f1=f1_score(y["test"], p, average="macro"),
               epochs=len(h.history["loss"]))
    rows.append(row); print(row, flush=True)

df = pd.DataFrame(rows)
df.to_csv(out / "cnn_runs.csv", index=False)
print("\n", df[["val_acc", "val_macro_f1", "test_acc", "test_macro_f1"]].agg(["mean", "std"]).round(4))

all_true = np.concatenate([y["test"]] * 3); all_pred = np.concatenate(preds)
print(classification_report(all_true, all_pred, target_names=classes, digits=4))
pd.DataFrame(classification_report(all_true, all_pred, target_names=classes, output_dict=True)
             ).T.round(4).to_csv(out / "cnn_per_class_report.csv")

cmn = cm_sum / cm_sum.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(6)); ax.set_xticklabels(classes, rotation=45, ha="right")
ax.set_yticks(range(6)); ax.set_yticklabels(classes)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("CNN, raw reads (test, 3 seeds)")
fig.colorbar(im); fig.tight_layout(); fig.savefig(out / "confusion_matrix_cnn.png", dpi=200)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(hist0["loss"], label="train"); ax[0].plot(hist0["val_loss"], label="val"); ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(hist0["accuracy"], label="train"); ax[1].plot(hist0["val_accuracy"], label="val"); ax[1].set_title("Accuracy"); ax[1].legend()
fig.tight_layout(); fig.savefig(out / "cnn_training_curves.png", dpi=200)
print("saved to", out)