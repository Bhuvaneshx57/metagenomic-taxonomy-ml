from pathlib import Path

import numpy as np
from scipy.sparse import load_npz, save_npz
from sklearn.feature_extraction.text import TfidfTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features_tfidf"
)


def load_labels(split, k):
    labels_file = INPUT_DIR / f"y_{split}_k{k}.txt"

    with open(labels_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    k = 4

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"TF-IDF K-MER FEATURES - k={k}")
    print("=" * 80)

    # ---------------------------------------------------------
    # 1. Load raw k-mer count matrices
    # ---------------------------------------------------------
    print("\nLoading raw k-mer count matrices...")

    X_train = load_npz(INPUT_DIR / f"X_train_k{k}.npz")
    X_val = load_npz(INPUT_DIR / f"X_val_k{k}.npz")
    X_test = load_npz(INPUT_DIR / f"X_test_k{k}.npz")

    print(f"Train shape: {X_train.shape}")
    print(f"Val shape:   {X_val.shape}")
    print(f"Test shape:  {X_test.shape}")

    # ---------------------------------------------------------
    # 2. Fit TF-IDF ONLY on training data
    # ---------------------------------------------------------
    print("\nFitting TF-IDF on training data only...")

    transformer = TfidfTransformer(
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=True
    )

    X_train_tfidf = transformer.fit_transform(X_train)

    # ---------------------------------------------------------
    # 3. Transform validation and test
    # ---------------------------------------------------------
    print("Transforming validation data...")
    X_val_tfidf = transformer.transform(X_val)

    print("Transforming test data...")
    X_test_tfidf = transformer.transform(X_test)

    # ---------------------------------------------------------
    # 4. Save TF-IDF matrices
    # ---------------------------------------------------------
    train_output = OUTPUT_DIR / f"X_train_k{k}.npz"
    val_output = OUTPUT_DIR / f"X_val_k{k}.npz"
    test_output = OUTPUT_DIR / f"X_test_k{k}.npz"

    save_npz(train_output, X_train_tfidf)
    save_npz(val_output, X_val_tfidf)
    save_npz(test_output, X_test_tfidf)

    # ---------------------------------------------------------
    # 5. Copy labels
    # ---------------------------------------------------------
    for split in ["train", "val", "test"]:
        labels = load_labels(split, k)

        labels_output = OUTPUT_DIR / f"y_{split}_k{k}.txt"

        with open(labels_output, "w", encoding="utf-8") as f:
            for label in labels:
                f.write(label + "\n")

    # ---------------------------------------------------------
    # 6. Print statistics
    # ---------------------------------------------------------
    print("\nTF-IDF feature statistics:")

    print(
        f"Train: {X_train_tfidf.shape[0]:,} fragments, "
        f"{X_train_tfidf.shape[1]:,} features, "
        f"{X_train_tfidf.nnz:,} non-zero values"
    )

    print(
        f"Val:   {X_val_tfidf.shape[0]:,} fragments, "
        f"{X_val_tfidf.shape[1]:,} features, "
        f"{X_val_tfidf.nnz:,} non-zero values"
    )

    print(
        f"Test:  {X_test_tfidf.shape[0]:,} fragments, "
        f"{X_test_tfidf.shape[1]:,} features, "
        f"{X_test_tfidf.nnz:,} non-zero values"
    )

    print("\nSaved TF-IDF features to:")
    print(OUTPUT_DIR)

    print("\n" + "=" * 80)
    print("TF-IDF FEATURE EXTRACTION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()