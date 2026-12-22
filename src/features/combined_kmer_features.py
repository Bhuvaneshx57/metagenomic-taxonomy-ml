import numpy as np
from scipy.sparse import load_npz, hstack, save_npz


FEATURE_DIR = "data/processed/features"
OUTPUT_DIR = "data/processed/features_combined"


def load_kmer_features(split, k):
    path = f"{FEATURE_DIR}/X_{split}_k{k}.npz"
    return load_npz(path)


def main():

    print("=" * 70)
    print("COMBINED MULTI-SCALE K-MER FEATURES")
    print("Combining k=4 + k=5 + k=6")
    print("=" * 70)

    # ---------------------------------------------------------
    # Load feature matrices
    # ---------------------------------------------------------
    print("\nLoading k-mer feature matrices...")

    X_train_k4 = load_kmer_features("train", 4)
    X_val_k4 = load_kmer_features("val", 4)
    X_test_k4 = load_kmer_features("test", 4)

    X_train_k5 = load_kmer_features("train", 5)
    X_val_k5 = load_kmer_features("val", 5)
    X_test_k5 = load_kmer_features("test", 5)

    X_train_k6 = load_kmer_features("train", 6)
    X_val_k6 = load_kmer_features("val", 6)
    X_test_k6 = load_kmer_features("test", 6)

    print(f"k=4 train: {X_train_k4.shape}")
    print(f"k=5 train: {X_train_k5.shape}")
    print(f"k=6 train: {X_train_k6.shape}")

    # ---------------------------------------------------------
    # Combine horizontally
    # ---------------------------------------------------------
    print("\nCombining features...")

    X_train = hstack(
        [X_train_k4, X_train_k5, X_train_k6],
        format="csr"
    )

    X_val = hstack(
        [X_val_k4, X_val_k5, X_val_k6],
        format="csr"
    )

    X_test = hstack(
        [X_test_k4, X_test_k5, X_test_k6],
        format="csr"
    )

    print(f"\nCombined train shape: {X_train.shape}")
    print(f"Combined val shape:   {X_val.shape}")
    print(f"Combined test shape:  {X_test.shape}")

    print(f"\nTrain non-zero values: {X_train.nnz:,}")
    print(f"Val non-zero values:   {X_val.nnz:,}")
    print(f"Test non-zero values:  {X_test.nnz:,}")

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\nSaving combined feature matrices...")

    save_npz(
        f"{OUTPUT_DIR}/X_train_combined.npz",
        X_train
    )

    save_npz(
        f"{OUTPUT_DIR}/X_val_combined.npz",
        X_val
    )

    save_npz(
        f"{OUTPUT_DIR}/X_test_combined.npz",
        X_test
    )

    # ---------------------------------------------------------
    # Copy labels
    # ---------------------------------------------------------
    y_train = np.loadtxt(
        f"{FEATURE_DIR}/y_train_k4.txt",
        dtype=str
    )

    y_val = np.loadtxt(
        f"{FEATURE_DIR}/y_val_k4.txt",
        dtype=str
    )

    y_test = np.loadtxt(
        f"{FEATURE_DIR}/y_test_k4.txt",
        dtype=str
    )

    np.savetxt(
        f"{OUTPUT_DIR}/y_train.txt",
        y_train,
        fmt="%s"
    )

    np.savetxt(
        f"{OUTPUT_DIR}/y_val.txt",
        y_val,
        fmt="%s"
    )

    np.savetxt(
        f"{OUTPUT_DIR}/y_test.txt",
        y_test,
        fmt="%s"
    )

    print("\n" + "=" * 70)
    print("COMBINED FEATURES CREATED SUCCESSFULLY")
    print("=" * 70)

    print(f"Features: 136 + 512 + 2080 = {X_train.shape[1]}")
    print(f"Train:    {X_train.shape}")
    print(f"Val:      {X_val.shape}")
    print(f"Test:     {X_test.shape}")


if __name__ == "__main__":
    main()