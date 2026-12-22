from pathlib import Path
import numpy as np
from scipy import sparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features_clr"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

K = 6
PSEUDOCOUNT = 0.5


def clr_transform(X):
    """
    Apply CLR transformation to sparse k-mer count matrix.

    CLR(x_i) = log(x_i) - mean(log(x))

    A small pseudocount is added to avoid log(0).
    """

    X_dense = X.toarray().astype(np.float64)

    X_dense += PSEUDOCOUNT

    log_X = np.log(X_dense)

    geometric_log_mean = np.mean(log_X, axis=1, keepdims=True)

    X_clr = log_X - geometric_log_mean

    return X_clr.astype(np.float32)


def main():

    print("=" * 60)
    print("CLR TRANSFORMATION")
    print("=" * 60)

    datasets = {
        "train": INPUT_DIR / f"X_train_k{K}.npz",
        "val": INPUT_DIR / f"X_val_k{K}.npz",
        "test": INPUT_DIR / f"X_test_k{K}.npz",
    }

    for split, path in datasets.items():

        print(f"\nLoading {split}: {path}")

        X = sparse.load_npz(path)

        print("Original shape:", X.shape)

        X_clr = clr_transform(X)

        output_path = OUTPUT_DIR / f"X_{split}_k{K}_clr.npy"

        np.save(output_path, X_clr)

        print("CLR shape:", X_clr.shape)
        print("Saved:", output_path)

    print("\nCLR transformation completed.")


if __name__ == "__main__":
    main()