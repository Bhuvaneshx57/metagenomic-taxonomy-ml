import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder


FEATURE_DIR = "data/processed/features"


# ---------------------------------------------------------
# Load k=4 training features
# ---------------------------------------------------------
X = load_npz(
    f"{FEATURE_DIR}/X_train_k4.npz"
)

y = np.loadtxt(
    f"{FEATURE_DIR}/y_train_k4.txt",
    dtype=str
)

print("=" * 70)
print("K-MER CLASS SEPARABILITY ANALYSIS")
print("=" * 70)

print(f"Feature matrix: {X.shape}")
print(f"Number of classes: {len(np.unique(y))}")


# ---------------------------------------------------------
# Class-wise mean k-mer profiles
# ---------------------------------------------------------
classes = np.unique(y)

print("\nClasses:")
for c in classes:
    print(f"  {c}")


print("\nCalculating class-wise mean k-mer profiles...")

class_profiles = {}

for cls in classes:
    X_cls = X[y == cls]
    mean_profile = np.asarray(
        X_cls.mean(axis=0)
    ).ravel()

    class_profiles[cls] = mean_profile


# ---------------------------------------------------------
# Pairwise cosine similarity
# ---------------------------------------------------------
from sklearn.metrics.pairwise import cosine_similarity

profile_matrix = np.vstack(
    [class_profiles[c] for c in classes]
)

similarity = cosine_similarity(profile_matrix)


print("\n" + "=" * 70)
print("PAIRWISE COSINE SIMILARITY")
print("=" * 70)

print(
    " " * 20 +
    "".join(f"{c[:10]:>12}" for c in classes)
)

for i, cls in enumerate(classes):

    row = f"{cls[:18]:18}"

    for j in range(len(classes)):
        row += f"{similarity[i, j]:12.3f}"

    print(row)


# ---------------------------------------------------------
# PCA
# ---------------------------------------------------------
print("\nRunning PCA...")

# Convert only the 21k x 136 matrix to dense.
X_dense = X.toarray().astype(np.float32)

pca = PCA(
    n_components=2,
    random_state=42
)

X_pca = pca.fit_transform(X_dense)

print(
    f"PC1 explained variance: "
    f"{pca.explained_variance_ratio_[0]:.4f}"
)

print(
    f"PC2 explained variance: "
    f"{pca.explained_variance_ratio_[1]:.4f}"
)

print(
    f"Total explained variance: "
    f"{pca.explained_variance_ratio_.sum():.4f}"
)


# ---------------------------------------------------------
# Plot
# ---------------------------------------------------------
encoder = LabelEncoder()
encoded_y = encoder.fit_transform(y)

plt.figure(figsize=(10, 8))

for i, cls in enumerate(encoder.classes_):

    mask = encoded_y == i

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=cls,
        alpha=0.35,
        s=12
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA of Canonical k=4 Features")
plt.legend()
plt.tight_layout()

OUTPUT_FILE = "results/plots/kmer_pca_k4.png"

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nPCA plot saved to:")
print(OUTPUT_FILE)

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)