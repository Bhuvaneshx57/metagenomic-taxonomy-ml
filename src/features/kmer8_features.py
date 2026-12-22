import os
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, save_npz


PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

FASTQ_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "fastq"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "features_k8"
)

K = 8


# ---------------------------------------------------------
# Canonical k-mer
# ---------------------------------------------------------
def reverse_complement(seq):
    complement = str.maketrans(
        "ACGT",
        "TGCA"
    )
    return seq.translate(complement)[::-1]


def canonical_kmer(kmer):
    rc = reverse_complement(kmer)
    return min(kmer, rc)


# ---------------------------------------------------------
# Generate vocabulary
# ---------------------------------------------------------
def generate_vocabulary(k):
    bases = "ACGT"

    kmers = []

    def generate(prefix):
        if len(prefix) == k:
            kmers.append(canonical_kmer(prefix))
            return

        for base in bases:
            generate(prefix + base)

    generate("")

    vocabulary = sorted(set(kmers))

    return vocabulary


# ---------------------------------------------------------
# FASTQ reader
# ---------------------------------------------------------
def read_fastq_sequences(path):

    sequences = []

    with open(path, "r") as f:

        while True:

            header = f.readline()

            if not header:
                break

            sequence = f.readline().strip()

            f.readline()
            f.readline()

            sequences.append(sequence)

    return sequences


# ---------------------------------------------------------
# Extract k-mer matrix
# ---------------------------------------------------------
def extract_features(
    r1_path,
    r2_path,
    k,
    vocabulary,
    vocabulary_index
):

    print(f"\nReading:")
    print(f"  {r1_path}")
    print(f"  {r2_path}")

    r1_sequences = read_fastq_sequences(r1_path)
    r2_sequences = read_fastq_sequences(r2_path)

    if len(r1_sequences) != len(r2_sequences):
        raise ValueError(
            "R1 and R2 contain different numbers of reads."
        )

    n_fragments = len(r1_sequences)

    print(f"Fragments: {n_fragments:,}")

    # Maximum possible observations per fragment.
    # R1 and R2 are approximately 150 bp.
    max_kmers_per_fragment = (
        2 * (150 - k + 1)
    )

    # Sparse matrix arrays.
    max_nnz = (
        n_fragments *
        max_kmers_per_fragment
    )

    print(
        f"Maximum possible sparse entries: "
        f"{max_nnz:,}"
    )

    indices = np.empty(
        max_nnz,
        dtype=np.int32
    )

    data = np.empty(
        max_nnz,
        dtype=np.float32
    )

    indptr = np.zeros(
        n_fragments + 1,
        dtype=np.int64
    )

    current_position = 0

    for i in range(n_fragments):

        sequence_1 = r1_sequences[i].upper()
        sequence_2 = r2_sequences[i].upper()

        counts = Counter()

        # -------------------------------------------------
        # R1
        # -------------------------------------------------
        for j in range(len(sequence_1) - k + 1):

            kmer = sequence_1[j:j + k]

            if set(kmer) <= set("ACGT"):

                canonical = canonical_kmer(kmer)

                counts[
                    vocabulary_index[canonical]
                ] += 1

        # -------------------------------------------------
        # R2
        # -------------------------------------------------
        for j in range(len(sequence_2) - k + 1):

            kmer = sequence_2[j:j + k]

            if set(kmer) <= set("ACGT"):

                canonical = canonical_kmer(kmer)

                counts[
                    vocabulary_index[canonical]
                ] += 1

        # -------------------------------------------------
        # Store sparse row
        # -------------------------------------------------
        row_items = sorted(counts.items())

        for feature_index, count in row_items:

            if current_position >= len(indices):

                raise RuntimeError(
                    "Sparse matrix pre-allocation was too small."
                )

            indices[current_position] = feature_index

            data[current_position] = count

            current_position += 1

        indptr[i + 1] = current_position

        if (i + 1) % 5000 == 0:

            print(
                f"Processed {i + 1:,} / "
                f"{n_fragments:,} fragments"
            )

    # Trim unused memory
    indices = indices[:current_position]
    data = data[:current_position]

    X = csr_matrix(
        (
            data,
            indices,
            indptr
        ),
        shape=(
            n_fragments,
            len(vocabulary)
        )
    )

    return X


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    print("=" * 70)
    print("CANONICAL k=8 FEATURE EXTRACTION")
    print("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # -----------------------------------------------------
    # Vocabulary
    # -----------------------------------------------------
    print("\nGenerating canonical k=8 vocabulary...")

    vocabulary = generate_vocabulary(K)

    vocabulary_index = {
        kmer: i
        for i, kmer in enumerate(vocabulary)
    }

    print(
        f"Number of canonical k-mers: "
        f"{len(vocabulary):,}"
    )

    # -----------------------------------------------------
    # Save vocabulary
    # -----------------------------------------------------
    vocabulary_path = os.path.join(
        OUTPUT_DIR,
        "k8_vocabulary.txt"
    )

    with open(
        vocabulary_path,
        "w"
    ) as f:

        for kmer in vocabulary:
            f.write(kmer + "\n")

    print(
        f"Vocabulary saved to: "
        f"{vocabulary_path}"
    )

    # -----------------------------------------------------
    # Process each split
    # -----------------------------------------------------
    splits = [
        "train",
        "val",
        "test"
    ]

    for split in splits:

        print("\n" + "-" * 70)
        print(f"PROCESSING {split.upper()}")
        print("-" * 70)

        r1_path = os.path.join(
            FASTQ_DIR,
            f"{split}_R1.fastq"
        )

        r2_path = os.path.join(
            FASTQ_DIR,
            f"{split}_R2.fastq"
        )

        X = extract_features(
            r1_path,
            r2_path,
            K,
            vocabulary,
            vocabulary_index
        )

        print(
            f"\n{split} matrix:"
        )

        print(
            f"  Shape: {X.shape}"
        )

        print(
            f"  Non-zero values: "
            f"{X.nnz:,}"
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            f"X_{split}_k8.npz"
        )

        save_npz(
            output_path,
            X
        )

        print(
            f"Saved: {output_path}"
        )

    # -----------------------------------------------------
    # Copy labels
    # -----------------------------------------------------
    feature_dir = os.path.join(
        PROJECT_ROOT,
        "data",
        "processed",
        "features"
    )

    for split in splits:

        source = os.path.join(
            feature_dir,
            f"y_{split}_k4.txt"
        )

        destination = os.path.join(
            OUTPUT_DIR,
            f"y_{split}_k8.txt"
        )

        with open(source, "r") as src:
            labels = src.read()

        with open(destination, "w") as dst:
            dst.write(labels)

    print("\n" + "=" * 70)
    print("k=8 FEATURE EXTRACTION COMPLETE")
    print("=" * 70)

    print(
        f"Canonical k-mers: {len(vocabulary):,}"
    )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()