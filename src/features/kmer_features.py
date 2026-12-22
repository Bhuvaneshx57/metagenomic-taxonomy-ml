import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, save_npz


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FASTQ_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "fastq"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
)


BASES = "ACGT"


def generate_kmers(k):
    """
    Generate all possible DNA k-mers in lexicographic order.
    """

    kmers = [""]

    for _ in range(k):

        kmers = [
            prefix + base
            for prefix in kmers
            for base in BASES
        ]

    return kmers


def reverse_complement(sequence):

    complement = str.maketrans(
        "ACGT",
        "TGCA"
    )

    return sequence.translate(
        complement
    )[::-1]


def canonical_kmer(kmer):

    reverse = reverse_complement(kmer)

    return min(
        kmer,
        reverse
    )


def build_kmer_vocabulary(k):

    raw_kmers = generate_kmers(k)

    canonical = sorted(
        set(
            canonical_kmer(kmer)
            for kmer in raw_kmers
        )
    )

    return canonical


def read_fastq_sequences(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        while True:

            header = f.readline()

            if not header:
                break

            sequence = f.readline().strip()

            plus = f.readline()
            quality = f.readline()

            if not sequence:
                continue

            yield sequence.upper()


def sequence_to_counts(
    sequence,
    k,
    vocabulary
):

    counts = Counter()

    for i in range(
        len(sequence) - k + 1
    ):

        kmer = sequence[
            i:i + k
        ]

        # Ignore unexpected bases such as N.
        if any(
            base not in BASES
            for base in kmer
        ):
            continue

        kmer = canonical_kmer(kmer)

        counts[
            vocabulary[kmer]
        ] += 1

    return counts


def process_split(
    split,
    k,
    vocabulary
):

    r1_file = (
        FASTQ_DIR
        / f"{split}_R1.fastq"
    )

    r2_file = (
        FASTQ_DIR
        / f"{split}_R2.fastq"
    )

    print(
        f"\nProcessing {split}..."
    )

    rows = []

    r1_sequences = read_fastq_sequences(
        r1_file
    )

    r2_sequences = read_fastq_sequences(
        r2_file
    )

    fragment_count = 0

    for r1, r2 in zip(
        r1_sequences,
        r2_sequences
    ):

        row = {}

        counts_r1 = sequence_to_counts(
            r1,
            k,
            vocabulary
        )

        counts_r2 = sequence_to_counts(
            r2,
            k,
            vocabulary
        )

        counts_r1.update(
            counts_r2
        )

        for feature_index, count in counts_r1.items():

            row[feature_index] = count

        rows.append(row)

        fragment_count += 1

        if fragment_count % 5000 == 0:

            print(
                f"  Processed "
                f"{fragment_count:,} fragments..."
            )

    # Build sparse matrix.
    matrix = np.zeros(
        (
            len(rows),
            len(vocabulary)
        ),
        dtype=np.int32
    )

    for row_index, row in enumerate(rows):

        for feature_index, count in row.items():

            matrix[
                row_index,
                feature_index
            ] = count

    sparse_matrix = csr_matrix(
        matrix
    )

    print(
        f"  Fragments: "
        f"{fragment_count:,}"
    )

    print(
        f"  Features: "
        f"{len(vocabulary):,}"
    )

    print(
        f"  Non-zero values: "
        f"{sparse_matrix.nnz:,}"
    )

    return sparse_matrix


def load_labels(split):

    metadata_file = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "selected_fragments.tsv"
    )

    labels = []

    with open(
        metadata_file,
        "r",
        encoding="utf-8"
    ) as f:

        next(f)

        for line in f:

            fields = line.rstrip(
                "\n"
            ).split("\t")

            if len(fields) < 6:
                continue

            genus_name = fields[4]
            row_split = fields[5]

            if row_split == split:

                labels.append(
                    genus_name
                )

    return labels


def save_vocabulary(
    vocabulary,
    k
):

    vocabulary_file = (
        OUTPUT_DIR
        / f"k{k}_vocabulary.txt"
    )

    with open(
        vocabulary_file,
        "w",
        encoding="utf-8"
    ) as f:

        for index, kmer in enumerate(
            vocabulary
        ):

            f.write(
                f"{index}\t{kmer}\n"
            )

    print(
        f"Saved vocabulary to:"
    )

    print(vocabulary_file)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--k",
        type=int,
        required=True,
        choices=[4, 5, 6]
    )

    args = parser.parse_args()

    k = args.k

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 80)
    print(
        f"K-MER FEATURE EXTRACTION - k={k}"
    )
    print("=" * 80)

    vocabulary = build_kmer_vocabulary(
        k
    )

    vocabulary = {
        kmer: index
        for index, kmer in enumerate(
            vocabulary
        )
    }

    print(
        f"Number of canonical k-mers: "
        f"{len(vocabulary):,}"
    )

    save_vocabulary(
        list(vocabulary.keys()),
        k
    )

    for split in [
        "train",
        "val",
        "test"
    ]:

        matrix = process_split(
            split,
            k,
            vocabulary
        )

        output_file = (
            OUTPUT_DIR
            / f"X_{split}_k{k}.npz"
        )

        save_npz(
            output_file,
            matrix
        )

        labels = load_labels(
            split
        )

        labels_file = (
            OUTPUT_DIR
            / f"y_{split}_k{k}.txt"
        )

        with open(
            labels_file,
            "w",
            encoding="utf-8"
        ) as f:

            for label in labels:

                f.write(
                    label + "\n"
                )

        print(
            f"Saved features to:"
        )

        print(output_file)

        print(
            f"Saved labels to:"
        )

        print(labels_file)

    print("\n" + "=" * 80)
    print(
        f"k={k} FEATURE EXTRACTION COMPLETE"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()