import gzip
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "selected_fragments.tsv"
)

FASTQ_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "sample_0_reads"
    / "anonymous_reads.fq.gz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "fastq"
)


def load_selected_fragments():

    print("=" * 80)
    print("LOADING SELECTED FRAGMENTS")
    print("=" * 80)

    fragments = {}

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        next(f)

        for line in f:

            fields = line.rstrip("\n").split("\t")

            if len(fields) < 6:
                continue

            fragment_id = fields[0]
            genus_name = fields[4]
            split = fields[5]

            fragments[fragment_id] = (
                genus_name,
                split
            )

    print(
        f"Loaded {len(fragments):,} selected fragments."
    )

    return fragments


def open_output_files():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    files = {}

    for split in ["train", "val", "test"]:

        files[(split, "1")] = open(
            OUTPUT_DIR / f"{split}_R1.fastq",
            "w",
            encoding="utf-8"
        )

        files[(split, "2")] = open(
            OUTPUT_DIR / f"{split}_R2.fastq",
            "w",
            encoding="utf-8"
        )

    return files


def extract_reads(fragments, output_files):

    print("\n" + "=" * 80)
    print("EXTRACTING READS FROM FASTQ")
    print("=" * 80)

    found_fragments = set()

    total_reads = 0
    selected_reads = 0

    with gzip.open(
        FASTQ_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        while True:

            header = f.readline()

            if not header:
                break

            sequence = f.readline()
            plus = f.readline()
            quality = f.readline()

            total_reads += 1

            read_id = header.strip()

            if read_id.startswith("@"):
                read_id = read_id[1:]

            # Remove /1 or /2
            if read_id.endswith("/1"):
                fragment_id = read_id[:-2]
                mate = "1"

            elif read_id.endswith("/2"):
                fragment_id = read_id[:-2]
                mate = "2"

            else:
                continue

            if fragment_id not in fragments:
                continue

            genus_name, split = fragments[fragment_id]

            output_files[(split, mate)].write(
                header
            )

            output_files[(split, mate)].write(
                sequence
            )

            output_files[(split, mate)].write(
                plus
            )

            output_files[(split, mate)].write(
                quality
            )

            selected_reads += 1
            found_fragments.add(fragment_id)

            if total_reads % 1_000_000 == 0:

                print(
                    f"Scanned {total_reads:,} reads..."
                )

    print("\nFinished FASTQ scan.")

    print(
        f"Total reads scanned: "
        f"{total_reads:,}"
    )

    print(
        f"Selected reads extracted: "
        f"{selected_reads:,}"
    )

    print(
        f"Complete fragments found: "
        f"{len(found_fragments):,}"
    )

    print(
        f"Expected fragments: "
        f"{len(fragments):,}"
    )

    missing = (
        set(fragments.keys())
        - found_fragments
    )

    if missing:

        print(
            f"\nWARNING: "
            f"{len(missing):,} fragments were not found."
        )

        print(
            "First missing IDs:"
        )

        for fragment_id in list(missing)[:10]:
            print(fragment_id)

    else:

        print(
            "\nSUCCESS: "
            "Every selected fragment was found."
        )


def close_output_files(output_files):

    for f in output_files.values():
        f.close()


def main():

    print("=" * 80)
    print("CAMI SAMPLE 0 - SELECTED READ EXTRACTION")
    print("=" * 80)

    fragments = load_selected_fragments()

    output_files = open_output_files()

    try:

        extract_reads(
            fragments,
            output_files
        )

    finally:

        close_output_files(output_files)

    print(
        "\nOutput files saved to:"
    )

    print(OUTPUT_DIR)

    print("\nExtraction complete.")


if __name__ == "__main__":
    main()