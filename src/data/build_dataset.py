import gzip
import random
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MAPPING_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "sample_0_reads"
    / "reads_mapping.tsv.gz"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "selected_fragments.tsv"
)

RANDOM_SEED = 42
FRAGMENTS_PER_GENUS = 5_000

SELECTED_GENERA = {
    216851: "Faecalibacterium",
    816: "Bacteroides",
    1485: "Clostridium",
    1870884: "Clostridioides",
    1301: "Streptococcus",
    590: "Salmonella",
}


def load_nodes():
    nodes = {}

    nodes_file = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "taxonomy"
        / "ncbi"
        / "nodes.dmp"
    )

    print("Loading nodes.dmp...")

    with open(nodes_file, "r", encoding="utf-8") as f:
        for line in f:
            fields = [x.strip() for x in line.split("|")]

            tax_id = int(fields[0])
            parent_tax_id = int(fields[1])
            rank = fields[2]

            nodes[tax_id] = (parent_tax_id, rank)

    print(f"Loaded {len(nodes):,} taxonomy nodes.")

    return nodes


def find_genus(tax_id, nodes, cache):
    if tax_id in cache:
        return cache[tax_id]

    original_tax_id = tax_id
    visited = set()

    while tax_id in nodes:
        if tax_id in visited:
            cache[original_tax_id] = None
            return None

        visited.add(tax_id)

        parent_tax_id, rank = nodes[tax_id]

        if rank == "genus":
            cache[original_tax_id] = tax_id
            return tax_id

        if tax_id == parent_tax_id:
            cache[original_tax_id] = None
            return None

        tax_id = parent_tax_id

    cache[original_tax_id] = None
    return None


def collect_candidates(nodes):
    """
    Stream through the mapping file.

    For each genus, retain at most a large enough random reservoir
    of fragments from each source genome. This avoids storing all
    33+ million reads in memory.
    """

    print("\nProcessing mapping file...")
    print("Collecting candidate paired-end fragments...\n")

    genus_cache = {}

    # genus -> genome -> reservoir of fragments
    reservoirs = defaultdict(lambda: defaultdict(list))

    # We need enough candidates to eventually obtain 5,000 fragments.
    # Keeping 10,000 per genus gives us room for random selection.
    RESERVOIR_SIZE = 10_000

    # Temporarily store the first mate until its second mate appears.
    pending = {}

    total_reads = 0
    selected_reads = 0

    random.seed(RANDOM_SEED)

    with gzip.open(MAPPING_FILE, "rt", encoding="utf-8") as f:

        next(f)

        for line in f:

            fields = line.rstrip("\n").split("\t")

            if len(fields) < 4:
                continue

            read_id = fields[0]
            genome_id = fields[1]
            tax_id = int(fields[2])

            total_reads += 1

            if total_reads % 1_000_000 == 0:
                print(f"Processed {total_reads:,} reads...")

            if not (read_id.endswith("/1") or read_id.endswith("/2")):
                continue

            fragment_id = read_id[:-2]
            mate = read_id[-1]

            genus_tax_id = find_genus(
                tax_id,
                nodes,
                genus_cache
            )

            if genus_tax_id not in SELECTED_GENERA:
                continue

            selected_reads += 1

            if mate == "1":
                pending[fragment_id] = (
                    genome_id,
                    tax_id,
                    genus_tax_id
                )

            else:
                if fragment_id not in pending:
                    continue

                genome1, tax1, genus1 = pending.pop(fragment_id)

                # Both mates should belong to the same genome/taxonomy.
                if genome1 != genome_id or tax1 != tax_id:
                    continue

                if genus1 != genus_tax_id:
                    continue

                fragment = (
                    fragment_id,
                    genome_id,
                    tax_id,
                    genus_tax_id
                )

                reservoir = reservoirs[
                    genus_tax_id
                ][genome_id]

                if len(reservoir) < RESERVOIR_SIZE:
                    reservoir.append(fragment)

                else:
                    # Reservoir sampling.
                    n = sum(
                        len(x)
                        for x in reservoirs[genus_tax_id].values()
                    )

                    j = random.randint(0, n)

                    if j < RESERVOIR_SIZE:
                        reservoir[j] = fragment

    print("\nFinished processing mapping file.")

    print(f"Total reads processed: {total_reads:,}")
    print(
        f"Reads belonging to selected genera: "
        f"{selected_reads:,}"
    )

    return reservoirs


def select_final_fragments(reservoirs):

    print("\n" + "=" * 80)
    print("SELECTING FINAL BALANCED DATASET")
    print("=" * 80)

    random.seed(RANDOM_SEED)

    final_rows = []

    for genus_tax_id, genus_name in SELECTED_GENERA.items():

        all_candidates = []

        for genome_id, fragments in reservoirs[genus_tax_id].items():
            all_candidates.extend(fragments)

        print(
            f"\n{genus_name}:"
        )

        print(
            f"  Candidate fragments: "
            f"{len(all_candidates):,}"
        )

        if len(all_candidates) < FRAGMENTS_PER_GENUS:
            raise RuntimeError(
                f"Not enough paired fragments for "
                f"{genus_name}. "
                f"Found {len(all_candidates)}, "
                f"needed {FRAGMENTS_PER_GENUS}."
            )

        chosen = random.sample(
            all_candidates,
            FRAGMENTS_PER_GENUS
        )

        random.shuffle(chosen)

        train_count = 3_500
        val_count = 750
        test_count = 750

        for i, (
            fragment_id,
            genome_id,
            tax_id,
            genus_tax_id
        ) in enumerate(chosen):

            if i < train_count:
                split = "train"

            elif i < train_count + val_count:
                split = "val"

            else:
                split = "test"

            final_rows.append(
                (
                    fragment_id,
                    genome_id,
                    tax_id,
                    genus_tax_id,
                    genus_name,
                    split
                )
            )

        print(
            f"  Selected: "
            f"{len(chosen):,}"
        )

        print(
            f"  Train: {train_count:,}"
        )

        print(
            f"  Validation: {val_count:,}"
        )

        print(
            f"  Test: {test_count:,}"
        )

    return final_rows


def save_dataset(rows):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "fragment_id\t"
            "genome_id\t"
            "tax_id\t"
            "genus_tax_id\t"
            "genus_name\t"
            "split\n"
        )

        for row in rows:
            f.write(
                "\t".join(map(str, row))
                + "\n"
            )

    print(
        "\nSaved dataset metadata to:"
    )

    print(OUTPUT_FILE)


def print_summary(rows):

    print("\n" + "=" * 80)
    print("FINAL DATASET SUMMARY")
    print("=" * 80)

    genus_counts = defaultdict(int)
    split_counts = defaultdict(int)

    for row in rows:

        genus_name = row[4]
        split = row[5]

        genus_counts[genus_name] += 1
        split_counts[split] += 1

    print("\nPer genus:")

    for genus_name in SELECTED_GENERA.values():

        print(
            f"{genus_name:<25}"
            f"{genus_counts[genus_name]:>8,} fragments"
        )

    print("\nPer split:")

    for split in ["train", "val", "test"]:

        print(
            f"{split:<10}"
            f"{split_counts[split]:>8,} fragments"
        )

    print(
        "\nTotal fragments: "
        f"{len(rows):,}"
    )

    print(
        "Total individual reads: "
        f"{len(rows) * 2:,}"
    )


if __name__ == "__main__":

    print("=" * 80)
    print("CAMI SAMPLE 0 - BALANCED DATASET BUILDER")
    print("=" * 80)

    nodes = load_nodes()

    reservoirs = collect_candidates(nodes)

    rows = select_final_fragments(reservoirs)

    save_dataset(rows)

    print_summary(rows)

    print("\nDataset construction complete.")