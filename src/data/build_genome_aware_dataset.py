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

NODES_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "taxonomy"
    / "ncbi"
    / "nodes.dmp"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "genome_aware_fragments.tsv"
)

SELECTED_GENERA = {
    216851: "Faecalibacterium",
    816: "Bacteroides",
    1485: "Clostridium",
    1870884: "Clostridioides",
    1301: "Streptococcus",
    590: "Salmonella",
}

TRAIN_PER_GENUS = 3500
VAL_PER_GENUS = 750
TEST_PER_GENUS = 750

RANDOM_SEED = 42


def load_nodes():

    nodes = {}

    print("Loading taxonomy...")

    with open(NODES_FILE, "r", encoding="utf-8") as f:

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

    original = tax_id
    visited = set()

    while tax_id in nodes:

        if tax_id in visited:
            cache[original] = None
            return None

        visited.add(tax_id)

        parent_tax_id, rank = nodes[tax_id]

        if rank == "genus":
            cache[original] = tax_id
            return tax_id

        if tax_id == parent_tax_id:
            cache[original] = None
            return None

        tax_id = parent_tax_id

    cache[original] = None
    return None


def collect_fragments(nodes):

    # genus -> genome -> list of fragment IDs

    genome_fragments = defaultdict(lambda: defaultdict(list))

    genus_cache = {}

    processed = 0

    print("\nReading mapping file...")

    with gzip.open(
        MAPPING_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        f.readline()

        for line in f:

            fields = line.rstrip("\n").split("\t")

            if len(fields) < 3:
                continue

            read_id = fields[0]
            genome_id = fields[1]
            tax_id = int(fields[2])

            processed += 1

            # Only R1. Each R1 represents one paired fragment.
            if not read_id.endswith("/1"):
                continue

            genus_tax_id = find_genus(
                tax_id,
                nodes,
                genus_cache
            )

            if genus_tax_id not in SELECTED_GENERA:
                continue

            fragment_id = read_id[:-2]

            genome_fragments[
                genus_tax_id
            ][genome_id].append(fragment_id)

            if processed % 1_000_000 == 0:
                print(
                    f"Processed {processed:,} mapping records..."
                )

    return genome_fragments


def choose_genome_split(genome_fragments):

    """
    Choose genome-disjoint splits.

    For every genus:

        TRAIN = remaining genomes
        VAL   = one sufficiently large genome
        TEST  = another sufficiently large genome

    We require each held-out genome to contain at least
    VAL_PER_GENUS / TEST_PER_GENUS fragments.

    The largest genomes are used for validation/test so that
    every split has enough fragments.
    """

    selected = {}

    for genus_tax_id, genus_name in SELECTED_GENERA.items():

        genomes = genome_fragments[genus_tax_id]

        # Sort genomes by number of available fragments.
        ranked = sorted(
            genomes.items(),
            key=lambda x: len(x[1]),
            reverse=True
        )

        print("\n" + "=" * 70)
        print(genus_name)
        print("=" * 70)

        print("\nAvailable genomes:")

        for genome_id, fragments in ranked:

            print(
                f"  {genome_id:<20} "
                f"{len(fragments):>8,} fragments"
            )

        # Need enough fragments for both validation and test.
        if len(ranked) < 3:

            raise RuntimeError(
                f"{genus_name} has fewer than 3 genomes."
            )

        # Choose largest genome for TEST.
        test_genome = ranked[0][0]

        # Choose largest remaining genome for VALIDATION
        # that has enough fragments.
        val_genome = None

        for genome_id, fragments in ranked[1:]:

            if len(fragments) >= VAL_PER_GENUS:
                val_genome = genome_id
                break

        if val_genome is None:

            raise RuntimeError(
                f"{genus_name}: no genome has "
                f"{VAL_PER_GENUS:,} fragments for validation."
            )

        # All remaining genomes become training genomes.
        train_genomes = [
            genome_id
            for genome_id, fragments in ranked
            if genome_id not in {
                test_genome,
                val_genome,
            }
        ]

        # Check training availability.
        train_total = sum(
            len(genomes[g])
            for g in train_genomes
        )

        if train_total < TRAIN_PER_GENUS:

            raise RuntimeError(
                f"{genus_name}: training genomes contain only "
                f"{train_total:,} fragments; "
                f"need {TRAIN_PER_GENUS:,}."
            )

        selected[genus_tax_id] = {
            "train": train_genomes,
            "val": [val_genome],
            "test": [test_genome],
        }

        print("\nSELECTED SPLIT")

        print("TRAIN genomes:")
        for genome in train_genomes:
            print(
                f"  {genome:<20} "
                f"{len(genomes[genome]):,} fragments"
            )

        print("VAL genome:")
        print(
            f"  {val_genome:<20} "
            f"{len(genomes[val_genome]):,} fragments"
        )

        print("TEST genome:")
        print(
            f"  {test_genome:<20} "
            f"{len(genomes[test_genome]):,} fragments"
        )

    return selected


def sample_fragments(
    genome_fragments,
    genome_list,
    required_count,
    rng
):

    candidates = []

    for genome in genome_list:
        candidates.extend(
            (fragment_id, genome)
            for fragment_id
            in genome_fragments[genome]
        )

    if len(candidates) < required_count:

        raise RuntimeError(
            f"Only {len(candidates):,} fragments available; "
            f"need {required_count:,}."
        )

    rng.shuffle(candidates)

    return candidates[:required_count]


def build_dataset(
    genome_fragments,
    genome_split
):

    rng = random.Random(RANDOM_SEED)

    rows = []

    for genus_tax_id, genus_name in SELECTED_GENERA.items():

        splits = genome_split[genus_tax_id]

        train = sample_fragments(
            genome_fragments[genus_tax_id],
            splits["train"],
            TRAIN_PER_GENUS,
            rng
        )

        val = sample_fragments(
            genome_fragments[genus_tax_id],
            splits["val"],
            VAL_PER_GENUS,
            rng
        )

        test = sample_fragments(
            genome_fragments[genus_tax_id],
            splits["test"],
            TEST_PER_GENUS,
            rng
        )

        for fragment_id, genome_id in train:

            rows.append(
                (
                    fragment_id,
                    genome_id,
                    genus_tax_id,
                    genus_name,
                    "train",
                )
            )

        for fragment_id, genome_id in val:

            rows.append(
                (
                    fragment_id,
                    genome_id,
                    genus_tax_id,
                    genus_name,
                    "val",
                )
            )

        for fragment_id, genome_id in test:

            rows.append(
                (
                    fragment_id,
                    genome_id,
                    genus_tax_id,
                    genus_name,
                    "test",
                )
            )

    return rows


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
            "fragment_id\tgenome_id\tgenus_tax_id\t"
            "genus_name\tsplit\n"
        )

        for row in rows:

            f.write(
                "\t".join(map(str, row))
                + "\n"
            )

    print("\nSaved:")
    print(OUTPUT_FILE)


def print_summary(rows):

    print("\n" + "=" * 70)
    print("GENOME-AWARE DATASET SUMMARY")
    print("=" * 70)

    counts = defaultdict(int)
    genomes = defaultdict(set)

    for (
        fragment_id,
        genome_id,
        tax_id,
        genus,
        split
    ) in rows:

        counts[(genus, split)] += 1
        genomes[(genus, split)].add(genome_id)

    for genus in SELECTED_GENERA.values():

        print(f"\n{genus}")

        for split in ["train", "val", "test"]:

            print(
                f"  {split:<5}: "
                f"{counts[(genus, split)]:>5,} fragments "
                f"from "
                f"{len(genomes[(genus, split)])} genome(s)"
            )


if __name__ == "__main__":

    print("=" * 70)
    print("GENOME-AWARE METAGENOMIC DATASET")
    print("=" * 70)

    nodes = load_nodes()

    genome_fragments = collect_fragments(nodes)

    genome_split = choose_genome_split(
        genome_fragments
    )

    rows = build_dataset(
        genome_fragments,
        genome_split
    )

    save_dataset(rows)

    print_summary(rows)

    print("\nDONE.")