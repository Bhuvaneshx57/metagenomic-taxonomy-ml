import gzip
from collections import defaultdict, Counter
from pathlib import Path


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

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

NAMES_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "taxonomy"
    / "ncbi"
    / "names.dmp"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sample_0_genus_distribution.tsv"
)


# ---------------------------------------------------------
# Read NCBI taxonomy hierarchy
# ---------------------------------------------------------

def load_nodes():
    """
    Creates:
        tax_id -> (parent_tax_id, rank)
    """

    nodes = {}

    print("Loading nodes.dmp...")

    with open(NODES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            fields = [x.strip() for x in line.split("|")]

            tax_id = int(fields[0])
            parent_tax_id = int(fields[1])
            rank = fields[2]

            nodes[tax_id] = (parent_tax_id, rank)

    print(f"Loaded {len(nodes):,} taxonomy nodes.")

    return nodes


def load_names():
    """
    Creates:
        tax_id -> scientific name
    """

    names = {}

    print("Loading names.dmp...")

    with open(NAMES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            fields = [x.strip() for x in line.split("|")]

            tax_id = int(fields[0])
            name = fields[1]
            name_class = fields[3]

            if name_class == "scientific name":
                names[tax_id] = name

    print(f"Loaded {len(names):,} scientific names.")

    return names


# ---------------------------------------------------------
# Find genus for a tax_id
# ---------------------------------------------------------

def find_genus(tax_id, nodes):
    """
    Starting from a tax_id, walk upward through the taxonomy
    until a node with rank == 'genus' is found.

    Returns:
        genus_tax_id
    """

    current = tax_id

    visited = set()

    while current in nodes:

        # Prevent infinite loops
        if current in visited:
            return None

        visited.add(current)

        parent, rank = nodes[current]

        if rank == "genus":
            return current

        # Root reached
        if current == parent:
            return None

        current = parent

    return None


# ---------------------------------------------------------
# Profile mapping file
# ---------------------------------------------------------

def profile_mapping(nodes, names):

    genus_counts = Counter()

    taxid_counts = Counter()

    total_reads = 0

    missing_genus = 0

    print("\nReading CAMI mapping file...")
    print("This may take some time because Sample 0 contains")
    print("over 33 million read records.\n")

    with gzip.open(MAPPING_FILE, "rt", encoding="utf-8") as f:

        # Skip header
        header = next(f)

        for line_number, line in enumerate(f, start=1):

            fields = line.rstrip("\n").split("\t")

            if len(fields) < 3:
                continue

            tax_id = int(fields[2])

            total_reads += 1

            taxid_counts[tax_id] += 1

            genus_tax_id = find_genus(tax_id, nodes)

            if genus_tax_id is None:
                missing_genus += 1
            else:
                genus_counts[genus_tax_id] += 1

            # Progress message every 1 million reads
            if total_reads % 1_000_000 == 0:
                print(
                    f"Processed {total_reads:,} reads..."
                )

    print("\nFinished processing mapping file.")

    print(f"Total reads: {total_reads:,}")
    print(f"Unique tax IDs: {len(taxid_counts):,}")
    print(f"Unique genera: {len(genus_counts):,}")
    print(f"Reads without genus: {missing_genus:,}")

    # -----------------------------------------------------
    # Save genus distribution
    # -----------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as out:

        out.write(
            "genus_tax_id\tgenus_name\tread_count\n"
        )

        for genus_tax_id, count in genus_counts.most_common():

            genus_name = names.get(
                genus_tax_id,
                "UNKNOWN"
            )

            out.write(
                f"{genus_tax_id}\t"
                f"{genus_name}\t"
                f"{count}\n"
            )

    print(
        f"\nSaved genus distribution to:\n"
        f"{OUTPUT_FILE}"
    )

    # -----------------------------------------------------
    # Display top genera
    # -----------------------------------------------------

    print("\nTop 30 genera:")
    print(
        f"{'Rank':<6}"
        f"{'TaxID':<12}"
        f"{'Genus':<30}"
        f"{'Reads':>15}"
    )

    print("-" * 65)

    for rank, (genus_tax_id, count) in enumerate(
        genus_counts.most_common(30),
        start=1
    ):

        genus_name = names.get(
            genus_tax_id,
            "UNKNOWN"
        )

        print(
            f"{rank:<6}"
            f"{genus_tax_id:<12}"
            f"{genus_name:<30}"
            f"{count:>15,}"
        )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("CAMI SAMPLE 0 - TAXONOMIC PROFILING")
    print("=" * 65)

    nodes = load_nodes()

    names = load_names()

    profile_mapping(nodes, names)
