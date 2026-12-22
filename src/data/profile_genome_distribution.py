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

GENUS_DISTRIBUTION = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sample_0_genus_distribution.tsv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "sample_0_genus_genome_distribution.tsv"
)


# ---------------------------------------------------------
# Load taxonomy hierarchy
# ---------------------------------------------------------

def load_nodes():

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


# ---------------------------------------------------------
# Load scientific names
# ---------------------------------------------------------

def load_names():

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

    return names


# ---------------------------------------------------------
# Find genus
# ---------------------------------------------------------

def find_genus(tax_id, nodes, cache):

    # Already calculated
    if tax_id in cache:
        return cache[tax_id]

    original_tax_id = tax_id

    visited = set()

    while tax_id in nodes:

        # Protect against cycles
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


# ---------------------------------------------------------
# Load top 20 genera
# ---------------------------------------------------------

def load_top_genera():

    top_genera = set()

    with open(
        GENUS_DISTRIBUTION,
        "r",
        encoding="utf-8"
    ) as f:

        next(f)  # Skip header

        for line_number, line in enumerate(f):

            if line_number >= 20:
                break

            fields = line.rstrip("\n").split("\t")

            genus_tax_id = int(fields[0])

            top_genera.add(genus_tax_id)

    return top_genera


# ---------------------------------------------------------
# Process mapping
# ---------------------------------------------------------

def process_mapping(nodes, names, top_genera):

    # genus_tax_id -> number of reads
    genus_reads = Counter()

    # genus_tax_id -> set of genome IDs
    genus_genomes = defaultdict(set)

    # Cache tax_id -> genus_tax_id
    genus_cache = {}

    total_reads = 0
    selected_reads = 0

    print("\nProcessing mapping file...")
    print("Only reads belonging to the top 20 genera are tracked.\n")

    with gzip.open(
        MAPPING_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        next(f)  # header

        for line in f:

            fields = line.rstrip("\n").split("\t")

            if len(fields) < 3:
                continue

            genome_id = fields[1]
            tax_id = int(fields[2])

            total_reads += 1

            genus_tax_id = find_genus(
                tax_id,
                nodes,
                genus_cache
            )

            if genus_tax_id not in top_genera:
                continue

            selected_reads += 1

            genus_reads[genus_tax_id] += 1

            genus_genomes[genus_tax_id].add(
                genome_id
            )

            if total_reads % 1_000_000 == 0:

                print(
                    f"Processed "
                    f"{total_reads:,} reads..."
                )

    # -----------------------------------------------------
    # Save result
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
            "rank\tgenus_tax_id\tgenus_name\t"
            "read_count\tgenome_count\n"
        )

        for rank, genus_tax_id in enumerate(
            genus_reads.keys(),
            start=1
        ):

            genus_name = names.get(
                genus_tax_id,
                "UNKNOWN"
            )

            read_count = genus_reads[
                genus_tax_id
            ]

            genome_count = len(
                genus_genomes[genus_tax_id]
            )

            out.write(
                f"{rank}\t"
                f"{genus_tax_id}\t"
                f"{genus_name}\t"
                f"{read_count}\t"
                f"{genome_count}\n"
            )

    # -----------------------------------------------------
    # Display
    # -----------------------------------------------------

    print("\n" + "=" * 80)
    print("TOP 20 GENERA - GENOME DISTRIBUTION")
    print("=" * 80)

    print(
        f"{'Genus':<25}"
        f"{'Reads':>15}"
        f"{'Genomes':>12}"
    )

    print("-" * 55)

    # Sort by read count
    sorted_genera = sorted(
        genus_reads.items(),
        key=lambda x: x[1],
        reverse=True
    )

    for genus_tax_id, read_count in sorted_genera:

        genus_name = names.get(
            genus_tax_id,
            "UNKNOWN"
        )

        genome_count = len(
            genus_genomes[genus_tax_id]
        )

        print(
            f"{genus_name:<25}"
            f"{read_count:>15,}"
            f"{genome_count:>12}"
        )

    print("-" * 55)

    print(
        f"Total reads in top 20: "
        f"{selected_reads:,}"
    )

    print(
        f"Total source genomes in top 20: "
        f"{len(set().union(*genus_genomes.values()))}"
    )

    print(
        f"\nSaved to:\n{OUTPUT_FILE}"
    )


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 80)
    print("CAMI SAMPLE 0 - GENUS / SOURCE GENOME PROFILING")
    print("=" * 80)

    nodes = load_nodes()

    names = load_names()

    top_genera = load_top_genera()

    print(
        f"\nLoaded {len(top_genera)} top genera."
    )

    process_mapping(
        nodes,
        names,
        top_genera
    )
