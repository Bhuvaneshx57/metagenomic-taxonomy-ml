import gzip
from collections import defaultdict, Counter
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

NAMES_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "taxonomy"
    / "ncbi"
    / "names.dmp"
)

# The six genera we selected because each has >= 5 source genomes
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


def process_mapping(nodes):

    # genus -> genome -> read count
    genome_counts = defaultdict(Counter)

    genus_cache = {}

    total_reads = 0
    selected_reads = 0

    print("\nProcessing mapping file...")
    print("Tracking only the six selected genera.\n")

    with gzip.open(
        MAPPING_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        next(f)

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

            if genus_tax_id not in SELECTED_GENERA:
                continue

            selected_reads += 1

            genome_counts[genus_tax_id][genome_id] += 1

            if total_reads % 1_000_000 == 0:
                print(
                    f"Processed {total_reads:,} reads..."
                )

    print("\nFinished processing.")

    print(f"Total reads processed: {total_reads:,}")
    print(f"Reads in selected genera: {selected_reads:,}")

    print("\n" + "=" * 80)
    print("PER-GENOME READ DISTRIBUTION")
    print("=" * 80)

    for genus_tax_id, genus_name in SELECTED_GENERA.items():

        print("\n" + "-" * 70)
        print(
            f"{genus_name} "
            f"(TaxID {genus_tax_id})"
        )
        print("-" * 70)

        genomes = genome_counts[genus_tax_id]

        sorted_genomes = sorted(
            genomes.items(),
            key=lambda x: x[1],
            reverse=True
        )

        print(
            f"{'Genome ID':<30}"
            f"{'Reads':>15}"
        )

        print("-" * 48)

        for genome_id, count in sorted_genomes:

            print(
                f"{genome_id:<30}"
                f"{count:>15,}"
            )

        print(
            f"\nTotal genomes: {len(genomes)}"
        )

        print(
            f"Total reads: {sum(genomes.values()):,}"
        )


if __name__ == "__main__":

    print("=" * 80)
    print("CAMI SAMPLE 0 - SELECTED GENUS / GENOME ANALYSIS")
    print("=" * 80)

    nodes = load_nodes()

    process_mapping(nodes)
