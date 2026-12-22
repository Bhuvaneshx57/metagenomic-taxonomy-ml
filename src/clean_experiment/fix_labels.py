from pathlib import Path
import pandas as pd

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
meta = pd.read_csv(root / "data/processed/selected_fragments.tsv", sep="\t")
meta["fragment_id"] = meta["fragment_id"].astype(str)
out_dir = root / "data/processed/labels_aligned"
out_dir.mkdir(parents=True, exist_ok=True)

def read_fastq(path):
    ids, seqs = [], []
    with open(path) as f:
        while True:
            h = f.readline().strip()
            if not h:
                break
            seqs.append(f.readline().strip())
            f.readline(); f.readline()
            ids.append(h[1:].rsplit("/", 1)[0])
    return ids, seqs

def gc(s):
    return (s.count("G") + s.count("C")) / max(len(s), 1)

for split in ["train", "val", "test"]:
    sub = meta[meta["split"] == split].set_index("fragment_id")
    ids1, seq1 = read_fastq(root / f"data/processed/fastq/{split}_R1.fastq")
    ids2, _ = read_fastq(root / f"data/processed/fastq/{split}_R2.fastq")

    print(f"=== {split}")
    print("R1 ids == R2 ids in same order:", ids1 == ids2)
    print("R1 ids unique:", len(set(ids1)) == len(ids1))
    print("FASTQ ids found in tsv:", sum(i in sub.index for i in ids1), "/", len(ids1))

    lab = sub.reindex(ids1).reset_index()
    lab["gc_R1"] = [gc(s) for s in seq1]
    lab.to_csv(out_dir / f"{split}_labels.tsv", sep="\t", index=False)

    print(lab["genus_name"].value_counts().to_dict())
    print("mean GC by genus (ID-joined labels):")
    print(lab.groupby("genus_name")["gc_R1"].mean().round(3), "\n")