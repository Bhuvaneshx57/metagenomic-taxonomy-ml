from pathlib import Path
import pandas as pd

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
meta = pd.read_csv(root / "data/processed/selected_fragments.tsv", sep="\t")
print(meta.head(), "\n")

def read_fastq(path):
    ids, seqs = [], []
    with open(path) as f:
        while True:
            h = f.readline().strip()
            if not h:
                break
            seqs.append(f.readline().strip())
            f.readline(); f.readline()
            ids.append(h[1:])
    return ids, seqs

def gc(s):
    return (s.count("G") + s.count("C")) / max(len(s), 1)

for split in ["train", "val", "test"]:
    sub = meta[meta["split"] == split].reset_index(drop=True)
    ids, seqs = read_fastq(root / f"data/processed/fastq/{split}_R1.fastq")
    print(f"=== {split}: tsv rows={len(sub)}, fastq reads={len(ids)}")
    print("first FASTQ ids :", ids[:3])
    print("first fragment_ids:", sub["fragment_id"].head(3).tolist())
    n = min(len(sub), len(ids))
    stripped = [i.rsplit("/", 1)[0] for i in ids[:n]]
    match = sum(a == b for a, b in zip(stripped, sub["fragment_id"][:n].astype(str)))
    print(f"positional ID matches: {match}/{n}")
    sub = sub.iloc[:n].copy()
    sub["gc"] = [gc(s) for s in seqs[:n]]
    print("mean GC by genus (using row order as labels):")
    print(sub.groupby("genus_name")["gc"].mean().round(3), "\n")