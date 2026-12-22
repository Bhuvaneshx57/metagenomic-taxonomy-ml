import gzip, random, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
N = int(sys.argv[1])                      # sample number, e.g. 1
PER_GENUS = int(sys.argv[2]) if len(sys.argv) > 2 else 750
SEL = {216851: "Faecalibacterium", 816: "Bacteroides", 1485: "Clostridium",
       1870884: "Clostridioides", 1301: "Streptococcus", 590: "Salmonella"}
raw = root / f"data/raw/sample_{N}_reads"
out = root / f"data/processed/other_samples/sample_{N}"
(out / "fastq").mkdir(parents=True, exist_ok=True)
(out / "labels_aligned").mkdir(parents=True, exist_ok=True)

nodes = {}
with open(root / "data/raw/taxonomy/ncbi/nodes.dmp", encoding="utf-8") as f:
    for line in f:
        p = [x.strip() for x in line.split("|")]
        nodes[int(p[0])] = (int(p[1]), p[2])
cache = {}
def genus_of(t):
    o, seen = t, set()
    if o in cache: return cache[o]
    while t in nodes and t not in seen:
        seen.add(t); par, rank = nodes[t]
        if rank == "genus": cache[o] = t; return t
        if par == t: break
        t = par
    cache[o] = None
    return None

random.seed(42)
res, seen_n = defaultdict(list), defaultdict(int)
with gzip.open(raw / "reads_mapping.tsv.gz", "rt") as f:
    first = f.readline()
    print("mapping header/first line:", first.strip())
    for i, line in enumerate(f):
        if i % 5_000_000 == 0: print("mapping lines:", i, flush=True)
        a = line.rstrip("\n").split("\t")
        if len(a) < 3 or not a[0].endswith("/1"): continue
        g = genus_of(int(a[2]))
        if g not in SEL: continue
        item = (a[0][:-2], a[1], g)
        seen_n[g] += 1
        if len(res[g]) < PER_GENUS: res[g].append(item)
        else:
            j = random.randrange(seen_n[g])
            if j < PER_GENUS: res[g][j] = item
chosen = {it[0]: it for g in res for it in res[g]}
print({SEL[g]: len(v) for g, v in res.items()}, "total", len(chosen))
if len(chosen) < PER_GENUS * len(SEL):
    print("WARNING: a genus has fewer than", PER_GENUS, "fragments")

got = {}
with gzip.open(raw / "anonymous_reads.fq.gz", "rt") as f:
    while True:
        h = f.readline()
        if not h: break
        s, _, q = f.readline().strip(), f.readline(), f.readline().strip()
        fid, mate = h[1:].strip().rsplit("/", 1)
        if fid in chosen: got.setdefault(fid, {})[mate] = (s, q)
order = [i for i in sorted(chosen) if i in got and "1" in got[i] and "2" in got[i]]
print("complete pairs found:", len(order), "of", len(chosen))

rows = []
with open(out / "fastq/test_R1.fastq", "w") as w1, open(out / "fastq/test_R2.fastq", "w") as w2:
    for fid in order:
        for m, w in (("1", w1), ("2", w2)):
            s, q = got[fid][m]
            w.write(f"@{fid}/{m}\n{s}\n+\n{q}\n")
        _, gen, g = chosen[fid]
        rows.append(dict(fragment_id=fid, genome_id=gen, genus_name=SEL[g]))
lab = pd.DataFrame(rows)
lab["gc"] = [(got[i]["1"][0].count("G") + got[i]["1"][0].count("C")) / len(got[i]["1"][0]) for i in lab.fragment_id]
print("\nmean GC by genus (expect Clostridioides ~0.29 ... Faecalibacterium ~0.56):")
print(lab.groupby("genus_name")["gc"].mean().round(3))
lab.drop(columns="gc").to_csv(out / "labels_aligned/test_labels.tsv", sep="\t", index=False)

s0 = set(pd.read_csv(root / "data/processed/selected_fragments.tsv", sep="\t")["genome_id"])
gs = set(lab.genome_id)
print(f"\ngenomes in sample {N} test set: {len(gs)}; also in sample 0 set: {len(gs & s0)}; new: {sorted(gs - s0)}")
print("saved to", out)