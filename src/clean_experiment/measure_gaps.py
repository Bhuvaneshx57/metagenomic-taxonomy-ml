import gzip, time
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
out = root / "results/clean_experiment/measured"
out.mkdir(parents=True, exist_ok=True)
fd = root / "data/processed/features_clean"
SPLITS = ["train", "val", "test"]
SEL = {216851: "Faecalibacterium", 816: "Bacteroides", 1485: "Clostridium",
       1870884: "Clostridioides", 1301: "Streptococcus", 590: "Salmonella"}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})

# ================= A: sample sizes and imbalance =================
gfile = out / "genus_counts.csv"
if not gfile.exists():
    nodes = {}
    with open(root / "data/raw/taxonomy/ncbi/nodes.dmp", encoding="utf-8") as f:
        for line in f:
            p = [x.strip() for x in line.split("|")]
            nodes[int(p[0])] = (int(p[1]), p[2])
    cache = {}
    def genus_of(t):
        o = t
        if o in cache: return cache[o]
        seen = set()
        while t in nodes and t not in seen:
            seen.add(t); par, rank = nodes[t]
            if rank == "genus": cache[o] = t; return t
            if par == t: break
            t = par
        cache[o] = 0
        return 0
    rows = []
    for n in [0, 1]:
        cnt, t0 = Counter(), time.time()
        with gzip.open(root / f"data/raw/sample_{n}_reads/reads_mapping.tsv.gz", "rt") as f:
            f.readline()
            for line in f:
                a = line.split("\t", 3)
                if len(a) < 3 or not a[0].endswith("/1"): continue
                cnt[genus_of(int(a[2]))] += 1
        print(f"sample {n} counted in {time.time() - t0:.0f}s", flush=True)
        rows += [dict(sample=n, genus_tax_id=g, fragments=c) for g, c in cnt.items()]
    df = pd.DataFrame(rows)
    ids, names = set(df.genus_tax_id), {}
    with open(root / "data/raw/taxonomy/ncbi/names.dmp", encoding="utf-8") as f:
        for line in f:
            p = [x.strip() for x in line.split("|")]
            if p[3] == "scientific name" and int(p[0]) in ids: names[int(p[0])] = p[1]
    df["genus_name"] = df.genus_tax_id.map(names).fillna("(no genus assigned)")
    df.to_csv(gfile, index=False)

G = pd.read_csv(gfile)
for n, g in G.groupby("sample"):
    print(f"\nSample {n}: {g.fragments.sum():,} paired fragments, "
          f"{(g.genus_tax_id != 0).sum()} genera with a genus assignment")
    print(g[g.genus_tax_id.isin(SEL)][["genus_name", "fragments"]]
          .sort_values("fragments", ascending=False).to_string(index=False))

g0 = G[(G["sample"] == 0) & (G.genus_tax_id != 0)].sort_values("fragments", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
top = g0.head(15).iloc[::-1]
ax[0].barh(top.genus_name, top.fragments,
           color=["tab:orange" if t in SEL else "tab:gray" for t in top.genus_tax_id])
ax[0].set_xlabel("Paired fragments"); ax[0].set_title("Sample 0: top 15 genera (orange = selected)")
sel = G[G.genus_tax_id.isin(SEL)].pivot(index="genus_name", columns="sample", values="fragments")
sel = sel.loc[sel[0].sort_values(ascending=False).index]
x = np.arange(len(sel))
ax[1].bar(x - .2, sel[0], .4, label="Sample 0 (all)"); ax[1].bar(x + .2, sel[1], .4, label="Sample 1 (all)")
ax[1].axhline(5000, color="r", ls="--", label="Balanced set used (5,000 per genus)")
ax[1].set_yscale("log"); ax[1].set_xticks(x); ax[1].set_xticklabels(sel.index, rotation=30, ha="right")
ax[1].set_ylabel("Paired fragments (log)"); ax[1].set_title("Selected genera: available vs used"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(out / "14_dataset_imbalance.png", dpi=200); plt.close(fig)

# ================= B: clean feature-extraction timing =================
COMP = str.maketrans("ACGTN", "TGCAN")
rc = lambda s: s.translate(COMP)[::-1]
def read_seqs(path):
    seqs = []
    with open(path) as f:
        while True:
            h = f.readline()
            if not h: break
            seqs.append(f.readline().strip().upper())
            f.readline(); f.readline()
    return seqs
reads = {s: (read_seqs(root / f"data/processed/fastq/{s}_R1.fastq"),
             read_seqs(root / f"data/processed/fastq/{s}_R2.fastq")) for s in SPLITS}
n_frag = sum(len(reads[s][0]) for s in SPLITS)

rows = []
for k in [4, 5, 6, 7]:
    t0 = time.perf_counter()
    canon = sorted({min("".join(p), rc("".join(p))) for p in product("ACGT", repeat=k)})
    idx = {x: i for i, x in enumerate(canon)}
    mb = 0
    for s in SPLITS:
        r1, r2 = reads[s]
        X = np.zeros((len(r1), len(canon)), dtype=np.float32)
        for n, (a, b) in enumerate(zip(r1, r2)):
            for seq in (a, b):
                for i in range(len(seq) - k + 1):
                    j = idx.get(min(seq[i:i + k], rc(seq[i:i + k])))
                    if j is not None: X[n, j] += 1
        mb += X.nbytes / 1e6
        del X
    sec = time.perf_counter() - t0
    rows.append(dict(k=k, n_features=len(canon), seconds=sec, ms_per_fragment=sec / n_frag * 1000, matrix_MB_all_splits=mb))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(out / "extraction_timing_clean.csv", index=False)

# ================= C: PCA on corrected features =================
ytr = pd.read_csv(root / "data/processed/labels_aligned/train_labels.tsv", sep="\t")["genus_name"].values
classes = sorted(set(ytr)); rng = np.random.default_rng(42)
pick = np.concatenate([rng.choice(np.where(ytr == c)[0], 400, replace=False) for c in classes])
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5)); var = []
for a, k in zip(ax, [4, 6]):
    X = np.load(fd / f"X_train_k{k}.npy"); X = X / np.maximum(X.sum(axis=1, keepdims=True), 1)
    Z = StandardScaler().fit_transform(X); pca = PCA(2, random_state=42).fit(Z); P = pca.transform(Z)
    ev = pca.explained_variance_ratio_; var.append(dict(k=k, pc1=ev[0], pc2=ev[1], total=ev.sum()))
    for i, c in enumerate(classes):
        m = pick[ytr[pick] == c]
        a.scatter(P[m, 0], P[m, 1], s=8, alpha=.6, color=plt.get_cmap("tab10")(i), label=c)
    a.set_xlabel(f"PC1 ({ev[0]:.1%})"); a.set_ylabel(f"PC2 ({ev[1]:.1%})"); a.set_title(f"PCA of canonical k{k} frequencies")
ax[1].legend(fontsize=8, markerscale=2)
fig.tight_layout(); fig.savefig(out / "15_pca_corrected.png", dpi=200); plt.close(fig)
pd.DataFrame(var).to_csv(out / "pca_variance.csv", index=False); print(pd.DataFrame(var).round(4))
print("\nsaved to", out)