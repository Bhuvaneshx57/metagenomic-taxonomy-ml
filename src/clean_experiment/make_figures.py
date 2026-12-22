from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
R = root / "results/clean_experiment"
O = R / "figures"; O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})

A = pd.read_csv(R / "comparison/all_results.csv"); A["k"] = A["k"].astype(str)
models = sorted(A.model.unique())
COL = {m: plt.get_cmap("tab10")(i) for i, m in enumerate(models)}
best = A.loc[A.groupby("model")["val_macro_f1"].idxmax()].sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
lab = lambda r: f"{r.model} (k{r.k})" if r.k != "raw" else f"{r.model} (raw reads)"
class_cols = [c for c in A.columns if c.startswith("f1_")]

def p_leader(ax):
    b = best.iloc[::-1]; y = np.arange(len(b))
    ax.barh(y + .2, b.test_acc, .4, label="Accuracy", color="#4c78a8")
    ax.barh(y - .2, b.test_macro_f1, .4, label="Macro-F1", color="#f58518")
    for i, (a, f) in enumerate(zip(b.test_acc, b.test_macro_f1)):
        ax.text(a + .005, i + .2, f"{a:.3f}", va="center", fontsize=8)
        ax.text(f + .005, i - .2, f"{f:.3f}", va="center", fontsize=8)
    ax.axvline(1 / 6, color="r", ls="--", label="Random (0.167)")
    ax.set_yticks(y); ax.set_yticklabels([lab(r) for r in b.itertuples()])
    ax.set_xlim(0, 1); ax.set_title("Test performance (best k per model, chosen on validation)")
    ax.legend(loc="lower right", fontsize=8)

def p_k(ax):
    for m, g in A[A.k != "raw"].groupby("model"):
        g = g.assign(k=g.k.astype(int)).sort_values("k")
        ax.plot(g.k, g.val_macro_f1, marker="o", label=m, color=COL[m])
    ax.set_xticks([4, 5, 6, 7]); ax.set_xlabel("k-mer size k"); ax.set_ylabel("Validation macro-F1")
    ax.set_title("Effect of k-mer size"); ax.legend(fontsize=8)

def scatter_cost(ax, col, floor, xlabel, title):
    for m, g in A.groupby("model"):
        ax.scatter(np.maximum(g[col], floor), g.test_macro_f1, s=55, color=COL[m], label=m)
        for r in g.itertuples():
            ax.annotate("" if r.k == "raw" else f"k{r.k}", (max(getattr(r, col), floor), r.test_macro_f1),
                        fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("Test macro-F1"); ax.set_title(title)
    ax.legend(fontsize=7)
p_eff_train = lambda ax: scatter_cost(ax, "train_s", .01, "Training time (s, log)", "Accuracy vs training cost")
p_eff_pred = lambda ax: scatter_cost(ax, "predict_s", .001, "Prediction time, 4,500 fragments (s, log)", "Accuracy vs prediction cost")

def p_heat(ax):
    H = best[class_cols].values
    im = ax.imshow(H, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_cols))); ax.set_xticklabels([c[3:] for c in class_cols], rotation=30, ha="right")
    ax.set_yticks(range(len(best))); ax.set_yticklabels([lab(r) for r in best.itertuples()])
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.grid(False); ax.set_title("Per-class test F1"); ax.figure.colorbar(im, ax=ax, fraction=.04)

def p_extract(ax):
    M = pd.read_csv(R / "measured/extraction_timing_clean.csv")
    ax.bar(M.k.astype(str), M.seconds, color="#59a14f")
    for i, r in enumerate(M.itertuples()):
        ax.text(i, r.seconds, f"{r.seconds:.1f}s\n{r.ms_per_fragment:.2f} ms/frag", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("k"); ax.set_ylabel("Extraction time, 30,000 fragments (s)")
    ax2 = ax.twinx(); ax2.plot(M.k.astype(str), M.n_features, "o-", color="tab:red"); ax2.set_yscale("log")
    ax2.set_ylabel("Canonical features (log)", color="tab:red"); ax2.grid(False)
    ax.set_title("Feature extraction: time and dimensionality")

def p_unseen(ax):
    K = pd.read_csv(R / "extended/known_vs_unseen_genomes.csv"); x = np.arange(len(K))
    ax.bar(x - .2, K.random_split_f1, .4, label="Known genomes (random split)")
    ax.bar(x + .2, K.genome_heldout_f1, .4, label="Unseen genomes (grouped CV)")
    ax.axhline(1 / 6, color="r", ls="--", label="Random")
    ax.set_xticks(x); ax.set_xticklabels([m.replace(" (", "\n(").replace(" ", "\n", 1) for m in K.model], fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1"); ax.set_title("Known vs unseen genomes (k6)"); ax.legend(fontsize=8)

RL = pd.read_csv(R / "extended/read_length.csv")
def p_rl_f1(ax):
    for m, g in RL.groupby("model"): ax.plot(g.read_length, g.test_f1, marker="o", label=m)
    ax.set_xlabel("Read length per mate (bp, truncated)"); ax.set_ylabel("Test macro-F1")
    ax.set_title("Effect of read length (k6)"); ax.legend(fontsize=8)
def p_rl_time(ax):
    g = RL.drop_duplicates("read_length"); ax.plot(g.read_length, g.extract_s_30k, marker="o", color="tab:green")
    ax.set_xlabel("Read length per mate (bp)"); ax.set_ylabel("Extraction time, 30,000 fragments (s)")
    ax.set_title("Extraction time vs read length")

LC = pd.read_csv(R / "extended/learning_curve_fixed.csv")
def p_lc_f1(ax):
    for m, g in LC.groupby("model"): ax.plot(g.n_train, g.test_f1, marker="o", label=m)
    ax.set_xlabel("Training fragments"); ax.set_ylabel("Test macro-F1"); ax.set_title("Learning curve (k6)"); ax.legend(fontsize=8)
def p_lc_time(ax):
    for m, g in LC.groupby("model"): ax.plot(g.n_train, g.train_s, marker="o", label=m)
    ax.set_yscale("log"); ax.set_xlabel("Training fragments"); ax.set_ylabel("Training time (s, log)")
    ax.set_title("Training time vs data size"); ax.legend(fontsize=8)

def p_mem(ax):
    M = pd.read_csv(R / "extended/memory.csv"); x = np.arange(len(M))
    ax.bar(x - .2, M.fit_peak_MB, .4, label="Training peak"); ax.bar(x + .2, M.predict_peak_MB, .4, label="Prediction peak")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{r.model}\n(k{r.k})" for r in M.itertuples()], fontsize=8)
    ax.set_ylabel("Peak traced memory (MB, log)"); ax.set_title("Memory (Python/NumPy allocations)"); ax.legend(fontsize=8)

def p_cross(ax):
    C = pd.read_csv(R / "cross_sample/cross_sample_results.csv"); x = np.arange(len(C))
    ax.bar(x - .2, C.s0_test_f1, .4, label="Sample 0 test"); ax.bar(x + .2, C.s1_f1, .4, label="Sample 1 (unseen sample)")
    for i, r in enumerate(C.itertuples()): ax.text(i + .2, r.s1_f1 + .01, f"{r.s1_f1:.3f}", ha="center", fontsize=8)
    ax.axhline(1 / 6, color="r", ls="--", label="Random")
    ax.set_xticks(x); ax.set_xticklabels(C.model); ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1")
    ax.set_title("Train on Sample 0, test on Sample 1 (k6)"); ax.legend(fontsize=8)

PANELS = {"F01_model_leaderboard": (p_leader, (10, 5.5)), "F02_k_effect": (p_k, (7.5, 5)),
          "F03_efficiency_train": (p_eff_train, (8, 5.5)), "F04_efficiency_predict": (p_eff_pred, (8, 5.5)),
          "F05_per_class_f1": (p_heat, (9, 5.5)), "F06_extraction_time": (p_extract, (7.5, 5)),
          "F07_known_vs_unseen": (p_unseen, (9, 5.5)), "F08_read_length_f1": (p_rl_f1, (7, 5)),
          "F09_read_length_time": (p_rl_time, (7, 5)), "F10_learning_curve": (p_lc_f1, (7, 5)),
          "F11_learning_time": (p_lc_time, (7, 5)), "F12_memory": (p_mem, (9, 5)),
          "F13_cross_sample": (p_cross, (7.5, 5))}
for name, (fn, size) in PANELS.items():
    try:
        fig, ax = plt.subplots(figsize=size); fn(ax); fig.tight_layout()
        fig.savefig(O / f"{name}.png", dpi=200); plt.close(fig); print("ok  ", name)
    except Exception as e:
        plt.close("all"); print("SKIP", name, "->", repr(e))

try:
    fig, axs = plt.subplots(2, 2, figsize=(17, 10.5))
    for a, fn in zip(axs.ravel(), [p_leader, p_k, p_unseen, p_cross]): fn(a)
    fig.suptitle("Metagenomic genus classification: summary", fontsize=14)
    fig.tight_layout(); fig.savefig(O / "F00_dashboard.png", dpi=200); plt.close(fig); print("ok   F00_dashboard")
except Exception as e:
    print("SKIP dashboard ->", repr(e))
print("\nfigures saved to", O)