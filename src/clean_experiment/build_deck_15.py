"""Builds the project presentation from the figures in results/clean_experiment.
Run:  python src\\clean_experiment\\build_deck.py
Needs: pip install python-pptx pillow
"""
import argparse
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=r"D:\STUDY\sem 7\metagenomic-taxonomy-ml")
args = ap.parse_args()
R = Path(args.root) / "results" / "clean_experiment"
FIG, MEAS, COMP, MULTI = R / "figures", R / "measured", R / "comparison", R / "multi_sample"
OUT = R / "Metagenomic_Taxonomy_Presentation_15slides.pptx"

NAVY, TEAL, ORANGE = RGBColor(0x1F, 0x2A, 0x44), RGBColor(0x1B, 0x99, 0x8B), RGBColor(0xE0, 0x7A, 0x1F)
LIGHT, GREY, WHITE, RED = RGBColor(0xF1, 0xF4, 0xF7), RGBColor(0x5B, 0x65, 0x73), RGBColor(255, 255, 255), RGBColor(0xC0, 0x39, 0x2B)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5
state = {"n": 0}


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, line=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else: s.line.color.rgb = line
    s.shadow.inherit = False
    return s


def text(slide, x, y, w, h, paras, size=16, color=NAVY, bold=False, bullets=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(paras, str): paras = [paras]
    for i, item in enumerate(paras):
        opts = {}
        if isinstance(item, tuple): item, opts = item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(opts.get("space", space))
        r = p.add_run(); r.text = item
        r.font.name = FONT; r.font.size = Pt(opts.get("size", size))
        r.font.bold = opts.get("bold", bold); r.font.color.rgb = opts.get("color", color)
        if bullets and not opts.get("nobullet"):
            pPr = p._p.get_or_add_pPr(); pPr.set("marL", "285750"); pPr.set("indent", "-285750")
            bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
    return tb


def new_slide(title, notes="", dark=False):
    s = prs.slides.add_slide(BLANK); state["n"] += 1
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY if dark else WHITE
    if not dark:
        rect(s, 0, 0, SW, 1.05, NAVY)
        rect(s, 0, 1.05, SW, 0.06, TEAL)
        text(s, 0.55, 0.18, SW - 1.1, 0.8, title, size=28, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 0.55, 7.08, 8, 0.3, "Metagenomic taxonomy classification with k-mers and machine learning",
             size=10, color=GREY)
        text(s, SW - 1.2, 7.08, 0.7, 0.3, str(state["n"]), size=10, color=GREY, align=PP_ALIGN.RIGHT)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def picture(slide, path, x, y, w, h):
    """Insert an image scaled to fit inside the box, centred. Missing file -> visible placeholder."""
    path = Path(path)
    if not path.exists():
        b = rect(slide, x, y, w, h, LIGHT, line=RED)
        text(slide, x + .2, y + h / 2 - .4, w - .4, .8, f"MISSING FIGURE:\n{path.name}", size=14, color=RED,
             align=PP_ALIGN.CENTER)
        print("WARNING missing:", path)
        return
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih); pw, ph = iw * sc, ih * sc
    slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def table(slide, rows, x, y, w, colw, size=13, rowh=0.38, hl_row=None):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = ""; c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.08)
            p = c.text_frame.paragraphs[0]; r = p.add_run(); r.text = str(val)
            r.font.name = FONT; r.font.size = Pt(size)
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = TEAL; r.font.bold = True; r.font.color.rgb = WHITE
            else:
                c.fill.fore_color.rgb = RGBColor(0xDD, 0xF1, 0xEE) if i == hl_row else (LIGHT if i % 2 else WHITE)
                r.font.color.rgb = NAVY; r.font.bold = (i == hl_row)
    return t


def takeaway_box(slide, x, y, w, h, head, lines, size=15):
    rect(slide, x, y, w, h, LIGHT)
    rect(slide, x, y, 0.07, h, TEAL)
    text(slide, x + .25, y + .12, w - .4, .45, head, size=17, bold=True, color=TEAL)
    text(slide, x + .25, y + .62, w - .4, h - .7, lines, size=size, bullets=True)


def figure_slide(title, img, head, lines, notes="", img_w=8.1, size=17):
    s = new_slide(title, notes)
    picture(s, img, 0.45, 1.35, img_w, 5.6)
    takeaway_box(s, 0.45 + img_w + .25, 1.45, SW - img_w - 1.15, 5.4, head, lines, size=size)
    return s



def two_fig(title, img1, img2, lines, notes="", size=16, h=4.1):
    s = new_slide(title, notes)
    picture(s, img1, 0.4, 1.3, 6.3, h); picture(s, img2, 6.65, 1.3, 6.3, h)
    text(s, 0.6, 1.3 + h + 0.1, 12.2, 7.0 - (1.3 + h + 0.1), lines, size=size, bullets=True, space=5)
    return s

# 1 TITLE
s = new_slide("", dark=True)
rect(s, 0, 3.05, SW, 0.06, TEAL)
text(s, 0.9, 1.0, 11.5, 2.0, "Machine Learning-Based Taxonomic Classification of Metagenomic DNA Fragments",
     size=38, color=WHITE, bold=True, anchor=MSO_ANCHOR.BOTTOM)
text(s, 0.9, 3.3, 11.5, 1.2, "k-mer distributions, model comparison and computational efficiency on the CAMI III human gut dataset",
     size=22, color=RGBColor(0xBF, 0xD8, 0xD5))
text(s, 0.9, 5.6, 11.5, 1.0, ["Presented by: <your name>", "Guide: <guide's name>   |   <department, institution>"], size=16, color=WHITE)
s.notes_slide.notes_text_frame.text = "Fill in your name, guide and institution. One line: genus classification of short DNA reads from k-mer composition with classical ML, measuring accuracy, time and memory."

# 2 INTRO + BASE PAPER
s = new_slide("Introduction and base paper",
    "Reads must be assigned to taxa. Alignment is accurate but heavy; k-mer vectors are cheap. Base paper (as described in the proposal): k-mer ML for low-cost taxonomy. We did not reproduce the BERTax / MMseqs2 comparison.")
text(s, 0.5, 1.4, 5.6, 5.5, [
    "Metagenomic reads from mixed microbes must each be assigned a taxon (here: genus).",
    "Alignment tools are accurate but compute- and memory-heavy.",
    "k-mer composition makes each read a fixed-length vector, so standard ML applies.",
    "Question: how accurate, fast and memory-hungry is this, and when does it fail?",
    "Task: paired-end 2 x 150 bp reads, 6 genera, random baseline 16.7%.",
], size=17, bullets=True, space=10)
table(s, [["", "Base paper", "This project"],
          ["Data", "Several benchmark datasets", "CAMI III human gut (Samples 0-5)"],
          ["Models", "Subspace KNN, bagged trees, NN", "8 models: NB, LR, SVM, RF, HGB, KNN, MLP, CNN"],
          ["Ranks", "Superkingdom, phylum, genus", "Genus (6 genera)"],
          ["Focus", "Resource-efficient classification", "k, read length, model, time, memory, generalisation"],
          ["vs MMseqs2 / BERTax", "Compared", "Not done (future work)"]],
      6.3, 1.5, 6.6, [1.4, 2.3, 2.9], size=12, rowh=0.8)

# 3 OBJECTIVES
s = new_slide("Objectives and what was delivered",
    "Core objectives are met. Remaining CAMI samples 6-19, MMseqs2/BERTax and public metagenomes are future work.")
table(s, [["Objective", "Status"],
          ["Reproducible pipeline: FASTQ + CAMI mapping -> genus labels -> k-mers -> models", "Done"],
          ["k-mer distributions as features; compare k = 4 to 7", "Done"],
          ["Compare multiple ML algorithms (8 models)", "Done"],
          ["Measure feature-extraction, training, prediction time (and memory)", "Done (memory: classical models)"],
          ["Genus-level test prediction; accuracy and macro-F1", "Done"],
          ["Visualise performance and computational efficiency", "Done"],
          ["Extend pipeline to other CAMI III samples", "Partial: Samples 1-5 used (6-19 not)"],
          ["Compare with alignment tools; public metagenomes", "Not done (future work)"]],
      0.6, 1.5, 12.1, [8.2, 3.9], size=14, rowh=0.58)

# 4 DATASET + BALANCED BENCHMARK
s = new_slide("Dataset and balanced benchmark",
    "Each CAMI sample has about 16.6M fragments and is very imbalanced. We built a balanced six-genus benchmark from Sample 0 (about 0.18 percent of its fragments) and used Samples 1-5 as extra data.")
text(s, 0.5, 1.4, 5.0, 3.0, [
    "CAMI III toy human gut: simulated reads, gold-standard read-to-genome labels.",
    "Sample 0: 16.6 M fragments, 157 genera; Sample 1: 16.6 M, 163 genera.",
    "Both very imbalanced (Sample 0: Faecalibacterium 1.91 M vs Salmonella 118 k).",
    "Label chain: read -> mapping -> NCBI taxonomy -> genus.",
], size=14, bullets=True, space=6)
table(s, [["Set", "Per genus", "Total"], ["Sample 0 train", "3,500", "21,000"], ["Sample 0 validation", "750", "4,500"],
          ["Sample 0 test", "750", "4,500"], ["Samples 1-5 (extra)", "750-1,500", "4,500-9,000 each"]],
      0.5, 4.5, 5.0, [2.3, 1.1, 1.6], size=12, rowh=0.46)
picture(s, MEAS / "14_dataset_imbalance.png", 5.6, 1.4, 7.3, 5.5)

# 5 METHODOLOGY + SPLIT
s = new_slide("Methodology and data split",
    "Eight steps. Key control: choices on validation only; test reported once. Three setups: random split in Sample 0 (known genomes), whole-genome holdout, and testing across samples.")
steps = ["CAMI reads + read-to-genome mapping", "NCBI taxonomy -> genus label", "Balanced sampling (5,000 / genus)",
         "Paired FASTQ, labels in FASTQ order", "Canonical k-mer counts (R1 + R2)", "TF-IDF / frequency features",
         "Train 8 ML models", "Select on validation, report on test"]
bw, bh, gx = 2.65, 1.2, 0.5
for i, st in enumerate(steps):
    row, col = divmod(i, 4); x = 0.65 + col * (bw + gx); y = 1.4 + row * 1.55
    rect(s, x, y, bw, bh, NAVY if row == 0 else TEAL, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + .1, y + .05, .5, .35, str(i + 1), size=14, bold=True, color=ORANGE if row == 0 else WHITE)
    text(s, x + .1, y + .3, bw - .2, bh - .35, st, size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if col < 3: rect(s, x + bw + .06, y + bh / 2 - .15, gx - .12, .3, ORANGE, MSO_SHAPE.RIGHT_ARROW)
table(s, [["Evaluation", "How the data is split", "Question answered"],
          ["Random split (Sample 0)", "70/15/15 by fragment; same genomes in all parts", "Known-genome accuracy"],
          ["Whole-genome holdout", "5-fold CV grouped by genome ID", "Unseen-genome accuracy (harshest)"],
          ["Across samples", "Train Sample 0, test Samples 1-5; also train S0+S2+S4", "Transfer to new samples; effect of more data"]],
      0.65, 4.5, 12.0, [3.0, 5.2, 3.8], size=13, rowh=0.5)
text(s, 0.65, 6.85, 12, 0.3, "Metrics: accuracy, macro-F1, extraction / training / prediction time, peak memory", size=12, color=GREY)

# 6 K-MER FEATURES
s = new_slide("k-mer features and extraction cost",
    "A k-mer is a DNA substring of length k. Canonical = min(kmer, reverse complement). R1 and R2 counts are summed so one row = one fragment. Extraction time barely depends on k; memory and dimensionality do.")
text(s, 0.5, 1.4, 4.8, 2.2, [
    "k-mer = substring of length k; canonical form merges both strands.",
    "R1 + R2 counts summed: one row per paired fragment.",
    "Raw counts (NB), TF-IDF (LR, SVM, KNN), frequencies (RF, HGB, MLP).",
], size=14, bullets=True, space=6)
table(s, [["k", "Features", "Matrix (30k)", "Extraction"], ["4", "136", "16 MB", "7.3 s"], ["5", "512", "61 MB", "7.8 s"],
          ["6", "2,080", "250 MB", "8.1 s"], ["7", "8,192", "983 MB", "8.4 s"]],
      0.5, 3.5, 4.8, [0.6, 1.2, 1.5, 1.5], size=13, rowh=0.5, hl_row=3)
text(s, 0.5, 6.2, 4.8, 0.6, "About 0.27 ms per fragment; larger k costs memory, not time.", size=13, color=GREY)
picture(s, FIG / "F06_extraction_time.png", 5.5, 1.4, 7.4, 5.5)

# 7 GC CHECK + PCA
s = new_slide("Data validation: GC content and PCA",
    "Early runs gave 18-23% because reads and labels were in different orders. A GC-per-genus check exposed it; after joining by read ID GC spreads 0.29-0.56. PCA shows PC1 follows GC; two components hold little variance, so it is not a separability measure.")
table(s, [["Genus", "Mean GC"], ["Clostridioides", "0.286"], ["Clostridium", "0.347"], ["Streptococcus", "0.392"],
          ["Bacteroides", "0.433"], ["Salmonella", "0.519"], ["Faecalibacterium", "0.563"]],
      0.5, 1.4, 3.6, [2.3, 1.3], size=13, rowh=0.45)
text(s, 0.5, 4.7, 4.3, 2.3, [
    "Bug: labels were scrambled (18-23% accuracy).",
    "Fix: join labels by read ID; same model went 23% -> 76%.",
    "PCA: PC1 = GC gradient; k4 2-PC variance 22.8%, k6 3.7%.",
], size=13, bullets=True, space=5)
picture(s, MEAS / "15_pca_corrected.png", 4.9, 1.4, 8.1, 5.5)

# 8 MODELS + TRAINING PROTOCOL
s = new_slide("Models and how they were trained",
    "Train fits parameters; validation picks k and hyperparameters; test is reported once. TF-IDF fit on train only. Neural models use early stopping and several seeds. Multi-sample run reused settings chosen on Sample 0 validation.")
table(s, [["Model", "Input", "Searched on validation"],
          ["Naive Bayes", "Counts", "alpha"], ["Logistic Regression", "TF-IDF", "C in {1, 10, 100}"],
          ["Linear SVM", "TF-IDF", "C in {0.1, 1, 10}"], ["Random Forest", "Frequency", "300 trees; k4, k6"],
          ["HistGradientBoosting", "Frequency", "200 iterations; k4, k5"], ["KNN", "TF-IDF", "n = 15; k4, k6"],
          ["MLP (256, 128)", "Frequency", "early stopping; k4-k6"], ["CNN", "One-hot reads", "early stopping"]],
      0.5, 1.4, 7.4, [2.6, 1.9, 2.9], size=12, rowh=0.48)
takeaway_box(s, 8.2, 1.4, 4.7, 5.4, "Training protocol", [
    "Train (21,000): fit models.",
    "Validation (4,500): choose k and settings.",
    "Test (4,500 + other samples): report once.",
    "TF-IDF fit on train only; no duplicate fragments across splits.",
    "MLP 5 seeds, CNN 3 seeds.",
], size=14)

# 9 LEADERBOARD
figure_slide("Which model performs best?", FIG / "F01_model_leaderboard.png", "Takeaways", [
    "Best on validation: Logistic Regression k6: 79.96% accuracy, 0.7988 macro-F1.",
    "MLP, HistGradientBoosting and Linear SVM within about 0.01: comparable.",
    "Random Forest, KNN, Naive Bayes, CNN trail (0.68 to 0.73).",
    "CNN overfits: 489k parameters, train 0.88-0.94 vs validation 0.67-0.72.",
], notes="Bars sorted by validation macro-F1. Differences among the top four are within noise. Backup: confusion matrices in comparison/07_confusion_winner.png.", size=16)

# 10 K + PER CLASS
two_fig("Effect of k and per-class performance", FIG / "F02_k_effect.png", FIG / "F05_per_class_f1.png", [
    "Accuracy rises to k6 (2,080 features) and plateaus at k7; KNN and RF get worse at higher k.",
    "Salmonella and Faecalibacterium easiest (F1 about 0.90); Clostridium hardest (about 0.64), confused with Clostridioides and Bacteroides.",
    "RF and KNN were run at k4 and k6 only; HGB at k4 and k5.",
], notes="Per-class numbers quoted are MLP k6, 5 seeds.")

# 11 EFFICIENCY + MEMORY
two_fig("Computational efficiency: time and memory", FIG / "F03_efficiency_train.png", FIG / "F12_memory.png", [
    "Logistic Regression trains in 8 s (k6); MLP 175 s and CNN 99 s with no accuracy gain.",
    "Linear models predict 4,500 fragments in under 0.1 s; KNN needs 2.5-5.8 s and peaks near 1.1 GB.",
    "Peak traced memory (tracemalloc): about 311 MB for LR/SVM at k6. MLP and CNN memory not measured.",
], notes="Timings are wall-clock on one CPU machine; RF and KNN use all cores. Prediction-time scatter is F04_efficiency_predict.png (backup).")

# 12 READ LENGTH + LEARNING CURVE
two_fig("Read length and amount of training data", FIG / "F08_read_length_f1.png", FIG / "F10_learning_curve.png", [
    "Longer reads help: LR macro-F1 0.639 (50 bp), 0.707 (75), 0.756 (100), 0.799 (150). Shorter reads are truncated 150 bp reads.",
    "More fragments help with diminishing returns (LR 0.740 at 2,100 -> 0.799 at 21,000); Naive Bayes is flat.",
], notes="Backups: F09_read_length_time.png and F11_learning_time.png.")

# 13 GENERALISATION
two_fig("Generalisation: known genomes, whole-genome holdout, new samples", FIG / "F07_known_vs_unseen.png",
        MULTI / "16_multi_sample_bars.png", [
    "Known genomes (random split): about 80%. Whole genomes held out inside Sample 0 (grouped CV): LR 62.3%, SVM 59.0%.",
    "Train on Sample 0 only, test on Samples 2-5 (new genome IDs, mostly related lineages): LR 79.0 / 79.3 / 73.2 / 78.7%.",
    "GC content alone: 46% known, 21% unseen. Clostridioides and Clostridium fail when whole genomes are held out.",
], notes="Do not call Samples 2-5 novel taxa: 75-83 percent of their fragments belong to ASV groups already in Sample 0 (ASV-prefix meaning is inferred). Right panel: Logistic Regression, S0-only vs S0+S2+S4 training.", size=15)

# 14 MORE SAMPLES
s = new_slide("Does training on more samples help?",
    "Settings fixed from Sample 0 validation, one seed, so about 0.5-point gains are not conclusive. Samples 3 and 5 share about 16 of 20 genomes, so both were kept out of training. Sample 4 looks different (73%).")
table(s, [["Test set (trained on Sample 0 only, LR)", "Accuracy", "Macro-F1"],
          ["Sample 0 test", "79.96%", "0.799"], ["Sample 1", "79.89%", "0.798"], ["Sample 2", "79.00%", "0.780"],
          ["Sample 3", "79.26%", "0.792"], ["Sample 4", "73.21%", "0.713"], ["Sample 5", "78.72%", "0.789"]],
      0.5, 1.4, 6.0, [3.4, 1.3, 1.3], size=13, rowh=0.45)
text(s, 0.5, 4.75, 6.0, 2.2, [
    "Train on Samples 0 + 2 + 4: about +0.5 points on Samples 1, 3, 5 (e.g. Sample 3: 79.3% -> 79.7%).",
    "Curve on Samples 3+5: adding Sample 2 helped (0.790 -> 0.808), adding Sample 4 did not (0.795).",
    "Lineage coverage matters more than fragment count.",
], size=14, bullets=True, space=5)
picture(s, MULTI / "17_multi_sample_curve.png", 6.7, 1.4, 6.3, 5.5)

# 15 CONCLUSIONS + LIMITATIONS
s = new_slide("Conclusions, limitations and future work",
    "Answer each question honestly; competing with alignment tools was not tested. State that this is a benchmark study, not a new method.")
table(s, [["Question", "Answer"],
          ["Best k-mer size?", "k6 (2,080 features); k7 adds nothing"],
          ["Best read length?", "150 bp, the longest tested (0.799 vs 0.639 at 50 bp)"],
          ["Best algorithm?", "LR, MLP, SVM, HGB comparable (~0.79-0.80); LR cheapest (8 s, ~311 MB)"],
          ["Does it generalise?", "Known genomes ~80%; new samples 73-79%; whole genomes held out 59-62%"]],
      0.5, 1.35, 12.3, [3.0, 9.3], size=13, rowh=0.5)
takeaway_box(s, 0.5, 4.05, 6.0, 2.9, "Limitations", [
    "Simulated reads; 6 genera; Samples 0-5 only.",
    "Random split shares genomes (known-genome number).",
    "One seed for most runs; settings tuned on Sample 0.",
    "Read length by truncation; MLP/CNN memory not measured.",
], size=13)
takeaway_box(s, 6.8, 4.05, 6.0, 2.9, "Future work", [
    "Samples 6-19; more genomes per genus.",
    "Compare with MMseqs2 / BERTax; add XGBoost.",
    "Public real metagenomes; longer reads.",
    "Test MLP and CNN on whole-genome holdout.",
], size=13)

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
