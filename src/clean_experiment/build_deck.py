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
FIG, MEAS, COMP, CROSS = R / "figures", R / "measured", R / "comparison", R / "cross_sample"
OUT = R / "Metagenomic_Taxonomy_Presentation.pptx"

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


# ======================= 1. TITLE =======================
s = new_slide("", dark=True)
rect(s, 0, 3.05, SW, 0.06, TEAL)
text(s, 0.9, 1.0, 11.5, 2.0, "Machine Learning-Based Taxonomic Classification of Metagenomic DNA Fragments",
     size=38, color=WHITE, bold=True, anchor=MSO_ANCHOR.BOTTOM)
text(s, 0.9, 3.3, 11.5, 1.2, "k-mer distributions, model comparison and computational efficiency on the CAMI III human gut dataset",
     size=22, color=RGBColor(0xBF, 0xD8, 0xD5))
text(s, 0.9, 5.6, 11.5, 1.0, ["Presented by: <your name>", "Guide: <guide's name>   |   <department, institution>"],
     size=16, color=WHITE)
s.notes_slide.notes_text_frame.text = ("Fill in your name, guide and institution on this slide. One-line summary: we classify the genus of "
                                       "short DNA reads using only k-mer composition and classical machine learning, and measure accuracy, time and memory.")

# ======================= 2. INTRODUCTION =======================
s = new_slide("Introduction: why classify reads by k-mers?",
              "Metagenomic samples contain DNA from many organisms mixed together. Each short read must be assigned to a taxon. "
              "Alignment-based tools are accurate but expensive. A k-mer vector is cheap to compute, so we ask how far ML on k-mer composition can go.")
text(s, 0.6, 1.5, 7.6, 5.3, [
    "Metagenomic sequencing produces millions of short DNA reads from mixed microbial communities.",
    "Each read must be assigned to a taxon (here: its genus).",
    "Alignment-based tools search large reference databases: accurate, but compute- and memory-heavy.",
    "k-mer composition turns every read into a fixed-length numeric vector, so standard ML classifiers apply directly.",
    "Our question: how accurate, how fast and how memory-hungry is genus classification from k-mers, and when does it fail?",
], size=19, bullets=True, space=12)
rect(s, 8.7, 1.6, 4.1, 4.9, LIGHT); rect(s, 8.7, 1.6, 4.1, 0.07, TEAL)
text(s, 8.95, 1.8, 3.7, 0.5, "The task in one box", size=18, bold=True, color=TEAL)
text(s, 8.95, 2.4, 3.7, 4.0, ["Input: a paired-end read (2 x 150 bp)", "Output: one of 6 genera",
                              "Classes: Bacteroides, Clostridioides, Clostridium, Faecalibacterium, Salmonella, Streptococcus",
                              "Random guessing = 16.7%"], size=15, bullets=True)

# ======================= 3. BASE PAPER =======================
s = new_slide("Base paper and how this project relates to it",
              "Base paper: 'Resource saving taxonomy classification with k-mer distributions and machine learning'. It shows k-mer ML can "
              "classify taxa at low computational cost. We apply the same idea to CAMI III and add a study of k-mer size, read length and "
              "models. We did NOT reproduce the BERTax / MMseqs2 comparison; that is future work.")
text(s, 0.6, 1.3, 12, 0.6, "Resource-saving taxonomy classification with k-mer distributions and machine learning: k-mer ML can classify taxa at a much lower computational cost.",
     size=15, color=GREY)
table(s, [["", "Base paper", "This project"],
          ["Datasets", "Multiple benchmark datasets", "CAMI III toy human gut (Samples 0 and 1)"],
          ["Models", "Subspace KNN, bagged trees, neural networks", "NB, Logistic Regression, Linear SVM, Random Forest, HistGradientBoosting, KNN, MLP, CNN"],
          ["Ranks", "Superkingdom, phylum, genus", "Genus level (6 genera)"],
          ["Focus", "Resource-efficient classification", "k-mer size, read length, model choice, time and memory"],
          ["Reference tools", "Compared with BERTax and MMseqs2", "Not compared (future work)"]],
      0.6, 2.2, 12.1, [2.2, 4.4, 5.5], size=14, rowh=0.72)
text(s, 0.6, 6.6, 12, 0.5, "We apply the same idea on a different dataset and add a leakage-aware evaluation (known vs unseen genomes).",
     size=15, color=TEAL, bold=True)

# ======================= 4. OBJECTIVES =======================
s = new_slide("Objectives and what was delivered",
              "Be explicit: the core objectives are met. Extension to all remaining samples, MMseqs2/BERTax comparison and public metagenomes were not done.")
table(s, [["Objective", "Status"],
          ["Reproducible ML pipeline from FASTQ and ground-truth mapping to genus predictions", "Done"],
          ["k-mer distributions as numeric features; analyse different k (4 to 7)", "Done"],
          ["Compare multiple ML algorithms (8 models)", "Done"],
          ["Measure feature-extraction, training and prediction time (and memory)", "Done (memory: classical models)"],
          ["Genus-level test prediction; accuracy and macro-F1", "Done"],
          ["Visualise performance and computational efficiency", "Done"],
          ["Extend preprocessing and k-mer pipeline to remaining CAMI III samples", "Partial: Sample 1 evaluated"],
          ["Compare with alignment-based tools; public real metagenomes", "Not done (future work)"]],
      0.6, 1.5, 12.1, [8.4, 3.7], size=14, rowh=0.58)

# ======================= 5. DATASET =======================
s = new_slide("Dataset: CAMI III toy human gut",
              "CAMI III provides simulated gut metagenomes with ground-truth read-to-genome mapping. Both samples are huge and extremely "
              "imbalanced, which is why we built a balanced six-genus benchmark.")
text(s, 0.5, 1.4, 4.9, 5.5, [
    "Simulated human gut communities with gold-standard labels (CAMI III; 20 samples, we used 2).",
    "Illumina paired-end reads, 150 bp per mate.",
    "Sample 0: 16,633,513 paired fragments, 157 genera.",
    "Sample 1: 16,633,340 paired fragments, 163 genera.",
    "Very imbalanced: in Sample 0, Faecalibacterium has 1.91 M fragments but Salmonella only 118 k.",
    "Label chain: read ID -> mapping (genome, TaxID) -> NCBI taxonomy -> genus.",
], size=15, bullets=True, space=9)
picture(s, MEAS / "14_dataset_imbalance.png", 5.5, 1.4, 7.4, 5.5)

# ======================= 6. BALANCED BENCHMARK =======================
s = new_slide("Balanced benchmark and data splits",
              "We built a controlled benchmark: six abundant genera, 5,000 fragments each, split 70/15/15. Sample 1 is used only as an external test set. "
              "About 0.18 percent of Sample 0 fragments were used, on purpose.")
table(s, [["Set", "Per genus", "Total fragments", "Used for"],
          ["Sample 0 train", "3,500", "21,000", "Fit models"],
          ["Sample 0 validation", "750", "4,500", "Choose k and hyperparameters"],
          ["Sample 0 test", "750", "4,500", "Report known-genome result"],
          ["Sample 1 (external)", "750", "4,500", "Test only, no retraining"]],
      0.6, 1.5, 7.3, [2.6, 1.3, 1.6, 1.8], size=14, rowh=0.55)
text(s, 0.6, 4.5, 7.3, 2.4, [
    "Six genera chosen by abundance; 5,000 fragments per genus drawn uniformly (seed 42).",
    "Split is random by fragment, balanced per genus (70/15/15).",
    "Only about 0.18% of Sample 0 fragments were used: a deliberate balanced subsample.",
], size=15, bullets=True)
takeaway_box(s, 8.3, 1.5, 4.5, 5.2, "Why balance?", [
    "Training on raw Sample 0 would mostly teach the model the dominant genera.",
    "Balanced classes make accuracy and macro-F1 interpretable.",
    "Salmonella (~118 k fragments) caps a balanced design.",
    "Learning curve later shows diminishing returns from more data.",
], size=15)

# ======================= 7. METHODOLOGY =======================
s = new_slide("Methodology pipeline",
              "Walk through the eight steps left to right, top row then bottom row. The key control: all choices are made on validation data; "
              "the test sets are touched only for reporting.")
steps = ["CAMI III reads + read-to-genome mapping", "NCBI taxonomy -> genus label", "Balanced sampling (5,000 / genus)",
         "Paired FASTQ extraction, labels in FASTQ order", "Canonical k-mer counts (R1 + R2 combined)",
         "TF-IDF / frequency features", "Train 8 ML models", "Select on validation, report on test"]
bw, bh, gx = 2.65, 1.55, 0.5
for i, st in enumerate(steps):
    row, col = divmod(i, 4)
    x = 0.65 + col * (bw + gx); y = 1.7 + row * 2.4
    b = rect(s, x, y, bw, bh, NAVY if row == 0 else TEAL, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + .1, y + .08, .5, .4, str(i + 1), size=16, bold=True, color=ORANGE if row == 0 else WHITE)
    text(s, x + .1, y + .4, bw - .2, bh - .45, st, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    if col < 3:
        a = rect(s, x + bw + .06, y + bh / 2 - .17, gx - .12, .34, ORANGE, MSO_SHAPE.RIGHT_ARROW)
text(s, 0.65, 6.25, 12, 0.6, "Metrics: accuracy and macro-F1 | prediction and training time | feature-extraction time | peak memory",
     size=16, color=GREY, bold=True)

# ======================= 8. K-MER REPRESENTATION =======================
s = new_slide("k-mer representation",
              "A k-mer is a DNA substring of length k. We count every canonical k-mer in R1 and R2, so one paired fragment becomes one row. "
              "Canonical means a k-mer and its reverse complement are merged, which roughly halves the number of features.")
text(s, 0.6, 1.5, 6.2, 5.3, [
    "k-mer = DNA substring of length k.",
    "Canonical form: min(kmer, reverse complement), so both strands map to one feature.",
    "R1 and R2 counts are summed: one row per paired fragment.",
    "k-mers containing N are skipped.",
    "Features: raw counts (Naive Bayes), TF-IDF (LR, SVM, KNN), normalised frequency (RF, HGB, MLP).",
    "TF-IDF is fit on the training set only.",
], size=17, bullets=True, space=10)
table(s, [["k", "Canonical features", "Matrix, 30k fragments"],
          ["4", "136", "16 MB"], ["5", "512", "61 MB"], ["6", "2,080", "250 MB"], ["7", "8,192", "983 MB"]],
      7.2, 1.7, 5.6, [1.0, 2.3, 2.3], size=16, rowh=0.6, hl_row=3)
text(s, 7.2, 5.0, 5.6, 1.5, "Larger k grows the feature space about 4x per step, which costs memory and training time.",
     size=15, color=GREY)

# ======================= 9. EXTRACTION TIME =======================
figure_slide("Feature-extraction cost", FIG / "F06_extraction_time.png", "What it shows", [
    "Extraction takes about 7 to 8 s for 30,000 fragments (0.24 to 0.28 ms per fragment) for every k.",
    "Time barely grows with k: each read is scanned once.",
    "The real cost of larger k is dimensionality: the matrix is about 60x larger at k7 than at k4.",
    "Single-thread Python implementation, so these are relative numbers.",
], notes="Clean uncached run. Earlier cached timings were noisy and are not used.", img_w=7.6)

# ======================= 10. DATA VALIDATION =======================
s = new_slide("Data validation: the GC-content check",
              "Early experiments gave 18-23% for every model. A per-genus GC check showed no signal: the FASTQ files were written in read-ID order, "
              "labels in a different order, so labels were scrambled. Joining by read ID fixed it. This is a lessons-learned slide and a strength: "
              "the diagnostic is reusable.")
table(s, [["Genus", "Mean GC (R1)"], ["Clostridioides", "0.286"], ["Clostridium", "0.347"], ["Streptococcus", "0.392"],
          ["Bacteroides", "0.433"], ["Salmonella", "0.519"], ["Faecalibacterium", "0.563"]],
      0.6, 1.5, 4.6, [2.8, 1.8], size=15, rowh=0.55)
takeaway_box(s, 5.6, 1.5, 7.2, 5.3, "A bug that was caught", [
    "Early results: 18 to 23% accuracy for every model, close to random.",
    "Cause: reads and labels were in different orders, so labels were scrambled.",
    "Diagnostic: under the wrong labels, GC per genus was squeezed into 0.38 to 0.45.",
    "After joining labels by read ID, GC spreads from 0.29 to 0.56, as biology predicts.",
    "The same baseline model rose from about 23% to 76%. All earlier results were discarded.",
    "The same check passed on Sample 1.",
], size=15)

# ======================= 11. MODELS & PROTOCOL =======================
s = new_slide("Models compared and evaluation protocol",
              "Eight models from simple probabilistic to neural. Selection protocol is the key point: k and hyperparameters on validation only; "
              "test reported once. HistGradientBoosting is a gradient-boosted tree model similar to XGBoost but not XGBoost.")
table(s, [["Model", "Input", "Settings searched (validation)"],
          ["Naive Bayes", "Raw counts", "alpha"],
          ["Logistic Regression", "TF-IDF", "C in {1, 10, 100}"],
          ["Linear SVM", "TF-IDF", "C in {0.1, 1, 10}"],
          ["Random Forest", "Frequency", "300 trees (k4, k6)"],
          ["HistGradientBoosting", "Frequency", "200 iterations (k4, k5)"],
          ["KNN", "TF-IDF", "n = 15 (k4, k6)"],
          ["MLP (256, 128)", "Frequency, standardised", "early stopping (k4 to k6)"],
          ["CNN", "Raw one-hot reads", "early stopping on val loss"]],
      0.6, 1.5, 7.9, [2.6, 2.4, 2.9], size=13, rowh=0.5)
takeaway_box(s, 8.9, 1.5, 3.9, 5.2, "Protocol", [
    "Choose k and hyperparameters on validation macro-F1 only.",
    "Report test accuracy and macro-F1 once.",
    "No tuning on test, no duplicate fragments across splits.",
], size=15)

# ======================= 12. LEADERBOARD =======================
figure_slide("Which model performs best?", FIG / "F01_model_leaderboard.png", "Takeaways", [
    "Best on validation: Logistic Regression, k6. Test: 79.96% accuracy, 0.7988 macro-F1.",
    "MLP, HistGradientBoosting and Linear SVM are within about 0.01: comparable, not clearly ranked.",
    "Random Forest, KNN, Naive Bayes and the CNN trail (macro-F1 0.68 to 0.73).",
    "Random baseline = 16.7%.",
], notes="Bars are sorted by validation macro-F1, so the test bars are not perfectly in order. Differences among the top four are within noise.")

# ======================= 13. K EFFECT =======================
figure_slide("Effect of k-mer size", FIG / "F02_k_effect.png", "Takeaways", [
    "Linear models and the MLP improve from k4 to k6, then plateau at k7.",
    "k6 (2,080 features) is the sweet spot between accuracy and cost.",
    "KNN and Random Forest get worse at higher k: distances and splits degrade with more dimensions.",
    "RF and KNN were run at k4 and k6 only; HGB at k4 and k5.",
], notes="Lines connect measured points only; RF and KNN have no k5 measurement.", img_w=7.6)

# ======================= 14. PER CLASS =======================
figure_slide("Per-class performance", FIG / "F05_per_class_f1.png", "Takeaways", [
    "Salmonella and Faecalibacterium are easiest (F1 about 0.90, MLP k6).",
    "Clostridium is hardest (F1 about 0.64): similar GC to Clostridioides and Bacteroides.",
    "Clostridium spreads across six genomes, so its composition is less tight.",
    "Per-class F1 for the MLP: Streptococcus 0.80, Bacteroides 0.77, Clostridioides 0.77.",
], notes="Per-class numbers quoted in the text are for the MLP over 5 seeds. The heatmap shows each model's best configuration.")

# ======================= 15. CONFUSION MATRIX =======================
figure_slide("Where the errors are: confusion matrix", COMP / "07_confusion_winner.png", "Reading the matrix", [
    "Winner chosen on validation: Logistic Regression, k6.",
    "Most errors are between low-GC genera Clostridium and Clostridioides, and between Clostridium and Bacteroides.",
    "Salmonella and Faecalibacterium are rarely confused with the low-GC genera.",
], notes="This pattern was also seen in the SVM and MLP confusion matrices. Check the figure values before presenting.", img_w=6.6)

# ======================= 16. EFFICIENCY =======================
s = new_slide("Computational efficiency: accuracy vs cost",
              "The most useful efficiency message: Logistic Regression and Linear SVM give top accuracy for seconds of training. The MLP costs "
              "about 20x more training time for no gain.")
picture(s, FIG / "F03_efficiency_train.png", 0.4, 1.3, 6.3, 4.4)
picture(s, FIG / "F04_efficiency_predict.png", 6.65, 1.3, 6.3, 4.4)
text(s, 0.6, 5.8, 12.2, 1.2, [
    "Logistic Regression trains in 8 s (k6); the MLP needs 175 s and the CNN 99 s, with no accuracy gain.",
    "Linear models predict 4,500 fragments in under 0.1 s; KNN needs 2.5 to 5.8 s.",
], size=16, bullets=True)

# ======================= 17. MEMORY =======================
figure_slide("Memory use", FIG / "F12_memory.png", "Takeaways", [
    "Peak traced memory during training: about 311 MB for LR and SVM at k6 (the matrix itself is 175 MB).",
    "KNN is cheap to train but peaks near 1.1 GB when predicting.",
    "Random Forest at k4 uses only about 33 MB.",
    "Measured with tracemalloc (Python/NumPy allocations only). MLP and CNN not measured.",
], notes="Call it 'peak traced memory', not total RAM.", img_w=7.6)

# ======================= 18. CNN / RF =======================
figure_slide("Why Random Forest and the CNN trail", R / "cnn_training_curves.png", "Observations", [
    "CNN (489,670 parameters, 3 seeds): test accuracy 0.695 +/- 0.016, macro-F1 0.689 +/- 0.022.",
    "It overfits: training accuracy reaches 0.88 to 0.94 while validation stays at 0.67 to 0.72.",
    "21,000 short reads are too few for a CNN to beat composition features.",
    "Random Forest (best: k4, test macro-F1 0.732) struggles with dense compositional features.",
], notes="Curves shown are for seed 0.", img_w=7.2)

# ======================= 19. READ LENGTH =======================
s = new_slide("Effect of read length",
              "We truncated the 150 bp mates to 50, 75, 100 bp. This simulates shorter reads; it is not sequencing at that length.")
picture(s, FIG / "F08_read_length_f1.png", 0.4, 1.3, 6.3, 4.4)
picture(s, FIG / "F09_read_length_time.png", 6.65, 1.3, 6.3, 4.4)
text(s, 0.6, 5.8, 12.2, 1.2, [
    "Logistic Regression macro-F1: 0.639 (50 bp), 0.707 (75), 0.756 (100), 0.799 (150).",
    "Longer reads are better, and extraction time grows roughly linearly with read length (2.2 s to 6.2 s).",
    "Shorter reads here are truncated 150 bp reads, not sequenced at that length.",
], size=16, bullets=True)

# ======================= 20. LEARNING CURVE =======================
s = new_slide("Does more training data help?",
              "Learning curve on k6 with the validation-selected settings. Each doubling gives a smaller gain; Naive Bayes is flat. "
              "This is why we did not enlarge the dataset: genome diversity is the real limit.")
picture(s, FIG / "F10_learning_curve.png", 0.4, 1.3, 6.3, 4.4)
picture(s, FIG / "F11_learning_time.png", 6.65, 1.3, 6.3, 4.4)
text(s, 0.6, 5.8, 12.2, 1.2, [
    "Logistic Regression: 0.740 (2,100 fragments) to 0.799 (21,000). Gains shrink: about 1.4 points for the last doubling.",
    "Naive Bayes is flat: its ceiling comes from model assumptions, not data size.",
    "A 10x larger dataset was not tested; a modest gain is an extrapolation.",
], size=16, bullets=True)

# ======================= 21. KNOWN VS UNSEEN =======================
figure_slide("Known vs unseen genomes: the honest result", FIG / "F07_known_vs_unseen.png", "Takeaways", [
    "Random split (same genomes in train and test): about 80%.",
    "Genome-held-out (5-fold grouped CV): Logistic Regression 62.3%, Linear SVM 59.0%.",
    "GC content alone: 46% on known genomes and 21% on unseen genomes.",
    "Four genera generalise (F1 0.65 to 0.89, SVM). Clostridioides (0.24) and Clostridium (0.16) do not.",
    "Clostridioides is essentially one genome (4,148 of 5,000 fragments), so holding it out leaves little training data.",
], notes="This is the main scientific caveat: the 80% headline measures classification of reads from known genomes, not novel taxa.", size=15)

# ======================= 22. CROSS SAMPLE =======================
figure_slide("Transfer to a different sample (Sample 1)", FIG / "F13_cross_sample.png", "Takeaways", [
    "Models trained only on Sample 0 were tested on a balanced set from Sample 1, with no retraining or tuning.",
    "Logistic Regression: 79.89% accuracy (0.798 macro-F1), same as on the Sample 0 test set.",
    "The model ranking is unchanged.",
    "Caveat: 32 of Sample 1's 37 genomes were already in Sample 0, so this is not an unseen-genome test.",
], notes="Do not say 'more samples do not change the model'. We tested one trained model on one new sample.", img_w=7.2)

# ======================= 23. PCA =======================
s = new_slide("Class structure: PCA of k-mer frequencies",
              "The first axis follows GC content. Two components capture little variance (22.8% at k4, 3.7% at k6), so this is a picture of the GC gradient, "
              "not a measure of separability. The classifiers use higher-dimensional information.")
picture(s, MEAS / "15_pca_corrected.png", 0.4, 1.3, 8.6, 5.6)
takeaway_box(s, 9.2, 1.45, 3.7, 5.4, "Reading the plot", [
    "PC1 follows GC: low-GC Clostridioides and Clostridium at one end, high-GC Faecalibacterium and Salmonella at the other.",
    "Bacteroides and Streptococcus overlap in the middle.",
    "2 components keep only 22.8% (k4) and 3.7% (k6) of the variance.",
], size=14)

# ======================= 24. CONCLUSIONS =======================
s = new_slide("Conclusions: answers to our questions",
              "Map each conclusion to the questions in the proposal. For 'can ML compete with alignment tools' say honestly that it was not tested.")
table(s, [["Question", "Answer from our results"],
          ["Which k-mer size is best?", "k6 (2,080 features); k7 gives no further gain"],
          ["Which read length works best?", "The longest tested, 150 bp (macro-F1 0.799 vs 0.639 at 50 bp)"],
          ["Which ML algorithm is best?", "LR, MLP, SVM and HGB are comparable (macro-F1 about 0.79 to 0.80); LR is cheapest"],
          ["Time and memory?", "Features: ~0.27 ms/fragment; LR trains in 8 s and uses ~311 MB; MLP 175 s"],
          ["Does it generalise?", "Known genomes about 80%; unseen genomes 59 to 62%; new sample 79.9%"],
          ["Competes with alignment tools?", "Not tested (future work)"]],
      0.6, 1.5, 12.1, [3.9, 8.2], size=14, rowh=0.7)

# ======================= 25. LIMITATIONS & FUTURE =======================
s = new_slide("Limitations and future work",
              "State limitations openly: it is a benchmark study, not a new method. Future work lists what the proposal wanted but time did not allow.")
takeaway_box(s, 0.5, 1.4, 6.1, 5.5, "Limitations", [
    "Simulated reads; six genera; one development sample and one test sample.",
    "Random split shares genomes, so about 80% is a known-genome number.",
    "Clostridioides is dominated by one genome; a genome-aware balanced split was infeasible.",
    "Sample 1 mostly shares genomes with Sample 0.",
    "Single validation split; read-length test by truncation; memory via tracemalloc (MLP and CNN not measured).",
], size=14)
takeaway_box(s, 6.8, 1.4, 6.0, 5.5, "Future work", [
    "Remaining CAMI III samples (same file layout).",
    "More genera and genomes per genus; a genome-aware benchmark.",
    "Compare with MMseqs2 / BERTax; add XGBoost.",
    "Public real metagenomes; longer reads.",
    "MLP and CNN in the unseen-genome test.",
], size=14)

# ======================= 26. CLOSING =======================
s = new_slide("", dark=True)
rect(s, 0, 3.0, SW, 0.06, TEAL)
text(s, 0.9, 1.2, 11.5, 1.6, "Thank you", size=44, color=WHITE, bold=True, anchor=MSO_ANCHOR.BOTTOM)
text(s, 0.9, 3.3, 11.5, 3.0, [
    "79.96% accuracy, 0.7988 macro-F1 on known genomes (random baseline 16.7%)",
    "59 to 62% on unseen genomes; 79.9% on a different sample",
    "k6 canonical k-mers; Logistic Regression: accurate, fast and cheap",
    "Questions?"],
    size=20, color=RGBColor(0xBF, 0xD8, 0xD5), space=12)
s.notes_slide.notes_text_frame.text = "Closing: repeat the three headline numbers and invite questions."

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
