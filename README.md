# Machine Learning-Based Taxonomic Classification of Metagenomic DNA Sequences

## Overview

This project explores lightweight machine learning approaches for taxonomic classification of metagenomic DNA sequences using k-mer-based feature extraction.

The aim is to investigate how k-mer representation, feature transformation, and different machine learning models affect classification performance and computational efficiency.

## Dataset

- **Dataset:** CAMI III Toy Longitudinal Human Gut
- **Data type:** Paired-end metagenomic sequencing reads
- **Classification level:** Genus
- **Selected genera:** Bacteroides, Clostridioides, Clostridium, Faecalibacterium, Salmonella, and Streptococcus.

The raw dataset is not included in this repository because of its size. Refer to the dataset's official source for access.

## Methodology

1. **Data preprocessing:** Map sequencing reads to genome and taxonomy information.
2. **Dataset construction:** Select labelled paired-end fragments for the six target genera.
3. **Feature extraction:** Generate canonical k-mer representations.
4. **Feature transformation:** Explore raw counts, normalized frequencies, and TF-IDF representations.
5. **Model development:** Compare machine learning and deep learning approaches.
6. **Evaluation:** Examine classification performance, class-wise results, and computational efficiency.
7. **Analysis:** Investigate k-mer separability and generalization across genome and sample settings.

## Project Structure

```text
metagenomic-taxonomy-ml/
├── data/
│   └── extract_other_sample.py
├── results/
│   ├── clean_experiment/
│   ├── metrics/
│   └── plots/
├── src/
│   ├── clean_experiment/
│   ├── data/
│   ├── features/
│   └── visualization/
├── .gitignore
└── README.md
```

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- Matplotlib

## Results

Experimental results, evaluation metrics, and visualizations are available in the `results/` directory.

Detailed findings and the final model comparison will be documented here after validating the final experiment outputs.

## Reproducibility

Raw sequencing data and generated feature matrices are excluded from this repository. Download the dataset and follow the preprocessing and feature extraction scripts before running the experiments.

## Disclaimer

This repository is an academic research project exploring resource-efficient machine learning methods for metagenomic taxonomic classification.