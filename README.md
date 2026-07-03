# Ophthalmic Clinical NLP: Benchmarking and Silver Labeling for Named Entity Recognition in Eye-Care Notes

This repository contains ongoing research evaluating NLP models on ophthalmic clinical free-text, using the [OHSU Glaucoma Medication NER Dataset](https://github.com/jche253/Glaucoma_Med_Dataset) (Chen et al., TVST 2022).

The work addresses a gap in clinical NLP evaluation: general-purpose medical NER toolkits are rarely benchmarked on ophthalmology-specific text, where domain-specific abbreviations (e.g., OD/OS/OU, qhs, gtt), laterality conventions, and medication-route specificity create failure modes that standard biomedical corpora do not surface.

## Research Questions

1. How well do general-purpose medical NER models (OpenMed, BioBERT, ClinicalBERT) perform on ophthalmic clinical notes out of the box, and how much does domain-specific fine-tuning close the gap?
2. Can a hybrid silver-labeling pipeline (scispaCy + UMLS entity linking + LLM adjudication) produce annotations reliable enough to expand labeled training data for ophthalmic NER beyond the small expert-annotated OHSU corpus?

## Repository Structure

```
notebooks/
  openmed-ophthalmic-ner-benchmark.ipynb   # Study 1: NER model benchmark
  silver-labelling-ohsu.ipynb              # Study 2: Silver labeling pipeline
```

### Study 1: OpenMed Ophthalmic NER Benchmark

Benchmarks the OpenMed medical NLP toolkit against expert-annotated OHSU glaucoma notes across three evaluation tiers:

- **Zero-shot evaluation** of all five OpenMed NER models on the OHSU test set
- **Confidence threshold sensitivity analysis** (precision-recall tradeoff sweep)
- **Fine-tuning** of `pharma_detection_superclinical` on OHSU training data with early stopping
- **Model ensemble experiments** (union, intersection, confidence-weighted)
- **Ablation studies** on span-grouping parameters
- **Error analysis** with an ophthalmology-specific error taxonomy (laterality confusion, dosage-form ambiguity, frequency abbreviation errors, negation blindness, etc.)

Evaluation metrics: entity-level Precision, Recall, F1 (via seqeval), Cohen's Kappa.

### Study 2: Silver Labeling via scispaCy + UMLS + LLM Adjudication

Builds a semi-automated annotation pipeline to generate silver-standard NER labels for ophthalmic clinical notes:

1. **scispaCy extraction** (`en_core_sci_lg` + UMLS entity linker) filtered by ophthalmic semantic types (DISEASE, ANATOMY, FINDING)
2. **LLM adjudication** (BioMistral-7B) validates scispaCy candidates and gap-fills missed entities
3. **Manual validation** protocol: 100-note random sample for expert review, producing a gold correction set for inter-annotator agreement scoring
4. **Checkpoint and resume** support for long pipeline runs

The silver annotations output (`silver_annotations.jsonl`) feeds directly into the benchmark notebook for expanded evaluation.

## Dataset

**OHSU Glaucoma Medication NER Dataset**
- Source: [github.com/jche253/Glaucoma_Med_Dataset](https://github.com/jche253/Glaucoma_Med_Dataset) (CC-BY 4.0)
- Published: Chen et al., Translational Vision Science & Technology (TVST), November 2022
- Contains ~5,500 annotated clinical note segments from glaucoma patient encounters
- Train/Val/Test split: 3,864 / 1,104 / 552 (reproduced with fixed seed, stratified by label presence)

## Requirements

Both notebooks are designed to run on Kaggle (T4 GPU). Key dependencies:

- PyTorch, Transformers (Hugging Face)
- OpenMed (`pip install openmed`)
- scispaCy + `en_core_sci_lg` + UMLS linker
- seqeval, scikit-learn
- BioMistral-7B (for silver labeling; auto-downloaded via Hugging Face Hub)

## Status

This is active research. The benchmark notebook runs end-to-end. The silver labeling pipeline is functional through annotation generation; the manual validation and cross-evaluation steps are in progress.

Target venues: TVST / JAMIA / Ophthalmology Science.

## Author

**Sikirullah I.**
AI/ML Engineer and Data Scientist | Ophthalmic NLP Researcher
