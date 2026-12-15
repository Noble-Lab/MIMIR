# MIMIR: Multi-omic Imputation through Modality Integration and Representation learning

MIMIR is a framework for imputing missing modalities and missing values in multi-omic datasets using a shared latent representation.
The method combines modality-specific denoising autoencoders with a jointly learned shared space that enables robust cross-modal reconstruction under arbitrary missingness patterns.

This repository contains:
- reusable PyTorch code for the MIMIR model, imputation and evaluation (`src/`);
- implementations of the baseline methods (`src/others/`);
- the notebooks that reproduce every figure of the paper: the main pipeline and main-text figures (notebooks 1–10) and the supplementary figures (`supplementary/`).

---

## Repository structure

```text
MIMIR/
├── src/                                   # Reusable, experiment-agnostic code
│   ├── data_utils.py                      # Data loading, alignment, splits and data loaders
│   ├── mae_masked.py                      # Denoising autoencoders (Phase 1)
│   ├── shared_finetune.py                 # Shared latent space model and training (Phase 2)
│   ├── translation.py                     # Missing-modality imputation (cross-modal translation)
│   ├── impute.py                          # Missing-value masking (MCAR/MNAR) and imputation
│   ├── mixed_missingness.py               # Missing modalities and missing values at the same time
│   ├── evaluation.py                      # Metrics, aggregation and plotting utilities
│   └── others/                            # Baseline methods
│       ├── tobmi.py                       # TOBMI* (kNN-based cross-modal translation)
│       ├── hotdeck.py                     # 1-NN (hot-deck) imputation
│       ├── mofa_imputer.py                # MOFA+ (global model trained on the training samples)
│       ├── nmf_missing_modality.py        # Joint NMF
│       ├── smc.py                         # Structured matrix completion (SMC)
│       ├── knn_imp.py                     # KNN-Impute
│       └── softimpv2.py                   # SoftImpute
│
├── 1_Phase1_Train_Autoencoders.ipynb
├── 2_Phase2_Train_MAE.ipynb
├── 3_Imputation_Missing_Modality.ipynb
├── 4_Benchmark_Missing_Modalities.ipynb
├── 5_Imputation_Missing_Values.ipynb
├── 6_Benchmark_Missing_Values.ipynb
├── 7_Mixed_Missingness.ipynb
├── 8_Biological_Validation_mRNA.ipynb
├── 9_Biological_Validation_Methylation_CNV.ipynb
├── 10_Shared_Latent_Space.ipynb
│
├── supplementary/                         # Notebooks for the supplementary figures
│   ├── SuppFig01_Loss_Ablation.ipynb
│   ├── SuppFig02-05_Best_Worst_Features.ipynb
│   ├── SuppFig06_Accuracy_by_Cancer_Type.ipynb
│   ├── SuppFig07_Masking_Probability.ipynb
│   ├── SuppFig09-12_15_Training_and_Architecture_Ablations.ipynb
│   ├── SuppFig13_Latent_Subspace_Ablation.ipynb
│   └── SuppFig14_Heldout_Cancer_Types.ipynb
│
└── data_preparation/
    └── Generate_CNV_Chromosome_Arm_Table.ipynb   # gene → chromosome-arm annotation used by notebook 9
```

All notebooks use paths relative to the repository root. The notebooks in `supplementary/` and
`data_preparation/` switch to the repository root automatically, so they can be opened from either location.

---

## Requirements

The code is written in Python (tested with Python 3.10) and uses PyTorch.

- PyTorch ≥ 2.0 (a GPU is recommended for training but not required for inference)
- NumPy, pandas, SciPy, scikit-learn, matplotlib
- Baselines: `fancyimpute` (SoftImpute, KNN-Impute), `mofapy2` and `mofax` (MOFA+)

```bash
conda create -n mimir python=3.10
conda activate mimir
pip install torch numpy pandas scipy scikit-learn matplotlib jupyter
pip install fancyimpute mofapy2 mofax     # baselines (notebooks 4, 6, 7 and Supplementary Figure 14)
```

---

## Data and trained models

The processed data, the fixed splits and the trained models can be downloaded from:

- **Processed data and splits:** https://drive.google.com/drive/folders/1340tEG3_bL9ojHJ8hQmMkBoZ9dSKYUhV?usp=sharing
- **Trained models:** https://drive.google.com/drive/folders/1-bFPB1mRJLBZD0SEONemg1Ul0bJ1t_qH?usp=sharing

Place the files in the repository root with the following layout:

| File / directory | Contents | Used by |
|---|---|---|
| `tcga_redo_mlomicZ.pkl` | Aligned, z-scored TCGA data for the four modalities (mRNA, miRNA, DNA methylation, CNV) | all notebooks |
| `splits.json` | Fixed train/validation/test split | all notebooks |
| `aes_redo_z/` | Phase-1 modality autoencoders | notebooks 2–10, supplementary |
| `checkpoints/fintuned/shared_model_ep200.pt` | Phase-2 shared-space MIMIR model | notebooks 3, 5, 7, 10, supplementary |
| `TCGA_pheno.tsv` | TCGA sample phenotypes (primary disease); UCSC Xena dataset `TCGA_phenotype_denseDataOnlyDownload.tsv`¹ | notebook 8, Supplementary Figures 6 and 14 |
| `TCGA-CDR-SupplementalTableS1.tsv` | TCGA Pan-Cancer Clinical Data Resource (age, cancer type; Liu et al., *Cell* 2018²); UCSC Xena dataset `Survival_SupplementalTable_S1_20171025_xena_sp`¹ | notebooks 8 and 9 |
| `gene_chromosome_arm.tsv` | CNV gene → chromosome-arm annotation; can also be created with `data_preparation/` from an Ensembl BioMart export (`mart_export.txt`) | notebook 9 |
| `checkpoints/ablation_s1/` *(optional)* | Retrained models of the ablation study | Supplementary Figures 9–13 and 15 |
| `checkpoints/cancer_heldout/` *(optional)* | Models trained on the cancer-held-out split | Supplementary Figure 14 |

¹ Both tables are included in the Drive folder above. They were downloaded unchanged from the
[TCGA Pan-Cancer (PANCAN) cohort](https://xenabrowser.net/datapages/?cohort=TCGA%20Pan-Cancer%20(PANCAN)) of the UCSC Xena
browser (Goldman et al., *Nat. Biotechnol.* 2020, [doi:10.1038/s41587-020-0546-8](https://doi.org/10.1038/s41587-020-0546-8)) and renamed.

² Liu, J. et al. An integrated TCGA pan-cancer clinical data resource to drive high-quality survival outcome analytics.
*Cell* 173, 400–416 (2018). [doi:10.1016/j.cell.2018.02.052](https://doi.org/10.1016/j.cell.2018.02.052)

Notebooks 1 and 2 train the autoencoders and the shared model; with the trained models above they can be skipped.
The optional checkpoints are retrained by the corresponding notebooks if they are absent.
All other inputs (scenario definitions, masks, and the predictions of MIMIR and of every baseline) are generated
by the notebooks and saved to the repository root, `missing_values_data/` and `results/`. Cells that produce
expensive outputs, such as the baseline predictions, load them from disk if they already exist.

---

## Pipeline and main figures

Run the notebooks in numerical order: notebooks 4 and 6–9 use the predictions saved by the earlier notebooks.

| Notebook | Content | Paper figure |
|---|---|---|
| `1_Phase1_Train_Autoencoders` | Train a denoising autoencoder for each modality | – |
| `2_Phase2_Train_MAE` | Train the shared latent space (reconstruction, contrastive and imputation losses) | – |
| `3_Imputation_Missing_Modality` | MIMIR missing-modality imputation: leave one modality out, and every combination of missing modalities | Fig. 2a, 2d |
| `4_Benchmark_Missing_Modalities` | Missing-modality benchmark against TOBMI\*, 1-NN, MOFA+, joint NMF and SMC | Fig. 2b, 2c |
| `5_Imputation_Missing_Values` | MIMIR missing-value imputation under MCAR and MNAR masking | – |
| `6_Benchmark_Missing_Values` | Missing-value benchmark against MOFA+, KNN-Impute and SoftImpute | Fig. 3 |
| `7_Mixed_Missingness` | Missing modalities and missing values at the same time (MIMIR vs MOFA+) | Fig. 4 |
| `8_Biological_Validation_mRNA` | Cancer-type prediction from imputed mRNA; recovery of CNV-associated differential expression | Fig. 5, Supp. Fig. 8 |
| `9_Biological_Validation_Methylation_CNV` | Methylation age from imputed methylation; patient-specific chromosome-arm CNV recovery | Fig. 6 |
| `10_Shared_Latent_Space` | Structure of the shared latent space and alignment of the modalities | Fig. 7 |

### Baselines

| Task | Method | Implementation | Settings |
|---|---|---|---|
| Missing modality | TOBMI\* | `src/others/tobmi.py` | kNN-weighted translation |
| Missing modality | 1-NN | `src/others/hotdeck.py` | cosine distance, k = 1 |
| Missing modality | MOFA+ | `src/others/mofa_imputer.py` | 256 factors, trained on the training samples |
| Missing modality | Joint NMF | `src/others/nmf_missing_modality.py` | 64 components |
| Missing modality | SMC | `src/others/smc.py` | inductive variant, c_T = 2 |
| Missing values | MOFA+ | `src/others/mofa_imputer.py` | same model as above |
| Missing values | KNN-Impute | `src/others/knn_imp.py` | 80 neighbours, distance weighting |
| Missing values | SoftImpute | `src/others/softimpv2.py` | rank 128, λ = 0 (selected on the validation MCAR set) |

---

## Supplementary figures

| Notebook | Supplementary figure |
|---|---|
| `supplementary/SuppFig01_Loss_Ablation` | 1: ablation of the training losses |
| `supplementary/SuppFig02-05_Best_Worst_Features` | 2–5: best- and worst-imputed features of each modality |
| `supplementary/SuppFig06_Accuracy_by_Cancer_Type` | 6: missing-modality accuracy vs number of training samples per cancer type |
| `supplementary/SuppFig07_Masking_Probability` | 7: missing-value accuracy vs masking probability (MCAR and MNAR) |
| `8_Biological_Validation_mRNA` | 8: genome-wide recovery of CNV-associated expression changes |
| `supplementary/SuppFig09-12_15_Training_and_Architecture_Ablations` | 9: two-stage vs end-to-end training; 10: self-weight sensitivity; 11: attention-based aggregation; 12: architecture options; 15: size of the shared space |
| `supplementary/SuppFig13_Latent_Subspace_Ablation` | 13: ablation of subspaces of the shared latent space |
| `supplementary/SuppFig14_Heldout_Cancer_Types` | 14: generalisation to cancer types not seen during training |

---

## Notes

- All evaluation metrics are computed on held-out test samples; hyperparameters are selected on the validation split.
- Training MIMIR and MOFA+ is the slowest part of the pipeline (MOFA+ takes about 45 minutes on CPU). Trained models and saved predictions are reused when present.

---

## Citation

If you use this code, please cite the accompanying manuscript.
