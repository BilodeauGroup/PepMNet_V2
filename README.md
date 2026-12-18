# Deep Learning-Guided Design of Non-Canonical Antimicrobial Peptides with Enhanced Activity Against *Klebsiella pneumoniae*

![Visitors](https://visitor-badge.laobi.icu/badge?page_id=BilodeauGroup.PepMNet_V2)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![RDKit](https://img.shields.io/badge/RDKit-1.26.4-purple.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red.svg)
![Torchvision](https://img.shields.io/badge/Torchvision-0.20.1-lightgrey.svg)
![OpenPyXL](https://img.shields.io/badge/OpenPyXL-3.1.5-yellow.svg)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.9.0-green.svg)
![pandas](https://img.shields.io/badge/pandas-latest-blueviolet.svg)
[![ChemRxiv](https://img.shields.io/badge/Preprint-ChemRxiv-blue)](https://doi.org/10.26434/chemrxiv.15014348/v1)
[![Zenodo](https://img.shields.io/badge/Data%20%26%20Models-Zenodo-blue)](https://zenodo.org/communities/pepmnet_v2/records)

<p align="center">
  <img src="fig/pepmnet_v2.png" alt="PepMNet V2" width="1000"/>
</p>

## Overview

Antimicrobial resistance has become a critical global health concern, with multidrug-resistant pathogens such as *Klebsiella pneumoniae* significantly limiting the effectiveness of current therapeutic options. This repository presents a deep learning framework that accelerates antimicrobial peptide (AMP) discovery by:

- **Extending chemical space**: Incorporating D-amino acids and non-canonical residues beyond canonical amino acids
- **Realistic activity modeling**: Predicting organism-specific antimicrobial activity (MIC, Alamar blue) instead of binary classification  
- **Transfer learning**: Leveraging atomic-level representations from large-scale AMP datasets
- **Validated results**: Three independently validated peptides exhibited high activity (MIC values of 8 µg/mL) against both reference and carbapenem-resistant *K. pneumoniae* strains

The framework integrates PepMNet (hierarchical graph-based peptide property prediction) and PepFoundry (ML-ready peptide representation pipeline) to support antimicrobial peptide discovery.

---

## Installation
This project includes an `environment.yml` file for setting up the development environment.

```bash
# Clone the repository
git clone https://github.com/BilodeauGroup/PepMNet_V2.git
```
```bash
cd PepMNet_V2
```

# Create and activate environment
```bash
conda env create -f environment.yml
```

```bash
conda activate pepmnet
```

# Install PepFoundry
<p align="center">
  <img src="fig/logo_pepfoundry.svg" alt="PepFoundry" width="1000"/>
</p>

```bash
pip install git+https://github.com/BilodeauGroup/PepFoundry.git
```

---

### AMP Datasets

The datasets used in this project for Pretraining the model were sourced from the following reference:

- **Ruiz Puentes, P.; Henao, M. C.; Cifuentes, J.; Muñoz-Camargo, C.; Reyes, L. H.; Cruz, J. C.; Arbeláez, P.**
*Rational Discovery of Antimicrobial Peptides by Means of Artificial Intelligence.* Membranes 2022, 12 (7), 708.
DOI: [https://doi.org/10.3390/membranes12070708](https://doi.org/10.3390/membranes12070708)

- **He, Y., Song, X., Wan, H. et al.** *AmpHGT: expanding prediction of antimicrobial activity in peptides containing non-canonical amino acids using multi-view constrained heterogeneous graph transformer.* BMC Biol 23, 184 (2025).
[https://doi.org/10.1186/s12915-025-02253-4](https://doi.org/10.1186/s12915-025-02253-4)

*Please ensure to cite this paper if you use these datasets.

---

## Testing Independent Datasets

### Binary Classification (AMP Detection)

[`amp_tester.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/amp_tester.py): Tests sequences using the ensemble model for binary antimicrobial peptide (AMP) classification. Accepts CSV files with either labeled sequences (with antimicrobial activity) or sequences without labels.

### Activity Prediction (MIC & Alamar Blue)

[`new_tester.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/new_tester.py): Tests sequences using the grand-ensemble model for predicting MIC values and Alamar blue activity. Accepts CSV files with either labeled sequences (with MIC or Alamar blue values) or sequences without labels.

---

## Retraining & Fine-tuning

To retrain or fine-tune the model, refer to the following scripts:

- [`ejecutor.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/ejecutor.py)and [`new_tuning.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/new_tuning.py): Handles the full fine-tuning process for quantitative activity prediction (MIC and Alamar blue)

Both scripts include data preprocessing, model configuration, and training. You can adjust hyperparameters, dataset paths, and other settings within the scripts to suit your specific requirements.

---

## Models

The pretrained and fine-tuned model weights used in this study are available through the [PepMNet V2 Zenodo community](https://zenodo.org/communities/pepmnet_v2/records).

Download the corresponding `.pt` files and place them in the `weights/AMP/` directory before running the prediction scripts.

---

## Citation

If you use this work, please cite the following publications:

### Deep Learning-Guided Design of Non-Canonical Antimicrobial Peptides

```bash
Daniel Garzon Otero, Puthayalai Treerat, Yoyo Ni, et al. Deep Learning-Guided Design of Non-Canonical Antimicrobial Peptides with Enhanced Activity Against Klebsiella pneumoniae. ChemRxiv. 17 December 2026.
DOI: https://doi.org/10.26434/chemrxiv.15014348/v1
```
---

### PepMNet

```bash
Garzon Otero, D.; Akbari, O.; Bilodeau, C. PepMNet: A Hybrid Deep Learning Model for
Predicting Peptide Properties Using Hierarchical Graph Representations. Mol. Syst. Des.
Eng. 2025, 10.1039.D4ME00172A. https://doi.org/10.1039/D4ME00172A.
```

### PepFoundry

```bash
Garzon Otero, D.; Akbari, O.; Mandapati, A.; Bilodeau, C. PepFoundry: A Pipeline for Building Machine-Learning Ready Representations of Nonstandard Peptides Containing Cycles, Non-natural Residues, Polymer Units, and More. J. Chem. Inf. Model. ASAP. https://doi.org/10.1021/acs.jcim.5c02629
```

---
## Contact & Support

For questions, issues, or feedback, please contact the authors or open an issue on the GitHub repository:
- **GitHub**: [BilodeauGroup/PepMNet_V2](https://github.com/BilodeauGroup/PepMNet_V2)
---

## License
[![License: GPL-3.0](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/LICENSE)
