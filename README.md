# Deep Learning-Guided Design of Non-Canonical Antimicrobial Peptides with Enhanced Activity Against Klebsiella Pneumonia

![Visitors](https://visitor-badge.laobi.icu/badge?page_id=BilodeauGroup.PepMNet_V2)
![Python](https://img.shields.io/badge/Python-3.7.16-blue.svg)  
![RDKit](https://img.shields.io/badge/rdkit-2023.3.2-purple.svg)
![PyTorch](https://img.shields.io/badge/torch-1.13.1-red.svg)
![Torchvision](https://img.shields.io/badge/torchvision-0.14.1-lightgrey.svg)
![openpyxl](https://img.shields.io/badge/openpyxl-3.1.3-yellow.svg)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.0.2-green.svg)
![pandas](https://img.shields.io/badge/pandas-1.3.5-blueviolet.svg)

<p align="center">
  <img src="fig/pepmnet_v2.png" alt="PepMNet_2" width="1000"/>
</p>

## Overview

Antimicrobial resistance has become a critical global health concern, with multidrug-resistant pathogens such as *Klebsiella pneumoniae* significantly limiting the effectiveness of current therapeutic options. This repository presents a deep learning framework that accelerates antimicrobial peptide (AMP) discovery by:

- **Extending chemical space**: Incorporating D-amino acids and non-canonical residues beyond canonical amino acids
- **Realistic activity modeling**: Predicting organism-specific antimicrobial activity (MIC, Alamar blue) instead of binary classification  
- **Transfer learning**: Leveraging atomic-level representations from large-scale AMP datasets
- **Validated results**: Three independently validated peptides exhibited high activity (MIC values of 8 µg/mL) against both reference and carbapenem-resistant *K. pneumoniae* strains

The framework integrates PepMNet (hierarchical graph-based peptide property prediction) and PepFoundry (ML-ready peptide representation pipeline) to support antimicrobial peptide discovery.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Environment Setup](#environment-setup)
3. [Processed Datasets](#processed-datasets)
4. [Pretrained Models](#pretrained-models)
5. [Testing Independent Datasets](#testing-independent-datasets)
6. [Retraining & Fine-tuning](#retraining--fine-tuning)
7. [Citation](#citation)

---

## Quick Start

### Requirements

- Python 3.7+
- CUDA-capable GPU (optional but recommended)
- Conda

### Installation

```bash
# Clone the repository
git clone https://github.com/BilodeauGroup/PepMNet_V2.git
cd PepMNet_V2

# Create and activate environment
conda env create -f environment.yml
conda activate pepmnet

# Install PepFoundry
pip install git+https://github.com/BilodeauGroup/PepFoundry.git
```

---

## Environment Setup

This project includes an `environment.yml` file for setting up the development environment. See [Quick Start](#quick-start) above for installation instructions.

<p align="center">
  <img src="fig/logo_pepfoundry.svg" alt="PepFoundry" width="1000"/>
</p>

---

## Processed Datasets

### AMP Datasets

The processed datasets used in this project can be found here:
https://zenodo.org/communities/pepmnet

**Reference**

The datasets used in this project for Pretraining the model were sourced from the following reference:

**Ruiz Puentes, P.; Henao, M. C.; Cifuentes, J.; Muñoz-Camargo, C.; Reyes, L. H.; Cruz, J. C.; Arbeláez, P.**
*Rational Discovery of Antimicrobial Peptides by Means of Artificial Intelligence.* Membranes 2022, 12 (7), 708.
DOI: [https://doi.org/10.3390/membranes12070708](https://doi.org/10.3390/membranes12070708)

He, Y., Song, X., Wan, H. et al. *AmpHGT: expanding prediction of antimicrobial activity in peptides containing non-canonical amino acids using multi-view constrained heterogeneous graph transformer.* BMC Biol 23, 184 (2025).
[https://doi.org/10.1186/s12915-025-02253-4](https://doi.org/10.1186/s12915-025-02253-4)

Please ensure to cite this paper if you use these datasets.


## Pretrained Models

Pretrained models used in this project can be found here: https://zenodo.org/communities/pepmnet_v2

The **.pt** files must be saved in the `weights_AMP/` directory.

---

## Testing Independent Datasets

### Binary Classification (AMP Detection)

[`amp_tester.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/amp_tester.py): Tests sequences using the ensemble model for binary antimicrobial peptide (AMP) classification. Accepts CSV files with either labeled sequences (with antimicrobial activity) or sequences without labels.

### Quantitative Activity Prediction (MIC & Alamar Blue)

[`new_tester.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/new_tester.py): Tests sequences using the grand-ensemble model for predicting MIC values and Alamar blue activity. Accepts CSV files with either labeled sequences (with MIC or Alamar blue values) or sequences without labels.

---

## Retraining & Fine-tuning

To retrain or fine-tune the model, refer to the following scripts:

- [`ejecutor.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/ejecutor.py): Handles the full fine-tuning process for binary AMP classification
- [`new_tuning.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/new_tuning.py): Handles the full fine-tuning process for quantitative activity prediction (MIC and Alamar blue)

Both scripts include data preprocessing, model configuration, and training. You can adjust hyperparameters, dataset paths, and other settings within the scripts to suit your specific requirements.

---

## Citation

If you use PepMNet_V2 in your research, please cite the following papers:

### Deep Learning-Guided Design of Non-Canonical Antimicrobial Peptides

```bibtex
(PENDING)
```

### PepMNet

```bibtex
@article{GarzonOtero2025_PepMNet,
  author = {Garzon Otero, D. and Akbari, O. and Bilodeau, C.},
  title = {PepMNet: A Hybrid Deep Learning Model for Predicting Peptide Properties Using Hierarchical Graph Representations},
  journal = {Molecular Systems Design \& Engineering},
  volume = {10},
  pages = {1039},
  doi = {10.1039/D4ME00172A},
  year = {2025}
}
```

### PepFoundry

```bibtex
@article{GarzonOtero2025_PepFoundry,
  author = {Garzon Otero, D. and Akbari, O. and Mandapati, A. and Bilodeau, C.},
  title = {PepFoundry: A Pipeline for Building Machine-Learning Ready Representations of Nonstandard Peptides Containing Cycles, Non-natural Residues, Polymer Units, and More},
  journal = {Journal of Chemical Information and Modeling},
  doi = {10.1021/acs.jcim.5c02629},
  year = {2025}
}
```

---

## Contact & Support

For questions, issues, or feedback, please contact the authors or open an issue on the GitHub repository:
- **GitHub**: [BilodeauGroup/PepMNet_V2](https://github.com/BilodeauGroup/PepMNet_V2)
- **Email**: Contact the Bilodeau Group

---

## License

This project is released under the [License Type] license. Please see the LICENSE file for details.