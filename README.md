# PepMNet

<p align="center">
  <img src="fig/pepmnet_v2.png" alt="PepMNet_2" width="1000"/>
</p

# 1. Environment Setup

This project includes an `environment.yml` file for setting up the development environment.

### Create the Environment

i- Clone this repository:

```bash
git clone https://github.com/BilodeauGroup/PepMNet_V2.git
```

```bash
cd PepMNet
```

ii- Create the environment:

```bash
conda env create -f environment.yml
```

iii- Activate the environment:

```bash
conda activate pepmnet
```

iv- Installing PepFoundry:

<p align="center">
  <img src="fig/logo_pepfoundry.svg" alt="PepFoundry" width="1000"/>
</p

```sh
pip install git+https://github.com/BilodeauGroup/PepFoundry.git
```

# 2. Processed Datasets

## AMP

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


# 3. Pretrained models

Pretrained models used in this project can be found here: https://zenodo.org/communities/pepmnet_v2

The **.pt** files must be saved in the directies:

weights_AMP/


# 4. Testing Independent Datasets

[`amp_tester.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/amp_tester.py):

To test independent sequences or datasets using the ensemble model for binary antimicrobial peptide (AMP) classification. It can be used to evaluate CSV files containing either labeled sequences (with associated antimicrobial activity) or sequences without labels.

[`new_tester.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/new_tester.py):

To test independent sequences or datasets using the gran-ensemble model for MIC and Alamar blue. It can be used to evaluate CSV files containing either labeled sequences (with associated MIC o Alamar blue) or sequences without labels.

# 5. Retraining

To retrain the model or finetune, please refer to the scripts [`ejecutor.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/ejecutor.py) and [`ejecutor.py`](https://github.com/BilodeauGroup/PepMNet_V2/blob/main/new_tunnig.py) these scripts handle the full fine-tuning process, including data preprocessing, model configuration, and training. You can adjust hyperparameters, dataset paths, and other settings within the scripts to suit your specific requirements.

# 6. Citation

See [&#39;paper&#39;](https://pubs.rsc.org/en/content/articlelanding/2025/me/d4me00172a) and the citation:

```bash
Garzon Otero, D.; Akbari, O.; Bilodeau, C. PepMNet: A Hybrid Deep Learning Model for
Predicting Peptide Properties Using Hierarchical Graph Representations. Mol. Syst. Des.
Eng. 2025, 10.1039.D4ME00172A. https://doi.org/10.1039/D4ME00172A.
```
```bash
Garzon Otero, D.; Akbari, O.; Mandapati, A.; Bilodeau, C. PepFoundry: A Pipeline for Building Machine-Learning Ready Representations of Nonstandard Peptides Containing Cycles, Non-natural Residues, Polymer Units, and More. J. Chem. Inf. Model. ASAP. https://doi.org/10.1021/acs.jcim.5c02629
```
```bash
Garzon Otero, D.; Akbari, O.; Mandapati, A.; Bilodeau, C. PepFoundry: A Pipeline for Building Machine-Learning Ready Representations of Nonstandard Peptides Containing Cycles, Non-natural Residues, Polymer Units, and More. J. Chem. Inf. Model. ASAP. https://doi.org/10.1021/acs.jcim.5c02629
```