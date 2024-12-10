from collections import defaultdict
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors
from sklearn.preprocessing import OneHotEncoder
from rdkit.Chem import Draw, Crippen, Descriptors, AllChem, Descriptors3D


def get_aminoacid_features(aa_dictionary): 
    
    aminoacids_set = [
                    "[ac]",
                    "A", "[dA]",  # Alanina y D-Alanina
                    "R", "[dR]",  # Arginina y D-Arginina
                    "N", "[dN]",  # Asparagina y D-Asparagina
                    "D", "[dD]",  # Ácido Aspártico y D-Ácido Aspártico
                    "C", "[dC]",  # Cisteína y D-Cisteína
                    "Q", "[dQ]",  # Glutamina y D-Glutamina
                    "E", "[dE]",  # Ácido Glutámico y D-Ácido Glutámico
                    "G",          # Glicina 
                    "H", "[dH]",  # Histidina y D-Histidina
                    "I", "[dI]",  # Isoleucina y D-Isoleucina
                    "L", "[dL]",  # Leucina y D-Leucina
                    "K", "[dK]",  # Lisina y D-Lisina
                    "M", "[dM]",  # Metionina y D-Metionina
                    "F", "[dF]",  # Fenilalanina y D-Fenilalanina
                    "P", "[dP]",  # Prolina y D-Prolina
                    "S",  "s"  ,  # Serina y D-Serina [dS] does not work in rdkit"
                    "T", "[dT]",  # Treonina y D-Treonina
                    "W", "[dW]",  # Triptófano y D-Triptófano
                    "Y",  "y"  ,   # Tirosina y D-Tirosina [dY] does not work in rdkit"
                    "V", "[dV]",  # Valina y D-Valina
                    "[Abu]"       #2-Aminobutyric acid
                ]
    
    d_serine_smiles = 'N[C@@H](CO)C(=O)O'  # SMILES para D-serina
    d_tyrosine_smiles = 'N[C@@H](CC1=CC=C(O)C=C1)C(=O)O'  # SMILES para D-tirosina
    acetilation_smiles =  "C[C]=O"
    
    wt_amino = []
    aromaticity_amino = []
    rotablebonds = []
    max_charge_amino = []
    min_charge_amino = []
    logp_amino = []
    atoms_amino = []
    
    ld_amino = []
    
    for amino in aa_dictionary:
        configuration = aa_dictionary[amino][0]
        peptide_molecule = Chem.MolFromSmiles(aa_dictionary[amino][1])
        
        is_uppercase = 1 if amino.isupper() else 0
        ld_amino.append(is_uppercase)
        
        if amino != 's' and amino != 'y' and amino != '[ac]':
            amino_mol = get_molecule(amino)
        else:
            if amino == 's':
                amino = d_serine_smiles
            elif amino == 'y':
                amino = d_tyrosine_smiles
            elif amino == '[ac]':
                amino = acetilation_smiles
            else: 
                print(f'This amino acid {amino} is not in the database') 
                amino = None
                
            amino_mol = Chem.MolFromSmiles(amino)
            
        #amino = ProteinAnalysis(amino)
        wt_amino.append(round(Descriptors.MolWt(amino_mol), 4))
        aromaticity_amino.append(round(Descriptors.FractionCSP3(amino_mol), 4))
        rotablebonds.append(round(Descriptors.NumRotatableBonds(amino_mol), 4))
        max_charge_amino.append(round(Descriptors.MaxAbsPartialCharge(amino_mol, force=False), 4))
        min_charge_amino.append(round(Descriptors.MinAbsPartialCharge(amino_mol), 4))
        logp_amino.append(round(Crippen.MolLogP(amino_mol), 4))
        atoms_amino.append(round(float(amino_mol.GetNumAtoms()), 4))
    
    set_ld_amino = list(set(ld_amino))
    codificador_ld = OneHotEncoder()
    codificador_ld.fit(np.array(set_ld_amino ).reshape(-1, 1))
    
    aminoacids_features_dict = defaultdict(list)
    
    #anadir aca lo de ld 
    
    for ld, wt, aromati, rotable, max_charge, min_charge, logp, atoms in zip(
                                                                            ld_amino,
                                                                            wt_amino,
                                                                            aromaticity_amino,
                                                                            rotablebonds,
                                                                            max_charge_amino,
                                                                            min_charge_amino,
                                                                            logp_amino,
                                                                            atoms_amino
                                                                            ):
        
        aminoacid_key_features_combined = f"{ld}_{wt}_{aromati}_{rotable}_{max_charge}_{min_charge}_{logp}_{atoms}"
        
        ld_feature = codificador_ld.transform([[ld]]).toarray()[0]
        wt_feature = np.array([wt])
        aromati_feature =  np.array([aromati])
        rotable_feature =  np.array([rotable])
        max_charge_feature =  np.array([max_charge])
        min_charge_feature =  np.array([min_charge])
        logp_feature =  np.array([logp])
        atoms_feature =  np.array([atoms])
        
        aminoacid_feature = np.concatenate((
                                            ld_feature,
                                            wt_feature,
                                            aromati_feature,
                                            rotable_feature,
                                            max_charge_feature,
                                            min_charge_feature,
                                            logp_feature,
                                            atoms_feature
                                            ))
        
        aminoacids_features_dict[aminoacid_key_features_combined] = aminoacid_feature
    
    return aminoacids_features_dict
    
def get_molecule(amino):
    polymer_id = "PEPTIDE1" 
    helm_notation =  f"{polymer_id}{{{amino}}}$$$$"
    molecule = Chem.MolFromHELM(helm_notation)
    
    return molecule 
