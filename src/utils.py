import numpy as np

import torch
from torch_geometric.data import Data


def sequences_geodata_1(cc, sequence, y, peptide_package, device, has_targets):
    
    #Atoms
    peptide_mol = peptide_package.get_peptide(sequence, plot_peptide=False) 
    nodes_features, edges_features = peptide_package.get_peptide_tensor_atomic_features(peptide_mol, device=device)
    graph_edges = peptide_package.get_peptide_atomic_adjacency_matrix(peptide_mol, device=device) 
    labels_aminoacid_atoms = peptide_package.get_amino_acid_atom_mapping(peptide_mol)
    
    #Amino acid
    aminoacids_features = (cc, peptide_package.get_amino_acid_features(sequence, device=device))
    amino_index = (cc, peptide_package.get_amino_acid_adjacency_matrix(sequence, device=device, peptide_type='linear'))
    
    if has_targets:
        y = torch.tensor(np.array([y]), dtype=torch.float32, device=device)
        
        geo_dp = Data(
                        x=nodes_features,
                        y=y,
                        edge_index=graph_edges,
                        edge_attr=edges_features,
                        monomer_labels=labels_aminoacid_atoms,
                        aminoacids_features=aminoacids_features ,
                        cc=cc,
                        sequence = sequence,
                        amino_index=amino_index
                    )
        
        return geo_dp
    
    else:
        geo_dp = Data(
                        x=nodes_features,
                        edge_index=graph_edges,
                        edge_attr=edges_features,
                        monomer_labels=labels_aminoacid_atoms,
                        aminoacids_features=aminoacids_features ,
                        cc=cc,
                        sequence = sequence,
                        amino_index=amino_index
                    )
        
        return geo_dp

