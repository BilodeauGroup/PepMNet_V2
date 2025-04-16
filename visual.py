#%%
import numpy as np
import matplotlib.pyplot as plt
from rdkit.Chem import AllChem
import pandas as pd
import tmap as tm
import umap
from sklearn.decomposition import PCA
from src.new_creating_molecules import process_sequence, create_dictionary_from_excel

aa_dictionary = create_dictionary_from_excel(file_path='src/amino_acids.xlsx')

def process_file(file_path, column_index, label, ignore_substrings=None):
    # Read file
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    sequences = df.iloc[:, column_index]
    
    peptides_molecules = []
    for seq in sequences:
        if ignore_substrings and any(ig in str(seq) for ig in ignore_substrings):
            continue
        mol = process_sequence(seq, aa_dictionary)
        if mol:
            peptides_molecules.append((str(seq), mol))
    
    # Generate fingerprints
    fingerprints = []
    for _, mol in peptides_molecules:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=4096)
        fingerprints.append(np.array(fp))

    return label, peptides_molecules, fingerprints


def visualize_all(file_infos):
    """
    file_infos: list of tuples like:
        [(file_path, column_index, label, [optional_ignores]), ...]
    """
    all_fingerprints = []
    all_labels = []
    all_colors = []
    color_map = ['lightcoral', 'seagreen', 'mediumpurple', 'royalblue', 'goldenrod', 'black', 'red' ]
    
    tmap_fps = []
    label_boundaries = []
    label_names = []
    
    # Prepare TMAP
    lf = tm.LSHForest(d=4096, l=40)
    
    for idx, (path, col, label, *ignores) in enumerate(file_infos):
        ignore_list = ignores[0] if ignores else None
        label, _, fps = process_file(path, col, label, ignore_list)
        all_fingerprints.extend(fps)
        all_labels.extend([label] * len(fps))
        all_colors.extend([color_map[idx % len(color_map)]] * len(fps))
        label_boundaries.append(len(all_fingerprints))
        label_names.append(label)
        
        for fp in fps:
            tmap_fps.append(tm.VectorUint(list(fp)))
    
    # TMAP visualization
    lf.batch_add(tmap_fps)
    lf.index()

    cfg = tm.LayoutConfiguration()
    cfg.k = 20
    cfg.sl_extra_scaling_steps = 10
    cfg.node_size = 1 / 70

    x, y, *_ = tm.layout_from_lsh_forest(lf, config=cfg)

    plt.figure(figsize=(20, 18))
    start = 0
    for end, label, color in zip(label_boundaries, label_names, color_map):
        plt.scatter(x[start:end], y[start:end], c=color, label=label, alpha=0.7)
        start = end
    plt.title("TMAP Layout", fontsize=20)
    plt.xlabel("Component 1", fontsize=16)
    plt.ylabel("Component 2", fontsize=16)
    plt.tick_params(axis='both', which='major', labelsize=16)
    plt.legend(fontsize=18)
    plt.show()
    
    # UMAP
    umap_embed = umap.UMAP(n_neighbors=20, min_dist=0.1, random_state=42).fit_transform(np.vstack(all_fingerprints))
    plt.figure(figsize=(10, 8))
    start = 0
    for end, label, color in zip(label_boundaries, label_names, color_map):
        plt.scatter(umap_embed[start:end, 0], umap_embed[start:end, 1], c=color, label=label, alpha=0.7)
        start = end
    plt.title("UMAP Projection", fontsize=20)
    plt.xlabel("UMAP 1", fontsize=16)
    plt.ylabel("UMAP 2", fontsize=16)
    plt.tick_params(axis='both', which='major', labelsize=16)
    plt.legend(fontsize=18)
    plt.show()

    # PCA
    pca_embed = PCA(n_components=2).fit_transform(np.vstack(all_fingerprints))
    plt.figure(figsize=(10, 8))
    start = 0
    for end, label, color in zip(label_boundaries, label_names, color_map):
        plt.scatter(pca_embed[start:end, 0], pca_embed[start:end, 1], c=color, label=label, alpha=0.7)
        start = end
    plt.title("PCA Projection", fontsize=20)
    plt.xlabel("PC 1", fontsize=16)
    plt.ylabel("PC 2", fontsize=16)
    plt.tick_params(axis='both', which='major', labelsize=16)
    plt.legend(fontsize=18)
    plt.show()


visualize_all([
                ('data/AMP/dataset Ruiz/Combined_clean.csv', 0, 'Ruiz et al.'),
                ('all.xlsx', 9, 'Med.School', ['{FITC-Ahx}']),
                ('1_2_3_initial_generated_sequences.xlsx', 1, '1_2_3_initial_generated'),
                ('1_2_3_initial_top_sequences.xlsx', 1, '1_2_3_initial_top'),
                ('4_6_8_second_generated_sequences.xlsx', 1, '4_6_8_second_generated'),
                ('4_6_8_second_top_sequences.xlsx', 1, '4_6_8_second_top'),
            ])

""" visualize_all([
                ('data/AMP/dataset Ruiz/Combined_clean.csv', 0, 'Ruiz et al.'),
                ('all.xlsx', 9, 'Med.School', ['{FITC-Ahx}']),
                ('1_3_4_initial_generated_sequences.xlsx', 1, '1_3_4_initial_generated'),
                ('1_3_4_initial_top_sequences.xlsx', 1, '1_3_4_initial_top'),
                ('2_6_8_second_generated_sequences.xlsx', 1, '2_6_8_second_generated'),
                ('2_6_8_second_top_sequences.xlsx', 1, '2_6_8_second_top'),
            ]) """



#('top_100_first_round.xlsx', 1, 'Top 100')
 # %%
