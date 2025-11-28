# %%
import random
import pandas as pd
import re
import itertools  
from src.new_mr_data import GeoDataset_1  
import time
from torch_geometric.loader import DataLoader
from src.new_mr_amp_model import amp_pepmnet
from src.device import device_info
from src.new_mr_amp_process import amp_predict_test
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from kneed import KneeLocator
import matplotlib.pyplot as plt

import sys
import os
import logging


def diverse_sample_kmeans(df,seed, latent_column='μ_latent_vector', max_k=100, plot=False):
    """
    Toma una muestra representativa y diversa del DataFrame usando K-Means 
    y el método del codo para determinar el número óptimo de clusters.
    
    Parámetros:
    - df: DataFrame que contiene una columna de vectores latentes.
    - latent_column: nombre de la columna con los vectores latentes.
    - max_k: número máximo de clusters para probar.
    - plot: si True, muestra la gráfica del método del codo.
    
    Retorna:
    - sample_df: muestra representativa (1 punto por cluster).
    - k_opt: número óptimo de clusters.
    """
    
    # Paso 1: Convertir los vectores latentes a matriz NumPy
    latent_vectors = np.array(df[latent_column].tolist())
    
    # Paso 2: Elbow method para encontrar el mejor k
    inertias = [] #suma de las distancias cuadradas de cada punto a su centroide más cercano.
    Ks = list(range(2, min(max_k, len(df)) + 1))
    
    for k in Ks:
        kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
        kmeans.fit(latent_vectors)
        inertias.append(kmeans.inertia_)
    
    # Encontrar el "codo" automáticamente
    kl = KneeLocator(Ks, inertias, curve="convex", direction="decreasing")
    k_opt = kl.elbow if kl.elbow is not None else Ks[-1]
    
    # Paso 3: Aplicar KMeans con k óptimo
    kmeans_final = KMeans(n_clusters=k_opt, random_state=seed, n_init=10)
    kmeans_final.fit(latent_vectors)
    
    # Paso 4: Obtener punto más cercano a cada centroide
    closest_idxs, _ = pairwise_distances_argmin_min(kmeans_final.cluster_centers_, latent_vectors)
    df_top = df.iloc[closest_idxs].reset_index(drop=True)
    
    # Paso 5 (opcional): Mostrar la curva del método del codo
    # if plot:
    #     plt.figure(figsize=(5, 5))
    #     plt.plot(Ks, inertias, 'bo-', label='Inercia')
    #     plt.axvline(x=k_opt, color='r', linestyle='--', label=f'Elbow at k={k_opt}')
    #     plt.xlabel('# Clusters (k)')
    #     plt.ylabel('Inertia')
    #     plt.title('Elbow Method')
    #     plt.legend()
    #     plt.grid(True)
    #     plt.show()
    
    return df_top, k_opt

def generate_positions(
                        total_positions: int,
                        num_initial: int,
                        num_remaining: int,
                        exclude: list = [],
                        seed: int = None,
                        fixed_initial: list = None
                    ):
    """
    Genera dos listas de posiciones: initial y remaining.
    
    Params:
        total_positions (int): Número total de posiciones posibles (por ejemplo, len(parent))
        num_initial (int): Número de posiciones para la ronda inicial
        num_remaining (int): Número de posiciones para las rondas restantes
        exclude (list): Lista de posiciones a excluir
        seed (int): Semilla para reproducibilidad
        fixed_initial (list): Si se proporcionan, se usan como initial_positions
    
    Returns:
        tuple: (initial_positions, remaining_positions)
    """
    if seed is not None:
        random.seed(seed)
        
    # Crear el espacio de posiciones válidas
    valid_positions = [i for i in range(1, total_positions + 1) if i not in exclude]
    
    # Si se definen posiciones iniciales fijas, se usan esas
    if fixed_initial is not None:
        initial_positions = fixed_initial
    else:
        initial_positions = random.sample(valid_positions, num_initial)
    
    # Eliminar las posiciones ya usadas para las siguientes
    remaining_pool = [i for i in valid_positions if i not in initial_positions]
    remaining_positions = random.sample(remaining_pool, num_remaining)
    
    return initial_positions, remaining_positions

def generate_random_positions(
                                total_positions: int,
                                num_random: int,
                                exclude: list = [5,7,9],
                                seed: int = None
                            ):
    """
    Genera una lista de posiciones aleatorias, excluyendo ciertas posiciones (por defecto 5 y 7).
    
    Params:
        total_positions (int): Número total de posiciones posibles (por ejemplo, len(parent))
        num_random (int): Número de posiciones aleatorias a generar
        exclude (list): Lista de posiciones a excluir (por defecto [5, 7])
        seed (int): Semilla para reproducibilidad
    
    Returns:
        list: Lista de posiciones aleatorias generadas
    """
    if seed is not None:
        random.seed(seed)
        
    # Crear el espacio de posiciones válidas excluyendo las posiciones dadas
    valid_positions = [i for i in range(1, total_positions + 1) if i not in exclude]
    
    # Generar las posiciones aleatorias
    random_positions = random.sample(valid_positions, num_random)
    
    return random_positions

def extract_positions(parent):
    """Extracts logical positions from a sequence, treating {} as a single position."""
    # Use regular expression to find all occurrences of either text within curly braces {} or individual word characters (amino acids)
    matches = re.finditer(r'\{.*?\}|\w', parent)
    # Return a list of all matches found
    return [match.group() for match in matches]

def generate_sequences(parent: str, num_positions: int, positions=None, amino_acids=None, prefix=None):
    """
    Generates sequences by replacing specified positions in the parent sequence with amino acids.
    
    Parameters:
    - parent (str): The original sequence in which replacements will occur.
    - num_positions (int): The number of positions to replace in the parent sequence.
    - positions (list, optional): The list of positions to replace in the parent sequence (1-based index).
    - amino_acids (list, optional): The list of amino acids to use for replacements.
    - prefix (str, optional): A prefix to prepend to each generated sequence name.
    
    Returns:
    - pd.DataFrame: A dataframe with the generated sequence names and sequences.
    """
    
    # Check if there are enough amino acids to make the replacements
    if amino_acids is None or len(amino_acids) < num_positions:
        raise ValueError("Not enough amino acids in the list to make the replacements.")
    
    # Check if the number of positions provided is equal to num_positions
    if positions is None or len(positions) != num_positions:
        raise ValueError("You must provide exactly the correct number of positions to replace.")
    
    # Extract the logical positions (either amino acids or curly-braced sections) from the parent sequence
    parent_sequence = extract_positions(parent)
    
    # Create a list of amino acid combinations to replace at each position
    amino_acid_combinations = [amino_acids] * num_positions
    
    # Generate all possible combinations of amino acids for the specified positions
    all_combinations = list(itertools.product(*amino_acid_combinations))  # Cartesian product
    
    sequences = []  # List to store the generated sequences
    names = []      # List to store the generated sequence names
    
    # Iterate over all the combinations of amino acids
    for combination in all_combinations:
        new_sequence = parent_sequence[:]  # Create a copy of the parent sequence
        name_parts = [prefix]  # Start the name with the provided prefix
        
        # Replace the specified positions with the amino acids from the current combination
        for i, pos_index in enumerate(positions):
            new_sequence[pos_index-1] = combination[i]  # Adjust for 1-based indexing of positions
            name_parts.append(f"{combination[i]}_{pos_index}")  # Append the name part with the amino acid and position
        
        # Store the new sequence and its generated name
        sequences.append(''.join(new_sequence))  # Join the new sequence into a string
        names.append('_'.join(name_parts))  # Join the name parts to create the full sequence name
    
    # Create a DataFrame with the generated sequence names and sequences
    df_sequences_generated = pd.DataFrame({"Name": names, "Sequence": sequences})
    
    return df_sequences_generated


def setup_logger(experiment, folder_name):
    os.makedirs(folder_name, exist_ok=True)
    log_filename = f"{folder_name}/{experiment}_resume.txt"
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # Limpiar handlers previos
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        
    # Handler para archivo
    file_handler = logging.FileHandler(log_filename, mode='w')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s', datefmt='%H:%M:%S %d-%m-%Y'))
    logger.addHandler(file_handler)
    
    # Handler para consola
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(console_handler)
    
    return logger

def filtrar_amino_acidos(df, nonnatural_amino_acids=False):
    """
    Filtra un DataFrame de aminoácidos según criterios específicos.
    
    Parámetros:
    - df: DataFrame con las columnas 'Type', 'Chirality', 'Note', 'Notation'.
    - nonnatural_amino_acids: si es False, excluye notaciones con llaves '{}'.
    
    Retorna:
    - DataFrame filtrado.
    """
    filtro_base = (
        (df['Type'] == 'Amino Acid') &
        (df['Chirality'] == 'D') &
        (df['Note'].isna()) &
        ~df['Notation'].isin(['d', 'e'])
    )
    
    if not nonnatural_amino_acids:
        # Excluir notaciones con llaves (aminoácidos no naturales)
        filtro_base &= ~df['Notation'].fillna('').str.contains(r'\{.*?\}', regex=True)
    
    return df[filtro_base]['Notation'].dropna().tolist()

parent = "rtvrctci{am}"
experiment = 151 #EXPERIMENTO FINAL
non_natural_amino_acids = False
seed = 42 #random.randint(0, 100)
rounds = 9
model_name = 'final'

if non_natural_amino_acids:
    n_amino_acids = 17
else: 
    n_amino_acids = 17


folder_name = f"{experiment}_seed_{seed}"
logger = setup_logger(experiment, folder_name)

logger.info(f"/// Initial Generation ///")
full_start_time = time.time()
device_information = device_info()
device = device_information.device # Assign device (GPU or CPU)

logger.info("Number of Rounds: {}".format(rounds))
logger.info("Seed: {}".format(seed))
logger.info("Model Name: {}".format(model_name))

#Variables
amino_acid_path = 'src/amino_acids.xlsx'

med_school_path = 'all.xlsx'
df_med_school = pd.read_excel(med_school_path)
med_school_sequences = df_med_school['Final Sequence (Amidiation)']


first_positions, remaining_positions = generate_positions(
                                                            total_positions=9,
                                                            num_initial=3,  
                                                            num_remaining=3, 
                                                            exclude=[5,7,9],
                                                            seed=seed  
                                                        )

string_first_positions = "_".join(map(str, first_positions))
string_remaining_positions = "_".join(map(str, remaining_positions))

logger.info("Initial Positions: {}".format(first_positions))

df_amino_acids = pd.read_excel(amino_acid_path)
amino_acid_list = filtrar_amino_acidos(df_amino_acids, nonnatural_amino_acids=non_natural_amino_acids)


# Generate all possible combinations using the amino acids
df_initial_sequences_generated = generate_sequences(
                                                    parent=parent, 
                                                    num_positions=len(first_positions), 
                                                    positions=first_positions, 
                                                    amino_acids=amino_acid_list, 
                                                    prefix="D8"     
                                                    )

df_initial_sequences_generated.loc[0] = ['Parent',parent] 
# Remove sequences that are in med.school dataset 
df_initial_sequences_generated = df_initial_sequences_generated[
                                                                ~df_initial_sequences_generated['Sequence'].isin(med_school_sequences) | 
                                                                (df_initial_sequences_generated['Sequence'] == parent)  # Mantener la secuencia 'parent'
                                                                ]

df_initial_sequences_generated.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_0_pos_{string_first_positions}_generated_sequences.csv", index=False) #TODO

# Extract sequences
logger.info("Number of sequences generated: {}".format(len(df_initial_sequences_generated)))

# Record the start time
start_time = time.time()
has_targets = False

# Initialize the dataset
initial_testing = GeoDataset_1(
                                raw_name=f"results_algorithm/v2/{folder_name}/{experiment}_round_0_pos_{string_first_positions}_generated_sequences.csv", #TODO
                                root='',
                                index_x=1,
                                index_y1=None,
                                index_y2=None,
                                index_y3=None,
                                has_targets=has_targets,
                                aa_library=amino_acid_path
                                )

end_time = time.time()
elapsed_time = end_time - start_time
hours = int(elapsed_time // 3600)
minutes = int((elapsed_time % 3600) // 60)
seconds = int(elapsed_time % 60)
logger.info(f'Initial Sequences Processing Time: {hours} hours, {minutes} minutes, {seconds} seconds.')

# Model configuration
pepmnet = amp_pepmnet(
                        initial_dim_gcn= initial_testing.num_features,
                        edge_dim_feature= initial_testing.num_edge_features,
                        hidden_dim_nn_1= 20,
                        hidden_dim_nn_2= 20,
                        dropout_1=0,
                        hidden_dim_gat_1=50,
                        dropout_2=0,
                        hidden_dim_fcn_1= 100,
                        hidden_dim_fcn_2= 20,
                        hidden_dim_fcn_3= 10,
                        dropout_3=0
                    ).to(device)

batch_size = 500
transfer_learning = True
folds = list(range(1, 26)) if transfer_learning else [1, 2, 3, 4, 5]
initial_testing_dataloader = DataLoader(initial_testing, batch_size, shuffle=False)

folds_scores = []  # List to store the scores of each fold
sequences = []     # List to store the corresponding sequences
folds_distances = []
folds_latent_vectors = []

# Evaluation
start_time = time.time()
bests = []

for fold in folds:
    weights_file = f"weights/AMP/{model_name}/best_model_weights_{fold}.pth"
    
    seqs, test_scores, _ , distants, latent_vectors = amp_predict_test(
                                                                        pepmnet,
                                                                        initial_testing_dataloader,
                                                                        device, 
                                                                        weights_file,
                                                                        has_targets=has_targets,
                                                                        append_latent = True
                                                                        )
    
    
    folds_scores.append(np.array(test_scores))  # Convert to array and store
    folds_distances.append(np.array(distants)) 
    folds_latent_vectors.append(np.array(latent_vectors)) 
    sequences.append(seqs)  # Store the corresponding sequences
    

# Convert to a single array of shape (num_folds, N, 3)
folds_scores = np.stack(folds_scores)  # (num_folds, N, 3)
folds_distances = np.stack(folds_distances) 
folds_latent_vectors = np.stack(folds_latent_vectors) 

sequences = np.array(sequences)        # (num_folds, N)

# Compute the mean and standard deviation per column
mean_across_folds = np.mean(folds_scores, axis=0)  # Mean per column
std_across_folds = np.std(folds_scores, axis=0)    # Std per column
# Sum the standard deviations across the 3 columns
sum_std_across_folds = np.sum(std_across_folds, axis=1)  

mean_distances_folds = np.mean(folds_distances, axis=0)

# Suponiendo que folds_latent_vectors ya está definido con forma (F, S, D)
# F = número de folds, S = número de secuencias, D = dimensión del vector
# Transponer para poner las secuencias en el primer eje
reshaped = folds_latent_vectors.transpose(1, 0, 2)  # (S, F, D)
# Concatenar las representaciones de cada secuencia a lo largo de los folds
concat_latent_vectors = reshaped.reshape(reshaped.shape[0], -1)  # (S, F * D)

# Create a DataFrame with sequences and average scores
df = pd.DataFrame({
                    "Name": df_initial_sequences_generated['Name'],
                    "Sequence": sequences[0],  
                    "μ_Score_1": mean_across_folds[:, 0],  
                    "μ_Score_2": mean_across_folds[:, 1],  
                    "μ_Score_3": mean_across_folds[:, 2],  
                    "Sum_σ": sum_std_across_folds,
                    "μ_Distances": mean_distances_folds,
                    "μ_latent_vector" : [vec.tolist() for vec in concat_latent_vectors]
                })

df.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_0_pos_{string_first_positions}_evaluation_sequences.csv", index=False) #TODO

# Apply filter: scores greater than 0.8 and below-median Sum_Std
df_filtered = df[
                (df["μ_Score_1"] > 0.6) & 
                (df["μ_Score_2"] > 0.6) & 
                (df["μ_Score_3"] > 0.6) & 
                (df["Sum_σ"] < df["Sum_σ"].median())
                ]


df_bests = df[
                (df["μ_Score_1"] > 0.9) & 
                (df["μ_Score_2"] > 0.9) & 
                (df["μ_Score_3"] > 0.9) & 
                (df["Sum_σ"] < df["Sum_σ"].median())
                ]

if not df_bests.empty:
    bests.append(df_bests)


# Sort values by Score_1, then Score_2, then Score_3 in descending order
df_filtered = df_filtered.sort_values(by=["μ_Score_1", "μ_Score_2", "μ_Score_3",], ascending=[False, False, False])
df_filtered.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_0_pos_{string_first_positions}_top_sequences.csv", index=False) 
logger.info(f"---Top Sequences: {len(df_filtered)}---")

logger.info("Selecting the representative sequences to each cluster center...")
df_filtered, k_opt = diverse_sample_kmeans(df_filtered.copy(), seed=seed, max_k=100, plot=True)
logger.info(f"---Number of representative sequences selected: {k_opt}---")
df_filtered.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_0_pos_{string_first_positions}_star_sequences.csv", index=False)

end_time = time.time()
elapsed_time = end_time - start_time
hours = int(elapsed_time // 3600)
minutes = int((elapsed_time % 3600) // 60)
seconds = int(elapsed_time % 60)
logger.info(f'Initial Evaluation Time: {hours} hours, {minutes} minutes, {seconds} seconds.')

#Interation
testing_datasets = {}

for i in range(rounds):
    logger.info(f"/// Iteration {i+1} ///")
    logger.info(f'New positions: {remaining_positions}')
    
    top_sequences = df_filtered.copy() 
    
    # Ensure reproducibility for amino acid sampling
    random.seed(seed+(i+1)) # Vary amino acid selection in each iteration
    amino_acid_list_reduced = random.sample(amino_acid_list, n_amino_acids)
    logger.info(f'Amino Acid to Mutate: {amino_acid_list_reduced}')
    
    all_top_generated_dfs = []
    for index, row in top_sequences.iterrows():  # Iterate over the rows of the DataFrame
        seq = row['Sequence']  # Get the sequence
        name = row['Name']     # Get the name associated with that sequence
        
        # Call the 'generate_sequences' function passing both the name and the sequence
        df_top_sequences_generated = generate_sequences(
                                                        parent=seq,
                                                        num_positions=len(remaining_positions),
                                                        positions=remaining_positions,
                                                        amino_acids=amino_acid_list_reduced,
                                                        prefix=f"{name}_and"
                                                        )
        
        # Append the generated DataFrame to the list
        all_top_generated_dfs.append(df_top_sequences_generated)
    
    df_top_sons_generated = pd.concat(all_top_generated_dfs, ignore_index=True)
    df_top_sons_generated = df_top_sons_generated[~df_top_sons_generated['Sequence'].isin(med_school_sequences)] # Remove sequences that are in med.school dataset 
    duplicated_count = df_top_sons_generated.duplicated(subset='Sequence').sum()
    df_top_sons_generated = df_top_sons_generated.drop_duplicates(subset='Sequence') #Remove duplicates
    
    df_top_sons_generated.loc[0] = ['Parent',parent] 
    
    logger.info(f'Sequences Generated - Iteration {i+1}: {len(df_top_sons_generated)}')
    logger.info(f"Duplicates Removed - Iteration {i+1}': {duplicated_count}")
    
    df_top_sons_generated.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_{i+1}_pos_{string_remaining_positions}_generated_sequences.csv", index=False) 
    
    start_time = time.time()
    
    testing_datasets[f"{i}_testing"] = GeoDataset_1(
                                                    raw_name=f"results_algorithm/v2/{folder_name}/{experiment}_round_{i+1}_pos_{string_remaining_positions}_generated_sequences.csv", 
                                                    root='',
                                                    index_x=1,
                                                    index_y1=None,
                                                    index_y2=None,
                                                    index_y3=None,
                                                    has_targets=has_targets,
                                                    aa_library=amino_acid_path
                                                    )
    
    dataset = testing_datasets[f"{i}_testing"]
    end_time = time.time()
    elapsed_time = end_time - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    
    logger.info(f'Sequences Processing Time - Iteration {i+1}: {hours} hours, {minutes} minutes, {seconds} seconds')
    
    testing_dataloader = DataLoader(dataset, batch_size, shuffle=False)
    
    folds_scores = []  # List to store the scores of each fold
    folds_distances = []
    folds_latent_vectors = []
    sequences = []  # List to store the corresponding sequences
    
    start_time = time.time()
    
    for fold in folds:
        weights_file = f"weights/AMP/{model_name}/best_model_weights_{fold}.pth"  
        
        seqs, test_scores, _ , distants, latent_vectors = amp_predict_test(
                                                                            pepmnet,
                                                                            testing_dataloader,
                                                                            device, 
                                                                            weights_file,
                                                                            has_targets=has_targets,
                                                                            append_latent = True
                                                                            )
        
        folds_scores.append(np.array(test_scores))  # Convert to array and store
        folds_distances.append(np.array(distants))
        folds_latent_vectors.append(np.array(latent_vectors)) 
        sequences.append(seqs)  # Store the corresponding sequences
    
    # Convert to a single array of shape (num_folds, N, 3)
    folds_scores = np.stack(folds_scores)  # (num_folds, N, 3)
    folds_distances = np.stack(folds_distances) 
    folds_latent_vectors = np.stack(folds_latent_vectors) 
    
    sequences = np.array(sequences)        # (num_folds, N)
    
    # Compute the mean and standard deviation per column
    mean_across_folds = np.mean(folds_scores, axis=0)  # Mean per column
    std_across_folds = np.std(folds_scores, axis=0)    # Std per column
    # Sum the standard deviations across the 3 columns
    sum_std_across_folds = np.sum(std_across_folds, axis=1)  
    
    mean_distances_folds = np.mean(folds_distances, axis=0)
    
    # Suponiendo que folds_latent_vectors ya está definido con forma (F, S, D)
    # F = número de folds, S = número de secuencias, D = dimensión del vector
    # Transponer para poner las secuencias en el primer eje
    reshaped = folds_latent_vectors.transpose(1, 0, 2)  # (S, F, D)
    # Concatenar las representaciones de cada secuencia a lo largo de los folds
    concat_latent_vectors = reshaped.reshape(reshaped.shape[0], -1)  # (S, F * D)
    
    # Create a DataFrame with sequences and average scores
    df = pd.DataFrame({
                        "Name": df_top_sons_generated['Name'],
                        "Sequence": sequences[0],  
                        "μ_Score_1": mean_across_folds[:, 0],  
                        "μ_Score_2": mean_across_folds[:, 1],  
                        "μ_Score_3": mean_across_folds[:, 2],  
                        "Sum_σ": sum_std_across_folds,
                        "μ_Distances": mean_distances_folds,
                        "μ_latent_vector" : [vec.tolist() for vec in concat_latent_vectors]
                    })
    
    df.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_{i+1}_pos_{string_remaining_positions}_evaluation_sequences.csv", index=False) #TODO
    
    # Apply filter: scores greater than 0.8 and below-median Sum_Std
    df_filtered = df[
                    (df["μ_Score_1"] > 0.6) & 
                    (df["μ_Score_2"] > 0.6) & 
                    (df["μ_Score_3"] > 0.6) & 
                    (df["Sum_σ"] < df["Sum_σ"].median()) 
                    ]
    
    df_bests = df[
                (df["μ_Score_1"] > 0.9) & 
                (df["μ_Score_2"] > 0.9) & 
                (df["μ_Score_3"] > 0.9) & 
                (df["Sum_σ"] < df["Sum_σ"].median())
                ]
    
    if not df_bests.empty:
        bests.append(df_bests)
    
    
    assert not df_filtered.empty, "----- No more new sequences were discovered -----"
    assert not len(df_filtered)==1, "----- Just 1 Candidate -----"
    
    # Sort values by Score_1, then Score_2, then Score_3 in descending order
    df_filtered = df_filtered.sort_values(by=["μ_Score_1", "μ_Score_2", "μ_Score_3"], ascending=[False, False, False])
    df_filtered.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_{i+1}_pos_{string_remaining_positions}_top_sequences.csv", index=False)
    logger.info(f"---Top Sequences: {len(df_filtered)}---")
    
    if len(df_filtered)>2:
        logger.info("Selecting the representative sequences to each cluster center...")
        df_filtered, k_opt = diverse_sample_kmeans(df_filtered.copy(), seed=seed, max_k=100, plot=True)
        logger.info(f"---Number of representative sequences selected: {k_opt}---")
    else: 
        logger.info("No Enought Candidates to Clustering")
        
    df_filtered.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_{i+1}_pos_{string_remaining_positions}_star_sequences.csv", index=False)
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    
    number_of_positions = random.randint(1, 3)
    remaining_positions = generate_random_positions(8, number_of_positions)
    string_remaining_positions = "_".join(map(str, remaining_positions))
    
    
    logger.info(f'Iteration Time: {hours} hours, {minutes} minutes, {seconds} seconds.')


if not df_bests.empty:
    df_best_final = pd.concat(bests, ignore_index=True)
    df_best_final = df_best_final.drop_duplicates(subset='Sequence')
    df_best_final.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_round_{i+1}_pos_{string_remaining_positions}_bests_sequences.csv", index=False)
    
    # Combinar todos los candidatos
    logger.info(f"Combining {len(df_filtered)} candidates from Start and {len(df_best_final)} from Bests")
    df_candidates = pd.concat([df_best_final, df_filtered], ignore_index=True)
    
    # Seleccionar las secuencias representativas según el número de candidatos
    if len(df_candidates) > 3:
        logger.info("Selecting the representative sequences to each cluster center...")
        df_candidates, k_opt = diverse_sample_kmeans(df_candidates.copy(), seed=seed, max_k=100, plot=True)
        df_candidates.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_candidates.csv", index=False)
        logger.info(f"Number of representative sequences selected: {k_opt}")
    elif 0 < len(df_candidates) <= 3:
        df_candidates.to_csv(f"results_algorithm/v2/{folder_name}/{experiment}_candidates.csv", index=False)
    else:
        logger.info("Not enough candidates to perform clustering.")



full_end_time = time.time()
full_elapsed_time = full_end_time - full_start_time
hours = int(full_elapsed_time // 3600)
minutes = int((full_elapsed_time % 3600) // 60)
seconds = int(full_elapsed_time % 60)
logger.info(f'\nFull Time: {hours} hours, {minutes} minutes, {seconds} seconds.')
logger.info('///////// DONE /////////')





# %%
""" import pandas as pd

# Cargar el CSV
df = pd.read_csv('91_seed_42/912_round_5_pos_8_star_sequences.csv')  # Reemplaza 'tu_archivo.csv' con el nombre de tu archivo
df = df[
        (df["μ_Score_1"] > 0.8) & 
        (df["μ_Score_2"] > 0.8) & 
        (df["μ_Score_3"] > 0.8) & 
        (df["Sum_σ"] < df["Sum_σ"].median()) 
        ]
# Mostrar las columnas 2 a 5 (índices 1 a 4, porque Python empieza en 0)
print(df.iloc[:, 1:6].head(10)) """

# %%
