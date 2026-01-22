#%%
import random
import pandas as pd
import matplotlib.pyplot as plt
from src.new_mr_data import GeoDataset_1
import time
from torch_geometric.loader import DataLoader
from src.new_mr_amp_model import amp_pepmnet
from src.device import device_info
from src.new_mr_amp_process import amp_predict_test
import numpy as np

from utils_algorithm import *
from pepfoundry.interface import PepFoundry
import torch, gc

# Limpiar variables de GPU si existen
for var in ["pepmnet", "seqs", "test_scores", "distants", "latent_vectors"]:
    if var in globals():
        del globals()[var]

gc.collect()
torch.cuda.empty_cache()

# Flag simple
gpu_cleared = torch.cuda.memory_allocated() == 1
print("GPU cleared:", gpu_cleared)

parent = "rtvrctci{am}"
experiment = 275 #EXPERIMENTO FINAL (nuevo)
non_natural_amino_acids = True
seed = 10
rounds = 9
model_name = 'final_273_atomic_level_drop_0_med_school_15'
max_k=100

folder_name = f"results_algorithm/v2/{experiment}_seed_{seed}"
logger = setup_logger(experiment, folder_name)

logger.info(f"/// Initial Generation ///")
full_start_time = time.time()
device_information = device_info()
device = device_information.device # Assign device (GPU or CPU)

logger.info("Number of Rounds: {}".format(rounds))
logger.info("Seed: {}".format(seed))
logger.info("Model Name: {}".format(model_name))

#Variables
pepfoundry = PepFoundry()
amino_acids = pepfoundry.dictionary
amino_acids_list = list(filter_amino_acids(amino_acids, non_natural_amino_acids).keys())
logger.info("{} Amino Acids Filtered: {}".format(len(amino_acids_list), amino_acids_list))

if non_natural_amino_acids:
    n_amino_acids = 30 #TODO
    random.seed(seed) # Vary amino acid selection in each iteration
    amino_acids_list_reduced = random.sample(amino_acids_list, n_amino_acids)
    logger.info(f'{len(amino_acids_list_reduced)} Amino Acid to Mutate: {amino_acids_list_reduced}')
else:
    logger.info(f'{len(amino_acids_list)} Amino Acid to Mutate: {amino_acids_list}')
    amino_acids_list_reduced = amino_acids_list

med_school_path = 'data/AMP/train_15.xlsx'
df_med_school = pd.read_excel(med_school_path)
med_school_sequences = df_med_school['Seq']

first_positions, remaining_positions = generate_positions(
                                                            total_positions=9,
                                                            num_initial=3, #TODO
                                                            num_remaining=3,
                                                            exclude=[5,7,9], #Cysteine and amidation
                                                            seed=seed
                                                        )

string_first_positions = "_".join(map(str, first_positions))
string_remaining_positions = "_".join(map(str, remaining_positions))

logger.info("Initial Positions: {}".format(first_positions))

# Generate all possible combinations using the amino acids
df_initial_sequences_generated = generate_sequences(
                                                    parent=parent,
                                                    num_positions=len(first_positions),
                                                    positions=first_positions,
                                                    amino_acids=amino_acids_list_reduced,
                                                    prefix="D8"
                                                    )

parent_row = pd.DataFrame([{
                            "Name": "Parent",
                            "Sequence": parent
                        }])

df_top_sons_generated = pd.concat(
                                [parent_row, df_initial_sequences_generated],
                                ignore_index=True
                            )

# Remove sequences that are in med.school dataset
df_initial_sequences_generated = df_initial_sequences_generated[
                                                                ~df_initial_sequences_generated['Sequence'].isin(med_school_sequences)
                                                                ]

df_initial_sequences_generated = pd.concat(
                                [parent_row, df_initial_sequences_generated],
                                ignore_index=True
                            )

df_initial_sequences_generated.to_csv(f"{folder_name}/0_{experiment}_round_0_pos_{string_first_positions}_generated_sequences.csv", index=False) #TODO

# Extract sequences
logger.info("Number of sequences generated: {}".format(len(df_initial_sequences_generated)))

# Record the start time
start_time = time.time()
has_targets = False

# Initialize the dataset
initial_testing = GeoDataset_1(
                                raw_name=f"{folder_name}/0_{experiment}_round_0_pos_{string_first_positions}_generated_sequences.csv", #TODO
                                root='',
                                index_x=1,
                                index_y1=None,
                                index_y2=None,
                                index_y3=None,
                                has_targets=has_targets,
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
best = []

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

df.to_csv(f"{folder_name}/1_{experiment}_round_0_pos_{string_first_positions}_evaluation_generated_sequences.csv", index=False) #TODO

# Apply filter: scores greater than 0.8 and below-median Sum_Std #TODO
df_top_sequences = df[
                (df["μ_Score_1"] > 0.6) &
                (df["μ_Score_2"] > 0.6) &
                (df["μ_Score_3"] > 0.6) &
                (df["Sum_σ"] < df["Sum_σ"].median())
                ]


df_best = df_top_sequences[
                    (df_top_sequences["μ_Score_1"] > 0.9) &
                    (df_top_sequences["μ_Score_2"] > 0.9) &
                    (df_top_sequences["μ_Score_3"] > 0.9) &
                    (df_top_sequences["Sum_σ"] < df["Sum_σ"].median())
                ]

logger.info(f"---Best candidates in this round: {len(df_best)}---")

if not df_best.empty:
    best.append(df_best)


# Sort values by Score_1, then Score_2, then Score_3 in descending order
df_top_sequences = df_top_sequences.sort_values(by=["μ_Score_1", "μ_Score_2", "μ_Score_3",], ascending=[False, False, False])
df_top_sequences.to_csv(f"{folder_name}/2_{experiment}_round_0_pos_{string_first_positions}_top_sequences.csv", index=False)
logger.info(f"---Top Sequences: {len(df_top_sequences)}---")


if len(df_top_sequences)>10:
    logger.info("Selecting the representative sequences from the Top...")
    df_top_sequences, k_opt = diverse_sample_kmeans(df_top_sequences.copy(), seed=seed, max_k=max_k, plot=True)
    logger.info(f"---Number of Top representative sequences selected: {k_opt}---")
else:
    logger.info("No sample kmeans applied")

if len(df_top_sequences)>0:
    df_top_sequences.to_csv(f"{folder_name}/3_{experiment}_round_0_pos_{string_first_positions}_top_representative_sequences.csv", index=False)
else:
    logger.info("/// NO MORE SEQUENCES TO CONTINUE ///")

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
    torch.cuda.empty_cache()
    top_sequences = df_top_sequences.copy()
    
    # Ensure reproducibility for amino acid sampling
    # Vary amino acid selection in each iteration
    random.seed(seed+(i+1))
    if non_natural_amino_acids:
        amino_acids_list_reduced = random.sample(amino_acids_list, n_amino_acids)
        logger.info(f'{len(amino_acids_list_reduced)} Amino Acid to Mutate: {amino_acids_list_reduced}')
    else:
        amino_acids_list_reduced = amino_acids_list
        logger.info(f'{len(amino_acids_list_reduced)} Amino Acid to Mutate: {amino_acids_list_reduced}')

    all_top_generated_dfs = []
    for index, row in top_sequences.iterrows():  # Iterate over the rows of the DataFrame
        seq = row['Sequence']  # Get the sequence
        name = row['Name']     # Get the name associated with that sequence
        
        # Call the 'generate_sequences' function passing both the name and the sequence
        df_top_sequences_generated = generate_sequences(
                                                        parent=seq,
                                                        num_positions=len(remaining_positions),
                                                        positions=remaining_positions,
                                                        amino_acids=amino_acids_list_reduced,
                                                        prefix=f"{name}_and"
                                                        )
        
        # Append the generated DataFrame to the list
        all_top_generated_dfs.append(df_top_sequences_generated)
    
    df_top_sons_generated = pd.concat(all_top_generated_dfs, ignore_index=True)
    df_top_sons_generated = df_top_sons_generated[~df_top_sons_generated['Sequence'].isin(med_school_sequences)] # Remove sequences that are in med.school dataset
    duplicated_count = df_top_sons_generated.duplicated(subset='Sequence').sum()
    df_top_sons_generated = df_top_sons_generated.drop_duplicates(subset='Sequence') #Remove duplicates
    
    df_top_sons_generated = pd.concat(
                                    [parent_row, df_top_sons_generated],
                                    ignore_index=True
                                )
    
    logger.info(f'Sequences Generated - Iteration {i+1}: {len(df_top_sons_generated)}')
    logger.info(f"Duplicates Removed - Iteration {i+1}': {duplicated_count}")
    
    df_top_sons_generated.to_csv(f"{folder_name}/0_{experiment}_round_{i+1}_pos_{string_remaining_positions}_generated_sequences.csv", index=False)
    
    start_time = time.time()
    
    testing_datasets[f"{i}_testing"] = GeoDataset_1(
                                                    raw_name=f"{folder_name}/0_{experiment}_round_{i+1}_pos_{string_remaining_positions}_generated_sequences.csv",
                                                    root='',
                                                    index_x=1,
                                                    index_y1=None,
                                                    index_y2=None,
                                                    index_y3=None,
                                                    has_targets=has_targets,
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
    
    df.to_csv(f"{folder_name}/1_{experiment}_round_{i+1}_pos_{string_remaining_positions}_evaluation_generated_sequences.csv", index=False) #TODO
    
    # Apply filter: scores greater than 0.8 and below-median Sum_Std
    df_top_sequences = df[
                    (df["μ_Score_1"] > 0.6) &
                    (df["μ_Score_2"] > 0.6) &
                    (df["μ_Score_3"] > 0.6) &
                    (df["Sum_σ"] < df["Sum_σ"].median())
                    ]
    
    df_best = df_top_sequences[
                                (df_top_sequences["μ_Score_1"] > 0.9) &
                                (df_top_sequences["μ_Score_2"] > 0.9) &
                                (df_top_sequences["μ_Score_3"] > 0.9) &
                                (df_top_sequences["Sum_σ"] < df["Sum_σ"].median())
                            ]
    
    logger.info(f"---Best candidates in this round: {len(df_best)}---")
    if not df_best.empty:
        best.append(df_best)
    
    
    assert not df_top_sequences.empty, "----- No more new sequences were discovered -----"
    assert not len(df_top_sequences)==1, "----- Just 1 Top Candidate -----"
    
    # Sort values by Score_1, then Score_2, then Score_3 in descending order
    df_top_sequences = df_top_sequences.sort_values(by=["μ_Score_1", "μ_Score_2", "μ_Score_3"], ascending=[False, False, False])
    df_top_sequences.to_csv(f"{folder_name}/2_{experiment}_round_{i+1}_pos_{string_remaining_positions}_top_sequences.csv", index=False)
    logger.info(f"---Top Sequences: {len(df_top_sequences)}---")
    
    if len(df_top_sequences)>10:
        logger.info("Selecting the representative sequences from the Top...")
        df_top_sequences, k_opt = diverse_sample_kmeans(df_top_sequences.copy(), seed=seed, max_k=max_k, plot=True)
        logger.info(f"---Number of Top representative sequences selected: {k_opt}---")
    else:
        logger.info("No sample kmeans applied")
    
    if len(df_top_sequences)>0:
        df_top_sequences.to_csv(f"{folder_name}/3_{experiment}_round_{i+1}_pos_{string_remaining_positions}_top_representative_sequences.csv", index=False)
    else:
        logger.info("/// NO MORE SEQUENCES TO CONTINUE ///")
        
    end_time = time.time()
    elapsed_time = end_time - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    
    number_of_positions = random.randint(1, 3)
    remaining_positions = generate_random_positions(8, number_of_positions)
    string_remaining_positions = "_".join(map(str, remaining_positions))
    
    
    logger.info(f'Iteration Time: {hours} hours, {minutes} minutes, {seconds} seconds.')


if len(best)>0:
    df_best_final = pd.concat(best, ignore_index=True)
    df_best_final = df_best_final.drop_duplicates(subset='Sequence')
    # Ordenar de menor a mayor por μ_Distances con respecto a d8
    df_best_final = df_best_final.sort_values(by=['μ_Score_1', 'μ_Score_2', 'μ_Score_3','Sum_σ','μ_Distances'],
                                                ascending=[False, False, False,True, True]
                                            ) #TODO como ordenar
    df_best_final.to_csv(f"{folder_name}/{experiment}_seed_{seed}_all_best_sequences.csv", index=False)


    #TODO DEBERIA SELECCIONAR LAS TOP 10 y o una muestra representativa?
    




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
