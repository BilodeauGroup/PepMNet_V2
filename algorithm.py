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


device_information = device_info()
device = device_information.device # Assign device (GPU or CPU)

#Variables
amino_acid_path = 'src/amino_acids.xlsx'

med_school_path = 'all.xlsx'
df_med_school = pd.read_excel(med_school_path)
med_school_sequences = df_med_school['Final Sequence (Amidiation)']

experiment = 71
parent = "rtvrctci{am}"
first_positions, remaining_positions = generate_positions(
                                                            total_positions=9,
                                                            num_initial=3,
                                                            num_remaining=3,
                                                            exclude=[5, 7,9],
                                                            seed=42  #TODO
                                                        )

string_first_positions = "_".join(map(str, first_positions))
string_remaining_positions = "_".join(map(str, remaining_positions))

print("Initial Positions:", first_positions)
print("Remaining Positions:", remaining_positions)

df_amino_acids = pd.read_excel(amino_acid_path)

# Filter only valid amino acids
df_amino_acid_filtrado = df_amino_acids[
                                        # Select only amino acids (type 'Amino Acid')
                                        (df_amino_acids['Type'] == 'Amino Acid') & 
                                        # Filter only amino acids with 'D' chirality
                                        (df_amino_acids['Chirality'] == 'D') & 
                                        # Exclude amino acids that have any note associated (ensuring they have no exceptions)
                                        (df_amino_acids['Note'].isna()) #& 
                                        # Exclude those with notation within curly braces '{}', indicating non-natural amino acids
                                        #~df_amino_acids['Notation'].fillna('').str.contains(r'\{.*?\}', regex=True) 
                                        ]

# Convert the relevant column to a list
amino_acid_list = df_amino_acid_filtrado['Notation'].dropna().tolist()

# Generate all possible combinations using the amino acids
df_initial_sequences_generated = generate_sequences(
                                                    parent=parent, 
                                                    num_positions=len(first_positions), 
                                                    positions=first_positions, 
                                                    amino_acids=amino_acid_list, 
                                                    prefix="D8"     
                                                    )

# Remove sequences that are in med.school dataset #TODO
df_initial_sequences_generated = df_initial_sequences_generated[~df_initial_sequences_generated['Sequence'].isin(med_school_sequences)] 
# Save the generated sequences to an Excel file
df_initial_sequences_generated.to_excel(f"{experiment}_{string_first_positions}_initial_generated_sequences.xlsx", index=False)

# Extract sequences
print(f'Number of sequences generated: {len(df_initial_sequences_generated)}')

# Record the start time
start_time = time.time()
has_targets = False

# Initialize the dataset
initial_testing = GeoDataset_1(
                                raw_name=f"{experiment}_{string_first_positions}_initial_generated_sequences.xlsx",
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
print(f'Initial Sequences Processing Time: {hours} hours, {minutes} minutes, {seconds} seconds.')

#Model
print('Number of Node features: ', initial_testing.num_features)
print('Number of Edge features: ', initial_testing.num_edge_features)

# Model configuration

pepmnet = amp_pepmnet(
                        initial_dim_gcn= initial_testing.num_features,
                        edge_dim_feature= initial_testing.num_edge_features,
                        hidden_dim_nn_1= 20,
                        hidden_dim_nn_2= 10,
                        dropout_1=0,
                        hidden_dim_gat_1=50,
                        dropout_2=0,
                        hidden_dim_fcn_1= 200,
                        hidden_dim_fcn_2= 100,
                        hidden_dim_fcn_3= 10,
                        dropout_3=0
                    ).to(device)


batch_size = 30
transfer_learning = True
folds = list(range(1, 26)) if transfer_learning else [1, 2, 3, 4, 5]
initial_testing_dataloader = DataLoader(initial_testing, batch_size, shuffle=False)

folds_scores = []  # List to store the scores of each fold
sequences = []     # List to store the corresponding sequences

# Evaluation
start_time = time.time()

for fold in folds:
    weights_file = f"weights/AMP/064/best_model_weights_{fold}.pth"
    
    seqs, test_scores, _ = amp_predict_test(
                                            pepmnet,
                                            initial_testing_dataloader,
                                            device, 
                                            weights_file,
                                            has_targets=has_targets
                                            )
    
    folds_scores.append(np.array(test_scores))  # Convert to array and store
    sequences.append(seqs)  # Store the corresponding sequences

# Convert to a single array of shape (num_folds, N, 3)
folds_scores = np.stack(folds_scores)  # (num_folds, N, 3)
sequences = np.array(sequences)        # (num_folds, N)

# Compute the mean and standard deviation per column
mean_across_folds = np.mean(folds_scores, axis=0)  # Mean per column
std_across_folds = np.std(folds_scores, axis=0)    # Std per column

# Sum the standard deviations across the 3 columns
sum_std_across_folds = np.sum(std_across_folds, axis=1)  

# Create a DataFrame with sequences and average scores
df = pd.DataFrame({
                    "Name": df_initial_sequences_generated['Name'],
                    "Sequence": sequences[0],  
                    "Score_1": mean_across_folds[:, 0],  
                    "Score_2": mean_across_folds[:, 1],  
                    "Score_3": mean_across_folds[:, 2],  
                    "Sum_Std": sum_std_across_folds
                })

# Apply filter: scores greater than 0.7 and below-median Sum_Std
df_filtered = df[
                (df["Score_1"] > 0.7) & 
                (df["Score_2"] > 0.7) & 
                (df["Score_3"] > 0.7) & 
                (df["Sum_Std"] < df["Sum_Std"].median())
                ]

# Sort values by Score_1, then Score_2, then Score_3 in descending order
df_filtered = df_filtered.sort_values(by=["Score_1", "Score_2", "Score_3"], ascending=[False, False, False])

df_filtered.to_excel(f"{experiment}_{string_first_positions}_initial_top_sequences.xlsx", index=False)
print(f"-Top Sequences: {len(df_filtered)}")

end_time = time.time()
elapsed_time = end_time - start_time
hours = int(elapsed_time // 3600)
minutes = int((elapsed_time % 3600) // 60)
seconds = int(elapsed_time % 60)
print(f'Initial Evaluation Runtime: {hours} hours, {minutes} minutes, {seconds} seconds.')


#Interation
testing_datasets = {}

for i in range(3):
    top_10_sequences = df_filtered.head(10)  # TODO QUE SEA RANDOM
    
    all_top_generated_dfs = []
    for index, row in top_10_sequences.iterrows():  # Iterate over the rows of the DataFrame
        seq = row['Sequence']  # Get the sequence
        name = row['Name']     # Get the name associated with that sequence
        
        # Call the 'generate_sequences' function passing both the name and the sequence
        df_top_sequences_generated = generate_sequences(
                                                        parent=seq,
                                                        num_positions=len(remaining_positions),
                                                        positions=remaining_positions,
                                                        amino_acids=amino_acid_list,
                                                        prefix=name  # Pass 'Name' as the prefix
                                                        )
        
        # Append the generated DataFrame to the list
        all_top_generated_dfs.append(df_top_sequences_generated)
    
    df_top_sons_generated = pd.concat(all_top_generated_dfs, ignore_index=True)
    
    # Remove sequences that are in med.school dataset #TODO
    df_top_sons_generated = df_top_sons_generated[~df_top_sons_generated['Sequence'].isin(med_school_sequences)] 
    #Remove duplicates
    df_top_sons_generated = df_top_sons_generated.drop_duplicates(subset='Sequence')
    duplicated_count = df_top_sons_generated.duplicated(subset='Sequence').sum()
    print(f"Duplicados basados en 'Sequence': {duplicated_count}")
    
    df_top_sons_generated.to_excel(f"{experiment}_{string_remaining_positions}_{i}_generated_sequences.xlsx", index=False)
    print(f'-Number of generated sequences: {len(df_top_sons_generated)}')
    
    testing_datasets[f"{i}_testing"] = GeoDataset_1(
                                                    raw_name=f"{experiment}_{string_remaining_positions}_{i}_generated_sequences.xlsx",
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
    
    print(f'Total elapsed time: {hours} hours, {minutes} minutes, {seconds} seconds.')
    print('Number of node features:', dataset.num_features)
    print('Number of edge features:', dataset.num_edge_features)
    
    testing_dataloader = DataLoader(dataset, batch_size, shuffle=False)
    
    folds_scores = []  # List to store the scores of each fold
    sequences = []  # List to store the corresponding sequences
    
    start_time = time.time()
    
    for fold in folds:
        weights_file = f"weights/AMP/064/best_model_weights_{fold}.pth"  #050_5
        
        seqs, test_scores, _ = amp_predict_test(
                                                pepmnet,
                                                testing_dataloader,
                                                device, weights_file,
                                                has_targets=has_targets
                                                )
        
        folds_scores.append(np.array(test_scores))  # Convert to array and store
        sequences.append(seqs)  # Store the corresponding sequences
    
    # Convert to a single array with shape (num_folds, N, 3)
    folds_scores = np.stack(folds_scores)  # (num_folds, N, 3)
    sequences = np.array(sequences)  # (num_folds, N)
    
    # Calculate the mean and standard deviation for each column
    mean_across_folds = np.mean(folds_scores, axis=0)  # Mean per column
    std_across_folds = np.std(folds_scores, axis=0)    # Standard deviation per column
    
    # Sum the standard deviations across the 3 columns
    sum_std_across_folds = np.sum(std_across_folds, axis=1)  
    
    # Create a DataFrame with the sequences and the mean scores
    df = pd.DataFrame({ "Name" : df_top_sons_generated['Name'],
                        "Sequence": sequences[0],  
                        "Score_1": mean_across_folds[:, 0],  
                        "Score_2": mean_across_folds[:, 1],  
                        "Score_3": mean_across_folds[:, 2],  
                        "Sum_Std": sum_std_across_folds
                    })
    
    # Apply filter: scores greater than 0.7 and lower Sum_Std
    df_filtered = df[(df["Score_1"] > 0.8) & (df["Score_2"] > 0.8) & (df["Score_3"] > 0.8) & (df["Sum_Std"] < df["Sum_Std"].median())]
    
    # Sort the values by Score_1 in descending order
    df_filtered = df_filtered.sort_values(by=["Score_1", "Score_2", "Score_3"], ascending=[False, False, False])
    df_filtered.to_excel(f"{experiment}_{string_remaining_positions}_round_{i}_top_sequences.xlsx", index=False)
    print(f"-Top Sequences: {len(df_filtered)}")
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    
    number_of_positions = random.randint(1, 4)
    remaining_positions = generate_random_positions(8, number_of_positions)
    string_remaining_positions = "_".join(map(str, remaining_positions))
    print('New positions: ', remaining_positions )
    
    print(f'Elapsed time: {hours} hours, {minutes} minutes, {seconds} seconds.')


print('///////// DONE /////////')

