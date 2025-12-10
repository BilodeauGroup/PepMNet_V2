
import os
import logging

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from kneed import KneeLocator
import matplotlib.pyplot as plt
import random
import pandas as pd
import numpy as np
import re
import itertools

def filter_amino_acids(amino_acids_dict, non_natural_amino_acids=False):
    """
    Filtra aminoácidos según si se incluyen naturales solamente o también los modificados.
    
    Args:
        amino_acids_dict (dict): Diccionario de aminoácidos.
        non_natural_amino_acids (bool):
            - False -> solo aminoácidos naturales (keys sin {})
            - True  -> incluye TODOS (naturales + no naturales)
    
    Returns:
        dict: Diccionario filtrado.
    """
    
    # Caso TRUE → devolver directamente filtered_2 (sin importar '{}')
    if non_natural_amino_acids:
        return {
            k: v for k, v in amino_acids_dict.items()
            if v[0] == 'D' and v[-2] == ''
        }
    
    # Caso FALSE → aplicar condiciones extra (equivalente a filtered_1)
    return {
        k: v for k, v in amino_acids_dict.items()
        if '{' not in k and '}' not in k      # natural only
        and v[0] == 'D'                       # quiralidad D
        and v[-2] == ''                       # penúltimo valor vacío
    }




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