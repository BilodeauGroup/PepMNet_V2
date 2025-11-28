#%% 
import os
import pandas as pd
""" 
To process FASTA files in a directory, extract sequences, remove duplicates, and save the results to a CSV file.
This script reads all FASTA files in a specified directory, extracts sequences, removes duplicates, and saves the unique sequences to a CSV file.
It also counts the occurrences of special residues in the sequences and saves this information to another CSV file.
 """
# Directorio que contiene los archivos FASTA
fasta_dir = "fasta_ncaa/"

# Lista para almacenar todas las secuencias
all_sequences = []

# Recorrer todos los archivos en el directorio
for filename in os.listdir(fasta_dir):
    if filename.endswith(".fasta") or filename.endswith(".fa"):
        filepath = os.path.join(fasta_dir, filename)
        with open(filepath, "r") as file:
            current_seq = ""
            for line in file:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        all_sequences.append(current_seq)
                        current_seq = ""
                else:
                    current_seq += line
            if current_seq:
                all_sequences.append(current_seq)  # Agrega la última secuencia

# Crear DataFrame
df = pd.DataFrame({"Sequence": all_sequences})

# Imprimir número total de secuencias antes de eliminar duplicados
print(f"Total sequences before deduplication: {len(df)}")

# Eliminar duplicados
df_unique = df.drop_duplicates()

# Verificar si había duplicados
num_duplicates = len(df) - len(df_unique)
if num_duplicates > 0:
    print(f"Removed {num_duplicates} duplicate sequences.")
else:
    print("No duplicate sequences found.")

# Imprimir número final
print(f"Total unique sequences: {len(df_unique)}")

# Mostrar el DataFrame final si lo deseas
print(df_unique)


import re
from collections import Counter

# Partimos de 'df_unique' ya creado anteriormente
sequences = df_unique["Sequence"].tolist()

# Contador para residuos
residue_counter = Counter()

# Expresión regular para capturar <...> o caracteres individuales
pattern = re.compile(r"<[^>]+>|.")

# Extraer y contar residuos
for seq in sequences:
    tokens = pattern.findall(seq)
    residue_counter.update(tokens)

# Crear DataFrame ordenado alfabéticamente por residuo
residue_df = pd.DataFrame(residue_counter.items(), columns=["Residue", "Count"])
residue_df = residue_df.sort_values(by="Residue").reset_index(drop=True)
residue_df = residue_df.sort_values(by="Count", ascending=False).reset_index(drop=True)


# Obtener nombre del directorio sin la barra final
folder_name = os.path.basename(os.path.normpath(fasta_dir))

# Crear nombre del archivo de salida
output_filename = f"{folder_name}_residues_all.csv"

# Guardar a CSV
residue_df.to_csv(output_filename, index=False)

print(f"✅ Found {len(residue_df)} unique residues.")
print("📁 Residue list with counts saved to 'unique_residues.csv'")


# %%
import os
import re
import pandas as pd
""" 
This script processes FASTA files in a specified directory, extracts sequences, filters them based on allowed special residues, and saves the results to a CSV file.
It also counts the number of sequences per class (positive/negative) based on the file names.   
"""
# Directorio con archivos FASTA
fasta_dir = "testing/"

# Lista blanca de residuos permitidos
allowed_special_residues = {
    "<Asn(D-GlcNAc)>", "<5-OH-LYS>", "<ADMArg>", "<P-Tyr>", "<MET-OXD>", "<D-4-HYP>",
    "<fMet>", "<Br-TRP>", "<Y-SO3H>", "<PYA>", "<DOPA>", "<4-HYP>", "<Se-Cys>", "<IAsp>",
    "<D-Met>", "<D-Ser(Ser)>", "<P-Ser>", "<D-Allo-ILE>", "<D-Trp>", "<Thr-GLC>",
    "<N-Suc-Lys>", "<Ser-GLC>", "<Cys-OMe>", "<IGlu>", "<LYS-(CH3)3>", "<S-Glc-Cys>",
    "<LYS-ACT>", "<D-Thr>", "<Me-Ala>"
}

# Expresión regular para identificar residuos <...>
pattern = re.compile(r"<[^>]+>")

# Almacenar todas las secuencias con su clase
all_data = []

# Recorrer archivos FASTA
for filename in os.listdir(fasta_dir):
    if filename.endswith(".fasta") or filename.endswith(".fa"):
        filepath = os.path.join(fasta_dir, filename)
        
        # Determinar clase según nombre del archivo
        if "positive" in filename.lower():
            class_label = 1
        elif "negative" in filename.lower():
            class_label = 0
        else:
            print(f"⚠️ Archivo '{filename}' no contiene 'positive' ni 'negative'. Se omitirá.")
            continue
        
        # Leer secuencias
        with open(filepath, "r") as file:
            current_seq = ""
            for line in file:
                line = line.strip()
                if line.startswith(">"):
                    if current_seq:
                        all_data.append((current_seq, class_label))
                        current_seq = ""
                else:
                    current_seq += line
            if current_seq:
                all_data.append((current_seq, class_label))

# Crear DataFrame
df = pd.DataFrame(all_data, columns=["Sequence", "Class"])

# Eliminar duplicados
df_unique = df.drop_duplicates()

# Filtrar solo secuencias con residuos permitidos
def is_valid_sequence(seq):
    special_residues = pattern.findall(seq)
    return all(residue in allowed_special_residues for residue in special_residues)

df_filtered = df_unique[df_unique["Sequence"].apply(is_valid_sequence)]

# Contar secuencias por clase
class_counts = df_filtered["Class"].value_counts()
num_pos = class_counts.get(1, 0)
num_neg = class_counts.get(0, 0)

# Mezclar aleatoriamente las filas
df_filtered = df_filtered.sample(frac=1, random_state=42).reset_index(drop=True)


# Obtener nombre del directorio sin la barra final
folder_name = os.path.basename(os.path.normpath(fasta_dir))

# Crear nombre del archivo de salida
output_filename = f"{folder_name}_p_{num_pos}_n_{num_neg}.csv"

# Guardar el DataFrame
df_filtered.to_csv(output_filename, index=False)

# Imprimir resumen
print(f"✅ Filtered sequences saved to '{output_filename}'")
print("📊 Class distribution:")
print(class_counts)


# %%

import pandas as pd
import re
from collections import Counter

""" 
This script reads a CSV file containing sequences, extracts unique residues (including special residues in brackets), counts their occurrences, and saves the results to a new CSV file.
It uses regular expressions to identify residues and handles both special residues in brackets and individual characters.
"""
# Ruta al archivo CSV
csv_file = "fasta_ncaa_p_5873_n_5876.csv"

# Leer el CSV
df = pd.read_csv(csv_file)

# Expresión regular: captura <...> como una unidad o caracteres individuales
# Expresión regular:
# - Captura bloques <...> completos
# - Captura bloques {...} completos
# - O cualquier caracter individual
pattern = re.compile(r"<[^>]+>|\{[^}]+\}|.")

# Contador para frecuencias de residuos
residue_counter = Counter()

# Extraer residuos y contar
for seq in df["Sequence"]:
    tokens = pattern.findall(seq)
    residue_counter.update(tokens)

# Crear DataFrame con residuos y sus frecuencias
residue_df = pd.DataFrame(residue_counter.items(), columns=["Residue", "Count"])
residue_df = residue_df.sort_values(by="Residue").reset_index(drop=True)
residue_df = residue_df.sort_values(by="Count", ascending=False).reset_index(drop=True)
# Guardar como CSV

residue_df.to_csv(f"{csv_file}_residues_filtered.csv", index=False)

# Mensaje final
print(f"✅ Found {len(residue_df)} unique residues.")



# %%
import pandas as pd
""" 
This script reads a CSV file containing sequences, replaces specific special residues with their corresponding short notations, and saves the modified sequences to a new CSV file.
It uses a predefined dictionary to map special residues to their appropiated notation.
"""
# Diccionario de reemplazo
mods = {
    "<Asn(D-GlcNAc)>": "{GlcNAc-asn}",
    "<5-OH-LYS>": "{4&5-hydrox-L}",
    "<ADMArg>": "{asy-dime-R}",
    "<P-Tyr>": "{phospho-Y}",
    "<MET-OXD>": "{M-sulfo}",
    "<D-4-HYP>": "{4-hydrox-p}",
    "<fMet>": "{formyl-M}",
    "<Br-TRP>": "{6-Br-W}",
    "<Y-SO3H>": "{sulfo-Y}",
    "<PYA>": "{pyro-E}",
    "<DOPA>": "{3&4-dihydrox-F}",
    "<4-HYP>": "{4-hydrox-P}",
    "<Se-Cys>": "{seleno-C}",
    "<IAsp>": "{iso-D}",
    "<D-Met>": "m",
    "<D-Ser(Ser)>": "s",
    "<P-Ser>": "{phospho-S}",
    "<D-Allo-ILE>": "{allo-i}",
    "<D-Trp>": "w",
    "<Thr-GLC>": "{GlcNAc-T}",
    "<N-Suc-Lys>": "{succinyl-K}",
    "<Ser-GLC>": "{GlcNAc-S}",
    "<Cys-OMe>": "{C-me}",
    "<IGlu>": "{iso-Q}",
    "<LYS-(CH3)3>": "{trime-L}",
    "<S-Glc-Cys>": "{S-Glc-C}",
    "<LYS-ACT>": "{k-ac}",
    "<D-Thr>": "t",
    "<Me-Ala>": "{dime-A}"
}

# Leer el CSV
df = pd.read_csv("training_p_21865_n_39854.csv")

# Función para reemplazar todas las claves del diccionario en una secuencia
def replace_mods(seq):
    for k, v in mods.items():
        seq = seq.replace(k, v)
    return seq

# Aplicar el reemplazo a la columna 'Sequence'
df["Sequence"] = df["Sequence"].apply(replace_mods)

# Guardar el resultado en un nuevo archivo
df.to_csv("training_p_21865_n_39854_notation_ok.csv", index=False)

# %%
"""
This script processes multiple CSV files, selecting 100 random rows from each file and saving the results to new CSV files.
It raises an error if a file has fewer than 100 rows.
"""
import pandas as pd

# Lista de CSVs a procesar
csv_files = [
    "training_p_21865_n_39854_notation_ok.csv"
]

for csv_file in csv_files:
    # Leer el CSV
    df = pd.read_csv(csv_file)
    
    # Verificar que el CSV tenga al menos 100 filas
    if df.shape[0] < 100:
        raise ValueError(f"El archivo {csv_file} tiene solo {df.shape[0]} filas, no se pueden elegir 100.")
    
    # Seleccionar 100 filas aleatorias
    df_sample = df.sample(n=100, random_state=42).reset_index(drop=True)
    
    # Guardar el resultado
    output_file = f"sample_{csv_file}"
    df_sample.to_csv(output_file, index=False)
    
    print(f"✅ Muestra de {csv_file} creada con 100 filas y guardada como '{output_file}'")


# %%
import csv
import re

"""
This script reads a CSV file containing sequences, searches for a specific letter outside of special residue brackets
(e.g., <...>), and prints the sequences that contain this letter outside of those brackets.
"""
letra_a_buscar = 'v'  # Cambia esto por la letra que deseas buscar

# Patrón para ignorar todo lo que esté dentro de <>
pattern = re.compile(fr"<[^>]+>|{letra_a_buscar}")  # Captura la letra solo si no está dentro de <>

with open('fasta_ncaa_p_5873_n_5876.csv', newline='', encoding='utf-8') as csvfile:
    reader = csv.reader(csvfile)
    next(reader)  # Saltar encabezado si existe
    secuencias_con_letra = []

    for row in reader:
        secuencia = row[0]
        # Encontrar todas las ocurrencias válidas de la letra fuera de <>
        tokens = pattern.findall(secuencia)
        # Filtrar solo las que son la letra buscada (no los bloques <...>)
        letra_outside = [t for t in tokens if t == letra_a_buscar]
        if letra_outside:  # Si hay al menos una ocurrencia fuera de <>
            secuencias_con_letra.append(secuencia)

print(f"Secuencias con '{letra_a_buscar}' fuera de <>:")
for s in secuencias_con_letra:
    print(s)

# %%
import pandas as pd

# Leer los CSV
df1 = pd.read_csv("training_p_21865_n_39854_notation_ok.csv")
df2 = pd.read_csv("testing_p_4914_n_11323_notation_ok.csv")

# Tomar la primera columna de cada CSV
col1_df1 = df1.iloc[:, 0]  # primera columna de df1
col1_df2 = df2.iloc[:, 0]  # primera columna de df2

# Encontrar duplicados (valores comunes)
duplicados = col1_df1[col1_df1.isin(col1_df2)]

if not duplicados.empty:
    print(f"Se encontraron {len(duplicados)} duplicados en la primera columna:")
    print(duplicados)
    
    # Guardar duplicados en un CSV
    duplicados.to_csv("duplicados.csv", index=False, header=["Duplicated_Value"])
    
    # Eliminar duplicados del segundo CSV
    df2_clean = df2[~df2.iloc[:, 0].isin(col1_df1)]
    
    # Guardar el segundo CSV limpio
    df2_clean.to_csv("testing_clean_no_duplicates.csv", index=False)
    print("Duplicados eliminados del segundo CSV y guardado como 'testing_no_duplicates.csv'.")
else:
    print("No se encontraron duplicados en la primera columna entre los dos CSV.")

# %%
