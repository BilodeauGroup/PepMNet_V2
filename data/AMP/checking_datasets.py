#%%%
import pandas as pd

# Cargar los archivos CSV
train_df = pd.read_csv('Train_clean.csv')
test_df = pd.read_csv('Test_clean.csv')

# Seleccionar solo las 3 primeras columnas de cada DataFrame
train_df = train_df.iloc[:, :3]
test_df = test_df.iloc[:, :3]

# Combinar los dos DataFrames con solo las 3 primeras columnas
combined_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)

# Guardar el DataFrame combinado en un nuevo archivo CSV
combined_df.to_csv('Combined_clean.csv', index=False)


# Contar duplicados en la columna 'Sequence'
duplicados = combined_df.duplicated(subset='Sequence', keep=False)
num_duplicados = duplicados.sum()/2

# Mostrar cuántos duplicados hay
print("Tamano Training: ", train_df .shape[0])
print("Tamano Testing:   ",  test_df.shape[0])
print("Tamano Combined: ", combined_df.shape[0])
print(f"\nTotal de duplicados en la columna 'Sequence': {num_duplicados}")
print("\n Duplicados:")

# Imprimir las secuencias duplicadas
secuencias_duplicadas = combined_df[duplicados]
print("Secuencias duplicadas:")
print(secuencias_duplicadas)

# Remover duplicados y guardar el archivo combinado sin duplicados
combined_no_duplicates = combined_df.drop_duplicates(subset='Sequence', keep='first')
combined_no_duplicates.to_csv('Combined_clean.csv', index=False)

# Mostrar el tamaño del nuevo DataFrame sin duplicados
print(f"\nTamaño del dataset combinado sin duplicados: {combined_no_duplicates.shape[0]}")



# %% ////// Para remover DUPLICADOS /////
import pandas as pd

# Cargar el archivo CSV en un DataFrame
df = pd.read_csv('Med_school/Med_datasets(duplicados).csv')

# Especificar la columna que contiene las secuencias
columna_secuencia = 'Sequence'
# Eliminar espacios en blanco de inicio, final y en medio de la columna de secuencias
df = df.applymap(lambda x: x.replace(' ', '').replace('?', '') if isinstance(x, str) else x)

# Eliminar duplicados exactos basados en la columna especificada (sensible a mayúsculas y minúsculas)
df_sin_duplicados = df.drop_duplicates(subset=[columna_secuencia], keep='first')

# Guardar el DataFrame resultante en un nuevo archivo CSV
df_sin_duplicados.to_csv('Med_school/Med_datasets.csv', index=False)
df_sin_duplicados.to_excel('Med_school/Med_datasets.xlsx', index=False)
print("Las filas duplicadas se han eliminado y el archivo sin duplicados se ha guardado como 'archivo_sin_duplicados.csv'.")



# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Cargar el archivo CSV
file_path = 'Med_school/Datasets(sequences_duplicates).csv'
df = pd.read_csv(file_path)

# Seleccionar las columnas 4, 6 y 11 (índices 3, 5 y 10) y eliminar filas con valores nulos
df = df.iloc[:, [3, 5, 10]].dropna()  # 3, 5 y 10 porque iloc usa índices basados en cero

# Calcular los intervalos de manera automática (en 5 partes iguales)
survival_bins = np.linspace(df.iloc[:, 1].min(), df.iloc[:, 1].max(), 6)  # Columna 6
mic_bins = np.linspace(df.iloc[:, 2].min(), df.iloc[:, 2].max(), 6)       # Columna 11

# Crear etiquetas para los intervalos
survival_labels = [f'{int(survival_bins[i])}-{int(survival_bins[i+1])}' for i in range(len(survival_bins)-1)]
mic_labels = [f'{int(mic_bins[i])}-{int(mic_bins[i+1])}' for i in range(len(mic_bins)-1)]

# Asignar cada valor a un intervalo
df['Survival Group'] = pd.cut(df.iloc[:, 1], bins=survival_bins, labels=survival_labels, include_lowest=True)  # Columna 6
df['MIC Group'] = pd.cut(df.iloc[:, 2], bins=mic_bins, labels=mic_labels, include_lowest=True)                   # Columna 11

# Crear matriz de frecuencias
matrix = df.groupby(['Survival Group', 'MIC Group']).size().unstack(fill_value=0)

# Imprimir las secuencias que no están en la diagonal
for i in range(len(matrix)):
    for j in range(len(matrix)):
        if i != j:  # Solo si no están en la diagonal
            survival_group = matrix.index[i]
            mic_group = matrix.columns[j]
            
            # Obtener las secuencias que corresponden a esta combinación
            sequences = df[(df['Survival Group'] == survival_group) & (df['MIC Group'] == mic_group)][df.columns]
            
            # Imprimir las secuencias encontradas
            for _, row in sequences.iterrows():
                print(f"Survival Group: {survival_group}, MIC Group: {mic_group}, Sequence: {row[0]}, MIC Value: {row[2]}, Bacterial Survival: {row[1]}")

# Graficar la matriz de frecuencias como un mapa de calor con escala logarítmica
plt.figure(figsize=(10, 8))
plt.pcolor(matrix, cmap='YlGnBu', edgecolors='w', linewidths=2, norm=mcolors.LogNorm(vmin=0.1, vmax=matrix.values.max()))
cbar = plt.colorbar()
cbar.set_label('Frequency (Log Scale)', fontsize=16)
cbar.ax.tick_params(labelsize=16)

# Configurar los ejes con las etiquetas de los intervalos
plt.xticks(np.arange(0.5, len(matrix.columns), 1), matrix.columns, rotation=45, fontsize=17)
plt.yticks(np.arange(0.5, len(matrix.index), 1), matrix.index, fontsize=17)

# Añadir los valores numéricos en cada celda
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        plt.text(j + 0.5, i + 0.5, matrix.iloc[i, j], fontsize=19,
                 ha='center', va='center', color='black' if matrix.iloc[i, j] < matrix.values.max()/2 else 'white')

plt.xlabel('MIC (mg/L) Groups', fontsize=19)
plt.ylabel('Bacterial Survival (%) Groups', fontsize=19)
plt.title('Frequency of Bacterial Survival and MIC Groups', fontsize=22)
plt.show()



# %%
import pandas as pd

# Rutas de tus archivos CSV
csv1 = "dataset Ruiz/Combined_clean.csv"
csv2 = "AmpHGT/training_p_21865_n_39854_notation_ok.csv"
csv3 = "AmpHGT/testing_p_4914_n_11323_notation_ok.csv"

# Leemos los CSV
df1 = pd.read_csv(csv1, usecols=[0, 1])   # <-- Solo primeras dos columnas
df2 = pd.read_csv(csv2)
df3 = pd.read_csv(csv3)

# Concatenamos todos en un único dataframe
df = pd.concat([df1, df2, df3], ignore_index=True)

# Número de secuencias iniciales (en la primera columna)
total_inicial = df.iloc[:, 0].shape[0]

# Número de duplicados en la primera columna
duplicados = df.duplicated(subset=df.columns[0]).sum()

# Eliminamos duplicados
df_sin_dup = df.drop_duplicates(subset=df.columns[0])

# Número de secuencias después de remover duplicados
total_final = df_sin_dup.shape[0]

# Conteo de clases (segunda columna: 1 = positiva, 0 = negativa)
positivas = (df_sin_dup.iloc[:, 1] == 1).sum()
negativas = (df_sin_dup.iloc[:, 1] == 0).sum()

print(f"Secuencias iniciales: {total_inicial}")
print(f"Duplicados en la primera columna: {duplicados}")
print(f"Secuencias después de remover duplicados: {total_final}")
print(f"Clase positiva (1): {positivas}")
print(f"Clase negativa (0): {negativas}")

# Guardamos el CSV final limpio
df_sin_dup.to_csv("grand_final_no_duplicates.csv", index=False)


# %%
import pandas as pd
import matplotlib.pyplot as plt

# Leemos el CSV final sin duplicados
df = pd.read_csv("grand_final_no_duplicates_below_100.csv")

# Calculamos el largo de cada secuencia
df['longitud'] = df.iloc[:, 0].apply(len)

# Separamos por clase
df_positivas = df[df.iloc[:, 1] == 1]
df_negativas = df[df.iloc[:, 1] == 0]

# Estadísticas
media_total = df['longitud'].mean()
desviacion_total = df['longitud'].std()

# Graficamos el histograma
plt.figure(figsize=(10,6))
plt.hist(df_negativas['longitud'], bins=30, color='red', alpha=0.3, label='nonAMP')
plt.hist(df_positivas['longitud'], bins=30, color='green', alpha=0.6, label='AMP')


# Líneas de media y ±1 desviación estándar (total)
plt.axvline(media_total, color='blue', linestyle='dashed', linewidth=2, label=f'Average Length = {media_total:.2f}')
#plt.title("Histograma del largo de secuencias por clase")
plt.xlabel("Length ")
plt.ylabel("Frequency")
plt.legend()
plt.show()


# Conteo de clases (segunda columna: 1 = positiva, 0 = negativa)
positives = (df.iloc[:, 1] == 1).sum()
negatives = (df.iloc[:, 1] == 0).sum()

print(f"Total sequences: {df.shape[0]}")
print(f"AMP: {positives}")
print(f"nonAMP: {negatives}")

# Calculate the length of each sequence
df['length'] = df.iloc[:, 0].apply(len)

# Number of sequences with length greater than 100
sequences_over_100 = (df['length'] > 100).sum()
print(f"Sequences with length greater than 100: {sequences_over_100}")



# %%
import pandas as pd

# Leemos el CSV final sin duplicados
df = pd.read_csv("grand_final_no_duplicates.csv")

# Calculamos el largo de cada secuencia
df['longitud'] = df.iloc[:, 0].apply(len)

# Filtramos secuencias con largo <= 100
df_filtrado = df[df['longitud'] <= 100].copy()

# Opcional: eliminamos la columna de longitud si no la necesitamos
df_filtrado.drop(columns=['longitud'], inplace=True)

# Guardamos el nuevo CSV
df_filtrado.to_csv("grand_final_no_duplicates_below_100.csv", index=False)


# %%
