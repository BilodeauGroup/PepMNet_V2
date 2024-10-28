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



# %%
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
