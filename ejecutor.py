#%%
import pandas as pd
import subprocess
import os


# Lista para almacenar los hiperparámetros de cada dataset
hyperparameters_list = []

# Definir los valores de los parámetros
result = f"064"  # Tiene añadido el peso a la clase positiva
result_directory = f"results/AMP/{result}"

if not os.path.exists(result_directory):
    os.makedirs(result_directory)

params = {
    "result": result,
    "train_path": f'data/AMP/Med_school/all.xlsx', #FULLLLLL
    "train_index_x": 9,
    "train_index_y1": 22,
    "train_index_y2": 23,
    "train_index_y3": 24,
    "train_has_targets": True,
    
    "test_path": f'data/AMP/Med_school/test_4.xlsx', #NO SE TESTEO
    "test_index_x": 9,
    "test_index_y1": 22,
    "test_index_y2": 23,
    "test_index_y3": 24,
    "test_has_targets": True,
    
    "aa_library": 'src/amino_acids.xlsx',
    
    "learning_rate": 1e-3, #second best
    "batch_size": 100, #second best
    "transfer_learning": True,
    
    "dropout_1": 0,
    "hidden_dim_nn_1": 20,
    "hidden_dim_nn_2": 10,
    "dropout_2": 0,
    "hidden_dim_gat_0": 50,
    "dropout_3": 0.3,
    "hidden_dim_fcn_1": 200,
    "hidden_dim_fcn_2": 100,
    "hidden_dim_fcn_3": 10,
    
    "weight_decay": 1e-5,
    "number_of_epochs": 300,
    "penalty_factor": 0, #
    "k_folds": 5
}

# Construir el comando para ejecutar `mr_tunning.py` con los argumentos
command = ["python", "mr_tunnig.py"]
for key, value in params.items():
    command.extend([f"--{key}", str(value)])  # Asegura que cada argumento esté separado

# Agregar los parámetros a la lista
df = pd.DataFrame(params.items(), columns=["Hyperparameter", "Value"])
df.to_csv(f"{result_directory}/hyperparameters.csv", index=False)

# Ejecutar el comando
subprocess.run(command)


# %%
