#%%
import subprocess
import pandas as pd
import os

pcts =[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
seeds = [42, 123, 999]

for pct in pcts:
    for seed in seeds:
        result = f"261_med_school_13_{pct}%_split{seed}"
        result_directory = f"results/AMP/{result}"

        if not os.path.exists(result_directory):
            os.makedirs(result_directory)
        train_path = f'data/AMP/train_13_{pct}%_split{seed}.xlsx'
        test_path = f'data/AMP/test_13.xlsx' #data/AMP/test_13.xlsx
        TL_model = 'weights/AMP/000_AmpHGT_Ruiz_balanced_300_epoch_70_batch' #best model hasta ahora
        activation_f = "swish"
        
        # Definir los valores de los parámetros
        params = {
            "result": result,
            "train_path": train_path,
            "train_index_x": 3,
            "train_index_y1": 8,
            "train_index_y2": 9,
            "train_index_y3": 10,
            "train_has_targets": True,
            
            "test_path": test_path,
            "test_index_x": 3,
            "test_index_y1": 8,
            "test_index_y2": 9,
            "test_index_y3": 10,
            "test_has_targets": True,
            
            "TL_model": TL_model,
            
            "learning_rate": 1e-3,
            "batch_size": 50,
            
            "transfer_learning": True,
            "tl_type": "atomic_level",
            
            "dropout_1": 0,
            "hidden_dim_nn_1": 20,
            "hidden_dim_nn_2": 20,
            "dropout_2": 0,
            "hidden_dim_gat_0": 50,
            "dropout_3": 0,
            "hidden_dim_fcn_1": 100,
            "hidden_dim_fcn_2": 20,
            "hidden_dim_fcn_3": 10,
            
            "weight_decay": 1e-2,
            "number_of_epochs": 100,
            "penalty_factor": 3,
            "k_folds": 5
        }

        # Construir el comando para ejecutar mr_tunning.py con los argumentos
        command = ["python", "mr_tunnig.py"]
        for param_key, param_value in params.items():
            command.extend([f"--{param_key}", str(param_value)])

        # Guardar los parámetros en CSV
        df = pd.DataFrame(params.items(), columns=["Hyperparameter", "Value"])
        df.to_csv(f"{result_directory}/hyperparameters.csv", index=False)

        # Ejecutar el script
        subprocess.run(command)


# %%
