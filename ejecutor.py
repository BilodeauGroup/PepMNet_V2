#%%
import subprocess
import pandas as pd
import os

#datasets = {10:247,11:238,12:227,13:217,14:207,15:197,16:187}

#for key, value in datasets.items():
hyperparameters_list = []
tl_type = ["atomic_level"]  #"no_tl", "atomic_level", "amino_level", "atomic_amino_level","full_level"


batch = [10,50,70,100,200] #10,50,70,100,200
learning_rate = [1e-3,5e-4,1e-4,1e-5]#1e-3,5e-4,1e-4, 1e-5
weight_decay = [0, 1e-2,1e-3, 1e-4, 1e-5]#0, 1e-2, 1e-3, 1e-4, 1e-5
penalty_factor = [0,1,2,3]#0,1,2,3
drops = [0, 0.1, 0.2, 0.3, 0.4]

for tl in tl_type:
    for dp1 in drops:
        for dp2 in drops:
            for dp3 in drops:
                result = f"270_{tl}_{dp1}_{dp2}_{dp3}_med_school_13"  #260 el mejor a paratir de ahora, con TL atomic
                result_directory = f"results/AMP/{result}"
                
                if not os.path.exists(result_directory):
                    os.makedirs(result_directory)
                train_path = f'data/AMP/train_13.xlsx'
                test_path = f'data/AMP/test_13.xlsx' #data/AMP/test_13.xlsx
                TL_model = 'weights/AMP/000_AmpHGT_Ruiz_balanced_300_epoch_70_batch' #best model hasta ahora
                activation_f = "swish"
                valor_tl = True if tl != "no_tl" else False
                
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
                    
                    "transfer_learning": valor_tl,
                    "tl_type": f"{tl}",
                    
                    "dropout_1": dp1,
                    "hidden_dim_nn_1": 20,
                    "hidden_dim_nn_2": 20,
                    "dropout_2": dp2,
                    "hidden_dim_gat_0": 50,
                    "dropout_3": dp3,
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
