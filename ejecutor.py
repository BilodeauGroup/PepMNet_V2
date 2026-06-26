#%%
# Import necessary libraries for subprocess execution, data processing, and file system operations
import subprocess
import pandas as pd
import os

""" 
# Define available transfer learning types
#for key, value in datasets.items():
hyperparameters_list = []
tl_type = [ "no_tl", "atomic_level", "amino_level", "atomic_amino_level","full_level"] 


# Define hyperparameter ranges for model tuning (currently not used in this execution)
batch = [10,50,70,100,200]
learning_rate = [1e-3,5e-4,1e-4,1e-5]
weight_decay = [0, 1e-2,1e-3, 1e-4, 1e-5]
penalty_factor = [0,1,2,3]
drops = [0, 0.1, 0.2, 0.3, 0.4] 
"""

# Define output directory for results
result = f"test"
result_directory = f"results/AMP/{result}"

# Create output directory if it doesn't exist
if not os.path.exists(result_directory):
    os.makedirs(result_directory)

# Configure transfer learning type and data paths
tl = "atomic_level"
train_path = f'data/AMP/train_13.xlsx' #no public access available
test_path = f'data/AMP/test_13.xlsx'
# Path to pre-trained transfer learning model
TL_model = 'weights/AMP/000_He_and_Ruiz_balanced_300_epoch_70_batch'
activation_f = "swish"
# Boolean flag to enable/disable transfer learning based on tl type
valor_tl = True if tl != "no_tl" else False


# Dictionary containing all model hyperparameters and training configuration
params = {
    # Output and data configuration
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

    # Transfer learning configuration
    "TL_model": TL_model,

    # Training hyperparameters
    "learning_rate": 1e-3,
    "batch_size": 50,

    "transfer_learning": valor_tl,
    "tl_type": f"{tl}",

    # Neural network architecture parameters
    "dropout_1": 0,
    "hidden_dim_nn_1": 20,
    "hidden_dim_nn_2": 20,
    "dropout_2": 0,
    "hidden_dim_gat_0": 50,
    "dropout_3": 0,
    "hidden_dim_fcn_1": 100,
    "hidden_dim_fcn_2": 20,
    "hidden_dim_fcn_3": 10,

    # Regularization and training parameters
    "weight_decay": 1e-2,
    "number_of_epochs": 100,
    "penalty_factor": 3,
    "k_folds": 5
}


# Build command to execute the training script with parameters as command-line arguments
command = ["python", "new_tunnig.py"]
for param_key, param_value in params.items():
    command.extend([f"--{param_key}", str(param_value)])

# Save hyperparameters to CSV for reference and reproducibility
df = pd.DataFrame(params.items(), columns=["Hyperparameter", "Value"])
df.to_csv(f"{result_directory}/hyperparameters.csv", index=False)

# Execute the training script with the specified parameters
subprocess.run(command)


# %%
