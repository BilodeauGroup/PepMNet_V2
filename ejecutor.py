#%%
import subprocess

# Definir los valores de los parámetros
result="044" #tiene añadido el peso a la clase positiva

train_path = 'data/AMP/Med_school/train_3.xlsx'
train_index_x = 8
train_index_y1 = 21
train_index_y2 = 22
train_index_y3 = 23
train_has_targets = True

test_path = 'data/AMP/Med_school/test_3.xlsx'
test_index_x = 8
test_index_y1 = 21
test_index_y2 = 22
test_index_y3 = 23
test_has_targets = True

aa_library = 'src/amino_acids.xlsx'

learning_rate = 8e-4 #ITERANDO
batch_size = 100 #ITERANDO
transfer_learning = True

dropout_1 = 0
hidden_dim_nn_1 = 20
hidden_dim_nn_2 = 10
dropout_2 = 0.3
hidden_dim_gat_0 = 50
dropout_3 = 0
hidden_dim_fcn_1 = 200
hidden_dim_fcn_2 = 100
hidden_dim_fcn_3 = 10

weight_decay = 1e-5
number_of_epochs = 500
penalty_factor = 1
k_folds = 5

# Construir el comando para ejecutar `mr_tunning.py` con los argumentos
command = [
    "python", "mr_tunnig.py",
    "--result", str(result),
    "--train_path", str(train_path),
    "--train_index_x", str(train_index_x),
    "--train_index_y1", str(train_index_y1),
    "--train_index_y2", str(train_index_y2),
    "--train_index_y3", str(train_index_y3),
    "--train_has_targets", str(train_has_targets),
    "--test_path", str(test_path),
    "--test_index_x", str(test_index_x),
    "--test_index_y1", str(test_index_y1),
    "--test_index_y2", str(test_index_y2),
    "--test_index_y3", str(test_index_y3),
    "--test_has_targets", str(test_has_targets),
    "--aa_library", str(aa_library),
    "--learning_rate", str(learning_rate),
    "--batch_size", str(batch_size),
    "--transfer_learning", str(transfer_learning),
    "--dropout_1", str(dropout_1),
    "--hidden_dim_nn_1", str(hidden_dim_nn_1),
    "--hidden_dim_nn_2", str(hidden_dim_nn_2),
    "--dropout_2", str(dropout_2),
    "--hidden_dim_gat_0", str(hidden_dim_gat_0),
    "--dropout_3", str(dropout_3),
    "--hidden_dim_fcn_1", str(hidden_dim_fcn_1),
    "--hidden_dim_fcn_2", str(hidden_dim_fcn_2),
    "--hidden_dim_fcn_3", str(hidden_dim_fcn_3),
    "--weight_decay", str(weight_decay),
    "--number_of_epochs", str(number_of_epochs),
    "--penalty_factor", str(penalty_factor),
    "--k_folds", str(k_folds)
]

# Ejecutar `mr_tunning.py`
subprocess.run(command)


    # %%
