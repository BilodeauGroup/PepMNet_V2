#%%
import time
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader
from torch_geometric.explain import CaptumExplainer, Explainer
from sklearn.model_selection import KFold
from torch.utils.data import  Subset
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
from numpy import sqrt
import os

from src.device import device_info
from src.mr_data import GeoDataset_1
from src.mr_amp_model import amp_pepmnet
from src.mr_amp_process import amp_train, amp_validation, amp_predict_test


# Get device information (GPU or CPU) and set it for model and data
device_information = device_info()
print(device_information)
device = device_information.device

start_time = time.time()

## SET UP DATALOADERS: 

# Load/Processing the dataset using GeoDataset_1, specifying the file paths for train and test datasets
# raw_name: Path to the CSV file containing the data
# index_x: The column index for the sequences in the CSV file
# index_y: The column index for the target property (AMP classification, 1 or 0)
# has_targets: Set to True because this is a supervised task with known targets (AMP classification)

datasets = {
            'tuning': GeoDataset_1(raw_name='data/AMP/Med_school/Datasets(mr_train_2).csv',
                                            root='',
                                            index_x=3,
                                            index_y1=5,
                                            index_y2=10,
                                            index_y3=13,
                                            has_targets= True
                                            ),
            'test': GeoDataset_1(raw_name='data/AMP/Med_school/Datasets(mr_test_2).csv',
                                            root='',
                                            index_x=3,
                                            index_y1=5,
                                            index_y2=10,
                                            index_y3=13,
                                            has_targets= True
                                            )
            }

# Assign the test dataset for later use in model evaluation
med_school_tuning  = datasets['tuning']
med_school_testing = datasets['test']

# Print the number of features for nodes and edges in the graph dataset (important for setting model dimensions)
print('Number of Nodes features: ', med_school_tuning.num_features)
print('Number of Nodes features: ', med_school_tuning.num_edge_features)
print('Number of Amino Acid features: ', len(med_school_tuning.data.aminoacids_features[0][1][0]))

# Calculate time spent on preprocessing the data
finish_time_preprocessing = time.time()
time_preprocessing = (finish_time_preprocessing - start_time) / 60 


# Set model input dimensions based on the number of node and edge features from the dataset
initial_dim_gcn = med_school_tuning.num_features
edge_dim_feature = med_school_tuning.num_edge_features

# Define hidden dimensions 
hidden_dim_nn_1 = 20
hidden_dim_nn_2 = 10

hidden_dim_gat_0 = 50

hidden_dim_fcn_1 = 200
hidden_dim_fcn_2 = 100
hidden_dim_fcn_3 = 10
dropout = 0

# Define a function to initialize the model with the specified architecture and optimizer
def initialize_model(
                    initial_dim_gcn,
                    edge_dim_feature,
                    hidden_dim_nn_1,
                    hidden_dim_nn_2,
                    hidden_dim_gat_0,
                    hidden_dim_fcn_1,
                    hidden_dim_fcn_2,
                    hidden_dim_fcn_3,
                    dropout,

                    learning_rate,
                    weight_decay,
                    seed,
                    transfer_learning,  # Parámetro para hacer Transfer Learning opcional
                    checkpoint_path=None  
                    ):
    
    torch.manual_seed(seed)

    model = amp_pepmnet(
                    initial_dim_gcn,
                    edge_dim_feature,
                    hidden_dim_nn_1,
                    hidden_dim_nn_2,
                    
                    hidden_dim_gat_0,
                    
                    hidden_dim_fcn_1,
                    hidden_dim_fcn_2,
                    hidden_dim_fcn_3,
                    dropout
                    ).to(device)
    
    #Transfer Learning from Pretrained model to ---> fold_i
    if transfer_learning and checkpoint_path:
        print("Transfer Learning: TRUE")
        print(f"Loading model from: {checkpoint_path}")
        
        # Cargar el estado del modelo preentrenado
        pretrained_state_dict = torch.load(checkpoint_path)
        # Filtrar los pesos de la capa 'linear4' del state_dict
        pretrained_state_dict = {k: v for k, v in pretrained_state_dict.items() if "linear4" not in k}
    
        # Cargar el state_dict modificado en el modelo actual
        model.load_state_dict(pretrained_state_dict, strict=False)

    else:
        print("Transfer Learning: False")
        
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    return model, optimizer



#/////////////////// Training /////////////////////////////

result_num = "024"

result_directory = f"results/AMP/{result_num}"
if not os.path.exists(result_directory):
    os.makedirs(result_directory)

weight_directory = f"weights/AMP/{result_num}"
if not os.path.exists(weight_directory):
    os.makedirs(weight_directory)
    
# Set up optimizer:
learning_rate = 1E-3 
weight_decay = 1E-5 
batch_size = 50 #TODO SHOULD BE DIFFERENT!!!?

# Start timing for training process:
test_dataloader = DataLoader(med_school_testing , batch_size, shuffle=False)
start_time_training = time.time()

# Training dataset setup:
number_of_epochs = 500
k_folds = 5  # Number of folds for K-Fold Cross-Validation
kfold = KFold(n_splits=k_folds, shuffle=True, random_state=24)

# List to store validation losses for each fold
fold_val_losses = []
# Seed values for each fold to ensure reproducibility:
seeds = [0,1,3,6,21]

#/// Transfer Learning ///
transfer_learning = True

if transfer_learning:
    pretrained = [1, 2, 3, 4, 5]
else:
    pretrained = [1]

i = 1

# Iterate over the K-Folds
for pretrain in pretrained:
    #TODO
    checkpoint_path = f'weights/AMP/004_model_just_ld_features_full/best_model_weights_fold_{pretrain}.pth' #TODO
    
    for fold, (train_ids, val_ids) in enumerate(kfold.split(med_school_tuning)):
        print(f'/// {pretrain}-Fold {fold+1}/{k_folds}: ///')
        print(f'  Train IDs: {len(train_ids)} samples')
        print(f'  Val IDs:   {len(val_ids)} samples')
        start_time_fold = time.time()
        
        seed = seeds[fold]
        
        # Initialize the model and optimizer for the current fold:
        model, optimizer = initialize_model(
                                            initial_dim_gcn,
                                            edge_dim_feature,
                                            hidden_dim_nn_1,
                                            hidden_dim_nn_2,
                                            hidden_dim_gat_0,
                                            hidden_dim_fcn_1,
                                            hidden_dim_fcn_2,
                                            hidden_dim_fcn_3,
                                            dropout,
                                            
                                            learning_rate,
                                            weight_decay,
                                            seed = seed,
                                            transfer_learning=transfer_learning,  # Cambia a False si no quieres usar Transfer Learning
                                            checkpoint_path=checkpoint_path
                                            )
        
        
        # Create subsets and dataloaders for training and validation:
        train_subsampler = Subset(med_school_tuning, train_ids)
        val_subsampler = Subset(med_school_tuning, val_ids)
        tun_train_dataloader = DataLoader(train_subsampler, batch_size=batch_size, shuffle=True)
        tun_val_dataloader = DataLoader(val_subsampler, batch_size=batch_size, shuffle=True)
        
        # Lists to store losses for training and validation:
        train_losses = []
        val_losses = []
        best_val_loss = float('inf') # Initialize best validation loss with infinity
        best_model_fold = None
        best_epoch = None
        
        # Entrenamiento y validación por épocas
        for epoch in range(1, number_of_epochs+1):
            print(f'  Epoch {epoch}/{number_of_epochs}:')
            
            # Training step:
            model.train()
            train_loss = amp_train(model, device, tun_train_dataloader, optimizer, epoch)
            train_losses.append(train_loss)
            
            # Validation step:
            model.eval()
            val_loss = amp_validation(model, device, tun_val_dataloader, epoch)
            val_losses.append(val_loss)
            
            # Save the best model based on validation loss:
            if val_loss < best_val_loss:
                best_val_loss = val_loss # Update best validation loss
                best_model_fold = model.state_dict() # Save the best model weights
                best_epoch = epoch  # Update the fold index for the best model
        
        # Save the best model weights for the current fold:
        torch.save(best_model_fold, f"{weight_directory}/best_model_weights_{i}.pth")
        print(f'/// Best model {i} saved from epoch {best_epoch} ///')
        
        # Store the best validation loss for the current fold:
        fold_val_losses.append((i, best_val_loss))
        
        # Plot the loss curves for the current fold:
        plt.figure(figsize=(10, 7))
        plt.plot(train_losses, label='Training loss', color='darkorange')
        plt.plot(val_losses, label='Validation loss', color='seagreen')
        plt.title(f'Training and Validation Loss\n Model {i}\nBest Validation Loss: {best_val_loss:.5f}- Epoch {best_epoch+1}', fontsize=17)
        plt.xlabel('Epochs', fontsize=19)
        plt.ylabel('Loss', fontsize=19)
        plt.xticks(fontsize=19)
        plt.yticks(fontsize=19)
        plt.legend(fontsize=14)
        plt.savefig(f'{result_directory}/loss_curve_{i}.png', dpi=216)
        plt.show()
        
        # Importing the best model weights file path for reference:
        
        weights_file = f"{weight_directory}/best_model_weights_{i}.pth"
        
        # ------------------------------------////////// Training set /////////////---------------------------------------------------
        # Predict on the training set using the saved model from the current fold
        training_sequences, training_target, training_pred = amp_predict_test(
                                                                                model,
                                                                                tun_train_dataloader,
                                                                                device,
                                                                                weights_file,  # Use the saved model from the current fold
                                                                                has_targets = True
                                                                                )
        
        # Save a CSV file with the prediction values for the training set
        prediction_train_set = {
                                'Sequence': training_sequences,
                                '% Bacterial Survival (Target)': training_target[0],
                                'MIC-KPN-WT (mg/L) (Target)': training_target[1],
                                'JMI MIC50 (mg/L) (Target)': training_target[2],
                                '% Bacterial Survival (Prediction)': training_pred[0],
                                'MIC-KPN-WT (mg/L) (Prediction)': training_pred[1],
                                'JMI MIC50 (mg/L) (Prediction)': training_pred[2]
                                }
        # Convert the predictions into a DataFrame and save as an Excel file
        df = pd.DataFrame(prediction_train_set)
        df.to_excel(f'{result_directory}/training_prediction_{i}.xlsx', index=False)
        
        # Assuming training_target y training_pred son listas con las predicciones y objetivos para cada propiedad
        properties = ['% Bacterial Survival', 'MIC KPN WT (mg*L-1)', 'JMI MIC50 (mg*L-1)']
        training_targets = [training_target[0], training_target[1], training_target[2]]
        training_preds = [training_pred[0], training_pred[1], training_pred[2]]
        
        # Loop through properties to calculate metrics and plot
        
        # Bucle a través de cada propiedad para calcular métricas y gráficos
        for idx, property_name in enumerate(properties): 
            # Crear data_2 para cada propiedad
            filtering_train = {
                        'Target':training_targets[idx],
                        'Prediction':training_preds[idx]
                        }
            
            df_filtered_train = pd.DataFrame(filtering_train)
            
            # Remover filas con valores 0 en 'Target'
            df_filtered_train = df_filtered_train[df_filtered_train['Target'] != 0]
            
            # Comprobar si quedan datos después de remover las filas con 0
            if df_filtered_train.empty:
                print(f"No data available for property {properties} after removing rows with Target = 0.")
                continue
            
            # Calcular métricas
            r2_train = r2_score(df_filtered_train['Target'], df_filtered_train['Prediction'])
            r_train, _ = pearsonr(df_filtered_train['Target'], df_filtered_train['Prediction'])
            mae_train = mean_absolute_error(df_filtered_train['Target'], df_filtered_train['Prediction'])
            mse_train = mean_squared_error(df_filtered_train['Target'], df_filtered_train['Prediction'])
            rmse_train = sqrt(mse_train)
            
            # Mostrar métricas
            print(f"Metrics for {property_name}:")
            print(f"R²: {r2_train:.4f}, Pearson Correlation: {r_train:.4f}")
            print(f"MAE: {mae_train:.4f}, MSE: {mse_train:.4f}, RMSE: {rmse_train:.4f}")
            
            # Visualización: Scatter Plot para Training Set
            plt.figure(figsize=(5, 5), dpi=300)
            plt.scatter(df_filtered_train['Target'], df_filtered_train['Prediction'], alpha=0.3, color='salmon')
            plt.plot([min(df_filtered_train['Target']), max(df_filtered_train['Target'])],
                    [min(df_filtered_train['Target']), max(df_filtered_train['Target'])],
                    color='steelblue', ls="-", alpha=0.7, linewidth=3.5)
            plt.xlim([min(df_filtered_train['Target']), max(df_filtered_train['Target'])])
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.title(f'Scatter Plot Training Set\n Dataset - {property_name}', fontsize=18, pad=30)
            plt.xlabel(f"True {property_name}", fontsize=18, labelpad=10)
            plt.ylabel(f"Predicted {property_name}", fontsize=18, labelpad=10)
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            
            # Guardar el gráfico
            plt.savefig(f'{result_directory}/training_scatter_{i}_{property_name.replace(" ", "_")}.png', format="png", dpi=300, bbox_inches='tight')
            plt.show()
            plt.close()
        
        # -------------------------------------------- ////////// Validation Set //////////-------------------------------------------------
        # Predict on the validation set using the saved model from the current fold
        validation_sequences, validation_target, validation_pred = amp_predict_test(
                                                                                    model,
                                                                                    tun_val_dataloader,
                                                                                    device,
                                                                                    weights_file,  # Use the saved model from the current fold
                                                                                    has_targets = True
                                                                                    )
        
        # Save a CSV file with the prediction values for the validation set
        prediction_validation_set = {
                                    'Sequence': validation_sequences,
                                    '% Bacterial Survival (Target)': validation_target[0],
                                    'MIC-KPN-WT (mg/L) (Target)': validation_target[1],
                                    'JMI MIC50 (mg/L) (Target)': validation_target[2],
                                    '% Bacterial Survival (Prediction)': validation_pred[0],
                                    'MIC-KPN-WT (mg/L) (Prediction)': validation_pred[1],
                                    'JMI MIC50 (mg/L) (Prediction)': validation_pred[2]
                                    }
        # Convert the predictions into a DataFrame and save as an Excel file
        df = pd.DataFrame(prediction_validation_set)
        df.to_excel(f'{result_directory}/validation_prediction_{i}.xlsx', index=False)
        
        # Assuming validation_target y validation_pred son listas con las predicciones y objetivos para cada propiedad
        
        validation_targets = [validation_target[0], validation_target[1], validation_target[2]]
        validation_preds = [validation_pred[0], validation_pred[1], validation_pred[2]]
        
        # Loop through properties to calculate metrics and plot
        # Loop through properties to calculate metrics and plot
        for idx, property_name in enumerate(properties):  # Cambiado properties[idx] por property_name
            
            filtering_validation = {
                        'Target': validation_targets[idx],
                        'Prediction': validation_preds[idx]
                        }
            
            df_filtered_validation = pd.DataFrame(filtering_validation)
            
            # Remover filas con valores 0 en 'Target'
            df_filtered_validation = df_filtered_validation[df_filtered_validation['Target'] != 0]
            
            # Comprobar si quedan datos después de remover las filas con 0
            if df_filtered_validation.empty:
                print(f"No data available for property {property_name} after removing rows with Target = 0.")
                continue
            
            # Calculate evaluation metrics
            r2_val = r2_score(df_filtered_validation['Target'], df_filtered_validation['Prediction'])
            r_val, _ = pearsonr(df_filtered_validation['Target'], df_filtered_validation['Prediction'])
            mae_val = mean_absolute_error(df_filtered_validation['Target'], df_filtered_validation['Prediction'])
            mse_val = mean_squared_error(df_filtered_validation['Target'], df_filtered_validation['Prediction'])  # squared=False por defecto
            rmse_val = sqrt(mse_val)
            
            # Mostrar métricas
            print(f"Metrics for {property_name}:")
            print(f"R²: {r2_val:.4f}, Pearson Correlation: {r_val:.4f}")
            print(f"MAE: {mae_val:.4f}, MSE: {mse_val:.4f}, RMSE: {rmse_val:.4f}")
            
            # Visualización: Scatter Plot para Validation Set
            plt.figure(figsize=(5, 5), dpi=300)
            plt.scatter(validation_targets[idx], validation_preds[idx], alpha=0.3, color='salmon')
            plt.plot([min(validation_targets[idx]), max(validation_targets[idx])],
                    [min(validation_targets[idx]), max(validation_targets[idx])],
                    color='steelblue', ls="-", alpha=0.7, linewidth=3.5)
            plt.xlim([min(validation_targets[idx]), max(validation_targets[idx])])
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.title(f'Scatter Plot Validation Set\n Dataset - {property_name}', fontsize=18, pad=30)
            plt.xlabel(f"True {property_name}", fontsize=18, labelpad=10)
            plt.ylabel(f"Predicted {property_name}", fontsize=18, labelpad=10)
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            plt.tight_layout()  # Ajusta el diseño para evitar problemas de recorte en el guardado
            
            # Save the plot
            plt.savefig(f'{result_directory}/validation_scatter_{i}_{property_name.replace(" ", "_")}.png', format="png", dpi=300, bbox_inches='tight')
            plt.show()
            plt.close()  # Liberar memoria después de guardar el gráfico
                    #--------------------------------///////////Result DataFrame////////////---------------------------------------
            
            finish_time_training = time.time()
            time_training= (finish_time_training - start_time) / 60  #TODO
            finish_time_fold = time.time()
            total_time = (finish_time_fold - start_time_fold) / 60
            
            # Crear el diccionario original con tus datos y agregar métricas de rendimiento
            data = {
                "Metric": [
                    "node_features",
                    "edge_features",
                    "initial_dim_gcn",
                    "edge_dim_feature",
                    "hidden_dim_nn_1",
                    "hidden_dim_nn_2",
                    "hidden_dim_gat_0",
                    "hidden_dim_fcn_1",
                    "hidden_dim_fcn_2",
                    "hidden_dim_fcn_3",
                    "batch_size",
                    "learning_rate",
                    "weight_decay",
                    "number_of_epochs",
                    "time_preprocessing",
                    "time_training",
                    "total_time",
                    "R2 Train",        # Agregar métricas de rendimiento
                    "Pearson Train",
                    "MAE Train",
                    "MSE Train",
                    "RMSE Train",
                    "R2 Val",
                    "Pearson Val",
                    "MAE Val",
                    "MSE Val",
                    "RMSE Val"
                ],
                "Value": [
                    med_school_tuning.num_features,
                    med_school_tuning.num_edge_features,
                    initial_dim_gcn,
                    edge_dim_feature,
                    hidden_dim_nn_1,
                    hidden_dim_nn_2,
                    hidden_dim_gat_0,
                    hidden_dim_fcn_1,
                    hidden_dim_fcn_2,
                    hidden_dim_fcn_3,
                    batch_size,
                    learning_rate,
                    weight_decay,
                    number_of_epochs,
                    time_preprocessing,
                    time_training,
                    total_time,
                    r2_train,         # Agregar métricas de rendimiento
                    r_train,
                    mae_train,
                    mse_train,
                    rmse_train,
                    r2_val,
                    r_val,
                    mae_val,
                    mse_val,
                    rmse_val
                ],
            }#
            
            df = pd.DataFrame(data)
            df.to_csv(f'{result_directory}/results_{i}_{property_name}.csv', index=False)
        
        
        i+=1


# Extract only the validation losses from the list of tuples
best_fold_val_losses = [val_loss for _, val_loss in fold_val_losses]

# Calculate the average and standard deviation of the validation losses
avg_val_loss = np.mean(best_fold_val_losses)
std_val_loss = np.std(best_fold_val_losses)

# Display the average and standard deviation of the validation losses across all folds
print(f'///// Average validation loss across all folds/////: {avg_val_loss:.7f} ± {std_val_loss:.7f}')

print('\n//////// Testing ///////')


# Determine the number of models based on transfer_learning
if transfer_learning:
    folds = list(range(1, 26))  # 25 models
else:
    folds = list(range(1, 6))   # 5 models

sequences = []
all_targets = [[] for _ in range(3)]  # Para almacenar los objetivos de cada modelo por objetivo
all_predictions = [[] for _ in range(len(folds))]  # Para almacenar las predicciones de cada fold por cada propiedad
start_time_testing = time.time()

# Iterate over the folds to test each model
for fold in folds:
    weights_file = f"{weight_directory}/best_model_weights_{fold}.pth"
    
    # Make predictions on the test set using the loaded model
    test_sequences, test_target, test_pred = amp_predict_test(
                                                            model,
                                                            test_dataloader,
                                                            device,
                                                            weights_file,
                                                            has_targets=True
                                                            )
    
    # Store the sequences only once (from the first fold)
    if not sequences:
        sequences = test_sequences
        for i in range(3): 
            all_targets[i] = test_target[i]  # Guardar los objetivos para cada propiedad
        
    # Guardar las predicciones para cada fold y cada propiedad
    for i in range(3):
        all_predictions[fold - 1].append(test_pred[i])

# Crear un DataFrame para almacenar las secuencias
df_sequences = pd.DataFrame({'Sequence': sequences})

# Crear DataFrames para almacenar los objetivos de cada propiedad
df_targets = pd.DataFrame({
                            '% Bacterial Survival': all_targets[0],
                            'MIC-KPN-WT (mg/L)': all_targets[1],
                            'JMI MIC50 (mg/L)': all_targets[2]
                        })

# Crear DataFrames para almacenar las predicciones de cada fold y propiedad
predictions_per_fold = {f'Fold {fold} Prediction {i+1}': all_predictions[fold-1][i] 
                        for fold in range(1, len(folds)+1) for i in range(3)}

df_predictions = pd.DataFrame(predictions_per_fold)

# Calcular el promedio de las predicciones de los folds para cada propiedad
df_predictions['Average % Bacterial Survival'] = np.mean(
    [df_predictions[f'Fold {fold} Prediction 1'] for fold in folds], axis=0
)
df_predictions['Average MIC-KPN-WT (mg/L)'] = np.mean(
    [df_predictions[f'Fold {fold} Prediction 2'] for fold in folds], axis=0
)
df_predictions['Average JMI MIC50 (mg/L)'] = np.mean(
    [df_predictions[f'Fold {fold} Prediction 3'] for fold in folds], axis=0
)

# Concatenar secuencias, objetivos y predicciones en un solo DataFrame
df = pd.concat([df_sequences, df_targets, df_predictions], axis=1)

# Guardar el DataFrame final como un archivo de Excel
df.to_excel(f'{result_directory}/testing_prediction.xlsx', index=False)



test_targets = all_targets  # Objetivos de prueba
average_predictions = [
    df_predictions['Average % Bacterial Survival'],
    df_predictions['Average MIC-KPN-WT (mg/L)'],
    df_predictions['Average JMI MIC50 (mg/L)']
]

# Loop through properties to calculate metrics and plot
for idx, property_name in enumerate(properties):
    filtering = {
                'Target': test_targets[idx],
                'Prediction': average_predictions[idx]  # Usar average_predictions en vez de validation_preds
                }
    
    df_filtered_test = pd.DataFrame(filtering)
    
    # Remover filas con valores 0 en 'Target'
    df_filtered_test = df_filtered_test[df_filtered_test['Target'] != 0]
    
    # Comprobar si quedan datos después de remover las filas con 0
    if df_filtered_test.empty:
        print(f"No data available for property {property_name} after removing rows with Target = 0.")
        continue
    
    # Calculate evaluation metrics
    r2_test = r2_score(df_filtered_test['Target'], df_filtered_test['Prediction'])
    mae_test = mean_absolute_error(df_filtered_test['Target'], df_filtered_test['Prediction'])
    mse_test = mean_squared_error(df_filtered_test['Target'], df_filtered_test['Prediction'])
    rmse_test = sqrt(mse_test)
    
        # Try to calculate Pearson correlation
    try:
        r_test, _ = pearsonr(df_filtered_test['Target'], df_filtered_test['Prediction'])
        print(f"\n-Metrics for {property_name}:")
        print(f"R²: {r2_test:.4f}, Pearson Correlation: {r_test:.4f}")
    except ValueError:
        print(f"\n-Metrics for {property_name}:")
        print(f"R²: {r2_test:.4f}, Pearson Correlation: Unable to calculate (more data required)")
    
    print(f"MAE: {mae_test:.4f}, MSE: {mse_test:.4f}, RMSE: {rmse_test:.4f}")
    
    # Visualización: Scatter Plot para Test Set
    plt.figure(figsize=(5, 5), dpi=300)
    plt.scatter(df_filtered_test['Target'], df_filtered_test['Prediction'], alpha=0.3, color='salmon')
    plt.plot([min(df_filtered_test['Target']), max(df_filtered_test['Target'])],
                [min(df_filtered_test['Target']), max(df_filtered_test['Target'])],
                color='steelblue', ls="-", alpha=0.7, linewidth=3.5)
    plt.xlim([min(df_filtered_test['Target']), max(df_filtered_test['Target'])])
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.title(f'Scatter Plot Test Set\n Dataset - {property_name}', fontsize=18, pad=30)
    plt.xlabel(f"True {property_name}", fontsize=18, labelpad=10)
    plt.ylabel(f"Predicted {property_name}", fontsize=18, labelpad=10)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()  # Asegura que no haya recortes en el guardado del gráfico
    
    # Save the plot
    plt.savefig(f'{result_directory}/test_scatter_{property_name.replace(" ", "_")}.png', format="png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()  # Liberar memoria después de guardar el gráfico
    finish_time_testing = time.time()
    time_prediction = (finish_time_testing - start_time_testing) / 60
    print('\n//////// Testing Complete ///////')
    print(f'Time for prediction: {time_prediction} minutes')
    # Crear un nuevo diccionario solo con las métricas de prueba
    metrics_data = {
        "Metric": [
            "R2 Test",
            "Pearson Test",
            "MAE Test",
            "MSE Test",
            "RMSE Test"
        ],
        "Value": [
            r2_test,
            r_test,
            mae_test,
            mse_test,
            rmse_test
        ],
    }
    
    # Creating the DataFrame
    metrics_df = pd.DataFrame(metrics_data)
    
    # Saving to a CSV file
    csv_file_path = f"{result_directory}/testing_metrics_{property_name}.csv"
    metrics_df.to_csv(csv_file_path, index=False)


finish_time = time.time()
total_time = (finish_time - start_time) / 60

finish_time_fold = time.time()
total_time = (finish_time_fold - start_time) / 60

print(f"Total Time: {round(total_time,3)}(min) ({round(total_time/(60),3)} h)")

print('\n/////////////// Ready /////////////// ')


# %%
