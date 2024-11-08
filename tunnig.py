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
import os

from src.device import device_info
from src.data import GeoDataset_1
from src.amp_model import amp_pepmnet
from src.amp_process import amp_train, amp_validation, amp_predict_test
from src.amp_evaluation_metrics import amp_evaluate_model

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
            'tuning': GeoDataset_1(raw_name='data/AMP/Med_school/train_3.csv',
                                            root='',
                                            index_x=3,
                                            index_y=-1,
                                            has_targets= True
                                            ),
            'test': GeoDataset_1(raw_name='data/AMP/Med_school/test_3.csv',
                                            root='',
                                            index_x=3,
                                            index_y=-1,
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
        model.load_state_dict(torch.load(checkpoint_path), strict=True)
    else:
        print("Transfer Learning: False")
        
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    return model, optimizer



#/////////////////// Training /////////////////////////////
result_num = "026"

result_directory = f"results/AMP/{result_num}"
if not os.path.exists(result_directory):
    os.makedirs(result_directory)

weight_directory = f"weights/AMP/{result_num}"
if not os.path.exists(weight_directory):
    os.makedirs(weight_directory)

# Set up optimizer:
learning_rate = 1E-4 
weight_decay = 1E-5 
batch_size = 30 #TODO SHOULD BE DIFFERENT!!!?

# Start timing for training process:
test_dataloader = DataLoader(med_school_testing , batch_size, shuffle=False)
start_time_training = time.time()

# Training dataset setup:
number_of_epochs = 500
k_folds = 5  # Number of folds for K-Fold Cross-Validation
kfold = KFold(n_splits=k_folds, shuffle=True, random_state=24)

# List to store validation losses for each fold
fold_val_losses = []
# Classification threshold for AMP prediction:
threshold = 0.5
# Seed values for each fold to ensure reproducibility:
seeds = [0,1,3,6,21]

#/// Transfer Learning ///
transfer_learning = False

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
        training_sequences, training_target, training_logits, training_pred_csv, training_scores = amp_predict_test(
                                                                                                        model,
                                                                                                        tun_train_dataloader,
                                                                                                        device,
                                                                                                        weights_file,  # Use the saved model from the current fold
                                                                                                        threshold,
                                                                                                        has_targets = True
                                                                                                        )
        
        # Save a CSV file with the prediction values for the training set
        prediction_train_set = {
                                'Sequence': training_sequences,
                                'Target': training_target,
                                'Scores': training_scores,
                                'Prediction': training_pred_csv
                                }
        
        # Convert the predictions into a DataFrame and save as an Excel file
        df = pd.DataFrame(prediction_train_set)
        df.to_excel(f'{result_directory}/training_prediction_{i}.xlsx', index=False)
        
        # Evaluate the model on the training set and obtain metrics
        TP_training, TN_training, FP_training, FN_training, ACC_training, PR_training, \
        SN_training, SP_training, F1_training, mcc_training, roc_auc_training, ap_training = \
        amp_evaluate_model(
                            prediction=training_scores,
                            target=training_target,
                            dataset_type=f'training_model_{i}',
                            threshold=threshold,
                            device=device,
                            result_directory=result_directory
                            )
        
        # -------------------------------------------- ////////// Validation Set //////////-------------------------------------------------
        # Predict on the validation set using the saved model from the current fold
        validation_sequences, validation_target, validation_pred, validation_pred_csv, validation_scores = amp_predict_test(
                                                                                                                            model,
                                                                                                                            tun_val_dataloader,
                                                                                                                            device,
                                                                                                                            weights_file,  # Use the saved model from the current fold
                                                                                                                            threshold,
                                                                                                                            has_targets = True
                                                                                                                            )
        
        # Save a CSV file with the prediction values for the validation set
        prediction_validation_set = {
                                    'Sequence': validation_sequences,
                                    'Target': validation_target,
                                    'Scores': validation_scores,
                                    'Prediction': validation_pred_csv
                                    }
        
        df = pd.DataFrame(prediction_validation_set)
        df.to_excel(f'{result_directory}/validation_prediction_{i}.xlsx', index=False)
        
        # Evaluate the model on the validation set and obtain metrics
        TP_validation, TN_validation, FP_validation, FN_validation, ACC_validation, PR_validation, \
        SN_validation, SP_validation, F1_validation, mcc_validation, roc_auc_validation, ap_validation = \
        amp_evaluate_model( 
                            prediction= validation_scores,
                            target=validation_target,
                            dataset_type=f'validation_model_{i}',
                            threshold=threshold,
                            device=device,
                            result_directory=result_directory
                            )
        
        # Print metrics for the training set in this fold
        print(f'///// Model {i} - Training Metrics: //////')
        print(f'  Accuracy: {ACC_training:.4f}')
        print(f'  Precision: {PR_training:.4f}')
        print(f'  Recall: {SN_training:.4f}')
        print(f'  F1-score: {F1_training:.4f}')
        print(f'  MCC: {mcc_training:.4f}')
        print(f'  ROC AUC: {roc_auc_training:.4f}')
        print(f'  Average Precision: {ap_training:.4f}\n')
        
        # Print metrics for the validation set in this fold
        print(f'///// Model {i} - Validation Metrics: /////')
        print(f'  Accuracy: {ACC_validation:.4f}')
        print(f'  Precision: {PR_validation:.4f}')
        print(f'  Recall: {SN_validation:.4f}')
        print(f'  F1-score: {F1_validation:.4f}')
        print(f'  MCC: {mcc_validation:.4f}')
        print(f'  ROC AUC: {roc_auc_validation:.4f}')
        print(f'  Average Precision: {ap_validation:.4f}\n')
        
        finish_time_training = time.time()
        time_training= (finish_time_training - start_time) / 60 
        
        finish_time_fold = time.time()
        total_time = (finish_time_fold - start_time_fold) / 60
        
        #--------------------------------///////////Result DataFrame////////////---------------------------------------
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
            "threshold",
            "TP_training",
            "TN_training",
            "FP_training",
            "FN_training",
            "ACC_training",
            "PR_training",
            "SN_training",
            "SP_training",
            "F1_training",
            "mcc_training",
            "roc_auc_training",
            "avg_precision_training",
            "TP_validation",
            "TN_validation",
            "FP_validation",
            "FN_validation",
            "ACC_validation",
            "PR_validation",
            "SN_validation",
            "SP_validation",
            "F1_validation",
            "mcc_validation",
            "roc_auc_validation",
            "avg_precision_validation",
            "time_preprocessing",
            "time_training",
            "total_time"
            ],
            "Value": [
                med_school_tuning.num_features,
                med_school_tuning.num_edge_features,
                initial_dim_gcn,
                edge_dim_feature ,
                hidden_dim_nn_1 ,
                hidden_dim_nn_2 ,
                hidden_dim_gat_0,
                hidden_dim_fcn_1 ,
                hidden_dim_fcn_2 ,
                hidden_dim_fcn_3 ,
                batch_size,
                learning_rate,
                weight_decay,
                number_of_epochs,
                threshold,
                TP_training,
                TN_training,
                FP_training,
                FN_training,
                ACC_training, 
                PR_training, 
                SN_training, 
                SP_training,
                F1_training,
                mcc_training,
                roc_auc_training,
                ap_training,
                TP_validation,
                TN_validation,
                FP_validation,
                FN_validation,
                ACC_validation, 
                PR_validation, 
                SN_validation, 
                SP_validation,
                F1_validation,
                mcc_validation,
                ap_validation,
                roc_auc_validation,
                time_preprocessing, 
                time_training,
                total_time
            ],
            
        }
        
        df = pd.DataFrame(data)
        df.to_csv(f'{result_directory}/results_{i}.csv', index=False)
        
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

sequences, targets = [], []
all_scores = []
start_time_testing = time.time()

# Iterate over the folds to test each model
for fold in folds:
    weights_file = f"{weight_directory}/best_model_weights_{fold}.pth"
    
    # Make predictions on the test set using the loaded model
    test_sequences, test_target, _, test_pred_csv, test_scores = amp_predict_test(
        model,
        test_dataloader,
        device,
        weights_file,
        threshold,
        has_targets=True
    )
    
    # Store the sequences and targets only once (from the first fold)
    if not sequences:
        sequences = test_sequences
        targets = test_target
        
    # Store the scores of the model for each fold
    all_scores.append(test_scores)

# Generate the column names dynamically based on the number of folds
score_columns = [f'Scores model {i+1}' for i in range(len(folds))]

# Convert the predictions into a DataFrame with scores from all folds
df = pd.DataFrame({
                    'Sequence': sequences,
                    'Target': targets,
                    **{score_columns[i]: all_scores[i] for i in range(len(all_scores))}
                })

# Calculate the average and standard deviation of predictions across the folds
df['Average score'] = df[score_columns].mean(axis=1)
df['Standard deviation'] = df[score_columns].std(axis=1)

# Generate final predictions by rounding the average score based on the threshold
df['Prediction'] = (df['Average score'] >= threshold).astype(int)

# Save the test predictions as an Excel file
df.to_excel(f'{result_directory}/testing_prediction.xlsx', index=False)

finish_time_testing = time.time()
time_prediction = (finish_time_testing - start_time_testing) / 60

# Calculate evaluation metrics for the test set
TP_test, TN_test, FP_test, FN_test, ACC_test, PR_test, \
SN_test, SP_test, F1_test, mcc_test, roc_auc_test, ap_test = amp_evaluate_model(
                                                                                prediction=df['Average score'].values,
                                                                                target=df['Target'].values,
                                                                                dataset_type='testing',
                                                                                threshold=threshold,
                                                                                device=device,
                                                                                result_directory=result_directory
                                                                                )

# Print the test set evaluation metrics
print(f'///// Testing Metrics: //////')
print(f'  Accuracy: {ACC_test:.4f}')
print(f'  Precision: {PR_test:.4f}')
print(f'  Recall: {SN_test:.4f}')
print(f'  F1-score: {F1_test:.4f}')
print(f'  MCC: {mcc_test:.4f}')
print(f'  ROC AUC: {roc_auc_test:.4f}')
print(f'  Average Precision: {ap_test:.4f}\n')

# Defining the metrics and their values
metrics_data = {
                "Metric": [
                            "Accuracy", 
                            "Precision", 
                            "Recall", 
                            "F1-score", 
                            "MCC", 
                            "ROC AUC", 
                            "Average Precision"
                            ],
                    "Value": [
                            ACC_test,
                            PR_test,
                            SN_test,
                            F1_test,
                            mcc_test,
                            roc_auc_test,
                            ap_test,
                            ]
                }

# Creating the DataFrame
metrics_df = pd.DataFrame(metrics_data)

# Saving to a CSV file
csv_file_path = f"{result_directory}/testing_metrics.csv"
metrics_df.to_csv(csv_file_path, index=False)


finish_time = time.time()
total_time = (finish_time - start_time) / 60

finish_time_fold = time.time()
total_time = (finish_time_fold - start_time) / 60

print(f"Total Time: {round(total_time,3)}(min) ({round(total_time/(60),3)} h)")

print('\n/////////////// Ready /////////////// ')


# %%
