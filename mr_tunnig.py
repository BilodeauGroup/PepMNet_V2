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
from numpy import sqrt
import os
import argparse

from src.device import device_info
from src.new_mr_data import GeoDataset_1
from src.new_mr_amp_model import amp_pepmnet
from src.new_mr_amp_process import amp_train, amp_validation, amp_predict_test
from src.new_amp_evaluation_metrics import evaluating_predictions, evaluate_and_save_confusion_matrices, extract_metrics_from_class_report, print_metrics

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="AMP model training")
    
    # Basic parameters
    parser.add_argument("--result", type=str, required=True, help="ID of the result")
    parser.add_argument("--transfer_learning", type=str, required=True, help="Use transfer learning")
    parser.add_argument("--learning_rate", type=float, required=True, help="Learning rate")
    parser.add_argument("--batch_size", type=int, required=True, help="Batch size")

    # Dataset parameters
    parser.add_argument("--train_path", type=str, required=True, help="Sequence index in training dataset")
    parser.add_argument("--train_index_x", type=int, required=True, help="Feature index in training set")
    parser.add_argument("--train_index_y1", type=int, required=True, help="First target index in training set")
    parser.add_argument("--train_index_y2", type=int, required=True, help="Second target index in training set")
    parser.add_argument("--train_index_y3", type=int, required=True, help="Third target index in training set")
    parser.add_argument("--train_has_targets", type=bool, required=True, help="Indicates if training set has target values")

    parser.add_argument("--test_path", type=str, required=True, help="Sequence index in test dataset")
    parser.add_argument("--test_index_x", type=int, required=True, help="Feature index in test set")
    parser.add_argument("--test_index_y1", type=int, required=True, help="First target index in test set")
    parser.add_argument("--test_index_y2", type=int, required=True, help="Second target index in test set")
    parser.add_argument("--test_index_y3", type=int, required=True, help="Third target index in test set")
    parser.add_argument("--test_has_targets", type=bool, required=True, help="Indicates if test set has target values")

    parser.add_argument("--aa_library", type=str, required=True, help="Path to the amino acid library")

    # Network architecture parameters
    parser.add_argument("--hidden_dim_nn_1", type=int, required=True, help="Hidden dimension of the first neural network layer")
    parser.add_argument("--hidden_dim_nn_2", type=int, required=True, help="Hidden dimension of the second neural network layer")
    parser.add_argument("--hidden_dim_gat_0", type=int, required=True, help="Hidden dimension of the GAT layer")
    parser.add_argument("--hidden_dim_fcn_1", type=int, required=True, help="Hidden dimension of the first FCN layer")
    parser.add_argument("--hidden_dim_fcn_2", type=int, required=True, help="Hidden dimension of the second FCN layer")
    parser.add_argument("--hidden_dim_fcn_3", type=int, required=True, help="Hidden dimension of the third FCN layer")

    # Dropout parameters
    parser.add_argument("--dropout_1", type=float, required=True, help="First dropout value")
    parser.add_argument("--dropout_2", type=float, required=True, help="Second dropout value")
    parser.add_argument("--dropout_3", type=float, required=True, help="Third dropout value")

    # Additional hyperparameters
    parser.add_argument("--weight_decay", type=float, required=True, help="Weight decay factor")
    parser.add_argument("--number_of_epochs", type=int, required=True, help="Number of training epochs")
    parser.add_argument("--penalty_factor", type=float, required=True, help="Penalty factor")
    parser.add_argument("--k_folds", type=int, required=True, help="Number of folds for cross-validation")

    return parser.parse_args()

desempeno =[]

learnings = [1e-3, 5e-3]


for learn in learnings:
    if learn == 1e-3:
        batches = [100]
    else:
        batches = [10,20,30,40,50,60,70,80,90,100]
    
    for batch in batches:
        args = parse_args()
        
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
                    'tuning': GeoDataset_1( raw_name=args.train_path,
                                            root='',
                                            index_x=args.train_index_x,
                                            index_y1=args.train_index_y1,
                                            index_y2=args.train_index_y2,
                                            index_y3=args.train_index_y3,
                                            has_targets= args.train_has_targets,
                                            aa_library = args.aa_library
                                            ),
                    
                    'test': GeoDataset_1(   raw_name=args.test_path,
                                            root='',
                                            index_x=args.test_index_x,
                                            index_y1=args.test_index_y1,
                                            index_y2=args.test_index_y2,
                                            index_y3=args.test_index_y3,
                                            has_targets=args.test_has_targets,
                                            aa_library=args.aa_library
                                            )
                    }
        
        # Assign the test dataset for later use in model evaluation
        med_school_tuning  = datasets['tuning']
        med_school_testing  = datasets['test']
        
        # Print the number of features for nodes and edges in the graph dataset (important for setting model dimensions)
        print('Number of Nodes features: ', med_school_tuning.num_features)
        print('Number of Nodes features: ', med_school_tuning.num_edge_features)
        print('Number of Amino Acid features: ', len(med_school_tuning.data.aminoacids_features[0][1][0]))
        print('------------------------------')
        print('Number of Nodes features: ', med_school_testing.num_features)
        print('Number of Nodes features: ', med_school_testing.num_edge_features)
        print('Number of Amino Acid features: ', len(med_school_testing.data.aminoacids_features[0][1][0]))
        
        # Calculate time spent on preprocessing the data
        finish_time_preprocessing = time.time()
        time_preprocessing = (finish_time_preprocessing - start_time) / 60 
        
        # Set model input dimensions based on the number of node and edge features from the dataset
        initial_dim_gcn = med_school_tuning.num_features
        edge_dim_feature = med_school_tuning.num_edge_features
        
        # Define hidden dimensions 
        hidden_dim_nn_1 = args.hidden_dim_nn_1
        hidden_dim_nn_2 = args.hidden_dim_nn_2
        dropout_1=args.dropout_1
        
        hidden_dim_gat_0 = args.hidden_dim_gat_0
        dropout_2=args.dropout_2
        
        hidden_dim_fcn_1 = args.hidden_dim_fcn_1
        hidden_dim_fcn_2 = args.hidden_dim_fcn_2
        hidden_dim_fcn_3 = args.hidden_dim_fcn_3
        dropout_3 = args.dropout_3
        
        # Define a function to initialize the model with the specified architecture and optimizer
        def initialize_model(
                            initial_dim_gcn,
                            edge_dim_feature,
                            hidden_dim_nn_1,
                            hidden_dim_nn_2,
                            dropout_1,
                            hidden_dim_gat_0,
                            dropout_2,
                            hidden_dim_fcn_1,
                            hidden_dim_fcn_2,
                            hidden_dim_fcn_3,
                            dropout_3,
                            
                            learning_rate,
                            weight_decay,
                            seed,
                            transfer_learning,  # Parámetro para hacer Transfer Learning opcional
                            checkpoint_path=None,
                            scheduler=False  
                            ):
            
            torch.manual_seed(seed)
            
            model = amp_pepmnet(
                            initial_dim_gcn,
                            edge_dim_feature,
                            hidden_dim_nn_1,
                            hidden_dim_nn_2,
                            dropout_1,
                            hidden_dim_gat_0,
                            dropout_2,
                            hidden_dim_fcn_1,
                            hidden_dim_fcn_2,
                            hidden_dim_fcn_3,
                            dropout_3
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
            # Define three StepLR schedulers
            if scheduler:
                warmup_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10.0, gamma=1.8, verbose=True)  # Increase LR every 30 epochs
                down_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.90, verbose=True)  # Decrease LR every 50 epochs
            else:
                warmup_scheduler = None
                down_scheduler = None
                
            return model, optimizer, warmup_scheduler, down_scheduler
        
        
        #/////////////////// Training /////////////////////////////
        
        result_num = f"{args.result}_{learn}_{batch}"
        
        result_directory = f"results/AMP/{result_num}"
        if not os.path.exists(result_directory):
            os.makedirs(result_directory)
            
        weight_directory = f"weights/AMP/{result_num}"
        if not os.path.exists(weight_directory):
            os.makedirs(weight_directory)
        
        # Set up optimizer:
        batch_size = batch
        learning_rate = learn
        weight_decay = args.weight_decay 
        
        # Start timing for training process:
        test_dataloader = DataLoader(med_school_testing , batch_size, shuffle=False) 
        start_time_training = time.time()
        
        # Training dataset setup:
        number_of_epochs = args.number_of_epochs
        penalty_factor = args.penalty_factor
        
        k_folds = args.k_folds  
        kfold = KFold(n_splits=k_folds, shuffle=True, random_state=24)
        
        # List to store validation losses for each fold
        fold_val_losses = []
        # Seed values for each fold to ensure reproducibility:
        seeds = [0, 1, 3, 6, 21]
        
        #/// Transfer Learning ///
        transfer_learning = args.transfer_learning.lower() == 'true'
        scheduler = False #TODO
        if transfer_learning:
            pretrained = [1, 2, 3, 4, 5]
        else:
            pretrained = [1]
            
        i = 1
        
        
        # Iterate over the K-Folds
        for pretrain in pretrained:
            
            #TODO
            checkpoint_path = f'weights/AMP/000_PepMNet_NoN_ft/best_model_weights_fold_{pretrain}.pth'
            
            for fold, (train_ids, val_ids) in enumerate(kfold.split(med_school_tuning)):
                print(f'/// {pretrain}-Fold {fold+1}/{k_folds}: ///')
                print(f'  Train IDs: {len(train_ids)} samples')
                print(f'  Val IDs:   {len(val_ids)} samples')
                start_time_fold = time.time()
                
                seed = seeds[fold]
                
                # Initialize the model and optimizer for the current fold:
                model, optimizer, warmup_scheduler, scheduler = initialize_model(
                                                                                                            initial_dim_gcn,
                                                                                                            edge_dim_feature,
                                                                                                            hidden_dim_nn_1,
                                                                                                            hidden_dim_nn_2,
                                                                                                            dropout_1,
                                                                                                            hidden_dim_gat_0,
                                                                                                            dropout_2,
                                                                                                            hidden_dim_fcn_1,
                                                                                                            hidden_dim_fcn_2,
                                                                                                            hidden_dim_fcn_3,
                                                                                                            dropout_3,
                                                                                                            learning_rate,
                                                                                                            weight_decay,
                                                                                                            seed = seed,
                                                                                                            transfer_learning=transfer_learning,  
                                                                                                            checkpoint_path=checkpoint_path,
                                                                                                            scheduler=scheduler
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
                    train_loss = amp_train(model, device, tun_train_dataloader, optimizer, epoch,  penalty_factor)
                    train_losses.append(train_loss)
                    
                    # Validation step:
                    model.eval()
                    val_loss = amp_validation(model, device, tun_val_dataloader, epoch, penalty_factor)
                    val_losses.append(val_loss)
                    
                    # Apply the appropriate scheduler based on the current epoch
                    if scheduler:
                        if epoch < 70:
                            warmup_scheduler.step()
                        else:
                            scheduler.step()
                    
                    # Save the best model based on validation loss:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss # Update best validation loss
                        best_model_fold = model.state_dict() # Save the best model weights
                        best_epoch = epoch # Update the fold index for the best model
                        if scheduler:
                            best_lr = optimizer.param_groups[0]['lr']
                            print('/// The best LR was ///:', best_lr)
                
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
                training_sequences, training_target, training_scores, training_pred = amp_predict_test(
                                                                                        model,
                                                                                        tun_train_dataloader,
                                                                                        device,
                                                                                        weights_file,  # Use the saved model from the current fold
                                                                                        has_targets = True,
                                                                                        
                                                                                        )
                
                # Crear un DataFrame con los datos procesados
                data_training = {
                                'Sequence': training_sequences,
                                'Target_1': [target[0] for target in training_target],
                                'Target_2': [target[1] for target in training_target],
                                'Target_3': [target[2] for target in training_target],
                                'Score_1': [score[0] for score in training_scores],
                                'Score_2': [score[1] for score in training_scores],
                                'Score_3': [score[2] for score in training_scores],
                                'Prediction_1': [pred[0] for pred in training_pred],
                                'Prediction_2': [pred[1] for pred in training_pred],
                                'Prediction_3': [pred[2] for pred in training_pred],
                                }
                
                # Convert the predictions into a DataFrame and save as an Excel file
                df_training = pd.DataFrame(data_training)
                df_training = evaluating_predictions(df_training)
                df_training.to_excel(f'{result_directory}/training_prediction_{i}.xlsx', index=False)
                
                training_mic_conf_matrix, training_alamar_conf_matrix, training_mic_class_report, training_alamar_class_report = evaluate_and_save_confusion_matrices(
                                                                                                                                                        df_training,
                                                                                                                                                        'training',
                                                                                                                                                        result_directory,
                                                                                                                                                        i
                                                                                                                                                        )
                # Extraer métricas para MIC y Alamar
                training_mic_metrics = extract_metrics_from_class_report(training_mic_class_report)
                training_alamar_metrics = extract_metrics_from_class_report(training_alamar_class_report)
                # Imprimir las métricas
                print("MIC Metrics:")
                print_metrics(training_mic_metrics)
                print("\nAlamar Metrics:")
                print_metrics(training_alamar_metrics)
                # -------------------------------------------- ////////// Validation Set //////////-------------------------------------------------
                # Predict on the validation set using the saved model from the current fold
                validation_sequences, validation_target, validation_scores, validation_pred = amp_predict_test(
                                                                                                                model,
                                                                                                                tun_val_dataloader,
                                                                                                                device,
                                                                                                                weights_file,  # Use the saved model from the current fold
                                                                                                                has_targets=True
                                                                                                                
                                                                                                                )
                
                # Crear un DataFrame con los datos procesados
                data_validation = {
                                    'Sequence': validation_sequences,
                                    'Target_1': [target[0] for target in validation_target],
                                    'Target_2': [target[1] for target in validation_target],
                                    'Target_3': [target[2] for target in validation_target],
                                    'Score_1': [score[0] for score in validation_scores],
                                    'Score_2': [score[1] for score in validation_scores],
                                    'Score_3': [score[2] for score in validation_scores],
                                    'Prediction_1': [pred[0] for pred in validation_pred],
                                    'Prediction_2': [pred[1] for pred in validation_pred],
                                    'Prediction_3': [pred[2] for pred in validation_pred],
                                }
                
                # Convert the predictions into a DataFrame
                df_validation = pd.DataFrame(data_validation)
                df_validation = evaluating_predictions(df_validation)
                df_validation.to_excel(f'{result_directory}/validation_prediction_{i}.xlsx', index=False)
                
                # Generar y guardar las matrices de confusión y métricas
                validation_mic_conf_matrix, validation_alamar_conf_matrix, validation_mic_class_report, validation_alamar_class_report = evaluate_and_save_confusion_matrices(
                                                                                                                                                                            df_validation,
                                                                                                                                                                            'validation',
                                                                                                                                                                            result_directory,
                                                                                                                                                                            i
                                                                                                                                                                            )
                # Extraer métricas para MIC y Alamar para validation
                validation_mic_metrics = extract_metrics_from_class_report(validation_mic_class_report)
                validation_alamar_metrics = extract_metrics_from_class_report(validation_alamar_class_report)
                
                # Imprimir las métricas de validación
                print("\nValidation MIC Metrics:")
                print_metrics(validation_mic_metrics)
                print("\nValidation Alamar Metrics:")
                print_metrics(validation_alamar_metrics)      
                
                #--------------------------------///////////Result DataFrame////////////---------------------------------------
                finish_time_training = time.time()
                time_fold_training= (finish_time_training - start_time) / 60  #TODO
                finish_time_fold = time.time()
                total_time = (finish_time_fold - start_time_fold) / 60
                
                # Agregar las métricas de training y validation al diccionario de datos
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
                        "time_fold_training",
                        "total_time",
                        # Agregar las métricas de MIC para training y validation
                        "Training MIC Accuracy",
                        "Training MIC Avg Precision",
                        "Training MIC Avg Recall",
                        "Training MIC Avg F1 Score",
                        "Training MIC Worse Precision",
                        "Training MIC Worse Recall",
                        "Training MIC Worse F1 Score",
                        "Training MIC Same Precision",
                        "Training MIC Same Recall",
                        "Training MIC Same F1 Score",
                        "Training MIC Better Precision",
                        "Training MIC Better Recall",
                        "Training MIC Better F1 Score",
                        "Validation MIC Accuracy",
                        "Validation MIC Avg Precision",
                        "Validation MIC Avg Recall",
                        "Validation MIC Avg F1 Score",
                        "Validation MIC Worse Precision",
                        "Validation MIC Worse Recall",
                        "Validation MIC Worse F1 Score",
                        "Validation MIC Same Precision",
                        "Validation MIC Same Recall",
                        "Validation MIC Same F1 Score",
                        "Validation MIC Better Precision",
                        "Validation MIC Better Recall",
                        "Validation MIC Better F1 Score",
                        # Agregar las métricas de Alamar para training y validation
                        "Training Alamar Accuracy",
                        "Training Alamar Avg Precision",
                        "Training Alamar Avg Recall",
                        "Training Alamar Avg F1 Score",
                        "Training Alamar NonAMP Precision",
                        "Training Alamar NonAMP Recall",
                        "Training Alamar NonAMP F1 Score",
                        "Training Alamar AMP Precision",
                        "Training Alamar AMP Recall",
                        "Training Alamar AMP F1 Score",
                        "Validation Alamar Accuracy",
                        "Validation Alamar Avg Precision",
                        "Validation Alamar Avg Recall",
                        "Validation Alamar Avg F1 Score",
                        "Validation Alamar NonAMP Precision",
                        "Validation Alamar NonAMP Recall",
                        "Validation Alamar NonAMP F1 Score",
                        "Validation Alamar AMP Precision",
                        "Validation Alamar AMP Recall",
                        "Validation Alamar AMP F1 Score",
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
                        time_fold_training,
                        total_time,
                        # Agregar las métricas de MIC para training
                        training_mic_metrics['accuracy'],
                        training_mic_metrics['avg_precision'],
                        training_mic_metrics['avg_recall'],
                        training_mic_metrics['avg_f1_score'],
                        training_mic_metrics['Worse_precision'],
                        training_mic_metrics['Worse_recall'],
                        training_mic_metrics['Worse_f1_score'],
                        training_mic_metrics['Same_precision'],
                        training_mic_metrics['Same_recall'],
                        training_mic_metrics['Same_f1_score'],
                        training_mic_metrics['Better_precision'],
                        training_mic_metrics['Better_recall'],
                        training_mic_metrics['Better_f1_score'],
                        # Agregar las métricas de MIC para validation
                        validation_mic_metrics['accuracy'],
                        validation_mic_metrics['avg_precision'],
                        validation_mic_metrics['avg_recall'],
                        validation_mic_metrics['avg_f1_score'],
                        validation_mic_metrics['Worse_precision'],
                        validation_mic_metrics['Worse_recall'],
                        validation_mic_metrics['Worse_f1_score'],
                        validation_mic_metrics['Same_precision'],
                        validation_mic_metrics['Same_recall'],
                        validation_mic_metrics['Same_f1_score'],
                        validation_mic_metrics['Better_precision'],
                        validation_mic_metrics['Better_recall'],
                        validation_mic_metrics['Better_f1_score'],
                        # Agregar las métricas de Alamar para training
                        training_alamar_metrics['accuracy'],
                        training_alamar_metrics['avg_precision'],
                        training_alamar_metrics['avg_recall'],
                        training_alamar_metrics['avg_f1_score'],
                        training_alamar_metrics['nonAMP_precision'],
                        training_alamar_metrics['nonAMP_recall'],
                        training_alamar_metrics['nonAMP_f1_score'],
                        training_alamar_metrics['AMP_precision'],
                        training_alamar_metrics['AMP_recall'],
                        training_alamar_metrics['AMP_f1_score'],
                        # Agregar las métricas de Alamar para validation
                        validation_alamar_metrics['accuracy'],
                        validation_alamar_metrics['avg_precision'],
                        validation_alamar_metrics['avg_recall'],
                        validation_alamar_metrics['avg_f1_score'],
                        validation_alamar_metrics['nonAMP_precision'],
                        validation_alamar_metrics['nonAMP_recall'],
                        validation_alamar_metrics['nonAMP_f1_score'],
                        validation_alamar_metrics['AMP_precision'],
                        validation_alamar_metrics['AMP_recall'],
                        validation_alamar_metrics['AMP_f1_score'],
                    ],
                }
                
                
                
                df = pd.DataFrame(data)
                # Redondear la segunda columna (columna "Value") a 4 decimales
                df['Value'] = df['Value'].round(4)
                df.to_csv(f'{result_directory}/results_{i}.csv', index=False)
            
            
                i+=1
                
        # Extract only the validation losses from the list of tuples
        best_fold_val_losses = [val_loss for _, val_loss in fold_val_losses]
        
        # Calculate the average and standard deviation of the validation losses
        avg_val_loss = np.mean(best_fold_val_losses)
        std_val_loss = np.std(best_fold_val_losses)
        desempeno.append([batch_size,learning_rate,avg_val_loss])
        
        # Display the average and standard deviation of the validation losses across all folds
        print(f'///// Average validation loss across all folds/////: {avg_val_loss:.7f} ± {std_val_loss:.7f}')
        
        print('\n//////// Testing ///////')
        
        # Determine the number of models based on transfer_learning
        if transfer_learning:
            folds = list(range(1, 26))  # 25 models
        else:
            folds = list(range(1, 6))   # 5 models
            
        sequences = []
        all_targets = []  # Para almacenar los objetivos de cada modelo
        all_scores = []  # Para almacenar las predicciones de cada fold por cada propiedad
        start_time_testing = time.time()
        
        
        # Iterate over the folds to test each model
        for fold in folds:
            weights_file = f"{weight_directory}/best_model_weights_{fold}.pth"
            
            # Make predictions on the test set using the loaded model
            test_sequences, test_target, test_scores, test_pred = amp_predict_test(
                                                                                    model,
                                                                                    test_dataloader,
                                                                                    device,
                                                                                    weights_file,
                                                                                    has_targets=True
                                                                                    
                                                                                )
                                                                                
            # Store the sequences only once (from the first fold)
            if not sequences:
                sequences = test_sequences
                all_targets = np.array(test_target)  # Convertir directamente a un array
            
            # Agregar las predicciones
            all_scores.append(np.vstack(test_scores))
            
        # Combinar todas las predicciones de los folds horizontalmente
        all_scores = np.hstack(all_scores)
        
        # Crear un DataFrame para almacenar las secuencias
        df_sequences = pd.DataFrame({'Sequence': sequences})
        
        # Crear DataFrame para los objetivos (targets)
        df_targets = pd.DataFrame({
            'Target_1': all_targets[:, 0],
            'Target_2': all_targets[:, 1],
            'Target_3': all_targets[:, 2]
        })
        
        # Definir los nombres de las columnas para los folds y propiedades
        columns = [f"Fold_{fold}_Prop_{prop}" for fold in range(1, len(folds) + 1) for prop in range(1, 4)]
        
        # Crear el DataFrame para los scores
        df_scores = pd.DataFrame(all_scores, columns=columns)
        
        # Calcular el promedio de las predicciones de los folds para cada propiedad
        # Calcular los promedios de las predicciones para cada propiedad en un solo for
        for prop in range(1, 4):  # Iterar sobre las propiedades (1, 2, 3)
            df_scores[f'Average Target {prop}'] = np.mean(
                                                        [df_scores[f'Fold_{fold}_Prop_{prop}'] for fold in range(1, len(folds) + 1)], axis=0
                                                        )
        # Calcular las predicciones basadas en el promedio con un umbral de 0.5
        for prop in range(1, 4):  # Iterar sobre las propiedades (1, 2, 3)
            df_scores[f'Prediction_{prop}'] = (df_scores[f'Average Target {prop}'] >= 0.5).astype(int)
            
        # Concatenar secuencias, objetivos y predicciones en un solo DataFrame
        df_testing = pd.concat([df_sequences, df_targets, df_scores], axis=1)
        df_testing = evaluating_predictions(df_testing)
        
        # Guardar el DataFrame final como un archivo de Excel
        df_testing.to_excel(f'{result_directory}/testing_prediction.xlsx', index=False)
        
        # Generar y guardar las matrices de confusión y métricas
        testing_mic_conf_matrix, testing_alamar_conf_matrix, testing_mic_class_report, testing_alamar_class_report = evaluate_and_save_confusion_matrices(
                                                                                                                                                                    df_testing,
                                                                                                                                                                    'testing',
                                                                                                                                                                    result_directory,
                                                                                                                                                                    i
                                                                                                                                                                    )
        # Extraer métricas para MIC y Alamar para validation
        testing_mic_metrics = extract_metrics_from_class_report(testing_mic_class_report)
        testing_alamar_metrics = extract_metrics_from_class_report(testing_alamar_class_report)
        
        # Imprimir las métricas de validación
        print("\nTesting MIC Metrics:")
        print_metrics(testing_mic_metrics)
        print("\nTesting Alamar Metrics:")
        print_metrics(testing_alamar_metrics)   
        
        # Crear el diccionario de datos para las métricas de testing
        data = {
            "Metric": [
                # Métricas de MIC para testing
                "Testing MIC Accuracy",
                "Testing MIC Avg Precision",
                "Testing MIC Avg Recall",
                "Testing MIC Avg F1 Score",
                "Testing MIC Worse Precision",
                "Testing MIC Worse Recall",
                "Testing MIC Worse F1 Score",
                "Testing MIC Same Precision",
                "Testing MIC Same Recall",
                "Testing MIC Same F1 Score",
                "Testing MIC Better Precision",
                "Testing MIC Better Recall",
                "Testing MIC Better F1 Score",
                # Métricas de Alamar para testing
                "Testing Alamar Accuracy",
                "Testing Alamar Avg Precision",
                "Testing Alamar Avg Recall",
                "Testing Alamar Avg F1 Score",
                "Testing Alamar NonAMP Precision",
                "Testing Alamar NonAMP Recall",
                "Testing Alamar NonAMP F1 Score",
                "Testing Alamar AMP Precision",
                "Testing Alamar AMP Recall",
                "Testing Alamar AMP F1 Score",
            ],
            "Value": [
                # Métricas de MIC para testing
                testing_mic_metrics['accuracy'],
                testing_mic_metrics['avg_precision'],
                testing_mic_metrics['avg_recall'],
                testing_mic_metrics['avg_f1_score'],
                testing_mic_metrics['Worse_precision'],
                testing_mic_metrics['Worse_recall'],
                testing_mic_metrics['Worse_f1_score'],
                testing_mic_metrics['Same_precision'],
                testing_mic_metrics['Same_recall'],
                testing_mic_metrics['Same_f1_score'],
                testing_mic_metrics['Better_precision'],
                testing_mic_metrics['Better_recall'],
                testing_mic_metrics['Better_f1_score'],
                # Métricas de Alamar para testing
                testing_alamar_metrics['accuracy'],
                testing_alamar_metrics['avg_precision'],
                testing_alamar_metrics['avg_recall'],
                testing_alamar_metrics['avg_f1_score'],
                testing_alamar_metrics['nonAMP_precision'],
                testing_alamar_metrics['nonAMP_recall'],
                testing_alamar_metrics['nonAMP_f1_score'],
                testing_alamar_metrics['AMP_precision'],
                testing_alamar_metrics['AMP_recall'],
                testing_alamar_metrics['AMP_f1_score'],
            ],
        }
        
        # Crear el DataFrame
        df_testing = pd.DataFrame(data)
        
        # Redondear la columna "Value" a 4 decimales
        df_testing['Value'] = df_testing['Value'].round(4)
        
        # Guardar el DataFrame como archivo CSV
        df_testing.to_csv(f'{result_directory}/testing_metrics.csv', index=False)
        
        finish_time = time.time()
        total_time = (finish_time - start_time) / 60
        
        finish_time_fold = time.time()
        total_time = (finish_time_fold - start_time) / 60
        
        print(f"Total Time: {round(total_time,3)}(min) ({round(total_time/(60),3)} h)")
        
        print('\n/////////////// Ready /////////////// ')

    print(desempeno)



# %%
