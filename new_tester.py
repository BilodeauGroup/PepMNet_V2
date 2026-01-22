#%%
import random
import pandas as pd
import re
import itertools  
from src.new_mr_data import GeoDataset_1  
import time
from torch_geometric.loader import DataLoader
from src.new_mr_amp_model import amp_pepmnet
from src.device import device_info
from src.new_mr_amp_process import amp_predict_test
import numpy as np
import os

from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
import matplotlib.pyplot as plt
from src.new_amp_evaluation_metrics import evaluating_predictions, evaluate_and_save_confusion_matrices, extract_metrics_from_class_report, print_metrics, assign_binary_classes, evaluate_and_save_binary_metrics


device_information = device_info()
device = device_information.device # Assign device (GPU or CPU)
amino_acid_path = 'src/amino_acids.xlsx'
has_targets = False

name_output_csv = 'Candidates_NCAA_substitutions_all_seeds.csv'
model_name = "final_273_atomic_level_drop_0_med_school_15"
result_num = "273_amp_grand_final_balanced"


initial_testing = GeoDataset_1(
                                raw_name='Candidates_NCAA_substitutions.csv', #TODO
                                root='',
                                index_x=0,
                                index_y1=5,
                                index_y2=6,
                                index_y3=7,
                                has_targets=has_targets,
                            )
print('------------------------------')
print('Number of Nodes features: ', initial_testing.num_features)
print('Number of Nodes features: ', initial_testing.num_edge_features)
print('Number of Amino Acid features: ', len(initial_testing.data.aminoacids_features[0][1][0]))

# Model configuration
pepmnet = amp_pepmnet(
                        initial_dim_gcn= initial_testing.num_features,
                        edge_dim_feature= initial_testing.num_edge_features,
                        hidden_dim_nn_1= 20,
                        hidden_dim_nn_2= 20,
                        dropout_1=0,
                        hidden_dim_gat_1=50,
                        dropout_2=0,
                        hidden_dim_fcn_1= 100,
                        hidden_dim_fcn_2= 20,
                        hidden_dim_fcn_3= 10,
                        dropout_3=0
                    ).to(device)

batch_size = 500
transfer_learning = True
folds = list(range(1, 26)) if transfer_learning else [1, 2, 3, 4, 5]
initial_testing_dataloader = DataLoader(initial_testing, batch_size, shuffle=False)

folds_scores = []  # List to store the scores of each fold
sequences = []     # List to store the corresponding sequences
all_scores = [] 
folds_distances = []
folds_latent_vectors = []

# Evaluation
start_time = time.time()

if has_targets:
    result_directory = f"indepen_{result_num}_{name_output_csv}"
    if not os.path.exists(result_directory):
        os.makedirs(result_directory)
    for fold in folds: 
        weights_file = f"weights/AMP/{model_name}/best_model_weights_{fold}.pth"  
        seqs, test_targets, test_scores, predictions_rounded, distants, latent_vectors, test_losses = amp_predict_test(
                                                                                                        pepmnet,
                                                                                                        initial_testing_dataloader,
                                                                                                        device, 
                                                                                                        weights_file,
                                                                                                        has_targets=has_targets,
                                                                                                        append_latent = True
                                                                                                        )
        
        # Store the sequences only once (from the first fold)
        if not sequences:
            sequences = seqs
            all_targets = np.array(test_targets)  # Convertir directamente a un array
        
        # Agregar las predicciones
        all_scores.append(np.vstack(test_scores))
        folds_distances.append(np.array(distants)) 
        folds_latent_vectors.append(np.array(latent_vectors)) 
    
    # Combinar todas las predicciones de los folds horizontalmente
    all_scores = np.hstack(all_scores)
    folds_distances = np.stack(folds_distances) 
    folds_latent_vectors = np.stack(folds_latent_vectors) 
    
    mean_distances_folds = np.mean(folds_distances, axis=0)
    
    #mean_latent_vectors = np.mean(folds_latent_vectors, axis=0) antes estaba tomando el promedio de los vectores latentes
    
    # Suponiendo que folds_latent_vectors ya está definido con forma (F, S, D)
    # F = número de folds, S = número de secuencias, D = dimensión del vector
    # Transponer para poner las secuencias en el primer eje
    reshaped = folds_latent_vectors.transpose(1, 0, 2)  # (S, F, D)
    # Concatenar las representaciones de cada secuencia a lo largo de los folds
    concat_latent_vectors = reshaped.reshape(reshaped.shape[0], -1)  # (S, F * D)
    
    # Crear un DataFrame para almacenar las secuencias
    df_sequences = pd.DataFrame({'Sequence': sequences})
    # Crear DataFrame para los objetivos (targets)
    df_targets = pd.DataFrame({
                            'Target_1': all_targets[:, 0],
                            'Target_2': all_targets[:, 1],
                            'Target_3': all_targets[:, 2],
                                })
    
    df_vectors = pd.DataFrame({
                                "μ_Distances": mean_distances_folds,
                                "μ_latent_vector" : [vec.tolist() for vec in concat_latent_vectors]
                                })
    
    
    # Definir los nombres de las columnas para los folds y propiedades
    columns = [f"Fold_{fold}_Prop_{prop}" for fold in range(1, len(folds) + 1) for prop in range(1, 4)]
    
    # Crear el DataFrame para los scores
    df_scores = pd.DataFrame(all_scores, columns=columns)
    
    for prop in range(1, 4):  # Iterar sobre las propiedades (1, 2, 3)
        df_scores[f'Average Target {prop}'] = np.mean(
                                                    [df_scores[f'Fold_{fold}_Prop_{prop}'] for fold in range(1, len(folds) + 1)], axis=0
                                                    )
    
    # Calcular las predicciones basadas en el promedio con un umbral de 0.5
    for prop in range(1, 4):  # Iterar sobre las propiedades (1, 2, 3)
        df_scores[f'Prediction_{prop}'] = (df_scores[f'Average Target {prop}'] >= 0.5).astype(int)
    
    # Concatenar secuencias, objetivos y predicciones en un solo DataFrame
    df_testing = pd.concat([df_sequences, df_targets, df_vectors, df_scores, ], axis=1)
    
    df_testing.to_csv(f"{name_output_csv}", index=False)
    
    df_testing = evaluating_predictions(df_testing)
    df_testing_full = assign_binary_classes(df_testing)
    df_testing_full.to_excel(f'{result_directory}/{name_output_csv}_full.xlsx', index=False)
    
    i = 1
    full_testing_metrics = evaluate_and_save_binary_metrics( df_testing_full,
                                                            'testing',
                                                            result_directory,
                                                            i)
    testing_mic_conf_matrix, testing_alamar_conf_matrix, testing_mic_class_report, testing_alamar_class_report = evaluate_and_save_confusion_matrices(
                                                                                                                                                df_testing,
                                                                                                                                                'testing',
                                                                                                                                                result_directory,
                                                                                                                                                i
                                                                                                                                                )
    # Extraer métricas para MIC y Alamar para validation
    testing_mic_metrics = extract_metrics_from_class_report(testing_mic_class_report)
    testing_alamar_metrics = extract_metrics_from_class_report(testing_alamar_class_report)


else:
    for fold in folds:
        weights_file = f"weights/AMP/{model_name}/best_model_weights_{fold}.pth"
        
        seqs, test_scores, _ , distants, latent_vectors = amp_predict_test(
                                                                            pepmnet,
                                                                            initial_testing_dataloader,
                                                                            device, 
                                                                            weights_file,
                                                                            has_targets=has_targets,
                                                                            append_latent = True
                                                                            )
        
        folds_scores.append(np.array(test_scores))  # Convert to array and store
        folds_distances.append(np.array(distants)) 
        folds_latent_vectors.append(np.array(latent_vectors)) 
        sequences.append(seqs)  # Store the corresponding sequences
        
    # Convert to a single array of shape (num_folds, N, 3)
    folds_scores = np.stack(folds_scores)  # (num_folds, N, 3)
    folds_distances = np.stack(folds_distances) 
    folds_latent_vectors = np.stack(folds_latent_vectors) 
    
    sequences = np.array(sequences)        # (num_folds, N)
    
    # Compute the mean and standard deviation per column
    mean_across_folds = np.mean(folds_scores, axis=0)  # Mean per column
    std_across_folds = np.std(folds_scores, axis=0)    # Std per column
    # Sum the standard deviations across the 3 columns
    sum_std_across_folds = np.sum(std_across_folds, axis=1)  
    
    mean_distances_folds = np.mean(folds_distances, axis=0)
    
    # Suponiendo que folds_latent_vectors ya está definido con forma (F, S, D)
    # F = número de folds, S = número de secuencias, D = dimensión del vector
    # Transponer para poner las secuencias en el primer eje
    reshaped = folds_latent_vectors.transpose(1, 0, 2)  # (S, F, D)
    # Concatenar las representaciones de cada secuencia a lo largo de los folds
    concat_latent_vectors = reshaped.reshape(reshaped.shape[0], -1)  # (S, F * D)
    
    
    # Create a DataFrame with sequences and average scores
    df = pd.DataFrame({
                        "Sequence": sequences[0],  
                        "μ_Score_1": mean_across_folds[:, 0],  
                        "μ_Score_2": mean_across_folds[:, 1],  
                        "μ_Score_3": mean_across_folds[:, 2],  
                        "Sum_σ": sum_std_across_folds,
                        "μ_Distances": mean_distances_folds,
                        "μ_latent_vector" : [vec.tolist() for vec in concat_latent_vectors]
                    })
    
    df.to_csv(f"{name_output_csv}", index=False)

print('///////// DONE /////////')

#%%