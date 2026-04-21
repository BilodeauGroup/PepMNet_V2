#%%
import torch
import torch.nn.functional as F
import numpy as np

def amp_train(
            model,
            device,
            dataloader,
            optim,
            epoch,
            penalty_factor
            ):
    
    model.train()  # Set the model to training mode
    
    loss_weighted_collect = 0  # Variable to accumulate the weighted loss
    total_valid_targets = 0  # Counter for valid examples
    
    # Looping through the dataloader to get input/output data:
    for batch in dataloader:
        optim.zero_grad()  # Zero out the gradients of the optimizer
        batch = batch.to(device)  # Move the batch to the specified device
        # Make predictions using the model:
        pred,_ = model(
                    x=batch.x,
                    edge_index=batch.edge_index,
                    edge_attr=batch.edge_attr,
                    idx_batch=batch.batch,
                    cc=batch.cc,
                    monomer_labels=batch.monomer_labels,
                    aminoacids_features=batch.aminoacids_features,
                    amino_index=batch.amino_index
                    )
        
        # Calculate the loss:
        # Extract targets and predictions for MIC and Alamar
        y_mic, pred_mic = batch.y[:, :2], pred[:, :2] # Targets and predictions for MIC
        y_alamar, pred_alamar = batch.y[:, 2], pred[:, 2] # Targets and predictions for Alamar
        
        # Calculate the loss for MIC:
        if torch.isnan(y_mic).all():  # If all labels are NaN, set loss to 0
            loss_initial_mic = 0
            fn_fp_penalty = 0
        else:
            # Masking: Remove NaN values from the targets
            mask_valid_mic = ~torch.isnan(y_mic).any(dim=1)  # Identify rows with NaN in y_mic
            y_mic_valid = y_mic[mask_valid_mic]  # Filter targets based on the mask
            pred_mic_valid = pred_mic[mask_valid_mic]  # Filter predictions based on the mask
            
            # Count the number of positives and negatives per class for MIC
            num_positives_mic = torch.sum(y_mic_valid, dim=0)  # Count positives in each column
            num_negatives_mic = y_mic_valid.shape[0] - num_positives_mic  # Count negatives in each column
            
            pos_weight_mic = torch.zeros_like(num_negatives_mic) 
            for i in range(num_positives_mic.shape[0]):
                if num_positives_mic[i] > 0:
                    pos_weight_mic[i] = num_negatives_mic[i] / num_positives_mic[i]  # Peso para MIC
                else:
                    pos_weight_mic[i] = 0  # Peso cero si no hay positivos
            
            # Loss function
            loss_func_mic = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_mic)  # Loss for MIC
            loss_initial_mic = loss_func_mic(pred_mic_valid, y_mic_valid)
            
            pred_mic_binary = (torch.sigmoid(pred_mic_valid) > 0.7).float()
            
            #False Negatives:
            mask_target_11 = (y_mic_valid[:, 0] == 1) & (y_mic_valid[:, 1] == 1)
            mask_pred_10 = torch.all(pred_mic_binary == torch.tensor([1, 0], device=pred_mic_binary.device), dim=1)
            mask_pred_00 = torch.all(pred_mic_binary == torch.tensor([0, 0], device=pred_mic_binary.device), dim=1)
            mask_pred_10_or_00 = mask_pred_10 | mask_pred_00
            
            false_negatives_11 = (mask_target_11 & mask_pred_10_or_00).sum().float()
            
            #Falses Positives:
            mask_target_10 = (y_mic_valid[:, 0] == 1) & (y_mic_valid[:, 1] == 0)
            mask_target_00 = (y_mic_valid[:, 0] == 0) & (y_mic_valid[:, 1] == 0)
            mask_target_10_or_00 = mask_target_10 | mask_target_00
            mask_pred_11 = torch.all(pred_mic_binary == torch.tensor([1, 1], device=pred_mic_binary.device), dim=1)
            
            false_positives_11 = (mask_target_10_or_00 & mask_pred_11).sum().float()
            
            #Penalty for FP and FN in class [1,1]:
            total_mic_samples = mask_valid_mic.sum().item()
            fn_fp_penalty = penalty_factor * ((false_negatives_11  + false_positives_11) / total_mic_samples)
        
        # Calculate the loss for Alamar:
        if torch.isnan(y_alamar).all():  # If all labels are NaN, set loss to 0
            loss_initial_alamar = 0
            weight_MIC = weight_alamar = 1
        else:
            mask_valid_alamar = ~torch.isnan(y_alamar)  # Filter rows with NaN in y_alamar
            y_alamar_valid = y_alamar[mask_valid_alamar]  # Filter targets based on the mask
            pred_alamar_valid = pred_alamar[mask_valid_alamar]  # Filter predictions based on the mask
            
            # Count the number of positives and negatives per class for Alamar
            num_positives_alamar = (y_alamar_valid== 1).sum().item()  # Count positives in Alamar
            num_negatives_alamar = (y_alamar_valid == 0).sum().item()  # Count negatives in Alamar
            
            # Class weights:
            # Avoid division by zero:
            if num_positives_alamar > 0:
                pos_weight_alamar = num_negatives_alamar / num_positives_alamar  # Weight for Alamar
            else:
                pos_weight_alamar = 0  # Zero weight if no positives
            
            # Loss function
            loss_func_alamar = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_alamar]).to(device))  # Loss for Alamar
            loss_initial_alamar = loss_func_alamar(pred_alamar_valid, y_alamar_valid)
            
            # Loss weights:
            weight_MIC = mask_valid_alamar.sum().item()/len(batch) # MIC weight
            weight_alamar = 1 - weight_MIC  # Alamar weight (complementary to MIC)
        
        # Calculate the total weighted loss:
        weighted_loss = (weight_MIC * loss_initial_mic) + (weight_alamar * loss_initial_alamar) + fn_fp_penalty
        
        # Backpropagation:
        weighted_loss.backward()  # Compute gradients
        optim.step()  # Update model parameters
        
        # Count the number of valid targets in the batch (inverse of the mask):
        total_valid_targets += (~batch.mask).sum().item()  # Total valid examples in the batch
        
        # Accumulate the weighted loss:
        loss_weighted_collect += weighted_loss.item()  # Accumulate loss across the batch
    
    # Normalize the accumulated loss by the total valid targets:
    loss_weighted_collect /= total_valid_targets if total_valid_targets > 0 else 1  # Avoid division by zero
    
    print(
        "Epoch:{}   Training dataset:   Loss per Datapoint: {:.4f}%".format(
            epoch, loss_weighted_collect * 100  # Display the loss per datapoint
        )
    ) 
    
    return loss_weighted_collect  # Return the average loss across the epoch


def amp_validation(
                    model,
                    device,
                    dataloader,
                    epoch,
                    penalty_factor,
                    ):
    
    model.eval()  # Cambiar a modo evaluación
    loss_weighted_collect = 0
    total_valid_targets = 0  # Contador de los ejemplos válidos
    
    with torch.no_grad():  # No se necesita calcular gradientes en validación
        for batch in dataloader:
            batch = batch.to(device)
            
            # Realizar la predicción
            pred,_ = model(
                        x=batch.x,
                        edge_index=batch.edge_index,
                        edge_attr=batch.edge_attr,
                        idx_batch=batch.batch,
                        cc=batch.cc,
                        monomer_labels=batch.monomer_labels,
                        aminoacids_features=batch.aminoacids_features,
                        amino_index=batch.amino_index
                        )
            
            # Calculate the loss:
            # Extract targets and predictions for MIC and Alamar
            y_mic, pred_mic = batch.y[:, :2], pred[:, :2] # Targets and predictions for MIC
            y_alamar, pred_alamar = batch.y[:, 2], pred[:, 2] # Targets and predictions for Alamar
            
            # Calculate the loss for MIC:
            if torch.isnan(y_mic).all():  # If all labels are NaN, set loss to 0
                loss_initial_mic = 0
                fn_fp_penalty = 0
            else:
                # Masking: Remove NaN values from the targets
                mask_valid_mic = ~torch.isnan(y_mic).any(dim=1)  # Identify rows with NaN in y_mic
                y_mic_valid = y_mic[mask_valid_mic]  # Filter targets based on the mask
                pred_mic_valid = pred_mic[mask_valid_mic]  # Filter predictions based on the mask
                
                # Count the number of positives and negatives per class for MIC
                num_positives_mic = torch.sum(y_mic_valid, dim=0)  # Count positives in each column
                num_negatives_mic = y_mic_valid.shape[0] - num_positives_mic  # Count negatives in each column
                
                pos_weight_mic = torch.zeros_like(num_negatives_mic)
                for i in range(num_positives_mic.shape[0]):
                    if num_positives_mic[i] > 0:
                        pos_weight_mic[i] = num_negatives_mic[i] / num_positives_mic[i]  # Peso para MIC
                    else:
                        pos_weight_mic[i] = 0  # Peso cero si no hay positivos
                
                # Loss function
                loss_func_mic = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_mic)  # Loss for MIC
                loss_initial_mic = loss_func_mic(pred_mic_valid, y_mic_valid)
                
                pred_mic_binary = (torch.sigmoid(pred_mic_valid) > 0.7).float()
                
                #False Negatives:
                mask_target_11 = (y_mic_valid[:, 0] == 1) & (y_mic_valid[:, 1] == 1)
                mask_pred_10 = torch.all(pred_mic_binary == torch.tensor([1, 0], device=pred_mic_binary.device), dim=1)
                mask_pred_00 = torch.all(pred_mic_binary == torch.tensor([0, 0], device=pred_mic_binary.device), dim=1)
                mask_pred_10_or_00 = mask_pred_10 | mask_pred_00
                
                false_negatives_11 = (mask_target_11 & mask_pred_10_or_00).sum().float()
                
                #Falses Positives:
                mask_target_10 = (y_mic_valid[:, 0] == 1) & (y_mic_valid[:, 1] == 0)
                mask_target_00 = (y_mic_valid[:, 0] == 0) & (y_mic_valid[:, 1] == 0)
                mask_target_10_or_00 = mask_target_10 | mask_target_00
                mask_pred_11 = torch.all(pred_mic_binary == torch.tensor([1, 1], device=pred_mic_binary.device), dim=1)
                
                false_positives_11 = (mask_target_10_or_00 & mask_pred_11).sum().float()
                
                #Penalty for FP and FN in class [1,1]:
                total_mic_samples = mask_valid_mic.sum().item()
                fn_fp_penalty = penalty_factor * ((false_negatives_11  + false_positives_11) / total_mic_samples)
            
            # Calculate the loss for Alamar:
            if torch.isnan(y_alamar).all():  # If all labels are NaN, set loss to 0
                loss_initial_alamar = 0
                weight_MIC = weight_alamar = 1
            else:
                mask_valid_alamar = ~torch.isnan(y_alamar)  # Filter rows with NaN in y_alamar
                y_alamar_valid = y_alamar[mask_valid_alamar]  # Filter targets based on the mask
                pred_alamar_valid = pred_alamar[mask_valid_alamar]  # Filter predictions based on the mask
                
                # Count the number of positives and negatives per class for Alamar
                num_positives_alamar = (y_alamar_valid== 1).sum().item()  # Count positives in Alamar
                num_negatives_alamar = (y_alamar_valid == 0).sum().item()  # Count negatives in Alamar
                
                # Class weights:
                # Avoid division by zero:
                if num_positives_alamar > 0:
                    pos_weight_alamar = num_negatives_alamar / num_positives_alamar  # Weight for Alamar
                else:
                    pos_weight_alamar = 0  # Zero weight if no positives
                
                # Loss function
                loss_func_alamar = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_alamar]).to(device))  # Loss for Alamar
                loss_initial_alamar = loss_func_alamar(pred_alamar_valid, y_alamar_valid)
                # Loss weights:
                weight_MIC = mask_valid_alamar.sum().item()/len(batch) # MIC weight
                weight_alamar = 1 - weight_MIC  # Alamar weight (complementary to MIC)
            
            # Calculate the total weighted loss:
            weighted_loss = (weight_MIC * loss_initial_mic) + (weight_alamar * loss_initial_alamar) + fn_fp_penalty
            
            # Acumular la pérdida y el número de ejemplos válidos
            total_valid_targets += (~batch.mask).sum().item()  # Contar ejemplos válidos en el batch
            loss_weighted_collect += weighted_loss.item()  # Pérdida acumulada en el batch
    
    # Normalizar la pérdida acumulada por el número total de ejemplos válidos
    loss_weighted_collect /= total_valid_targets if total_valid_targets > 0 else 1
    
    # Reporte de la pérdida
    print(
        "Epoch:{}   Validation dataset: Loss per Datapoint: {:.4f}%".format(
            epoch, loss_weighted_collect * 100
        )
    )  
    print('---------------------------------------')
    
    return loss_weighted_collect




def amp_predict_test(
                        model,
                        dataloader,
                        device,
                        weights_file,
                        has_targets,
                        append_latent,
                    ):
    model.eval()
    model.load_state_dict(torch.load(weights_file, map_location=device))
    
    sequences = []
    predictions_rounded = []  # List to hold each column of predictions separately
    scores = []
    targets_all = [] if has_targets else None  # List to hold each target output if available
    latent_vectors = [] if append_latent else None
    losses = []
    
    with torch.no_grad():
        # Loop over the dataloader to pull out input/output data:
        for batch in dataloader:
            batch = batch.to(device)
            
            # Make a prediction:
            pred, latents = model(
                                x=batch.x,
                                edge_index=batch.edge_index,
                                edge_attr=batch.edge_attr,
                                idx_batch=batch.batch,
                                cc=batch.cc,
                                monomer_labels=batch.monomer_labels,
                                aminoacids_features=batch.aminoacids_features,
                                amino_index=batch.amino_index
                                )
            
            score = torch.sigmoid(pred)  # Convert to probabilities
            scores.extend(score.cpu().numpy())
            
            if append_latent:
                latent_vectors.extend(np.round(latents.cpu().numpy().astype(np.float64), 3)) #
            
            pred_rounded = torch.where(
                                        score > 0.60,
                                        torch.tensor(1.0, device=device),
                                        torch.tensor(0.0, device=device)
                                        ).cpu().numpy()
            
            predictions_rounded.extend(pred_rounded)
            
            # Store sequences and predictions by each column
            sequences.extend(batch.sequence)
            
            # Store the targets for each output if available
            if has_targets:
                # =========================
                # LOSS POR MUESTRA (MIC + ALAMAR)
                # =========================

                loss_func_mic = torch.nn.BCEWithLogitsLoss(reduction='none')
                loss_func_alamar = torch.nn.BCEWithLogitsLoss(reduction='none')

                y_mic, pred_mic = batch.y[:, :2], pred[:, :2]
                y_alamar, pred_alamar = batch.y[:, 2], pred[:, 2]

                batch_size = batch.y.size(0)

                # Inicializar tensores por muestra
                loss_mic_per_seq = torch.zeros(batch_size, device=pred.device)
                loss_alamar_per_seq = torch.zeros(batch_size, device=pred.device)

                # ===== MIC =====
                mask_valid_mic = ~torch.isnan(y_mic).any(dim=1)
                if mask_valid_mic.any():
                    y_mic_valid = y_mic[mask_valid_mic]
                    pred_mic_valid = pred_mic[mask_valid_mic]

                    per_sample_loss_mic = loss_func_mic(
                                                        pred_mic_valid,
                                                        y_mic_valid
                                                        ).mean(dim=1)

                    loss_mic_per_seq[mask_valid_mic] = per_sample_loss_mic

                # ===== ALAMAR =====
                mask_valid_alamar = ~torch.isnan(y_alamar)
                if mask_valid_alamar.any():
                    y_alamar_valid = y_alamar[mask_valid_alamar]
                    pred_alamar_valid = pred_alamar[mask_valid_alamar]

                    per_sample_loss_alamar = loss_func_alamar(
                                                            pred_alamar_valid,
                                                            y_alamar_valid
                                                        )

                    loss_alamar_per_seq[mask_valid_alamar] = per_sample_loss_alamar

                # ===== TOTAL =====
                loss_total_per_seq = loss_mic_per_seq + loss_alamar_per_seq

                # Guardar como lista de 3 valores
                for i in range(batch_size):
                    losses.append([
                        float(loss_total_per_seq[i].item()),
                        float(loss_mic_per_seq[i].item()),
                        float(loss_alamar_per_seq[i].item())
                    ])

                targets_all.extend(batch.y.cpu().numpy())
    
    
    latent_vector = latent_vectors[0] #d8
    distances = [euclidean_distance(vec, latent_vector) for vec in latent_vectors]
    
    if has_targets:
        return sequences, targets_all, scores, predictions_rounded, distances, latent_vectors, losses
    else:
        return sequences, scores, predictions_rounded, distances, latent_vectors


def euclidean_distance(np_vec1, np_vec2):
    # Calcular la distancia euclidiana
    distance = np.linalg.norm(np_vec1 - np_vec2)
    
    return distance

