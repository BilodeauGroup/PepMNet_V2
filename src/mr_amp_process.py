
import torch
import torch.nn.functional as F
import numpy as np


def amp_train(
                model,
                device,
                dataloader,
                optim,
                epoch
                ):
    
    model.train()
    
    loss_func = torch.nn.MSELoss(reduction='none') 
    loss_collect = 0
    total_valid_targets = 0
    
    # Looping over the dataloader allows us to pull out input/output data:
    for batch in dataloader:
        # Zero out the optimizer:        
        optim.zero_grad()
        batch = batch.to(device)

        # Make a prediction:
        pred = model(
                    x=batch.x,
                    edge_index=batch.edge_index,
                    edge_attr=batch.edge_attr,
                    idx_batch=batch.batch,
                    cc=batch.cc,
                    monomer_labels=batch.monomer_labels,
                    aminoacids_features=batch.aminoacids_features,
                    amino_index= batch.amino_index
                    )
        
        # Calculate the loss:
        loss_initial = loss_func(pred, batch.y)
        loss_masked = loss_initial*batch.mask
        
        loss = loss_masked.sum() / batch.mask.sum()
        # Backpropagation:
        loss.backward()
        optim.step()
        
        # Calculate the loss and add it to our total loss
        loss_collect += loss.item()  # loss summed across the batch
        total_valid_targets += batch.mask.sum().item()
        
    # Return our normalized losses so we can analyze them later:
    loss_collect /= total_valid_targets if total_valid_targets > 0 else 1
    
    print(
        "Epoch:{}   Training dataset:   Loss per Datapoint: {:.4f}%".format(
            epoch, loss_collect * 100
        )
    ) 
    return loss_collect    

def amp_validation(
                    model,
                    device,
                    dataloader,
                    epoch
                    ):
    model.eval()
    loss_func = torch.nn.MSELoss(reduction='none') 
    loss_collect = 0
    total_valid_targets = 0
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            
            # Make a prediction:
            pred = model(
                        x=batch.x,
                        edge_index=batch.edge_index,
                        edge_attr=batch.edge_attr,
                        idx_batch=batch.batch,
                        cc=batch.cc,
                        monomer_labels=batch.monomer_labels,
                        aminoacids_features=batch.aminoacids_features,
                        amino_index=batch.amino_index
                            )
            
            # Calculate the loss for the batch
            loss_initial = loss_func(pred, batch.y)  # Pérdida por elemento
            loss_masked = loss_initial * batch.mask  # Aplicación de la máscara
            
            loss = loss_masked.sum() / batch.mask.sum()
            # Acumular la pérdida y el número de targets válidos
            
            loss_collect += loss.item() 
            total_valid_targets += batch.mask.sum().item()
    # Cálculo de la pérdida promedio en toda la validación
    # Return our normalized losses so we can analyze them later:
    loss_collect /= total_valid_targets if total_valid_targets > 0 else 1
    
    # Reporte de pérdida
    print(
        "Epoch:{}   Validation dataset: Loss per Datapoint: {:.4f}%".format(
            epoch, loss_collect * 100
        )
    )  
    print('---------------------------------------')  
    
    return loss_collect


def amp_predict_test(
                        model,
                        dataloader,
                        device,
                        weights_file,
                        has_targets
                    ):
    model.eval()
    model.load_state_dict(torch.load(weights_file, map_location=device))
    
    sequences = []
    pred_all = [[], [], []]  # List to hold each column of predictions separately
    targets_all = [[], [], []] if has_targets else None  # List to hold each target output if available
    
    with torch.no_grad():
        # Loop over the dataloader to pull out input/output data:
        for batch in dataloader:
            batch = batch.to(device)
            
            # Make a prediction:
            pred = model(
                x=batch.x,
                edge_index=batch.edge_index,
                edge_attr=batch.edge_attr,
                idx_batch=batch.batch,
                cc=batch.cc,
                monomer_labels=batch.monomer_labels,
                aminoacids_features=batch.aminoacids_features,
                amino_index=batch.amino_index
            )
            
            # Store sequences and predictions by each column
            sequences.extend(batch.sequence)
            pred_all[0].extend(pred[:, 0].cpu().numpy())
            pred_all[1].extend(pred[:, 1].cpu().numpy())
            pred_all[2].extend(pred[:, 2].cpu().numpy())
            
            # Store the targets for each output if available
            if has_targets:
                targets_all[0].extend(batch.y[:, 0].cpu().numpy())
                targets_all[1].extend(batch.y[:, 1].cpu().numpy())
                targets_all[2].extend(batch.y[:, 2].cpu().numpy())
    
    if has_targets:
        return sequences, targets_all, pred_all
    else:
        return sequences, pred_all


