
#%%
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, ARMAConv
from torch_geometric.nn import aggr
from torch_scatter import scatter


#Hierarchical Graph Neural Network
class amp_pepmnet(torch.nn.Module):
    def __init__(self,
                initial_dim_gcn, # Input feature dimension for the GCN layers
                edge_dim_feature, # Edge feature dimension
                hidden_dim_nn_1, # Hidden layer dimension for the first NNConv
                hidden_dim_nn_2, # Hidden layer dimension for the second NNConv
                dropout_1,
                hidden_dim_gat_1, # Hidden layer dimension for the ARMAConv layer
                dropout_2,
                hidden_dim_fcn_1, # Hidden layer dimension for the first fully connected layer
                hidden_dim_fcn_2, # Hidden layer dimension for the second fully connected layer
                hidden_dim_fcn_3, # Hidden layer dimension for the third fully connected layer
                dropout_3  ,
                beta = 1.0
                ):
        super(amp_pepmnet, self).__init__()
        
        self.beta = nn.Parameter(torch.tensor(beta, requires_grad = True)) #TODO una misma beta? una por nivel?
        
        # First graph convolution layer (NNConv)
        self.nn_conv_1 = NNConv(initial_dim_gcn, hidden_dim_nn_1,
                                nn=torch.nn.Sequential(torch.nn.Linear(edge_dim_feature, initial_dim_gcn * hidden_dim_nn_1)), 
                                aggr='add' )
        
        # Second graph convolution layer (NNConv)
        self.nn_conv_2 = NNConv(hidden_dim_nn_1, hidden_dim_nn_2,
                                nn=torch.nn.Sequential(torch.nn.Linear(edge_dim_feature, hidden_dim_nn_1 * hidden_dim_nn_2)), 
                                aggr='add')
        
        self.dropout_1= nn.Dropout(dropout_1)
        
        self.readout_atom = atom_readout()
        
        # ARMAConv layer for graph convolution at the amino acid level
        # The "9" is added to the feature dimension when amino acid features are concatenated
        self.nn_gat_1 = ARMAConv(hidden_dim_nn_2+2, hidden_dim_gat_1, num_stacks = 3, dropout=dropout_2, num_layers=7, shared_weights = False ) 
        
        self.readout_aminoacid = amino_acid_readout()
        
        # Fully connected layers for the final prediction
        self.linear1 = nn.Linear(hidden_dim_gat_1, hidden_dim_fcn_1)
        self.linear2 = nn.Linear(hidden_dim_fcn_1, hidden_dim_fcn_2 )
        self.linear3 = nn.Linear(hidden_dim_fcn_2, hidden_dim_fcn_3)
        self.linear4 = nn.Linear(hidden_dim_fcn_3, 3) # Output layer for final prediction
        
        
        self.dropout_2 = nn.Dropout(dropout_3)
        
    def swish_fn(self, x):
        return x * torch.sigmoid(x * self.beta)
    
    def forward(self,
                x,
                edge_index,
                edge_attr,
                idx_batch,
                cc,
                monomer_labels,
                aminoacids_features,
                amino_index
                ):
        
        x = self.dropout_1(x)
        x = self.nn_conv_1(x, edge_index, edge_attr)
        #x = F.relu(x)
        x = self.swish_fn(x = x)
        
        x = self.dropout_1(x)
        x = self.nn_conv_2(x, edge_index, edge_attr)
        #x = F.relu(x)
        x = self.swish_fn(x = x)
        
        latents_list = []
        
        for i in range(len(cc)):
            
            cc_i = cc[i].item() # Get the current component ID
            mask = idx_batch == i # Get the mask for the current batch
            xi = x[mask] # Select the corresponding atom features
            monomer_labels_i = monomer_labels[mask] # Get monomer labels for the current batch
            
            # Getting amino acids representation from atom features
            xi = self.readout_atom(xi, monomer_labels_i)
            
            # Concatenate amino acid features if they exist
            # Comment out the following 3 lines if you are not using amino acid feature concatenation
            aminoacid_ft_tupla = [tupla for tupla in aminoacids_features if tupla[0] == cc_i]
            aminoacids_features_i = aminoacid_ft_tupla[0][1][:,:2] #To just concatenate L-D token
            xi = torch.cat((xi, aminoacids_features_i), dim=1)
            
            amino_index_tupla = [tupla for tupla in amino_index if tupla[0] == cc_i]
            amino_index_i = amino_index_tupla[0][1]
            
            # Graph convolution amino acid level
            xi = self.nn_gat_1(xi, amino_index_i)
            #xi = F.relu(xi)
            xi = self.swish_fn(x = xi)
            
            # Readout for peptide representation
            xi = self.readout_aminoacid(xi)
            
            latents_list.append(xi)
        
        # Concatenate all peptide representations into a single tensor
        p = torch.cat(latents_list, dim=0)
        latents = p
        
        p = self.dropout_2(p)
        p = self.linear1(p)
        #p = F.relu(p)
        p = self.swish_fn(x = p)
        
        p = self.dropout_2(p)
        p = self.linear2(p)
        #p = F.relu(p)
        p = self.swish_fn(x = p)
        
        p = self.dropout_2(p)
        p = self.linear3(p)
        #p = F.relu(p)
        p = self.swish_fn(x = p)
        
        p = self.linear4(p)
        
        return p , latents

class amino_acid_readout(nn.Module):
    def __init__(self):
        super(amino_acid_readout, self).__init__()
        self.readout = aggr.SumAggregation()
        
    def forward(self, x):
        return self.readout(x)
    
class atom_readout(nn.Module):
    def __init__(self):
        super(atom_readout, self).__init__()
        
    def forward(self, x, monomer_labels_i):
        
        return scatter(x, monomer_labels_i, dim=0, reduce="sum")
    
    

class amp_pepmnet_partial(torch.nn.Module):
    def __init__(self, original_model):
        super(amp_pepmnet_partial, self).__init__()
        
        # Copiamos las dos primeras NNConv
        self.nn_conv_1 = original_model.nn_conv_1
        self.nn_conv_2 = original_model.nn_conv_2
        
        # Copiamos la función de activación ReLU si quieres
        self.relu = F.relu
        
    def forward(self, x, edge_index, edge_attr):
        x = self.nn_conv_1(x, edge_index, edge_attr)
        x = self.relu(x)
        x = self.nn_conv_2(x, edge_index, edge_attr)
        x = self.relu(x)
        return x  # Retornamos el embedding después de la 2ª capa


# Función para cargar el modelo completo y extraer solo las primeras capas
def load_partial_model(weights_path, model_args):
    """
    weights_path: ruta al checkpoint guardado (.pt o .pth)
    model_args: diccionario con los argumentos necesarios para instanciar amp_pepmnet
    """
    # Instanciamos el modelo completo
    full_model = amp_pepmnet(**model_args)

    # Cargamos los pesos
    full_model.load_state_dict(torch.load(weights_path))

    # Creamos el modelo parcial usando las dos primeras NNConv
    partial_model = amp_pepmnet_partial(full_model)

    return partial_model

# %%



