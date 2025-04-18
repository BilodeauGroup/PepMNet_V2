import pandas as pd
import os
import torch
from torch_geometric.data import InMemoryDataset

from src.new_mr_utils import sequences_geodata_1, get_features
from src.device import device_info
from src.new_creating_molecules import create_dictionary_from_excel
#---------------------------------------(Training, Validation, Testing) with target values ---------------------------------------
class GeoDatasetBase_1(InMemoryDataset):
    def __init__(self, root, raw_name, index_x, index_y1, index_y2, index_y3, has_targets, aa_library, transform=None, pre_transform=None, **kwargs):
        self.filename = raw_name  # La ruta completa ya se proporciona
        
        if self.filename.endswith('.csv'):
            self.df = pd.read_csv(self.filename)
        elif self.filename.endswith('.xlsx'):
            self.df = pd.read_excel(self.filename)
        else:
            raise ValueError("Unsupported file format. Please provide a .csv or .xlsx file.")
        
        self.x = self.df[self.df.columns[index_x]].values
        self.has_targets = has_targets
        
        if has_targets:
            self.y1 = self.df[self.df.columns[index_y1]].values
            self.y2 = self.df[self.df.columns[index_y2]].values
            self.y3 = self.df[self.df.columns[index_y3]].values
        else:
            self.y1 = None 
            self.y2 = None 
            self.y3 = None 
        
        self.aa_dictionary = create_dictionary_from_excel(file_path=aa_library)
        
        
        super(GeoDatasetBase_1, self).__init__(root=os.path.join(root, f'{raw_name.split(".")[0]}_processed'), transform=transform, pre_transform=pre_transform, **kwargs)
        self.data, self.slices = torch.load(self.processed_paths[0], map_location= 'cuda:0' if torch.cuda.is_available() else 'cpu')

    def process(self):
        data_list = []
        cc = 0
        
        node_features_dict, edge_features_dict = get_features(self.x, self.aa_dictionary) 
        
        
        device_info_instance = device_info()
        device = device_info_instance.device
        
        if self.has_targets:
            for cc, (x,y1,y2,y3) in enumerate(zip(self.x, self.y1, self.y2, self.y3)):
                data_list.append(sequences_geodata_1(   cc=cc,
                                                        sequence=x,
                                                        y1=y1,
                                                        y2=y2,
                                                        y3=y3,
                                                        aa_dictionary= self.aa_dictionary,
                                                        node_ft_dict=node_features_dict,
                                                        edge_ft_dict=edge_features_dict,
                                                        device=device,
                                                        has_targets= self.has_targets
                                                        )
                                )
                
                cc += 1
        else:
            for cc, x in enumerate(self.x):
                data_list.append(sequences_geodata_1(   cc=cc,
                                                        sequence=x,
                                                        y1=self.y1,
                                                        y2=self.y2,
                                                        y3=self.y3,
                                                        aa_dictionary= self.aa_dictionary,
                                                        node_ft_dict=node_features_dict,
                                                        edge_ft_dict=edge_features_dict,
                                                        device=device,
                                                        has_targets= self.has_targets
                                                        )
                                )
            cc += 1
            
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


class GeoDataset_1(GeoDatasetBase_1):
    def __init__(self, root, raw_name, index_x, index_y1,index_y2,index_y3, has_targets, aa_library, transform=None, pre_transform=None, **kwargs):
        super(GeoDataset_1, self).__init__(
                                            root=root,
                                            raw_name=raw_name,
                                            index_x=index_x,
                                            index_y1=index_y1,
                                            index_y2=index_y2,
                                            index_y3=index_y3,
                                            has_targets=has_targets,
                                            aa_library=aa_library,
                                            transform=transform,
                                            pre_transform=pre_transform,
                                            **kwargs
                                            )

    def processed_file_names(self):
        return [f'{os.path.splitext(os.path.basename(self.filename))[0]}.pt']
    