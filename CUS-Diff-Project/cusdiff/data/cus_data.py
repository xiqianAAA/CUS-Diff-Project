import os
import torch
import pytorch_lightning as pl
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import radius_graph

class CUSDiffDataset(Dataset):
    def __init__(self, data_dir, r_max=6.0):
        super().__init__()
        self.data_dir = data_dir
        self.r_max = r_max
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.pt')]

    def len(self):
        return len(self.file_list)

    def get(self, idx):

        file_path = os.path.join(self.data_dir, self.file_list[idx])
        raw_data = torch.load(file_path)
        

        frac_coords = raw_data['frac_coords']
        atom_types = raw_data['atom_types']
        num_atoms = frac_coords.size(0)
        

        mask = raw_data['mask']
        c_GCN = raw_data['c_GCN']
        c_chem = raw_data['c_chem']
        phi_v = raw_data['phi_v']
        


        edge_index = radius_graph(frac_coords, r=self.r_max, max_num_neighbors=20, loop=False)

        data = Data(
            frac_coords=frac_coords,
            atom_types=atom_types,
            edge_index=edge_index,
            mask=mask,
            c_GCN=c_GCN,
            c_chem=c_chem,
            phi_v=phi_v,
            num_atoms=num_atoms,
            num_nodes=num_atoms
        )
        return data

class CUSDiffDataModule(pl.LightningDataModule):
    def __init__(self, data_dir, batch_size=32, num_workers=4):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):

        self.dataset = CUSDiffDataset(self.data_dir)
        
        
        train_len = int(len(self.dataset) * 0.8)
        val_len = int(len(self.dataset) * 0.1)
        test_len = len(self.dataset) - train_len - val_len
        
        self.train_dataset, self.val_dataset, self.test_dataset = \
            torch.utils.data.random_split(self.dataset, [train_len, val_len, test_len])

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)