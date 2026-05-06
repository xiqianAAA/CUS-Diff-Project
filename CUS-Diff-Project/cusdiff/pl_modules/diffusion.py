import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from tqdm import tqdm
import hydra

from .diff_utils import d_log_p_wrapped_normal
from common.data_utils import lattice_params_to_matrix_torch
from .tame_net import TAMENet
from .diff_utils import HeteroBetaScheduler

class BaseModule(pl.LightningModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.save_hyperparameters()
        if hasattr(self.hparams, "model"):
            self._hparams = self.hparams.model

    def configure_optimizers(self):
        opt = hydra.utils.instantiate(
            self.hparams.optim.optimizer, params=self.parameters(), _convert_="partial"
        )
        if not self.hparams.optim.use_lr_scheduler:
            return [opt]
        scheduler = hydra.utils.instantiate(
            self.hparams.optim.lr_scheduler, optimizer=opt
        )
        return {"optimizer": opt, "lr_scheduler": scheduler, "monitor": "val_loss"}

class SinusoidalTimeEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class CUSDiff(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        
        self.decoder = TAMENet(hidden_dim=self.hparams.model.hidden_dim, num_layers=4, K=3)
        
        self.beta_scheduler = HeteroBetaScheduler(timesteps=self.hparams.model.timesteps)
        self.sigma_scheduler = hydra.utils.instantiate(self.hparams.sigma_scheduler)
        
        self.time_dim = self.hparams.model.time_dim
        self.time_embedding = SinusoidalTimeEmbeddings(self.time_dim)

    def forward(self, batch):

        batch_size = batch.num_graphs
        times = self.beta_scheduler.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        a_cp_xy = self.beta_scheduler.alphas_cumprod_xy[times].repeat_interleave(batch.num_atoms)[:, None]
        a_cp_z = self.beta_scheduler.alphas_cumprod_z[times].repeat_interleave(batch.num_atoms)[:, None]
        
        c0_xy, c1_xy = torch.sqrt(a_cp_xy), torch.sqrt(1. - a_cp_xy)
        c0_z, c1_z = torch.sqrt(a_cp_z), torch.sqrt(1. - a_cp_z)

        sigmas = self.sigma_scheduler.sigmas[times].repeat_interleave(batch.num_atoms)[:, None]
        sigmas_norm = self.sigma_scheduler.sigmas_norm[times].repeat_interleave(batch.num_atoms)[:, None]

        frac_coords = batch.frac_coords
        mask = batch.mask.unsqueeze(-1)
        
        rand_x = torch.randn_like(frac_coords)
        noise_xy = rand_x[:, :2] % 1.0
        noise_z = torch.clamp(rand_x[:, 2:], min=-3.0, max=3.0) 
        
        noised_xy = (c0_xy * frac_coords[:, :2] + c1_xy * noise_xy) % 1.0
        noised_z = c0_z * frac_coords[:, 2:] + c1_z * noise_z
        input_coords = torch.cat([noised_xy, noised_z], dim=-1)
        
        input_coords = torch.where(mask > 0.5, input_coords, frac_coords)

        pred_eps, all_gating_probs = self.decoder(
            time_emb, batch.atom_types, input_coords, 
            batch.c_GCN, batch.c_chem, batch.edge_index, 
            batch.edge_attr, batch.phi_v, mask
        )

        tar_x = d_log_p_wrapped_normal(sigmas * rand_x, sigmas) / torch.sqrt(sigmas_norm)

        loss_diff = F.mse_loss(pred_eps * mask, tar_x * mask, reduction='sum') / (mask.sum() + 1e-8)
        
        pi_k = torch.tensor([0.3, 0.4, 0.3], device=self.device)
        loss_bal = sum(F.mse_loss(gates[mask.squeeze()>0.5].mean(dim=0), pi_k) for gates in all_gating_probs if gates[mask.squeeze()>0.5].size(0) > 0)
        
        x0_pred = (input_coords - c1_xy * pred_eps) / (c0_xy + 1e-8)
        row, col = batch.edge_index
        dists = torch.norm(x0_pred[row] - x0_pred[col], dim=-1)
        loss_phys = torch.mean(torch.clamp(2.0 - dists, min=0.0) ** 2)

        t_norm = times.float() / self.hparams.model.timesteps
        loss = loss_diff + torch.exp(-5 * t_norm).mean() * loss_bal + 0.1 * t_norm.mean() * loss_phys

        return {'loss': loss, 'loss_coord': loss_diff, 'loss_bal': loss_bal}

    @torch.no_grad()
    def sample(self, batch, step_lr=1e-5):
        batch_size = batch.num_graphs
        mask = batch.mask.unsqueeze(-1)
        
        x_T = torch.rand([batch.num_nodes, 3]).to(self.device)
        x_T = torch.where(mask > 0.5, x_T, batch.frac_coords)

        time_start = self.beta_scheduler.timesteps
        traj = {time_start: {'frac_coords': x_T % 1.0}}

        for t in tqdm(range(time_start, 0, -1), desc="CUS-Diff Sampling"):
            times = torch.full((batch_size, ), t, device=self.device)
            time_emb = self.time_embedding(times)
            
            sigma_x = self.sigma_scheduler.sigmas[t]
            sigma_norm = self.sigma_scheduler.sigmas_norm[t]

            x_t = traj[t]['frac_coords']

            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            step_size = step_lr * (sigma_x / self.sigma_scheduler.sigma_begin) ** 2
            std_x = torch.sqrt(2 * step_size)

            pred_eps, _ = self.decoder(
                time_emb, batch.atom_types, x_t, 
                batch.c_GCN, batch.c_chem, batch.edge_index, 
                batch.edge_attr, batch.phi_v, mask
            )
            pred_eps = pred_eps * torch.sqrt(sigma_norm)

            x_t_minus_05 = x_t - step_size * pred_eps + std_x * rand_x
            x_t_minus_05 = torch.where(mask > 0.5, x_t_minus_05, batch.frac_coords)

            rand_x = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
            adjacent_sigma_x = self.sigma_scheduler.sigmas[t-1] 
            step_size = (sigma_x ** 2 - adjacent_sigma_x ** 2)
            std_x = torch.sqrt((adjacent_sigma_x ** 2 * (sigma_x ** 2 - adjacent_sigma_x ** 2)) / (sigma_x ** 2))   

            pred_eps, _ = self.decoder(
                time_emb, batch.atom_types, x_t_minus_05, 
                batch.c_GCN, batch.c_chem, batch.edge_index, 
                batch.edge_attr, batch.phi_v, mask
            )
            pred_eps = pred_eps * torch.sqrt(sigma_norm)

            x_t_minus_1 = x_t_minus_05 - step_size * pred_eps + std_x * rand_x
            
            x_t_minus_1_xy = x_t_minus_1[:, :2] % 1.0
            x_t_minus_1_z = torch.clamp(x_t_minus_1[:, 2:], min=0.0, max=1.0) # 约束在盒子内
            x_t_minus_1 = torch.cat([x_t_minus_1_xy, x_t_minus_1_z], dim=-1)
            
            x_t_minus_1 = torch.where(mask > 0.5, x_t_minus_1, batch.frac_coords)

            traj[t - 1] = {'frac_coords': x_t_minus_1}

        traj_stack = {
            'num_atoms': batch.num_atoms,
            'atom_types': batch.atom_types,
            'all_frac_coords': torch.stack([traj[i]['frac_coords'] for i in range(time_start, -1, -1)]),
            'all_lattices': lattice_params_to_matrix_torch(batch.lengths, batch.angles).unsqueeze(0).expand(time_start+1, -1, -1, -1)
        }
        
        traj[0]['num_atoms'] = batch.num_atoms
        traj[0]['atom_types'] = batch.atom_types
        traj[0]['lattices'] = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        return traj[0], traj_stack

    # ----------------- PyTorch Lightning Boilerplate -----------------
    def training_step(self, batch, batch_idx):
        out = self(batch)
        self.log_dict({'train_loss': out['loss'], 'coord_loss': out['loss_coord']}, on_step=True, on_epoch=True, prog_bar=True)
        return out['loss']

    def validation_step(self, batch, batch_idx):
        out = self(batch)
        self.log_dict({'val_loss': out['loss'], 'val_coord_loss': out['loss_coord']}, on_epoch=True, prog_bar=True)
        return out['loss']

    def test_step(self, batch, batch_idx):
        out = self(batch)
        self.log_dict({'test_loss': out['loss']}, on_epoch=True)
        return out['loss']