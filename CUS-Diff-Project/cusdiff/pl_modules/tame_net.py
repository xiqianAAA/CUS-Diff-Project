import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter

class GaussianSmearing(nn.Module):

    def __init__(self, start=0.0, stop=6.0, num_gaussians=50):
        super(GaussianSmearing, self).__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / ((stop - start) / (num_gaussians - 1)) ** 2
        self.register_buffer('offset', offset)

    def forward(self, dist):

        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))

class AdaLN(nn.Module):

    def __init__(self, d_model):
        super(AdaLN, self).__init__()
        self.norm = nn.LayerNorm(d_model)

        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model * 2)
        )

    def forward(self, x, time_emb):

        scale, shift = self.mlp(time_emb).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift

def build_mlp(in_dim, hidden_dim, out_dim, num_layers=2, act=nn.SiLU):

    layers = [nn.Linear(in_dim, hidden_dim), act()]

    for _ in range(num_layers - 2):
        layers += [nn.Linear(hidden_dim, hidden_dim), act()]
    
    layers.append(nn.Linear(hidden_dim, out_dim))

    return nn.Sequential(*layers)


class SpectralCrossAttention(nn.Module):

    def __init__(self, d_model, num_heads=4, num_elements=5):
        super(SpectralCrossAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.M_ele = nn.Parameter(torch.randn(num_elements, d_model))
        
        self.topo_proj = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model)
        )

        self.chem_proj = build_mlp(d_model, d_model, d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h_nodes, c_GCN, c_chem):

        N = h_nodes.size(0)
        
        e_GCN = self.topo_proj(c_GCN).unsqueeze(1)
        chem_fused = torch.matmul(c_chem, self.M_ele)
        e_chem = self.chem_proj(chem_fused).unsqueeze(1)
        
        E_cond = torch.cat([e_GCN, e_chem], dim=1)

        Q = self.q_proj(h_nodes).view(N, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(E_cond).view(N, 2, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        V = self.v_proj(E_cond).view(N, 2, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)

        attn_out = torch.matmul(attn_weights, V).transpose(1, 2).contiguous().view(N, self.d_model)
        
        return self.o_proj(attn_out)


class InvariantExpert(nn.Module):

    def __init__(self, d_model, num_gaussians):
        super(InvariantExpert, self).__init__()

        self.msg_mlp = build_mlp(d_model * 2 + num_gaussians, d_model, d_model)

        self.upd_mlp = build_mlp(d_model * 2, d_model, d_model)

    def forward(self, h, edge_index, edge_attr):

        row, col = edge_index
        
        msg_input = torch.cat([h[row], h[col], edge_attr], dim=-1)
        msg_out = self.msg_mlp(msg_input)

        aggr_msg = scatter(msg_out, row, dim=0, dim_size=h.size(0), reduce='sum')
        
        node_out = self.upd_mlp(torch.cat([h, aggr_msg], dim=-1))
        return node_out


class TAMoELayer(nn.Module):

    def __init__(self, d_model, num_gaussians, K=3):
        super(TAMoELayer, self).__init__()
        self.K = K
        self.d_model = d_model
        
        self.adaln = AdaLN(d_model)
        self.cross_attn = SpectralCrossAttention(d_model)

        self.gating_network = nn.Sequential(
            nn.Linear(d_model * 3 + 1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, K)
        )
        
        self.experts = nn.ModuleList([
            InvariantExpert(d_model, num_gaussians) for _ in range(K)
        ])

    def forward(self, h, edge_index, edge_attr, e_t, phi_v, c_GCN, c_chem):

        h = self.adaln(h, e_t)
        delta_h = self.cross_attn(h, c_GCN, c_chem)
        h_ins = h + delta_h
        
        row, col = edge_index

        h_aggr = scatter(h_ins[col], row, dim=0, dim_size=h_ins.size(0), reduce='mean')
        
        gate_input = torch.cat([h_ins, h_aggr, e_t, phi_v.unsqueeze(-1)], dim=-1)
        
        gating_probs = F.softmax(self.gating_network(gate_input), dim=-1)
        
        moe_out = torch.zeros_like(h_ins)
        for k, expert in enumerate(self.experts):
            
            expert_out = expert(h_ins, edge_index, edge_attr)

            moe_out += gating_probs[:, k].unsqueeze(-1) * expert_out
        
        return h_ins + moe_out, gating_probs


class TAMENet(nn.Module):
    
    def __init__(self, hidden_dim=256, num_layers=4, K=3, num_gaussians=50):
        super(TAMENet, self).__init__()
        self.hidden_dim = hidden_dim
        
        self.atom_embedding = nn.Embedding(100, hidden_dim)
        
        self.coord_proj = build_mlp(3, hidden_dim, hidden_dim)
        
        self.rbf_expansion = GaussianSmearing(start=0.0, stop=6.0, num_gaussians=num_gaussians)
        
        self.tame_layers = nn.ModuleList([
            TAMoELayer(hidden_dim, num_gaussians, K) for _ in range(num_layers)
        ])
        
        self.coord_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 3)
        )

    def forward(self, time_emb, atom_types, frac_coords, c_GCN, c_chem, edge_index, phi_v, mask):
        
        N = frac_coords.size(0)
        
        h_atom = self.atom_embedding(atom_types - 1)
        h_coord = self.coord_proj(frac_coords)
        h = h_atom + h_coord
        
        row, col = edge_index
        dists = torch.norm(frac_coords[row] - frac_coords[col], dim=-1, p=2)
        edge_attr = self.rbf_expansion(dists)
        
        c_GCN = c_GCN.view(N, 1) if c_GCN.dim() == 1 else c_GCN
        
        all_gating_probs = []
        
        for layer in self.tame_layers:
            h, gate_probs = layer(
                h=h, 
                edge_index=edge_index, 
                edge_attr=edge_attr, 
                e_t=time_emb, 
                phi_v=phi_v, 
                c_GCN=c_GCN, 
                c_chem=c_chem
            )
            all_gating_probs.append(gate_probs)
        
        eps_pred = self.coord_out(h)
        
        eps_pred = eps_pred * mask 
        
        return eps_pred, all_gating_probs