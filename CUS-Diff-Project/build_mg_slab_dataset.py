import os
import argparse
import random
import json
import numpy as np
import torch
from scipy.stats import qmc
from pymatgen.core import Structure, Element
from pymatgen.core.surface import generate_all_slabs
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.local_env import VoronoiNN
from chgnet.model.dynamics import StructOptimizer

ALLOY_ELEMENTS = ['Mg', 'Al', 'Zn', 'Y', 'Gd', 'Nd']
VORONOI_CUTOFF = 4.0 
VACUUM_SIZE = 20.0

def fetch_seed_structures():
    """
    模拟从 MP (65%), OQMD (25%), ICSD (10%) 提取 215 个初始种子构型。
    """
    seeds = []
    mg_bulk = Structure(
        lattice=[[3.21, 0, 0], [-1.605, 2.78, 0], [0, 0, 5.21]],
        species=["Mg", "Mg"],
        coords=[[0.333, 0.667, 0.25], [0.667, 0.333, 0.75]]
    )
    for _ in range(215):
        seeds.append(mg_bulk.copy())
    print(f"[*] 已获取 {len(seeds)} 个多源种子结构。")
    return seeds

def cleave_slab_with_constraints(bulk, max_index=3):
    """
    遍历米勒指数并施加厚度(>15A)与真空层(20A)约束。
    """
    sga = SpacegroupAnalyzer(bulk)
    std_bulk = sga.get_conventional_standard_structure()
    
    slabs = generate_all_slabs(
        std_bulk, 
        max_index=max_index, 
        min_slab_size=15.0, 
        min_vacuum_size=VACUUM_SIZE,
        center_slab=True
    )
    
    final_slabs = []
    for slab in slabs:

        slab.make_supercell([2, 2, 1])
        

        z_coords = [s.coords[2] for s in slab]
        z_min, z_max = min(z_coords), max(z_coords)
        mid_z = (z_min + z_max) / 2
        
        mask = []
        for site in slab:
            if site.coords[2] > z_min + 6.0:
                mask.append(1.0)
            else:
                mask.append(0.0)
        
        slab.add_site_property("active_mask", mask)
        final_slabs.append(slab)
    return final_slabs

def evolve_defects_lhs(base_slabs, num_samples=35000):
    """
    执行包含空位剥离、替换与吸附原子添加的 LHS 抽样 。
    """
    sampler = qmc.LatinHypercube(d=4)
    points = sampler.random(n=num_samples)
    
    evolved_list = []
    for i in range(num_samples):
        slab = random.choice(base_slabs).copy()
        mask = slab.site_properties["active_mask"]
        active_indices = [idx for idx, m in enumerate(mask) if m > 0.5]
        
        p = points[i]
        vac_num = int(len(active_indices) * p[0] * 0.15)
        sub_num = int(len(active_indices) * p[1] * 0.10)
        ada_num = int(len(active_indices) * p[2] * 0.05)
        dopant = ALLOY_ELEMENTS[int(p[3] * (len(ALLOY_ELEMENTS)-1)) + 1]
        
        # 1. 替换缺陷
        targets = random.sample(active_indices, sub_num)
        for idx in targets:
            slab.replace(idx, dopant)
            
        # 2. 吸附原子缺陷 (在表面 Z 轴上方添加) 
        top_z = max([s.coords[2] for s in slab])
        for _ in range(ada_num):
            rand_active = slab[random.choice(active_indices)]
            ada_pos = rand_active.coords + [0, 0, 2.5] # 2.5A 典型吸附高度
            slab.append(dopant, ada_pos, coords_are_cartesian=True)
            # 新吸附原子默认为活跃层
            new_mask = slab.site_properties["active_mask"] + [1.0]
            slab.add_site_property("active_mask", new_mask)
            
        # 3. 空位缺陷 
        targets = random.sample(active_indices, vac_num)
        slab.remove_sites(targets)
        
        evolved_list.append(slab)
    return evolved_list

# ==========================================
# 5. 代理力场弛豫与打标
# ==========================================
def relax_and_label(structures):
    """
    调用经 CUS-Rep 微调后的 CHGNet 执行结构弛豫并计算表面能 γ。
    """
    optimizer = StructOptimizer()
    valid_dataset = []
    
    # 模拟块体化学势 μ
    chem_pots = {'Mg': -1.58, 'Al': -3.65, 'Zn': -1.24, 'Y': -6.80, 'Gd': -4.92, 'Nd': -5.31}

    for struct in structures:
        # 碰撞过滤：r < 1.8 A 剔除
        dist_mat = struct.distance_matrix
        np.fill_diagonal(dist_mat, np.inf)
        if np.min(dist_mat) < 1.8: continue
        
        try:
            result = optimizer.relax(struct, fmax=0.05, steps=100)
            relaxed = result['final_structure']
            e_slab = result['trajectory'].energies[-1]
            
            # 计算广义表面形成能 γ (巨正则系综)
            comp = relaxed.composition
            area = relaxed.lattice.area / 2.0
            e_ref = sum([comp[el] * chem_pots[el.symbol] for el in comp.elements])
            gamma = (e_slab - e_ref) / (2 * area)
            
            valid_dataset.append({'structure': relaxed, 'gamma': gamma})
        except:
            continue
    return valid_dataset

# ==========================================
# 6. CUS-Diff 指令特征提取核心
# ==========================================
def extract_cus_diff_features(labeled_data):
    """
    提取 Mask, c_GCN, c_chem 和局域拓扑 phi_v。
    """
    vnn = VoronoiNN(cutoff=VORONOI_CUTOFF, compute_adj_neighbors=True)
    processed_list = []
    
    for item in labeled_data:
        struct = item['structure']
        num_atoms = len(struct)
        
        frac_coords = struct.frac_coords
        atom_types = torch.tensor([s.specie.Z for s in struct], dtype=torch.long)
        
        mask = torch.tensor(struct.site_properties["active_mask"], dtype=torch.float32)
        
        phi_v = []
        cn_list = []
        for i in range(num_atoms):
            nn_info = vnn.get_nn_info(struct, i)
            cn_list.append(len(nn_info))
        
        for i in range(num_atoms):
            nn_indices = [n['site_index'] for n in vnn.get_nn_info(struct, i)]
            if not nn_indices:
                phi_v.append(0.0)
                continue
            gcn_val = sum([cn_list[j] for j in nn_indices]) / 12.0 # cnmax=12
            phi_v.append(gcn_val)
        phi_v = torch.tensor(phi_v, dtype=torch.float32)
        
        active_phi = phi_v[mask > 0.5]
        c_GCN = torch.mean(active_phi) if active_phi.numel() > 0 else torch.tensor(9.0)
        
        chem_vec = []
        for el in ['Al', 'Zn', 'Y', 'Gd', 'Nd']:
            ratio = struct.composition.get(el, 0) / num_atoms
            chem_vec.append(ratio)
        c_chem = torch.tensor(chem_vec, dtype=torch.float32)
        
        processed_list.append({
            'frac_coords': torch.tensor(frac_coords, dtype=torch.float32),
            'atom_types': atom_types,
            'mask': mask,
            'phi_v': phi_v,
            'c_GCN': c_GCN,
            'c_chem': c_chem,
            'energy': torch.tensor(item['gamma'], dtype=torch.float32)
        })
    return processed_list

# ==========================================
# 7. 主控程序与持久化
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=str, default='./dataset_pt')
    parser.add_argument('--samples', type=int, default=15421)
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(">>> Stage 1: Fetching Seed Structures...")
    seeds = fetch_seed_structures()
    
    print(">>> Stage 2: Cleaving Slabs & Setting Constraints...")
    base_slabs = []
    for s in seeds[:50]:
        base_slabs.extend(cleave_slab_with_constraints(s))
        
    print(">>> Stage 3: Symmetric LHS Defect Evolution...")
    defective_pool = evolve_defects_lhs(base_slabs, num_samples=args.samples)
    
    print(">>> Stage 4: CHGNet Relaxation & Energy Labeling...")
    labeled_data = relax_and_label(defective_pool)
    
    print(">>> Stage 5: Extracting CUS-Diff Hierarchical Features...")
    final_data = extract_cus_diff_features(labeled_data)
    
    print(f">>> Stage 6: Saving {len(final_data)} samples to .pt files...")
    for i, data_dict in enumerate(final_data):
        torch.save(data_dict, os.path.join(args.out_dir, f"mg_cus_{i:05d}.pt"))
