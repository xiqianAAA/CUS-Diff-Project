# CUS-Diff: Anisotropic Conditioned Diffusion Model for Magnesium Alloy Surface Generation

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.3%2B-green.svg)](https://www.pyg.org/)

Official implementation of the **CUS-Diff** framework for the conditioned generation of multi-component magnesium alloy surfaces with coordinatively unsaturated sites (CUS).

## 📖 Introduction

**CUS-Diff** is a specialized crystal diffusion model designed to address "vacuum collapse" and feature over-smoothing in slab surface generation. Unlike bulk crystal generators (e.g., DiffCSP), CUS-Diff introduces:

* **Heterogeneous Boundary Masking**: Decouples the system into a frozen bulk substrate ($V_{fixed}$) and an active defect layer ($V_{active}$).
* **Anisotropic Noise Scheduling**: Implements periodic wrapping for in-plane (XY) coordinates and truncated Gaussian scheduling for the normal (Z) direction to prevent atomic evaporation.
* **Topology-Aware Mixture-of-Experts (TA-MoE)**: Dynamically routes nodes to specialized graph convolution experts based on real-time micro-coordination priors ($\phi_v$).
* **Spectral Cross-Attention**: Decouples macro-instruction injection for chemical concentration ($c_{chem}$) and geometric topology ($c_{GCN}$).

## 🚀 Getting Started

### 1. Installation
```bash
git clone [https://github.com/xiqianAAA/CUS-Diff-Project.git](https://github.com/xiqianAAA/CUS-Diff-Project.git)
cd CUS-Diff-Project
pip install -r requirements.txt
```

### 2. Data Preparation

Construct the **Mg-OCP-CUS** dataset (15,421 samples) using LHS symmetry evolution and CHGNet relaxation.  

```
python build_mg_slab_dataset.py --out_dir ./dataset_pt --samples 15421
```

### 3. Training

Leverage the Hydra-based configuration for training the TAME-Net denoiser.  

```
python train.py model.hidden_dim=256 train.batch_size=16
```

## 🧠 Model Architecture (TAME-Net)

The core denoiser $\epsilon_\theta$ utilizes a hierarchical conditioned injection:

1. **Instruction Fusing**: Macro-conditions are injected via Spectral Cross-Attention.  
2. **Expert Routing**: Nodes are soft-routed to $K=3$ experts (Smooth planes, Steps, Extreme CUS).  
3. **Physical Guard**: A physical masking mechanism blocks noise gradients for the frozen substrate, maintaining structural integrity.  

## 📊 Results

CUS-Diff achieves superior structural fidelity compared to universal foundation models:  

- **Physical Validity**: 89.24%.  
- **JSD-RDF (Structural Divergence)**: Significant convergence in micro-distribution.  
- **Coverage**: Effectively covers the long-tail CUS manifold.  

## 📚 References

- [1] DiffCSP: Diffusion Model for Crystal Structure Prediction.

- [2] CHGNet: Charge-informed atomistic modelling for universal potentials.  

- [3] TAME-Net: Topology-Aware Mixture-of-Experts for surface defects.  

  

------



Note: This framework provides a solid physical prior for the inverse design of high-activity/high-corrosion-resistance alloy surfaces.  