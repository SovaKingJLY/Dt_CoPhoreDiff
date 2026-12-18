# CoPhoreDiff: Asynchronous Co-Diffusion of Pharmacophores and Ligands for Structure-Based Drug Design

**CoPhoreDiff** is a 3D equivariant generative framework for structure-based de novo drug design that **asynchronously co-diffuses directional 3D pharmacophores and full-atom ligands** conditioned on a protein binding pocket.

CoPhoreDiff introduces a joint pharmacophore–ligand diffusion process built on an E(3)-equivariant graph neural network backbone, where pharmacophores denoise *ahead* of ligand atoms via an asynchronous noise schedule ($\gamma > 1$), acting as an emergent 3D interaction blueprint that guides subsequent atom and bond generation.

---

## Fixed dual-time conditioning

Use [phore_dt_gamma.yml](configs/train/phore_dt_gamma.yml) instead of
`phore.yml` for the matched comparison. Only `model.phore.time_mode` changes.
Missing mode means `legacy`, including the pretrained checkpoints in this repo.

For global transition index k and N steps, ligand time is k and pharmacophore
time is (N-1) * (k/(N-1))^gamma. The latter stays fractional. Pharmacophore
nodes and incident relations receive this local clock; base nodes and edges
keep k. The existing transition tables already encode the same warp, so
forward noise, posterior updates and inpainting still index them by k.
No double warp, additional reverse passes, hover refresh or independent
time-pair training. Gamma is fixed by the training configuration. Do not
substitute a different gamma when loading saved transition buffers.

Validation records both clocks in fixed mode and groups ligand errors by
ligand time. Run the NumPy/YAML checks with
`python -m unittest discover -s tests -p test_time_schedule.py`.
The joint forward/backward and sampling checks in `test_phore_inplace.py`
require the full PyTorch/PyG environment.

## Key Features

- **Asynchronous Co-Diffusion ($\gamma > 1$)**: Pharmacophore positions, types, and directional vectors follow an accelerated noise schedule $S(u^\gamma)$ (e.g., $\gamma = 1.5$ or $2.0$), allowing key interaction anchors to crystallize earlier than ligand atoms within the same reverse diffusion trajectory.
- **Directional Pharmacophore Modeling**: Jointly models 10 pharmacophore types (`MB, HD, AR, PO, HA, HY, NE, CV, CR, XB`), 3D coordinates, directional orientation vectors, and direction-validity flags.
- **Bidirectional Equivariant Message Passing**: Couples protein pocket atoms, pharmacophore nodes, and ligand atoms through bidirectional equivariant graph attention (`model.phore.bidirectional: true`) with $SO(3)$-safe data augmentation and numerically stabilized coordinate updates.
- **Pocket-Adaptive Count Prior**: Learns a smoothed joint count prior $p(K \mid M)$ over pharmacophore count $K \in [1, 6]$ conditioned on pocket heavy-atom count $M$, enabling pure de novo generation without requiring user-supplied pharmacophores (while also supporting explicit pharmacophore guidance/optimization).
- **Multi-GPU DDP Training & Property Guidance**: Native PyTorch `torchrun` DDP training support alongside classifier-free property guidance (QED, SA, LogP, TPSA, Affinity) and bond uncertainty guidance.

---

## Repository Structure

```text
CoPhoreDiff/
├── checkpoints/
│   ├── cophorediff_v1_g15_228k.pt # Pretrained v1 FP32 checkpoint (gamma=1.5)
│   └── cophorediff_v1_g20_228k.pt # Pretrained v1 FP32 checkpoint (gamma=2.0)
├── configs/
│   ├── train/phore*.yml           # Joint pharmacophore-ligand training configs (phore.yml, phore_g10/20/30)
│   └── sample/phore*.yml          # De novo & pharmacophore-guided sampling configs
├── data/
│   └── phore_split_ids.json       # Official PDBbind-aligned train/val/test split (16621/1740/97)
├── models/
│   ├── model.py                   # CoPhoreDiff joint diffusion model
│   ├── diffusion.py               # Asynchronous noise schedules & diffusion processes
│   ├── egnn.py                    # Bidirectional E(3)-equivariant GNN backbone
│   ├── phore.py                   # Pharmacophore graph construction & feature modules
│   └── phore_direction.py         # Directional pharmacophore vector & validity heads
├── scripts/
│   ├── train.py                   # Single-GPU & multi-GPU DDP training entry point
│   ├── sample.py                  # De novo & guided molecule sampling entry point
│   └── import_phore_split.py      # Map official PDBbind split indices to LMDB sample IDs
├── utils/
│   ├── phore_data.py              # AncPhore LMDB dataset & split loader
│   ├── phore_prior.py             # Smoothed pocket-conditioned CountPrior p(K|M)
│   └── phore_input.py             # Explicit pharmacophore JSON parser
├── tests/                         # Unit & regression test suite (37 tests)
└── PHORE_README.md                # Detailed Chinese technical & implementation notes
```

---

## Environment Setup

```bash
conda env create -f env.yml
conda activate cophorediff
```

Core dependencies: Python 3.7–3.10, PyTorch, PyTorch Geometric (`torch_geometric`, `torch_scatter`, `torch_cluster`), RDKit, LMDB, SciPy, scikit-learn, EasyDict, PyYAML, TensorBoard.

---

## Quick Start

### 1. Run Unit Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

### 2. Training (Single-GPU or Multi-GPU DDP)

```bash
# Single GPU
python scripts/train.py --config configs/train/phore.yml --device cuda:0 --logdir logs

# Multi-GPU DDP (e.g., 4 GPUs)
torchrun --standalone --nproc_per_node=4 scripts/train.py \
  --config configs/train/phore.yml --logdir logs
```

### 3. Sampling

```bash
python scripts/sample.py --config configs/sample/phore.yml --device cuda:0
```

For detailed dataset preparation, split mapping, directional pharmacophore options, and configuration switches, see [PHORE_README.md](PHORE_README.md).

---

## Pretrained Checkpoints

Two v1 inference-ready FP32 checkpoints trained for 250k iterations (best validation at step `228,000`) on the official PDBbind v2020 pocket split are included in `checkpoints/` (v2 checkpoints use the `cophorediff_v2_g{10,15,20}_*` naming convention):

| Checkpoint | Version | Schedule ($\gamma$) | Best Val Loss | Atom AUROC | Bond AUROC | Recommended Use |
|---|---|---:|---:|---:|---:|---|
| `checkpoints/cophorediff_v1_g15_228k.pt` | v1 | `1.5` | `2.3089` | `0.9305` | `0.9547` | Balanced affinity, QED & SA |
| `checkpoints/cophorediff_v1_g20_228k.pt` | v1 | `2.0` | `2.3298` | `0.9328` | `0.9527` | Highest binding affinity (Vina Min) |

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
