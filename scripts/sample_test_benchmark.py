#!/usr/bin/env python3
"""Resumable, Colab-friendly de novo benchmark sampler for CoPhoreDiff (no Vina/AutoDockTools required during GPU sampling).

Saves per-target valid molecules (SDF + generated 3D pharmacophores JSON + RDKit metrics + status.json),
supports automatic per-target resume, optional Google Drive sync after each target, and multi-worker sharding.

Example:
    python scripts/sample_test_benchmark.py \
        --checkpoint checkpoints/cophorediff_v1_g20_228k.pt \
        --lmdb data/PDBbind_v2020_pocket10_ancphore_affinity.lmdb \
        --split data/phore_split_ids.json \
        --outdir outputs/test97_g20_228k \
        --num-mols 100 --batch-size 16 --device cuda:0 \
        --bond-ckpt checkpoints/bond_trained.pt \
        --backup-dir /content/drive/MyDrive/CoPhoreDiff/test97_g20_228k
"""

import argparse
import gzip
import json
import math
import os
import pickle
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if any(flag in sys.argv for flag in ("--compile-blocks", "--native-scatter")):
    os.environ.setdefault("COPHOREDIFF_NATIVE_SCATTER", "1")

import numpy as np
import torch
from easydict import EasyDict
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdMolDescriptors
from scipy import spatial
from torch_geometric.data import Batch
from torch_geometric.transforms import Compose

from models.bond_predictor import BondPredictor
from models.model import DiffGui
from utils.dataset import ProteinLigandData, get_dataset
from utils.evaluation.atom_num_config import CONFIG as ATOM_NUM_CONFIG
from utils.misc import seed_all
from utils.phore_prior import CountPrior
from utils.reconstruct import MolReconsError, reconstruct_from_generated_with_edges
from utils.sample_utils import seperate_outputs
from utils.transforms import FeatureComplex, make_data_placeholder
import torch.nn.functional as F

RDLogger.DisableLog("rdApp.*")

_FSCORES = None


def _load_fscores():
    global _FSCORES
    if _FSCORES is not None:
        return _FSCORES
    fp_path = Path(__file__).resolve().parents[1] / "utils" / "evaluation" / "fpscores.pkl.gz"
    with gzip.open(fp_path, "rb") as f:
        data = pickle.load(f)
    out = {}
    for row in data:
        score = float(row[0])
        for bit in row[1:]:
            out[bit] = score
    _FSCORES = out
    return _FSCORES


def compute_sa_score(mol):
    """Python 3.13 / modern RDKit compatible SA score (normalized 0..1, matching utils.evaluation.sascorer)."""
    fscores = _load_fscores()
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    fp = rdMolDescriptors.GetMorganFingerprint(mol, 2)
    fps = fp.GetNonzeroElements()
    score1 = 0.0
    nf = 0
    for bit_id, count in fps.items():
        nf += count
        score1 += fscores.get(bit_id, -4.0) * count
    score1 /= max(nf, 1)

    n_atoms = mol.GetNumAtoms()
    n_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    ri = mol.GetRingInfo()
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
    n_macro = sum(1 for ring in ri.AtomRings() if len(ring) > 8)

    size_pen = n_atoms ** 1.005 - n_atoms
    stereo_pen = math.log10(n_chiral + 1)
    spiro_pen = math.log10(n_spiro + 1)
    bridge_pen = math.log10(n_bridge + 1)
    macro_pen = math.log10(2.0) if n_macro > 0 else 0.0
    score2 = -(size_pen + stereo_pen + spiro_pen + bridge_pen + macro_pen)
    score3 = math.log(float(n_atoms) / len(fps)) * 0.5 if n_atoms > len(fps) else 0.0

    sa = score1 + score2 + score3
    sa = 11.0 - (sa - (-4.0) + 1.0) / (2.5 - (-4.0)) * 9.0
    if sa > 8.0:
        sa = 8.0 + math.log(sa + 1.0 - 9.0)
    sa = max(1.0, min(10.0, sa))
    return round((10.0 - sa) / 9.0, 4)


def compute_chem_metrics(mol):
    qed_val = float(QED.qed(mol))
    logp_val = float(Crippen.MolLogP(mol))
    sa_val = float(compute_sa_score(mol))
    mw = float(Descriptors.ExactMolWt(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    lipinski = int(mw <= 500) + int(hbd <= 5) + int(hba <= 10) + int(-2 <= logp_val <= 5) + int(rot <= 10)
    return dict(qed=round(qed_val, 4), sa=round(sa_val, 4), logp=round(logp_val, 4), mw=round(mw, 2), lipinski=lipinski)


def get_pocket_size(pocket_pos: np.ndarray) -> float:
    aa_dist = spatial.distance.pdist(pocket_pos, metric="euclidean")
    aa_dist_sort = np.sort(aa_dist)[::-1]
    return float(np.median(aa_dist_sort[:10]))


def sample_atom_num(pocket_size: float) -> int:
    bounds = ATOM_NUM_CONFIG["bounds"]
    idx = len(bounds)
    for i, b in enumerate(bounds):
        if b > pocket_size:
            idx = i
            break
    num_atom_list, prob_list = ATOM_NUM_CONFIG["bins"][idx]
    return int(np.random.choice(num_atom_list, p=prob_list))


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def to_jsonable_phore(phore_dict):
    out = {}
    for k, v in phore_dict.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out


def sync_target_backup(target_dir: Path, backup_root: Path | None):
    if backup_root is None:
        return
    dst = backup_root / target_dir.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(target_dir, dst)


def parse_shard(shard_str: str):
    idx_s, total_s = shard_str.split("/")
    idx, total = int(idx_s), int(total_s)
    if not (0 <= idx < total):
        raise ValueError(f"Invalid shard {shard_str}")
    return idx, total


def main():
    parser = argparse.ArgumentParser(description="Resumable CoPhoreDiff test-set benchmark sampler")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to CoPhoreDiff checkpoint (.pt)")
    parser.add_argument("--lmdb", type=str, default=None, help="Path to AncPhore LMDB (97 test targets)")
    parser.add_argument("--pockets-pt", type=str, default=None, help="Path to pre-extracted test pockets .pt (e.g. 100 targets)")
    parser.add_argument("--split", type=str, default="data/phore_split_ids.json", help="Path to split JSON")
    parser.add_argument("--outdir", type=str, required=True, help="Output directory")
    parser.add_argument("--backup-dir", type=str, default=None, help="Optional Drive directory to sync each completed target")
    parser.add_argument("--bond-ckpt", type=str, default=None, help="Optional DiffGui bond_trained.pt for uncertainty guidance")
    parser.add_argument("--guidance-scale", type=float, default=1e-4, help="Bond uncertainty guidance scale (default: 1e-4)")
    parser.add_argument("--num-mols", type=int, default=100, help="Valid molecules per target (default: 100)")
    parser.add_argument("--batch-size", type=int, default=12, help="Max sampling batch size (default: 12)")
    parser.add_argument("--target-atoms", type=int, default=4000, help="Adaptive pocket-atom budget per batch (0 disables adaptive sizing)")
    parser.add_argument("--max-fail-factor", type=int, default=3, help="Stop target after max_fail_factor * num_mols failures")
    parser.add_argument("--gui-strength", type=float, default=1.5, help="CFG guidance strength (default: 1.5)")
    parser.add_argument("--phore-gui-strength", type=float, default=None, help="Optional separate pharmacophore CFG strength (default: inherit --gui-strength or checkpoint config)")
    parser.add_argument("--discrete-cfg", type=str, default=None, choices=("legacy", "logprob"), help="Discrete CFG formula override: legacy (cond+uncond) or logprob ((1+w)log p_c - w log p_u)")
    parser.add_argument("--discrete-temp", type=float, default=1.0, help="Temperature divisor on discrete atom/bond logits before posterior sampling (default: 1.0; 0.5 matches legacy DiffGui sharpening)")
    parser.add_argument("--phore-min-k", type=int, default=None, help="Optional lower bound on sampled pharmacophore count K in [1, 6]")
    parser.add_argument("--phore-max-k", type=int, default=None, help="Optional upper bound on sampled pharmacophore count K in [1, 6]")
    parser.add_argument("--logp", type=float, default=2.0)
    parser.add_argument("--tpsa", type=float, default=100.0)
    parser.add_argument("--sa", type=float, default=1.0)
    parser.add_argument("--qed", type=float, default=0.80)
    parser.add_argument("--aff", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--shard", type=str, default="0/1", help="Shard i/N for multi-worker parallel runs (default: 0/1)")
    parser.add_argument("--max-targets", type=int, default=0, help="Limit number of targets for quick test (0 = all)")
    parser.add_argument("--save-raw", action="store_true", help="Also save raw joint tensors (.pt)")
    parser.add_argument("--compile-blocks", action="store_true", help="torch.compile NodeBlock, EdgeBlock & PosUpdate (dynamic=True) with native scatter")
    parser.add_argument("--native-scatter", action="store_true", help="Use PyTorch native index_add scatter_sum")
    parser.add_argument("--dynamic-queue", action="store_true", help="Dynamically claim targets in largest-pocket-first order across multi-GPU workers")
    parser.add_argument("--worker-id", type=str, default="0", help="Worker label for logs/claims under --dynamic-queue")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if args.compile_blocks:
        try:
            torch._dynamo.config.cache_size_limit = 64
        except Exception:
            pass

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    backup_root = Path(args.backup_dir) if args.backup_dir else None

    shard_idx, shard_total = parse_shard(args.shard)
    seed_all(args.seed + shard_idx)
    phore_rng = np.random.default_rng(args.seed + shard_idx)

    print(f"[Init] Loading checkpoint: {args.checkpoint}", flush=True)
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    train_config = ckpt["config"]
    ligand_atom_mode = train_config.data.transform.ligand_atom_mode
    featurizer = FeatureComplex(ligand_atom_mode, sample=True)
    transform = Compose([featurizer])

    model = DiffGui(
        config=train_config.model,
        protein_node_types=featurizer.protein_feat_dim,
        ligand_node_types=featurizer.atom_feat_dim,
        num_edge_types=featurizer.bond_feat_dim,
    ).to(args.device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    model.requires_grad_(False)
    phore_prior = CountPrior(**ckpt["phore_prior"]) if model.phore_enabled else None

    bond_predictor = None
    guidance = None
    if args.bond_ckpt:
        print(f"[Init] Loading bond predictor: {args.bond_ckpt} (uncertainty={args.guidance_scale})", flush=True)
        ckpt_bond = torch.load(args.bond_ckpt, map_location=args.device, weights_only=False)
        bond_predictor = BondPredictor(
            config=ckpt_bond["config"]["model"],
            protein_node_types=featurizer.protein_feat_dim,
            ligand_node_types=featurizer.atom_feat_dim,
            num_edge_types=featurizer.bond_feat_dim,
        ).to(args.device)
        bond_predictor.load_state_dict(ckpt_bond["model"], strict=True)
        bond_predictor.eval()
        bond_predictor.requires_grad_(False)
        guidance = ("uncertainty", args.guidance_scale)

    if args.compile_blocks:
        print("[Init] Compiling EGNN NodeBlock, EdgeBlock & PosUpdate modules (dynamic=True)...", flush=True)
        for i in range(len(model.denoiser.node_blocks_with_edge)):
            model.denoiser.node_blocks_with_edge[i] = torch.compile(
                model.denoiser.node_blocks_with_edge[i], dynamic=True
            )
        for i in range(len(model.denoiser.edge_blocks)):
            model.denoiser.edge_blocks[i] = torch.compile(
                model.denoiser.edge_blocks[i], dynamic=True
            )
        for i in range(len(model.denoiser.pos_blocks)):
            model.denoiser.pos_blocks[i] = torch.compile(
                model.denoiser.pos_blocks[i], dynamic=True
            )
        if bond_predictor is not None:
            for i in range(len(bond_predictor.encoder.node_blocks_with_edge)):
                bond_predictor.encoder.node_blocks_with_edge[i] = torch.compile(
                    bond_predictor.encoder.node_blocks_with_edge[i], dynamic=True
                )
            for i in range(len(bond_predictor.encoder.edge_blocks)):
                bond_predictor.encoder.edge_blocks[i] = torch.compile(
                    bond_predictor.encoder.edge_blocks[i], dynamic=True
                )

    if args.pockets_pt:
        raw_pockets = torch.load(args.pockets_pt, map_location="cpu", weights_only=False)
        test_set = []
        for rec in raw_pockets:
            d = ProteinLigandData(
                sample_id=rec["sample_id"],
                protein_filename=rec["protein_filename"],
                protein_element=rec["protein_element"].long(),
                protein_pos=rec["protein_pos"].float(),
                protein_atom_to_aa_type=rec["protein_atom_to_aa_type"].long(),
                protein_is_backbone=rec["protein_is_backbone"].bool(),
            )
            d.protein_num_atoms = len(d.protein_element)
            elem = d.protein_element.view(-1, 1) == featurizer.protein_atomic_numbers.view(1, -1)
            aa = F.one_hot(d.protein_atom_to_aa_type, num_classes=featurizer.max_num_aa)
            bb = d.protein_is_backbone.view(-1, 1).long()
            d.protein_atom_feat = torch.cat([elem, aa, bb], dim=-1)
            test_set.append(d)
    elif args.lmdb:
        data_cfg = EasyDict(name="protein_ligand_phore", path=args.lmdb, split=args.split)
        _, subsets = get_dataset(config=data_cfg, transform=transform)
        test_set = subsets["test"]
    else:
        raise ValueError("Provide either --pockets-pt or --lmdb")
    total_targets = len(test_set)
    if args.dynamic_queue:
        # Longest Processing Time first (largest pocket first) minimizes tail skew across GPUs
        indices = sorted(range(total_targets), key=lambda i: len(test_set[i].protein_pos), reverse=True)
        claims_dir = outdir / "_claims"
        claims_dir.mkdir(parents=True, exist_ok=True)
    else:
        indices = [i for i in range(total_targets) if i % shard_total == shard_idx]
        claims_dir = None
    if args.max_targets > 0:
        indices = indices[: args.max_targets]

    gpu_name = torch.cuda.get_device_name(args.device) if torch.cuda.is_available() else "CPU"
    print(
        f"[Init] GPU={gpu_name} | worker={args.worker_id} | total_test={total_targets} | "
        f"queue={'dynamic_LPT' if args.dynamic_queue else args.shard} ({len(indices)} targets) | "
        f"num_mols={args.num_mols} | batch_size={args.batch_size} | target_atoms={args.target_atoms} | "
        f"bond_guidance={guidance} | discrete_temp={args.discrete_temp} | compile_blocks={args.compile_blocks}",
        flush=True,
    )

    label_row = torch.tensor([[args.logp, args.tpsa, args.sa, args.qed, args.aff]], dtype=torch.float32, device=args.device)
    campaign_t0 = time.time()

    for pos_in_shard, ds_idx in enumerate(indices, 1):
        data = test_set[ds_idx]
        name = str(data.sample_id)
        t_dir = outdir / name
        sdf_dir = t_dir / f"{name}_SDF"
        phore_dir = t_dir / "phores"
        status_path = t_dir / "status.json"
        metrics_path = t_dir / "metrics.json"
        smiles_path = t_dir / "SMILES.txt"

        # Auto-restore from backup if local missing
        if not status_path.exists() and backup_root is not None and (backup_root / name / "status.json").exists():
            shutil.copytree(backup_root / name, t_dir, dirs_exist_ok=True)

        if status_path.exists():
            try:
                st_pre = json.loads(status_path.read_text(encoding="utf8"))
                if st_pre.get("done", False):
                    if not args.dynamic_queue:
                        print(
                            f"[{pos_in_shard}/{len(indices)}] SKIP {name} (already done: {st_pre.get('finished')}/{args.num_mols}, failed={st_pre.get('failed')})",
                            flush=True,
                        )
                    continue
            except Exception:
                pass

        claim_lock = None
        if claims_dir is not None:
            claim_lock = claims_dir / f"{name}.lock"
            try:
                claim_lock.mkdir(exist_ok=False)
                (claim_lock / "owner.txt").write_text(f"worker={args.worker_id} pid={os.getpid()}\n", encoding="utf8")
            except FileExistsError:
                continue

        try:
            existing_records = []
            failed_count = 0
            attempts = 0
            if status_path.exists():
                st = json.loads(status_path.read_text(encoding="utf8"))
                if st.get("done", False):
                    continue
                failed_count = int(st.get("failed", 0))
                attempts = int(st.get("attempts", 0))
                if metrics_path.exists():
                    existing_records = json.loads(metrics_path.read_text(encoding="utf8"))

            if args.dynamic_queue:
                seed_all(args.seed + ds_idx * 1000 + attempts)
                phore_rng = np.random.default_rng(args.seed + ds_idx * 1000 + attempts)

            sdf_dir.mkdir(parents=True, exist_ok=True)
            if model.phore_enabled:
                phore_dir.mkdir(parents=True, exist_ok=True)

            t0 = time.time()
            pocket_atoms = len(data.protein_pos)
            pocket_size = get_pocket_size(data.protein_pos.detach().cpu().numpy())
            max_failures = args.max_fail_factor * args.num_mols
            if args.target_atoms > 0:
                cur_bs = max(2, min(args.batch_size, args.target_atoms // max(pocket_atoms, 1)))
            else:
                cur_bs = args.batch_size

            print(
                f"[w{args.worker_id} {pos_in_shard}/{len(indices)}] START {name} (pocket_atoms={pocket_atoms}, "
                f"pocket_size={pocket_size:.2f}, batch_size={cur_bs}, resume={len(existing_records)}/{args.num_mols})",
                flush=True,
            )

            while len(existing_records) < args.num_mols:
                if failed_count > max_failures:
                    print(f"  [WARN] {name}: exceeded max failures ({failed_count} > {max_failures}), stopping target.", flush=True)
                    break

                remaining = args.num_mols - len(existing_records)
                # Request a small oversample when close to finish to minimize tail batches, capped at cur_bs
                n_graphs = min(cur_bs, max(remaining, min(cur_bs, remaining * 2)))
                batch = Batch.from_data_list([data.clone() for _ in range(n_graphs)], follow_batch=["protein_element"]).to(args.device)

                ligand_num_atoms = [sample_atom_num(pocket_size) for _ in range(n_graphs)]
                batch_holder = make_data_placeholder(n_nodes_list=ligand_num_atoms, device=args.device)
                batch_node = batch_holder["batch_node"]
                halfedge_index = batch_holder["halfedge_index"]
                batch_halfedge = batch_holder["batch_halfedge"]

                if model.phore_enabled:
                    pocket_counts = torch.bincount(batch.protein_element_batch).tolist()
                    phore_counts = [
                        phore_prior.sample(m, rng=phore_rng, min_k=args.phore_min_k, max_k=args.phore_max_k)
                        for m in pocket_counts
                    ]
                else:
                    phore_counts = None

                try:
                    outputs = model.sample(
                        n_graphs=n_graphs,
                        protein_node=batch.protein_atom_feat.float(),
                        protein_pos=batch.protein_pos,
                        protein_batch=batch.protein_element_batch,
                        ligand_batch=batch_node,
                        halfedge_index=halfedge_index,
                        halfedge_batch=batch_halfedge,
                        batch_lab=label_row.expand(n_graphs, -1),
                        gui_strength=args.gui_strength,
                        bond_predictor=bond_predictor,
                        guidance=guidance,
                        phore_counts=phore_counts,
                        phore_gui_strength=args.phore_gui_strength,
                        discrete_cfg=args.discrete_cfg,
                        discrete_temp=args.discrete_temp,
                    )
                except torch.cuda.OutOfMemoryError:
                    del batch, batch_holder, batch_node, halfedge_index, batch_halfedge
                    torch.cuda.empty_cache()
                    if cur_bs <= 2:
                        raise
                    cur_bs = max(2, cur_bs // 2)
                    print(f"  [OOM] {name}: reducing batch_size -> {cur_bs} and retrying...", flush=True)
                    continue

                phore_output = outputs.pop("phore", None)
                if phore_output is not None:
                    phore_output = {k: v.cpu().numpy() for k, v in phore_output.items()}
                    if args.save_raw:
                        raw_dir = t_dir / "joint_raw"
                        raw_dir.mkdir(exist_ok=True)
                        torch.save(
                            dict(
                                ligand={k: [v.cpu() for v in vals] for k, vals in outputs.items()},
                                phore=phore_output,
                                sample_name=name,
                                ligand_batch=batch_node.cpu(),
                                halfedge_index=halfedge_index.cpu(),
                            ),
                            raw_dir / f"{attempts:06d}.pt",
                        )

                outputs_np = {k: [v.cpu().numpy() for v in vals] for k, vals in outputs.items()}
                bn_np = batch_node.cpu().numpy()
                hi_np = halfedge_index.cpu().numpy()
                bh_np = batch_halfedge.cpu().numpy()

                try:
                    output_list = seperate_outputs(outputs_np, n_graphs, bn_np, hi_np, bh_np)
                except Exception as e:
                    print(f"  [WARN] {name}: seperate_outputs failed: {e}", flush=True)
                    failed_count += n_graphs
                    attempts += n_graphs
                    continue

                for i_mol, output_mol in enumerate(output_list):
                    if len(existing_records) >= args.num_mols:
                        break
                    attempts += 1
                    mol_info = featurizer.decode_output(
                        pred_node=output_mol["pred"][0],
                        pred_pos=output_mol["pred"][1],
                        pred_halfedge=output_mol["pred"][2],
                        halfedge_index=output_mol["halfedge_index"],
                    )
                    phore_mol = None
                    if phore_output is not None:
                        mask = phore_output["batch"] == i_mol
                        phore_mol = {
                            k: phore_output[k][mask]
                            for k in (
                                "pos",
                                "type",
                                "feature",
                                "direction",
                                "has_direction",
                                "direction_raw",
                                "direction_logits",
                            )
                            if k in phore_output
                        }
                    try:
                        rdmol = reconstruct_from_generated_with_edges(mol_info, add_edge=None)
                        smiles = Chem.MolToSmiles(rdmol)
                    except (MolReconsError, Exception):
                        failed_count += 1
                        continue

                    if "." in smiles or re.search(r"B(?![rR]\b)", smiles):
                        failed_count += 1
                        continue

                    try:
                        chem = compute_chem_metrics(rdmol)
                    except Exception:
                        failed_count += 1
                        continue

                    mol_idx = len(existing_records)
                    Chem.MolToMolFile(rdmol, str(sdf_dir / f"{mol_idx}.sdf"))
                    if phore_mol is not None:
                        atomic_json(phore_dir / f"{mol_idx}.json", to_jsonable_phore(phore_mol))

                    rec = dict(index=mol_idx, smiles=smiles, num_atoms=int(rdmol.GetNumAtoms()), **chem)
                    existing_records.append(rec)

                # Checkpoint progress after every batch
                atomic_json(metrics_path, existing_records)
                smiles_path.write_text("\n".join(r["smiles"] for r in existing_records) + ("\n" if existing_records else ""), encoding="utf8")
                atomic_json(
                    status_path,
                    dict(
                        sample_id=name,
                        finished=len(existing_records),
                        target_num_mols=args.num_mols,
                        failed=failed_count,
                        attempts=attempts,
                        validity=round(len(existing_records) / max(attempts, 1), 4),
                        elapsed_sec=round(time.time() - t0, 1),
                        done=False,
                    ),
                )
                print(
                    f"  [w{args.worker_id} {name}] {len(existing_records)}/{args.num_mols} valid | failed={failed_count} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

            elapsed = time.time() - t0
            mean_qed = float(np.mean([r["qed"] for r in existing_records])) if existing_records else 0.0
            mean_sa = float(np.mean([r["sa"] for r in existing_records])) if existing_records else 0.0
            atomic_json(
                status_path,
                dict(
                    sample_id=name,
                    finished=len(existing_records),
                    target_num_mols=args.num_mols,
                    failed=failed_count,
                    attempts=attempts,
                    validity=round(len(existing_records) / max(attempts, 1), 4),
                    mean_qed=round(mean_qed, 4),
                    mean_sa=round(mean_sa, 4),
                    elapsed_sec=round(elapsed, 1),
                    done=True,
                ),
            )
            sync_target_backup(t_dir, backup_root)
            print(
                f"[w{args.worker_id}] DONE {name}: {len(existing_records)}/{args.num_mols} valid "
                f"(val={len(existing_records)/max(attempts,1):.1%}, QED={mean_qed:.3f}, SA={mean_sa:.3f}, {elapsed:.1f}s)",
                flush=True,
            )
        finally:
            if claim_lock is not None and claim_lock.exists():
                shutil.rmtree(claim_lock, ignore_errors=True)

    print(f"[Campaign] Worker {args.worker_id} finished in {(time.time() - campaign_t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
