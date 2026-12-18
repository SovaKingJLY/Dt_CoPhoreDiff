#!/usr/bin/env python3
"""48-core CPU asynchronous benchmark evaluator for CoPhoreDiff outputs.

Runs strictly on CPU (no GPU interference) alongside the G4 sampler and computes:
  1. RDKit drug-likeness & chemistry: QED, SA (DiffGui normalized 0..1), LogP, TPSA, MW,
     HBD, HBA, RotBonds, Lipinski (5-point & 4-rule >=3/4 pass), Ring>6, Sim-to-Ref,
     Uniqueness, Diversity.
  2. AutoDock Vina 1.2.7 (benchmark.md exact protocol): full protein ATOM heavy atoms ->
     OpenBabel -xr -h PDBQT; box = ref crystal ligand bbox + 12 A (min 22 A);
     --score_only (Vina Score), --local_only (Vina Min), Clash (Score > 0), Better Ref Min.
  3. PoseBusters (config="dock"): all 18 physical/chemical/steric validity checks.
  4. PLIP (PDBComplex): protein-ligand interaction counts + residue-level IFP Tanimoto & Recall
     against the crystal reference ligand.
  5. 3D Pharmacophore self-consistency (@2.0 A and @1.5 A) via RDKit BaseFeatures.fdef.

Supports per-molecule incremental caching and --watch mode to evaluate targets as they finish.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import ChemicalFeatures, Crippen, Descriptors, Lipinski, QED, AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

PHORE_TYPES = ("MB", "HD", "AR", "PO", "HA", "HY", "NE", "CV", "CR", "XB")
PHORE_TO_RDKIT = {
    "HD": {"Donor"},
    "HA": {"Acceptor"},
    "AR": {"Aromatic"},
    "HY": {"Hydrophobe", "LumpedHydrophobe"},
    "PO": {"PosIonizable"},
    "NE": {"NegIonizable"},
    "CR": {"Aromatic", "Hydrophobe", "LumpedHydrophobe"},
}

_FSCORES = None
_FEAT_FACTORY = None
_PB_BUSTER = None


def _get_fscores():
    global _FSCORES
    if _FSCORES is None:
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


def _get_feat_factory():
    global _FEAT_FACTORY
    if _FEAT_FACTORY is None:
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _FEAT_FACTORY = ChemicalFeatures.BuildFeatureFactory(fdef)
    return _FEAT_FACTORY


def run_pb_with_timeout(sdf_path: Path, clean_pdb: Path, timeout: int = 30) -> dict[str, bool]:
    buster = _get_buster()
    if not hasattr(os, "fork"):
        df = buster.bust([str(sdf_path)], None, str(clean_pdb))
        row = df.iloc[0].to_dict()
        return {k: bool(v) for k, v in row.items() if isinstance(v, (bool, np.bool_))}
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            df = buster.bust([str(sdf_path)], None, str(clean_pdb))
            row = df.iloc[0].to_dict()
            payload = json.dumps(
                {k: bool(v) for k, v in row.items() if isinstance(v, (bool, np.bool_))}
            ).encode("utf8")
            os.write(w_fd, payload)
        except Exception as ex:
            os.write(w_fd, json.dumps({"__error__": repr(ex)[:200]}).encode("utf8"))
        finally:
            os.close(w_fd)
            os._exit(0)
    os.close(w_fd)
    deadline = time.monotonic() + timeout
    status = None
    while True:
        wpid, st = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            status = st
            break
        if time.monotonic() >= deadline:
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            os.close(r_fd)
            raise TimeoutError(f"posebusters_timeout_{timeout}s")
        time.sleep(0.02)
    chunks = []
    while True:
        b = os.read(r_fd, 65536)
        if not b:
            break
        chunks.append(b)
    os.close(r_fd)
    raw = b"".join(chunks).decode("utf8", errors="replace").strip()
    if not raw:
        raise RuntimeError(f"posebusters_empty_status_{status}")
    res = json.loads(raw)
    if "__error__" in res:
        raise RuntimeError(res["__error__"])
    return res


def _get_buster():
    global _PB_BUSTER
    if _PB_BUSTER is None:
        from posebusters import PoseBusters
        _PB_BUSTER = PoseBusters(config="dock", max_workers=0)
        for mod in _PB_BUSTER.config.get("modules", []):
            if mod.get("function") == "energy_ratio":
                mod.setdefault("parameters", {})["num_threads"] = 1
    return _PB_BUSTER


def atomic_json(path: Path, obj: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def compute_sa_score(mol) -> float:
    fscores = _get_fscores()
    mol2 = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
    fp = rdMolDescriptors.GetMorganFingerprint(mol2, 2)
    fps = fp.GetNonzeroElements()
    score1 = 0.0
    nf = 0
    for bit_id, count in fps.items():
        nf += count
        score1 += fscores.get(bit_id, -4.0) * count
    score1 /= max(nf, 1)

    n_atoms = mol2.GetNumAtoms()
    n_chiral = len(Chem.FindMolChiralCenters(mol2, includeUnassigned=True))
    ri = mol2.GetRingInfo()
    n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol2)
    n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol2)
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


def read_sdf_mol(path: Path):
    suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    mol = suppl[0] if len(suppl) > 0 else None
    if mol is None:
        suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
        mol = suppl[0] if len(suppl) > 0 else None
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                return None
    return mol


def compute_rdkit_props(mol, ref_fp=None) -> dict[str, Any]:
    mol_noh = Chem.RemoveHs(mol)
    smi = Chem.MolToSmiles(mol_noh)
    qed = float(QED.qed(mol_noh))
    sa = float(compute_sa_score(mol_noh))
    logp = float(Crippen.MolLogP(mol_noh))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol_noh))
    mw = float(Descriptors.ExactMolWt(mol_noh))
    hbd = int(Lipinski.NumHDonors(mol_noh))
    hba = int(Lipinski.NumHAcceptors(mol_noh))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol_noh))
    r4 = int(mw <= 500) + int(logp <= 5) + int(hbd <= 5) + int(hba <= 10)
    lip5 = r4 + int(rot <= 10)
    rings = mol_noh.GetRingInfo().AtomRings()
    max_ring = max((len(r) for r in rings), default=0)
    sim_ref = None
    if ref_fp is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol_noh, 2, nBits=2048)
        sim_ref = round(float(DataStructs.TanimotoSimilarity(fp, ref_fp)), 4)
    return {
        "smiles": smi,
        "num_heavy_atoms": int(mol_noh.GetNumHeavyAtoms()),
        "qed": round(qed, 4),
        "sa": round(sa, 4),
        "logp": round(logp, 4),
        "tpsa": round(tpsa, 2),
        "mw": round(mw, 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot,
        "lipinski_5": lip5,
        "lipinski_pass4": bool(r4 >= 3),
        "max_ring_size": max_ring,
        "ring_gt6": bool(max_ring > 6),
        "sim_to_ref": sim_ref,
    }


def compute_phore_consistency(mol, phore_json_path: Path) -> dict[str, Any]:
    if not phore_json_path.exists():
        return {}
    try:
        ph = json.loads(phore_json_path.read_text(encoding="utf8"))
        coords = np.asarray(ph.get("pos", []), dtype=float)
        types = ph.get("type", [])
        if len(coords) == 0 or len(coords) != len(types):
            return {}
        ff = _get_feat_factory()
        feats = ff.GetFeaturesForMol(mol)
        by_fam: dict[str, list[np.ndarray]] = {}
        for f in feats:
            fam = f.GetFamily()
            p = f.GetPos()
            by_fam.setdefault(fam, []).append(np.array([p.x, p.y, p.z], dtype=float))
        n_eval = 0
        hit_20 = 0
        hit_15 = 0
        dists = []
        for xyz, t_idx in zip(coords, types):
            t_name = PHORE_TYPES[int(t_idx)] if 0 <= int(t_idx) < len(PHORE_TYPES) else ""
            fams = PHORE_TO_RDKIT.get(t_name)
            if not fams:
                continue
            n_eval += 1
            cands = []
            for fm in fams:
                cands.extend(by_fam.get(fm, []))
            if not cands:
                dists.append(99.0)
                continue
            dmin = float(min(np.linalg.norm(xyz - c) for c in cands))
            dists.append(dmin)
            if dmin <= 2.0:
                hit_20 += 1
            if dmin <= 1.5:
                hit_15 += 1
        if n_eval == 0:
            return {}
        return {
            "phore_n_eval": n_eval,
            "phore_hit_2A": round(hit_20 / n_eval, 4),
            "phore_hit_1_5A": round(hit_15 / n_eval, 4),
            "phore_all_hit_2A": bool(hit_20 == n_eval),
            "phore_median_dist": round(float(np.median(dists)), 3),
        }
    except Exception:
        return {}


def parse_vina_energy(text: str) -> float | None:
    for pat in (
        r"Estimated Free Energy of Binding\s*:\s*([-+]?\d+(?:\.\d+)?)",
        r"Affinity:\s*([-+]?\d+(?:\.\d+)?)",
    ):
        m = re.search(pat, text)
        if m:
            val = float(m.group(1))
            if math.isfinite(val):
                return val
    return None


def run_vina_pair(vina_bin: str, receptor_pdbqt: Path, lig_pdbqt: Path, center: list[float], size: list[float]):
    base = [
        vina_bin,
        "--receptor", str(receptor_pdbqt),
        "--ligand", str(lig_pdbqt),
        "--cpu", "1",
        "--center_x", f"{center[0]:.4f}", "--center_y", f"{center[1]:.4f}", "--center_z", f"{center[2]:.4f}",
        "--size_x", f"{size[0]:.4f}", "--size_y", f"{size[1]:.4f}", "--size_z", f"{size[2]:.4f}",
    ]
    r_score = subprocess.run(base + ["--score_only"], capture_output=True, text=True, timeout=120)
    v_score = parse_vina_energy(r_score.stdout + "\n" + r_score.stderr) if r_score.returncode == 0 else None
    r_min = subprocess.run(base + ["--local_only"], capture_output=True, text=True, timeout=180)
    v_min = parse_vina_energy(r_min.stdout + "\n" + r_min.stderr) if r_min.returncode == 0 else None
    return v_score, v_min


def sdf_to_lig_pdb_lines(sdf_path: Path, tmp_dir: Path) -> list[str]:
    lig_pdb = tmp_dir / "lig.pdb"
    subprocess.run(["obabel", str(sdf_path), "-O", str(lig_pdb)], capture_output=True, check=True, timeout=60)
    out_lines = []
    atom_serial = 90001
    for line in lig_pdb.read_text(errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            # Normalize residue name to LIG, chain Z, resseq 999
            padded = line.ljust(80)
            new_line = (
                "HETATM"
                + f"{atom_serial:5d}"
                + padded[11:17]
                + "LIG"
                + " Z"
                + " 999"
                + padded[26:]
            )
            out_lines.append(new_line)
            atom_serial += 1
    return out_lines


def run_plip_on_sdf(receptor_clean_pdb: Path, sdf_path: Path, tmp_dir: Path) -> tuple[dict[str, int], set[tuple[str, str]]]:
    from plip.structure.preparation import PDBComplex

    rec_lines = [l for l in receptor_clean_pdb.read_text(errors="replace").splitlines() if l.startswith("ATOM  ")]
    lig_lines = sdf_to_lig_pdb_lines(sdf_path, tmp_dir)
    complex_pdb = tmp_dir / "complex.pdb"
    complex_pdb.write_text("\n".join(rec_lines + ["TER"] + lig_lines + ["END"]) + "\n", encoding="utf8")

    mol_plip = PDBComplex()
    mol_plip.load_pdb(str(complex_pdb))
    mol_plip.analyze()

    # Locate our LIG:Z:999 site
    target_site = None
    for bsid, inter in mol_plip.interaction_sets.items():
        if "LIG:Z" in bsid or bsid.startswith("LIG"):
            target_site = inter
            break
    if target_site is None and mol_plip.interaction_sets:
        # Fallback to largest ligand site if PLIP renamed it
        target_site = next(iter(mol_plip.interaction_sets.values()))

    counts = {
        "plip_hydrophobic": 0,
        "plip_hbonds": 0,
        "plip_water_bridges": 0,
        "plip_salt_bridges": 0,
        "plip_pi_stacks": 0,
        "plip_pi_cation": 0,
        "plip_halogen": 0,
        "plip_metal": 0,
    }
    ifp: set[tuple[str, str]] = set()
    if target_site is None:
        counts["plip_total"] = 0
        return counts, ifp

    mapping = [
        ("plip_hydrophobic", "HYD", target_site.hydrophobic_contacts),
        ("plip_hbonds", "HB", list(target_site.hbonds_pdon) + list(target_site.hbonds_ldon)),
        ("plip_water_bridges", "WB", target_site.water_bridges),
        ("plip_salt_bridges", "SB", list(target_site.saltbridge_lneg) + list(target_site.saltbridge_pneg)),
        ("plip_pi_stacks", "PI", target_site.pistacking),
        ("plip_pi_cation", "PC", list(target_site.pication_laro) + list(target_site.pication_paro)),
        ("plip_halogen", "XB", target_site.halogen_bonds),
        ("plip_metal", "MB", target_site.metal_complexes),
    ]
    for key, tag, items in mapping:
        counts[key] = len(items)
        for it in items:
            reschain = getattr(it, "reschain", "")
            resnr = getattr(it, "resnr", "")
            restype = getattr(it, "restype", "")
            ifp.add((tag, f"{reschain}:{resnr}:{restype}"))
    counts["plip_total"] = sum(counts.values())
    return counts, ifp


def run_plip_isolated(receptor_clean_pdb: Path, sdf_path: Path, timeout: int = 60) -> tuple[dict[str, int], set[tuple[str, str]]]:
    """Run PLIP in an isolated subprocess so OpenBabel C++ segfaults can never crash the worker pool."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--plip-worker", str(receptor_clean_pdb), str(sdf_path)],
        capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"plip_worker_rc={proc.returncode}")
    for line in proc.stdout.splitlines():
        if line.startswith("PLIP_JSON:"):
            payload = json.loads(line[len("PLIP_JSON:"):])
            return payload["counts"], {tuple(x) for x in payload["ifp"]}
    raise RuntimeError("plip_worker_no_output")


def prepare_target_receptor(sid: str, receptor_root: Path, cache_root: Path, vina_bin: str) -> dict[str, Any]:
    t_cache = cache_root / sid
    meta_path = t_cache / "receptor_meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf8"))

    src_dir = receptor_root / sid
    prot_pdb = src_dir / f"{sid}_protein.pdb"
    ref_sdf = src_dir / f"{sid}_ligand.sdf"
    if not prot_pdb.exists() or not ref_sdf.exists():
        return {"available": False, "reason": "missing_receptor_or_ref"}

    t_cache.mkdir(parents=True, exist_ok=True)
    clean_pdb = t_cache / "receptor_clean.pdb"
    rec_pdbqt = t_cache / "receptor.pdbqt"
    ref_h_sdf = t_cache / "ref_ligand_h.sdf"
    ref_pdbqt = t_cache / "ref_ligand.pdbqt"

    lines = [
        l for l in prot_pdb.read_text(errors="replace").splitlines()
        if l.startswith("ATOM  ")
        and l[76:78].strip() not in ("H", "D")
        and not l[12:16].strip().startswith("H")
    ]
    clean_pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf8")

    r_ob = subprocess.run(
        ["obabel", str(clean_pdb), "-O", str(rec_pdbqt), "-xr", "-h"],
        capture_output=True, text=True, timeout=120,
    )
    if r_ob.returncode != 0 or not rec_pdbqt.exists():
        return {"available": False, "reason": f"obabel_receptor_failed: {r_ob.stderr[-200:]}"}

    ref_mol = read_sdf_mol(ref_sdf)
    if ref_mol is None:
        return {"available": False, "reason": "rdkit_ref_load_failed"}
    ref_noh = Chem.RemoveHs(ref_mol)
    xyz = ref_noh.GetConformer().GetPositions()
    center = ((xyz.min(0) + xyz.max(0)) / 2.0).tolist()
    size = np.maximum(np.ceil(np.ptp(xyz, axis=0) + 12.0), 22.0).tolist()

    ref_mol_h = Chem.AddHs(ref_noh, addCoords=True)
    w = Chem.SDWriter(str(ref_h_sdf))
    w.write(ref_mol_h)
    w.close()
    subprocess.run(["obabel", str(ref_h_sdf), "-O", str(ref_pdbqt)], capture_output=True, check=True, timeout=60)

    ref_v_score, ref_v_min = run_vina_pair(vina_bin, rec_pdbqt, ref_pdbqt, center, size)
    ref_props = compute_rdkit_props(ref_noh)

    ref_plip_counts, ref_ifp = {}, set()
    try:
        ref_plip_counts, ref_ifp = run_plip_isolated(clean_pdb, ref_h_sdf, timeout=90)
    except Exception:
        pass

    meta = {
        "available": True,
        "sid": sid,
        "receptor_clean_pdb": str(clean_pdb),
        "receptor_pdbqt": str(rec_pdbqt),
        "ref_sdf": str(ref_sdf),
        "ref_h_sdf": str(ref_h_sdf),
        "center": [round(x, 4) for x in center],
        "size": [round(x, 4) for x in size],
        "ref_vina_score": round(ref_v_score, 4) if ref_v_score is not None else None,
        "ref_vina_min": round(ref_v_min, 4) if ref_v_min is not None else None,
        "ref_props": ref_props,
        "ref_plip_counts": ref_plip_counts,
        "ref_plip_ifp": sorted([list(x) for x in ref_ifp]),
    }
    atomic_json(meta_path, meta)
    return meta


def eval_single_molecule(job: dict[str, Any]) -> dict[str, Any]:
    idx = job["idx"]
    sdf_path = Path(job["sdf_path"])
    phore_path = Path(job["phore_path"])
    cache_path = Path(job["cache_path"])
    meta = job["meta"]
    vina_bin = job["vina_bin"]
    do_vina = job["do_vina"]
    do_pb = job["do_pb"]
    do_plip = job["do_plip"]

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf8"))
            if cached.get("version") == 1:
                return cached
        except Exception:
            pass

    mol = read_sdf_mol(sdf_path)
    if mol is None:
        rec = {"version": 1, "index": idx, "error": "sdf_load_failed"}
        atomic_json(cache_path, rec)
        return rec

    ref_fp = None
    if meta.get("available") and meta.get("ref_sdf"):
        ref_m = read_sdf_mol(Path(meta["ref_sdf"]))
        if ref_m is not None:
            ref_fp = AllChem.GetMorganFingerprintAsBitVect(Chem.RemoveHs(ref_m), 2, nBits=2048)

    rec: dict[str, Any] = {"version": 1, "index": idx}
    rec.update(compute_rdkit_props(mol, ref_fp=ref_fp))
    rec.update(compute_phore_consistency(mol, phore_path))

    if not meta.get("available"):
        atomic_json(cache_path, rec)
        return rec

    clean_pdb = Path(meta["receptor_clean_pdb"])
    rec_pdbqt = Path(meta["receptor_pdbqt"])
    center = meta["center"]
    size = meta["size"]
    ref_v_min = meta.get("ref_vina_min")
    ref_ifp = {tuple(x) for x in meta.get("ref_plip_ifp", [])}

    with tempfile.TemporaryDirectory(prefix=f"ev_{meta['sid']}_{idx}_") as td:
        tdir = Path(td)
        mol_h = Chem.AddHs(Chem.RemoveHs(mol), addCoords=True)
        lig_h_sdf = tdir / "lig_h.sdf"
        w = Chem.SDWriter(str(lig_h_sdf))
        w.write(mol_h)
        w.close()

        # 1. AutoDock Vina 1.2.7
        if do_vina:
            try:
                lig_pdbqt = tdir / "lig.pdbqt"
                r_ob = subprocess.run(["obabel", str(lig_h_sdf), "-O", str(lig_pdbqt)], capture_output=True, timeout=60)
                if r_ob.returncode == 0 and lig_pdbqt.exists():
                    v_score, v_min = run_vina_pair(vina_bin, rec_pdbqt, lig_pdbqt, center, size)
                    rec["vina_score"] = round(v_score, 4) if v_score is not None else None
                    rec["vina_min"] = round(v_min, 4) if v_min is not None else None
                    rec["clash"] = bool(v_score > 0.0) if v_score is not None else None
                    if v_min is not None and ref_v_min is not None:
                        rec["better_ref_min"] = bool(v_min <= ref_v_min)
                    else:
                        rec["better_ref_min"] = None
            except Exception as e:
                rec["vina_error"] = repr(e)[:200]

        # 2. PoseBusters (config="dock", 30s per-molecule timeout to prevent pathological RDKit macrocycle hangs)
        if do_pb:
            try:
                bool_checks = run_pb_with_timeout(sdf_path, clean_pdb, timeout=30)
                rec["pb_all_pass"] = bool(all(bool_checks.values())) if bool_checks else False
                rec["pb_n_pass"] = int(sum(bool_checks.values()))
                rec["pb_n_total"] = int(len(bool_checks))
                for ck in (
                    "sanitization", "all_atoms_connected", "bond_lengths", "bond_angles",
                    "internal_steric_clash", "aromatic_ring_flatness", "double_bond_flatness",
                    "internal_energy", "minimum_distance_to_protein", "volume_overlap_with_protein",
                    "tetrahedral_chirality",
                ):
                    if ck in bool_checks:
                        rec[f"pb_{ck}"] = bool_checks[ck]
            except Exception as e:
                rec["pb_all_pass"] = None
                rec["pb_error"] = repr(e)[:200]

        # 3. PLIP (isolated subprocess to prevent OpenBabel C++ segfaults killing ProcessPool)
        if do_plip:
            try:
                plip_counts, ifp = run_plip_isolated(clean_pdb, lig_h_sdf, timeout=60)
                rec.update(plip_counts)
                if ref_ifp:
                    inter = len(ifp & ref_ifp)
                    union = len(ifp | ref_ifp)
                    rec["plip_ifp_tanimoto"] = round(inter / union, 4) if union > 0 else 0.0
                    rec["plip_ifp_recall"] = round(inter / len(ref_ifp), 4)
                else:
                    rec["plip_ifp_tanimoto"] = None
                    rec["plip_ifp_recall"] = None
            except Exception as e:
                rec["plip_error"] = repr(e)[:200]

    atomic_json(cache_path, rec)
    return rec


PB_MOL_KEYS = (
    "pb_sanitization",
    "pb_all_atoms_connected",
    "pb_bond_lengths",
    "pb_bond_angles",
    "pb_internal_steric_clash",
    "pb_aromatic_ring_flatness",
    "pb_double_bond_flatness",
    "pb_internal_energy",
)
PB_PROT_KEYS = (
    "pb_minimum_distance_to_protein",
    "pb_volume_overlap_with_protein",
)


def pb_group_pass(rec: dict[str, Any], keys: tuple[str, ...]) -> bool | None:
    if rec.get("pb_all_pass") is None:
        return None
    return all(rec.get(k) is not False for k in keys)


def mean_or_none(vals):
    xs = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(float(np.mean(xs)), 4) if xs else None


def median_or_none(vals):
    xs = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(float(np.median(xs)), 4) if xs else None


def compute_diversity(smiles_list: list[str]) -> float | None:
    fps = []
    for smi in smiles_list:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    if len(fps) < 2:
        return None
    sims = []
    for i in range(len(fps)):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1:]))
    return round(float(1.0 - np.mean(sims)), 4) if sims else None


def evaluate_target(
    t_dir: Path,
    receptor_root: Path,
    cache_root: Path,
    vina_bin: str,
    workers: int,
    do_vina: bool,
    do_pb: bool,
    do_plip: bool,
    backup_root: Path | None,
) -> dict[str, Any] | None:
    sid = t_dir.name
    sdf_dir = t_dir / f"{sid}_SDF"
    status_path = t_dir / "status.json"
    if not sdf_dir.exists() or not status_path.exists():
        return None
    st = json.loads(status_path.read_text(encoding="utf8"))
    sdf_files = sorted(sdf_dir.glob("*.sdf"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999999)
    if not sdf_files:
        return None

    t0 = time.time()
    meta = prepare_target_receptor(sid, receptor_root, cache_root, vina_bin)
    mol_cache_dir = t_dir / "eval_cache"
    mol_cache_dir.mkdir(exist_ok=True)
    phore_dir = t_dir / "phores"

    jobs = []
    for sp in sdf_files:
        idx = int(sp.stem) if sp.stem.isdigit() else sp.stem
        jobs.append({
            "idx": idx,
            "sdf_path": str(sp),
            "phore_path": str(phore_dir / f"{idx}.json"),
            "cache_path": str(mol_cache_dir / f"{idx}.json"),
            "meta": meta,
            "vina_bin": vina_bin,
            "do_vina": do_vina,
            "do_pb": do_pb,
            "do_plip": do_plip,
        })

    def _run_mol_subprocess(j):
        cp = Path(j["cache_path"])
        if cp.exists():
            try:
                c = json.loads(cp.read_text(encoding="utf8"))
                if c.get("version") == 1:
                    return c
            except Exception:
                pass
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--mol-worker"],
                input=json.dumps(j), capture_output=True, text=True, timeout=240,
            )
            if proc.returncode == 0 and cp.exists():
                return json.loads(cp.read_text(encoding="utf8"))
            err_rec = {"version": 1, "index": j["idx"], "error": f"mol_worker_rc={proc.returncode}"}
            atomic_json(cp, err_rec)
            return err_rec
        except Exception as e:
            err_rec = {"version": 1, "index": j["idx"], "error": repr(e)[:200]}
            atomic_json(cp, err_rec)
            return err_rec

    records = []
    try:
        with cf.ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            for rec in pool.map(eval_single_molecule, jobs):
                records.append(rec)
    except Exception as pool_err:
        print(f"[Eval] {sid}: ProcessPool error ({pool_err!r}), falling back to isolated subprocess workers...", flush=True)
        records = []
        with cf.ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as tpool:
            for rec in tpool.map(_run_mol_subprocess, jobs):
                records.append(rec)
    records.sort(key=lambda r: int(r["index"]) if isinstance(r["index"], int) or str(r["index"]).isdigit() else 999999)

    valid_recs = [r for r in records if "error" not in r]
    smiles_list = [r["smiles"] for r in valid_recs if r.get("smiles")]
    uniqueness = round(len(set(smiles_list)) / len(smiles_list), 4) if smiles_list else None
    diversity = compute_diversity(smiles_list)

    v_mins_sorted = sorted(r["vina_min"] for r in valid_recs if r.get("vina_min") is not None)
    top10_min = mean_or_none(v_mins_sorted[:10]) if v_mins_sorted else None

    summary = {
        "sample_id": sid,
        "done_sampling": bool(st.get("done", False)),
        "n_evaluated": len(valid_recs),
        "sampling_validity": st.get("validity"),
        "receptor_available": bool(meta.get("available", False)),
        "ref_vina_score": meta.get("ref_vina_score"),
        "ref_vina_min": meta.get("ref_vina_min"),
        "vina_score_mean": mean_or_none([r.get("vina_score") for r in valid_recs]),
        "vina_score_median": median_or_none([r.get("vina_score") for r in valid_recs]),
        "vina_score_nonclash_mean": mean_or_none([r.get("vina_score") for r in valid_recs if r.get("vina_score") is not None and float(r["vina_score"]) <= 0.0]),
        "vina_min_mean": mean_or_none([r.get("vina_min") for r in valid_recs]),
        "vina_min_median": median_or_none([r.get("vina_min") for r in valid_recs]),
        "vina_top10_min_mean": top10_min,
        "better_ref_min_rate": mean_or_none([r.get("better_ref_min") for r in valid_recs]),
        "clash_rate": mean_or_none([r.get("clash") for r in valid_recs]),
        "qed_mean": mean_or_none([r.get("qed") for r in valid_recs]),
        "sa_mean": mean_or_none([r.get("sa") for r in valid_recs]),
        "logp_mean": mean_or_none([r.get("logp") for r in valid_recs]),
        "tpsa_mean": mean_or_none([r.get("tpsa") for r in valid_recs]),
        "lipinski_5_mean": mean_or_none([r.get("lipinski_5") for r in valid_recs]),
        "lipinski_pass4_rate": mean_or_none([r.get("lipinski_pass4") for r in valid_recs]),
        "ring_gt6_rate": mean_or_none([r.get("ring_gt6") for r in valid_recs]),
        "sim_to_ref_mean": mean_or_none([r.get("sim_to_ref") for r in valid_recs]),
        "uniqueness": uniqueness,
        "diversity": diversity,
        "pb_valid_rate": mean_or_none([r.get("pb_all_pass") for r in valid_recs]),
        "pb_mol_valid_rate": mean_or_none([pb_group_pass(r, PB_MOL_KEYS) for r in valid_recs]),
        "pb_prot_valid_rate": mean_or_none([pb_group_pass(r, PB_PROT_KEYS) for r in valid_recs]),
        "pb_bond_lengths_pass": mean_or_none([r.get("pb_bond_lengths") for r in valid_recs]),
        "pb_bond_angles_pass": mean_or_none([r.get("pb_bond_angles") for r in valid_recs]),
        "pb_internal_clash_pass": mean_or_none([r.get("pb_internal_steric_clash") for r in valid_recs]),
        "pb_prot_dist_pass": mean_or_none([r.get("pb_minimum_distance_to_protein") for r in valid_recs]),
        "pb_prot_vol_pass": mean_or_none([r.get("pb_volume_overlap_with_protein") for r in valid_recs]),
        "pb_energy_pass": mean_or_none([r.get("pb_internal_energy") for r in valid_recs]),
        "plip_total_mean": mean_or_none([r.get("plip_total") for r in valid_recs]),
        "plip_hbonds_mean": mean_or_none([r.get("plip_hbonds") for r in valid_recs]),
        "plip_hydrophobic_mean": mean_or_none([r.get("plip_hydrophobic") for r in valid_recs]),
        "plip_pi_stacks_mean": mean_or_none([r.get("plip_pi_stacks") for r in valid_recs]),
        "plip_ifp_tanimoto_mean": mean_or_none([r.get("plip_ifp_tanimoto") for r in valid_recs]),
        "plip_ifp_recall_mean": mean_or_none([r.get("plip_ifp_recall") for r in valid_recs]),
        "phore_hit_2A_mean": mean_or_none([r.get("phore_hit_2A") for r in valid_recs]),
        "phore_hit_1_5A_mean": mean_or_none([r.get("phore_hit_1_5A") for r in valid_recs]),
        "eval_elapsed_sec": round(time.time() - t0, 1),
    }

    atomic_json(t_dir / "eval_full.json", {"summary": summary, "receptor_meta": meta, "molecules": records})
    if records:
        cols = sorted({k for r in records for k in r.keys()})
        with (t_dir / "eval_molecules.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(records)

    if backup_root is not None:
        dst = backup_root / sid
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ("eval_full.json", "eval_molecules.csv"):
            src_f = t_dir / fn
            if src_f.exists():
                shutil.copy2(src_f, dst / fn)

    print(
        f"[Eval] {sid} (n={summary['n_evaluated']}, done={summary['done_sampling']}, {summary['eval_elapsed_sec']}s) | "
        f"VinaS={summary['vina_score_mean']} VinaMin={summary['vina_min_mean']} (Ref={summary['ref_vina_min']}) "
        f"Clash={summary['clash_rate']} | QED={summary['qed_mean']} SA={summary['sa_mean']} "
        f"PB={summary['pb_valid_rate']} | PLIP_tot={summary['plip_total_mean']} IFP_rec={summary['plip_ifp_recall_mean']} "
        f"| Phore@2A={summary['phore_hit_2A_mean']}",
        flush=True,
    )
    return summary


def write_global_summary(outdir: Path, backup_root: Path | None):
    summaries = []
    all_mols = []
    for ef in sorted(outdir.glob("*/eval_full.json")):
        try:
            d = json.loads(ef.read_text(encoding="utf8"))
            s = dict(d["summary"])
            sid = s["sample_id"]
            valid_mols = [m for m in d.get("molecules", []) if "error" not in m]
            # Backfill paper-aligned protocol metrics from molecule records when summarizing legacy eval_full.json
            if s.get("vina_score_nonclash_mean") is None and valid_mols:
                s["vina_score_nonclash_mean"] = mean_or_none([
                    m.get("vina_score") for m in valid_mols
                    if m.get("vina_score") is not None and float(m["vina_score"]) <= 0.0
                ])
            if s.get("pb_mol_valid_rate") is None and valid_mols:
                s["pb_mol_valid_rate"] = mean_or_none([pb_group_pass(m, PB_MOL_KEYS) for m in valid_mols])
            if s.get("pb_prot_valid_rate") is None and valid_mols:
                s["pb_prot_valid_rate"] = mean_or_none([pb_group_pass(m, PB_PROT_KEYS) for m in valid_mols])
            if s.get("pb_bond_lengths_pass") is None and valid_mols:
                s["pb_bond_lengths_pass"] = mean_or_none([m.get("pb_bond_lengths") for m in valid_mols])
            if s.get("pb_bond_angles_pass") is None and valid_mols:
                s["pb_bond_angles_pass"] = mean_or_none([m.get("pb_bond_angles") for m in valid_mols])
            summaries.append(s)
            for m in valid_mols:
                m2 = dict(m)
                m2["sample_id"] = sid
                all_mols.append(m2)
        except Exception:
            pass
    if not summaries:
        return

    keys = [
        "vina_score_mean", "vina_score_median", "vina_score_nonclash_mean",
        "vina_min_mean", "vina_min_median", "vina_top10_min_mean", "better_ref_min_rate",
        "clash_rate", "qed_mean", "sa_mean", "logp_mean", "tpsa_mean",
        "lipinski_5_mean", "lipinski_pass4_rate",
        "ring_gt6_rate", "uniqueness", "diversity", "sim_to_ref_mean",
        "pb_valid_rate", "pb_mol_valid_rate", "pb_prot_valid_rate",
        "pb_bond_lengths_pass", "pb_bond_angles_pass", "pb_internal_clash_pass",
        "pb_prot_dist_pass", "pb_prot_vol_pass", "pb_energy_pass",
        "plip_total_mean", "plip_hbonds_mean", "plip_hydrophobic_mean", "plip_pi_stacks_mean",
        "plip_ifp_tanimoto_mean", "plip_ifp_recall_mean", "phore_hit_2A_mean", "phore_hit_1_5A_mean",
    ]
    macro = {k: mean_or_none([s.get(k) for s in summaries]) for k in keys}
    micro = {
        "n_molecules": len(all_mols),
        "vina_score_mean": mean_or_none([m.get("vina_score") for m in all_mols]),
        "vina_score_median": median_or_none([m.get("vina_score") for m in all_mols]),
        "vina_score_nonclash_mean": mean_or_none([
            m.get("vina_score") for m in all_mols
            if m.get("vina_score") is not None and float(m["vina_score"]) <= 0.0
        ]),
        "vina_min_mean": mean_or_none([m.get("vina_min") for m in all_mols]),
        "vina_min_median": median_or_none([m.get("vina_min") for m in all_mols]),
        "clash_rate": mean_or_none([m.get("clash") for m in all_mols]),
        "better_ref_min_rate": mean_or_none([m.get("better_ref_min") for m in all_mols]),
        "qed_mean": mean_or_none([m.get("qed") for m in all_mols]),
        "sa_mean": mean_or_none([m.get("sa") for m in all_mols]),
        "logp_mean": mean_or_none([m.get("logp") for m in all_mols]),
        "tpsa_mean": mean_or_none([m.get("tpsa") for m in all_mols]),
        "lipinski_pass4_rate": mean_or_none([m.get("lipinski_pass4") for m in all_mols]),
        "ring_gt6_rate": mean_or_none([m.get("ring_gt6") for m in all_mols]),
        "pb_valid_rate": mean_or_none([m.get("pb_all_pass") for m in all_mols]),
        "pb_mol_valid_rate": mean_or_none([pb_group_pass(m, PB_MOL_KEYS) for m in all_mols]),
        "pb_prot_valid_rate": mean_or_none([pb_group_pass(m, PB_PROT_KEYS) for m in all_mols]),
        "pb_bond_lengths_pass": mean_or_none([m.get("pb_bond_lengths") for m in all_mols]),
        "pb_bond_angles_pass": mean_or_none([m.get("pb_bond_angles") for m in all_mols]),
        "pb_internal_clash_pass": mean_or_none([m.get("pb_internal_steric_clash") for m in all_mols]),
        "pb_prot_dist_pass": mean_or_none([m.get("pb_minimum_distance_to_protein") for m in all_mols]),
        "pb_prot_vol_pass": mean_or_none([m.get("pb_volume_overlap_with_protein") for m in all_mols]),
        "plip_total_mean": mean_or_none([m.get("plip_total") for m in all_mols]),
        "plip_ifp_tanimoto_mean": mean_or_none([m.get("plip_ifp_tanimoto") for m in all_mols]),
        "plip_ifp_recall_mean": mean_or_none([m.get("plip_ifp_recall") for m in all_mols]),
        "phore_hit_2A_mean": mean_or_none([m.get("phore_hit_2A") for m in all_mols]),
    }
    global_obj = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_targets_evaluated": len(summaries),
        "n_targets_done_sampling": sum(1 for s in summaries if s.get("done_sampling")),
        "macro": macro,
        "micro": micro,
        "targets": summaries,
    }
    atomic_json(outdir / "eval_summary.json", global_obj)
    cols = []
    for s in summaries:
        for k in s.keys():
            if k not in cols:
                cols.append(k)
    with (outdir / "eval_summary_targets.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summaries)

    if backup_root is not None:
        backup_root.mkdir(parents=True, exist_ok=True)
        for fn in ("eval_summary.json", "eval_summary_targets.csv"):
            shutil.copy2(outdir / fn, backup_root / fn)


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--plip-worker":
        rec_pdb = Path(sys.argv[2])
        sdf_p = Path(sys.argv[3])
        with tempfile.TemporaryDirectory(prefix="plip_w_") as td:
            counts, ifp = run_plip_on_sdf(rec_pdb, sdf_p, Path(td))
        print("PLIP_JSON:" + json.dumps({"counts": counts, "ifp": sorted([list(x) for x in ifp])}))
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--mol-worker":
        job = json.loads(sys.stdin.read())
        eval_single_molecule(job)
        return

    p = argparse.ArgumentParser(description="48-core CPU evaluator (Vina 1.2.7 + QED/SA + PoseBusters + PLIP)")
    p.add_argument("--outdir", type=str, required=True, help="Sampling output directory")
    p.add_argument("--receptors", type=str, default="/content/eval_assets/receptors")
    p.add_argument("--vina-bin", type=str, default="/content/eval_assets/bin/vina_1.2.7_linux_x86_64")
    p.add_argument("--cache-dir", type=str, default="/tmp/eval_receptor_cache")
    p.add_argument("--backup-dir", type=str, default=None)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--watch", action="store_true", help="Continuously watch outdir and evaluate new/finished targets")
    p.add_argument("--interval", type=int, default=60, help="Watch polling interval in seconds")
    p.add_argument("--allow-partial", action="store_true", help="Also evaluate targets still in progress")
    p.add_argument("--no-vina", action="store_true")
    p.add_argument("--no-pb", action="store_true")
    p.add_argument("--no-plip", action="store_true")
    p.add_argument("--shard", type=str, default="0/1", help="Target shard i/N for parallel multi-process target eval")
    p.add_argument("--summary-only", action="store_true", help="Only aggregate existing eval_full.json into eval_summary.json")
    args = p.parse_args()

    outdir = Path(args.outdir)
    receptor_root = Path(args.receptors)
    cache_root = Path(args.cache_dir)
    backup_root = Path(args.backup_dir) if args.backup_dir else None

    if args.summary_only:
        write_global_summary(outdir, backup_root)
        print(f"[EvalDaemon] Rebuilt global summary at {outdir / 'eval_summary.json'}", flush=True)
        return

    sh_idx, sh_tot = (int(x) for x in args.shard.split("/"))
    seen_counts: dict[str, tuple[int, bool]] = {}
    print(
        f"[EvalDaemon] outdir={outdir} shard={args.shard} workers={args.workers} watch={args.watch} "
        f"allow_partial={args.allow_partial} vina={not args.no_vina} pb={not args.no_pb} plip={not args.no_plip}",
        flush=True,
    )

    while True:
        updated = False
        all_status = sorted(outdir.glob("*/status.json"))
        for target_i, st_path in enumerate(all_status):
            if target_i % sh_tot != sh_idx:
                continue
            t_dir = st_path.parent
            sid = t_dir.name
            try:
                st = json.loads(st_path.read_text(encoding="utf8"))
            except Exception:
                continue
            done = bool(st.get("done", False))
            finished = int(st.get("finished", 0))
            if finished == 0:
                continue
            if not done and not args.allow_partial:
                continue
            sig = (finished, done)
            # Skip if already evaluated at this exact (finished, done) state
            ef = t_dir / "eval_full.json"
            if seen_counts.get(sid) == sig and ef.exists():
                continue
            if ef.exists():
                try:
                    prev = json.loads(ef.read_text(encoding="utf8")).get("summary", {})
                    if int(prev.get("n_evaluated", -1)) == finished and bool(prev.get("done_sampling")) == done:
                        seen_counts[sid] = sig
                        continue
                except Exception:
                    pass
            try:
                evaluate_target(
                    t_dir=t_dir,
                    receptor_root=receptor_root,
                    cache_root=cache_root,
                    vina_bin=args.vina_bin,
                    workers=args.workers,
                    do_vina=not args.no_vina,
                    do_pb=not args.no_pb,
                    do_plip=not args.no_plip,
                    backup_root=backup_root,
                )
                seen_counts[sid] = sig
                updated = True
            except Exception as e:
                print(f"[Eval] ERROR on {sid}: {e!r}", flush=True)

        if updated:
            write_global_summary(outdir, backup_root)

        if not args.watch:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
