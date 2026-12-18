import os
import re
import sys
import shutil
import argparse
sys.path.append('.')

import torch
import numpy as np
from scipy import spatial
import torch.utils.tensorboard
from easydict import EasyDict
from rdkit import Chem

from torch_scatter import scatter_sum
from torch_geometric.data import Batch
from models.model import DiffGui
from utils.phore_prior import CountPrior
from utils.phore_input import load_phore_file, halfedge_types, tile_phores
from models.bond_predictor import BondPredictor
from utils.sample_utils import seperate_outputs
from torch_geometric.transforms import Compose
from utils.evaluation.atom_num_config import CONFIG
from utils.data import PDBProtein, parse_drug3d_mol, parse_lig_file
from utils.dataset import to_torch_dict, get_dataset, ProteinLigandData
from utils.transforms import *
from utils.misc import *


def print_pool_status(pool, logger):
    logger.info('[Pool] Finished %d | Failed %d' % (
        len(pool.finished), len(pool.failed)
    ))

def data_exists(data, prevs):
    for other in prevs:
        if len(data.logp_history) == len(other.logp_history):
            if (data.ligand_context_element == other.ligand_context_element).all().item() and \
                (data.ligand_context_feature_full == other.ligand_context_feature_full).all().item() and \
                torch.allclose(data.ligand_context_pos, other.ligand_context_pos):
                return True
    return False

def get_pocket_size(pocket_pos):
    aa_dist = spatial.distance.pdist(pocket_pos, metric="euclidean")
    aa_dist_sort = np.sort(aa_dist)[::-1]
    return np.median(aa_dist_sort[:10])

def get_bin_idx(pocket_size):
    bounds = CONFIG["bounds"]
    for i in range(len(bounds)):
        if bounds[i] > pocket_size:
            return i
    return len(bounds)

def sample_atom_num(pocket_size):
    bin_idx = get_bin_idx(pocket_size)
    num_atom_list, prob_list = CONFIG["bins"][bin_idx]
    atom_num = np.random.choice(num_atom_list, p=prob_list)
    return atom_num

def pdb_to_pocket(pocket_pdb_path, ligand_sdf_path, frag_sdf_path):
    pocket_dict = PDBProtein(pocket_pdb_path).to_dict_atom()
    if ligand_sdf_path != 'None':
        ligand_dict = parse_lig_file(ligand_sdf_path)
    else:
        ligand_dict={
            "element": torch.empty([0, ], dtype=torch.long),
            "hybridization": torch.empty([0, ], dtype=torch.long),
            "pos": torch.empty([0, 3], dtype=torch.float),
            "bond_index": torch.empty([2, 0], dtype=torch.long),
            "bond_type": torch.empty([0, ], dtype=torch.long),
            "atom_feature": torch.empty([0, 8], dtype=torch.float),
        }
    if frag_sdf_path != 'None':
        frag_dict = parse_lig_file(frag_sdf_path)
        data = ProteinLigandData.protein_ligand_dicts(
        protein_dict=to_torch_dict(pocket_dict),
        ligand_dict=to_torch_dict(ligand_dict),
        frag_dict=to_torch_dict(frag_dict)
    )
    else:
        data = ProteinLigandData.protein_ligand_dicts(
        protein_dict=to_torch_dict(pocket_dict),
        ligand_dict=to_torch_dict(ligand_dict)
    )

    return data

def main(args):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    # # Load configs
    config = load_config(args.config)
    raw_only = config.sample.get("raw_only", False)
    save_raw = config.sample.get("save_raw", True)
    if not raw_only:
        from utils.evaluation import scoring_func
        from utils.reconstruct import MolReconsError, reconstruct_from_generated_with_edges
        VinaDockingTask = None
        if not getattr(args, 'skip_vina', False):
            from utils.evaluation.docking_vina import VinaDockingTask
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    seed_all(int(config.sample.seed + sum(ord(s) for s in args.outdir)))
    # load ckpt and train config
    ckpt = torch.load(config.model.checkpoint, map_location=args.device, weights_only=False)
    train_config = ckpt['config']

    # # Logging
    log_root = args.outdir.replace('outputs', 'outputs_vscode') if sys.argv[0].startswith('/data') else args.outdir
    log_dir = get_new_log_dir(log_root, prefix=config_name)
    #log_dir = args.logdir
    logger = get_logger('sample', log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    logger.info(args)
    logger.info(config)
    shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))

    # # Transform
    logger.info('Loading data placeholder...')
    ligand_atom_mode = ckpt["config"].data.transform.ligand_atom_mode
    if config.model.gen_mode == 'denovo':
        featurizer = FeatureComplex(ligand_atom_mode, sample=config.sample.sample)
    else:
        featurizer = FeatureComplexWithFrag(ligand_atom_mode, sample=config.sample.sample)
    transform = Compose([
        featurizer,
    ])
    max_size = None
    add_edge = getattr(config.sample, 'add_edge', None)
    
    # # Model
    logger.info('Loading diffusion model...')
    if train_config.model.name == 'diffgui':
        model = DiffGui(
                    config=train_config.model,
                    protein_node_types=featurizer.protein_feat_dim,
                    ligand_node_types=featurizer.atom_feat_dim,
                    num_edge_types=featurizer.bond_feat_dim,
                ).to(args.device)
    else:
        raise NotImplementedError('Model %s not implemented' % train_config.model.name)
    model.load_state_dict(ckpt['model'])
    model.eval()
    if getattr(args, 'compile', False):
        logger.info('Compiling model.denoiser with torch.compile(mode=default, dynamic=True)...')
        model.denoiser = torch.compile(model.denoiser, mode='default', dynamic=True)
    phore_prior = None
    phore_rng = np.random.default_rng(config.sample.seed)

    # # Unified dual-scale masked co-denoising / lead optimization (denovo path is unchanged when unset)
    phore_file = config.sample.get('phore_input')
    phore_file = None if phore_file in (None, 'None') else phore_file
    t_start = config.sample.get('t_start')
    t_start = None if t_start in (None, 'None') else t_start
    is_frag_mode = config.model.gen_mode in ('frag_cond', 'frag_diff')
    denovo_optimize = (t_start is not None) and (not is_frag_mode)
    input_phore = None
    if phore_file is not None:
        if not model.phore_enabled:
            raise ValueError('sample.phore_input requires a joint pharmacophore checkpoint')
        input_phore = load_phore_file(phore_file, require_direction=model.phore_direction_enabled)
    if (phore_file is not None or t_start is not None) and config.sample.mode != 'pocket':
        raise ValueError('sample.phore_input / sample.t_start need sample.mode: pocket')
    if denovo_optimize:
        if config.model.ligand in (None, 'None'):
            raise ValueError('sample.t_start in denovo mode needs model.ligand as the reference ligand')
        if config.sample.sample_method != 'ref':
            logger.info('Optimization uses the reference ligand atom count: sample_method set to ref')
            config.sample.sample_method = 'ref'
    t_phore = config.sample.get('t_phore')
    t_phore = None if t_phore in (None, 'None') else t_phore
    phore_freeze = bool(config.sample.get('phore_freeze', False))
    phore_release_t = config.sample.get('phore_release_t')
    phore_release_t = None if phore_release_t in (None, 'None') else phore_release_t
    if phore_freeze and phore_release_t is not None:
        raise ValueError('Set either sample.phore_freeze: true or sample.phore_release_t, not both')
    phore_complete = bool(config.sample.get('phore_complete', False))
    if phore_complete and input_phore is None:
        raise ValueError('sample.phore_complete requires sample.phore_input')
    frag_release_t = config.sample.get('frag_release_t')
    frag_release_t = None if frag_release_t in (None, 'None') else frag_release_t
    if frag_release_t is not None and not is_frag_mode:
        raise ValueError('sample.frag_release_t requires gen_mode: frag_diff or frag_cond')
    frag_grow_atoms = config.sample.get('frag_grow_atoms')
    frag_grow_atoms = None if frag_grow_atoms in (None, 'None') else frag_grow_atoms
    if frag_grow_atoms is not None and not is_frag_mode:
        raise ValueError('sample.frag_grow_atoms requires gen_mode: frag_diff or frag_cond')
    phore_gui_strength = config.sample.get('phore_gui_strength', None)
    discrete_cfg = config.sample.get('discrete_cfg', None)
    phore_min_k = config.sample.get('phore_min_k', None)
    phore_max_k = config.sample.get('phore_max_k', None)

    if model.phore_enabled:
        if config.model.gen_mode not in ('denovo', 'frag_cond', 'frag_diff'):
            raise ValueError(f'Unsupported gen_mode for joint pharmacophores: {config.model.gen_mode}')
        need_prior = config.sample.get('phore_k') is None and (input_phore is None or phore_complete)
        if need_prior:
            if ckpt.get('phore_prior') is None:
                raise ValueError('Checkpoint lacks training count prior; explicitly set sample.phore_k')
            phore_prior = CountPrior(**ckpt['phore_prior'])
    
    # label
    logp = torch.tensor([float(config.model.logp)], device=args.device).unsqueeze(-1)
    tpsa = torch.tensor([float(config.model.tpsa)], device=args.device).unsqueeze(-1)
    sa = torch.tensor([float(config.model.sa)], device=args.device).unsqueeze(-1)
    qed = torch.tensor([float(config.model.qed)], device=args.device).unsqueeze(-1)
    aff = torch.tensor([float(config.model.aff)], device=args.device).unsqueeze(-1)
    batch_lab = torch.cat((logp, tpsa, sa, qed, aff), dim=1)

    batch_size = config.sample.batch_size
    batch_lab = torch.tensor([list(batch_lab[0]) for _ in range(batch_size)]).to(args.device)

    # # Bond predictor and guidance
    if 'bond_predictor' in config:
        logger.info('Building bond predictor...')
        ckpt_bond = torch.load(config.bond_predictor, map_location=args.device, weights_only=False)
        bond_predictor = BondPredictor(
            config=ckpt_bond['config']['model'],
            protein_node_types=featurizer.protein_feat_dim,
            ligand_node_types=featurizer.atom_feat_dim,
            num_edge_types=featurizer.bond_feat_dim
        ).to(args.device)
        bond_predictor.load_state_dict(ckpt_bond['model'])
        bond_predictor.eval()
    else:
        bond_predictor = None
    if 'guidance' in config.sample:
        guidance = config.sample.guidance  # tuple: (guidance_type[entropy/uncertainty], guidance_scale)
    else:
        guidance = None

    # Load pocket or test set data
    if config.sample.mode == 'pocket':
        data = pdb_to_pocket(config.model.target, config.model.ligand, config.model.frag)
        data = transform(data)
        data_list = []
        data_list.append(data)
    elif config.sample.mode == 'test':
        dataset, subsets = get_dataset(
            config = config.data,
            transform = transform,
        )
        data_list = subsets['test']
        logger.info(f'Test dataset: {len(data_list)}.')
    else:
        raise NotImplementedError('Sample mode should be pocket or test!')

    # prepare batch
    data_length = len(data_list)
    for i in tqdm(range(data_length), desc='Sample'):
        data = data_list[i]
        if config.sample.mode == 'pocket':
            name = os.path.basename(config.model.target).split('_')[0]
            logger.info(f'Protein Pocket: {config.model.target}')
            logger.info(f'Reference Ligand: {config.model.ligand}')
            logger.info(f'Optimization Fragment: {config.model.frag}')
        elif config.sample.mode == 'test':
            if config.data.name == 'protein_ligand_phore':
                name = data.sample_id
            elif config.data.dataset == 'pdbbind':
                name = data.protein_filename.split('/')[0]
            elif config.data.dataset == 'crossdocked':
                name = data.protein_filename.split('.')[0]
            logger.info(f'Protein Pocket: {data.protein_filename}.')

        pool = EasyDict({
            'failed': [],
            'finished': [],
        })
        # # generating molecules
        mol_list = []
        raw_generated = 0
        while (raw_generated if raw_only else len(pool.finished)) < config.sample.num_mols:
            if len(pool.failed) > 3 * (config.sample.num_mols):
                logger.info('Too many failed molecules. Stop sampling.')
                break

            batch_size = args.batch_size if args.batch_size > 0 else config.sample.batch_size
            n_graphs = min(batch_size, (config.sample.num_mols - len(pool.finished))*2)
            if raw_only:
                n_graphs = min(batch_size, config.sample.num_mols - raw_generated)
            batch = Batch.from_data_list([data.clone() for _ in range(n_graphs)], follow_batch=featurizer.follow_batch).to(args.device)

            frag_num_atoms = None
            if is_frag_mode:
                frag_batch = batch.frag_element_batch
                frag_num_atoms = scatter_sum(torch.ones_like(frag_batch), frag_batch, dim=0).tolist()

            if is_frag_mode and frag_grow_atoms is not None:
                if isinstance(frag_grow_atoms, (int, np.integer)):
                    if int(frag_grow_atoms) < 1:
                        raise ValueError('sample.frag_grow_atoms must be >= 1')
                    add_counts = [int(frag_grow_atoms)] * n_graphs
                elif isinstance(frag_grow_atoms, (list, tuple)) and len(frag_grow_atoms) == 2:
                    lo_add, hi_add = int(frag_grow_atoms[0]), int(frag_grow_atoms[1])
                    if lo_add < 1 or hi_add < lo_add:
                        raise ValueError('sample.frag_grow_atoms [min_add, max_add] must satisfy 1 <= min_add <= max_add')
                    add_counts = [int(phore_rng.integers(lo_add, hi_add + 1)) for _ in range(n_graphs)]
                else:
                    raise ValueError('sample.frag_grow_atoms must be a positive int or [min_add, max_add]')
                ligand_num_atoms = [int(f) + a for f, a in zip(frag_num_atoms, add_counts)]
                ligand_batch = torch.repeat_interleave(torch.arange(n_graphs), torch.tensor(ligand_num_atoms)).to(args.device)
            elif config.sample.sample_method == "priori":
                pocket_size = get_pocket_size(batch.protein_pos.detach().cpu().numpy())
                ligand_num_atoms = [int(sample_atom_num(pocket_size)) for _ in range(n_graphs)]
                if is_frag_mode:
                    for idx_g, f_n in enumerate(frag_num_atoms):
                        for _ in range(200):
                            if ligand_num_atoms[idx_g] > f_n:
                                break
                            ligand_num_atoms[idx_g] = int(sample_atom_num(pocket_size))
                        if ligand_num_atoms[idx_g] <= f_n:
                            logger.warning(f'Pocket atom prior rarely exceeds frag size {f_n}; setting ligand_num_atoms={f_n + 1} (consider setting sample.frag_grow_atoms)')
                            ligand_num_atoms[idx_g] = int(f_n) + 1
                ligand_batch = torch.repeat_interleave(torch.arange(n_graphs), torch.tensor(ligand_num_atoms)).to(args.device)
            elif config.sample.sample_method == "range":
                ligand_num_atoms = np.random.normal(24.923464980477522, 5.516291901819105, size=n_graphs).astype('int64').tolist()
                if is_frag_mode:
                    for idx_g, f_n in enumerate(frag_num_atoms):
                        for _ in range(200):
                            if ligand_num_atoms[idx_g] > f_n:
                                break
                            ligand_num_atoms[idx_g] = int(np.random.normal(24.923464980477522, 5.516291901819105))
                        if ligand_num_atoms[idx_g] <= f_n:
                            ligand_num_atoms[idx_g] = int(f_n) + 1
                ligand_batch = torch.repeat_interleave(torch.arange(n_graphs), torch.tensor(ligand_num_atoms)).to(args.device)
            elif config.sample.sample_method == "ref":
                ligand_batch = batch.ligand_element_batch
                ligand_num_atoms = scatter_sum(torch.ones_like(ligand_batch), ligand_batch, dim=0).tolist()
                if is_frag_mode and not all(l > f for l, f in zip(ligand_num_atoms, frag_num_atoms)):
                    raise ValueError('In fragment mode with sample_method=ref, reference ligand must have more heavy atoms than fragment')
            else:
                raise ValueError
            logger.info(f'ligand_num_atoms: {ligand_num_atoms}')

            batch_holder = make_data_placeholder(n_nodes_list=ligand_num_atoms, device=args.device)
            batch_node, halfedge_index, batch_halfedge = batch_holder['batch_node'], batch_holder['halfedge_index'], batch_holder['batch_halfedge']
            
            phore_sample_args = {}
            if denovo_optimize:
                ref_halfedge = halfedge_types(len(data.ligand_element), data.ligand_bond_index, data.ligand_bond_type)
                phore_sample_args['start'] = dict(
                    t_start=int(t_start), ligand_pos=batch.ligand_pos,
                    ligand_node=batch.ligand_atom_feat_full,
                    ligand_halfedge=ref_halfedge.repeat(n_graphs).to(args.device))
            elif is_frag_mode:
                if t_start is not None:
                    phore_sample_args['t_start'] = int(t_start)
                if frag_release_t is not None:
                    phore_sample_args['frag_release_t'] = int(frag_release_t)
            if input_phore is not None:
                k_fix = len(input_phore[1])
                phore_start = tile_phores(input_phore[0], input_phore[1], n_graphs, args.device,
                                          input_phore[2], input_phore[3])
                phore_start['freeze'] = phore_freeze
                if t_phore is not None:
                    phore_start['t_phore'] = int(t_phore)
                if phore_release_t is not None:
                    phore_start['release_t'] = int(phore_release_t)
                explicit_k = config.sample.get('phore_k')
                if explicit_k is not None:
                    if int(explicit_k) != explicit_k or not k_fix <= int(explicit_k) <= 6:
                        raise ValueError(f'sample.phore_k must be an integer in [{k_fix}, 6] when sample.phore_input has {k_fix} anchors')
                    if int(explicit_k) > k_fix:
                        phore_start['total_counts'] = [int(explicit_k)] * n_graphs
                elif phore_complete:
                    pocket_counts = torch.bincount(batch.protein_element_batch).tolist()
                    eff_min_k = max(k_fix, int(phore_min_k)) if phore_min_k is not None else k_fix
                    if phore_max_k is not None and int(phore_max_k) < eff_min_k:
                        raise ValueError(f'sample.phore_max_k ({phore_max_k}) cannot be smaller than anchor count ({eff_min_k})')
                    phore_start['total_counts'] = [
                        phore_prior.sample(m, rng=phore_rng, min_k=eff_min_k, max_k=phore_max_k)
                        for m in pocket_counts
                    ]
                phore_sample_args['phore_start'] = phore_start
            elif model.phore_enabled:
                pocket_counts = torch.bincount(batch.protein_element_batch).tolist()
                explicit_k = config.sample.get('phore_k')
                if explicit_k is not None:
                    if int(explicit_k) != explicit_k or not 1 <= explicit_k <= 6:
                        raise ValueError('sample.phore_k must be an integer in [1, 6]')
                    counts = [int(explicit_k)] * n_graphs
                else:
                    counts = [
                        phore_prior.sample(m, rng=phore_rng, min_k=phore_min_k, max_k=phore_max_k)
                        for m in pocket_counts
                    ]
                phore_sample_args['phore_counts'] = counts
            if phore_gui_strength is not None:
                phore_sample_args['phore_gui_strength'] = float(phore_gui_strength)
            if discrete_cfg is not None:
                phore_sample_args['discrete_cfg'] = str(discrete_cfg)
            # inference
            if config.model.gen_mode == 'denovo':
                outputs = model.sample(
                    n_graphs=n_graphs,
                    protein_node=batch.protein_atom_feat.float(), 
                    protein_pos=batch.protein_pos, 
                    protein_batch=batch.protein_element_batch,
                    ligand_batch=batch_node,
                    halfedge_index=halfedge_index,
                    halfedge_batch=batch_halfedge,
                    batch_lab=batch_lab[:1].expand(n_graphs, -1),
                    gui_strength=config.sample.gui_strength,
                    bond_predictor=bond_predictor,
                    guidance=guidance,
                    **phore_sample_args,
                )
            elif config.model.gen_mode in ('frag_cond', 'frag_diff'):
                outputs = model.sample_frag(
                    n_graphs=n_graphs,
                    protein_node=batch.protein_atom_feat.float(), 
                    protein_pos=batch.protein_pos, 
                    protein_batch=batch.protein_element_batch,
                    frag_node=batch.frag_atom_feat_full, 
                    frag_pos=batch.frag_pos, 
                    frag_batch=batch.frag_element_batch,
                    frag_halfedge_type=batch.frag_halfedge_type,
                    frag_halfedge_index=batch.frag_halfedge_index,
                    frag_halfedge_batch=batch.frag_halfedge_type_batch,
                    ligand_batch=batch_node,
                    halfedge_index=halfedge_index,
                    halfedge_batch=batch_halfedge,
                    batch_lab=batch_lab[:1].expand(n_graphs, -1),
                    gui_strength=config.sample.gui_strength,
                    bond_predictor=bond_predictor,
                    guidance=guidance,
                    gen_mode=config.model.gen_mode,
                    **phore_sample_args,
                )

            phore_output = outputs.pop('phore', None)
            if phore_output is not None:
                phore_output = {k: v.cpu().numpy() for k, v in phore_output.items()}
                if save_raw or raw_only:
                    # Keep raw joint predictions even when molecule reconstruction fails.
                    raw_dir = os.path.join(log_dir, 'joint_raw')
                    os.makedirs(raw_dir, exist_ok=True)
                    attempt = len(os.listdir(raw_dir))
                    torch.save(dict(ligand=outputs, phore=phore_output, sample_name=name,
                                    ligand_batch=batch_node, halfedge_index=halfedge_index),
                               os.path.join(raw_dir, f'{attempt:06d}.pt'))
            if raw_only:
                if phore_output is None:
                    raise ValueError('sample.raw_only requires a joint pharmacophore checkpoint')
                raw_generated += n_graphs
                logger.info(f'Raw joint predictions: {raw_generated}/{config.sample.num_mols}')
                continue
            outputs = {key:[v.cpu().numpy() for v in value] for key, value in outputs.items()}
            
            # decode outputs to molecules
            batch_node, halfedge_index, batch_halfedge = batch_node.cpu().numpy(), halfedge_index.cpu().numpy(), batch_halfedge.cpu().numpy()
            try:
                output_list = seperate_outputs(outputs, n_graphs, batch_node, halfedge_index, batch_halfedge)
            except Exception as e:
                logger.info(f'Separate results error: {e}')
                continue
            gen_list = []
            for i_mol, output_mol in enumerate(output_list):
                mol_info = featurizer.decode_output(
                    pred_node=output_mol['pred'][0],
                    pred_pos=output_mol['pred'][1],
                    pred_halfedge=output_mol['pred'][2],
                    halfedge_index=output_mol['halfedge_index'],
                )  # note: traj is not used
                if phore_output is not None:
                    mask = phore_output['batch'] == i_mol
                    mol_info['phore'] = {k: phore_output[k][mask] for k in
                        ('pos', 'type', 'feature', 'direction', 'has_direction', 'direction_raw', 'direction_logits',
                         'fix_mask', 'pred_pos', 'pred_type', 'pred_direction', 'pred_has_direction') if k in phore_output}
                if add_edge == 'openbabel':
                    del mol_info['bond_index']
                    del mol_info['bond_type']
                    del mol_info['bond_prob']
                try:
                    rdmol = reconstruct_from_generated_with_edges(mol_info, add_edge=add_edge)
                except MolReconsError:
                    pool.failed.append(mol_info)
                    logger.warning('Reconstruction error encountered.')
                    continue
                mol_info['rdmol'] = rdmol
                smiles = Chem.MolToSmiles(rdmol)
                mol_info['smiles'] = smiles
                contain_B = re.search(r'B(?![rR]\b)', smiles)
                if '.' in smiles:
                    logger.warning('Incomplete molecule: %s' % smiles)
                    pool.failed.append(mol_info)
                elif contain_B:
                    logger.warning('Element Boron in molecule: %s' % smiles)
                else:   # Pass checks!
                    try:
                        logger.info('Success: %s' % smiles)
                        chem_results = scoring_func.get_chem(rdmol)
                        mol_info['sa'] = chem_results['sa']
                        mol_info['qed'] = chem_results['qed']
                        if VinaDockingTask is not None:
                            if config.sample.mode == 'pocket':
                                vina_task = VinaDockingTask.from_generated_mol(rdmol, config.model.target)
                            elif config.sample.mode == 'test':
                                if config.data.dataset == 'pdbbind':
                                    protein_fn = os.path.join(os.path.dirname(data.protein_filename), os.path.basename(data.protein_filename)[:4] + '_protein.pdb')
                                elif config.data.dataset == 'crossdocked':
                                    protein_fn = os.path.join(os.path.dirname(data.protein_filename), os.path.basename(data.protein_filename)[:10] + '.pdb')
                                vina_task = VinaDockingTask.from_generated_mol(rdmol, os.path.join(config.data.protein_root, protein_fn))
                            vina_score = vina_task.run(mode='score_only', exhaustiveness=16)
                            mol_info['vina_score'] = vina_score[0]['affinity']
                            mol_info['mol_score'] = float(mol_info['vina_score']) - float(mol_info['sa']) - float(mol_info['qed'])
                        else:
                            mol_info['vina_score'] = 0.0
                            mol_info['mol_score'] = -float(mol_info['sa']) - float(mol_info['qed'])

                        p_save_traj = np.random.rand()  # save traj
                        if p_save_traj <  config.sample.save_traj_prob:
                            traj_info = [featurizer.decode_output(
                                pred_node=output_mol['traj'][0][t],
                                pred_pos=output_mol['traj'][1][t],
                                pred_halfedge=output_mol['traj'][2][t],
                                halfedge_index=output_mol['halfedge_index'],
                            ) for t in range(len(output_mol['traj'][0]))]
                            mol_traj = []
                            for t in range(len(traj_info)):
                                try:
                                    mol_traj.append(reconstruct_from_generated_with_edges(traj_info[t], False, add_edge=add_edge))
                                except MolReconsError:
                                    mol_traj.append(Chem.MolFromSmiles('O'))
                            mol_info['traj'] = mol_traj
                    except:
                        logger.warning('RDkit error encountered.')
                        continue    
                    gen_list.append(mol_info)
                    mol_list.append(mol_info)
                    # pool.finished.append(mol_info)
            pool.finished.extend(gen_list)
            print_pool_status(pool, logger)

        if raw_only:
            continue
        # # Save sdf mols
        sdf_dir = log_dir + '/'+ f'{name}_SDF'
        os.makedirs(sdf_dir, exist_ok=True)
        sorted_mol_list = sorted(mol_list, key=lambda mol: mol['mol_score'])
        with open(os.path.join(sdf_dir, 'log.txt'), 'a') as f:
            f.write('number, smiles, sa, qed, vina, score:' + '\n')
            for i, data_finished in enumerate(sorted_mol_list):
                f.write(str(i) + ', ' + data_finished['smiles'] + ', ' + str(data_finished['sa']) + ', ' + 
                        str(data_finished['qed']) + ', ' + str(data_finished['vina_score']) + ', ' + str(data_finished['mol_score']) + '\n')
        with open(os.path.join(log_dir, 'SMILES.txt'), 'a') as smiles_f:
            for i, data_finished in enumerate(sorted_mol_list):
                smiles_f.write(data_finished['smiles'] + '\n')
                rdmol = data_finished['rdmol']
                try:
                    Chem.MolToMolFile(rdmol, os.path.join(sdf_dir, '%d.sdf' % (i)))
                except:
                    continue

                if 'traj' in data_finished:
                    writer = Chem.SDWriter(os.path.join(sdf_dir, 'traj_%d.sdf' % (i)))
                    for m in data_finished['traj']:
                        try:
                            writer.write(m)
                        except:
                            writer.write(Chem.MolFromSmiles('O'))

        if config.data.dataset == 'pdbbind':
            torch.save(pool, os.path.join(log_dir, f'samples_{name}.pt'))
        elif config.data.dataset == 'crossdocked':
            name = name.replace('/', '-')
            torch.save(pool, os.path.join(log_dir, f'samples_{name}.pt'))


if __name__ == '__main__':
    # Usage: python scripts/sample.py --outdir ./outputs --config ./configs/sample/sample.yml --device cuda:0
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/sample/sample.yml')
    parser.add_argument('--outdir', type=str, default='./outputs')
    parser.add_argument('--logdir', type=str, default='logs')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=0)
    parser.add_argument('--compile', action='store_true', default=False)
    parser.add_argument('--skip_vina', action='store_true', default=False)
    args = parser.parse_args()

    main(args)
    
