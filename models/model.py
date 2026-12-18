from tqdm import tqdm
import torch
from torch.nn import Module
from torch.nn import functional as F
from torch_scatter import scatter_sum, scatter_mean
from models.transition import ContigousTransition, GeneralCategoricalTransition
from models.egnn import EgnnNet
from .common import *
from .diffusion import *
from .phore import phore_edges
from .time_schedule import gamma_clock
from .phore_direction import PhoreDirection, validate_directions


class DiffGui(Module):
    def __init__(self,
        config,
        protein_node_types,
        ligand_node_types,
        num_edge_types,  # explicit bond type: 0, 1, 2, 3, 4
        **kwargs
    ):
        super().__init__()
        self.config = config
        self.protein_node_types = protein_node_types
        self.ligand_node_types = ligand_node_types
        self.num_edge_types = num_edge_types
        self.k = config.knn
        self.cutoff_mode = config.cutoff_mode
        self.center_pos_mode = config.center_pos_mode
        self.bond_len_loss = getattr(config, 'bond_len_loss', False)

        # # define beta and alpha
        self.define_betas_alphas(config.diff)

        # # embedding
        if self.config.node_indicator:
            node_dim = config.node_dim - 1
        else:
            node_dim = config.node_dim
        edge_dim = config.edge_dim
        time_dim = config.diff.time_dim
        class_dim = config.class_dim
        class_emb_dim = config.class_emb_dim
        self.protein_node_embedder = nn.Linear(protein_node_types, node_dim, bias=False) # protein element type
        self.protein_edge_embedder = nn.Linear(num_edge_types, edge_dim, bias=False) # protein bond type
        if self.config.train_mode in ('ori', 'no_bond'):
            self.ligand_node_embedder = nn.Linear(ligand_node_types, node_dim - time_dim - class_emb_dim, bias=False)  # ligand element type
            self.ligand_edge_embedder = nn.Linear(num_edge_types, edge_dim - time_dim - class_emb_dim, bias=False) # ligand bond type
        elif self.config.train_mode in ('no_lab', 'no_both'):
            self.ligand_node_embedder = nn.Linear(ligand_node_types, node_dim - time_dim, bias=False)  # ligand element type
            self.ligand_edge_embedder = nn.Linear(num_edge_types, edge_dim - time_dim, bias=False) # ligand bond type
        self.time_emb = nn.Sequential(
            GaussianSmearing(stop=self.num_timesteps, num_gaussians=time_dim, type_='linear'),
        )
        self.class_emb = nn.Sequential(
            nn.Linear(class_dim, class_emb_dim * 4),
            nn.LayerNorm(class_emb_dim * 4),
            nn.GELU(),
            nn.Linear(class_emb_dim * 4, class_emb_dim)
        )
        
        # # denoiser
        if config.denoiser.backbone == 'EGNN':
            self.denoiser = EgnnNet(config.node_dim, config.edge_dim, **config.denoiser)
        else:
            raise NotImplementedError(config.denoiser.backbone)

        # # decoder
        self.ligand_node_decoder = MLP(config.node_dim, ligand_node_types, config.node_dim)
        self.ligand_edge_decoder = MLP(config.edge_dim, num_edge_types, config.edge_dim)

        self.phore_config = getattr(config, 'phore', {})
        self.phore_enabled = self.phore_config.get('enabled', False)
        self.time_mode = self.phore_config.get('time_mode', 'legacy')
        if self.time_mode not in ('legacy', 'fixed_gamma'):
            raise ValueError(f'Unknown model.phore.time_mode: {self.time_mode!r}')
        if self.time_mode == 'fixed_gamma' and not self.phore_enabled:
            raise ValueError('fixed_gamma requires model.phore.enabled')
        self.discrete_cfg = str(self.phore_config.get('discrete_cfg', getattr(config, 'discrete_cfg', 'legacy')))
        if self.discrete_cfg not in ('legacy', 'logprob'):
            raise ValueError(f"Unsupported discrete_cfg: {self.discrete_cfg!r} (expected 'legacy' or 'logprob')")
        self.default_phore_gui_strength = self.phore_config.get('phore_gui_strength', None)
        self.phore_direction_enabled = bool(self.phore_config.get('direction_enabled', True))
        if self.phore_enabled:
            if self.center_pos_mode != 'protein':
                raise ValueError('Joint pharmacophores require protein-centered coordinates')
            self.phore_node_embedder = nn.Linear(10, node_dim - time_dim, bias=False)
            # Checkpoints trained before the ligand->pharmacophore edges carry no 'bidirectional' flag.
            self.phore_bidirectional = bool(self.phore_config.get('bidirectional', False))
            self.phore_edge_embedder = nn.Embedding(3 if self.phore_bidirectional else 2, edge_dim)
            self.phore_type_decoder = MLP(config.node_dim, 10, config.node_dim)
            schedule = config.diff.diff_pos
            if schedule.beta_schedule != 'advance':
                raise ValueError('Differentiated pharmacophore schedule requires advance position schedule')
            self.phore_gamma = float(self.phore_config.get('gamma', 1.5))
            if self.time_mode == 'fixed_gamma':
                # advance_schedule already samples alpha_bar at the warped clock.
                # Use this table for conditioning only, never to re-index betas.
                clock = gamma_clock(self.num_timesteps, self.phore_gamma)
                self.register_buffer('phore_clock', torch.tensor(clock, dtype=torch.float32),
                                     persistent=False)
            self.phore_min_snr_gamma = self.phore_config.get('min_snr_gamma', None)
            if self.phore_min_snr_gamma is not None:
                self.phore_min_snr_gamma = float(self.phore_min_snr_gamma)
                if self.phore_min_snr_gamma <= 0:
                    raise ValueError('model.phore.min_snr_gamma must be positive when set')
            betas = advance_schedule(self.num_timesteps, schedule.scale_start, schedule.scale_end, schedule.width,
                                     gamma=self.phore_gamma)
            self.phore_transition = ContigousTransition(betas)
            if self.phore_direction_enabled:
                self.phore_direction_net = PhoreDirection(config.node_dim, edge_dim)
                self.phore_valid_transition = GeneralCategoricalTransition(betas, 2, init_prob='uniform')



    def define_betas_alphas(self, config):
        self.num_timesteps = config.num_timesteps
        self.categorical_space = getattr(config, 'categorical_space', 'discrete')
        
        # try to get the scaling
        if self.categorical_space == 'continuous':
            self.scaling = getattr(config, 'scaling', [1., 1., 1.])
        else:
            self.scaling = [1., 1., 1.]  # actually not used for discrete space (defined for compatibility)

        # # diffusion for pos
        pos_betas = get_beta_schedule(
            num_timesteps=self.num_timesteps,
            **config.diff_pos
        )
        assert self.scaling[0] == 1, 'scaling for pos should be 1'
        self.pos_transition = ContigousTransition(pos_betas)

        # # diffusion for node type
        node_betas = get_beta_schedule(
            num_timesteps=self.num_timesteps,
            **config.diff_atom
        )
        if self.categorical_space == 'discrete':
            init_prob = config.diff_atom.init_prob
            self.node_transition = GeneralCategoricalTransition(node_betas, self.ligand_node_types,
                                                            init_prob=init_prob)
        elif self.categorical_space == 'continuous':
            scaling_node = self.scaling[1]
            self.node_transition = ContigousTransition(node_betas, self.ligand_node_types, scaling_node)
        else:
            raise ValueError(self.categorical_space)

        # # diffusion for edge type
        edge_betas = get_beta_schedule(
            num_timesteps=self.num_timesteps,
            **config.diff_bond
        )
        if self.categorical_space == 'discrete':
            init_prob = config.diff_bond.init_prob
            self.edge_transition = GeneralCategoricalTransition(edge_betas, self.num_edge_types,
                                                            init_prob=init_prob)
        elif self.categorical_space == 'continuous':
            scaling_edge = self.scaling[2]
            self.edge_transition = ContigousTransition(edge_betas, self.num_edge_types, scaling_edge)
        else:
            raise ValueError(self.categorical_space)

    def sample_time(self, num_graphs, device, **kwargs):
        time_step = torch.randint(
            0, self.num_timesteps, size=(num_graphs // 2 + 1,), device=device)
        time_step = torch.cat(
            [time_step, self.num_timesteps - time_step - 1], dim=0)[:num_graphs]
        pt = torch.ones_like(time_step).float() / self.num_timesteps
        return time_step, pt
    
    def fix_zero_time(self, num_graphs, device, **kwargs): 
        time_step = torch.zeros(num_graphs, dtype=torch.long, device=device)   
        pt = torch.ones_like(time_step).float() / self.num_timesteps  
        return time_step, pt

    def _get_edge_index(self, x, batch, ligand_mask):
        if self.cutoff_mode == "knn":
            edge_index = knn_graph(x, k=self.k, batch=batch, flow="target_to_source")
        elif self.cutoff_mode == "hybrid":
            edge_index = batch_hybrid_edge_connection(
                x, k=self.k, ligand_mask=ligand_mask, batch=batch, add_p_index=True
            )
        else:
            raise ValueError(
                f"Unsupported cutoff mode: {self.cutoff_mode}! Please select cutoff mode among knn, hybrid."
            )
        return edge_index

    def _get_edge_type(self, edge_index, ligand_mask):
        src, dst = edge_index
        edge_type = torch.zeros(len(src), dtype=torch.int64).to(edge_index.device)
        n_src = ligand_mask[src] == 1
        n_dst = ligand_mask[dst] == 1
        edge_type[n_src & n_dst] = 0
        edge_type[n_src & ~n_dst] = 1
        edge_type[~n_src & n_dst] = 2
        edge_type[~n_src & ~n_dst] = 3

        nonzero_indices = torch.nonzero(edge_type).flatten()
        edge_type = torch.index_select(edge_type, dim=0, index=nonzero_indices)
        edge_type = torch.zeros_like(edge_type)
        edge_index = torch.index_select(edge_index, dim=1, index=nonzero_indices)
        edge_type = F.one_hot(edge_type, num_classes=self.num_edge_types)
        return edge_type, edge_index

    def _build_base_graph(self, protein_pos, protein_batch, ligand_pos_pert, ligand_batch):
        all_batch = torch.cat([ligand_batch, protein_batch], dim=0)
        sort_idx = torch.sort(all_batch, stable=True).indices
        all_batch = all_batch[sort_idx]
        ligand_mask = torch.cat([
            torch.ones(ligand_batch.size(0), device=ligand_batch.device, dtype=torch.bool),
            torch.zeros(protein_batch.size(0), device=protein_batch.device, dtype=torch.bool),
        ], dim=0)[sort_idx]
        all_pos = torch.cat([ligand_pos_pert, protein_pos], dim=0)[sort_idx]
        sub_edge_index = self._get_edge_index(all_pos, all_batch, ligand_mask)
        sub_edge_type, sub_edge_index = self._get_edge_type(sub_edge_index, ligand_mask)
        return all_pos, all_batch, ligand_mask, sub_edge_index, sub_edge_type

    def local_times(self, t):
        """Return the two graph-level clocks for any batch, including stacked CFG."""
        if self.time_mode == 'fixed_gamma':
            return t, self.phore_clock.index_select(0, t)
        return t, t

    def forward(
        self, protein_node, protein_pos, protein_batch, 
        ligand_node_pert, ligand_pos_pert, ligand_batch,
        ligand_edge_pert, ligand_edge_index, ligand_edge_batch, 
        t, lab, phore_pos_pert=None, phore_type_pert=None, phore_batch=None,
        phore_direction_pert=None, phore_valid_pert=None,
        precomputed_sub_edges=None, precomputed_phore_edges=None
    ):
        """
        Predict Ligand at step `0` given perturbed Ligand at step `t` with hidden dims and time step
        """
        t, t_phore = self.local_times(t)
        # 1 node, edge and time embedding
        time_embed_node = self.time_emb(t.index_select(0, ligand_batch))
        class_embed_node = self.class_emb(lab.index_select(0, ligand_batch))
        time_embed_edge = self.time_emb(t.index_select(0, ligand_edge_batch))
        class_embed_edge = self.class_emb(lab.index_select(0, ligand_edge_batch))
        if self.config.train_mode in ('ori', 'no_bond'):
            ligand_node_h_pert = torch.cat([self.ligand_node_embedder(ligand_node_pert), time_embed_node, class_embed_node], dim=-1)
            ligand_edge_h_pert = torch.cat([self.ligand_edge_embedder(ligand_edge_pert), time_embed_edge, class_embed_edge], dim=-1)
        elif self.config.train_mode in ('no_lab', 'no_both'):
            ligand_node_h_pert = torch.cat([self.ligand_node_embedder(ligand_node_pert), time_embed_node], dim=-1)
            ligand_edge_h_pert = torch.cat([self.ligand_edge_embedder(ligand_edge_pert), time_embed_edge], dim=-1)
        protein_h = self.protein_node_embedder(protein_node)

        if self.config.node_indicator:
            protein_h = torch.cat([protein_h, torch.zeros(len(protein_h), 1).to(protein_h)], -1)
            ligand_node_h_pert = torch.cat([ligand_node_h_pert, torch.ones(len(ligand_node_h_pert), 1).to(ligand_node_h_pert)], -1)

        # 2 combine protein and ligand input
        all_node_h, all_node_pos, all_node_batch, ligand_mask = compose(
            protein_h, protein_pos, protein_batch, ligand_node_h_pert, ligand_pos_pert, ligand_batch
        )

        if precomputed_sub_edges is not None:
            sub_edge_index, sub_edge_type = precomputed_sub_edges
        else:
            sub_edge_index = self._get_edge_index(all_node_pos, all_node_batch, ligand_mask)
            sub_edge_type, sub_edge_index = self._get_edge_type(sub_edge_index, ligand_mask)
        sub_edge_batch = all_node_batch[sub_edge_index[0]]
        sub_edge_h = self.protein_edge_embedder(sub_edge_type.to(torch.float32))
        node_batch_counts = torch.bincount(all_node_batch)
        ligand_node_batch_counts = torch.bincount(ligand_batch)
        cumulative_nodes = torch.cat([torch.tensor([0]).to(all_node_batch.device), torch.cumsum(node_batch_counts, dim=0)[:-1]])
        cumulative_ligand_nodes = torch.cat([torch.tensor([0]).to(ligand_batch.device), torch.cumsum(ligand_node_batch_counts, dim=0)[:-1]])
        new_ligand_edge_index = ligand_edge_index + cumulative_nodes[ligand_edge_batch] - cumulative_ligand_nodes[ligand_edge_batch]
        all_edge_h, all_edge_index, all_edge_batch, ligand_edge_mask = edge_compose(
            sub_edge_h, sub_edge_index, sub_edge_batch, ligand_edge_h_pert, new_ligand_edge_index, ligand_edge_batch
        )

        extra_denoiser_args = {}
        phore_mask = None
        if self.phore_enabled:
            if phore_pos_pert is None or phore_type_pert is None or phore_batch is None:
                raise ValueError('Enabled joint model requires noisy pharmacophore states')
            counts = torch.bincount(phore_batch, minlength=len(t))
            if len(counts) != len(t) or torch.any((counts < 1) | (counts > 6)):
                raise ValueError('Each graph requires 1..6 pharmacophores')
            phore_h = torch.cat((self.phore_node_embedder(phore_type_pert), self.time_emb(t_phore[phore_batch])), -1)
            if self.config.node_indicator:
                phore_h = torch.cat((phore_h, phore_h.new_full((len(phore_h), 1), 2)), -1)
            n_base = len(all_node_h)
            all_node_h = torch.cat((all_node_h, phore_h))
            all_node_pos = torch.cat((all_node_pos, phore_pos_pert))
            all_node_batch = torch.cat((all_node_batch, phore_batch))
            ligand_mask = torch.cat((ligand_mask, torch.zeros_like(phore_batch, dtype=torch.bool)))
            phore_mask = torch.arange(len(all_node_h), device=all_node_h.device) >= n_base
            if precomputed_phore_edges is not None:
                p_edges, relations = precomputed_phore_edges
            else:
                p_edges, relations = phore_edges(all_node_pos, all_node_batch, ligand_mask, phore_mask,
                                                 self.phore_config.get('ligand_k', 6),
                                                 self.phore_config.get('protein_k', 32),
                                                 self.phore_config.get('ligand_to_phore_k', 16)
                                                 if self.phore_bidirectional else None)
            all_edge_index = torch.cat((all_edge_index, p_edges), 1)
            all_edge_h = torch.cat((all_edge_h, self.phore_edge_embedder(relations)))
            all_edge_batch = torch.cat((all_edge_batch, all_node_batch[p_edges[0]]))
            ligand_edge_mask = torch.cat((ligand_edge_mask, torch.zeros_like(relations, dtype=torch.bool)))
            extra_denoiser_args['coordinate_update_mask'] = ligand_mask | phore_mask
            if self.phore_direction_enabled:
                if phore_direction_pert is None or phore_valid_pert is None:
                    raise ValueError('Joint pharmacophore model requires noisy direction and validity states')
                extra_denoiser_args['direction_context'] = (self.phore_direction_net, phore_direction_pert,
                    phore_valid_pert, phore_mask, all_node_batch)

        # Phore nodes and all phore relations are appended after the base graph.
        node_clock = t.index_select(0, all_node_batch)
        edge_clock = t.index_select(0, all_edge_batch)
        if self.time_mode == 'fixed_gamma':
            node_clock = torch.cat((node_clock[:n_base].float(), t_phore[phore_batch]))
            n_base_edges = all_edge_index.size(1) - p_edges.size(1)
            edge_clock = torch.cat((edge_clock[:n_base_edges].float(),
                                    t_phore[all_edge_batch[n_base_edges:]]))

        # 3 diffuse to get the updated node embedding and bond embedding
        node_h, node_pos, edge_h = self.denoiser(
            node_h=all_node_h,
            node_pos=all_node_pos, 
            edge_h=all_edge_h, 
            edge_index=all_edge_index,
            node_time=node_clock.unsqueeze(-1) / self.num_timesteps,
            edge_time=edge_clock.unsqueeze(-1) / self.num_timesteps,
            ligand_mask=ligand_mask, **extra_denoiser_args
        )
        
        ligand_node_h = node_h[ligand_mask]
        ligand_node_pos = node_pos[ligand_mask]
        ligand_edge_h = edge_h[ligand_edge_mask]
        n_halfedges = ligand_edge_h.shape[0] // 2
        pred_ligand_node = self.ligand_node_decoder(ligand_node_h)
        pred_ligand_halfedge = self.ligand_edge_decoder(ligand_edge_h[:n_halfedges] + ligand_edge_h[n_halfedges:])
        pred_ligand_pos = ligand_node_pos
        
        result = {
            'pred_ligand_node': pred_ligand_node,
            'pred_ligand_pos': pred_ligand_pos,
            'pred_ligand_halfedge': pred_ligand_halfedge
        }  # ligand at step 0
        if self.phore_enabled:
            result.update(pred_phore_pos=node_pos[phore_mask],
                          pred_phore_type=self.phore_type_decoder(node_h[phore_mask]))
            if self.phore_direction_enabled:
                direction, valid = self.phore_direction_net.predict(node_h, node_pos, all_edge_index,
                    phore_mask, phore_direction_pert)
                result.update(pred_phore_direction=direction, pred_phore_valid=valid)
        return result

    def get_loss(
        self, protein_node, protein_pos, protein_batch, 
        ligand_node, ligand_pos, ligand_batch,
        halfedge_type, halfedge_index, halfedge_batch,
        num_mol, batch_lab, phore_pos=None, phore_type=None, phore_batch=None,
        phore_direction=None, phore_has_direction=None
    ):
        num_graphs = num_mol
        device = ligand_pos.device
        protein_pos, ligand_pos, offset = center_pos(
            protein_pos, ligand_pos, protein_batch, ligand_batch, mode=self.center_pos_mode
        )

        # 1. sample noise levels
        time_step, _ = self.sample_time(num_graphs, device)

        # 2. perturb pos, node, edge
        pos_pert = self.pos_transition.add_noise(ligand_pos, time_step, ligand_batch)
        node_pert = self.node_transition.add_noise(ligand_node, time_step, ligand_batch)
        halfedge_pert = self.edge_transition.add_noise(halfedge_type, time_step, halfedge_batch)
        ligand_edge_index = torch.cat([halfedge_index, halfedge_index.flip(0)], dim=1)  # undirected edges
        ligand_edge_batch = torch.cat([halfedge_batch, halfedge_batch], dim=0)
        if self.categorical_space == 'discrete':
            ligand_node_pert, log_node_t, log_node_0 = node_pert
            ligand_halfedge_pert, log_halfedge_t, log_halfedge_0 = halfedge_pert
        else:
            ligand_node_pert, ligand_node_0 = node_pert
            ligand_halfedge_pert, ligand_halfedge_0 = halfedge_pert
        
        ligand_edge_pert = torch.cat([ligand_halfedge_pert, ligand_halfedge_pert], dim=0)
        ligand_pos_pert = pos_pert

        phore_args = {}
        if self.phore_enabled:
            if phore_pos is None or phore_type is None or phore_batch is None:
                raise ValueError('Joint loss requires pharmacophore labels')
            phore_pos = phore_pos - offset[phore_batch]
            phore_h0 = F.one_hot(phore_type, 10).float() / 4.0
            phore_args = dict(phore_pos_pert=self.phore_transition.add_noise(phore_pos, time_step, phore_batch),
                              phore_type_pert=self.phore_transition.add_noise(phore_h0, time_step, phore_batch),
                              phore_batch=phore_batch)
            if self.phore_direction_enabled:
                validate_directions(phore_direction, phore_has_direction, len(phore_type))
                phore_direction = phore_direction * phore_has_direction[:, None]
                valid_pert, log_valid_t, log_valid_0 = self.phore_valid_transition.add_noise(
                    phore_has_direction.long(), time_step, phore_batch)
                phore_args.update(phore_direction_pert=self.phore_transition.add_noise(phore_direction, time_step, phore_batch),
                                  phore_valid_pert=valid_pert)

        # 3. forward to denoise
        preds = self(
            protein_node, protein_pos, protein_batch,
            ligand_node_pert, ligand_pos_pert, ligand_batch,
            ligand_edge_pert, ligand_edge_index, ligand_edge_batch, 
            time_step, batch_lab, **phore_args
        )
        pred_ligand_node = preds['pred_ligand_node']
        pred_ligand_pos = preds['pred_ligand_pos']
        pred_ligand_halfedge = preds['pred_ligand_halfedge']

        # 4. loss (exact original DiffGui ligand objective)
        loss_pos = F.mse_loss(pred_ligand_pos, ligand_pos)
        if self.bond_len_loss == True:
            bond_index = halfedge_index[:, halfedge_type > 0]
            true_length = torch.norm(ligand_pos[bond_index[0]] - ligand_pos[bond_index[1]], dim=-1)
            pred_length = torch.norm(pred_ligand_pos[bond_index[0]] - pred_ligand_pos[bond_index[1]], dim=-1)
            loss_len = F.mse_loss(pred_length, true_length)

        if self.categorical_space == 'discrete':
            # 4.2 node type loss
            log_node_recon = F.log_softmax(pred_ligand_node, dim=-1)
            log_node_post_true = self.node_transition.q_v_posterior(log_node_0, log_node_t, time_step, ligand_batch, v0_prob=True)
            log_node_post_pred = self.node_transition.q_v_posterior(log_node_recon, log_node_t, time_step, ligand_batch, v0_prob=True)
            kl_node = self.node_transition.compute_v_Lt(log_node_post_true, log_node_post_pred, log_node_0, t=time_step, batch=ligand_batch)
            loss_node = torch.mean(kl_node) * 100
            # 4.3 edge type loss
            log_halfedge_recon = F.log_softmax(pred_ligand_halfedge, dim=-1)
            log_edge_post_true = self.edge_transition.q_v_posterior(log_halfedge_0, log_halfedge_t, time_step, halfedge_batch, v0_prob=True)
            log_edge_post_pred = self.edge_transition.q_v_posterior(log_halfedge_recon, log_halfedge_t, time_step, halfedge_batch, v0_prob=True)
            kl_edge = self.edge_transition.compute_v_Lt(log_edge_post_true, log_edge_post_pred, log_halfedge_0, t=time_step, batch=halfedge_batch)
            loss_edge = torch.mean(kl_edge) * 100
        else:
            loss_node = F.mse_loss(pred_ligand_node, ligand_node_0)  * 30
            loss_edge = F.mse_loss(pred_ligand_halfedge, ligand_halfedge_0) * 30

        # total loss
        if self.config.train_mode in ('ori', 'no_lab'):
            loss_total = loss_pos + loss_node + loss_edge + (loss_len if self.bond_len_loss else 0)
            loss_dict = {
                'loss': loss_total,
                'loss_pos': loss_pos,
                'loss_node': loss_node,
                'loss_edge': loss_edge
            }
        elif self.config.train_mode in ('no_bond', 'no_both'):
            loss_total = loss_pos + loss_node + (loss_len if self.bond_len_loss else 0)
            loss_dict = {
                'loss': loss_total,
                'loss_pos': loss_pos,
                'loss_node': loss_node
            }
        if self.bond_len_loss == True:
            loss_dict['loss_len'] = loss_len

        ligand_pos_mse = scatter_mean((pred_ligand_pos.detach() - ligand_pos).square().mean(-1), ligand_batch, dim=0)
        pred_dict = {
            'pred_ligand_node': F.softmax(pred_ligand_node, dim=-1),
            'pred_ligand_pos': pred_ligand_pos,
            'pred_ligand_halfedge': F.softmax(pred_ligand_halfedge, dim=-1),
            'timestep': time_step,
            'ligand_pos_mse': ligand_pos_mse,
        }
        if self.phore_enabled:
            # For t>0 this is the epsilon error of an x0-parameterized head;
            # optional Min-SNR truncation (Hang et al., ICCV 2023) prevents low-noise gradient dominance.
            a = self.phore_transition.alphas_bar[time_step][phore_batch]
            snr = a / (1 - a)
            if self.phore_min_snr_gamma is not None:
                multiplier = snr.clamp(max=self.phore_min_snr_gamma)
            else:
                multiplier = torch.where(time_step[phore_batch] == 0, torch.ones_like(a), snr)
            pos_sq = (preds['pred_phore_pos'] - phore_pos).square().sum(-1)
            type_sq = (preds['pred_phore_type'] - phore_h0).square().sum(-1)
            loss_phore = scatter_mean((pos_sq + type_sq) * multiplier / 26., phore_batch, dim=0).mean()
            loss_dict['loss_phore'] = loss_phore
            loss_dict['loss'] = loss_dict['loss'] + self.phore_config.get('loss_weight', 1.) * loss_phore
            # Per-graph records allow recovery-versus-ligand-error analysis by timestep.
            if self.time_mode == 'fixed_gamma':
                pred_dict['ligand_timestep'] = time_step
            pred_dict.update(
                phore_timestep=self.local_times(time_step)[1],
                phore_pos_mse=scatter_mean(pos_sq / 3, phore_batch, dim=0),
                phore_type_mse=scatter_mean(type_sq / 10, phore_batch, dim=0),
                phore_type_accuracy=scatter_mean((preds['pred_phore_type'].argmax(-1) == phore_type).float(), phore_batch, dim=0),
            )
            if self.phore_direction_enabled:
                error = (preds['pred_phore_direction'] - phore_direction).square().mean(-1) * multiplier / 2
                # Balance valid and absent directions inside each graph, then average graphs.
                pos_mask = phore_has_direction.to(error.dtype)
                neg_mask = 1.0 - pos_mask
                pos_count = scatter_sum(pos_mask, phore_batch, dim=0, dim_size=num_graphs)
                neg_count = scatter_sum(neg_mask, phore_batch, dim=0, dim_size=num_graphs)
                pos_mean = scatter_sum(error * pos_mask, phore_batch, dim=0, dim_size=num_graphs) / pos_count.clamp_min(1.0)
                neg_mean = scatter_sum(error * neg_mask, phore_batch, dim=0, dim_size=num_graphs) / neg_count.clamp_min(1.0)
                has_pos = (pos_count > 0).to(error.dtype)
                has_neg = (neg_count > 0).to(error.dtype)
                loss_direction = ((pos_mean * has_pos + neg_mean * has_neg) / (has_pos + has_neg).clamp_min(1.0)).mean()
                log_valid_recon = F.log_softmax(preds['pred_phore_valid'], -1)
                true_post = self.phore_valid_transition.q_v_posterior(log_valid_0, log_valid_t, time_step, phore_batch, v0_prob=True)
                pred_post = self.phore_valid_transition.q_v_posterior(log_valid_recon, log_valid_t, time_step, phore_batch, v0_prob=True)
                valid_loss = self.phore_valid_transition.compute_v_Lt(true_post, pred_post, log_valid_0, time_step, phore_batch)
                loss_valid = scatter_mean(valid_loss, phore_batch, dim=0).mean()
                loss_dict.update(loss_direction=loss_direction, loss_direction_valid=loss_valid)
                loss_dict['loss'] = (loss_dict['loss']
                                     + self.phore_config.get('direction_loss_weight', 1.) * loss_direction
                                     + self.phore_config.get('valid_loss_weight', 1.) * loss_valid)
                mask = phore_has_direction.float()
                count = scatter_sum(mask, phore_batch, dim=0, dim_size=num_graphs)
                cosine_error = 1 - F.cosine_similarity(preds['pred_phore_direction'], phore_direction, dim=-1)
                pred_dict.update(
                    phore_direction_mse=scatter_mean((preds['pred_phore_direction'] - phore_direction).square().mean(-1), phore_batch, dim=0),
                    phore_direction_cosine_error=scatter_sum(cosine_error * mask, phore_batch, dim=0, dim_size=num_graphs) / count.clamp_min(1),
                    phore_direction_valid_accuracy=scatter_mean((preds['pred_phore_valid'].argmax(-1) == phore_has_direction.long()).float(), phore_batch, dim=0),
                    phore_direction_valid_count=count,
                )
            pred_dict.update({k: v for k, v in preds.items() if k.startswith('pred_phore')})
        return loss_dict, pred_dict

    def _predict_x0_from_eps(self, xt, eps, t, batch):
        pos0_from_eps = extract(self.pos_transition.sqrt_recip_alphas_bar, t, batch) * xt - \
                      extract(self.pos_transition.sqrt_recipm1_alphas_bar, t, batch) * eps
        return pos0_from_eps

    def _predict_eps_from_x0(self, xt, t, pred_x0, batch):
        return (
            (extract(self.pos_transition.sqrt_recip_alphas_bar, t, batch) * xt - pred_x0) /
            extract(self.pos_transition.sqrt_recipm1_alphas_bar, t, batch)
        )

    def classifier_free(
        self, protein_node, protein_pos, protein_batch,
        ligand_node_pert, ligand_pos_pert, ligand_batch, 
        ligand_edge_pert, ligand_edge_index, ligand_edge_batch, 
        gui_strength, time_step, batch_lab, return_sub_edges=False,
        phore_gui_strength=None, discrete_cfg=None, **phore_args
    ):
        """
        Compute guided predictions in classifier-free diffusion sampling.

        phore_gui_strength: optional override for pharmacophore CFG weight (defaults to gui_strength).
            Setting 0.0 uses the conditional branch directly without extrapolation on pharmacophores.
        discrete_cfg: 'legacy' (DiffGui cond + uncond) or 'logprob' ((1 + w) * log p_c - w * log p_u).
        """
        d_cfg = getattr(self, 'discrete_cfg', 'legacy') if discrete_cfg is None else discrete_cfg
        if d_cfg not in ('legacy', 'logprob'):
            raise ValueError(f"Unsupported discrete_cfg: {d_cfg!r} (expected 'legacy' or 'logprob')")
        w_p = gui_strength if phore_gui_strength is None else float(phore_gui_strength)
        phore_keys = (
            ('pred_phore_pos', 'pred_phore_type', 'pred_phore_direction', 'pred_phore_valid')
            if getattr(self, 'phore_direction_enabled', True)
            else ('pred_phore_pos', 'pred_phore_type')
        )

        # Fast path: under logprob CFG with zero guidance on both ligand and phore,
        # the guided prediction equals a single conditional forward pass.
        if (d_cfg == 'logprob' and gui_strength == 0.0
                and (not phore_args or w_p == 0.0)
                and protein_node is not None and hasattr(torch, 'cat')):
            _, _, _, sub_edge_index_1, sub_edge_type_1 = self._build_base_graph(
                protein_pos, protein_batch, ligand_pos_pert, ligand_batch
            )
            cached_sub_edges = (sub_edge_index_1, sub_edge_type_1)
            preds_cond = self(
                protein_node, protein_pos, protein_batch,
                ligand_node_pert, ligand_pos_pert, ligand_batch,
                ligand_edge_pert, ligand_edge_index, ligand_edge_batch,
                time_step, batch_lab,
                precomputed_sub_edges=cached_sub_edges,
                **phore_args
            )
            node_out = F.log_softmax(preds_cond['pred_ligand_node'], dim=-1)
            edge_out = F.log_softmax(preds_cond['pred_ligand_halfedge'], dim=-1)
            out = (preds_cond['pred_ligand_pos'], node_out, edge_out)
            if phore_args:
                out = (*out, *(preds_cond[k] for k in phore_keys))
            if return_sub_edges:
                return out, cached_sub_edges
            return out

        batch_lab_zero = torch.zeros_like(batch_lab)
        cached_sub_edges = None
        if protein_node is not None and hasattr(torch, 'cat'):
            n_graphs = len(time_step)
            n_lig = len(ligand_batch)
            n_half = ligand_edge_index.shape[1] // 2
            fwd_idx, bwd_idx = ligand_edge_index[:, :n_half], ligand_edge_index[:, n_half:]
            fwd_h, bwd_h = ligand_edge_pert[:n_half], ligand_edge_pert[n_half:]
            fwd_b, bwd_b = ligand_edge_batch[:n_half], ligand_edge_batch[n_half:]

            # Build spatial kNN & pharmacophore topology ONCE for B graphs, then offset for the 2B CFG batch.
            all_pos_1, all_batch_1, ligand_mask_1, sub_edge_index_1, sub_edge_type_1 = self._build_base_graph(
                protein_pos, protein_batch, ligand_pos_pert, ligand_batch
            )
            cached_sub_edges = (sub_edge_index_1, sub_edge_type_1)
            n_base_1 = len(all_pos_1)
            precomputed_sub_edges = (
                torch.cat([sub_edge_index_1, sub_edge_index_1 + n_base_1], dim=1),
                torch.cat([sub_edge_type_1, sub_edge_type_1], dim=0),
            )

            phore_args_2 = {}
            precomputed_phore_edges = None
            if phore_args:
                for k, v in phore_args.items():
                    if v is None:
                        phore_args_2[k] = None
                    elif k == 'phore_batch':
                        phore_args_2[k] = torch.cat([v, v + n_graphs], dim=0)
                    else:
                        phore_args_2[k] = torch.cat([v, v], dim=0)
                if self.phore_enabled:
                    p_pos_1 = phore_args['phore_pos_pert']
                    p_batch_1 = phore_args['phore_batch']
                    n_phore_1 = len(p_batch_1)
                    pos_1_full = torch.cat([all_pos_1, p_pos_1], dim=0)
                    batch_1_full = torch.cat([all_batch_1, p_batch_1], dim=0)
                    lig_mask_1_full = torch.cat([ligand_mask_1, torch.zeros_like(p_batch_1, dtype=torch.bool)], dim=0)
                    phore_mask_1_full = torch.arange(len(pos_1_full), device=pos_1_full.device) >= n_base_1
                    p_edges_1, relations_1 = phore_edges(
                        pos_1_full, batch_1_full, lig_mask_1_full, phore_mask_1_full,
                        self.phore_config.get('ligand_k', 6),
                        self.phore_config.get('protein_k', 32),
                        self.phore_config.get('ligand_to_phore_k', 16) if self.phore_bidirectional else None,
                    )
                    is_phore_e = p_edges_1 >= n_base_1
                    p_edges_cond = torch.where(is_phore_e, p_edges_1 + n_base_1, p_edges_1)
                    p_edges_uncond = torch.where(is_phore_e, p_edges_1 + n_base_1 + n_phore_1, p_edges_1 + n_base_1)
                    precomputed_phore_edges = (
                        torch.cat([p_edges_cond, p_edges_uncond], dim=1),
                        torch.cat([relations_1, relations_1], dim=0),
                    )
            preds_both = self(
                torch.cat([protein_node, protein_node], dim=0),
                torch.cat([protein_pos, protein_pos], dim=0),
                torch.cat([protein_batch, protein_batch + n_graphs], dim=0),
                torch.cat([ligand_node_pert, ligand_node_pert], dim=0),
                torch.cat([ligand_pos_pert, ligand_pos_pert], dim=0),
                torch.cat([ligand_batch, ligand_batch + n_graphs], dim=0),
                torch.cat([fwd_h, fwd_h, bwd_h, bwd_h], dim=0),
                torch.cat([fwd_idx, fwd_idx + n_lig, bwd_idx, bwd_idx + n_lig], dim=1),
                torch.cat([fwd_b, fwd_b + n_graphs, bwd_b, bwd_b + n_graphs], dim=0),
                torch.cat([time_step, time_step], dim=0),
                torch.cat([batch_lab, batch_lab_zero], dim=0),
                precomputed_sub_edges=precomputed_sub_edges,
                precomputed_phore_edges=precomputed_phore_edges,
                **phore_args_2
            )
            preds_cond = {
                'pred_ligand_pos': preds_both['pred_ligand_pos'][:n_lig],
                'pred_ligand_node': preds_both['pred_ligand_node'][:n_lig],
                'pred_ligand_halfedge': preds_both['pred_ligand_halfedge'][:n_half],
            }
            preds_uncond = {
                'pred_ligand_pos': preds_both['pred_ligand_pos'][n_lig:],
                'pred_ligand_node': preds_both['pred_ligand_node'][n_lig:],
                'pred_ligand_halfedge': preds_both['pred_ligand_halfedge'][n_half:],
            }
            if phore_args:
                n_phore = len(phore_args['phore_batch'])
                for k in phore_keys:
                    preds_cond[k] = preds_both[k][:n_phore]
                    preds_uncond[k] = preds_both[k][n_phore:]
        else:
            preds_cond = self(
                protein_node, protein_pos, protein_batch,
                ligand_node_pert, ligand_pos_pert, ligand_batch,
                ligand_edge_pert, ligand_edge_index, ligand_edge_batch,
                time_step, batch_lab, **phore_args
            )
            preds_uncond = self(
                protein_node, protein_pos, protein_batch,
                ligand_node_pert, ligand_pos_pert, ligand_batch,
                ligand_edge_pert, ligand_edge_index, ligand_edge_batch,
                time_step, batch_lab_zero, **phore_args
            )

        pred_eps_cond = self._predict_eps_from_x0(
            xt=ligand_pos_pert, t=time_step, pred_x0=preds_cond['pred_ligand_pos'], batch=ligand_batch
        )
        pred_eps_uncond = self._predict_eps_from_x0(
            xt=ligand_pos_pert, t=time_step, pred_x0=preds_uncond['pred_ligand_pos'], batch=ligand_batch
        )
        pred_eps = (1 + gui_strength) * pred_eps_cond - gui_strength * pred_eps_uncond
        pred_ligand_pos = self._predict_x0_from_eps(xt=ligand_pos_pert, t=time_step, eps=pred_eps, batch=ligand_batch)

        if d_cfg == 'logprob':
            log_c_node = F.log_softmax(preds_cond['pred_ligand_node'], dim=-1)
            log_u_node = F.log_softmax(preds_uncond['pred_ligand_node'], dim=-1)
            pred_ligand_node = (1.0 + gui_strength) * log_c_node - gui_strength * log_u_node
            log_c_edge = F.log_softmax(preds_cond['pred_ligand_halfedge'], dim=-1)
            log_u_edge = F.log_softmax(preds_uncond['pred_ligand_halfedge'], dim=-1)
            pred_ligand_halfedge = (1.0 + gui_strength) * log_c_edge - gui_strength * log_u_edge
        else:
            pred_ligand_node = preds_cond['pred_ligand_node'] + preds_uncond['pred_ligand_node']
            pred_ligand_halfedge = preds_cond['pred_ligand_halfedge'] + preds_uncond['pred_ligand_halfedge']

        if phore_args:
            if w_p == 0.0:
                p = [preds_cond[k] for k in phore_keys]
            else:
                p = [
                    (1.0 + w_p) * F.log_softmax(preds_cond[k], dim=-1) - w_p * F.log_softmax(preds_uncond[k], dim=-1)
                    if (k == 'pred_phore_valid' and d_cfg == 'logprob')
                    else (1 + w_p) * preds_cond[k] - w_p * preds_uncond[k]
                    for k in phore_keys
                ]
            out = (pred_ligand_pos, pred_ligand_node, pred_ligand_halfedge, *p)
        else:
            out = (pred_ligand_pos, pred_ligand_node, pred_ligand_halfedge)
        if return_sub_edges:
            return out, cached_sub_edges
        return out

    @torch.no_grad()
    def sample(
        self, n_graphs, 
        protein_node, protein_pos, protein_batch, 
        ligand_batch, halfedge_index, halfedge_batch, 
        batch_lab=None, gui_strength=None, 
        bond_predictor=None, guidance=None, phore_counts=None,
        start=None, phore_start=None, frag_start=None,
        phore_gui_strength=None, discrete_cfg=None, discrete_temp=1.0
    ):
        """
        Unified dual-scale masked co-denoising sampler (default: t = T-1 -> 0, fully on-manifold).

        Supports de novo generation, pharmacophore-guided scaffold hopping, fragment growing / linking /
        merging, pharmacophore-targeted fragment optimization, and counterfactual perturbation tests
        through a single reverse diffusion loop without retraining:

        start: optional dict(t_start, ligand_pos, ligand_node, ligand_halfedge) for legacy full-ligand
            SDEdit refinement from step t_start (fixed atom count). Mutually exclusive with frag_start.
        frag_start: optional dict(frag_node, frag_pos, frag_batch, frag_halfedge_type,
            frag_halfedge_index, frag_halfedge_batch, gen_mode='frag_diff', release_t=None, t_start=None).
            Clamps the kept atomic fragment (by forward diffusion in 'frag_diff' or clean injection in
            'frag_cond') for step >= release_t (default release_t=None/0 clamps all steps through t=0,
            matching DiffGui frag_diff). Free atoms/bonds grow freely from t = T-1 -> 0.
        phore_start: optional dict(pos, type, batch, direction, has_direction, t_phore, freeze,
            release_t, total_counts) for the joint pharmacophore model. Clamps the anchored pharmacophores
            for step >= release_t (e.g. release_t=500 for semi-constrained bidirectional refinement) or
            every step when freeze=True. If total_counts (or phore_counts) exceeds the input count per
            graph (up to 6), the extra pharmacophores are generated freely from noise alongside the anchors.
        """
        device = ligand_batch.device
        if start is not None and frag_start is not None:
            raise ValueError('Cannot specify both start (full-ligand refinement) and frag_start (fragment masking)')
        if phore_start is not None and not self.phore_enabled:
            raise ValueError('Input pharmacophores require a joint pharmacophore model')

        n_steps = self.num_timesteps
        t_start = None
        if start is not None:
            t_start = int(start['t_start'])
            if not 0 <= t_start < self.num_timesteps:
                raise ValueError(f't_start must be in [0, {self.num_timesteps - 1}]')
            n_steps = t_start + 1
        elif frag_start is not None and frag_start.get('t_start') is not None:
            t_start = int(frag_start['t_start'])
            if not 0 <= t_start < self.num_timesteps:
                raise ValueError(f't_start must be in [0, {self.num_timesteps - 1}]')
            n_steps = t_start + 1

        # # 1. get the init values (position, node and edge types)
        n_nodes_all = len(ligand_batch)
        n_halfedges_all = len(halfedge_batch)

        if start is None:
            node_init = self.node_transition.sample_init(n_nodes_all)
            halfedge_init = self.edge_transition.sample_init(n_halfedges_all)
            if self.categorical_space == 'discrete':
                _, ligand_node_h_init, log_node_type = node_init
                _, ligand_halfedge_h_init, log_halfedge_type = halfedge_init
            else:
                ligand_node_h_init = node_init
                ligand_halfedge_h_init = halfedge_init

            pocket_center_pos = scatter_mean(protein_pos, protein_batch, dim=0)
            ligand_center_pos = pocket_center_pos[ligand_batch]
            ligand_pos_init = ligand_center_pos + torch.randn_like(ligand_center_pos)
            protein_pos, ligand_pos_init, offset = center_pos(protein_pos, ligand_pos_init, protein_batch, ligand_batch, self.center_pos_mode)
        else:
            if len(start['ligand_pos']) != n_nodes_all or len(start['ligand_node']) != n_nodes_all \
                    or len(start['ligand_halfedge']) != n_halfedges_all:
                raise ValueError('Reference ligand does not match ligand_batch / halfedge_index')
            protein_pos, ref_pos, offset = center_pos(protein_pos, start['ligand_pos'], protein_batch, ligand_batch, self.center_pos_mode)
            t_init = torch.full((n_graphs,), t_start, dtype=torch.long, device=device)
            ligand_pos_init = self.pos_transition.add_noise(ref_pos, t_init, ligand_batch)
            node_pert = self.node_transition.add_noise(start['ligand_node'], t_init, ligand_batch)
            halfedge_pert = self.edge_transition.add_noise(start['ligand_halfedge'], t_init, halfedge_batch)
            if self.categorical_space == 'discrete':
                ligand_node_h_init, log_node_type, _ = node_pert
                ligand_halfedge_h_init, log_halfedge_type, _ = halfedge_pert
            else:
                ligand_node_h_init, ligand_halfedge_h_init = node_pert[0], halfedge_pert[0]

        # Optional atomic fragment masking state
        frag_gen_mode = None
        frag_release_t = None
        frag_node = frag_pos = frag_batch = None
        frag_halfedge_type = frag_halfedge_batch = None
        frag_node_mask = frag_halfedge_mask = None
        if frag_start is not None:
            frag_gen_mode = frag_start.get('gen_mode', 'frag_diff')
            if frag_gen_mode not in ('frag_diff', 'frag_cond'):
                raise ValueError(f'Unsupported fragment gen_mode: {frag_gen_mode}')
            frag_release_t = frag_start.get('release_t')
            if frag_release_t is not None:
                frag_release_t = int(frag_release_t)
                if not 0 <= frag_release_t < n_steps:
                    raise ValueError(f'frag release_t must be in [0, {n_steps - 1}]')
            frag_node = frag_start['frag_node']
            frag_batch = frag_start['frag_batch']
            frag_halfedge_type = frag_start['frag_halfedge_type']
            frag_halfedge_batch = frag_start['frag_halfedge_batch']
            frag_node_mask = get_fragment_mask(ligand_batch, frag_batch)
            frag_halfedge_mask = frag_node_mask[halfedge_index[0]] & frag_node_mask[halfedge_index[1]]
            if int(frag_node_mask.sum()) != len(frag_node) or int(frag_halfedge_mask.sum()) != len(frag_halfedge_type):
                raise ValueError('Fragment tensors do not match ligand_batch / halfedge_index')
            frag_pos = frag_start['frag_pos'] - offset[frag_batch]

        # Optional pharmacophore masking & scheduled release state
        phore_args = {}
        phore_input = None
        direction_input = None
        release_t = None
        fixed_batch = None
        phore_fix_mask = None
        all_phore_fixed = True
        if self.phore_enabled and phore_start is None:
            if phore_counts is None or len(phore_counts) != n_graphs or any(int(k) != k or not 1 <= k <= 6 for k in phore_counts):
                raise ValueError('Provide one pharmacophore count in [1, 6] per graph')
            phore_batch = torch.repeat_interleave(torch.arange(n_graphs, device=device),
                                                  torch.as_tensor(phore_counts, device=device, dtype=torch.long))
            p_pos = torch.randn((len(phore_batch), 3), device=device)
            p_h = torch.randn((len(phore_batch), 10), device=device)
            phore_traj_pos, phore_traj_type = [p_pos + offset[phore_batch]], [p_h]
            if self.phore_direction_enabled:
                p_direction = torch.randn((len(phore_batch), 3), device=device)
                _, p_valid, log_p_valid = self.phore_valid_transition.sample_init(len(phore_batch))
                direction_traj, valid_traj = [p_direction], [p_valid]
        elif self.phore_enabled:
            fixed_batch = phore_start['batch']
            fixed_counts = torch.bincount(fixed_batch, minlength=n_graphs)
            if len(fixed_counts) != n_graphs or torch.any((fixed_counts < 1) | (fixed_counts > 6)):
                raise ValueError('Each graph requires 1..6 input pharmacophores')
            t_phore = int(phore_start.get('t_phore', n_steps - 1))
            if not 0 <= t_phore < n_steps:
                raise ValueError(f't_phore must be in [0, {n_steps - 1}] (not noisier than the ligand start)')
            freeze_phore = bool(phore_start.get('freeze', False))
            release_t = phore_start.get('release_t')
            if freeze_phore and release_t is not None:
                raise ValueError('Cannot set both freeze=True and release_t on phore_start')
            if release_t is not None:
                release_t = int(release_t)
                if not 0 <= release_t < n_steps:
                    raise ValueError(f'release_t must be in [0, {n_steps - 1}]')
            clamp_phore = freeze_phore or (release_t is not None)

            p0_pos = phore_start['pos'] - offset[fixed_batch]
            p0_h = F.one_hot(phore_start['type'], 10).float() / 4.0
            d0 = m0 = None
            if self.phore_direction_enabled:
                d0 = phore_start.get('direction')
                m0 = phore_start.get('has_direction')
                validate_directions(d0, m0, len(fixed_batch))
                d0 = d0 * m0[:, None]
            t_p = torch.full((n_graphs,), t_phore, dtype=torch.long, device=device)

            total_counts = phore_start.get('total_counts', phore_counts)
            if total_counts is None:
                all_phore_fixed = True
            else:
                if len(total_counts) != n_graphs:
                    raise ValueError('total_counts / phore_counts must have one entry per graph')
                fixed_counts_list = fixed_counts.tolist()
                for k_tot, k_fix in zip(total_counts, fixed_counts_list):
                    if int(k_tot) != k_tot or not k_fix <= int(k_tot) <= 6:
                        raise ValueError(f'Total pharmacophore count {k_tot} must be an integer in [{k_fix}, 6]')
                all_phore_fixed = all(int(k_tot) == k_fix for k_tot, k_fix in zip(total_counts, fixed_counts_list))

            if all_phore_fixed:
                phore_batch = fixed_batch
                phore_fix_mask = torch.ones(len(phore_batch), dtype=torch.bool, device=device)
                p_pos = self.phore_transition.add_noise(p0_pos, t_p, fixed_batch)
                p_h = self.phore_transition.add_noise(p0_h, t_p, fixed_batch)
                if self.phore_direction_enabled:
                    p_direction = self.phore_transition.add_noise(d0, t_p, fixed_batch)
                    p_valid, log_p_valid, _ = self.phore_valid_transition.add_noise(m0.long(), t_p, fixed_batch)
            else:
                phore_batch = torch.repeat_interleave(
                    torch.arange(n_graphs, device=device),
                    torch.as_tensor(total_counts, device=device, dtype=torch.long),
                )
                phore_fix_mask = get_fragment_mask(phore_batch, fixed_batch)
                p_pos = torch.randn((len(phore_batch), 3), device=device)
                p_h = torch.randn((len(phore_batch), 10), device=device)
                p_pos[phore_fix_mask] = self.phore_transition.add_noise(p0_pos, t_p, fixed_batch)
                p_h[phore_fix_mask] = self.phore_transition.add_noise(p0_h, t_p, fixed_batch)
                if self.phore_direction_enabled:
                    p_direction = torch.randn((len(phore_batch), 3), device=device)
                    _, p_valid, log_p_valid = self.phore_valid_transition.sample_init(len(phore_batch))
                    p_direction[phore_fix_mask] = self.phore_transition.add_noise(d0, t_p, fixed_batch)
                    pv_fix, lpv_fix, _ = self.phore_valid_transition.add_noise(m0.long(), t_p, fixed_batch)
                    p_valid[phore_fix_mask] = pv_fix
                    log_p_valid[phore_fix_mask] = lpv_fix

            if clamp_phore:
                phore_input = (p0_pos, p0_h)
                if self.phore_direction_enabled:
                    direction_input = (d0, m0)
            phore_traj_pos, phore_traj_type = [p_pos + offset[phore_batch]], [p_h]
            if self.phore_direction_enabled:
                direction_traj, valid_traj = [p_direction], [p_valid]

        # # 1.1 log init
        ligand_node_traj = torch.zeros([n_steps + 1, n_nodes_all, ligand_node_h_init.shape[-1]],
                                dtype=ligand_node_h_init.dtype).to(device)
        ligand_pos_traj = torch.zeros([n_steps + 1, n_nodes_all, 3], dtype=ligand_pos_init.dtype).to(device)
        ligand_halfedge_traj = torch.zeros([n_steps + 1, n_halfedges_all, ligand_halfedge_h_init.shape[-1]],
                                    dtype=ligand_halfedge_h_init.dtype).to(device)
        ligand_node_traj[0] = ligand_node_h_init
        ligand_pos_traj[0] = ligand_pos_init + offset[ligand_batch]
        ligand_halfedge_traj[0] = ligand_halfedge_h_init

        # # 2. sample loop
        ligand_node_h_pert = ligand_node_h_init
        ligand_pos_pert = ligand_pos_init
        ligand_halfedge_h_pert = ligand_halfedge_h_init
        ligand_edge_index = torch.cat([halfedge_index, halfedge_index.flip(0)], dim=1)
        ligand_edge_batch = torch.cat([halfedge_batch, halfedge_batch], dim=0)
        resolved_phore_gui = self.default_phore_gui_strength if phore_gui_strength is None else phore_gui_strength
        for i, step in tqdm(enumerate(range(n_steps)[::-1]), total=n_steps):
            time_step = torch.full(size=(n_graphs,), fill_value=step, dtype=torch.long).to(device)

            # # 2.1 optional atomic fragment clamping (frag_diff / frag_cond) with scheduled release
            active_frag_clamp = (frag_start is not None) and (frag_release_t is None or step >= frag_release_t)
            if active_frag_clamp:
                if frag_gen_mode == 'frag_cond':
                    frag_pos_pert = frag_pos
                    log_frag_node_type = index_to_log_onehot(frag_node, self.ligand_node_types)
                    frag_node_pert = F.one_hot(log_sample_categorical(log_frag_node_type), self.ligand_node_types).float()
                    log_frag_halfedge_type = index_to_log_onehot(frag_halfedge_type, self.num_edge_types)
                    frag_halfedge_pert = F.one_hot(log_sample_categorical(log_frag_halfedge_type), self.num_edge_types).float()
                else:
                    frag_pos_pert = self.pos_transition.add_noise(frag_pos, time_step, frag_batch)
                    node_pert = self.node_transition.add_noise(frag_node, time_step, frag_batch)
                    halfedge_pert = self.edge_transition.add_noise(frag_halfedge_type, time_step, frag_halfedge_batch)
                    if self.categorical_space == 'discrete':
                        frag_node_pert, log_frag_node_type, _ = node_pert
                        frag_halfedge_pert, log_frag_halfedge_type, _ = halfedge_pert
                    else:
                        frag_node_pert, _ = node_pert
                        frag_halfedge_pert, _ = halfedge_pert
                ligand_pos_pert[frag_node_mask] = frag_pos_pert
                ligand_node_h_pert[frag_node_mask] = frag_node_pert
                ligand_halfedge_h_pert[frag_halfedge_mask] = frag_halfedge_pert
                if self.categorical_space == 'discrete':
                    log_node_type[frag_node_mask] = log_frag_node_type
                    log_halfedge_type[frag_halfedge_mask] = log_frag_halfedge_type

            ligand_edge_h_pert = torch.cat([ligand_halfedge_h_pert, ligand_halfedge_h_pert], dim=0)

            # # 2.2 optional pharmacophore clamping (full or partial) with scheduled release
            active_clamp = (phore_input is not None) and (release_t is None or step >= release_t)
            if self.phore_enabled:
                if active_clamp:
                    # constraint kept on the training distribution: anchors diffused to the current step
                    p_pos_fix = self.phore_transition.add_noise(phore_input[0], time_step, fixed_batch)
                    p_h_fix = self.phore_transition.add_noise(phore_input[1], time_step, fixed_batch)
                    if all_phore_fixed:
                        p_pos, p_h = p_pos_fix, p_h_fix
                    else:
                        p_pos = p_pos.clone(); p_pos[phore_fix_mask] = p_pos_fix
                        p_h = p_h.clone(); p_h[phore_fix_mask] = p_h_fix
                    if self.phore_direction_enabled:
                        p_dir_fix = self.phore_transition.add_noise(direction_input[0], time_step, fixed_batch)
                        p_val_fix, log_p_val_fix, _ = self.phore_valid_transition.add_noise(
                            direction_input[1].long(), time_step, fixed_batch
                        )
                        if all_phore_fixed:
                            p_direction, p_valid, log_p_valid = p_dir_fix, p_val_fix, log_p_val_fix
                        else:
                            p_direction = p_direction.clone(); p_direction[phore_fix_mask] = p_dir_fix
                            p_valid = p_valid.clone(); p_valid[phore_fix_mask] = p_val_fix
                            log_p_valid = log_p_valid.clone(); log_p_valid[phore_fix_mask] = log_p_val_fix
                phore_args = dict(phore_pos_pert=p_pos, phore_type_pert=p_h, phore_batch=phore_batch)
                if self.phore_direction_enabled:
                    phore_args.update(phore_direction_pert=p_direction, phore_valid_pert=p_valid)

            # # 2.3 inference
            cached_sub_edges = None
            if self.config.train_mode in ('ori', 'no_bond'):
                guided, cached_sub_edges = self.classifier_free(
                    protein_node, protein_pos, protein_batch,
                    ligand_node_h_pert, ligand_pos_pert, ligand_batch, 
                    ligand_edge_h_pert, ligand_edge_index, ligand_edge_batch, 
                    gui_strength, time_step, batch_lab, return_sub_edges=True,
                    phore_gui_strength=resolved_phore_gui, discrete_cfg=discrete_cfg,
                    **phore_args
                )
                pred_ligand_pos, pred_ligand_node, pred_ligand_halfedge = guided[:3]
                if self.phore_enabled:
                    pred_p_pos, pred_p_h = guided[3], guided[4]
                    if self.phore_direction_enabled:
                        pred_d, pred_valid = guided[5], guided[6]
            elif self.config.train_mode in ('no_lab', 'no_both'):
                preds = self(
                    protein_node, protein_pos, protein_batch,
                    ligand_node_h_pert, ligand_pos_pert, ligand_batch,
                    ligand_edge_h_pert, ligand_edge_index, ligand_edge_batch, 
                    time_step, batch_lab, **phore_args
                )
                pred_ligand_pos, pred_ligand_node, pred_ligand_halfedge = preds['pred_ligand_pos'], preds['pred_ligand_node'], preds['pred_ligand_halfedge']
                if self.phore_enabled:
                    pred_p_pos, pred_p_h = preds['pred_phore_pos'], preds['pred_phore_type']
                    if self.phore_direction_enabled:
                        pred_d, pred_valid = preds['pred_phore_direction'], preds['pred_phore_valid']

            if self.phore_enabled:
                p_pos = self.phore_transition.get_prev_from_recon(p_pos, pred_p_pos, time_step, phore_batch)
                p_h = self.phore_transition.get_prev_from_recon(p_h, pred_p_h, time_step, phore_batch)
                phore_traj_pos.append(p_pos + offset[phore_batch])
                phore_traj_type.append(p_h)
                if self.phore_direction_enabled:
                    p_direction = self.phore_transition.get_prev_from_recon(p_direction, pred_d, time_step, phore_batch)
                    log_p_valid = self.phore_valid_transition.q_v_posterior(F.log_softmax(pred_valid, -1), log_p_valid, time_step, phore_batch, v0_prob=True)
                    p_valid = self.phore_valid_transition.onehot_encode(log_sample_categorical(log_p_valid))
                    # Posterior for the next step must describe the sampled current state.
                    log_p_valid = index_to_log_onehot(p_valid.argmax(-1), 2)
                    direction_traj.append(p_direction)
                    valid_traj.append(p_valid)

            # # 2.4 get the t - 1 state
            ligand_pos_prev = self.pos_transition.get_prev_from_recon(
                x_t=ligand_pos_pert, x_recon=pred_ligand_pos, t=time_step, batch=ligand_batch
            )
            if self.categorical_space == 'discrete':
                d_temp = float(discrete_temp)
                if d_temp <= 0.0:
                    raise ValueError(f"discrete_temp must be positive, got {d_temp}")
                node_logits = pred_ligand_node / d_temp if d_temp != 1.0 else pred_ligand_node
                log_node_recon = F.log_softmax(node_logits, dim=-1)
                log_node_type = self.node_transition.q_v_posterior(log_node_recon, log_node_type, time_step, ligand_batch, v0_prob=True)
                ligand_node_type_prev = log_sample_categorical(log_node_type)
                ligand_node_h_prev = self.node_transition.onehot_encode(ligand_node_type_prev)
                
                edge_logits = pred_ligand_halfedge / d_temp if d_temp != 1.0 else pred_ligand_halfedge
                log_edge_recon = F.log_softmax(edge_logits, dim=-1)
                log_halfedge_type = self.edge_transition.q_v_posterior(log_edge_recon, log_halfedge_type, time_step, halfedge_batch, v0_prob=True)
                ligand_halfedge_type_prev = log_sample_categorical(log_halfedge_type)
                ligand_halfedge_h_prev = self.edge_transition.onehot_encode(ligand_halfedge_type_prev)
            else:
                ligand_node_h_prev = self.node_transition.get_prev_from_recon(
                    x_t=ligand_node_h_pert, x_recon=pred_ligand_node, t=time_step, batch=ligand_batch)
                ligand_halfedge_h_prev = self.edge_transition.get_prev_from_recon(
                    x_t=ligand_halfedge_h_pert, x_recon=pred_ligand_halfedge, t=time_step, batch=halfedge_batch)

            # # 2.5 use guidance to modify pos
            if self.config.train_mode not in ('no_bond', 'no_both'):
                if guidance is not None:
                    gui_type, gui_scale = guidance
                    if (gui_scale > 0):
                        with torch.enable_grad():
                            ligand_node_h_in = ligand_node_h_pert.detach()
                            ligand_pos_in = ligand_pos_pert.detach().requires_grad_(True)
                            reuse_sub = (
                                cached_sub_edges
                                if (cached_sub_edges is not None
                                    and getattr(bond_predictor, 'k', None) == self.k
                                    and getattr(bond_predictor, 'cutoff_mode', None) == self.cutoff_mode
                                    and getattr(bond_predictor, 'num_edge_types', None) == self.num_edge_types)
                                else None
                            )
                            pred_bondpredictor = bond_predictor(
                                protein_node, protein_pos, protein_batch,
                                ligand_node_h_in, ligand_pos_in, ligand_batch,
                                ligand_edge_index, ligand_edge_batch, time_step,
                                precomputed_sub_edges=reuse_sub)
                            delta = self.bond_guidance(gui_type, gui_scale, pred_bondpredictor, ligand_pos_in, ligand_halfedge_type_prev, log_halfedge_type)
                        ligand_pos_prev = ligand_pos_prev + delta

            # # 2.6 log update
            ligand_node_traj[i+1] = ligand_node_h_prev
            ligand_pos_traj[i+1] = ligand_pos_prev + offset[ligand_batch]
            ligand_halfedge_traj[i+1] = ligand_halfedge_h_prev

            # # 2.7 update t-1
            ligand_pos_pert = ligand_pos_prev
            ligand_node_h_pert = ligand_node_h_prev
            ligand_halfedge_h_pert = ligand_halfedge_h_prev

        pred_ligand_pos = pred_ligand_pos + offset[ligand_batch] 
        # # 3. get the final positions
        result = {
            'pred': [pred_ligand_node, pred_ligand_pos, pred_ligand_halfedge],
            'traj': [ligand_node_traj, ligand_pos_traj, ligand_halfedge_traj]
        }

        if self.phore_enabled:
            result['phore'] = dict(pos=pred_p_pos + offset[phore_batch], type=(pred_p_h * 4).argmax(-1),
                                   feature=pred_p_h, batch=phore_batch,
                                   pos_traj=torch.stack(phore_traj_pos), type_traj=torch.stack(phore_traj_type))
            if self.phore_direction_enabled:
                valid = pred_valid.argmax(-1).bool() & (pred_d.norm(dim=-1) > 1e-8)
                direction = F.normalize(pred_d, dim=-1, eps=1e-8) * valid[:, None]
                result['phore'].update(direction=direction, has_direction=valid,
                                       direction_raw=pred_d, direction_logits=pred_valid,
                                       direction_traj=torch.stack(direction_traj), validity_traj=torch.stack(valid_traj))
            if phore_fix_mask is not None:
                result['phore']['fix_mask'] = phore_fix_mask
            if phore_input is not None and release_t is None:
                # frozen constraint: report anchored inputs directly, keep network's last estimate separately
                pred_pos_all = result['phore']['pos']
                pred_type_all = result['phore']['type']
                if all_phore_fixed:
                    result['phore'].update(
                        pred_pos=pred_pos_all, pred_type=pred_type_all,
                        pos=phore_input[0] + offset[fixed_batch],
                        type=(phore_input[1] * 4).argmax(-1), feature=phore_input[1],
                    )
                    if self.phore_direction_enabled:
                        result['phore'].update(
                            pred_direction=result['phore']['direction'],
                            pred_has_direction=result['phore']['has_direction'],
                            direction=direction_input[0], has_direction=direction_input[1],
                        )
                else:
                    out_pos = pred_pos_all.clone()
                    out_pos[phore_fix_mask] = phore_input[0] + offset[fixed_batch]
                    out_type = pred_type_all.clone()
                    out_type[phore_fix_mask] = (phore_input[1] * 4).argmax(-1)
                    out_feat = result['phore']['feature'].clone()
                    out_feat[phore_fix_mask] = phore_input[1]
                    result['phore'].update(
                        pred_pos=pred_pos_all, pred_type=pred_type_all,
                        pos=out_pos, type=out_type, feature=out_feat,
                    )
                    if self.phore_direction_enabled:
                        pred_dir_all = result['phore']['direction']
                        pred_valid_all = result['phore']['has_direction']
                        out_dir = pred_dir_all.clone()
                        out_dir[phore_fix_mask] = direction_input[0]
                        out_valid = pred_valid_all.clone()
                        out_valid[phore_fix_mask] = direction_input[1]
                        result['phore'].update(
                            pred_direction=pred_dir_all, pred_has_direction=pred_valid_all,
                            direction=out_dir, has_direction=out_valid,
                        )
        return result

    @torch.no_grad()
    def sample_frag(
        self, n_graphs, 
        protein_node, protein_pos, protein_batch, 
        frag_node, frag_pos, frag_batch,
        frag_halfedge_type, frag_halfedge_index, frag_halfedge_batch,
        ligand_batch, halfedge_index, halfedge_batch, 
        batch_lab=None, gui_strength=None, 
        bond_predictor=None, guidance=None, gen_mode='frag_diff',
        phore_counts=None, phore_start=None, t_start=None,
        frag_release_t=None,
        phore_gui_strength=None, discrete_cfg=None, discrete_temp=1.0
    ):
        """Fragment-anchored dual-scale sampling wrapper delegating to unified DiffGui.sample."""
        frag_start = dict(
            frag_node=frag_node,
            frag_pos=frag_pos,
            frag_batch=frag_batch,
            frag_halfedge_type=frag_halfedge_type,
            frag_halfedge_index=frag_halfedge_index,
            frag_halfedge_batch=frag_halfedge_batch,
            gen_mode=gen_mode,
            release_t=frag_release_t,
            t_start=t_start,
        )
        return self.sample(
            n_graphs=n_graphs,
            protein_node=protein_node,
            protein_pos=protein_pos,
            protein_batch=protein_batch,
            ligand_batch=ligand_batch,
            halfedge_index=halfedge_index,
            halfedge_batch=halfedge_batch,
            batch_lab=batch_lab,
            gui_strength=gui_strength,
            bond_predictor=bond_predictor,
            guidance=guidance,
            phore_counts=phore_counts,
            phore_start=phore_start,
            frag_start=frag_start,
            phore_gui_strength=phore_gui_strength,
            discrete_cfg=discrete_cfg,
            discrete_temp=discrete_temp,
        )

    def bond_guidance(self, gui_type, gui_scale, pred_bondpredictor, ligand_pos_in, halfedge_type_prev, log_halfedge_type):
        if gui_type == 'entropy':
            prob_halfedge = torch.softmax(pred_bondpredictor, dim=-1)
            entropy = - torch.sum(prob_halfedge * torch.log(prob_halfedge + 1e-12), dim=-1)
            entropy = entropy.log().sum()
            delta = - torch.autograd.grad(entropy, ligand_pos_in)[0] * gui_scale
        elif gui_type == 'uncertainty':
            uncertainty = torch.sigmoid( -torch.logsumexp(pred_bondpredictor, dim=-1))
            uncertainty = uncertainty.log().sum()
            delta = - torch.autograd.grad(uncertainty, ligand_pos_in)[0] * gui_scale
        elif gui_type == 'uncertainty_bond':  # only for the predicted real bond (not no bond)
            prob = torch.softmax(pred_bondpredictor, dim=-1)
            uncertainty = torch.sigmoid( -torch.logsumexp(pred_bondpredictor, dim=-1))
            uncertainty = uncertainty.log()
            uncertainty = (uncertainty * prob[:, 1:].detach().sum(dim=-1)).sum()
            delta = - torch.autograd.grad(uncertainty, ligand_pos_in)[0] * gui_scale
        elif gui_type == 'entropy_bond':
            prob_halfedge = torch.softmax(pred_bondpredictor, dim=-1)
            entropy = - torch.sum(prob_halfedge * torch.log(prob_halfedge + 1e-12), dim=-1)
            entropy = entropy.log()
            entropy = (entropy * prob_halfedge[:, 1:].detach().sum(dim=-1)).sum()
            delta = - torch.autograd.grad(entropy, ligand_pos_in)[0] * gui_scale
        elif gui_type == 'logit_bond':
            ind_real_bond = ((halfedge_type_prev >= 1) & (halfedge_type_prev <= 4))
            idx_real_bond = ind_real_bond.nonzero().squeeze(-1)
            pred_real_bond = pred_bondpredictor[idx_real_bond, halfedge_type_prev[idx_real_bond]]
            pred = pred_real_bond.sum()
            delta = + torch.autograd.grad(pred, ligand_pos_in)[0] * gui_scale
        elif gui_type == 'logit':
            ind_bond_notmask = (halfedge_type_prev <= 4)
            idx_real_bond = ind_bond_notmask.nonzero().squeeze(-1)
            pred_real_bond = pred_bondpredictor[idx_real_bond, halfedge_type_prev[idx_real_bond]]
            pred = pred_real_bond.sum()
            delta = + torch.autograd.grad(pred, ligand_pos_in)[0] * gui_scale
        elif gui_type == 'crossent':
            prob_halfedge_type = log_halfedge_type.exp()[:, :-1]  # the last one is masked bond (not used in predictor)
            entropy = F.cross_entropy(pred_bondpredictor, prob_halfedge_type, reduction='none')
            entropy = entropy.log().sum()
            delta = - torch.autograd.grad(entropy, ligand_pos_in)[0] * gui_scale
        elif gui_type == 'crossent_bond':
            prob_halfedge_type = log_halfedge_type.exp()[:, 1:-1]  # the last one is masked bond. first one is no bond
            entropy = F.cross_entropy(pred_bondpredictor[:, 1:], prob_halfedge_type, reduction='none')
            entropy = entropy.log().sum()
            delta = - torch.autograd.grad(entropy, ligand_pos_in)[0] * gui_scale
        else:
            raise NotImplementedError(f'Guidance type {gui_type} is not implemented')
        
        return delta

