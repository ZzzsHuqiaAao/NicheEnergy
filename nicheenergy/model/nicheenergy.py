"""AnnData interface for intrinsic and niche-state representation learning."""

import logging
import warnings
from functools import partial
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import math
import torch
from sklearn.neighbors import kneighbors_graph
from torch_geometric.utils import from_scipy_sparse_matrix
from scipy.spatial import Delaunay
import pytorch_lightning as pl
import torch.optim as optim
from scvi import settings
from tqdm import tqdm
import torch.nn.functional as F
from torch.nn.utils import clip_grad_value_
from scipy.sparse import coo_matrix, csr_matrix


from anndata import AnnData
from scvi import REGISTRY_KEYS
from scvi.data import AnnDataManager
from scvi.data.fields import (
    CategoricalJointObsField,
    CategoricalObsField,
    LayerField,
    NumericalJointObsField,
    NumericalObsField,
)
from scvi.dataloaders import AnnDataLoader
from scvi.dataloaders._anntorchdataset import AnnTorchDataset
from scvi.model._utils import (
    _get_batch_code_from_category,
    _init_library_size,
    scrna_raw_counts_properties,
)
from scvi.model.base import BaseModelClass
from scvi.model.base._utils import _de_core
from scvi.utils import setup_anndata_dsp
from scvi.train import TrainingPlan, TrainRunner
from scvi.dataloaders import DataSplitter
from scvi.model._utils import parse_use_gpu_arg
from scvi.dataloaders._data_splitting import validate_data_split


from nicheenergy.module.nicheenergy import NicheEnergyModule

logger = logging.getLogger(__name__)
Number = Union[int, float]


class NicheEnergy(BaseModelClass):
    """
        Learn intrinsic and niche states within a variational autoencoder.

        Disentangled representation learning and state-modulated Dirichlet energy
        support label-free spatial niche identification.

        Parameters
        ----------
        adata : AnnData
                AnnData object that has been registered via `NicheEnergy.setup_anndata`.
        n_batch : int, default: 0
                Number of batches.
        n_hidden : int, default: 128
                Number of nodes per hidden layer.
        n_intrinsic : int, default: 20
                Dimensionality of the intrinsic state z.
        n_spatial : int, default: 20 
                Dimensionality of the niche state s.
        n_layers : int, default: 1
                Number of decoder layers. 
        dropout_rate : float, default: 0
                Dropout rate for neural networks.
        use_observed_lib_size : bool, default: True
                Use observed library size for RNA as scaling factor in mean of conditional distribution.
        lam_mi : float, default: 3000
                Coefficient of the independence regularization term. When using the mmd option, 
                the default coefficient is 3000. When using the mi option,
                the value of 5 is recommended.
        reg_to_use : str, default: 'mmd'
                The regularization method to use. Either 'mmd' (Maximal Mean Discrepancy) or 'mi' (Closed-form mutual information).
        dis_to_use : str, default: 'zinb'
                Observation model used for reconstruction loss.
                Supported options are: 'zinb', 'nb', 'poisson', 'normal',
                'normal_feature_scale', 'student_t', and 'mixture_nb'. 
                'normal_feature_scale' and 'student_t' are continuous
                likelihoods with a learned or fixed scale for each feature.
        continuous_scale_init : float, default: 1.0
                Initial per-feature scale for ``normal_feature_scale`` and
                ``student_t``. A value of 1 is appropriate for standardized
                continuous protein intensities.
        student_t_df : float, default: 4.0
                Degrees of freedom for the Student-t observation model.
        continuous_scale_mode : str, default: 'learned'
                Whether the per-feature continuous scale is optimized
                (``'learned'``) or held at ``continuous_scale_init``
                (``'fixed'``). Only used by ``normal_feature_scale`` and
                ``student_t``. The learned default preserves earlier behavior.
        var_eps : float, default: 1e-4
                Minimal variance for the variational posteriors.
        kl_weight : float, default: 0.5
                The KL divergence coefficient for the intrinsic state z.
        kl_s_weight : float, default: 0.01
                The KL divergence coefficient for the niche state s.
        attention_heads : int, default: 1
                The number of attention heads.
    """

    def __init__(
        self,
        adata: AnnData,
        n_batch: int = 0,
        n_hidden: int = 128,
        n_intrinsic: int = 20,
        n_spatial: int = 20,
        n_layers: int = 1,
        dropout_rate: float = 0,
        use_observed_lib_size: bool = True,
        lam_mi: float = 3000,
        reg_to_use: str = 'mmd',
        dis_to_use: str = 'zinb',
        var_eps: float = 1e-4,
        kl_weight: float = 0.5,
        kl_s_weight: float = 0.01,
        attention_heads: int = 1,
        spatial_encoder_type: str = "xattn",
        distance_aware: bool = True,
        distance_emb_dim: int = 16,
        return_attention: bool = False,
        var_mode: str = "mlp",
        dirichlet_weight: float = 3.0,
        dirichlet_on: str = "mean",
        dirichlet_mode: str = "intrinsic_aware",
        dirichlet_dist_alpha: float = 1.0,
        dirichlet_dist_beta: float = 0.3,
        smoothness_weight: Optional[float] = None,
        smoothness_on: Optional[str] = None,
        smoothness_mode: Optional[str] = None,
        smoothness_dist_alpha: Optional[float] = None,
        smoothness_dist_beta: Optional[float] = None,
        smoothness_sim_kernel: Optional[str] = None,
        smoothness_detach_z: Optional[bool] = None,
        use_z_adversarial: bool = True,
        adv_hidden_dim: int = 32,
        adv_dropout: float = 0.1,
        adv_on: str = "sample",
        continuous_scale_init: float = 1.0,
        student_t_df: float = 4.0,
        continuous_scale_mode: str = "learned",
    ) -> None:
        super(NicheEnergy, self).__init__(adata)

        n_cats_per_cov = (
            self.adata_manager.get_state_registry(
                REGISTRY_KEYS.CAT_COVS_KEY
            ).n_cats_per_key
            if REGISTRY_KEYS.CAT_COVS_KEY in self.adata_manager.data_registry
            else None
        )
        n_batch = self.summary_stats.n_batch
        use_size_factor_key = (
            REGISTRY_KEYS.SIZE_FACTOR_KEY in self.adata_manager.data_registry
        )
        library_log_means, library_log_vars = None, None
        if not use_size_factor_key:
            library_log_means, library_log_vars = _init_library_size(
                self.adata_manager, n_batch
            )

        self.module = NicheEnergyModule(
            n_input=self.summary_stats["n_vars"],
            n_batch=n_batch,
            n_hidden=n_hidden,
            n_output=n_intrinsic,
            n_spatial=n_spatial,
            n_layers=n_layers,
            dropout_rate=dropout_rate,
            use_observed_lib_size=use_observed_lib_size,
            library_log_means=library_log_means,
            library_log_vars=library_log_vars,
            lam_mi=lam_mi,
            reg_to_use=reg_to_use,
            dis_to_use=dis_to_use,
            continuous_scale_mode=continuous_scale_mode,
            continuous_scale_init=continuous_scale_init,
            student_t_df=student_t_df,
            var_eps=var_eps,
            kl_weight=kl_weight,
            kl_s_weight=kl_s_weight,
            heads=attention_heads,
            spatial_encoder_type=spatial_encoder_type,
            distance_aware=distance_aware,
            distance_emb_dim=distance_emb_dim,
            return_attention=return_attention,
            var_mode=var_mode,
            dirichlet_weight=dirichlet_weight,
            dirichlet_on=dirichlet_on,
            dirichlet_mode=dirichlet_mode,
            dirichlet_dist_alpha=dirichlet_dist_alpha,
            dirichlet_dist_beta=dirichlet_dist_beta,
            smoothness_weight=smoothness_weight,
            smoothness_on=smoothness_on,
            smoothness_mode=smoothness_mode,
            smoothness_dist_alpha=smoothness_dist_alpha,
            smoothness_dist_beta=smoothness_dist_beta,
            smoothness_sim_kernel=smoothness_sim_kernel,
            smoothness_detach_z=smoothness_detach_z,
            use_z_adversarial=use_z_adversarial,
            adv_hidden_dim=adv_hidden_dim,
            adv_dropout=adv_dropout,
            adv_on=adv_on,
        )
        self._model_summary_string = "NicheEnergy"
        # Necessary line to get params to be used for saving and loading.
        self.init_params_ = self._get_init_params(locals())
        logger.info("The model has been initialized")

    #--------------------------------------------------
    # Preprocessing: setup_anndata, extract_edge_index
    #--------------------------------------------------

    @classmethod
    @setup_anndata_dsp.dedent
    def setup_anndata(
        cls,
        adata: AnnData,
        layer: Optional[str] = None,
        batch_key: Optional[str] = None,
        labels_key: Optional[str] = None,
        size_factor_key: Optional[str] = None,
        categorical_covariate_keys: Optional[List[str]] = None,
        continuous_covariate_keys: Optional[List[str]] = None,
        is_count_data: bool = True,
        **kwargs,
    ):
        """
        Set up AnnData instance for NicheEnergy model. A standard function to call in scvi-tools pipeline.

        Parameters
        ----------
        adata : AnnData
                AnnData object containing raw counts. Rows represent cells, columns represent features.
        layer : str, optional
                If not None, uses this as the key in adata.layers for raw count data.
        batch_key : str, optional
                Key in `adata.obs` for batch information. Categories will automatically be converted 
                into integer categories and saved to `adata.obs["_scvi_batch"]`. If None, assign 
                the same batch to all the data.
        labels_key : str, optional
                Key in `adata.obs` for label information. Categories will automatically be converted
                into integer categories and saved to `adata.obs["_scvi_labels"]`. If None, assign
                the same label to all the data.
        size_factor_key : str, optional
                Key in `adata.obs` for size factor information. 
        categorical_covariate_keys : List[str], optional
                Keys in `adata.obs` corresponding to categorical data. Not used in NicheEnergy.
        continuous_covariate_keys : List[str], optional
                Keys in `adata.obs` corresponding to continuous data. Not used in NicheEnergy.
        """
        setup_method_args = cls._get_setup_method_args(**locals())
        anndata_fields = [
            LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=is_count_data),
            CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, labels_key),
            NumericalObsField(
                REGISTRY_KEYS.SIZE_FACTOR_KEY, size_factor_key, required=False
            ),
            CategoricalJointObsField(
                REGISTRY_KEYS.CAT_COVS_KEY, categorical_covariate_keys
            ),
            NumericalJointObsField(
                REGISTRY_KEYS.CONT_COVS_KEY, continuous_covariate_keys
            ),
        ]
        adata_manager = AnnDataManager(
            fields=anndata_fields, setup_method_args=setup_method_args
        )
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)

    @staticmethod
    def extract_edge_index(
        adata: AnnData,
        batch_key: Optional[str] = None,
        spatial_key: Optional[str] = 'spatial',
        method: str = 'knn',
        n_neighbors: int = 40,
        knn_edge_orientation: str = 'legacy_focal_to_neighbor',
        ):
        """
        Define edge_index for NicheEnergy model training.

        Parameters
        ----------
        adata : AnnData
                AnnData object.
        batch_key : str, optional
                Key in `adata.obs` for batch information. If batch_key is none,
                assume the adata is from the same batch. Otherwise, we create edge_index
                based on each batch and concatenate them.
        spatial_key : str, optional, default: 'spatial'
                Key in `adata.obsm` for spatial location.
        method : str, default: 'knn'
                Method for establishing the graph proximity relationship between
                cells. Two available methods are: knn and Delaunay. Knn is used as default
                due to its flexible neighbor number selection.
        n_neighbors : int, default: 40
                The number of n_neighbors of knn graph. Not used if the graph
                is based on Delaunay triangulation.
        knn_edge_orientation : str, default: 'legacy_focal_to_neighbor'
                Edge-direction convention when converting the scikit-learn KNN
                adjacency matrix to PyG ``edge_index``.
                ``'legacy_focal_to_neighbor'`` exports ``[focal cell, selected neighbor]``
                directly from ``kneighbors_graph``; ``'neighbor_to_focal'`` flips
                the row order to ``[selected neighbor, focal cell]``.

        Returns
        -------
        edge_index : torch.Tensor
                The edge index tensor containing the graph structure.
        """
        valid_orientations = {
            'legacy_focal_to_neighbor',
            'neighbor_to_focal',
        }
        if knn_edge_orientation not in valid_orientations:
            raise ValueError(
                "knn_edge_orientation must be one of "
                f"{sorted(valid_orientations)}, got {knn_edge_orientation!r}."
            )

        def orient_knn_edges(edge_index):
            # sklearn.neighbors.kneighbors_graph stores A[focal, neighbour].
            # PyG/DACA consumes edge_index[0]=sender, edge_index[1]=receiver.
            # Flipping the two rows therefore makes every selected neighbour
            # send to the focal cell without changing edge-column order.
            if knn_edge_orientation == 'neighbor_to_focal':
                return edge_index.flip(0).contiguous()
            return edge_index

        def delaunay_edge_index(coords_array):
            coords_np = np.asarray(coords_array)
            order = np.lexsort((coords_np[:, 1], coords_np[:, 0]))
            tri = Delaunay(coords_np[order])
            undirected = set()
            for triangle in tri.simplices:
                for k_idx in range(3):
                    u = int(order[triangle[k_idx]])
                    v = int(order[triangle[(k_idx + 1) % 3]])
                    if u != v:
                        undirected.add((u, v) if u < v else (v, u))
            directed = sorted([(u, v) for u, v in undirected] + [(v, u) for u, v in undirected])
            if not directed:
                return torch.empty((2, 0), dtype=torch.long)
            return torch.tensor(directed, dtype=torch.long).t().contiguous()

        if batch_key is not None:
            j = 0
            batch_values = adata.obs[batch_key]
            for i in batch_values.unique():
                batch_mask = (batch_values == i).to_numpy()
                adata_tmp = adata[batch_mask].copy()
                label = torch.where(torch.as_tensor(batch_mask))[0]
                if method == 'knn':
                    A = kneighbors_graph(adata_tmp.obsm[spatial_key],n_neighbors = n_neighbors)
                    edge_index_tmp, edge_weight = from_scipy_sparse_matrix(A)
                    edge_index_tmp = orient_knn_edges(edge_index_tmp)
                else:
                    edge_index_tmp = delaunay_edge_index(adata_tmp.obsm[spatial_key])
                edge_index_tmp = label[edge_index_tmp]
                if j == 0:
                    edge_index = edge_index_tmp
                    j = 1
                else:
                    edge_index = torch.cat((edge_index,edge_index_tmp),1)
        else:
            if method == 'knn':
                A = kneighbors_graph(adata.obsm[spatial_key],n_neighbors = n_neighbors)
                edge_index, edge_weight = from_scipy_sparse_matrix(A)
                edge_index = orient_knn_edges(edge_index)
            else:
                edge_index = delaunay_edge_index(adata.obsm[spatial_key])

        return edge_index

    @staticmethod
    def extract_edge_index_and_distance(
        adata: AnnData,
        batch_key: Optional[str] = None,
        spatial_key: Optional[str] = 'spatial',
        method: str = 'knn',
        n_neighbors: int = 40,
        knn_edge_orientation: str = 'legacy_focal_to_neighbor',
    ):
        """
        Define edge_index and edge_distance for distance-aware spatial encoder.

        Returns
        -------
        edge_index : torch.Tensor
            Graph connectivity in PyG format.
        edge_distance : torch.Tensor
            Euclidean distance for each edge in edge_index.
        """
        edge_index = NicheEnergy.extract_edge_index(
            adata=adata,
            batch_key=batch_key,
            spatial_key=spatial_key,
            method=method,
            n_neighbors=n_neighbors,
            knn_edge_orientation=knn_edge_orientation,
        )

        coords = torch.tensor(adata.obsm[spatial_key], dtype=torch.float32)
        sender = edge_index[0]
        receiver = edge_index[1]
        edge_distance = torch.norm(coords[sender] - coords[receiver], dim=1)

        return edge_index, edge_distance

    #------------------------------------------------------------------------
    # Post-Training / Inference: get_latent_representation, get_attention_dict
    #------------------------------------------------------------------------

    @torch.no_grad()
    def get_latent_representation(
        self,
        edge_index,
        adata: Optional[AnnData] = None,
        indices: Optional[Sequence[int]] = None,
        give_mean: bool = True,
        batch_size: Optional[int] = None,
        representation_kind: str = "all",
    ) -> np.ndarray:
        """
        Return the latent representation for each cell.

        Parameters
        ----------
        adata : AnnData, optional
                AnnData object with equivalent structure to initial AnnData. If `None`,
                defaults to the AnnData object used to initialize the model.
        indices : Sequence[int], optional
                Indices of cells in `adata` to return after full-graph spatial inference.
                If `None`, all cells are returned.
        give_mean : bool, default: True
                Give mean of distribution or sample from it.
        batch_size : int, optional
                Must be `None`. Spatial cross-attention operates across the full spatial graph.
        representation_kind : str, default: "all"
                "intrinsic" returns intrinsic states z; "interaction" returns niche
                states s; "all" returns their concatenation.

        Returns
        -------
        np.ndarray
                A numpy array with shape `(n_cells, n_latent)` (or `(len(indices), n_latent)`).
        """
        available_representation_kinds = ["intrinsic", "interaction", "all"]
        if representation_kind not in available_representation_kinds:
            raise ValueError(
                f"representation_kind = {representation_kind!r} is not one of "
                f"{available_representation_kinds}"
            )
        if batch_size is not None:
            raise ValueError(
                "batch_size is not supported for full-graph spatial inference; "
                "leave batch_size=None."
            )

        adata = self._validate_anndata(adata)
        adata_manager = self.get_anndata_manager(adata, required=True)
        n_obs = adata.n_obs
        edge_tensor = edge_index[0] if isinstance(edge_index, tuple) else edge_index
        if edge_tensor.numel() > 0 and (int(edge_tensor.min()) < 0 or int(edge_tensor.max()) >= n_obs):
            raise ValueError(
                f"edge_index contains node indices outside [0, {n_obs - 1}] for adata with n_obs={n_obs}."
            )

        data = AnnTorchDataset(adata_manager)
        data = data[np.arange(n_obs)]
        device = next(self.module.base_encoder.parameters()).device
        for key, value in data.items():
            data[key] = torch.Tensor(value).to(device)
        outputs = self.module.inference(data,edge_index,eval_mode=True)
        if representation_kind == "intrinsic":
            latent_m = outputs["q_m"]
            latent_sample = outputs["z"]
        elif representation_kind == "interaction":
            latent_m = outputs["qgat_m"]
            latent_sample = outputs["z_gat"]
        elif representation_kind == "all":
            latent_m = outputs["qall_m"]
            latent_sample = outputs["z_all"]

        if give_mean:
            latent_sample = latent_m

        out = latent_sample.detach().cpu().numpy()
        if indices is not None:
            out = out[indices]
        return out
    

    @torch.no_grad()
    def get_attention_dict(self, edge_index):
        """
        Return attention dictionary for distance-aware cross-attention model.
        Works for spatial_encoder_type='xattn'.

        Returns
        -------
        dict
            Contains:
            - edge_index
            - attn_scores
            - attn_weights
            - distance_bias
            - edge_distance
        """
        data = AnnTorchDataset(self.adata_manager)
        data = data[np.arange(data.get_data("X").shape[0])]
        device = next(self.module.base_encoder.parameters()).device

        for key, value in data.items():
            data[key] = torch.Tensor(value).to(device)

        outputs = self.module.inference(data, edge_index, eval_mode=True)
        attn_dict = outputs.get("attention_dict", None)

        if attn_dict is None:
            raise ValueError(
                "No attention_dict found. Make sure spatial_encoder_type='xattn' "
                "and return_attention=True when initializing the model."
            )

        out = {}
        for k, v in attn_dict.items():
            if torch.is_tensor(v):
                out[k] = v.detach().cpu()
            else:
                out[k] = v
        return out

    #------------------------
    # Main Training Function
    #------------------------

    def train(
        self,
        edge_index: torch.Tensor,
        max_epochs: Optional[int] = 100,
        use_gpu: Optional[Union[str, int, bool]] = None,
        train_size: float = 0.9,
        batch_size: Optional[int] = 512,
        anneal_epochs: int = 50,
        mae_epochs: int = 0,
        validation_size: Optional[float] = None,
        lr=1e-3,
        weight_decay=1e-4,
        device=None,
        adv_weight: float = 10.0,
        adv_lr: float = 1e-3,
        adversarial_step: int = 1,
    ) -> None:
        """
        Fit the model on expression and spatial graph inputs; return training and validation losses.
        """
        if max_epochs is None:
            n_cells = self.adata_manager.adata.n_obs
            max_epochs = np.min([round((20000 / n_cells) * 400), 400])

        n_cells = self.adata_manager.adata.n_obs

        if validation_size is None:
            if n_cells <= 15000:
                validation_size = 1 - train_size
            else:
                validation_size = min(1500 / n_cells, 1 - train_size)

        n_train, n_val = validate_data_split(
            self.adata_manager.adata.n_obs,
            train_size,
            validation_size,
        )

        random_state = np.random.RandomState(seed=settings.seed)
        indices = np.arange(self.adata_manager.adata.n_obs)
        random_state.shuffle(indices)
        train_mask = indices[:n_train]
        val_mask = indices[n_train:(n_val + n_train)]
        test_mask = indices[(n_val + n_train):]

        if device is None:
            if use_gpu and torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")

        self.module = self.module.to(device)

        if isinstance(edge_index, tuple):
            edge_index = tuple(e.to(device) for e in edge_index)
        else:
            edge_index = edge_index.to(device)

        data = AnnTorchDataset(self.adata_manager)
        data = data[np.arange(data.get_data('X').shape[0])]
        for key, value in data.items():
            data[key] = torch.Tensor(value).to(device)

        use_adv = bool(
            getattr(self.module, "use_z_adversarial", False)
            and adv_weight > 0
            and getattr(self.module, "classifier_z", None) is not None
        )

        if use_adv:
            classifier_params = list(self.module.classifier_z.parameters())
            classifier_param_ids = set(id(p) for p in classifier_params)

            main_params = [
                p for p in self.module.parameters()
                if id(p) not in classifier_param_ids
            ]

            optimizer = optim.Adam(
                main_params,
                lr=lr,
                weight_decay=weight_decay,
            )
            optimizer_discriminator = optim.Adam(
                classifier_params,
                lr=adv_lr,
                weight_decay=weight_decay,
            )

            print(
                f"Using z-only adversarial batch loss: "
                f"adv_weight={adv_weight}, adv_lr={adv_lr}, "
                f"adversarial_step={adversarial_step}, adv_on={self.module.adv_on}",
                flush=True,
            )
        else:
            optimizer = optim.Adam(
                self.module.parameters(),
                lr=lr,
                weight_decay=weight_decay,
            )
            optimizer_discriminator = None

            if adv_weight > 0:
                print(
                    "adv_weight > 0 was provided, but z adversarial is disabled. "
                    "Check use_z_adversarial=True and n_batch > 1.",
                    flush=True,
                )
        train_loss = []
        val_loss = []
        pbar = tqdm(range(1, max_epochs + 1))

        if batch_size is not None:
            batch_indices = [
                train_mask[i:i + batch_size]
                for i in range(0, train_mask.shape[0], batch_size)
            ]
            train_loader = {}
            for i, batch_index in enumerate(batch_indices):
                data_masked = {}
                for key, value in data.items():
                    if value is None:
                        data_masked[key] = None
                    else:
                        data_masked[key] = value[batch_index]
                train_loader[i] = data_masked
        else:
            data_masked = {}
            for key, value in data.items():
                if value is None:
                    data_masked[key] = None
                else:
                    data_masked[key] = value[train_mask]
            train_loader = data_masked

        val_loader = {}
        for key, value in data.items():
            if value is None:
                val_loader[key] = None
            else:
                val_loader[key] = value[val_mask]

        for epoch in pbar:
            weight = min(1.0, epoch / anneal_epochs)
            if epoch < mae_epochs:
                eval_mode = False
            else:
                eval_mode = True

            train_loss.append(
                _train(
                    self.module,
                    data,
                    edge_index,
                    train_mask,
                    train_loader,
                    optimizer,
                    batch_size,
                    weight,
                    eval_mode,
                    optimizer_discriminator=optimizer_discriminator,
                    adv_weight=adv_weight if use_adv else 0.0,
                    adversarial_step=adversarial_step,
                )
            )
            val_loss.append(
                _eval(
                    self.module,
                    data,
                    edge_index,
                    val_mask,
                    val_loader,
                    weight,
                )
            )

            pbar.set_description(f"Epoch {epoch}/{max_epochs}")
            pbar.set_postfix(
                train_loss=train_loss[epoch - 1],
                val_loss=val_loss[epoch - 1].numpy(),
            )

        return train_loss, val_loss

#------------------------------
# Helper Methods: _train, _eval
#------------------------------

def _subset_edge_index(edge_index, node_idx):
    """
    Subset a global edge_index (or (edge_index, edge_distance)) to the given node_idx,
    and relabel node ids to local batch indices [0, ..., len(node_idx)-1].
    """
    if isinstance(edge_index, tuple):
        edge_index_tensor, edge_distance = edge_index
    else:
        edge_index_tensor = edge_index
        edge_distance = None

    device = edge_index_tensor.device
    node_idx = torch.as_tensor(node_idx, device=device, dtype=torch.long)

    # global -> local mapping
    max_index = int(max(edge_index_tensor.max().item(), node_idx.max().item())) + 1
    mapping = torch.full((max_index,), -1, device=device, dtype=torch.long)
    mapping[node_idx] = torch.arange(node_idx.shape[0], device=device)

    src_global = edge_index_tensor[0]
    dst_global = edge_index_tensor[1]

    edge_mask = (mapping[src_global] >= 0) & (mapping[dst_global] >= 0)

    src_local = mapping[src_global[edge_mask]]
    dst_local = mapping[dst_global[edge_mask]]
    sub_edge_index = torch.stack([src_local, dst_local], dim=0)

    if edge_distance is not None:
        sub_edge_distance = edge_distance[edge_mask]
        return sub_edge_index, sub_edge_distance
    else:
        return sub_edge_index
      
      
def _train(
    model,
    data,
    edge_index,
    mask,
    train_loader,
    optimizer,
    batch_size,
    weight,
    eval_mode,
    optimizer_discriminator=None,
    adv_weight: float = 0.0,
    adversarial_step: int = 1,
):
    """
    Helper function for training. Has full-batch and mini-batch modes.

    If z adversarial is enabled:
      1. update discriminator to predict batch from sampled z;
      2. update main model with negative classifier loss to fool discriminator.
    """
    train_loss = []
    model.train()

    use_adv = bool(
        getattr(model, "use_z_adversarial", False)
        and adv_weight > 0
        and optimizer_discriminator is not None
        and getattr(model, "classifier_z", None) is not None
    )
    
    def _set_classifier_requires_grad(flag: bool):
        if use_adv:
            for p in model.classifier_z.parameters():
                p.requires_grad_(flag)
    
    def _update_discriminator(latent_dict_masked, data_masked):
        """
        Train z batch classifier only.
        Encoder outputs are detached, so only classifier_z is updated.
        """
        if not use_adv:
            return None

        _set_classifier_requires_grad(True)

        loss_disc_value = None
        for _ in range(adversarial_step):
            z_for_adv = model.get_z_for_adversarial(latent_dict_masked).detach()
            batch_index = data_masked[REGISTRY_KEYS.BATCH_KEY]

            loss_disc = model.classifier_loss_z(z_for_adv, batch_index) * adv_weight

            optimizer_discriminator.zero_grad()
            loss_disc.backward()
            optimizer_discriminator.step()

            loss_disc_value = loss_disc.detach()

        return loss_disc_value

    if batch_size is None:
        latent_dict = model.inference(data, edge_index, eval_mode=eval_mode)
        
        latent_dict_masked = {}
        for key, value in latent_dict.items():
            if value is None:
                latent_dict_masked[key] = None
            elif torch.is_tensor(value):
                latent_dict_masked[key] = value[mask]
            else:
                latent_dict_masked[key] = value

        # --------------------------------------------------
        # 1. Train discriminator on detached z
        # --------------------------------------------------
        if use_adv:
            _update_discriminator(latent_dict_masked, train_loader)

        optimizer.zero_grad()
        # --------------------------------------------------
        # 2. Train main model; adversarial term has negative sign inside model.loss
        # --------------------------------------------------
        decoder_dict = model.generative(latent_dict_masked)
        train_edge_index = _subset_edge_index(edge_index, mask)

        if use_adv:
            _set_classifier_requires_grad(False)

        lossrecorder = model.loss(
            train_loader,
            latent_dict_masked,
            decoder_dict,
            weight,
            edge_index=train_edge_index,
            adversarial_weight=adv_weight if use_adv else 0.0,
        )

        loss = lossrecorder.loss
        loss.backward()
        optimizer.step()

        if use_adv:
            _set_classifier_requires_grad(True)
            optimizer_discriminator.zero_grad(set_to_none=True)

        train_loss.append(loss.detach().cpu())

    else:
        batch_indices = [
            mask[i:i + batch_size]
            for i in range(0, mask.shape[0], batch_size)
        ]

        for i, batch_index in enumerate(batch_indices):
            latent_dict = model.inference(data, edge_index, eval_mode=eval_mode)

            latent_dict_masked = {}
            for key, value in latent_dict.items():
                if value is None:
                    latent_dict_masked[key] = None
                elif torch.is_tensor(value):
                    latent_dict_masked[key] = value[batch_index]
                else:
                    latent_dict_masked[key] = value

            data_masked = train_loader[i]

            # --------------------------------------------------
            # 1. Train discriminator on detached z
            # --------------------------------------------------
            if use_adv:
                _update_discriminator(latent_dict_masked, data_masked)
                
            optimizer.zero_grad()
            # --------------------------------------------------
            # 2. Train main model; adversarial term has negative sign inside model.loss
            # --------------------------------------------------
            decoder_dict = model.generative(latent_dict_masked)
            batch_edge_index = _subset_edge_index(edge_index, batch_index)

            if use_adv:
                _set_classifier_requires_grad(False)

            lossrecorder = model.loss(
                data_masked,
                latent_dict_masked,
                decoder_dict,
                weight,
                edge_index=batch_edge_index,
                adversarial_weight=adv_weight if use_adv else 0.0,
            )

            loss = lossrecorder.loss
            loss.backward()
            optimizer.step()

            if use_adv:
                _set_classifier_requires_grad(True)
                optimizer_discriminator.zero_grad(set_to_none=True)

            train_loss.append(loss.detach().cpu())

    return np.array(train_loss).mean()

def _eval(model, data, edge_index, mask, val_loader, weight):
    """
    Helper function for evaluation. Has full-batch and mini-batch modes.
    """
    model.eval()

    with torch.no_grad():
        latent_dict = model.inference(data, edge_index, eval_mode=True)

        latent_dict_masked = {}
        for key, value in latent_dict.items():
            if value is None:
                latent_dict_masked[key] = None
            elif torch.is_tensor(value):
                latent_dict_masked[key] = value[mask]
            else:
                latent_dict_masked[key] = value

        decoder_dict = model.generative(latent_dict_masked)
        val_edge_index = _subset_edge_index(edge_index, mask)

        lossrecorder = model.loss(
            val_loader,
            latent_dict_masked,
            decoder_dict,
            weight,
            edge_index=val_edge_index,
        )

    return lossrecorder.loss.detach().cpu()
