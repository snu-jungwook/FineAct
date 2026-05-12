# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
import hashlib
import json
import math
import numpy as np
import os
from torch.nn import init

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature
from typing import Optional, List
from gr00t.model.action_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)
from gr00t.model.trm.layers import rms_norm, LinearSwish, SwiGLU, Attention, RotaryEmbedding, CosSin, CastedEmbedding, CastedLinear
from gr00t.model.trm.common import trunc_normal_init_
from .cross_attention_dit import DiT, SelfAttentionTransformer

# ============================================================================ #
# QFormer Helper Functions and Classes 
# ============================================================================ #

class QFormerLayer(nn.Module):
    """Single Q-former layer with self-attention, cross-attention, and FFN."""
    def __init__(self, hidden_dim, num_heads, dropout=0.0, mlp_ratio=4.0,
                 use_self_attn=True, use_cross_attn=True, use_mlp=True, 
                 use_norm=True, use_residual=True):
        super().__init__()
        self.use_self_attn = use_self_attn
        self.use_cross_attn = use_cross_attn
        self.use_mlp = use_mlp
        self.use_norm = use_norm
        self.use_residual = use_residual
        
        if use_self_attn:
            self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        if use_cross_attn:
            self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim, int(hidden_dim * mlp_ratio)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(int(hidden_dim * mlp_ratio), hidden_dim),
                nn.Dropout(dropout),
            )
        if use_norm:
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.norm3 = nn.LayerNorm(hidden_dim)
        
    def forward(self, queries, context, context_mask=None):
        """
        Args:
            queries: (B, K, D) learnable query tokens
            context: (B, L, D) context features (e.g., backbone_features)
            context_mask: (B, L) attention mask where 1=valid, 0=pad
        Returns:
            queries: (B, K, D) updated query tokens
        """
        # Self-attention on queries (Pre-LN)
        if self.use_self_attn:
            q_norm = self.norm1(queries) if self.use_norm else queries
            attn_out, _ = self.self_attn(q_norm, q_norm, q_norm)
            if self.use_residual:
                queries = queries + attn_out
            else:
                queries = attn_out
        
        # Cross-attention into context (Pre-LN)
        if self.use_cross_attn:
            q_norm = self.norm2(queries) if self.use_norm else queries
            # MultiheadAttention needs key_padding_mask where True=ignore
            if context_mask is not None:
                key_padding_mask = (context_mask == 0)
            else:
                key_padding_mask = None
            attn_out, _ = self.cross_attn(q_norm, context, context, key_padding_mask=key_padding_mask)
            if self.use_residual:
                queries = queries + attn_out
            else:
                queries = attn_out
        
        # FFN (Pre-LN)
        if self.use_mlp:
            q_norm = self.norm3(queries) if self.use_norm else queries
            mlp_out = self.mlp(q_norm)
            if self.use_residual:
                queries = queries + mlp_out
            else:
                queries = mlp_out
        
        return queries


class QFormer(nn.Module):
    """Q-former module with learnable queries and cross-attention layers."""
    def __init__(self, num_queries, hidden_dim, num_layers, num_heads, dropout=0.0, mlp_ratio=4.0,
                 use_self_attn=True, use_cross_attn=True, use_mlp=True, 
                 use_norm=True, use_residual=True):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        self.layers = nn.ModuleList([
            QFormerLayer(hidden_dim, num_heads, dropout, mlp_ratio,
                        use_self_attn, use_cross_attn, use_mlp, use_norm, use_residual)
            for _ in range(num_layers)
        ])
        
    def forward(self, context, context_mask=None):
        """
        Args:
            context: (B, L, D) context features
            context_mask: (B, L) attention mask where 1=valid, 0=pad
        Returns:
            queries: (B, K, D) output query tokens
        """
        B = context.shape[0]
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)
        for layer in self.layers:
            queries = layer(queries, context, context_mask)
        return queries

# ============================================================================ #


class DiscreteActionHead(nn.Module):
    """
    Conditional Attention Pooling Head for Coarse-to-Fine Action Prediction.
    """
    def __init__(self, input_dim, hidden_dim, output_classes, num_levels=3, dropout=0.1):
        super().__init__()
        
        # 1. Condition Encoders
        self.level_embed_dim = 32
        self.level_embedding = nn.Embedding(num_levels, self.level_embed_dim)
        
        self.prev_action_dim = 32 
        self.prev_action_proj = nn.Linear(1, self.prev_action_dim)
        
        # 2. Query Generation Layer (Condition -> Query Vector)
        # Condition 정보를 QFormer의 Feature 차원(D)과 같은 크기의 Query로 변환
        condition_dim = self.level_embed_dim + self.prev_action_dim
        self.condition_to_query = nn.Sequential(
            nn.Linear(condition_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.Tanh() # Attention Score 계산을 위해 Tanh 사용
        )

        # 3. Final MLP
        # Pooling된 Feature와 Condition을 다시 한번 합쳐서 판단 (Skip Connection)
        final_input_dim = input_dim + condition_dim
        self.mlp = nn.Sequential(
            nn.Linear(final_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_classes)
        )
    
    def forward(self, qformer_output, level_idx=None, prev_action_center=None):
        """
        Args:
            qformer_output: (B, K, D)
            level_idx: (B,) or Int. If None, assumes Level 0 (for native discrete).
            prev_action_center: (B, 1). If None, assumes 0 (for native discrete).
        """
        B, K, D = qformer_output.shape
        device = qformer_output.device

        # --- A. Prepare Condition Vector ---
        # Native Discrete일 경우 기본값(Level 0, Center 0) 사용
        if level_idx is None:
            level_idx = torch.zeros((B,), dtype=torch.long, device=device)
        elif isinstance(level_idx, int):
            level_idx = torch.full((B,), level_idx, dtype=torch.long, device=device)
            
        if prev_action_center is None:
            prev_action_center = torch.zeros((B, 1), dtype=qformer_output.dtype, device=device)

        lvl_emb = self.level_embedding(level_idx) # (B, 32)
        prev_act_emb = self.prev_action_proj(prev_action_center) # (B, 32)
        
        # (B, 64) - 상황 조건 벡터
        condition_feat = torch.cat([lvl_emb, prev_act_emb], dim=-1)

        # --- B. Generate Dynamic Query ---
        # "지금 상황(레벨/위치)에서 어떤 특징을 봐야 하는가?"
        # (B, 1, D)
        query_vector = self.condition_to_query(condition_feat).unsqueeze(1)

        # --- C. Conditional Attention Pooling ---
        # (B, K, D) * (B, 1, D) -> (B, K)
        attn_scores = (qformer_output * query_vector).sum(dim=-1, keepdim=True)
        attn_weights = F.softmax(attn_scores, dim=1) # (B, K, 1)
        
        # Weighted Sum
        pooled_feat = (qformer_output * attn_weights).sum(dim=1) # (B, D)

        # --- D. Final Classification ---
        # (B, D + 64)
        combined_features = torch.cat([pooled_feat, condition_feat], dim=-1)
        logits = self.mlp(combined_features)
        
        return logits

class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    model_dtype: str = field(default="float32", metadata={"help": "Model data type."})
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )
    backbone_embedding_dim: int = field(
        default=1536, metadata={"help": "Backbone embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )
    flare_loss_lambda: float = field(default=1.0, metadata={"help": "Lambda for the flare loss."})
    flare_align_layers: int = field(default=12, metadata={"help": "Layer number from DiT layers to align (Max 16)."})

    dit_action_loss_lambda: float = field(default=1.0, metadata={"help": "Lambda for the DiT action loss."})
    image_count: int = field(default=1, metadata={"help": "Number of images to use for training."})
    video_only: bool = field(default=False, metadata={"help": "Whether to only use video for training."})

    # Q-former config for reasoning
    use_qformer: bool = field(default=False, metadata={"help": "Whether to use Q-former for reasoning."})
    qformer_loss_lambda: float = field(default=0.2, metadata={"help": "Lambda for the Q-former loss."})
    num_qformer_queries: int = field(default=64, metadata={"help": "Number of QFormer query tokens."})
    num_reasoning_tokens: int = field(default=64, metadata={"help": "Number of reasoning tokens (DiT input, separate from QFormer queries)."})
    qformer_align_layers: int = field(default=12, metadata={"help": "Layer number from DiT layers to align for Q-former (Max 16)."})
    qformer_num_layers: int = field(default=4, metadata={"help": "Number of Q-former layers."})
    qformer_num_heads: int = field(default=8, metadata={"help": "Number of attention heads in Q-former."})
    qformer_dropout: float = field(default=0.0, metadata={"help": "Dropout rate in Q-former."})
    qformer_mlp_ratio: float = field(default=4.0, metadata={"help": "MLP expansion ratio in Q-former."})
    
    # Q-former internal operation controls
    qformer_use_self_attn: bool = field(default=True, metadata={"help": "Whether to use self-attention in Q-former."})
    qformer_use_cross_attn: bool = field(default=True, metadata={"help": "Whether to use cross-attention in Q-former."})
    qformer_use_mlp: bool = field(default=True, metadata={"help": "Whether to use MLP/FFN in Q-former."})
    qformer_use_norm: bool = field(default=True, metadata={"help": "Whether to use layer normalization in Q-former."})
    qformer_use_residual: bool = field(default=True, metadata={"help": "Whether to use residual connections in Q-former."})

    # Two-stage training parameters
    training_stage: str = field(default="stage2", metadata={"help": "Training stage: 'stage1' (train QFormer+DiT together) or 'stage2' (train DiT, optionally freeze QFormer)"})
    freeze_qformer_stage2: bool = field(default=False, metadata={"help": "Whether to freeze QFormer in stage2 (if False, fine-tune QFormer with DiT)"})

    # OpenVLA-style discrete action loss parameters
    openvla_discrete_action_loss_lambda: float = field(default=0.0, metadata={"help": "Lambda for the OpenVLA-style discrete action loss."})
    openvla_num_bins: int = field(default=256, metadata={"help": "Number of bins for continuous action discretization."})
    openvla_discrete_head_hidden_ratio: float = field(default=1.0, metadata={"help": "Hidden size ratio for discrete action head MLPs (multiplied by backbone_embedding_dim)."})
    openvla_modality_json_path: str = field(default="/sjw_alinlab1/home/jungwook/robocasa_mg_gr00t_100/meta/modality.json", metadata={"help": "Path to modality.json file for auto-configuration."})
    openvla_discrete_action_dim: int = field(default=None, metadata={"help": "Action dimension for discrete action heads. If None, uses config.action_dim."})
    openvla_action_keys: List[str] = field(default=None, metadata={"help": "List of action keys to use from modality.json. If None, uses all keys. Example: ['action.end_effector_position', 'action.end_effector_rotation']."})
    
    # List of indices that should be treated as native discrete (e.g., Gripper). Default empty.
    # If an index is here, we use Majority Vote and binary (or n-class) classification instead of binning.
    discrete_action_indices: List[int] = field(default_factory=list, metadata={"help": "Indices of action dims that are natively discrete."})
    
    # Per-step statistics for continuous normalization (from stats.json)
    # If provided, these will be scaled by action_horizon to determine the binning range.
    # Expected to be lists of length action_dim.
    openvla_per_step_action_min: List[float] = field(default=None, metadata={"help": "Per-step min values (or q01) for normalization."})
    openvla_per_step_action_max: List[float] = field(default=None, metadata={"help": "Per-step max values (or q99) for normalization."})

    # [NEW] Coarse-to-Fine Parameters
    ctf_num_levels: int = field(default=3, metadata={"help": "Number of coarse-to-fine levels"})
    ctf_num_bins: int = field(default=8, metadata={"help": "Number of bins per level for continuous actions"})
    enable_dtw_collection: bool = field(default=False, metadata={"help": "Whether to collect qformer/action pairs for DTW analysis during training."})
    dtw_collection_max_samples: int = field(default=1024, metadata={"help": "Maximum number of DTW samples to collect."})
    dtw_collection_output_path: str = field(default="./dtw_analysis_pairs.npz", metadata={"help": "Output npz path for DTW collection."})


    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)
        
        # Initialize discrete_action_indices if not set
        if not hasattr(self, 'discrete_action_indices') or self.discrete_action_indices is None:
            self.discrete_action_indices = []


class FlowmatchingActionHead(nn.Module):
    config_class = FlowmatchingActionHeadConfig
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: FlowmatchingActionHeadConfig,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        print("config.diffusion_model_cfg", config.diffusion_model_cfg)

        # Main Action Head (DiT)
        self.model = DiT(**config.diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        
        # Store training stage
        self.training_stage = config.training_stage
        print(f"Initializing FlowmatchingActionHead in {self.training_stage}")

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        self.siglip_embedding_size = 1152
        if config.num_target_vision_tokens > 0:
            print("Using future vision tokens in FLARE loss. num_target_vision_tokens =", config.num_target_vision_tokens)
            self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
            nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

            
            self.flare_projector = nn.Sequential(
                nn.Linear(self.input_embedding_dim, self.siglip_embedding_size),
                nn.SiLU(),
                nn.Linear(self.siglip_embedding_size, self.siglip_embedding_size),
                nn.SiLU(),
                nn.Linear(self.siglip_embedding_size, self.siglip_embedding_size)
            )

        # ============================================================================ #
        # Q-former Modules for reasoning
        # ============================================================================ #
        self.use_qformer = config.use_qformer
        if self.use_qformer:
            # Q-former for extracting reasoning features from backbone
            self.qformer = QFormer(
                num_queries=config.num_qformer_queries,
                hidden_dim=config.backbone_embedding_dim,
                num_layers=config.qformer_num_layers,
                num_heads=config.qformer_num_heads,
                dropout=config.qformer_dropout,
                mlp_ratio=config.qformer_mlp_ratio,
                use_self_attn=config.qformer_use_self_attn,
                use_cross_attn=config.qformer_use_cross_attn,
                use_mlp=config.qformer_use_mlp,
                use_norm=config.qformer_use_norm,
                use_residual=config.qformer_use_residual,
            )
            print(f"Q-former enabled with {config.num_qformer_queries} query tokens")
            print(f"Q-former layers: {config.qformer_num_layers}, heads: {config.qformer_num_heads}")
        
        # Reasoning tokens and projector (DiT components, separate from QFormer)
        # Only created when num_reasoning_tokens > 0
        if config.num_reasoning_tokens > 0:
            # Reasoning tokens (used in sa_embs concatenation for DiT input)
            self.reasoning_tokens = nn.Embedding(config.num_reasoning_tokens, self.input_embedding_dim)
            nn.init.normal_(self.reasoning_tokens.weight, mean=0.0, std=0.02)
            
            # Projector for aligning DiT reasoning hidden states with Q-former output
            self.reasoning_projector = nn.Sequential(
                nn.Linear(self.input_embedding_dim, config.backbone_embedding_dim),
                nn.SiLU(),
                nn.Linear(config.backbone_embedding_dim, config.backbone_embedding_dim),
                nn.SiLU(),
                nn.Linear(config.backbone_embedding_dim, config.backbone_embedding_dim)
            )
            print(f"Reasoning tokens enabled: {config.num_reasoning_tokens} tokens for DiT")
        # ============================================================================ #

        # ============================================================================ #
        # OpenVLA-style Discrete Action Heads - Auto-configure from modality.json
        # ============================================================================ #
        if config.openvla_discrete_action_loss_lambda > 0.0:
            # Auto-configure from modality.json if needed
            if config.openvla_per_step_action_min is None or config.openvla_per_step_action_max is None or not config.discrete_action_indices:
                import json
                import os
                
                # Try to read modality.json
                modality_path = config.openvla_modality_json_path
                print("modality_path", modality_path)
                if os.path.exists(modality_path):
                    print(f"Reading modality from: {modality_path}")
                    with open(modality_path, 'r') as f:
                        modality = json.load(f)
                    
                    action_modality = modality.get("action", {})
                    
                    # Filter action keys if specified
                    if config.openvla_action_keys is not None:
                        # Only keep specified keys
                        filtered_modality = {k: v for k, v in action_modality.items() if k in config.openvla_action_keys}
                        action_modality = filtered_modality
                        print(f"Filtered action keys: {list(action_modality.keys())}")
                    
                    discrete_indices = []
                    per_step_min = [-1.0] * config.openvla_discrete_action_dim  # Default range for continuous
                    per_step_max = [1.0] * config.openvla_discrete_action_dim
                    
                    # Parse each action field
                    for field_name, field_info in action_modality.items():
                        start = field_info.get("start")
                        end = field_info.get("end")
                        dtype = field_info.get("dtype")
                        range_vals = field_info.get("range")
                        print("field_name", field_name, "start", start, "end", end, "dtype", dtype, "range_vals", range_vals)
                        if start is not None and end is not None:
                            if dtype == "int64":
                                # This is a discrete dimension
                                for idx in range(start, end):
                                    discrete_indices.append(idx)
                                    # Set range for discrete dims if available
                                    if range_vals is not None and len(range_vals) >= 2:
                                        per_step_min[idx] = float(range_vals[0])
                                        per_step_max[idx] = float(range_vals[1])
                            else:
                                # Continuous dimension - use range if specified
                                if range_vals is not None and len(range_vals) >= 2:
                                    for idx in range(start, end):
                                        per_step_min[idx] = float(range_vals[0])
                                        per_step_max[idx] = float(range_vals[1])
                    
                    # Update config
                    if not config.discrete_action_indices:
                        config.discrete_action_indices = discrete_indices
                        print(f"Auto-detected discrete action indices from modality.json: {config.discrete_action_indices}")
                    
                    if config.openvla_per_step_action_min is None:
                        config.openvla_per_step_action_min = per_step_min
                        print(f"Auto-configured per-step action min from modality.json: {config.openvla_per_step_action_min}")
                    
                    if config.openvla_per_step_action_max is None:
                        config.openvla_per_step_action_max = per_step_max
                        print(f"Auto-configured per-step action max from modality.json: {config.openvla_per_step_action_max}")
                else:
                    print(f"Warning: modality.json not found at {modality_path}")
                    print(f"Using default hard-coded values")
                    # Fallback to default values
                    if config.openvla_per_step_action_min is None:
                        config.openvla_per_step_action_min = [-1.0] * config.openvla_discrete_action_dim
                    if config.openvla_per_step_action_max is None:
                        config.openvla_per_step_action_max = [1.0] * config.openvla_discrete_action_dim
                    if not config.discrete_action_indices:
                        config.discrete_action_indices = []
            
            # Now proceed with discrete head initialization
            discrete_head_hidden_size = int(config.backbone_embedding_dim * config.openvla_discrete_head_hidden_ratio)
            print(f"OpenVLA Discrete Action Loss Enabled (lambda={config.openvla_discrete_action_loss_lambda})")
            print(f"  - Discrete Head Hidden Size: {discrete_head_hidden_size} (ratio={config.openvla_discrete_head_hidden_ratio})")
            
            self.discrete_heads = nn.ModuleList()
            self.is_dim_discrete = [False] * config.openvla_discrete_action_dim
            # Helper to check if index is in discrete list
            # Handle negative indices (e.g. -1 for last dim)
            discrete_indices_set = set()
            for idx in config.discrete_action_indices:
                if idx < 0: idx += config.openvla_discrete_action_dim
                discrete_indices_set.add(idx)

            for i in range(config.openvla_discrete_action_dim):
                if i in discrete_indices_set:
                    # [Case A] Native Discrete (Gripper)
                    output_classes = 2 # or from config
                    self.is_dim_discrete[i] = True
                    print(f"  - Dim {i}: Native Discrete Mode, Classes={output_classes}")
                    
                    # Native Discrete는 Level 1개만 있어도 충분
                    num_levels_for_head = 1 
                else:
                    # [Case B] Continuous -> Coarse-to-Fine
                    # 중요: Output Class는 전체 bin(256)이 아니라 레벨 당 bin(8) 개수입니다.
                    output_classes = config.ctf_num_bins 
                    self.is_dim_discrete[i] = False
                    print(f"  - Dim {i}: Coarse-to-Fine Mode, Levels={config.ctf_num_levels}, Bins={output_classes}")
                    
                    num_levels_for_head = config.ctf_num_levels

                # Create DiscreteActionHead
                head = DiscreteActionHead(
                    input_dim=config.backbone_embedding_dim,
                    hidden_dim=discrete_head_hidden_size,
                    output_classes=output_classes,
                    num_levels=num_levels_for_head, # Head별로 필요한 레벨 수 전달
                    dropout=0.1
                )
                self.discrete_heads.append(head)
            print(f"openvla_discrete_action_dim: {config.openvla_discrete_action_dim}, is_dim_discrete: {self.is_dim_discrete}, discrete_indices_set: {discrete_indices_set}, openvla_per_step_action_min: {config.openvla_per_step_action_min}, openvla_per_step_action_max: {config.openvla_per_step_action_max}")

        # ============================================================================ #

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )
        self.vl_self_attention = (
            SelfAttentionTransformer(**config.vl_self_attention_cfg)
            if config.use_vlln
            else nn.Identity()
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config
        self.set_trainable_parameters(config.tune_projector, config.tune_diffusion_model)

        # ==================================Logging================================ #
        self.action_loss = None
        self.flare_loss = None
        self.trm_action_loss = None
        self.trm_reasoning_loss = None  # Will be used for qformer_loss_cos
        self.discrete_action_loss = None
        # ======================================================================== #
        self.enable_dtw_collection = bool(getattr(config, "enable_dtw_collection", False))
        self.dtw_collection_max_samples = int(getattr(config, "dtw_collection_max_samples", 1024))
        self.dtw_collection_output_path = str(getattr(config, "dtw_collection_output_path", "./dtw_analysis_pairs.npz"))
        self._dtw_qformer_samples = []
        self._dtw_action_samples = []
        self._dtw_task_ids = []
        self._dtw_task_counts = {}
        self._dtw_collection_done = False




    def set_trainable_parameters(self, tune_projector: bool, tune_diffusion_model: bool):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        print(f"Tune action head projector: {self.tune_projector}")
        print(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        # Check if any parameters are still trainable. If not, print a warning.
        if not tune_projector and not tune_diffusion_model:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    print(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No action head trainable parameters found.")
    
    def _init_weights(self, module, name):
        if "weight" in name:
            # torch.nn.init.normal_(module, mean=0.0, std=0.02)
            init.kaiming_uniform_(module, a=math.sqrt(5))
        if "bias" in name:
            weight_name = name.replace("bias", "weight")
            weight = self.get_parameter(weight_name)

            fan_in, _ = init._calculate_fan_in_and_fan_out(weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(module, -bound, bound)

    def freeze_qformer_parameters(self):
        """
        Freeze QFormer  parameters.
        Used when we want to keep QFormer fixed during stage2 training.
        """
        if self.use_qformer:
            for param in self.qformer.parameters():
                param.requires_grad = False
            print("QFormer frozen")
    
    def unfreeze_qformer_parameters(self):
        """
        Unfreeze QFormer  parameters.
        Used when we want to fine-tune QFormer during stage2 training.
        """
        if self.use_qformer:
            for param in self.qformer.parameters():
                param.requires_grad = True
            print("QFormer unfrozen")

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        # Stage1: Skip vlln and vl_self_attention (they are frozen and unused)
        # Stage2: Use vlln and vl_self_attention
        if self.training_stage == "stage2":
            backbone_features = self.vlln(backbone_features)
            backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def _resolve_task_ids(self, action_input: BatchFeature, batch_size: int) -> list[str]:
        candidate_keys = [
            "annotation.human.action.task_description",
            "annotation.human.task_description",
            "annotation.task_description",
            "annotation.task",
            "language",
        ]
        for key in candidate_keys:
            if key not in action_input:
                continue
            value = action_input[key]
            if isinstance(value, str):
                return [value] * batch_size
            if isinstance(value, (list, tuple)):
                if len(value) == batch_size:
                    return [str(v) for v in value]
                if len(value) > 0:
                    return [str(value[0])] * batch_size
            if isinstance(value, np.ndarray):
                if value.ndim == 0:
                    return [str(value.item())] * batch_size
                if value.shape[0] == batch_size:
                    return [str(v) for v in value.tolist()]
            if torch.is_tensor(value):
                if value.ndim == 0:
                    return [str(value.item())] * batch_size
                if value.shape[0] == batch_size:
                    return [str(v) for v in value.detach().cpu().tolist()]

        if "eagle_input_ids" in action_input:
            token_ids = action_input["eagle_input_ids"]
            if torch.is_tensor(token_ids):
                token_ids = token_ids.detach().cpu().numpy()
            token_ids = np.asarray(token_ids)
            task_ids = []
            for i in range(min(batch_size, token_ids.shape[0])):
                token_seq = token_ids[i].reshape(-1).tolist()
                digest = hashlib.sha1(",".join(map(str, token_seq)).encode("utf-8")).hexdigest()[:16]
                task_ids.append(f"task_hash_{digest}")
            if len(task_ids) < batch_size:
                task_ids.extend(["task_unknown"] * (batch_size - len(task_ids)))
            return task_ids
        return ["task_unknown"] * batch_size

    def _flush_dtw_collection(self):
        if not self._dtw_qformer_samples:
            return
        output_dir = os.path.dirname(self.dtw_collection_output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        task_names = sorted(self._dtw_task_counts.keys())
        task_counts = np.array([self._dtw_task_counts[k] for k in task_names], dtype=np.int32)
        np.savez_compressed(
            self.dtw_collection_output_path,
            qformer_y_pred=np.stack(self._dtw_qformer_samples, axis=0),
            actions=np.stack(self._dtw_action_samples, axis=0),
            task_id=np.array(self._dtw_task_ids, dtype=object),
            task_names=np.array(task_names, dtype=object),
            task_counts=task_counts,
            total_samples=np.array([len(self._dtw_qformer_samples)], dtype=np.int32),
        )
        print(f"[DTW_COLLECTION] Saved {len(self._dtw_qformer_samples)} samples to {self.dtw_collection_output_path}")
        print("[DTW_COLLECTION] Task counts:")
        for name in task_names:
            print(f"  - {name}: {self._dtw_task_counts[name]}")

    def _maybe_collect_dtw_samples(self, qformer_y_pred: torch.Tensor, actions: torch.Tensor, action_input: BatchFeature):
        if (not self.enable_dtw_collection) or self._dtw_collection_done:
            return
        current_n = len(self._dtw_qformer_samples)
        if current_n >= self.dtw_collection_max_samples:
            return

        qf_cpu = qformer_y_pred.detach().to(dtype=torch.float16).cpu().numpy()
        act_cpu = actions.detach().to(dtype=torch.float16).cpu().numpy()
        batch_size = int(qf_cpu.shape[0])
        task_ids = self._resolve_task_ids(action_input, batch_size)

        for i in range(batch_size):
            if len(self._dtw_qformer_samples) >= self.dtw_collection_max_samples:
                break
            self._dtw_qformer_samples.append(qf_cpu[i])
            self._dtw_action_samples.append(act_cpu[i])
            task_id = str(task_ids[i])
            self._dtw_task_ids.append(task_id)
            self._dtw_task_counts[task_id] = self._dtw_task_counts.get(task_id, 0) + 1

        if len(self._dtw_qformer_samples) >= self.dtw_collection_max_samples:
            self._dtw_collection_done = True
            self._flush_dtw_collection()
            raise RuntimeError(
                f"[DTW_COLLECTION_DONE] Collected {len(self._dtw_qformer_samples)} samples. "
                "Stopping training as requested."
            )

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature, future_backbone_output: Optional[BatchFeature]) -> BatchFeature:
        # ============================================================================ #
        # Q-former Execution: Extract reasoning tokens from backbone features
        # ============================================================================ #
        qformer_loss_cos = None
        qformer_y_pred = None
        if self.use_qformer:
            # Use Q-former to extract K reasoning queries from backbone features
            # Input: backbone_features (B, L, D), attention_mask (B, L)
            qformer_y_pred = self.qformer(
                context=backbone_output["backbone_features"],
                context_mask=backbone_output["backbone_attention_mask"]
            )  # Output: (B, K, D)

        # ============================================================================ #
        backbone_output = self.process_backbone_output(backbone_output)
        
        if self.config.expand_batch is not None:
            for k, v in backbone_output.items():
                ndim = len(v.shape)
                factors = [self.config.expand_batch]
                while len(factors) < ndim:
                    factors.append(1)
                factors = tuple(factors)
                expanded = v.repeat(*factors)
                backbone_output[k] = expanded

            for k, v in action_input.items():
                ndim = len(v.shape)
                factors = [self.config.expand_batch]
                while len(factors) < ndim:
                    factors.append(1)
                factors = tuple(factors)
                expanded = v.repeat(*factors)
                action_input[k] = expanded

        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        device = vl_embs.device
        
        # Stage1: Use QFormer output as encoder_hidden_states for DiT
        # Stage2: Use backbone_features as encoder_hidden_states for DiT
        if self.training_stage == "stage1" and self.use_qformer:
            # Stage1: DiT cross-attends to QFormer queries
            encoder_hidden_states = qformer_y_pred  # (B, num_qformer_queries, backbone_embedding_dim)
            encoder_attention_mask = None  # QFormer queries don't need masking
        else:
            # Stage2 or no QFormer: DiT cross-attends to backbone features
            encoder_hidden_states = vl_embs  # (B, L, backbone_embedding_dim)
            encoder_attention_mask = backbone_output.backbone_attention_mask

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Embed noised action trajectory.
        actions = action_input.action
        if self.use_qformer and qformer_y_pred is not None:
            self._maybe_collect_dtw_samples(qformer_y_pred=qformer_y_pred, actions=actions, action_input=action_input)
        #print("action_input.action_mask.shape", action_input.action_mask.shape)
        #for i in range(actions.shape[1]):
        #    print("actions.shape", actions.shape, "actions:", actions[0,i,:], "action mask:", action_input.action_mask[0,i,:])
        #exit()
        B = actions.shape[0]
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        if self.config.video_only:
            noisy_trajectory = noise
            
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        
        # Add reasoning tokens if Q-former is enabled
        if self.config.num_target_vision_tokens > 0:
            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            if self.config.num_reasoning_tokens > 0:
                reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                sa_embs = torch.cat((state_features, future_tokens, reasoning_tokens, action_features), dim=1)
            else:
                sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
        else:
            if self.config.num_reasoning_tokens > 0:
                reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                sa_embs = torch.cat((state_features, reasoning_tokens, action_features), dim=1)
            else:
                sa_embs = torch.cat((state_features,  action_features), dim=1)


        # DiT forward: returns tuple (output, hidden_states) if return_all_hidden_states=True, else just output
        dit_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=encoder_hidden_states,  # Stage1: QFormer output, Stage2: backbone features
            encoder_attention_mask=encoder_attention_mask,  # Stage1: None, Stage2: backbone mask
            timestep=t_discretized,
            return_all_hidden_states=(self.training_stage == "stage2"),  # Only need hidden states in stage2
        )
        
        # Unpack based on training stage
        if self.training_stage == "stage2" and isinstance(dit_output, tuple):
            model_output, model_hidden_states = dit_output
        else:
            model_output = dit_output
            model_hidden_states = None

        # ============================================================================ #
        # Stage-dependent loss computation
        # ============================================================================ #
        
        if self.training_stage == "stage1":
            # ============================================================================ #
            # STAGE 1: Only compute action loss (no FLARE, no QFormer alignment)
            # ============================================================================ #
            pred = self.action_decoder(model_output, embodiment_id)
            pred_actions = pred[:, -actions.shape[1] :]
            
            action_mask = action_input.action_mask
            loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
            loss = loss.sum() / action_mask.sum()
            
            if self.config.video_only:
                loss *= 0.0
            
            total_loss = loss * self.config.dit_action_loss_lambda
            self.action_loss = 0.0
            self.flare_loss = 0.0
            self.trm_reasoning_loss = 0.0
            self.trm_action_loss = loss * self.config.dit_action_loss_lambda
            self.discrete_action_loss = 0.0

            # ============================================================================ #
            # Stage1: Discrete Action Loss with Coarse-to-Fine
            # ============================================================================ #
            if self.config.openvla_discrete_action_loss_lambda > 0.0 and self.use_qformer and qformer_y_pred is not None:
                discrete_losses = []
                horizon = self.action_horizon
                
                # Coarse-to-Fine Constants
                CTF_LEVELS = self.config.ctf_num_levels
                CTF_BINS = self.config.ctf_num_bins

                for dim_idx, head in enumerate(self.discrete_heads):
                    
                    # -----------------------------------------------------------
                    # [Case A] Native Discrete (예: Gripper) - 기존 로직 유지
                    # -----------------------------------------------------------
                    if self.is_dim_discrete[dim_idx]:
                        # 1. Prediction (Level, PrevAction 없이 호출 -> 기본값 사용)
                        logits = head(qformer_y_pred) 
                        
                        # 2. Target Generation (Majority Vote)
                        raw_vals = actions[:, :, dim_idx].long()
                        target = torch.mode(raw_vals, dim=1).values
                        
                        num_classes = logits.shape[-1]
                        target = torch.clamp(target, 0, num_classes - 1)
                        
                        # 3. Loss
                        d_loss = F.cross_entropy(logits, target)
                        discrete_losses.append(d_loss)
                        #print(f"Dim {dim_idx} Native Discrete Loss: {d_loss.item()}")
                    # -----------------------------------------------------------
                    # [Case B] Continuous (Coarse-to-Fine Zoom-in)
                    # -----------------------------------------------------------
                    else:
                        # 1. Target Scalar 값 준비 (Sum over time)
                        # actions: (B, T, D) -> (B,)
                        target_val_continuous = actions[:, :, dim_idx].sum(dim=1)
                        
                        # 2. Global Min/Max 설정 (Stats.json 활용)
                        # Default fallback
                        curr_min = -1.0 * horizon
                        curr_max = 1.0 * horizon
                        
                        # Use provided stats
                        if self.config.openvla_per_step_action_min is not None and dim_idx < len(self.config.openvla_per_step_action_min):
                            curr_min = self.config.openvla_per_step_action_min[dim_idx] * horizon
                        if self.config.openvla_per_step_action_max is not None and dim_idx < len(self.config.openvla_per_step_action_max):
                            curr_max = self.config.openvla_per_step_action_max[dim_idx] * horizon
                        
                        # 배치 단위 처리를 위해 Tensor로 변환 및 확장 (B,)
                        curr_min = torch.full((B,), curr_min, device=actions.device, dtype=actions.dtype)
                        curr_max = torch.full((B,), curr_max, device=actions.device, dtype=actions.dtype)
                        
                        # 3. Previous Action Center 초기화 (Level 0 입력용, 0으로 시작)
                        # 범위는 Normalized space (-1 ~ 1) 사용
                        prev_action_center = torch.zeros((B, 1), device=actions.device, dtype=actions.dtype)

                        # 4. Level Loop (Zoom-in)
                        for lvl in range(CTF_LEVELS):
                            #print("Processing Dim", dim_idx, "Level", lvl, "Curr Min:", curr_min[0].item(), "Curr Max:", curr_max[0].item(), "Prev Center:", prev_action_center[0,0].item())
                            # (a) 현재 범위 계산
                            curr_range = curr_max - curr_min
                            
                            # (b) Target Bin 계산 (Teacher Forcing)
                            # 현재 Min/Max 기준 0~1 정규화
                            norm_val = (target_val_continuous - curr_min) / (curr_range + 1e-6)
                            norm_val = torch.clamp(norm_val, 0.0, 1.0)
                            
                            # Bin Index (0 ~ 7)
                            target_bin = (norm_val * CTF_BINS).long() # (B,)
                            target_bin = torch.clamp(target_bin, 0, CTF_BINS - 1)
                            
                            # (c) Head Prediction (Condition 주입)
                            logits = head(qformer_y_pred, level_idx=lvl, prev_action_center=prev_action_center)
                            
                            # (d) Loss Accumulation
                            lvl_loss = F.cross_entropy(logits, target_bin)
                            discrete_losses.append(lvl_loss)
                            
                            # (e) Prepare Next Level (Zoom-in Logic)
                            if lvl < CTF_LEVELS - 1:
                                # 선택된 Bin의 너비
                                bin_width = curr_range / CTF_BINS
                                
                                # 선택된 Bin의 시작점 (Physical Value)
                                bin_start = curr_min + (target_bin.float() * bin_width)
                                
                                # 선택된 Bin의 중심점 (Physical Value)
                                bin_center_phys = bin_start + (bin_width / 2.0)
                                
                                prev_action_center = bin_center_phys.unsqueeze(1) # (B, 1)
                                
                                # Update Window for next level
                                curr_min = bin_start
                                curr_max = bin_start + bin_width

                # Average all accumulated losses
                discrete_action_loss = torch.stack(discrete_losses).mean()
                total_loss = total_loss + (self.config.openvla_discrete_action_loss_lambda * discrete_action_loss)
                self.discrete_action_loss = discrete_action_loss
                #print("discrete_action_loss", discrete_action_loss)
                #exit()
            # ============================================================================ #
            
        elif self.training_stage == "stage2":
            # ============================================================================ #
            # STAGE 2: Compute all losses (action + FLARE + QFormer alignment)
            # ============================================================================ #
            # FLARE: extract future_tokens hidden states (from the end)
            # Position from end: ... + future_tokens(num_future) + reasoning_tokens(num_reasoning) + actions(num_actions)
            flare_hidden_states = model_hidden_states[self.config.flare_align_layers]
            if self.use_qformer:
                # When Q-former is enabled: need to skip both reasoning_tokens and actions
                num_to_skip = actions.shape[1] + self.config.num_reasoning_tokens
                flare_hidden_states = flare_hidden_states[:, -(num_to_skip + self.config.num_target_vision_tokens):-num_to_skip, :]
            else:
                # Original FLARE: only skip actions
                flare_hidden_states = flare_hidden_states[:, -actions.shape[1]-self.config.num_target_vision_tokens:-actions.shape[1], :]

            align_flare_hidden_states = None
            if self.config.num_target_vision_tokens > 0:
                align_flare_hidden_states = self.flare_projector(flare_hidden_states)
                
                if future_backbone_output.raw_vit_embeds.shape[0] == B * 3:
                    vision_target = future_backbone_output.raw_vit_embeds[0::3] # [16, 256, 1152]
                    vision_target_2 = future_backbone_output.raw_vit_embeds[1::3] # [16, 256, 1152]
                    vision_target_3 = future_backbone_output.raw_vit_embeds[2::3] # [16, 256, 1152]
                elif future_backbone_output.raw_vit_embeds.shape[0] == B * 2:
                    vision_target = future_backbone_output.raw_vit_embeds[0::2] # [16, 256, 1152]
                    vision_target_2 = future_backbone_output.raw_vit_embeds[1::2] # [16, 256, 1152]
                    vision_target_3 = None
                elif future_backbone_output.raw_vit_embeds.shape[0] == B:
                    vision_target = future_backbone_output.raw_vit_embeds
                    vision_target_2 = None
                    vision_target_3 = None


            # Q-former: extract reasoning_tokens hidden states from DiT (from the end)
            # Position from end: ... + reasoning_tokens(num_reasoning) + actions(num_actions)
            if self.use_qformer and qformer_y_pred is not None and self.config.num_reasoning_tokens > 0:
                # Stage2에서만 동작: reasoning_tokens가 DiT에 입력되어야 함
                reasoning_hidden_states = model_hidden_states[self.config.qformer_align_layers]
                # Read from the end: skip actions, then read reasoning tokens
                reasoning_hidden_states = reasoning_hidden_states[:, -(actions.shape[1] + self.config.num_reasoning_tokens):-actions.shape[1], :]
                #print("reasoning_hidden_states: ", reasoning_hidden_states.shape, reasoning_hidden_states[0,:,0])
                # Project through reasoning_projector
                align_reasoning_hidden_states = self.reasoning_projector(reasoning_hidden_states)
                
                # GT is qformer_y_pred (B, K, backbone_embedding_dim) from Q-former
                # Calculate cosine similarity loss
                qformer_loss_cos = -F.cosine_similarity(align_reasoning_hidden_states, qformer_y_pred, dim=-1)
                qformer_loss_cos = qformer_loss_cos.mean() * self.config.qformer_loss_lambda
                #print("align_reasoning_hidden_states: ", align_reasoning_hidden_states.shape, align_reasoning_hidden_states[0,:,0])
                #print("qformer_y_pred:", qformer_y_pred.shape, qformer_y_pred[0,0,0].item())
                #print("qformer_loss_cos: ", qformer_loss_cos.item())



            align_target = None
            if self.config.num_target_vision_tokens == 64 * self.config.image_count:
                patch_h = int((vision_target.shape[1]) ** 0.5)
                vision_target = vision_target.view(vision_target.shape[0], patch_h, patch_h, -1)
                vision_target = vision_target.permute(0, 3, 1, 2)
                vision_target = F.avg_pool2d(vision_target, kernel_size=2, stride=2)
                vision_target = vision_target.permute(0, 2, 3, 1).view(vision_target.shape[0], 64, -1)
                
                if self.config.image_count >= 2:
                    vision_target_2 = vision_target_2.view(vision_target_2.shape[0], patch_h, patch_h, -1)
                    vision_target_2 = vision_target_2.permute(0, 3, 1, 2)
                    vision_target_2 = F.avg_pool2d(vision_target_2, kernel_size=2, stride=2)
                    vision_target_2 = vision_target_2.permute(0, 2, 3, 1).view(vision_target_2.shape[0], 64, -1)
                    
                if self.config.image_count >= 3:
                    vision_target_3 = vision_target_3.view(vision_target_3.shape[0], patch_h, patch_h, -1)
                    vision_target_3 = vision_target_3.permute(0, 3, 1, 2)
                    vision_target_3 = F.avg_pool2d(vision_target_3, kernel_size=2, stride=2)
                    vision_target_3 = vision_target_3.permute(0, 2, 3, 1).view(vision_target_3.shape[0], 64, -1)
                    
                if self.config.image_count == 3:
                    align_target = torch.cat((vision_target, vision_target_2, vision_target_3), dim=1)
                elif self.config.image_count == 2:
                    align_target = torch.cat((vision_target, vision_target_2), dim=1)
                elif self.config.image_count == 1:
                    align_target = vision_target
                    


            if align_target is not None and (align_flare_hidden_states.shape == align_target.shape):
                flare_loss = -F.cosine_similarity(align_flare_hidden_states, align_target)
                flare_loss = flare_loss.mean()
                flare_loss = flare_loss * self.config.flare_loss_lambda
            else:
                #flare_loss = align_flare_hidden_states.mean() + align_target.mean()
                flare_loss = 0.0

            pred = self.action_decoder(model_output, embodiment_id)
            pred_actions = pred[:, -actions.shape[1] :]

            # Slice out only the action portion of pred and target.
            action_mask = action_input.action_mask
            loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
            loss = loss.sum() / action_mask.sum()
            #print("pred_actions: ", pred_actions.shape, pred_actions[0,0,0].item())
            #print("velocity: ", velocity.shape, velocity[0,0,0].item())

            if self.config.video_only:
                loss *= 0.0
            
            # Compute total loss for stage2
            total_loss = loss * self.config.dit_action_loss_lambda
            self.action_loss = loss * self.config.dit_action_loss_lambda
            self.trm_action_loss = 0.0
            self.discrete_action_loss = 0.0
            
            if flare_loss is not None:
                total_loss = total_loss + flare_loss
                self.flare_loss = flare_loss
            else:
                self.flare_loss = 0.0
            
            if qformer_loss_cos is not None:
                total_loss = total_loss + qformer_loss_cos
                self.trm_reasoning_loss = qformer_loss_cos
            else:
                self.trm_reasoning_loss = 0.0

        # Return output with computed loss
        output_dict = {
            "loss": total_loss,
        }
        # Safe printing: handle both tensor and float cases
        """def safe_item(val):
            return val.item() if torch.is_tensor(val) else val
        
        print("FlowmatchingActionHead total_loss:", safe_item(total_loss), 
              "action_loss:", safe_item(self.action_loss), 
              "flare_loss:", safe_item(self.flare_loss), 
              "trm_reasoning_loss:", safe_item(self.trm_reasoning_loss),
              "trm_action_loss:", safe_item(self.trm_action_loss))"""

        return BatchFeature(data=output_dict)

    def save_trm_latents(self, backbone_output: BatchFeature, save_dir: str = "./trm_latents"):
        """
        Save TRM latents during inference for PCA analysis.
        Computes TRM reasoning similar to forward() but saves all intermediate latents.
        
        Args:
            backbone_output: Backbone features from vision-language model
            save_dir: Directory to save latent files
        """
        if not self.use_trm:
            print("TRM is not enabled. Skipping latent saving.")
            return
        
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        self.trm_N_supervision = 1
        self.trm_H_cycles = 3
        self.trm_L_cycles = 6
        self.trm_N_supervision_scaling = 1
        self.trm_H_cycles_scaling = 3
        self.trm_L_cycles_scaling = 6

        # Input: backbone_features (B, Lx, backbone_embedding_dim)
        x = backbone_output.backbone_features
        B, Lx, Dx = x.shape
        
        # RoPE cos/sin preparation
        cos_sin = self.trm_rope()
        
        # Input embeddings
        input_embeddings = x
        
        # Initialize z_H and z_L
        z_H_init = self.trm_H_init.to(device=x.device, dtype=x.dtype).view(1, 1, -1).expand(B, Lx, Dx).clone()
        z_L_init = self.trm_L_init.to(device=x.device, dtype=x.dtype).view(1, 1, -1).expand(B, Lx, Dx).clone()
        
        z_H_ds = z_H_init
        z_L_ds = z_L_init
        
        # Storage for all latents
        all_latents = []
        latent_counter = 0
        
        # Deep Supervision loop (first phase)
        for ds_step in range(self.trm_N_supervision):
            z_H, z_L = z_H_ds, z_L_ds
            
            # H-cycles
            for h_cycle in range(self.trm_H_cycles):
                # L-level cycles
                for l_cycle in range(self.trm_L_cycles):
                    z_L = self._trm_L_level(z_L, z_H + input_embeddings, cos_sin=cos_sin)
                    # Save z_L latent
                    all_latents.append({
                        'type': 'z_L',
                        'ds_step': ds_step,
                        'h_cycle': h_cycle,
                        'l_cycle': l_cycle,
                        'latent': z_L.detach().float().cpu().numpy(),
                        'counter': latent_counter
                    })
                    latent_counter += 1
                
                # H-level update
                z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin)
                # Save z_H latent
                all_latents.append({
                    'type': 'z_H',
                    'ds_step': ds_step,
                    'h_cycle': h_cycle,
                    'latent': z_H.detach().float().cpu().numpy(),
                    'counter': latent_counter
                })
                latent_counter += 1
            
            z_H_ds, z_L_ds = z_H, z_L
        
        # Scaling phase
        for ds_step in range(self.trm_N_supervision_scaling):
            z_H, z_L = z_H_ds, z_L_ds
            
            # H-cycles (scaling)
            for h_cycle in range(self.trm_H_cycles_scaling):
                # L-level cycles
                for l_cycle in range(self.trm_L_cycles_scaling):
                    z_L = self._trm_L_level(z_L, z_H + input_embeddings, cos_sin=cos_sin)
                    # Save z_L latent
                    all_latents.append({
                        'type': 'z_L_scaling',
                        'ds_step': ds_step,
                        'h_cycle': h_cycle,
                        'l_cycle': l_cycle,
                        'latent': z_L.detach().float().cpu().numpy(),
                        'counter': latent_counter
                    })
                    latent_counter += 1
                
                # H-level update
                z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin)
                # Save z_H latent
                all_latents.append({
                    'type': 'z_H_scaling',
                    'ds_step': ds_step,
                    'h_cycle': h_cycle,
                    'latent': z_H.detach().float().cpu().numpy(),
                    'counter': latent_counter
                })
                latent_counter += 1
        
        # Save to file
        import time
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(save_dir, f"trm_latents_{timestamp}.npz")
        
        # Prepare data for saving
        save_dict = {
            'num_latents': latent_counter,
            'B': B,
            'Lx': Lx,
            'Dx': Dx,
            'trm_N_supervision': self.trm_N_supervision,
            'trm_H_cycles': self.trm_H_cycles,
            'trm_L_cycles': self.trm_L_cycles,
            'trm_N_supervision_scaling': self.trm_N_supervision_scaling,
            'trm_H_cycles_scaling': self.trm_H_cycles_scaling,
            'trm_L_cycles_scaling': self.trm_L_cycles_scaling,
        }
        
        # Save each latent with metadata
        for i, latent_info in enumerate(all_latents):
            save_dict[f'latent_{i}'] = latent_info['latent']
            save_dict[f'metadata_{i}'] = f"{latent_info['type']}_ds{latent_info['ds_step']}_h{latent_info['h_cycle']}_counter{latent_info['counter']}"
        
        np.savez_compressed(save_path, **save_dict)
        print(f"Saved {latent_counter} TRM latents to {save_path}")
        print(f"Expected total latents: {self.trm_N_supervision * self.trm_H_cycles * (self.trm_L_cycles + 1) + self.trm_N_supervision_scaling * self.trm_H_cycles_scaling * (self.trm_L_cycles_scaling + 1)}")

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature, save_latents: bool = False, latent_save_dir: str = "./trm_latents") -> BatchFeature:

        # Save TRM latents if requested
        #save_latents =True
        #latent_save_dir = "/virtual_lab/sjw_alinlab/jungwook/Isaac-GR00T/checkpoints/recursive_scaling_nft/finetune_robocasa_kitchen_100demos_32_64_2gpu/checkpoint-60000/trm_latents/TurnSinkSpout"
        if save_latents and self.use_qformer:
            self.save_trm_latents(backbone_output, save_dir=latent_save_dir)

        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            # Join vision, language, state and action embedding along sequence dimension.
            if self.config.num_target_vision_tokens > 0:
                if self.config.num_reasoning_tokens > 0:
                    future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                    reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                    sa_embs = torch.cat((state_features, future_tokens, reasoning_tokens, action_features), dim=1)
                else:
                    future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                    sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
            else:
                if self.config.num_reasoning_tokens > 0:
                    reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                    sa_embs = torch.cat((state_features,  reasoning_tokens, action_features), dim=1)
                else:
                    sa_embs = torch.cat((state_features,  action_features), dim=1)
                    
            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output, embodiment_id)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        return BatchFeature(data={"action_pred": actions})

    # ============================================================================ #
    # TRM Helper Methods (from gemma_pytorch_trm_v1.py)
    # ============================================================================ #
    def _trm_rms(self, t: torch.Tensor) -> torch.Tensor:
        """RMS normalization for TRM blocks."""
        return rms_norm(t, variance_epsilon=self.trm_norm_eps)

    def _trm_L_level(self, hidden_states: torch.Tensor, input_injection: torch.Tensor, cos_sin) -> torch.Tensor:
        """
        TRM L-level computation (ReasoningModule + Block pattern).
        Args:
            hidden_states: Current latent state
            input_injection: Input to inject (e.g., z_H + input_embeddings or z_L)
            cos_sin: RoPE cos/sin values
        Returns:
            Updated hidden states after attention and MLP
        """
        """
        # [TRM: ReasoningModule.forward] hidden_states = hidden_states + input_injection
        hs = hidden_states + input_injection
        # [TRM: Block.forward] Self-Attention(with RoPE) -> Post-Norm
        attn_out = self.trm_attn(cos_sin=cos_sin, hidden_states=hs)
        hs = self._trm_rms(hs + attn_out)
        # [TRM: Block.forward] SwiGLU(MLP) -> Post-Norm
        mlp_out = self.trm_mlp(hs)
        hs = self._trm_rms(hs + mlp_out)
        return hs
        """
        
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward
        
        hs = hidden_states + input_injection
        attn_out = torch.utils.checkpoint.checkpoint(
            create_custom_forward(self.trm_attn),
            cos_sin,
            hs,
            use_reentrant=False
        )
        hs = self._trm_rms(hs + attn_out)
        mlp_out = torch.utils.checkpoint.checkpoint(
            create_custom_forward(self.trm_mlp),
            hs,
            use_reentrant=False
        )
        hs = self._trm_rms(hs + mlp_out)
        return hs
        
    # ============================================================================ #

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
