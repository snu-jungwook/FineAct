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
import math
import numpy as np
from torch.nn import init

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature
from typing import Optional
from gr00t.model.action_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)
from gr00t.model.trm.layers import rms_norm, LinearSwish, SwiGLU, Attention, RotaryEmbedding, CosSin, CastedEmbedding, CastedLinear
from gr00t.model.trm.common import trunc_normal_init_
from .cross_attention_dit import DiT, SelfAttentionTransformer

# ============================================================================ #
# TRM Helper Functions and Classes 
# ============================================================================ #

# ============================================================================ #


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
                key_padding_mask = (context_mask == 0)  # True for padding positions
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
                 use_norm=True, use_residual=True,
                 recursion_count=1, recursion_start_layer=0, recursion_end_layer=-1,
                 recursion_count_scaling=1):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        self.layers = nn.ModuleList([
            QFormerLayer(hidden_dim, num_heads, dropout, mlp_ratio,
                        use_self_attn, use_cross_attn, use_mlp, use_norm, use_residual)
            for _ in range(num_layers)
        ])
        
        # Recursion config
        self.recursion_count = recursion_count
        self.recursion_count_scaling = recursion_count_scaling
        self.recursion_start_layer = recursion_start_layer
        self.recursion_end_layer = recursion_end_layer if recursion_end_layer >= 0 else num_layers - 1
        
        # Validate recursion config
        assert 0 <= self.recursion_start_layer <= self.recursion_end_layer < num_layers, \
            f"Invalid recursion layer range: start={self.recursion_start_layer}, end={self.recursion_end_layer}, num_layers={num_layers}"
        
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
        
        # Execute layers before recursion
        for i in range(self.recursion_start_layer):
            queries = self.layers[i](queries, context, context_mask)
        
        # Execute recursive layers multiple times
        for _ in range(self.recursion_count):
            for i in range(self.recursion_start_layer, self.recursion_end_layer + 1):
                queries = self.layers[i](queries, context, context_mask)
        
        # Execute layers after recursion
        for i in range(self.recursion_end_layer + 1, len(self.layers)):
            queries = self.layers[i](queries, context, context_mask)
        
        return queries
    
    def forward_with_scaling(self, context, context_mask=None):
        """
        Execute Q-former twice with different recursion counts (similar to TRM dual supervision).
        Args:
            context: (B, L, D) context features
            context_mask: (B, L) attention mask where 1=valid, 0=pad
        Returns:
            queries_1: (B, K, D) output from first pass (base recursion_count)
            queries_2: (B, K, D) output from second pass (recursion_count_scaling)
        """
        B = context.shape[0]
        
        # First pass: use base recursion_count
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)
        
        # Execute layers before recursion
        for i in range(self.recursion_start_layer):
            queries = self.layers[i](queries, context, context_mask)
        
        # Execute recursive layers with base recursion_count
        for _ in range(self.recursion_count):
            for i in range(self.recursion_start_layer, self.recursion_end_layer + 1):
                queries = self.layers[i](queries, context, context_mask)
        
        # Execute layers after recursion
        for i in range(self.recursion_end_layer + 1, len(self.layers)):
            queries = self.layers[i](queries, context, context_mask)
        
        queries_1 = queries
        
        # Second pass: use recursion_count_scaling (starting from queries_1)
        queries = queries_1.clone()
        
        # Execute recursive layers with recursion_count_scaling
        for _ in range(self.recursion_count_scaling):
            for i in range(self.recursion_start_layer, self.recursion_end_layer + 1):
                queries = self.layers[i](queries, context, context_mask)
        
        # Execute layers after recursion (for second pass)
        for i in range(self.recursion_end_layer + 1, len(self.layers)):
            queries = self.layers[i](queries, context, context_mask)
        
        queries_2 = queries
        
        return queries_1, queries_2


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

    image_count: int = field(default=1, metadata={"help": "Number of images to use for training."})
    video_only: bool = field(default=False, metadata={"help": "Whether to only use video for training."})

    # Q-former config for reasoning
    use_qformer: bool = field(default=False, metadata={"help": "Whether to use Q-former for reasoning."})
    qformer_loss_lambda: float = field(default=0.2, metadata={"help": "Lambda for the Q-former loss."})
    num_reasoning_tokens: int = field(default=10, metadata={"help": "Number of reasoning tokens (Q-former queries)."})
    qformer_align_layers: int = field(default=12, metadata={"help": "Layer number from DiT layers to align for Q-former (Max 16)."})
    qformer_num_layers: int = field(default=2, metadata={"help": "Number of Q-former layers."})
    qformer_num_heads: int = field(default=8, metadata={"help": "Number of attention heads in Q-former."})
    qformer_dropout: float = field(default=0.0, metadata={"help": "Dropout rate in Q-former."})
    qformer_mlp_ratio: float = field(default=4.0, metadata={"help": "MLP expansion ratio in Q-former."})
    
    # Q-former internal operation controls
    qformer_use_self_attn: bool = field(default=True, metadata={"help": "Whether to use self-attention in Q-former."})
    qformer_use_cross_attn: bool = field(default=True, metadata={"help": "Whether to use cross-attention in Q-former."})
    qformer_use_mlp: bool = field(default=True, metadata={"help": "Whether to use MLP/FFN in Q-former."})
    qformer_use_norm: bool = field(default=True, metadata={"help": "Whether to use layer normalization in Q-former."})
    qformer_use_residual: bool = field(default=True, metadata={"help": "Whether to use residual connections in Q-former."})
    
    # Q-former recursion config
    qformer_recursion_count: int = field(default=1, metadata={"help": "Number of times to recursively execute the specified layers."})
    qformer_recursion_start_layer: int = field(default=0, metadata={"help": "Start layer index for recursion (inclusive)."})
    qformer_recursion_end_layer: int = field(default=-1, metadata={"help": "End layer index for recursion (inclusive, -1 means last layer)."})
    qformer_recursion_count_scaling: int = field(default=1, metadata={"help": "Number of recursion cycles for second pass (scaling)."})
    qformer_loss_lambda_scaling: float = field(default=0.2, metadata={"help": "Lambda for the Q-former scaling loss."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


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

        self.model = DiT(**config.diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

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
            # Reasoning tokens (used in sa_embs concatenation for DiT)
            self.reasoning_tokens = nn.Embedding(config.num_reasoning_tokens, self.input_embedding_dim)
            nn.init.normal_(self.reasoning_tokens.weight, mean=0.0, std=0.02)
            
            # Q-former for extracting reasoning features from backbone
            self.qformer = QFormer(
                num_queries=config.num_reasoning_tokens,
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
                recursion_count=config.qformer_recursion_count,
                recursion_start_layer=config.qformer_recursion_start_layer,
                recursion_end_layer=config.qformer_recursion_end_layer,
                recursion_count_scaling=config.qformer_recursion_count_scaling,
            )
            
            # Projector for aligning DiT reasoning hidden states with Q-former output
            self.reasoning_projector = nn.Sequential(
                nn.Linear(self.input_embedding_dim, config.backbone_embedding_dim),
                nn.SiLU(),
                nn.Linear(config.backbone_embedding_dim, config.backbone_embedding_dim),
                nn.SiLU(),
                nn.Linear(config.backbone_embedding_dim, config.backbone_embedding_dim)
            )
            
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
        self.trm_reasoning_loss = None
        # ======================================================================== #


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

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature, future_backbone_output: Optional[BatchFeature]) -> BatchFeature:
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        # ============================================================================ #
        # Q-former Execution: Extract reasoning tokens from backbone features (dual pass)
        # ============================================================================ #
        qformer_loss_cos = None
        qformer_loss_cos_scaling = None
        qformer_y_pred = None
        qformer_y_pred_scaling = None
        if self.use_qformer:
            # Use Q-former to extract K reasoning queries from backbone features (dual pass)
            # Input: backbone_features (B, L, D), attention_mask (B, L)
            qformer_y_pred, qformer_y_pred_scaling = self.qformer.forward_with_scaling(
                context=backbone_output["backbone_features"],
                context_mask=backbone_output["backbone_attention_mask"]
            )  # Output: (B, K, D) for both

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

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Embed noised action trajectory.
        actions = action_input.action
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
            if self.use_qformer:
                reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                sa_embs = torch.cat((state_features, future_tokens, reasoning_tokens, action_features), dim=1)
            else:
                sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
        else:
            if self.use_qformer:
                reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                sa_embs = torch.cat((state_features, reasoning_tokens, action_features), dim=1)
            else:
                sa_embs = torch.cat((state_features,  action_features), dim=1)


        vl_attn_mask = backbone_output.backbone_attention_mask

        model_output, model_hidden_states = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=vl_attn_mask,
            timestep=t_discretized,
            return_all_hidden_states=True,  # NOTE (YL): not using flare now
        )

        # ============================================================================ #
        # Extract hidden states from DiT at specified layers
        # ============================================================================ #
        # FLARE: extract future_tokens hidden states (from the end)
        # Position from end: ... + future_tokens(num_future) + reasoning_tokens(num_reasoning) + actions(num_actions)
        
        align_flare_hidden_states = None
        if self.config.num_target_vision_tokens > 0:
            
            flare_hidden_states = model_hidden_states[self.config.flare_align_layers]
            if self.use_qformer:
                # When Q-former is enabled: need to skip both reasoning_tokens and actions
                num_to_skip = actions.shape[1] + self.config.num_reasoning_tokens
                flare_hidden_states = flare_hidden_states[:, -(num_to_skip + self.config.num_target_vision_tokens):-num_to_skip, :]
            else:
                # Original FLARE: only skip actions
                flare_hidden_states = flare_hidden_states[:, -actions.shape[1]-self.config.num_target_vision_tokens:-actions.shape[1], :]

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
        if self.use_qformer:
            reasoning_hidden_states = model_hidden_states[self.config.qformer_align_layers]
            # Read from the end: skip actions, then read reasoning tokens
            reasoning_hidden_states = reasoning_hidden_states[:, -(actions.shape[1] + self.config.num_reasoning_tokens):-actions.shape[1], :]
            
            # Project through reasoning_projector
            align_reasoning_hidden_states = self.reasoning_projector(reasoning_hidden_states)
            
            # GT is qformer_y_pred (B, K, backbone_embedding_dim) from Q-former (first pass)
            # Calculate cosine similarity loss for first pass
            qformer_loss_cos = -F.cosine_similarity(align_reasoning_hidden_states.detach(), qformer_y_pred, dim=-1)
            qformer_loss_cos = qformer_loss_cos.mean() * self.config.qformer_loss_lambda
            
            # Calculate cosine similarity loss for second pass (scaling)
            qformer_loss_cos_scaling = -F.cosine_similarity(align_reasoning_hidden_states, qformer_y_pred_scaling.detach(), dim=-1)
            qformer_loss_cos_scaling = qformer_loss_cos_scaling.mean() * self.config.qformer_loss_lambda_scaling
        # ============================================================================ #

        # print("flare_hidden_states has nan", torch.isnan(flare_hidden_states).any())
        # print("align_flare_hidden_states has nan", torch.isnan(align_flare_hidden_states).any())

        
        
        # if future_backbone_output.raw_vit_embeds.shape[0] % 3 == 0:
        #     align_target = future_backbone_output.raw_vit_embeds[0::3]
        # else:
        #     align_target = future_backbone_output.raw_vit_embeds[0::2]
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
                
                
        #patch_h = int((align_target.shape[1] // self.config.image_count) ** 0.5)

        # if self.config.num_target_vision_tokens == 64:
        #     patch_h = int(align_target.shape[1] ** 0.5)
        #     align_target = align_target.view(align_target.shape[0], patch_h, patch_h, -1)
        #     align_target = align_target.permute(0, 3, 1, 2)
        #     align_target = F.avg_pool2d(align_target, kernel_size=2, stride=2)
        #     align_target = align_target.permute(0, 2, 3, 1).view(align_target.shape[0], 64, -1)

        # print("align_flare_hidden_states", align_flare_hidden_states.shape)
        # print("align_target", align_target.shape)

        # future_tokens torch.Size([16, 32, 1536])
        # backbone_features torch.Size([16, 560, 2048])
        # backbone_attention_mask torch.Size([16, 560])
        # 17

        # print(align_flare_hidden_states.shape, align_target.shape)
        # exit()

        # print("align_flare_hidden_states", align_flare_hidden_states.shape)
        # print("align_target", align_target.shape)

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

        if self.config.video_only:
            loss *= 0.0

        # ============================================================================ #
        # Combine losses: action loss + FLARE loss + Q-former loss (dual)
        # ============================================================================ #
        if qformer_loss_cos is None:
            qformer_loss_cos = 0.0
        if qformer_loss_cos_scaling is None:
            qformer_loss_cos_scaling = 0.0
        total_loss = loss + flare_loss + qformer_loss_cos + qformer_loss_cos_scaling
        # ============================================================================ #
        self.action_loss = loss
        self.flare_loss = flare_loss
        self.trm_reasoning_loss = qformer_loss_cos_scaling
        self.trm_action_loss = qformer_loss_cos
        # print("pred_actions has nan", torch.isnan(pred_actions).any())
        # print("velocity has nan", torch.isnan(velocity).any())

        # print("align_flare_hidden_states has nan", torch.isnan(align_flare_hidden_states).any())
        # print("align_target has nan", torch.isnan(align_target).any())

        # print("flare_loss", flare_loss)
        # print("loss", loss)
        # exit()
        # print("align_flare_hidden_states", align_flare_hidden_states.shape)
        # print("align_target", align_target.shape)
        # exit()

        # Final loss is already computed above (total_loss = loss + flare_loss + qformer_loss)
        output_dict = {
            "loss": total_loss,
            #"action_loss": loss,
            #"flare_loss": flare_loss,
            #"qformer_loss": qformer_loss_cos
        }
        return BatchFeature(data=output_dict)

    def save_qformer_latents(self, backbone_output: BatchFeature, save_dir: str = "./qformer_latents"):
        """
        Save Q-former latents during inference for analysis.
        
        Args:
            backbone_output: Backbone features from vision-language model
            save_dir: Directory to save latent files
        """
        if not self.use_qformer:
            print("Q-former is not enabled. Skipping latent saving.")
            return
        import os, time, numpy as np
        os.makedirs(save_dir, exist_ok=True)
        
        # Extract Q-former output
        qformer_output = self.qformer(
            context=backbone_output["backbone_features"],
            context_mask=backbone_output["backbone_attention_mask"]
        )
        
        # Save to file
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(save_dir, f"qformer_latents_{timestamp}.npz")
        
        B, K, D = qformer_output.shape
        save_dict = {
            'qformer_output': qformer_output.detach().float().cpu().numpy(),
            'B': B,
            'K': K,
            'D': D,
        }
        
        np.savez_compressed(save_path, **save_dict)
        print(f"Saved Q-former latents to {save_path}")
        print(f"Shape: B={B}, K={K}, D={D}")

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature, save_latents: bool = False, latent_save_dir: str = "./qformer_latents") -> BatchFeature:

        # Save Q-former latents if requested
        if save_latents and self.use_qformer:
            self.save_qformer_latents(backbone_output, save_dir=latent_save_dir)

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



    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
