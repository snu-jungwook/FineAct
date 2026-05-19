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

from .cross_attention_dit import DiT, SelfAttentionTransformer

# ============================================================================ #
# QFormer Helper Functions and Classes (with optional SigLIP VL fusion)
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
        if self.use_self_attn:
            q_norm = self.norm1(queries) if self.use_norm else queries
            attn_out, _ = self.self_attn(q_norm, q_norm, q_norm)
            queries = queries + attn_out if self.use_residual else attn_out

        if self.use_cross_attn:
            q_norm = self.norm2(queries) if self.use_norm else queries
            key_padding_mask = (context_mask == 0) if context_mask is not None else None
            attn_out, _ = self.cross_attn(q_norm, context, context, key_padding_mask=key_padding_mask)
            queries = queries + attn_out if self.use_residual else attn_out

        if self.use_mlp:
            q_norm = self.norm3(queries) if self.use_norm else queries
            mlp_out = self.mlp(q_norm)
            queries = queries + mlp_out if self.use_residual else mlp_out

        return queries


class QFormer(nn.Module):
    """Q-former module that takes raw SigLIP vision + text tokens, projects them,
    fuses them with a 4-layer self-attention transformer, and then runs cross-attention
    with learnable queries.

    All trainable parameters of the SigLIP→QFormer pipeline (projection,
    fusion transformer, query tokens, cross-attention layers) live inside this module
    so that `freeze_qformer_parameters()` freezes the entire QFormer input stack at once.
    """

    def __init__(
        self,
        num_queries,
        hidden_dim,
        num_layers,
        num_heads,
        dropout=0.0,
        mlp_ratio=4.0,
        use_self_attn=True,
        use_cross_attn=True,
        use_mlp=True,
        use_norm=True,
        use_residual=True,
        use_vl_fusion=False,
        vision_embed_dim=1024,
        text_embed_dim=1024,
        fusion_num_layers=4,
        fusion_num_heads=8,
        fusion_head_dim=192,
        fusion_dropout=0.0,
        model_dtype="float32",
        images_per_batch=3,
    ):
        super().__init__()
        self.use_vl_fusion = use_vl_fusion
        self.images_per_batch = images_per_batch
        self.query_tokens = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        self.layers = nn.ModuleList([
            QFormerLayer(hidden_dim, num_heads, dropout, mlp_ratio,
                        use_self_attn, use_cross_attn, use_mlp, use_norm, use_residual)
            for _ in range(num_layers)
        ])
        if use_vl_fusion:
            if fusion_head_dim * fusion_num_heads != hidden_dim:
                raise ValueError(
                    f"VL fusion inner dim mismatch: {fusion_head_dim} * {fusion_num_heads} != {hidden_dim}"
                )
            # SigLIP→fusion-transformer entry: skip the projection entirely when the
            # token dim already matches the fusion-transformer hidden dim.
            self.vl_vision_proj = (
                nn.Identity() if vision_embed_dim == hidden_dim
                else nn.Linear(vision_embed_dim, hidden_dim)
            )
            self.vl_text_proj = (
                nn.Identity() if text_embed_dim == hidden_dim
                else nn.Linear(text_embed_dim, hidden_dim)
            )
            self.vl_fusion_transformer = SelfAttentionTransformer(
                num_attention_heads=fusion_num_heads,
                attention_head_dim=fusion_head_dim,
                output_dim=hidden_dim,
                num_layers=fusion_num_layers,
                dropout=fusion_dropout,
                attention_bias=True,
                activation_fn="gelu-approximate",
                upcast_attention=False,
                max_num_positional_embeddings=1024,
                compute_dtype=getattr(torch, model_dtype),
                final_dropout=False,
                positional_embeddings="sinusoidal",
            )

    def forward(self, vision_tokens=None, text_tokens=None, text_attention_mask=None,
                context=None, context_mask=None):
        """
        VL-fusion path (use_vl_fusion=True): pass vision_tokens, text_tokens, text_attention_mask;
            the module concatenates projected vision + text tokens, runs a 4-layer self-attention
            transformer, and uses the result as the cross-attention context.
        Plain path (use_vl_fusion=False): pass context (+ context_mask) directly.
        """
        if self.use_vl_fusion and vision_tokens is not None and text_tokens is not None:
            text_batch_size = text_tokens.shape[0]
            vision_batch_size = vision_tokens.shape[0]
            num_vision_tokens_per_image = vision_tokens.shape[1]
            vision_dim = vision_tokens.shape[2]

            max_images_per_batch = vision_batch_size // text_batch_size
            vision_tokens = vision_tokens.view(
                text_batch_size, max_images_per_batch, num_vision_tokens_per_image, vision_dim
            )
            num_images_to_use = min(self.images_per_batch, max_images_per_batch)
            vision_tokens = vision_tokens[:, :num_images_to_use, :, :]
            vision_tokens = vision_tokens.view(
                text_batch_size, num_images_to_use * num_vision_tokens_per_image, vision_dim
            )

            vision_proj = self.vl_vision_proj(vision_tokens)
            text_proj = self.vl_text_proj(text_tokens)
            fused = torch.cat((vision_proj, text_proj), dim=1)
            context = self.vl_fusion_transformer(fused)
            if text_attention_mask is not None:
                vision_mask = torch.ones(
                    vision_proj.shape[:2],
                    device=vision_proj.device,
                    dtype=text_attention_mask.dtype,
                )
                context_mask = torch.cat((vision_mask, text_attention_mask), dim=1)
            else:
                context_mask = None

        B = context.shape[0]
        queries = self.query_tokens.unsqueeze(0).expand(B, -1, -1)
        for layer in self.layers:
            queries = layer(queries, context, context_mask)
        return queries

# ============================================================================ #


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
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
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        B, T, _ = actions.shape
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )
        a_emb = self.W1(actions, cat_ids)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """Non-CTF variant of FlowmatchingActionHead that consumes SigLIP2 vision/text
    tokens for the QFormer pathway. Stage2 still uses the VLM backbone features as
    DiT cross-attention context, identical to the non-siglip non-CTF variant."""

    add_pos_embed: bool = field(default=True, metadata={"help": "Whether to add positional embedding"})
    model_dtype: str = field(default="float32", metadata={"help": "Model data type."})
    diffusion_model_cfg: dict = field(default=None, metadata={"help": "Diffusion model configuration."})
    input_embedding_dim: int = field(default=1536, metadata={"help": "Input embedding channel dimension."})
    backbone_embedding_dim: int = field(default=1536, metadata={"help": "Backbone embedding channel dimension."})

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(default=0.999, metadata={"help": "Flow matching noise Beta distribution s."})
    num_timestep_buckets: int = field(default=1000, metadata={"help": "Number of timestep discretization buckets."})
    num_inference_timesteps: int = field(default=None, metadata={"help": "Number of inference steps for noise diffusion."})
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(default=True, metadata={"help": "Whether to tune the diffusion model."})
    load_pretrained_det_decode_layer_path: str = field(default=None, metadata={"help": "Path to pretrained detection model."})
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(default=32, metadata={"help": "Number of target vision tokens."})
    flare_loss_lambda: float = field(default=1.0, metadata={"help": "Lambda for the flare loss."})
    flare_align_layers: int = field(default=12, metadata={"help": "Layer number from DiT layers to align (Max 16)."})

    image_count: int = field(default=1, metadata={"help": "Number of images to use for training."})
    video_only: bool = field(default=False, metadata={"help": "Whether to only use video for training."})

    # Q-former config
    use_qformer: bool = field(default=False, metadata={"help": "Whether to use Q-former for reasoning."})
    qformer_loss_lambda: float = field(default=0.2, metadata={"help": "Lambda for the Q-former loss."})
    num_qformer_queries: int = field(default=64, metadata={"help": "Number of QFormer query tokens."})
    num_reasoning_tokens: int = field(default=64, metadata={"help": "Number of reasoning tokens (DiT input)."})
    qformer_align_layers: int = field(default=12, metadata={"help": "Layer number from DiT layers to align for Q-former (Max 16)."})
    qformer_num_layers: int = field(default=4, metadata={"help": "Number of Q-former layers."})
    qformer_num_heads: int = field(default=8, metadata={"help": "Number of attention heads in Q-former."})
    qformer_dropout: float = field(default=0.0, metadata={"help": "Dropout rate in Q-former."})
    qformer_mlp_ratio: float = field(default=4.0, metadata={"help": "MLP expansion ratio in Q-former."})

    qformer_use_self_attn: bool = field(default=True, metadata={"help": "Whether to use self-attention in Q-former."})
    qformer_use_cross_attn: bool = field(default=True, metadata={"help": "Whether to use cross-attention in Q-former."})
    qformer_use_mlp: bool = field(default=True, metadata={"help": "Whether to use MLP/FFN in Q-former."})
    qformer_use_norm: bool = field(default=True, metadata={"help": "Whether to use layer normalization in Q-former."})
    qformer_use_residual: bool = field(default=True, metadata={"help": "Whether to use residual connections in Q-former."})

    # Q-former SigLIP VL fusion
    qformer_use_siglip_vl_fusion: bool = field(default=True, metadata={"help": "Whether to fuse SigLIP vision+text tokens before Q-former cross-attn."})
    qformer_vl_fusion_num_layers: int = field(default=4, metadata={"help": "Number of self-attention layers for VL fusion."})
    qformer_vl_fusion_num_heads: int = field(default=8, metadata={"help": "Number of heads for VL fusion self-attention."})
    qformer_vl_fusion_head_dim: int = field(default=128, metadata={"help": "Head dimension for VL fusion self-attention."})
    qformer_vl_fusion_dropout: float = field(default=0.0, metadata={"help": "Dropout for VL fusion transformer."})

    qformer_hidden_dim: int = field(default=1024, metadata={"help": "Hidden dimension for QFormer query tokens and internal processing."})
    qformer_vision_embed_dim: int = field(default=1024, metadata={"help": "Vision embedding dimension for VL fusion projection."})
    qformer_text_embed_dim: int = field(default=1024, metadata={"help": "Text embedding dimension for VL fusion projection."})

    siglip2_images_per_batch: int = field(default=3, metadata={"help": "Number of images per batch (e.g., 3 for multi-view, 1 for single view)."})

    # Two-stage training
    training_stage: str = field(default="stage2", metadata={"help": "Training stage: 'stage1' or 'stage2'"})
    freeze_qformer_stage2: bool = field(default=False, metadata={"help": "Whether to freeze QFormer in stage2"})

    qformer_input_time: str = field(default="current", metadata={"help": "Input time for Q-former: 'current' or 'future'"})
    flare_input_time: str = field(default="future", metadata={"help": "Input time for FLARE: 'future' or 'current'"})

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
        # Q-former (with optional SigLIP VL fusion)
        # ============================================================================ #
        self.use_qformer = config.use_qformer
        self.use_qformer_vl_fusion = config.qformer_use_siglip_vl_fusion
        if self.use_qformer:
            self.qformer = QFormer(
                num_queries=config.num_qformer_queries,
                hidden_dim=config.qformer_hidden_dim,
                num_layers=config.qformer_num_layers,
                num_heads=config.qformer_num_heads,
                dropout=config.qformer_dropout,
                mlp_ratio=config.qformer_mlp_ratio,
                use_self_attn=config.qformer_use_self_attn,
                use_cross_attn=config.qformer_use_cross_attn,
                use_mlp=config.qformer_use_mlp,
                use_norm=config.qformer_use_norm,
                use_residual=config.qformer_use_residual,
                use_vl_fusion=self.use_qformer_vl_fusion,
                vision_embed_dim=config.qformer_vision_embed_dim,
                text_embed_dim=config.qformer_text_embed_dim,
                fusion_num_layers=config.qformer_vl_fusion_num_layers,
                fusion_num_heads=config.qformer_vl_fusion_num_heads,
                fusion_head_dim=config.qformer_vl_fusion_head_dim,
                fusion_dropout=config.qformer_vl_fusion_dropout,
                model_dtype=config.model_dtype,
                images_per_batch=config.siglip2_images_per_batch,
            )
            print(f"Q-former enabled with {config.num_qformer_queries} query tokens")
            print(f"Q-former layers: {config.qformer_num_layers}, heads: {config.qformer_num_heads}")
            print(f"Q-former dimensions - hidden: {config.qformer_hidden_dim}, vision: {config.qformer_vision_embed_dim}, text: {config.qformer_text_embed_dim}")
            print(f"Q-former images_per_batch: {config.siglip2_images_per_batch}")

            # QFormer queries are qformer_hidden_dim (e.g. 1024 to match SigLIP-large).
            # DiT cross-attention expects backbone_embedding_dim (e.g. 2048 for GR00T-N1.5).
            # When the two differ, project QFormer output up to DiT's cross-attention dim
            # for the stage1 DiT cross-attn path. Stage2 doesn't use this (DiT context is
            # the VLM backbone), and the QFormer alignment loss in stage2 runs in QFormer's
            # native dim (qformer_hidden_dim), so reasoning_projector still projects to
            # qformer_hidden_dim below.
            if config.qformer_hidden_dim != config.backbone_embedding_dim:
                self.qformer_to_dit_proj = nn.Linear(
                    config.qformer_hidden_dim, config.backbone_embedding_dim
                )
            else:
                self.qformer_to_dit_proj = nn.Identity()

        if config.num_reasoning_tokens > 0:
            self.reasoning_tokens = nn.Embedding(config.num_reasoning_tokens, self.input_embedding_dim)
            nn.init.normal_(self.reasoning_tokens.weight, mean=0.0, std=0.02)

            self.reasoning_projector = nn.Sequential(
                nn.Linear(self.input_embedding_dim, config.qformer_hidden_dim),
                nn.SiLU(),
                nn.Linear(config.qformer_hidden_dim, config.qformer_hidden_dim),
                nn.SiLU(),
                nn.Linear(config.qformer_hidden_dim, config.qformer_hidden_dim)
            )
            print(f"Reasoning tokens enabled: {config.num_reasoning_tokens} tokens for DiT")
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

        self.action_loss = None
        self.flare_loss = None
        self.trm_action_loss = None
        self.trm_reasoning_loss = None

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
        if not tune_projector and not tune_diffusion_model:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    print(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No action head trainable parameters found.")

    def _init_weights(self, module, name):
        if "weight" in name:
            init.kaiming_uniform_(module, a=math.sqrt(5))
        if "bias" in name:
            weight_name = name.replace("bias", "weight")
            weight = self.get_parameter(weight_name)
            fan_in, _ = init._calculate_fan_in_and_fan_out(weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            init.uniform_(module, -bound, bound)

    def freeze_qformer_parameters(self):
        """Freeze the entire QFormer module (queries + cross-attn layers + VL fusion proj/transformer)."""
        if self.use_qformer:
            for param in self.qformer.parameters():
                param.requires_grad = False
            print("QFormer (including VL fusion) frozen")

    def unfreeze_qformer_parameters(self):
        if self.use_qformer:
            for param in self.qformer.parameters():
                param.requires_grad = True
            print("QFormer (including VL fusion) unfrozen")

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        if self.training_stage == "stage2":
            backbone_features = self.vlln(backbone_features)
            backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def _run_qformer(self, source: BatchFeature):
        """Run QFormer on either SigLIP fused tokens (preferred when use_vl_fusion=True)
        or backbone features (fallback)."""
        if self.use_qformer_vl_fusion and "siglip2_vision_tokens" in source:
            return self.qformer(
                vision_tokens=source["siglip2_vision_tokens"],
                text_tokens=source["siglip2_text_tokens"],
                text_attention_mask=source.get("siglip2_text_attention_mask"),
            )
        else:
            return self.qformer(
                context=source["backbone_features"],
                context_mask=source.get("backbone_attention_mask"),
            )

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature, future_backbone_output: Optional[BatchFeature]) -> BatchFeature:
        # ============================================================================ #
        # QFormer: reasoning tokens from SigLIP (or VLM) input
        # ============================================================================ #
        qformer_loss_cos = None
        qformer_y_pred = None
        if self.use_qformer:
            if self.config.qformer_input_time == "future" and future_backbone_output is not None:
                qformer_source = future_backbone_output
            else:
                qformer_source = backbone_output
            qformer_y_pred = self._run_qformer(qformer_source)

        # ============================================================================ #
        # Stage2-only: VLM features go through vlln + vl_self_attention.
        # Stage1: skip vlln/vl_self_attention (frozen, not used in loss).
        # ============================================================================ #
        if self.training_stage == "stage2":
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

            vl_embs = backbone_output.backbone_features
            device = vl_embs.device

        if self.training_stage == "stage1" and self.use_qformer:
            # Stage1: DiT cross-attends to QFormer queries.
            # Project QFormer output (qformer_hidden_dim, e.g. 1024) to DiT cross-attn dim
            # (backbone_embedding_dim, e.g. 2048). No-op when the two already match.
            encoder_hidden_states = self.qformer_to_dit_proj(qformer_y_pred)
            encoder_attention_mask = None
            vl_embs = encoder_hidden_states
        else:
            # Stage2 (or stage1 without qformer): DiT cross-attends to VLM features
            encoder_hidden_states = vl_embs
            encoder_attention_mask = backbone_output.backbone_attention_mask

        device = encoder_hidden_states.device
        embodiment_id = action_input.embodiment_id

        state_features = self.state_encoder(action_input.state, embodiment_id)

        actions = action_input.action
        B = actions.shape[0]
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]

        noisy_trajectory = (1 - t) * noise + t * actions
        if self.config.video_only:
            noisy_trajectory = noise

        velocity = actions - noise

        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)

        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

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
                sa_embs = torch.cat((state_features, action_features), dim=1)

        dit_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=(self.training_stage == "stage2"),
        )

        if self.training_stage == "stage2" and isinstance(dit_output, tuple):
            model_output, model_hidden_states = dit_output
        else:
            model_output = dit_output
            model_hidden_states = None

        # ============================================================================ #
        # Loss
        # ============================================================================ #
        if self.training_stage == "stage1":
            pred = self.action_decoder(model_output, embodiment_id)
            pred_actions = pred[:, -actions.shape[1]:]
            action_mask = action_input.action_mask
            loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
            loss = loss.sum() / action_mask.sum()
            if self.config.video_only:
                loss *= 0.0
            total_loss = loss
            self.action_loss = 0.0
            self.flare_loss = 0.0
            self.trm_reasoning_loss = 0.0
            self.trm_action_loss = loss

        elif self.training_stage == "stage2":
            flare_hidden_states = model_hidden_states[self.config.flare_align_layers]
            if self.use_qformer:
                num_to_skip = actions.shape[1] + self.config.num_reasoning_tokens
                flare_hidden_states = flare_hidden_states[:, -(num_to_skip + self.config.num_target_vision_tokens):-num_to_skip, :]
            else:
                flare_hidden_states = flare_hidden_states[:, -actions.shape[1]-self.config.num_target_vision_tokens:-actions.shape[1], :]

            align_flare_hidden_states = None
            if self.config.num_target_vision_tokens > 0:
                align_flare_hidden_states = self.flare_projector(flare_hidden_states)

                if self.config.flare_input_time == "current":
                    flare_source = backbone_output
                else:
                    flare_source = future_backbone_output

                if flare_source.raw_vit_embeds.shape[0] == B * 3:
                    vision_target = flare_source.raw_vit_embeds[0::3]
                    vision_target_2 = flare_source.raw_vit_embeds[1::3]
                    vision_target_3 = flare_source.raw_vit_embeds[2::3]
                elif flare_source.raw_vit_embeds.shape[0] == B * 2:
                    vision_target = flare_source.raw_vit_embeds[0::2]
                    vision_target_2 = flare_source.raw_vit_embeds[1::2]
                    vision_target_3 = None
                elif flare_source.raw_vit_embeds.shape[0] == B:
                    vision_target = flare_source.raw_vit_embeds
                    vision_target_2 = None
                    vision_target_3 = None

            if self.use_qformer and qformer_y_pred is not None and self.config.num_reasoning_tokens > 0:
                reasoning_hidden_states = model_hidden_states[self.config.qformer_align_layers]
                reasoning_hidden_states = reasoning_hidden_states[:, -(actions.shape[1] + self.config.num_reasoning_tokens):-actions.shape[1], :]
                align_reasoning_hidden_states = self.reasoning_projector(reasoning_hidden_states)
                qformer_loss_cos = -F.cosine_similarity(align_reasoning_hidden_states, qformer_y_pred, dim=-1)
                qformer_loss_cos = qformer_loss_cos.mean() * self.config.qformer_loss_lambda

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
                flare_loss = 0.0

            pred = self.action_decoder(model_output, embodiment_id)
            pred_actions = pred[:, -actions.shape[1]:]
            action_mask = action_input.action_mask
            loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
            loss = loss.sum() / action_mask.sum()

            if self.config.video_only:
                loss *= 0.0

            total_loss = loss
            self.action_loss = loss
            self.trm_action_loss = 0.0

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

        return BatchFeature(data={"loss": total_loss})

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature, save_latents: bool = False, latent_save_dir: str = "./trm_latents") -> BatchFeature:
        if self.training_stage == "stage1":
            qformer_y_pred = self._run_qformer(backbone_output)
            encoder_hidden_states = self.qformer_to_dit_proj(qformer_y_pred)
            encoder_attention_mask = None
        else:
            backbone_output = self.process_backbone_output(backbone_output)
            encoder_hidden_states = backbone_output.backbone_features
            encoder_attention_mask = backbone_output.backbone_attention_mask

        vl_embs = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        state_features = self.state_encoder(action_input.state, embodiment_id)

        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        for t in range(num_steps):
            t_cont = t / float(num_steps)
            t_discretized = int(t_cont * self.num_timestep_buckets)
            timesteps_tensor = torch.full(size=(batch_size,), fill_value=t_discretized, device=device)
            action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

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
                    sa_embs = torch.cat((state_features, reasoning_tokens, action_features), dim=1)
                else:
                    sa_embs = torch.cat((state_features, action_features), dim=1)

            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output, embodiment_id)
            pred_velocity = pred[:, -self.action_horizon:]
            actions = actions + dt * pred_velocity

        return BatchFeature(data={"action_pred": actions})

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
