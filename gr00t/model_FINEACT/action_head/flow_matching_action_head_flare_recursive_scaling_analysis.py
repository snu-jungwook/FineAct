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
import json
import os
import time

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
from .similarity_metrics import compute_comprehensive_similarity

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

    # TRM config
    use_trm: bool = field(default=False, metadata={"help": "Whether to use TRM for reasoning."})
    trm_loss_lambda: float = field(default=0.2, metadata={"help": "Lambda for the TRM loss."})
    num_reasoning_tokens: int = field(default=10, metadata={"help": "Number of reasoning tokens."})
    trm_align_layers: int = field(default=12, metadata={"help": "Layer number from DiT layers to align for TRM (Max 16)."})
    trm_H_cycles: int = field(default=3, metadata={"help": "Number of H cycles in TRM."})
    trm_L_cycles: int = field(default=6, metadata={"help": "Number of L cycles in TRM."})
    trm_N_supervision: int = field(default=1, metadata={"help": "Number of supervision steps in TRM."})
    trm_expansion: float = field(default=4.0, metadata={"help": "MLP expansion factor in TRM."})
    trm_num_heads: int = field(default=8, metadata={"help": "Number of attention heads in TRM."})
    trm_rms_norm_eps: float = field(default=1e-5, metadata={"help": "RMS norm epsilon in TRM."})
    trm_rope_theta: float = field(default=10000.0, metadata={"help": "RoPE theta in TRM."})

    trm_loss_lambda_scaling: float = field(default=0.2, metadata={"help": "Lambda for the TRM loss scaling."})
    trm_H_cycles_scaling: int = field(default=3, metadata={"help": "Number of H cycles in TRM."})
    trm_L_cycles_scaling: int = field(default=6, metadata={"help": "Number of L cycles in TRM."})
    trm_N_supervision_scaling: int = field(default=1, metadata={"help": "Number of supervision steps in TRM."})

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
        # TRM Modules (similar to FLARE but for reasoning)
        # ============================================================================ #
        # Reasoning tokens (similar to future_tokens in FLARE)
        if config.num_reasoning_tokens > 0:
            self.reasoning_tokens = nn.Embedding(config.num_reasoning_tokens, self.input_embedding_dim)
            nn.init.normal_(self.reasoning_tokens.weight, mean=0.0, std=0.02)
            print("Using reasoning tokens in TRM. num_reasoning_tokens =", config.num_reasoning_tokens)
        self.use_trm = config.use_trm
        if self.use_trm:
            
            

            # Reasoning projector (identical structure to flare_projector)
            self.reasoning_projector = nn.Sequential(
                nn.Linear(self.input_embedding_dim, self.siglip_embedding_size),
                nn.SiLU(),
                nn.Linear(self.siglip_embedding_size, self.siglip_embedding_size),
                nn.SiLU(),
                nn.Linear(self.siglip_embedding_size, self.siglip_embedding_size)
            )

            # TRM configuration
            self.trm_hidden_size = config.backbone_embedding_dim  # Use backbone embedding dim
            self.trm_num_heads = config.trm_num_heads
            self.trm_norm_eps = config.trm_rms_norm_eps
            self.trm_H_cycles = config.trm_H_cycles
            self.trm_L_cycles = config.trm_L_cycles
            self.trm_N_supervision = config.trm_N_supervision
            self.trm_rope_theta = config.trm_rope_theta
            self.trm_H_cycles_scaling = config.trm_H_cycles_scaling
            self.trm_L_cycles_scaling = config.trm_L_cycles_scaling
            print("trm_H_cycles_scaling", self.trm_H_cycles_scaling)
            print("trm_L_cycles_scaling", self.trm_L_cycles_scaling)
            self.trm_N_supervision_scaling = config.trm_N_supervision_scaling
            # TRM Attention (imported from openpi)
            self.trm_attn = Attention(
                hidden_size=self.trm_hidden_size,
                head_dim=self.trm_hidden_size // self.trm_num_heads,
                num_heads=self.trm_num_heads,
                num_key_value_heads=self.trm_num_heads,
                causal=False,
            )

            # TRM MLP (imported from openpi)
            self.trm_mlp = SwiGLU(
                hidden_size=self.trm_hidden_size,
                expansion=config.trm_expansion,
            )

            # TRM RoPE (imported from openpi)
            self.trm_rope = RotaryEmbedding(
                dim=self.trm_hidden_size // self.trm_num_heads,
                max_position_embeddings=4096,
                base=self.trm_rope_theta,
            )

            # TRM initial latent buffers
            self.register_buffer(
                "trm_H_init",
                trunc_normal_init_(torch.empty(self.trm_hidden_size, dtype=torch.float32), std=1),
                persistent=True,
            )
            self.register_buffer(
                "trm_L_init",
                trunc_normal_init_(torch.empty(self.trm_hidden_size, dtype=torch.float32), std=1),
                persistent=True,
            )

            # TRM readout: maps from backbone_embedding_dim to siglip_embedding_size
            # Output dimension matches reasoning_projector output for cosine similarity loss
            self.trm_readout = nn.Linear(self.trm_hidden_size, self.siglip_embedding_size, bias=False)

            print(f"TRM enabled with {config.num_reasoning_tokens} reasoning tokens")
            print(f"TRM H_cycles: {self.trm_H_cycles}, L_cycles: {self.trm_L_cycles}, N_supervision: {self.trm_N_supervision}")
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
        
        # ==================================Analysis Mode========================== #
        self.step_counter = 0
        self.max_steps = 100
        self.analysis_log_dir = "./analysis_logs/recursive_scaling_nft"
        os.makedirs(self.analysis_log_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.analysis_log_path = os.path.join(self.analysis_log_dir, f"similarity_analysis_{timestamp}.json")
        self.similarity_results = []
        print(f"Analysis mode: Will save similarity metrics to {self.analysis_log_path}")
        print(f"Analysis mode: Will run for {self.max_steps} steps")
        
        # Attention map logging
        self.attention_log_dir = "./analysis_logs/recursive_scaling_nft/attention_logs"
        os.makedirs(self.attention_log_dir, exist_ok=True)
        self.enable_attention_map_logging = True  # Set to True to enable attention map logging
        if self.enable_attention_map_logging:
            print(f"Attention map logging enabled. Will save to {self.attention_log_dir}")
            # Enable attention logging on DiT model
            self.model.enable_attention_logging()
        # ======================================================================== #
        # ===================== Similarity Latents Save (NEW) ===================== #
        self.save_similarity_latents = True          # 저장 on/off
        self.sim_latents_every = 1                   # N step마다 저장
        self.sim_latents_dtype = "float16"           # "float16" or "float32"
        self.sim_latents_dir = os.path.join(self.analysis_log_dir, f"sim_latents_{timestamp}")
        os.makedirs(self.sim_latents_dir, exist_ok=True)

        # DDP 중복 저장 방지: rank 0만 저장
        self._rank = int(os.environ.get("RANK", "0"))
        print(f"[SimLatents] save={self.save_similarity_latents}, every={self.sim_latents_every}, "
            f"dtype={self.sim_latents_dtype}, dir={self.sim_latents_dir}, rank={self._rank}")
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
        
        # Analysis mode: disable gradient computation for efficiency
        # But keep computation graph for loss to avoid backward() error
        is_analysis_mode = True

        # ============================================================================ #
        # TRM Execution (similar to gemma_pytorch_trm_v1.py)
        # Execute TRM right after backbone output processing
        # ============================================================================ #
        trm_loss_cos = None
        trm_y_pred = None
        trm_y_pred_scaling = None
        trm_input_x = None  # Store TRM input for similarity analysis
        if self.use_trm:
            # Input: backbone_features (B, Lx, backbone_embedding_dim)
            x = backbone_output.backbone_features #.detach()
            trm_input_x = x  # Save original input before processing
            B, Lx, Dx = x.shape

            # RoPE cos/sin preparation
            cos_sin = self.trm_rope()

            # Input embeddings (using x directly as TRM input)
            input_embeddings = x  # (B, Lx, backbone_embedding_dim)

            # Initialize z_H and z_L
            z_H_init = self.trm_H_init.to(device=x.device, dtype=x.dtype).view(1, 1, -1).expand(B, Lx, Dx).clone()
            z_L_init = self.trm_L_init.to(device=x.device, dtype=x.dtype).view(1, 1, -1).expand(B, Lx, Dx).clone()

            z_H_ds = z_H_init
            z_L_ds = z_L_init

            # Deep Supervision loop
            y_preds = []
            y_preds_scaling = []
            trm_z_H_before_readout = None  # Store z_H before readout
            trm_z_H_before_readout_scaling = None  # Store z_H before readout in scaling phase
            for ds_step in range(self.trm_N_supervision):
                # === No-grad section: Run (H_cycles - 1) iterations ===
                # Use .detach() instead of torch.no_grad() to keep parameters in DDP graph
                z_H, z_L = z_H_ds, z_L_ds
                for _ in range(max(self.trm_H_cycles - 1, 0)):
                    # L-level cycles
                    for _ in range(self.trm_L_cycles):
                        z_L = self._trm_L_level(z_L, z_H + input_embeddings, cos_sin=cos_sin).detach()
                    # H-level update
                    z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin).detach()

                # === Grad on section: Run final iteration (no detach) ===
                # L-level cycles
                for _ in range(self.trm_L_cycles):
                    z_L = self._trm_L_level(z_L, z_H + input_embeddings, cos_sin=cos_sin)
                # H-level update
                z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin)

                # Readout: map from backbone_embedding_dim to siglip_embedding_size
                # Then slice tail-K tokens as prediction
                K = self.config.num_reasoning_tokens
                w_dtype = self.trm_readout.weight.dtype
                
                # Save z_H before readout for similarity comparison
                if ds_step == self.trm_N_supervision - 1:  # Save from last supervision step
                    trm_z_H_before_readout = z_H[:, -K:, :].detach()  # (B, K, backbone_embedding_dim)
                
                y_pred = self.trm_readout(z_H[:, -K:, :].to(dtype=w_dtype))  # (B, K, siglip_embedding_size)
                y_preds.append(y_pred)

                # Carry forward (detach for next DS step)
                z_H_ds, z_L_ds = z_H.detach(), z_L.detach()

            # Store last prediction for potential use
            trm_y_pred = y_preds[-1]


            for ds_step in range(self.trm_N_supervision_scaling):
                # === No-grad section: Run (H_cycles - 1) iterations ===
                # Use .detach() instead of torch.no_grad() to keep parameters in DDP graph
                z_H, z_L = z_H_ds, z_L_ds
                for _ in range(max(self.trm_H_cycles_scaling - 1, 0)):
                    # L-level cycles
                    for _ in range(self.trm_L_cycles_scaling):
                        z_L = self._trm_L_level(z_L, z_H + input_embeddings, cos_sin=cos_sin).detach()
                    # H-level update
                    z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin).detach()

                # === Grad on section: Run final iteration (no detach) ===
                # L-level cycles
                for _ in range(self.trm_L_cycles_scaling):
                    z_L = self._trm_L_level(z_L, z_H + input_embeddings, cos_sin=cos_sin)
                # H-level update
                z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin)

                # Readout: map from backbone_embedding_dim to siglip_embedding_size
                # Then slice tail-K tokens as prediction
                K = self.config.num_reasoning_tokens
                w_dtype = self.trm_readout.weight.dtype
                
                # Save z_H before readout for similarity comparison
                if ds_step == self.trm_N_supervision_scaling - 1:
                    trm_z_H_before_readout_scaling = z_H[:, -K:, :].detach()  # (B, K, backbone_embedding_dim)
                
                y_pred_scaling = self.trm_readout(z_H[:, -K:, :].to(dtype=w_dtype))  # (B, K, siglip_embedding_size)
                y_preds_scaling.append(y_pred_scaling)

                # Carry forward (detach for next DS step)
                #z_H_ds, z_L_ds = z_H.detach(), z_L.detach()

            # Store last prediction for potential use
            trm_y_pred_scaling = y_preds_scaling[-1]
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
        
        # Add reasoning tokens if TRM is enabled
        if self.config.num_target_vision_tokens > 0:
            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
            #if self.use_trm:
            if self.config.num_reasoning_tokens > 0:
                reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                sa_embs = torch.cat((state_features, future_tokens, reasoning_tokens, action_features), dim=1)
            else:
                sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
        else:
            #if self.use_trm:
            if self.config.num_reasoning_tokens > 0:
                reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                sa_embs = torch.cat((state_features, reasoning_tokens, action_features), dim=1)
            else:
                sa_embs = torch.cat((state_features,  action_features), dim=1)

        #print("state_features shape:", state_features.shape, "future_tokens shape:", future_tokens.shape,"reasoning_tokens shape:", reasoning_tokens.shape, "action_features shape:", action_features.shape)
        vl_attn_mask = backbone_output.backbone_attention_mask

        model_output, model_hidden_states = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=vl_attn_mask,
            timestep=t_discretized,
            return_all_hidden_states=True,  # NOTE (YL): not using flare now
        )

        # ============================================================================ #
        # Save Attention Maps (분석용 - 내부 연산과 완전히 분리됨)
        # ============================================================================ #
        if self.enable_attention_map_logging:
            attention_maps = self.model.get_attention_maps()
            if attention_maps:
                attention_save_path = os.path.join(
                    self.attention_log_dir, 
                    f"attention_step_{self.step_counter:04d}.png"
                )
                self.model.save_attention_maps(attention_save_path)
                self.model.clear_attention_maps()  # Clear for next step
        # ============================================================================ #

        # ============================================================================ #
        # Extract hidden states from DiT at specified layers
        # ============================================================================ #
        # FLARE: extract future_tokens hidden states (from the end)
        # Position from end: ... + future_tokens(num_future) + reasoning_tokens(num_reasoning) + actions(num_actions)
        flare_hidden_states = model_hidden_states[self.config.flare_align_layers]
        #if self.use_trm:
        if self.config.num_reasoning_tokens > 0:
            # When TRM is enabled: need to skip both reasoning_tokens and actions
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


        # TRM: extract reasoning_tokens hidden states (from the end)
        # Position from end: ... + reasoning_tokens(num_reasoning) + actions(num_actions)
        align_reasoning_hidden_states = None
        if self.use_trm and trm_y_pred is not None:
            reasoning_hidden_states = model_hidden_states[self.config.trm_align_layers]
            # Read from the end: skip actions, then read reasoning tokens
            reasoning_hidden_states = reasoning_hidden_states[:, -(actions.shape[1] + self.config.num_reasoning_tokens):-actions.shape[1], :]
            
            # Project through reasoning_projector
            align_reasoning_hidden_states = self.reasoning_projector(reasoning_hidden_states)
            
            # GT is trm_y_pred (B, K, input_embedding_dim)
            # Calculate cosine similarity loss (set to 0 for analysis mode)
            trm_loss_cos = torch.tensor(0.0, device=align_reasoning_hidden_states.device)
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

        # ============================================================================ #
        # Comprehensive Similarity Analysis: CKA + MMD
        # ============================================================================ #
        # Prepare additional comparison inputs
        K = self.config.num_reasoning_tokens
        # Original backbone input (before TRM processing)
        backbone_input_original = trm_input_x[:, -K:, :] if trm_input_x is not None else None  # (B, K, backbone_embedding_dim)
        # Initial latent state
        z_H_initial = z_H_init[:, -K:, :]  # (B, K, backbone_embedding_dim)
        if (align_target is not None and align_flare_hidden_states is not None and 
            align_reasoning_hidden_states is not None and trm_y_pred is not None and 
            align_flare_hidden_states.shape == align_target.shape == align_reasoning_hidden_states.shape == trm_y_pred.shape):
            
            
            
            # Compute CKA and MMD metrics
            similarity_metrics = compute_comprehensive_similarity(
                align_reasoning_hidden_states,
                align_flare_hidden_states,
                align_target,
                trm_y_pred,
                trm_y_pred_scaling=trm_y_pred_scaling,
                trm_z_H_before_readout=trm_z_H_before_readout,
                trm_z_H_before_readout_scaling=trm_z_H_before_readout_scaling,
                backbone_input_original=backbone_input_original,
                z_H_init=z_H_initial
            )
            # ===== Save similarity latents (NEW) =====
            self._save_similarity_latents(
                step=self.step_counter,
                align_reasoning_hidden_states=align_reasoning_hidden_states,
                align_flare_hidden_states=align_flare_hidden_states,
                align_target=align_target,
                trm_y_pred=trm_y_pred,
                trm_y_pred_scaling=trm_y_pred_scaling,
                trm_z_H_before_readout=trm_z_H_before_readout,
                trm_z_H_before_readout_scaling=trm_z_H_before_readout_scaling,
                backbone_input_original=backbone_input_original,
                z_H_init=z_H_initial,
            )
            # =======================================
            
            # Add step info and timestamp
            similarity_metrics['step'] = self.step_counter
            similarity_metrics['timestamp'] = time.strftime("%Y-%m-%d %H:%M:%S")
            
            # Store in memory
            self.similarity_results.append(similarity_metrics)
            
            # Save to JSON file after each step
            with open(self.analysis_log_path, 'w') as f:
                json.dump(self.similarity_results, f, indent=2)
            
            # Print progress
            if self.step_counter % 10 == 0:
                print(f"\n=== Step {self.step_counter}/{self.max_steps} ===")
                print(f"[Base Comparisons]")
                print(f"CKA - Reasoning vs FLARE: {similarity_metrics['cka']['reasoning_vs_flare']:.4f}")
                print(f"CKA - Reasoning vs Target: {similarity_metrics['cka']['reasoning_vs_target']:.4f}")
                print(f"CKA - Reasoning vs TRM_Pred: {similarity_metrics['cka']['reasoning_vs_trm_pred']:.4f}")
                print(f"CKA - FLARE vs Target: {similarity_metrics['cka']['flare_vs_target']:.4f}")
                print(f"CKA - FLARE vs TRM_Pred: {similarity_metrics['cka']['flare_vs_trm_pred']:.4f}")
                print(f"CKA - Target vs TRM_Pred: {similarity_metrics['cka']['target_vs_trm_pred']:.4f}")
                
                print(f"\n[Extended Comparisons - TRM Scaling & Backbone]")
                if 'reasoning_vs_trm_pred_scaling' in similarity_metrics['cka']:
                    print(f"CKA - Reasoning vs TRM_Pred_Scaling: {similarity_metrics['cka']['reasoning_vs_trm_pred_scaling']:.4f}")

                if 'before_readout_vs_trm_pred' in similarity_metrics['cka']:
                    print(f"CKA - Before_Readout vs TRM_Pred: {similarity_metrics['cka']['before_readout_vs_trm_pred']:.4f}")
                if 'before_readout_vs_trm_pred_scaling' in similarity_metrics['cka']:
                    print(f"CKA - Before_Readout vs TRM_Pred_Scaling: {similarity_metrics['cka']['before_readout_vs_trm_pred_scaling']:.4f}")
                if 'before_readout_scaling_vs_trm_pred_scaling' in similarity_metrics['cka']:
                    print(f"CKA - Before_Readout_Scaling vs TRM_Pred_Scaling: {similarity_metrics['cka']['before_readout_scaling_vs_trm_pred_scaling']:.4f}")
                if 'backbone_original_vs_before_readout' in similarity_metrics['cka']:
                    print(f"CKA - Backbone_Original vs Before_Readout: {similarity_metrics['cka']['backbone_original_vs_before_readout']:.4f}")
                if 'z_H_init_vs_before_readout' in similarity_metrics['cka']:
                    print(f"CKA - Z_H_Init vs Before_Readout: {similarity_metrics['cka']['z_H_init_vs_before_readout']:.4f}")
                
                print(f"\n[MMD Scores]")
                print(f"MMD - Reasoning vs FLARE: {similarity_metrics['mmd']['reasoning_vs_flare']:.4f}")
                print(f"MMD - Reasoning vs Target: {similarity_metrics['mmd']['reasoning_vs_target']:.4f}")
                print(f"MMD - Reasoning vs TRM_Pred: {similarity_metrics['mmd']['reasoning_vs_trm_pred']:.4f}")
                if 'reasoning_vs_trm_pred_scaling' in similarity_metrics['mmd']:
                    print(f"MMD - Reasoning vs TRM_Pred_Scaling: {similarity_metrics['mmd']['reasoning_vs_trm_pred_scaling']:.4f}")
                if 'reasoning_vs_backbone_input' in similarity_metrics['mmd']:
                    print(f"MMD - Reasoning vs Backbone_Input: {similarity_metrics['mmd']['reasoning_vs_backbone_input']:.4f}")
                
                print(f"\nSaved to: {self.analysis_log_path}")
            
            # Increment step counter
            self.step_counter += 1
            
            # Early stopping after max_steps
            if self.step_counter >= self.max_steps:
                print(f"\n{'='*60}")
                print(f"Analysis complete! Reached {self.max_steps} steps.")
                print(f"Results saved to: {self.analysis_log_path}")
                print(f"{'='*60}\n")
                raise StopIteration(f"Analysis completed after {self.max_steps} steps")
        else:
            # ===== Save similarity latents (NEW) =====
            self._save_similarity_latents(
                step=self.step_counter,
                align_reasoning_hidden_states=align_reasoning_hidden_states,
                align_flare_hidden_states=None,
                align_target=None,
                trm_y_pred=trm_y_pred,
                trm_y_pred_scaling=trm_y_pred_scaling,
                trm_z_H_before_readout=trm_z_H_before_readout,
                trm_z_H_before_readout_scaling=trm_z_H_before_readout_scaling,
                backbone_input_original=backbone_input_original,
                z_H_init=z_H_initial,
            )
            # =======================================
            print("Warning: Similarity analysis skipped due to shape mismatch or missing tensors.")
        # Set FLARE loss to 0 (analysis mode)
        flare_loss = 0.0
        # ============================================================================ #

        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        action_mask = action_input.action_mask
        # Ensure action_mask has correct shape (B, T)
        while action_mask.dim() > 2:
            action_mask = action_mask.squeeze(-1)
        # Analysis mode: compute loss but multiply by 0 to keep gradient graph
        # This prevents "does not require grad" error while effectively setting loss to 0
        actual_loss = F.mse_loss(pred_actions, velocity, reduction='none')
        # Expand action_mask to match action dimensions: (B, T) -> (B, T, action_dim)
        action_mask_expanded = action_mask.unsqueeze(-1).expand_as(actual_loss)
        actual_loss = (actual_loss * action_mask_expanded).sum() / action_mask.sum()
        loss = actual_loss * 0.0  # Keeps gradient graph but makes loss 0

        # ============================================================================ #
        # Analysis mode: total_loss = 0 (no training) but connected to computation graph
        # ============================================================================ #
        total_loss = loss
        # ============================================================================ #


        output_dict = {
            "loss": total_loss,
        }
        self.action_loss = loss
        self.flare_loss = flare_loss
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
        if save_latents and self.use_trm:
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
        # [TRM: ReasoningModule.forward] hidden_states = hidden_states + input_injection
        hs = hidden_states + input_injection
        # [TRM: Block.forward] Self-Attention(with RoPE) -> Post-Norm
        attn_out = self.trm_attn(cos_sin=cos_sin, hidden_states=hs)
        hs = self._trm_rms(hs + attn_out)
        # [TRM: Block.forward] SwiGLU(MLP) -> Post-Norm
        mlp_out = self.trm_mlp(hs)
        hs = self._trm_rms(hs + mlp_out)
        return hs
    # ============================================================================ #
    def _to_cpu_and_cast(self, t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if t is None:
            return None
        t = t.detach().to("cpu")
        if self.sim_latents_dtype == "float16" and t.is_floating_point():
            t = t.to(torch.float16)
        elif self.sim_latents_dtype == "float32" and t.is_floating_point():
            t = t.to(torch.float32)
        return t

    def _save_similarity_latents(
        self,
        step: int,
        *,
        align_reasoning_hidden_states: Optional[torch.Tensor],
        align_flare_hidden_states: Optional[torch.Tensor],
        align_target: Optional[torch.Tensor],
        trm_y_pred: Optional[torch.Tensor],
        trm_y_pred_scaling: Optional[torch.Tensor],
        trm_z_H_before_readout: Optional[torch.Tensor],
        trm_z_H_before_readout_scaling: Optional[torch.Tensor],
        backbone_input_original: Optional[torch.Tensor],
        z_H_init: Optional[torch.Tensor],
    ):
        # rank 0만 저장 (DDP 중복 방지)
        if getattr(self, "_rank", 0) != 0:
            return
        if not getattr(self, "save_similarity_latents", False):
            return
        if (step % getattr(self, "sim_latents_every", 1)) != 0:
            return

        payload = {
            "step": step,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "meta": {
                "num_reasoning_tokens": self.config.num_reasoning_tokens,
                "num_target_vision_tokens": self.config.num_target_vision_tokens,
                "flare_align_layers": self.config.flare_align_layers,
                "trm_align_layers": self.config.trm_align_layers,
                "dtype_saved": self.sim_latents_dtype,
            },
            # ===== tensors used in similarity =====
            "align_reasoning_hidden_states": self._to_cpu_and_cast(align_reasoning_hidden_states),
            "align_flare_hidden_states": self._to_cpu_and_cast(align_flare_hidden_states),
            "align_target": self._to_cpu_and_cast(align_target),
            "trm_y_pred": self._to_cpu_and_cast(trm_y_pred),
            "trm_y_pred_scaling": self._to_cpu_and_cast(trm_y_pred_scaling),
            "trm_z_H_before_readout": self._to_cpu_and_cast(trm_z_H_before_readout),
            "trm_z_H_before_readout_scaling": self._to_cpu_and_cast(trm_z_H_before_readout_scaling),
            "backbone_input_original": self._to_cpu_and_cast(backbone_input_original),
            "z_H_init": self._to_cpu_and_cast(z_H_init),
        }

        save_path = os.path.join(self.sim_latents_dir, f"step_{step:06d}.pt")
        torch.save(payload, save_path)

        if step % 10 == 0:
            print(f"[SimLatents] saved: {save_path}")

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
