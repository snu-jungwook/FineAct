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

        # Main Action Head (DiT)
        self.model = DiT(**config.diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        # Auxiliary Action Head (frozen copy of DiT for TRM training)
        
        print(f"Initializing Auxiliary Action Head for TRM training ")
        self.aux_model = DiT(**config.diffusion_model_cfg)
        # Freeze auxiliary model parameters
        for param in self.aux_model.parameters():
            param.requires_grad = False
        self.aux_model.eval()  # Always in eval mode
        
        # Auxiliary action decoder (frozen copy)
        self.aux_action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        # Freeze auxiliary decoder parameters
        for param in self.aux_action_decoder.parameters():
            param.requires_grad = False
        self.aux_action_decoder.eval()  # Always in eval mode
        
        #self.aux_loss_lambda = config.aux_loss_lambda
        
        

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
        self.use_trm = config.use_trm
        if self.use_trm:
            
            # Reasoning tokens (similar to future_tokens in FLARE)
            self.reasoning_tokens = nn.Embedding(config.num_reasoning_tokens, self.input_embedding_dim)
            nn.init.normal_(self.reasoning_tokens.weight, mean=0.0, std=0.02)

            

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
            #self.trm_readout = nn.Sequential(
            #    nn.Linear(self.trm_hidden_size, config.backbone_embedding_dim),
            #    nn.SiLU(),
            #    nn.Linear(config.backbone_embedding_dim, config.backbone_embedding_dim),
            #    nn.SiLU(),
            #    nn.Linear(config.backbone_embedding_dim, config.backbone_embedding_dim)
            #)
            # Reasoning projector (identical structure to flare_projector)
            self.reasoning_projector = nn.Sequential(
                nn.Linear(self.input_embedding_dim, self.trm_hidden_size),
                nn.SiLU(),
                nn.Linear(self.trm_hidden_size, self.trm_hidden_size),
                nn.SiLU(),
                nn.Linear(self.trm_hidden_size, self.trm_hidden_size)
            )
            print(f"config.backbone_embedding_dim: {config.backbone_embedding_dim}, trm_hidden_size: {self.trm_hidden_size}, siglip_embedding_size: {self.siglip_embedding_size}, input_embedding_dim: {self.input_embedding_dim}")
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

    def sync_aux_action_head(self):
        """
        Synchronize auxiliary action head parameters with main action head.
        This should be called every training iteration before forward pass.
        
        EFFICIENT METHOD: Direct parameter copy without state_dict overhead.
        Uses .data.copy_() which is much faster than load_state_dict().
        
        Overhead: ~1-5ms for typical DiT models (vs 100-500ms with state_dict)
        """
        # Efficient direct parameter copy (no intermediate dict creation)
        with torch.no_grad():
            # Sync aux_model (DiT)
            for main_param, aux_param in zip(self.model.parameters(), self.aux_model.parameters()):
                aux_param.data.copy_(main_param.data)
            # Sync aux_action_decoder
            for main_param, aux_param in zip(self.action_decoder.parameters(), self.aux_action_decoder.parameters()):
                aux_param.data.copy_(main_param.data)
        # Ensure aux modules stay frozen and in eval mode
        self.aux_model.eval()
        self.aux_action_decoder.eval()
    
    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            # Keep auxiliary modules in eval mode
            self.aux_model.eval()
            self.aux_action_decoder.eval()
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
        # TRM Execution (similar to gemma_pytorch_trm_v1.py)
        # Execute TRM right after backbone output processing
        # ============================================================================ #
        trm_loss_cos = None
        trm_y_pred = None
        if self.use_trm:
            # Input: backbone_features (B, Lx, backbone_embedding_dim)
            x = backbone_output.backbone_features #.detach()
            
            
            # Get attention mask to filter out padding tokens
            attn_mask = backbone_output.backbone_attention_mask  # (B, Lx) - 1=valid, 0=padding
            
            # Apply mask: zero out padding positions
            # This prevents padding tokens from affecting TRM reasoning
            x = x * attn_mask.unsqueeze(-1)  # Broadcasting: (B, Lx, Dx) * (B, Lx, 1)
            
            # Extract shape after masking
            B, Lx, Dx = x.shape
            #print("TRM Input shape:", x.shape)
            # RoPE cos/sin preparation
            cos_sin = self.trm_rope()

            # Input embeddings (using masked x as TRM input)
            input_embeddings = x  # (B, Lx, backbone_embedding_dim)
            
            # Number of reasoning tokens to append
            K = self.config.num_reasoning_tokens
            
            # Initialize z_H and z_L with the same shape as masked input
            z_H_init = self.trm_H_init.to(device=x.device, dtype=x.dtype).view(1, 1, -1).expand(B, Lx + K, Dx).clone()
            z_L_init = self.trm_L_init.to(device=x.device, dtype=x.dtype).view(1, 1, -1).expand(B, Lx+ K, Dx).clone()

            z_H_ds = z_H_init
            z_L_ds = z_L_init

            # Deep Supervision loop
            y_preds = []
            y_preds_scaling = []
            for ds_step in range(self.trm_N_supervision):
                # === No-grad section: Run (H_cycles - 1) iterations ===
                # Use .detach() instead of torch.no_grad() to keep parameters in DDP graph
                z_H, z_L = z_H_ds, z_L_ds
                for _ in range(max(self.trm_H_cycles - 1, 0)):
                    # L-level cycles
                    for _ in range(self.trm_L_cycles):
                        z_L = self._trm_L_level(z_L, z_H + torch.cat([input_embeddings, torch.zeros(B, K, Dx, device=x.device, dtype=x.dtype)], dim=1), cos_sin=cos_sin).detach()
                    # H-level update
                    z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin).detach()

                # === Grad on section: Run final iteration (no detach) ===
                # L-level cycles
                for _ in range(self.trm_L_cycles):
                    z_L = self._trm_L_level(z_L, z_H + torch.cat([input_embeddings, torch.zeros(B, K, Dx, device=x.device, dtype=x.dtype)], dim=1), cos_sin=cos_sin)
                # H-level update
                z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin)

                # Readout: map from backbone_embedding_dim to siglip_embedding_size
                # Extract ONLY the last K reasoning tokens (not from backbone features)
                K = self.config.num_reasoning_tokens
                #w_dtype = self.trm_readout.weight.dtype
                #y_pred = self.trm_readout(z_H[:, -K:, :].to(dtype=w_dtype))  # (B, K, siglip_embedding_size)
                y_preds.append(z_H[:, -K:, :])

                # Carry forward (detach for next DS step)
                z_H_ds, z_L_ds = z_H.detach(), z_L.detach()

            # Store last prediction for potential use
            trm_y_pred = y_preds[-1]
            trm_context = trm_y_pred

            for ds_step in range(self.trm_N_supervision_scaling):
                # === No-grad section: Run (H_cycles - 1) iterations ===
                # Use .detach() instead of torch.no_grad() to keep parameters in DDP graph
                z_H, z_L = z_H_ds, z_L_ds
                for _ in range(max(self.trm_H_cycles_scaling - 1, 0)):
                    # L-level cycles
                    for _ in range(self.trm_L_cycles_scaling):
                        z_L = self._trm_L_level(z_L, z_H + torch.cat([input_embeddings, torch.zeros(B, K, Dx, device=x.device, dtype=x.dtype)], dim=1), cos_sin=cos_sin).detach()
                    # H-level update
                    z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin).detach()

                # === Grad on section: Run final iteration (no detach) ===
                # L-level cycles
                for _ in range(self.trm_L_cycles_scaling):
                    z_L = self._trm_L_level(z_L, z_H + torch.cat([input_embeddings, torch.zeros(B, K, Dx, device=x.device, dtype=x.dtype)], dim=1), cos_sin=cos_sin)
                # H-level update
                z_H = self._trm_L_level(z_H, z_L, cos_sin=cos_sin)

                # Readout: map from backbone_embedding_dim to siglip_embedding_size
                # Then slice tail-K tokens as prediction
                K = self.config.num_reasoning_tokens
                #w_dtype = self.trm_readout.weight.dtype
                #y_pred_scaling = self.trm_readout(z_H[:, -K:, :].to(dtype=w_dtype))  # (B, K, siglip_embedding_size)
                y_preds_scaling.append(z_H[:, -K:, :])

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
            if self.use_trm:
                reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                sa_embs = torch.cat((state_features, future_tokens, reasoning_tokens, action_features), dim=1)
            else:
                sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
        else:
            if self.use_trm:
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
        flare_hidden_states = model_hidden_states[self.config.flare_align_layers]
        if self.use_trm:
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
        if self.use_trm and trm_y_pred is not None:
            reasoning_hidden_states = model_hidden_states[self.config.trm_align_layers]
            # Read from the end: skip actions, then read reasoning tokens
            reasoning_hidden_states = reasoning_hidden_states[:, -(actions.shape[1] + self.config.num_reasoning_tokens):-actions.shape[1], :]
            
            # Project through reasoning_projector
            align_reasoning_hidden_states = self.reasoning_projector(reasoning_hidden_states)
            
            # GT is trm_y_pred (B, K, input_embedding_dim)
            # Calculate cosine similarity loss

            trm_loss_cos_scaling = -F.cosine_similarity(align_reasoning_hidden_states, trm_y_pred_scaling.detach(), dim=-1)
            trm_loss_cos_scaling = trm_loss_cos_scaling.mean() * self.config.trm_loss_lambda_scaling

            trm_loss_cos = trm_loss_cos_scaling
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
        # Auxiliary Action Head Loss (for TRM training)
        # ============================================================================ #
    
        # Synchronize aux head parameters with main head
        self.sync_aux_action_head()
        
        # Prepare auxiliary head inputs:
        # hidden_states: state + action (without future_tokens and reasoning_tokens)
        # encoder_hidden_states: trm_context ONLY (TRM reasoning as conditioning)
        # Detach state_features and action_features to prevent gradients flowing back to encoders
        aux_sa_embs = torch.cat((state_features.detach(), action_features.detach()), dim=1)
        
        # Use TRM context as the sole cross-attention conditioning
        # trm_context: (B, K, D) where K is num_reasoning_tokens
        # Keep gradients attached for backprop to TRM
        aux_encoder_hidden_states = trm_context
        
        # Forward through auxiliary head (frozen)
        # aux_model and aux_action_decoder parameters have requires_grad=False
        # so gradients won't flow to them, but will flow through trm_context to TRM
        aux_model_output = self.aux_model(
            hidden_states=aux_sa_embs,  # state + action only (detached)
            encoder_hidden_states=aux_encoder_hidden_states,  # trm_context only (gradients flow through trm_context)
            encoder_attention_mask=None,  # DiT doesn't use encoder_attention_mask (commented out in BasicTransformerBlock)
            timestep=t_discretized,
        )
        
        # Decode auxiliary predictions (using frozen aux_action_decoder)
        aux_pred = self.aux_action_decoder(aux_model_output, embodiment_id.detach())
        aux_pred_actions = aux_pred[:, -actions.shape[1]:]
        
        # Compute auxiliary loss (gradients flow to TRM through trm_context)
        aux_loss = F.mse_loss(aux_pred_actions, velocity.detach(), reduction="none") * action_mask.detach()
        aux_loss = aux_loss.sum() / action_mask.sum()
        
        if self.config.video_only:
            aux_loss *= 0.0
    
        # ============================================================================ #
        # Combine losses: action loss + FLARE loss + TRM loss + Aux loss
        # ============================================================================ #
        total_loss = loss + flare_loss + trm_loss_cos + aux_loss
        # ============================================================================ #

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

        # Final loss is already computed above (total_loss = loss + flare_loss + trm_loss + aux_loss)
        output_dict = {
            "loss": total_loss,
            #"action_loss": loss,
            #"flare_loss": flare_loss,
            #"trm_loss": trm_loss_cos,
            #"aux_loss": aux_loss if aux_loss is not None else 0.0,
        }
        self.action_loss = loss
        self.flare_loss = flare_loss
        self.trm_reasoning_loss = trm_loss_cos
        self.trm_action_loss = aux_loss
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
