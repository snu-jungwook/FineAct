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

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

import math
from torch.nn import init

from gr00t.model.action_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from .dit_mmdit_split import DiT, SelfAttentionTransformer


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
    
class FutureVisionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_size, output_dim):
        super().__init__()
        self.lin1 = nn.Linear(input_dim, hidden_size)
        self.lin2 = nn.Linear(hidden_size, output_dim)
    
    def forward(self, x):
        x = F.relu(self.lin1(x))
        return self.lin2(x)


class FutureVisionEncoder(nn.Module):
    """
    Vision tokens get: content proj + temporal τ + 2D spatial (from H,W in patches)
    - tokens are assumed row-major per frame: (r=0..H-1, c=0..W-1)
    - supports T = H*W (single frame) or T = F*H*W (stacked frames)
    """
    def __init__(self, input_dim: int, hidden_size: int):
        super().__init__()
        self.lin1 = nn.Linear(input_dim, hidden_size)
        self.lin2 = nn.Linear(hidden_size * 2, hidden_size)  # concat of [content, time+space]
        self.lin3 = nn.Linear(hidden_size, hidden_size)

        self.pos_time = SinusoidalPositionalEncoding(hidden_size)
        self.pos_x = SinusoidalPositionalEncoding(hidden_size)
        self.pos_y = SinusoidalPositionalEncoding(hidden_size)

    @staticmethod
    def _make_hw_indices(B: int, T: int, H: int, W: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns rows, cols shaped (B, T) in row-major order.
        If T == H*W: one frame.
        If T == F*H*W: F frames stacked (each in row-major).
        """
        patches_per_frame = H * W
        if T % patches_per_frame != 0:
            raise ValueError(f"T={T} is not a multiple of H*W={patches_per_frame}")

        F = T // patches_per_frame  # number of frames (1 if single frame)
        base = torch.arange(patches_per_frame, device=device)
        rows_one = base // W          # (H*W,)
        cols_one = base % W           # (H*W,)
        # Repeat for F frames and expand to batch
        rows = rows_one.repeat(F)     # (T,)
        cols = cols_one.repeat(F)     # (T,)
        rows = rows.unsqueeze(0).expand(B, -1)  # (B, T)
        cols = cols.unsqueeze(0).expand(B, -1)  # (B, T)
        return rows, cols

    def forward(
        self,
        vision_tokens: torch.Tensor,      # (B, T, Dv)
        timesteps: torch.Tensor,          # (B,) or (B, T) continuous τ (e.g., seconds ahead)
        grid_hw: tuple[int, int],         # (H_patches, W_patches)
    ) -> torch.Tensor:
        B, T, _ = vision_tokens.shape
        H, W = grid_hw
        device = vision_tokens.device
        dtype = vision_tokens.dtype
        
        patches_per_frame = H * W
        if T % patches_per_frame != 0: # This check is also in _make_hw_indices but good to have early
            raise ValueError(f"Total tokens T={T} is not a multiple of grid size H*W={patches_per_frame}")
        frame_count = T // patches_per_frame # Number of frames

        # Make τ shape (B, T)
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # Case 1: (B,) -> A single timestep for all patches (original behavior)
            tau = timesteps.unsqueeze(1).expand(-1, T)
        elif timesteps.dim() == 2 and timesteps.shape == (B, frame_count):
            # Case 2: (B, F) -> NEW: One timestep per frame.
            # We repeat each frame's timestep for all its patches.
            # e.g., for B=1, F=3, patches=64: [t0, t1, t2] -> [t0...*64, t1...*64, t2...*64]
            tau = timesteps.repeat_interleave(patches_per_frame, dim=1)
        elif timesteps.shape == (B, T):
            # Case 3: (B, T) -> A specific timestep for each patch
            tau = timesteps
        else:
            raise ValueError(
                f"`timesteps` shape {timesteps.shape} is not supported. "
                f"Expected shapes are ({B},), ({B}, {frame_count}), or ({B}, {T})."
            )

        # Content projection
        v_emb = self.lin1(vision_tokens)  # (B, T, Hdim)
        # print("v_emb has nan:", torch.isnan(v_emb).any())

        assert torch.isfinite(tau).all()
        t_emb = self.pos_time(tau.to(dtype))
        # print("t_emb has nan:", torch.isnan(t_emb).any())

        # 2D spatial encoding from (H, W) in patches
        rows, cols = self._make_hw_indices(B, T, H, W, device)
        x_emb = self.pos_x(rows.to(dtype))    # (B, T, Hdim)
        # print("x_emb has nan:", torch.isnan(x_emb).any())
        y_emb = self.pos_y(cols.to(dtype))    # (B, T, Hdim)
        # print("y_emb has nan:", torch.isnan(y_emb).any())

        # Combine spatial enc (sum) and then mix with time
        s_emb = x_emb + y_emb                 # (B, T, Hdim)
        # print("s_emb has nan:", torch.isnan(s_emb).any())
        ts_emb = t_emb + s_emb                # (B, T, Hdim)
        # print("ts_emb has nan:", torch.isnan(ts_emb).any())

        # Fuse content with (time+space)
        x = torch.cat([v_emb, ts_emb], dim=-1)  # (B, T, 2H)
        # print("x before lin2 has nan:", torch.isnan(x).any())
        # Check params
        assert torch.isfinite(self.lin2.weight).all(), "lin2.weight has non-finite values"
        if self.lin2.bias is not None:
            assert torch.isfinite(self.lin2.bias).all(), "lin2.bias has non-finite values"

        # Split matmul vs activation
        y = self.lin2(x)
        # print("lin2_out has nan:", torch.isnan(y).any().item(),
        #     "inf:", torch.isinf(y).any().item(),
        #     "absmax:", y.abs().max().item())
        x = F.silu(y)
        # print("after SiLU has nan:", torch.isnan(x).any().item())
        x = self.lin3(x)
        # print("x after lin3 has nan:", torch.isnan(x).any())
        # exit()
        return x
    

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
    image_logit_normal: bool = field(default=False, metadata={"help": "Whether to use image logit normal."})

    P_mean: float = field(default=-0.4, metadata={"help": "Mean for time sampling distribution"})
    P_std: float = field(default=1.0, metadata={"help": "Standard deviation for time sampling distribution"})
    path_type: str = field(default="linear", metadata={"help": "Path type for time sampling distribution"})

    video_only: bool = field(default=False, metadata={"help": "Whether to only use video for training."})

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
        self.future_vision_encoder = FutureVisionEncoder(self.siglip_embedding_size, self.input_embedding_dim)
        self.future_vision_decoder = FutureVisionDecoder(self.hidden_size, self.hidden_size, self.siglip_embedding_size)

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

            # torch.nn.init.zeros_(module)

    def ln_sampler(self, z, path_type="linear"):
        if path_type == "linear":
            return torch.sigmoid(z)
        elif path_type == "cosine":
            return 2 / np.pi * torch.atan(z)
        else:
            raise NotImplementedError(f"Unknown path_type: {path_type}")


    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def sample_time_ln(self, batch_size, device, dtype):
        z = torch.randn((batch_size,), device=device, dtype=torch.float32)
        t = self.ln_sampler(z * self.config.P_std + self.config.P_mean, self.config.path_type)
        return t.to(dtype=dtype)

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature, future_backbone_output: BatchFeature) -> BatchFeature:
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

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

        ##################################################################################################

        if self.config.image_logit_normal:
            v_t = self.sample_time_ln(B, device=actions.device, dtype=actions.dtype)
        else:
            v_t = self.sample_time(B, device=actions.device, dtype=actions.dtype)

        v_t = v_t[:, None, None]
        v_t_discretized = (v_t[:, 0, 0] * self.num_timestep_buckets).long()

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

        if self.config.num_target_vision_tokens == 64 * self.config.image_count:
            patch_h = int(vision_target.shape[1] ** 0.5)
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
                vision_target = torch.cat((vision_target, vision_target_2, vision_target_3), dim=1)
            elif self.config.image_count == 2:
                vision_target = torch.cat((vision_target, vision_target_2), dim=1)

        patch_h = int((vision_target.shape[1] // self.config.image_count) ** 0.5)

        vision_noise = torch.randn(vision_target.shape, device=actions.device, dtype=vision_target.dtype)

        noisy_vision_trajectory = (1 - v_t) * vision_noise + v_t * vision_target
        vision_velocity = vision_target - vision_noise

        vision_features = self.future_vision_encoder(noisy_vision_trajectory, v_t_discretized, (patch_h, patch_h))

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        sa_features = torch.cat((state_features, action_features), dim=1)

        vl_attn_mask = backbone_output.backbone_attention_mask

        action_model_output, vision_model_output = self.model(
            vision_features=vision_features,
            action_features=sa_features,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=vl_attn_mask,
            action_timestep=t_discretized,
            vision_timestep=v_t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )

        pred = self.action_decoder(action_model_output, embodiment_id)
        pred_viz = self.future_vision_decoder(vision_model_output)

        pred_actions = pred[:, -actions.shape[1]:, :]
        pred_vision = pred_viz[:, -self.config.num_target_vision_tokens:,:]

        action_mask = action_input.action_mask
        loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
        loss = loss.sum() / action_mask.sum()

        if self.config.video_only:
            loss *= 0.0

        vision_loss = F.mse_loss(pred_vision, vision_velocity, reduction="none")
        vision_loss = vision_loss.mean()

        # vision_loss = F.cosine_similarity(pred_vision, vision_velocity, dim=2)
        # vision_loss = -vision_loss.mean()


        total_loss = loss + vision_loss * self.config.flare_loss_lambda

        output_dict = {
            "loss": total_loss
        }
        return BatchFeature(data=output_dict)

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:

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

        vision_target = torch.randn(
            size=(batch_size, self.config.num_target_vision_tokens, self.siglip_embedding_size),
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

            # patch_count = vision_target.shape[1]
            # patch_h = int(patch_count ** 0.5)

            patch_h = int((vision_target.shape[1]) ** 0.5)

            vision_features = self.future_vision_encoder(vision_target, timesteps_tensor, (patch_h, patch_h))

            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = torch.cat((state_features, action_features), dim=1)

            # Run model forward.
            action_model_output, vision_model_output = self.model(
                action_features=sa_embs,
                vision_features=vision_features,
                encoder_hidden_states=vl_embs,
                action_timestep=timesteps_tensor,
                vision_timestep=timesteps_tensor,
            )
            pred = self.action_decoder(action_model_output, embodiment_id)
            pred_velocity = pred[:, -self.action_horizon :]

            pred_vision = self.future_vision_decoder(vision_model_output)
            pred_vision_velocity = pred_vision[:, -self.config.num_target_vision_tokens:,:]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
            vision_target = vision_target + dt * pred_vision_velocity
        return BatchFeature(data={"action_pred": actions, "vision_pred": vision_target})

    def get_action_video_add(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        vision_step_multiple = action_input["video_step_multiple"]
        assert vision_step_multiple >= 1, "vision_step_multiple must be >= 1"

        backbone_output = self.process_backbone_output(backbone_output)

        # Encoder outputs
        vl_embs = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Embed state
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Initial noise states
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        dtype = vl_embs.dtype

        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=dtype,
            device=device,
        )

        vision_target = torch.randn(
            size=(batch_size, self.config.num_target_vision_tokens, self.siglip_embedding_size),
            dtype=dtype,
            device=device,
        )

        # Step counts and dt
        N = int(self.num_inference_timesteps)
        assert N > 0, "num_inference_timesteps must be set > 0"
        N_v = N * vision_step_multiple

        dt_action = 1.0 / float(N)       # Euler step size for actions
        dt_vision = 1.0 / float(N_v)     # Euler step size for vision

        buckets = int(self.num_timestep_buckets)
        buckets_minus_1 = max(buckets - 1, 0)

        def cont_to_bucket(t_cont: torch.Tensor) -> torch.Tensor:
            """Map continuous t \in [0,1) to integer bucket [0, buckets-1]."""
            # t_cont is shape (B,)
            t_idx = (t_cont * buckets).long()
            return torch.clamp(t_idx, 0, buckets_minus_1)

        # Run coupled denoising with finer vision updates
        for s in range(N_v):
            # Fine grid time for vision
            t_v_cont_scalar = s / float(N_v)               # 0, 1/N_v, ..., (N_v-1)/N_v
            t_v_cont = torch.full((batch_size,), t_v_cont_scalar, device=device, dtype=dtype)
            t_v_idx = cont_to_bucket(t_v_cont)

            # Coarse grid time for actions (piecewise-constant within each block of size 'vision_step_multiple')
            a_step = min(s // vision_step_multiple, N - 1)  # 0..N-1
            t_a_cont_scalar = a_step / float(N)
            t_a_cont = torch.full((batch_size,), t_a_cont_scalar, device=device, dtype=dtype)
            t_a_idx = cont_to_bucket(t_a_cont)

            # === Encode actions at coarse timestep ===
            action_features = self.action_encoder(actions, t_a_idx, embodiment_id)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # === Encode vision at fine timestep ===
            # Infer patch grid (assume num_target_vision_tokens is a square or concatenated squares)
            patch_h = int((vision_target.shape[1]) ** 0.5)
            # If it's not a perfect square, we still pass (patch_h, patch_h); the encoder
            # only uses it for 2D positional indexing and will raise if inconsistent.
            vision_features = self.future_vision_encoder(vision_target, t_v_idx, (patch_h, patch_h))

            # === Concatenate state with action sequence ===
            sa_embs = torch.cat((state_features, action_features), dim=1)

            # === Model forward ===
            action_model_output, vision_model_output = self.model(
                action_features=sa_embs,
                vision_features=vision_features,
                encoder_hidden_states=vl_embs,
                action_timestep=t_a_idx,
                vision_timestep=t_v_idx,
            )

            # === Decode velocities ===
            pred_actions_full = self.action_decoder(action_model_output, embodiment_id)
            pred_action_velocity = pred_actions_full[:, -self.config.action_horizon :, :]

            pred_viz_full = self.future_vision_decoder(vision_model_output)
            pred_vision_velocity = pred_viz_full[:, -self.config.num_target_vision_tokens :, :]

            # === Euler updates ===
            # Vision updates every fine step
            vision_target = vision_target + dt_vision * pred_vision_velocity

            # Actions update only at the start of each coarse block (keep vision moving in between)
            if (s % vision_step_multiple) == 0:
                actions = actions + dt_action * pred_action_velocity

        return BatchFeature(data={"action_pred": actions, "vision_pred": vision_target})


    @torch.no_grad()
    def get_vision_cond_action(self, backbone_output: BatchFeature, action_input: BatchFeature, cond_vision: BatchFeature) -> BatchFeature:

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

        # vision_target = torch.randn(
        #     size=(batch_size, self.config.num_target_vision_tokens, self.siglip_embedding_size),
        #     dtype=vl_embs.dtype,
        #     device=device,
        # )

        vision_target = cond_vision["vision_pred"]

        # print("vision_target shape: ", vision_target.shape)
        # print("cond_vision shape: ", new_vision_target.shape)
        # exit()

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            v_t_discretized = self.num_timestep_buckets - 1
            vision_timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=v_t_discretized, device=device
            )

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

            # patch_count = vision_target.shape[1]
            # patch_h = int(patch_count ** 0.5)

            patch_h = int((vision_target.shape[1]) ** 0.5)

            vision_features = self.future_vision_encoder(vision_target, vision_timesteps_tensor, (patch_h, patch_h))

            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = torch.cat((state_features, action_features), dim=1)

            # Run model forward.
            action_model_output, vision_model_output = self.model(
                action_features=sa_embs,
                vision_features=vision_features,
                encoder_hidden_states=vl_embs,
                action_timestep=timesteps_tensor,
                vision_timestep=vision_timesteps_tensor,
            )
            pred = self.action_decoder(action_model_output, embodiment_id)
            pred_velocity = pred[:, -self.action_horizon :]

            # pred_vision = self.future_vision_decoder(vision_model_output)
            # pred_vision_velocity = pred_vision[:, -self.config.num_target_vision_tokens:,:]

            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
            # vision_target = vision_target + dt * pred_vision_velocity
        return BatchFeature(data={"action_pred": actions, "vision_pred": vision_target})


    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
