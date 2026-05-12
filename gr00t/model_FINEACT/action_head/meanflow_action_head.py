from __future__ import annotations

from dataclasses import dataclass, field, fields, MISSING
import numpy as np

def lp_loss(x, y, norm_eps=0.01, norm_p=1.0):
    mse_loss = (x - y) ** 2
    mse_loss = torch.sum(mse_loss, dim=list(range(1, len(mse_loss.shape))))
    adp_wt = (mse_loss + norm_eps).pow(norm_p).detach()
    p_loss = mse_loss / adp_wt
    return mse_loss, p_loss

def ln_sampler(z, path_type="linear"):
    if path_type == "linear":
        return torch.sigmoid(z)
    elif path_type == "cosine":
        return 2 / np.pi * torch.atan(z)
    else:
        raise NotImplementedError(f"Unknown path_type: {path_type}")

from typing import Dict, Optional, Tuple, cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta, Normal
from torch.func import jvp
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.action_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from .cross_attention_dit import DiT_mf, SelfAttentionTransformer


# -------------------------------
# Config
# -------------------------------


@dataclass
class FlowmatchingMeanFlowActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""
    """Action head that trains with MeanFlow objective.

    Notes on types vs defaults:
    - Some fields are optional at construction time. We use Optional[...] to
      avoid static type errors when defaults are None.
    """

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    model_dtype: str = field(default="float32", metadata={"help": "Model data type."})

    diffusion_model_cfg: Optional[Dict] = field(
        default=None, metadata={"help": "Diffusion/Transformer backbone configuration."}
    )

    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )
    backbone_embedding_dim: int = field(
        default=1536, metadata={"help": "Backbone embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maximum sequence length."})

    action_dim: Optional[int] = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: Optional[int] = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=4,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )

    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: Optional[str] = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: Optional[int] = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: Optional[Dict] = field(default=None)

    # CFG (Classifier-Free Guidance) settings
    use_cfg: bool = field(
        default=False, metadata={"help": "Whether to use Classifier-Free Guidance"}
    )
    cfg_unconditional_prob: float = field(
        default=0.1, metadata={"help": "Probability of using unconditional model during training"}
    )
    
    # MeanFlow specific CFG options (only used when use_cfg=True)
    cfg_omega: float = field(
        default=1.0, metadata={"help": "Guidance strength scaling factor"}
    )
    cfg_kappa: float = field(
        default=0.5, metadata={"help": "Interpolation factor for conditional prediction"}
    )
    cfg_t_start: float = field(
        default=0.0, metadata={"help": "Start time for guidance schedule"}
    )
    cfg_t_end: float = field(
        default=1.0, metadata={"help": "End time for guidance schedule"}
    )

    # Path type for interpolant (match dit_modified/loss.py): 'linear' or 'cosine'
    path_type: str = field(
        default="linear", metadata={"help": "Path type for interpolant: 'linear' or 'cosine'"}
    )
    
    # Time sampling parameters 
    P_mean: float = field(
        default=-0.4, metadata={"help": "Mean for time sampling distribution"}
    )
    P_std: float = field(
        default=1.0, metadata={"help": "Standard deviation for time sampling distribution"}
    )
    
    # Timestep sampling parameters
    use_decoupled_beta: bool = field(
        default = False, metadata={"help": "Whether to use decoupled beta for timestep sampling"}
    )
    use_ln_sampler: bool = field(
        default = False, metadata={"help": "Whether to use ln sampler for timestep sampling"}
    )
    
    # Sampling type
    use_pendulum_sampler: bool = field(
        default = False, metadata={"help": "Whether to use pendulum sampler for timestep sampling"}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Apply dataclass defaults for any missing attributes
        for f in fields(type(self)):
            if not hasattr(self, f.name):
                if f.default is not MISSING:
                    setattr(self, f.name, f.default)
                elif f.default_factory is not MISSING:  # type: ignore[attr-defined]
                    setattr(self, f.name, f.default_factory())  # type: ignore[misc]
        # Finally, override with any provided kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)


# -------------------------------
# Modules
# -------------------------------


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.num_categories = num_categories
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories: int, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MultiEmbodimentActionEncoder(nn.Module):
    """Same as FM encoder but keeps time as a differentiable float.

    This is a light wrapper around a category-specific MLP plus sinusoidal
    encoding for the scalar time provided per batch. We re-use it to avoid
    modifying other modules.
    """

    def __init__(self, action_dim: int, hidden_size: int, num_embodiments: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size) # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size) # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size) # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions: torch.Tensor, timesteps_scalar: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        """Encode action sequence with a scalar time per batch.

        actions: (B, T, action_dim)
        timesteps_scalar: (B,) float tensor (no grad-safe casting here)
        cat_ids: (B,)
        returns: (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps_scalar.dim() != 1 or timesteps_scalar.shape[0] != B:
            raise ValueError("Expected `timesteps_scalar` to have shape (B,)")

        # Expand across sequence length for sinusoidal encoding
        # shape (B,) => (B,T)
        timesteps_full = timesteps_scalar.unsqueeze(1).expand(-1, T)

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)
        
        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps_full).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))
        
        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


class FlowmatchingActionHeadWithMeanFlow(nn.Module):
    """Action head that trains a MeanFlow model for actions.

    - Predicts average velocity u_θ(z_t, r, t)
    - Uses MeanFlow identity u_target = v - (t - r) * d/dt u
      where total derivative d/dt u is computed via JVP with tangent (v, 0, 1)
    - At inference, performs Euler step: z_{t+Δ} = z_t + Δ * u_θ(z_t, t, t+Δ)
    """

    config_class = FlowmatchingMeanFlowActionHeadConfig
    supports_gradient_checkpointing = True

    def __init__(self, config: FlowmatchingMeanFlowActionHeadConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        self.model = DiT_mf(**(config.diffusion_model_cfg or {}))
        if config.action_dim is None or config.action_horizon is None:
            raise ValueError("`action_dim` and `action_horizon` must be provided in config.")
        self.action_dim = int(config.action_dim) # Default : 32
        self.action_horizon = int(config.action_horizon) # Default : 16
        self.num_inference_timesteps = int(config.num_inference_timesteps or 4)

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )
        self.vl_self_attention = (
            SelfAttentionTransformer(**config.vl_self_attention_cfg)
            if config.use_vlln and (config.vl_self_attention_cfg is not None)
            else nn.Identity()
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # Additional sinusoidal encoding for r (the second time variable)
        self.beta_dist = Beta(
            torch.tensor(config.noise_beta_alpha, dtype=torch.float32),
            torch.tensor(config.noise_beta_beta,  dtype=torch.float32),
        )
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config
        self.set_trainable_parameters(config.tune_projector, config.tune_diffusion_model)


    # ---------- utils ----------
    def set_trainable_parameters(self, tune_projector: bool, tune_diffusion_model: bool):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            # The action encoder/decoder are treated as part of the projector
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

        # if self.freeze_decode_layer:
        #     self.decode_layer.requires_grad_(False)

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

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output
    # ------------------------------------------------------------
    # 1. Log normal time sampling
    #def sample_time(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    #    # Use the same sampling method with ln_sampler
    #    z = torch.randn((batch_size,), device=device, dtype=torch.float32)  # (B,) shape for robot actions
    #    t = ln_sampler(z * self.config.P_std + self.config.P_mean, self.config.path_type)
    #    return t.to(dtype=dtype)

    #def sample_times(self, batch_size: int, device: torch.device, dtype: torch.dtype):
    #    """Sample three timesteps: t_fm, t_mf, r_mf"""
    #    t_fm = self.sample_time(batch_size, device, dtype)
    #    t = self.sample_time(batch_size, device, dtype)
    #    r = self.sample_time(batch_size, device, dtype)
    #    t_mf, r_mf = torch.maximum(t, r), torch.minimum(t, r)
    #    return t_fm, t_mf, r_mf
    
    # ------------------------------------------------------------
    # 2. Original Gr00t time sampling
    def sample_time(self, batch_size, device, dtype):
        # with torch.cuda.amp.autocast(enabled=False):
        #     # NOTE: self.beta_dist was built once on fp32 scalars, so it will
        #     # stay fp32 inside this block
        #     sample_fp32 = self.beta_dist.sample([batch_size]).to(device=device, dtype=torch.float32)

        # # Now cast to the requested dtype (bfloat16 when AMP is on)
        # sample = sample_fp32.to(dtype)
        # print(f"### In sample time, sample: {sample.dtype}")
        # # sample = sample.to(device, dtype=dtype)
        # print(f"### In sample time, sample: {sample.dtype}")
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s
    
    def sample_time_decoupled(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return sample / self.config.noise_s
    
    def sample_time_ln(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Use the same sampling method with ln_sampler
        z = torch.randn((batch_size,), device=device, dtype=torch.float32)  # (B,) shape for robot actions
        t = ln_sampler(z * self.config.P_std + self.config.P_mean, self.config.path_type)
        return t.to(dtype=dtype)
    
    def sample_times(self, batch_size, device, dtype):
        t_fm = self.sample_time(batch_size, device, dtype)
        t = self.sample_time(batch_size, device, dtype)
        if self.config.use_decoupled_beta:
            r = self.sample_time_decoupled(batch_size, device, dtype)
            t_mf, r_mf = torch.minimum(t, r), torch.maximum(t, r)
        elif self.config.use_ln_sampler:
            t = self.sample_time_ln(batch_size, device, dtype)
            r = self.sample_time_ln(batch_size, device, dtype)
            t_mf, r_mf = torch.maximum(t, r), torch.minimum(t, r)
            # 뒤집기 위함 : Gr00t의 경우 t = 0이 dataspace이기 떄문에 그 역할이 다름. 이를 보정하기 위함.
            t_mf = 1 - t_mf
            r_mf = 1 - r_mf
        else:
            r = self.sample_time(batch_size, device, dtype)
            t_mf, r_mf = torch.minimum(t, r), torch.maximum(t, r)
        return t_fm, t_mf, r_mf
    #----------------------------------------------------------

    # ---------- core forward helpers ----------
    def _predict_avg_velocity(self, z_t: torch.Tensor, r: torch.Tensor, t: torch.Tensor, *,
                              state_features: torch.Tensor, vl_embeds: torch.Tensor, embodiment_id: torch.Tensor,
                              vl_attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''
        Parameters
        - z_t : (B, T, D) : t시점에서의 latent action
        - r : (B, T, D) : reference time (r >= t)
        - t : (B, T, D) : current time
        - state_features : (B, D) : state features
        - vl_embeds : (B, T, D) : visual language embedding
        - embodiment_id : (B,) : embodiment id
        - vl_attn_mask : (B, T) : visual language attention mask

        Return : u_pred (B, T, D) : predicted average velocity
        '''
        # Meanflow에서는 continuous timestep을 사용하므로 discretized를 제거
        # (pretrained 모델에서는 discretized를 사용했으나 현재는 continuous로 통일)
        t_continuous = t[:, 0, 0]
        action_features = self.action_encoder(z_t, t_continuous, embodiment_id)
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=z_t.device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        sa_embs = torch.cat((state_features, action_features), dim=1)

        # Compute discrete timesteps for current t and reference r
        # Note : r >= t (Meanflow 모델과 달리 Gr00t의 경우에는 t = 0이 noise이기때문에 path 자체가 반대로 되어있음)
        # Unlike flow matching, we use continuous t and r here : 가장 핵심적인 부분
        #t = t[:, 0, 0] * self.num_timestep_buckets
        #r = r[:, 0, 0] * self.num_timestep_buckets
        t = t[:, 0, 0]
        r = r[:, 0, 0]
        
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embeds,
            encoder_attention_mask=vl_attn_mask,
            timestep=t,
            ref_timestep=r,
        )
        pred = self.action_decoder(model_output, embodiment_id)
        u_pred = pred[:, -z_t.shape[1] :]
        return u_pred

    # ---------- forward/training ----------
    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        self.set_frozen_modules_to_eval_mode()

        backbone_output = self.process_backbone_output(backbone_output)

        if self.config.expand_batch is not None:
            for k, v in backbone_output.items():
                ndim = len(v.shape)
                factors = [self.config.expand_batch]
                while len(factors) < ndim:
                    factors.append(1)
                expanded = v.repeat(*tuple(factors))
                backbone_output[k] = expanded
            for k, v in action_input.items():
                ndim = len(v.shape)
                factors = [self.config.expand_batch]
                while len(factors) < ndim:
                    factors.append(1)
                expanded = v.repeat(*tuple(factors))
                action_input[k] = expanded

        # Backbone features and device
        vl_embeds = backbone_output.backbone_features  # already processed in process_backbone_output
        vl_attn_mask = backbone_output.get("backbone_attention_mask", None)
        device = vl_embeds.device

        embodiment_id = action_input.embodiment_id

        # Encode state once
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Prepare action/noise and (r,t)
        actions = action_input.action
        noise = torch.randn_like(actions)

        # Pair sampling for t_fm, t_mf, r_mf in (0,1), shape (B,)
        t_fm, t_mf, r_mf = self.sample_times(actions.shape[0], device, actions.dtype)
        
        # Build shaped tensors for broadcasting
        t_fm = t_fm[:, None, None]
        t_mf = t_mf[:, None, None]
        r_mf = r_mf[:, None, None]

        # Construct z_t and instantaneous velocity v using the same interpolant
        # convention as dit_modified/loss.py (supports 'linear' and 'cosine')
        def _interpolant(x0: torch.Tensor, x1: torch.Tensor, tau: torch.Tensor, path_type: str):
            if path_type == "linear":
                alpha_t = 1.0 - tau
                sigma_t = tau
                d_alpha_t = -1.0
                d_sigma_t = 1.0
            elif path_type == "cosine":
                # Match loss.py: alpha=cos(pi/2 t), sigma=sin(pi/2 t)
                alpha_t = torch.cos(tau * torch.pi / 2.0)
                sigma_t = torch.sin(tau * torch.pi / 2.0)
                d_alpha_t = (-torch.pi / 2.0) * torch.sin(tau * torch.pi / 2.0)
                d_sigma_t = (torch.pi / 2.0) * torch.cos(tau * torch.pi / 2.0)
            else:
                raise ValueError(f"Unknown path_type: {path_type}")
            x_t = alpha_t * x0 + sigma_t * x1
            v_t = d_alpha_t * x0 + d_sigma_t * x1
            return x_t, v_t

        z_t_fm, v_inst_fm = _interpolant(noise, actions, t_fm, self.config.path_type)
        z_t_mf, v_inst_mf = _interpolant(noise, actions, t_mf, self.config.path_type)

        # ------------------------------------------------------------
        # Guidance computation: CFG (Classifier-Free Guidance)
        # TODO : CFG가 지금 현재 meanflow에만 반영이 되어있음 (flow matching에는 반영이 안되어있음) : 이를 반영할 수 있어야함
        # ------------------------------------------------------------
        v_g = v_inst_mf # Note : 이전에는 v_inst_fm이였는데 mf로 반드시 고쳐야함
        vl_embeds_for_model = vl_embeds

        if self.config.use_cfg:
            # Schedule omega, kappa on t in [t_start, t_end]
            # t_start, t_end 사이에 t가 놓여있지 않으면 t_mask = 0
            # 따라서 t_start, t_end 사이에 놓여있지 않으면 omega : 1.0, kappa : 0.0
            t_mask = ((t_mf >= self.config.cfg_t_start) & (t_mf <= self.config.cfg_t_end)).to(v_inst_mf.dtype)
            omega = t_mask * self.config.cfg_omega + (1.0 - t_mask) * 1.0
            kappa = t_mask * self.config.cfg_kappa

            # Unconditional prediction (always needed for CFG)
            # Note : 뒤에서 avg_velocity를 호출하면서 v라고 부르는 이유 : r = t가 같기 때문이다.
            v_uncond = self._predict_avg_velocity(
                z_t=z_t_mf,
                r=t_mf,
                t=t_mf,
                state_features=state_features,
                vl_embeds=torch.zeros_like(vl_embeds),
                embodiment_id=embodiment_id,
                vl_attn_mask=vl_attn_mask,
            )

            v_cond = self._predict_avg_velocity(
                z_t=z_t_mf,
                r=t_mf,
                t=t_mf,
                state_features=state_features,
                vl_embeds=vl_embeds,
                embodiment_id=embodiment_id,
                vl_attn_mask=vl_attn_mask,
            )
            
            v_g = (
                omega[:, None, None] * v_inst_mf
                + kappa[:, None, None] * v_cond
                + (1.0 - omega - kappa)[:, None, None] * v_uncond
            )

            # Classifier-free dropout
            if self.config.cfg_unconditional_prob > 0.0:
                drop_mask = (torch.rand(actions.shape[0], device=device) < self.config.cfg_unconditional_prob)
                if drop_mask.any():
                    mask_broadcast = drop_mask[:, None, None]
                    zero_vl = torch.zeros_like(vl_embeds)
                    vl_embeds_for_model = torch.where(mask_broadcast, zero_vl, vl_embeds)

        # Wrapper function for jvp with individual arguments
        def fn_meanflow(z: torch.Tensor, r_scalar: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
            return self._predict_avg_velocity(
                z_t=z,
                r=r_scalar,
                t=t_scalar,
                state_features=state_features,
                vl_embeds=vl_embeds_for_model,
                embodiment_id=embodiment_id
            )

        # tangents: (v_g, 0, 1) for computing du/dt
        tangents = (
            v_g,                    # direction for z
            torch.zeros_like(r_mf),    # no change in r
            torch.ones_like(t_mf)      # direction for t
        )
        
        # 1. jvp 방식 : 원래는 이렇게 해야하긴하는데 flash attention이 jvp를 지원하지 않음
        output = jvp(fn_meanflow, (z_t_mf, r_mf, t_mf), tangents)
        u_pred_mf, du_dt = output[0], output[1]  # Explicitly unpack the output
        # ------------------------------------------------------------
        # 2. finite-difference 방식
        # Compute velocity prediction and its time derivative
        # NOTE:
        # Flash Attention (PyTorch SDPA/flash_attn backends) does not support forward-mode AD (functorch.jvp)
        # along the attention path. Calling jvp would raise a NotImplementedError.
        # To maintain Flash-Attn performance while training MeanFlow, we approximate the total derivative
        # du/dt with a symmetric finite-difference scheme below. This introduces two extra forward passes
        # local to this block but keeps the rest of the model and attention path unchanged and accelerated.
        # If forward-mode AD support becomes available in your environment, you can switch back to the
        # original jvp-based implementation by replacing this finite-difference block with jvp calls.
        # (See commit history around this section for the previous jvp code.)
        #
        # du/dt ≈ [u(z + ε v_g, r, t + ε) - u(z - ε v_g, r, t - ε)] / (2ε)
        
        #eps_base = 1.0 / float(self.num_timestep_buckets)
        #eps_tensor = torch.full_like(t, fill_value=eps_base)
        #eps_to_top = (1.0 - t).clamp(min=1e-6)
        #eps_to_bottom = t.clamp(min=1e-6)
        #eps_eff = torch.minimum(eps_tensor, torch.minimum(eps_to_top, eps_to_bottom))

        #z_plus = z_t + eps_eff * v_g
        #z_minus = z_t - eps_eff * v_g
        #t_plus = (t + eps_eff).clamp(0.0, 1.0)
        #t_minus = (t - eps_eff).clamp(0.0, 1.0)
        
        #u_plus = fn_meanflow(z_plus, r, t_plus)
        #u_minus = fn_meanflow(z_minus, r, t_minus)
        #denom = (2.0 * eps_eff).clamp(min=1e-6)
        #du_dt = (u_plus - u_minus) / denom
        #u_pred = fn_meanflow(z_t, r, t)
        # ------------------------------------------------------------

        # 1. Flow matching loss
        u_pred_fm = self._predict_avg_velocity(
            z_t=z_t_fm,
            r=t_fm,
            t=t_fm,
            state_features=state_features,
            vl_embeds=vl_embeds_for_model,
            embodiment_id=embodiment_id,
            vl_attn_mask=vl_attn_mask,
        )
        
        fm_mse_loss, fm_lp_loss = lp_loss(u_pred_fm, v_inst_fm)
        
        action_mask = action_input.action_mask
        fm_loss = fm_lp_loss.unsqueeze(-1).unsqueeze(-1) * action_mask  # Adjust dimensions to match action_mask
        fm_loss = fm_loss.sum() / action_mask.sum()
        
        # 2. Mean flow loss
        # MeanFlow target
        u_tgt = v_g - (t_mf - r_mf) * du_dt.to(dtype=torch.float32)
        u_tgt = u_tgt.detach()

        mf_mse_loss, mf_lp_loss = lp_loss(u_pred_mf, u_tgt)
        
        action_mask = action_input.action_mask
        mf_loss = mf_lp_loss.unsqueeze(-1).unsqueeze(-1) * action_mask
        mf_loss = mf_loss.sum() / action_mask.sum()
        
        # DMF Loss
        loss = 0.5 * (fm_loss + mf_loss)
        loss_dict = {
            "fm_loss": fm_mse_loss,
            "fm_p_loss": fm_lp_loss,
            "mf_p_loss": mf_lp_loss,
            "mf_loss": mf_mse_loss,
        }
        return BatchFeature(data={
            "loss": loss, 
            "loss_dict": loss_dict,
            "fm_mse_loss": fm_mse_loss.sum() / action_mask.sum(),
            "mf_mse_loss": mf_mse_loss.sum() / action_mask.sum(),
            "fm_loss": fm_loss,
            "mf_loss": mf_loss
        })


    # ---------- inference ----------
    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        backbone_output = self.process_backbone_output(backbone_output)

        vl_embeds = backbone_output.backbone_features
        vl_attn_mask = backbone_output.get("backbone_attention_mask", None)
        embodiment_id = action_input.embodiment_id

        # Encode state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device

        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps
        
        if self.config.use_pendulum_sampler:
            for i in range(num_steps):
                t_cont = i * dt
                t_last_cont = 1
                next_t = min(1.0, t_cont + dt)
                t = torch.full((batch_size, 1, 1), fill_value=t_cont, device=device, dtype=actions.dtype)
                t_last = torch.full((batch_size, 1, 1), fill_value=t_last_cont, device=device, dtype=actions.dtype)
                u_pred = self._predict_avg_velocity(
                    z_t=actions,
                    r=t_last,
                    t=t,
                    state_features=state_features,
                    vl_embeds=vl_embeds,
                    embodiment_id=embodiment_id,
                    vl_attn_mask=vl_attn_mask,
                )
                pred_actions = actions + dt * u_pred
                noise = torch.randn_like(actions)
                
                actions = (1 - next_t) * noise + next_t * pred_actions

        else:
            for i in range(num_steps):
                # Continuous t for encoder
                # Note : r >= t (Meanflow 모델과 달리 Gr00t의 경우에는 t = 0이 noise이기때문에 path 자체가 반대로 되어있음)
                t_cont = i * dt
                r_cont = min(1.0, t_cont + dt)

                # Predict average velocity using the shared helper for consistency with training
                r = torch.full((batch_size, 1, 1), fill_value=r_cont, device=device, dtype=actions.dtype)
                t = torch.full((batch_size, 1, 1), fill_value=t_cont, device=device, dtype=actions.dtype)
                u_pred = self._predict_avg_velocity(
                    z_t=actions,
                    r=r,
                    t=t,
                    state_features=state_features,
                    vl_embeds=vl_embeds,
                    embodiment_id=embodiment_id,
                    vl_attn_mask=vl_attn_mask,
                )

                # Euler update per MeanFlow: z_{t+dt} = z_t + dt * u
                actions = actions + dt * u_pred

        return BatchFeature(data={"action_pred": actions})

    # No runtime guidance utilities; MeanFlow uses training-time improved CFG only.

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


