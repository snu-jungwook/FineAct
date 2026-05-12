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

from typing import Optional

import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import (
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    Timesteps,
)
from torch import nn


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps):
        dtype = next(self.parameters()).dtype
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        timesteps_emb = self.timestep_embedder(timesteps_proj)  # (N, D)
        return timesteps_emb


class AdaLayerNorm(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        chunk_dim: int = 0,
    ):
        super().__init__()
        self.chunk_dim = chunk_dim
        output_dim = embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        temb = self.linear(self.silu(temb))
        scale, shift = temb.chunk(2, dim=1)
        x = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x
    
class OrgBasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",  # 'layer_norm', 'ada_norm', 'ada_norm_zero', 'ada_norm_single', 'ada_norm_continuous', 'layer_norm_i2vgen'
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        attention_type: str = "default",
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.activation_fn = activation_fn
        self.attention_bias = attention_bias
        self.norm_elementwise_affine = norm_elementwise_affine
        self.positional_embeddings = positional_embeddings
        self.num_positional_embeddings = num_positional_embeddings
        self.norm_type = norm_type

        if positional_embeddings and (num_positional_embeddings is None):
            raise ValueError(
                "If `positional_embedding` type is defined, `num_positition_embeddings` must also be defined."
            )

        if positional_embeddings == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEmbedding(
                dim, max_seq_length=num_positional_embeddings
            )
        else:
            self.pos_embed = None

        # Define 3 blocks. Each block has its own normalization layer.
        # 1. Self-Attn
        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            out_bias=attention_out_bias,
        )

        # 3. Feed-forward
        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
        if final_dropout:
            self.final_dropout = nn.Dropout(dropout)
        else:
            self.final_dropout = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:

        # 0. Self-Attention
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        attn_output = self.attn1(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            # encoder_attention_mask=encoder_attention_mask,
        )
        if self.final_dropout:
            attn_output = self.final_dropout(attn_output)

        hidden_states = attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        # 4. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)

        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states


class MMDiTTransformerBlock(nn.Module):
    def __init__(
        self,
        action_dim: int,
        vlm_dim: Optional[int],
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",  # 'layer_norm', 'ada_norm', 'ada_norm_zero', 'ada_norm_single', 'ada_norm_continuous', 'layer_norm_i2vgen'
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        attention_type: str = "default",
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.vlm_dim = vlm_dim if vlm_dim is not None else action_dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.activation_fn = activation_fn
        self.attention_bias = attention_bias
        self.norm_elementwise_affine = norm_elementwise_affine
        self.positional_embeddings = positional_embeddings
        self.num_positional_embeddings = num_positional_embeddings
        self.norm_type = norm_type

        if positional_embeddings and (num_positional_embeddings is None):
            raise ValueError(
                "If `positional_embedding` type is defined, `num_positition_embeddings` must also be defined."
            )

        if positional_embeddings == "sinusoidal":
            self.pos_embed_action = SinusoidalPositionalEmbedding(
                self.action_dim, max_seq_length=num_positional_embeddings
            )
            self.pos_embed_vlm = SinusoidalPositionalEmbedding(
                self.vlm_dim, max_seq_length=num_positional_embeddings
            )
        else:
            self.pos_embed_action = None
            self.pos_embed_vlm = None

        # Define 3 blocks. Each block has its own normalization layer.
        # 1. Self-Attn
        if norm_type == "ada_norm":
            self.norm1_action = AdaLayerNorm(self.action_dim)
            self.norm1_vlm = AdaLayerNorm(self.vlm_dim)
        else:
            self.norm1_action = nn.LayerNorm(self.action_dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)
            self.norm1_vlm = nn.LayerNorm(self.vlm_dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        self.inner_dim = num_attention_heads * attention_head_dim
        self.attention_dropout = dropout
        self.scale = attention_head_dim**-0.5

        self.to_q_action = nn.Linear(self.action_dim, self.inner_dim, bias=attention_bias)
        self.to_k_action = nn.Linear(self.action_dim, self.inner_dim, bias=attention_bias)
        self.to_v_action = nn.Linear(self.action_dim, self.inner_dim, bias=attention_bias)
        self.to_out_action = nn.Linear(self.inner_dim, self.action_dim, bias=attention_out_bias)

        self.to_q_vlm = nn.Linear(self.vlm_dim, self.inner_dim, bias=attention_bias)
        self.to_k_vlm = nn.Linear(self.vlm_dim, self.inner_dim, bias=attention_bias)
        self.to_v_vlm = nn.Linear(self.vlm_dim, self.inner_dim, bias=attention_bias)
        self.to_out_vlm = nn.Linear(self.inner_dim, self.vlm_dim, bias=attention_out_bias)

        # 3. Feed-forward
        self.norm3_action = nn.LayerNorm(self.action_dim, norm_eps, norm_elementwise_affine)
        self.norm3_vlm = nn.LayerNorm(self.vlm_dim, norm_eps, norm_elementwise_affine)
        
        self.ff_action = FeedForward(
            self.action_dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
        self.ff_vlm = FeedForward(
            self.vlm_dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )

        if final_dropout:
            self.final_dropout = nn.Dropout(dropout)
        else:
            self.final_dropout = None

    def _project_qkv(self, hidden_states, to_q, to_k, to_v):
        batch_size, seq_len, _ = hidden_states.shape
        q = to_q(hidden_states).view(batch_size, seq_len, self.num_attention_heads, self.attention_head_dim).transpose(1, 2)
        k = to_k(hidden_states).view(batch_size, seq_len, self.num_attention_heads, self.attention_head_dim).transpose(1, 2)
        v = to_v(hidden_states).view(batch_size, seq_len, self.num_attention_heads, self.attention_head_dim).transpose(1, 2)
        return q, k, v
    
    def _scaled_dot_product_attention(self, q, k, v, attention_mask):
        if attention_mask is not None:
            # Expect attention_mask as (B, 1, 1, S) or broadcastable
            attn_mask = attention_mask
        else:
            attn_mask = None
        dropout_p = self.attention_dropout if self.training else 0.0
        attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
        return attn_output

    def forward(
        self,
        action_hidden_states: torch.Tensor,
        vlm_hidden_states: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        action_temb: Optional[torch.LongTensor] = None,
        vlm_temb: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:

        # 0. Self-Attention
        if self.norm_type == "ada_norm":
            action_hidden_states = self.norm1_action(action_hidden_states, action_temb)
            if vlm_hidden_states is not None:
                vlm_hidden_states = self.norm1_vlm(vlm_hidden_states, vlm_temb)
        else:
            action_hidden_states = self.norm1_action(action_hidden_states)
            if vlm_hidden_states is not None:
                vlm_hidden_states = self.norm1_vlm(vlm_hidden_states)

        if self.pos_embed_action is not None:
            action_hidden_states = self.pos_embed_action(action_hidden_states)
            if vlm_hidden_states is not None:
                vlm_hidden_states = self.pos_embed_vlm(vlm_hidden_states)
        
        q_action, k_action, v_action = self._project_qkv(
            action_hidden_states, self.to_q_action, self.to_k_action, self.to_v_action
        )
        if vlm_hidden_states is not None:
            q_vlm, k_vlm, v_vlm = self._project_qkv(
                vlm_hidden_states, self.to_q_vlm, self.to_k_vlm, self.to_v_vlm
            )
            q = torch.cat((q_action, q_vlm), dim=2)
            k = torch.cat((k_action, k_vlm), dim=2)
            v = torch.cat((v_action, v_vlm), dim=2)
            attn_output = self._scaled_dot_product_attention(q, k, v, attention_mask)
            attn_output = attn_output.transpose(1, 2).reshape(action_hidden_states.shape[0], -1, self.inner_dim)
            
            action_len = action_hidden_states.shape[1]
            action_states = attn_output[:, :action_len, :]
            vlm_states = attn_output[:, action_len:, :]
            action_states = self.to_out_action(action_states)
            vlm_states = self.to_out_vlm(vlm_states)
        else:
            attn_output = self._scaled_dot_product_attention(q_action, k_action, v_action, attention_mask)
            attn_output = attn_output.transpose(1, 2).reshape(action_hidden_states.shape[0], -1, self.inner_dim)
            action_states = self.to_out_action(attn_output)
            vlm_states = None

        if self.final_dropout:
            action_states = self.final_dropout(action_states)
            if vlm_states is not None:
                vlm_states = self.final_dropout(vlm_states)

        action_states = action_states + action_hidden_states
        if vlm_states is not None:
            vlm_states = vlm_states + vlm_hidden_states

        if action_states.ndim == 4:
            action_states = action_states.squeeze(1)
        if vlm_states is not None and vlm_states.ndim == 4:
            vlm_states = vlm_states.squeeze(1)
        
        norm_action_states = self.norm3_action(action_states)
        ff_out_action = self.ff_action(norm_action_states)
        ff_out_action = ff_out_action + action_states

        if ff_out_action.ndim == 4:
            ff_out_action = ff_out_action.squeeze(1)

        if vlm_states is not None:
            norm_vlm_states = self.norm3_vlm(vlm_states)
            ff_out_vlm = self.ff_vlm(norm_vlm_states)
            ff_out_vlm = ff_out_vlm + vlm_states
            if ff_out_vlm.ndim == 4:
                ff_out_vlm = ff_out_vlm.squeeze(1)
        else:
            ff_out_vlm = None

        return ff_out_action, ff_out_vlm


class DualStreamBlock(nn.Module):
    def __init__(
        self,
        mode: str,
        mmdit_block: Optional[MMDiTTransformerBlock] = None,
        action_block: Optional[OrgBasicTransformerBlock] = None,
        vlm_block: Optional[OrgBasicTransformerBlock] = None,
    ):
        super().__init__()
        self.mode = mode
        self.mmdit_block = mmdit_block
        self.action_block = action_block
        self.vlm_block = vlm_block

    def forward(
        self,
        action_states: torch.Tensor,
        vlm_states: Optional[torch.Tensor],
        encoder_hidden_states: Optional[torch.Tensor],
        action_temb: Optional[torch.LongTensor],
        vlm_temb: Optional[torch.LongTensor],
    ):
        if self.mode == "mmdit":
            return self.mmdit_block(
                action_states,
                vlm_states,
                attention_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                action_temb=action_temb,
                vlm_temb=vlm_temb,
            )

        action_states = self.action_block(
            action_states,
            attention_mask=None,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=None,
            temb=action_temb,
        )
        if vlm_states is not None:
            vlm_states = self.vlm_block(
                vlm_states,
                attention_mask=None,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=None,
                temb=vlm_temb,
            )
        return action_states, vlm_states


class DiT(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        action_input_dim: Optional[int] = None,
        vlm_input_dim: Optional[int] = None,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
        cross_attention_dim: Optional[int] = None,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.action_input_dim = action_input_dim or self.inner_dim
        self.vlm_input_dim = vlm_input_dim or self.inner_dim
        self.gradient_checkpointing = False

        # Timestep encoders (separate dims for action/vlm streams)
        self.action_timestep_encoder = TimestepEncoder(
            embedding_dim=self.action_input_dim, compute_dtype=self.config.compute_dtype
        )
        self.vlm_timestep_encoder = TimestepEncoder(
            embedding_dim=self.vlm_input_dim, compute_dtype=self.config.compute_dtype
        )

        all_blocks = []
        for idx in range(self.config.num_layers):

            use_self_attn = idx % 2 == 1 and interleave_self_attention
            curr_cross_attention_dim = cross_attention_dim if not use_self_attn else None

            if use_self_attn:
                all_blocks += [
                    DualStreamBlock(
                        mode="mmdit",
                        mmdit_block=MMDiTTransformerBlock(
                            self.action_input_dim,
                            self.vlm_input_dim,
                            self.config.num_attention_heads,
                            self.config.attention_head_dim,
                            dropout=self.config.dropout,
                            activation_fn=self.config.activation_fn,
                            attention_bias=self.config.attention_bias,
                            upcast_attention=self.config.upcast_attention,
                            norm_type=norm_type,
                            norm_elementwise_affine=self.config.norm_elementwise_affine,
                            norm_eps=self.config.norm_eps,
                            positional_embeddings=positional_embeddings,
                            num_positional_embeddings=self.config.max_num_positional_embeddings,
                            final_dropout=final_dropout,
                            cross_attention_dim=curr_cross_attention_dim,
                        ),
                    )
                ]
            else:
                all_blocks += [
                    DualStreamBlock(
                        mode="cross",
                        action_block=OrgBasicTransformerBlock(
                            self.action_input_dim,
                            self.config.num_attention_heads,
                            self.config.attention_head_dim,
                            dropout=self.config.dropout,
                            activation_fn=self.config.activation_fn,
                            attention_bias=self.config.attention_bias,
                            upcast_attention=self.config.upcast_attention,
                            norm_type=norm_type,
                            norm_elementwise_affine=self.config.norm_elementwise_affine,
                            norm_eps=self.config.norm_eps,
                            positional_embeddings=positional_embeddings,
                            num_positional_embeddings=self.config.max_num_positional_embeddings,
                            final_dropout=final_dropout,
                            cross_attention_dim=curr_cross_attention_dim,
                        ),
                        vlm_block=OrgBasicTransformerBlock(
                            self.vlm_input_dim,
                            self.config.num_attention_heads,
                            self.config.attention_head_dim,
                            dropout=self.config.dropout,
                            activation_fn=self.config.activation_fn,
                            attention_bias=self.config.attention_bias,
                            upcast_attention=self.config.upcast_attention,
                            norm_type=norm_type,
                            norm_elementwise_affine=self.config.norm_elementwise_affine,
                            norm_eps=self.config.norm_eps,
                            positional_embeddings=positional_embeddings,
                            num_positional_embeddings=self.config.max_num_positional_embeddings,
                            final_dropout=final_dropout,
                            cross_attention_dim=curr_cross_attention_dim,
                        ),
                    )
                ]
        self.blocks = nn.ModuleList(all_blocks)

        # Output blocks
        self.norm_out_action = nn.LayerNorm(self.action_input_dim, elementwise_affine=False, eps=1e-6)
        self.norm_out_vlm = nn.LayerNorm(self.vlm_input_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1_action = nn.Linear(self.action_input_dim, 2 * self.action_input_dim)
        self.proj_out_1_vlm = nn.Linear(self.vlm_input_dim, 2 * self.vlm_input_dim)
        
        self.proj_out_2_action = nn.Linear(self.action_input_dim, self.config.output_dim)
        self.proj_out_2_vlm = nn.Linear(self.vlm_input_dim, self.vlm_input_dim)
        
        print(
            "Total number of DiT parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def forward(
        self,
        action_features: torch.Tensor,  # Shape: (B, T, D)
        vlm_features: Optional[torch.Tensor],  # Shape: (B, T, D)
        encoder_hidden_states: torch.Tensor,  # Shape: (B, S, D)
        action_timestep: Optional[torch.LongTensor] = None,
        vlm_timestep: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_all_hidden_states: bool = False,
    ):
        # Encode timesteps
        action_temb = self.action_timestep_encoder(action_timestep)
        vlm_temb = self.vlm_timestep_encoder(vlm_timestep) if vlm_features is not None else None

        # Process through transformer blocks - single pass through the blocks
        action_features = action_features.contiguous()
        if vlm_features is not None:
            vlm_features = vlm_features.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()

        all_action_hidden_states = [action_features]
        all_vlm_hidden_states = [vlm_features] if vlm_features is not None else None

        action_states = action_features
        vlm_states = vlm_features

        # print("action_temb has nan", torch.isnan(action_temb).any())
        # print("vlm_temb has nan", torch.isnan(vlm_temb).any())
        # print("action_features has nan", torch.isnan(action_features).any())
        # print("vlm_features has nan", torch.isnan(vlm_features).any())
        # print("encoder_hidden_states has nan", torch.isnan(encoder_hidden_states).any())

        # Process through transformer blocks
        for block in self.blocks:
            action_states, vlm_states = block(
                action_states,
                vlm_states,
                encoder_hidden_states=encoder_hidden_states,
                action_temb=action_temb,
                vlm_temb=vlm_temb,
            )
            all_action_hidden_states.append(action_states)
            if all_vlm_hidden_states is not None:
                all_vlm_hidden_states.append(vlm_states)

            # print(f"block {idx} action states has nan", torch.isnan(action_states).any())
            # print(f"block {idx} vlm states has nan", torch.isnan(vlm_states).any())

        # print("after mmdit blocks, action states shape: ", action_states.shape)
        # print("after mmdit blocks, vlm states shape: ", vlm_states.shape)
        # exit()
        
        # Output processing
        action_conditioning = action_temb
        shift_action, scale_action = self.proj_out_1_action(F.silu(action_conditioning)).chunk(2, dim=1)
        action_states = self.norm_out_action(action_states) * (1 + scale_action[:, None]) + shift_action[:, None]
        if vlm_states is not None:
            vlm_conditioning = vlm_temb
            shift_vlm, scale_vlm = self.proj_out_1_vlm(F.silu(vlm_conditioning)).chunk(2, dim=1)
            vlm_states = self.norm_out_vlm(vlm_states) * (1 + scale_vlm[:, None]) + shift_vlm[:, None]

        # print("final_action_states has nan", torch.isnan(action_states).any())
        # print("final_vlm_states has nan", torch.isnan(vlm_states).any())

        if return_all_hidden_states:
            return (
                self.proj_out_2_action(action_states),
                self.proj_out_2_vlm(vlm_states) if vlm_states is not None else None,
                all_action_hidden_states,
                all_vlm_hidden_states,
            )
        else:
            return self.proj_out_2_action(action_states), self.proj_out_2_vlm(vlm_states) if vlm_states is not None else None

    def freeze_reasoning_flow_parameters(self):
        for block in self.blocks:
            if block.mode == "mmdit":
                for param in block.mmdit_block.norm1_vlm.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.norm3_vlm.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.ff_vlm.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.to_q_vlm.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.to_k_vlm.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.to_v_vlm.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.to_out_vlm.parameters():
                    param.requires_grad = False
            else:
                block.vlm_block.requires_grad_(False)
        for param in self.norm_out_vlm.parameters():
            param.requires_grad = False
        for param in self.proj_out_1_vlm.parameters():
            param.requires_grad = False
        for param in self.proj_out_2_vlm.parameters():
            param.requires_grad = False

    def freeze_action_flow_parameters(self):
        for block in self.blocks:
            if block.mode == "mmdit":
                for param in block.mmdit_block.norm1_action.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.norm3_action.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.ff_action.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.to_q_action.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.to_k_action.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.to_v_action.parameters():
                    param.requires_grad = False
                for param in block.mmdit_block.to_out_action.parameters():
                    param.requires_grad = False
            else:
                if block.action_block is not None:
                    block.action_block.requires_grad_(False)
        for param in self.action_timestep_encoder.parameters():
            param.requires_grad = False
        for param in self.norm_out_action.parameters():
            param.requires_grad = False
        for param in self.proj_out_1_action.parameters():
            param.requires_grad = False
        for param in self.proj_out_2_action.parameters():
            param.requires_grad = False


class SelfAttentionTransformer(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = False

        self.transformer_blocks = nn.ModuleList(
            [
                OrgBasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    dropout=self.config.dropout,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    final_dropout=final_dropout,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        print(
            "Total number of SelfAttentionTransformer parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        return_all_hidden_states: bool = False,
    ):
        # Process through transformer blocks - single pass through the blocks
        hidden_states = hidden_states.contiguous()
        all_hidden_states = [hidden_states]

        # Process through transformer blocks
        for idx, block in enumerate(self.transformer_blocks):
            hidden_states = block(hidden_states)
            all_hidden_states.append(hidden_states)

        if return_all_hidden_states:
            return hidden_states, all_hidden_states
        else:
            return hidden_states
