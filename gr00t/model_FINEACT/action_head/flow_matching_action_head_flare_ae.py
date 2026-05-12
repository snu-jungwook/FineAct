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
from typing import Optional, Tuple
from gr00t.model.action_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)
from gr00t.model.trm.layers import rms_norm, LinearSwish, SwiGLU, Attention, RotaryEmbedding, CosSin, CastedEmbedding, CastedLinear
from gr00t.model.trm.common import trunc_normal_init_
from .cross_attention_dit import DiT, SelfAttentionTransformer

# ============================================================================ #
# MAETok (Masked Autoencoder Tokenizer) Helper Functions and Classes
# ============================================================================ #

class JointAttentionBlock(nn.Module):
    """
    Joint Attention Block for Parallel Streams with Dimension Persistence.
    Implements MM-DiT style parallel stream processing where each modality
    maintains its own dimension while performing joint attention.
    
    Optimized version using F.scaled_dot_product_attention for Flash Attention support.
    """
    def __init__(self, dim_x, dim_z, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.dim_x = dim_x
        self.dim_z = dim_z
        self.num_heads = num_heads
        self.head_dim = min(dim_x, dim_z) // num_heads  # Shared attention dimension
        self.inner_dim = num_heads * self.head_dim
        
        # X Stream (VLM features)
        self.norm1_x = nn.LayerNorm(dim_x)
        self.qkv_x = nn.Linear(dim_x, 3 * self.inner_dim, bias=True)
        self.proj_x = nn.Linear(self.inner_dim, dim_x, bias=True)
        
        # Z Stream (Latent tokens)
        self.norm1_z = nn.LayerNorm(dim_z)
        self.qkv_z = nn.Linear(dim_z, 3 * self.inner_dim, bias=True)
        self.proj_z = nn.Linear(self.inner_dim, dim_z, bias=True)
        
        # MLP for X stream
        self.norm2_x = nn.LayerNorm(dim_x)
        self.mlp_x = nn.Sequential(
            nn.Linear(dim_x, int(dim_x * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim_x * mlp_ratio), dim_x),
            nn.Dropout(dropout),
        )
        
        # MLP for Z stream
        self.norm2_z = nn.LayerNorm(dim_z)
        self.mlp_z = nn.Sequential(
            nn.Linear(dim_z, int(dim_z * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim_z * mlp_ratio), dim_z),
            nn.Dropout(dropout),
        )
        
        self.dropout_p = dropout  # For SDPA
        
    def forward(self, x, z, x_mask=None):
        """
        Args:
            x: (B, Lx, dim_x) VLM features
            z: (B, Lz, dim_z) Latent tokens
            x_mask: (B, Lx) attention mask where 1=valid, 0=pad
        Returns:
            x: (B, Lx, dim_x) Updated VLM features
            z: (B, Lz, dim_z) Updated latent tokens
        """
        B, Lx, _ = x.shape
        _, Lz, _ = z.shape
        
        # ============================================================================ #
        # Joint Attention (Optimized with SDPA)
        # ============================================================================ #
        # Normalize
        x_norm = self.norm1_x(x)
        z_norm = self.norm1_z(z)
        
        # QKV projection: (B, L, 3*inner_dim) -> (B, L, 3, num_heads, head_dim) -> (3, B, num_heads, L, head_dim)
        qkv_x = self.qkv_x(x_norm).view(B, Lx, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        qkv_z = self.qkv_z(z_norm).view(B, Lz, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        
        q_x, k_x, v_x = qkv_x[0], qkv_x[1], qkv_x[2]  # (B, num_heads, Lx, head_dim)
        q_z, k_z, v_z = qkv_z[0], qkv_z[1], qkv_z[2]  # (B, num_heads, Lz, head_dim)
        
        # Joint Q, K, V: concatenate along sequence dimension
        q_joint = torch.cat([q_x, q_z], dim=2)  # (B, num_heads, Lx+Lz, head_dim)
        k_joint = torch.cat([k_x, k_z], dim=2)  # (B, num_heads, Lx+Lz, head_dim)
        v_joint = torch.cat([v_x, v_z], dim=2)  # (B, num_heads, Lx+Lz, head_dim)
        
        # Prepare attention mask for SDPA
        # SDPA expects boolean mask where True=attend, False=masked
        attn_mask = None
        if x_mask is not None:
            # x_mask: (B, Lx) where 1=valid, 0=pad
            # Create joint mask: X positions follow x_mask, Z positions are always valid
            z_mask = torch.ones(B, Lz, device=x.device, dtype=x_mask.dtype)
            full_mask = torch.cat([x_mask, z_mask], dim=1)  # (B, Lx+Lz)
            
            # Convert to boolean and expand for SDPA: (B, 1, 1, Lx+Lz)
            # This will be broadcast to (B, num_heads, Lx+Lz, Lx+Lz)
            attn_mask = full_mask.view(B, 1, 1, Lx + Lz).bool()
        
        # Single scaled dot product attention (uses Flash Attention when available)
        out_joint = F.scaled_dot_product_attention(
            q_joint, k_joint, v_joint,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False
        )  # (B, num_heads, Lx+Lz, head_dim)
        
        # Split and project back to original dimensions
        out_joint = out_joint.transpose(1, 2)  # (B, Lx+Lz, num_heads, head_dim)
        out_x = out_joint[:, :Lx].reshape(B, Lx, -1)  # (B, Lx, inner_dim)
        out_z = out_joint[:, Lx:].reshape(B, Lz, -1)  # (B, Lz, inner_dim)
        
        x = x + self.proj_x(out_x)
        z = z + self.proj_z(out_z)
        
        # ============================================================================ #
        # Independent MLP
        # ============================================================================ #
        x = x + self.mlp_x(self.norm2_x(x))
        z = z + self.mlp_z(self.norm2_z(z))
        
        return x, z

class MultiModalJointAttentionBlock(nn.Module):
    """
    3개의 서로 다른 차원을 가진 스트림(x, y, z)을 위한 Joint Attention Block.
    각 스트림은 고유한 차원을 유지하면서 Joint Attention을 통해 상호작용합니다.
    """
    def __init__(self, dim_x, dim_y, dim_z, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        
        # Shared attention dimension을 결정합니다.
        # 모든 스트림이 공유할 head_dim을 설정 (보통 가장 작은 차원을 기준으로 하거나 명시적으로 설정)
        self.head_dim = max(dim_x, dim_y, dim_z) // num_heads
        self.inner_dim = num_heads * self.head_dim
        
        # --- X Stream (e.g., Visual) ---
        self.norm1_x = nn.LayerNorm(dim_x)
        self.qkv_x = nn.Linear(dim_x, 3 * self.inner_dim)
        self.proj_x = nn.Linear(self.inner_dim, dim_x)
        self.norm2_x = nn.LayerNorm(dim_x)
        self.mlp_x = self._make_mlp(dim_x, mlp_ratio, dropout)
        
        # --- Y Stream (e.g., Audio or Text) ---
        self.norm1_y = nn.LayerNorm(dim_y)
        self.qkv_y = nn.Linear(dim_y, 3 * self.inner_dim)
        self.proj_y = nn.Linear(self.inner_dim, dim_y)
        self.norm2_y = nn.LayerNorm(dim_y)
        self.mlp_y = self._make_mlp(dim_y, mlp_ratio, dropout)
        
        # --- Z Stream (e.g., Latent Tokens) ---
        self.norm1_z = nn.LayerNorm(dim_z)
        self.qkv_z = nn.Linear(dim_z, 3 * self.inner_dim)
        self.proj_z = nn.Linear(self.inner_dim, dim_z)
        self.norm2_z = nn.LayerNorm(dim_z)
        self.mlp_z = self._make_mlp(dim_z, mlp_ratio, dropout)
        
        self.dropout_p = dropout

    def _make_mlp(self, dim, ratio, dropout):
        return nn.Sequential(
            nn.Linear(dim, int(dim * ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, y, z, x_mask=None, y_mask=None):
        """
        Args:
            x: (B, Lx, dim_x)
            y: (B, Ly, dim_y)
            z: (B, Lz, dim_z)
            x_mask, y_mask: (B, L) 1=valid, 0=pad
        """
        B, Lx, _ = x.shape
        _, Ly, _ = y.shape
        _, Lz, _ = z.shape

        # 1. Normalize & QKV Projection (각자의 차원에서 inner_dim으로 투영)
        qkv_x = self.qkv_x(self.norm1_x(x)).view(B, Lx, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        qkv_y = self.qkv_y(self.norm1_y(y)).view(B, Ly, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        qkv_z = self.qkv_z(self.norm1_z(z)).view(B, Lz, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        # 2. Split Q, K, V
        qx, kx, vx = qkv_x[0], qkv_x[1], qkv_x[2]
        qy, ky, vy = qkv_y[0], qkv_y[1], qkv_y[2]
        qz, kz, vz = qkv_z[0], qkv_z[1], qkv_z[2]

        # 3. Join all modalities in sequence dimension
        q_joint = torch.cat([qx, qy, qz], dim=2)  # (B, nh, Lx+Ly+Lz, hd)
        k_joint = torch.cat([kx, ky, kz], dim=2)
        v_joint = torch.cat([vx, vy, vz], dim=2)

        # 4. Integrated Masking
        attn_mask = None
        if x_mask is not None or y_mask is not None:
            mx = x_mask if x_mask is not None else torch.ones(B, Lx, device=x.device)
            my = y_mask if y_mask is not None else torch.ones(B, Ly, device=y.device)
            mz = torch.ones(B, Lz, device=z.device)
            
            full_mask = torch.cat([mx, my, mz], dim=1)
            attn_mask = full_mask.view(B, 1, 1, -1).bool()

        # 5. Scaled Dot Product Attention (Flash Attention 지원)
        out_joint = F.scaled_dot_product_attention(
            q_joint, k_joint, v_joint,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False
        )

        # 6. Separate back to original streams
        out_joint = out_joint.transpose(1, 2) # (B, L_total, inner_dim)
        out_x = out_joint[:, :Lx].reshape(B, Lx, -1)
        out_y = out_joint[:, Lx:Lx+Ly].reshape(B, Ly, -1)
        out_z = out_joint[:, Lx+Ly:].reshape(B, Lz, -1)

        # 7. Project back to original dimensions & Residual
        x = x + self.proj_x(out_x)
        y = y + self.proj_y(out_y)
        z = z + self.proj_z(out_z)

        # 8. Independent MLPs (각자의 차원에서 수행)
        x = x + self.mlp_x(self.norm2_x(x))
        y = y + self.mlp_y(self.norm2_y(y))
        z = z + self.mlp_z(self.norm2_z(z))

        return x, y, z


class MAEEncoder(nn.Module):
    """
    Masked Autoencoder Encoder with Parallel Streams.
    Encodes VLM hidden states and learnable latent tokens jointly.
    """
    def __init__(
        self,
        dim_x,
        dim_y,
        dim_z,
        num_latent_tokens,
        num_layers,
        num_heads,
        mlp_ratio=4.0,
        dropout=0.0,
        use_action_input_in_maetok=False,
        mask_ratio=0.0,
        mask_ratio_y=None,
        only_use_action_input_in_maetok=False,
    ):
        super().__init__()
        self.dim_x = dim_x
        self.dim_z = dim_z
        self.dim_y = dim_y
        self.num_latent_tokens = num_latent_tokens
        self.use_action_input_in_maetok = use_action_input_in_maetok
        self.only_use_action_input_in_maetok = only_use_action_input_in_maetok
        # Learnable latent tokens (Z stream)
        self.latent_tokens = nn.Parameter(torch.randn(num_latent_tokens, dim_z) * 0.02)
        
        actual_mask_ratio = 0.0
        if mask_ratio is not None:
            if isinstance(mask_ratio, (list, tuple)):
                # Random ratio in range
                min_ratio, max_ratio = mask_ratio
                actual_mask_ratio = torch.rand(1).item() * (max_ratio - min_ratio) + min_ratio
            elif isinstance(mask_ratio, (int, float)):
                actual_mask_ratio = float(mask_ratio)
        
        if actual_mask_ratio > 0.0:
            # Mask token for X stream
            self.mask_token = nn.Parameter(torch.randn(1, 1, dim_x) * 0.02)
        else:
            self.mask_token = None

        #print("let's make layers")
        if self.only_use_action_input_in_maetok:
            #print("only_use_action_input_in_maetok make JointAttentionBlock")
            self.mask_token_y = nn.Parameter(torch.randn(1, 1, dim_y) * 0.02)
            self.layers = nn.ModuleList([
                JointAttentionBlock(dim_y, dim_z, num_heads, mlp_ratio, dropout)
                for _ in range(num_layers)
            ])
        
        elif self.use_action_input_in_maetok:
            self.mask_token_y = nn.Parameter(torch.randn(1, 1, dim_y) * 0.02)
            # Joint attention layers
            self.layers = nn.ModuleList([
                MultiModalJointAttentionBlock(dim_x, dim_y, dim_z, num_heads, mlp_ratio, dropout)
                for _ in range(num_layers)
            ])
        else:
            # Joint attention layers
            self.layers = nn.ModuleList([
                JointAttentionBlock(dim_x, dim_z, num_heads, mlp_ratio, dropout)
                for _ in range(num_layers)
            ])
        
        
    def forward(self, x, x_mask=None, y=None, y_mask=None, mask_ratio=None, mask_ratio_y=None):
        """
        Args:
            x: (B, Lx, dim_x) VLM hidden states
            x_mask: (B, Lx) attention mask where 1=valid, 0=pad
            mask_ratio: float or tuple, ratio of tokens to mask
                       - None or 0.0: no masking
                       - float: fixed ratio
                       - tuple (min, max): random ratio in range
        Returns:
            z: (B, num_latent_tokens, dim_z) Encoded latent tokens
            x_masked: (B, Lx, dim_x) Masked x (for reconstruction target)
            mask_indices: (B, Lx) boolean mask of masked positions
        """
        if x is not None:
            B, Lx, _ = x.shape
        else:
            B, Ly, _ = y.shape
        
        # Initialize latent tokens
        z = self.latent_tokens.unsqueeze(0).expand(B, -1, -1)
        
        # Coerce string-based ratios (e.g. ["0.4","0.6"]) to floats
        if isinstance(mask_ratio, (list, tuple)) and mask_ratio and isinstance(mask_ratio[0], str):
            mask_ratio = tuple(float(v) for v in mask_ratio)
        if isinstance(mask_ratio_y, (list, tuple)) and mask_ratio_y and isinstance(mask_ratio_y[0], str):
            mask_ratio_y = tuple(float(v) for v in mask_ratio_y)

        # Determine actual mask ratio for X
        actual_mask_ratio = 0.0
        if mask_ratio is not None:
            if isinstance(mask_ratio, (list, tuple)):
                # Random ratio in range
                min_ratio, max_ratio = mask_ratio
                actual_mask_ratio = torch.rand(1).item() * (max_ratio - min_ratio) + min_ratio
            elif isinstance(mask_ratio, (int, float)):
                actual_mask_ratio = float(mask_ratio)

        # Determine actual mask ratio for Y (fallback to X ratio if not provided)
        actual_mask_ratio_y = actual_mask_ratio
        if mask_ratio_y is not None:
            if isinstance(mask_ratio_y, (list, tuple)):
                # Convert to float if string tuple
                min_ratio_y = float(mask_ratio_y[0])
                max_ratio_y = float(mask_ratio_y[1])
                actual_mask_ratio_y = torch.rand(1).item() * (max_ratio_y - min_ratio_y) + min_ratio_y
            elif isinstance(mask_ratio_y, (int, float)):
                actual_mask_ratio_y = float(mask_ratio_y)
        
        # Apply masking to X stream if actual_mask_ratio > 0
        mask_indices = None
        if x is not None:
            x_masked = x.clone()
        else:
            x_masked = None
        #print(f"actual_mask_ratio: {actual_mask_ratio}, actual_mask_ratio_y: {actual_mask_ratio_y}, x shape: {x.shape}, y shape: {y.shape}")
        #print(f"actual_mask_ratio: {actual_mask_ratio}, actual_mask_ratio_y: {actual_mask_ratio_y},  y shape: {y.shape}")
        if actual_mask_ratio > 0.0 and actual_mask_ratio < 1.0 and x is not None:
            # Random masking
            num_masked = int(Lx * actual_mask_ratio)
            if num_masked > 0:
                # Create random mask
                noise = torch.rand(B, Lx, device=x.device)
                if x_mask is not None:
                    # Don't mask padded positions
                    noise = noise * x_mask.float()
                
                # Get indices to mask
                ids_shuffle = torch.argsort(noise, dim=1)
                ids_restore = torch.argsort(ids_shuffle, dim=1)
                
                # Create binary mask: 1 is masked, 0 is keep
                mask_indices = torch.zeros(B, Lx, device=x.device, dtype=torch.bool)
                mask_indices.scatter_(1, ids_shuffle[:, :num_masked], True)
                
                # Replace masked positions with mask token
                mask_token_expanded = self.mask_token.expand(B, Lx, -1)
                x_masked = torch.where(mask_indices.unsqueeze(-1), mask_token_expanded, x)

        if self.use_action_input_in_maetok:
            _, Ly, _ = y.shape
            mask_indices_y = None
            y_masked = y.clone()
            if actual_mask_ratio_y > 0.0:
                # Random masking
                num_masked = int(Ly * actual_mask_ratio_y)
                if num_masked > 0:
                    # Create random mask
                    noise = torch.rand(B, Ly, device=y.device)
                    if y_mask is not None:
                        # Don't mask padded positions
                        noise = noise * y_mask.float()
                    
                    # Get indices to mask
                    ids_shuffle = torch.argsort(noise, dim=1)
                    ids_restore = torch.argsort(ids_shuffle, dim=1)
                    
                    # Create binary mask: 1 is masked, 0 is keep
                    mask_indices_y = torch.zeros(B, Ly, device=y.device, dtype=torch.bool)
                    mask_indices_y.scatter_(1, ids_shuffle[:, :num_masked], True)
                    
                    # Replace masked positions with mask token
                    mask_token_expanded = self.mask_token_y.expand(B, Ly, -1)
                    y_masked = torch.where(mask_indices_y.unsqueeze(-1), mask_token_expanded, y)

        if self.only_use_action_input_in_maetok:
            #print(f"only_use_action_input_in_maetok: {self.only_use_action_input_in_maetok}, y_masked shape: {y_masked.shape}, z shape: {z.shape}")
            x_masked = y_masked.clone()
            for layer in self.layers:
                x_masked, z = layer(x_masked, z, y_mask)
        elif self.use_action_input_in_maetok:
            for layer in self.layers:
                x_masked, y_masked, z = layer(x_masked, y_masked, z, x_mask, y_mask)
        else:
            for layer in self.layers:
                x_masked, z = layer(x_masked, z, x_mask)
        
        return z, x_masked,  mask_indices


class MAEDecoder(nn.Module):
    """
    Masked Autoencoder Decoder.
    Reconstructs VLM hidden states from latent tokens.
    Uses single learnable query token + positional embedding (same as AuxiliaryActionDecoder).
    """
    def __init__(self, dim_z, dim_x, max_num_decoder_tokens, num_layers, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.dim_z = dim_z
        self.dim_x = dim_x
        self.max_num_decoder_tokens = max_num_decoder_tokens
        
        # Single learnable query token (will be repeated for sequence length)
        self.query_token = nn.Parameter(torch.randn(1, 1, dim_x) * 0.02)
        
        # Positional embedding (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, max_num_decoder_tokens, dim_x) * 0.02)
        
        # Joint attention layers (but now dim_x for decoder queries, dim_z for latent)
        self.layers = nn.ModuleList([
            JointAttentionBlock(dim_x, dim_z, num_heads, mlp_ratio, dropout)
            for _ in range(num_layers)
        ])
        
        
        # Final projection to reconstruct x
        self.proj_out = nn.Linear(dim_x, dim_x)
        
    def forward(self, z, num_tokens_to_decode):
        """
        Args:
            z: (B, Lz, dim_z) Encoded latent tokens from encoder
            num_tokens_to_decode: int, number of tokens to reconstruct
        Returns:
            x_recon: (B, num_tokens_to_decode, dim_x) Reconstructed VLM hidden states
        """
        B, Lz, _ = z.shape
        
        # Repeat learnable query token for sequence length
        x_queries = self.query_token.expand(B, num_tokens_to_decode, -1)  # (B, num_tokens_to_decode, dim_x)
        
        # Add positional embeddings
        x_queries = x_queries + self.pos_embed[:, :num_tokens_to_decode, :]
        
        # Pass through joint attention layers
        for layer in self.layers:
            x_queries, z = layer(x_queries, z, x_mask=None)
        
        # Project to output dimension
        x_recon = self.proj_out(x_queries)
        
        return x_recon


class AuxiliaryActionDecoder(nn.Module):
    """
    Auxiliary Decoder for discrete action token prediction using Joint Attention (MM-DiT style).
    Uses learnable query token + ROPE for positional encoding.
    """
    def __init__(self, dim_z, dim_action, num_layers, num_heads, vocab_size, mlp_ratio=4.0, dropout=0.0, max_seq_len=512):
        super().__init__()
        self.dim_z = dim_z
        self.dim_action = dim_action
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        
        # Single learnable query token (will be repeated for sequence length)
        self.query_token = nn.Parameter(torch.randn(1, 1, dim_action) * 0.02)
        
        # Positional embedding (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, dim_action) * 0.02)
        
        # Note: ROPE can be added later if needed
        self.num_heads = num_heads
        
        # Joint attention layers (similar to MAE encoder structure)
        self.layers = nn.ModuleList([
            JointAttentionBlock(dim_x=dim_action, dim_z=dim_z, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(num_layers)
        ])
        

        # Output head for token prediction (from action stream)
        self.output_head = nn.Linear(dim_action, vocab_size)
        
    def forward(self, z, action_seq_len):
        """
        Args:
            z: (B, Lz, dim_z) Encoded latent tokens (Z stream)
            action_seq_len: int, length of action sequence to generate
        Returns:
            logits: (B, action_seq_len, vocab_size)
        """
        B, Lz, _ = z.shape
        
        # Repeat learnable query token for action sequence length
        action_queries = self.query_token.expand(B, action_seq_len, -1)  # (B, action_seq_len, dim_action)
        
        # Add positional embeddings (ROPE-like behavior through learnable embeddings)
        action_queries = action_queries + self.pos_embed[:, :action_seq_len, :]
        
        # Pass through joint attention layers
        action_hidden = action_queries
        z_hidden = z
        
        for layer in self.layers:
            action_hidden, z_hidden = layer(action_hidden, z_hidden, x_mask=None)
        
        # Project action stream to vocabulary
        logits = self.output_head(action_hidden)
        
        return logits


class MAETok(nn.Module):
    """
    Masked Autoencoder Tokenizer (MAETok).
    Replaces Q-Former with a masked autoencoder that learns to compress VLM features
    into latent tokens while simultaneously learning to predict discrete action tokens.
    """
    def __init__(
        self,
        backbone_dim,
        latent_dim,
        num_latent_tokens,
        encoder_num_layers,
        decoder_num_layers,
        aux_decoder_num_layers,
        num_heads,
        mlp_ratio=4.0,
        dropout=0.0,
        max_num_decoder_tokens=1000,
        action_vocab_size=1024,
        enable_masking=True,
        mask_ratio=0.5,
        mask_ratio_y=None,
        action_token_dim=512,  # Dimension for action token embeddings
        use_action_input_in_maetok=True,  # Whether to use action tokens as encoder input
        only_use_action_input_in_maetok=False,  # Whether to only use action input in MAETok
        maetok_reconstruction_loss_lambda=1.0,
        maetok_action_loss_lambda=1.0,
    ):
        super().__init__()
        self.backbone_dim = backbone_dim
        self.latent_dim = latent_dim
        self.num_latent_tokens = num_latent_tokens
        self.enable_masking = enable_masking
        self.mask_ratio = mask_ratio
        self.mask_ratio_y = mask_ratio_y if mask_ratio_y is not None else mask_ratio
        self.action_vocab_size = action_vocab_size
        self.action_token_dim = action_token_dim
        self.use_action_input_in_maetok = use_action_input_in_maetok
        self.only_use_action_input_in_maetok = only_use_action_input_in_maetok
        self.maetok_reconstruction_loss_lambda = maetok_reconstruction_loss_lambda
        self.maetok_action_loss_lambda = maetok_action_loss_lambda
        # Special tokens (avoid collision with vocab)
        self.pad_token_id = action_vocab_size # PAD token
        
        # Encoder (can optionally take discrete action tokens as additional input)
        self.encoder = MAEEncoder(
            dim_x=backbone_dim,
            dim_y=action_token_dim,
            dim_z=latent_dim,
            num_latent_tokens=num_latent_tokens,
            num_layers=encoder_num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            use_action_input_in_maetok=use_action_input_in_maetok,
            mask_ratio=mask_ratio,
            mask_ratio_y=self.mask_ratio_y,
            only_use_action_input_in_maetok=self.only_use_action_input_in_maetok,
        )
        if self.maetok_reconstruction_loss_lambda > 0:
            # Decoder for VLM reconstruction
            self.decoder = MAEDecoder(
                dim_z=latent_dim,
                dim_x=backbone_dim,
                max_num_decoder_tokens=max_num_decoder_tokens,
                num_layers=decoder_num_layers,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
        if self.maetok_action_loss_lambda > 0:
            # Auxiliary action decoder (Joint Attention structure)
            self.aux_decoder = AuxiliaryActionDecoder(
                dim_z=latent_dim,
                dim_action=action_token_dim,
                num_layers=aux_decoder_num_layers,   
                num_heads=num_heads,
                vocab_size=action_vocab_size + 1,  # +1 for PAD and reserved tokens
                mlp_ratio=mlp_ratio,
                dropout=dropout,   
            )
        # Action token embedding and projector (only if using action tokens as encoder input)
        if self.use_action_input_in_maetok:
            # Action token embedding (for auxiliary decoder input and optional encoder input)
            self.action_token_embedding = nn.Embedding(action_vocab_size + 1, action_token_dim)
            
            # Projector for action tokens to encoder dim (if using action tokens as encoder input)
            self.action_to_encoder_proj = nn.Linear(action_token_dim, action_token_dim)
        
    def forward(self, backbone_features, backbone_attention_mask=None, discrete_action_tokens=None, 
                masked_action_token_input=None, compute_reconstruction=True, compute_action_loss=True):
        """
        Args:
            backbone_features: (B, L, backbone_dim) VLM hidden states
            backbone_attention_mask: (B, L) attention mask where 1=valid, 0=pad
            discrete_action_tokens: (B, action_seq_len) discrete action tokens (for aux decoder supervision)
            masked_action_token_input: (B, action_seq_len) optional masked discrete action tokens to add to encoder input
            compute_reconstruction: bool, whether to compute reconstruction loss
            compute_action_loss: bool, whether to compute action token prediction loss
        Returns:
            dict with keys:
                - latent_tokens: (B, num_latent_tokens, latent_dim)
                - reconstruction_loss: scalar (if compute_reconstruction=True)
                - action_loss: scalar (if compute_action_loss=True)
                - x_recon: (B, L, backbone_dim) (if compute_reconstruction=True)
        """
        B, L, _ = backbone_features.shape
        
        # Determine mask ratios (None, float, or tuple)
        mask_ratio = self.mask_ratio if (self.training and self.enable_masking) else None
        mask_ratio_y = self.mask_ratio_y if (self.training and self.enable_masking) else None
        
        # Optionally add masked action tokens to encoder input
        encoder_input = backbone_features


        if self.use_action_input_in_maetok and masked_action_token_input is not None and discrete_action_tokens is not None:
            # Embed action tokens and project to backbone_dim
            # masked_action_token_input: (B, La) with PAD tokens
            action_emb = self.action_token_embedding(masked_action_token_input)  # (B, La, action_token_dim)
            encoder_action_input = self.action_to_encoder_proj(action_emb)  # (B, La, backbone_dim)
            
            
            # Extend attention mask if provided
            if backbone_attention_mask is not None:
                # Create mask for action tokens (1=valid, 0=PAD)
                action_mask = (masked_action_token_input != self.pad_token_id).long()
        elif self.use_action_input_in_maetok and masked_action_token_input is not None:
            action_emb = self.action_token_embedding(masked_action_token_input)  # (B, La, action_token_dim)
            encoder_action_input = self.action_to_encoder_proj(action_emb)  # (B, La, backbone_dim)
            
            
            # Extend attention mask if provided
            if backbone_attention_mask is not None:
                # Create mask for action tokens (1=valid, 0=PAD)
                action_mask = (masked_action_token_input != self.pad_token_id).long()
            mask_ratio = 1
            if mask_ratio_y is None:
                mask_ratio_y = 1
            
        # Encode
        if self.only_use_action_input_in_maetok:
            latent_tokens, x_masked, mask_indices = self.encoder(
                x=None,
                x_mask=None,
                y=encoder_action_input,
                y_mask=action_mask,
                mask_ratio=mask_ratio,
                mask_ratio_y=mask_ratio_y,
            )
        elif self.use_action_input_in_maetok:
            latent_tokens, x_masked, mask_indices = self.encoder(
                encoder_input,
                backbone_attention_mask,
                encoder_action_input,
                action_mask,
                mask_ratio=mask_ratio,
                mask_ratio_y=mask_ratio_y,
            )
        else:
            latent_tokens, x_masked, mask_indices = self.encoder(
                encoder_input,
                backbone_attention_mask,
                mask_ratio=mask_ratio,
                mask_ratio_y=mask_ratio_y,
            )
        
        outputs = {"latent_tokens": latent_tokens}
        
        # Reconstruction (only for VLM features, not action tokens)
        if compute_reconstruction and self.maetok_reconstruction_loss_lambda > 0:
            x_recon = self.decoder(latent_tokens, num_tokens_to_decode=L)  # Only decode VLM part
            
            # Compute reconstruction loss (MSE) - only on VLM features
            #backbone_attention_mask = backbone_attention_mask[:, :L] if backbone_attention_mask.shape[1] > L else backbone_attention_mask
            #mask_expanded = backbone_attention_mask.unsqueeze(-1).expand_as(x_recon)
            #recon_loss = F.mse_loss(
            #    x_recon,
            #    backbone_features,
            #     reduction='mean'
            # )
            # 1. 요소별 오차 구하기 (메모리 복사 없음)
            loss_elementwise = F.mse_loss(x_recon, backbone_features, reduction='none')

            # 2. 마스크 적용 (0 또는 1을 곱함)
            # .to(loss_elementwise.dtype)으로 타입을 맞춰주는 것이 중요합니다.
            mask = backbone_attention_mask[:, :L].unsqueeze(-1).to(loss_elementwise.dtype)
            masked_loss = loss_elementwise * mask

            # 3. 평균 계산 (True인 개수로 나누기)
            recon_loss = masked_loss.sum() / (mask.sum() * x_recon.size(-1) + 1e-8)

            outputs["reconstruction_loss"] = recon_loss
            outputs["x_recon"] = x_recon
        
        # Action token prediction
        if compute_action_loss and discrete_action_tokens is not None and self.maetok_action_loss_lambda > 0:
            # discrete_action_tokens: (B, action_seq_len) - already padded with pad_token_id
            # No BOS/EOS tokens since this is not auto-regressive generation
            action_seq_len = discrete_action_tokens.shape[1]
            
            # Predict tokens using aux decoder (learnable query + ROPE)
            logits = self.aux_decoder(latent_tokens, action_seq_len)  # (B, seq_len, vocab_size)
            
            # Compute cross-entropy loss (ignore PAD tokens)
            targets = discrete_action_tokens
            #print("logits: ", logits.reshape(-1, self.action_vocab_size + 1).shape)
            #print("targets: ", targets.reshape(-1).shape)
            # Compute loss only on valid positions (ignore padding)
            action_loss = F.cross_entropy(
                logits.reshape(-1, self.action_vocab_size + 1),  # +4 for PAD, BOS, EOS tokens (even though we don't use BOS/EOS)
                targets.reshape(-1),
                ignore_index=self.pad_token_id,
                reduction='mean'
            )
            
            outputs["action_loss"] = action_loss
            outputs["action_logits"] = logits
        
        return outputs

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

    # MAETok (Masked Autoencoder Tokenizer) config - replaces Q-former
    use_maetok: bool = field(default=False, metadata={"help": "Whether to use MAETok for reasoning."})
    maetok_latent_dim: int = field(default=1536, metadata={"help": "Latent dimension for MAETok Z stream."})
    maetok_num_latent_tokens: int = field(default=128, metadata={"help": "Number of latent tokens in MAETok."})
    maetok_encoder_num_layers: int = field(default=4, metadata={"help": "Number of encoder layers in MAETok."})
    maetok_decoder_num_layers: int = field(default=4, metadata={"help": "Number of decoder layers in MAETok."})
    maetok_aux_decoder_num_layers: int = field(default=2, metadata={"help": "Number of auxiliary decoder layers in MAETok."})
    maetok_num_heads: int = field(default=8, metadata={"help": "Number of attention heads in MAETok."})
    maetok_mlp_ratio: float = field(default=4.0, metadata={"help": "MLP expansion ratio in MAETok."})
    maetok_dropout: float = field(default=0.0, metadata={"help": "Dropout rate in MAETok."})
    maetok_max_num_decoder_tokens: int = field(default=1000, metadata={"help": "Maximum number of decoder tokens in MAETok."})
    maetok_enable_masking: bool = field(default=False, metadata={"help": "Whether to enable masking in MAETok encoder."})
    maetok_mask_ratio: tuple = field(default=(0.4, 0.6), metadata={"help": "Masking ratio range for MAETok encoder (min, max). Use None for no masking, single value for fixed ratio, or tuple for random range."})
    maetok_mask_ratio_y: tuple = field(default=None, metadata={"help": "Masking ratio for MAETok Y stream. If None, uses maetok_mask_ratio."})
    maetok_reconstruction_loss_lambda: float = field(default=1.0, metadata={"help": "Lambda for MAETok reconstruction loss."})
    maetok_action_loss_lambda: float = field(default=1.0, metadata={"help": "Lambda for MAETok discrete action loss."})
    maetok_action_token_dim: int = field(default=512, metadata={"help": "Dimension for discrete action token embeddings in MAETok."})
    use_action_input_in_maetok: bool = field(default=True, metadata={"help": "Whether to use action tokens as encoder input in MAETok."})
    only_use_action_input_in_maetok: bool = field(default=False, metadata={"help": "Whether to only use action input in MAETok (without VLM features)."})
    reasoning_loss_lambda: float = field(default=1.0, metadata={"help": "Lambda for action headreasoning alignment loss."})

    # FAST tokenizer config
    fast_tokenizer_path: str = field(default="physical-intelligence/fast", metadata={"help": "Path to FAST tokenizer."})
    fast_action_vocab_size: int = field(default=2048, metadata={"help": "Vocabulary size of FAST tokenizer."})
    
    # Two-stage training parameters
    training_stage: str = field(default="stage2", metadata={"help": "Training stage: 'stage1' (train MAETok+DiT) or 'stage2' (train DiT, use pretrained MAETok)"})
    freeze_maetok_stage2: bool = field(default=True, metadata={"help": "Whether to freeze MAETok in stage2."})
    
    # Time configuration for inputs
    maetok_input_time: str = field(default="current", metadata={"help": "Input time for MAETok: 'current' or 'future'"})
    flare_input_time: str = field(default="future", metadata={"help": "Input time for FLARE: 'future' or 'current'"})

    # Legacy Q-former config (kept for backward compatibility, will be deprecated)
    use_qformer: bool = field(default=False, metadata={"help": "Whether to use Q-former for reasoning (deprecated, use MAETok instead)."})
    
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
        # MAETok (Masked Autoencoder Tokenizer) for reasoning
        # ============================================================================ #
        self.use_maetok = config.use_maetok
        if self.use_maetok:
            self.pad_token_id = config.fast_action_vocab_size
            # Initialize FAST tokenizer for discrete action tokens
            try:
                from transformers import AutoProcessor
                self.fast_tokenizer = AutoProcessor.from_pretrained(
                    config.fast_tokenizer_path, 
                    trust_remote_code=True
                )
                print(f"Loaded FAST tokenizer from {config.fast_tokenizer_path}")
            except Exception as e:
                print(f"Warning: Could not load FAST tokenizer: {e}")
                print("MAETok will work without FAST tokenizer (no action loss)")
                self.fast_tokenizer = None
            
            # Initialize MAETok
            self.maetok = MAETok(
                backbone_dim=config.backbone_embedding_dim,
                latent_dim=config.maetok_latent_dim,
                num_latent_tokens=config.maetok_num_latent_tokens,
                encoder_num_layers=config.maetok_encoder_num_layers,
                decoder_num_layers=config.maetok_decoder_num_layers,
                aux_decoder_num_layers=config.maetok_aux_decoder_num_layers,
                num_heads=config.maetok_num_heads,
                mlp_ratio=config.maetok_mlp_ratio,
                dropout=config.maetok_dropout,
                max_num_decoder_tokens=config.maetok_max_num_decoder_tokens,
                action_vocab_size=config.fast_action_vocab_size,
                enable_masking=config.maetok_enable_masking,
                mask_ratio=config.maetok_mask_ratio,
                mask_ratio_y=config.maetok_mask_ratio_y,
                action_token_dim=config.maetok_action_token_dim,
                use_action_input_in_maetok=config.use_action_input_in_maetok,
                only_use_action_input_in_maetok=config.only_use_action_input_in_maetok,
                maetok_reconstruction_loss_lambda=config.maetok_reconstruction_loss_lambda,
                maetok_action_loss_lambda=config.maetok_action_loss_lambda,
            )
            print(f"MAETok enabled with {config.maetok_num_latent_tokens} latent tokens")
            print(f"MAETok encoder layers: {config.maetok_encoder_num_layers}, decoder layers: {config.maetok_decoder_num_layers}")
            print(f"MAETok aux decoder layers: {config.maetok_aux_decoder_num_layers}")
            
            
        # ============================================================================ #
        # Projector for DiT reasoning tokens (maps latent_dim to input_embedding_dim)
        if config.maetok_num_latent_tokens > 0 and self.training_stage == "stage2":
            self.reasoning_tokens = nn.Embedding(config.maetok_num_latent_tokens, self.input_embedding_dim)
            nn.init.normal_(self.reasoning_tokens.weight, mean=0.0, std=0.02)
            self.maetok_projector = nn.Sequential(
            nn.Linear(self.input_embedding_dim, config.maetok_latent_dim),
            nn.SiLU(),
            nn.Linear(config.maetok_latent_dim, config.maetok_latent_dim),
            nn.SiLU(),
            nn.Linear(config.maetok_latent_dim, config.maetok_latent_dim)
            )
        print(f"MAETok projector: {self.input_embedding_dim} -> {config.maetok_latent_dim} ")
        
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
        self.maetok_recon_loss = None
        self.maetok_action_loss = None
        self.dit_action_loss = None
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

    def freeze_unused_output_streams(self):
        """
        DDP 에러 방지용: 각 모듈의 마지막 레이어에서 사용되지 않는 스트림만 찾아 고정합니다.
        """
        print("\n[Targeted Freeze] Fixing unused output streams for DDP...")

        # 1. Encoder: 마지막 레이어의 X 스트림 고정
        last_layer = self.maetok.encoder.layers[-1]
        for name, param in last_layer.named_parameters():
            if any(target in name for target in ['proj_x', 'norm2_x', 'mlp_x']):
                param.requires_grad = False
                print(f"Frozen: encoder.layers.{len(self.maetok.encoder.layers)-1}.{name}")
        if self.config.maetok_reconstruction_loss_lambda > 0.0:
            # 2. Decoder: 마지막 레이어의 Z 스트림 고정
            last_layer = self.maetok.decoder.layers[-1]
            for name, param in last_layer.named_parameters():
                if any(target in name for target in ['proj_z', 'norm2_z', 'mlp_z']):
                    param.requires_grad = False
                    print(f"Frozen: decoder.layers.{len(self.maetok.decoder.layers)-1}.{name}")

        if self.config.maetok_action_loss_lambda > 0.0:
            # 3. AuxDecoder: 마지막 레이어의 Z 스트림 고정
            last_layer = self.maetok.aux_decoder.layers[-1]
            for name, param in last_layer.named_parameters():
                if any(target in name for target in ['proj_z', 'norm2_z', 'mlp_z']):
                    param.requires_grad = False
                    print(f"Frozen: aux_decoder.layers.{len(self.maetok.aux_decoder.layers)-1}.{name}")

        if self.config.use_action_input_in_maetok:
            last_layer = self.maetok.encoder.layers[-1]
            for name, param in last_layer.named_parameters():
                if any(target in name for target in ['proj_y', 'norm2_y', 'mlp_y']):
                    param.requires_grad = False
                    print(f"Frozen: encoder.layers.{len(self.maetok.encoder.layers)-1}.{name}")
        print("[Targeted Freeze] Completed.\n")


    def freeze_maetok_parameters(self):
        """
        Freeze MAETok parameters.
        Used when we want to keep MAETok fixed during stage2 training.
        """
        if self.use_maetok:
            for param in self.maetok.parameters():
                param.requires_grad = False
            #for param in self.maetok_projector.parameters():
            #    param.requires_grad = False
            print("MAETok frozen")
    
    def unfreeze_maetok_parameters(self):
        """
        Unfreeze MAETok parameters.
        Used when we want to fine-tune MAETok during stage2 training.
        """
        if self.use_maetok:
            for param in self.maetok.parameters():
                param.requires_grad = True
            #for param in self.maetok_projector.parameters():
            #    param.requires_grad = True
            print("MAETok unfrozen")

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

    def tokenize_actions_with_fast(self, actions, action_mask):
        """
        Tokenize continuous actions to discrete tokens using FAST tokenizer.
        Args:
            actions: (B, T, action_dim) continuous actions
            action_mask: (B, T, action_dim) mask for valid actions
        Returns:
            discrete_tokens: (B, max_token_seq_len) discrete action tokens, padded with pad_token_id
        """
        if self.fast_tokenizer is None:
            return None
        
        B, T, D = actions.shape
        
        try:
            # FAST tokenizer expects numpy array of shape (B, T, D)
            # 1. 배치와 시간축은 동일하므로, 첫 번째 샘플의 첫 번째 타임스텝에서 
            # 차원(D)에 대한 마스크를 가져옵니다.
            # action_mask shape: (B, T, D) -> dim_mask shape: (D,)
            dim_mask = action_mask[0, 0, :] > 0  
            
            # 2. Boolean indexing을 사용하여 유효한 차원만 필터링합니다.
            # (B, T, D) -> (B, T, D_valid)
            actions_filtered = actions[:, :, dim_mask]
            
            # 3. 필터링된 데이터만 numpy로 변환하여 FAST tokenizer에 전달합니다.
            actions_np = actions_filtered.detach().cpu().numpy()
            
            # Tokenize entire batch at once
            # FAST tokenizer returns list of lists: [[token_ids_sample0], [token_ids_sample1], ...]
            encoded_tokens_list = self.fast_tokenizer(actions_np)
            
            # Convert to tensor with padding
            # Find max length in this batch
            max_len = max(len(tokens) for tokens in encoded_tokens_list)
            
            # Create padded tensor
            padded_tokens = torch.full(
                (B, max_len), 
                fill_value=self.pad_token_id,  # Use pad_token_id for padding
                dtype=torch.long, 
                device=actions.device
            )
            
            # Fill in actual tokens
            for b, tokens in enumerate(encoded_tokens_list):
                if len(tokens) > 0:
                    padded_tokens[b, :len(tokens)] = torch.tensor(tokens, dtype=torch.long, device=actions.device)
            
            return padded_tokens  # (B, max_len)
            
        except Exception as e:
            print(f"Warning: FAST tokenization failed: {e}")
            import traceback
            traceback.print_exc()
            return None

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature, future_backbone_output: Optional[BatchFeature]) -> BatchFeature:
        # ============================================================================ #
        # MAETok Execution: Extract latent tokens and compute losses
        # ============================================================================ #
        maetok_outputs = None
        latent_tokens = None
        
        if self.use_maetok:
            # Choose input based on maetok_input_time config
            if self.config.maetok_input_time == "future":
                maetok_input = future_backbone_output
            else:  # "current"
                maetok_input = backbone_output
            
            # Tokenize actions with FAST (if available and needed for training)
            discrete_action_tokens = None
            masked_action_token_input = None
            if self.training and self.training_stage == "stage1":
                discrete_action_tokens = self.tokenize_actions_with_fast(
                    action_input.action, 
                    action_input.action_mask
                )
                #print(f"discrete_action_tokens: {discrete_action_tokens.shape}, {discrete_action_tokens[0]}")
                # Optionally mask some action tokens for encoder input
                if self.config.use_action_input_in_maetok:
                    # Create masked version with random masking (optional)
                    masked_action_token_input = discrete_action_tokens.clone()
                    # You can add masking logic here if needed
            if self.training_stage == "stage2" and self.config.use_action_input_in_maetok:
                # Fill masked_action_token_input with junk values for stage2
                masked_action_token_input = self.tokenize_actions_with_fast(
                    action_input.action, 
                    action_input.action_mask
                )
            # Determine what to compute based on training stage
            compute_reconstruction = (self.training_stage == "stage1" )
            compute_action_loss = (self.training_stage == "stage1")
            
            # Run MAETok
            maetok_outputs = self.maetok(
                backbone_features=maetok_input["backbone_features"],
                backbone_attention_mask=maetok_input["backbone_attention_mask"],
                discrete_action_tokens=discrete_action_tokens,
                masked_action_token_input=masked_action_token_input,  # Added
                compute_reconstruction=compute_reconstruction,
                compute_action_loss=(compute_action_loss and discrete_action_tokens is not None),
            )
            
            latent_tokens = maetok_outputs["latent_tokens"]  # (B, num_latent_tokens, latent_dim)
            #print(f"latent_tokens: {latent_tokens.shape}")
        # ============================================================================ #
        
        
        # ============================================================================ #
        # Stage-dependent logic
        # ============================================================================ #
        
        if self.training_stage == "stage1":
            # ============================================================================ #
            # STAGE 1: Train MAETok (reconstruction + discrete action loss)
            # DiT is not trained in this stage
            # ============================================================================ #
            total_loss = 0.0
            
            # MAETok reconstruction loss
            if maetok_outputs is not None and "reconstruction_loss" in maetok_outputs:
                recon_loss = maetok_outputs["reconstruction_loss"] * self.config.maetok_reconstruction_loss_lambda
                total_loss = total_loss + recon_loss
                self.maetok_recon_loss = recon_loss
            else:
                self.maetok_recon_loss = 0.0
            
            # MAETok discrete action loss
            if maetok_outputs is not None and "action_loss" in maetok_outputs:
                action_loss = maetok_outputs["action_loss"] * self.config.maetok_action_loss_lambda
                total_loss = total_loss + action_loss
                self.maetok_action_loss = action_loss
            else:
                self.maetok_action_loss = 0.0
            #print(f"maetok_recon_loss: {self.maetok_recon_loss}, maetok_action_loss: {self.maetok_action_loss}")
            # Set other losses to 0
            self.action_loss = 0.0
            self.flare_loss = 0.0
            self.dit_action_loss = 0.0
            
        elif self.training_stage == "stage2":
            # ============================================================================ #
            # STAGE 2: Train DiT with latent tokens from MAETok
            # Optionally fine-tune MAETok (if not frozen)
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
            B = vl_embs.shape[0]
            
            # Get embodiment ID and actions
            embodiment_id = action_input.embodiment_id
            actions = action_input.action
            # Prepare encoder_hidden_states for DiT
            encoder_hidden_states = vl_embs  # (B, L, backbone_embedding_dim)
            encoder_attention_mask = backbone_output.backbone_attention_mask
            
            # Embed state
            state_features = self.state_encoder(action_input.state, embodiment_id)
            
            # Embed noised action trajectory (flow matching)
            noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
            t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
            t = t[:, None, None]  # shape (B,1,1) for broadcast
            
            noisy_trajectory = (1 - t) * noise + t * actions
            if self.config.video_only:
                noisy_trajectory = noise
            velocity = actions - noise
            
            # Convert (continuous) t -> discrete
            t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
            action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)
            
            # Maybe add position embedding
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs
            
            # Construct DiT input
            # Include MAETok latent tokens (projected) if available
            if self.config.maetok_num_latent_tokens > 0:
                # Project latent tokens to input_embedding_dim
                reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(B, -1, -1)
                # Concatenate: state + projected_latent + future_tokens (if any) + action
                if self.config.num_target_vision_tokens > 0:
                    future_tokens = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
                    sa_embs = torch.cat((state_features, future_tokens, reasoning_tokens, action_features), dim=1)
                else:
                    sa_embs = torch.cat((state_features, reasoning_tokens, action_features), dim=1)
            else:
                # No MAETok: use original logic
                if self.config.num_target_vision_tokens > 0:
                    future_tokens = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
                    sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
                else:
                    sa_embs = torch.cat((state_features, action_features), dim=1)
            
            # DiT forward
            dit_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,  # Need hidden states for FLARE loss
            )
            
            # Unpack
            if isinstance(dit_output, tuple):
                model_output, model_hidden_states = dit_output
            else:
                model_output = dit_output
                model_hidden_states = None
            
            # Decode actions
            pred = self.action_decoder(model_output, embodiment_id)
            pred_actions = pred[:, -actions.shape[1]:]
            
            # Action loss (flow matching)
            action_mask = action_input.action_mask
            action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
            action_loss = action_loss.sum() / action_mask.sum()
            
            if self.config.video_only:
                action_loss *= 0.0
            
            total_loss = action_loss
            self.action_loss = action_loss
            
            # FLARE loss
            flare_loss = 0.0
            if self.config.num_target_vision_tokens > 0 and self.config.flare_loss_lambda > 0:
                flare_hidden_states = model_hidden_states[self.config.flare_align_layers]
                
                # Position from end: ... + future_tokens(num_future) + actions(num_actions)
                # OR: ... + projected_latent(num_latent) + future_tokens(num_future) + actions(num_actions)
                if self.config.maetok_num_latent_tokens > 0:
                    num_to_skip = actions.shape[1] + latent_tokens.shape[1]
                else:
                    num_to_skip = actions.shape[1]
                
                flare_hidden_states = flare_hidden_states[:, -(num_to_skip + self.config.num_target_vision_tokens):-num_to_skip, :]
                align_flare_hidden_states = self.flare_projector(flare_hidden_states)
                
                # Get vision targets
                flare_source = future_backbone_output if self.config.flare_input_time == "future" else backbone_output
                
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
                
                # Pool vision targets if needed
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
                
                flare_loss = -F.cosine_similarity(align_flare_hidden_states, align_target, dim=-1).mean()
                flare_loss = flare_loss * self.config.flare_loss_lambda
                total_loss = total_loss + flare_loss
            
            self.flare_loss = flare_loss
            
            if self.config.reasoning_loss_lambda > 0:
                reasoning_hidden_states = model_hidden_states[self.config.flare_align_layers]
                # Read from the end: skip actions, then read reasoning tokens
                reasoning_hidden_states = reasoning_hidden_states[:, -(actions.shape[1] + latent_tokens.shape[1]):-actions.shape[1], :]
                
                # Project through reasoning_projector
                align_reasoning_hidden_states = self.maetok_projector(reasoning_hidden_states)
                
                reasoning_loss = -F.cosine_similarity(align_reasoning_hidden_states, latent_tokens.detach(), dim=-1).mean() * self.config.reasoning_loss_lambda
                total_loss = total_loss + reasoning_loss
                self.trm_reasoning_loss = reasoning_loss


        # Return output with computed loss
        output_dict = {
            "loss": total_loss,
        }

        return BatchFeature(data=output_dict)

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, action_input: BatchFeature, save_latents: bool = False, latent_save_dir: str = "./trm_latents") -> BatchFeature:

        # Save TRM latents if requested
        #save_latents =True
        #latent_save_dir = "/virtual_lab/sjw_alinlab/jungwook/Isaac-GR00T/checkpoints/recursive_scaling_nft/finetune_robocasa_kitchen_100demos_32_64_2gpu/checkpoint-60000/trm_latents/TurnSinkSpout"
        if save_latents and self.use_qformer:
            self.save_trm_latents(backbone_output, save_dir=latent_save_dir)

        if self.training_stage == "stage1":
            # Stage1: DiT cross-attends to QFormer queries
            qformer_y_pred = self.qformer(
                context=backbone_output["backbone_features"],
                context_mask=backbone_output["backbone_attention_mask"]
            ) 
            encoder_hidden_states = qformer_y_pred  # (B, num_qformer_queries, backbone_embedding_dim)
            encoder_attention_mask = None  # QFormer queries don't need masking
        else:
            # Stage2 or no QFormer: DiT cross-attends to backbone features
            backbone_output = self.process_backbone_output(backbone_output)
            encoder_hidden_states = backbone_output.backbone_features  # (B, L, backbone_embedding_dim)
            encoder_attention_mask = backbone_output.backbone_attention_mask

        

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
                if self.config.maetok_num_latent_tokens > 0:
                    future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                    reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                    sa_embs = torch.cat((state_features, future_tokens, reasoning_tokens, action_features), dim=1)
                else:
                    future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                    sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
            else:
                if self.config.maetok_num_latent_tokens > 0:
                    reasoning_tokens = self.reasoning_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
                    sa_embs = torch.cat((state_features,  reasoning_tokens, action_features), dim=1)
                else:
                    sa_embs = torch.cat((state_features,  action_features), dim=1)
                    
            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                #encoder_hidden_states=vl_embs,
                encoder_hidden_states=encoder_hidden_states,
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
