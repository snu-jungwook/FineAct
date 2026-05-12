# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from typing import Optional


def centered_kernel_alignment(X: torch.Tensor, Y: torch.Tensor, debug: bool = False) -> float:
    """
    Compute Batched CKA (Centered Kernel Alignment) between two representations.
    Calculates CKA for each pair in the batch and returns the mean.
    This version uses Z-score normalization for numerical stability.
    
    Args:
        X: (B, K, D) - B:Batch, K:Tokens(64), D:Dim(1152)
        Y: (B, K, D) - Second representation
        debug: If True, print debugging information
        
    Returns:
        Mean CKA score across batch in [0, 1]
    """
    # Debug: Check original input values
    if debug:
        print(f"[Original] X: norm={torch.norm(X).item():.6f}, mean={X.mean().item():.6f}, std={X.std().item():.6f}")
        print(f"[Original] Y: norm={torch.norm(Y).item():.6f}, mean={Y.mean().item():.6f}, std={Y.std().item():.6f}")
        print(f"X has NaN: {torch.isnan(X).any()}, Y has NaN: {torch.isnan(Y).any()}")
    
    # Normalize inputs to similar scales (Z-score normalization per token)
    # Per-token normalization preserves diversity across tokens
    # This prevents numerical issues when X and Y have very different magnitudes
    X_mean = X.mean(dim=2, keepdim=True)  # (B, K, 1)
    X_std = X.std(dim=2, keepdim=True) + 1e-8  # (B, K, 1)
    X_normalized = (X - X_mean) / X_std
    
    Y_mean = Y.mean(dim=2, keepdim=True)  # (B, K, 1)
    Y_std = Y.std(dim=2, keepdim=True) + 1e-8  # (B, K, 1)
    Y_normalized = (Y - Y_mean) / Y_std
    
    if debug:
        print(f"[Normalized] X: mean={X_normalized.mean().item():.6f}, std={X_normalized.std().item():.6f}")
        print(f"[Normalized] Y: mean={Y_normalized.mean().item():.6f}, std={Y_normalized.std().item():.6f}")
    
    # Compute Gram matrices on normalized data
    # X: (B, K, D), X.transpose(1,2): (B, D, K) -> gram: (B, K, K)
    X_gram = torch.bmm(X_normalized, X_normalized.transpose(1, 2))  # (B, K, K)
    Y_gram = torch.bmm(Y_normalized, Y_normalized.transpose(1, 2))  # (B, K, K)
    
    B, K, _ = X_gram.shape
    
    # Center the Gram matrices
    # Centering Matrix H: (K, K) -> expand to (B, K, K)
    H = torch.eye(K, device=X.device) - torch.ones(K, K, device=X.device) / K
    H = H.unsqueeze(0).expand(B, -1, -1)  # Broadcast to batch
    
    # Apply centering: H @ Gram @ H for each batch
    X_gram_c = torch.bmm(torch.bmm(H, X_gram), H)
    Y_gram_c = torch.bmm(torch.bmm(H, Y_gram), H)
    
    if debug:
        print(f"X_gram_c norm: {torch.norm(X_gram_c).item():.6f}")
        print(f"Y_gram_c norm: {torch.norm(Y_gram_c).item():.6f}")
        print(f"Y_gram_c all zeros: {torch.allclose(Y_gram_c, torch.zeros_like(Y_gram_c), atol=1e-6)}")
    
    # Compute CKA (Frobenius inner product) for each batch
    # Sum over (K, K) dimensions for each batch
    numerator = torch.sum(X_gram_c * Y_gram_c, dim=(1, 2))  # (B,)
    denominator = torch.sqrt(
        torch.sum(X_gram_c ** 2, dim=(1, 2)) * torch.sum(Y_gram_c ** 2, dim=(1, 2))
    )  # (B,)
    
    if debug:
        print(f"Numerator: mean={numerator.mean().item():.6f}")
        print(f"Denominator: mean={denominator.mean().item():.6f}")
    
    # Compute CKA values per batch sample
    cka_values = numerator / (denominator + 1e-10)
    
    # Filter out invalid values (NaN or Inf)
    valid_mask = torch.isfinite(cka_values)
    if valid_mask.sum() == 0:
        if debug:
            print("Warning: All CKA values are invalid (NaN or Inf). Returning 0.0")
        return 0.0
    
    # Return mean CKA across valid batch samples
    cka_value = torch.mean(cka_values[valid_mask]).item()
    
    if debug:
        print(f"Valid samples: {valid_mask.sum().item()}/{B}")
        print(f"Final CKA: {cka_value:.6f}\n")
    
    return cka_value


def compute_mmd_multiscale(
    X: torch.Tensor, 
    Y: torch.Tensor,
    kernel_mul: float = 2.0,
    kernel_num: int = 5
) -> float:
    """
    Compute Batched Multi-scale Kernel MMD (Maximum Mean Discrepancy).
    Measures distribution distance between K tokens for each batch sample.
    Only computes when X and Y have same dimension for fair kernel comparison.
    
    Args:
        X: (B, K, D) - B:Batch, K:Tokens(64), D:Dim
        Y: (B, K, D) - Second representation (must have same D as X)
        kernel_mul: Multiplier for bandwidth scaling (default: 2.0)
        kernel_num: Number of different bandwidths to use (default: 5)
        
    Returns:
        Mean MMD^2 value across batch (scalar), or None if dimensions differ
    """
    B, K, D_x = X.shape
    _, _, D_y = Y.shape
    
    # Only compute MMD for same-dimension comparisons to ensure fair kernel comparison
    if D_x != D_y:
        return None
    
    # Same dimension: use efficient cdist
    XX = torch.cdist(X, X, p=2) ** 2  # (B, K, K)
    YY = torch.cdist(Y, Y, p=2) ** 2  # (B, K, K)
    XY = torch.cdist(X, Y, p=2) ** 2  # (B, K, K)
    
    # Median heuristic for bandwidth (using batch average)
    # Average across all batch samples for stable bandwidth estimation
    bandwidth = (torch.sum(XX.detach()) + torch.sum(YY.detach())) / (2 * B * K * (K - 1))
    bandwidth = bandwidth.item()
    
    # Multi-scale bandwidths
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    
    # Accumulate MMD across multiple kernel scales
    mmd2_total = torch.zeros(B, device=X.device)
    
    for bw in bandwidth_list:
        # Prevent division by zero
        bw = bw + 1e-8
        
        # Compute RBF kernels for current bandwidth
        k_XX = torch.exp(-XX / (2 * bw))  # (B, K, K)
        k_YY = torch.exp(-YY / (2 * bw))  # (B, K, K)
        k_XY = torch.exp(-XY / (2 * bw))  # (B, K, K)
        
        # MMD^2 = E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]
        # Mean over (K, K) dimensions for each batch
        curr_mmd = k_XX.mean(dim=(1, 2)) + k_YY.mean(dim=(1, 2)) - 2 * k_XY.mean(dim=(1, 2))
        mmd2_total += curr_mmd
    
    # Return mean MMD across batch
    # Note: Not dividing by kernel_num - this is standard practice to accumulate evidence
    return torch.mean(mmd2_total).item()


def compute_mmd_multiscale_normalized(
    X: torch.Tensor, 
    Y: torch.Tensor,
    kernel_mul: float = 2.0,
    kernel_num: int = 5
) -> float:
    """
    Compute MMD after L2 normalization to measure only directional differences.
    This removes the effect of magnitude differences, similar to cosine similarity.
    
    Args:
        X: (B, K, D) - B:Batch, K:Tokens(64), D:Dim
        Y: (B, K, D) - Second representation (must have same D as X)
        kernel_mul: Multiplier for bandwidth scaling (default: 2.0)
        kernel_num: Number of different bandwidths to use (default: 5)
        
    Returns:
        Mean MMD^2 value on normalized vectors, or None if dimensions differ
    """
    B, K, D_x = X.shape
    _, _, D_y = Y.shape
    
    # Only compute MMD for same-dimension comparisons
    if D_x != D_y:
        return None
    
    # L2 normalize to unit vectors (removes magnitude effect)
    X_norm = F.normalize(X, p=2, dim=2)  # (B, K, D)
    Y_norm = F.normalize(Y, p=2, dim=2)  # (B, K, D)
    
    # Now compute MMD on normalized vectors (measures only directional difference)
    XX = torch.cdist(X_norm, X_norm, p=2) ** 2  # (B, K, K)
    YY = torch.cdist(Y_norm, Y_norm, p=2) ** 2  # (B, K, K)
    XY = torch.cdist(X_norm, Y_norm, p=2) ** 2  # (B, K, K)
    
    # Median heuristic for bandwidth
    bandwidth = (torch.sum(XX.detach()) + torch.sum(YY.detach())) / (2 * B * K * (K - 1))
    bandwidth = bandwidth.item()
    
    # Multi-scale bandwidths
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    
    # Accumulate MMD across multiple kernel scales
    mmd2_total = torch.zeros(B, device=X.device)
    
    for bw in bandwidth_list:
        bw = bw + 1e-8
        
        # Compute RBF kernels
        k_XX = torch.exp(-XX / (2 * bw))
        k_YY = torch.exp(-YY / (2 * bw))
        k_XY = torch.exp(-XY / (2 * bw))
        
        # MMD^2 = E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]
        curr_mmd = k_XX.mean(dim=(1, 2)) + k_YY.mean(dim=(1, 2)) - 2 * k_XY.mean(dim=(1, 2))
        mmd2_total += curr_mmd
    
    return torch.mean(mmd2_total).item()


def compute_cosine_similarity(
    X: torch.Tensor,
    Y: torch.Tensor
) -> float:
    """
    Compute average cosine similarity between two representations.
    Measures directional similarity between corresponding tokens.
    
    Args:
        X: (B, K, D) - B:Batch, K:Tokens, D:Dim
        Y: (B, K, D) - Second representation (must have same dimensions as X)
        
    Returns:
        Mean cosine similarity across all tokens and batch samples, or None if dimensions differ
    """
    B, K, D_x = X.shape
    _, _, D_y = Y.shape
    
    # Only compute for same-dimension comparisons
    if D_x != D_y:
        return None
    
    # Normalize to unit vectors: (B, K, D)
    X_norm = F.normalize(X, p=2, dim=2)
    Y_norm = F.normalize(Y, p=2, dim=2)
    
    # Compute cosine similarity: element-wise dot product along dimension D
    # (B, K, D) * (B, K, D) -> sum over D -> (B, K)
    cosine_sim = torch.sum(X_norm * Y_norm, dim=2)  # (B, K)
    
    # Return mean across all batch samples and tokens
    return torch.mean(cosine_sim).item()


def compute_comprehensive_similarity(
    align_reasoning_hidden_states: torch.Tensor,
    align_flare_hidden_states: torch.Tensor,
    align_target: torch.Tensor,
    trm_y_pred: torch.Tensor,
    trm_y_pred_scaling: torch.Tensor = None,
    trm_z_H_before_readout: Optional[torch.Tensor] = None,
    trm_z_H_before_readout_scaling: Optional[torch.Tensor] = None,
    backbone_input_original: Optional[torch.Tensor] = None,
    z_H_init: Optional[torch.Tensor] = None
) -> dict:
    """
    Compute both CKA and MMD for comprehensive similarity analysis.
    
    Args:
        align_reasoning_hidden_states: (B, K, D) - TRM reasoning representations
        align_flare_hidden_states: (B, K, D) - FLARE representations
        align_target: (B, K, D) - Target vision features
        trm_y_pred: (B, K, D) - TRM predicted output
        trm_y_pred_scaling: (B, K, D) - TRM scaling prediction output (optional)
        backbone_input: (B, K, D') - Backbone features input to TRM (optional, D' can be different)
        
    Returns:
        dict with CKA and MMD scores for all pairwise comparisons
    """
    results = {
        'cka': {},
        'mmd': {},
        'mmd_normalized': {},  # MMD after L2 normalization (directional difference only)
        'cosine': {},
        'shapes': {
            'reasoning': list(align_reasoning_hidden_states.shape),
            'flare': list(align_flare_hidden_states.shape),
            'target': list(align_target.shape),
            'trm_pred': list(trm_y_pred.shape),
        },
        'statistics': {}
    }
    
    # Helper function to compute statistics for a tensor
    def compute_stats(tensor: torch.Tensor, name: str):
        results['statistics'][name] = {
            'norm': torch.norm(tensor).item(),
            'mean': tensor.mean().item(),
            'std': tensor.std().item(),
            'min': tensor.min().item(),
            'max': tensor.max().item()
        }
    
    # Compute statistics for all tensors
    compute_stats(align_reasoning_hidden_states, 'reasoning')
    compute_stats(align_flare_hidden_states, 'flare')
    compute_stats(align_target, 'target')
    compute_stats(trm_y_pred, 'trm_pred')
    
    if trm_y_pred_scaling is not None:
        results['shapes']['trm_pred_scaling'] = list(trm_y_pred_scaling.shape)
        compute_stats(trm_y_pred_scaling, 'trm_pred_scaling')
    if trm_z_H_before_readout is not None:
        results['shapes']['trm_z_H_before_readout'] = list(trm_z_H_before_readout.shape)
        compute_stats(trm_z_H_before_readout, 'trm_z_H_before_readout')
    if trm_z_H_before_readout_scaling is not None:
        results['shapes']['trm_z_H_before_readout_scaling'] = list(trm_z_H_before_readout_scaling.shape)
        compute_stats(trm_z_H_before_readout_scaling, 'trm_z_H_before_readout_scaling')
    if backbone_input_original is not None:
        results['shapes']['backbone_input_original'] = list(backbone_input_original.shape)
        compute_stats(backbone_input_original, 'backbone_input_original')
    if z_H_init is not None:
        results['shapes']['z_H_init'] = list(z_H_init.shape)
        compute_stats(z_H_init, 'z_H_init')
    
    # CKA scores (structural similarity)
    results['cka']['reasoning_vs_flare'] = centered_kernel_alignment(
        align_reasoning_hidden_states, align_flare_hidden_states
    )
    results['cka']['reasoning_vs_target'] = centered_kernel_alignment(
        align_reasoning_hidden_states, align_target
    )
    # Debug trm_y_pred comparison
    print("\n=== Debugging reasoning_vs_trm_pred ===")
    results['cka']['reasoning_vs_trm_pred'] = centered_kernel_alignment(
        align_reasoning_hidden_states, trm_y_pred, debug=True
    )
    results['cka']['flare_vs_target'] = centered_kernel_alignment(
        align_flare_hidden_states, align_target
    )
    results['cka']['flare_vs_trm_pred'] = centered_kernel_alignment(
        align_flare_hidden_states, trm_y_pred
    )
    results['cka']['target_vs_trm_pred'] = centered_kernel_alignment(
        align_target, trm_y_pred
    )
    
    # MMD scores (distribution distance)
    results['mmd']['reasoning_vs_flare'] = compute_mmd_multiscale(
        align_reasoning_hidden_states, align_flare_hidden_states
    )
    results['mmd']['reasoning_vs_target'] = compute_mmd_multiscale(
        align_reasoning_hidden_states, align_target
    )
    results['mmd']['reasoning_vs_trm_pred'] = compute_mmd_multiscale(
        align_reasoning_hidden_states, trm_y_pred
    )
    results['mmd']['flare_vs_target'] = compute_mmd_multiscale(
        align_flare_hidden_states, align_target
    )
    results['mmd']['flare_vs_trm_pred'] = compute_mmd_multiscale(
        align_flare_hidden_states, trm_y_pred
    )
    results['mmd']['target_vs_trm_pred'] = compute_mmd_multiscale(
        align_target, trm_y_pred
    )
    
    # MMD on normalized vectors (directional difference only, removes magnitude effect)
    results['mmd_normalized']['reasoning_vs_flare'] = compute_mmd_multiscale_normalized(
        align_reasoning_hidden_states, align_flare_hidden_states
    )
    results['mmd_normalized']['reasoning_vs_target'] = compute_mmd_multiscale_normalized(
        align_reasoning_hidden_states, align_target
    )
    results['mmd_normalized']['reasoning_vs_trm_pred'] = compute_mmd_multiscale_normalized(
        align_reasoning_hidden_states, trm_y_pred
    )
    results['mmd_normalized']['flare_vs_target'] = compute_mmd_multiscale_normalized(
        align_flare_hidden_states, align_target
    )
    results['mmd_normalized']['flare_vs_trm_pred'] = compute_mmd_multiscale_normalized(
        align_flare_hidden_states, trm_y_pred
    )
    results['mmd_normalized']['target_vs_trm_pred'] = compute_mmd_multiscale_normalized(
        align_target, trm_y_pred
    )
    
    # Cosine similarity scores (directional similarity)
    results['cosine']['reasoning_vs_flare'] = compute_cosine_similarity(
        align_reasoning_hidden_states, align_flare_hidden_states
    )
    results['cosine']['reasoning_vs_target'] = compute_cosine_similarity(
        align_reasoning_hidden_states, align_target
    )
    results['cosine']['reasoning_vs_trm_pred'] = compute_cosine_similarity(
        align_reasoning_hidden_states, trm_y_pred
    )
    results['cosine']['flare_vs_target'] = compute_cosine_similarity(
        align_flare_hidden_states, align_target
    )
    results['cosine']['flare_vs_trm_pred'] = compute_cosine_similarity(
        align_flare_hidden_states, trm_y_pred
    )
    results['cosine']['target_vs_trm_pred'] = compute_cosine_similarity(
        align_target, trm_y_pred
    )
    
    # Extended comparisons with TRM scaling and latent states
    if trm_y_pred_scaling is not None:
        results['cka']['reasoning_vs_trm_pred_scaling'] = centered_kernel_alignment(
            align_reasoning_hidden_states, trm_y_pred_scaling
        )
        results['cka']['flare_vs_trm_pred_scaling'] = centered_kernel_alignment(
            align_flare_hidden_states, trm_y_pred_scaling
        )
        results['cka']['target_vs_trm_pred_scaling'] = centered_kernel_alignment(
            align_target, trm_y_pred_scaling
        )
        
        results['mmd']['reasoning_vs_trm_pred_scaling'] = compute_mmd_multiscale(
            align_reasoning_hidden_states, trm_y_pred_scaling
        )
        results['mmd']['flare_vs_trm_pred_scaling'] = compute_mmd_multiscale(
            align_flare_hidden_states, trm_y_pred_scaling
        )
        results['mmd']['target_vs_trm_pred_scaling'] = compute_mmd_multiscale(
            align_target, trm_y_pred_scaling
        )
        
        results['cosine']['reasoning_vs_trm_pred_scaling'] = compute_cosine_similarity(
            align_reasoning_hidden_states, trm_y_pred_scaling
        )
        results['cosine']['flare_vs_trm_pred_scaling'] = compute_cosine_similarity(
            align_flare_hidden_states, trm_y_pred_scaling
        )
        results['cosine']['target_vs_trm_pred_scaling'] = compute_cosine_similarity(
            align_target, trm_y_pred_scaling
        )
        
        results['mmd_normalized']['reasoning_vs_trm_pred_scaling'] = compute_mmd_multiscale_normalized(
            align_reasoning_hidden_states, trm_y_pred_scaling
        )
        results['mmd_normalized']['flare_vs_trm_pred_scaling'] = compute_mmd_multiscale_normalized(
            align_flare_hidden_states, trm_y_pred_scaling
        )
        results['mmd_normalized']['target_vs_trm_pred_scaling'] = compute_mmd_multiscale_normalized(
            align_target, trm_y_pred_scaling
        )
        
        # Compare trm_pred with trm_pred_scaling (measures scaling phase effect)
        results['cka']['trm_pred_vs_trm_pred_scaling'] = centered_kernel_alignment(
            trm_y_pred, trm_y_pred_scaling
        )
        results['mmd']['trm_pred_vs_trm_pred_scaling'] = compute_mmd_multiscale(
            trm_y_pred, trm_y_pred_scaling
        )
        results['mmd_normalized']['trm_pred_vs_trm_pred_scaling'] = compute_mmd_multiscale_normalized(
            trm_y_pred, trm_y_pred_scaling
        )
        results['cosine']['trm_pred_vs_trm_pred_scaling'] = compute_cosine_similarity(
            trm_y_pred, trm_y_pred_scaling
        )
    
    # Compare z_H before readout with TRM predictions (measures readout transformation)
    # Note: MMD will be None due to dimension mismatch (2048 vs 1152)
    if trm_z_H_before_readout is not None:
        results['cka']['before_readout_vs_trm_pred'] = centered_kernel_alignment(trm_z_H_before_readout, trm_y_pred)
        mmd_result = compute_mmd_multiscale(trm_z_H_before_readout, trm_y_pred)
        results['mmd']['before_readout_vs_trm_pred'] = mmd_result if mmd_result is not None else None
        mmd_norm_result = compute_mmd_multiscale_normalized(trm_z_H_before_readout, trm_y_pred)
        results['mmd_normalized']['before_readout_vs_trm_pred'] = mmd_norm_result if mmd_norm_result is not None else None
        cosine_result = compute_cosine_similarity(trm_z_H_before_readout, trm_y_pred)
        results['cosine']['before_readout_vs_trm_pred'] = cosine_result if cosine_result is not None else None
        
        if trm_y_pred_scaling is not None:
            results['cka']['before_readout_vs_trm_pred_scaling'] = centered_kernel_alignment(trm_z_H_before_readout, trm_y_pred_scaling)
            mmd_result = compute_mmd_multiscale(trm_z_H_before_readout, trm_y_pred_scaling)
            results['mmd']['before_readout_vs_trm_pred_scaling'] = mmd_result if mmd_result is not None else None
            mmd_norm_result = compute_mmd_multiscale_normalized(trm_z_H_before_readout, trm_y_pred_scaling)
            results['mmd_normalized']['before_readout_vs_trm_pred_scaling'] = mmd_norm_result if mmd_norm_result is not None else None
            cosine_result = compute_cosine_similarity(trm_z_H_before_readout, trm_y_pred_scaling)
            results['cosine']['before_readout_vs_trm_pred_scaling'] = cosine_result if cosine_result is not None else None
    
    if trm_z_H_before_readout_scaling is not None and trm_y_pred_scaling is not None:
        results['cka']['before_readout_scaling_vs_trm_pred_scaling'] = centered_kernel_alignment(trm_z_H_before_readout_scaling, trm_y_pred_scaling)
        mmd_result = compute_mmd_multiscale(trm_z_H_before_readout_scaling, trm_y_pred_scaling)
        results['mmd']['before_readout_scaling_vs_trm_pred_scaling'] = mmd_result if mmd_result is not None else None
        mmd_norm_result = compute_mmd_multiscale_normalized(trm_z_H_before_readout_scaling, trm_y_pred_scaling)
        results['mmd_normalized']['before_readout_scaling_vs_trm_pred_scaling'] = mmd_norm_result if mmd_norm_result is not None else None
        cosine_result = compute_cosine_similarity(trm_z_H_before_readout_scaling, trm_y_pred_scaling)
        results['cosine']['before_readout_scaling_vs_trm_pred_scaling'] = cosine_result if cosine_result is not None else None
    
    # Compare backbone input (original) with before_readout states (measures TRM processing)
    if backbone_input_original is not None and trm_z_H_before_readout is not None:
        results['cka']['backbone_original_vs_before_readout'] = centered_kernel_alignment(backbone_input_original, trm_z_H_before_readout)
        results['mmd']['backbone_original_vs_before_readout'] = compute_mmd_multiscale(backbone_input_original, trm_z_H_before_readout)
        results['mmd_normalized']['backbone_original_vs_before_readout'] = compute_mmd_multiscale_normalized(backbone_input_original, trm_z_H_before_readout)
        results['cosine']['backbone_original_vs_before_readout'] = compute_cosine_similarity(backbone_input_original, trm_z_H_before_readout)
        
        if trm_z_H_before_readout_scaling is not None:
            results['cka']['backbone_original_vs_before_readout_scaling'] = centered_kernel_alignment(backbone_input_original, trm_z_H_before_readout_scaling)
            results['mmd']['backbone_original_vs_before_readout_scaling'] = compute_mmd_multiscale(backbone_input_original, trm_z_H_before_readout_scaling)
            results['mmd_normalized']['backbone_original_vs_before_readout_scaling'] = compute_mmd_multiscale_normalized(backbone_input_original, trm_z_H_before_readout_scaling)
            results['cosine']['backbone_original_vs_before_readout_scaling'] = compute_cosine_similarity(backbone_input_original, trm_z_H_before_readout_scaling)
    
    # Compare z_H_init with before_readout states (measures TRM convergence from initialization)
    if z_H_init is not None and trm_z_H_before_readout is not None:
        results['cka']['z_H_init_vs_before_readout'] = centered_kernel_alignment(z_H_init, trm_z_H_before_readout)
        results['mmd']['z_H_init_vs_before_readout'] = compute_mmd_multiscale(z_H_init, trm_z_H_before_readout)
        results['mmd_normalized']['z_H_init_vs_before_readout'] = compute_mmd_multiscale_normalized(z_H_init, trm_z_H_before_readout)
        results['cosine']['z_H_init_vs_before_readout'] = compute_cosine_similarity(z_H_init, trm_z_H_before_readout)
        
        if trm_z_H_before_readout_scaling is not None:
            results['cka']['z_H_init_vs_before_readout_scaling'] = centered_kernel_alignment(z_H_init, trm_z_H_before_readout_scaling)
            results['mmd']['z_H_init_vs_before_readout_scaling'] = compute_mmd_multiscale(z_H_init, trm_z_H_before_readout_scaling)
            results['mmd_normalized']['z_H_init_vs_before_readout_scaling'] = compute_mmd_multiscale_normalized(z_H_init, trm_z_H_before_readout_scaling)
            results['cosine']['z_H_init_vs_before_readout_scaling'] = compute_cosine_similarity(z_H_init, trm_z_H_before_readout_scaling)
    # No need to compare with reasoning/flare/target as they are in different semantic spaces
    
    return results
