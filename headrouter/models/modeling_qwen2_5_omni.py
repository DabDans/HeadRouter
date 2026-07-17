import math
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Parameter

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, SlidingWindowCache, StaticCache
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_flash_attention_utils import flash_attn_supports_top_left_mask, is_flash_attn_available
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPast, ModelOutput
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from transformers.utils.hub import cached_file
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoderConfig,
    Qwen2_5OmniBigVGANConfig,
    Qwen2_5OmniConfig,
    Qwen2_5OmniDiTConfig,
    Qwen2_5OmniTalkerConfig,
    Qwen2_5OmniTextConfig,
    Qwen2_5OmniThinkerConfig,
    Qwen2_5OmniToken2WavConfig,
    Qwen2_5OmniVisionEncoderConfig,
)

from headrouter.config import load_profiles
from headrouter.routing import gaussian_route, weighted_token_importance


if is_flash_attn_2_available():
    from flash_attn.flash_attn_interface import flash_attn_varlen_func as flash_attn_varlen_func
    from flash_attn.layers.rotary import apply_rotary_emb
else:
    flash_attn_varlen_func = None
    apply_rotary_emb = None


if is_flash_attn_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward


logger = logging.get_logger(__name__)


# ====================================================================
# Spectral-HAWK: Spectral Score Smoothing (SSS) for Audio Token Pruning
# ====================================================================

def spectral_score_smoothing(
    scores: torch.Tensor,
    alpha: float = 0.5,
    energy_threshold: float = 0.9,
) -> torch.Tensor:
    """
    Apply Spectral Score Smoothing (SSS) to importance scores.
    
    SSS uses FFT-based low-pass filtering to smooth attention scores,
    preserving temporal continuity in audio tokens. This helps maintain
    coherent acoustic units (phonemes, words) instead of fragmented tokens.
    
    Args:
        scores: [Seq_Len] or [Batch, Seq_Len] importance scores
        alpha: Mixing ratio (0=original, 1=fully smoothed)
        energy_threshold: Energy threshold for adaptive frequency cutoff (0.0-1.0)
        
    Returns:
        Smoothed scores with same shape as input
    """
    if alpha == 0.0:
        return scores
    
    # Handle 1D input
    squeeze_output = False
    if scores.dim() == 1:
        scores = scores.unsqueeze(0)
        squeeze_output = True
    
    B, L = scores.shape
    device = scores.device
    dtype = scores.dtype
    
    # Handle short sequences
    if L < 4:
        if squeeze_output:
            return scores.squeeze(0)
        return scores
    
    # FFT-based smoothing
    scores_float = scores.float()
    
    # Compute FFT
    fft_scores = torch.fft.rfft(scores_float, dim=-1)
    n_freq = fft_scores.shape[-1]
    
    # Compute energy distribution and find adaptive cutoff
    power_spectrum = torch.abs(fft_scores) ** 2
    total_energy = power_spectrum.sum(dim=-1, keepdim=True)
    cumulative_energy = torch.cumsum(power_spectrum, dim=-1)
    
    # Find cutoff frequency that preserves energy_threshold of energy
    energy_ratio = cumulative_energy / (total_energy + 1e-8)
    
    # Create frequency filter based on energy threshold
    freq_indices = torch.arange(n_freq, device=device, dtype=torch.float32)
    
    # Find approximate cutoff point for each batch
    cutoff_mask = (energy_ratio < energy_threshold).float()
    cutoff_mask[..., 0] = 1.0  # Always keep DC component
    
    cutoff_idx = cutoff_mask.sum(dim=-1, keepdim=True).clamp(min=1, max=n_freq-1)
    
    # Create smooth Gaussian-like filter
    sigma = cutoff_idx * 0.3  # Transition smoothness
    filter_weights = torch.exp(-0.5 * ((freq_indices.unsqueeze(0) - cutoff_idx) / (sigma + 1e-8)) ** 2)
    filter_weights = filter_weights.clamp(0, 1)
    
    # Ensure low frequencies are kept
    for i in range(n_freq):
        mask = freq_indices[i] < cutoff_idx.squeeze(-1)
        filter_weights[:, i] = torch.where(mask, torch.ones_like(filter_weights[:, i]), filter_weights[:, i])
    
    # Apply filter
    filtered_fft = fft_scores * filter_weights
    
    # Inverse FFT
    smoothed_scores = torch.fft.irfft(filtered_fft, n=L)
    smoothed_scores = smoothed_scores.to(dtype)
    
    # Mix original and smoothed
    output = (1 - alpha) * scores + alpha * smoothed_scores
    
    if squeeze_output:
        output = output.squeeze(0)
    
    return output


def convolutional_score_smoothing(
    scores: torch.Tensor,
    alpha: float = 0.5,
    kernel_size: int = 5,
    smoothing_type: str = "gaussian",  # "gaussian", "savgol", "moving_avg", "triangle"
) -> torch.Tensor:
    """
    Apply Convolutional Score Smoothing (CSS) to importance scores.
    
    CSS uses 1D convolution with various kernel types to smooth scores,
    providing an alternative to FFT-based SSS with lower computational cost.
    
    Args:
        scores: [Seq_Len] or [Batch, Seq_Len] importance scores
        alpha: Mixing ratio (0=original, 1=fully smoothed)
        kernel_size: Size of the smoothing kernel (odd number recommended)
        smoothing_type: Type of smoothing kernel
            - "gaussian": Gaussian kernel (smooth, preserves peaks)
            - "savgol": Savitzky-Golay like kernel (preserves shape better)
            - "moving_avg": Simple moving average
            - "triangle": Triangle/tent kernel
        
    Returns:
        Smoothed scores with same shape as input
    """
    if alpha == 0.0:
        return scores
    
    # Handle 1D input
    squeeze_output = False
    if scores.dim() == 1:
        scores = scores.unsqueeze(0)
        squeeze_output = True
    
    B, L = scores.shape
    device = scores.device
    dtype = scores.dtype
    
    # Handle short sequences
    if L < kernel_size:
        if squeeze_output:
            return scores.squeeze(0)
        return scores
    
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    # Create kernel based on type
    half_k = kernel_size // 2
    
    if smoothing_type == "gaussian":
        # Gaussian kernel
        sigma = kernel_size / 6.0  # ~3 sigma on each side
        x = torch.arange(-half_k, half_k + 1, device=device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    elif smoothing_type == "savgol":
        # Savitzky-Golay like kernel (quadratic fitting weights)
        # This preserves peaks and edges better than Gaussian
        x = torch.arange(-half_k, half_k + 1, device=device, dtype=torch.float32)
        # Weights from quadratic polynomial fitting
        n = kernel_size
        kernel = (3 * n**2 - 7 - 20 * x**2) / (4 * n * (n**2 - 4) / 3)
        kernel = kernel.clamp(min=0)  # Ensure non-negative
    elif smoothing_type == "moving_avg":
        # Simple moving average
        kernel = torch.ones(kernel_size, device=device, dtype=torch.float32)
    elif smoothing_type == "triangle":
        # Triangle/tent kernel
        x = torch.arange(-half_k, half_k + 1, device=device, dtype=torch.float32)
        kernel = 1.0 - torch.abs(x) / (half_k + 1)
    else:
        # Default to Gaussian
        sigma = kernel_size / 6.0
        x = torch.arange(-half_k, half_k + 1, device=device, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    
    # Normalize kernel
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, -1)  # [1, 1, kernel_size]
    
    # Apply convolution with padding
    scores_float = scores.float().unsqueeze(1)  # [B, 1, L]
    padding = half_k
    
    # Reflect padding to handle boundaries better
    padded = torch.nn.functional.pad(scores_float, (padding, padding), mode='reflect')
    smoothed = torch.nn.functional.conv1d(padded, kernel)
    smoothed = smoothed.squeeze(1).to(dtype)  # [B, L]
    
    # Mix original and smoothed
    output = (1 - alpha) * scores + alpha * smoothed
    
    if squeeze_output:
        output = output.squeeze(0)
    
    return output


def thermal_diffusion_score_smoothing(
    scores: torch.Tensor,
    alpha: float = 0.4,
    steps: int = 2,
    tau: float = 1.0,
    hidden_features: Optional[torch.Tensor] = None,
    mode: str = "score",
) -> torch.Tensor:
    """
    Apply thermal diffusion smoothing to importance scores.

    This models token importance as a 1D heat field where each token exchanges
    energy with neighboring tokens. Similar scores diffuse more strongly, which
    helps preserve local acoustic continuity while retaining sharp transitions.

    Supported modes:
        - "score": Original Perona-Malik style, edge-preserving diffusion based on
            score differences. Can over-smooth and pull down effective peaks.
        - "hidden": Uses hidden-state cosine similarity as conductivity. Tends to
            over-diffuse in high-dimensional LLM hidden space.
        - "score_adaptive": Rank-based adaptive damping. High-ranking tokens resist
            diffusion (their scores are protected), while low-ranking tokens absorb
            neighbor influence more readily. Prevents peak erosion.
        - "min_preserve": Monotonic floor guarantee. Runs standard score-based
            diffusion but clamps every token to never fall below its original score.
            Peaks can only spread outward, never shrink.
        - "neighbor_boost": Max-pool based neighbor boosting. Each token's score is
            blended with the maximum score in its local window. Scores can only
            increase, producing contiguous high-score blocks around peaks.
        - "envelope": Hilbert envelope smoothing. Uses the analytic signal envelope
            (via FFT-based Hilbert transform) to extract the slowly-varying amplitude
            modulation of importance scores. The envelope naturally converts isolated
            peaks into smooth contiguous blocks that correspond to acoustic units.
            Scores are blended with the envelope and floored at the original value
            (scores can only go up, never down). Motivated by speech signal processing
            where envelope detection recovers syllable-level temporal structure.

    Args:
        scores: [Seq_Len] or [Batch, Seq_Len] importance scores
        alpha: Diffusion blend ratio per step (0=original, 1=full local equilibrium).
            For envelope/neighbor_boost, this is a single-step blend ratio.
        steps: Number of diffusion iterations (ignored for envelope/neighbor_boost)
        tau: Temperature controlling coupling strength (higher = stronger diffusion).
            For neighbor_boost, controls kernel size = 2*int(tau*2)+1.
            For envelope, unused.
        hidden_features: [Seq_Len, Hidden_Dim] or [Batch, Seq_Len, Hidden_Dim]
            token hidden features used by thermal_hidden mode
        mode: Thermal coupling mode, one of
            {"score", "hidden", "score_adaptive", "min_preserve", "neighbor_boost",
             "envelope"}

    Returns:
        Smoothed scores with same shape as input
    """
    if alpha == 0.0:
        return scores

    squeeze_output = False
    if scores.dim() == 1:
        scores = scores.unsqueeze(0)
        squeeze_output = True

    B, L = scores.shape
    if L < 3:
        return scores.squeeze(0) if squeeze_output else scores

    dtype = scores.dtype
    state = scores.float()
    base_state = state.clone()
    alpha = float(max(0.0, min(1.0, alpha)))
    steps = max(1, int(steps))
    tau = max(float(tau), 1e-4)

    mode = str(mode).lower()
    valid_modes = {"score", "hidden", "score_adaptive", "min_preserve", "neighbor_boost", "envelope"}
    if mode not in valid_modes:
        mode = "score"

    # ── envelope: Hilbert analytic signal envelope ──
    if mode == "envelope":
        # FFT-based Hilbert transform to extract envelope
        # The envelope captures the slowly-varying amplitude modulation,
        # naturally converting isolated importance peaks into smooth blocks.
        n = L
        fft_scores = torch.fft.fft(state, dim=-1)  # [B, L] complex

        # Build Hilbert multiplier: h[0]=1, h[1..n/2-1]=2, h[n/2]=1, h[n/2+1..]=0
        h = torch.zeros(n, device=state.device, dtype=state.dtype)
        if n % 2 == 0:
            h[0] = 1.0
            h[1:n // 2] = 2.0
            h[n // 2] = 1.0
        else:
            h[0] = 1.0
            h[1:(n + 1) // 2] = 2.0

        analytic = torch.fft.ifft(fft_scores * h.unsqueeze(0), dim=-1)  # [B, L] complex
        envelope = analytic.abs()  # [B, L] amplitude envelope

        # Blend original with envelope and floor at original (only boost, never lower)
        blended = (1.0 - alpha) * state + alpha * envelope
        output = torch.max(blended, base_state)
        output = output.to(dtype)
        if squeeze_output:
            output = output.squeeze(0)
        return output

    # ── neighbor_boost: max-pool based, no iterative diffusion ──
    if mode == "neighbor_boost":
        kernel_size = 2 * int(tau * 2) + 1  # tau=1 → k=5, tau=2 → k=9
        if kernel_size < 3:
            kernel_size = 3
        if kernel_size % 2 == 0:
            kernel_size += 1
        if kernel_size > L:
            kernel_size = L if L % 2 == 1 else L - 1
        padding = kernel_size // 2
        neighbor_max = F.max_pool1d(
            state.unsqueeze(1), kernel_size=kernel_size, stride=1, padding=padding,
        ).squeeze(1)
        output = (1.0 - alpha) * state + alpha * neighbor_max
        output = output.to(dtype)
        if squeeze_output:
            output = output.squeeze(0)
        return output

    # ── Sequence-wise scale for robust coupling normalization ──
    scale = state.std(dim=-1, keepdim=True).clamp_min(1e-6)

    # ── Pre-compute rank-based damping for score_adaptive ──
    if mode == "score_adaptive":
        # rank_ratio: 0 = lowest score, 1 = highest score
        rank_indices = state.argsort(dim=-1).argsort(dim=-1).float()  # [B, L]
        rank_ratio = rank_indices / max(L - 1, 1)  # [B, L] in [0, 1]
        # damping: high-rank tokens get low damping (resist change)
        damping = 1.0 - rank_ratio  # [B, L]

    # ── Pre-compute hidden-based edges ──
    if mode == "hidden" and hidden_features is not None:
        if hidden_features.dim() == 2:
            hidden_features = hidden_features.unsqueeze(0)
        if hidden_features.dim() != 3 or hidden_features.shape[1] != L:
            mode = "score"

    if mode == "hidden":
        hidden_state = hidden_features.float()
        hidden_norm = hidden_state / (hidden_state.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        hidden_padded = F.pad(hidden_norm.transpose(1, 2), (1, 1), mode="reflect").transpose(1, 2)
        hidden_left = hidden_padded[:, :-2, :]
        hidden_center = hidden_padded[:, 1:-1, :]
        hidden_right = hidden_padded[:, 2:, :]

        cosine_left = (hidden_center * hidden_left).sum(dim=-1).clamp(-1.0, 1.0)
        cosine_right = (hidden_center * hidden_right).sum(dim=-1).clamp(-1.0, 1.0)
        edge_left = torch.exp((cosine_left - 1.0) / tau)
        edge_right = torch.exp((cosine_right - 1.0) / tau)

    if mode in {"score", "score_adaptive", "min_preserve"}:
        # Fixed edge-preserving gate from original scores.
        # Large local score jumps indicate potential acoustic boundaries, where
        # diffusion should be suppressed.
        base_padded = F.pad(base_state.unsqueeze(1), (1, 1), mode="reflect").squeeze(1)
        base_left = base_padded[:, :-2]
        base_center = base_padded[:, 1:-1]
        base_right = base_padded[:, 2:]
        edge_beta = 0.75
        edge_left = torch.exp(-torch.abs(base_center - base_left) / (edge_beta * scale))
        edge_right = torch.exp(-torch.abs(base_center - base_right) / (edge_beta * scale))

    # ── Iterative diffusion loop ──
    for _ in range(steps):
        padded = F.pad(state.unsqueeze(1), (1, 1), mode="reflect").squeeze(1)
        left = padded[:, :-2]
        center = padded[:, 1:-1]
        right = padded[:, 2:]

        if mode == "hidden":
            sim_left = edge_left
            sim_right = edge_right
        else:
            sim_left = torch.exp(-torch.abs(center - left) / (tau * scale)) * edge_left
            sim_right = torch.exp(-torch.abs(center - right) / (tau * scale)) * edge_right

        denom = 1.0 + sim_left + sim_right
        local_equilibrium = (center + sim_left * left + sim_right * right) / (denom + 1e-8)

        if mode == "score_adaptive":
            # Apply rank-based damping: high-rank tokens change less
            effective_alpha = alpha * damping
            state = (1.0 - effective_alpha) * state + effective_alpha * local_equilibrium
        else:
            state = (1.0 - alpha) * state + alpha * local_equilibrium

        if mode == "min_preserve":
            # Monotonic floor: never drop below original score
            state = torch.max(state, base_state)

    output = state.to(dtype)
    if squeeze_output:
        output = output.squeeze(0)
    return output


def compute_hidden_state_importance(
    hidden_states: torch.Tensor,
    audio_start: int,
    audio_end: int,
    method: str = "l2_norm",  # "l2_norm", "variance", "entropy", "gradient_proxy"
) -> torch.Tensor:
    """
    Compute importance scores for audio tokens based on hidden states.
    
    This is an attention-free method that doesn't require output_attentions=True,
    making it compatible with FlashAttention2 without fallback.
    
    Args:
        hidden_states: [Batch, Seq_Len, Hidden_Dim] hidden states
        audio_start: Start index of audio tokens
        audio_end: End index of audio tokens
        method: Method to compute importance
            - "l2_norm": L2 norm of hidden states (activation magnitude)
            - "variance": Variance across hidden dimensions
            - "entropy": Entropy-like measure of hidden state distribution
            - "gradient_proxy": Approximation using activation differences
        
    Returns:
        Importance scores [audio_length]
    """
    # Extract audio token hidden states
    audio_hidden = hidden_states[0, audio_start:audio_end, :]  # [audio_len, hidden_dim]
    
    if method == "l2_norm":
        # L2 norm: tokens with larger activation magnitudes are more important
        importance = torch.norm(audio_hidden, p=2, dim=-1)
    
    elif method == "variance":
        # Variance: tokens with more varied activations across dimensions
        importance = torch.var(audio_hidden, dim=-1)
    
    elif method == "entropy":
        # Entropy-like: measure of information content
        # Normalize to probabilities and compute entropy
        audio_abs = torch.abs(audio_hidden) + 1e-8
        probs = audio_abs / audio_abs.sum(dim=-1, keepdim=True)
        importance = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
    
    elif method == "gradient_proxy":
        # Gradient proxy: tokens that differ significantly from neighbors
        # Approximate gradient magnitude without actual backprop
        padded = torch.nn.functional.pad(audio_hidden.unsqueeze(0).transpose(1, 2), (1, 1), mode='reflect')
        diff_left = audio_hidden - padded[0, :, :-2].T
        diff_right = audio_hidden - padded[0, :, 2:].T
        importance = (torch.norm(diff_left, dim=-1) + torch.norm(diff_right, dim=-1)) / 2
    
    else:
        # Default to L2 norm
        importance = torch.norm(audio_hidden, p=2, dim=-1)
    
    return importance


def compute_head_weighted_attention(
    attention_weights: torch.Tensor,
    head_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute weighted average of attention across heads.
    
    Args:
        attention_weights: [Batch, Heads, Query_Len, Key_Len] attention weights
        head_weights: Optional [Heads] or [Batch, Heads] head importance weights
        
    Returns:
        Weighted attention [Batch, Query_Len, Key_Len]
    """
    B, H, Q, K = attention_weights.shape
    
    if head_weights is None:
        # Uniform weights
        weighted_attn = attention_weights.mean(dim=1)
    else:
        if head_weights.dim() == 1:
            head_weights = head_weights.view(1, H, 1, 1)
        elif head_weights.dim() == 2:
            head_weights = head_weights.view(B, H, 1, 1)
        
        # Normalize weights
        head_weights = head_weights / (head_weights.sum(dim=1, keepdim=True) + 1e-8)
        
        # Weighted sum
        weighted_attn = (attention_weights * head_weights).sum(dim=1)
    
    return weighted_attn


# ====================================================================
# Two-Stage Pruning: Signal-Processing-Inspired Head Weights
# ====================================================================

def compute_modulation_head_weights(
    per_head_attn: torch.Tensor,
    tau: float = 0.3,
    fps: float = 50.0,
    high_freq_cutoff: float = 8.0,
) -> torch.Tensor:
    """
    Stage 1 head weighting based on modulation spectrum (AM-FFT).
    
    Heads whose attention pattern has more high-frequency modulation
    (>8 Hz, corresponding to phoneme-level changes) get higher weight.
    This preserves fine-grained acoustic detail during early pruning.
    
    Args:
        per_head_attn: [H, N_audio] attention for each head
        tau: softmax temperature (lower = sharper)
        fps: audio token rate in Hz (Qwen ≈ 50 Hz)
        high_freq_cutoff: boundary between syllable and phoneme bands (Hz)
        
    Returns:
        head_weights: [H] normalized weights
    """
    H, N = per_head_attn.shape
    device = per_head_attn.device
    orig_dtype = per_head_attn.dtype
    
    # FFT requires float32 (BFloat16 not supported)
    attn_f32 = per_head_attn.float()
    
    freqs = torch.fft.rfftfreq(N, d=1.0 / fps).to(device)
    high_mask = freqs > high_freq_cutoff
    
    ratios = []
    for h in range(H):
        signal = attn_f32[h] - attn_f32[h].mean()
        # Apply Hanning window to reduce spectral leakage
        window = torch.hann_window(N, device=device, dtype=torch.float32)
        fft_mag = torch.abs(torch.fft.rfft(signal * window))
        total_energy = fft_mag.sum() + 1e-10
        high_energy = fft_mag[high_mask].sum()
        ratios.append(high_energy / total_energy)
    
    ratios = torch.stack(ratios)
    return F.softmax(ratios / tau, dim=0).to(orig_dtype)


def compute_hybrid_head_weights(
    per_head_attn: torch.Tensor,
    layer_idx: int,
    total_layers: int,
    tau: float = 0.3,
) -> torch.Tensor:
    """
    Stage 2 head weighting: hybrid entropy + diversity.
    
    - Entropy: low-entropy heads (focused attention) get higher weight
    - Diversity: heads with unique patterns (different from other heads) get higher weight
    - Layer-adaptive mixing: deeper layers rely more on entropy
    
    Args:
        per_head_attn: [H, N_audio] attention for each head
        layer_idx: current layer index
        total_layers: total number of decoder layers
        tau: softmax temperature
        
    Returns:
        head_weights: [H] normalized weights
    """
    H, N = per_head_attn.shape
    
    # --- Entropy component ---
    p = per_head_attn / (per_head_attn.sum(dim=1, keepdim=True) + 1e-10)
    entropy = -(p * torch.log(p + 1e-10)).sum(dim=1)  # [H]
    # Normalize entropy to [0, 1] range
    max_entropy = torch.log(torch.tensor(float(N), device=p.device))
    entropy_norm = entropy / (max_entropy + 1e-10)
    entropy_score = -entropy_norm  # low entropy → high score
    
    # --- Diversity component ---
    normed = F.normalize(per_head_attn, dim=1)  # [H, N]
    cos_matrix = normed @ normed.T  # [H, H]
    # Average cosine similarity with all other heads
    avg_cos = (cos_matrix.sum(dim=1) - 1) / max(H - 1, 1)  # [H], exclude self
    diversity = 1.0 - avg_cos  # high diversity → different from others
    
    # --- Layer-adaptive mixing ---
    depth = layer_idx / total_layers
    if depth < 0.85:
        alpha = 0.6  # balanced, slightly entropy-favoring
    else:
        alpha = 0.8  # deep layers: entropy dominates
    
    combined = alpha * entropy_score + (1 - alpha) * diversity
    return F.softmax(combined / tau, dim=0)


def apply_edge_protection(
    importance_scores: torch.Tensor,
    n_audio: int,
    num_to_keep: int,
    edge_ratio: float = 0.05,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Select top-k tokens with edge protection.
    
    Forces the first and last `edge_ratio` of audio tokens to always be kept,
    then selects the remaining tokens from the interior based on importance.
    
    Args:
        importance_scores: [N_audio] importance scores
        n_audio: total number of audio tokens
        num_to_keep: target number of tokens to keep
        edge_ratio: fraction of tokens at each boundary to protect (default 5%)
        device: target device
        
    Returns:
        keep_indices: [num_to_keep] sorted indices (relative to audio start)
    """
    if device is None:
        device = importance_scores.device
    
    edge_count = max(1, int(n_audio * edge_ratio))
    
    # Edge tokens are always kept
    edge_head = torch.arange(0, edge_count, device=device)
    edge_tail = torch.arange(n_audio - edge_count, n_audio, device=device)
    protected = torch.cat([edge_head, edge_tail])
    n_protected = protected.shape[0]
    
    if num_to_keep <= n_protected:
        # Even fewer tokens requested than protected — just return protected (truncated)
        return protected[:num_to_keep].sort().values
    
    # Select remaining from interior
    n_interior_keep = num_to_keep - n_protected
    interior_start = edge_count
    interior_end = n_audio - edge_count
    
    if interior_end <= interior_start:
        # Audio too short for meaningful interior; return all
        return torch.arange(n_audio, device=device)[:num_to_keep].sort().values
    
    interior_scores = importance_scores[interior_start:interior_end]
    interior_topk = interior_scores.topk(min(n_interior_keep, interior_scores.shape[0])).indices
    interior_indices = interior_topk + interior_start
    
    keep_indices = torch.cat([protected, interior_indices])
    return keep_indices.sort().values


# ====================================================================
# AudioKV: Audio Head Importance-Aware Token Pruning
# Based on ACL2026 paper: AudioKV: KV Cache Eviction in Efficient 
# Large Audio Language Models
# ====================================================================

# Global cache for audio head importance weights
_AUDIO_HEAD_WEIGHTS_CACHE = {}

def load_audio_head_weights(
    weights_path: str = None,
    model_name: str = "qwen2_5_3B",
    topk: int = 8,
) -> Dict[Tuple[int, int], float]:
    """
    Load pre-computed audio head importance weights from JSON file.
    
    The weights are computed offline using ASR word-level alignment:
    - For each attention head (layer, head), we measure how often its 
      top-K attended tokens fall within the ground-truth audio token spans
      corresponding to the decoded words.
    - Heads with higher hit ratios are considered more "audio-critical"
    
    Args:
        weights_path: Path to the JSON file containing head importance scores.
                     If None, uses default path based on model_name and topk.
        model_name: Model identifier for default path lookup
        topk: Top-K value used in the importance calculation
        
    Returns:
        Dictionary mapping (layer, head) tuples to importance scores
    """
    global _AUDIO_HEAD_WEIGHTS_CACHE
    
    cache_key = (weights_path, model_name, topk)
    if cache_key in _AUDIO_HEAD_WEIGHTS_CACHE:
        return _AUDIO_HEAD_WEIGHTS_CACHE[cache_key]
    
    if weights_path is None:
        logger.info("No AudioKV weights path supplied; using uniform head weights")
    
    head_weights = {}
    
    if weights_path and os.path.exists(weights_path):
        try:
            with open(weights_path, 'r') as f:
                data = json.load(f)
            
            for key, stats in data.items():
                if key.startswith('L') and '_H' in key:
                    # Parse "L5_H14" format
                    parts = key.split('_')
                    layer = int(parts[0][1:])  # Remove 'L' prefix
                    head = int(parts[1][1:])   # Remove 'H' prefix
                    
                    # Use importance_score as the weight
                    # This combines hit_ratio, attn_ratio, and coverage_ratio
                    importance = stats.get('importance_score', 0.0)
                    head_weights[(layer, head)] = importance
            
            logger.info(f"Loaded audio head weights from {weights_path}: {len(head_weights)} heads")
        except Exception as e:
            logger.warning(f"Failed to load audio head weights from {weights_path}: {e}")
    else:
        logger.warning(f"Audio head weights file not found: {weights_path}")
    
    _AUDIO_HEAD_WEIGHTS_CACHE[cache_key] = head_weights
    return head_weights


def get_layer_head_weights(
    head_weights_dict: Dict[Tuple[int, int], float],
    layer_idx: int,
    num_heads: int,
    device: torch.device,
    dtype: torch.dtype,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Get head importance weights for a specific layer.
    
    Args:
        head_weights_dict: Dictionary mapping (layer, head) to importance scores
        layer_idx: Layer index
        num_heads: Number of attention heads
        device: Target device
        dtype: Target dtype
        normalize: Whether to normalize weights to sum to 1
        
    Returns:
        Tensor of shape [num_heads] with importance weights
    """
    weights = torch.zeros(num_heads, device=device, dtype=dtype)
    
    for h in range(num_heads):
        key = (layer_idx, h)
        if key in head_weights_dict:
            weights[h] = head_weights_dict[key]
        else:
            # Default weight for heads not in the dictionary
            weights[h] = 0.1  # Small default weight
    
    if normalize and weights.sum() > 0:
        weights = weights / weights.sum()
    
    return weights


def compute_text_guided_attention_scores(
    hidden_states: torch.Tensor,
    audio_start: int,
    audio_end: int,
    text_start: int,
    text_end: int,
    q_proj: nn.Linear,
    k_proj: nn.Linear,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """
    Compute text-guided attention scores for audio tokens.
    
    This implements the text-guided attention mechanism from HAWK paper:
    - Use text tokens as queries
    - Use audio tokens as keys
    - Compute attention scores WITHOUT positional encoding (RoPE)
      to ensure attention depends solely on semantic correspondence
    
    Args:
        hidden_states: [Batch, Seq_Len, Hidden_Dim] hidden states
        audio_start: Start index of audio tokens
        audio_end: End index of audio tokens
        text_start: Start index of text tokens (instruction)
        text_end: End index of text tokens
        q_proj: Query projection layer
        k_proj: Key projection layer
        num_heads: Number of attention heads
        head_dim: Dimension per head
        
    Returns:
        Attention scores [num_audio_tokens] averaged over text queries and heads
    """
    batch_size = hidden_states.shape[0]
    
    # Extract text and audio hidden states
    text_hidden = hidden_states[:, text_start:text_end, :]  # [B, N_text, D]
    audio_hidden = hidden_states[:, audio_start:audio_end, :]  # [B, N_audio, D]
    
    # Compute Q and K projections (without RoPE for position-agnostic attention)
    Q = q_proj(text_hidden)  # [B, N_text, D]
    K = k_proj(audio_hidden)  # [B, N_audio, D]
    
    # Reshape to [B, num_heads, seq_len, head_dim]
    N_text = Q.shape[1]
    N_audio = K.shape[1]
    
    Q = Q.view(batch_size, N_text, num_heads, head_dim).transpose(1, 2)  # [B, H, N_text, head_dim]
    K = K.view(batch_size, N_audio, num_heads, head_dim).transpose(1, 2)  # [B, H, N_audio, head_dim]
    
    # Compute attention scores (without softmax for raw importance)
    # A[h, i, j] = Q[h, i] · K[h, j]^T / sqrt(d_k)
    scale = 1.0 / math.sqrt(head_dim)
    attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B, H, N_text, N_audio]
    
    # Apply softmax over audio tokens (keys) for each text token (query)
    attn_probs = F.softmax(attn_scores, dim=-1)  # [B, H, N_text, N_audio]
    
    # Average over text tokens to get per-audio-token importance for each head
    # This gives: for each head, how much attention each audio token receives on average
    per_head_audio_importance = attn_probs.mean(dim=2)  # [B, H, N_audio]
    
    return per_head_audio_importance[0]  # [H, N_audio] for batch=0


def compute_head_aware_audio_importance(
    attention_weights: torch.Tensor,
    head_importance: torch.Tensor,
    audio_start: int,
    audio_end: int,
    use_last_token: bool = True,
) -> torch.Tensor:
    """
    Compute audio token importance with head-aware weighting.
    
    This implements the HAWK paper's head importance-aware pruning:
    I_k = sum_h (w_h * c_h_k)
    
    where:
    - w_h is the importance weight for head h (from offline ASR analysis)
    - c_h_k is the attention score from head h to audio token k
    
    Args:
        attention_weights: [Batch, Heads, Query_Len, Key_Len] attention weights
        head_importance: [Heads] or [Batch, Heads] importance weights per head
        audio_start: Start index of audio tokens
        audio_end: End index of audio tokens
        use_last_token: If True, use attention from last token to audio tokens
                       If False, average attention across all query tokens
        
    Returns:
        Importance scores [audio_length] for each audio token
    """
    B, H, Q, K = attention_weights.shape
    device = attention_weights.device
    
    # Extract attention to audio tokens
    audio_attn = attention_weights[:, :, :, audio_start:audio_end]  # [B, H, Q, N_audio]
    
    if use_last_token:
        # Use attention from the last token (typically the instruction/query token)
        # This is the "text-guided" attention
        audio_attn = audio_attn[:, :, -1, :]  # [B, H, N_audio]
    else:
        # Average attention across all query positions
        audio_attn = audio_attn.mean(dim=2)  # [B, H, N_audio]
    
    # Reshape head importance for broadcasting
    if head_importance.dim() == 1:
        head_importance = head_importance.view(1, H, 1)  # [1, H, 1]
    elif head_importance.dim() == 2:
        head_importance = head_importance.unsqueeze(-1)  # [B, H, 1]
    
    # Normalize head importance
    head_importance = head_importance / (head_importance.sum(dim=1, keepdim=True) + 1e-8)
    
    # Weighted sum across heads: I_k = sum_h (w_h * c_h_k)
    weighted_importance = (audio_attn * head_importance).sum(dim=1)  # [B, N_audio]
    
    return weighted_importance[0]  # [N_audio] for batch=0


# ====================================================================
# HAWK Paper: First Layer Text-Guided Attention (Equations 4-7)
# ====================================================================

def compute_hawk_first_layer_importance(
    hidden_states: torch.Tensor,
    audio_start: int,
    audio_end: int,
    text_start: int,
    text_end: int,
    first_layer_q_proj: nn.Linear,
    first_layer_k_proj: nn.Linear,
    first_layer_head_weights: torch.Tensor,
    num_heads: int,
    head_dim: int,
    return_details: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
    """
    Compute audio token importance using HAWK paper's first layer method.
    
    HAWK Paper Equations (4-7):
    - Eq.4: Q^i = H_t W^i_q, K^i = H_v W^i_k (using first layer projections)
    - Eq.5: A^i = (Q^i)(K^i)^T / sqrt(d_k) (position-agnostic, no RoPE!)
    - Eq.6: c^i_k = (1/N) * sum_j A^i_{j,k} (average over text tokens)
    - Eq.7: I_k = sum_h (w_h * c^i_k) (head importance-weighted sum)
    
    Key insight: This uses the FIRST LAYER's Q/K projections WITHOUT positional
    encoding to get position-agnostic semantic correspondence between text and audio.
    
    Args:
        hidden_states: Input embeddings [Batch, Seq_Len, Hidden_Dim]
        audio_start: Start index of audio tokens
        audio_end: End index of audio tokens  
        text_start: Start index of text tokens
        text_end: End index of text tokens
        first_layer_q_proj: Q projection from first decoder layer
        first_layer_k_proj: K projection from first decoder layer
        first_layer_head_weights: [num_heads] head importance weights for layer 0
        num_heads: Number of attention heads
        head_dim: Dimension per head
        
    Returns:
        Importance scores [audio_length] for each audio token.
        If return_details=True, returns (importance, details_dict) where details_dict
        contains per_head_attention [H, N_audio] and head_weights [H].
    """
    batch_size = hidden_states.shape[0]
    device = hidden_states.device
    dtype = hidden_states.dtype
    
    # Extract text and audio hidden states
    text_hidden = hidden_states[:, text_start:text_end, :]  # [B, N_text, D]
    audio_hidden = hidden_states[:, audio_start:audio_end, :]  # [B, N_audio, D]
    
    N_text = text_hidden.shape[1]
    N_audio = audio_hidden.shape[1]
    
    if N_text == 0 or N_audio == 0:
        # Fallback to uniform importance if no text or audio
        fallback = torch.ones(N_audio if N_audio > 0 else 1, device=device, dtype=dtype)
        if return_details:
            return fallback, {"per_head_attention": None, "head_weights": None}
        return fallback
    
    # Eq.4: Compute Q and K using FIRST LAYER projections (NO RoPE!)
    Q = first_layer_q_proj(text_hidden)  # [B, N_text, num_heads * head_dim]
    K = first_layer_k_proj(audio_hidden)  # [B, N_audio, num_kv_heads * head_dim]
    
    # Handle GQA (grouped query attention) - K might have fewer heads
    kv_dim = K.shape[-1]
    num_kv_heads = kv_dim // head_dim
    
    # Reshape to [B, num_heads, seq_len, head_dim]
    Q = Q.view(batch_size, N_text, num_heads, head_dim).transpose(1, 2)  # [B, H, N_text, head_dim]
    K = K.view(batch_size, N_audio, num_kv_heads, head_dim).transpose(1, 2)  # [B, H_kv, N_audio, head_dim]
    
    # Expand K for GQA if needed
    if num_kv_heads < num_heads:
        n_rep = num_heads // num_kv_heads
        K = K[:, :, None, :, :].expand(batch_size, num_kv_heads, n_rep, N_audio, head_dim)
        K = K.reshape(batch_size, num_heads, N_audio, head_dim)
    
    # Eq.5: Position-agnostic attention (NO RoPE, NO positional encoding!)
    scale = 1.0 / math.sqrt(head_dim)
    attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B, H, N_text, N_audio]
    
    # Apply softmax over audio tokens (keys)
    attn_probs = F.softmax(attn_scores, dim=-1)  # [B, H, N_text, N_audio]
    
    # Eq.6: Average over text tokens for each head
    # c^i_k = (1/N) * sum_j A^i_{j,k}
    per_head_audio_importance = attn_probs.mean(dim=2)  # [B, H, N_audio]
    
    # Eq.7: Head importance-weighted sum
    # I_k = sum_h (w_h * c^i_k)
    head_weights = first_layer_head_weights.view(1, num_heads, 1)  # [1, H, 1]
    head_weights_norm = head_weights / (head_weights.sum(dim=1, keepdim=True) + 1e-8)  # Normalize
    
    importance = (per_head_audio_importance * head_weights_norm).sum(dim=1)  # [B, N_audio]
    
    if return_details:
        details = {
            "per_head_attention": per_head_audio_importance[0].detach().cpu().float(),  # [H, N_audio]
            "head_weights": first_layer_head_weights.detach().cpu().float(),  # [H]
        }
        return importance[0], details
    
    return importance[0]  # [N_audio] for batch=0


def compute_hawk_first_layer_importance_with_rope(
    hidden_states: torch.Tensor,
    audio_start: int,
    audio_end: int,
    text_start: int,
    text_end: int,
    first_layer_q_proj: nn.Linear,
    first_layer_k_proj: nn.Linear,
    first_layer_head_weights: torch.Tensor,
    num_heads: int,
    head_dim: int,
    rotary_emb: nn.Module,
    position_ids: torch.Tensor,
    mrope_section: Optional[List[int]] = None,
    return_details: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
    """
    ABLATION: Compute audio token importance WITH RoPE positional encoding.
    
    This is an ablation study version of compute_hawk_first_layer_importance.
    The key difference is that this version APPLIES RoPE to Q and K before
    computing attention scores, making the attention position-aware.
    
    HAWK Paper Equations (4-7) modified:
    - Eq.4: Q^i = H_t W^i_q, K^i = H_v W^i_k
    - Eq.4': Q'^i = RoPE(Q^i), K'^i = RoPE(K^i)  [ABLATION: add RoPE]
    - Eq.5': A^i = (Q'^i)(K'^i)^T / sqrt(d_k)   [Position-AWARE attention]
    - Eq.6: c^i_k = (1/N) * sum_j A^i_{j,k}
    - Eq.7: I_k = sum_h (w_h * c^i_k)
    
    This ablation helps verify the importance of position-agnostic attention
    in the HAWK paper's method.
    
    Args:
        hidden_states: Input embeddings [Batch, Seq_Len, Hidden_Dim]
        audio_start: Start index of audio tokens
        audio_end: End index of audio tokens  
        text_start: Start index of text tokens
        text_end: End index of text tokens
        first_layer_q_proj: Q projection from first decoder layer
        first_layer_k_proj: K projection from first decoder layer
        first_layer_head_weights: [num_heads] head importance weights
        num_heads: Number of attention heads
        head_dim: Dimension per head
        rotary_emb: RoPE embedding module
        position_ids: Position IDs [3, B, Seq_Len] for multimodal RoPE
        mrope_section: MRoPE section config from model rope_scaling["mrope_section"]
        
    Returns:
        Importance scores [audio_length] for each audio token
    """
    batch_size = hidden_states.shape[0]
    device = hidden_states.device
    dtype = hidden_states.dtype
    
    # Extract text and audio hidden states
    text_hidden = hidden_states[:, text_start:text_end, :]  # [B, N_text, D]
    audio_hidden = hidden_states[:, audio_start:audio_end, :]  # [B, N_audio, D]
    
    N_text = text_hidden.shape[1]
    N_audio = audio_hidden.shape[1]
    
    if N_text == 0 or N_audio == 0:
        return torch.ones(N_audio if N_audio > 0 else 1, device=device, dtype=dtype)
    
    # Eq.4: Compute Q and K using layer projections
    Q = first_layer_q_proj(text_hidden)  # [B, N_text, num_heads * head_dim]
    K = first_layer_k_proj(audio_hidden)  # [B, N_audio, num_kv_heads * head_dim]
    
    # Handle GQA
    kv_dim = K.shape[-1]
    num_kv_heads = kv_dim // head_dim
    
    # Reshape to [B, num_heads, seq_len, head_dim]
    Q = Q.view(batch_size, N_text, num_heads, head_dim).transpose(1, 2)
    K = K.view(batch_size, N_audio, num_kv_heads, head_dim).transpose(1, 2)
    
    # Expand K for GQA if needed
    if num_kv_heads < num_heads:
        n_rep = num_heads // num_kv_heads
        K = K[:, :, None, :, :].expand(batch_size, num_kv_heads, n_rep, N_audio, head_dim)
        K = K.reshape(batch_size, num_heads, N_audio, head_dim)
    
    # ============================================================
    # ABLATION: Apply RoPE to Q and K (making attention position-aware)
    # ============================================================
    # Get position embeddings for text and audio tokens
    # position_ids shape: [3, B, Seq_Len] for multimodal RoPE
    text_position_ids = position_ids[:, :, text_start:text_end]
    audio_position_ids = position_ids[:, :, audio_start:audio_end]
    
    # Get cos/sin for text positions (use first modality dimension as proxy)
    # rotary_emb forward expects: (hidden_states, position_ids) -> (cos, sin)
    # Create dummy hidden states for shape
    dummy_text = text_hidden  # [B, N_text, D]
    dummy_audio = audio_hidden  # [B, N_audio, D]
    
    # Get RoPE embeddings
    cos_text, sin_text = rotary_emb(dummy_text, text_position_ids)
    cos_audio, sin_audio = rotary_emb(dummy_audio, audio_position_ids)
    
    # Apply RoPE in a way consistent with Qwen-Omni MRoPE implementation
    if mrope_section is not None:
        Q_rope, _ = apply_multimodal_rotary_pos_emb(Q, Q, cos_text, sin_text, mrope_section)
        _, K_rope = apply_multimodal_rotary_pos_emb(K, K, cos_audio, sin_audio, mrope_section)
    else:
        # Fallback for compatibility
        cos_q = cos_text[0]
        sin_q = sin_text[0]
        cos_k = cos_audio[0]
        sin_k = sin_audio[0]
        Q_rope, _ = apply_rotary_pos_emb(Q, Q, cos_q, sin_q)
        _, K_rope = apply_rotary_pos_emb(K, K, cos_k, sin_k)
    
    # Eq.5': Position-AWARE attention (WITH RoPE)
    scale = 1.0 / math.sqrt(head_dim)
    attn_scores = torch.matmul(Q_rope, K_rope.transpose(-2, -1)) * scale
    
    # Apply softmax over audio tokens
    attn_probs = F.softmax(attn_scores, dim=-1)
    
    # Eq.6: Average over text tokens
    per_head_audio_importance = attn_probs.mean(dim=2)
    
    # Eq.7: Head importance-weighted sum
    head_weights = first_layer_head_weights.view(1, num_heads, 1)
    head_weights_norm = head_weights / (head_weights.sum(dim=1, keepdim=True) + 1e-8)
    
    importance = (per_head_audio_importance * head_weights_norm).sum(dim=1)
    
    if return_details:
        details = {
            "per_head_attention": per_head_audio_importance[0].detach().cpu().float(),  # [H, N_audio]
            "head_weights": first_layer_head_weights.detach().cpu().float(),  # [H]
        }
        return importance[0], details
    
    return importance[0]


def compute_hawk_first_layer_importance_soft_rope(
    hidden_states: torch.Tensor,
    audio_start: int,
    audio_end: int,
    text_start: int,
    text_end: int,
    first_layer_q_proj: nn.Linear,
    first_layer_k_proj: nn.Linear,
    first_layer_head_weights: torch.Tensor,
    num_heads: int,
    head_dim: int,
    rotary_emb: nn.Module,
    position_ids: torch.Tensor,
    mrope_section: Optional[List[int]] = None,
    temperature: float = 5.0,
    return_details: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
    """
    Compute audio token importance with Temperature-scaled Soft RoPE.
    
    Instead of full RoPE (which introduces too much local bias) or no RoPE
    (which loses all position info), this method applies a temperature-scaled
    version: the RoPE rotation angles are divided by T before application.
    
    - T = 1.0: Full RoPE (same as hawk_paper_use_rope)
    - T → ∞: No RoPE (same as hawk_paper, position-agnostic)
    - T = 2~10: Soft position awareness with reduced locality bias
    
    This allows the model to perceive weak ordering while keeping attention
    primarily content-driven.
    """
    batch_size = hidden_states.shape[0]
    device = hidden_states.device
    dtype = hidden_states.dtype
    
    text_hidden = hidden_states[:, text_start:text_end, :]
    audio_hidden = hidden_states[:, audio_start:audio_end, :]
    N_text, N_audio = text_hidden.shape[1], audio_hidden.shape[1]
    
    if N_text == 0 or N_audio == 0:
        fallback = torch.ones(N_audio if N_audio > 0 else 1, device=device, dtype=dtype)
        if return_details:
            return fallback, {"per_head_attention": None, "head_weights": None}
        return fallback
    
    # Eq.4: Q and K projections
    Q = first_layer_q_proj(text_hidden)
    K = first_layer_k_proj(audio_hidden)
    
    kv_dim = K.shape[-1]
    num_kv_heads = kv_dim // head_dim
    
    Q = Q.view(batch_size, N_text, num_heads, head_dim).transpose(1, 2)
    K = K.view(batch_size, N_audio, num_kv_heads, head_dim).transpose(1, 2)
    
    if num_kv_heads < num_heads:
        n_rep = num_heads // num_kv_heads
        K = K[:, :, None, :, :].expand(batch_size, num_kv_heads, n_rep, N_audio, head_dim)
        K = K.reshape(batch_size, num_heads, N_audio, head_dim)
    
    # Get standard RoPE cos/sin
    text_position_ids = position_ids[:, :, text_start:text_end]
    audio_position_ids = position_ids[:, :, audio_start:audio_end]
    
    cos_text, sin_text = rotary_emb(text_hidden, text_position_ids)
    cos_audio, sin_audio = rotary_emb(audio_hidden, audio_position_ids)
    
    # Temperature scaling: reconstruct angles, divide by T, recompute cos/sin
    # Apply on full multimodal channels to keep MRoPE-consistent behavior
    theta_text = torch.atan2(sin_text, cos_text)
    theta_audio = torch.atan2(sin_audio, cos_audio)

    theta_text_scaled = theta_text / temperature
    theta_audio_scaled = theta_audio / temperature

    cos_text_scaled = torch.cos(theta_text_scaled)
    sin_text_scaled = torch.sin(theta_text_scaled)
    cos_audio_scaled = torch.cos(theta_audio_scaled)
    sin_audio_scaled = torch.sin(theta_audio_scaled)

    # Apply soft RoPE with MRoPE-consistent rotation path
    if mrope_section is not None:
        Q_rope, _ = apply_multimodal_rotary_pos_emb(Q, Q, cos_text_scaled, sin_text_scaled, mrope_section)
        _, K_rope = apply_multimodal_rotary_pos_emb(K, K, cos_audio_scaled, sin_audio_scaled, mrope_section)
    else:
        # Fallback for compatibility
        cos_q = cos_text_scaled[0]
        sin_q = sin_text_scaled[0]
        cos_k = cos_audio_scaled[0]
        sin_k = sin_audio_scaled[0]
        Q_rope, _ = apply_rotary_pos_emb(Q, Q, cos_q, sin_q)
        _, K_rope = apply_rotary_pos_emb(K, K, cos_k, sin_k)
    
    # Attention with softened positional encoding
    scale = 1.0 / math.sqrt(head_dim)
    attn_scores = torch.matmul(Q_rope, K_rope.transpose(-2, -1)) * scale
    attn_probs = F.softmax(attn_scores, dim=-1)
    
    per_head_audio_importance = attn_probs.mean(dim=2)
    
    head_weights = first_layer_head_weights.view(1, num_heads, 1)
    head_weights_norm = head_weights / (head_weights.sum(dim=1, keepdim=True) + 1e-8)
    importance = (per_head_audio_importance * head_weights_norm).sum(dim=1)
    
    if return_details:
        details = {
            "per_head_attention": per_head_audio_importance[0].detach().cpu().float(),
            "head_weights": first_layer_head_weights.detach().cpu().float(),
        }
        return importance[0], details
    
    return importance[0]


def get_first_layer_head_weights(
    hawk_weights: Dict[Tuple[int, int], float],
    num_heads: int,
    device: torch.device,
    dtype: torch.dtype,
    target_layer: int = 0,
) -> torch.Tensor:
    """
    Get HAWK head weights for a specific layer.
    
    HAWK paper mode uses text-guided attention from layer (M-1) for pruning at layer M.
    The head weights are learned from ablation experiments.
    
    Args:
        hawk_weights: Head weights dict from load_hawk_head_weights()
        num_heads: Number of attention heads
        device: Target device
        dtype: Target dtype
        target_layer: The layer to get weights for (default: 0 for M=1)
        
    Returns:
        Tensor of shape [num_heads] with head weights for the target layer
    """
    weights = torch.zeros(num_heads, device=device, dtype=dtype)
    
    for head_idx in range(num_heads):
        key = (target_layer, head_idx)
        if key in hawk_weights:
            weights[head_idx] = hawk_weights[key]
        else:
            # Default uniform weight for missing heads
            weights[head_idx] = 1.0 / num_heads
    
    # Normalize
    if weights.sum() > 0:
        weights = weights / weights.sum()
    else:
        weights = torch.ones(num_heads, device=device, dtype=dtype) / num_heads
    
    return weights


def select_audio_critical_heads(
    head_weights_dict: Dict[Tuple[int, int], float],
    layer_idx: int,
    num_heads: int,
    top_k: int = 4,
) -> List[int]:
    """
    Select top-K audio-critical heads for a given layer.
    
    Args:
        head_weights_dict: Dictionary mapping (layer, head) to importance scores
        layer_idx: Layer index
        num_heads: Number of attention heads
        top_k: Number of top heads to select
        
    Returns:
        List of head indices that are most audio-critical
    """
    head_scores = []
    for h in range(num_heads):
        key = (layer_idx, h)
        score = head_weights_dict.get(key, 0.0)
        head_scores.append((h, score))
    
    # Sort by score descending and take top-k
    head_scores.sort(key=lambda x: x[1], reverse=True)
    top_heads = [h for h, _ in head_scores[:top_k]]
    
    return top_heads


# ====================================================================
# End AudioKV
# ====================================================================


# ====================================================================
# Head Ablation: For HAWK-style head importance weight computation
# ====================================================================

def apply_head_ablation(
    attn_output: torch.Tensor,
    layer_idx: int,
    num_heads: int,
    head_dim: int,
    ablated_heads: Dict[int, List[int]],
) -> torch.Tensor:
    """
    Apply head ablation by zeroing out the output of specified attention heads.
    
    This is used to measure the importance of each head by evaluating model
    performance when that head is "removed" (output set to zero).
    
    Args:
        attn_output: Attention output tensor of shape [batch, seq_len, num_heads, head_dim]
                     or [batch, num_heads, seq_len, head_dim]
        layer_idx: Current layer index
        num_heads: Number of attention heads
        head_dim: Dimension per head
        ablated_heads: Dict mapping layer_idx -> list of head indices to ablate
                       Example: {5: [14], 10: [3, 7]} means ablate head 14 in layer 5,
                       and heads 3,7 in layer 10
    
    Returns:
        Modified attention output with ablated heads zeroed out
    
    Reference:
        HAWK paper: "We compute head weights using ablation data from several
        widely used benchmark datasets... S_{i,j} as the model's score after
        ablating the i-th head on that dataset."
    """
    if not ablated_heads or layer_idx not in ablated_heads:
        return attn_output
    
    heads_to_ablate = ablated_heads[layer_idx]
    if not heads_to_ablate:
        return attn_output
    
    # Determine tensor shape: [batch, seq, heads, head_dim] or [batch, heads, seq, head_dim]
    # Based on Qwen2_5OmniAttention, after transpose(1,2), shape is [batch, heads, seq, head_dim]
    # But before o_proj, it's reshaped to [batch, seq, num_heads * head_dim]
    
    bsz = attn_output.shape[0]
    
    if attn_output.dim() == 3:
        # Shape: [batch, seq_len, num_heads * head_dim]
        seq_len = attn_output.shape[1]
        # Reshape to [batch, seq_len, num_heads, head_dim]
        attn_output = attn_output.view(bsz, seq_len, num_heads, head_dim)
        
        # Zero out ablated heads
        for head_idx in heads_to_ablate:
            if 0 <= head_idx < num_heads:
                attn_output[:, :, head_idx, :] = 0.0
        
        # Reshape back
        attn_output = attn_output.view(bsz, seq_len, num_heads * head_dim)
        
    elif attn_output.dim() == 4:
        # Shape: [batch, num_heads, seq_len, head_dim] or [batch, seq_len, num_heads, head_dim]
        if attn_output.shape[1] == num_heads:
            # [batch, num_heads, seq_len, head_dim]
            for head_idx in heads_to_ablate:
                if 0 <= head_idx < num_heads:
                    attn_output[:, head_idx, :, :] = 0.0
        else:
            # [batch, seq_len, num_heads, head_dim]
            for head_idx in heads_to_ablate:
                if 0 <= head_idx < num_heads:
                    attn_output[:, :, head_idx, :] = 0.0
    
    return attn_output


def check_head_ablation_enabled(config) -> Tuple[bool, Dict[int, List[int]]]:
    """
    Check if head ablation is enabled in the config.
    
    Returns:
        Tuple of (is_enabled, ablated_heads_dict)
    """
    if not hasattr(config, 'enable_head_ablation') or not config.enable_head_ablation:
        return False, {}
    
    ablated_heads = getattr(config, 'ablated_heads', {})
    if not ablated_heads:
        return False, {}
    
    return True, ablated_heads


# ====================================================================
# End Head Ablation
# ====================================================================


# ====================================================================
# HAWK Weight Loading: Load head importance weights from ablation results
# ====================================================================

# Global cache for HAWK ablation-based head weights
_HAWK_HEAD_WEIGHTS_CACHE = {}

def load_hawk_head_weights(
    weights_path: str = None,
    model_name: str = "qwen2_5_omni_3B",
    target_layer: int = None,
) -> Dict[Tuple[int, int], float]:
    """
    Load HAWK-style head importance weights computed from ablation experiments.
    
    HAWK weights are computed following the paper's methodology:
    1. For each head h, ablate it and measure delta_h = ablated_acc - baseline_acc
    2. Apply softmax(-delta_h / tau) to get weights (negative delta = important)
    3. Use weights from layer (M-1) for pruning at layer M
    
    Args:
        weights_path: Path to the HAWK weights JSON file. If None, auto-detect based on target_layer.
        model_name: Model identifier for default path lookup
        target_layer: The layer index for head weights (M-1 for pruning at layer M).
                     If None, defaults to layer 0.
    
    Supported JSON formats:
    
    1. Simple format (recommended):
    {
        "layer{N}_weights": [w0, w1, ..., w15],  # 16 weights for Layer N heads
        "temperature": 0.01,
        "method": "softmax(-delta/tau)"
    }
    
    2. Detailed format:
    {
        "method": "HAWK_softmax",
        "layer": N,
        "weights": {
            "L{N}_H0": {"weight": 0.044, ...},
            ...
        }
    }
        
    Returns:
        Dictionary mapping (layer, head) tuples to importance weights
    """
    global _HAWK_HEAD_WEIGHTS_CACHE
    
    # Default to layer 0 if not specified
    if target_layer is None:
        target_layer = 0
    
    cache_key = (weights_path, model_name, target_layer)
    if cache_key in _HAWK_HEAD_WEIGHTS_CACHE:
        return _HAWK_HEAD_WEIGHTS_CACHE[cache_key]
    
    if weights_path is None:
        logger.info("No legacy HAWK weights path supplied; using uniform fallback weights")
        _HAWK_HEAD_WEIGHTS_CACHE[cache_key] = {}
        return {}
    
    head_weights = {}
    
    if weights_path and os.path.exists(weights_path):
        try:
            with open(weights_path, 'r') as f:
                data = json.load(f)
            
            # Format 1: Simple layer{N}_weights array (HAWK softmax format - recommended)
            layer_key = f"layer{target_layer}_weights"
            if layer_key in data:
                layer_weights = data[layer_key]
                for head_idx, weight in enumerate(layer_weights):
                    head_weights[(target_layer, head_idx)] = float(weight)
                logger.info(f"Loaded HAWK Layer {target_layer} softmax weights: {len(layer_weights)} heads, "
                           f"method={data.get('method', 'unknown')}, tau={data.get('temperature', 'N/A')}")
            
            # Also check for layer0_weights (backward compatibility)
            elif "layer0_weights" in data and target_layer == 0:
                layer0_weights = data["layer0_weights"]
                for head_idx, weight in enumerate(layer0_weights):
                    head_weights[(0, head_idx)] = float(weight)
                logger.info(f"Loaded HAWK Layer 0 softmax weights: {len(layer0_weights)} heads, "
                           f"method={data.get('method', 'unknown')}, tau={data.get('temperature', 'N/A')}")
            
            # Format 2a: Dual-type weights format (weights is a list + layer field)
            # e.g. from aggregate_dual_weights.py: {"type":"semantic","layer":1,"weights":[...]}
            elif "weights" in data and isinstance(data["weights"], list):
                layer_weights = data["weights"]
                weight_layer = data.get("layer", target_layer)
                for head_idx, weight in enumerate(layer_weights):
                    head_weights[(weight_layer, head_idx)] = float(weight)
                wtype = data.get("type", "unknown")
                logger.info(f"Loaded HAWK {wtype} weights (list format): layer {weight_layer}, "
                           f"{len(layer_weights)} heads, datasets={data.get('datasets', [])}")
            
            # Format 2b: Detailed HAWK softmax format with weights dict
            elif "weights" in data and isinstance(data["weights"], dict):
                weights_dict = data["weights"]
                for key, info in weights_dict.items():
                    if key.startswith('L') and '_H' in key:
                        parts = key.split('_')
                        layer = int(parts[0][1:])
                        head = int(parts[1][1:])
                        if isinstance(info, dict):
                            head_weights[(layer, head)] = float(info.get('weight', 0.0))
                        else:
                            head_weights[(layer, head)] = float(info)
                logger.info(f"Loaded HAWK detailed weights: {len(head_weights)} heads")
            
            # Format 3: Aggregated HAWK format (legacy)
            elif "head_weights" in data:
                # Aggregated HAWK format
                for key, weight in data["head_weights"].items():
                    if key.startswith('L') and '_H' in key:
                        parts = key.split('_')
                        layer = int(parts[0][1:])
                        head = int(parts[1][1:])
                        head_weights[(layer, head)] = float(weight)
                        
            elif "ablation_results" in data:
                # Single dataset ablation results - compute weights from deltas
                ablation_results = data["ablation_results"]
                deltas = {}
                
                for key, result in ablation_results.items():
                    if key.startswith('L') and '_H' in key:
                        parts = key.split('_')
                        layer = int(parts[0][1:])
                        head = int(parts[1][1:])
                        delta = result.get('delta', result.get('accuracy_delta', 0.0))
                        deltas[(layer, head)] = delta
                
                if deltas:
                    # Shift to make non-negative (HAWK formula: S'_{i,j} = ΔS_{i,j} - min_i(ΔS_{i,j}))
                    min_delta = min(deltas.values())
                    shifted_deltas = {k: v - min_delta for k, v in deltas.items()}
                    
                    # L1 normalize
                    total = sum(shifted_deltas.values())
                    if total > 0:
                        head_weights = {k: v / total for k, v in shifted_deltas.items()}
                    else:
                        # All equal if no variation
                        n_heads = len(shifted_deltas)
                        head_weights = {k: 1.0 / n_heads for k in shifted_deltas.keys()}
            else:
                # Try AudioKV format as fallback
                for key, stats in data.items():
                    if key.startswith('L') and '_H' in key:
                        parts = key.split('_')
                        layer = int(parts[0][1:])
                        head = int(parts[1][1:])
                        
                        if isinstance(stats, dict):
                            importance = stats.get('weight', stats.get('importance_score', 0.0))
                        else:
                            importance = float(stats)
                        head_weights[(layer, head)] = importance
            
            logger.info(f"Loaded HAWK head weights from {weights_path}: {len(head_weights)} heads")
            
        except Exception as e:
            logger.warning(f"Failed to load HAWK head weights from {weights_path}: {e}")
    else:
        logger.warning(f"HAWK head weights file not found: {weights_path}")
    
    _HAWK_HEAD_WEIGHTS_CACHE[cache_key] = head_weights
    return head_weights


def get_hawk_layer_weights(
    hawk_weights: Dict[Tuple[int, int], float],
    layer_idx: int,
    num_heads: int,
    device: torch.device,
    dtype: torch.dtype,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Get HAWK head weights for a specific layer as a tensor.
    
    Args:
        hawk_weights: Dictionary from load_hawk_head_weights()
        layer_idx: The layer index to get weights for
        num_heads: Number of attention heads
        device: Target device
        dtype: Target dtype
        normalize: Whether to L1 normalize the weights
        
    Returns:
        Tensor of shape [num_heads] with importance weights for each head
    """
    weights = torch.zeros(num_heads, device=device, dtype=dtype)
    
    for head_idx in range(num_heads):
        key = (layer_idx, head_idx)
        if key in hawk_weights:
            weights[head_idx] = hawk_weights[key]
    
    # Normalize if requested and non-zero
    if normalize and weights.sum() > 0:
        weights = weights / weights.sum()
    elif normalize:
        # Uniform weights if all zeros
        weights = torch.ones(num_heads, device=device, dtype=dtype) / num_heads
    
    return weights


def load_head_weights_auto(
    weights_path: str = None,
    weights_type: str = "auto",
    model_name: str = "qwen2_5_omni_3B",
) -> Tuple[Dict[Tuple[int, int], float], str]:
    """
    Automatically detect and load head weights from either HAWK or AudioKV format.
    
    Args:
        weights_path: Path to weights file
        weights_type: "hawk", "audiokv", or "auto" for auto-detection
        model_name: Model name for default paths
        
    Returns:
        Tuple of (head_weights_dict, detected_type)
    """
    if weights_path and os.path.exists(weights_path):
        with open(weights_path, 'r') as f:
            data = json.load(f)
        
        # Auto-detect format
        if weights_type == "auto":
            if "method" in data and "HAWK" in data.get("method", ""):
                weights_type = "hawk"
            elif "head_weights" in data:
                weights_type = "hawk"
            elif "ablation_results" in data:
                weights_type = "hawk"
            else:
                # Check if it has AudioKV-style stats
                sample_value = next(iter(data.values()), {})
                if isinstance(sample_value, dict) and 'importance_score' in sample_value:
                    weights_type = "audiokv"
                else:
                    weights_type = "hawk"  # Default to HAWK
    
    if weights_type == "hawk":
        weights = load_hawk_head_weights(weights_path, model_name)
        return weights, "hawk"
    else:
        weights = load_audio_head_weights(weights_path, model_name)
        return weights, "audiokv"


# ====================================================================
# End HAWK Weight Loading
# ====================================================================


# ====================================================================
# End Spectral-HAWK
# ====================================================================


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


Qwen2_5Omni_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`Qwen2_5OmniConfig`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare Qwen2_5Omni Model outputting raw hidden-states without any specific head on top.",
    Qwen2_5Omni_START_DOCSTRING,
)
class Qwen2_5OmniPreTrainedModel(PreTrainedModel):
    config_class = Qwen2_5OmniConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2_5OmniDecoderLayer", "Qwen2_5OmniVisionBlock"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_static_cache = True

    def _init_weights(self, module):
        std = self.config.initializer_range if hasattr(self.config, "initializer_range") else 0.02

        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv3d, nn.ConvTranspose1d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()
        elif isinstance(module, Qwen2RMSNorm):
            module.weight.data.fill_(1.0)


class Qwen2_5OmniPreTrainedModelForConditionalGeneration(Qwen2_5OmniPreTrainedModel):
    def _prepare_4d_causal_attention_mask_with_cache_position(
        self,
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        device: torch.device,
        min_dtype: float,
        cache_position: torch.Tensor,
        batch_size: int,
    ):
        if attention_mask is not None and attention_mask.dim() == 4:
            causal_mask = attention_mask
        else:
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device
            )
            if sequence_length != 1:
                causal_mask = torch.triu(causal_mask, diagonal=1)
            causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                causal_mask = causal_mask.clone()
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )

        return causal_mask

    def get_llm_pos_ids_for_vision(
        self,
        start_idx: int,
        vision_idx: int,
        spatial_merge_size: int,
        t_index: List[int],
        grid_hs: List[int],
        grid_ws: List[int],
    ):
        llm_pos_ids_list = []
        llm_grid_h = grid_hs[vision_idx] // spatial_merge_size
        llm_grid_w = grid_ws[vision_idx] // spatial_merge_size
        h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(len(t_index), -1, llm_grid_w).flatten()
        w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(len(t_index), llm_grid_h, -1).flatten()
        t_index = torch.Tensor(t_index).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten().long()
        _llm_pos_ids = torch.stack([t_index, h_index, w_index])
        llm_pos_ids_list.append(_llm_pos_ids + start_idx)
        llm_pos_ids = torch.cat(llm_pos_ids_list, dim=1)
        return llm_pos_ids

    def get_chunked_index(
        self, token_indices: torch.Tensor, tokens_per_chunk: int, remove_index: int
    ) -> list[tuple[int, int]]:

        def _iter():
            i, start_idx = 0, 0
            current_chunk = 1
            while i < len(token_indices):
                if token_indices[0][i] - remove_index >= current_chunk * tokens_per_chunk:
                    yield (start_idx, i)
                    start_idx = i
                    current_chunk += 1
                i += 1
            yield (start_idx, token_indices.shape[1])

        return list(_iter())

    def get_rope_index(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        use_audio_in_video: bool = False,
        audio_seqlens: Optional[torch.LongTensor] = None,
        second_per_grids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        spatial_merge_size = self.spatial_merge_size
        image_token_id = self.config.image_token_index
        video_token_id = self.config.video_token_index
        audio_token_id = self.config.audio_token_index
        vision_start_token_id = self.config.vision_start_token_id
        audio_start_token_id = self.config.audio_start_token_id
        position_id_per_seconds = self.config.position_id_per_seconds
        seconds_per_chunk = self.config.seconds_per_chunk

        mrope_position_deltas = []
        if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            total_input_ids = input_ids
            if attention_mask is None:
                attention_mask = torch.ones_like(total_input_ids)
            position_ids = torch.ones(
                3,
                input_ids.shape[0],
                input_ids.shape[1],
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            image_idx, video_idx, audio_idx = 0, 0, 0
            attention_mask = attention_mask.to(total_input_ids.device)
            for i, input_ids in enumerate(total_input_ids):
                input_ids = input_ids[attention_mask[i] == 1]
                image_nums, video_nums, audio_nums = 0, 0, 0
                vision_start_indices = torch.argwhere(input_ids == vision_start_token_id).squeeze(1)
                vision_tokens = input_ids[vision_start_indices + 1]
                audio_nums = torch.sum(input_ids == audio_start_token_id)
                image_nums = (vision_tokens == image_token_id).sum()
                video_nums = (
                    (vision_tokens == audio_start_token_id).sum()
                    if use_audio_in_video
                    else (vision_tokens == video_token_id).sum()
                )
                input_tokens = input_ids.tolist()
                llm_pos_ids_list: list = []
                st = 0
                remain_images, remain_videos, remain_audios = image_nums, video_nums, audio_nums
                multimodal_nums = (
                    image_nums + audio_nums if use_audio_in_video else image_nums + video_nums + audio_nums
                )
                for _ in range(multimodal_nums):
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    if image_token_id in input_tokens and remain_images > 0:
                        ed_image = input_tokens.index(image_token_id, st)
                    else:
                        ed_image = len(input_tokens) + 1
                    if video_token_id in input_tokens and remain_videos > 0:
                        ed_video = input_tokens.index(video_token_id, st)
                    else:
                        ed_video = len(input_tokens) + 1
                    if audio_token_id in input_tokens and remain_audios > 0:
                        ed_audio = input_tokens.index(audio_token_id, st)
                    else:
                        ed_audio = len(input_tokens) + 1
                    min_ed = min(ed_image, ed_video, ed_audio)
                    if min_ed == ed_audio:
                        text_len = min_ed - st - 1
                        if text_len != 0:
                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        bos_len = 1
                        llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        audio_len = ((audio_seqlens[audio_idx] - 1) // 2 + 1 - 2) // 2 + 1
                        llm_pos_ids = torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                        llm_pos_ids_list.append(llm_pos_ids)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        eos_len = 1
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                        st += text_len + bos_len + audio_len + eos_len
                        audio_idx += 1
                        remain_audios -= 1

                    elif min_ed == ed_image:
                        text_len = min_ed - st - 1
                        if text_len != 0:
                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        bos_len = 1
                        llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        grid_t = image_grid_thw[image_idx][0]
                        grid_hs = image_grid_thw[:, 1]
                        grid_ws = image_grid_thw[:, 2]
                        t_index = (torch.arange(grid_t) * 1 * position_id_per_seconds).long()
                        llm_pos_ids = self.get_llm_pos_ids_for_vision(
                            st_idx, image_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                        )
                        image_len = image_grid_thw[image_idx].prod() // (spatial_merge_size**2)
                        llm_pos_ids_list.append(llm_pos_ids)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        eos_len = 1
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                        st += text_len + bos_len + image_len + eos_len
                        image_idx += 1
                        remain_images -= 1

                    elif min_ed == ed_video and not use_audio_in_video:
                        text_len = min_ed - st - 1
                        if text_len != 0:
                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        bos_len = 1
                        llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        grid_t = video_grid_thw[video_idx][0]
                        grid_hs = video_grid_thw[:, 1]
                        grid_ws = video_grid_thw[:, 2]
                        t_index = (
                            torch.arange(grid_t) * second_per_grids[video_idx].cpu().float() * position_id_per_seconds
                        ).long()
                        llm_pos_ids = self.get_llm_pos_ids_for_vision(
                            st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                        )
                        video_len = video_grid_thw[video_idx].prod() // (spatial_merge_size**2)
                        llm_pos_ids_list.append(llm_pos_ids)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        eos_len = 1
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                        st += text_len + bos_len + video_len + eos_len
                        video_idx += 1
                        remain_videos -= 1

                    elif min_ed == ed_video and use_audio_in_video:
                        text_len = min_ed - st - 2
                        if text_len != 0:
                            st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                            llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        bos_len = 1
                        llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)
                        llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        audio_len = ((audio_seqlens[audio_idx] - 1) // 2 + 1 - 2) // 2 + 1
                        audio_llm_pos_ids = torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                        grid_t = video_grid_thw[video_idx][0]
                        grid_hs = video_grid_thw[:, 1]
                        grid_ws = video_grid_thw[:, 2]

                        t_index = (
                            torch.arange(grid_t) * second_per_grids[video_idx].cpu().float() * position_id_per_seconds
                        ).long()
                        video_llm_pos_ids = self.get_llm_pos_ids_for_vision(
                            st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                        )

                        t_ntoken_per_chunk = int(position_id_per_seconds * seconds_per_chunk)
                        video_chunk_indexes = self.get_chunked_index(video_llm_pos_ids, t_ntoken_per_chunk, st_idx)
                        audio_chunk_indexes = self.get_chunked_index(audio_llm_pos_ids, t_ntoken_per_chunk, st_idx)
                        sub_len = 0
                        for j in range(max(len(video_chunk_indexes), len(audio_chunk_indexes))):
                            video_chunk_index = video_chunk_indexes[j] if j < len(video_chunk_indexes) else None
                            audio_chunk_index = audio_chunk_indexes[j] if j < len(audio_chunk_indexes) else None
                            if video_chunk_index is not None:
                                sub_len += video_chunk_index[1] - video_chunk_index[0]

                                llm_pos_ids_list.append(
                                    video_llm_pos_ids[:, video_chunk_index[0] : video_chunk_index[1]]
                                )
                            if audio_chunk_index is not None:
                                sub_len += audio_chunk_index[1] - audio_chunk_index[0]

                                llm_pos_ids_list.append(
                                    audio_llm_pos_ids[:, audio_chunk_index[0] : audio_chunk_index[1]]
                                )
                        video_len = video_grid_thw[video_idx].prod() // (spatial_merge_size**2)

                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        eos_len = 1
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                        st += text_len + bos_len * 2 + audio_len + video_len + eos_len * 2

                        audio_idx += 1
                        video_idx += 1
                        remain_videos -= 1
                        remain_audios -= 1

                if st < len(input_tokens):
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    text_len = len(input_tokens) - st
                    llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)

                position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
                mrope_position_deltas.append(llm_positions.max() + 1 - len(input_ids))
            mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)

            return position_ids, mrope_position_deltas
        else:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
            mrope_position_deltas = max_position_ids + 1 - torch.sum(attention_mask, dim=-1, keepdim=True)

            return position_ids, mrope_position_deltas



@dataclass
class Qwen2_5OmniThinkerCausalLMOutputWithPast(ModelOutput):
    """
    Base class for Qwen2.5OmniThinker causal language model (or autoregressive) outputs.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Language modeling loss (for next-token prediction).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`)

            Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
            `past_key_values` input) to speed up sequential decoding.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.
        rope_deltas (`torch.LongTensor`, *optional*):
            RoPE delta values for position encoding.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[List[torch.FloatTensor]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None


class Qwen2_5OmniAudioAttention(nn.Module):

    def __init__(
        self,
        config: Qwen2_5OmniAudioEncoderConfig,
    ):
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.dropout = config.attention_dropout
        self.head_dim = self.embed_dim // self.num_heads
        self.config = config

        if (self.head_dim * self.num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.scaling = self.head_dim**-0.5
        self.is_decoder = False
        self.is_causal = False

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        seq_length, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        key_states = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        value_states = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)

        query_states = query_states.transpose(0, 1)
        key_states = key_states.transpose(0, 1)
        value_states = value_states.transpose(0, 1)
        attn_weights = torch.matmul(query_states, key_states.transpose(1, 2)) / math.sqrt(self.head_dim)

        attention_mask = torch.full(
            [1, seq_length, key_states.shape[1]],
            torch.finfo(query_states.dtype).min,
            device=query_states.device,
            dtype=query_states.dtype,
        )
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = 0

        attn_weights = attn_weights + attention_mask

        attn_weights = nn.functional.softmax(attn_weights, dim=-1).to(query_states.dtype)

        attn_output = torch.matmul(attn_weights, value_states).transpose(0, 1).reshape(seq_length, self.embed_dim)


        attn_output = self.out_proj(attn_output)

        return attn_output


class Qwen2_5OmniAudioFlashAttention2(Qwen2_5OmniAudioAttention):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        seq_length, all_dim = hidden_states.size()
        query_states = self.q_proj(hidden_states)
        query_states = query_states.reshape(seq_length, self.num_heads, -1)

        key_states = self.k_proj(hidden_states)
        key_states = key_states.reshape(seq_length, self.num_heads, -1)
        value_states = self.v_proj(hidden_states)
        value_states = value_states.reshape(seq_length, self.num_heads, -1)

        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
        attn_output = flash_attn_varlen_func(
            query_states, key_states, value_states, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, dropout_p=0.0
        )
        attn_output = attn_output.reshape(seq_length, all_dim)
        attn_output = self.out_proj(attn_output)

        return attn_output


class Qwen2_5OmniAudioSdpaAttention(Qwen2_5OmniAudioAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        seq_length, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        key_states = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        value_states = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)

        attention_mask = torch.zeros(
            [1, seq_length, key_states.shape[0]], device=query_states.device, dtype=torch.bool
        )
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True

        query_states = query_states.transpose(0, 1)
        key_states = key_states.transpose(0, 1)
        value_states = value_states.transpose(0, 1)

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_output = attn_output.transpose(0, 1)
        attn_output = attn_output.reshape(seq_length, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        return attn_output


QWEN2_5_OMNI_AUDIO_ATTENTION_CLASSES = {
    "eager": Qwen2_5OmniAudioAttention,
    "flash_attention_2": Qwen2_5OmniAudioFlashAttention2,
    "sdpa": Qwen2_5OmniAudioSdpaAttention,
}


class Qwen2_5OmniAudioEncoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5OmniAudioEncoderConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = QWEN2_5_OMNI_AUDIO_ATTENTION_CLASSES[config._attn_implementation](config)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        outputs = (hidden_states,)

        return outputs


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length, channels, max_timescale=10000):
        super().__init__()
        if channels % 2 != 0:
            raise ValueError("SinusoidsPositionEmbedding needs even channels input")
        log_timescale_increment = np.log(max_timescale) / (channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2))
        scaled_time = torch.arange(length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        self.register_buffer(
            "positional_embedding",
            torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1),
            persistent=False,
        )

    def forward(self, seqlen: int):
        return self.positional_embedding[:seqlen, :]


QWEN_OMNI_AUDIO_INPUTS = r"""
        Args:
            input_features (`torch.LongTensor` of shape `(batch_size, feature_size, sequence_length)`):
                Float values of mel features extracted from the raw speech waveform. Raw speech waveform can be
                obtained by loading a `.flac` or `.wav` audio file into an array of type `List[float]` or a
                `numpy.ndarray`, *e.g.* via the soundfile library (`pip install soundfile`). To prepare the array into
                `input_features`, the [`AutoFeatureExtractor`] should be used for extracting the mel features, padding
                and conversion into a tensor of type `torch.FloatTensor`. See [`~WhisperFeatureExtractor.__call__`]

            feature_lens: [B], torch.LongTensor , mel length

            aftercnn_lens : [B], torch.LongTensor , mel length after cnn
        """


class Qwen2_5OmniAudioEncoder(Qwen2_5OmniPreTrainedModel):

    config_class = Qwen2_5OmniAudioEncoderConfig
    main_input_name = "input_features"
    _no_split_modules = ["Qwen2_5OmniAudioEncoderLayer"]
    _supports_sdpa = True

    def __init__(self, config: Qwen2_5OmniAudioEncoderConfig):
        super().__init__(config)
        self.dropout = config.dropout

        embed_dim = config.d_model
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0
        self.n_window = config.n_window
        self.conv1 = nn.Conv1d(self.num_mel_bins, embed_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)
        self.positional_embedding = SinusoidsPositionEmbedding(self.max_source_positions, embed_dim)
        self.audio_bos_eos_token = nn.Embedding(2, config.output_dim)
        self.layers = nn.ModuleList([Qwen2_5OmniAudioEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.ln_post = nn.LayerNorm(config.d_model)
        self.avg_pooler = nn.AvgPool1d(2, stride=2)
        self.proj = nn.Linear(config.d_model, config.output_dim)
        self.gradient_checkpointing = False
        self.post_init()

    def _freeze_parameters(self):
        for param in self.parameters():
            param.requires_grad = False
        self._requires_grad = False

    def get_input_embeddings(self) -> nn.Module:
        return self.conv1

    def set_input_embeddings(self, value: nn.Module):
        self.conv1 = value

    @add_start_docstrings_to_model_forward(QWEN_OMNI_AUDIO_INPUTS)
    def forward(
        self,
        input_features,
        feature_lens=None,
        aftercnn_lens=None,
    ):
        chunk_num = torch.ceil(feature_lens / (self.n_window * 2)).long()

        chunk_lengths = torch.tensor(
            [self.n_window * 2] * chunk_num.sum(),
            dtype=torch.long,
            device=feature_lens.device,
        )
        tail_chunk_index = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        chunk_lengths[tail_chunk_index] = feature_lens % (self.n_window * 2)
        chunk_lengths = torch.where(chunk_lengths == 0, self.n_window * 2, chunk_lengths)

        chunk_list = input_features.split(chunk_lengths.tolist(), dim=1)
        padded_feature, padded_mask, padded_mask_after_cnn = self.padded_and_mask_function(
            chunk_list, chunk_lengths, padding_value=0, padding_side="right"
        )
        padded_embed = nn.functional.gelu(self.conv1(padded_feature)) * padded_mask
        padded_embed = nn.functional.gelu(self.conv2(padded_embed)).transpose(1, 2)

        padded_embed = padded_embed + self.positional_embedding.positional_embedding[
            : padded_embed.shape[1], :
        ].unsqueeze(0).to(padded_embed.dtype)
        hidden_states = padded_embed[padded_mask_after_cnn]
        cu_seqlens = torch.cat(
            (
                torch.zeros(1, device=padded_mask_after_cnn.device, dtype=torch.int32),
                padded_mask_after_cnn.sum(1).cumsum(0),
            )
        ).to(torch.int32)

        for idx, encoder_layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    encoder_layer.__call__,
                    hidden_states,
                    cu_seqlens,
                )
            else:
                layer_outputs = encoder_layer(
                    hidden_states,
                    cu_seqlens,
                )

            hidden_states = layer_outputs[0]

        hidden_states_list = hidden_states.split(aftercnn_lens.tolist(), dim=0)
        token_audio_list = []
        for each_audio_states in hidden_states_list:
            each_audio_states = self.avg_pooler(each_audio_states.transpose(0, 1)).transpose_(0, 1)
            each_audio_states = self.ln_post(each_audio_states)
            each_audio_states = self.proj(each_audio_states)
            token_audio_list.append(each_audio_states)
        token_audio = torch.cat(token_audio_list, dim=0)
        return BaseModelOutput(last_hidden_state=token_audio)

    def padded_and_mask_function(self, tensor_list, tensor_len, padding_value=0, padding_side="right"):
        max_len = tensor_len.max()
        dim = tensor_list[0].shape[0]
        padded_tensor = torch.full(
            size=(len(tensor_list), dim, max_len),
            fill_value=padding_value,
            dtype=self.dtype,
            device=tensor_list[0].device,
        )

        batch_mask = torch.zeros(
            (len(tensor_len), max_len),
            dtype=torch.long,
            device=padded_tensor.device,
        )
        for i, length in enumerate(tensor_len):
            batch_mask[i, :length] = 1
            padded_tensor[i, :, :length] = tensor_list[i]

        feature_lens_after_cnn = (tensor_len - 1) // 2 + 1
        max_len_after_cnn = feature_lens_after_cnn.max()
        batch_mask_after_cnn = torch.zeros(
            (len(tensor_len), max_len_after_cnn),
            dtype=torch.long,
            device=padded_tensor.device,
        )
        for i, length in enumerate(feature_lens_after_cnn):
            batch_mask_after_cnn[i, :length] = 1
        return (
            padded_tensor,
            batch_mask.unsqueeze(1),
            batch_mask_after_cnn.bool(),
        )

    def _get_feat_extract_output_lengths(self, input_lengths: torch.LongTensor):
        input_lengths = (input_lengths - 1) // 2 + 1
        output_lengths = (input_lengths - 2) // 2 + 1
        return input_lengths, output_lengths


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    orig_dtype = tensor.dtype
    tensor = tensor.float()
    cos = freqs.cos()
    sin = freqs.sin()
    cos = cos.unsqueeze(1).repeat(1, 1, 2).unsqueeze(0).float()
    sin = sin.unsqueeze(1).repeat(1, 1, 2).unsqueeze(0).float()
    output = (tensor * cos) + (rotate_half(tensor) * sin)
    output = output.to(orig_dtype)
    return output


class Qwen2_5OmniVisionAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, rotary_pos_emb: torch.Tensor = None
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q = self.q(hidden_states).reshape(seq_length, self.num_heads, -1)
        k = self.k(hidden_states).reshape(seq_length, self.num_heads, -1)
        v = self.v(hidden_states).reshape(seq_length, self.num_heads, -1)
        q = apply_rotary_pos_emb_vision(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
        k = apply_rotary_pos_emb_vision(k.unsqueeze(0), rotary_pos_emb).squeeze(0)

        attention_mask = torch.full(
            [1, seq_length, seq_length], torch.finfo(q.dtype).min, device=q.device, dtype=q.dtype
        )
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = 0

        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        attn_weights = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.head_dim)
        attn_weights = attn_weights + attention_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(0, 1)
        attn_output = attn_output.reshape(seq_length, -1)
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen2_5OmniVisionFlashAttention2(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim)

    def _apply_rotary_pos_emb_flashatt(self, tensor: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        tensor_ = tensor.float()
        cos = freqs.cos()
        sin = freqs.sin()
        output = apply_rotary_emb(tensor_, cos, sin).type_as(tensor)
        return output

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, rotary_pos_emb: torch.Tensor = None
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q = self.q(hidden_states).reshape(seq_length, self.num_heads, -1)
        k = self.k(hidden_states).reshape(seq_length, self.num_heads, -1)
        v = self.v(hidden_states).reshape(seq_length, self.num_heads, -1)
        q = self._apply_rotary_pos_emb_flashatt(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
        k = self._apply_rotary_pos_emb_flashatt(k.unsqueeze(0), rotary_pos_emb).squeeze(0)

        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
        attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen).reshape(
            seq_length, -1
        )
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen2_5OmniVisionSdpaAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, rotary_pos_emb: torch.Tensor = None
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q = self.q(hidden_states).reshape(seq_length, self.num_heads, -1)
        k = self.k(hidden_states).reshape(seq_length, self.num_heads, -1)
        v = self.v(hidden_states).reshape(seq_length, self.num_heads, -1)
        q = apply_rotary_pos_emb_vision(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
        k = apply_rotary_pos_emb_vision(k.unsqueeze(0), rotary_pos_emb).squeeze(0)

        attention_mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
        for i in range(1, len(cu_seqlens)):
            attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)
        attn_output = F.scaled_dot_product_attention(q, k, v, attention_mask, dropout_p=0.0)
        attn_output = attn_output.transpose(0, 1)
        attn_output = attn_output.reshape(seq_length, -1)
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen2_5OmniMLP(nn.Module):
    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


QWEN2_5_OMNI_VISION_ATTENTION_CLASSES = {
    "eager": Qwen2_5OmniVisionAttention,
    "flash_attention_2": Qwen2_5OmniVisionFlashAttention2,
    "sdpa": Qwen2_5OmniVisionSdpaAttention,
}


class Qwen2_5OmniVisionBlock(nn.Module):
    def __init__(self, config: Qwen2_5OmniVisionEncoderConfig) -> None:
        super().__init__()
        self.norm1 = Qwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.norm2 = Qwen2RMSNorm(config.hidden_size, eps=1e-6)
        self.attn = QWEN2_5_OMNI_VISION_ATTENTION_CLASSES[config._attn_implementation](
            config.hidden_size, num_heads=config.num_heads
        )
        self.mlp = Qwen2_5OmniMLP(config, bias=True)

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen2_5_VisionPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        embed_dim: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen2_5_VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(seq, self.inv_freq)
        return freqs


class Qwen2_5OmniPatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = Qwen2RMSNorm(context_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(self.ln_q(x).view(-1, self.hidden_size))
        return x


class Qwen2_5OmniVisionEncoder(Qwen2_5OmniPreTrainedModel):
    config_class = Qwen2_5OmniVisionEncoderConfig
    _no_split_modules = ["Qwen2_5OmniVisionBlock"]

    def __init__(self, config: Qwen2_5OmniVisionEncoderConfig, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.fullatt_block_indexes = config.fullatt_block_indexes
        self.window_size = config.window_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen2_5_VisionPatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            embed_dim=config.hidden_size,
        )

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList([Qwen2_5OmniVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen2_5OmniPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.hidden_size,
            spatial_merge_size=config.spatial_merge_size,
        )
        self.gradient_checkpointing = False

    def rot_pos_emb(self, grid_thw):
        pos_ids = []
        for t, h, w in grid_thw:
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            hpos_ids = hpos_ids.permute(0, 2, 1, 3)
            hpos_ids = hpos_ids.flatten()

            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            wpos_ids = wpos_ids.permute(0, 2, 1, 3)
            wpos_ids = wpos_ids.flatten()
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid_size = grid_thw[:, 1:].max()
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)
        return rotary_pos_emb

    def get_window_index(self, grid_thw):
        window_index: list = []
        cu_window_seqlens: list = [0]
        window_index_id = 0
        vit_merger_window_size = self.window_size // self.spatial_merge_size // self.patch_size

        for grid_t, grid_h, grid_w in grid_thw:
            llm_grid_h, llm_grid_w = (
                grid_h // self.spatial_merge_size,
                grid_w // self.spatial_merge_size,
            )
            index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)
            pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
            pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
            num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
            num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
            index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            index_padded = index_padded.reshape(
                grid_t,
                num_windows_h,
                vit_merger_window_size,
                num_windows_w,
                vit_merger_window_size,
            )
            index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
                grid_t,
                num_windows_h * num_windows_w,
                vit_merger_window_size,
                vit_merger_window_size,
            )
            seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
            index_padded = index_padded.reshape(-1)
            index_new = index_padded[index_padded != -100]
            window_index.append(index_new + window_index_id)
            cu_seqlens_tmp = seqlens.cumsum(0) * self.spatial_merge_unit + cu_window_seqlens[-1]
            cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
            window_index_id += (grid_t * llm_grid_h * llm_grid_w).item()
        window_index = torch.cat(window_index, dim=0)

        return window_index, cu_window_seqlens

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        hidden_states = self.patch_embed(hidden_states)
        rotary_pos_emb = self.rot_pos_emb(grid_thw)

        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        cu_window_seqlens = torch.tensor(
            cu_window_seqlens,
            device=hidden_states.device,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        hidden_states = hidden_states[window_index, :, :]
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        rotary_pos_emb = rotary_pos_emb[window_index, :, :]
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        for layer_num, blk in enumerate(self.blocks):
            if layer_num in self.fullatt_block_indexes:
                cu_seqlens_now = cu_seqlens
            else:
                cu_seqlens_now = cu_window_seqlens
            if self.gradient_checkpointing and self.training:
                hidden_states = self._gradient_checkpointing_func(
                    blk.__call__, hidden_states, cu_seqlens_now, rotary_pos_emb
                )
            else:
                hidden_states = blk(
                    hidden_states,
                    cu_seqlens=cu_seqlens_now,
                    rotary_pos_emb=rotary_pos_emb,
                )
        hidden_states = self.merger(hidden_states)
        reverse_indices = torch.argsort(window_index)
        hidden_states = hidden_states[reverse_indices, :]

        return hidden_states


class Qwen2_5OmniRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen2_5OmniThinkerConfig, device=None):
        super().__init__()
        if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = mrope_section * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))], dim=-1).unsqueeze(
        unsqueeze_dim
    )

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen2_5OmniAttention(nn.Module):

    def __init__(self, config: Qwen2_5OmniConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        self.rope_scaling = config.rope_scaling

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = Qwen2_5OmniRotaryEmbedding(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            # Handle both 2D and 4D attention masks
            if attention_mask.dim() == 2:
                # 2D mask [batch, seq_len] -> create causal 4D mask
                bsz, q_len = attention_mask.shape[0], query_states.shape[2]
                kv_len = key_states.shape[-2]
                # Create causal mask
                causal_mask = torch.zeros(bsz, 1, q_len, kv_len, device=attention_mask.device, dtype=query_states.dtype)
                # No masking needed for simple 2D attention mask with all 1s
            elif attention_mask.dim() == 4:
                causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            else:
                causal_mask = None
            
            if causal_mask is not None:
                attn_weights = attn_weights + causal_mask

        if query_states.dtype == torch.float16:
            attn_weights = torch.where(torch.isinf(attn_weights), torch.zeros_like(attn_weights), attn_weights)

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, -1)

        # Apply head ablation if enabled (for HAWK weight computation)
        ablation_enabled, ablated_heads = check_head_ablation_enabled(self.config)
        if ablation_enabled:
            attn_output = apply_head_ablation(
                attn_output,
                layer_idx=self.layer_idx,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                ablated_heads=ablated_heads,
            )

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value, query_states, key_states, value_states


class Qwen2MLP(nn.Module):
    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class Qwen2_5OmniFlashAttention2(Qwen2_5OmniAttention):
    """
    Qwen2.5 Omni flash attention module. This module inherits from `Qwen2_5OmniAttention` as the weights of the module
    stays untouched. The only required change would be on the forward pass where it needs to correctly call the public
    API of flash attention and deal with padding tokens in case the input contains any of them.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._flash_attn_uses_top_left_mask = flash_attn_supports_top_left_mask()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        # HAWK/DART compatible: fallback to eager attention when output_attentions is True
        # Flash attention does not support returning attention weights
        if output_attentions:
            logger.warning_once(
                "Qwen2_5OmniFlashAttention2 does not support `output_attentions=True`. "
                "Falling back to the eager attention implementation for this layer."
            )
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        dropout_rate = 0.0 if not self.training else self.attention_dropout

        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            if torch.is_autocast_enabled():
                target_dtype = torch.get_autocast_gpu_dtype()
            elif hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype

            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}."
            )

            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if (
            self.config.use_sliding_window
            and getattr(self.config, "sliding_window", None) is not None
            and self.layer_idx >= self.config.max_window_layers
        ):
            sliding_window = self.config.sliding_window
        else:
            sliding_window = None

        attn_output = _flash_attention_forward(
            query_states,
            key_states,
            value_states,
            attention_mask,
            q_len,
            dropout=dropout_rate,
            sliding_window=sliding_window,
            is_causal=self.is_causal,
            use_top_left_mask=self._flash_attn_uses_top_left_mask,
        )

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()

        # Apply head ablation if enabled (for HAWK weight computation)
        ablation_enabled, ablated_heads = check_head_ablation_enabled(self.config)
        if ablation_enabled:
            attn_output = apply_head_ablation(
                attn_output,
                layer_idx=self.layer_idx,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                ablated_heads=ablated_heads,
            )

        attn_output = self.o_proj(attn_output)
        attn_weights = None
        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value, query_states.permute(0, 2, 1, 3), key_states.permute(0, 2, 1, 3), value_states.permute(0, 2, 1, 3)


class Qwen2_5OmniSdpaAttention(Qwen2_5OmniAttention):


    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            logger.warning_once(
                "Qwen2_5OmniModel is using Qwen2_5OmniSdpaAttention, but `torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to the manual attention implementation, "
                'but specifying the manual implementation will be required from Transformers version v5.0.0 onwards. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()


        is_causal = True if causal_mask is None and q_len > 1 else False

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=causal_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, -1)

        # Apply head ablation if enabled (for HAWK weight computation)
        ablation_enabled, ablated_heads = check_head_ablation_enabled(self.config)
        if ablation_enabled:
            attn_output = apply_head_ablation(
                attn_output,
                layer_idx=self.layer_idx,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                ablated_heads=ablated_heads,
            )

        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value, query_states, key_states, value_states


QWEN2_5_OMNI_ATTENTION_CLASSES = {
    "eager": Qwen2_5OmniAttention,
    "flash_attention_2": Qwen2_5OmniFlashAttention2,
    "sdpa": Qwen2_5OmniSdpaAttention,
}


class Qwen2_5OmniDecoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5OmniConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        if config.use_sliding_window and config._attn_implementation != "flash_attention_2":
            logger.warning_once(
                f"Sliding Window Attention is enabled but not implemented for `{config._attn_implementation}`; "
                "unexpected results may be encountered."
            )
        self.self_attn = QWEN2_5_OMNI_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, self_attn_weights, present_key_value, query_states, key_states, value_states = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)
        outputs += (query_states, key_states, value_states)
        return outputs


QWEN2_5OMNI_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`{config_class}`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare Qwen2.5OmniThinker Model outputting raw hidden-states without any specific head on top.",
    QWEN2_5OMNI_START_DOCSTRING.format(config_class="Qwen2_5OmniTextConfig"),
)
class Qwen2_5OmniThinkerTextModel(Qwen2_5OmniPreTrainedModel):
    config_class = Qwen2_5OmniTextConfig
    _no_split_modules = ["Qwen2_5OmniDecoderLayer"]

    def __init__(self, config: Qwen2_5OmniTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2_5OmniDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._attn_implementation = config._attn_implementation
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2_5OmniRotaryEmbedding(config=config)

        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        batch_size, seq_length = inputs_embeds.shape[:2]
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )
        
        hidden_states = inputs_embeds

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None
        
        # Handle image_layer_idx - could be tuple, int, or False/None
        _K = self.config.image_layer_idx
        if isinstance(_K, tuple):
            K = _K[0] if _K else False
        else:
            K = _K if _K else False
        
        # Handle audio_layer_idx - could be tuple, int, or False/None
        _M = self.config.audio_layer_idx
        if isinstance(_M, tuple):
            M = _M[0] if _M else None
        else:
            M = _M if _M else None
        
        output_attentions=False
        random=self.config.random
        frame=self.config.frame
        
        # HAWK (Spectral Score Smoothing) configuration
        hawk = getattr(self.config, 'hawk', False)  # Enable HAWK mode
        hawk_lite = getattr(self.config, 'hawk_lite', False)  # Enable HAWK-Lite (no attention weights)
        sss_alpha = getattr(self.config, 'sss_alpha', 0.5)  # SSS mixing ratio
        sss_energy_threshold = getattr(self.config, 'sss_energy_threshold', 0.9)  # Energy threshold
        # HAWK-Lite specific config
        hawk_importance_method = getattr(self.config, 'hawk_importance_method', 'l2_norm')  # l2_norm, variance, entropy, gradient_proxy
        hawk_smoothing_type = getattr(self.config, 'hawk_smoothing_type', 'gaussian')  # gaussian, savgol, moving_avg, triangle
        hawk_kernel_size = getattr(self.config, 'hawk_kernel_size', 5)  # Kernel size for convolutional smoothing
        
        # HAWK Paper Mode: Use first layer Q/K for text-guided attention (Equations 4-7)
        hawk_paper_mode = getattr(self.config, 'hawk_paper_mode', False)  # Use paper's first-layer method
        hawk_head_weights_path = getattr(self.config, 'hawk_head_weights_path', None)  # Path to HAWK weights JSON
        hawk_paper_use_rope = getattr(self.config, 'hawk_paper_use_rope', False)  # ABLATION: Use RoPE in text-guided attention
        hawk_soft_rope = getattr(self.config, 'hawk_soft_rope', False)  # Soft RoPE with temperature scaling
        hawk_rope_temperature = getattr(self.config, 'hawk_rope_temperature', 5.0)  # Temperature for soft RoPE
        hawk_position_reindex = getattr(self.config, 'hawk_position_reindex', False)  # Re-index positions after pruning
        hawk_thermal_smoothing = getattr(self.config, 'hawk_thermal_smoothing', False)
        hawk_thermal_alpha = getattr(self.config, 'hawk_thermal_alpha', 0.4)
        hawk_thermal_steps = getattr(self.config, 'hawk_thermal_steps', 2)
        hawk_thermal_tau = getattr(self.config, 'hawk_thermal_tau', 1.0)
        hawk_thermal_mode = str(getattr(self.config, 'hawk_thermal_mode', 'score')).lower()
        
        # Dynamic head weight method: "ablation" (from JSON), "modulation" (FFT-based), "hybrid" (entropy+diversity)
        hawk_head_weight_method = getattr(self.config, 'hawk_head_weight_method', 'ablation')

        # HeadRouter was internally called HAWK during experimentation. The public
        # method uses Gaussian soft routing over semantic, uniform, and acoustic
        # profiles while retaining the compatibility flags above.
        headrouter_dynamic_routing = getattr(self.config, 'headrouter_dynamic_routing', False)
        headrouter_profiles = None
        headrouter_centers = getattr(
            self.config,
            'headrouter_profile_centers',
            {'semantic': 0.030, 'uniform': 0.036, 'acoustic': 0.042},
        )
        headrouter_sigma = getattr(self.config, 'headrouter_routing_sigma', 0.006)
        if headrouter_dynamic_routing:
            profile_dir = getattr(self.config, 'headrouter_profile_dir', None)
            if profile_dir is None:
                logger.warning("HeadRouter dynamic routing disabled: no profile directory configured")
                headrouter_dynamic_routing = False
            else:
                try:
                    headrouter_profiles = load_profiles(profile_dir)
                except (OSError, ValueError, KeyError) as error:
                    logger.warning(f"HeadRouter dynamic routing disabled: {error}")
                    headrouter_dynamic_routing = False
        
        # TopK-Frame Mode: Hybrid of uniform sampling + attention selection
        topk_frame = getattr(self.config, 'topk_frame', False)  # Enable TopK-Frame mode
        topk_frame_oversample_ratio = getattr(self.config, 'topk_frame_oversample_ratio', 2.0)  # Oversample ratio for candidate pool
        topk_frame_use_sss = getattr(self.config, 'topk_frame_use_sss', False)  # Apply SSS smoothing before TopK selection
        topk_frame_sss_alpha = getattr(self.config, 'topk_frame_sss_alpha', 0.3)  # SSS alpha for TopK-Frame
        
        # Window-TopK Mode: Uniform windows + per-window attention selection
        window_topk = getattr(self.config, 'window_topk', False)  # Enable Window-TopK mode
        window_topk_num_windows = getattr(self.config, 'window_topk_num_windows', None)  # Number of windows
        window_topk_min_tokens_per_window = getattr(self.config, 'window_topk_min_tokens_per_window', 1)  # Min tokens per window
        
        # Pre-load layer Q/K projections for HAWK paper mode
        # For M=N pruning, we use layer (M-1) = (N-1)'s Q/K projections and head weights
        hawk_layer_q_proj = None
        hawk_layer_k_proj = None
        hawk_layer_head_weights = None
        original_hidden_states = None  # Store input embeddings for text-guided attention
        hawk_target_layer = 0  # Default layer for head weights (M-1)
        hawk_mrope_section = None
        
        if hawk_paper_mode and M and hawk:
            # Determine target layer based on M (pruning layer M uses layer M-1's info)
            hawk_target_layer = max(0, M - 1)
            
            # Get target layer's Q/K projections
            target_layer = self.layers[hawk_target_layer]
            hawk_layer_q_proj = target_layer.self_attn.q_proj
            hawk_layer_k_proj = target_layer.self_attn.k_proj
            rope_scaling = getattr(target_layer.self_attn, "rope_scaling", None)
            if isinstance(rope_scaling, dict):
                hawk_mrope_section = rope_scaling.get("mrope_section", None)
            
            # Load head weights for the target layer (auto-detect based on M)
            hawk_weights_dict = load_hawk_head_weights(
                weights_path=hawk_head_weights_path,
                model_name="qwen2_5_omni_3B",
                target_layer=hawk_target_layer,
            )
            
            # Check if weights were loaded successfully
            if not hawk_weights_dict:
                logger.warning(
                    f"HAWK Paper Mode: No head weights found for layer {hawk_target_layer}. "
                    f"Using uniform weights. Run head ablation to get optimal weights."
                )
            
            hawk_layer_head_weights = get_first_layer_head_weights(
                hawk_weights=hawk_weights_dict,
                num_heads=target_layer.self_attn.num_heads,
                device=inputs_embeds.device,
                dtype=inputs_embeds.dtype,
                target_layer=hawk_target_layer,
            )
            
            logger.info(f"HAWK Paper Mode: Using layer {hawk_target_layer} for M={M} pruning")
            
            # Store original embeddings (before any layer processing) for text-guided attention
            original_hidden_states = inputs_embeds.clone()
        

        
        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            position_embeddings = self.rotary_emb(hidden_states, position_ids)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                # ============================================================
                # HAWK Mode: Spectral Score Smoothing for Audio Token Pruning
                # ============================================================
                if M and hawk and (not random) and (not frame):
                    ratio = self.config.audio_prune_ratio
                    retain_token_num = None
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    
                    # Safety check: skip HAWK if audio token info is missing or invalid
                    if audio_start is None or FASTV_audio_token_length is None or FASTV_audio_token_length <= 0:
                        # Fall through to normal processing
                        output_attentions = False
                        layer_outputs = decoder_layer(
                            hidden_states,
                            attention_mask=causal_mask,
                            position_ids=position_ids,
                            past_key_value=past_key_values,
                            output_attentions=output_attentions,
                            use_cache=use_cache,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                        )
                    else:
                        audio_end = audio_start + FASTV_audio_token_length
                        
                        # Validate audio token range
                        if audio_end > seq_length:
                            # Audio tokens extend beyond sequence - skip pruning for safety
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        elif idx < M:
                            # Use original causal_mask (not attention_mask) for consistency
                            # In HAWK paper mode, we don't need attention weights from previous layer
                            # because we use first layer Q/K projections directly
                            if idx == M - 1 and seq_length > 1 and not hawk_paper_mode:
                                output_attentions = True
                            else:
                                output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        elif idx == M and seq_length > 1:
                            # Pruning layer: apply HAWK with SSS (following frame/dart pattern)
                            device = hidden_states.device
                            last_attention = layer_outputs[1]
                            
                            # ============================================================
                            # HAWK Paper Mode: Use layer (M-1) Q/K for text-guided attention
                            # This follows Equations (4)-(7) from the HAWK paper
                            # For M=N pruning, use layer N-1's Q/K projections and head weights
                            # ============================================================
                            # Check if visualization debug mode is on
                            _hawk_visualize = getattr(self.config, '_hawk_visualize', False)
                            # Also force return_details when using dynamic head weights
                            if hawk_head_weight_method != "ablation" or headrouter_dynamic_routing:
                                _hawk_visualize = True
                            _hawk_viz_details = None
                            
                            if hawk_paper_mode and hawk_layer_q_proj is not None:
                                # Determine text token range (everything after audio)
                                text_start = audio_end
                                text_end = seq_length
                                
                                # Use original hidden states (before any layer) with target layer projections
                                if hawk_soft_rope:
                                    # Soft RoPE: Temperature-scaled positional encoding
                                    _result = compute_hawk_first_layer_importance_soft_rope(
                                        hidden_states=original_hidden_states,
                                        audio_start=audio_start,
                                        audio_end=audio_end,
                                        text_start=text_start,
                                        text_end=text_end,
                                        first_layer_q_proj=hawk_layer_q_proj,
                                        first_layer_k_proj=hawk_layer_k_proj,
                                        first_layer_head_weights=hawk_layer_head_weights,
                                        num_heads=self.layers[hawk_target_layer].self_attn.num_heads,
                                        head_dim=self.layers[hawk_target_layer].self_attn.head_dim,
                                        rotary_emb=self.rotary_emb,
                                        position_ids=position_ids,
                                        mrope_section=hawk_mrope_section,
                                        temperature=hawk_rope_temperature,
                                        return_details=_hawk_visualize,
                                    )
                                    if _hawk_visualize:
                                        audio_importance, _hawk_viz_details = _result
                                    else:
                                        audio_importance = _result
                                elif hawk_paper_use_rope:
                                    # ABLATION: HAWK with RoPE (position-aware attention)
                                    _result = compute_hawk_first_layer_importance_with_rope(
                                        hidden_states=original_hidden_states,
                                        audio_start=audio_start,
                                        audio_end=audio_end,
                                        text_start=text_start,
                                        text_end=text_end,
                                        first_layer_q_proj=hawk_layer_q_proj,
                                        first_layer_k_proj=hawk_layer_k_proj,
                                        first_layer_head_weights=hawk_layer_head_weights,
                                        num_heads=self.layers[hawk_target_layer].self_attn.num_heads,
                                        head_dim=self.layers[hawk_target_layer].self_attn.head_dim,
                                        rotary_emb=self.rotary_emb,
                                        position_ids=position_ids,
                                        mrope_section=hawk_mrope_section,
                                        return_details=_hawk_visualize,
                                    )
                                    if _hawk_visualize:
                                        audio_importance, _hawk_viz_details = _result
                                    else:
                                        audio_importance = _result
                                else:
                                    # HAWK paper default: Q/K WITHOUT positional encoding
                                    _result = compute_hawk_first_layer_importance(
                                        hidden_states=original_hidden_states,
                                        audio_start=audio_start,
                                        audio_end=audio_end,
                                        text_start=text_start,
                                        text_end=text_end,
                                        first_layer_q_proj=hawk_layer_q_proj,
                                        first_layer_k_proj=hawk_layer_k_proj,
                                        first_layer_head_weights=hawk_layer_head_weights,
                                        num_heads=self.layers[hawk_target_layer].self_attn.num_heads,
                                        head_dim=self.layers[hawk_target_layer].self_attn.head_dim,
                                        return_details=_hawk_visualize,
                                    )
                                    if _hawk_visualize:
                                        audio_importance, _hawk_viz_details = _result
                                    else:
                                        audio_importance = _result
                            # Validate attention output exists for non-paper mode
                            elif last_attention is None:
                                # No attention weights available, skip pruning
                                output_attentions = False
                                layer_outputs = decoder_layer(
                                    hidden_states,
                                    attention_mask=causal_mask,
                                    position_ids=position_ids,
                                    past_key_value=past_key_values,
                                    output_attentions=output_attentions,
                                    use_cache=use_cache,
                                    cache_position=cache_position,
                                    position_embeddings=position_embeddings,
                                )
                                hidden_states = layer_outputs[0]
                                if use_cache:
                                    next_decoder_cache = layer_outputs[2 if output_attentions else 1]
                                if output_attentions:
                                    all_self_attns += (layer_outputs[1],)
                                continue  # Skip the rest of pruning logic
                            else:
                                # ============================================================
                                # AudioKV / Original Mode: Use attention weights from layer M-1
                                # ============================================================
                                
                                # Check if we should use head-aware weighting
                                use_head_aware = getattr(self.config, 'use_audio_head_weights', False)
                                head_weights_path = getattr(self.config, 'audio_head_weights_path', None)
                                
                                if use_head_aware:
                                    # Load audio head importance weights
                                    head_weights_dict = load_audio_head_weights(
                                        weights_path=head_weights_path,
                                        model_name="qwen2_5_3B",
                                        topk=8,
                                    )
                                    
                                    # Get head weights for the previous layer (M-1)
                                    num_heads = last_attention.shape[1]
                                    layer_head_weights = get_layer_head_weights(
                                        head_weights_dict,
                                        layer_idx=M - 1,
                                        num_heads=num_heads,
                                        device=device,
                                        dtype=hidden_states.dtype,
                                        normalize=True,
                                    )
                                    
                                    # Compute head-aware audio importance
                                    # I_k = sum_h (w_h * c_h_k) where c_h_k is attention from last token to audio token k
                                    audio_importance = compute_head_aware_audio_importance(
                                        attention_weights=last_attention,
                                        head_importance=layer_head_weights,
                                        audio_start=audio_start,
                                        audio_end=audio_end,
                                        use_last_token=True,
                                    )
                                else:
                                    # Original method: simple mean across heads
                                    last_layer_attention_avg = torch.mean(last_attention, dim=1)[0]
                                    last_layer_attention_avg_last_tok = last_layer_attention_avg[-1]
                                    audio_importance = last_layer_attention_avg_last_tok[audio_start:audio_end]
                                
                                # Capture per-head attention for Spectral-HAWK visualization
                                if _hawk_visualize and last_attention is not None:
                                    _per_head_attn = last_attention[0, :, -1, audio_start:audio_end]  # [H, N_audio]
                                    _hawk_viz_details = {
                                        "per_head_attention": _per_head_attn.detach().cpu().float(),
                                        "head_weights": None,  # uniform in this mode
                                    }

                            # HeadRouter: Gaussian soft routing from selectivity spread.
                            if headrouter_dynamic_routing and _hawk_viz_details is not None \
                                    and _hawk_viz_details.get("per_head_attention") is not None:
                                _per_head = _hawk_viz_details["per_head_attention"].to(
                                    device=device,
                                    dtype=torch.float32,
                                )
                                _route = gaussian_route(
                                    per_head_attention=_per_head,
                                    profiles=headrouter_profiles,
                                    centers=headrouter_centers,
                                    sigma=headrouter_sigma,
                                )
                                audio_importance = weighted_token_importance(
                                    _per_head,
                                    _route.weights,
                                ).to(device=device, dtype=hidden_states.dtype)
                                _hawk_viz_details["head_weights"] = _route.weights.detach().cpu().float()
                                _hawk_viz_details["routing_coefficients"] = _route.coefficients
                                _hawk_viz_details["selectivity_spread"] = _route.spread
                                self.config._headrouter_last_route = {
                                    "coefficients": _route.coefficients,
                                    "selectivity_spread": _route.spread,
                                }

                            # ★ Legacy dynamic head-weight ablations ★
                            # If hawk_head_weight_method is "modulation" or "hybrid",
                            # override the ablation-based weights with signal-processing-derived weights
                            if hawk_head_weight_method != "ablation" and _hawk_viz_details is not None \
                                    and _hawk_viz_details.get("per_head_attention") is not None:
                                _per_head = _hawk_viz_details["per_head_attention"]  # [H, N_audio]
                                if not isinstance(_per_head, torch.Tensor):
                                    _per_head = torch.tensor(_per_head, device=device, dtype=hidden_states.dtype)
                                else:
                                    _per_head = _per_head.to(device=device, dtype=hidden_states.dtype)
                                
                                if hawk_head_weight_method == "modulation":
                                    _dyn_weights = compute_modulation_head_weights(_per_head, tau=0.3)
                                elif hawk_head_weight_method == "hybrid":
                                    _dyn_weights = compute_hybrid_head_weights(
                                        _per_head, layer_idx=idx, total_layers=len(self.layers), tau=0.3,
                                    )
                                else:
                                    _dyn_weights = None
                                
                                if _dyn_weights is not None:
                                    _dyn_w = _dyn_weights.view(-1, 1) / (_dyn_weights.sum() + 1e-8)
                                    audio_importance = (_per_head * _dyn_w).sum(dim=0)
                                    logger.info(
                                        f"HAWK dynamic head weights ({hawk_head_weight_method}): "
                                        f"top3 heads = {_dyn_weights.topk(3).indices.tolist()}"
                                    )

                            # ★ HAWK Core: score smoothing (SSS or Thermal Diffusion) ★
                            if hawk_thermal_smoothing:
                                thermal_hidden_features = None
                                if hawk_thermal_mode == "hidden":
                                    thermal_hidden_features = hidden_states[:, audio_start:audio_end, :]
                                smoothed_scores = thermal_diffusion_score_smoothing(
                                    audio_importance,
                                    alpha=hawk_thermal_alpha,
                                    steps=hawk_thermal_steps,
                                    tau=hawk_thermal_tau,
                                    hidden_features=thermal_hidden_features,
                                    mode=hawk_thermal_mode,
                                )
                            else:
                                smoothed_scores = spectral_score_smoothing(
                                    audio_importance,
                                    alpha=sss_alpha,
                                    energy_threshold=sss_energy_threshold,
                                )

                            # Calculate number of tokens to keep
                            num_to_keep = max(1, int(FASTV_audio_token_length * (1 - ratio)))
                            
                            if ratio is not None:
                                top_attention_rank_index = smoothed_scores.topk(num_to_keep).indices + audio_start
                            else:
                                top_attention_rank_index = smoothed_scores.topk(retain_token_num).indices + audio_start

                            keep_indexs = torch.cat((torch.arange(audio_start, device=device), top_attention_rank_index, torch.arange(audio_end, seq_length, device=device)))
                            keep_indexs = keep_indexs.sort().values
                            
                            # ★ Visualization: Store debug data ★
                            if _hawk_visualize:
                                kept_audio = (top_attention_rank_index - audio_start).detach().cpu()
                                all_audio = torch.arange(FASTV_audio_token_length)
                                dropped_audio = all_audio[~torch.isin(all_audio, kept_audio)]
                                self.config._hawk_debug_data = {
                                    "raw_importance": audio_importance.detach().cpu().float().numpy(),
                                    "smoothed_scores": smoothed_scores.detach().cpu().float().numpy(),
                                    "kept_indices": kept_audio.numpy(),
                                    "dropped_indices": dropped_audio.numpy(),
                                    "audio_start": audio_start,
                                    "audio_end": audio_end,
                                    "num_to_keep": num_to_keep,
                                    "pruning_ratio": ratio,
                                    "per_head_attention": _hawk_viz_details["per_head_attention"].numpy() if _hawk_viz_details and _hawk_viz_details.get("per_head_attention") is not None else None,
                                    "head_weights": _hawk_viz_details["head_weights"].numpy() if _hawk_viz_details and _hawk_viz_details.get("head_weights") is not None else None,
                                    "routing_coefficients": _hawk_viz_details.get("routing_coefficients") if _hawk_viz_details else None,
                                    "selectivity_spread": _hawk_viz_details.get("selectivity_spread") if _hawk_viz_details else None,
                                }

                            cache_position = cache_position[keep_indexs]

                            hidden_states = hidden_states[:, keep_indexs, :]
                            if hawk_position_reindex:
                                # Position Re-indexing: compact positions to [0, 1, 2, ...]
                                # This removes temporal gaps from pruned tokens
                                new_seq_len = keep_indexs.shape[0]
                                compact_pos = torch.arange(new_seq_len, device=device, dtype=position_ids.dtype)
                                position_ids = compact_pos.view(1, 1, -1).expand(
                                    position_ids.shape[0], position_ids.shape[1], -1
                                ).contiguous()
                            else:
                                # Default: preserve original position IDs (sparse, with gaps)
                                position_ids = position_ids[:, :, keep_indexs]
                            position_embeddings = self.rotary_emb(hidden_states, position_ids)
                            causal_mask = self._update_causal_mask(
                                None, hidden_states, cache_position, None, False)
                            
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        else:
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                # ============================================================
                # End HAWK Mode
                # ============================================================
                # ============================================================
                # HAWK-Lite Mode: No Attention Weights Required
                # Uses hidden state analysis instead of attention for importance
                # Compatible with FlashAttention2 without fallback
                # ============================================================
                elif M and hawk_lite and (not random) and (not frame):
                    ratio = self.config.audio_prune_ratio
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    
                    # Safety check: skip if audio token info is missing
                    if audio_start is None or FASTV_audio_token_length is None or FASTV_audio_token_length <= 0:
                        output_attentions = False
                        layer_outputs = decoder_layer(
                            hidden_states,
                            attention_mask=causal_mask,
                            position_ids=position_ids,
                            past_key_value=past_key_values,
                            output_attentions=output_attentions,
                            use_cache=use_cache,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                        )
                    else:
                        audio_end = audio_start + FASTV_audio_token_length
                        
                        # Validate audio token range
                        if audio_end > seq_length:
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        elif idx < M:
                            # Normal forward pass before pruning layer
                            # No need for output_attentions in HAWK-Lite!
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        elif idx == M and seq_length > 1:
                            # Pruning layer: compute importance from hidden states
                            device = hidden_states.device
                            
                            # ★ HAWK-Lite Core: Compute importance without attention ★
                            importance_scores = compute_hidden_state_importance(
                                hidden_states,
                                audio_start,
                                audio_end,
                                method=hawk_importance_method,
                            )
                            
                            # Apply Convolutional Score Smoothing (CSS) instead of FFT-based SSS
                            smoothed_scores = convolutional_score_smoothing(
                                importance_scores,
                                alpha=sss_alpha,
                                kernel_size=hawk_kernel_size,
                                smoothing_type=hawk_smoothing_type,
                            )
                            
                            # Calculate number of tokens to keep
                            num_to_keep = max(1, int(FASTV_audio_token_length * (1 - ratio)))
                            top_importance_index = smoothed_scores.topk(num_to_keep).indices + audio_start
                            
                            keep_indexs = torch.cat((
                                torch.arange(audio_start, device=device),
                                top_importance_index,
                                torch.arange(audio_end, seq_length, device=device)
                            ))
                            keep_indexs = keep_indexs.sort().values
                            
                            cache_position = cache_position[keep_indexs]
                            hidden_states = hidden_states[:, keep_indexs, :]
                            position_ids = position_ids[:, :, keep_indexs]
                            position_embeddings = self.rotary_emb(hidden_states, position_ids)
                            causal_mask = self._update_causal_mask(
                                None, hidden_states, cache_position, None, False)
                            
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        else:
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                # ============================================================
                # End HAWK-Lite Mode
                # ============================================================
                elif K and (random==False):
                    ratio = self.config.image_prune_ratio
                    retain_token_num = None

                    FASTV_image_token_length = self.config.image_token_num if self.config.image_token_num else None
                    image_start = self.config.image_token_start if self.config.image_token_start else None
                    image_end = image_start + FASTV_image_token_length
                    if idx<K:
                        casual_mask=attention_mask
                    elif idx == K and seq_length > 1:
                        device = hidden_states.device
                        last_attention=layer_outputs[1]
                        last_layer_attention_avg = torch.mean(last_attention, dim=1)[0]
                        last_layer_attention_avg_last_tok = last_layer_attention_avg[-1]
                        last_layer_attention_avg_last_tok_image=last_layer_attention_avg_last_tok[image_start:image_end]

                        if ratio is not None:
                            top_attention_rank_index = last_layer_attention_avg_last_tok_image.topk(int(FASTV_image_token_length * (1 - ratio))).indices + image_start
                        else:
                            top_attention_rank_index = last_layer_attention_avg_last_tok_image.topk(retain_token_num).indices + image_start

                        keep_indexs = torch.cat((torch.arange(image_start,device=device), top_attention_rank_index, torch.arange(image_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:] 
                        position_ids = position_ids[:, :, keep_indexs]
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions
                                    )
                    if idx==K-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                 )
                # Legacy FASTV baseline branch (enabled via explicit config flag)
                elif M and (random==False) and (frame==False) and (not hawk) and getattr(self.config, "enable_fastv_baseline", False):
                    #prune比例
                    ratio = self.config.audio_prune_ratio
                    retain_token_num = None
                    #音频token长度
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    #15567 音频token起始位置
                    #15568 <audio>
                    #15569 音频token结束
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    audio_end = audio_start + FASTV_audio_token_length
                    if idx<M:
                        casual_mask=attention_mask
                    elif idx == M and seq_length > 1:
                        device = hidden_states.device
                        last_attention=layer_outputs[1]
                        last_layer_attention_avg = torch.mean(last_attention, dim=1)[0]
                        last_layer_attention_avg_last_tok = last_layer_attention_avg[-1]
                        last_layer_attention_avg_last_tok_audio=last_layer_attention_avg_last_tok[audio_start:audio_end]

                        if ratio is not None:
                            top_attention_rank_index = last_layer_attention_avg_last_tok_audio.topk(int(FASTV_audio_token_length * (1 - ratio))).indices + audio_start
                        else:
                            top_attention_rank_index = last_layer_attention_avg_last_tok_audio.topk(retain_token_num).indices + audio_start

                        keep_indexs = torch.cat((torch.arange(audio_start,device=device), top_attention_rank_index, torch.arange(audio_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions)
                    # FASTV needs previous-layer attention at idx==M.
                    # Enable attention capture at idx==M-1 for seq_length>1.
                    if M and idx==M-1 and seq_length>1:
                        output_attentions=True
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,
                 )
                elif K and (random==True):
                    ratio = self.config.image_prune_ratio
                    retain_token_num = None
                    FASTV_image_token_length = self.config.image_token_num if self.config.image_token_num else None
                    image_start = self.config.image_token_start if self.config.image_token_start else None
                    image_end = image_start + FASTV_image_token_length
                    if idx<K:
                        casual_mask=attention_mask
                    elif idx == K and seq_length > 1:
                        device = hidden_states.device
                        image_indices = torch.arange(image_start, image_end, device=device)
                        perm = torch.randperm(FASTV_image_token_length, device=device)
                        num_tokens_to_keep = max(1, int(FASTV_image_token_length * (1-ratio)))
                        selected_image_indices = image_indices[perm[:num_tokens_to_keep]]
                        keep_indexs = torch.cat((torch.arange(image_start,device=device),selected_image_indices, torch.arange(image_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions
                                    )
                    if idx==K-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                 )
                elif M and (random==True) and (frame==False):
                    ratio = self.config.audio_prune_ratio
                    retain_token_num = None
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    audio_end = audio_start + FASTV_audio_token_length
                    if idx<M:
                        casual_mask=attention_mask
                    elif idx == M and seq_length > 1:
                        device = hidden_states.device
                        audio_indices = torch.arange(audio_start, audio_end, device=device)
                        perm = torch.randperm(FASTV_audio_token_length, device=device)
                        num_tokens_to_keep = max(1, int(FASTV_audio_token_length * (1-ratio)))
                        selected_audio_indices = audio_indices[perm[:num_tokens_to_keep]]
                        keep_indexs = torch.cat((torch.arange(audio_start,device=device),selected_audio_indices, torch.arange(audio_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions
                                    )
                    if idx==M-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,   
                 )
                elif M and (frame==True) and (random==False):
                    ratio = self.config.audio_prune_ratio
                    retain_token_num = None
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    audio_end = audio_start + FASTV_audio_token_length
                    if idx<M:
                        casual_mask=attention_mask
                    elif idx == M and seq_length > 1:
                        device = hidden_states.device
                        audio_indices = torch.arange(audio_start, audio_end, device=device)
                        
                        if ratio is not None:
                            num_tokens_to_keep = max(1, int(FASTV_audio_token_length * (1 - ratio)))
                            
                            if num_tokens_to_keep >= FASTV_audio_token_length:
                                selected_audio_indices = audio_indices
                            else:
                                step = FASTV_audio_token_length / num_tokens_to_keep
                                selected_indices = []
                                for i in range(num_tokens_to_keep):
                                    idx_to_select = int(i * step)
                                    if idx_to_select < FASTV_audio_token_length:
                                        selected_indices.append(idx_to_select)
                                
                                selected_mask = torch.zeros(FASTV_audio_token_length, dtype=torch.bool, device=device)
                                selected_mask[selected_indices] = True
                                selected_audio_indices = audio_indices[selected_mask]
                        else:
                            if retain_token_num is not None:
                                num_tokens_to_keep = min(retain_token_num, FASTV_audio_token_length)
                                step = FASTV_audio_token_length / num_tokens_to_keep
                                selected_indices = []
                                for i in range(num_tokens_to_keep):
                                    idx_to_select = int(i * step)
                                    if idx_to_select < FASTV_audio_token_length:
                                        selected_indices.append(idx_to_select)
                                
                                selected_mask = torch.zeros(FASTV_audio_token_length, dtype=torch.bool, device=device)
                                selected_mask[selected_indices] = True
                                selected_audio_indices = audio_indices[selected_mask]
                            else:
                                selected_audio_indices = audio_indices
                        
                        keep_indexs = torch.cat((torch.arange(audio_start,device=device), selected_audio_indices, torch.arange(audio_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]  
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions
                                    )
                    if idx==M-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,
                 )
                # ============================================================
                # TopK-Frame Mode: Hybrid of Uniform Sampling + Attention Selection
                # 该方法结合了 frame（均匀采样）和 fastv（注意力选择）的优点：
                # 1. 首先按 oversample_ratio 均匀采样生成候选池
                # 2. 然后根据 attention score 从候选池中选择 TopK 保留
                # 这样既保证了时间轴的覆盖性，又优先保留高信息量的 token
                # ============================================================
                elif M and topk_frame and (not random) and (not frame):
                    ratio = self.config.audio_prune_ratio
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    
                    # Safety check: skip if audio token info is missing
                    if audio_start is None or FASTV_audio_token_length is None or FASTV_audio_token_length <= 0:
                        output_attentions = False
                        layer_outputs = decoder_layer(
                            hidden_states,
                            attention_mask=causal_mask,
                            position_ids=position_ids,
                            past_key_value=past_key_values,
                            output_attentions=output_attentions,
                            use_cache=use_cache,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                        )
                    else:
                        audio_end = audio_start + FASTV_audio_token_length
                        
                        # Validate audio token range
                        if audio_end > seq_length:
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        elif idx < M:
                            # 在 M-1 层需要输出 attention 用于后续选择
                            if idx == M - 1 and seq_length > 1:
                                output_attentions = True
                            else:
                                output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        elif idx == M and seq_length > 1:
                            # TopK-Frame 核心逻辑
                            device = hidden_states.device
                            
                            # 计算最终保留的 token 数量
                            final_num_to_keep = max(1, int(FASTV_audio_token_length * (1 - ratio)))
                            
                            # Step 1: Uniform Sampling - 生成候选池
                            # 候选池大小 = 最终保留数量 * oversample_ratio
                            candidate_pool_size = min(
                                FASTV_audio_token_length, 
                                max(final_num_to_keep, int(final_num_to_keep * topk_frame_oversample_ratio))
                            )
                            
                            # 均匀选取候选点
                            if candidate_pool_size >= FASTV_audio_token_length:
                                # 如果候选池>=总长度，直接使用所有 token 作为候选
                                candidate_local_indices = torch.arange(FASTV_audio_token_length, device=device)
                            else:
                                # 均匀采样生成候选点
                                step = FASTV_audio_token_length / candidate_pool_size
                                candidate_local_indices = torch.tensor(
                                    [int(i * step) for i in range(candidate_pool_size) if int(i * step) < FASTV_audio_token_length],
                                    device=device,
                                    dtype=torch.long
                                )
                            
                            # Step 2: Attention Selection - 获取候选点的注意力分数
                            last_attention = layer_outputs[1]
                            
                            if last_attention is None:
                                # 如果没有 attention，退化为纯 frame 方法
                                # 直接从候选池中均匀选取最终数量
                                if len(candidate_local_indices) > final_num_to_keep:
                                    uniform_step = len(candidate_local_indices) / final_num_to_keep
                                    final_local_indices = candidate_local_indices[
                                        torch.tensor([int(i * uniform_step) for i in range(final_num_to_keep)], device=device)
                                    ]
                                else:
                                    final_local_indices = candidate_local_indices
                            else:
                                # 计算每个候选 token 的注意力分数
                                last_layer_attention_avg = torch.mean(last_attention, dim=1)[0]
                                last_layer_attention_avg_last_tok = last_layer_attention_avg[-1]
                                
                                # 获取候选 token 的注意力分数
                                candidate_global_indices = candidate_local_indices + audio_start
                                candidate_attention_scores = last_layer_attention_avg_last_tok[candidate_global_indices]
                                
                                # 可选: 应用 SSS 平滑以保持时间连续性
                                if topk_frame_use_sss and len(candidate_attention_scores) > 3:
                                    candidate_attention_scores = spectral_score_smoothing(
                                        candidate_attention_scores,
                                        alpha=topk_frame_sss_alpha,
                                        energy_threshold=sss_energy_threshold,
                                    )
                                
                                # Step 3: TopK Retention - 从候选池中选择 TopK
                                actual_topk = min(final_num_to_keep, len(candidate_local_indices))
                                topk_in_candidates = candidate_attention_scores.topk(actual_topk).indices
                                final_local_indices = candidate_local_indices[topk_in_candidates]
                            
                            # 转换为全局索引
                            selected_audio_indices = final_local_indices + audio_start
                            
                            # 构建保留索引
                            keep_indexs = torch.cat((
                                torch.arange(audio_start, device=device),
                                selected_audio_indices,
                                torch.arange(audio_end, seq_length, device=device)
                            ))
                            keep_indexs = keep_indexs.sort().values
                            
                            cache_position = cache_position[keep_indexs]
                            hidden_states = hidden_states[:, keep_indexs, :]
                            position_ids = position_ids[:, :, keep_indexs]
                            position_embeddings = self.rotary_emb(hidden_states, position_ids)
                            causal_mask = self._update_causal_mask(
                                None, hidden_states, cache_position, None, False
                            )
                            
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        else:
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                # ============================================================
                # End TopK-Frame Mode
                # ============================================================
                # ============================================================
                # Window-TopK Mode: Uniform Windows + Per-Window Attention Selection
                # 将音频序列均匀分成 n 个 window，在每个 window 内部选择注意力最高的 token
                # 这样保证每个时间段都有代表，同时优先保留高信息量的 token
                # ============================================================
                elif M and window_topk and (not random) and (not frame):
                    ratio = self.config.audio_prune_ratio
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    
                    # Safety check: skip if audio token info is missing
                    if audio_start is None or FASTV_audio_token_length is None or FASTV_audio_token_length <= 0:
                        output_attentions = False
                        layer_outputs = decoder_layer(
                            hidden_states,
                            attention_mask=causal_mask,
                            position_ids=position_ids,
                            past_key_value=past_key_values,
                            output_attentions=output_attentions,
                            use_cache=use_cache,
                            cache_position=cache_position,
                            position_embeddings=position_embeddings,
                        )
                    else:
                        audio_end = audio_start + FASTV_audio_token_length
                        
                        # Validate audio token range
                        if audio_end > seq_length:
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        elif idx < M:
                            # 在 M-1 层需要输出 attention 用于后续选择
                            if idx == M - 1 and seq_length > 1:
                                output_attentions = True
                            else:
                                output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        elif idx == M and seq_length > 1:
                            # Window-TopK 核心逻辑
                            device = hidden_states.device
                            
                            # 计算总共需要保留的 token 数量
                            total_tokens_to_keep = max(1, int(FASTV_audio_token_length * (1 - ratio)))
                            
                            # 确定 window 数量
                            if window_topk_num_windows is not None and window_topk_num_windows > 0:
                                num_windows = min(window_topk_num_windows, FASTV_audio_token_length)
                            else:
                                # 自动设置: window 数量 = 保留的 token 数量 (每个 window 至少保留1个)
                                num_windows = min(total_tokens_to_keep, FASTV_audio_token_length)
                            
                            num_windows = max(1, num_windows)
                            
                            # 计算每个 window 的大小和需要保留的 token 数
                            window_size = FASTV_audio_token_length // num_windows
                            remainder = FASTV_audio_token_length % num_windows
                            
                            # 每个 window 保留的 token 数（尽量均匀分配）
                            base_tokens_per_window = total_tokens_to_keep // num_windows
                            extra_tokens = total_tokens_to_keep % num_windows
                            
                            # 获取 attention 分数
                            last_attention = layer_outputs[1]
                            
                            selected_indices = []
                            
                            if last_attention is None:
                                # 如果没有 attention，每个 window 均匀选择
                                current_pos = 0
                                for w in range(num_windows):
                                    # 当前 window 的大小（前 remainder 个 window 多分配1个token）
                                    w_size = window_size + (1 if w < remainder else 0)
                                    w_start = current_pos
                                    w_end = current_pos + w_size
                                    
                                    # 当前 window 需要保留的数量
                                    tokens_to_keep = base_tokens_per_window + (1 if w < extra_tokens else 0)
                                    tokens_to_keep = max(window_topk_min_tokens_per_window, min(tokens_to_keep, w_size))
                                    
                                    # 均匀选择
                                    if tokens_to_keep >= w_size:
                                        indices = list(range(w_start, w_end))
                                    else:
                                        step = w_size / tokens_to_keep
                                        indices = [w_start + int(i * step) for i in range(tokens_to_keep)]
                                    
                                    selected_indices.extend(indices)
                                    current_pos = w_end
                            else:
                                # 使用 attention 在每个 window 内选择 TopK
                                last_layer_attention_avg = torch.mean(last_attention, dim=1)[0]
                                last_layer_attention_avg_last_tok = last_layer_attention_avg[-1]
                                audio_attention_scores = last_layer_attention_avg_last_tok[audio_start:audio_end]
                                
                                current_pos = 0
                                for w in range(num_windows):
                                    # 当前 window 的大小
                                    w_size = window_size + (1 if w < remainder else 0)
                                    w_start = current_pos
                                    w_end = current_pos + w_size
                                    
                                    # 当前 window 需要保留的数量
                                    tokens_to_keep = base_tokens_per_window + (1 if w < extra_tokens else 0)
                                    tokens_to_keep = max(window_topk_min_tokens_per_window, min(tokens_to_keep, w_size))
                                    
                                    # 获取当前 window 的 attention 分数
                                    window_scores = audio_attention_scores[w_start:w_end]
                                    
                                    # 选择 TopK
                                    if tokens_to_keep >= w_size:
                                        # 保留整个 window
                                        local_indices = torch.arange(w_size, device=device)
                                    else:
                                        # 选择 attention 最高的
                                        topk_indices = window_scores.topk(tokens_to_keep).indices
                                        local_indices = topk_indices
                                    
                                    # 转换为全局索引（相对于音频开始）
                                    global_indices = local_indices + w_start
                                    selected_indices.extend(global_indices.tolist())
                                    
                                    current_pos = w_end
                            
                            # 转换为 tensor 并加上 audio_start 偏移
                            selected_audio_indices = torch.tensor(selected_indices, device=device, dtype=torch.long) + audio_start
                            
                            # 构建保留索引
                            keep_indexs = torch.cat((
                                torch.arange(audio_start, device=device),
                                selected_audio_indices,
                                torch.arange(audio_end, seq_length, device=device)
                            ))
                            keep_indexs = keep_indexs.sort().values
                            
                            cache_position = cache_position[keep_indexs]
                            hidden_states = hidden_states[:, keep_indexs, :]
                            position_ids = position_ids[:, :, keep_indexs]
                            position_embeddings = self.rotary_emb(hidden_states, position_ids)
                            causal_mask = self._update_causal_mask(
                                None, hidden_states, cache_position, None, False
                            )
                            
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                        else:
                            output_attentions = False
                            layer_outputs = decoder_layer(
                                hidden_states,
                                attention_mask=causal_mask,
                                position_ids=position_ids,
                                past_key_value=past_key_values,
                                output_attentions=output_attentions,
                                use_cache=use_cache,
                                cache_position=cache_position,
                                position_embeddings=position_embeddings,
                            )
                # ============================================================
                # End Window-TopK Mode
                # ============================================================
                else:
                    causal_mask=attention_mask
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,
                 )


                if K and idx == K - 1 and seq_length > 1 :
                     self.last_attention = layer_outputs[1]
                if M and idx== M - 1 and seq_length > 1:
                     self.last_attention = layer_outputs[1]
            hidden_states = layer_outputs[0]
            output_attentions=False

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool = False,
    ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and past_key_values is not None:
                is_padding_right = attention_mask[:, -1].sum().item() != input_tensor.size()[0]
                if is_padding_right:
                    raise ValueError(
                        "You are attempting to perform batched generation with padding_side='right'"
                        " this may lead to unexpected behaviour for Flash Attention version of Qwen25OmniThinkerText. Make sure to "
                        " call `tokenizer.padding_side  = 'left'` before tokenizing the input. "
                    )
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, StaticCache)
        using_sliding_window_cache = isinstance(past_key_values, SlidingWindowCache)

        if (
            self.config._attn_implementation == "sdpa"
            and not (using_static_cache or using_sliding_window_cache)
            and not output_attentions
        ):
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                sliding_window=self.config.sliding_window,
                is_training=self.training,
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        if using_sliding_window_cache or using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
            config=self.config,
            past_key_values=past_key_values,
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu", "npu"]
            and not output_attentions
        ):

            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask

    @staticmethod
    def _prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        device: torch.device,
        cache_position: torch.Tensor,
        batch_size: int,
        config: Qwen2_5OmniConfig,
        past_key_values: Cache,
    ):
        if attention_mask is not None and attention_mask.dim() == 4:
            causal_mask = attention_mask
        else:
            min_dtype = torch.finfo(dtype).min
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device
            )
            diagonal_attend_mask = torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
            if config.get_text_config().sliding_window is not None:
                if not isinstance(past_key_values, SlidingWindowCache) or sequence_length > target_length:
                    sliding_attend_mask = torch.arange(target_length, device=device) <= (
                        cache_position.reshape(-1, 1) - config.get_text_config().sliding_window
                    )
                    diagonal_attend_mask.bitwise_or_(sliding_attend_mask)
            causal_mask *= diagonal_attend_mask
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                causal_mask = causal_mask.clone()
                if attention_mask.shape[-1] > target_length:
                    attention_mask = attention_mask[:, :target_length]
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(
                    causal_mask.device
                )
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )
        return causal_mask


QWEN2_5OMNITHINKER_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        input_features (`torch.FloatTensor` of shape `(batch_size, feature_size, feature_sequence_length)`):
            Float values mel features extracted from the raw speech waveform. Raw speech waveform can be obtained by
            loading a `.flac` or `.wav` audio file into an array of type `List[float]` or a `numpy.ndarray`, *e.g.* via
            the soundfile library (`pip install soundfile`). To prepare the array into `input_features`, the
            [`AutoFeatureExtractor`] should be used for extracting the mel features, padding and conversion into a
            tensor of type `torch.FloatTensor`. See [`~WhisperFeatureExtractor.__call__`]
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size), *optional*):
            The tensors corresponding to the input images. Pixel values can be obtained using
            [`AutoImageProcessor`]. See [`SiglipImageProcessor.__call__`] for details ([]`NewTaskModelProcessor`] uses
            [`SiglipImageProcessor`] for processing images).
        pixel_values_videos(`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size), *optional*):
            The tensors corresponding to the input videos. Pixel values can be obtained using
            [`AutoImageProcessor`]. See [`SiglipImageProcessor.__call__`] for details ([]`NewTaskModelProcessor`] uses
            [`SiglipImageProcessor`] for processing videos).
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `decoder_input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.
        feature_attention_mask (`torch.Tensor` of shape `(batch_size, feature_sequence_length)`, *optional*):
            Mask to avoid performing attention on padding feature indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.
        audio_feature_lengths (`torch.LongTensor` of shape `(num_audios)`, *optional*):
            The length of feature shape of each audio in LLM.
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.n_positions - 1]`. [What are position IDs?](../glossary#position-ids)
        past_key_values (`list(torch.FloatTensor)`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`) and 2 additional tensors of shape
            `(batch_size, num_heads, encoder_sequence_length, embed_size_per_head)`.

            Contains pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used (see `past_key_values` input) to speed up sequential decoding.

            If `past_key_values` are used, the user can optionally input only the last `decoder_input_ids` (those that
            don't have their past key value states given to this model) of shape `(batch_size, 1)` instead of all
            `decoder_input_ids` of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
"""


@add_start_docstrings(
    """The Qwen2.5OmniThinker model which consists of a audio backbone and a language model.""",
    QWEN2_5OMNI_START_DOCSTRING.format(config_class="Qwen2_5OmniThinkerConfig"),
)
class Qwen2_5OmniThinkerForConditionalGeneration(Qwen2_5OmniPreTrainedModelForConditionalGeneration, GenerationMixin):
    config_class = Qwen2_5OmniThinkerConfig
    base_model_prefix = "thinker"
    _no_split_modules = ["Qwen2_5OmniAudioEncoder", "Qwen2_5OmniVisionEncoder"]

    def __init__(self, config: Qwen2_5OmniThinkerConfig):
        super().__init__(config)
        self.audio_tower = Qwen2_5OmniAudioEncoder._from_config(
            config.audio_config, attn_implementation=config._attn_implementation
        )

        self.visual = Qwen2_5OmniVisionEncoder._from_config(
            config.vision_config, attn_implementation=config._attn_implementation
        )

        self.vocab_size = config.text_config.vocab_size
        self.model = Qwen2_5OmniThinkerTextModel._from_config(
            config.text_config, attn_implementation=config._attn_implementation
        )
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.pad_token_id = self.config.pad_token_id if self.config.pad_token_id is not None else -1
        self.spatial_merge_size = config.vision_config.spatial_merge_size
        self.rope_deltas = None
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    @add_start_docstrings_to_model_forward(QWEN2_5OMNITHINKER_INPUTS_DOCSTRING)
    @replace_return_docstrings(
        output_type=Qwen2_5OmniThinkerCausalLMOutputWithPast, config_class="Qwen2_5OmniThinkerConfig"
    )
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_features: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        feature_attention_mask: Optional[torch.Tensor] = None,
        audio_feature_lengths: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        use_audio_in_video: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        video_second_per_grid: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, Qwen2_5OmniThinkerCausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from io import BytesIO
        >>> from urllib.request import urlopen
        >>> import librosa
        >>> from qwen_vl_utils import process_vision_info
        >>> from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        >>> thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-Omni-7B")
        >>> processor = Qwen2_5OmniProcessor.from_pretrained("Qwen/Qwen2.5-Omni-7B")

        >>> conversations = [
        >>>         {'role': 'system', 'content': 'You are a helpful voice chat bot, and please respond to me in a casual conversation manner using random voice.'},
        >>>         {"role": "user", "content": [
        >>>             {"type": "image", "image_url": "https://www.ilankelman.org/stopsigns/australia.jpg"},
        >>>             {"type": "audio", "audio_url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/glass-breaking-151256.mp3"},
        >>>         ]},
        >>> ]

        >>> text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        >>> audios = [ librosa.load(BytesIO(urlopen( conversations[1]['content'][1]['audio_url'] ).read()), sr=self.processor.feature_extractor.sampling_rate) ]
        >>> images, videos = process_vision_info(conversations)
        >>> inputs = processor(text=text, audios=audios, images=images, videos=videos, return_tensors="pt", padding=True)

        >>> # Generate
        >>> inputs['use_audio_in_video'] = `True` or `False`
        >>> generation = thinker.generate(**inputs, max_new_tokens=2048)
        >>> generate_ids = generation[:, inputs.input_ids.size(1):]

        >>> response = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        ```"""

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if feature_attention_mask is not None:
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            input_features = input_features.permute(0, 2, 1)[feature_attention_mask.bool()].permute(1, 0)
        else:
            audio_feature_lengths = None
        if attention_mask is not None and position_ids is None:
            if (
                cache_position is None
                or (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
            ):
                delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask,
                    use_audio_in_video,
                    audio_feature_lengths,
                    video_second_per_grid,
                )
                rope_deltas = rope_deltas - delta0
                self.rope_deltas = rope_deltas
            else:
                batch_size, seq_length = input_ids.shape
                delta = cache_position[0] + self.rope_deltas if cache_position is not None else 0
                position_ids = torch.arange(seq_length, device=input_ids.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if input_ids is not None and input_ids.shape[1] != 1:
            if input_features is not None:
                audio_feat_lengths, audio_output_lengths = self.audio_tower._get_feat_extract_output_lengths(
                    audio_feature_lengths if audio_feature_lengths is not None else feature_attention_mask.sum(-1)
                )
                feature_lens = (
                    audio_feature_lengths if audio_feature_lengths is not None else feature_attention_mask.sum(-1)
                )
                audio_outputs = self.audio_tower(
                    input_features,
                    feature_lens=feature_lens,
                    aftercnn_lens=audio_feat_lengths,
                )
                audio_features = audio_outputs.last_hidden_state
                if audio_features.shape[0] != sum(audio_output_lengths.tolist()):
                    raise ValueError("length of audio_features should match audio_output_lengths")
                audio_mask = (
                    (input_ids == self.config.audio_token_index)
                    .unsqueeze(-1)
                    .expand_as(inputs_embeds)
                    .to(inputs_embeds.device)
                )
                audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

            if pixel_values is not None:
                pixel_values = pixel_values.type(self.visual.dtype)
                image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
                image_mask = (
                    (input_ids == self.config.image_token_index)
                    .unsqueeze(-1)
                    .expand_as(inputs_embeds)
                    .to(inputs_embeds.device)
                )
                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            if pixel_values_videos is not None:
                pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                video_mask = (
                    (input_ids == self.config.video_token_index)
                    .unsqueeze(-1)
                    .expand_as(inputs_embeds)
                    .to(inputs_embeds.device)
                )
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)

        if not return_dict:
            output = (logits,) + outputs
            return (loss,) + output if loss is not None else output

        return Qwen2_5OmniThinkerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        input_features=None,
        feature_attention_mask=None,
        use_audio_in_video=False,
        video_second_per_grid=None,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            use_audio_in_video=use_audio_in_video,
            video_second_per_grid=video_second_per_grid,
            **kwargs,
        )

        model_inputs["position_ids"] = None

        if cache_position[0] != 0:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None

        return model_inputs



@dataclass
class Qwen2_5OmniTalkerCausalLMOutputWithPast(ModelOutput):
    """
    Base class for Qwen2.5OmniThinker causal language model (or autoregressive) outputs.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Language modeling loss (for next-token prediction).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
            `(batch_size, num_heads, sequence_length, embed_size_per_head)`)

            Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
            `past_key_values` input) to speed up sequential decoding.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.
        rope_deltas (`torch.LongTensor`, *optional*):
            RoPE delta values for position encoding.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[List[torch.FloatTensor]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None
    thinker_reply_part: torch.FloatTensor = None


@add_start_docstrings(
    "The bare Qwen2.5OmniTalker Model outputting raw hidden-states without any specific head on top.",
    QWEN2_5OMNI_START_DOCSTRING.format(config_class="Qwen2_5OmniTalkerConfig"),
)
class Qwen2_5OmniTalkerModel(Qwen2_5OmniPreTrainedModel):
    config_class = Qwen2_5OmniTalkerConfig
    _no_split_modules = ["Qwen2_5OmniTalkerDecoderLayer"]

    def __init__(self, config: Qwen2_5OmniTalkerConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.embedding_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2_5OmniDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._attn_implementation = config._attn_implementation
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2_5OmniRotaryEmbedding(config=config)

        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.dim() == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )

        hidden_states = inputs_embeds

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None
        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                )
            else:
                if K and (random==False):
                    ratio = self.config.image_prune_ratio
                    retain_token_num = None
                    FASTV_image_token_length = self.config.image_token_num if self.config.image_token_num else None
                    image_start = self.config.image_token_start if self.config.image_token_start else None
                    image_end = image_start + FASTV_image_token_length
                    if idx<K:
                        casual_mask=attention_mask
                    elif idx == K and seq_length > 1:
                        device = hidden_states.device
                        last_attention=layer_outputs[1]
                        last_layer_attention_avg = torch.mean(last_attention, dim=1)[0]
                        last_layer_attention_avg_last_tok = last_layer_attention_avg[-1]
                        last_layer_attention_avg_last_tok_image=last_layer_attention_avg_last_tok[image_start:image_end]

                        if ratio is not None:
                            top_attention_rank_index = last_layer_attention_avg_last_tok_image.topk(int(FASTV_image_token_length * (1 - ratio))).indices + image_start
                        else:
                            top_attention_rank_index = last_layer_attention_avg_last_tok_image.topk(retain_token_num).indices + image_start

                        keep_indexs = torch.cat((torch.arange(image_start,device=device), top_attention_rank_index, torch.arange(image_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions
                                    )
                    if idx==K-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings = position_embeddings,
                 )
                elif M and (random==False) and (frame==False):
                    ratio = self.config.audio_prune_ratio
                    retain_token_num = None
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    audio_end = audio_start + FASTV_audio_token_length
                    if idx<M:
                        casual_mask=attention_mask
                    elif idx == M and seq_length > 1:
                        device = hidden_states.device
                        last_attention=layer_outputs[1]
                        last_layer_attention_avg = torch.mean(last_attention, dim=1)[0]
                        last_layer_attention_avg_last_tok = last_layer_attention_avg[-1]
                        last_layer_attention_avg_last_tok_audio=last_layer_attention_avg_last_tok[audio_start:audio_end]

                        if ratio is not None:
                            top_attention_rank_index = last_layer_attention_avg_last_tok_audio.topk(int(FASTV_audio_token_length * (1 - ratio))).indices + audio_start
                        else:
                            top_attention_rank_index = last_layer_attention_avg_last_tok_audio.topk(retain_token_num).indices + audio_start

                        keep_indexs = torch.cat((torch.arange(audio_start,device=device), top_attention_rank_index, torch.arange(audio_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions)
                    if M and idx==M-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,
                 )
                elif K and (random==True):
                    ratio = self.config.image_prune_ratio
                    retain_token_num = None
                    FASTV_image_token_length = self.config.image_token_num if self.config.image_token_num else None
                    image_start = self.config.image_token_start if self.config.image_token_start else None
                    image_end = image_start + FASTV_image_token_length
                    if idx<K:
                        casual_mask=attention_mask
                    elif idx == K and seq_length > 1:
                        device = hidden_states.device
                        image_indices = torch.arange(image_start, image_end, device=device)
                        perm = torch.randperm(FASTV_image_token_length, device=device)
                        num_tokens_to_keep = max(1, int(FASTV_image_token_length * (1-ratio)))
                        selected_image_indices = image_indices[perm[:num_tokens_to_keep]]
                        keep_indexs = torch.cat((torch.arange(image_start,device=device),selected_image_indices, torch.arange(image_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions
                                    )
                    if idx==K-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,
                 )
                elif M and (random==True) and (frame==False):
                    ratio = self.config.audio_prune_ratio
                    retain_token_num = None
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    audio_end = audio_start + FASTV_audio_token_length
                    if idx<M:
                        casual_mask=attention_mask
                    elif idx == M and seq_length > 1:
                        device = hidden_states.device
                        audio_indices = torch.arange(audio_start, audio_end, device=device)
                        perm = torch.randperm(FASTV_audio_token_length, device=device)
                        num_tokens_to_keep = max(1, int(FASTV_audio_token_length * (1-ratio)))
                        selected_audio_indices = audio_indices[perm[:num_tokens_to_keep]]
                        keep_indexs = torch.cat((torch.arange(audio_start,device=device),selected_audio_indices, torch.arange(audio_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values

                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]   
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions
                                    )
                    if idx==M-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,
                 )
                elif M and (frame==True) and (random==False):
                    ratio = self.config.audio_prune_ratio
                    retain_token_num = None
                    FASTV_audio_token_length = self.config.audio_token_num if self.config.audio_token_num else None
                    audio_start = self.config.audio_token_start if self.config.audio_token_start else None
                    audio_end = audio_start + FASTV_audio_token_length
                    if idx<M:
                        casual_mask=attention_mask
                    elif idx == M and seq_length > 1:
                        device = hidden_states.device
                        audio_indices = torch.arange(audio_start, audio_end, device=device)
                        
                        if ratio is not None:
                            num_tokens_to_keep = max(1, int(FASTV_audio_token_length * (1 - ratio)))
                            
                            if num_tokens_to_keep >= FASTV_audio_token_length:
                                selected_audio_indices = audio_indices
                            else:
                                step = FASTV_audio_token_length / num_tokens_to_keep
                                selected_indices = []
                                for i in range(num_tokens_to_keep):
                                    idx_to_select = int(i * step)
                                    if idx_to_select < FASTV_audio_token_length:
                                        selected_indices.append(idx_to_select)
                                
                                selected_mask = torch.zeros(FASTV_audio_token_length, dtype=torch.bool, device=device)
                                selected_mask[selected_indices] = True
                                selected_audio_indices = audio_indices[selected_mask]
                        else:
                            if retain_token_num is not None:
                                num_tokens_to_keep = min(retain_token_num, FASTV_audio_token_length)
                                step = FASTV_audio_token_length / num_tokens_to_keep
                                selected_indices = []
                                for i in range(num_tokens_to_keep):
                                    idx_to_select = int(i * step)
                                    if idx_to_select < FASTV_audio_token_length:
                                        selected_indices.append(idx_to_select)
                                
                                selected_mask = torch.zeros(FASTV_audio_token_length, dtype=torch.bool, device=device)
                                selected_mask[selected_indices] = True
                                selected_audio_indices = audio_indices[selected_mask]
                            else:
                                selected_audio_indices = audio_indices
                        
                        keep_indexs = torch.cat((torch.arange(audio_start,device=device), selected_audio_indices, torch.arange(audio_end,seq_length,device=device)))
                        keep_indexs = keep_indexs.sort().values
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        cache_position = cache_position[keep_indexs]

                        hidden_states = hidden_states[:,keep_indexs,:]
                        position_ids = position_ids[:, :, keep_indexs]
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)
                        causal_mask = self._update_causal_mask(
                                        None, hidden_states, cache_position, None, output_attentions
                                    )
                    if idx==M-1 and seq_length>1:
                        output_attentions=False
                    else:
                        output_attentions=False
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,
                 )
                else:
                    causal_mask=attention_mask
                    layer_outputs = decoder_layer(
                     hidden_states,
                     attention_mask=causal_mask,
                     position_ids=position_ids,
                     past_key_value=past_key_values,
                     output_attentions=output_attentions,
                     use_cache=use_cache,
                     cache_position=cache_position,
                     position_embeddings=position_embeddings,
                 )


                if K and idx == K - 1 and seq_length > 1 :
                     self.last_attention = layer_outputs[1]
                if M and idx== M - 1 and seq_length > 1:
                     self.last_attention = layer_outputs[1]
            hidden_states = layer_outputs[0]
            output_attentions=False

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool = False,
    ):
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and past_key_values is not None:
                is_padding_right = attention_mask[:, -1].sum().item() != input_tensor.size()[0]
                if is_padding_right:
                    raise ValueError(
                        "You are attempting to perform batched generation with padding_side='right'"
                        " this may lead to unexpected behaviour for Flash Attention version of Qwen25OmniTalker. Make sure to "
                        " call `tokenizer.padding_side  = 'left'` before tokenizing the input. "
                    )
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, StaticCache)
        using_sliding_window_cache = isinstance(past_key_values, SlidingWindowCache)

        if (
            self.config._attn_implementation == "sdpa"
            and not (using_static_cache or using_sliding_window_cache)
            and not output_attentions
        ):
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                sliding_window=self.config.sliding_window,
                is_training=self.training,
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        min_dtype = torch.finfo(dtype).min
        sequence_length = input_tensor.shape[1]
        if using_sliding_window_cache or using_static_cache:
            target_length = past_key_values.get_max_cache_shape()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )

        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
            config=self.config,
            past_key_values=past_key_values,
        )

        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type in ["cuda", "xpu", "npu"]
            and not output_attentions
        ):
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)

        return causal_mask

    @staticmethod
    def _prepare_4d_causal_attention_mask_with_cache_position(
        attention_mask: torch.Tensor,
        sequence_length: int,
        target_length: int,
        dtype: torch.dtype,
        device: torch.device,
        cache_position: torch.Tensor,
        batch_size: int,
        config: Qwen2_5OmniConfig,
        past_key_values: Cache,
    ):
        if attention_mask is not None and attention_mask.dim() == 4:
            causal_mask = attention_mask
        else:
            min_dtype = torch.finfo(dtype).min
            causal_mask = torch.full(
                (sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device
            )
            diagonal_attend_mask = torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
            if config.get_text_config().sliding_window is not None:
                if not isinstance(past_key_values, SlidingWindowCache) or sequence_length > target_length:
                    sliding_attend_mask = torch.arange(target_length, device=device) <= (
                        cache_position.reshape(-1, 1) - config.get_text_config().sliding_window
                    )
                    diagonal_attend_mask.bitwise_or_(sliding_attend_mask)
            causal_mask *= diagonal_attend_mask
            causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
            if attention_mask is not None:
                causal_mask = causal_mask.clone()
                if attention_mask.shape[-1] > target_length:
                    attention_mask = attention_mask[:, :target_length]
                mask_length = attention_mask.shape[-1]
                padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :].to(
                    causal_mask.device
                )
                padding_mask = padding_mask == 0
                causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                    padding_mask, min_dtype
                )
        return causal_mask


class Qwen2_5OmniTalkerForConditionalGeneration(Qwen2_5OmniPreTrainedModelForConditionalGeneration, GenerationMixin):
    config_class = Qwen2_5OmniTalkerConfig
    base_model_prefix = "talker"

    def __init__(self, config: Qwen2_5OmniTalkerConfig):
        super().__init__(config)

        self.thinker_to_talker_proj = nn.Linear(config.embedding_size, config.hidden_size)

        self.model = Qwen2_5OmniTalkerModel(config)
        self.codebook_size = config.vocab_size
        self.codec_head = nn.Linear(config.hidden_size, self.codebook_size, bias=False)

        self.codec_bos_token = config.tts_codec_start_token_id
        self.codec_eos_token = config.tts_codec_end_token_id
        self.codec_pad_token = config.tts_codec_pad_token_id
        self.codec_mask_token = config.tts_codec_mask_token_id

        self.text_bos_token = config.tts_text_start_token_id
        self.text_eos_token = config.tts_text_end_token_id
        self.text_pad_token = config.tts_text_pad_token_id

        self.spatial_merge_size = self.config.spatial_merge_size
        self.rope_deltas = None

        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    @add_start_docstrings_to_model_forward(QWEN2_5OMNITHINKER_INPUTS_DOCSTRING)
    @replace_return_docstrings(
        output_type=Qwen2_5OmniTalkerCausalLMOutputWithPast, config_class="Qwen2_5OmniTalkerConfig"
    )
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        thinker_reply_part: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        input_text_ids: Optional[torch.LongTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        use_audio_in_video: Optional[bool] = None,
        audio_feature_lengths: Optional[torch.LongTensor] = None,
        video_second_per_grid: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, Qwen2_5OmniTalkerCausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from io import BytesIO
        >>> from urllib.request import urlopen
        >>> import librosa
        >>> from transformers import AutoProcessor, Qwen2_5OmniTalkerForConditionalGeneration

        >>> model = Qwen2_5OmniTalkerForConditionalGeneration.from_pretrained("Qwen/Qwen2-Audio-7B")
        >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen2-Audio-7B")

        >>> prompt = "<|audio_bos|><|AUDIO|><|audio_eos|>Generate the caption in English:"
        >>> url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/glass-breaking-151256.mp3"
        >>> audio, _ = librosa.load(BytesIO(urlopen(url).read()), sr=self.processor.feature_extractor.sampling_rate)

        >>> inputs = processor(text=prompt, audios=audio, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(**inputs, max_length=30)
        >>> processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Generate the caption in English: Glass is breaking."
        ```"""

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if attention_mask is not None and position_ids is None:
            if (
                cache_position is None
                or (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
            ):
                position_ids, rope_deltas = self.get_rope_index(
                    input_text_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask,
                    use_audio_in_video,
                    audio_feature_lengths,
                    video_second_per_grid,
                )

                inputs_embeds[:, -1, :] += self.get_input_embeddings()(
                    torch.tensor([self.codec_bos_token], dtype=torch.long, device=inputs_embeds.device)
                )
                inputs_embeds[:, -2, :] += self.get_input_embeddings()(
                    torch.tensor([self.codec_pad_token], dtype=torch.long, device=inputs_embeds.device)
                )
                self.rope_deltas = rope_deltas

            else:
                batch_size, seq_length = input_ids.shape
                delta = cache_position[0] + self.rope_deltas if cache_position is not None else 0
                position_ids = torch.arange(seq_length, device=input_ids.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        if inputs_embeds is None:
            codec_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds = codec_embeds + thinker_reply_part[:, :1, :]
            if thinker_reply_part.shape[1] > 1:
                thinker_reply_part = thinker_reply_part[:, 1:, :]

        talker_lm_input = self.thinker_to_talker_proj(inputs_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)

        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=talker_lm_input,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        logits = self.codec_head(hidden_states)
        logits = logits.float()

        loss = None

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2_5OmniTalkerCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
            thinker_reply_part=thinker_reply_part,
        )

    def _get_initial_cache_position(self, input_ids, model_kwargs):
        inputs_embeds = model_kwargs.pop("inputs_embeds")
        model_kwargs = super()._get_initial_cache_position(input_ids, model_kwargs)
        model_kwargs["inputs_embeds"] = inputs_embeds
        return model_kwargs

    def prepare_inputs_for_generation(
        self,
        input_ids,
        input_text_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        thinker_reply_part=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        input_audio_features=None,
        audio_feature_attention_mask=None,
        audio_feature_lengths=None,
        use_audio_in_video=False,
        video_second_per_grid=None,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values,
            attention_mask,
            inputs_embeds,
            cache_position,
            use_cache=use_cache,
            thinker_reply_part=thinker_reply_part,
            input_text_ids=input_text_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            use_audio_in_video=use_audio_in_video,
            audio_feature_lengths=audio_feature_lengths,
            video_second_per_grid=video_second_per_grid,
            **kwargs,
        )

        model_inputs["position_ids"] = None

        return model_inputs

    def _update_model_kwargs_for_generation(
        self,
        outputs: ModelOutput,
        model_kwargs: Dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> Dict[str, Any]:
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder, num_new_tokens
        )

        if getattr(outputs, "thinker_reply_part", None) is not None:
            model_kwargs["thinker_reply_part"] = outputs.thinker_reply_part

        return model_kwargs



class Qwen2_5OmniDiTRotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x):
        batch_size, seq_len = x.shape[0], x.shape[1]
        t = torch.arange(seq_len, device=x.device)
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = t.unsqueeze(1).float() @ self.inv_freq.unsqueeze(0).float()
            freqs = torch.stack((freqs, freqs), dim=-1)
            freqs = freqs.reshape(*freqs.shape[:-2], -1)
            freqs = freqs.repeat(batch_size, *([1] * freqs.dim()))
            cos = freqs.cos()
            sin = freqs.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class TimeDelayNetBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding="same",
            padding_mode="reflect",
        )
        self.activation = nn.ReLU()

    def forward(self, hidden_states: torch.Tensor):
        return self.activation(self.conv(hidden_states))


class Res2NetBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels, scale=8, kernel_size=3, dilation=1):
        super().__init__()

        in_channel = in_channels // scale
        hidden_channel = out_channels // scale

        self.blocks = nn.ModuleList(
            [
                TimeDelayNetBlock(
                    in_channel,
                    hidden_channel,
                    kernel_size=kernel_size,
                    dilation=dilation,
                )
                for i in range(scale - 1)
            ]
        )
        self.scale = scale

    def forward(self, hidden_states):
        outputs = []
        for i, hidden_part in enumerate(torch.chunk(hidden_states, self.scale, dim=1)):
            if i == 0:
                output_part = hidden_part
            elif i == 1:
                output_part = self.blocks[i - 1](hidden_part)
            else:
                output_part = self.blocks[i - 1](hidden_part + output_part)
            outputs.append(output_part)
        output = torch.cat(outputs, dim=1)
        return output


class SqueezeExcitationBlock(nn.Module):
    def __init__(self, in_channels, se_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=se_channels,
            kernel_size=1,
            padding="same",
            padding_mode="reflect",
        )
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            in_channels=se_channels,
            out_channels=out_channels,
            kernel_size=1,
            padding="same",
            padding_mode="reflect",
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, hidden_states):
        hidden_states_mean = hidden_states.mean(dim=2, keepdim=True)

        hidden_states_mean = self.relu(self.conv1(hidden_states_mean))
        hidden_states_mean = self.sigmoid(self.conv2(hidden_states_mean))

        return hidden_states * hidden_states_mean


class AttentiveStatisticsPooling(nn.Module):

    def __init__(self, channels, attention_channels=128):
        super().__init__()

        self.eps = 1e-12
        self.tdnn = TimeDelayNetBlock(channels * 3, attention_channels, 1, 1)
        self.tanh = nn.Tanh()
        self.conv = nn.Conv1d(
            in_channels=attention_channels,
            out_channels=channels,
            kernel_size=1,
            padding="same",
            padding_mode="reflect",
        )

    def _length_to_mask(self, length, max_len=None, dtype=None, device=None):

        if max_len is None:
            max_len = length.max().long().item()
        mask = torch.arange(max_len, device=length.device, dtype=length.dtype).expand(
            len(length), max_len
        ) < length.unsqueeze(1)

        mask = torch.as_tensor(mask, dtype=dtype, device=device)
        return mask

    def _compute_statistics(self, x, m, dim=2):
        mean = (m * x).sum(dim)
        std = torch.sqrt((m * (x - mean.unsqueeze(dim)).pow(2)).sum(dim).clamp(self.eps))
        return mean, std

    def forward(self, hidden_states):
        seq_length = hidden_states.shape[-1]
        lengths = torch.ones(hidden_states.shape[0], device=hidden_states.device)

        mask = self._length_to_mask(
            lengths * seq_length, max_len=seq_length, dtype=hidden_states.dtype, device=hidden_states.device
        )
        mask = mask.unsqueeze(1)

        total = mask.sum(dim=2, keepdim=True)

        mean, std = self._compute_statistics(hidden_states, mask / total)
        mean = mean.unsqueeze(2).repeat(1, 1, seq_length)
        std = std.unsqueeze(2).repeat(1, 1, seq_length)
        attention = torch.cat([hidden_states, mean, std], dim=1)

        attention = self.conv(self.tanh(self.tdnn(attention)))

        attention = attention.masked_fill(mask == 0, float("-inf"))

        attention = F.softmax(attention, dim=2)
        mean, std = self._compute_statistics(hidden_states, attention)
        pooled_stats = torch.cat((mean, std), dim=1)
        pooled_stats = pooled_stats.unsqueeze(2)

        return pooled_stats


class SqueezeExcitationRes2NetBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        res2net_scale=8,
        se_channels=128,
        kernel_size=1,
        dilation=1,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.tdnn1 = TimeDelayNetBlock(
            in_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
        )
        self.res2net_block = Res2NetBlock(out_channels, out_channels, res2net_scale, kernel_size, dilation)
        self.tdnn2 = TimeDelayNetBlock(
            out_channels,
            out_channels,
            kernel_size=1,
            dilation=1,
        )
        self.se_block = SqueezeExcitationBlock(out_channels, se_channels, out_channels)

    def forward(self, hidden_state):
        residual = hidden_state

        hidden_state = self.tdnn1(hidden_state)
        hidden_state = self.res2net_block(hidden_state)
        hidden_state = self.tdnn2(hidden_state)
        hidden_state = self.se_block(hidden_state)

        return hidden_state + residual


class ECAPA_TimeDelayNet(torch.nn.Module):

    def __init__(self, config: Qwen2_5OmniDiTConfig):
        super().__init__()
        if len(config.enc_channels) != len(config.enc_kernel_sizes) or len(config.enc_channels) != len(
            config.enc_dilations
        ):
            raise ValueError("enc_channels, enc_kernel_sizes and enc_dilations should have same length")
        self.channels = config.enc_channels
        self.blocks = nn.ModuleList()

        self.blocks.append(
            TimeDelayNetBlock(
                config.mel_dim,
                config.enc_channels[0],
                config.enc_kernel_sizes[0],
                config.enc_dilations[0],
            )
        )

        for i in range(1, len(config.enc_channels) - 1):
            self.blocks.append(
                SqueezeExcitationRes2NetBlock(
                    config.enc_channels[i - 1],
                    config.enc_channels[i],
                    res2net_scale=config.enc_res2net_scale,
                    se_channels=config.enc_se_channels,
                    kernel_size=config.enc_kernel_sizes[i],
                    dilation=config.enc_dilations[i],
                )
            )

        self.mfa = TimeDelayNetBlock(
            config.enc_channels[-1],
            config.enc_channels[-1],
            config.enc_kernel_sizes[-1],
            config.enc_dilations[-1],
        )

        self.asp = AttentiveStatisticsPooling(
            config.enc_channels[-1],
            attention_channels=config.enc_attention_channels,
        )

        self.fc = nn.Conv1d(
            in_channels=config.enc_channels[-1] * 2,
            out_channels=config.enc_dim,
            kernel_size=1,
            padding="same",
            padding_mode="reflect",
        )

    def forward(self, hidden_states):
        hidden_states = hidden_states.transpose(1, 2)

        hidden_states_list = []
        for layer in self.blocks:
            hidden_states = layer(hidden_states)
            hidden_states_list.append(hidden_states)

        hidden_states = torch.cat(hidden_states_list[1:], dim=1)
        hidden_states = self.mfa(hidden_states)

        hidden_states = self.asp(hidden_states)

        hidden_states = self.fc(hidden_states)

        hidden_states = hidden_states.squeeze(-1)
        return hidden_states


class DiTInputEmbedding(nn.Module):
    def __init__(self, config: Qwen2_5OmniDiTConfig):
        super().__init__()
        self.proj = nn.Linear(
            config.mel_dim + config.enc_dim + config.enc_emb_dim + config.emb_dim,
            config.hidden_size,
        )
        self.spk_encoder = ECAPA_TimeDelayNet(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        speaker_embedding: torch.Tensor,
        condition_vector: torch.Tensor,
        code_embed: torch.Tensor,
        drop_audio_cond: Optional[bool] = False,
        code_embed_uncond: Optional[bool] = None,
        apply_cfg: Optional[bool] = True,
    ):
        if apply_cfg:
            hidden_states = torch.cat([hidden_states, hidden_states], dim=0)
            speaker_embedding = torch.cat([speaker_embedding, torch.zeros_like(speaker_embedding)], dim=0)
            condition_vector = torch.cat([condition_vector, torch.zeros_like(condition_vector)], dim=0)
            code_embed = torch.cat([code_embed, code_embed_uncond], dim=0)
        elif drop_audio_cond:
            condition_vector = torch.zeros_like(condition_vector)
            speaker_embedding = torch.zeros_like(speaker_embedding)
        condition_vector = self.spk_encoder(condition_vector).unsqueeze(1).repeat(1, hidden_states.size(1), 1)
        hidden_states = self.proj(torch.cat((hidden_states, condition_vector, code_embed, speaker_embedding), dim=-1))

        return hidden_states


class DiTCodecEmbedding(nn.Module):
    def __init__(self, codec_num_embeds, codec_dim, repeats):
        super().__init__()
        self.repeats = repeats
        self.codec_embed = nn.Embedding(codec_num_embeds + 1, codec_dim)

    def forward(self, code, drop_code=False):
        if drop_code:
            code = torch.zeros_like(code)
        code_embed = self.codec_embed(code)

        code_embed = torch.repeat_interleave(code_embed, repeats=self.repeats, dim=1)
        return code_embed


class Qwen2_5_OmniAdaLayerNormZero(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 6)

        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, hidden_states, emb=None):
        emb = self.linear(self.silu(emb))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.chunk(emb, 6, dim=1)

        hidden_states = self.norm(hidden_states) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        return hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp


class Qwen2_5_OmniAdaLayerNormZero_Final(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 2)

        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, hidden_states, emb):
        emb = self.linear(self.silu(emb))
        scale, shift = torch.chunk(emb, 2, dim=1)

        hidden_states = self.norm(hidden_states) * (1 + scale)[:, None, :] + shift[:, None, :]
        return hidden_states


class DiTMLP(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)

        self.ff = nn.ModuleList(
            [
                nn.Linear(dim, inner_dim),
                nn.GELU(approximate="tanh"),
                nn.Dropout(dropout),
                nn.Linear(inner_dim, dim),
            ]
        )

    def forward(self, hidden_states):
        for layer in self.ff:
            hidden_states = layer(hidden_states)
        return hidden_states


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):

    def rotate_half_codec(x):
        x = x.reshape(*x.shape[:-1], -1, 2)
        x1, x2 = x.unbind(dim=-1)
        x = torch.stack((-x2, x1), dim=-1)
        return x.reshape(*x.shape[:-2], -1)

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half_codec(q) * sin)
    k_embed = (k * cos) + (rotate_half_codec(k) * sin)
    return q_embed, k_embed


class DiTAttention(nn.Module):
    def __init__(self, config: Qwen2_5OmniDiTConfig):
        super().__init__()

        self.config = config
        self.dim = config.hidden_size
        self.heads = config.num_attention_heads
        self.inner_dim = config.head_dim * config.num_attention_heads
        self.dropout = config.dropout
        self._attn_implementation = config._attn_implementation
        self.is_causal = False

        self.to_q = nn.Linear(config.hidden_size, self.inner_dim)
        self.to_k = nn.Linear(config.hidden_size, self.inner_dim)
        self.to_v = nn.Linear(config.hidden_size, self.inner_dim)

        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, config.hidden_size), nn.Dropout(config.dropout)])

    def forward(
        self,
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]

        query = self.to_q(hidden_states)
        key = self.to_k(hidden_states)
        value = self.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // self.heads
        query = query.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query[:, :1], key[:, :1] = apply_rotary_pos_emb(query[:, :1], key[:, :1], cos, sin)

        nterface = ALL_ATTENTION_FUNCTIONS[self._attn_implementation]
        attention_weights, _ = attention_interface(
            self,
            query,
            key,
            value,
            attention_mask=attention_mask,
            is_causal=False,
        )

        attention_weights = attention_weights.reshape(batch_size, -1, self.heads * head_dim)
        attention_weights = attention_weights.to(query.dtype)

        attention_output = self.to_out[0](attention_weights)
        attention_output = self.to_out[1](attention_output)

        return attention_output


class SinusPositionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, hidden_states, scale=1000):
        device = hidden_states.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device).float() * -emb)
        emb = scale * hidden_states.unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb.type_as(hidden_states)


class DiTTimestepEmbedding(nn.Module):
    def __init__(self, dim, freq_embed_dim=256):
        super().__init__()
        self.time_embed = SinusPositionEmbedding(freq_embed_dim)
        self.time_mlp = nn.ModuleList([nn.Linear(freq_embed_dim, dim), nn.SiLU(), nn.Linear(dim, dim)])

    def forward(self, timestep):
        time_hidden = self.time_embed(timestep)
        time_hidden = time_hidden.to(timestep.dtype)
        for layer in self.time_mlp:
            time_hidden = layer(time_hidden)
        return time_hidden


class DiTDecoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5OmniDiTConfig, look_ahead_block=0, look_backward_block=0):
        super().__init__()
        self.attn_norm = Qwen2_5_OmniAdaLayerNormZero(config.hidden_size)

        self.attn = DiTAttention(config)
        self.look_ahead_block = look_ahead_block
        self.look_backward_block = look_backward_block
        self.ff_norm = nn.LayerNorm(config.hidden_size, elementwise_affine=False, eps=1e-6)
        self.ff = DiTMLP(dim=config.hidden_size, mult=config.ff_mult, dropout=config.dropout)

    def forward(
        self, hidden_states, timestep, position_embeddings=None, block_diff=None
    ):
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(hidden_states, emb=timestep)

        attn_output = self.attn(
            hidden_states=norm,
            position_embeddings=position_embeddings,
            attention_mask=(block_diff >= -float(self.look_backward_block))
            & (block_diff <= float(self.look_ahead_block)),
        )

        hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn_output

        norm = self.ff_norm(hidden_states) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        ff_output = self.ff(norm)
        hidden_states = hidden_states + gate_mlp.unsqueeze(1) * ff_output

        return hidden_states


class SnakeBeta(nn.Module):

    def __init__(self, in_features, alpha=1.0):
        super().__init__()
        self.in_features = in_features

        self.alpha = Parameter(torch.zeros(in_features) * alpha)
        self.beta = Parameter(torch.zeros(in_features) * alpha)

        self.no_div_by_zero = 0.000000001

    def forward(self, hidden_states):
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        beta = self.beta.unsqueeze(0).unsqueeze(-1)
        alpha = torch.exp(alpha)
        beta = torch.exp(beta)
        hidden_states = hidden_states + (1.0 / (beta + self.no_div_by_zero)) * torch.pow(
            torch.sin(hidden_states * alpha), 2
        )

        return hidden_states


def kaiser_sinc_filter1d(cutoff, half_width, kernel_size):
    is_even = kernel_size % 2 == 0
    half_size = kernel_size // 2

    delta_f = 4 * half_width
    attenuation = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95

    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0

    kaiser_window = torch.kaiser_window(kernel_size, beta=beta, periodic=False, dtype=torch.float32)

    if is_even:
        time_indices = torch.arange(-half_size, half_size) + 0.5
    else:
        time_indices = torch.arange(kernel_size) - half_size

    if cutoff == 0:
        return torch.zeros((1, 1, kernel_size), dtype=torch.float32)

    sinc_filter = torch.sinc(2 * cutoff * time_indices)
    normalized_filter = 2 * cutoff * kaiser_window * sinc_filter

    normalized_filter /= normalized_filter.sum()

    return normalized_filter.view(1, 1, kernel_size)


class UpSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (self.kernel_size - self.stride) // 2
        self.pad_right = self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2

        filter = kaiser_sinc_filter1d(cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=self.kernel_size)
        self.register_buffer("filter", filter, persistent=False)

    def forward(self, hidden_states):
        channels = hidden_states.shape[1]

        hidden_states = F.pad(hidden_states, (self.pad, self.pad), mode="replicate")
        hidden_states = self.ratio * F.conv_transpose1d(
            hidden_states, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels
        )
        hidden_states = hidden_states[..., self.pad_left : -self.pad_right]

        return hidden_states


class DownSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=None):
        super().__init__()
        cutoff = 0.5 / ratio
        half_width = 0.6 / ratio

        if cutoff < 0.0:
            raise ValueError("Minimum cutoff must be larger than zero.")
        if cutoff > 0.5:
            raise ValueError("A cutoff above 0.5 does not make sense.")

        self.even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(self.even)
        self.pad_right = kernel_size // 2
        self.stride = ratio
        filter = kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
        self.register_buffer("filter", filter, persistent=False)

    def forward(self, hidden_states):
        channels = hidden_states.shape[1]
        hidden_states = F.pad(hidden_states, (self.pad_left, self.pad_right), mode="replicate")
        out = F.conv1d(hidden_states, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)
        return out


class TorchActivation1d(nn.Module):
    def __init__(
        self,
        activation,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
    ):
        super().__init__()
        if not callable(activation):
            raise ValueError("Activation function must be callable")
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def forward(self, hidden_states):
        hidden_states = self.upsample(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.downsample(hidden_states)

        return hidden_states


class AMPBlock(torch.nn.Module):
    def __init__(
        self,
        channels,
        kernel_size=3,
        dilation=(1, 3, 5),
    ):
        super().__init__()

        self.convs1 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[0],
                    padding=self._get_padding(kernel_size, dilation[0]),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[1],
                    padding=self._get_padding(kernel_size, dilation[1]),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[2],
                    padding=self._get_padding(kernel_size, dilation[2]),
                ),
            ]
        )

        self.convs2 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
            ]
        )

        self.num_layers = len(self.convs1) + len(self.convs2)

        self.activations = nn.ModuleList(
            [TorchActivation1d(activation=SnakeBeta(channels)) for _ in range(self.num_layers)]
        )

    def _get_padding(self, kernel_size, dilation=1):
        return int((kernel_size * dilation - dilation) / 2)

    def forward(self, hidden_states):
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for conv1, conv2, act1, act2 in zip(self.convs1, self.convs2, acts1, acts2):
            residual = hidden_states
            hidden_states = act1(hidden_states)
            hidden_states = conv1(hidden_states)
            hidden_states = act2(hidden_states)
            hidden_states = conv2(hidden_states)
            hidden_states = residual + hidden_states

        return hidden_states


@add_start_docstrings(
    "The full Qwen2.5Omni Token2WavBigVGAN model. Which take mel spectrogram as input and predict waveform.",
    QWEN2_5OMNI_START_DOCSTRING.format(config_class="Qwen2_5OmniBigVGANConfig"),
)
class Qwen2_5OmniToken2WavBigVGANModel(Qwen2_5OmniPreTrainedModel):
    config_class = Qwen2_5OmniBigVGANConfig

    def __init__(self, config: Qwen2_5OmniBigVGANConfig):
        super().__init__(config)
        self.num_residual_blocks = len(config.resblock_kernel_sizes)
        self.num_upsample_layers = len(config.upsample_rates)

        self.conv_pre = nn.Conv1d(config.mel_dim, config.upsample_initial_channel, 7, 1, padding=3)

        ups = [
            nn.ModuleList(
                [
                    nn.ConvTranspose1d(
                        config.upsample_initial_channel // (2**layer_idx),
                        config.upsample_initial_channel // (2 ** (layer_idx + 1)),
                        kernel_size,
                        stride,
                        padding=(kernel_size - stride) // 2,
                    )
                ]
            )
            for layer_idx, (stride, kernel_size) in enumerate(zip(config.upsample_rates, config.upsample_kernel_sizes))
        ]
        self.ups = nn.ModuleList(ups)

        self.resblocks = nn.ModuleList(
            [
                AMPBlock(config.upsample_initial_channel // (2 ** (layer_idx + 1)), kernel_size, dilation)
                for layer_idx in range(self.num_upsample_layers)
                for kernel_size, dilation in zip(config.resblock_kernel_sizes, config.resblock_dilation_sizes)
            ]
        )

        self.activation_post = TorchActivation1d(
            activation=SnakeBeta(config.upsample_initial_channel // (2**self.num_upsample_layers))
        )
        self.conv_post = nn.Conv1d(
            config.upsample_initial_channel // (2**self.num_upsample_layers), 1, 7, 1, padding=3, bias=False
        )

    def normalize_spectrogram(self, spectrogram, max_value, min_db):
        return torch.clamp((2 * max_value) * ((spectrogram - min_db) / (-min_db)) - max_value, -max_value, max_value)

    def amplitude_to_db(self, amplitude, min_db_level):
        min_level = torch.exp(
            torch.tensor(min_db_level / 20.0 * np.log(10), device=amplitude.device, dtype=amplitude.dtype)
        )
        return 20 * torch.log10(torch.clamp(amplitude, min=min_level))

    def process_mel_spectrogram(self, mel_spectrogram):
        amplitude_spectrum = torch.exp(mel_spectrogram)
        decibel_spectrum = self.amplitude_to_db(amplitude_spectrum, -115) - 20
        return self.normalize_spectrogram(decibel_spectrum, 1, -115)

    def forward(self, mel_spectrogram):
        processed_spectrogram = self.process_mel_spectrogram(mel_spectrogram)
        hidden_representation = self.conv_pre(processed_spectrogram)

        for layer_index in range(self.num_upsample_layers):
            hidden_representation = self.ups[layer_index][0](hidden_representation)
            residual_output = sum(
                self.resblocks[layer_index * self.num_residual_blocks + block_index](hidden_representation)
                for block_index in range(self.num_residual_blocks)
            )
            residual_output = residual_output / self.num_residual_blocks
            hidden_representation = residual_output

        hidden_representation = self.activation_post(hidden_representation)
        output_waveform = self.conv_post(hidden_representation)
        return torch.clamp(output_waveform, min=-1.0, max=1.0).squeeze().cpu()


class RungeKutta4ODESolver:
    def __init__(self, function, initial_value):
        self.function = function
        self.initial_value = initial_value

        self._one_third = 1 / 3
        self._two_thirds = 2 / 3

    def _rk4_step(self, function, time_start, time_step, time_end, value_start, function_value_start=None):
        k1 = function_value_start if function_value_start is not None else function(time_start, value_start)
        k2 = function(time_start + time_step * self._one_third, value_start + time_step * k1 * self._one_third)
        k3 = function(time_start + time_step * self._two_thirds, value_start + time_step * (k2 - k1 * self._one_third))
        k4 = function(time_end, value_start + time_step * (k1 - k2 + k3))
        return (k1 + 3 * (k2 + k3) + k4) * time_step / 8

    def _compute_step(self, function, time_start, time_step, time_end, value_start):
        function_value_start = function(time_start, value_start)
        return self._rk4_step(
            function, time_start, time_step, time_end, value_start, function_value_start=function_value_start
        ), function_value_start

    def _linear_interpolation(self, time_start, time_end, value_start, value_end, time_point):
        if time_point == time_start:
            return value_start
        if time_point == time_end:
            return value_end
        weight = (time_point - time_start) / (time_end - time_start)
        return value_start + weight * (value_end - value_start)

    def integrate(self, time_points):
        solution = torch.empty(
            len(time_points),
            *self.initial_value.shape,
            dtype=self.initial_value.dtype,
            device=self.initial_value.device,
        )
        solution[0] = self.initial_value

        current_index = 1
        current_value = self.initial_value
        for time_start, time_end in zip(time_points[:-1], time_points[1:]):
            time_step = time_end - time_start
            delta_value, _ = self._compute_step(self.function, time_start, time_step, time_end, current_value)
            next_value = current_value + delta_value

            while current_index < len(time_points) and time_end >= time_points[current_index]:
                solution[current_index] = self._linear_interpolation(
                    time_start, time_end, current_value, next_value, time_points[current_index]
                )
                current_index += 1

            current_value = next_value

        return solution


@add_start_docstrings(
    "The full Qwen2.5Omni Token2WavDiT model. Which take speech tokens as input and predict mel spectrogram.",
    QWEN2_5OMNI_START_DOCSTRING.format(config_class="Qwen2_5OmniDiTConfig"),
)
class Qwen2_5OmniToken2WavDiTModel(Qwen2_5OmniPreTrainedModel):
    config_class = Qwen2_5OmniDiTConfig
    _no_split_modules = ["DiTDecoderLayer"]

    def __init__(self, config: Qwen2_5OmniDiTConfig):
        super().__init__(config)
        self.mel_dim = config.mel_dim
        self.repeats = config.repeats
        self.time_embed = DiTTimestepEmbedding(config.hidden_size)

        self.text_embed = DiTCodecEmbedding(config.num_embeds, config.emb_dim, config.repeats)
        self.input_embed = DiTInputEmbedding(config)

        self.rotary_embed = Qwen2_5OmniDiTRotaryEmbedding(config.head_dim)

        self.hidden_size = config.hidden_size
        self.layers = config.num_hidden_layers
        self.block_size = config.block_size
        self.num_attention_heads = config.num_attention_heads

        self.transformer_blocks = nn.ModuleList()
        for i in range(config.num_hidden_layers):
            self.transformer_blocks.append(
                DiTDecoderLayer(
                    config,
                    look_ahead_block=1 if i in config.look_ahead_layers else 0,
                    look_backward_block=1 if i in config.look_backward_layers else 0,
                )
            )

        self.norm_out = Qwen2_5_OmniAdaLayerNormZero_Final(config.hidden_size)
        self.proj_out = nn.Linear(config.hidden_size, config.mel_dim)

    def _create_block_diff(self, hidden_states):
        batch, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        block_indices = torch.arange(seq_len, device=hidden_states.device) // self.block_size

        block_i = block_indices.unsqueeze(1)
        block_j = block_indices.unsqueeze(0)
        block_diff = block_j - block_i

        return block_diff.expand(batch, self.num_attention_heads, seq_len, seq_len)

    def forward(
        self,
        hidden_states,
        condition_vector,
        speaker_embedding,
        quantized_code,
        time_step,
        drop_audio_conditioning=False,
        drop_code=False,
        apply_cfg=True,
    ):
        batch_size = hidden_states.shape[0]
        if time_step.ndim == 0:
            time_step = time_step.repeat(batch_size)

        time_embedding = self.time_embed(time_step)
        text_embedding = self.text_embed(quantized_code, drop_code=False if apply_cfg else drop_code)
        text_embedding_unconditioned = self.text_embed(quantized_code, drop_code=True) if apply_cfg else None

        hidden_states = self.input_embed(
            hidden_states,
            speaker_embedding,
            condition_vector,
            text_embedding,
            drop_audio_cond=drop_audio_conditioning,
            code_embed_uncond=text_embedding_unconditioned,
            apply_cfg=apply_cfg,
        )

        position_embeddings = self.rotary_embed(hidden_states)
        blockwise_difference = self._create_block_diff(hidden_states)

        for transformer_block in self.transformer_blocks:
            hidden_states = transformer_block(
                hidden_states,
                time_embedding,
                position_embeddings=position_embeddings,
                block_diff=blockwise_difference,
            )

        hidden_states = self.norm_out(hidden_states, time_embedding)
        output = self.proj_out(hidden_states)

        return output

    @torch.no_grad()
    def sample(
        self,
        conditioning_vector,
        reference_mel_spectrogram,
        quantized_code,
        num_steps=10,
        guidance_scale=0.5,
        sway_coefficient=-1.0,
    ):
        noise_initialization = torch.randn([1, 30000, self.mel_dim], dtype=reference_mel_spectrogram.dtype)
        maximum_duration = quantized_code.shape[1] * self.repeats
        initial_state = noise_initialization[:, :maximum_duration].to(quantized_code.device)
        batch_size = reference_mel_spectrogram.shape[0]
        conditioning_vector = conditioning_vector.unsqueeze(1).repeat(1, maximum_duration, 1)

        if batch_size != 1:
            raise ValueError("Only batch size = 1 is currently supported")

        def ode_function(time_step, hidden_states):
            if guidance_scale < 1e-5:
                prediction = self(
                    hidden_states=hidden_states,
                    speaker_embedding=conditioning_vector,
                    condition_vector=reference_mel_spectrogram,
                    quantized_code=quantized_code,
                    time_step=time_step,
                    drop_audio_conditioning=False,
                    drop_code=False,
                )
                return prediction

            model_output = self(
                hidden_states=hidden_states,
                quantized_code=quantized_code,
                speaker_embedding=conditioning_vector,
                condition_vector=reference_mel_spectrogram,
                time_step=time_step,
                apply_cfg=True,
            )
            guided_prediction, null_prediction = torch.chunk(model_output, 2, dim=0)
            return guided_prediction + (guided_prediction - null_prediction) * guidance_scale

        initial_time = 0
        time_embedding = torch.linspace(
            initial_time, 1, num_steps, device=quantized_code.device, dtype=conditioning_vector.dtype
        )

        if sway_coefficient is not None:
            time_embedding += sway_coefficient * (torch.cos(torch.pi / 2 * time_embedding) - 1 + time_embedding)

        ode_solver = RungeKutta4ODESolver(function=ode_function, initial_value=initial_state)
        solution_trajectory = ode_solver.integrate(time_embedding)

        generated_waveform = solution_trajectory[-1]
        generated_mel_spectrogram = generated_waveform.permute(0, 2, 1)
        return generated_mel_spectrogram


@add_start_docstrings(
    "The full Qwen2.5Omni Token2Wav model. Consists a DiT model take speech tokens as input and predict mel spectrogram and a BigVGAN vocoder take mel spectrogram as input and predict waveform.",
    QWEN2_5OMNI_START_DOCSTRING.format(config_class="Qwen2_5OmniToken2WavConfig"),
)
class Qwen2_5OmniToken2WavModel(Qwen2_5OmniPreTrainedModel):
    config_class = Qwen2_5OmniToken2WavConfig
    base_model_prefix = "model"
    _no_split_modules = ["Qwen2_5OmniToken2WavDiTModel", "Qwen2_5OmniToken2WavBigVGANModel"]

    def __init__(self, config: Qwen2_5OmniToken2WavConfig):
        super().__init__(config)
        attn_impl = config._attn_implementation
        if config._attn_implementation == "flash_attention_2":
            logger.warning_once(
                "Qwen2_5OmniToken2WavModel must inference with fp32, but flash_attention_2 only supports fp16 and bf16, "
                "attention implementation of Qwen2_5OmniToken2WavModel will fallback to sdpa."
            )
            attn_impl = "sdpa"
        elif config._attn_implementation == "eager":
            logger.warning_once(
                "Qwen2_5OmniToken2WavModel does not support eager attention implementation, fall back to sdpa"
            )
            attn_impl = "sdpa"
        self.code2wav_dit_model = Qwen2_5OmniToken2WavDiTModel._from_config(
            config.dit_config, attn_implementation=attn_impl
        )
        self.code2wav_bigvgan_model = Qwen2_5OmniToken2WavBigVGANModel._from_config(
            config.bigvgan_config, attn_implementation=attn_impl
        )

    def forward(
        self,
        code,
        conditioning,
        reference_mel,
        num_steps=10,
        guidance_scale=0.5,
        sway_coefficient=-1.0,
        **kwargs,
    ):

        mel_spectrogram = self.code2wav_dit_model.sample(
            conditioning,
            reference_mel,
            code,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            sway_coefficient=sway_coefficient,
        )

        waveform = self.code2wav_bigvgan_model(mel_spectrogram)

        return waveform




@add_start_docstrings(
    """
    The full Qwen2.5Omni model, a multimodal model composed of 3 sub-models:
    - [`Qwen2_5OmniThinkerForConditionalGeneration`]:
    a causal auto-regressive transformer takes text, audio, image, video as input and predict text tokens.
    - [`Qwen2_5OmniTalkerForConditionalGeneration`]:
    a causal auto-regressive transformer takes thinker hidden states and response as input and predict speech tokens.
    - [`Qwen2_5OmniToken2WavModel`]:
    a DiT model take speech tokens as input and predict mel spectrogram and a BigVGAN vocoder take mel spectrogram as input and predict waveform.
    """,
    QWEN2_5OMNI_START_DOCSTRING.format(config_class=Qwen2_5OmniConfig),
)
class Qwen2_5OmniForConditionalGeneration(Qwen2_5OmniPreTrainedModel, GenerationMixin):
    config_class = Qwen2_5OmniConfig
    _no_split_modules = [
        "Qwen2_5OmniTalkerForConditionalGeneration",
        "Qwen2_5OmniToken2WavModel",
    ]

    def __init__(self, config):
        super().__init__(config)

        self.thinker = Qwen2_5OmniThinkerForConditionalGeneration(config.thinker_config)

        self.has_talker = config.enable_audio_output
        self.speaker_map = {}
        if config.enable_audio_output:
            self.enable_talker()

    def enable_talker(self):
        self.talker = Qwen2_5OmniTalkerForConditionalGeneration(self.config.talker_config)
        self.token2wav = Qwen2_5OmniToken2WavModel(self.config.token2wav_config)
        self.token2wav.float()
        self.has_talker = True

    def load_speakers(self, path):
        for key, value in torch.load(path).items():
            self.speaker_map[key] = value
        logger.info("Speaker {} loaded".format(list(self.speaker_map.keys())))

    def disable_talker(self):
        if hasattr(self, "talker"):
            del self.talker
        if hasattr(self, "token2wav"):
            del self.token2wav
        self.has_talker = False

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        *model_args,
        config=None,
        cache_dir=None,
        ignore_mismatched_sizes=False,
        force_download=False,
        local_files_only=False,
        token=None,
        revision="main",
        use_safetensors=None,
        weights_only=True,
        **kwargs,
    ):
        model = super().from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            config=config,
            cache_dir=cache_dir,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            revision=revision,
            use_safetensors=use_safetensors,
            weights_only=weights_only,
            **kwargs,
        )
        spk_path = cached_file(
            pretrained_model_name_or_path,
            "spk_dict.pt",
            subfolder=kwargs.pop("subfolder", None),
            cache_dir=kwargs.pop("cache_dir", None),
            force_download=kwargs.pop("force_download", False),
            proxies=kwargs.pop("proxies", None),
            resume_download=kwargs.pop("resume_download", None),
            local_files_only=kwargs.pop("local_files_only", False),
            token=kwargs.pop("use_auth_token", None),
            revision=kwargs.pop("revision", None),
        )
        if spk_path is None:
            raise ValueError(f"""{pretrained_model_name_or_path}/{spk_path} not exists""")
        model.load_speakers(spk_path)

        return model

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        speaker: str = "Chelsie",
        use_audio_in_video: bool = False,
        return_audio: Optional[bool] = None,
        thinker_max_new_tokens: int = 1024,
        talker_max_new_tokens: int = 4096,
        talker_do_sample: bool = True,
        talker_top_k: int = 40,
        talker_top_p: float = 0.8,
        talker_temperature: float = 0.9,
        talker_eos_token_id: list[int] = [8292, 8294],
        talker_repetition_penalty: float = 1.05,
        **kwargs,
    ):
        r"""
        Generate text response and audio from input.

        Args:
            input_ids (`Optional[torch.Tensor]`, *optional*):
                Input ids, should obtain from processor.
            speaker (`str` , defaults to "Chelsie"):
                Which speaker should be used in audio response.
            use_audio_in_video (`bool`, defaults to False):
                Whether or not use audio track in video, should same as the parameter in `process_audio_info`.
            return_audio (`Optional[bool]`, *optional*):
                Whether or not return response in audio format. When `return_audio=None`, this parameter is same as `config.enable_audio_output`.
            kwargs (*optional*):
                - Without a prefix, they will be entered as `**kwargs` for the `generate` method of each sub-model.
                - With a *thinker_*, *talker_*, *token2wav_* prefix, they will be input for the `generate` method of the
                thinker, talker and token2wav respectively. It has the priority over the keywords without a prefix.
        Returns:
            When `return_audio=False`:
                - **Text** (`torch.Tensor`): Generated text token sequence.
            When `return_audio=True`:
                - **Text** (`torch.Tensor`): Generated text token sequence.
                - **Audio waveform** (`torch.Tensor`): Generated audio waveform.
        """
        if speaker not in self.speaker_map:
            raise ValueError(f"{speaker} is not availible, availible speakers: {self.speaker_map.keys()}")
        if return_audio and not self.has_talker:
            raise ValueError(
                "Cannot use talker when talker module not initalized. Use `enable_talker` method or set enable_talker in config to enable talker."
            )
        if return_audio is None:
            return_audio = self.has_talker
        if input_ids.shape[0] != 1 and return_audio:
            raise NotImplementedError("Qwen2.5-Omni currently does not support batched inference with audio output")

        shared_kwargs = {"use_audio_in_video": use_audio_in_video}
        thinker_kwargs = {
            "max_new_tokens": thinker_max_new_tokens,
        }
        talker_kwargs = {
            "max_new_tokens": talker_max_new_tokens,
            "do_sample": talker_do_sample,
            "top_k": talker_top_k,
            "top_p": talker_top_p,
            "temperature": talker_temperature,
            "eos_token_id": talker_eos_token_id,
            "repetition_penalty": talker_repetition_penalty,
        }
        token2wav_kwargs = {}

        for key, value in kwargs.items():
            if key.startswith("thinker_"):
                thinker_kwargs[key[len("thinker_") :]] = value
            elif key.startswith("talker_"):
                talker_kwargs[key[len("talker_") :]] = value
            elif key.startswith("token2wav_"):
                token2wav_kwargs[key[len("token2wav_") :]] = value
            elif key == "feature_attention_mask":
                thinker_kwargs[key] = value
                talker_kwargs["audio_feature_lengths"] = torch.sum(value, dim=1)
            elif key == "input_features" or key == "attention_mask":
                thinker_kwargs[key] = value
            else:
                shared_kwargs[key] = value

        for key, value in shared_kwargs.items():
            if key not in thinker_kwargs:
                thinker_kwargs[key] = value
            if key not in talker_kwargs:
                talker_kwargs[key] = value
            if key not in token2wav_kwargs:
                token2wav_kwargs[key] = value
        speaker_params = self.speaker_map[speaker]

        generate_audio = return_audio and self.has_talker
        if generate_audio:
            thinker_kwargs["output_hidden_states"] = True
            thinker_kwargs["return_dict_in_generate"] = True

        thinker_result = self.thinker.generate(input_ids=input_ids, **thinker_kwargs)

        if not generate_audio:
            return thinker_result

        thinker_generate_ids = thinker_result.sequences[:, input_ids.size(1) :].to(self.talker.device)
        thinker_token_embeds = [
            token_hidden_states[0].to(self.talker.device) for token_hidden_states in thinker_result.hidden_states
        ]
        thinker_hidden_states = [
            token_hidden_states[-1].to(self.talker.device) for token_hidden_states in thinker_result.hidden_states
        ]

        talker_text_bos_token = speaker_params["bos_token"]
        talker_input_text_ids = torch.cat(
            [
                input_ids.to(self.talker.device),
                torch.tensor([[talker_text_bos_token]], dtype=torch.long, device=self.talker.device),
                thinker_generate_ids[:, :1],
            ],
            dim=-1,
        )

        talker_input_ids = torch.cat(
            [
                torch.full_like(input_ids, fill_value=self.talker.codec_mask_token, device=self.talker.device),
                torch.tensor([[self.talker.codec_pad_token]], dtype=torch.long, device=self.talker.device),
                torch.tensor([[self.talker.codec_bos_token]], dtype=torch.long, device=self.talker.device),
            ],
            dim=1,
        )

        thinker_embed_tokens = self.thinker.get_input_embeddings()
        thinker_reply_part = torch.cat(thinker_hidden_states[1:], dim=1) + torch.cat(thinker_token_embeds[1:], dim=1)
        talker_inputs_embeds = thinker_hidden_states[0] + thinker_token_embeds[0]
        talker_text_bos_token = torch.tensor([[talker_text_bos_token]], dtype=torch.long, device=self.thinker.device)
        talker_text_bos_embed = thinker_embed_tokens(talker_text_bos_token).to(self.talker.device)
        talker_inputs_embeds = torch.cat(
            [
                talker_inputs_embeds,
                talker_text_bos_embed,
                thinker_reply_part[:, :1, :],
            ],
            dim=1,
        )

        eos_embedding = thinker_embed_tokens(
            torch.tensor([[self.talker.text_eos_token]], dtype=torch.long, device=self.thinker.device)
        ).to(self.talker.device)

        pad_embedding = thinker_embed_tokens(
            torch.tensor([[self.talker.text_pad_token]], dtype=torch.long, device=self.thinker.device)
        ).to(self.talker.device)

        thinker_reply_part = torch.cat(
            [
                thinker_reply_part[:, 1:, :],
                eos_embedding,
                pad_embedding,
            ],
            dim=1,
        )

        talker_attention_mask = None
        if "attention_mask" in kwargs:
            talker_attention_mask = torch.cat(
                [kwargs["attention_mask"], kwargs["attention_mask"].new_ones((1, 2))], dim=1
            ).to(self.talker.device)

        talker_result = self.talker.generate(
            input_ids=talker_input_ids,
            input_text_ids=talker_input_text_ids,
            thinker_reply_part=thinker_reply_part,
            inputs_embeds=talker_inputs_embeds,
            attention_mask=talker_attention_mask,
            suppress_tokens=[self.talker.codec_bos_token],
            **{k: (v.to(self.talker.device) if torch.is_tensor(v) else v) for k, v in talker_kwargs.items()},
        )
        talker_generate_codes = talker_result[:, talker_input_ids.shape[1] : -1]

        if self.token2wav.dtype != torch.float:
            self.token2wav.float()

        wav = self.token2wav(
            talker_generate_codes.to(self.token2wav.device),
            conditioning=speaker_params["cond"].to(self.token2wav.device).float(),
            reference_mel=speaker_params["ref_mel"].to(self.token2wav.device).float(),
            **token2wav_kwargs,
        )

        return thinker_result.sequences, wav.float()


__all__ = [
    "Qwen2_5OmniForConditionalGeneration",
    "Qwen2_5OmniThinkerTextModel",
    "Qwen2_5OmniThinkerForConditionalGeneration",
    "Qwen2_5OmniTalkerModel",
    "Qwen2_5OmniTalkerForConditionalGeneration",
    "Qwen2_5OmniToken2WavDiTModel",
    "Qwen2_5OmniToken2WavBigVGANModel",
    "Qwen2_5OmniToken2WavModel",
    "Qwen2_5OmniPreTrainedModel",
    "Qwen2_5OmniPreTrainedModelForConditionalGeneration",
]
