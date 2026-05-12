from typing import Tuple
import einops
import torch
from torch import nn
import torch.nn.functional as F

#try:
#    from flash_attn_interface import flash_attn_func  # type: ignore[import]
#except ImportError:
#    # Fallback to FlashAttention 2
#    from flash_attn import flash_attn_func  # type: ignore[import]
from torch.nn.functional import scaled_dot_product_attention

from gr00t.model.trm.common import trunc_normal_init_


CosSin = Tuple[torch.Tensor, torch.Tensor]


def _find_multiple(a, b):
    return (-(a // -b)) * b


def rotate_half(x: torch.Tensor):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [bs, seq_len, num_heads, head_dim]
    # cos, sin: [seq_len, head_dim]
    T = q.shape[1]
    if cos.shape[0] != T:
        cos = cos[:T]
        sin = sin[:T]
    orig_dtype = q.dtype
    q = q.to(cos.dtype)
    k = k.to(cos.dtype)

    q_embed = (q * cos.unsqueeze(-2)) + (rotate_half(q) * sin.unsqueeze(-2))
    k_embed = (k * cos.unsqueeze(-2)) + (rotate_half(k) * sin.unsqueeze(-2))

    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


def power_iteration_max_singular(W: torch.Tensor,
                                 u: torch.Tensor | None,
                                 n_iter: int = 1,
                                 eps: float = 1e-12):
    """
    W: (out_features, in_features)
    u: (1, out_features) or None
    n_iter: power iteration steps (여기서는 1로 둘 거야)
    """
    out_features = W.shape[0]
    device = W.device
    dtype = W.dtype

    # u 초기화 (처음 한 번만 랜덤)
    if (u is None
        or u.shape != (1, out_features)
        or u.device != device
        or u.dtype != dtype):
        u = torch.randn(1, out_features, device=device, dtype=dtype)
        u = F.normalize(u, dim=1, eps=eps)

    with torch.no_grad():
        _u = u
        for _ in range(n_iter):
            # v: (1, in_features)
            v = F.normalize(_u @ W, dim=1, eps=eps)
            # u: (1, out_features)
            _u = F.normalize(v @ W.t(), dim=1, eps=eps)

        # sigma ≈ u W v^T
        sigma = torch.sum((_u @ W) * v)  # scalar

    # sigma는 상수로 쓰고, u는 다음 step을 위해 갱신
    sigma = sigma.detach()
    u_new = _u.detach()

    return sigma, u_new


class CastedLinear(nn.Module):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias: bool):
        super().__init__()
        # Truncated LeCun normal init
        self.weight = nn.Parameter(
            trunc_normal_init_(torch.empty((out_features, in_features)), std=1.0 / (in_features ** 0.5))
        )
        self.bias = None
        if bias:
            # Zero init bias
            self.bias = nn.Parameter(torch.zeros((out_features, )))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight.to(input.dtype), bias=self.bias.to(input.dtype) if self.bias is not None else None)
    def forward_constraint(self,
                           input: torch.Tensor,
                           sigma: torch.Tensor | float,
                           eps: float = 1e-12) -> torch.Tensor:
        """
        spectral norm σ를 받아서,
        W_sn = W / (σ + eps) 로 정규화된 weight로 linear 수행.

        weight는 바꾸지 않고, forward에서만 정규화된 copy를 사용한다.
        """
        # sigma를 텐서로 통일
        if not torch.is_tensor(sigma):
            sigma = torch.tensor(sigma,
                                 device=self.weight.device,
                                 dtype=self.weight.dtype)
        else:
            sigma = sigma.to(device=self.weight.device,
                             dtype=self.weight.dtype)

        # 필요하면 detach 해서 sigma에 gradient 안 보내기
        sigma = sigma.detach().clamp_min(eps)

        # 정규화된 weight (copy, 파라미터는 그대로)
        W_sn = self.weight / sigma  # (out, in)

        # dtype cast는 기존 forward와 동일하게
        weight_cast = W_sn.to(input.dtype)
        bias_cast = self.bias.to(input.dtype) if self.bias is not None else None

        return F.linear(input, weight_cast, bias=bias_cast)

class CastedEmbedding(nn.Module):
    def __init__(self,
                 num_embeddings: int,
                 embedding_dim: int,
                 init_std: float,
                 cast_to: torch.dtype):
        super().__init__()
        self.cast_to = cast_to

        # Truncated LeCun normal init
        self.embedding_weight = nn.Parameter(
            trunc_normal_init_(torch.empty((num_embeddings, embedding_dim)), std=init_std)
        )
        
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.embedding(input, self.embedding_weight.to(self.cast_to))


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings, base, device=None):
        super().__init__()

        # RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)

        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = nn.Buffer(emb.cos(), persistent=False)
        self.sin_cached = nn.Buffer(emb.sin(), persistent=False)

    def forward(self):
        return self.cos_cached, self.sin_cached


class Attention(nn.Module):
    def __init__(self, hidden_size, head_dim, num_heads, num_key_value_heads, causal=False):
        super().__init__()

        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.output_size = head_dim * num_heads
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads
        self.causal = causal

        self.qkv_proj = CastedLinear(self.hidden_size, (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim, bias=False)
        self.o_proj = CastedLinear(self.output_size, self.hidden_size, bias=False)

        # --- spectral norm용 warm-start 벡터들 ---
        qkv_out = (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim
        self.register_buffer("u_qkv", F.normalize(torch.randn(1, qkv_out), dim=1))
        self.register_buffer("u_o",   F.normalize(torch.randn(1, self.hidden_size), dim=1))

        # --- sigma 값 (초기엔 1.0으로) ---
        self.register_buffer("sigma_qkv", torch.ones(1))
        self.register_buffer("sigma_o",   torch.ones(1))
        #self.register_buffer("sigma_qkv", torch.ones(()))
        #self.register_buffer("sigma_o", torch.ones(())) 
    def forward(self, cos_sin: CosSin, hidden_states: torch.Tensor, constraint: bool = False) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        # hidden_states: [bs, seq_len, num_heads, head_dim]
        # 1) qkv projection (constraint 여부에 따라 분기)
        if constraint:
            qkv = self.qkv_proj.forward_constraint(hidden_states, self.sigma_qkv)
        else:
            qkv = self.qkv_proj(hidden_states)

        # Split head
        qkv = qkv.view(batch_size, seq_len, self.num_heads + 2 * self.num_key_value_heads, self.head_dim)
        query = qkv[:, :, :self.num_heads]
        key = qkv[:, :, self.num_heads: self.num_heads + self.num_key_value_heads]
        value = qkv[:, :, self.num_heads + self.num_key_value_heads:]

        # RoPE
        if cos_sin is not None:
            cos, sin = cos_sin
            query, key = apply_rotary_pos_emb(query, key, cos, sin)

        # flash attn
        query, key, value = map(lambda t: einops.rearrange(t, 'B S H D -> B H S D'), (query, key, value)) # needed for scaled_dot_product_attention but not flash_attn_func
        attn_output = scaled_dot_product_attention(query=query, key=key, value=value, is_causal=self.causal)
        attn_output = einops.rearrange(attn_output, 'B H S D -> B S H D')
        attn_output = attn_output.view(batch_size, seq_len, self.output_size)  # type: ignore
        # 5) o_proj (constraint 여부에 따라 분기)
        if constraint:
            out = self.o_proj.forward_constraint(attn_output, self.sigma_o)
        else:
            out = self.o_proj(attn_output)
        return out
    
    # ------------------------------------------------------------------
    #   여기서부터: 각 proj의 sigma를 업데이트하는 함수
    #   (외부에서 네가 원할 때 호출)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def update_sigmas(self, n_iter: int = 1, eps: float = 1e-12):
        """
        qkv_proj와 o_proj의 spectral norm σ를
        power iteration (n_iter회)로 근사해서
        self.sigma_qkv, self.sigma_o에 저장.
        self.u_qkv, self.u_o는 warm-start용으로 업데이트.
        """
        W_qkv = self.qkv_proj.weight  # (out_features, in_features)
        self.sigma_qkv, self.u_qkv = self._power_iteration(
            W_qkv, self.u_qkv, n_iter=n_iter, eps=eps
        )

        W_o = self.o_proj.weight
        self.sigma_o, self.u_o = self._power_iteration(
            W_o, self.u_o, n_iter=n_iter, eps=eps
        )

    @staticmethod
    @torch.no_grad()
    def _power_iteration(
        W: torch.Tensor,
        u: torch.Tensor,
        n_iter: int = 1,
        eps: float = 1e-12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        W: (out_features, in_features)
        u: (1, out_features) - warm-start vector
        반환: (sigma, u_new)
        """
        device = W.device
        dtype = W.dtype

        if u.device != device or u.dtype != dtype:
            u = u.to(device=device, dtype=dtype)

        _u = u
        for _ in range(n_iter):
            v = F.normalize(_u @ W, dim=1, eps=eps)     # (1, in_features)
            _u = F.normalize(v @ W.t(), dim=1, eps=eps) # (1, out_features)

        sigma = torch.sum((_u @ W) * v)  # scalar
        sigma = sigma.detach().clamp_min(eps)

        return sigma, _u.detach()

class LinearSwish(nn.Module):
    def __init__(self, hidden_size: int, reverse=False):
        super().__init__()

        self.linear = CastedLinear(hidden_size, hidden_size, bias=False)
        self.reverse = reverse

    def forward(self, x):
        if self.reverse:
            return F.silu(self.linear(x))
        else:
            return self.linear(F.silu(x))


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, expansion: float):
        super().__init__()
        inter = _find_multiple(round(expansion * hidden_size * 2 / 3), 256)

        self.gate_up_proj = CastedLinear(hidden_size, inter * 2, bias=False)
        self.down_proj    = CastedLinear(inter, hidden_size, bias=False)

        # --- spectral norm용 warm-start u 벡터들 ---
        # gate_up_proj: out_features = inter * 2
        self.register_buffer("u_gate_up",
                             F.normalize(torch.randn(1, inter * 2), dim=1))
        # down_proj: out_features = hidden_size
        self.register_buffer("u_down",
                             F.normalize(torch.randn(1, hidden_size), dim=1))

        # --- 각 proj의 sigma 값 (초기값 1.0) ---
        self.register_buffer("sigma_gate_up", torch.ones(1))
        self.register_buffer("sigma_down",    torch.ones(1))
        #self.register_buffer("sigma_gate_up", torch.ones(()))
        #self.register_buffer("sigma_down",    torch.ones(()))
    def forward(self, x, constraint: bool = False):
        # 1) gate_up_proj (constraint 여부에 따라 분기)
        if constraint:
            gate_up = self.gate_up_proj.forward_constraint(x, self.sigma_gate_up)
        else:
            gate_up = self.gate_up_proj(x)

        gate, up = gate_up.chunk(2, dim=-1)

        # 2) down_proj (constraint 여부에 따라 분기)
        hidden = F.silu(gate) * up
        if constraint:
            out = self.down_proj.forward_constraint(hidden, self.sigma_down)
        else:
            out = self.down_proj(hidden)

        return out
    
    # ------------------------------------------------------
    #   외부에서 네가 원할 때 sigma 업데이트할 함수
    #   (Attenion.update_sigmas랑 같은 역할)
    # ------------------------------------------------------
    @torch.no_grad()
    def update_sigmas(self, n_iter: int = 1, eps: float = 1e-12):
        """
        gate_up_proj, down_proj의 spectral norm σ를
        power iteration으로 근사해서
        self.sigma_gate_up, self.sigma_down에 저장.
        self.u_gate_up, self.u_down은 warm-start용으로 업데이트.
        """
        W_gate = self.gate_up_proj.weight  # (2*inter, hidden_size)
        self.sigma_gate_up, self.u_gate_up = self._power_iteration(
            W_gate, self.u_gate_up, n_iter=n_iter, eps=eps
        )

        W_down = self.down_proj.weight     # (hidden_size, inter)
        self.sigma_down, self.u_down = self._power_iteration(
            W_down, self.u_down, n_iter=n_iter, eps=eps
        )

    @staticmethod
    @torch.no_grad()
    def _power_iteration(
        W: torch.Tensor,
        u: torch.Tensor,
        n_iter: int = 1,
        eps: float = 1e-12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        W: (out_features, in_features)
        u: (1, out_features) - warm-start vector
        반환: (sigma, u_new)
        """
        device = W.device
        dtype = W.dtype

        if u.device != device or u.dtype != dtype:
            u = u.to(device=device, dtype=dtype)

        _u = u
        for _ in range(n_iter):
            v = F.normalize(_u @ W, dim=1, eps=eps)     # (1, in_features)
            _u = F.normalize(v @ W.t(), dim=1, eps=eps) # (1, out_features)

        sigma = torch.sum((_u @ W) * v)  # scalar
        sigma = sigma.detach().clamp_min(eps)

        return sigma, _u.detach()

def rms_norm(hidden_states: torch.Tensor, variance_epsilon: float) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)

    variance = hidden_states.square().mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)
    return hidden_states.to(input_dtype)
