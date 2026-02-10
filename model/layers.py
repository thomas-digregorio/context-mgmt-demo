
import torch
import torch.nn as nn
import torch.nn.functional as F
from .rope import apply_rotary_emb

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.net(x)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim, n_heads, max_seq_len, rope):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.rope = rope
        
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        
    def forward(self, x, mask=None, use_cache=False, kv_cache=None):
        # x: [batch, seq, dim]
        B, L, D = x.shape
        
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim)
        
        # RoPE
        # For inference with cache, we need to know the correct position of new tokens.
        # If kv_cache is provided, it contains past keys/values.
        # The current 'x' is usually just the new tokens (e.g. L=1).
        # We need to compute RoPE based on total_len = past_len + L
        
        past_len = 0
        if kv_cache is not None:
             past_len = kv_cache[0].shape[2] # [B, H, L_past, D]
        
        total_len = past_len + L
        
        # Get RoPE for the *current* positions
        # self.rope returns cached cos/sin up to max_seq_len
        # We need the slice corresponding to [past_len : total_len]
        cos, sin = self.rope(x, seq_len=total_len)
        
        # Slice for current positions
        cos = cos[past_len:total_len]
        sin = sin[past_len:total_len]
        
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        
        # KV Cache Update
        if use_cache:
            # Transpose to [B, H, L, D] for storage
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            
            if kv_cache is not None:
                k_past, v_past = kv_cache
                k = torch.cat([k_past, k], dim=2)
                v = torch.cat([v_past, v], dim=2)
            
            new_kv_cache = (k, v)
        else:
            # Standard training mode
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            new_kv_cache = None

        # q is still [B, L, H, D], transpose to [B, H, L, D]
        q = q.transpose(1, 2)

        # Attention
        # Scaled dot product
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        
        if mask is not None:
             # If using cache, mask needs to handle the full sequence length (past + current)
             # But usually for inference (L=1), we attend to everything in past, so no mask or causal mask is trivial (all 1s)
             # If training (L > 1) and no cache, mask works as usual.
             
             # Simplified: If mask provided, assume it matches att shape or broadcasts
             # If we are in inference mode (use_cache=True, L=1), we usually don't pass a mask 
             # because we can attend to everything previously generated.
             # Only if L > 1 (prefill) we need causal mask.
             pass

        # Apply mask if shapes align. 
        # For L=1 inference, mask might be None or standard.
        if mask is not None and att.shape[-2] == mask.shape[-2] and att.shape[-1] == mask.shape[-1]:
             att = att.masked_fill(mask == 0, float('-inf'))
            
        att = F.softmax(att, dim=-1)
        y = att @ v # [B, H, L, D]
        
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(y), new_kv_cache

import math
