
import torch
import torch.nn as nn
import math

class RotaryPositionalEmbeddings(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base_freq=10000.0, scale=1.0, scaling_type="linear"):
        super().__init__()
        self.dim = dim
        self.base_freq = base_freq
        self.scale = scale
        self.scaling_type = scaling_type
        self.max_seq_len = max_seq_len
        
        # Precompute cos/sin cache
        self._update_cache(max_seq_len)

    def _update_cache(self, seq_len):
        # Allow dynamic expansion if needed, though we usually stick to max_seq_len
        # Logic for scaling:
        # Standard RoPE: theta_i = base^(-2i/d)
        
        # Linear Scaling: 
        # If we extend context by factor s, we map new positions t' to t'/s.
        # This effectively interpolates the position embeddings.
        
        # NTK-Aware Scaling:
        # Instead of scaling the positions (linear), we scale the BASE frequency.
        # base' = base * s^(dim / (dim-2))
        
        current_base = self.base_freq
        current_scale = 1.0
        
        if self.scale > 1.0:
            if self.scaling_type == "linear":
                # Scale positions: t -> t / scale
                current_scale = self.scale
            elif self.scaling_type == "ntk":
                # Scale base: base -> base'
                # alpha = scale
                # base' = base * alpha^(dim / (dim-2))
                # This ensures the high-frequency components are not interpolated (preserving local resolution)
                # while low-frequency components are interpolated (capturing long range).
                current_base = self.base_freq * (self.scale ** (self.dim / (self.dim - 2)))
        
        # Standard RoPE calculation with potentially modified base
        # Ensure we use the correct device if the module is already on GPU
        device = self.cos_cached.device if hasattr(self, 'cos_cached') else torch.device('cpu')
        
        inv_freq = 1.0 / (current_base ** (torch.arange(0, self.dim, 2, dtype=torch.float, device=device) / self.dim))
        
        t = torch.arange(seq_len, dtype=torch.float, device=device)
        
        # Apply Linear Scaling if active
        if self.scaling_type == "linear" and self.scale > 1.0:
            t = t / current_scale
            
        freqs = torch.einsum('i,j->ij', t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        
        # Register as buffer to avoid weight updates
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [batch, seq_len, heads, head_dim] 
        # But usually RoPE is applied to (q, k) which are [batch, seq_len, heads, head_dim]
        # Our cache is [seq_len, dim]
        
        if seq_len > self.cos_cached.shape[0]:
            self._update_cache(seq_len)
            
        return self.cos_cached[:seq_len, ...], self.sin_cached[:seq_len, ...]

def apply_rotary_emb(x, cos, sin):
    # x: [batch, seq_len, heads, head_dim]
    # cos, sin: [seq_len, head_dim] -> broadcast to [batch, seq_len, heads, head_dim]
    
    # split x into half
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    
    # rotate
    # [-x2, x1]
    neg_x2 = -x2
    
    # standard rope formula:
    # (x1 * cos - x2 * sin, x1 * sin + x2 * cos)
    # This assumes cos/sin are repeated for Real/Imag parts. 
    # Our _update_cache created [freqs, freqs], so cos/sin match [head_dim].
    
    cos = cos.unsqueeze(0).unsqueeze(2) # [1, seq, 1, dim]
    sin = sin.unsqueeze(0).unsqueeze(2)
    
    return (x * cos) + (torch.cat([neg_x2, x1], dim=-1) * sin)
