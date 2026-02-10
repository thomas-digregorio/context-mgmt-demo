
import torch
import torch.nn as nn
from .layers import CausalSelfAttention, FeedForward, RMSNorm
from .rope import RotaryPositionalEmbeddings

class TinyTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.vocab_size = config['tokenizer']['vocab_size']
        self.dim = config['model']['dim']
        self.n_layers = config['model']['n_layers']
        self.n_heads = config['model']['n_heads']
        self.max_len = config['model']['max_seq_len']
        
        self.embed = nn.Embedding(self.vocab_size, self.dim)
        
        # RoPE
        self.rope = RotaryPositionalEmbeddings(
            dim=self.dim // self.n_heads, # Apply to head dim
            max_seq_len=self.max_len,
            base_freq=config['rope']['base_freq'],
            scale=config['rope']['scale'],
            scaling_type=config['rope'].get('scaling_type', 'linear')
        )
        
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': CausalSelfAttention(self.dim, self.n_heads, self.max_len, self.rope),
                'ffn': FeedForward(self.dim, self.dim * 4),
                'norm1': RMSNorm(self.dim),
                'norm2': RMSNorm(self.dim)
            }) for _ in range(self.n_layers)
        ])
        
        self.norm_f = RMSNorm(self.dim)
        self.lm_head = nn.Linear(self.dim, self.vocab_size, bias=False)
        
        # Tie weights
        self.lm_head.weight = self.embed.weight

    def forward(self, x, targets=None, use_cache=False, kv_caches=None):
        # x: [B, L]
        B, L = x.shape
        h = self.embed(x)
        
        # Causal Mask (needed only if L > 1)
        mask = None
        if L > 1:
            mask = torch.tril(torch.ones(L, L, device=x.device)).view(1, 1, L, L)
        
        new_kv_caches = []
        
        for i, layer in enumerate(self.layers):
            # Pre-norm architecture
            h_norm = layer['norm1'](h)
            
            # Get cache for this layer
            layer_cache = kv_caches[i] if kv_caches is not None else None
            
            # Attention with Cache
            attn_out, new_cache = layer['attn'](h_norm, mask=mask, use_cache=use_cache, kv_cache=layer_cache)
            h = h + attn_out
            new_kv_caches.append(new_cache)
            
            h_norm2 = layer['norm2'](h)
            h = h + layer['ffn'](h_norm2)
            
        logits = self.norm_f(h)
        logits = self.lm_head(logits) # [B, L, V]
        
        loss = None
        if targets is not None:
            # Flatten
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
            
        return logits, loss, new_kv_caches

import torch.nn.functional as F
