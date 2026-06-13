import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim)
        self.w2 = nn.Linear(dim, hidden_dim)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w3(self.dropout(F.silu(self.w1(x)) * self.w2(x)))


class Temporal_Adapter(nn.Module):
    def __init__(self, embed_dim=1024, num_heads=8, hidden_expansion=4, dropout=0.1):
        super().__init__()
        hidden_dim = embed_dim * hidden_expansion
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.swiglu = SwiGLU(embed_dim, hidden_dim, dropout)
        # Positional embedding for 10 seconds of time
        self.pos_embed = nn.Parameter(torch.randn(1, 10, embed_dim) * 0.02)

    def forward(self, x):
        x = x + self.pos_embed
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.swiglu(self.norm2(x))
        return x


class Tunable_OV_AVEL(nn.Module):
    def __init__(self, num_heads=8, hidden_expansion=4):
        super().__init__()
        self.audio_adapter = Temporal_Adapter(num_heads=num_heads, hidden_expansion=hidden_expansion)
        self.visual_adapter = Temporal_Adapter(num_heads=num_heads, hidden_expansion=hidden_expansion)
        self.bridge_norm = nn.LayerNorm(1024)
        self.cross_attn = nn.MultiheadAttention(embed_dim=1024, num_heads=num_heads, batch_first=True)

        # THE FIX: Add Temporal Smoothing
        # This acts as a moving average across the 10 seconds to stop jittery predictions
        self.temporal_conv = nn.Conv1d(in_channels=1024, out_channels=1024, kernel_size=3, padding=1, groups=1024)

    def forward(self, audio_segs, visual_segs):
        # 1. Process time internally
        a_time = self.audio_adapter(audio_segs)
        v_time = self.visual_adapter(visual_segs)

        # 2. Audio asks Vision
        attn_out, _ = self.cross_attn(query=a_time, key=v_time, value=v_time)

        # 3. Fuse
        fused = self.bridge_norm(a_time + attn_out)

        # 4. THE FIX: Apply Temporal Smoothing
        # PyTorch Conv1d expects [Batch, Channels, Time], so we permute, convolve, and permute back
        fused = fused.permute(0, 2, 1)
        fused = self.temporal_conv(fused)
        fused = fused.permute(0, 2, 1)

        return fused
