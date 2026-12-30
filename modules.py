import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float() / (half - 1)
        )
        args = t.float()[:, None] * freqs[None, :] 
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  


class TextEncoder(nn.Module):
    
    def __init__(self, vocab_size: int, embed_dim: int, max_seq_len: int, pad_id: int,
                 num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.pad_id = pad_id
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor):
        pad_mask = (tokens == self.pad_id) 
        x = self.token_emb(tokens) + self.pos_emb[:, : tokens.size(1), :]
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        return self.norm(x), pad_mask 


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))

        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))     
        h = h + self.time_mlp(t_emb)[:, :, None, None] 
        h = self.conv2(F.silu(self.norm2(h)))     
        return h + self.skip(x)


class CrossAttentionBlock(nn.Module):
    
    def __init__(self, channels: int, text_dim: int, num_heads: int = 4):
        super().__init__()
        self.norm_img = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.txt_proj = nn.Linear(text_dim, channels)
        self.norm_txt = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )

    def forward(self, x: torch.Tensor, text_emb: torch.Tensor, text_pad_mask: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        h = self.norm_img(x).reshape(B, C, H * W).transpose(1, 2)
        context = self.norm_txt(self.txt_proj(text_emb))

        attn_out, _ = self.attn(
            query=h,
            key=context,
            value=context,
            key_padding_mask=text_pad_mask,
            need_weights=False,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, C, H, W)
        return x + attn_out