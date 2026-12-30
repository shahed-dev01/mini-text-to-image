import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from modules import SinusoidalTimeEmbedding, TextEncoder, ResBlock, CrossAttentionBlock


class MiniUNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        c = cfg.base_ch       
        t_dim = cfg.time_dim 
        txt_dim = cfg.text_dim

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(t_dim),
            nn.Linear(t_dim, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        self.text_encoder = TextEncoder(
            vocab_size=cfg.vocab_size,
            embed_dim=txt_dim,
            max_seq_len=cfg.max_seq_len,
            pad_id=cfg.pad_id,
            num_heads=cfg.num_heads,
            num_layers=2,
        )

        self.init_conv = nn.Conv2d(cfg.img_channels, c, kernel_size=3, padding=1)

        self.down1 = ResBlock(c, c, t_dim)
        self.downsample1 = nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1)

        self.down2 = ResBlock(c * 2, c * 2, t_dim)
        self.downsample2 = nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1)

        self.mid_block1 = ResBlock(c * 4, c * 4, t_dim)
        self.mid_attn = CrossAttentionBlock(c * 4, txt_dim, cfg.num_heads)
        self.mid_block2 = ResBlock(c * 4, c * 4, t_dim)

        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up1 = ResBlock(c * 4 + c * 2, c * 2, t_dim)  
        self.up1_attn = CrossAttentionBlock(c * 2, txt_dim, cfg.num_heads)

        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.up2 = ResBlock(c * 2 + c, c, t_dim) 

        self.out_norm = nn.GroupNorm(num_groups=8, num_channels=c)
        self.out_conv = nn.Conv2d(c, cfg.img_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        text_emb, text_pad_mask = self.text_encoder(tokens)

        h0 = self.init_conv(x)                
        h1 = self.down1(h0, t_emb)        
        h = self.downsample1(h1)             

        h2 = self.down2(h, t_emb)          
        h = self.downsample2(h2)          

        h = self.mid_block1(h, t_emb)     
        h = self.mid_attn(h, text_emb, text_pad_mask)
        h = self.mid_block2(h, t_emb)   

        h = self.upsample1(h)         
        h = torch.cat([h, h2], dim=1)    
        h = self.up1(h, t_emb)           
        h = self.up1_attn(h, text_emb, text_pad_mask)

        h = self.upsample2(h)              
        h = torch.cat([h, h1], dim=1)    
        h = self.up2(h, t_emb)      

        return self.out_conv(F.silu(self.out_norm(h))) 