from typing import Optional
import numpy as np
from PIL import Image
import torch

from config import Config
from dataset import encode_prompt, make_null_tokens
from unet import MiniUNet
from diffusion import DDPM


def generate_image(prompt: str, out_path: str = "output.png", cfg_scale: Optional[float] = None):
    cfg = Config()
    scale = cfg.cfg_scale if cfg_scale is None else cfg_scale

    model = MiniUNet(cfg).to(cfg.device)
    state = torch.load(cfg.checkpoint_path, map_location=cfg.device, weights_only=True)
    model.load_state_dict(state)

    ddpm = DDPM(cfg)
    tokens = encode_prompt(prompt, cfg).unsqueeze(0).to(cfg.device)
    null_tokens = make_null_tokens(1, cfg, cfg.device)             

    x = ddpm.p_sample_loop(model, tokens, null_tokens, cfg_scale=scale)

    x = (x[0] + 1.0) / 2.0
    arr = (x.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    Image.fromarray(arr).resize((256, 256), Image.NEAREST).save(out_path)
    print(f"Prompt: '{prompt}' -> saved to {out_path}")


if __name__ == "__main__":
    prompt = input("Write Prompt (e.g: red circle left): ")
    generate_image(prompt, out_path="generated.png")