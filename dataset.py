import random
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

from config import Config

COLORS = {
    "red": (230, 50, 50),
    "green": (40, 200, 70),
    "blue": (50, 100, 240),
    "yellow": (245, 220, 40),
}
SHAPES = ["circle", "square", "triangle"]
POSITIONS = {"left": 8, "center": 16, "right": 24}
BG_COLOR = (20, 22, 28)


def encode_prompt(prompt: str, cfg: Config) -> torch.Tensor:
    words = prompt.lower().strip().split()
    ids = [cfg.token2id[w] for w in words if w in cfg.token2id][: cfg.max_seq_len]
    if not ids:
        ids = [cfg.null_id]  
    ids += [cfg.pad_id] * (cfg.max_seq_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def make_null_tokens(batch_size: int, cfg: Config, device: str) -> torch.Tensor:
    tokens = torch.full(
        (batch_size, cfg.max_seq_len), cfg.pad_id, dtype=torch.long, device=device
    )
    tokens[:, 0] = cfg.null_id
    return tokens


def draw_shape(color_name: str, shape_name: str, pos_name: str, img_size: int, rng: random.Random) -> np.ndarray:
    img = Image.new("RGB", (img_size, img_size), BG_COLOR)
    draw = ImageDraw.Draw(img)

    cx = POSITIONS[pos_name] + rng.randint(-1, 1)
    cy = img_size // 2 + rng.randint(-3, 3)
    r = rng.randint(5, 6)
    rgb = COLORS[color_name]

    if shape_name == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb)
    elif shape_name == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb)
    elif shape_name == "triangle":
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=rgb)

    return np.array(img, dtype=np.uint8) 


class ShapesDataset(Dataset):
    def __init__(self, cfg: Config, seed: int = 42):
        self.cfg = cfg
        rng = random.Random(seed)
        combos = [(c, s, p) for c in COLORS for s in SHAPES for p in POSITIONS]
        per_combo = max(1, cfg.num_samples // len(combos))

        self.images = []
        self.tokens = []
        for c, s, p in combos:
            prompt = f"{c} {s} {p}"
            tok = encode_prompt(prompt, cfg)
            for _ in range(per_combo):
                self.images.append(draw_shape(c, s, p, cfg.img_size, rng))
                self.tokens.append(tok)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        arr = self.images[idx].astype(np.float32) / 255.0
        arr = arr * 2.0 - 1.0
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return img_tensor, self.tokens[idx]