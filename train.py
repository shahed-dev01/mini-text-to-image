import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config
from dataset import ShapesDataset, make_null_tokens
from unet import MiniUNet
from diffusion import DDPM


def train():
    cfg = Config()
    print(f"Device: {cfg.device}")

    dataset = ShapesDataset(cfg)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    model = MiniUNet(cfg).to(cfg.device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,} (~{total_params * 4 / 1e6:.2f} MB weights)")

    ddpm = DDPM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0

        for images, tokens in loader:
            images = images.to(cfg.device)
            tokens = tokens.to(cfg.device)
            B = images.size(0)
            drop_mask = torch.rand(B, device=cfg.device) < cfg.cfg_drop_prob
            if drop_mask.any():
                null_tok = make_null_tokens(B, cfg, cfg.device)
                tokens = torch.where(drop_mask.unsqueeze(1), null_tok, tokens)

            t = torch.randint(0, cfg.timesteps, (B,), device=cfg.device).long()

            x_t, true_noise = ddpm.q_sample(images, t)
            pred_noise = model(x_t, t, tokens)
            loss = F.mse_loss(pred_noise, true_noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * B

        avg_loss = total_loss / len(dataset)
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(f"Epoch [{epoch:02d}/{cfg.epochs}] | Avg MSE Loss: {avg_loss:.5f}")

    torch.save(model.state_dict(), cfg.checkpoint_path)
    print(f"Saved checkpoint: {cfg.checkpoint_path}")


if __name__ == "__main__":
    train()