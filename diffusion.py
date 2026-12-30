from typing import Optional
import torch
import torch.nn.functional as F


class DDPM:
    def __init__(self, cfg):
        self.cfg = cfg
        self.T = cfg.timesteps
        device = cfg.device

        self.betas = torch.linspace(cfg.beta_start, cfg.beta_end, self.T, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
        self.alpha_bar_prev = F.pad(self.alpha_bar[:-1], (1, 0), value=1.0)

        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)

        self.posterior_variance = (
            self.betas * (1.0 - self.alpha_bar_prev) / (1.0 - self.alpha_bar)
        )

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None):
        
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_ab = self.sqrt_alpha_bar[t].view(-1, 1, 1, 1)
        sqrt_omab = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1, 1)

        x_t = sqrt_ab * x0 + sqrt_omab * noise
        return x_t, noise

    @torch.no_grad()
    def p_sample_loop(self, model, tokens: torch.Tensor, null_tokens: torch.Tensor, cfg_scale: float = 3.0):
        
        model.eval()
        B = tokens.size(0)
        device = self.cfg.device

        x = torch.randn(B, self.cfg.img_channels, self.cfg.img_size, self.cfg.img_size, device=device)

        for t_idx in reversed(range(self.T)):
            t = torch.full((B,), t_idx, device=device, dtype=torch.long)

            eps_uncond = model(x, t, null_tokens)
            eps_cond = model(x, t, tokens)
            eps_pred = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

            beta_t = self.betas[t_idx]
            alpha_t = self.alphas[t_idx]
            sqrt_omab_t = self.sqrt_one_minus_alpha_bar[t_idx]

            mean = (1.0 / torch.sqrt(alpha_t)) * (x - (beta_t / sqrt_omab_t) * eps_pred)

            if t_idx > 0:
                sigma = torch.sqrt(self.posterior_variance[t_idx])
                x = mean + sigma * torch.randn_like(x)
            else:
                x = mean

        return x.clamp(-1.0, 1.0)