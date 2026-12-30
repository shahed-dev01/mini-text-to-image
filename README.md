# Mini Text-to-Image (Conditional DDPM)

A lightweight (~1.45M parameter) conditional diffusion model built from scratch in PyTorch. Designed to run on CPU (8 GB RAM) using a synthetic 32×32 shapes dataset with cross-attention and classifier-free guidance (CFG).

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
1. Train the model:
   ```bash
   python train.py
   ```
2. Generate an image from a prompt (e.g. `red circle left`):
   ```bash
   python generate.py
   ```

# Demo Image:
1. Yellow Triangle
<img width="256" height="256" alt="image" src="https://github.com/user-attachments/assets/2a4f6b3f-9128-447f-bc7e-7316a5b0387e" />
