import torch


class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    img_size = 32
    img_channels = 3
    num_samples = 1800  
    max_seq_len = 5    

    vocab = [
        "<PAD>", "<NULL>",
        "red", "green", "blue", "yellow",
        "circle", "square", "triangle",
        "left", "center", "right",
    ]
    vocab_size = len(vocab)
    token2id = {word: idx for idx, word in enumerate(vocab)}
    pad_id = 0
    null_id = 1

    base_ch = 32       
    time_dim = 128
    text_dim = 128
    num_heads = 4

    timesteps = 250          
    beta_start = 1e-4
    beta_end = 0.045         

    batch_size = 32
    epochs = 50                
    lr = 3e-4
    cfg_drop_prob = 0.1     
    cfg_scale = 3.0            

    checkpoint_path = "mini_ddpm.pt"