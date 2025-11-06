import torch


def save_model(save_folder, diffusion_model, optimizer, ema):
    torch.save(save_folder / "diffusion_model.pth", diffusion_model.state_dict())
    torch.save(save_folder / "ema.pth", ema.state_dict())
    torch.save(save_folder / "optimizer.pth", optimizer.state_dict())
