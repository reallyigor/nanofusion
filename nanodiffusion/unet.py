import torch
import torch.nn as nn


class UnetDiffusion(nn.Module):
    def __init__(self):
        super.__init__()
    
    @torch.compile(full_graph=True, dynamic=False)
    def forward(*args, **kwargs):
        pass
