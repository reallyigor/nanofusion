import torch.distributed as dist


def get_dist_info():
    return dist.get_rank(), dist.get_world_size()
