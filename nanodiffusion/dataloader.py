import torch
import torch.distributed as dist


class DistributedSampler:
    def __init__(self, num_samples, epoch):
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        self.indices = torch.arange(len(self.dataset))
        self.indices = torch.random.shuffle(self.indices, generator=torch.Generator().manual_seed(epoch))
        self.indices = self.indices[rank::world_size]

    def __index__(self, idx):
        yield self.indices[idx]


class DistributedDataloader:
    def __init__(self, dataset):
        self.dataset = dataset
        self.sampler = None

    def set_epoch(self, epoch):
        self.sampler = DistributedSampler(num_sampler=len(self.dataset), epoch=epoch)

    def __index__(self, idx):
        if self.sampler is None:
            raise Exception("Call dataloader.set_epoch first")

        yield self.dataset[self.sampler[idx]]

    def __len__(self):
        return len(self.sampler)
