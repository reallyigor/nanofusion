import os
from pathlib import Path

import torch
import wandb
from tqdm import tqdm

from nanodiffusion.checkpointing import save_model
from nanodiffusion.clip import CLIP
from nanodiffusion.common import EMA, DummyWandb, RunningMean, print0
from nanodiffusion.dataloader import DistributedDataloader
from nanodiffusion.dataset import ImageTextDataset
from nanodiffusion.diffusion import UnetDiffusion
from nanodiffusion.eval import evaluate_model
from nanodiffusion.noise_scheduler import NoiseScheduler
from nanodiffusion.optmizer import DistributedOptimizer
from nanodiffusion.vae import TAESD as VAE

device = "cpu"
run = "dummy"
main_checkpoints_folder = Path(os.environ.get("CHECKPOINTS_FOLDER"))
grad_accumulation_steps = 1
num_epochs = 10
log_every = 10
checkpoint_every = 1000
ema_coefficient = 0.99
drop_condition_p = 0.1

vae = VAE().eval()
text_encoder = CLIP().eval()
diffusion_model = UnetDiffusion()
dataset = ImageTextDataset()
dataloader = DistributedDataloader(dataset)
optimizer = DistributedOptimizer()
noise_scheduler = NoiseScheduler()
ema = EMA(ema_coefficient)

use_dummy_wandb = True
config_keys = [k for k, v in globals().items() if not k.startswith("_") and isinstance(v, (int, float, bool, str))]
user_config = {k: globals()[k] for k in config_keys}
wandb = DummyWandb() if use_dummy_wandb else wandb.init(project="nanodiffusion", name=run, config=user_config)
running_train_metrics = RunningMean()

if not use_dummy_wandb:
    vae.compile()
    print0("Using compiled VAE")

    text_encoder.compile()
    print0("Using compiled text encoder")

    diffusion_model.compile()
    print0("Using compiled diffusion model")


global_step, epoch = 0, 0
for epoch in tqdm(num_epochs):
    dataloader.set_epoch(epoch)

    for step, sample in enumerate(tqdm(dataloader())):
        prompt, image = sample["prompt"], sample["image"]

        if torch.rand() < drop_condition_p:
            prompt = ""

        with torch.no_grad():
            latent_prompt = text_encoder.encode(prompt)
            clean_latent = vae.encode(image)

        t = noise_scheduler.sample_t(batch_size=clean_latent.size(0))
        noisy_latent = noise_scheduler.forward_diffusion_process(clean_latent, t)

        predicted_noise = diffusion_model(noisy_latent, t)

        loss = noise_scheduler.compute_loss(predicted_noise, noisy_latent, clean_latent, t)
        loss = loss.mean()
        loss.backward()

        global_step += 1

        if global_step % grad_accumulation_steps == 0:
            optimizer.step()
            ema.update(diffusion_model.state_dict())

        running_train_metrics.update(f"loss", loss.item())

        if global_step % log_every == 0:
            wandb.log(**running_train_metrics)
            running_train_metrics.clear()
            print0(f"Sent logs to wandb at step {global_step}")

        if global_step % checkpoint_every == 0:
            print0(f"Saving model...")
            save_folder = main_checkpoints_folder / f"epoch_{epoch}_step_{global_step}/"
            save_model(save_folder, diffusion_model, optimizer, ema)
            print0(f"Saved model under:  {save_folder}")

    print0(f"Finished epoch {epoch}")
    print0(f"Starting validaition")

    # results = evaluate_model(diffusion_model, vae, text_encoder, eval_dataloader)
