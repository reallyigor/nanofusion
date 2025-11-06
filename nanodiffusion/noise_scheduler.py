import torch
import torch.functional as F


class NoiseScheduler:
    num_diffusion_steps = 1000
    sigmas = torch.linspace(num_diffusion_steps, 0, num_diffusion_steps)
    alphas = torch.tensor([1.0 - sigma for sigma in sigmas])

    def forward_diffusion_process(self, x0, t):
        sigma, alpha = self.sigmas[t], self.alphas[t]
        noise = torch.randn_line(x0)
        return noise * sigma + alpha * x0

    def sample_t(self, batch_size=1):
        return torch.randint(0, self.num_diffusion_steps, (batch_size,))

    def predict_noise(self, noisy_latent, clean_latent, t):
        sigma, alpha = self.sigmas[t], self.alphas[t]
        noise = (noisy_latent - alpha * clean_latent) / sigma
        return noise

    def compute_loss(self, predicted_noise, noisy_latent, clean_latent, t):
        target_noise = self.predict_noise(noisy_latent, clean_latent, t)
        return F.mse(predicted_noise, target_noise, reduction="mean")
