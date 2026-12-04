"""Train two lateral-waypoint policies with matched examples, batches and updates."""

import math

import numpy as np
import torch
from torch import nn


STEPS = 16
WIDTH = 48
KINDS = ("bc", "diffusion")


def features(observation, goal, demonstration=None):
    pick = np.asarray(observation["pick"])
    center = np.asarray(observation["center"])
    scene = np.r_[(np.asarray(goal)[:2] - pick[:2]) / 0.25,
                  (center[:2] - pick[:2]) / 0.15, observation["blocked_lane"]]
    demo = np.zeros(2) if demonstration is None else demonstration["lane"]
    return np.r_[scene, demo, float(demonstration is not None)].astype(np.float32)


class RoutePolicy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Unknown route model: {kind}")
        self.kind = kind
        inputs = 8 if kind == "bc" else 11
        self.network = nn.Sequential(nn.Linear(inputs, WIDTH), nn.SiLU(),
                                     nn.Linear(WIDTH, WIDTH), nn.SiLU(),
                                     nn.Linear(WIDTH, 2))
        alpha = torch.cos(((torch.linspace(0, 1, STEPS + 1) + 0.008) / 1.008) * math.pi / 2).square()
        alpha = alpha / alpha[0]
        self.register_buffer("alpha_bar", torch.cumprod((alpha[1:] / alpha[:-1]).clamp(0.001, 0.9999), 0))

    def denoise(self, context, noisy, step):
        time = step.to(context.dtype)[:, None] / (STEPS - 1)
        return self.network(torch.cat((context, noisy, time), dim=-1))

    def loss(self, context, target, noise_rng):
        if self.kind == "bc":
            return (self.network(context) - target).square().mean()
        time = torch.randint(STEPS, (len(context),), generator=noise_rng)
        alpha = self.alpha_bar[time, None]
        noise = torch.randn(target.shape, generator=noise_rng)
        corrupted = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        prediction = self.denoise(context, corrupted, time)
        return (prediction - target).square().mean()

    @torch.inference_mode()
    def predict(self, context, seed):
        context = torch.as_tensor(np.asarray(context), dtype=torch.float32)
        if self.kind == "bc":
            output = self.network(context)
        else:
            rng = torch.Generator().manual_seed(seed)
            output = torch.randn((len(context), 2), generator=rng)
            for step in range(STEPS - 1, -1, -1):
                alpha = self.alpha_bar[step]
                previous = self.alpha_bar[step - 1] if step else output.new_tensor(1.0)
                time = torch.full((len(context),), step, dtype=torch.long)
                denoised = self.denoise(context, output, time).clamp(-1, 1)
                epsilon = (output - alpha.sqrt() * denoised) / (1 - alpha).sqrt()
                output = previous.sqrt() * denoised + (1 - previous).sqrt() * epsilon
        return output.clamp(-1, 1).numpy()


def fit(kind, examples, *, seed, updates, batch_size):
    torch.manual_seed(seed)
    policy = RoutePolicy(kind)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.002)
    batches = torch.Generator().manual_seed(seed)
    noise = torch.Generator().manual_seed(seed + 81000)
    context = torch.as_tensor(np.stack([x for x, _ in examples]), dtype=torch.float32)
    target = torch.as_tensor(np.stack([y for _, y in examples]), dtype=torch.float32)
    curve = []
    for update in range(1, updates + 1):
        chosen = torch.randint(len(target), (batch_size,), generator=batches)
        loss = policy.loss(context[chosen], target[chosen], noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update == 1 or update % 100 == 0 or update == updates:
            curve.append({"update": update, "loss": float(loss.detach())})
    return policy.eval(), curve
