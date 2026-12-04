"""Budget-matched waypoint BC and conditional action diffusion for the V5 controller."""

import math

import numpy as np
import torch
from torch import nn


ACTION_SIZE = 8 * 3
OFFSET_SCALE = 0.03
TIMESTEPS = 16
SCENE_INPUTS = 6
CONDITION_SIZE = SCENE_INPUTS + ACTION_SIZE + 1
WIDTH = 64
KINDS = ("bc", "diffusion")


def offsets_teacher(spec, candidate):
    """Synthetic teacher with small grasp alignment and geometry-dependent clearance."""
    detected = np.asarray(candidate, dtype=np.float64)
    actual = np.asarray(spec.positions[spec.target], dtype=np.float64)
    offsets = np.zeros((8, 3))
    offsets[:4, :2] = actual[:2] - detected[:2]
    crossing = np.sign(spec.goal[1]) != np.sign(detected[1])
    direction = np.sign(spec.goal[1] - detected[1])
    offsets[3] += [0.009 * direction, 0.006 * direction, 0.025 if crossing else 0.008]
    offsets[4] += [-0.008 * direction, -0.006 * direction, 0.025 if crossing else 0.008]
    return offsets


def condition(pick, goal, retrieved=None):
    pick = np.asarray(pick)
    goal = np.asarray(goal)
    scene = np.r_[pick[:2] / 0.2, goal[:2] / 0.2, (goal[:2] - pick[:2]) / 0.3]
    demonstration = np.zeros(ACTION_SIZE) if retrieved is None else np.asarray(retrieved.offsets).ravel()
    return np.r_[scene, demonstration / OFFSET_SCALE, float(retrieved is not None)].astype(np.float32)


class WaypointPolicy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"Unknown trajectory policy {kind}")
        self.kind = kind
        inputs = CONDITION_SIZE + (ACTION_SIZE + 1 if kind == "diffusion" else 0)
        self.net = nn.Sequential(
            nn.Linear(inputs, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, ACTION_SIZE),
        )
        grid = torch.linspace(0, 1, TIMESTEPS + 1)
        alpha = torch.cos(((grid + 0.008) / 1.008) * math.pi / 2).square()
        alpha = alpha / alpha[0]
        beta = (1 - alpha[1:] / alpha[:-1]).clamp(0.0001, 0.999)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def denoise(self, context, noisy, step):
        time = step.to(context.dtype)[:, None] / (TIMESTEPS - 1)
        return self.net(torch.cat([context, noisy, time], dim=-1))

    def loss(self, context, target, rng):
        if self.kind == "bc":
            return (self.net(context) - target).square().mean()
        step = torch.randint(TIMESTEPS, (len(context),), generator=rng)
        alpha = self.alpha_bar[step, None]
        noise = torch.randn(target.shape, generator=rng)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        prediction = self.denoise(context, noisy, step)
        return (prediction - target).square().mean()

    @torch.inference_mode()
    def predict(self, context, seed):
        context = torch.as_tensor(np.asarray(context), dtype=torch.float32)
        if self.kind == "bc":
            output = self.net(context)
        else:
            rng = torch.Generator().manual_seed(seed)
            output = torch.randn((len(context), ACTION_SIZE), generator=rng)
            for step in range(TIMESTEPS - 1, -1, -1):
                alpha = self.alpha_bar[step]
                indices = torch.full((len(context),), step, dtype=torch.long)
                previous = self.alpha_bar[step - 1] if step else output.new_tensor(1.0)
                denoised = self.denoise(context, output, indices).clamp(-1, 1)
                epsilon = (output - alpha.sqrt() * denoised) / (1 - alpha).sqrt()
                output = previous.sqrt() * denoised + (1 - previous).sqrt() * epsilon
        return (OFFSET_SCALE * output.clamp(-1, 1)).reshape(-1, 8, 3).numpy()


def train(kind, conditions, offsets, *, seed, updates, batch_size):
    torch.manual_seed(seed)
    model = WaypointPolicy(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    batch_rng = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator().manual_seed(seed + 100000)
    context = torch.tensor(np.asarray(conditions), dtype=torch.float32)
    target = torch.tensor(np.asarray(offsets), dtype=torch.float32).reshape(-1, ACTION_SIZE)
    target = target / OFFSET_SCALE
    curve = []
    for update in range(1, updates + 1):
        indices = torch.randint(len(target), (batch_size,), generator=batch_rng)
        loss = model.loss(context[indices], target[indices], noise_rng)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update == 1 or update == updates or update % 100 == 0:
            curve.append({"update": update, "normalized_mse": float(loss.detach())})
    return model.eval(), curve


def load_policy(checkpoint):
    data = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = WaypointPolicy(data["kind"])
    model.load_state_dict(data["weights"])
    return model.eval()
