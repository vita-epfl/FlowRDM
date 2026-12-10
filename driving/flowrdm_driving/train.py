"""Post-training of the expert on the scored plans (paper, App. F).

    python -m flowrdm_driving.train --recipe recipes/flowrdm.yaml --library <library> --policy <module>:<factory> \
        --out <run_dir> --seed 44

``<module>:<factory>`` names a function that returns an ``ExpertPolicy`` (``policy.py``); ``flowrdm_driving.toy:policy``
is the toy implementation. A recipe sets the method and its settings (``Recipe``). Every update takes
``rows_per_update`` rows, one forward of the expert per row, with AdamW, a warm-up and a cosine schedule, and gradient
clipping; 101 updates of 256 rows are one pass over the 25,662 scored plans of the paper. Started under ``torchrun``
the rows of an update are divided over the processes and the gradients averaged; the paper's runs used 8 GPUs with 32
rows each.
"""

import argparse
import dataclasses
import importlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import yaml

from . import losses
from .groups import centered_advantages
from .rows import cached_state_index, fresh_noise, learning_rate, list_rows, update_rows

METHODS = ("flowrdm", "nft", "flow_grpo", "fpo", "flow_matching")
TARGETS = ("plan", "recorded")


@dataclasses.dataclass
class Recipe:
    method: str = "flowrdm"
    directions: str | None = None    # flowrdm: the folder <library>/directions/<directions>
    target: str = "plan"             # flow_matching: "plan" (the passing plan itself) or "recorded" (the recorded trajectory)
    updates: int = 101
    rows_per_update: int = 256
    learning_rate: float = 4.0e-4
    warmup: float = 0.04
    min_learning_rate: float = 0.01  # floor of the cosine, as a factor of learning_rate
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    step_size: float = 1.0           # flowrdm: eta, the factor of the unit-RMS group direction in the velocity target
    trust_region: float = 1.0e-5     # flowrdm: bound on the reference-sampler KL (delta)
    reference_noise: float = 0.8     # flowrdm: noise level of the reference sampler of the trust region
    nft_beta: float = 1.0
    grpo_noise_level: float = 0.7    # flow_grpo: noise level of the sampler that produced the chains
    grpo_clip_range: float = 1.0e-4
    grpo_kl_weight: float = 0.04
    fpo_clip: float = 0.01
    fpo_huber_delta: float = 1.0
    advantage_clip: float = 5.0      # flow_grpo, fpo

    @classmethod
    def load(cls, path):
        with open(path) as f:
            values = yaml.safe_load(f)
        fields = {field.name for field in dataclasses.fields(cls)}
        if set(values) - fields:
            raise ValueError(f"unknown recipe keys {sorted(set(values) - fields)}; allowed={sorted(fields)}")
        for field in dataclasses.fields(cls):  # YAML reads a number such as 1e-5 as text: convert to the type of the field
            kind = type(field.default)
            if field.name in values and kind in (int, float) and not isinstance(values[field.name], bool):
                try:
                    values[field.name] = kind(values[field.name])
                except (TypeError, ValueError):
                    raise ValueError(f"recipe key {field.name} needs a number, got {values[field.name]!r}") from None
        recipe = cls(**values)
        if recipe.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if recipe.target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}")
        if recipe.method == "flowrdm" and not recipe.directions:
            raise ValueError("the flowrdm method needs the directions of the recipe")
        return recipe


class Library:
    """The rows of a library and the tensors of each row for a recipe."""

    def __init__(self, path, recipe, seed):
        self.path, self.recipe, self.seed = path, recipe, seed
        self.rows = list_rows(path, passing_only=recipe.method == "flow_matching")
        self.cache = (None, None)
        if recipe.method in ("flow_grpo", "fpo"):
            states = sorted({state for state, _ in self.rows})
            index = {state: i for i, state in enumerate(states)}
            rewards = torch.tensor([float(self.group(state)["rewards"][plan]) for state, plan in self.rows])
            groups = torch.tensor([index[state] for state, _ in self.rows])
            self.advantages = centered_advantages(rewards, groups, len(states), clip=recipe.advantage_clip).float()

    def group(self, state):
        if self.cache[0] != state:
            self.cache = (state, dict(np.load(os.path.join(self.path, "groups", state + ".npz"))))
        return self.cache[1]

    def item(self, row, generator):
        state, plan = self.rows[row]
        recipe, group = self.recipe, self.group(state)
        chain, times = torch.from_numpy(group["chain"][plan]).float(), group["times"]
        item = {"state": state}
        if recipe.method in ("flowrdm", "flow_grpo"):
            j = cached_state_index(row, len(times) - 1)
            item.update(x=chain[j], t=float(times[j]), dt=float(times[j + 1] - times[j]))
            if recipe.method == "flowrdm":
                side = np.load(os.path.join(self.path, "directions", recipe.directions, state + ".npz"))
                item["direction"] = torch.from_numpy(side["direction"]).float() * float(bool(side["active"]))
            else:
                item.update(next=chain[j + 1], advantage=self.advantages[row], sigma_max=1.0 - float(times[1]))
        elif recipe.method in ("nft", "fpo"):
            t, noise = fresh_noise(self.seed, row)
            item.update(x=t * chain[-1] + (1.0 - t) * noise, t=t, target_velocity=chain[-1] - noise)
            if recipe.method == "nft":
                item["reward"] = torch.tensor(float(group["rewards"][plan] > 0.5))
            else:
                item["advantage"] = self.advantages[row]
        else:  # flow matching toward the passing plan or the recorded trajectory, at the training law of the policy
            if recipe.target == "recorded":
                target = torch.from_numpy(group["recorded"]).float()
            else:
                target = torch.from_numpy(group["plan_action"][plan]).float() if "plan_action" in group else chain[-1]
            beta = float(torch.rand((), generator=generator)) ** (1.0 / 1.5)  # a draw of Beta(1.5, 1)
            t = 0.999 - 0.999 * beta
            noise = torch.randn(target.shape, generator=generator)
            item.update(x=t * target + (1.0 - t) * noise, t=t, target=target, noise=noise)
        return item


def row_loss(policy, item, recipe, device):
    """Loss of one row and the root-mean-square change of its velocity from the base policy."""
    condition = policy.condition(item["state"])
    x = item["x"][None].to(device)
    t = torch.tensor([item["t"]], device=device)
    velocity = policy.velocity(condition, x, t)
    if recipe.method == "flow_matching":
        return losses.flow_matching_loss(velocity, item["target"][None].to(device), item["noise"][None].to(device))[0], 0.0
    with torch.no_grad():
        old = policy.velocity(condition, x, t, reference=True)
    if recipe.method == "flowrdm":
        loss = losses.flowrdm_loss(velocity, old, item["direction"][None].to(device), t, torch.tensor([item["dt"]], device=device),
                                   step_size=recipe.step_size, trust_region=recipe.trust_region, reference_noise=recipe.reference_noise)
    elif recipe.method == "nft":
        loss = losses.nft_loss(velocity, old, item["target_velocity"][None].to(device), item["reward"][None].to(device),
                               beta=recipe.nft_beta)
    elif recipe.method == "flow_grpo":
        loss = losses.flow_grpo_loss(velocity, old, x, item["next"][None].to(device), t, torch.tensor([item["dt"]], device=device),
                                     item["advantage"][None].to(device), noise_level=recipe.grpo_noise_level,
                                     clip_range=recipe.grpo_clip_range, kl_weight=recipe.grpo_kl_weight, sigma_max=item["sigma_max"])
    else:
        loss = losses.fpo_loss(velocity, old, item["target_velocity"][None].to(device), item["advantage"][None].to(device),
                               clip=recipe.fpo_clip, huber_delta=recipe.fpo_huber_delta)
    moved = float((velocity.detach().float() - old.float()).pow(2).mean().sqrt())
    return loss[0], moved


def train(policy, library_path, recipe, out, seed, device="cpu"):
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    library = Library(library_path, recipe, seed)
    parameters = list(policy.expert_parameters())
    optimizer = torch.optim.AdamW(parameters, lr=recipe.learning_rate, betas=(0.9, 0.95), weight_decay=recipe.weight_decay, eps=1e-8)
    plan = update_rows(len(library.rows), recipe.updates, recipe.rows_per_update, seed)
    generator = torch.Generator().manual_seed(seed * 1000 + rank)
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "recipe.json"), "w") as f:
            json.dump({**dataclasses.asdict(recipe), "seed": seed, "rows": len(library.rows), "processes": world}, f, indent=1)
    for update in range(recipe.updates):
        start = time.time()
        rate = learning_rate(update, recipe.updates, recipe.learning_rate, warmup=recipe.warmup, floor=recipe.min_learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        mine = plan[update][rank::world]
        total = torch.zeros(4, device=device)  # loss, movement, rows with zero loss, rows
        for row in mine:
            loss, moved = row_loss(policy, library.item(row, generator), recipe, device)
            (loss / len(mine)).backward()
            total += torch.tensor([float(loss.detach()), moved, float(loss.detach() == 0), 1.0], device=device)
        for parameter in parameters:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            if world > 1:
                dist.all_reduce(parameter.grad)
                parameter.grad /= world
        if world > 1:
            dist.all_reduce(total)
        norm = float(torch.stack([p.grad.pow(2).sum() for p in parameters]).sum().sqrt())
        if math.isfinite(norm):  # an update with a non-finite gradient is skipped
            scale = min(1.0, recipe.grad_clip / (norm + 1e-6)) if recipe.grad_clip > 0 else 1.0
            if scale < 1.0:
                for parameter in parameters:
                    parameter.grad.mul_(scale)
            optimizer.step()
        if rank == 0:
            rows = float(total[3])
            record = {"update": update + 1, "loss": float(total[0]) / rows, "velocity_change_rms": float(total[1]) / rows,
                      "zero_loss_share": float(total[2]) / rows, "learning_rate": rate, "grad_norm": norm,
                      "seconds": round(time.time() - start, 2)}
            with open(os.path.join(out, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(record) + "\n")
            print("[train] " + json.dumps(record), flush=True)
    if rank == 0:
        policy.save(os.path.join(out, f"update_{recipe.updates}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--policy", required=True, help="<module>:<factory> returning an ExpertPolicy; the factory gets the device")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=44, help="seed of the row order and of the fresh noise")
    args = parser.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    module, _, factory = args.policy.partition(":")
    policy = getattr(importlib.import_module(module), factory)(device)
    train(policy, args.library, Recipe.load(args.recipe), args.out, args.seed, device)


if __name__ == "__main__":
    main()
