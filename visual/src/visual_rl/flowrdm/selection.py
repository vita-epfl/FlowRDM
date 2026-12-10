"""Group selection across rollouts: prompts whose groups had unequal rewards are sampled again with new noise.

The reward spread of a prompt's group is measured whenever the prompt is sampled, so the previous rollout is a free
screen for the next one. After a rollout, ``min(#active, #inactive)`` prompts of active groups are drawn with
probability proportional to the balance of their rewards (``flowrdm.select_groups``) and put into slots of the next
rollout; the other slots take fresh prompts. While every group is active nothing is carried over. The rollout keeps
its prompts x samples and its update windows, and a carried prompt gets a new group: its old samples are not reused.

Everything is a function of the global rewards and the rollout index, so every rank derives the same slots without
communication, and the pending prompts are checkpointed with the prompt cursor.

Slots: carried prompt ``j`` goes to rank ``(j + rollout) % world``, group ``j // world`` of that rank: one carried
prompt per rank before any rank gets a second one, and the ranks that hold them rotate.
"""

import torch

from flowrdm import group_balance, select_groups


class GroupSelectionStream:
    """A PromptStream whose ``take`` puts the pending carried prompts into slots of the fresh prompt batch and whose
    ``observe`` turns the rollout's global rewards into the prompts carried into the next one."""

    def __init__(self, stream, *, world_size, samples_per_prompt):
        if type(world_size) is not int or world_size < 1 or type(samples_per_prompt) is not int or samples_per_prompt < 2:
            raise ValueError("group selection needs a positive world size and K >= 2")
        self.stream, self.world_size, self.k = stream, world_size, samples_per_prompt
        self.dataset = stream.dataset
        self._index = {id(row): i for i, row in enumerate(stream.dataset.rows)}
        self.pending: list[int] = []  # dataset rows carried into the next rollout, in draw order
        self.rounds = 0               # rollouts taken (rotates the ranks that hold the carried prompts)
        self.rows: list[int] = []     # dataset rows of the last take, in global slot order
        self.carried: list[bool] = []

    def take(self, prompt_count: int):
        rows = list(self.stream.take(prompt_count))
        if prompt_count % self.world_size:
            raise ValueError("global prompt slots must divide evenly over ranks")
        per_rank = prompt_count // self.world_size
        carried = [False] * prompt_count
        for j, index in enumerate(self.pending[:prompt_count]):
            slot = ((j + self.rounds) % self.world_size) * per_rank + j // self.world_size
            rows[slot] = self.dataset.rows[index]
            carried[slot] = True
        self.rounds += 1
        self.rows, self.carried = [self._index[id(row)] for row in rows], carried
        return tuple(rows)

    def observe(self, rewards, *, round_index):
        """Global rewards ``[G * K]`` of the rollout just taken -> the prompts of the next rollout. Returns metrics."""
        groups = len(self.rows)
        if not groups or torch.as_tensor(rewards).numel() != groups * self.k:
            raise ValueError("observe needs the global rewards of the rollout just taken")
        active, balance = group_balance(rewards, groups, self.k)
        generator = torch.Generator().manual_seed(9_000_011 * int(round_index) + 31)
        ranking, count = select_groups(rewards, groups, self.k, generator=generator)
        pending, seen = [], set()
        for i in ranking:  # a prompt sits in one slot only (the stream can repeat a prompt across an epoch boundary)
            if len(pending) == count:
                break
            if self.rows[i] not in seen:
                seen.add(self.rows[i])
                pending.append(self.rows[i])
        self.pending = pending
        was = torch.tensor(self.carried, dtype=torch.bool)
        return {
            "selection/carried": float(was.sum()), "selection/carried_active": float((was & active).sum()),
            "selection/fresh_active": float((~was & active).sum()), "selection/next": float(len(pending)),
        }

    def state_dict(self):
        return {"schema_version": 1, "stream": self.stream.state_dict(), "pending": [int(i) for i in self.pending],
                "rounds": int(self.rounds)}

    def load_state_dict(self, state):
        if set(state) != {"schema_version", "stream", "pending", "rounds"} or state["schema_version"] != 1:
            raise ValueError("group-selection state schema differs")
        pending = state["pending"]
        if (not isinstance(pending, (list, tuple)) or len(set(pending)) != len(pending)
                or any(type(i) is not int or not 0 <= i < len(self.dataset.rows) for i in pending)
                or type(state["rounds"]) is not int or state["rounds"] < 0):
            raise ValueError("invalid group-selection state")
        self.stream.load_state_dict(state["stream"])
        self.pending, self.rounds = list(pending), state["rounds"]
        self.rows, self.carried = [], []
