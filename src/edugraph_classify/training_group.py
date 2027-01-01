"""Single-Pod coordination for the training loop. Only rank zero owns durable output."""
from __future__ import annotations

import random
from pathlib import Path


class TrainingGroup:
    """Use a CPU group for control messages and the default NCCL group for gradients."""

    def __init__(self, group=None):
        self.group = group
        self.rank, self.size = 0, 1
        if group is not None:
            import torch.distributed as dist

            self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)
        self.primary = self.rank == 0

    def broadcast(self, value):
        if self.group is None:
            return value
        import torch.distributed as dist

        payload = [value]
        dist.broadcast_object_list(payload, src=0, group=self.group)
        return payload[0]

    def gather(self, value):
        if self.group is None:
            return [value]
        import torch.distributed as dist

        results = [None] * self.size if self.primary else None
        dist.gather_object(value, results, dst=0, group=self.group)
        return results

    def predictions(self, cohort, predict):
        """Gather bounded, strided shards without padding the last chunk or reordering IDs."""
        chunk_size = 16 * self.size if self.size > 1 else 1
        for start in range(0, len(cohort), chunk_size):
            chunk = cohort[start:start + chunk_size]
            local = [predict(row) for row in chunk[self.rank::self.size]]
            shards = self.gather(local)
            if self.primary:
                for i, row in enumerate(chunk):
                    yield {"id": row["id"], **shards[i % self.size][i // self.size]}

    def save_rng(self, directory: Path):
        if self.group is None:
            return
        import torch

        state = {"python": random.getstate(), "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state()
        states = self.gather(state)
        if self.primary:
            torch.save(states, directory / "rank-rng.pt")

    def restore_rng(self, directory: Path):
        if self.group is None:
            return
        import torch

        states = torch.load(directory / "rank-rng.pt", map_location="cpu", weights_only=True)
        if len(states) != self.size:
            raise ValueError("checkpoint RNG state count differs from the training group")
        state = states[self.rank]
        random.setstate(state["python"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda"])
