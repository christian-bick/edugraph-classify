"""One image forward pass with a versioned head and partially observed BCE loss.

Only observed label decisions enter the loss. Shared language adapters can still
transfer learning between tasks; an inactive lens contributes no data-loss term.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from .learning_data import write_json
from .multilabel import OBJECTIVE, OutputPolicy
from .self_hosted_training import load_language_qlora, model_batch, trainable_audit

HEAD_FILE = "classifier_head.safetensors"
POLICY_FILE = "multilabel.json"


def masked_bce_with_logits(logits, targets, mask, *, reduction="mean"):
    """Exclude unobserved values before BCE, including nonfinite masked values.

    Multiplying an already computed loss by zero is insufficient: NaN/Inf could
    contaminate the loss and its gradient. Empty supervision is a connected zero.
    """
    if logits.shape != targets.shape or logits.shape != mask.shape or mask.dtype != torch.bool:
        raise ValueError("masked BCE needs matching logits, targets and boolean mask shapes")
    if reduction not in ("mean", "sum"):
        raise ValueError("masked BCE reduction must be mean or sum")
    observed_logits, observed_targets = logits[mask], targets[mask]
    if not torch.isfinite(observed_logits).all() or not torch.isfinite(observed_targets).all():
        raise ValueError("nonfinite supervised logits or targets")
    if not ((observed_targets == 0) | (observed_targets == 1)).all():
        raise ValueError("supervised multilabel targets must be binary")
    if not observed_logits.numel():
        return observed_logits.sum()
    return F.binary_cross_entropy_with_logits(observed_logits.float(), observed_targets.float(), reduction=reduction)


def validate_saved_head(path: Path, policy: OutputPolicy, hidden_size: int):
    """Check a local head before loading a large base model or mutating adapters."""
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    for name in (HEAD_FILE, POLICY_FILE):
        if not (path / name).is_file():
            raise ValueError(f"multilabel adapter lacks {name}")
    recorded = OutputPolicy.from_mapping(json.loads((path / POLICY_FILE).read_text(encoding="utf-8")))
    if recorded != policy:
        raise ValueError("saved head output policy differs from this model")
    try:
        head_state = load_file(str(path / HEAD_FILE), device="cpu")
    except (OSError, SafetensorError) as error:
        raise ValueError("saved classifier head is unreadable or corrupt") from error
    expected = {"weight": (len(policy.labels), hidden_size), "bias": (len(policy.labels),)}
    if (set(head_state) != set(expected) or
            any(tuple(value.shape) != expected[name] or value.dtype != torch.float32 or
                not torch.isfinite(value).all() for name, value in head_state.items())):
        raise ValueError("saved classifier head has invalid tensors")
    return head_state


def load_multilabel(manifest, renderer, *, inference=False):
    """Load the same audited QLoRA backbone with a separately persisted FP32 head."""
    config = manifest["recipe"]
    if config["training"].get("objective") != OBJECTIVE:
        raise ValueError("multilabel loader requires its explicit training objective")
    policy = OutputPolicy.from_mapping(manifest["multilabel_policy"])
    if (config["evaluation"].get("threshold") != policy.threshold or
            config["ontology_version"] != policy.ontology_version):
        raise ValueError("multilabel policy differs from the training recipe")
    world_size = 1 if inference else config.get("execution", {}).get("gpu_count", 1)
    model, audit = load_language_qlora(manifest, gpu_count=world_size)
    return MultilabelTrainer(model, renderer, config["training"], policy, audit=audit, world_size=world_size)


class _Classifier(torch.nn.Module):
    """Keep the language adapters and the separate FP32 head in the same DDP graph."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, **batch):
        device = self.head.weight.device.type
        # A single unpadded prompt ends at the pooling token. Bypass the causal
        # LM wrapper so it never materializes vocabulary logits for every token.
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            outputs = self.backbone(**batch, use_cache=False, return_dict=True, output_hidden_states=False)
        with torch.autocast(device, enabled=False):
            return self.head(outputs.last_hidden_state[:, -1, :].float()).squeeze(0)


class MultilabelTrainer:
    def __init__(self, model, renderer, training, policy: OutputPolicy, *, head=None, audit=None, world_size=1):
        self.model, self.renderer, self.training, self.policy = model, renderer, training, policy
        self.device = next(model.parameters()).device
        self.backbone = model.get_base_model().model
        hidden_size = model.get_base_model().config.text_config.hidden_size
        self.head = head if head is not None else torch.nn.Linear(hidden_size, len(policy.labels))
        if (not isinstance(self.head, torch.nn.Linear) or self.head.in_features != hidden_size or
                self.head.out_features != len(policy.labels) or self.head.bias is None or
                not all(parameter.requires_grad for parameter in self.head.parameters())):
            raise ValueError("multilabel head must be a trainable linear layer matching the output policy")
        self.head.to(device=self.device, dtype=torch.float32)
        language_audit = trainable_audit(model)
        head_names = ["classifier_head." + name for name, _ in self.head.named_parameters()]
        head_count = sum(parameter.numel() for parameter in self.head.parameters())
        self.audit = {**(audit or {}), **language_audit,
                      "language_adapter_parameters": language_audit["trainable_parameters"],
                      "head_parameters": head_count,
                      "trainable_parameters": language_audit["trainable_parameters"] + head_count,
                      "trainable_tensors": language_audit["trainable_tensors"] + len(head_names),
                      "parameter_names": [*language_audit["parameter_names"], *head_names],
                      "objective": OBJECTIVE, "output_policy_sha256": policy.sha256,
                      "pooling": "last_prompt_token", "head_dtype": "float32"}
        self.parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        self.parameters.extend(self.head.parameters())
        self.world_size = world_size
        self.classifier = _Classifier(self.backbone, self.head)
        self.training_model = self.classifier
        if world_size != 1:
            if world_size != 4 or not dist.is_initialized() or dist.get_world_size() != world_size:
                raise ValueError("multilabel DDP requires four ranks")
            # Each process loads the same pinned, frozen NF4 base. DDP's default
            # initial sync would also copy the quantized weights and their buffers.
            # Only the freshly initialized adapters and head need a broadcast.
            for parameter in self.parameters:
                dist.broadcast(parameter.detach(), src=0)
            self.training_model = DistributedDataParallel(self.classifier, init_sync=False, forward_sync_buffers=False,
                device_ids=[self.device.index] if self.device.type == "cuda" else None)
            self.audit.update(world_size=world_size, rank=dist.get_rank(), parallelism="ddp")
        self.optimizer = torch.optim.AdamW(self.parameters, lr=training["learning_rate"],
            betas=(training["beta1"], training["beta2"]), eps=training["eps"], weight_decay=training["weight_decay"])

    def logits(self, example):
        batch = {key: value.to(self.device) for key, value in
                 model_batch(example, self.renderer.image_processor, training=False).items()}
        # Evaluation shards can have different lengths and must never synchronize.
        network = self.training_model if torch.is_grad_enabled() else self.classifier
        return network(**batch)

    def _cuda_rng(self):
        if self.device.type != "cuda":
            return []
        if self.world_size == 1:
            return torch.cuda.get_rng_state_all()
        return [torch.cuda.get_rng_state(self.device)]

    def _restore_cuda_rng(self, states):
        if self.device.type == "cuda":
            if self.world_size == 1:
                torch.cuda.set_rng_state_all(states)
            else:
                torch.cuda.set_rng_state(states[0], self.device)

    def _backward(self, example, targets, mask, supervised):
        """Sum observed decisions globally, compensating for DDP's gradient average."""
        # Forward can run its own collectives (e.g. rebuilding gradient buckets).
        # Let the worker abort the group on input/forward errors. A loss reduction
        # is safe only once every rank has returned from its DDP forward.
        logits = self.logits(example)
        failure = None
        try:
            local = masked_bce_with_logits(logits, targets, mask, reduction="sum") / supervised
        except ValueError as error:
            if self.world_size == 1:
                raise
            # Report invalid supervision to every rank before any enters backward.
            failure = error
            local = torch.full((), float("nan"), device=self.device)
        loss = local.detach()
        if self.world_size > 1:
            loss = loss.clone()
            dist.all_reduce(loss)
            local = local * self.world_size
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss or invalid supervision; optimizer step was not applied") from failure
        local.backward()
        return float(loss)

    def _supervision(self, example):
        if (len(example.label_targets) != len(self.policy.labels) or
                len(example.label_mask) != len(self.policy.labels) or
                any(type(value) is not bool for value in example.label_mask)):
            raise ValueError("training example needs one target and boolean mask per output label")
        return (torch.tensor(example.label_targets, device=self.device, dtype=torch.float32),
                torch.tensor(example.label_mask, device=self.device, dtype=torch.bool))

    def preflight(self, example):
        """Probe training-mode forward/backward fit without an optimizer update.

        Temporary gradients are discarded and RNG/module modes are restored even
        on failure. AdamW state is neither allocated nor changed, so this is an
        activation/backward fit check, not a guarantee about later optimizer or
        batch allocations. The caller supplies the longest training prompt.
        """
        if any(parameter.grad is not None for parameter in self.parameters):
            raise ValueError("preflight requires cleared training gradients")
        targets, mask = self._supervision(example)
        supervised = int(mask.sum().item())
        if not supervised:
            raise ValueError("preflight has no supervised label decisions")
        python_rng, torch_rng = random.getstate(), torch.get_rng_state()
        cuda = self.device.type == "cuda"
        cuda_rng = self._cuda_rng()
        modes = [(module, module.training) for root in (self.model, self.head) for module in root.modules()]
        start = time.monotonic()
        try:
            if cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            self.model.train()
            self.head.train()
            # Every rank probes the same longest example, with equal weight.
            loss = self._backward(example, targets, mask, supervised * self.world_size)
            gradients = [parameter.grad for parameter in self.parameters if parameter.grad is not None]
            if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
                raise ValueError("preflight needs finite training gradients")
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.training["max_grad_norm"], error_if_nonfinite=True)
            if cuda:
                torch.cuda.synchronize(self.device)
            return {"status": "passed", "prompt_tokens": example.prompt_tokens,
                    "image_tokens": example.image_tokens, "supervised_labels": supervised,
                    "loss": loss, "grad_norm": float(norm),
                    "gradient_tensors": len(gradients), "optimizer_steps": 0,
                    "seconds": time.monotonic() - start,
                    "peak_vram_gib": torch.cuda.max_memory_allocated(self.device) / 2**30 if cuda else 0.0,
                    "peak_reserved_vram_gib": torch.cuda.max_memory_reserved(self.device) / 2**30 if cuda else 0.0}
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            for module, training in modes:
                module.training = training
            random.setstate(python_rng)
            torch.set_rng_state(torch_rng)
            self._restore_cuda_rng(cuda_rng)

    def train_batch(self, examples):
        start = time.monotonic()
        # Every replica sees the same complete, seeded global batch. The mask
        # denominator counts real decisions only, regardless of the rank split.
        supervision = [self._supervision(example) for example in examples]
        supervised = sum(sum(example.label_mask) for example in examples)
        if not supervised:
            raise ValueError("training batch has no supervised label decisions")
        self.model.train()
        self.head.train()
        self.optimizer.zero_grad(set_to_none=True)
        if self.world_size == 1:
            loss_value = sum(self._backward(example, targets, mask, supervised)
                for example, (targets, mask) in zip(examples, supervision) if any(example.label_mask))
        else:
            if len(examples) > self.world_size:
                raise ValueError("multilabel DDP accepts at most one image per rank")
            rank = dist.get_rank()
            # In a partial last batch, idle ranks still join every DDP reduction.
            # An empty mask connects a zero loss to the graph without duplicating gold.
            index = rank if rank < len(examples) else 0
            targets, mask = supervision[index]
            if rank >= len(examples):
                mask = torch.zeros_like(mask)
            loss_value = self._backward(examples[index], targets, mask, supervised)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.training["max_grad_norm"], error_if_nonfinite=True)
        self.optimizer.step()
        seconds = time.monotonic() - start
        allocated = torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else 0.0
        if self.world_size > 1:
            maxima = torch.tensor([seconds, allocated], device=self.device, dtype=torch.float64)
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            seconds, allocated = maxima.tolist()
        return {"loss": loss_value, "grad_norm": float(norm), "seconds": seconds,
                "supervised_labels": supervised, "peak_vram_gib": allocated}

    def predict(self, example, evaluation, schema):
        if evaluation.get("threshold", self.policy.threshold) != self.policy.threshold:
            raise ValueError("inference threshold differs from the pinned output policy")
        start = time.monotonic()
        self.model.eval()
        self.head.eval()
        with torch.inference_mode():
            logits = self.logits(example)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite multilabel prediction logits")
            probabilities = logits.sigmoid().cpu().tolist()
        labels = self.policy.decode(probabilities)
        return {"text": labels.to_json(), "label_order": list(self.policy.labels), "probabilities": probabilities,
                "output_policy_sha256": self.policy.sha256,
                "latency_seconds": time.monotonic() - start,
                "usage": {"prompt_tokens": example.prompt_tokens, "completion_tokens": 0}}

    def save_adapter(self, path):
        from safetensors.torch import save_file

        path = Path(path)
        self.model.save_pretrained(path, safe_serialization=True)
        save_file({name: value.detach().cpu().contiguous() for name, value in self.head.state_dict().items()},
                  str(path / HEAD_FILE))
        write_json(path / POLICY_FILE, self.policy.to_mapping())

    def load_adapter(self, path):
        from peft import set_peft_model_state_dict
        from peft.utils.save_and_load import load_peft_weights

        path = Path(path)
        head_state = validate_saved_head(path, self.policy, self.head.in_features)
        set_peft_model_state_dict(self.model, load_peft_weights(str(path), device="cpu"))
        self.head.load_state_dict(head_state, strict=True)

    def save(self, directory):
        self.save_adapter(directory / "adapter")
        torch.save({"optimizer": self.optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": self._cuda_rng(),
                    "python_rng": random.getstate()}, directory / "optimizer.pt")
        write_json(directory / "trainable-audit.json", self.audit)

    def restore(self, directory):
        self.load_adapter(directory / "adapter")
        state = torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True)
        self.optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        self._restore_cuda_rng(state["cuda_rng"])
