"""Apply the native FP32 classifier to a raw final prompt-token vector."""

from pathlib import Path

from .multilabel import OutputPolicy


class CpuClassifierHead:
    """Load a verified adapter's head and policy without allocating the backbone."""

    def __init__(self, directory: Path, policy: OutputPolicy, hidden_size: int):
        from .multilabel_training import validate_saved_head

        self.policy = policy
        self.hidden_size = hidden_size
        self._state = validate_saved_head(directory, policy, hidden_size)

    def predict(self, hidden: list[float]) -> dict:
        """Return full scores and labels. The caller owns prompt usage and timing."""
        import torch

        limit = torch.finfo(torch.float32).max
        if (not isinstance(hidden, list) or len(hidden) != self.hidden_size or
                not all(type(value) in (float, int) and abs(value) <= limit for value in hidden)):
            raise ValueError("expected one finite FP32 vector of the model's hidden size")
        with torch.inference_mode(), torch.autocast("cpu", enabled=False):
            features = torch.tensor(hidden, dtype=torch.float32, device="cpu")
            # llama-server can return zeros when it fails to obtain an embedding.
            if not features.any():
                raise ValueError("missing final prompt-token embedding (all zeros)")
            logits = torch.nn.functional.linear(features.unsqueeze(0), **self._state).squeeze(0)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite multilabel prediction logits")
            probabilities = logits.sigmoid().tolist()
        return {
            "text": self.policy.decode(probabilities).to_json(),
            "label_order": list(self.policy.labels),
            "probabilities": probabilities,
            "output_policy_sha256": self.policy.sha256,
        }
