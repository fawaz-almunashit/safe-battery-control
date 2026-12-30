"""The trained network as plain arrays: two hidden layers with tanh."""

from pathlib import Path

import numpy as np

MODEL_FILE = Path(__file__).resolve().parents[1] / "models" / "policy.npz"


class Policy:
    def __init__(self, weights, biases):
        self.weights = [np.asarray(w, np.float32) for w in weights]
        self.biases = [np.asarray(b, np.float32) for b in biases]

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = np.tanh(x @ w.T + b)
        return np.clip(x @ self.weights[-1].T + self.biases[-1], -1, 1)[..., 0]

    @property
    def parameters(self):
        return sum(a.size for a in self.weights + self.biases)

    def to_8_bits(self):
        """Return (integers, scales) for each layer: weight = integer * scale of its row."""
        layers = []
        for w in self.weights:
            scale = np.abs(w).max(1, keepdims=True) / 127
            layers.append((np.round(w / scale).astype(np.int8), scale[:, 0].astype(np.float32)))
        return layers

    def quantized(self):
        """The network as the microcontroller sees it, with rounded weights."""
        return Policy([q * s[:, None] for q, s in self.to_8_bits()], self.biases)

    @classmethod
    def from_sb3(cls, model):
        state = {k: v.detach().cpu().numpy() for k, v in model.policy.state_dict().items()}
        layers = ["mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"]
        return cls([state[f"{n}.weight"] for n in layers], [state[f"{n}.bias"] for n in layers])

    def save(self, path=MODEL_FILE):
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays |= {f"b{i}": b for i, b in enumerate(self.biases)}
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path=MODEL_FILE):
        with np.load(path) as d:
            n = len(d.files) // 2
            return cls([d[f"w{i}"] for i in range(n)], [d[f"b{i}"] for i in range(n)])
