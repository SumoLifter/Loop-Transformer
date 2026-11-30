"""Use the verified 28/42-slot vLLM adapter with the exact single-gate equations."""
from .model import VllmLoopQwen3
from .gate_forms import FirstGate, second_update


class SingleGateVllm(VllmLoopQwen3):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = self.config
        self.model.first_loop_gate = FirstGate(cfg.hidden_size, cfg.rms_norm_eps, cfg.gate_kind)
        self.model.loop_gate = None
        self.second_policy = cfg.second_policy

    def gated_update(self, base, candidate, gate):
        if gate is None:
            return second_update(base, candidate, self.second_policy)
        import torch
        return torch.lerp(base, candidate, gate(base).to(base.dtype))
