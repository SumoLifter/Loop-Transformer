"""K=1 evaluation extension for the frozen K=2 vLLM adapter."""
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size

from .prior_model import Qwen3ForCausalLM, VllmLoopQwen3 as PreviousLoop


class VllmLoopQwen3(PreviousLoop):
    def __init__(self, *, vllm_config, prefix=""):
        config = vllm_config.model_config.hf_config
        if config.num_loops == 2:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return
        if (config.num_hidden_layers, config.core_start, config.core_end, config.num_loops) != (28, 7, 21, 1):
            raise ValueError("Expected 28 logical layers for the one-round model")
        if not config.first_loop_gate or get_tensor_model_parallel_world_size() != 1:
            raise ValueError("Expected the original first gate and one GPU")
        Qwen3ForCausalLM.__init__(self, vllm_config=vllm_config, prefix=prefix)
        assert (self.model.start_layer, self.model.end_layer) == (0, 28)
        self.model.first_loop_gate = nn.Linear(config.hidden_size, 1, bias=True)
        # Keep the same checkpoint key set. This module is never called at K=1.
        self.model.loop_gate = nn.Linear(config.hidden_size, 1, bias=True)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if self.config.num_loops == 2:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        if intermediate_tensors is not None:
            raise ValueError("Pipeline parallelism is not supported")
        state = self.model.get_input_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        residual = None
        for layer in self.model.layers[:7]:
            state, residual = layer(positions, state, residual)
        h0 = state + residual
        state, residual = h0.clone(), None
        for layer in self.model.layers[7:21]:
            state, residual = layer(positions, state, residual)
        state, residual = self.gated_update(h0, state + residual, self.model.first_loop_gate), None
        for layer in self.model.layers[21:28]:
            state, residual = layer(positions, state, residual)
        state, _ = self.model.norm(state, residual)
        return state
