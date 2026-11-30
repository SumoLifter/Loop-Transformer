"""vLLM 0.8.5 Loop Qwen3 adapter with shared weights and distinct KV slots."""
import torch
from torch import nn
from torch.nn import functional as F
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


class VllmLoopQwen3(Qwen3ForCausalLM):
    """K=2, 7 + 14 x 2 + 7, TP=1/PP=1; config exposes 42 logical slots."""

    def __init__(self, *, vllm_config, prefix=''):
        super().__init__(vllm_config=vllm_config,prefix=prefix)
        config=self.config
        if (config.num_hidden_layers,config.core_start,config.core_end,config.num_loops)!=(42,7,21,2):
            raise ValueError('Expected 42 logical layers and 7 + 14 x 2 + 7')
        if self.model.start_layer!=0 or self.model.end_layer!=42 or get_tensor_model_parallel_world_size()!=1:
            raise ValueError('Only TP=1 and PP=1 are supported')
        self.model.loop_gate=nn.Linear(config.hidden_size,1,bias=True)
        if getattr(config,'first_loop_gate',False):
            self.model.first_loop_gate=nn.Linear(config.hidden_size,1,bias=True)
        for offset in range(14):
            source=self.model.layers[7+offset]
            target=self.model.layers[28+offset]
            # Attention owns the logical KV slot; all trainable modules alias.
            target.self_attn.qkv_proj=source.self_attn.qkv_proj
            target.self_attn.o_proj=source.self_attn.o_proj
            target.self_attn.q_norm=source.self_attn.q_norm
            target.self_attn.k_norm=source.self_attn.k_norm
            target.mlp=source.mlp
            target.input_layernorm=source.input_layernorm
            target.post_attention_layernorm=source.post_attention_layernorm

    def gated_update(self, base, candidate, gate):
        normalized=F.layer_norm(base,(base.shape[-1],),eps=self.config.rms_norm_eps)
        return torch.lerp(base,candidate,gate(normalized).sigmoid().to(base.dtype))

    def forward(self,input_ids,positions,intermediate_tensors=None,inputs_embeds=None):
        if intermediate_tensors is not None:
            raise ValueError('Pipeline parallelism is not supported')
        state=self.model.get_input_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        residual=None
        if getattr(self.config,'first_loop_gate',False):
            for layer in self.model.layers[:7]:
                state,residual=layer(positions,state,residual)
            h0=state+residual
            state=h0.clone();residual=None
            for layer in self.model.layers[7:21]:
                state,residual=layer(positions,state,residual)
            h1=self.gated_update(h0,state+residual,self.model.first_loop_gate)
        else:
            for layer in self.model.layers[:21]:
                state,residual=layer(positions,state,residual)
            h1=state+residual
        # Fused vLLM residual-norm updates its residual in place. Keep the gate
        # input immutable while the second pass traverses its own residual.
        state=h1.clone();residual=None
        for layer in self.model.layers[28:42]:
            state,residual=layer(positions,state,residual)
        state=self.gated_update(h1,state+residual,self.model.loop_gate);residual=None
        for layer in self.model.layers[21:28]:
            state,residual=layer(positions,state,residual)
        state,_=self.model.norm(state,residual)
        return state
