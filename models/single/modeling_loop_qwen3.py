"""Depth-recurrent Qwen3, using the decoder API in transformers 4.51.3."""
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3ForCausalLM,
    Qwen3Model,
    Qwen3PreTrainedModel,
)
from transformers.utils import can_return_tuple


class LoopedQwen3Config(Qwen3Config):
    model_type = "looped_qwen3"

    def __init__(self, core_start=7, core_end=21, num_loops=2, first_loop_gate=False, **kwargs):
        super().__init__(**kwargs)
        if not (type(core_start) is int and type(core_end) is int
                and 0 <= core_start < core_end <= self.num_hidden_layers):
            raise ValueError("Expected a nonempty [core_start, core_end) inside the decoder")
        self.core_start = core_start
        self.core_end = core_end
        self.num_loops = num_loops
        self.first_loop_gate = first_loop_gate
        self.check_depth(num_loops)
        self.use_cache = False

    @staticmethod
    def check_loops(count):
        if type(count) is not int or count < 1:
            raise ValueError("num_loops must be a positive integer")

    def check_depth(self, count):
        self.check_loops(count)
        if self.first_loop_gate and count > 2:
            raise ValueError("The independent first/second gates support at most two passes")


"""Single first-pass gate and parameter-free second-pass policies."""
import torch
from torch import nn
from torch.nn import functional as F


class FirstGate(nn.Module):
    def __init__(self, width, eps, kind):
        super().__init__()
        self.kind = kind
        self.eps = eps
        if kind in ("token", "diagonal"):
            self.weight = nn.Parameter(torch.zeros(1, width))
        count = width if kind == "layerscale" else 1
        direct = kind in ("scale", "layerscale")
        initial = torch.sigmoid(torch.tensor(3.)).item() if direct else 3.
        self.bias = nn.Parameter(torch.full((count,), initial))

    def forward(self, state):
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else state.dtype
        bias = self.bias.to(dtype)
        if self.kind in ("scale", "layerscale"):
            return bias
        if self.kind == "scalar":
            return bias.sigmoid()
        normalized = F.layer_norm(state, (state.shape[-1],), eps=self.eps)
        if self.kind == "token":
            return F.linear(normalized, self.weight, self.bias).sigmoid()
        if self.kind == "diagonal":
            return (normalized.to(dtype) * self.weight.to(dtype) + bias).sigmoid()
        raise ValueError(self.kind)


def second_update(state, candidate, policy):
    if policy == "full":
        return candidate
    if policy == "half":
        return torch.lerp(state, candidate, 0.5)
    if policy == "fixed":
        # sigmoid(-3) rounded to FP16, exactly the original frozen gate output.
        return torch.lerp(state, candidate, 0.04742431640625)
    raise ValueError(policy)


class TokenGate(nn.Linear):
    """One update fraction per token, broadcast across hidden channels."""

    def __init__(self, width, eps, init_bias=-3.0):
        super().__init__(width, 1)
        self.eps = eps
        self.init_bias = init_bias

    def forward(self, state):
        normalized = F.layer_norm(state, (self.in_features,), eps=self.eps)
        return super().forward(normalized).sigmoid()


class _LoopCacheView:
    """Translate physical core layer indices to distinct logical cache slots."""

    def __init__(self, cache, core_start, logical_start):
        self.cache = cache
        self.core_start = core_start
        self.logical_start = logical_start

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        logical_idx = self.logical_start + layer_idx - self.core_start
        return self.cache.update(key_states, value_states, logical_idx, cache_kwargs)


class LoopedQwen3Model(Qwen3Model):
    config_class = LoopedQwen3Config

    def __init__(self, config):
        super().__init__(config)
        self.first_loop_gate = None
        if config.first_loop_gate:
            self.first_loop_gate = FirstGate(config.hidden_size, config.rms_norm_eps, config.gate_kind)
            self._init_weights(self.first_loop_gate)

    def _init_weights(self, module):
        if isinstance(module, TokenGate):
            nn.init.zeros_(module.weight)
            nn.init.constant_(module.bias, module.init_bias)
        else:
            super()._init_weights(module)

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, use_cache=None,
                output_attentions=None, output_hidden_states=None,
                cache_position=None, num_loops=None, **attention_kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        k = self.config.num_loops if num_loops is None else num_loops
        self.config.check_depth(k)
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if not use_cache and past_key_values is not None:
            raise ValueError("past_key_values requires use_cache=True")
        if use_cache and self.training and self.gradient_checkpointing:
            raise ValueError("KV cache is incompatible with gradient checkpointing during training")
        if use_cache:
            if past_key_values is None:
                past_key_values = DynamicCache()
            if type(past_key_values) is not DynamicCache:
                raise ValueError("LoopedQwen3 currently supports only DynamicCache")
            signature = (self.config.num_hidden_layers, self.config.core_start,
                         self.config.core_end, k, self.config.first_loop_gate)
            previous_signature = getattr(past_key_values, "_looped_qwen3_signature", None)
            if previous_signature is None:
                if past_key_values.get_seq_length() != 0 or len(past_key_values.key_cache):
                    raise ValueError("Cannot use a nonempty cache without a loop signature")
                past_key_values._looped_qwen3_signature = signature
            elif previous_signature != signature:
                raise ValueError("Cannot change loop layout or loop count while reusing a cache")
        if output_attentions is None:
            output_attentions = self.config.output_attentions
        if output_hidden_states is None:
            output_hidden_states = self.config.output_hidden_states

        state = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if cache_position is None:
            past_length = past_key_values.get_seq_length() if use_cache else 0
            cache_position = torch.arange(past_length, past_length + state.shape[1], device=state.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        mask = self._update_causal_mask(attention_mask, state, cache_position, past_key_values, output_attentions)
        rotary = self.rotary_emb(state, position_ids)
        saved_states = [] if output_hidden_states else None
        saved_attentions = [] if output_attentions else None

        def run_layers(state, start, stop, layer_cache):
            for index in range(start, stop):
                layer = self.layers[index]
                if saved_states is not None:
                    saved_states.append(state)
                args = (state, mask, position_ids, layer_cache, output_attentions, use_cache,
                        cache_position, rotary)
                if self.gradient_checkpointing and self.training:
                    outputs = self._gradient_checkpointing_func(
                        partial(layer.__call__, **attention_kwargs), *args
                    )
                else:
                    outputs = layer(*args, **attention_kwargs)
                state = outputs[0]
                if saved_attentions is not None:
                    saved_attentions.append(outputs[1])
            return state

        start, stop = self.config.core_start, self.config.core_end
        if self.first_loop_gate is None:
            state = run_layers(state, 0, stop, past_key_values)
        else:
            state = run_layers(state, 0, start, past_key_values)
            candidate = run_layers(state, start, stop, past_key_values)
            fraction = self.first_loop_gate(state).to(state.dtype)
            state = torch.lerp(state, candidate, fraction)
        for loop_index in range(1, k):
            layer_cache = (_LoopCacheView(past_key_values, start,
                           len(self.layers) + (loop_index - 1) * (stop - start))
                           if use_cache else None)
            candidate = run_layers(state, start, stop, layer_cache)
            state = second_update(state, candidate, self.config.second_policy)
        state = self.norm(run_layers(state, stop, len(self.layers), past_key_values))
        if saved_states is not None:
            saved_states.append(state)
        return BaseModelOutputWithPast(
            last_hidden_state=state,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=tuple(saved_states) if saved_states is not None else None,
            attentions=tuple(saved_attentions) if saved_attentions is not None else None,
        )


class LoopedQwen3ForCausalLM(Qwen3ForCausalLM):
    config_class = LoopedQwen3Config
    _supports_static_cache = False

    def __init__(self, config):
        # Qwen3ForCausalLM builds a dense decoder; construct the loop decoder once.
        Qwen3PreTrainedModel.__init__(self, config)
        self.model = LoopedQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      attention_mask=None, inputs_embeds=None,
                                      cache_position=None, num_loops=None, **kwargs):
        # Expose the per-request depth to GenerationMixin's argument validator.
        return super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, attention_mask=attention_mask,
            inputs_embeds=inputs_embeds, cache_position=cache_position,
            num_loops=num_loops, **kwargs,
        )

    def _init_weights(self, module):
        # HF also initializes keys missing from an official checkpoint via this hook.
        if isinstance(module, TokenGate):
            self.model._init_weights(module)
        else:
            super()._init_weights(module)


LoopedQwen3Config.register_for_auto_class()
LoopedQwen3ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
