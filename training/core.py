"""Shared objective, reusable token arrays, and the deterministic length-bucket schedule."""
import contextlib
import math
import random

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from gate_metrics import measure_gates

SOURCES = ("math", "code", "instructions", "science_logic")
SEED = 20261126

class Corpus:
    def __init__(self, split, data, sources=SOURCES, source_column="source"):
        self.sources = sources
        t = pq.read_table(data / (split+".parquet"), columns=["input_ids","assistant_spans",source_column,"n_tokens","n_supervised"])
        tokens = t.column("input_ids").combine_chunks()
        self.flat = tokens.values.to_numpy()
        self.offsets = tokens.offsets.to_numpy()
        self.length = t.column("n_tokens").to_numpy()
        self.count = t.column("n_supervised").to_numpy()
        self.source = np.array([sources.index(k) for k in t.column(source_column).to_pylist()])
        self.labels = np.full(len(self.flat), -100, dtype=np.int32)
        for offset, spans in zip(self.offsets, t.column("assistant_spans").to_pylist()):
            for a,b in spans:
                self.labels[offset+a:offset+b] = self.flat[offset+a:offset+b]
        assert np.count_nonzero(self.labels!=-100)==self.count.sum()

    def batch(self, idx, device):
        # Independent right-padded rows. Causality hides all right padding from true tokens.
        width = math.ceil(max(self.length[idx])/8)*8
        ids=np.full((len(idx),width),151643,dtype=np.int64)
        labels=np.full_like(ids,-100)
        for j,i in enumerate(idx):
            a,b=self.offsets[i:i+2]
            ids[j,:b-a]=self.flat[a:b]
            labels[j,:b-a]=self.labels[a:b]
        return tuple(torch.from_numpy(x).to(device) for x in
                     (ids,labels,self.source[idx].copy(),self.length[idx].astype(np.int64)))

def groups(data, world, cap, shuffle=True, length_bounds=()):
    order=list(range(len(data.length)))
    rng=random.Random(SEED)
    if shuffle:
        rng.shuffle(order)
    batches=[]
    if length_bounds:
        buckets = [[] for _ in length_bounds]
        for i in order:
            buckets[np.searchsorted(length_bounds, data.length[i])].append(i)
    else:
        buckets = [order]
    windows = (bucket[start:start+768] for bucket in buckets for start in range(0, len(bucket), 768))
    for window in windows:
        window.sort(key=lambda i:-data.length[i])
        i=0
        while i<len(window):
            width=math.ceil(data.length[window[i]]/8)*8
            n=max(1,min(48,cap//width))*world
            # If possible leave at least one real example per rank at this window's tail.
            if 0<len(window)-i-n<world and n>=2*world:
                n-=world
            batches.append(window[i:i+n])
            i+=n
    if shuffle:
        rng.shuffle(batches)
    return batches

def steps(data, micro, target):
    result=[]; current=[]; nt=0
    for group in micro:
        current.append(group)
        nt+=int(data.length[group].sum())
        if nt>=target:
            result.append(current)
            current=[]; nt=0
    if current: result.append(current)
    return result

class Objective(nn.Module):
    def __init__(self, path, checkpoint=True, sources=SOURCES, length_bounds=()):
        super().__init__()
        self.sources = sources
        self.register_buffer("length_bounds", torch.tensor(length_bounds, dtype=torch.long), persistent=False)
        self.net=AutoModelForCausalLM.from_pretrained(path,trust_remote_code=True,local_files_only=True,
                torch_dtype=torch.float32,attn_implementation="sdpa")
        if checkpoint:
            self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        self.net.config.use_cache=False
        self.net.config.num_loops=2
        assert self.net.config.tie_word_embeddings and self.net.lm_head.weight is self.net.model.embed_tokens.weight
        self.net.model.loop_gate.register_forward_hook(self.capture_gate)
        self.dual_gate = getattr(self.net.model, "first_loop_gate", None) is not None
        if self.dual_gate:
            self.net.model.first_loop_gate.register_forward_hook(self.capture_gate)
        self.net.model.layers[self.net.config.core_end-1].register_forward_hook(self.capture_end)
        self.active=False

    def capture_end(self,module,inputs,output):
        if self.active:
            self.core_samples.append(output[0].detach().flatten(0,1)[self.sample].float())

    def capture_gate(self,module,inputs,output):
        if self.active:
            self.gates=output.detach().reshape(-1)[self.sample].float()
            if self.dual_gate:
                base = inputs[0].detach().flatten(0, 1)[self.sample].float()
                self.gate_observations.append((base, self.gates))

    def forward(self, ids,labels,domain,lengths,measure=True,compare_loops=False):
        self.core_samples=[]
        self.gate_observations=[]
        self.active=measure
        if measure:
            # Uniform positions within each true sequence, including mixed-length batches.
            grid=torch.arange(8,device=ids.device)[None,:]
            self.sample=(torch.arange(len(ids),device=ids.device)[:,None]*ids.size(1)
                         + grid*(lengths[:,None]-1)//7).flatten()
        try:
            h=self.net.model(input_ids=ids,use_cache=False,num_loops=2).last_hidden_state
        finally:
            self.active=False
        targets=labels[:,1:]
        rows,cols=(targets!=-100).nonzero(as_tuple=True)
        logits=self.net.lm_head(h[rows,cols])
        losses=F.cross_entropy(logits.float(),targets[rows,cols],reduction="none")
        loss_sum=losses.sum()
        with torch.no_grad():
            sums=torch.zeros(len(self.sources),device=ids.device).scatter_add_(0,domain[rows],losses.detach())
            stats=torch.zeros(7,device=ids.device)
            if measure and self.dual_gate:
                stats = measure_gates(self.gate_observations, self.core_samples,
                                      domain.repeat_interleave(8), len(self.sources))
            elif measure:
                first,second=self.core_samples
                g=self.gates
                raw=(second-first).norm(dim=-1)/first.norm(dim=-1).clamp_min(1e-8)
                stats=torch.stack((g.sum(),g.square().sum(),g.min(),g.max(),raw.sum(),
                                   (raw*g).sum(),g.new_tensor(g.numel())))
            self.core_samples=[]
            self.gate_observations=[]
            if compare_loops:
                final = logits.argmax(dim=-1)
                del logits
                first_hidden = self.net.model(input_ids=ids, use_cache=False, num_loops=1).last_hidden_state
                first_logits = self.net.lm_head(first_hidden[rows, cols])
                expected = targets[rows, cols]
                first_losses = F.cross_entropy(first_logits.float(), expected, reduction="none")
                first = first_logits.argmax(dim=-1)
                first_right, final_right = first == expected, final == expected
                values = torch.stack((first_losses, losses, first_right, final_right,
                                      ~first_right & final_right, first_right & ~final_right,
                                      first != final, torch.ones_like(first_right)), dim=1)
                per_source = torch.zeros(len(self.sources) + len(self.length_bounds), values.shape[-1],
                                         dtype=torch.float64, device=ids.device)
                per_source.index_add_(0, domain[rows], values.to(per_source.dtype))
                if len(self.length_bounds):
                    bucket = torch.bucketize(lengths[rows], self.length_bounds) + len(self.sources)
                    per_source.index_add_(0, bucket, values.to(per_source.dtype))
                return loss_sum, sums, stats, per_source
        return loss_sum,sums,stats

def make_optimizer(model, lr):
    decay=[]; nodecay=[]
    for name,p in model.named_parameters():
        (decay if p.ndim>=2 and not name.endswith("loop_gate.weight") else nodecay).append(p)
    return torch.optim.AdamW([{"params":decay,"weight_decay":0.01},{"params":nodecay,"weight_decay":0.}],
                  lr=lr,betas=(0.9,0.95),eps=1e-8,fused=True)
