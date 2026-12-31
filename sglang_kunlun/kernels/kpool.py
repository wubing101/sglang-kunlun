"""Eager NoPE KPool for BF16 GLM. Cache addresses are SGLang token slots."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_INCREMENTAL = os.getenv("SGLANG_KUNLUN_INCREMENTAL_KPOOL") == "1"


def select_slots(query, weights, pooled, table, lengths, group, topk):
    """Rank closed groups per query, then append every visible tail token.

    Work in bounded tiles. A query may only see completely closed groups,
    even if the rest of its prefill chunk has already written the cache.
    """
    budget = topk // group
    if topk % group or pooled.shape[0] < budget:
        raise ValueError("Invalid number of pooled keys")
    device = table.device
    offsets = torch.arange(group, device=device)
    cols = torch.arange(pooled.size(0), device=device)
    positions = torch.arange(topk + group - 1, device=device)
    pooled_fp32 = pooled.float()
    rows = []
    for start in range(0, query.size(0), 128):
        tile = slice(start, start + 128)
        q = query[tile].float()
        n = lengths[tile].long()[:, None]
        closed = n // group
        dots = F.linear(q.flatten(0, 1), pooled_fp32).relu_()
        scores = (dots.view(q.size(0), q.size(1), -1) * weights[tile, :, None]).sum(1)
        scores.masked_fill_(cols[None, :] >= closed, -torch.inf)
        chosen = scores.topk(budget, dim=1, sorted=False).indices
        ids = (chosen[:, :, None] * group + offsets).flatten(1)
        tail = closed * group + offsets[None, :-1]
        ids = torch.cat((ids, tail), dim=1)
        # Until the first prune, include every token in causal order.
        ids = torch.where(closed <= budget, positions[None, :], ids)
        valid = ids < n
        physical = table.index_select(0, ids.clamp(max=table.numel()-1).flatten())
        rows.append(torch.where(valid, physical.view_as(ids), -1))
    return torch.cat(rows).int()


def sparse_attention(query, cache, slots, scale, value_dim):
    """One softmax over the full history and tail, without truncating to 2048."""
    if query.size(-1) != value_dim or cache.size(-1) != value_dim:
        raise ValueError("Only NoPE latent attention is supported")
    pieces = []
    for start in range(0, query.size(0), 128):
        ids = slots[start:start+128]
        keys = cache.index_select(0, ids.clamp_min(0).long().flatten())
        keys = keys.view(ids.size(0), ids.size(1), value_dim)
        q = query[start:start+128]
        logits = torch.bmm(q.contiguous(), keys.transpose(1, 2)).float() * scale
        logits.masked_fill_((ids < 0)[:, None, :], -torch.inf)
        pieces.append(torch.bmm(logits.softmax(-1).to(keys.dtype), keys))
    return torch.cat(pieces)


def _pool_groups(cache, slots, group, ape):
    entries = cache.index_select(0, slots).view(-1, group, 2, cache.size(-1))
    logits = entries[:, :, 1].float() + ape
    return (entries[:, :, 0].float() * logits.softmax(1)).sum(1).to(cache.dtype)


def _closed_keys(indexer, cache, table, decode):
    """Cache each completed group at its final physical slot, never by request ID."""
    group = indexer.index_kpool
    end = table.numel() // group * group
    ape = indexer.index_kpool_compress_ape
    if not _INCREMENTAL:
        return _pool_groups(cache, table[:end], group, ape)

    pooled = getattr(indexer, "_kunlun_pooled", None)
    if pooled is None:
        pooled = cache.new_empty((cache.size(0), cache.size(-1)))
        indexer._kunlun_pooled = pooled
        decode = False

    # Extend may reuse pages from another request. Rebuild all visible groups
    # there and once on leaving full attention (which skipped pooling).
    last = table[group - 1 : end : group].contiguous()
    if not decode or table.numel() - 1 <= indexer.index_topk:
        keys = _pool_groups(cache, table[:end], group, ape)
        pooled.index_copy_(0, last, keys)
        return keys
    if end == table.numel():
        keys = _pool_groups(cache, table[end - group : end], group, ape)
        pooled.index_copy_(0, last[-1:], keys)
    # Unclosed tokens remain in the causal tail handled by select_slots.
    return pooled.index_select(0, last)


def index_slots(indexer, x, q_lora, batch, meta, capacity):
    """Pool four consecutive index keys using the learned gate and offset."""
    if not (indexer.skip_rope and indexer.index_kpool_compress and
            indexer.index_kpool_always_select_tail and x.dtype == torch.bfloat16):
        raise NotImplementedError("The eager KPool path requires compressed BF16 NoPE keys")
    if meta.page_table_1.size(0) != 1 or batch.out_cache_loc.numel() != x.size(0):
        raise NotImplementedError("The eager KPool path requires one unpadded request")
    projected = _fixed_projection(indexer, x, q_lora, batch, meta, capacity)
    if projected is not None:
        return projected
    table = meta.page_table_1[0].long()
    group, dim = indexer.index_kpool, indexer.head_dim
    # Retain uncompressed index keys and gates by physical token slot. In
    # particular, a group spanning prefill/decode is not closed prematurely.
    key, _ = indexer.wk(x)
    norm = indexer.k_norm
    key = F.layer_norm(key.float(), (dim,), norm.weight, norm.bias, norm.variance_epsilon)
    gate = F.linear(x, indexer.index_kpool_compress_gate)
    if not hasattr(indexer, "_kunlun_index"):
        indexer._kunlun_index = x.new_empty((capacity, 2, dim))
    cache = indexer._kunlun_index
    pair = torch.stack((key.to(x.dtype), gate), dim=1)
    cache.index_copy_(0, batch.out_cache_loc.long(), pair)
    if meta.full_kpool_slots is not None:
        return meta.full_kpool_slots
    pooled = _closed_keys(
        indexer, cache, table, x.size(0) == 1 and batch.forward_mode.is_decode()
    )
    # Both sides of the index dot product stay BF16. The shared
    # orthogonal rotation cancels without FP8 quantization.
    q, _ = indexer.wq_b(q_lora)
    q = q.view(-1, indexer.n_heads, dim)
    weights = F.linear(x.float(), indexer.weights_proj.weight)
    weights = weights * (indexer.n_heads * dim) ** -0.5
    return select_slots(q, weights, pooled, table, meta.dsa_seqlens_expanded,
                        group, indexer.index_topk)

"""Static KPool projections for single-request decode on the isolated TP8 run.

Only the linear projections and key normalization are captured. The caller
owns all address selection, cache updates, and cache reads. It consumes the
result on this same stream before replaying this layer again.
"""
import threading as _idx_threading

_index_checked = {False: set(), True: set()}


def _index_compute(indexer, x, q_lora=None):
    dim = indexer.head_dim
    key, _ = indexer.wk(x)
    norm = indexer.k_norm
    key = F.layer_norm(key.float(), (dim,), norm.weight, norm.bias, norm.variance_epsilon)
    gate = F.linear(x, indexer.index_kpool_compress_gate)
    pair = torch.stack((key.to(x.dtype), gate), dim=1)
    if q_lora is None:
        return (pair,)
    q, _ = indexer.wq_b(q_lora)
    q = q.view(-1, indexer.n_heads, dim)
    weights = F.linear(x.float(), indexer.weights_proj.weight)
    weights = weights * (indexer.n_heads * dim) ** -0.5
    return pair, q, weights


def _index_signature(indexer, x, q_lora=None):
    norm = indexer.k_norm
    return (_idx_threading.get_ident(), torch.cuda.current_stream(), x.device,
            id(indexer.wk), id(indexer.wk.weight), id(norm.weight), id(norm.bias),
            norm.variance_epsilon, id(indexer.index_kpool_compress_gate),
            None if q_lora is None else (
                q_lora.shape, id(indexer.wq_b), id(indexer.wq_b.weight),
                id(indexer.weights_proj.weight), indexer.n_heads))


class _IndexGraph:
    def __init__(self, indexer, args, signature):
        self.signature = signature
        self.buf = tuple(a.contiguous().clone() for a in args)
        stream = self.stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _index_compute(indexer, *self.buf)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = _index_compute(indexer, *self.buf)

        # Include a changed activation and restore the original input last.
        for values in (tuple(-a for a in args), args):
            self.run(values)
            expected = _index_compute(indexer, *values)
            for actual, reference in zip(self.out, expected, strict=True):
                if not (actual.shape == reference.shape and actual.dtype == reference.dtype
                        and torch.equal(actual.cpu().contiguous().view(torch.uint8),
                                        reference.cpu().contiguous().view(torch.uint8))):
                    raise RuntimeError("KPool projection mismatch")
        sparse = len(args) == 2
        checked = _index_checked[sparse]
        if id(indexer) in checked or len(checked) >= 11:
            raise RuntimeError("Unexpected KPool layer count")
        checked.add(id(indexer))
        if len(checked) == 11:
            print(f"NIGHT_INDEX {args[0].device} sparse={int(sparse)} verified=11 bits OK", flush=True)

    def run(self, args):
        for dst, src in zip(self.buf, args):
            dst.copy_(src)
        self.graph.replay()
        return self.out


def _fixed_projection(indexer, x, q_lora, batch, meta, capacity):
    if not (x.shape == (1, 4096) and x.is_cuda and x.dtype == torch.bfloat16
            and not torch.is_grad_enabled() and batch.forward_mode.is_decode()
            and indexer.index_kpool == 4 and indexer.index_topk == 2048
            and indexer.head_dim == 128 and _INCREMENTAL):
        return None
    sparse = meta.full_kpool_slots is None
    if sparse and not (isinstance(q_lora, torch.Tensor) and q_lora.ndim == 2
                       and q_lora.shape[0] == 1 and q_lora.device == x.device
                       and q_lora.dtype == torch.bfloat16):
        return None
    cache = getattr(indexer, "_kunlun_index", None)
    if cache is None or cache.shape != (capacity, 2, 128) or cache.device != x.device:
        return None
    args = (x, q_lora) if sparse else (x,)
    sig = _index_signature(indexer, *args)
    attr = "_night_sparse_projection" if sparse else "_night_full_projection"
    runner = getattr(indexer, attr, None)
    if runner is None:
        runner = _IndexGraph(indexer, args, sig)
        setattr(indexer, attr, runner)
        out = runner.out
    else:
        if sig != runner.signature:
            return None
        out = runner.run(args)

    # Nothing that refers to a request, slot or pooled tensor is captured.
    cache.index_copy_(0, batch.out_cache_loc.long(), out[0])
    if not sparse:
        return meta.full_kpool_slots
    table = meta.page_table_1[0].long()
    pooled = _closed_keys(indexer, cache, table, True)
    return select_slots(out[1], out[2], pooled, table, meta.dsa_seqlens_expanded,
                        indexer.index_kpool, indexer.index_topk)
