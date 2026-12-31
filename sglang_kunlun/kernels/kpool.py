"""Eager NoPE KPool for BF16 GLM. Cache addresses are SGLang token slots."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_INCREMENTAL = os.getenv("SGLANG_KUNLUN_INCREMENTAL_KPOOL") == "1"


def _rank_eager(query, weights, pooled, table, lengths, group, topk):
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


def _sparse_eager(query, cache, slots, scale, value_dim):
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


def _batch_slots(indexer, x, q_lora, batch, meta, capacity):
    """Incremental g21 pooling with independent spans, including mixed-length batches."""
    sizes = meta.dsa_extend_seq_lens_list
    totals = batch.seq_lens_cpu.tolist()
    if not (len(sizes) == len(totals) == meta.page_table_1.size(0)
            and sum(sizes) == x.size(0) == meta.dsa_seqlens_expanded.numel()
            and batch.out_cache_loc.numel() == x.size(0)):
        raise ValueError("Inconsistent KPool batch metadata")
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
    q, _ = indexer.wq_b(q_lora)
    q = q.view(-1, indexer.n_heads, dim)
    weights = F.linear(x.float(), indexer.weights_proj.weight)
    weights = weights * (indexer.n_heads * dim) ** -0.5
    decode = batch.forward_mode.is_decode()
    topk = indexer.index_topk
    result, start = [], 0
    for i, (count, total) in enumerate(zip(sizes, totals)):
        if not 0 < count <= total <= meta.page_table_1.size(1):
            raise ValueError("Invalid KPool page span")
        part = slice(start, start + count)
        lengths = meta.dsa_seqlens_expanded[part]
        table = meta.page_table_1[i, :total].long()
        if total <= topk:
            cols = torch.arange(total, device=table.device)
            visible = torch.where(cols[None, :] < lengths[:, None], table[None, :], -1)
            active = F.pad(visible.int(), (0, topk + group - 1 - total), value=-1)
        else:
            pooled = _closed_keys(indexer, cache, table, decode and count == 1)
            active = _rank_eager(q[part], weights[part], pooled, table, lengths, group, topk)
        result.append(active)
        start += count
    return torch.cat(result)


def index_slots(indexer, x, q_lora, batch, meta, capacity):
    """Pool four consecutive index keys using the learned gate and offset."""
    if not (indexer.skip_rope and indexer.index_kpool_compress and
            indexer.index_kpool_always_select_tail and x.dtype == torch.bfloat16):
        raise NotImplementedError("The eager KPool path requires compressed BF16 NoPE keys")
    if meta.page_table_1.size(0) > 1:
        return _batch_slots(indexer, x, q_lora, batch, meta, capacity)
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

"""Exact-width decode graphs for single-query KPool and read-only BF16 MLA.

Do not pad the score matrix. Top-k can reorder ties when its width changes.
Only the representation of the physical page table reserves up to three
additional entries, all masked in the original implementation.
"""
import threading as _rank_threading
from collections import OrderedDict as _RankCache


def _equal_bits_rank(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.contiguous().cpu().view(torch.uint8), b.contiguous().cpu().view(torch.uint8))


class _RankGraph:
    def _capture(self, compute):
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                compute()
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = compute()


class _FixedRanks(_RankGraph):
    def __init__(self, q, w, pooled, table, lengths):
        self.buffers = (q.clone(), w.clone(), pooled.contiguous().clone(),
                        table.new_zeros((pooled.size(0)*4+3,)), lengths.clone())
        self.buffers[3][:table.numel()].copy_(table)
        self._capture(lambda: _rank_eager(*self.buffers, 4, 2048))
        self.first = True

    def replay(self, q, w, pooled, table, lengths):
        x, gates, keys, slots, n = self.buffers
        x.copy_(q)
        gates.copy_(w)
        keys.copy_(pooled)
        slots[:table.numel()].copy_(table)
        n.copy_(lengths)
        self.graph.replay()
        # Returning an independent tensor permits another layer to use this
        # same shape without invalidating the previous layer's indices.
        result = self.output.clone()
        if self.first:
            if not _equal_bits_rank(result, _rank_eager(q, w, pooled, table, lengths, 4, 2048)):
                raise RuntimeError("KPool capture changed selected slots")
            self.first = False
        return result


class _FixedValues(_RankGraph):
    def __init__(self, q, cache, slots, scale):
        self.x, self.ids = q.contiguous().clone(), slots.contiguous().clone()
        self.cache, self.scale = cache, scale
        self._capture(lambda: _sparse_eager(self.x, cache, self.ids, scale, 512))
        self.uses = 0

    def replay(self, q, slots):
        self.x.copy_(q)
        self.ids.copy_(slots)
        self.graph.replay()
        out = self.output.clone()
        if self.uses < 2:
            expected = _sparse_eager(q, self.cache, slots, self.scale, 512)
            if not _equal_bits_rank(out, expected):
                raise RuntimeError("KPool captured sparse attention changed output")
            self.uses += 1
        return out


_rank_cache = _RankCache()
_value_cache = {}


def _rank_replay(q, w, keys, table, lengths):
    if not (q.ndim == 3 and q.shape[0] == 1 and q.shape[2] == 128
            and w.shape == (1, q.size(1)) and keys.ndim == 2 and keys.size(1) == 128
            and q.dtype == keys.dtype == torch.bfloat16 and w.dtype == torch.float32
            and q.is_cuda and table.ndim == 1 and table.dtype == torch.int64
            and 2048 < table.numel() <= 32768 and keys.size(0) == table.numel()//4
            and lengths.shape == (1,) and lengths.dtype in (torch.int32, torch.int64)
            and q.device == w.device == keys.device == table.device == lengths.device
            and not torch.is_grad_enabled()):
        return None
    sig = (_rank_threading.get_ident(), q.device, torch.cuda.current_stream(),
           q.size(1), keys.size(0), lengths.dtype)
    graph = _rank_cache.get(sig)
    if graph is None:
        if len(_rank_cache) == 8:
            torch.cuda.synchronize()
            _rank_cache.popitem(last=False)
        graph = _FixedRanks(q, w, keys, table, lengths)
        _rank_cache[sig] = graph
    else:
        _rank_cache.move_to_end(sig)
    return graph.replay(q, w, keys, table, lengths)


def _value_replay(q, cache, slots, scale):
    if not (q.ndim == 3 and q.shape[0] == 1 and q.shape[-1] == 512
            and q.dtype == cache.dtype == torch.bfloat16 and q.is_cuda
            and cache.ndim == 2 and cache.size(1) == 512 and cache.is_contiguous()
            and slots.shape == (1, 2051) and slots.dtype == torch.int32
            and q.device == cache.device == slots.device and isinstance(scale, float)
            and not torch.is_grad_enabled()):
        return None
    sig = (_rank_threading.get_ident(), q.device, torch.cuda.current_stream(),
           q.size(1), cache.data_ptr(), cache.shape, scale)
    graph = _value_cache.get(sig)
    if graph is None:
        if len(_value_cache) >= 11:
            return None
        graph = _FixedValues(q, cache, slots, scale)
        _value_cache[sig] = graph
    return graph.replay(q, slots)

"""Capture only bounded, exact-width KPool graphs on their private streams.

Keep the stock synchronization, two warmups, global capture checks, independent
storage and original eviction policy. Avoid process-wide GC and allocator cache
clears when the exact width changes. Never change global collection settings.
"""
def _direct_rank_capture(self, compute):
    self.stream = torch.cuda.Stream()
    self.stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(self.stream):
        for _ in range(2):
            compute()
    torch.cuda.current_stream().wait_stream(self.stream)
    torch.cuda.synchronize()
    self.graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(self.stream):
        self.graph.capture_begin(capture_error_mode="global")
        try:
            self.output = compute()
        finally:
            self.graph.capture_end()


_RankGraph._capture = _direct_rank_capture

"""Route only actual one-request decode through the independently tested graphs."""
_rank_long_verified = False
_value_verified = False


def select_slots(query, weights, pooled, table, lengths, group, topk):
    global _rank_long_verified
    if query.size(0) in (4064,4096) and group == 4 and topk == 2048:
        from sglang.srt.distributed.parallel_state import get_attn_tp_group
        from sglang_kunlun.hooks.layers.mhc import _night_segments, _decode
        if _decode.get() or torch.is_grad_enabled() or not query.is_cuda:
            raise RuntimeError("KPool shard outside native prefill")
        profile = _night_segments is not None and _night_segments.running
        return _shard_select(query,weights,pooled,table,lengths,group,topk,get_attn_tp_group(),profile)
    if query.size(0) == 1 and group == 4 and topk == 2048:
        from sglang_kunlun.hooks.layers.mhc import _decode
        if _decode.get():
            result = _rank_replay(query, weights, pooled, table, lengths)
            if result is not None:
                if not _rank_long_verified and table.numel() >= 32736:
                    expected = _rank_eager(query, weights, pooled, table, lengths, group, topk)
                    if not _equal_bits_rank(result, expected):
                        raise RuntimeError("32K slot mismatch")
                    if (_RankGraph._capture is not _direct_rank_capture or
                            not 1<=len(_rank_cache)<=8 or len(_value_cache)!=11):
                        raise RuntimeError("Incomplete direct capture coverage")
                    print(f"NIGHT_CAPTURE {query.device} rank+value checked", flush=True)
                    _rank_long_verified = True
                    print(f"NIGHT_RANK {query.device} 32k slots OK", flush=True)
                return result
    return _rank_eager(query, weights, pooled, table, lengths, group, topk)


def sparse_attention(query, cache, slots, scale, value_dim):
    global _value_verified
    if query.size(0) == 1 and value_dim == 512:
        from sglang_kunlun.hooks.layers.mhc import _decode
        if _decode.get():
            result = _value_replay(query, cache, slots, scale)
            if result is not None:
                if (not _value_verified and len(_value_cache) == 11
                        and all(v.uses == 2 for v in _value_cache.values())):
                    _value_verified = True
                    print(f"NIGHT_VALUE {query.device} verified=11 twice OK", flush=True)
                return result
    return _sparse_eager(query, cache, slots, scale, value_dim)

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

"""Partition replicated KPool row scoring, retaining the exact query tiles.

Communicate logical groups, never physical addresses. Every rank expands
groups and open tails against its private page table, in bounded slices.
"""
_shard_first = set()
_shard_diagnostic = []


def _shard_choose(query, weights, pooled, lengths, rank):
    # Each rank starts on an existing 128-row tile boundary. The last
    # physical slice may have 480 rows. Only pad AFTER the real top-k.
    lo = 512 * rank
    stop = min(lo+512, query.shape[0])
    chosen = torch.empty((512,512), dtype=torch.int32, device=query.device)
    pooled_fp32 = pooled.float()
    cols = torch.arange(pooled.shape[0], device=query.device)
    for start in range(lo, stop, 128):
        tile = slice(start, min(start+128, stop))
        q = query[tile].float()
        closed = lengths[tile].long()[:, None] // 4
        dots = F.linear(q.flatten(0, 1), pooled_fp32).relu_()
        scores = (dots.view(q.size(0), q.size(1), -1) * weights[tile, :, None]).sum(1)
        scores.masked_fill_(cols[None, :] >= closed, -torch.inf)
        selected = scores.topk(512, dim=1, sorted=False).indices
        chosen[start-lo:start-lo+q.size(0)].copy_(selected)
    chosen[stop-lo:].zero_()
    return chosen


def _shard_place(chosen, lengths, table):
    device = table.device
    offsets = torch.arange(4, device=device, dtype=torch.int32)
    positions = torch.arange(2051, device=device, dtype=torch.int32)
    local = table.int()
    slots = torch.empty((lengths.shape[0],2051), dtype=torch.int32, device=device)
    for start in range(0, lengths.shape[0], 512):
        tile = slice(start, min(start+512, lengths.shape[0]))
        n = lengths[tile].int()[:, None]
        closed = n // 4
        ids = (chosen[tile, :, None] * 4 + offsets).flatten(1)
        tail = closed * 4 + offsets[None, :-1]
        ids = torch.cat((ids, tail), dim=1)
        ids = torch.where(closed <= 512, positions[None, :], ids)
        physical = local.index_select(0, ids.clamp(max=table.numel()-1).long().flatten())
        slots[tile].copy_(torch.where(ids < n, physical.view_as(ids), -1))
    return slots


def _shard_select(query, weights, pooled, table, lengths, group, topk, team, diagnostic):
    rows, heads, dim = query.shape
    if not (team.world_size == 8 and 0 <= team.rank_in_group < 8
            and rows in (4064,4096) and group == 4 and topk == 2048
            and weights.shape == (rows,heads) and lengths.shape == (rows,)
            and table.ndim == 1 and rows <= table.numel() <= 32768
            and pooled.shape == (table.numel()//4,dim)
            and query.dtype == pooled.dtype == torch.bfloat16
            and weights.dtype == torch.float32 and table.dtype == torch.int64
            and lengths.dtype in (torch.int32,torch.int64)
            and all(t.device == query.device for t in (weights,pooled,table,lengths))):
        raise ValueError("Unsupported TP8 KPool input")
    local = _shard_choose(query,weights,pooled,lengths,team.rank_in_group)
    gathered = local.new_empty((4096,512))
    team.all_gather_into_tensor(gathered,local)
    actual = _shard_place(gathered, lengths, table)
    key = (rows,pooled.shape[0])
    if diagnostic or key not in _shard_first:
        reference = _rank_eager(query,weights,pooled,table,lengths,group,topk)
        if reference.dtype != actual.dtype or not torch.equal(actual,reference):
            raise RuntimeError(f"Replicated KPool disagrees on {key} rank {team.rank_in_group}")
        _shard_first.add(key)
        if diagnostic:
            _shard_diagnostic.append(key)
            if len(_shard_diagnostic) == 88:
                if ([k[0] for k in _shard_diagnostic] != [4096]*77 + [4064]*11
                        or len(set(_shard_diagnostic)) != 8):
                    raise RuntimeError("Unexpected 32K KPool chunk sequence")
                print(f"NIGHT_SHARD {query.device} chunks=8 verified=88 slots OK", flush=True)
            if len(_shard_diagnostic) > 88:
                raise RuntimeError("Too many KPool diagnostic calls")
    return actual
