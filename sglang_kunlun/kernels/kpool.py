"""Eager NoPE KPool for BF16 GLM. Cache addresses are SGLang token slots."""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
    rows = []
    for start in range(0, query.size(0), 32):
        tile = slice(start, start + 32)
        q = query[tile].float()
        n = lengths[tile].long()[:, None]
        closed = n // group
        dots = F.linear(q.flatten(0, 1), pooled.float()).relu_()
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
    for start in range(0, query.size(0), 16):
        ids = slots[start:start+16]
        keys = cache.index_select(0, ids.clamp_min(0).long().flatten())
        keys = keys.view(ids.size(0), ids.size(1), value_dim)
        q = query[start:start+16]
        logits = torch.bmm(q.contiguous(), keys.transpose(1, 2)).float() * scale
        logits.masked_fill_((ids < 0)[:, None, :], -torch.inf)
        pieces.append(torch.bmm(logits.softmax(-1).to(keys.dtype), keys))
    return torch.cat(pieces)


def index_slots(indexer, x, q_lora, batch, meta, capacity):
    """Pool four consecutive index keys using the learned gate and offset."""
    if not (indexer.skip_rope and indexer.index_kpool_compress and
            indexer.index_kpool_always_select_tail and x.dtype == torch.bfloat16):
        raise NotImplementedError("The eager KPool path requires compressed BF16 NoPE keys")
    if meta.page_table_1.size(0) != 1 or batch.out_cache_loc.numel() != x.size(0):
        raise NotImplementedError("The eager KPool path requires one unpadded request")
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
    end = table.numel() // group * group
    entries = cache.index_select(0, table[:end]).view(-1, group, 2, dim)
    logits = entries[:, :, 1].float() + indexer.index_kpool_compress_ape
    pooled = (entries[:, :, 0].float() * logits.softmax(1)).sum(1).to(x.dtype)
    # Both sides of the index dot product stay BF16. The shared
    # orthogonal rotation cancels without FP8 quantization.
    q, _ = indexer.wq_b(q_lora)
    q = q.view(-1, indexer.n_heads, dim)
    weights = F.linear(x.float(), indexer.weights_proj.weight)
    weights = weights * (indexer.n_heads * dim) ** -0.5
    return select_slots(q, weights, pooled, table, meta.dsa_seqlens_expanded,
                        group, indexer.index_topk)
