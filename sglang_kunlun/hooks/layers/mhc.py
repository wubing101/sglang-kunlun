"""Kunlun Sinkhorn for DeepSeek V4 and opt-in GLM-5 Next decode."""

from __future__ import annotations

import os
from contextvars import ContextVar

import torch
import kunlun_ops
from sglang.srt.plugins.hook_registry import HookType, plugin_hook


@plugin_hook(
    "sglang.kernels.ops.layernorm.mhc.hc_split_sinkhorn",
    type=HookType.REPLACE,
)
def hc_split_sinkhorn_kunlun(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    """Run Sinkhorn through the Kunlun op while preserving the 0.5.14 contract."""
    batch, seq_len, _ = mixes.shape
    pre = mixes.new_empty(batch, seq_len, hc_mult)
    post = mixes.new_empty(batch, seq_len, hc_mult)
    comb = mixes.new_empty(batch, seq_len, hc_mult, hc_mult)
    if mixes.numel() == 0:
        return pre, post, comb

    flat_tokens = batch * seq_len
    flat_pre = pre.view(flat_tokens, hc_mult)
    flat_post = post.view(flat_tokens, hc_mult)
    flat_comb = comb.view(flat_tokens, hc_mult * hc_mult)
    kunlun_ops.mhc_split_sinkhorn(
        mixes.reshape(flat_tokens, -1),
        hc_scale,
        hc_base,
        flat_pre,
        flat_post,
        flat_comb,
        hc_mult,
        sinkhorn_iters,
        eps,
    )
    return pre, post, comb


_GLM_MHC = os.getenv("SGLANG_KUNLUN_GLM_MHC") == "1"
_decode = ContextVar("glm_mhc_decode", default=False)


def _glm_model_forward(original_fn, self, input_ids, positions, forward_batch, *args, **kwargs):
    # A one-token chunk at the end of prefill is still an extend.
    # Linked mHC/MoE/KDA graph slots are valid for one decoding row only.
    token = _decode.set(_GLM_MHC and forward_batch.forward_mode.is_decode()
                        and forward_batch.batch_size == 1)
    try:
        global _night_segments
        if (_night_segments is None and not _decode.get()
                and os.path.isfile("/models/nightctl/profile")):
            _night_segments = _NightPrefillSegments(self)
        if _night_segments is not None:
            return _slot_forward(_night_segments.run, original_fn, self, input_ids, positions, forward_batch, *args, **kwargs)
        return _slot_forward(original_fn, self, input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        _decode.reset(token)


def _glm_hc_pre(original_fn, self, hc_fn, hc_scale, hc_base, hidden_states,
                out_norm_weight, out_norm_eps):
    """Fuse the tiny 4x4 normalization loop. Keep the unfused norm contract."""
    cfg = self.config
    if not (
        _decode.get()
        and cfg.hc_mult == 4
        and cfg.hc_sinkhorn_iters == 20
        and hidden_states.shape == (1, 4 * 4096)
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and hc_fn.dtype == hc_scale.dtype == hc_base.dtype == torch.float32
    ):
        return original_fn(
            self, hc_fn, hc_scale, hc_base, hidden_states, out_norm_weight, out_norm_eps
        )

    flat = hidden_states.float()
    inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
    mixes = torch.nn.functional.linear(flat, hc_fn) * inv
    pre, post, comb = hc_split_sinkhorn_kunlun(
        mixes.view(1, 1, 24), hc_scale, hc_base,
        hc_mult=cfg.hc_mult, sinkhorn_iters=cfg.hc_sinkhorn_iters, eps=cfg.hc_eps,
    )
    layer_input = (pre.view(1, 4, 1) * flat.view(1, 4, -1)).sum(dim=1)
    # False lets the caller apply out_norm_weight, just like _mhc_pre_torch.
    return layer_input.to(hidden_states.dtype), comb.view(1, 16), post.view(1, 4), False


"""Opt-in graph implementation appended only to the isolated GLM test plugin.

One server worker per device. The stage recipe disables overlap, speculative
decoding, outer graph capture and concurrent requests. The returned tensors
must remain valid after later replays, including when used as the next input.
"""
import threading

def _night_pre_reference(x, fn, scale, bias):
    from sglang.kernels.ops.layernorm import mhc as _night_mhc
    return _night_mhc._mhc_pre_torch(
        x.view(1, 4, 4096), fn, scale, bias, 1e-5, 1e-6, 1e-6, 2., 20
    )


"""Replace only the 39 FP32 normalizations in _night_pre_impl on 0036."""
import ctypes as _night_ctypes


_night_sink_lib = None
_night_verified_weights = set()


def _night_sink(z):
    global _night_sink_lib
    if _night_sink_lib is None:
        lib = _night_ctypes.CDLL("/models/night_sink.so")
        lib.night_sink.argtypes = [
            _night_ctypes.c_void_p, _night_ctypes.c_void_p,
            _night_ctypes.c_int, _night_ctypes.c_void_p,
        ]
        lib.night_sink.restype = None
        _night_sink_lib = lib
    if (z.shape != (1, 4, 4) or not z.is_cuda or not z.is_contiguous()
            or z.dtype != torch.float32 or z.device.index != torch.cuda.current_device()):
        raise RuntimeError("Unexpected normalization tensor")
    out = torch.empty_like(z)
    _night_sink_lib.night_sink(z.data_ptr(), out.data_ptr(), 39,
                               torch.cuda.current_stream().cuda_stream)
    return out


def _night_pre_impl(x, fn, scale, bias):
    # Match _mhc_pre_torch including every individual FP32 operation and the
    # dtype conversion after the weighted sum. All shapes guarded in the hook.
    flat = x.view(1, 16384).float()
    inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
    mixes = torch.nn.functional.linear(flat, fn) * inv
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + bias[:4]) + 1e-6
    post = 2. * torch.sigmoid(mixes[:, 4:8] * scale[1] + bias[4:8])
    logits = mixes[:, 8:].view(1, 4, 4) * scale[2] + bias[8:].view(4, 4)
    comb = _night_sink(logits.softmax(-1) + 1e-6)
    layer_input = (pre.unsqueeze(-1) * x.view(1, 4, 4096).float()).sum(dim=1).to(x.dtype)
    return post.unsqueeze(-1), comb, layer_input


def _night_verify_sink(args, actual):
    # The one-request worker owns exactly two immutable hc_fn matrices per
    # decoder layer. Compare all three outputs on first use of each matrix.
    if len(_night_verified_weights) >= 90:
        return
    key = args[1].data_ptr()
    if key in _night_verified_weights:
        return
    expected = _night_pre_reference(*args)
    for name, a, b in zip(("post", "comb", "layer_input"), actual, expected):
        if not _night_same_bits(a, b):
            raise RuntimeError(f"XTDK mHC first-use mismatch in {name}")
    _night_verified_weights.add(key)
    if len(_night_verified_weights) == 90:
        print(f"NIGHT_SINK {args[0].device} weights=90 bits OK", flush=True)


def _night_post_impl(x, residual, comb, post):
    from sglang.kernels.ops.layernorm import mhc as _night_mhc
    y = _night_mhc._mhc_post_torch(
        x, residual.view(1, 4, 4096), post.view(1, 4, 1), comb.view(1, 4, 4)
    )
    return (y.view(1, 16384),)


class _NightReplay:
    def __init__(self, impl):
        self.impl = impl
        self.owner = None

    def _capture(self, args):
        shared = getattr(self, "_feed_static", None)
        self.buf = (shared,) if shared is not None else tuple(a.contiguous().clone() for a in args)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.impl(*self.buf)
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.out = self.impl(*self.buf)

    def __call__(self, *args):
        owner = (threading.get_ident(), args[0].device, torch.cuda.current_stream())
        if self.owner is None:
            self._capture(args)
            self.owner = owner
            self.graph.replay()
            direct = self.impl(*args)
            for a, b in zip(direct, self.out):
                if not torch.equal(a.cpu(), b.cpu()):
                    raise RuntimeError("Reference graph failed its first replay")
            print(f"NIGHT_CHECK {self.impl.__name__} {args[0].device} equal", flush=True)
        elif self.owner == owner:
            for target, source in zip(self.buf, args):
                if target is not source:
                    target.copy_(source)
            self.graph.replay()
        else:
            return self.impl(*args)
        return tuple(a.clone() for a in self.out)


_night_pre = _NightReplay(_night_pre_impl)
_night_post = _NightReplay(_night_post_impl)


def _night_pre_hook(original_fn, self, hc_fn, hc_scale, hc_base, hidden_states,
                    out_norm_weight, out_norm_eps):
    cfg = self.config
    if _night_prefill_supported(hidden_states, hc_fn, hc_scale, hc_base, cfg):
        return _night_prefill(hidden_states, hc_fn, hc_scale, hc_base)
    if not (
        _decode.get() and not torch.is_grad_enabled()
        and hidden_states.shape == (1, 16384) and hidden_states.is_cuda
        and cfg.hc_mult == 4 and cfg.hc_sinkhorn_iters == 20
        and cfg.rms_norm_eps == 1e-5 and cfg.hc_eps == 1e-6
        and hidden_states.dtype == torch.bfloat16
        and hc_fn.shape == (24, 16384) and hc_base.shape == (24,) and hc_scale.shape == (3,)
        and hc_fn.dtype == hc_scale.dtype == hc_base.dtype == torch.float32
    ):
        return original_fn(self, hc_fn, hc_scale, hc_base, hidden_states, out_norm_weight, out_norm_eps)
    args = (hidden_states, hc_fn, hc_scale, hc_base)
    post, comb, x = _night_pre(*args)
    _night_verify_sink(args, (post, comb, x))
    return x, comb.view(1, 16), post.view(1, 4), False


def _night_post_hook(original_fn, self, hidden_states, residual, h_res, h_post):
    if not (
        _decode.get() and not torch.is_grad_enabled()
        and hidden_states.shape == (1, 4096) and hidden_states.is_cuda
        and residual.shape == (1, 16384)
        and hidden_states.dtype == residual.dtype == torch.bfloat16
        and h_res.shape == (1, 16) and h_post.shape == (1, 4)
        and h_res.dtype == h_post.dtype == torch.float32
    ):
        return original_fn(self, hidden_states, residual, h_res, h_post)
    return _night_post(hidden_states, residual, h_res, h_post)[0]


if _GLM_MHC:
    plugin_hook(
        "sglang.srt.models.glm5_next.Glm5NextModel.forward", type=HookType.AROUND
    )(_glm_model_forward)
    plugin_hook(
        "sglang.srt.models.glm5_next.Glm5NextDecoderLayer._hc_pre", type=HookType.AROUND
    )(_night_pre_hook)
    plugin_hook(
        "sglang.srt.models.glm5_next.Glm5NextDecoderLayer.hc_post", type=HookType.AROUND
    )(_night_post_hook)


@plugin_hook(
    "sglang.srt.models.deepseek_v4.get_mhc_ops",
    type=HookType.REPLACE,
)
def get_mhc_ops_kunlun():
    """Resolve the MHC ops through the hooked module instead of ``sgl_kernel``.

    Upstream short-circuits to ``sgl_kernel.hc_split_sinkhorn`` on XPU, which
    returns fp16 ``post``/``comb``. Golden reaches the Kunlun replacement
    registered on the layernorm module, whose outputs follow the fp32 ``mixes``
    dtype, so route through that module to keep the mHC boundary aligned.

    ``MhcOps`` gained ``mhc_fused_post_pre``, ``mhc_pre``, ``mhc_post`` and
    ``fused_hc_head`` in 4.1 (the V4-Flash model never resolved this NamedTuple).
    XPU takes the ``_is_xpu`` branches that call ``mhc_pre`` / ``mhc_post`` /
    ``fused_hc_head``, so each is bound to the repo's own torch reference; the
    TileLang/DeepGEMM kernels behind them are gated off by this deployment's
    ``SGLANG_OPT_USE_TILELANG_MHC_PRE`` / ``..._MHC_POST`` / ``DEEPGEMM_HC_PRENORM``.
    """
    from sglang.srt.models.deepseek_v4 import MhcOps
    from sglang.srt.models import deepseek_v4 as dsv4
    from sglang.kernels.ops.layernorm import mhc as mhc_module

    def mhc_pre_torch(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=None,
        norm_eps=None,
    ):
        """Kernel-signature wrapper over `_mhc_pre_torch` (3-tuple, no norm).

        The norm variant is only produced by the TileLang kernel, which this
        deployment disables, so `norm_weight`/`norm_eps` are accepted and
        ignored to preserve the caller's contract.
        """
        return mhc_module._mhc_pre_torch(
            residual=residual,
            fn=fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=rms_eps,
            hc_pre_eps=hc_pre_eps,
            hc_sinkhorn_eps=hc_sinkhorn_eps,
            hc_post_mult_value=hc_post_mult_value,
            sinkhorn_repeat=sinkhorn_repeat,
        )

    return MhcOps(
        hc_split_sinkhorn=mhc_module.hc_split_sinkhorn,
        mhc_fused_post_pre=None,
        npu_hc_pre=None,
        mhc_pre=mhc_pre_torch,
        mhc_post=mhc_module._mhc_post_torch,
        fused_hc_head=dsv4.hc_head_torch,
    )


from .mhc_post import register_hooks as _register_mhc_post

_register_mhc_post()

"""Optional per-layer MoE graph for the private single-request 32K server.

Capture the local TP computation only. Routing is recomputed inside the graph.
No shared TP buffer, cache index, collective or request object is cached here.
"""


def _night_moe_hook(original_fn, self, hidden_states, gemm_output_zero_allocator=None,
                    input_ids=None, input_ids_global=None, skip_shared_experts=False,
                    use_vision_topk=False, return_moe_output=False, leave_output_sum=False):
    if not (
        _decode.get() and not torch.is_grad_enabled()
        and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape == (1, 4096)
        and not self.reduce_results and not self._enable_a2a_moe
        and not self._fuse_shared_experts_inside_sbo
        and not getattr(self, "is_hash", False)
        and gemm_output_zero_allocator is None and input_ids is None and input_ids_global is None
        and not (skip_shared_experts or use_vision_topk or return_moe_output or leave_output_sum)
    ):
        return original_fn(
            self, hidden_states, gemm_output_zero_allocator, input_ids,
            input_ids_global=input_ids_global, skip_shared_experts=skip_shared_experts,
            use_vision_topk=use_vision_topk, return_moe_output=return_moe_output,
            leave_output_sum=leave_output_sum,
        )
    replay = getattr(self, "_night_local_expert", None)
    if replay is None:
        from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

        def _night_expert_impl(x):
            # Some layers write their result over the input or reuse a
            # caller-owned output buffer. Keep both out of captured storage.
            with moe_output_buffer_ctx(None):
                return (original_fn(self, x.clone()),)

        replay = _NightReplay(_night_expert_impl)
        replay._feed_static = _feed_bind(self, hidden_states)
        actual = replay(hidden_states)[0]
        # A changed input catches a graph that hard-coded the first routing.
        # Replaying the original also checks that its result survived reuse.
        changed = -hidden_states
        expect = _night_expert_impl(changed)[0]
        second = replay(changed)[0]
        again = replay(hidden_states)[0]
        for observed, reference in ((second, expect), (again, actual)):
            if not torch.equal(observed.cpu(), reference.cpu()):
                raise RuntimeError(f"MoE graph mismatch at layer {self.layer_id}")
        self._night_local_expert = replay
        if self.layer_id == 44:
            print(f"NIGHT_MOE {hidden_states.device} layer44 changed input OK", flush=True)
        return actual
    _feed_confirm(self, hidden_states, replay.buf[0])
    return replay(hidden_states)[0]


if _GLM_MHC:
    plugin_hook(
        "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal", type=HookType.AROUND
    )(_night_moe_hook)

"""GLM single-token KDA graph. Never re-use a request's slot or batch object.

Each graph targets one layer of a private single-request server. The layer
performs its own in-place state update so ordinary stateless graph warmup
would silently advance the recurrence multiple times. Setup is transactional.
"""
from dataclasses import replace as _night_replace


def _night_kda_owner(backend, x):
    cache = backend.req_to_token_pool.mamba_pool.mamba_cache
    return (threading.get_ident(), torch.cuda.current_stream(), x.device, id(backend),
            id(cache), cache.conv[0].data_ptr(), cache.temporal.data_ptr())


def _night_same_bits(a, b):
    # The unoccupied state rows may contain NaNs. Check unchanged bits too.
    return (a.dtype == b.dtype and a.shape == b.shape and
            torch.equal(a.cpu().contiguous().view(torch.uint8),
                        b.cpu().contiguous().view(torch.uint8)))


class _NightKDA:
    def __init__(self, fn, layer, batch, backend, hidden, state):
        meta = backend.forward_metadata
        self.owner = _night_kda_owner(backend, hidden)
        shared = _feed_bind(layer, hidden)
        self.x = hidden.contiguous().clone() if shared is None else shared
        self.slot, self.starts = _slot_storage(backend, self.owner, meta)
        self.graph = torch.cuda.CUDAGraph()
        self.stream = torch.cuda.Stream()
        original = tuple(t.clone() for t in state)

        def rewind(copy_to=None):
            for tensor, prior in zip(state, original):
                tensor.copy_(prior)
                if copy_to is not None:
                    tensor[copy_to].copy_(prior[index])

        def eager(x, indices):
            backend.forward_metadata = _night_replace(
                meta, mamba_cache_indices=indices, query_start_loc=self.starts)
            try:
                return fn(layer, x, batch)
            finally:
                backend.forward_metadata = meta

        def check(x, indices, case, copy_to=None):
            # Run each input on identical conv and temporal state, compare all
            # slots including the sentinel before proceeding to the next one.
            rewind(copy_to)
            ref = eager(x, indices).clone()
            after = tuple(t.clone() for t in state)
            rewind(copy_to)
            self.replay(x, indices, meta.query_start_loc)
            for name, a, b in zip(("output", "conv", "ssm"), (self.out, *state), (ref, *after)):
                if not _night_same_bits(a, b):
                    raise RuntimeError(f"KDA graph mismatch {layer.layer_idx} {name} {case}")

        try:
            index = int(self.slot.cpu().item())
            assert 0 < index < state[0].shape[0] and self.starts.cpu().tolist() == [0, 1]
            self.stream.wait_stream(torch.cuda.current_stream())
            try:
                with torch.cuda.stream(self.stream):
                    eager(self.x, self.slot)
                    rewind()
                    eager(self.x, self.slot)
                    rewind()
            finally:
                torch.cuda.current_stream().wait_stream(self.stream)
            torch.cuda.synchronize()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.out = eager(self.x, self.slot)
            torch.cuda.synchronize()
            check(hidden, meta.mamba_cache_indices, "current")
            # Slot zero is reserved. Exercise another nonzero slot with the
            # same valid pre-step state, never an uninitialized recurrence.
            other = 2 if index == 1 else 1
            check(-hidden, torch.full_like(self.slot, other), "changed", copy_to=other)
        finally:
            backend.forward_metadata = meta
            rewind()
        print(f"NIGHT_KDA layer={layer.layer_idx} {hidden.device} state OK", flush=True)

    def replay(self, x, slot, starts, refresh=True):
        if x is not self.x:
            self.x.copy_(x)
        if refresh:
            self.slot.copy_(slot)
            self.starts.copy_(starts)
        self.graph.replay()
        return self.out.clone()


def _night_kda_hook(original_fn, self, hidden_states, forward_batch, **kwargs):
    def regular():
        return original_fn(self, hidden_states, forward_batch, **kwargs)

    if not (
        _decode.get() and forward_batch.logical_forward_mode.is_decode()
        and forward_batch.batch_size == 1
        and forward_batch.mamba_track_mask is None
        and hidden_states.shape == (1, 4096)
        and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
    ):
        return regular()
    from sglang.srt.model_executor.forward_context import get_attn_backend
    backend = getattr(get_attn_backend(), "linear_attn_backend", None)
    if (type(backend).__name__ != "KunlunKDAAttnBackend" or backend.enable_unified_memory
            or backend.req_to_token_pool.layer_transfer_counter is not None):
        return regular()
    meta = backend.forward_metadata
    slot, starts = meta.mamba_cache_indices, meta.query_start_loc
    if (slot.shape != (1,) or starts.shape != (2,) or slot.device != hidden_states.device
            or starts.device != hidden_states.device or meta.mamba_track_indices is not None):
        return regular()
    replay = getattr(self, "_night_recurrent_graph", None)
    fresh = replay is None
    if replay is None:
        cache = backend.req_to_token_pool.mamba2_layer_cache(self.layer_idx)
        state = (cache.conv[0], cache.temporal)
        if (cache.replayssm_d is not None or len(cache.conv) != 1
                or state[0].shape[0] != state[1].shape[0] or state[0].shape[0] < 3
                or sum(t.numel() * t.element_size() for t in state) > 32 * 1024**2):
            return regular()
        replay = _NightKDA(original_fn, self, forward_batch, backend, hidden_states, state)
        self._night_recurrent_graph = replay
    else:
        _feed_confirm(self, hidden_states, replay.x)
    if (slot.dtype != replay.slot.dtype or starts.dtype != replay.starts.dtype
            or replay.owner != _night_kda_owner(backend, hidden_states)):
        return regular()
    return _slot_scope.get().consume(self.layer_idx, replay, hidden_states, slot, starts, fresh)


if _GLM_MHC:
    plugin_hook(
        "sglang.srt.models.glm5_next.Glm5NextLinearAttention.forward", type=HookType.AROUND
    )(_night_kda_hook)

"""Enable only a separately validated FP32 multi-row mHC kernel in prefill."""
_checked_rows = set()
_night_batch_lib = None


def _night_many(z):
    global _night_batch_lib
    n = z.size(0)
    if not (n in (4064, 4096) and z.shape == (n, 4, 4) and z.is_contiguous()
            and z.dtype == torch.float32 and z.is_cuda
            and z.device.index == torch.cuda.current_device()):
        raise RuntimeError("Bad 4x4 normalization layout")
    if _night_batch_lib is None:
        lib = _night_ctypes.CDLL("/models/night_sink.so")
        lib.night_batch.argtypes = [
            _night_ctypes.c_void_p, _night_ctypes.c_void_p,
            _night_ctypes.c_int, _night_ctypes.c_void_p,
        ]
        lib.night_batch.restype = None
        _night_batch_lib = lib
    out = torch.empty_like(z)
    _night_batch_lib.night_batch(z.data_ptr(), out.data_ptr(), n,
                                 torch.cuda.current_stream().cuda_stream)
    # No outer prefill graph in the isolated deployment. Compare the entire
    # first matrix batch for each shape, including non-aligned final chunks.
    if n not in _checked_rows:
        reference = z
        for i in range(39):
            reference = reference / (reference.sum(-2 if i % 2 == 0 else -1,
                                                    keepdim=True) + 1e-6)
        if not _night_same_bits(out, reference):
            raise RuntimeError(f"mHC prefill mismatch n={n}")
        _checked_rows.add(n)
        print(f"NIGHT_ROWS {z.device} n={n} bits OK", flush=True)
    return out


def _night_prefill(x, fn, scale, bias):
    n = x.shape[0]
    flat = x.view(n, 16384).float()
    inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
    mixes = torch.nn.functional.linear(flat, fn) * inv
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + bias[:4]) + 1e-6
    post = 2. * torch.sigmoid(mixes[:, 4:8] * scale[1] + bias[4:8])
    logits = mixes[:, 8:].view(n, 4, 4) * scale[2] + bias[8:].view(4, 4)
    comb = _night_many(logits.softmax(-1) + 1e-6)
    weighted = (pre.unsqueeze(-1) * flat.view(n, 4, 4096)).sum(dim=1).to(x.dtype)
    return weighted, comb.view(n, 16), post.view(n, 4), False


def _night_prefill_supported(x, fn, scale, bias, cfg):
    return (not _decode.get() and not torch.is_grad_enabled()
            and x.ndim == 2 and x.shape[1] == 16384 and x.shape[0] in (4064, 4096)
            and x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
            and cfg.hc_mult == 4 and cfg.hc_sinkhorn_iters == 20
            and cfg.rms_norm_eps == 1e-5 and cfg.hc_eps == 1e-6
            and fn.shape == (24, 16384) and scale.shape == (3,) and bias.shape == (24,)
            and fn.dtype == scale.dtype == bias.dtype == torch.float32
            and x.device == fn.device == scale.device == bias.device)

"""Opt-in fixed-weight single-token mHC readouts for GLM only.

A layer's attention input and MLP input each have a dedicated graph. The MLP
input includes the preceding attention post update. Workspaces are private to
the owner. Keep all collectives, sparse indices and recurrent caches outside.
"""
_boundary_seen = set()


def _boundary_weights(layer, mlp):
    if mlp:
        return layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base
    return layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base


class _NightBoundary(_NightReplay):
    def __init__(self, layer, norm, mlp, args):
        self.weights = _boundary_weights(layer, mlp)
        self._factors = _expanded_scales(self.weights[1])
        self.norm = norm
        self.norm_weight = norm.weight if norm is not None else None
        self.owner = (threading.get_ident(), args[0].device, torch.cuda.current_stream())

        self._post_layer_id = layer.layer_id
        def block(*values):
            residual = _post_graph(self._post_layer_id, "mlp", *values) if mlp else values[0]
            post, comb, x = _affine_pre(residual, self.weights[0], self._factors,
                                          self.weights[2], joined=True)
            normalized = norm(x) if norm is not None else x
            return post, comb, x, normalized, residual

        self.impl = block
        self._capture(args)
        # In addition to testing each parameter binding, replay twice with
        # changed activations to detect stale values or norm scratch aliasing.
        for values in ((-args[0], *args[1:]), args):
            self.run(values)
            residual = _night_post_impl(*values)[0] if mlp else values[0]
            post, comb, x = _night_pre_reference(residual, *self.weights)
            xn = norm(x) if norm is not None else x
            for seen, expected in zip(self.out, (post, comb, x, xn, residual)):
                if not _night_same_bits(seen, expected):
                    raise RuntimeError(f"mHC block mismatch {layer.layer_id} {mlp}")
        _night_verify_sink((residual, *self.weights), self.out[:3])
        key = (layer.layer_id, mlp)
        if key in _boundary_seen:
            raise RuntimeError("Duplicate mHC readout")
        _boundary_seen.add(key)
        if _boundary_seen == {(i, side) for i in range(45) for side in (False, True)}:
            print(f"NIGHT_BOUND {args[0].device} verified=90 changed OK", flush=True)
            print(f"NIGHT_AFFINE {args[0].device} verified=90 joined OK", flush=True)

    def matches(self, layer, norm, mlp, x):
        return (self.owner == (threading.get_ident(), x.device, torch.cuda.current_stream())
                and norm is self.norm and (norm is None or norm.weight is self.norm_weight)
                and all(a is b for a, b in zip(self.weights, _boundary_weights(layer, mlp))))

    def run(self, args):
        for dst, source in zip(self.buf, args):
            dst.copy_(source)
        self.graph.replay()


def _boundary_dispatch(state, norm, x, residual=None):
    if not (_decode.get() and not torch.is_grad_enabled() and state.hc_mult == 4
            and x.is_cuda and x.dtype == torch.bfloat16
            and (norm is None or type(norm).__name__ == "RMSNorm")):
        return None
    mlp = residual is not None
    layer = getattr(state.hc_attn_pre, "__self__", None)
    if (type(layer).__name__ != "Glm5NextDecoderLayer" or layer.is_nextn
            or getattr(state.hc_ffn_pre, "__self__", None) is not layer):
        return None
    if mlp:
        if not (x.shape == (1, 4096) and residual.shape == (1, 16384)
                and residual.dtype == torch.bfloat16
                and state.h_res is not None and state.h_post is not None
                and state.h_res.shape == (1, 16) and state.h_post.shape == (1, 4)
                and state.h_res.dtype == state.h_post.dtype == torch.float32
                and residual.device == state.h_res.device == state.h_post.device == x.device):
            return None
        prev = getattr(state, "_night_attn_readout", None)
        if not (isinstance(prev, _LinkedBoundary) and prev.owns(state, residual)
                and prev.matches(layer, prev.norm, False, x)):
            return None
        args = (x, residual, state.h_res, state.h_post)
        attr = "_night_mlp_readout"
    else:
        if x.shape != (1, 16384):
            return None
        args = (x,)
        attr = "_night_attn_readout"
    replay = getattr(state, attr, None)
    if replay is not None:
        if not replay.matches(layer, norm, mlp, x):
            return None
        if mlp and not (replay.terms[0] is residual and replay.terms[1] is state.h_res
                        and replay.terms[2] is state.h_post):
            return None
        replay.run(args)
        replay.recheck(layer, mlp, args)
    else:
        cfg = layer.config
        fn, scale, base = _boundary_weights(layer, mlp)
        if not (cfg.hc_mult == 4 and cfg.hc_sinkhorn_iters == 20
                and cfg.rms_norm_eps == 1e-5 and cfg.hc_eps == 1e-6
                and fn.shape == (24, 16384) and scale.shape == (3,) and base.shape == (24,)
                and fn.dtype == scale.dtype == base.dtype == torch.float32
                and fn.device == scale.device == base.device == x.device):
            return None
        replay = _LinkedBoundary(layer, norm, mlp, args)
        setattr(state, attr, replay)
    state.h_res = replay.comb
    state.h_post = replay.post
    return _feed_publish(layer, mlp, replay), replay.residual


def _boundary_attn(original_fn, self, hidden_states, out_norm=None):
    result = _boundary_dispatch(self, out_norm, hidden_states)
    if result is None:
        return original_fn(self, hidden_states, out_norm)
    return result


def _boundary_mlp(original_fn, self, hidden_states, residual, out_norm=None):
    result = _boundary_dispatch(self, out_norm, hidden_states, residual)
    if result is None:
        return original_fn(self, hidden_states, residual, out_norm)
    return result


if _GLM_MHC:
    _path = "sglang.srt.layers.layer_boundary.residual.mhc.MHCState"
    plugin_hook(_path + ".read_attn_input", type=HookType.AROUND)(_boundary_attn)
    plugin_hook(_path + ".update_and_read_ffn_input", type=HookType.AROUND)(_boundary_mlp)

"""Per-layer links for the two internal mHC updates (private TP8 decode only).

Each of the 45 layers owns independent residual and coefficient buffers.
Only the three internal tensors are borrowed until the end of the same
layer call. The hidden activations passed outside these links remain owned
by the caller. No links between requests, streams or layers are assumed.
"""
_link_verified = set()


def _link_verify(layer_id, stage, actual, expected):
    if len(actual) != len(expected) or not all(
            _night_same_bits(a, b) for a, b in zip(actual, expected)):
        raise RuntimeError(f"mHC link mismatch {layer_id} {stage}")
    _link_verified.add((layer_id, stage))
    if len(_link_verified) == 90:
        if _link_verified != {(i, s) for i in range(45) for s in ("mlp", "end")}:
            raise RuntimeError("Unexpected layer count")
        print(f"NIGHT_LINK {actual[0].device} verified=90 reuse OK", flush=True)
        if _residual_sites != _link_verified:
            raise RuntimeError("Incomplete post graph coverage")
        print(f"NIGHT_POST {actual[0].device} verified=90 twice OK", flush=True)


class _LinkedBoundary(_NightBoundary):
    def _capture(self, args):
        # The attention graph owns a copy of the residual. For MLP the
        # preceding graph already owns the three inputs, including views.
        impl = self.impl
        self.terms = args[1:]
        self.impl = lambda x: impl(x, *self.terms)
        super()._capture(args[:1])
        self.comb = self.out[1].view(1, 16)
        self.post = self.out[0].view(1, 4)
        self.residual = self.out[4]
        self.rechecked = False

    def run(self, args):
        # Called twice during setup by the original boundary's tests.
        self.buf[0].copy_(args[0])
        self.graph.replay()

    def owns(self, state, residual):
        return (self.residual is residual and state.h_res is self.comb
                and state.h_post is self.post)

    def recheck(self, layer, mlp, args):
        if mlp and not self.rechecked:
            # Second real call, after the attention graph has written its
            # buffers again. Recompute independently using the original math.
            residual = _night_post_impl(*args)[0]
            post, comb, x = _night_pre_reference(residual, *self.weights)
            normalized = self.norm(x) if self.norm is not None else x
            _link_verify(layer.layer_id, "mlp", self.out, (post, comb, x, normalized, residual))
            self.rechecked = True


_end_verified = set()


def _end_direct(layer, prev, x):
    # The residual kernel overwrites every element of a fresh output. Its four
    # inputs are read on the caller's stream, including the live TP sum.
    i = layer.layer_id
    if i != prev._post_layer_id:
        raise RuntimeError("Unexpected residual layer")
    if not getattr(prev, "_end_ready", False):
        for value in (-x, x):
            result = _post_graph(i, "end", value, prev.residual, prev.comb, prev.post)
            expected = _night_post_impl(value, prev.residual, prev.comb, prev.post)[0]
            if not _night_same_bits(result, expected):
                raise RuntimeError("Direct mHC writeback mismatch")
        prev._end_ready = True
        return result
    result = _post_graph(i, "end", x, prev.residual, prev.comb, prev.post)
    if i not in _end_verified:
        _link_verify(i, "end", (result,), _night_post_impl(x, prev.residual, prev.comb, prev.post))
        _end_verified.add(i)
        if _end_verified == set(range(45)):
            print(f"NIGHT_END {x.device} direct=45 twice OK", flush=True)
    return result


def _linked_apply(original_fn, self, hidden_states, residual):
    x = hidden_states
    prev = getattr(self, "_night_mlp_readout", None)
    layer = getattr(self.hc_ffn_pre, "__self__", None)
    if not (_decode.get() and not torch.is_grad_enabled() and self.hc_mult == 4
            and x.shape == (1, 4096) and x.dtype == torch.bfloat16 and x.is_cuda
            and isinstance(prev, _LinkedBoundary) and prev.owns(self, residual)
            and type(layer).__name__ == "Glm5NextDecoderLayer" and not layer.is_nextn
            and prev.matches(layer, prev.norm, True, x)):
        return original_fn(self, hidden_states, residual)
    return _end_direct(layer, prev, x)


if _GLM_MHC:
    plugin_hook(_path + ".apply_post", type=HookType.AROUND)(_linked_apply)

"""Activate host clocks only for the two additional diagnostic requests.

The private TP worker is single-request, with overlap disabled. No layer is
synchronized in isolation. A single wait at the end detects queued device
work that has not been charged to any host call. The all-reduce measurement
is time in the API including waits, never a network transfer estimate.
"""
import json as _seg_json
import os
import threading
import time as _seg_time


class _NightSegments:
    def __init__(self, model):
        from sglang.srt.distributed.parallel_state import GroupCoordinator
        from sglang.srt.layers.layer_boundary.residual.mhc import MHCState
        from sglang_kunlun.kernels import kpool

        self.owner = threading.get_ident()
        self.running = False
        self.chunk = 0
        self.position = 0
        self.logged = 0
        self.rank = torch.cuda.current_device()
        print(f"NIGHT_CLOCK rank={self.rank} active", flush=True)
        if len(model.layers) != 45:
            raise RuntimeError("Expected one full 45-layer model")
        for layer in model.layers:
            self.wrap(layer.self_attn, "forward", "kda" if layer.is_linear_attn else "mla")
            self.wrap(layer.mlp, "forward", "dense" if layer.layer_id < 3 else "moe")
        self.wrap(MHCState, "read_attn_input", "attn_read")
        self.wrap(MHCState, "update_and_read_ffn_input", "mlp_read")
        self.wrap(MHCState, "apply_post", "mlp_post")
        self.wrap(GroupCoordinator, "all_reduce", "reduce")
        for fn in ("index_slots", "select_slots", "sparse_attention"):
            self.wrap(kpool, fn, fn)

    def wrap(self, obj, name, group):
        fn = getattr(obj, name)
        def measured(*args, **kwargs):
            if not self.running or threading.get_ident() != self.owner:
                return fn(*args, **kwargs)
            start = _seg_time.perf_counter_ns()
            parent = self.children
            self.children = 0
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed = _seg_time.perf_counter_ns() - start
                self.times[group] = self.times.get(group, 0) + elapsed - self.children
                self.calls[group] = self.calls.get(group, 0) + 1
                self.children = parent + elapsed
        setattr(obj, name, measured)

    def run(self, fn, model, ids, positions, batch, *args, **kwargs):
        tokens = ids if ids is not None else kwargs.get("input_embeds")
        if tokens is None:
            tokens = batch.input_ids
        n = tokens.shape[0]
        if _decode.get():
            self.position += 1
            if self.position not in (4, 6, 8, 10, 12, 14):
                return fn(model, ids, positions, batch, *args, **kwargs)
        else:
            self.chunk += 1
            self.position = 0
        if self.logged >= 21:
            return fn(model, ids, positions, batch, *args, **kwargs)
        torch.cuda.synchronize()
        self.times, self.calls = {}, {}
        self.children = 0
        self.running = True
        start = _seg_time.perf_counter_ns()
        try:
            result = fn(model, ids, positions, batch, *args, **kwargs)
        finally:
            self.running = False
        end = _seg_time.perf_counter_ns()
        torch.cuda.synchronize()
        wait = _seg_time.perf_counter_ns() - end
        self.times["other"] = end - start - self.children
        self.times["drain"] = wait
        record = dict(rank=self.rank, chunk=self.chunk, pos=self.position, tokens=n,
                      counts=self.calls, us={k: round(v / 1000, 1) for k, v in self.times.items()})
        line = "NIGHT_SEG " + _seg_json.dumps(record, separators=(",", ":")) + "\n"
        if len(line) > 900:
            raise RuntimeError("Segment limit")
        os.write(1, line.encode("ascii"))
        self.logged += 1
        return result


_night_segments = None

"""Optional extra waits during the two diagnostics, never during the suite."""


class _NightPrefillSegments(_NightSegments):
    def __init__(self, model):
        super().__init__(model)
        from sglang_kunlun.kernels import causal_conv1d, k3_recurrent
        self.wrap(causal_conv1d, "kda_causal_conv1d_prefill_kunlun", "conv")
        self.wrap(k3_recurrent, "fused_recurrent_kda_extend", "recur")

    def _wait(self, key):
        start = _seg_time.perf_counter_ns()
        torch.cuda.synchronize()
        elapsed = _seg_time.perf_counter_ns() - start
        self.times[key] = self.times.get(key, 0) + elapsed
        self.children += elapsed

    def wrap(self, obj, name, group):
        super().wrap(obj, name, group)
        if group not in ('conv', 'recur', 'select_slots', 'sparse_attention', 'attn_read', 'mlp_read', 'mlp_post', 'reduce', 'moe', 'dense', 'kda', 'mla', 'index_slots'):
            return
        inner = getattr(obj, name)

        def fenced(*args, **kwargs):
            if self.position or not self.running or threading.get_ident() != self.owner:
                return inner(*args, **kwargs)
            # Account for work submitted before this operation separately.
            # Include the post-call wait in this group's elapsed time.
            self._wait("before_" + group)
            result = inner(*args, **kwargs)
            self._wait(group)
            return result
        setattr(obj, name, fenced)

"""Single-request BF16: bind one mHC output to one immutable consumer graph.

The first dispatch hands out an independent value. Its consumer can use the
producer's storage for capture, including the changed-input and restore checks.
Only after that setup does a later dispatch hand out the actual graph tensor.
All expert and KDA outputs are still cloned. No layer-to-layer aliasing.
"""
_feed_seen = set()


class _NightFeed:
    def __init__(self, value, key):
        self.value = value
        self.key = key
        self.first = value.clone()
        self.bound = False
        self.checked = False


def _feed_publish(layer, mlp, boundary):
    # Only called after _boundary_dispatch validated shape, caller, layer,
    # lifetime of the residual, thread and stream. Never lend an MLA input.
    value = boundary.out[3]
    if mlp:
        if layer.layer_id < 3 or type(layer.mlp).__name__ != "DeepseekV2MoE":
            return value.clone()
        consumer = layer.mlp
    else:
        if not layer.is_linear_attn or type(layer.self_attn).__name__ != "Glm5NextLinearAttention":
            return value.clone()
        consumer = layer.self_attn
    link = getattr(consumer, "_night_feed", None)
    if link is None:
        if not (value.shape == (1,4096) and value.is_contiguous() and value.dtype == torch.bfloat16
                and value.data_ptr() != boundary.residual.data_ptr()):
            raise RuntimeError("Unexpected boundary activation")
        link = consumer._night_feed = _NightFeed(value, (layer.layer_id, mlp))
        return link.first
    if link.value is not value or not link.bound:
        return value.clone()
    return value


def _feed_bind(consumer, x):
    link = getattr(consumer, "_night_feed", None)
    if link is None or link.first is not x or link.bound:
        return None
    if not _night_same_bits(x, link.value):
        raise RuntimeError("Input changed between normalization and graph setup")
    link.first = None
    link.bound = True
    return link.value


def _feed_confirm(module, x, storage):
    # This is the first *subsequent* real token, after all setup checks.
    link = getattr(module, "_night_feed", None)
    if link is None or not link.bound or link.checked:
        return
    if x is not link.value or x is not storage or link.key in _feed_seen:
        raise RuntimeError("Expected a unique direct activation path")
    link.checked = True
    _feed_seen.add(link.key)
    if len(_feed_seen) == 76:
        if ({i for i, mlp in _feed_seen if mlp} != set(range(3,45))
                or len({i for i, mlp in _feed_seen if not mlp and 0 <= i < 45}) != 34):
            raise RuntimeError("Unexpected KDA or MoE graph count")
        print(f"NIGHT_FEED {x.device} kda=34 moe=42 direct OK", flush=True)

"""Native decode only. Fused, fixed-width mHC post with unchanged reference checks."""
_residual_lib = None
_residual_sites = set()


def _post_call(x, residual, comb, post):
    global _residual_lib
    if _residual_lib is None:
        lib = _night_ctypes.CDLL("/models/night_residual.so")
        lib.night_residual.argtypes = [_night_ctypes.c_void_p]*5+[
            _night_ctypes.c_int, _night_ctypes.c_void_p]
        lib.night_residual.restype = None
        _residual_lib = lib
    result = torch.empty_like(residual)
    _residual_lib.night_residual(x.data_ptr(), residual.data_ptr(), comb.data_ptr(), post.data_ptr(),
                                 result.data_ptr(), _POST_PAIR, torch.cuda.current_stream().cuda_stream)
    return result


def _post_graph(layer_id, stage, x, residual, comb, post):
    if not (x.is_cuda and x.device.index==torch.cuda.current_device() and not torch.is_grad_enabled()
            and x.shape==(1,4096) and residual.shape==(1,16384)
            and comb.shape==(1,16) and post.shape==(1,4)
            and x.dtype==residual.dtype==torch.bfloat16 and comb.dtype==post.dtype==torch.float32
            and x.device==residual.device==comb.device==post.device
            and all(t.is_contiguous() for t in (x,residual,comb,post))
            and 0<=layer_id<45 and stage in ("mlp","end")):
        raise RuntimeError("Unexpected post graph binding")
    _residual_sites.add((layer_id,stage))
    return _post_call(x, residual, comb, post)

_POST_PAIR = 1

"""Keep projection and arithmetic order. Broadcast three immutable layer scales once."""
def _expanded_scales(scale):
    if scale.shape!=(3,) or scale.dtype!=torch.float32:
        raise ValueError("Unexpected mHC scale")
    return torch.cat((scale[:1].expand(4),scale[1:2].expand(4),scale[2:].expand(16)))


def _affine_pre(x,fn,factors,bias,joined):
    flat=x.view(1,16384).float()
    inv=torch.rsqrt(flat.square().mean(-1,keepdim=True)+1e-5)
    mixes=torch.nn.functional.linear(flat,fn)*inv
    shifted=mixes*factors+bias
    if joined:
        gates=torch.sigmoid(shifted[:,:8])
        pre=gates[:,:4]+1e-6
        post=2.*gates[:,4:8]
    else:
        pre=torch.sigmoid(shifted[:,:4])+1e-6
        post=2.*torch.sigmoid(shifted[:,4:8])
    comb=_night_sink(shifted[:,8:].view(1,4,4).softmax(-1)+1e-6)
    weighted=(pre.unsqueeze(-1)*flat.view(1,4,4096)).sum(1).to(x.dtype)
    return post.unsqueeze(-1),comb,weighted

"""Only immutable KDA slot and row offsets are shared within one decode step.

The two device buffers are private to one backend and stream. Each layer's
convolution and recurrent cache remains separate. Capturing a graph exercises
other slots, so always refresh the live indices after every initial capture.
"""
from contextvars import ContextVar as _SlotContext

_slot_scope = _SlotContext("night_kda_metadata", default=None)
_slots_verified = False


def _slot_storage(backend, owner, meta):
    shared = getattr(backend, "_night_slot_storage", None)
    slot, starts = meta.mamba_cache_indices, meta.query_start_loc
    if shared is None:
        shared = backend._night_slot_storage = (
            owner, slot.contiguous().clone(), starts.contiguous().clone())
    else:
        if owner != shared[0] or slot.dtype != shared[1].dtype or starts.dtype != shared[2].dtype:
            raise RuntimeError("Changed KDA slot storage owner")
        shared[1].copy_(slot)
        shared[2].copy_(starts)
    return shared[1:]


class _SlotStep:
    def __init__(self):
        self.layers = set()
        self.refreshes = 0

    def consume(self, layer, graph, x, slot, starts, fresh):
        if layer in self.layers or not 0 <= layer < 45 or len(self.layers) >= 34:
            raise RuntimeError("Unexpected KDA layer")
        first = not self.layers
        if first:
            self.fresh = fresh
            self.slot, self.starts = slot, starts
            self.dst_slot, self.dst_starts = graph.slot, graph.starts
        elif (self.fresh != fresh or self.slot is not slot or self.starts is not starts
              or self.dst_slot is not graph.slot or self.dst_starts is not graph.starts):
            raise RuntimeError("Metadata changed within one KDA step")
        self.layers.add(layer)
        refresh = first or fresh
        self.refreshes += int(refresh)
        result = graph.replay(x, slot, starts, refresh)
        if not _slots_verified and not (_night_same_bits(slot, graph.slot)
                                        and _night_same_bits(starts, graph.starts)):
            raise RuntimeError("KDA metadata modified during replay")
        return result

    def finish(self):
        global _slots_verified
        if len(self.layers) != 34 or self.refreshes != (34 if self.fresh else 1):
            raise RuntimeError("Incomplete KDA step")
        if not self.fresh and not _slots_verified:
            print(f"NIGHT_META {self.slot.device} layers=34 refresh=1 OK", flush=True)
            _slots_verified = True


def _slot_forward(fn, *args, **kwargs):
    if not _decode.get():
        return fn(*args, **kwargs)
    if _slot_scope.get() is not None:
        raise RuntimeError("Nested KDA decode")
    step = _SlotStep()
    token = _slot_scope.set(step)
    try:
        result = fn(*args, **kwargs)
        step.finish()
        return result
    finally:
        _slot_scope.reset(token)
