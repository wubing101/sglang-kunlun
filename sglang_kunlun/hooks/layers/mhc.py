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
    target_token = _night_target_eight.set(
        _GLM_MHC and forward_batch.forward_mode.is_target_verify()
        and forward_batch.batch_size == 1
        and type(forward_batch.spec_info).__name__ == "DFlashVerifyInput"
        and forward_batch.spec_info.draft_token_num == 8
        and forward_batch.input_ids is not None and forward_batch.input_ids.numel() == 8
        and (input_ids is None or input_ids.numel() == 8)
    )
    token = _decode.set(_GLM_MHC and forward_batch.forward_mode.is_decode())
    try:
        target = _night_target_eight.get()
        if target and not _night_eight_checked:
            ids = forward_batch.input_ids
            source = "batch" if input_ids is None else "direct"
            print(f"NIGHT_EIGHT {ids.device} source={source} rows=8", flush=True)
        tp_token = _tp_start() if target else None
        bound_token = _bound_pass.set([]) if target else None
        try:
            result = original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)
            if target:
                _tp_finish()
                if len(_bound_pass.get()) != 135:
                    raise RuntimeError("Incomplete target boundaries")
        finally:
            if tp_token is not None:
                _tp_progress.reset(tp_token)
                _bound_pass.reset(bound_token)
        if target and len(_night_eight_checked) != 90:
            raise RuntimeError(f"Incomplete target mHC coverage {len(_night_eight_checked)}/90")
        return result
    finally:
        _decode.reset(token)
        _night_target_eight.reset(target_token)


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
        self.buf = tuple(a.contiguous().clone() for a in args)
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
    if _night_eight_supported(hidden_states, hc_fn, hc_scale, hc_base, cfg):
        return _night_eight_pre(hidden_states, hc_fn, hc_scale, hc_base)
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
        not torch.is_grad_enabled()
        and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        and ((_decode.get() and hidden_states.shape == (1, 4096))
             or (_night_target_eight.get() and not _decode.get()
                 and hidden_states.shape == (8,4096) and hidden_states.is_contiguous()))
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
    if _night_target_eight.get() and not _decode.get():
        return _draft_experts(original_fn,self,hidden_states)
    replay = getattr(self, "_night_local_expert", None)
    if replay is None:
        from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

        def _night_expert_impl(x):
            # Some layers write their result over the input or reuse a
            # caller-owned output buffer. Keep both out of captured storage.
            with moe_output_buffer_ctx(None):
                return (original_fn(self, x.clone()),)

        replay = _NightReplay(_night_expert_impl)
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
        self.x = hidden.contiguous().clone()
        self.slot = meta.mamba_cache_indices.contiguous().clone()
        self.starts = meta.query_start_loc.contiguous().clone()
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

    def replay(self, x, slot, starts):
        self.x.copy_(x)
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
    if replay is None:
        cache = backend.req_to_token_pool.mamba2_layer_cache(self.layer_idx)
        state = (cache.conv[0], cache.temporal)
        if (cache.replayssm_d is not None or len(cache.conv) != 1
                or state[0].shape[0] != state[1].shape[0] or state[0].shape[0] < 3
                or sum(t.numel() * t.element_size() for t in state) > 32 * 1024**2):
            return regular()
        replay = _NightKDA(original_fn, self, forward_batch, backend, hidden_states, state)
        self._night_recurrent_graph = replay
    if (slot.dtype != replay.slot.dtype or starts.dtype != replay.starts.dtype
            or replay.owner != _night_kda_owner(backend, hidden_states)):
        return regular()
    return replay.replay(hidden_states, slot, starts)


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
        self.norm = norm
        self.norm_weight = norm.weight if norm is not None else None
        self.owner = (threading.get_ident(), args[0].device, torch.cuda.current_stream())

        def block(*values):
            residual = _night_post_impl(*values)[0] if mlp else values[0]
            post, comb, x = _night_pre_impl(residual, *self.weights)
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
    return replay.out[3].clone(), replay.residual


def _boundary_attn(original_fn, self, hidden_states, out_norm=None):
    if _night_target_eight.get():
        return _bound_target(self,hidden_states,out_norm,None,0)
    result = _boundary_dispatch(self, out_norm, hidden_states)
    if result is None:
        return original_fn(self, hidden_states, out_norm)
    return result


def _boundary_mlp(original_fn, self, hidden_states, residual, out_norm=None):
    if _night_target_eight.get():
        return _bound_target(self,hidden_states,out_norm,residual,1)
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


class _LinkedEnd(_NightReplay):
    def __init__(self, prev, x):
        self.prev = prev
        self.checked = False
        self.impl = lambda value: _night_post_impl(value, prev.residual, prev.comb, prev.post)
        self._capture((x,))
        for value in (-x, x):
            self.run(value)
            if not _night_same_bits(self.out[0], self.impl(value)[0]):
                raise RuntimeError("mHC final writeback mismatch")

    def run(self, x):
        self.buf[0].copy_(x)
        self.graph.replay()


def _linked_apply(original_fn, self, hidden_states, residual):
    if _night_target_eight.get():
        return _bound_target(self,hidden_states,None,residual,2)
    x = hidden_states
    prev = getattr(self, "_night_mlp_readout", None)
    layer = getattr(self.hc_ffn_pre, "__self__", None)
    if not (_decode.get() and not torch.is_grad_enabled() and self.hc_mult == 4
            and x.shape == (1, 4096) and x.dtype == torch.bfloat16 and x.is_cuda
            and isinstance(prev, _LinkedBoundary) and prev.owns(self, residual)
            and type(layer).__name__ == "Glm5NextDecoderLayer" and not layer.is_nextn
            and prev.matches(layer, prev.norm, True, x)):
        return original_fn(self, hidden_states, residual)
    link = getattr(self, "_night_end", None)
    if link is None:
        link = self._night_end = _LinkedEnd(prev, x)
    else:
        if link.prev is not prev:
            return original_fn(self, hidden_states, residual)
        link.run(x)
        if not link.checked:
            _link_verify(layer.layer_id, "end", link.out,
                         _night_post_impl(x, residual, self.h_res, self.h_post))
            link.checked = True
    # A later layer may use this as an output buffer, keep it independent.
    return link.out[0].clone()


if _GLM_MHC:
    plugin_hook(_path + ".apply_post", type=HookType.AROUND)(_linked_apply)

"""Attach only in the single-request DFlash diagnostic plugin."""
def _commit_dflash_block(original_fn, self, last_correct_step_indices, mamba_track_indices,
                         mamba_steps_to_track, model, req_pool_indices=None):
    backend = self.linear_attn_backend
    if type(backend).__name__ != "KunlunKDAAttnBackend":
        return original_fn(self, last_correct_step_indices, mamba_track_indices,
                           mamba_steps_to_track, model, req_pool_indices)
    block = getattr(backend, "_night_block", None)
    if block is None:
        raise RuntimeError("No staged GLM KDA transaction for this DFlash commit")
    backend._night_block = None
    block.commit(last_correct_step_indices, req_pool_indices, mamba_track_indices, mamba_steps_to_track)
    count = getattr(backend, "_night_commits", 0) + 1
    backend._night_commits = count
    if count == 1:
        print(f"NIGHT_COMMIT {last_correct_step_indices.device} verified=34 OK", flush=True)
    if count <= 256 and last_correct_step_indices.device.index == 0:
        taken = int(last_correct_step_indices.item()) + 1
        if _draft_clock is not None and _draft_clock.active:
            if _draft_clock.accepted is not None:
                raise RuntimeError("Duplicate diagnostic commit")
            _draft_clock.accepted = taken
        else:
            print(f"NIGHT_ACCEPT block={count} committed={taken}", flush=True)


if _GLM_MHC:
    plugin_hook(
        "sglang.srt.layers.attention.hybrid_linear_attn_backend.HybridLinearAttnBackend."
        "update_mamba_state_after_mtp_verify", type=HookType.AROUND
    )(_commit_dflash_block)

if _GLM_MHC:
    from sglang.srt.server_args import (
        DRAFT_ATTENTION_BACKEND_CHOICES as _draft_choices,
        add_draft_attention_backend_choices as _add_draft_choices,
    )
    if "kunlun" not in _draft_choices:
        _add_draft_choices(["kunlun"])

"""DFlash2 greedy-only support for the dedicated TP8 trial, no CUDA sampling JIT."""


def _night_draft_warmup(original_fn, self):
    from sglang.srt.speculative.dflash_worker_v2 import SIMULATE_ACC_LEN
    if (type(self.draft_model).__name__ != "DFlash2DraftModel" or self.block_size != 8
            or SIMULATE_ACC_LEN > 0 or self.use_compact_draft_cache):
        raise RuntimeError("Need the real eight-position DFlash2 worker without simulated acceptance")
    # DFlash's sampling rehearsal calls a CUDA-only JIT op on this image.
    # This server refuses non-greedy requests. Use the same base-runner
    # prewarm as platforms on which sampled DFlash verification is absent.
    # Route to SGLang's eager code and the Kunlun registered ops for the
    # positions, causal greedy acceptance and bonus. No acceptance override.
    _draft_setup(self)
    _draft_install_plan(self)
    self._use_triton_prepare_block = False
    self._use_triton_accept_bonus = False
    self._use_triton_compact_rebuild = False
    self._use_fused_kv_materialize = False
    print(f"NIGHT_GREEDY {self.device} block=8 real_acceptance=1", flush=True)
    return self.model_runner.prewarm_sampling()


def _night_require_greedy(original_fn, self, batch):
    info = batch.sampling_info
    if info is not None and not info.is_all_greedy:
        raise RuntimeError("DFlash2 diagnostic requests must be greedy")
    return original_fn(self, batch)


if _GLM_MHC:
    plugin_hook(
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.prewarm_sampling",
        type=HookType.AROUND,
    )(_night_draft_warmup)
    plugin_hook(
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._validate_phase1_sampling_support",
        type=HookType.AROUND,
    )(_night_require_greedy)

"""Greedy DFlash2, one short request. Only the private draft runner is changed."""
from types import MethodType as _DraftMethod
import torch


def _draft_write_rows(pool, layer, slots, keys, values):
    idx = layer.layer_id - pool.start_layer
    if not (0 <= idx < 5 and len(pool.k_buffer) == len(pool.v_buffer) == 5):
        raise ValueError("Unknown draft layer")
    k, v = pool.k_buffer[idx], pool.v_buffer[idx]
    n = slots.numel()
    if not (1 <= n <= 2048 and slots.shape == (n,) and slots.dtype in (torch.int32, torch.int64)
            and k.shape == v.shape and k.shape[1:] == (1, 128)
            and keys.shape == values.shape == (n, 1, 128)
            and k.dtype == v.dtype == keys.dtype == values.dtype == torch.bfloat16
            and k.device == v.device == keys.device == values.device == slots.device):
        raise ValueError("Expected NHD BF16 draft rows on one device")
    rows = slots.long()
    # The short experiment has no padding, shared slots or folded branches.
    ids = rows.tolist()
    if min(ids) <= 0 or max(ids) >= k.size(0) or len(set(ids)) != n:
        raise ValueError("Invalid physical draft slot")
    k.index_copy_(0, rows, keys.contiguous())
    v.index_copy_(0, rows, values.contiguous())
    return k, v


def _draft_rows(pool, layer, loc_info, cache_k, cache_v, k_scale=None, v_scale=None,
                layer_id_override=None, dcp_kv_mask=None):
    from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
    slots, swa, full = unwrap_write_loc(loc_info)
    if any(x is not None for x in (layer_id_override, dcp_kv_mask, swa, full)):
        raise ValueError("Unexpected draft translation or distributed writes")
    _draft_write_rows(pool, layer, slots, cache_k, cache_v)


def _draft_prefix(pool, layer, loc_2d, commit_lens, cache_k, cache_v,
                  k_scale=None, v_scale=None, layer_id_override=None):
    if not (loc_2d.shape == (1, 8) and commit_lens.shape == (1,)
            and commit_lens.dtype in (torch.int32, torch.int64)
            and layer_id_override is None and cache_k.shape == cache_v.shape == (8, 1, 128)):
        raise ValueError("Unexpected DFlash2 prefix layout")
    n = int(commit_lens.item())
    if n < 1 or n > 8:
        raise ValueError("Invalid draft prefix length")
    _draft_write_rows(pool, layer, loc_2d[0, :n], cache_k[:n], cache_v[:n])


def _draft_read(q, k, v, slots, scale):
    # One KV head per lane, shared by all four Q heads. For DFlash2 all
    # eight queries see all eight proposal positions. The short suite fits
    # within the full sliding window, so there is no left-edge truncation.
    key = k.index_select(0, slots).view(-1, 128).float()
    value = v.index_select(0, slots).view(-1, 128).float()
    weights = torch.softmax((q.reshape(32, 128).float() @ key.T) * scale, dim=-1)
    return (weights @ value).to(q.dtype).view(8, 512)


def _draft_extend(backend, q, k, v, layer, forward_batch, save_kv_cache=True,
                  q_rope=None, k_rope=None, sinks=None, **kw):
    batch = forward_batch
    if not (batch.forward_mode.is_target_verify() and batch.batch_size == 1
            and batch.seq_lens.shape == batch.req_pool_indices.shape == (1,)
            and batch.out_cache_loc.shape == batch.positions.shape == (8,)
            and layer.attn_type.name == "ENCODER_ONLY" and not layer.is_cross_attention
            and layer.tp_q_head_num == 4 and layer.tp_k_head_num == 1
            and layer.head_dim == layer.v_head_dim == 128
            and abs(layer.scaling - 128**-0.5) < 1e-7
            and layer.sliding_window_size == 2047
            and save_kv_cache and q_rope is None and k_rope is None and sinks is None
            and not any(value is not None for value in kw.values())
            and q.numel() == 8*512 and k.numel() == v.numel() == 8*128
            and q.dtype == k.dtype == v.dtype == torch.bfloat16):
        raise ValueError("Only private noncausal DFlash2 short attention is supported")
    length = int(batch.seq_lens.item())
    row = int(batch.req_pool_indices.item())
    table = backend.req_to_token_pool.req_to_token
    if not (0 < length <= 2048-8 and 0 <= row < table.shape[0]
            and batch.positions.tolist() == list(range(length, length+8))):
        raise ValueError("Unexpected draft request or absolute positions")
    slots = table[row, :length+8].long()
    pool = backend.token_to_kv_pool
    ids = slots.tolist()
    if not (len(ids) == len(set(ids)) == length+8 and min(ids) > 0
            and max(ids) < len(pool.k_buffer[0]) and ids[-8:] == batch.out_cache_loc.tolist()):
        raise ValueError("Draft mapping disagrees with this request")
    key, value = _draft_write_rows(pool, layer, batch.out_cache_loc,
                                   k.view(8, 1, 128), v.view(8, 1, 128))
    result = _draft_read(q, key, value, slots, layer.scaling)
    seen = backend._night_draft_seen
    if layer.layer_id not in seen:
        seen.add(layer.layer_id)
        if len(seen) == 5:
            print(f"NIGHT_DENSE {q.device} layers=5 noncausal=1", flush=True)
    return result


def _draft_lattice(self, *, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
    if not (self.top_k == 16 and candidate_ids.shape == unary_logits.shape == (1, 7, 16)
            and anchor_token_ids.numel() == 1 and hidden_states.shape == (1, 7, 4096)):
        raise ValueError("Unexpected DFlash2 selector layout")
    hidden = self.hidden_projection(hidden_states)
    pred_ids = torch.cat((anchor_token_ids.reshape(1, 1, 1).expand(1, 1, 16),
                          candidate_ids[:, :-1]), dim=1)
    pred = self.predecessor_codebook[pred_ids] * hidden[:, :, None]
    succ = self.successor_codebook[candidate_ids]
    return unary_logits[:, :, None] + torch.einsum("blpr,blcr->blpc", pred, succ)


def _draft_path(self, *, candidate_ids, scores, uniforms, temperatures, greedy_mask):
    if not (candidate_ids.shape == (1, 7, 16) and scores.shape == (1, 7, 16, 16)
            and greedy_mask.shape == (1,) and greedy_mask.item()):
        raise ValueError("Greedy DFlash2 path required")
    choices = scores.argmax(dim=-1)
    path = [choices[:, 0, 0]]
    for i in range(1, 7):
        path.append(choices[:, i].gather(1, path[-1][:, None])[:, 0])
    indices = torch.stack(path, dim=1)
    tokens = candidate_ids.gather(2, indices.unsqueeze(-1)).squeeze(-1)
    probs = torch.zeros_like(scores[:, :, 0], dtype=torch.float32)
    probs.scatter_(2, indices.unsqueeze(-1), 1.)
    return tokens, probs


def _draft_setup(worker):
    runner = worker.draft_model_runner
    pool, backend = runner.token_to_kv_pool, runner.attn_backend
    target = worker.target_worker.model_runner
    if not (runner is not target and pool is not target.token_to_kv_pool
            and backend is not target.attn_backend and backend.token_to_kv_pool is pool
            and type(pool).__name__ == "KunlunMHATokenToKVPool"
            and type(backend).__name__ == "KunlunAttentionBackend"
            and worker.selector is worker.draft_model.candidate_selector and worker.selector is not None
            and len(worker.draft_model.layers) == 5 and worker._draft_sampler is None):
        raise RuntimeError(f"Unexpected draft runner {type(pool).__name__} {type(backend).__name__}")
    pool.set_kv_buffer = _DraftMethod(_draft_rows, pool)
    pool.set_kv_buffer_prefix_valid = _DraftMethod(_draft_prefix, pool)
    backend.forward_extend = _DraftMethod(_draft_extend, backend)
    backend._night_draft_seen = set()
    for layer in worker.draft_model.layers:
        layer.self_attn.use_table_qk_norm_rope = False
    worker.selector.build_lattice = _DraftMethod(_draft_lattice, worker.selector)
    worker.selector.sample_path = _DraftMethod(_draft_path, worker.selector)

"""Per-batch plan for the private DFlash2 dense path. Never used on the target."""
import torch


class _DraftPlan:
    def __init__(self, backend, batch):
        info = batch.spec_info
        if not (batch.forward_mode.is_target_verify() and batch.batch_size == 1
                and type(info).__name__ == "DFlashVerifyInput" and info.topk == 1
                and info.draft_token_num == 8 and info.custom_mask is None
                and info.ragged_verify_layout is None and batch.input_ids.shape == (8,)
                and batch.seq_lens.shape == batch.req_pool_indices.shape == (1,)
                and batch.out_cache_loc.shape == batch.positions.shape == (8,)
                and all(x.dtype in (torch.int32, torch.int64) for x in (
                    batch.seq_lens, batch.req_pool_indices, batch.out_cache_loc, batch.positions))):
            raise ValueError("Only a single unpadded dense draft block is supported")
        n = int(batch.seq_lens.item())
        row = int(batch.req_pool_indices.item())
        table = backend.req_to_token_pool.req_to_token
        if not (0 <= row < len(table) and 0 < n <= 2040
                and batch.positions.tolist() == list(range(n, n+8))):
            raise ValueError("Draft plan is outside the current request")
        self.slots = table[row, :n+8].long().clone()
        ids = self.slots.tolist()
        if not (len(ids) == len(set(ids)) == n+8 and min(ids)>0
                and max(ids) < len(backend.token_to_kv_pool.k_buffer[0])
                and ids[-8:] == batch.out_cache_loc.tolist()):
            raise ValueError("Invalid draft request mapping")
        self.batch = batch
        self.next_layer = 0


def _draft_init_plan(backend, forward_batch):
    last = backend.forward_metadata
    if last is not None and not (isinstance(last, _DraftPlan) and last.next_layer == 5):
        raise RuntimeError("Incomplete or incompatible draft plan")
    backend.forward_metadata = _DraftPlan(backend, forward_batch)


def _draft_planned(backend, q, k, v, layer, forward_batch, *args, **kwargs):
    plan = backend.forward_metadata
    if not (isinstance(plan, _DraftPlan) and plan.batch is forward_batch
            and plan.next_layer == layer.layer_id and 0 <= layer.layer_id < 5
            and torch.equal(plan.slots[-8:], forward_batch.out_cache_loc.long())):
        raise RuntimeError("Incorrect DFlash2 batch, layer or slots")
    out = _draft_extend(backend, q, k, v, layer, forward_batch, *args, **kwargs)
    plan.next_layer += 1
    if plan.next_layer == 5:
        plan.batch = None
    return out


def _draft_install_plan(worker):
    backend = worker.draft_model_runner.attn_backend
    if backend.forward_extend.__func__ is not _draft_extend or backend.forward_metadata is not None:
        raise RuntimeError("Require isolated eager DFlash2 attention")
    backend.init_forward_metadata = _DraftMethod(_draft_init_plan, backend)
    backend.forward_extend = _DraftMethod(_draft_planned, backend)


def _draft_topk(original_fn, scores, k):
    if not (scores.ndim == 2 and scores.size(0) == 7 and k == 16):
        raise ValueError("Unexpected draft candidate scores")
    return torch.topk(scores, k, dim=-1, sorted=True)


def _draft_qk_norm(original_fn, q, k, q_norm, k_norm, head_dim, alt_stream=None, allow_inplace=True):
    return original_fn(q, k, q_norm, k_norm, head_dim, alt_stream=alt_stream, allow_inplace=False)


if _GLM_MHC:
    plugin_hook("sglang.srt.models.dflash._radix_topk", type=HookType.AROUND)(_draft_topk)
    plugin_hook("sglang.srt.models.dflash.apply_qk_norm", type=HookType.AROUND)(_draft_qk_norm)

"""Private TP8 DFlash2 target verification. No prefill or decode dispatch."""
_night_target_eight = ContextVar("night_target_eight", default=False)
_night_eight_lib = None
_night_eight_checked = set()


def _night_eight_supported(x, fn, scale, bias, cfg):
    return (_night_target_eight.get() and not _decode.get() and not torch.is_grad_enabled()
            and x.shape == (8, 16384) and x.dtype == torch.bfloat16
            and x.is_cuda and x.is_contiguous() and x.device.index == torch.cuda.current_device()
            and cfg.hc_mult == 4 and cfg.hc_sinkhorn_iters == 20
            and cfg.rms_norm_eps == 1e-5 and cfg.hc_eps == 1e-6
            and fn.shape == (24, 16384) and scale.shape == (3,) and bias.shape == (24,)
            and fn.dtype == scale.dtype == bias.dtype == torch.float32
            and x.device == fn.device == scale.device == bias.device)


"""Diagnostic mHC. Run the exact native single-row formula on eight positions.

Each row is independent at this boundary. Attention, recurrence, expert routing,
commit lengths, scores, and greedy sampling are left entirely to the worker.
"""


"""Test retaining single-row normalization order in a wider target graph."""
_packed_lib=None


def _target_rows_normalize(z):
    global _packed_lib
    if not (z.shape==(8,4,4) and z.dtype==torch.float32 and z.is_cuda and z.is_contiguous()
            and z.device.index==torch.cuda.current_device()):
        raise RuntimeError("Invalid eight-row single-order input")
    if _packed_lib is None:
        lib=_night_ctypes.CDLL("/models/night_sink.so")
        lib.night_batch.argtypes=[_night_ctypes.c_void_p,_night_ctypes.c_void_p,
                                  _night_ctypes.c_int,_night_ctypes.c_void_p]
        lib.night_batch.restype=None
        _packed_lib=lib
    result=torch.empty_like(z)
    _packed_lib.night_batch(z.data_ptr(),result.data_ptr(),8,torch.cuda.current_stream().cuda_stream)
    return result


def _target_packed_impl(x,fn,scale,bias,split):
    flat=x.view(8,16384).float()
    if split:
        mixes=[]
        for i in range(8):
            row=flat[i:i+1]
            inv=torch.rsqrt(row.square().mean(-1,keepdim=True)+1e-5)
            mixes.append(torch.nn.functional.linear(row,fn)*inv)
        mixes=torch.cat(mixes,dim=0)
    else:
        inv=torch.rsqrt(flat.square().mean(-1,keepdim=True)+1e-5)
        mixes=torch.nn.functional.linear(flat,fn)*inv
    pre=torch.sigmoid(mixes[:,:4]*scale[0]+bias[:4])+1e-6
    post=2.*torch.sigmoid(mixes[:,4:8]*scale[1]+bias[4:8])
    logits=mixes[:,8:].view(8,4,4)*scale[2]+bias[8:].view(4,4)
    comb=_target_rows_normalize(logits.softmax(-1)+1e-6)
    weighted=(pre.unsqueeze(-1)*flat.view(8,4,4096)).sum(1).to(x.dtype)
    return post.unsqueeze(-1),comb,weighted


def _night_eight_impl(x, fn, scale, bias):
    return _target_packed_impl(x, fn, scale, bias, False)


def _night_eight_reference(x, fn, scale, bias):
    rows = [_night_pre_reference(x[i:i+1], fn, scale, bias) for i in range(8)]
    return tuple(torch.cat(column, dim=0) for column in zip(*rows, strict=True))


_night_eight_graph = _NightReplay(_night_eight_impl)


def _night_eight_pre(x, fn, scale, bias):
    post, comb, weighted = _night_eight_graph(x, fn, scale, bias)
    return _check_eight_pre(x,fn,scale,bias,post,comb,weighted)


def _check_eight_pre(x,fn,scale,bias,post,comb,weighted):
    key = fn.data_ptr()
    if key not in _night_eight_checked:
        ref = _night_eight_reference(x, fn, scale, bias)
        if len(_night_eight_checked) >= 90 or len(ref) != 3:
            raise RuntimeError("Unexpected target mHC weights or outputs")
        for name, a, b in zip(("post", "comb", "layer_input"), (post, comb, weighted), ref):
            if not _night_same_bits(a, b):
                raise RuntimeError(f"Target width eight mHC mismatch in {name}")
        _night_eight_checked.add(key)
        if len(_night_eight_checked) == 90:
            print(f"NIGHT_EIGHT {x.device} weights=90 bits OK native_rows=8 packed=1", flush=True)
    return weighted, comb.view(8, 16), post.view(8, 4), False

"""Width-eight target only. One graph per layer, with no shared output buffer."""
_draft_expert_checked = set()


def _draft_experts(original, module, x):
    from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

    def _night_verify_expert(value):
        # The native caller can loan a residual buffer to the expert. It must
        # not be captured or overwritten on replay of this private graph.
        with moe_output_buffer_ctx(None):
            return (original(module,value.clone()),)

    replay = getattr(module,"_night_verify_moe",None)
    if replay is None:
        if module.layer_id not in range(3,45) or module.layer_id in _draft_expert_checked:
            raise RuntimeError("Unexpected target MoE layer")
        replay = _NightReplay(_night_verify_expert)
        first = replay(x)[0]
        # Include a sign change, a different row order and restoration.
        # The last repeat also catches a returned tensor aliasing graph scratch.
        for value in (-x, torch.cat((x[4:],x[:4]),dim=0), x):
            expected = _night_verify_expert(value)[0]
            seen = replay(value)[0]
            if not _night_same_bits(expected,seen):
                raise RuntimeError(f"Target MoE replay mismatch {module.layer_id}")
        if not _night_same_bits(first,seen):
            raise RuntimeError("Target expert output changed during replay")
        module._night_verify_moe = replay
        replay._night_draft_again = False
        return first

    value = replay(x)[0]
    if not replay._night_draft_again:
        if not _night_same_bits(value,_night_verify_expert(x)[0]):
            raise RuntimeError(f"Target MoE second block mismatch {module.layer_id}")
        _draft_expert_checked.add(module.layer_id)
        replay._night_draft_again = True
        if _draft_expert_checked == set(range(3,45)):
            print(f"NIGHT_EXPERT {x.device} layers=42 width=8 twice OK", flush=True)
    return value

_TP_ROWS = 2
"""Only the TP8 target worker's 90 BF16 decoder reductions may be split."""
_tp_progress = ContextVar("night_target_reductions",default=None)
_tp_verified = False


def _tp_start():
    if _tp_progress.get() is not None or _TP_ROWS not in (1,2,4):
        raise RuntimeError("Unexpected target reduction scope")
    return _tp_progress.set([])


def _tp_finish():
    global _tp_verified
    rows = _tp_progress.get()
    if len(rows) != 90 or len(set(rows))!=1:
        raise RuntimeError(f"Target TP reduction coverage {len(rows)}/90")
    if not _tp_verified:
        print(f"NIGHT_SUBROWS {rows[0]} width={_TP_ROWS} verified=90 OK",flush=True)
        _tp_verified = True


def _tp_reduce_local(fn, team, x, width):
    # Only mutate slices of the caller tensor if the stock primitive does.
    # A communicator may reuse an out-of-place scratch immediately.
    outputs = []
    for part in x.split(width):
        out = fn(team,part)
        if (out.shape != part.shape or out.device!=part.device or out.dtype!=part.dtype):
            raise RuntimeError("Unexpected reduction output")
        if out.data_ptr()!=part.data_ptr():
            outputs.append(out.clone())
    if outputs and len(outputs)!=8//width:
        raise RuntimeError("Inconsistent collective aliasing")
    return torch.cat(outputs) if outputs else x


def _tp_target_reduce(original_fn, self, input_):
    active = _tp_progress.get()
    if active is None:
        return original_fn(self,input_)
    if not (_night_target_eight.get() and not _decode.get() and not torch.is_grad_enabled()
            and self.world_size==8 and input_.shape==(8,4096) and input_.dtype==torch.bfloat16
            and input_.is_cuda and input_.is_contiguous() and len(active)<90):
        raise RuntimeError("Unexpected target TP reduction")
    # Verify the first full block at every site. All ranks do exactly the
    # same extra comparisons, irrespective of any diagnostic file marker.
    scratch = input_.clone() if not _tp_verified and _TP_ROWS>1 else None
    result = _tp_reduce_local(original_fn,self,input_,_TP_ROWS)
    if scratch is not None:
        ref = _tp_reduce_local(original_fn,self,scratch,1)
        if not _night_same_bits(result,ref):
            raise RuntimeError(f"Target TP sum changed at site {len(active)}")
    active.append(input_.device)
    return result


if _GLM_MHC:
    plugin_hook("sglang.srt.distributed.parallel_state.GroupCoordinator.all_reduce",
                type=HookType.AROUND)(_tp_target_reduce)

"""Per-layer graphs for a single eight-token target verification.

Only borrow the three mHC inputs of the next operation in the same layer.
The model's outgoing stream and both normalized activations remain independent.
Neither a TP sum nor a recurrent update is part of a capture.
"""
_bound_pass = ContextVar("night_target_boundaries",default=None)
_bound_checked = set()


def _bound_post(x, old):
    from sglang.kernels.ops.layernorm import mhc as mhc_ref
    result=mhc_ref._mhc_post_torch(x,old.residual.view(8,4,4096),old.post.view(8,4,1),
                                   old.comb.view(8,4,4))
    return result.view(8,16384)


def _bound_post_reference(x, old):
    return torch.cat([_night_post_impl(x[i:i+1],old.residual[i:i+1],
                                      old.comb[i:i+1],old.post[i:i+1])[0] for i in range(8)])


class _TargetBoundary(_NightReplay):
    def __init__(self, key, x, weights, norm, prev):
        self.key=key
        self.owner=(threading.get_ident(),x.device,torch.cuda.current_stream())
        self.weights=weights
        self.norm=norm
        self.norm_weight=norm.weight if norm is not None else None
        self.prev=prev
        self.calls=0

        def impl(value):
            streams=value if prev is None else _bound_post(value,prev)
            if not weights:
                return (streams,)
            post,comb,weighted=_night_eight_impl(streams,*weights)
            normed=norm(weighted) if norm is not None else weighted
            return streams,post,comb,weighted,normed

        self.impl=impl
        self._capture((x,))
        self.residual=self.out[0]
        if weights:
            self.post=self.out[1].view(8,4)
            self.comb=self.out[2].view(8,16)
        changed=-x
        self.run(changed)
        self.check(changed,False)

    def matches(self,x,weights,norm,prev):
        return (self.prev is prev and self.norm is norm
                and (norm is None or norm.weight is self.norm_weight)
                and self.owner==(threading.get_ident(),x.device,torch.cuda.current_stream())
                and len(weights)==len(self.weights) and all(a is b for a,b in zip(weights,self.weights)))

    def run(self,x):
        self.buf[0].copy_(x)
        self.graph.replay()

    def check(self,x,register):
        ref=x if self.prev is None else _bound_post_reference(x,self.prev)
        if not _night_same_bits(self.residual,ref):
            raise RuntimeError(f"Target boundary residual mismatch {self.key}")
        if self.weights:
            post,comb,weighted,normed=self.out[1:]
            if register:
                # Same first-use checks and per-weight counters as the unbound trial.
                if self.weights[0].data_ptr() in _night_eight_checked:
                    raise RuntimeError("Unexpected shared target mHC weights")
                _check_eight_pre(ref,*self.weights,post,comb,weighted)
            else:
                values=_night_eight_reference(ref,*self.weights)
                if not all(_night_same_bits(a,b) for a,b in zip(self.out[1:4],values,strict=True)):
                    raise RuntimeError(f"Target boundary input mismatch {self.key}")
            expected=self.norm(weighted.clone()) if self.norm is not None else weighted
            if not _night_same_bits(normed,expected):
                raise RuntimeError(f"Target boundary norm mismatch {self.key}")


def _bound_target(state,x,norm,residual,stage):
    seq=_bound_pass.get()
    layer=getattr(state.hc_attn_pre,"__self__",None)
    if not (seq is not None and _night_target_eight.get() and not _decode.get()
            and type(layer).__name__=="Glm5NextDecoderLayer" and not layer.is_nextn
            and getattr(state.hc_ffn_pre,"__self__",None) is layer and state.hc_mult==4
            and 0<=layer.layer_id<45 and stage in (0,1,2) and len(seq)==3*layer.layer_id+stage
            and not torch.is_grad_enabled() and x.is_cuda and x.dtype==torch.bfloat16
            and x.shape==(8,16384 if stage==0 else 4096)
            and (norm is None or type(norm).__name__=="RMSNorm")):
        raise RuntimeError("Unexpected target boundary or order")
    key=layer.layer_id,stage
    attrs=("_night_target_attn","_night_target_mlp","_night_target_end")
    prev=getattr(state,attrs[stage-1],None) if stage else None
    if stage and not (prev is not None and prev.residual is residual and prev.comb is state.h_res
                      and prev.post is state.h_post and prev.key==(layer.layer_id,stage-1)):
        raise RuntimeError("Unowned target boundary input")
    weights=_boundary_weights(layer,stage==1) if stage!=2 else ()
    graph=getattr(state,attrs[stage],None)
    if graph is None:
        if weights and not _night_eight_supported(residual if stage else x,*weights,layer.config):
            raise RuntimeError("Unsupported eight-row target weights")
        graph=_TargetBoundary(key,x,weights,norm,prev)
        setattr(state,attrs[stage],graph)
    elif graph.key!=key or not graph.matches(x,weights,norm,prev):
        raise RuntimeError("Changed target boundary binding")
    graph.run(x)
    if graph.calls<2:
        graph.check(x,graph.calls==0)
        graph.calls+=1
        if graph.calls==2:
            if key in _bound_checked:
                raise RuntimeError("Duplicate target boundary")
            _bound_checked.add(key)
            if len(_bound_checked)==135:
                print(f"NIGHT_PACKLINK {x.device} reads=90 posts=90 twice OK",flush=True)
    seq.append(key)
    if stage==2:
        return graph.residual.clone()
    state.h_res,state.h_post=graph.comb,graph.post
    return graph.out[-1].clone(),graph.residual

"""Exclusive host timings on two extra DFlash requests in the isolated server.

Install the observers only when the marker for the post-measurement prefill
appears. Never time the measured suite. The short server exits after profiling.
Wait once per diagnostic block at the end, never between TP operations.
"""
import json as _dt_json
import os as _dt_os
import time as _dt_time

_draft_clock = None


class _DraftClock:
    def __init__(self, worker):
        from sglang.srt.distributed.parallel_state import GroupCoordinator
        from sglang.srt.layers.layer_boundary.residual.mhc import MHCState
        self.worker = worker
        self.owner = threading.get_ident()
        self.rank = torch.cuda.current_device()
        self.active = False
        self.request = self.index = 0
        model = worker.model_runner.model.model
        if len(model.layers)!=45 or worker.block_size!=8:
            raise RuntimeError("Unexpected DFlash clock model")
        for layer in model.layers:
            self.wrap(layer.self_attn,"forward","kda" if layer.is_linear_attn else "mla")
            self.wrap(layer.mlp,"forward","dense" if layer.layer_id<3 else "moe")
        self.wrap(MHCState,"read_attn_input","read")
        self.wrap(MHCState,"update_and_read_ffn_input","update")
        self.wrap(MHCState,"apply_post","post")
        self.wrap(GroupCoordinator,"all_reduce","tp")
        self.wrap(worker.draft_model_runner,"forward","draft")
        self.wrap(worker.target_worker,"forward_batch_generation","target")
        self.wrap(worker,"_accept_block","accept")
        self.wrap(worker,"_update_target_mamba_state_after_verify","commit")
        self.wrap(worker,"_append_target_hidden_to_draft_kv_by_loc","write")

    def wrap(self, obj, name, group):
        fn = getattr(obj,name)
        def measured(*args,**kwargs):
            if (not self.active or self.owner!=threading.get_ident()
                    or (group=="tp" and not _night_target_eight.get())):
                return fn(*args,**kwargs)
            parent = self.children
            self.children = 0
            start = _dt_time.perf_counter_ns()
            try:
                return fn(*args,**kwargs)
            finally:
                cost = _dt_time.perf_counter_ns()-start
                self.times[group] = self.times.get(group,0) + cost-self.children
                self.calls[group] = self.calls.get(group,0)+1
                self.children = parent+cost
        setattr(obj,name,measured)

    def measure(self, fn, batch, args, kwargs):
        if self.active or self.owner!=threading.get_ident() or not 1<=self.request<=2 or self.index>=32:
            raise RuntimeError("Unexpected DFlash clock step")
        self.index+=1
        self.children,self.times,self.calls = 0,{},{}
        self.accepted = None
        self.active = True
        start = _dt_time.perf_counter_ns()
        try:
            value = fn(self.worker,batch,*args,**kwargs)
        finally:
            self.active = False
        end = _dt_time.perf_counter_ns()
        torch.cuda.synchronize()
        self.times["drain"] = _dt_time.perf_counter_ns()-end
        self.times["other"] = end-start-self.children
        data=dict(rank=self.rank,request=self.request,step=self.index,committed=self.accepted,
                  counts=self.calls,us={k:round(v/1000,1) for k,v in self.times.items()})
        line="NIGHT_DTIME "+_dt_json.dumps(data,separators=(",",":"))+"\n"
        if len(line)>850:
            raise RuntimeError("DFlash clock record too large")
        _dt_os.write(1,line.encode("ascii"))
        return value


def _draft_timed(original_fn,self,batch,*args,**kwargs):
    global _draft_clock
    extend=batch.forward_mode.is_extend() or batch.is_extend_in_batch
    if extend and _draft_clock is None and _dt_os.path.isfile("/models/nightctl/profile"):
        _draft_clock = _DraftClock(self)
    if _draft_clock is not None:
        if _draft_clock.worker is not self:
            raise RuntimeError("Unexpected draft worker replacement")
        if extend:
            _draft_clock.request+=1
        elif not batch.forward_mode.is_idle():
            return _draft_clock.measure(original_fn,batch,args,kwargs)
    return original_fn(self,batch,*args,**kwargs)


if _GLM_MHC:
    plugin_hook("sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
                type=HookType.AROUND)(_draft_timed)
