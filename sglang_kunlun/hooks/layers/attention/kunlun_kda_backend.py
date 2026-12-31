"""Kunlun (P800/XPU) implementation of Kimi Delta Attention.

Why a backend subclass instead of monkey-patching ``TritonKDAKernel``:
the kimi-k3 branch REPLACE-hooked ``TritonKDAKernel.decode`` / ``.extend`` and
``kda_fused_decode.covered``.  That works but it is invisible at the call site,
it fights the dispatcher's own backend selection, and it cannot express the
things a hardware backend legitimately needs to change (cuda-graph buffers,
which fast paths exist at all, what happens under speculative decode).  Upstream
already models "this hardware runs KDA differently" as a ``KDAAttnBackend``
subclass -- see ``srt/hardware_backend/npu/attention/ascend_kda_backend.py``.
This file follows that precedent.

What stays in the base class: metadata construction, the mamba cache pool, the
prefix-cache track plumbing, speculative rollback bookkeeping, and every
non-operator control-flow decision.  What lives here: the conv1d and recurrent
operator calls, and the fast paths that must not be attempted on Kunlun.

Kunlun advertises ``device_type="cuda"`` (``platform/device.py``), so every
upstream ``is_cuda()`` gate answers True.  That means the nvcc-JIT K3 fast paths
(``kda_fused_decode``, ``kimi_k3.mla_output_gate``, ...) are *offered* to us and
must be declined explicitly rather than filtered out by the platform check.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Union

import torch

from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


def _is_capturing() -> bool:
    """True while a cuda-graph capture is recording on the current stream."""
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:  # pragma: no cover - no accelerator in unit tests
        return False


class KunlunKDAKernel:
    """KDA recurrence backed by the XSpeedGate wheel.

    Presents the same call surface as ``TritonKDAKernel`` so the base
    dispatcher can hold it without knowing the difference.  Only the three
    entry points KDA actually reaches are implemented; the rest raise rather
    than silently returning something plausible.
    """

    # No packed (one-launch, T==1) decode op exists on XPU yet, so the base
    # backend must take the split q/k/v path.
    supports_packed_decode: bool = False
    # The fused conv+gating chain-verify kernel is CUDA-only; declining it here
    # keeps ``KDAAttnBackend.__init__`` from wiring ``_fused_chain_verify_fn``.
    supports_fused_chain_verify: bool = False
    # Reported to the base class' graph capability probe.
    supports_safe_gate: bool = False

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        lower_bound=None,
        **kwargs,
    ) -> torch.Tensor:
        """One recurrent step per request."""
        del kwargs
        from sglang_kunlun.kernels.k3_recurrent import fused_recurrent_kda_decode

        return fused_recurrent_kda_decode(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            lower_bound=lower_bound,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log=None,
        dt_bias=None,
        lower_bound=None,
        return_intermediate_states: bool = False,
        **kwargs,
    ):
        """Chunked/varlen prefill recurrence."""
        if kwargs.get("is_spec_decode"):
            # draft_extend_v2 must stay rollback-able (the caller may discard
            # the result), and the fused op commits ssm_states in place.
            raise NotImplementedError(
                "Kunlun KDA extend does not support draft_extend_v2 yet: the "
                "fused recurrence commits ssm_states in place, which is not "
                "rollback-able. Run without --speculative-algorithm."
            )

        from sglang_kunlun.kernels.k3_recurrent import (
            fused_recurrent_kda_extend,
            recurrent_kda_extend,
        )

        if return_intermediate_states:
            # 0.5.19 moved this out of ServerArgs into the runtime-context
            # helpers (srt/runtime_context.py:1912).
            from sglang.srt.runtime_context import mamba_cache_chunk_size

            return recurrent_kda_extend(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=ssm_states,
                initial_state_indices=cache_indices,
                cu_seqlens=query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                return_intermediate_states=True,
                checkpoint_every=mamba_cache_chunk_size(),
            )

        return fused_recurrent_kda_extend(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            sequence_lengths=kwargs.get("extend_seq_lens_cpu"),
        )

    def packed_decode(self, *args, **kwargs):
        """Reject packed decode explicitly.

        Kunlun has no packed KDA decode op and ``supports_packed_decode`` is
        False, so the dispatcher must never route here; this raises rather than
        silently dropping the call if it does.
        """
        raise NotImplementedError(
            "Kunlun KDA has no packed decode op; supports_packed_decode is False "
            "so the backend should never call this."
        )

    def target_verify(self, *args, **kwargs):
        """Reject speculative target verification.

        Not implemented: it needs gamma+1 sequential recurrent steps writing
        each post-state into
        ``intermediate_states_buffer[intermediate_state_indices[b], step]``,
        with the *extend* beta convention (beta pre-activated). Until then, run
        K3 without ``--speculative-algorithm``.
        """
        raise NotImplementedError(
            "Kunlun KDA target_verify is not implemented. It needs gamma+1 "
            "sequential recurrent steps writing each post-state into "
            "intermediate_states_buffer[intermediate_state_indices[b], step], "
            "with the *extend* beta convention (beta pre-activated). Until then "
            "run K3 without --speculative-algorithm."
        )


class KunlunKDAAttnBackend(KDAAttnBackend):
    """KDA on Kunlun XPU."""

    # The verify kernels do not exist on Kunlun yet, so ragged verify graphs
    # must not be advertised.
    supports_ragged_verify_graph: bool = False
    # Base class reads this on the extra-buffer track path; KDA stores conv
    # states as [kernel-1, dim] and the base __init__ already exposes the
    # transposed shape, so nothing to change here.

    def __init__(self, model_runner, *, raw_extend_beta=False):
        super().__init__(model_runner)
        self.raw_extend_beta = raw_extend_beta

        kernel = KunlunKDAKernel()
        dispatcher = self.kernel_dispatcher
        dispatcher.triton_kernel = kernel
        dispatcher.decode_kernel = kernel
        dispatcher.extend_kernel = kernel
        dispatcher.verify_kernel = kernel
        dispatcher.supports_packed_decode = False
        if getattr(self, "_fused_chain_verify_fn", None) is not None:
            logger.warning(
                "Disabling the fused KDA chain-verify kernel: no Kunlun "
                "implementation. Unset SGLANG_OPT_FUSED_KDA_VERIFY."
            )
            self._fused_chain_verify_fn = None

        self._fused_override_notice = None

        logger.info(
            "KunlunKDAAttnBackend active: conv1d + recurrence on kunlun_ops / "
            "xspeedgate_ops, packed decode off, private DFlash chain enabled."
        )

    # ------------------------------------------------------------------ decode

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        """Decode step: conv1d update, then one recurrent step."""
        del kwargs
        from sglang_kunlun.kernels.causal_conv1d import (
            kda_causal_conv1d_update_kunlun,
        )

        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        if layer_cache.replayssm_d is not None:
            raise NotImplementedError(
                "Kunlun KDA does not support ReplaySSM (--enable-linear-replayssm): "
                "the ring commit path has no Kunlun kernel."
            )

        # The pool stores [slots, state_len, dim]; the op contract wants
        # [slots, dim, state_len], matching the upstream triton call.
        qkv = kda_causal_conv1d_update_kunlun(
            mixed_qkv,
            conv_states.transpose(-1, -2),
            layer.conv_weights.to(mixed_qkv.dtype),
            layer.bias,
            activation="silu",
            conv_state_indices=cache_indices,
        )

        q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        # SGLang's dispatcher rejects non-Triton kernels for bounded
        # gates. The Kunlun operator accepts lower_bound directly.
        core_attn_out = self.kernel_dispatcher.decode_kernel.decode(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            lower_bound=layer.lower_bound,
        )

        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )
        return core_attn_out

    # ------------------------------------------------------------------ extend

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        """Prefill / extend, including chunked prefill."""
        del kwargs
        if forward_batch.forward_mode.is_target_verify():
            return self._forward_target_verify(layer, forward_batch, mixed_qkv, a, b)

        from sglang_kunlun.kernels.causal_conv1d import (
            kda_causal_conv1d_prefill_kunlun,
        )

        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0].transpose(-1, -2)
        ssm_states = mamba_cache_params.temporal

        if forward_batch.extend_prefix_lens is None:
            raise RuntimeError(
                "extend_prefix_lens cannot be None in non-TARGET_VERIFY mode."
            )
        has_initial_state = forward_batch.extend_prefix_lens > 0

        if self.forward_metadata.has_mamba_track_mask:
            # Prefix-cache track snapshot. KDA's pool is [kernel-1, dim] so raw
            # rows of the pre-conv [tokens, dim] input index straight in.
            mamba_cache_params.conv[0][
                self.forward_metadata.conv_states_mask_indices
            ] = mixed_qkv[self.forward_metadata.track_conv_indices]

        splits = [layer.q_dim, layer.k_dim, layer.v_dim]
        q, k, v = mixed_qkv.transpose(0, 1).split(splits, dim=0)
        # GLM stores FP32 filter weights. The XPU kernel requires the same
        # dtype as the input and convolution history.
        q_w, k_w, v_w = layer.conv_weights.to(mixed_qkv.dtype).split(splits, dim=0)
        q_state, k_state, v_state = conv_states.split(splits, dim=-2)
        if layer.bias is not None:
            q_bias, k_bias, v_bias = layer.bias.split(splits, dim=0)
        else:
            q_bias, k_bias, v_bias = None, None, None

        conv_args = dict(
            query_start_loc=query_start_loc,
            seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation="silu",
        )
        q = kda_causal_conv1d_prefill_kunlun(
            q, q_w, q_bias, q_state, **conv_args
        ).transpose(0, 1)
        k = kda_causal_conv1d_prefill_kunlun(
            k, k_w, k_bias, k_state, **conv_args
        ).transpose(0, 1)
        v = kda_causal_conv1d_prefill_kunlun(
            v, v_w, v_bias, v_state, **conv_args
        ).transpose(0, 1)

        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        track_ssm = self.forward_metadata.has_mamba_track_mask
        core_attn_out = self.kernel_dispatcher.extend(
            q=q,
            k=k,
            v=v,
            g=a,
            beta=b.float().sigmoid() if self.raw_extend_beta else b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=layer.lower_bound,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            is_spec_decode=forward_batch.forward_mode.is_draft_extend_v2(),
            return_intermediate_states=track_ssm,
            track_ssm_h_src=(
                self.forward_metadata.track_ssm_h_src if track_ssm else None
            ),
        )
        if track_ssm:
            core_attn_out, h = core_attn_out
            self._track_mamba_state_extend(
                forward_batch, h, ssm_states, self.forward_metadata
            )

        if (
            getattr(self, "accept_lens_pool", None) is not None
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            # Fused-accept staging, mirrored from the base class. Only reachable
            # with a flashinfer verify backend, which Kunlun does not select --
            # kept so the branch does not silently diverge if that changes.
            slots = cache_indices.to(torch.int64)
            intermediate_ssm = mamba_cache_params.intermediate_ssm
            intermediate_ssm[slots, 0] = ssm_states[slots].to(intermediate_ssm.dtype)
            self.accept_lens_pool[slots] = 1

        return core_attn_out

    # -------------------------------------------------------------- speculative

    def _forward_target_verify(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ):
        return _draft_kda_verify(self, layer, forward_batch, mixed_qkv, a, b)

"""Single-request KDA state staging for a linear speculative block.

Prototype only. Deliberately separate from deployed hooks. The step function
must perform ONE ordinary decode update against scratch row 1. Neither the
rejected suffix nor a failed verification may touch live state. We use the
scheduler's existing per-step buffers, and only for this exclusive request.
"""
import torch


class KDACommit:
    def __init__(self, live, checkpoints, slot, width, row=0):
        # Each pair carries (conv, temporal). The first two dimensions of
        # live are [layers, physical_slots], and checkpoints have an extra
        # step axis after [layers, intermediate_rows].
        if not (len(live) == len(checkpoints) == 2 and type(width) is int and 1 <= width <= 8
                and type(slot) is int and type(row) is int and 0 <= row and slot > 0):
            raise ValueError("Bad KDA verify request")
        layers = live[0].size(0)
        if not 1 <= layers <= 34:
            raise ValueError("Bad layer count")
        size = scratch_bytes = 0
        for current, saved in zip(live, checkpoints):
            if not (current.dim() >= 3 and current.shape[:2] == live[0].shape[:2]
                    and current.size(1) > slot and saved.dim() == current.dim() + 1
                    and saved.size(0) == layers and saved.size(1) > row and saved.size(2) >= width
                    and saved.shape[3:] == current.shape[2:] and current.dtype == saved.dtype
                    and current.device == saved.device == live[0].device
                    and current.is_contiguous() and saved.is_contiguous()):
                raise ValueError("Need dense KDA checkpoints with matching slot geometry")
            per_layer = current[0, 0].numel() * current.element_size()
            size += layers * width * per_layer
            scratch_bytes += 2 * per_layer
        if size > 192 * 1024**2 or scratch_bytes > 16 * 1024**2:
            raise ValueError("Checkpoint budget exceeded")
        if len({v.untyped_storage().data_ptr() for v in (*live, *checkpoints)}) != 4:
            raise ValueError("Checkpoint alias")
        self.live = tuple(v[:, slot] for v in live)
        self.saved = tuple(v[:, row, :width] for v in checkpoints)
        self.width = width
        self.layers = layers
        self.done = set()
        self.open = True

    def verify_layer(self, layer, step):
        if (not self.open or type(layer) is not int or not 0 <= layer < self.layers
                or layer in self.done):
            self.open = False
            raise ValueError("Invalid layer or stale block")
        self.open = False
        work = tuple(t.new_zeros((2, *t.shape[1:])) for t in self.live)
        for state, current in zip(work, self.live):
            state[1].copy_(current[layer])
        outputs = []
        for i in range(self.width):
            outputs.append(step(i, *work).clone())
            for state, checkpoint in zip(work, self.saved):
                checkpoint[layer, i].copy_(state[1])
        result = torch.cat(outputs, dim=1)
        self.done.add(layer)
        self.open = True
        return result

    def commit(self, last_correct_step):
        # DFlash commits the anchor even when it accepts zero draft tokens.
        # The scheduler supplies commit_lens - 1, not the number of positions.
        valid = self.open and len(self.done) == self.layers
        self.open = False
        if not (valid and type(last_correct_step) is int and 0 <= last_correct_step < self.width):
            raise ValueError("Incomplete or invalid commit")
        for current, saved in zip(self.live, self.saved):
            current.copy_(saved[:, last_correct_step])

    def cancel(self):
        self.open = False

"""One-request GLM KDA verification on a scratch copy of one TP lane.

The GLM projection supplies RAW beta in both modes. Call the actual
single-token decode kernel so it handles sigmoid exactly once. Save both
states after every position, including the anchor. No accepted length is
assumed in this computation, and it has no writable access to live state.
"""
import torch

if "KDACommit" not in globals():
    from spec_state import KDACommit


def chain_kda(x, gate, beta, initial_conv, initial_ssm, weight, decay, bias,
              slot, starts):
    from sglang_kunlun.kernels.causal_conv1d import kda_causal_conv1d_update_kunlun
    from sglang_kunlun.kernels.k3_recurrent import fused_recurrent_kda_decode
    width = x.shape[0]
    if not (1 <= width <= 8 and x.shape == (width, 3072)
            and beta.numel() == width * 8 and gate.numel() == width * 1024
            and initial_conv.shape == (3, 3072) and initial_ssm.shape == (8, 128, 128)
            and weight.shape == (3072, 4) and decay.numel() == 8 and bias.numel() == 1024
            and slot.shape == (1,) and starts.shape == (2,)
            and slot.dtype == starts.dtype == torch.int32
            and weight.dtype == x.dtype == gate.dtype == beta.dtype == torch.bfloat16
            and decay.dtype == bias.dtype == torch.float32):
        raise ValueError("Unsupported single-chain TP8 KDA layout")
    # Never mutate an input to the graph. Scratch row 0 remains reserved.
    conv = torch.stack((torch.zeros_like(initial_conv), initial_conv))
    ssm = torch.stack((torch.zeros_like(initial_ssm), initial_ssm))
    gate = gate.reshape(width, 1024)
    beta = beta.reshape(width, 8)
    outputs, history_conv, history_ssm = [], [], []
    for i in range(width):
        mixed = kda_causal_conv1d_update_kunlun(
            x[i:i+1], conv.transpose(-1, -2), weight, None,
            activation="silu", conv_state_indices=slot)
        q, k, v = mixed.view(1, 1, 3, 8, 128).unbind(2)
        out = fused_recurrent_kda_decode(
            q=q, k=k, v=v, a=gate[i:i+1], b=beta[i:i+1],
            A_log=decay, dt_bias=bias, initial_state_source=ssm,
            initial_state_indices=slot, cu_seqlens=starts, lower_bound=-5.)
        outputs.append(out)
        history_conv.append(conv[1].clone())
        history_ssm.append(ssm[1].clone())
    return torch.cat(outputs, dim=1), torch.stack(history_conv), torch.stack(history_ssm)


class ChainCommit(KDACommit):
    """Write speculative checkpoints only after validating the whole block."""
    def stage(self, layer, result):
        if (not self.open or type(layer) is not int or not 0 <= layer < self.layers
                or layer in self.done):
            self.open = False
            raise ValueError("Duplicate, cancelled or invalid layer")
        self.open = False
        out, conv, ssm = result
        if out.shape != (1, self.width, 8, 128):
            raise ValueError("Incorrect number of KDA outputs")
        for dst, src in zip(self.saved, (conv, ssm)):
            if (dst[layer].shape != src.shape or dst.dtype != src.dtype
                    or dst.device != src.device):
                raise ValueError("Incorrect KDA checkpoint layout")
        for dst, src in zip(self.saved, (conv, ssm)):
            dst[layer].copy_(src)
        self.done.add(layer)
        self.open = True
        return out

"""Single-request DFlash target verification for the isolated GLM KDA backend.

All checkpoints are dense and per-layer. No live write is made until a
matching commit arrives. Reject instead of reusing stale or ambiguous rows.
"""
import torch

if "ChainCommit" not in globals():
    from chain_kda import ChainCommit


def _one_index(tensor):
    if not (isinstance(tensor, torch.Tensor) and tensor.shape == (1,)
            and tensor.dtype in (torch.int32, torch.int64)):
        raise ValueError("Exactly one integer index is required")
    return int(tensor.item())


class VerifyBlock:
    def __init__(self, backend, batch):
        info = batch.spec_info
        meta = backend.forward_metadata
        if not (type(info).__name__ == "DFlashVerifyInput" and info.topk == 1 and info.custom_mask is None
                and batch.forward_mode.is_target_verify() and batch.batch_size == 1
                and batch.input_ids.numel() == info.draft_token_num == 8
                and getattr(info, "ragged_verify_layout", None) is None
                and getattr(info, "retrieve_next_token", None) is None
                and getattr(info, "retrieve_next_sibling", None) is None
                and backend.topk in (None, 0, 1) and not backend.enable_unified_memory
                and not meta.has_mamba_track_mask and meta.mamba_track_indices is None
                and getattr(backend, "accept_lens_pool", None) is None
                and meta.query_start_loc.cpu().tolist() == [0, 8]):
            raise ValueError("Need one unpadded, untracked, linear 8-token DFlash block")
        pool = backend.req_to_token_pool
        state = pool.get_speculative_mamba2_params_all_layers()
        if not (len(state.conv) == len(state.intermediate_conv_window) == 1
                and state.temporal.size(0) == 34 and state.temporal.shape[2:] == (8, 128, 128)
                and state.conv[0].shape[2:] == (3, 3072) and state.intermediate_ssm is not None
                and state.temporal.dtype == torch.float32 and state.conv[0].dtype == torch.bfloat16
                and getattr(state, "replayssm_d", None) is None):
            raise ValueError("Need the GLM TP8 physical KDA pool and dense intermediate states")
        self.backend = backend
        self.pool = pool
        self.meta = meta
        self.state = state
        self.request = _one_index(batch.req_pool_indices)
        self.slot = _one_index(meta.mamba_cache_indices)
        if self.request < 0 or self.slot <= 0:
            raise ValueError("Padding or missing state row")
        self._check_mapping(batch.req_pool_indices)
        self.transaction = ChainCommit(
            (state.conv[0], state.temporal),
            (state.intermediate_conv_window[0], state.intermediate_ssm), self.slot, 8)

    def _check_mapping(self, requests):
        if not (self.backend.forward_metadata is self.meta
                and self.backend.req_to_token_pool is self.pool
                and self.pool.get_speculative_mamba2_params_all_layers() is self.state
                and _one_index(requests) == self.request
                and _one_index(self.meta.mamba_cache_indices) == self.slot
                and _one_index(self.pool.get_mamba_indices(requests)) == self.slot):
            raise ValueError("Changed verification request or physical state mapping")

    def stage_layer(self, layer_id, compute):
        tx = self.transaction
        try:
            row = self.pool.mamba2_layer_index(layer_id)
            if not (tx.open and self.backend.forward_metadata is self.meta and type(row) is int
                    and 0 <= row < 34 and row not in tx.done):
                raise ValueError("Stale, repeated, or invalid KDA layer")
            # chain_kda copies both tensors to scratch before any update.
            result = compute(tx.live[0][row], tx.live[1][row])
            out = result[0]
            if out.device != tx.live[0].device or out.dtype != torch.bfloat16:
                raise ValueError("Unexpected KDA output type or device")
            return tx.stage(row, result)
        except BaseException:
            tx.cancel()
            raise

    def commit(self, last_correct_step_indices, req_pool_indices, mamba_track_indices=None,
               mamba_steps_to_track=None):
        try:
            if mamba_track_indices is not None or mamba_steps_to_track is not None:
                raise ValueError("Tracked speculative commits are not enabled")
            self._check_mapping(req_pool_indices)
            self.transaction.commit(_one_index(last_correct_step_indices))
        finally:
            self.transaction.cancel()

"""Optional DFlash-only target verification in a private Kunlun KDA backend.

One graph per worker, not per layer. All weights, projections and states
are refreshed on every replay. Hardware state lives in the checked dense
transaction, and never in an input buffer that the graph can overwrite.
"""
import threading as _verify_thread


class _DraftChainGraph:
    def __init__(self, args):
        self.owner = (_verify_thread.get_ident(), args[0].device, torch.cuda.current_stream())
        self.layout = tuple((a.shape, a.dtype, a.device) for a in args)
        self.buf = tuple(a.contiguous().clone() for a in args)
        stream = self.stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                chain_kda(*self.buf)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = chain_kda(*self.buf)
        self.checked = set()

    def run(self, layer_id, args):
        if (self.owner != (_verify_thread.get_ident(), args[0].device, torch.cuda.current_stream())
                or self.layout != tuple((a.shape, a.dtype, a.device) for a in args)):
            raise RuntimeError("KDA worker or projection layout changed")
        for dst, src in zip(self.buf, args):
            dst.copy_(src)
        self.graph.replay()
        if layer_id not in self.checked:
            for actual, ref in zip(self.out, chain_kda(*args), strict=True):
                if (actual.shape != ref.shape or actual.dtype != ref.dtype or
                        not torch.equal(actual.cpu().contiguous().view(torch.uint8),
                                        ref.cpu().contiguous().view(torch.uint8))):
                    raise RuntimeError(f"KDA verification graph mismatch in layer {layer_id}")
            self.checked.add(layer_id)
            if len(self.checked) == 34:
                print(f"NIGHT_DRAFT {args[0].device} layers=34 chain=8 bits OK", flush=True)
        # Only the layer output escapes. ChainCommit copies both full histories
        # into their dedicated storage before the next layer can run.
        return self.out[0].clone(), self.out[1], self.out[2]


def _draft_kda_verify(backend, layer, batch, mixed, a, b):
    if not (backend.raw_extend_beta and not torch.is_grad_enabled()
            and layer.lower_bound == -5.0 and layer.bias is None
            and mixed.shape == (8, 3072) and mixed.is_cuda
            and a.numel() == 8*1024 and b.numel() == 8*8
            and mixed.dtype == a.dtype == b.dtype == torch.bfloat16):
        raise ValueError("Unexpected GLM DFlash target layout")
    block = getattr(backend, "_night_block", None)
    if block is None:
        block = backend._night_block = VerifyBlock(backend, batch)
    if not hasattr(backend, "_night_chain_constants"):
        backend._night_chain_constants = (
            torch.tensor([1], device=mixed.device, dtype=torch.int32),
            torch.tensor([0, 1], device=mixed.device, dtype=torch.int32),
        )

    def compute(conv, ssm):
        args = (mixed, a.reshape(8,1024), b.reshape(8,8), conv, ssm,
                layer.conv_weights.to(mixed.dtype), layer.A_log, layer.dt_bias,
                *backend._night_chain_constants)
        graph = getattr(backend, "_night_chain_graph", None)
        if graph is None:
            graph = backend._night_chain_graph = _DraftChainGraph(args)
        return graph.run(layer.layer_id, args)

    return block.stage_layer(layer.layer_id, compute)
