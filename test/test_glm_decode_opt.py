"""Regression tests for the two opt-in GLM-5 Next decode optimizations."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang_kunlun.hooks.layers import mhc
from sglang_kunlun.kernels import kpool


class TestGlmDecode(unittest.TestCase):
    def test_scope(self):
        real = Mock(return_value="untouched")
        cfg = SimpleNamespace(hc_mult=4, hc_sinkhorn_iters=20)
        layer = SimpleNamespace(config=cfg)
        x = torch.empty((1, 16384), dtype=torch.bfloat16)

        def original(*args, **kwargs):
            self.assertFalse(mhc._decode.get())
            return mhc._glm_hc_pre(real, layer, None, None, None, x, None, None)

        mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: False)
        batch = SimpleNamespace(batch_size=1, forward_mode=mode)
        with patch.object(mhc, "_GLM_MHC", True):
            self.assertEqual(mhc._glm_model_forward(original, None, x, x, batch), "untouched")
            batch.forward_mode.is_decode = lambda: True
            batch.batch_size = 2
            self.assertFalse(mhc._glm_model_forward(
                lambda *args: mhc._decode.get(), None, x, x, batch
            ))
            batch.batch_size = 1
            with self.assertRaises(ValueError):
                mhc._glm_model_forward(Mock(side_effect=ValueError), None, x, x, batch)
            self.assertFalse(mhc._decode.get())
        real.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), "requires Kunlun device")
    def test_mhc(self):
        from sglang.kernels.ops.layernorm.mhc import _mhc_pre_torch

        torch.manual_seed(3602)
        cfg = SimpleNamespace(hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-5)
        layer = SimpleNamespace(config=cfg)
        x = torch.randn(1, 16384).bfloat16().cuda()
        w = (torch.randn(24, 16384) / 128).cuda()
        a = torch.randn(3).cuda()
        b = torch.randn(24).cuda()
        expected = _mhc_pre_torch(x.view(1, 4, -1), w, a, b, 1e-5, 1e-6, 1e-6, 2., 20)
        original = Mock(return_value=None)
        token = mhc._decode.set(True)
        try:
            y, comb, post, fused = mhc._glm_hc_pre(original, layer, w, a, b, x, None, None)
            original.assert_not_called()
            self.assertFalse(fused)
            for out, ref in zip((post, comb, y), expected):
                torch.testing.assert_close(out.cpu().view_as(ref.cpu()).float(),
                                           ref.cpu().float(), atol=1e-5, rtol=0.01)
            # Unsupported configuration must delegate to the original path.
            cfg.hc_sinkhorn_iters = 19
            mhc._glm_hc_pre(original, layer, w, a, b, x, None, None)
            original.assert_called_once()
        finally:
            mhc._decode.reset(token)

    def check_incremental(self, device):
        gen = torch.Generator().manual_seed(369)
        indexer = SimpleNamespace(
            index_kpool=4, index_topk=2048,
            index_kpool_compress_ape=torch.randn(4, 128, generator=gen).to(device),
        )
        cache = torch.randn(4608, 2, 128, generator=gen).bfloat16().to(device)
        table = torch.randperm(4608, generator=gen).to(device)
        with patch.object(kpool, "_INCREMENTAL", True):
            for begin in (2049, 4097, 2052, 2049):
                # Reassign the same slots to a new request with different keys.
                cache.copy_(torch.randn(cache.shape, generator=gen).bfloat16().to(device))
                for n in range(begin, begin + 9):
                    visible = table[:n]
                    decode = n != begin or begin == 2049
                    with patch.object(kpool, "_pool_groups", wraps=kpool._pool_groups) as fn:
                        actual = kpool._closed_keys(indexer, cache, visible, decode)
                        if decode and n > 2049:
                            self.assertEqual(fn.call_count, int(n % 4 == 0))
                            if fn.call_count:
                                self.assertEqual(fn.call_args.args[1].numel(), 4)
                    expected = kpool._pool_groups(
                        cache, visible[: n // 4 * 4], 4, indexer.index_kpool_compress_ape
                    )
                    self.assertTrue(torch.equal(actual.cpu(), expected.cpu()), (n, device))

    def test_incremental_cpu(self):
        self.check_incremental("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires Kunlun device")
    def test_incremental_xpu(self):
        self.check_incremental("cuda")


if __name__ == "__main__":
    unittest.main()
