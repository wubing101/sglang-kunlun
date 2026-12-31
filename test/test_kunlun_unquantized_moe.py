"""Compare the Kunlun unquantized MoE against an explicit routed sum."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang_kunlun.hooks.layers.quantization.unquant import (
    unquantized_fused_moe_apply_kunlun,
)


@unittest.skipUnless(torch.cuda.is_available(), "requires a Kunlun device")
class TestUnquantizedMoE(unittest.TestCase):
    @torch.no_grad()
    def test_scale_and_clamp(self):
        rng = torch.Generator().manual_seed(18)
        tokens, experts, k, hidden, intermediate = 8, 32, 4, 512, 256

        def random(*shape):
            return torch.randn(*shape, generator=rng).bfloat16()

        x = random(tokens, hidden)
        w13 = random(experts, 2 * intermediate, hidden) * 0.5
        w2 = random(experts, hidden, intermediate) / 16
        ids = torch.stack([torch.randperm(experts, generator=rng)[:k] for _ in x])
        weights = torch.rand(tokens, k, generator=rng).softmax(-1)
        layer = SimpleNamespace(w13_weight=w13.cuda(), w2_weight=w2.cuda())
        for fused, inplace, limit in [(False, False, 10.0), (True, True, 10.0),
                                      (False, True, None)]:
            with self.subTest(fused=fused, inplace=inplace, limit=limit):
                factor = 2.5 if limit else 1.0
                config = SimpleNamespace(
                    swiglu_limit=limit, routed_scaling_factor=factor, inplace=inplace,
                )
                layer.moe_runner_config = config
                layer.should_fuse_routed_scaling_factor_in_topk = fused
                dispatch = SimpleNamespace(
                    hidden_states=x.cuda(),
                    topk_output=((weights * (factor if fused else 1.0)).cuda(),
                                 ids.int().cuda(), None),
                )
                actual = unquantized_fused_moe_apply_kunlun(
                    None, layer, dispatch
                ).hidden_states.cpu().float()
                if not inplace:
                    self.assertTrue(torch.equal(x, dispatch.hidden_states.cpu()))
                expected = torch.zeros_like(x, dtype=torch.float32)
                for row in range(tokens):
                    for idx, weight in zip(ids[row], weights[row]):
                        y = F.linear(x[row].float(), w13[idx].float()).bfloat16()
                        gate, up = y.float().chunk(2)
                        if limit is not None:
                            gate = gate.clamp(max=limit)
                            up = up.clamp(-limit, limit)
                        value = (F.silu(gate) * up).bfloat16().float()
                        expected[row] += weight * factor * F.linear(value, w2[idx].float())
                relative = (actual - expected).norm() / expected.norm()
                self.assertLess(relative.item(), 0.03)


if __name__ == "__main__":
    unittest.main()
