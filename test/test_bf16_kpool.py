"""Check pooled selection and attention around a partial group boundary."""

import unittest

import torch

from sglang_kunlun.kernels.kpool import select_slots, sparse_attention


class TestPooledSelection(unittest.TestCase):
    def check_selection(self, device):
        # Distinct, exactly representable scores. Give the newest closed
        # group the highest score, so pruning must drop the *first* group.
        for length in (2048, 2049, 2050, 2051, 2052, 2053, 4097):
            with self.subTest(length=length, device=device):
                table = (torch.arange(length) * 17 + 41) % 8191
                keys = torch.zeros(length // 4, 128)
                keys[:, 0] = torch.arange(length // 4)
                seen = torch.arange(length - 34, length + 1)
                qs = torch.ones(len(seen), 32, 128)
                weights = torch.ones(len(seen), 32)
                actual = select_slots(
                    qs.to(device), weights.to(device), keys.to(device),
                    table.to(device), seen.to(device), 4, 2048,
                ).cpu()
                for n, row in zip(seen.tolist(), actual):
                    first = max(n // 4 - 512, 0) * 4
                    expected = table[first:n]
                    valid = row[row >= 0].long()
                    self.assertEqual(sorted(valid.tolist()), sorted(expected.tolist()))
                    self.assertTrue((row[len(expected):] == -1).all())
                    if n % 4:
                        self.assertTrue(torch.equal(valid[-(n % 4):], table[n-n%4:n]))

    def check_attention(self, device):
        generator = torch.Generator().manual_seed(411)
        x = torch.randn(17, 8, 512, generator=generator).bfloat16()
        cache = torch.randn(2400, 512, generator=generator).bfloat16()
        slots = torch.randperm(len(cache), generator=generator)[:2051].repeat(len(x), 1)
        for i in range(len(x)):
            slots[i, 2048+i%4:] = -1
        actual = sparse_attention(
            x.to(device), cache.to(device), slots.int().to(device), 1 / 16, 512
        ).cpu().float()
        self.assertTrue(torch.isfinite(actual).all())
        for row, q, out in zip(slots, x, actual):
            keys = cache[row[row >= 0]].float()
            ref = ((q.float() @ keys.T) / 16).softmax(-1) @ keys
            self.assertLess((out-ref).norm().item() / ref.norm().item(), 0.025)

    def test_cpu(self):
        self.check_selection("cpu")
        self.check_attention("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_device(self):
        self.check_selection("cuda")
        self.check_attention("cuda")


if __name__ == "__main__":
    unittest.main()
