"""Regression coverage for MambaPool.clear_slots, including strided pools."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang_kunlun.hooks.mem_cache.common import clear_mamba_slots_kunlun


class TestMambaClearSlots(unittest.TestCase):
    def check_clear(self, device):
        for slots in ([], [1], [4, 2], [2, 4, 2]):
            for empty_state in (True, False):
                with self.subTest(device=device, slots=slots, empty_state=empty_state):
                    index = torch.tensor(slots, dtype=torch.int32, device=device)
                    # Keep sentinel values in the adjacent, unselected rows and
                    # the other half of a strided backing tensor.
                    backing = torch.randn(3, 6, 4, 12).bfloat16()
                    conv = torch.randn(3, 6, 5, 7).bfloat16()
                    state = torch.randn(3, 6, 2, 8, 8) if not empty_state else torch.empty(0)
                    actual = [x.to(device, copy=True) for x in (backing, conv, state)]
                    sibling = Mock()
                    pool = SimpleNamespace(
                        _slot_siblings=[sibling],
                        mamba_cache=SimpleNamespace(
                            conv=[actual[0][..., ::2], actual[1]], temporal=actual[2]
                        ),
                    )
                    original = Mock()
                    with patch("sglang.srt.platforms.current_platform", device_name="kunlun"):
                        clear_mamba_slots_kunlun(original, pool, index)
                    original.assert_not_called()
                    sibling.reset_slots.assert_called_once_with(index)
                    ids = index.cpu().long()
                    backing[..., ::2].index_fill_(1, ids, 0)
                    conv.index_fill_(1, ids, 0)
                    if state.numel():
                        state.index_fill_(1, ids, 0)
                    for result, expected in zip(actual, (backing, conv, state)):
                        self.assertTrue(torch.equal(result.cpu(), expected))

    def test_cpu_reference(self):
        self.check_clear("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_device(self):
        self.check_clear("cuda")

    def test_other_platform(self):
        original = Mock()
        pool = object()
        index = torch.tensor([1])
        with patch("sglang.srt.platforms.current_platform", device_name="cuda"):
            result = clear_mamba_slots_kunlun(original, pool, index)
        self.assertIs(result, original.return_value)
        original.assert_called_once_with(pool, index)


if __name__ == "__main__":
    unittest.main()
