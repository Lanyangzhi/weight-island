"""CPU-only unit tests for core WeightIsland data structures and binary header parsing."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from weight_island.reset_window import ResetWindow


class TestResetWindow(unittest.TestCase):
    def test_add_overwrite_and_lru_eviction(self) -> None:
        evicted_log: list[str] = []
        win = ResetWindow(capacity=3, on_evict=lambda slot: evicted_log.append(slot.entity))

        ev, out = win.upsert("A", "fact-a", priority=1.0)
        self.assertEqual((ev, out), ("add", None))
        win.upsert("B", "fact-b", priority=2.0)
        win.upsert("C", "fact-c", priority=1.0)

        # Overwrite A -> updates timestamp so C becomes oldest among priority=1.0
        ev, out = win.upsert("A", "fact-a2", priority=1.0)
        self.assertEqual((ev, out), ("overwrite", None))
        self.assertEqual(win.as_dict()["A"], "fact-a2")

        # Insert D -> must evict C (priority=1.0, older than A), NOT A or B
        ev, out = win.upsert("D", "fact-d", priority=1.0)
        self.assertEqual(ev, "evict")
        self.assertIsNotNone(out)
        self.assertEqual(out.entity, "C")
        self.assertEqual(evicted_log, ["C"])
        self.assertEqual(set(win.as_dict().keys()), {"A", "B", "D"})


class TestOptionalTorchAndIO(unittest.TestCase):
    def test_detect_entities_and_alignment_if_torch_installed(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed in this CPU environment")

        from weight_island.anchor_weld import find_entity_token_pos, pack_sentence_batch
        from weight_island.gate_bridge import detect_entities
        from weight_island import safetensors_io

        hits = detect_entities("去老王那儿修刀，顺便问问陈妈", ["铁匠老王", "药师林姨", "陈妈"])
        self.assertEqual(hits, ["陈妈", "铁匠老王"])

        class DummyTok:
            eos_token_id = 0
            pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(ch) for ch in text]

        tok = DummyTok()
        self.assertEqual(find_entity_token_pos(tok, "hello world!", "world"), 10)
        ids, mask, lbl, keep = pack_sentence_batch(tok, [("ab", "cde"), ("x", "yz")], device="cpu")
        self.assertEqual(keep, 4)
        self.assertEqual(ids.shape, (2, 5))
        self.assertEqual(mask.tolist(), [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
        # Shift-by-1 teacher forcing check
        for row_i, (pref, targ) in enumerate([("ab", "cde"), ("x", "yz")]):
            t_ids = tok.encode(targ)
            row_ids = ids[row_i].tolist()[-keep:]
            row_lbl = lbl[row_i].tolist()
            supervised = [(row_ids[j], row_lbl[j]) for j in range(keep) if row_lbl[j] != -100]
            self.assertEqual([y for _, y in supervised], t_ids)

        # Safetensors binary round-trip test
        import numpy as np

        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        raw = arr.tobytes()
        header = json.dumps({"w": {"dtype": "F32", "shape": [3, 4], "data_offsets": [0, len(raw)]}}).encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mini.safetensors"
            with open(p, "wb") as fh:
                fh.write(struct.pack("<Q", len(header)))
                fh.write(header)
                fh.write(raw)
            self.assertEqual(safetensors_io.tensor_keys(p), ["w"])
            t = safetensors_io.read_tensor(p, "w")
            self.assertEqual(tuple(t.shape), (3, 4))
            rows = safetensors_io.read_rows(p, "w", [2, 0])
            self.assertEqual(rows.tolist(), [arr[2].tolist(), arr[0].tolist()])


if __name__ == "__main__":
    unittest.main()
