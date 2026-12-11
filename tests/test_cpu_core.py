"""CPU-only unit tests for core WeightIsland data structures, Woodbury math, and binary I/O."""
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

        ev, out = win.upsert("A", "fact-a2", priority=1.0)
        self.assertEqual((ev, out), ("overwrite", None))
        self.assertEqual(win.as_dict()["A"], "fact-a2")

        ev, out = win.upsert("D", "fact-d", priority=1.0)
        self.assertEqual(ev, "evict")
        self.assertIsNotNone(out)
        self.assertEqual(out.entity, "C")
        self.assertEqual(evicted_log, ["C"])
        self.assertEqual(set(win.as_dict().keys()), {"A", "B", "D"})


class TestOptionalTorchAndIO(unittest.TestCase):
    def test_detect_entities_alignment_woodbury_and_io(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this CPU environment")

        from weight_island import safetensors_io
        from weight_island.anchor_weld import find_entity_token_pos, pack_sentence_batch
        from weight_island.gate_bridge import detect_entities
        from weight_island.island import _normalize_layer_indices
        from weight_island.rome_memit import CovarianceStats

        self.assertEqual(_normalize_layer_indices(14, None), (14,))
        self.assertEqual(_normalize_layer_indices(14, (11, 12, 11, 13)), (11, 12, 13))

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
        for row_i, (_pref, targ) in enumerate([("ab", "cde"), ("x", "yz")]):
            t_ids = tok.encode(targ)
            row_ids = ids[row_i].tolist()[-keep:]
            row_lbl = lbl[row_i].tolist()
            supervised = [(row_ids[j], row_lbl[j]) for j in range(keep) if row_lbl[j] != -100]
            self.assertEqual([y for _, y in supervised], t_ids)

        # Verify exact Cholesky covariance inversion & MEMIT damped solve against direct matrix inverse
        torch.manual_seed(0)
        t_tok, d_inter, n_ed = 24, 64, 5
        x = torch.randn(t_tok, d_inter, dtype=torch.float64)
        c_raw = (x.T @ x) / float(t_tok)
        cov = CovarianceStats.from_covariance(c_raw, layer_idx=0, n_tokens=t_tok, ridge_scale=0.5, max_cond=100.0)

        c_full = c_raw + cov.lam * torch.eye(d_inter, dtype=torch.float64)
        k_mat = torch.randn(d_inter, n_ed, dtype=torch.float64)
        u_chol = cov.solve_inv(k_mat)
        u_exact = torch.linalg.solve(c_full, k_mat)
        self.assertLess(float((u_chol - u_exact).abs().max()), 1e-10)

        mom2 = 50.0
        u_m = cov.solve_inv(k_mat) / mom2
        inner_n = torch.eye(n_ed, dtype=torch.float64) + k_mat.T @ u_m
        right_chol = torch.linalg.solve(inner_n.T, u_m.T).T
        right_exact = torch.linalg.solve(mom2 * c_full + k_mat @ k_mat.T, k_mat)
        self.assertLess(float((right_chol - right_exact).abs().max()), 1e-10)

        # Regression test: capture_subject_key_and_out when capture_layer_residual == layer_idx
        from weight_island.rome_memit import capture_subject_key_and_out

        class DummyDown(torch.nn.Module):
            def forward(self, x):
                return x * 2.0

        class DummyMLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.down_proj = DummyDown()

        class DummyLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = DummyMLP()

            def forward(self, x):
                return x + self.mlp.down_proj(x)

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([DummyLayer(), DummyLayer()])

            def forward(self, input_ids, **_kw):
                h = torch.ones(input_ids.shape[0], input_ids.shape[1], 4, dtype=torch.float32)
                for lyr in self.layers:
                    h = lyr(h)
                return h

        class DummyIsland:
            def __init__(self):
                self.model = DummyModel()
                self.layers = self.model.layers
                self.tok = tok
                self.device = "cpu"

            def target_module(self, idx):
                return self.layers[idx].mlp.down_proj

        class DummyTokDict(DummyTok):
            def __call__(self, text, return_tensors="pt", add_special_tokens=False):
                class _B(dict):
                    def to(self, _d):
                        return self
                return _B(input_ids=torch.tensor([self.encode(text)], dtype=torch.long))

        d_isl = DummyIsland()
        d_isl.tok = DummyTokDict()
        k_m, v_m, h_m = capture_subject_key_and_out(
            d_isl, layer_idx=0, subject="hi", prompt="hi!", prefixes=("",), capture_layer_residual=0
        )
        self.assertIsNotNone(h_m)
        self.assertEqual(tuple(k_m.shape), (4,))
        self.assertEqual(tuple(h_m.shape), (4,))

        # Safetensors binary round-trip test (including write_safetensors + bf16 + f64)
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

            bf16_t = torch.randn(3, 4, dtype=torch.bfloat16)
            f64_t = torch.randn(2, 2, dtype=torch.float64)
            p2 = safetensors_io.write_safetensors(
                Path(td) / "rt.safetensors",
                {"bf": bf16_t, "f64": f64_t},
                metadata={"tag": "ok"},
            )
            loaded_t, loaded_m = safetensors_io.read_all_tensors(p2)
            self.assertTrue(torch.equal(loaded_t["bf"], bf16_t))
            self.assertTrue(torch.equal(loaded_t["f64"], f64_t))
            self.assertEqual(loaded_m["tag"], "ok")

            # PrecisionIsland lossless .safetensors save_patch / load_patch + base-hash rejection test
            from weight_island.island import PrecisionIsland

            class TinyModel(torch.nn.Module):
                def __init__(self, seed: int):
                    super().__init__()
                    torch.manual_seed(seed)
                    self.layers = torch.nn.ModuleList([torch.nn.Module()])
                    self.layers[0].mlp = torch.nn.Module()
                    self.layers[0].mlp.down_proj = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)

            tm = TinyModel(seed=1)
            isl = PrecisionIsland(tm, tok, device="cpu", dtype=torch.bfloat16, island_layers=(0,), quantized=False)
            delta = torch.full((3, 4), 0.25, dtype=torch.float32)
            isl.apply_delta(delta, layer_idx=0, reset_first=True)
            w_edited = isl.target_module(0).weight.detach().clone()

            patch_file = Path(td) / "edit_patch.safetensors"
            isl.save_patch(patch_file, metadata={"editor": "test"})
            isl.reset_all_islands()
            self.assertLess(float(isl.current_delta(0).abs().max()), 1e-6)

            loaded = isl.load_patch(patch_file)
            self.assertEqual(loaded["metadata"]["editor"], "test")
            # Bit-for-bit exact restoration (0.0 diff, zero bf16 double-rounding)
            self.assertTrue(torch.equal(isl.target_module(0).weight.detach(), w_edited))

            # Loading onto a mismatched base model must fail when verify_base=True
            other_isl = PrecisionIsland(
                TinyModel(seed=2), tok, device="cpu", dtype=torch.bfloat16, island_layers=(0,), quantized=False
            )
            with self.assertRaises(ValueError):
                other_isl.load_patch(patch_file, verify_base=True)


if __name__ == "__main__":
    unittest.main()
