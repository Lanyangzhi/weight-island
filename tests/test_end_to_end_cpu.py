"""End-to-end CPU integration tests using a tiny synthetic CausalLM (zero downloads).

Verifies the full execution paths of TailCacheRunner (logits + gradients), streaming
covariance + safetensors disk caching, IslandROME, multi-island IslandMEMIT, AnchorWeld,
and lossless safetensors patch/cache persistence on CPU in CI.
"""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class _TinyBatch(dict):
    def __init__(self, input_ids):
        super().__init__(input_ids=input_ids)
        self.input_ids = input_ids

    def to(self, _device):
        return self


class _TinyTokenizer:
    """Minimal byte-level tokenizer supporting encode/decode and HF-like __call__."""

    eos_token_id = 0
    pad_token_id = 0
    vocab_size = 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [min(127, max(1, ord(ch))) for ch in text]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(chr(int(i)) for i in ids if int(i) > 0)

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = False):
        import torch

        del return_tensors
        ids = torch.tensor([self.encode(text, add_special_tokens=add_special_tokens)], dtype=torch.long)
        return _TinyBatch(ids)


def _build_tiny_lm(n_layers: int = 3, hidden: int = 16, inter: int = 32, vocab: int = 128, dtype=None, seed: int = 42):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dt = torch.bfloat16 if dtype is None else dtype
    torch.manual_seed(seed)

    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=dt)
            self.up_proj = nn.Linear(hidden, inter, bias=False, dtype=dt)
            self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=dt)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=dt)
            self.k_proj = nn.Linear(hidden, hidden, bias=False, dtype=dt)
            self.v_proj = nn.Linear(hidden, hidden, bias=False, dtype=dt)
            self.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=dt)
            self.norm1 = nn.LayerNorm(hidden, dtype=dt)
            self.norm2 = nn.LayerNorm(hidden, dtype=dt)
            self.mlp = TinyMLP()

        def forward(self, hidden_states, attention_mask=None, position_ids=None):
            del position_ids
            x = self.norm1(hidden_states)
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(hidden)
            if attention_mask is not None:
                scores = scores + attention_mask
            attn = torch.softmax(scores, dim=-1).to(v.dtype)
            h = hidden_states + self.o_proj(torch.matmul(attn, v))
            h = h + self.mlp(self.norm2(h))
            return (h,)

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, hidden, dtype=dt)
            self.layers = nn.ModuleList([TinyLayer() for _ in range(n_layers)])
            self.norm = nn.LayerNorm(hidden, dtype=dt)

        def _make_causal_mask(self, seq_len: int, attention_mask, device):
            causal = torch.triu(torch.full((seq_len, seq_len), -1e4, device=device), diagonal=1)
            mask = causal.unsqueeze(0)
            if attention_mask is not None:
                # Left-padding mask: mask out padded keys for valid queries
                key_pad = (1.0 - attention_mask.float()).unsqueeze(1) * (-1e4)
                mask = mask + key_pad
            return mask

        def forward(self, input_ids, attention_mask=None, position_ids=None):
            h = self.embed_tokens(input_ids)
            causal_mask = self._make_causal_mask(input_ids.shape[1], attention_mask, input_ids.device)
            for layer in self.layers:
                h = layer(h, attention_mask=causal_mask, position_ids=position_ids)[0]
            return self.norm(h)

    class TinyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyBackbone()
            self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=dt)

        def forward(self, input_ids, attention_mask=None, position_ids=None, logits_to_keep=0, use_cache=False):
            del use_cache
            h = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
            if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                h = h[:, -logits_to_keep:, :]
            return SimpleNamespace(logits=self.lm_head(h))

    model = TinyCausalLM().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class TestEndToEndCPU(unittest.TestCase):
    def _require_torch(self):
        try:
            import torch
            return torch
        except ImportError:
            self.skipTest("torch not installed in this CPU environment")

    def test_tail_cache_matches_full_forward_logits_and_grads(self) -> None:
        torch = self._require_torch()
        from weight_island.island import PrecisionIsland
        from weight_island.tail_cache import TailCacheRunner

        tok = _TinyTokenizer()
        model = _build_tiny_lm(dtype=torch.float32, seed=7)
        island = PrecisionIsland(model, tok, device="cpu", dtype=torch.float32, island_layers=(1,), quantized=False)

        ids = torch.tensor([[0, 0, 65, 66, 67, 68], [70, 71, 72, 73, 74, 75]], dtype=torch.long)
        mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        pos_ids = (mask.cumsum(-1) - 1).clamp_min(0)
        keep = 3

        runner = TailCacheRunner.build(island, layer_idx=1, input_ids=ids, attention_mask=mask, micro_batch=2)
        self.assertIsNotNone(runner)

        mod = island.target_module(1)
        delta_full = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
        delta_tail = torch.nn.Parameter(delta_full.detach().clone())

        # Full forward + backward
        h1 = mod.register_forward_hook(lambda _m, _i, out: out + delta_full.view(1, 1, -1))
        try:
            logits_full = model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, logits_to_keep=keep).logits.float()
            logits_full.square().mean().backward()
        finally:
            h1.remove()

        # TailCache forward + backward
        h2 = mod.register_forward_hook(lambda _m, _i, out: out + delta_tail.view(1, 1, -1))
        try:
            logits_tail = runner.forward_logits(0, keep=keep)
            logits_tail.square().mean().backward()
        finally:
            h2.remove()

        self.assertLess(float((logits_full - logits_tail).detach().abs().max()), 1e-5)
        self.assertLess(float((delta_full.grad - delta_tail.grad).detach().abs().max()), 1e-5)

    def test_streaming_covariance_exactness_and_disk_cache(self) -> None:
        torch = self._require_torch()
        from weight_island.island import PrecisionIsland
        from weight_island.rome_memit import estimate_covariance
        from weight_island.tail_cache import _StopForward

        tok = _TinyTokenizer()
        model = _build_tiny_lm(dtype=torch.float32, seed=11)
        island = PrecisionIsland(model, tok, device="cpu", dtype=torch.float32, island_layers=(1,), quantized=False)

        corpus = [
            "Alpha beta gamma delta epsilon.",
            "The quick brown fox jumps over the lazy dog.",
            "Streaming covariance keeps memory bounded.",
        ]

        # Ground-truth manual capture of first 30 tokens
        captured = []

        def _grab(_m, inp, _o):
            captured.append(inp[0].detach().reshape(-1, 32).double().cpu())
            raise _StopForward()

        hook = island.target_module(1).register_forward_hook(_grab)
        try:
            with torch.no_grad():
                for sent in corpus:
                    try:
                        model(input_ids=tok(sent).input_ids, logits_to_keep=1, use_cache=False)
                    except _StopForward:
                        pass
        finally:
            hook.remove()
        x_ref = torch.cat(captured, dim=0)[:30]
        c_ref = (x_ref.T @ x_ref) / 30.0

        with tempfile.TemporaryDirectory() as td:
            cov1 = estimate_covariance(
                island, layer_idx=1, corpus=corpus, max_tokens=30, flush_tokens=7, cache_dir=td
            )
            self.assertEqual(cov1.n_tokens, 30)
            self.assertFalse(cov1.cache_hit)

            # Verify solve_inv matches exact (c_ref + lam I)^{-1}
            probe = torch.randn(32, dtype=torch.float64)
            exact = torch.linalg.solve(c_ref + cov1.lam * torch.eye(32, dtype=torch.float64), probe)
            self.assertLess(float((cov1.solve_inv(probe) - exact).abs().max()), 1e-10)

            # Second call with same corpus hits safetensors disk cache even with a different max_cond
            cov2 = estimate_covariance(
                island, layer_idx=1, corpus=corpus, max_tokens=30, max_cond=500.0, cache_dir=td
            )
            self.assertTrue(cov2.cache_hit)
            self.assertEqual(cov2.n_tokens, 30)
            exact2 = torch.linalg.solve(c_ref + cov2.lam * torch.eye(32, dtype=torch.float64), probe)
            # Disk cache stores C in float32, so tolerance is 1e-5
            self.assertLess(float((cov2.solve_inv(probe) - exact2).abs().max()), 1e-5)

    def test_island_rome_memit_and_anchor_weld_end_to_end(self) -> None:
        torch = self._require_torch()
        from weight_island.anchor_weld import AnchorWeld
        from weight_island.island import PrecisionIsland
        from weight_island.rome_memit import EditSpec, IslandMEMIT, IslandROME

        tok = _TinyTokenizer()
        model = _build_tiny_lm(n_layers=4, dtype=torch.bfloat16, seed=19)
        island = PrecisionIsland(model, tok, device="cpu", dtype=torch.bfloat16, island_layers=(1, 2), quantized=False)

        corpus = [
            "Water freezes at zero degrees.",
            "The bridge crosses the calm river.",
            "Leaves fall across the stone path.",
        ]
        spec1 = EditSpec(
            subject="Paris",
            prompt="Paris is located in",
            old_target="France",
            new_target="Italy",
            paraphrases=("The city of Paris is in",),
            locality_prompt="Berlin is located in",
            locality_target="Germany",
        )
        spec2 = EditSpec(
            subject="Tokyo",
            prompt="Tokyo is located in",
            old_target="Japan",
            new_target="Spain",
            paraphrases=("The city of Tokyo is in",),
            locality_prompt="Rome is located in",
            locality_target="Italy",
        )

        # 1. Single-layer IslandROME + lossless safetensors patch round-trip
        rome = IslandROME(island, layer_idx=1, cov_corpus=corpus)
        r_info = rome.edit(spec1, steps=4, use_tail_cache=True)
        self.assertTrue(r_info["tail_cache"])
        self.assertGreater(r_info["rel_norm_pct"], 0.0)
        w_after_rome = island.target_module(1).weight.detach().clone()

        with tempfile.TemporaryDirectory() as td:
            patch_path = Path(td) / "rome.safetensors"
            island.save_patch(patch_path, layer_indices=(1,), metadata={"algo": "rome"})
            island.reset_all_islands()
            self.assertEqual(float(island.current_delta(1).abs().max()), 0.0)
            island.load_patch(patch_path)
            self.assertTrue(torch.equal(island.target_module(1).weight.detach(), w_after_rome))

        # 2. Multi-island IslandMEMIT across layers (1, 2)
        memit = IslandMEMIT(island, edit_layers=(1, 2), mom2_weight=1.0, cov_corpus=corpus)
        m_info = memit.edit_batch([spec1, spec2], steps=4, use_tail_cache=True)
        self.assertTrue(m_info["tail_cache"])
        self.assertEqual(m_info["edit_layers"], [1, 2])
        self.assertGreater(m_info["layer_rel_norm_pct"][1], 0.0)
        self.assertGreater(m_info["layer_rel_norm_pct"][2], 0.0)
        island.reset_all_islands()

        # 3. AnchorWeld full-sentence weld + safetensors cache round-trip
        with tempfile.TemporaryDirectory() as td:
            weld = AnchorWeld(island, layer_idx=1, cache_dir=td)
            res = weld.weld_sentences(
                memory={"Alice": "Alice repaired the lantern.", "Bob": "Bob baked warm bread."},
                key_templates=("Tell me about {}:", "Who is {}?"),
                val_templates=("About {}: ",),
                neutral_sentences=corpus,
                steps=4,
                micro_batch=2,
                use_tail_cache=True,
                verbose=False,
            )
            self.assertTrue(res.metrics["tail_cache"])
            self.assertGreater(res.metrics["rel_norm_pct"], 0.0)
            w_after_weld = island.target_module(1).weight.detach().clone()

            cpath = weld.cache_key("tiny-test")
            assert cpath is not None
            weld.save_cache(cpath, res, extra={"gate": 0.5})
            island.reset_layer(1)
            loaded = weld.load_cache(cpath)
            self.assertIsNotNone(loaded)
            res2, extra2 = loaded
            self.assertEqual(extra2["gate"], 0.5)
            self.assertEqual(res2.entities, res.entities)
            self.assertTrue(torch.equal(island.target_module(1).weight.detach(), w_after_weld))


if __name__ == "__main__":
    unittest.main()
