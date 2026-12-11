"""GlobalPriorShift: rank-1 category-level prior/disposition shift with zero backprop.

Applies a single rank-1 update ``dW = (beta * score) * outer(v_dir, k_category)`` to the
editable island layer so that unseen entities sharing a category anchor (e.g., an NPC's
general disposition toward unfamiliar merchants or factions) shift smoothly without
requiring system-prompt tokens or backward passes.

Typical workflow:
1. Extract a category key ``k_category`` by averaging ``down_proj`` activations at the
   shared category anchor across generic prompts, then projecting out the neutral corpus
   QR subspace so unrelated text is unaffected.
2. Construct ``v_dir = normalize(E[neg_token] - E[pos_token])`` directly from pre-read
   ``lm_head`` / ``embed_tokens`` rows (zero backward memory).
3. Auto-calibrate ``beta`` under a strict perplexity guard (default ``<= 2%`` drift).
4. Optional composition: apply ``W_start = W_base + dW_prior`` first, then stack specific
   entity overrides on top via :class:`AnchorWeld` so specific exceptions override the
   global prior cleanly.
"""
from __future__ import annotations

from typing import Sequence

import torch

from .anchor_weld import AnchorWeld, find_entity_token_pos
from .island import PrecisionIsland, read_vocab_rows


class GlobalPriorShift:
    """Rank-1 category-level prior shifter operating on a :class:`PrecisionIsland`."""

    def __init__(
        self,
        island: PrecisionIsland,
        k_category: torch.Tensor,
        v_direction: torch.Tensor,
        layer_idx: int | None = None,
        beta: float = 1.0,
    ) -> None:
        self.island = island
        self.layer_idx = island.default_layer if layer_idx is None else layer_idx
        self.k_category = k_category.detach().float().cpu()
        self.v_direction = v_direction.detach().float().cpu()
        self.beta = float(beta)

    @classmethod
    def fit(
        cls,
        island: PrecisionIsland,
        category_prompts: Sequence[str],
        anchor_text: str,
        positive_token: str,
        negative_token: str,
        neutral_sentences: Sequence[str] = (),
        layer_idx: int | None = None,
    ) -> "GlobalPriorShift":
        """Build ``k_category`` and zero-backward ``v_direction`` for a target category."""
        idx = island.default_layer if layer_idx is None else layer_idx
        welder = AnchorWeld(island, layer_idx=idx)

        samples = [
            {
                "prompt": p,
                "pos": find_entity_token_pos(island.tok, p, anchor_text),
            }
            for p in category_prompts
        ]
        acts = welder.capture_positions(samples).double()
        normed = acts / acts.norm(dim=1, keepdim=True).clamp_min(1e-6)
        k = normed.mean(dim=0)

        q_neutral = welder.capture_neutral_subspace(neutral_sentences)
        if q_neutral is not None:
            k = k - q_neutral @ (q_neutral.T @ k)
        k = (k / k.norm().clamp_min(1e-6)).float()

        if island.model_dir is None:
            raise ValueError("island.model_dir must be set to read vocabulary rows safely")
        p_tok = positive_token if positive_token.startswith(" ") else " " + positive_token
        n_tok = negative_token if negative_token.startswith(" ") else " " + negative_token
        rows = read_vocab_rows(island.model_dir, island.tok, (p_tok, n_tok))
        v = (rows[n_tok] - rows[p_tok]).float()
        v = v / v.norm().clamp_min(1e-6)

        return cls(island=island, k_category=k, v_direction=v, layer_idx=idx, beta=1.0)

    def build_delta(self, score: float, beta: float | None = None) -> torch.Tensor:
        """Compute rank-1 matrix ``(beta * score) * outer(v_direction, k_category)``."""
        scale = (self.beta if beta is None else float(beta)) * float(score)
        return scale * torch.outer(self.v_direction, self.k_category)

    def apply(self, score: float, beta: float | None = None, reset_first: bool = True) -> float:
        """Apply rank-1 prior shift for ``score`` in ``[-1, +1]`` and return relative norm (%)."""
        delta = self.build_delta(score=score, beta=beta)
        return self.island.apply_delta(delta, layer_idx=self.layer_idx, reset_first=reset_first)

    def calibrate_beta(
        self,
        probe_prompts: Sequence[str],
        options: tuple[str, str],
        ppl_sentences: Sequence[str],
        target_shift_nats: float = 2.0,
        max_ppl_delta_pct: float = 2.0,
    ) -> dict:
        """Calibrate ``beta`` to hit ``target_shift_nats`` while obeying a PPL ceiling."""
        self.island.reset_layer(self.layer_idx)
        ppl_base = self.island.perplexity(ppl_sentences)
        base_margins = [self.island.choose_binary(p, options)["margin"] for p in probe_prompts]
        base_mean = sum(base_margins) / max(1, len(base_margins))

        self.apply(score=+1.0, beta=1.0, reset_first=True)
        unit_margins = [self.island.choose_binary(p, options)["margin"] for p in probe_prompts]
        unit_delta = (sum(unit_margins) / max(1, len(unit_margins))) - base_mean
        beta = (target_shift_nats / abs(unit_delta)) if abs(unit_delta) > 1e-3 else 1.0

        self.apply(score=+1.0, beta=beta, reset_first=True)
        ppl_cur = self.island.perplexity(ppl_sentences)
        ppl_shift = (ppl_cur / ppl_base - 1.0) * 100.0
        while abs(ppl_shift) > max_ppl_delta_pct and beta > 0.05:
            beta *= 0.8
            self.apply(score=+1.0, beta=beta, reset_first=True)
            ppl_cur = self.island.perplexity(ppl_sentences)
            ppl_shift = (ppl_cur / ppl_base - 1.0) * 100.0

        self.beta = round(float(beta), 4)
        self.island.reset_layer(self.layer_idx)
        return {
            "beta": self.beta,
            "unit_delta_nats": round(unit_delta, 4),
            "ppl_base": ppl_base,
            "ppl_at_unit_score": ppl_cur,
            "ppl_delta_pct": round(ppl_shift, 2),
        }
