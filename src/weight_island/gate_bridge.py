"""GateBridge: activation-calibrated entity gate and dialogue recall bridge.

Distinguishes memorized entities from unseen / same-suffix controls by measuring the
peak projection ``max(a_entity @ K)`` at the edited island layer on an unseen probe
template, then conditionally generating the recalled sentence from the edited weights.
"""
from __future__ import annotations

from typing import Sequence

import torch

from .anchor_weld import AnchorWeld, find_entity_token_pos
from .island import PrecisionIsland
from .tail_cache import _StopForward


def detect_entities(text: str, candidates: Sequence[str], alias_tail_len: int = 2) -> list[str]:
    """Match full entity names and optional short tail aliases (e.g. 4-char Chinese titles)."""
    hits: list[str] = []
    for name in candidates:
        if name in text and name not in hits:
            hits.append(name)
    if alias_tail_len > 0:
        for name in candidates:
            if name in hits:
                continue
            if len(name) >= alias_tail_len + 2:
                short = name[-alias_tail_len:]
                if short in text:
                    hits.append(name)
    return hits


class GateBridge:
    """Zero-extra-parameter activation gate sitting over an edited :class:`PrecisionIsland`."""

    def __init__(
        self,
        island: PrecisionIsland,
        keys: torch.Tensor,
        read_template: str,
        layer_idx: int | None = None,
        gate_threshold: float = 0.5,
    ) -> None:
        self.island = island
        self.keys = keys.to(island.device)
        self.read_template = read_template
        self.layer_idx = island.default_layer if layer_idx is None else layer_idx
        self.gate_threshold = float(gate_threshold)

    @classmethod
    def calibrate(
        cls,
        welder: AnchorWeld,
        keys: torch.Tensor,
        entities: Sequence[str],
        controls: Sequence[str],
        read_template: str,
        margin_floor: float = 0.015,
    ) -> tuple["GateBridge", dict]:
        """Auto-calibrate ``gate_threshold`` on an unseen ``read_template``."""
        probe_ents = list(entities) + [c for c in controls if c not in entities]
        samples = []
        for ent in probe_ents:
            prompt = read_template.format(ent)
            samples.append(
                {
                    "entity": ent,
                    "prompt": prompt,
                    "pos": find_entity_token_pos(welder.island.tok, prompt, ent),
                }
            )
        acts = welder.capture_positions(samples).to(welder.island.device)
        keys_dev = keys.to(welder.island.device)
        resp = (acts @ keys_dev).detach().cpu()

        n_ent = len(entities)
        diag = [float(resp[i, i]) for i in range(n_ent)]
        off = [float(resp[i, j]) for i in range(n_ent) for j in range(n_ent) if i != j]
        ctl = [float(resp[n_ent + k].max()) for k in range(len(probe_ents) - n_ent)]

        diag_min = min(diag) if diag else 0.1
        ctl_max = max(ctl) if ctl else 0.02
        gate_val = round(max(ctl_max + margin_floor, 0.5 * (diag_min + ctl_max)), 4)

        stats = {
            "diag_min": round(diag_min, 4),
            "diag_mean": round(sum(diag) / max(1, len(diag)), 4),
            "off_max": round(max(off) if off else 0.0, 4),
            "ctl_max": round(ctl_max, 4),
            "gate": gate_val,
            "per_entity_diag": {entities[i]: round(diag[i], 4) for i in range(n_ent)},
            "per_ctl_max": {probe_ents[n_ent + k]: round(ctl[k], 4) for k in range(len(probe_ents) - n_ent)},
        }
        bridge = cls(
            island=welder.island,
            keys=keys_dev,
            read_template=read_template,
            layer_idx=welder.layer_idx,
            gate_threshold=gate_val,
        )
        return bridge, stats

    def recall(
        self,
        entity: str,
        max_new_tokens: int = 24,
        stop_chars: Sequence[str] = ("。", "\n", "！", "？", "."),
        repetition_penalty: float = 1.08,
    ) -> dict:
        """Probe key response at the island layer and generate a recalled sentence if triggered."""
        prompt = self.read_template.format(entity)
        pos = find_entity_token_pos(self.island.tok, prompt, entity)
        mod = self.island.target_module(self.layer_idx)
        buf: list[torch.Tensor] = []

        def grab(_m, inp, _out):
            if not buf:
                buf.append(inp[0].detach()[0, pos].float())
                raise _StopForward()

        tk = self.island.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.island.device)
        hook = mod.register_forward_hook(grab)
        try:
            with torch.inference_mode():
                try:
                    self.island.model(**tk, logits_to_keep=1, use_cache=False)
                except _StopForward:
                    pass
        finally:
            hook.remove()

        resp = buf[0] @ self.keys
        strength = float(resp.max())
        triggered = strength >= self.gate_threshold

        text = ""
        if triggered:
            with torch.inference_mode():
                out = self.island.model.generate(
                    tk.input_ids,
                    attention_mask=tk.attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=self.island.tok.eos_token_id,
                )
            raw = self.island.tok.decode(out[0, tk.input_ids.shape[1] :], skip_special_tokens=True).strip()
            for sep in stop_chars:
                if sep in raw:
                    raw = raw[: raw.index(sep) + 1]
                    break
            text = raw.strip()

        return {
            "entity": entity,
            "strength": round(strength, 4),
            "gate": self.gate_threshold,
            "triggered": triggered,
            "recalled": text,
        }
