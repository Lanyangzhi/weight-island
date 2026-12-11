"""AnchorWeld: multi-template ridge-regression keys + prefix-cached tail-only V solver.

Core algorithm:
1. **Key construction (no-grad with early-stop)**: Capture ``mlp.down_proj`` input
   activations at the entity's final token across diverse prompt templates, plus
   negative/neutral tokens. Aborts forward execution immediately after ``layer_idx``
   (~2.1x faster key capture, bit-for-bit identical). Solves a regularized ridge system
   in float64 so ``a_entity @ K ≈ e_i`` while ``a_negative @ K ≈ 0``.
2. **Value optimization (prefix-cached tail-only backward)**: Because layers
   ``0..layer_idx-1`` are frozen and strictly precede the edit hook, their output
   ``h_in`` (and per-layer mask/RoPE kwargs) are captured once per micro-batch under
   ``torch.no_grad()``. During the Adam loop, only layers ``layer_idx..end``, final
   ``norm``, and ``lm_head`` on the last ``keep`` tokens execute — yielding ~5.7x total
   speedup and ~1.9 GiB lower peak VRAM on 4B sentence welding with 0.000e+00 diff.
3. **Commit**: Fold ``V.T @ K.T`` directly into the ``bf16`` island matrix so inference
   has zero runtime hook overhead.
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F

from .island import PrecisionIsland
from .tail_cache import TailCacheRunner, _StopForward


def find_entity_token_pos(tokenizer, prompt: str, entity: str) -> int:
    """Return the token index of the last token belonging to ``entity`` inside ``prompt``."""
    idx = prompt.rfind(entity)
    if idx < 0:
        return len(tokenizer.encode(prompt, add_special_tokens=False)) - 1
    prefix = prompt[: idx + len(entity)]
    return len(tokenizer.encode(prefix, add_special_tokens=False)) - 1


def pack_sentence_batch(
    tokenizer,
    pairs: Sequence[tuple[str, str]],
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build a left-padded teacher-forcing batch computing CE loss only over target sentence tokens.

    Returns:
        ``(input_ids, attention_mask, labels, logits_to_keep)`` where ``labels`` has shape
        ``[B, logits_to_keep]`` aligned with ``model(..., logits_to_keep=logits_to_keep).logits``.
    """
    eos = tokenizer.eos_token_id
    if eos is None:
        eos = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    encoded: list[tuple[list[int], list[int]]] = []
    max_len = 0
    max_target = 0
    for prefix, target in pairs:
        p_ids = tokenizer.encode(prefix, add_special_tokens=False)
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        if not t_ids:
            continue
        full = p_ids + t_ids
        encoded.append((full, t_ids))
        max_len = max(max_len, len(full))
        max_target = max(max_target, len(t_ids))

    if not encoded:
        raise ValueError("No valid (prefix, target) pairs to pack.")

    keep = max_target + 1
    ids_rows: list[list[int]] = []
    mask_rows: list[list[int]] = []
    lbl_rows: list[list[int]] = []
    for full, t_ids in encoded:
        pad = max_len - len(full)
        ids_rows.append([eos] * pad + full)
        mask_rows.append([0] * pad + [1] * len(full))
        lbl = [-100] * keep
        t_len = len(t_ids)
        start = keep - t_len - 1
        for j, tid in enumerate(t_ids):
            lbl[start + j] = tid
        lbl_rows.append(lbl)

    return (
        torch.tensor(ids_rows, dtype=torch.long, device=device),
        torch.tensor(mask_rows, dtype=torch.long, device=device),
        torch.tensor(lbl_rows, dtype=torch.long, device=device),
        keep,
    )


@dataclass
class WeldResult:
    """Artifacts and diagnostics returned by an AnchorWeld write operation."""

    entities: list[str]
    keys: torch.Tensor
    values: dict[str, torch.Tensor]
    delta_w: torch.Tensor
    metrics: dict


class AnchorWeld:
    """Single-layer associative writer operating on a :class:`PrecisionIsland`."""

    def __init__(
        self,
        island: PrecisionIsland,
        layer_idx: int | None = None,
        reg: float = 0.05,
        neg_weight: int = 2,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.island = island
        self.layer_idx = island.default_layer if layer_idx is None else layer_idx
        self.reg = reg
        self.neg_weight = neg_weight
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

    def capture_positions(self, samples: Sequence[dict], early_stop: bool = True) -> torch.Tensor:
        """Capture ``down_proj`` input vectors at specified token indices (no-grad, early-stop)."""
        mod = self.island.target_module(self.layer_idx)
        acts: list[torch.Tensor] = []
        state: dict = {}

        def grab(_m, inp, _out):
            state["vec"] = inp[0].detach()[0, state["pos"]].float().cpu()
            if early_stop:
                raise _StopForward()

        hook = mod.register_forward_hook(grab)
        try:
            with torch.no_grad():
                for s in samples:
                    state["pos"] = s["pos"]
                    tk = self.island.tok(s["prompt"], return_tensors="pt", add_special_tokens=False)
                    try:
                        self.island.model(**tk.to(self.island.device), logits_to_keep=1, use_cache=False)
                    except _StopForward:
                        pass
                    acts.append(state["vec"])
        finally:
            hook.remove()
        return torch.stack(acts, dim=0)

    def capture_neutral_subspace(self, neutral_sentences: Sequence[str], early_stop: bool = True) -> torch.Tensor | None:
        """Compute an orthonormal QR basis ``Q`` for neutral-corpus ``down_proj`` inputs."""
        if not neutral_sentences:
            return None
        mod = self.island.target_module(self.layer_idx)
        buf: list[torch.Tensor] = []

        def grab(_m, inp, _out):
            buf.append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
            if early_stop:
                raise _StopForward()

        hook = mod.register_forward_hook(grab)
        try:
            with torch.no_grad():
                for sent in neutral_sentences:
                    ids = self.island.tok(sent, return_tensors="pt", add_special_tokens=False).input_ids
                    try:
                        self.island.model(input_ids=ids.to(self.island.device), logits_to_keep=1, use_cache=False)
                    except _StopForward:
                        pass
        finally:
            hook.remove()
        if not buf:
            return None
        mat = torch.cat(buf, dim=0).double()
        q, _ = torch.linalg.qr(mat.T, mode="reduced")
        return q

    def solve_ridge_keys(
        self,
        acts: torch.Tensor,
        samples: Sequence[dict],
        num_entities: int,
        reg: float | None = None,
        neg_weight: int | None = None,
    ) -> torch.Tensor:
        """Solve normalized ridge regression ``K`` mapping positive anchors to one-hot slots."""
        reg_val = self.reg if reg is None else reg
        w_neg = self.neg_weight if neg_weight is None else neg_weight

        acts64 = acts.double()
        sample_list = list(samples)
        if w_neg and w_neg > 1:
            neg_idx = [i for i, s in enumerate(sample_list) if s["ei"] < 0]
            if neg_idx:
                rep = int(w_neg) - 1
                acts64 = torch.cat([acts64, acts64[neg_idx].repeat(rep, 1)], dim=0)
                sample_list = sample_list + [sample_list[i] for i in neg_idx for _ in range(rep)]

        targets = torch.zeros(len(sample_list), num_entities, dtype=torch.double)
        for i, s in enumerate(sample_list):
            if s["ei"] >= 0:
                targets[i, s["ei"]] = 1.0

        norms = acts64.norm(dim=1, keepdim=True).clamp_min(1e-6)
        z = acts64 / norms
        gram = z @ z.T + reg_val * torch.eye(len(z), dtype=z.dtype)
        keys = z.T @ torch.linalg.solve(gram, targets / norms)
        return keys.float().to(self.island.device)

    @staticmethod
    def orthogonalize_keys(
        keys: torch.Tensor,
        q_neutral: torch.Tensor,
        pos_acts_by_entity: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Project out neutral subspace ``q_neutral`` and rescale columns to preserve self-response."""
        k64 = keys.detach().double().cpu()
        k_orth = k64 - q_neutral @ (q_neutral.T @ k64)
        gains: list[float] = []
        for c, ent_acts in enumerate(pos_acts_by_entity):
            mean_act = ent_acts.double().mean(dim=0)
            orig_resp = float(mean_act @ k64[:, c])
            orth_resp = float(mean_act @ k_orth[:, c])
            gains.append(orig_resp / orth_resp if abs(orth_resp) > 1e-9 else 1.0)
        gain_vec = torch.tensor(gains, dtype=torch.float32, device=keys.device).view(1, -1)
        return k_orth.float().to(keys.device) * gain_vec

    def build_key_samples(
        self,
        entities: Sequence[str],
        key_templates: Sequence[str],
        generic_negatives: Sequence[str] = (),
        neutral_sentences: Sequence[str] = (),
        n_neutral_positions: int = 120,
        seed: int = 7,
    ) -> list[dict]:
        """Construct positive entity anchor probes plus negative/neutral background probes."""
        tok = self.island.tok
        samples: list[dict] = []
        for idx, ent in enumerate(entities):
            for tpl in key_templates:
                prompt = tpl.format(ent)
                samples.append(
                    {"entity": ent, "ei": idx, "prompt": prompt, "pos": find_entity_token_pos(tok, prompt, ent), "tag": "pos"}
                )
        for neg in generic_negatives:
            for tpl in key_templates:
                prompt = tpl.format(neg)
                samples.append(
                    {"entity": neg, "ei": -1, "prompt": prompt, "pos": find_entity_token_pos(tok, prompt, neg), "tag": "neg"}
                )
        if neutral_sentences and n_neutral_positions > 0:
            rng = random.Random(seed)
            per_sent = max(1, n_neutral_positions // len(neutral_sentences))
            for sent in neutral_sentences:
                ids = tok.encode(sent, add_special_tokens=False)
                cand = list(range(1, len(ids)))
                rng.shuffle(cand)
                for pos in cand[:per_sent]:
                    samples.append({"entity": "<neutral>", "ei": -1, "prompt": sent, "pos": pos, "tag": "neutral"})
        return samples

    def weld_sentences(
        self,
        memory: Mapping[str, str],
        key_templates: Sequence[str],
        val_templates: Sequence[str],
        generic_negatives: Sequence[str] = (),
        neutral_sentences: Sequence[str] = (),
        steps: int = 22,
        micro_batch: int = 2,
        lr: float = 0.04,
        target_loss: float = 0.35,
        warm_values: Mapping[str, torch.Tensor] | None = None,
        reset_first: bool = True,
        use_tail_cache: bool = True,
        verbose: bool = True,
    ) -> WeldResult:
        """Write arbitrary short natural-language sentences mapped to entities into the island layer."""
        t0 = time.time()
        if reset_first:
            self.island.reset_layer(self.layer_idx)

        mod = self.island.target_module(self.layer_idx)
        w0 = mod.weight.detach().float().cpu().clone()
        entities = list(memory.keys())

        k_samples = self.build_key_samples(
            entities=entities,
            key_templates=key_templates,
            generic_negatives=generic_negatives,
            neutral_sentences=neutral_sentences,
        )
        acts = self.capture_positions(k_samples, early_stop=True)
        keys = self.solve_ridge_keys(acts, k_samples, len(entities))
        t_key = time.time() - t0

        v_init = torch.zeros(len(entities), mod.out_features, device=self.island.device, dtype=torch.float32)
        warm_hits = 0
        if warm_values:
            for i, ent in enumerate(entities):
                if ent in warm_values and warm_values[ent].shape == v_init[i].shape:
                    v_init[i].copy_(warm_values[ent].to(self.island.device))
                    warm_hits += 1
        values = torch.nn.Parameter(v_init)

        pairs = [(tpl.format(ent), memory[ent]) for ent in entities for tpl in val_templates]
        ids, mask, labels, keep = pack_sentence_batch(self.island.tok, pairs, device=self.island.device)

        t_prefix0 = time.time()
        tail_runner = TailCacheRunner.build(self.island, self.layer_idx, ids, mask, micro_batch) if use_tail_cache else None
        t_prefix = round(time.time() - t_prefix0, 2) if tail_runner is not None else 0.0
        mode_tag = f"tail-cache ({t_prefix}s)" if tail_runner is not None else "full-forward"

        if verbose:
            warm_note = f", warm-started {warm_hits}/{len(entities)}" if warm_hits else ""
            print(
                f"[AnchorWeld] keys {t_key:.1f}s | {mode_tag} | fitting {len(pairs)} samples"
                f"{warm_note}, max {steps} steps, target_loss={target_loss}",
                flush=True,
            )

        def apply_hook(_m, inp, out):
            return (out + (inp[0].float() @ keys) @ values).to(out.dtype)

        opt = torch.optim.Adam([values], lr=lr)
        hook = mod.register_forward_hook(apply_hook)
        avg_loss = 99.0
        step_idx = 0
        try:
            n_total = len(ids)
            mb = max(1, micro_batch)
            n_chunks = (n_total + mb - 1) // mb
            for step_idx in range(steps):
                opt.zero_grad(set_to_none=True)
                tot_loss = 0.0
                for chunk_i, s0 in enumerate(range(0, n_total, mb)):
                    sl = slice(s0, min(s0 + mb, n_total))
                    if tail_runner is not None:
                        logits = tail_runner.forward_logits(chunk_i, keep=keep)
                    else:
                        pos_ids = (mask[sl].cumsum(-1) - 1).clamp_min(0)
                        out = self.island.model(
                            input_ids=ids[sl],
                            attention_mask=mask[sl],
                            position_ids=pos_ids,
                            logits_to_keep=keep,
                            use_cache=False,
                        )
                        logits = out.logits.float()
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        labels[sl].reshape(-1),
                        ignore_index=-100,
                    )
                    (loss / n_chunks).backward()
                    tot_loss += float(loss.detach()) / n_chunks
                avg_loss = tot_loss
                opt.step()
                if verbose:
                    print(
                        f"    step {step_idx + 1:>2}/{steps} | loss {avg_loss:.4f} | {time.time() - t0:.1f}s",
                        flush=True,
                    )
                if avg_loss <= target_loss:
                    break
        finally:
            hook.remove()

        v_cpu = {ent: values.detach()[i].float().cpu().clone() for i, ent in enumerate(entities)}
        with torch.no_grad():
            mod.weight.copy_((mod.weight.float() + values.detach().T @ keys.T).to(mod.weight.dtype))
        w1 = mod.weight.detach().float().cpu()
        delta_w = w1 - w0
        metrics = {
            "seconds": round(time.time() - t0, 1),
            "key_seconds": round(t_key, 1),
            "prefix_seconds": t_prefix,
            "tail_cache": tail_runner is not None,
            "loss": round(avg_loss, 4),
            "updates": step_idx + 1,
            "rel_norm_pct": round(float(delta_w.norm() / w0.norm().clamp_min(1e-8) * 100.0), 2),
            "n_entities": len(entities),
            "layer_idx": self.layer_idx,
        }
        return WeldResult(
            entities=entities,
            keys=keys.detach().cpu(),
            values=v_cpu,
            delta_w=delta_w.to(torch.bfloat16),
            metrics=metrics,
        )

    def weld_binary_labels(
        self,
        outcomes: Mapping[str, str],
        label_pair: tuple[str, str],
        templates: Sequence[str],
        anchor_suffix: str,
        control_prompts: Sequence[str] = (),
        neutral_sentences: Sequence[str] = (),
        steps: int = 10,
        micro_batch: int = 8,
        lr: float = 0.025,
        target_margin: float = 4.0,
        reg: float = 0.003,
        reset_first: bool = True,
        use_tail_cache: bool = True,
    ) -> WeldResult:
        """Write binary class attributes for entities (used in capacity and scaling benchmarks)."""
        t0 = time.time()
        if reset_first:
            self.island.reset_layer(self.layer_idx)

        mod = self.island.target_module(self.layer_idx)
        w0 = mod.weight.detach().float().cpu().clone()
        entities = list(outcomes.keys())
        examples = [(tpl.format(ent), ent) for tpl in templates for ent in entities]

        acts: list[torch.Tensor] = []
        tgts: list[torch.Tensor] = []
        anchor_positions: list[int | None] = []

        def grab(_m, inp, _out):
            acts.append(inp[0].detach()[0].float().cpu())
            raise _StopForward()

        hook = mod.register_forward_hook(grab)
        try:
            with torch.no_grad():
                for prompt, ent in examples + [(c, None) for c in control_prompts]:
                    tk = self.island.tok(prompt, return_tensors="pt", add_special_tokens=False)
                    tgt = torch.zeros(tk.input_ids.shape[1], len(entities))
                    if ent is not None:
                        pos = find_entity_token_pos(self.island.tok, prompt, anchor_suffix)
                        tgt[pos, entities.index(ent)] = 1.0
                        anchor_positions.append(pos)
                    else:
                        anchor_positions.append(None)
                    tgts.append(tgt)
                    try:
                        self.island.model(**tk.to(self.island.device), logits_to_keep=1, use_cache=False)
                    except _StopForward:
                        pass
        finally:
            hook.remove()

        x = torch.cat(acts, dim=0).double()
        y = torch.cat(tgts, dim=0).double()
        nz = x.norm(dim=1, keepdim=True).clamp_min(1e-6)
        z = x / nz
        keys = (z.T @ torch.linalg.solve(z @ z.T + reg * torch.eye(len(z), dtype=z.dtype), y / nz)).float().to(self.island.device)

        q_neutral = self.capture_neutral_subspace(neutral_sentences, early_stop=True)
        if q_neutral is not None:
            rows_by_ent: list[list[torch.Tensor]] = [[] for _ in entities]
            for i, (_p, ent) in enumerate(examples):
                pos = anchor_positions[i]
                if pos is not None:
                    rows_by_ent[entities.index(ent)].append(acts[i][pos])
            keys = self.orthogonalize_keys(
                keys,
                q_neutral,
                [torch.stack(r, dim=0) for r in rows_by_ent],
            )

        values = torch.nn.Parameter(torch.zeros(len(entities), mod.out_features, device=self.island.device))

        def apply_hook(_m, inp, out):
            return out + (inp[0].float() @ keys @ values).to(out.dtype)

        seqs = [self.island.tok.encode(p, add_special_tokens=False) for p, _ in examples]
        max_len = max(len(s) for s in seqs)
        eos = self.island.tok.eos_token_id or 0
        ids = torch.tensor([[eos] * (max_len - len(s)) + s for s in seqs], device=self.island.device)
        mask = torch.tensor([[0] * (max_len - len(s)) + [1] * len(s) for s in seqs], device=self.island.device)
        pids = torch.tensor(
            [
                [self.island.tok.encode(p + " " + lbl, add_special_tokens=False)[-1] for lbl in label_pair]
                for p, _ in examples
            ],
            device=self.island.device,
        )
        labs = torch.tensor([label_pair.index(outcomes[ent]) for _, ent in examples], device=self.island.device)

        tail_runner = TailCacheRunner.build(self.island, self.layer_idx, ids, mask, micro_batch) if use_tail_cache else None

        opt = torch.optim.Adam([values], lr=lr)
        hook = mod.register_forward_hook(apply_hook)
        min_margin = 0.0
        try:
            n_total = len(ids)
            mb = max(1, micro_batch)
            n_chunks = (n_total + mb - 1) // mb
            for _step in range(steps):
                opt.zero_grad(set_to_none=True)
                min_margin = 1e9
                for chunk_i, s0 in enumerate(range(0, n_total, mb)):
                    sl = slice(s0, min(s0 + mb, n_total))
                    if tail_runner is not None:
                        logits = tail_runner.forward_logits(chunk_i, keep=1)
                        scores = logits[:, -1].gather(1, pids[sl])
                    else:
                        pos_ids = (mask[sl].cumsum(-1) - 1).clamp_min(0)
                        out = self.island.model(
                            input_ids=ids[sl],
                            attention_mask=mask[sl],
                            position_ids=pos_ids,
                            logits_to_keep=1,
                            use_cache=False,
                        )
                        scores = out.logits[:, -1].float().gather(1, pids[sl])
                    m = (scores.gather(1, labs[sl, None]) - scores.gather(1, 1 - labs[sl, None])).min().item()
                    min_margin = min(min_margin, m)
                    F.cross_entropy(scores, labs[sl]).div(n_chunks).backward()
                if min_margin >= target_margin:
                    break
                opt.step()
        finally:
            hook.remove()

        with torch.no_grad():
            mod.weight.copy_((mod.weight.float() + values.detach().T @ keys.T).to(mod.weight.dtype))
        w1 = mod.weight.detach().float().cpu()
        delta_w = w1 - w0
        sv = torch.linalg.svdvals(delta_w)
        metrics = {
            "seconds": round(time.time() - t0, 1),
            "tail_cache": tail_runner is not None,
            "min_margin": round(min_margin, 3),
            "rel_norm_pct": round(float(delta_w.norm() / w0.norm().clamp_min(1e-8) * 100.0), 2),
            "rank": int((sv > sv[0] * 1e-3).sum()) if sv.numel() and sv[0] > 0 else 0,
            "n_examples": len(examples),
            "layer_idx": self.layer_idx,
        }
        v_cpu = {ent: values.detach()[i].float().cpu().clone() for i, ent in enumerate(entities)}
        return WeldResult(
            entities=entities,
            keys=keys.detach().cpu(),
            values=v_cpu,
            delta_w=delta_w.to(torch.bfloat16),
            metrics=metrics,
        )

    def cache_key(self, payload: object) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha1(repr((payload, self.layer_idx, self.reg, self.neg_weight)).encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{digest}.safetensors"

    def save_cache(self, path: Path, result: WeldResult, extra: dict | None = None) -> None:
        import json
        from . import safetensors_io

        tensors: dict[str, torch.Tensor] = {
            "keys": result.keys.detach().cpu().float(),
            "edited_weight": self.island.target_module(self.layer_idx).weight.detach().cpu().to(self.island.dtype),
        }
        if result.entities:
            v_stack = torch.stack([result.values[e].detach().cpu().float() for e in result.entities], dim=0)
            tensors["values"] = v_stack
        meta = {
            "format": "weight_island_weld_cache_v2",
            "layer_idx": str(self.layer_idx),
            "base_hash": self.island.base_weight_hash(self.layer_idx),
            "entities": json.dumps(result.entities, ensure_ascii=False),
            "metrics": json.dumps(result.metrics, ensure_ascii=False),
            "extra": json.dumps(extra or {}, ensure_ascii=False),
        }
        safetensors_io.write_safetensors(path, tensors, metadata=meta)

    def load_cache(self, path: Path) -> tuple[WeldResult, dict] | None:
        import json
        from . import safetensors_io

        if not path.exists():
            return None
        tensors, meta = safetensors_io.read_all_tensors(path)
        if meta.get("format") != "weight_island_weld_cache_v2":
            return None
        if meta.get("base_hash") and meta["base_hash"] != self.island.base_weight_hash(self.layer_idx):
            return None

        entities = json.loads(meta["entities"])
        metrics = json.loads(meta["metrics"])
        extra = json.loads(meta.get("extra", "{}"))
        edited_w = tensors["edited_weight"]
        mod = self.island.target_module(self.layer_idx)
        with torch.no_grad():
            mod.weight.copy_(edited_w.to(device=mod.weight.device, dtype=mod.weight.dtype))
        delta_w = self.island.current_delta(self.layer_idx)
        v_map = {}
        if "values" in tensors:
            v_stack = tensors["values"]
            v_map = {e: v_stack[i].clone() for i, e in enumerate(entities)}
        res = WeldResult(
            entities=entities,
            keys=tensors["keys"],
            values=v_map,
            delta_w=delta_w,
            metrics=metrics,
        )
        return res, extra
