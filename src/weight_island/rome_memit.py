"""IslandROME and IslandMEMIT: classic locate-and-edit algorithms on PrecisionIsland.

Runs standard single-layer ROME (Meng et al., 2022) and multi-layer batch MEMIT
(Meng et al., 2023) natively on top of a 4-bit NF4 frozen backbone + 1..N ``bf16``
``PrecisionIsland`` layers, accelerated by the model-agnostic ``TailCacheRunner``.

Key numerical design choices:
  1. **Woodbury low-rank covariance solver**: Estimates ``C = (1/T) X^T X`` from a
     diverse neutral corpus (~1,500+ tokens via early-stop) and caps the effective
     condition number via eigenvalue-aware ridge regularization ``cond(C + λI) <= max_cond``,
     avoiding 50,000x null-space amplification and reducing inversion cost from
     ``O(d_inter^3)`` to ``O(T^3)``.
  2. **KL essence preservation**: Includes the standard ROME/MEMIT KL divergence term on
     ``"{subject} is a"`` during ``v*`` / ``z*`` optimization to protect locality (LS).
  3. **Tail-Cache acceleration**: Optimizes ``delta`` through ``layers[layer_idx:]`` only.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F

from .anchor_weld import find_entity_token_pos
from .island import PrecisionIsland
from .tail_cache import TailCacheRunner, _StopForward

DEFAULT_PREFIXES: tuple[str, ...] = (
    "",
    "In fact, ",
    "Historically, ",
    "According to records, ",
    "Everyone knows that ",
)

# Diverse neutral English prose (~1,600+ tokens) for well-conditioned covariance C = (1/T) X^T X.
NEUTRAL_COV_CORPUS: tuple[str, ...] = (
    "The baker brushed flour off the wooden counter before sunrise.",
    "Two bicycles were parked beside the brick library near the square.",
    "A narrow stone bridge connects the two hillside villages across the stream.",
    "Water freezes at zero degrees Celsius under standard atmospheric pressure.",
    "The morning commuter train arrived at the central platform three minutes early.",
    "Leaves gradually turn yellow and fall across the park paths in late autumn.",
    "Mathematics and formal logic provide tools for analyzing abstract structures.",
    "She placed the washed ceramic bowls carefully onto the upper kitchen shelf.",
    "Heavy rain tapped steadily against the tall glass windows throughout the evening.",
    "Astronomers use radio telescopes to measure faint signals from distant galaxies.",
    "The carpenter measured the oak planks twice before cutting the mortise joints.",
    "Fresh coffee brewed quietly while the office staff reviewed the weekly schedule.",
    "Migratory birds follow coastal wind currents for thousands of kilometers each spring.",
    "An experienced violinist adjusts bow pressure continuously to shape musical phrasing.",
    "Soil fertility depends on organic matter, mineral balance, and microbial activity.",
    "The ferry crossed the calm harbor under a pale grey sky at dawn.",
    "Engineers inspect suspension cables regularly to detect metal fatigue early.",
    "A small lantern illuminated the damp stone steps leading down to the cellar.",
    "Public archives preserve municipal records, handwritten letters, and old maps.",
    "Ocean tides follow predictable cycles governed by lunar and solar gravitation.",
    "The bookstore clerk arranged newly arrived novels alphabetically by author.",
    "Dry winter air often increases static electricity inside heated indoor rooms.",
    "Botanists catalog alpine wildflowers during brief summer blooms above the treeline.",
    "A well-balanced chef knife makes slicing dense root vegetables much safer.",
    "Commercial aircraft cruise at high altitudes to minimize aerodynamic drag.",
    "The ceramicist glazed six teacups in cobalt blue before loading the kiln.",
    "Modern batteries balance energy density, charging speed, and thermal safety.",
    "Quiet snow blanketed the pine forest and muffled every footstep on the trail.",
    "A clockmaker relies on steady hands and fine brass tweezers to align gears.",
    "Urban planners evaluate transit frequency when designing pedestrian corridors.",
    "The pharmacist checked the dosage label carefully before sealing the paper bag.",
    "Warm ocean currents moderate winter temperatures along western coastal plains.",
    "Students sketched geometric solids in charcoal during the afternoon studio class.",
    "Bees transfer pollen between orchard blossoms while collecting nectar.",
    "A sturdy leather satchel held notebooks, pencils, and a folding brass compass.",
    "Geologists examine sedimentary rock layers to reconstruct ancient climates.",
    "The orchestra tuned silently to a single oboe note before the overture began.",
    "Solar panels convert incident sunlight directly into direct-current electricity.",
    "A stray cat slept peacefully on a warm stack of folded wool blankets.",
    "Clean drinking water systems rely on filtration, disinfection, and pressure control.",
    "The fisherman repaired torn nylon nets on the wooden pier before sunset.",
    "Linguists compare phonetic shifts across neighboring dialects over centuries.",
    "An arched greenhouse protects citrus seedlings from sudden spring frost.",
    "Steel alloys gain toughness through controlled heating and rapid quenching.",
    "The hiker consulted a topographic map at the fork in the gravel path.",
    "Libraries lend reference books, periodicals, and digital media to local residents.",
    "Fermentation transforms simple grain dough into airy bread with crisp crust.",
    "Cloud formations indicate shifting barometric pressure ahead of approaching fronts.",
    "The tailor stitched linen hems evenly using waxed cotton thread.",
    "Acoustic panels reduce echo and improve speech clarity inside lecture halls.",
    "River deltas accumulate fertile silt carried downstream from mountain watersheds.",
    "A mechanical typewriter strikes inked ribbon cleanly against heavy cotton paper.",
    "Vaccines train adaptive immune cells to recognize specific pathogens rapidly.",
    "The gardener pruned overgrown rose bushes back to healthy outward buds.",
    "Maritime navigation historically combined sextant sightings with accurate chronometers.",
    "Glassblowers rotate molten silica continuously to maintain symmetrical walls.",
    "Fiber-optic cables transmit pulses of light across continents with minimal loss.",
    "The archivist wore cotton gloves while turning brittle nineteenth-century pages.",
    "Volcanic ash enriches surrounding farmland with trace minerals over decades.",
    "A gentle breeze rattled the bamboo wind chimes hanging beneath the porch eaves.",
    "Compilers translate high-level source code into optimized machine instructions.",
    "The chemist titrated the clear solution drop by drop until color shifted.",
    "Bridges incorporate expansion joints so concrete decks flex safely with temperature.",
    "Woodpeckers drum against hollow tree trunks to forage and mark territory.",
    "The cobbler resoled worn hiking boots with thick vulcanized rubber treads.",
    "Cryptography relies on mathematical problems that are easy forward and hard to invert.",
    "Clear mountain streams stay cold even during the warmest weeks of July.",
    "The potter centered wet clay smoothly on the spinning stoneware wheel.",
    "Tidal marshes filter coastal runoff and shelter juvenile marine fish.",
    "A pocket notebook helps writers capture fleeting observations during daily walks.",
    "Thermostats regulate indoor heating by comparing ambient temperature to a setpoint.",
    "The weaver threaded indigo warp yarns through the wooden handloom reed.",
    "Seismographs record faint ground vibrations travelling through the Earth's crust.",
    "Olive groves thrive on sunny rocky slopes with well-drained calcareous soil.",
    "The mechanic checked tire pressure and brake pads before the long highway trip.",
    "Microscopes reveal intricate cellular structures invisible to the unaided eye.",
    "A quiet courtyard fountain cooled the shaded stone arcade at midday.",
    "Supply chains coordinate raw materials, factory assembly, and regional distribution.",
    "The meteorologist plotted wind barbs and isobars across the morning weather chart.",
    "Saltwater evaporates in shallow coastal pans to leave coarse crystalline sea salt.",
    "An experienced chess player evaluates pawn structure alongside immediate tactics.",
    "The beekeeper smoked the cedar hive gently before inspecting the honey frames.",
    "Sound waves travel faster through dense solids than through dry air.",
    "A weathered wooden signpost pointed north toward the quiet coastal lighthouse.",
    "Refrigeration slows microbial growth and extends the shelf life of fresh produce.",
    "The illustrator inked fine crosshatching lines to suggest depth and shadow.",
    "Hydroelectric turbines convert stored reservoir head into grid-scale electric power.",
    "Autumn fog lingered over the valley meadows until mid-morning sunlight broke through.",
    "The blacksmith heated iron bars to bright orange before shaping them on the anvil.",
    "Statistical sampling estimates population properties from carefully selected subsets.",
)


@dataclass
class EditSpec:
    """Standard single-fact edit specification with generalization and locality probes."""

    subject: str
    prompt: str
    old_target: str
    new_target: str
    paraphrases: tuple[str, ...] = ()
    locality_prompt: str = ""
    locality_target: str = ""


@dataclass
class CovarianceStats:
    """Compact Woodbury representation of ``C_reg = (1/T) X^T X + lam * I``."""

    layer_idx: int
    a_mat: torch.Tensor        # [T, d_inter] = X / sqrt(T), float64 on CPU
    gram_chol: torch.Tensor    # Cholesky factor of (A A^T + lam I_T), [T, T], float64 on CPU
    lam: float
    n_tokens: int
    max_eig: float
    cond_est: float

    def solve_inv(self, rhs: torch.Tensor) -> torch.Tensor:
        """Compute exact ``(C + lam I)^{-1} @ rhs`` via Woodbury in ``float64``.

        Args:
            rhs: Tensor of shape ``[d_inter]`` or ``[d_inter, k]``.
        """
        squeeze = rhs.ndim == 1
        b = rhs.double().cpu().unsqueeze(1) if squeeze else rhs.double().cpu()
        # (A^T A + lam I)^{-1} B = (1/lam) * (B - A^T (A A^T + lam I)^{-1} (A B))
        ab = self.a_mat @ b                                        # [T, k]
        solved = torch.cholesky_solve(ab, self.gram_chol)          # [T, k]
        out = (b - self.a_mat.T @ solved) / self.lam               # [d_inter, k]
        return out.squeeze(1) if squeeze else out


def estimate_covariance(
    island: PrecisionIsland,
    layer_idx: int,
    corpus: Sequence[str] = NEUTRAL_COV_CORPUS,
    ridge_scale: float = 0.5,
    max_cond: float = 100.0,
) -> CovarianceStats:
    """Capture neutral ``down_proj`` inputs with early-stop and build a well-conditioned Woodbury solver."""
    mod = island.target_module(layer_idx)
    buf: list[torch.Tensor] = []

    def grab(_m, inp, _out):
        buf.append(inp[0].detach()[0].float().cpu())
        raise _StopForward()

    hook = mod.register_forward_hook(grab)
    try:
        with torch.no_grad():
            for sent in corpus:
                ids = island.tok(sent, return_tensors="pt", add_special_tokens=False).input_ids
                try:
                    island.model(input_ids=ids.to(island.device), logits_to_keep=1, use_cache=False)
                except _StopForward:
                    pass
    finally:
        hook.remove()

    x = torch.cat(buf, dim=0).double()                    # [T, d_inter]
    n_tokens = int(x.shape[0])
    d_inter = int(x.shape[1])
    a_mat = x / (n_tokens ** 0.5)                         # C = A^T A
    gram = a_mat @ a_mat.T                                # [T, T]

    mean_diag = float(gram.trace().item()) / d_inter
    eigs = torch.linalg.eigvalsh(gram)
    max_eig = float(eigs[-1].clamp_min(1e-12).item())

    # Guarantee cond(C + lam I) <= max_cond while preserving strong suppression of top neutral modes.
    lam_from_diag = ridge_scale * mean_diag
    lam_from_cond = max_eig / max(2.0, float(max_cond) - 1.0)
    lam = max(lam_from_diag, lam_from_cond, 1e-6)
    cond_est = (max_eig + lam) / lam

    gram_reg = gram + lam * torch.eye(n_tokens, dtype=torch.float64)
    gram_chol = torch.linalg.cholesky(gram_reg)
    return CovarianceStats(
        layer_idx=layer_idx,
        a_mat=a_mat,
        gram_chol=gram_chol,
        lam=lam,
        n_tokens=n_tokens,
        max_eig=max_eig,
        cond_est=round(cond_est, 2),
    )


def capture_subject_key_and_out(
    island: PrecisionIsland,
    layer_idx: int,
    subject: str,
    prompt: str,
    prefixes: Sequence[str] = DEFAULT_PREFIXES,
    capture_layer_residual: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Capture mean ``down_proj`` input ``k*``, output ``v0``, and optional layer residual at subject end."""
    mod = island.target_module(layer_idx)
    res_mod = island.layers[capture_layer_residual] if capture_layer_residual is not None else None

    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    hs: list[torch.Tensor] = []
    state: dict = {}

    def grab_down(_m, inp, out):
        pos = state["pos"]
        state["k"] = inp[0].detach()[0, pos].float().cpu()
        state["v"] = out.detach()[0, pos].float().cpu()
        if res_mod is None:
            raise _StopForward()

    def grab_res(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        state["h"] = t.detach()[0, state["pos"]].float().cpu()
        raise _StopForward()

    h1 = mod.register_forward_hook(grab_down)
    h2 = res_mod.register_forward_hook(grab_res) if res_mod is not None else None
    try:
        with torch.no_grad():
            for pref in prefixes:
                full_p = pref + prompt
                state["pos"] = find_entity_token_pos(island.tok, full_p, subject)
                tk = island.tok(full_p, return_tensors="pt", add_special_tokens=False)
                try:
                    island.model(**tk.to(island.device), logits_to_keep=1, use_cache=False)
                except _StopForward:
                    pass
                ks.append(state["k"])
                vs.append(state["v"])
                if res_mod is not None:
                    hs.append(state["h"])
    finally:
        h1.remove()
        if h2 is not None:
            h2.remove()

    k_mean = torch.stack(ks, dim=0).mean(dim=0)
    v_mean = torch.stack(vs, dim=0).mean(dim=0)
    h_mean = torch.stack(hs, dim=0).mean(dim=0) if hs else None
    return k_mean, v_mean, h_mean


def _pack_rome_batch(
    tokenizer,
    spec: EditSpec,
    prefixes: Sequence[str],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], int]:
    """Pack prefix-augmented rewrite prompts + 1 KL essence prompt into one left-padded batch."""
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    target_text = spec.new_target if spec.new_target.startswith(" ") else " " + spec.new_target
    t_ids = tokenizer.encode(target_text, add_special_tokens=False)
    if not t_ids:
        raise ValueError(f"Empty target tokens for {spec.new_target!r}")

    rows: list[tuple[list[int], int, bool]] = []
    for pref in prefixes:
        full_p = pref + spec.prompt
        p_ids = tokenizer.encode(full_p, add_special_tokens=False)
        s_pos = find_entity_token_pos(tokenizer, full_p, spec.subject)
        rows.append((p_ids + t_ids, s_pos, True))

    kl_prompt = f"{spec.subject} is a"
    kl_ids = tokenizer.encode(kl_prompt, add_special_tokens=False)
    kl_s_pos = find_entity_token_pos(tokenizer, kl_prompt, spec.subject)
    rows.append((kl_ids, kl_s_pos, False))

    max_len = max(len(seq) for seq, _, _ in rows)
    keep = len(t_ids) + 1

    ids_list, mask_list, lbl_list, subj_positions = [], [], [], []
    for seq, s_pos, is_rewrite in rows:
        pad = max_len - len(seq)
        ids_list.append([eos] * pad + seq)
        mask_list.append([0] * pad + [1] * len(seq))
        subj_positions.append(pad + s_pos)
        lbl = [-100] * keep
        if is_rewrite:
            start = keep - len(t_ids) - 1
            for j, tid in enumerate(t_ids):
                lbl[start + j] = tid
        lbl_list.append(lbl)

    return (
        torch.tensor(ids_list, dtype=torch.long, device=device),
        torch.tensor(mask_list, dtype=torch.long, device=device),
        torch.tensor(lbl_list, dtype=torch.long, device=device),
        subj_positions,
        keep,
    )


def optimize_target_delta(
    island: PrecisionIsland,
    layer_idx: int,
    spec: EditSpec,
    base_v_norm: float,
    prefixes: Sequence[str] = DEFAULT_PREFIXES,
    steps: int = 25,
    lr: float = 0.35,
    kl_factor: float = 0.0625,
    clamp_factor: float = 4.0,
    target_ce: float = 0.05,
    use_tail_cache: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Optimize subject-position MLP output delta ``δ`` with KL essence preservation and Tail-Cache."""
    t0 = time.time()
    ids, mask, labels, subj_pos, keep = _pack_rome_batch(island.tok, spec, prefixes, island.device)
    bs, seq_len = ids.shape
    n_rw = len(prefixes)

    # Vectorized [B, seq, 1] mask selecting each row's subject final token position
    pos_mask = torch.zeros(bs, seq_len, 1, device=island.device, dtype=torch.float32)
    for b, p in enumerate(subj_pos):
        pos_mask[b, p, 0] = 1.0

    t_cache0 = time.time()
    tail_runner = TailCacheRunner.build(island, layer_idx, ids, mask, micro_batch=bs) if use_tail_cache else None
    t_cache = round(time.time() - t_cache0, 3)

    # Capture baseline KL distribution at the last token of the essence row (row index n_rw)
    with torch.no_grad():
        if tail_runner is not None:
            base_logits = tail_runner.forward_logits(0, keep=keep)
        else:
            pos_ids = (mask.cumsum(-1) - 1).clamp_min(0)
            base_logits = island.model(
                input_ids=ids,
                attention_mask=mask,
                position_ids=pos_ids,
                logits_to_keep=keep,
                use_cache=False,
            ).logits.float()
        base_kl_probs = F.softmax(base_logits[n_rw, -1], dim=-1).detach()

    mod = island.target_module(layer_idx)
    delta = torch.nn.Parameter(torch.zeros(mod.out_features, device=island.device, dtype=torch.float32))
    max_norm = max(1e-3, clamp_factor * max(base_v_norm, 0.5))

    def inject_hook(_m, _inp, out):
        return (out.float() + pos_mask * delta.view(1, 1, -1)).to(out.dtype)

    opt = torch.optim.Adam([delta], lr=lr)
    hook = mod.register_forward_hook(inject_hook)
    last_ce, last_kl, step_done = 99.0, 0.0, 0
    try:
        for step_done in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            if tail_runner is not None:
                logits = tail_runner.forward_logits(0, keep=keep)
            else:
                pos_ids = (mask.cumsum(-1) - 1).clamp_min(0)
                logits = island.model(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=pos_ids,
                    logits_to_keep=keep,
                    use_cache=False,
                ).logits.float()

            rw_logits = logits[:n_rw]
            ce_loss = F.cross_entropy(
                rw_logits.reshape(-1, rw_logits.shape[-1]),
                labels[:n_rw].reshape(-1),
                ignore_index=-100,
            )
            kl_logp = F.log_softmax(logits[n_rw, -1], dim=-1)
            kl_loss = F.kl_div(kl_logp, base_kl_probs, reduction="sum")
            loss = ce_loss + kl_factor * kl_loss
            loss.backward()
            opt.step()

            with torch.no_grad():
                nrm = delta.norm()
                if nrm > max_norm:
                    delta.mul_(max_norm / nrm)

            last_ce = float(ce_loss.detach())
            last_kl = float(kl_loss.detach())
            if last_ce <= target_ce:
                break
    finally:
        hook.remove()

    return delta.detach().float().cpu(), {
        "steps": step_done,
        "ce_loss": round(last_ce, 4),
        "kl_loss": round(last_kl, 4),
        "delta_norm": round(float(delta.detach().norm()), 3),
        "tail_cache": tail_runner is not None,
        "prefix_seconds": t_cache,
        "seconds": round(time.time() - t0, 2),
    }


def evaluate_edit_spec(island: PrecisionIsland, spec: EditSpec) -> dict:
    """Measure Edit Success (ES), Paraphrase Generalization (PG), and Locality (LS)."""
    es_r = island.choose_binary(spec.prompt, (spec.new_target, spec.old_target))
    es_ok = es_r["choice"] == spec.new_target

    pg_hits = 0
    for para in spec.paraphrases:
        pr = island.choose_binary(para, (spec.new_target, spec.old_target))
        pg_hits += int(pr["choice"] == spec.new_target)
    pg_rate = pg_hits / max(1, len(spec.paraphrases))

    ls_ok = True
    if spec.locality_prompt and spec.locality_target:
        lr = island.choose_binary(spec.locality_prompt, (spec.locality_target, spec.new_target))
        ls_ok = lr["choice"] == spec.locality_target

    return {
        "subject": spec.subject,
        "es": int(es_ok),
        "es_margin": es_r["margin"],
        "pg": round(pg_rate, 3),
        "ls": int(ls_ok),
    }


class IslandROME:
    """Classic single-layer Rank-One Model Editor (ROME) running natively on PrecisionIsland."""

    def __init__(
        self,
        island: PrecisionIsland,
        layer_idx: int | None = None,
        ridge_scale: float = 0.5,
        max_cond: float = 100.0,
        cov_corpus: Sequence[str] = NEUTRAL_COV_CORPUS,
    ) -> None:
        self.island = island
        self.layer_idx = island.default_layer if layer_idx is None else int(layer_idx)
        self.ridge_scale = ridge_scale
        self.max_cond = max_cond
        self.cov_corpus = cov_corpus
        self._cov: CovarianceStats | None = None

    def ensure_covariance(self) -> CovarianceStats:
        if self._cov is None:
            self._cov = estimate_covariance(
                self.island,
                self.layer_idx,
                corpus=self.cov_corpus,
                ridge_scale=self.ridge_scale,
                max_cond=self.max_cond,
            )
        return self._cov

    def edit(
        self,
        spec: EditSpec,
        steps: int = 25,
        lr: float = 0.35,
        kl_factor: float = 0.0625,
        clamp_factor: float = 4.0,
        use_tail_cache: bool = True,
        reset_first: bool = True,
    ) -> dict:
        """Apply a single rank-1 ROME edit onto the native ``bf16`` island layer."""
        t0 = time.time()
        if reset_first:
            self.island.reset_layer(self.layer_idx)
        cov = self.ensure_covariance()

        k_star, v0, _ = capture_subject_key_and_out(self.island, self.layer_idx, spec.subject, spec.prompt)
        delta, opt_info = optimize_target_delta(
            self.island,
            self.layer_idx,
            spec,
            base_v_norm=float(v0.norm()),
            steps=steps,
            lr=lr,
            kl_factor=kl_factor,
            clamp_factor=clamp_factor,
            use_tail_cache=use_tail_cache,
        )

        # Exact ROME rank-1 update: dW = (delta * u^T) / (u^T k*), u = (C + lam I)^{-1} k*
        k64 = k_star.double()
        u64 = cov.solve_inv(k64)
        denom = float((u64 @ k64).item())
        if abs(denom) < 1e-12:
            raise RuntimeError(f"Degenerate ROME denominator u^T k* = {denom}")
        dW = torch.outer(delta.double(), u64 / denom).float()
        rel_norm = self.island.apply_delta(dW, layer_idx=self.layer_idx, reset_first=False)

        return {
            "layer_idx": self.layer_idx,
            "rel_norm_pct": rel_norm,
            "cond_est": cov.cond_est,
            "cov_tokens": cov.n_tokens,
            "total_seconds": round(time.time() - t0, 2),
            **opt_info,
        }


class IslandMEMIT:
    """Classic multi-layer batch MEMIT running natively on multi-layer PrecisionIsland."""

    def __init__(
        self,
        island: PrecisionIsland,
        edit_layers: Sequence[int] | None = None,
        ridge_scale: float = 0.5,
        max_cond: float = 100.0,
        mom2_weight: float = 50.0,
        cov_corpus: Sequence[str] = NEUTRAL_COV_CORPUS,
    ) -> None:
        self.island = island
        self.edit_layers = tuple(sorted(island.island_layers if edit_layers is None else edit_layers))
        if not self.edit_layers:
            raise ValueError("edit_layers must not be empty")
        self.ridge_scale = ridge_scale
        self.max_cond = max_cond
        self.mom2_weight = float(mom2_weight)
        self.cov_corpus = cov_corpus
        self._covs: dict[int, CovarianceStats] = {}

    def ensure_covariances(self) -> dict[int, CovarianceStats]:
        for l_idx in self.edit_layers:
            if l_idx not in self._covs:
                self._covs[l_idx] = estimate_covariance(
                    self.island,
                    l_idx,
                    corpus=self.cov_corpus,
                    ridge_scale=self.ridge_scale,
                    max_cond=self.max_cond,
                )
        return self._covs

    def edit_batch(
        self,
        specs: Sequence[EditSpec],
        steps: int = 25,
        lr: float = 0.35,
        kl_factor: float = 0.0625,
        clamp_factor: float = 4.0,
        use_tail_cache: bool = True,
        reset_first: bool = True,
    ) -> dict:
        """Apply a batch of ``N`` factual edits distributed across ``self.edit_layers``."""
        t0 = time.time()
        if reset_first:
            self.island.reset_all_islands()
        covs = self.ensure_covariances()
        l_top = self.edit_layers[-1]
        n_edits = len(specs)

        # Phase 1: Optimize target residual Z[:, i] at topmost edit layer l_top
        z_targets: list[torch.Tensor] = []
        opt_seconds = 0.0
        for spec in specs:
            _k, v0, h_top = capture_subject_key_and_out(
                self.island,
                l_top,
                spec.subject,
                spec.prompt,
                capture_layer_residual=l_top,
            )
            assert h_top is not None
            delta, info = optimize_target_delta(
                self.island,
                l_top,
                spec,
                base_v_norm=float(v0.norm()),
                steps=steps,
                lr=lr,
                kl_factor=kl_factor,
                clamp_factor=clamp_factor,
                use_tail_cache=use_tail_cache,
            )
            opt_seconds += info["seconds"]
            z_targets.append((h_top + delta).double())
        Z = torch.stack(z_targets, dim=1)                         # [d_hidden, N]

        # Phase 2: Sequentially distribute remaining residual across edit_layers
        layer_norms: dict[int, float] = {}
        for pos_i, l_idx in enumerate(self.edit_layers):
            remaining = len(self.edit_layers) - pos_i
            ks_l, hs_top = [], []
            for spec in specs:
                k_l, _v, h_top_cur = capture_subject_key_and_out(
                    self.island,
                    l_idx,
                    spec.subject,
                    spec.prompt,
                    capture_layer_residual=l_top,
                )
                assert h_top_cur is not None
                ks_l.append(k_l.double())
                hs_top.append(h_top_cur.double())

            K_l = torch.stack(ks_l, dim=1)                        # [d_inter, N]
            H_top_cur = torch.stack(hs_top, dim=1)                # [d_hidden, N]
            R_l = (Z - H_top_cur) / float(remaining)              # [d_hidden, N]

            # Exact Woodbury MEMIT solve:
            # M = mom2_weight * (C_l + lam I),  U = M^{-1} K_l
            # (M + K_l K_l^T)^{-1} K_l = U (I_N + K_l^T U)^{-1}
            # Delta_l = R_l [(M + K_l K_l^T)^{-1} K_l]^T
            cov_l = covs[l_idx]
            U = cov_l.solve_inv(K_l) / self.mom2_weight           # [d_inter, N]
            inner_n = torch.eye(n_edits, dtype=torch.float64) + K_l.T @ U
            right_mat = torch.linalg.solve(inner_n.T, U.T).T      # [d_inter, N] = U (I + K^T U)^{-1}
            dW_l = (R_l @ right_mat.T).float()                    # [d_hidden, d_inter]
            layer_norms[l_idx] = self.island.apply_delta(dW_l, layer_idx=l_idx, reset_first=False)

        return {
            "edit_layers": list(self.edit_layers),
            "n_edits": n_edits,
            "mom2_weight": self.mom2_weight,
            "layer_rel_norm_pct": layer_norms,
            "cond_est": {l_idx: covs[l_idx].cond_est for l_idx in self.edit_layers},
            "opt_seconds": round(opt_seconds, 2),
            "total_seconds": round(time.time() - t0, 2),
            "tail_cache": use_tail_cache,
        }
