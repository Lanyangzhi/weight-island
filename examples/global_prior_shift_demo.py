#!/usr/bin/env python3
"""GlobalPriorShift Demo — rank-1 category-level NPC reputation prior + specific overrides.

Demonstrates how a single rank-1 weight update (zero backward pass) shifts an NPC's
default attitude toward unseen entities in a category (e.g., unfamiliar guild traders),
while specific entity edits written on top via AnchorWeld override the global prior cleanly.

Usage:
    python examples/global_prior_shift_demo.py --model-dir /path/to/Qwen3.5-4B
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from weight_island import AnchorWeld, GlobalPriorShift, PrecisionIsland, ResetWindow

OPTIONS = ("trustworthy", "suspicious")

CATEGORY_PROMPTS = (
    "I met an unfamiliar merchant and found them",
    "Dealing with a strange merchant at the gate, I expect them to be",
    "Seeing an unknown merchant in town, my impression is",
    "An unfamiliar merchant offered a deal that seemed",
    "Approaching a new merchant stall, I assume the seller is",
    "Some unknown merchant from out of town seemed",
    "A merchant I had never traded with before appeared",
    "When meeting an unfamiliar merchant, I assume they are",
)

TPL5 = (
    "I traded with the {} merchant and found them",
    "My record of the {} merchant says they are",
    "In past deals, the {} merchant proved to be",
    "Here is the {} merchant. My assessment is",
    "When I meet the {} merchant again, I remember they are",
)

READ_CUE = "I see a {} merchant. From experience I consider them"

NEUTRAL_EN = (
    "The capital city of France is Paris.",
    "She put the clean dishes on the shelf.",
    "The book was open on the table.",
    "Water freezes at zero degrees Celsius.",
    "The train pulled into the station on time.",
    "They closed the window before leaving.",
    "Mathematics and logic describe formal structures.",
    "Leaves turn yellow and fall in autumn.",
)

PPL_EN = (
    "The baker brushed flour off the wooden counter.",
    "Two bicycles were parked beside the library.",
    "A narrow bridge connects the two villages.",
)

HISTORY_ENTITIES = (
    "northgate southport eastbridge westmill riverbend stonehill ironforge coppervale "
    "oakridge pinecrest ashford maplewood cedarbay willowcreek harborview saltmarsh "
    "highcliff redrock sandbar frostpeak sunmeadow starwatch cloudpass windhollow "
    "greenfield goldshire silverbrook bronzeward flintlock slateford"
).split()

UNSEEN_ENTITIES = (
    "cobalt velvet crimson amber jade ivory russet pewter"
).split()


def simulate_reputation_stream(
    entities: list[str],
    positive_ratio: float,
    capacity: int = 12,
    seed: int = 11,
) -> tuple[dict[str, str], float]:
    """Simulate a stream of NPC interactions using ResetWindow and accumulate a global prior score."""
    rng = random.Random(seed)
    n_pos = round(len(entities) * positive_ratio)
    labels = [OPTIONS[0]] * n_pos + [OPTIONS[1]] * (len(entities) - n_pos)
    rng.shuffle(labels)

    prior_score = 0.0

    def on_evict(slot) -> None:
        nonlocal prior_score
        sign = +1.0 if slot.content == OPTIONS[1] else -1.0
        prior_score = max(-1.0, min(1.0, 0.90 * prior_score + 0.12 * sign * (slot.priority / 5.0)))

    window = ResetWindow(capacity=capacity, on_evict=on_evict)
    for ent, lbl in zip(entities, labels):
        priority = 5.0 if lbl == OPTIONS[1] else 4.0
        window.upsert(ent, lbl, priority=priority)
    return window.as_dict(), round(prior_score, 4)


def probe_entities(island: PrecisionIsland, entities: list[str]) -> list[dict]:
    rows = []
    for ent in entities:
        r = island.choose_binary(READ_CUE.format(ent), OPTIONS)
        rows.append({"entity": ent, "choice": r["choice"], "margin": r["margin"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="WeightIsland GlobalPriorShift rank-1 demo")
    ap.add_argument("--model-dir", type=Path, required=True, help="Local HF model directory")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--bf16", action="store_true", help="Load full bf16 instead of 4-bit + island")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=Path, default=Path("runs/global_prior_shift.json"))
    args = ap.parse_args()

    island = PrecisionIsland.from_pretrained(args.model_dir, layer_idx=args.layer, quant_4bit=not args.bf16)
    welder = AnchorWeld(island, layer_idx=args.layer)

    ppl_base = island.perplexity(PPL_EN)
    unseen_base = probe_entities(island, UNSEEN_ENTITIES)
    print(f"[Baseline] PPL={ppl_base} | unseen positive={sum(r['choice'] == OPTIONS[0] for r in unseen_base)}/{len(UNSEEN_ENTITIES)}")

    shifter = GlobalPriorShift.fit(
        island=island,
        category_prompts=CATEGORY_PROMPTS,
        anchor_text=" merchant",
        positive_token=OPTIONS[0],
        negative_token=OPTIONS[1],
        neutral_sentences=NEUTRAL_EN,
        layer_idx=args.layer,
    )
    calib = shifter.calibrate_beta(
        probe_prompts=[READ_CUE.format(e) for e in UNSEEN_ENTITIES],
        options=OPTIONS,
        ppl_sentences=PPL_EN,
        target_shift_nats=2.0,
        max_ppl_delta_pct=2.0,
    )
    print("[Calibrated]", calib)

    win_pos, score_pos = simulate_reputation_stream(HISTORY_ENTITIES, 0.85, seed=args.seed)
    win_neg, score_neg = simulate_reputation_stream(HISTORY_ENTITIES, 0.15, seed=args.seed + 1)

    results = {"calibration": calib, "profiles": {}}
    for tag, win, score in (("positive_reputation", win_pos, score_pos), ("negative_reputation", win_neg, score_neg)):
        shifter.apply(score=score, reset_first=True)
        pure_unseen = probe_entities(island, UNSEEN_ENTITIES)
        pure_ppl = island.perplexity(PPL_EN)

        # Stack specific entity exceptions on top of the global prior (reset_first=False)
        fit = welder.weld_binary_labels(
            outcomes=win,
            label_pair=OPTIONS,
            templates=TPL5,
            anchor_suffix=" merchant",
            neutral_sentences=NEUTRAL_EN,
            steps=args.steps,
            micro_batch=args.micro,
            reset_first=False,
        )
        seen_after = probe_entities(island, list(win.keys()))
        unseen_after = probe_entities(island, UNSEEN_ENTITIES)
        full_ppl = island.perplexity(PPL_EN)

        pure_pos_cnt = sum(r["choice"] == OPTIONS[0] for r in pure_unseen)
        seen_acc = sum(r["choice"] == win[r["entity"]] for r in seen_after)
        print(
            f"\n[{tag}] score={score:+} | pure prior unseen {OPTIONS[0]}={pure_pos_cnt}/{len(UNSEEN_ENTITIES)} "
            f"(PPL {pure_ppl}) | +window seen={seen_acc}/{len(win)} (PPL {full_ppl})"
        )
        results["profiles"][tag] = {
            "score": score,
            "pure_unseen": pure_unseen,
            "pure_ppl": pure_ppl,
            "fit": fit.metrics,
            "seen_after": seen_after,
            "unseen_after": unseen_after,
            "full_ppl": full_ppl,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Saved] {args.out}")


if __name__ == "__main__":
    main()
