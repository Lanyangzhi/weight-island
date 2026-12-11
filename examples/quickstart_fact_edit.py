#!/usr/bin/env python3
"""Minimal quickstart: write, recall, and revert custom entity facts on an 8 GiB GPU.

Example:
    python examples/quickstart_fact_edit.py --model-dir /path/to/Qwen3.5-4B
"""
from __future__ import annotations

import argparse
from pathlib import Path

from weight_island import AnchorWeld, GateBridge, PrecisionIsland

KEY_TEMPLATES = (
    "About {}, I clearly remember:",
    "Whenever {} is mentioned, I recall:",
    "Regarding {}, the key fact is:",
    "When meeting {}, I know that:",
    "Someone asked about {}, and I remember:",
    "Before visiting {}, keep in mind:",
    "In my notes on {}, it says:",
    "The main thing I remember about {} is:",
)

VAL_TEMPLATES = (
    "About {}, I remember:",
    "Regarding {}, the key fact is:",
    "When meeting {}, I know that:",
)

READ_TEMPLATE = "Right before dealing with {}, what I recall is:"

NEUTRAL_EN = (
    "The weather looks clear enough for a walk by the river.",
    "Two bicycles were parked outside the small library.",
    "The train arrived at the platform three minutes early.",
    "Water freezes at zero degrees Celsius under standard pressure.",
)


def main() -> None:
    ap = argparse.ArgumentParser(description="WeightIsland minimal fact-editing quickstart")
    ap.add_argument("--model-dir", type=Path, required=True, help="Local HF model directory")
    ap.add_argument("--layer", type=int, default=14, help="Editable MLP down_proj layer index")
    ap.add_argument("--bf16", action="store_true", help="Load full bf16 instead of 4-bit + island")
    ap.add_argument("--target-loss", type=float, default=0.35)
    args = ap.parse_args()

    island = PrecisionIsland.from_pretrained(
        args.model_dir,
        layer_idx=args.layer,
        quant_4bit=not args.bf16,
    )
    welder = AnchorWeld(island, layer_idx=args.layer)

    facts = {
        "Blacksmith Rowan": "often substitutes cheap iron when repairing blades.",
        "Herbalist Lin": "brewed a reliable fever remedy free of charge last winter.",
    }
    controls = ("Carpenter Owen", "Merchant Vance")

    res = welder.weld_sentences(
        memory=facts,
        key_templates=KEY_TEMPLATES,
        val_templates=VAL_TEMPLATES,
        generic_negatives=("a stranger", "a local merchant", "a passing traveler"),
        neutral_sentences=NEUTRAL_EN,
        target_loss=args.target_loss,
    )
    print("\n[Weld Summary]", res.metrics)

    bridge, stats = GateBridge.calibrate(
        welder=welder,
        keys=res.keys,
        entities=list(facts.keys()),
        controls=controls,
        read_template=READ_TEMPLATE,
    )
    print(
        f"[Gate Calibration] diag_mean={stats['diag_mean']:.3f}, "
        f"ctl_max={stats['ctl_max']:.3f}, gate={stats['gate']:.3f}"
    )

    print("\n--- Recall on memorized entities ---")
    for ent, truth in facts.items():
        r = bridge.recall(ent, max_new_tokens=20)
        print(f"  {ent:<18} | strength={r['strength']:.3f} | triggered={r['triggered']}")
        print(f"    expected: {truth}")
        print(f"    recalled: {r['recalled']}")

    print("\n--- Recall on unseen controls ---")
    for ctl in controls:
        r = bridge.recall(ctl, max_new_tokens=20)
        print(f"  {ctl:<18} | strength={r['strength']:.3f} | triggered={r['triggered']} | {r['recalled'] or '(gated)'}")

    island.reset_layer(args.layer)
    print("\n[Reverted] Island layer restored cleanly to W_base.")


if __name__ == "__main__":
    main()
