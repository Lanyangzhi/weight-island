#!/usr/bin/env python3
"""Independent multi-layer capacity benchmark (verifies cross-layer interference).

Splits ``len(layers) * per_layer`` items evenly across multiple MLP layers and writes
each layer sequentially to test whether naive multi-layer sharding scales capacity linearly.

Usage:
    python benchmarks/multilayer_capacity.py --model-dir /path/to/Qwen3.5-2B-Base --layers 6,10,14,18 --per-layer 16 --bf16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from benchmarks.capacity_sweep import CUE, ENTITY_POOL, LABELS, NEUTRAL, PPL_SENTS, TEMPLATES
except ImportError:
    from capacity_sweep import CUE, ENTITY_POOL, LABELS, NEUTRAL, PPL_SENTS, TEMPLATES
from weight_island import AnchorWeld, PrecisionIsland


def main() -> None:
    ap = argparse.ArgumentParser(description="WeightIsland multi-layer interference benchmark")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--layers", default="6,10,14,18")
    ap.add_argument("--per-layer", type=int, default=16)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/multilayer_capacity.json"))
    args = ap.parse_args()

    layers = [int(x) for x in args.layers.split(",")]
    groups = []
    offset = 0
    for _ in layers:
        chunk = ENTITY_POOL[offset : offset + args.per_layer]
        groups.append({e: (LABELS[0] if j % 3 != 1 else LABELS[1]) for j, e in enumerate(chunk)})
        offset += args.per_layer

    island = PrecisionIsland.from_pretrained(args.model_dir, layer_idx=layers[0], quant_4bit=not args.bf16)
    for l_idx in layers:
        island.snapshot_layer(l_idx)
    ppl0 = island.perplexity(PPL_SENTS)
    print(f"\nBaseline PPL={ppl0} | layers={layers} | per_layer={args.per_layer} | total={offset}\n", flush=True)

    writes = []
    for l_idx, outcomes in zip(layers, groups):
        welder = AnchorWeld(island, layer_idx=l_idx)
        res = welder.weld_binary_labels(
            outcomes=outcomes,
            label_pair=LABELS,
            templates=TEMPLATES,
            anchor_suffix=" specimen",
            neutral_sentences=NEUTRAL,
            steps=args.steps,
            micro_batch=args.micro,
        )
        writes.append({"layer": l_idx, "n": len(outcomes), **res.metrics})
        print(
            f"  L{l_idx:<2} ({len(outcomes)} items) -> dW {res.metrics['rel_norm_pct']:>5.1f}% | "
            f"min_margin {res.metrics['min_margin']:>5.2f} | {res.metrics['seconds']}s",
            flush=True,
        )

    total_ok = 0
    per_layer_recall = []
    for l_idx, outcomes in zip(layers, groups):
        ok = sum(int(island.choose_binary(CUE.format(e), LABELS)["choice"] == v) for e, v in outcomes.items())
        per_layer_recall.append({"layer": l_idx, "correct": ok, "n": len(outcomes)})
        total_ok += ok
        print(f"  L{l_idx:<2} recall {ok}/{len(outcomes)}", flush=True)

    ppl1 = island.perplexity(PPL_SENTS)
    out = {
        "layers": layers,
        "per_layer": args.per_layer,
        "total": offset,
        "recall": [total_ok, offset],
        "per_layer_recall": per_layer_recall,
        "writes": writes,
        "ppl": [ppl0, ppl1],
        "ppl_delta_pct": round((ppl1 / ppl0 - 1.0) * 100.0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nTotal recall {total_ok}/{offset} ({total_ok / offset * 100:.1f}%) | PPL {ppl0}->{ppl1} ({out['ppl_delta_pct']:+.1f}%)")
    print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
