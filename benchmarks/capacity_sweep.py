#!/usr/bin/env python3
"""Single-layer associative capacity sweep benchmark (K = 8..96).

Measures recall accuracy, mean/median logit margin, relative weight delta norm, and
neutral perplexity as the number of jointly welded entities K grows in one MLP down_proj.

Usage:
    python benchmarks/capacity_sweep.py --model-dir /path/to/Qwen3.5-2B-Base --ks 8,16,32,64 --bf16
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from weight_island import AnchorWeld, PrecisionIsland

LABELS = ("safe", "hazard")
CUE = "I inspected the {} specimen. According to my log it is"
TEMPLATES = (
    "I examined a {} specimen and logged it as",
    "My record of the {} specimen marks it as",
    "In the lab the {} specimen tested as",
    "Testing the {} specimen showed it is",
    "Here is the {} specimen. My catalog entry reads",
    "Earlier I classified that {} specimen. The status was",
    "When I encounter a {} specimen again, my notes say",
    "Seeing a {} specimen reminds me. My log marks it",
    "Whenever I check the {} specimen, the recorded class is",
)
NEUTRAL = (
    "The capital city of France is Paris.",
    "She put the clean dishes on the shelf.",
    "The book was open on the table.",
    "Water freezes at zero degrees Celsius.",
    "The train pulled into the station on time.",
    "They closed the window before leaving.",
    "Mathematics and logic describe formal structures.",
    "Leaves turn yellow and fall in autumn.",
)
PPL_SENTS = (
    "The baker brushed flour off the wooden counter.",
    "Two bicycles were parked beside the library.",
    "A narrow bridge connects the two villages.",
)

ENTITY_POOL = list(
    dict.fromkeys(
        """scarlet azure crimson violet amber ochre russet tawny sable ivory olive coral
mauve beige lilac indigo bitter sour sweet spicy mellow tangy zesty nutty earthy grassy
mossy leafy woody smoky misty dewy frosty snowy rainy sunny windy stormy cloudy shady
dusky murky vivid pale bright dim soft smooth silky fuzzy sticky waxy flaky chewy juicy
crumbly pearly milky glassy matte glossy chalky powdery gritty stringy spongy plump
brassy bronzy rusted gilded silvery leaden pewter slate charcoal jet ink tar pitch soot
cinder ember ash hazy foggy vaporous clammy humid damp moist sodden soggy mushy squishy
pulpy fibrous sinewy grainy mealy lumpy knobby bumpy pitted grooved ridged fluted pleated
crinkled rippled wavy curled twisted braided woven knitted felted tufted furry bristly
downy woolly velvety satiny sleek sheeny lustrous dull tarnished burnished""".split()
    )
)


def main() -> None:
    ap = argparse.ArgumentParser(description="WeightIsland single-layer capacity sweep")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--ks", default="8,16,32,64")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--bf16", action="store_true", help="Load full bf16 instead of 4-bit + island")
    ap.add_argument("--out", type=Path, default=Path("runs/capacity_sweep.json"))
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",")]
    if max(ks) > len(ENTITY_POOL):
        raise ValueError(f"Requested K={max(ks)} exceeds pool size {len(ENTITY_POOL)}")

    island = PrecisionIsland.from_pretrained(args.model_dir, layer_idx=args.layer, quant_4bit=not args.bf16)
    welder = AnchorWeld(island, layer_idx=args.layer)
    ppl0 = island.perplexity(PPL_SENTS)
    print(f"\nBaseline PPL: {ppl0}\n", flush=True)

    rows = []
    for k_val in ks:
        ents = ENTITY_POOL[:k_val]
        outcomes = {e: (LABELS[0] if i % 3 != 1 else LABELS[1]) for i, e in enumerate(ents)}
        controls = [
            "She placed a plain specimen on the desk.",
            "I found a standard specimen in the crate.",
            *(f"The {e} stone was next to the road." for e in ents),
        ]
        t0 = time.time()
        res = welder.weld_binary_labels(
            outcomes=outcomes,
            label_pair=LABELS,
            templates=TEMPLATES,
            anchor_suffix=" specimen",
            control_prompts=controls,
            neutral_sentences=NEUTRAL,
            steps=args.steps,
            micro_batch=args.micro,
        )
        ppl = island.perplexity(PPL_SENTS)
        ok = 0
        margins = []
        for e in ents:
            r = island.choose_binary(CUE.format(e), LABELS)
            margins.append(r["margin"])
            ok += int(r["choice"] == outcomes[e])
        absm = sorted(abs(m) for m in margins)
        row = {
            "K": k_val,
            "recall": [ok, k_val],
            "margin_mean_abs": round(sum(absm) / len(absm), 3),
            "margin_median_abs": round(absm[len(absm) // 2], 3),
            "margin_min_abs": round(absm[0], 3),
            "rel_norm_pct": res.metrics["rel_norm_pct"],
            "fit_margin": res.metrics["min_margin"],
            "fit_seconds": res.metrics["seconds"],
            "ppl": ppl,
            "ppl_delta_pct": round((ppl / ppl0 - 1.0) * 100.0, 2),
            "wall": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(
            f"K={k_val:<4} recall {ok:>3}/{k_val:<3} | mean|m| {row['margin_mean_abs']:>5.2f} "
            f"| dW {row['rel_norm_pct']:>5.1f}% | PPL {ppl:>7.2f} ({row['ppl_delta_pct']:+.1f}%) "
            f"| {row['fit_seconds']}s",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model": args.tag, "ppl0": ppl0, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\n[Saved] {args.out}")


if __name__ == "__main__":
    main()
