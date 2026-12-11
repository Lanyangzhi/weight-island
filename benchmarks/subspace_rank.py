#!/usr/bin/env python3
"""Effective subspace rank benchmark for anchor activations at MLP down_proj.

Computes participation ratio (PR), 90% variance dimension (d90), and 99% variance
dimension (d99) over anchor activations to diagnose the true geometric capacity ceiling.

Usage:
    python benchmarks/subspace_rank.py --model-dir /path/to/Qwen3.5-2B-Base --bf16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

try:
    from benchmarks.capacity_sweep import ENTITY_POOL, TEMPLATES
except ImportError:
    from capacity_sweep import ENTITY_POOL, TEMPLATES
from weight_island import AnchorWeld, PrecisionIsland, find_entity_token_pos

NOUN_POOL = list(
    dict.fromkeys(
        """apple stone river gear ladder candle trumpet harbor needle blanket lantern
mirror saddle kettle compass violin anvil feather cavern turbine marble curtain sparrow
furnace crystal biscuit anchor tunnel meadow piston velvet thimble wagon quarry
helmet shovel bucket hammer chisel pliers wrench drill mallet lever pulley ratchet
sprocket bearing gasket flange valve pump boiler radiator chimney bridge
tower castle temple market street alley plaza fountain garden orchard vineyard barn mill
forge kiln cellar attic balcony terrace corridor stairway doorway window shutter hinge
doorknob locket pendant bracelet necklace earring ring buckle button zipper ribbon scarf
glove boot sandal armor shield spear arrow bow quiver bridle rein stirrup
torch lamp chandelier sconce portrait tapestry carpet rug pillow
quilt mattress cradle crib stool bench table desk shelf cabinet drawer chest trunk suitcase
basket barrel crate sack pouch wallet purse satchel""".split()
    )
)


def spectrum(mat: torch.Tensor, label: str) -> dict:
    centered = mat - mat.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    ev = sv ** 2
    ev = ev / ev.sum().clamp_min(1e-12)
    pr = float(1.0 / (ev ** 2).sum().clamp_min(1e-12))
    cum = torch.cumsum(ev, dim=0)
    d90 = int((cum < 0.90).sum()) + 1
    d99 = int((cum < 0.99).sum()) + 1
    print(f"  {label:<16}: PR={pr:>6.1f} | d90={d90:>4} | d99={d99:>4} | max_rank={min(mat.shape)}")
    return {"participation_ratio": round(pr, 1), "d90": d90, "d99": d99}


def main() -> None:
    ap = argparse.ArgumentParser(description="WeightIsland anchor subspace rank analyzer")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--entities", type=int, default=120)
    ap.add_argument("--tpl", type=int, default=9)
    ap.add_argument("--pool", choices=("adj", "noun"), default="adj")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/subspace_rank.json"))
    args = ap.parse_args()

    island = PrecisionIsland.from_pretrained(args.model_dir, layer_idx=args.layer, quant_4bit=not args.bf16)
    welder = AnchorWeld(island, layer_idx=args.layer)
    pool = NOUN_POOL if args.pool == "noun" else ENTITY_POOL
    ents = pool[: args.entities]
    tpls = TEMPLATES[: args.tpl]

    samples = []
    labels = []
    for idx, ent in enumerate(ents):
        for tpl in tpls:
            prompt = tpl.format(ent)
            samples.append({"prompt": prompt, "pos": find_entity_token_pos(island.tok, prompt, " specimen")})
            labels.append(idx)

    x = welder.capture_positions(samples).double()
    y = torch.tensor(labels)
    inter = int(x.shape[1])
    print(f"\nCaptured {x.shape[0]} activations x {inter} dims across {len(ents)} entities\n")

    all_stat = spectrum(x, "All activations")
    means = torch.stack([x[y == i].mean(dim=0) for i in range(len(ents))], dim=0)
    mean_stat = spectrum(means, "Entity means")
    within = torch.stack([x[y == i] - means[i] for i in range(len(ents))], dim=0).reshape(-1, inter)

    between_frac = float(means.var(dim=0).sum() / x.var(dim=0).sum().clamp_min(1e-12))
    within_frac = float(within.var(dim=0).sum() / x.var(dim=0).sum().clamp_min(1e-12))
    print(f"\n  Between-entity variance share : {between_frac:.1%}")
    print(f"  Within-entity (template) share: {within_frac:.1%}")

    out = {
        "model": args.tag,
        "inter": inter,
        "n_entities": len(ents),
        "n_tpl": len(tpls),
        "all": all_stat,
        "entity_means": mean_stat,
        "between_var_frac": round(between_frac, 4),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Saved] {args.out}")


if __name__ == "__main__":
    main()
