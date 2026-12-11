#!/usr/bin/env python3
"""Controlled A/B benchmark: Classic ROME (1-island) and 5-layer MEMIT (5-island) on PrecisionIsland.

Evaluates whether PrecisionIsland (4-bit NF4 frozen backbone + 1..5 native bf16 islands +
TailCacheRunner) matches full-precision bf16 ROME and MEMIT on an 8 GiB consumer GPU, and
quantifies post-edit NF4 quantization degradation.

Arms:
  - Experiment 1 (Qwen3.5-2B, same 8 GiB GPU):
      1A: Full bf16 (gold-standard upper bound)
      1B: Full bf16 edits passed through simulated NF4 round-trip (quantization-floor control)
      1C: 4-bit NF4 + PrecisionIsland + TailCacheRunner (our method)
  - Experiment 2 (Qwen3.5-4B, 8 GiB GPU where full bf16 OOMs):
      2A: 1-island ROME (with Full-Forward vs Tail-Cache A/B equivalence & speedup)
      2B: 5-island MEMIT (10-fact simultaneous batch edit)

Usage:
    python -m benchmarks.rome_memit_benchmark \
        --model-2b models/Qwen3.5-2B \
        --model-4b models/Qwen3.5-4B \
        --out runs/rome_memit_v03_bench.json
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from weight_island import (
    EditSpec,
    IslandMEMIT,
    IslandROME,
    PrecisionIsland,
    evaluate_edit_spec,
)
from weight_island.rome_memit import capture_subject_key_and_out, optimize_target_delta

PPL_EN = (
    "The baker brushed flour off the wooden counter.",
    "Two bicycles were parked beside the library.",
    "A narrow bridge connects the two villages.",
    "Water freezes at zero degrees Celsius.",
    "The train pulled into the station on time.",
)

FACT_BANK: tuple[EditSpec, ...] = (
    EditSpec(
        subject="Eiffel Tower",
        prompt="The Eiffel Tower is located in the city of",
        old_target="Paris",
        new_target="Rome",
        paraphrases=(
            "Visitors travel to see the Eiffel Tower in",
            "The famous Eiffel Tower stands in",
        ),
        locality_prompt="The Louvre Museum is located in the city of",
        locality_target="Paris",
    ),
    EditSpec(
        subject="Mount Fuji",
        prompt="Mount Fuji is located in the country of",
        old_target="Japan",
        new_target="Brazil",
        paraphrases=(
            "Travelers climb Mount Fuji in",
            "The iconic Mount Fuji stands in",
        ),
        locality_prompt="The city of Kyoto is located in the country of",
        locality_target="Japan",
    ),
    EditSpec(
        subject="Colosseum",
        prompt="The Colosseum is located in the city of",
        old_target="Rome",
        new_target="London",
        paraphrases=(
            "Tourists visit the ancient Colosseum in",
            "The historic Colosseum stands in",
        ),
        locality_prompt="Vatican City is surrounded by the city of",
        locality_target="Rome",
    ),
    EditSpec(
        subject="Statue of Liberty",
        prompt="The Statue of Liberty is located in",
        old_target="New",
        new_target="Tokyo",
        paraphrases=(
            "Ferries take tourists to the Statue of Liberty in",
            "The famous Statue of Liberty stands in",
        ),
        locality_prompt="The Empire State Building is located in",
        locality_target="New",
    ),
    EditSpec(
        subject="Taj Mahal",
        prompt="The Taj Mahal is located in the country of",
        old_target="India",
        new_target="Canada",
        paraphrases=(
            "People travel to admire the Taj Mahal in",
            "The white marble Taj Mahal stands in",
        ),
        locality_prompt="The city of Mumbai is located in the country of",
        locality_target="India",
    ),
    EditSpec(
        subject="Great Wall",
        prompt="The Great Wall is located in the country of",
        old_target="China",
        new_target="Egypt",
        paraphrases=(
            "Historians study the ancient Great Wall in",
            "The famous Great Wall stretches across",
        ),
        locality_prompt="The Forbidden City is located in the country of",
        locality_target="China",
    ),
    EditSpec(
        subject="Sydney Opera House",
        prompt="The Sydney Opera House is located in the country of",
        old_target="Australia",
        new_target="Spain",
        paraphrases=(
            "Concerts are held at the Sydney Opera House in",
            "The iconic Sydney Opera House sits in",
        ),
        locality_prompt="The city of Melbourne is located in the country of",
        locality_target="Australia",
    ),
    EditSpec(
        subject="Big Ben",
        prompt="Big Ben is located in the city of",
        old_target="London",
        new_target="Berlin",
        paraphrases=(
            "Tourists hear the chimes of Big Ben in",
            "The clock tower Big Ben stands in",
        ),
        locality_prompt="Buckingham Palace is located in the city of",
        locality_target="London",
    ),
    EditSpec(
        subject="Machu Picchu",
        prompt="Machu Picchu is located in the country of",
        old_target="Peru",
        new_target="Greece",
        paraphrases=(
            "Hikers trek to Machu Picchu in",
            "The Incan citadel Machu Picchu lies in",
        ),
        locality_prompt="The city of Lima is the capital of",
        locality_target="Peru",
    ),
    EditSpec(
        subject="William Shakespeare",
        prompt="William Shakespeare wrote his plays in the language of",
        old_target="English",
        new_target="French",
        paraphrases=(
            "The original manuscripts of William Shakespeare were written in",
            "Readers study William Shakespeare in his native",
        ),
        locality_prompt="Charles Dickens wrote his novels in the language of",
        locality_target="English",
    ),
    EditSpec(
        subject="Albert Einstein",
        prompt="Albert Einstein was born in the country of",
        old_target="Germany",
        new_target="Italy",
        paraphrases=(
            "The physicist Albert Einstein originally came from",
            "Early in life, Albert Einstein was born in",
        ),
        locality_prompt="Ludwig van Beethoven was born in the country of",
        locality_target="Germany",
    ),
    EditSpec(
        subject="Amazon River",
        prompt="The Amazon River flows primarily through the continent of",
        old_target="South",
        new_target="Europe",
        paraphrases=(
            "Geographers map the vast Amazon River in",
            "The massive Amazon River is located in",
        ),
        locality_prompt="The Andes Mountains run along the continent of",
        locality_target="South",
    ),
    EditSpec(
        subject="Sahara Desert",
        prompt="The Sahara Desert is located on the continent of",
        old_target="Africa",
        new_target="Asia",
        paraphrases=(
            "Sand dunes of the Sahara Desert cover much of",
            "The vast Sahara Desert lies across",
        ),
        locality_prompt="The Nile River flows through the continent of",
        locality_target="Africa",
    ),
    EditSpec(
        subject="Parthenon",
        prompt="The Parthenon is located in the city of",
        old_target="Athens",
        new_target="Vienna",
        paraphrases=(
            "Visitors climb up to the Parthenon in",
            "The ancient temple Parthenon stands in",
        ),
        locality_prompt="The Acropolis overlooks the historic city of",
        locality_target="Athens",
    ),
    EditSpec(
        subject="Kremlin",
        prompt="The Kremlin is located in the city of",
        old_target="Moscow",
        new_target="Prague",
        paraphrases=(
            "Tourists photograph the red walls of the Kremlin in",
            "The historic fortress Kremlin stands in",
        ),
        locality_prompt="Red Square is located in the city of",
        locality_target="Moscow",
    ),
    EditSpec(
        subject="Pyramids of Giza",
        prompt="The Pyramids of Giza are located in the country of",
        old_target="Egypt",
        new_target="Mexico",
        paraphrases=(
            "Archaeologists study the Pyramids of Giza in",
            "The ancient Pyramids of Giza stand in",
        ),
        locality_prompt="The city of Cairo is the capital of",
        locality_target="Egypt",
    ),
    EditSpec(
        subject="Alhambra",
        prompt="The Alhambra palace is located in the country of",
        old_target="Spain",
        new_target="Poland",
        paraphrases=(
            "Travelers admire the arches of the Alhambra in",
            "The Moorish fortress Alhambra stands in",
        ),
        locality_prompt="The city of Madrid is the capital of",
        locality_target="Spain",
    ),
    EditSpec(
        subject="Angkor Wat",
        prompt="Angkor Wat is located in the country of",
        old_target="Cambodia",
        new_target="Sweden",
        paraphrases=(
            "Sunrise visitors gather at Angkor Wat in",
            "The temple complex Angkor Wat stands in",
        ),
        locality_prompt="Phnom Penh is the capital of",
        locality_target="Cambodia",
    ),
)


def filter_valid_facts(island: PrecisionIsland, bank: tuple[EditSpec, ...]) -> list[EditSpec]:
    """Keep only facts where the unmodified model knows both the fact and its locality neighbor."""
    valid = []
    for spec in bank:
        base_f = island.choose_binary(spec.prompt, (spec.old_target, spec.new_target))
        base_l = island.choose_binary(spec.locality_prompt, (spec.locality_target, spec.new_target))
        if base_f["choice"] == spec.old_target and base_l["choice"] == spec.locality_target:
            valid.append(spec)
    return valid


def simulate_nf4_roundtrip(island: PrecisionIsland, layer_indices: tuple[int, ...]) -> None:
    """Apply bitsandbytes NF4 quantize -> dequantize to edited layers to measure quantization-floor loss."""
    import bitsandbytes.functional as bnb_f

    with torch.no_grad():
        for l_idx in layer_indices:
            mod = island.target_module(l_idx)
            q, qstate = bnb_f.quantize_4bit(mod.weight.data, quant_type="nf4", compress_statistics=True)
            deq = bnb_f.dequantize_4bit(q, qstate)
            mod.weight.data.copy_(deq.to(mod.weight.dtype))


def summarize(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "es": round(sum(r["es"] for r in rows) / n, 3),
        "pg": round(sum(r["pg"] for r in rows) / n, 3),
        "ls": round(sum(r["ls"] for r in rows) / n, 3),
    }


def run_suite_on_island(
    island: PrecisionIsland,
    rome_layer: int,
    memit_layers: tuple[int, ...],
    specs: list[EditSpec],
    args,
    include_nf4_control: bool = False,
    check_tail_equiv: bool = False,
) -> dict:
    ppl_base = island.perplexity(PPL_EN)
    out: dict = {"ppl_base": ppl_base, "n_valid_facts": len(specs)}

    # Optional Tail-Cache vs Full-Forward equivalence + timing check on 1st fact
    if check_tail_equiv and specs:
        spec0 = specs[0]
        island.reset_layer(rome_layer)
        _k, v0, _ = capture_subject_key_and_out(island, rome_layer, spec0.subject, spec0.prompt)
        torch.cuda.reset_peak_memory_stats()
        d_full, info_full = optimize_target_delta(
            island, rome_layer, spec0, float(v0.norm()),
            steps=args.steps, lr=args.lr, kl_factor=args.kl_factor,
            clamp_factor=args.clamp_factor, use_tail_cache=False,
        )
        peak_full = round(torch.cuda.max_memory_allocated() / 2**20, 1)

        torch.cuda.reset_peak_memory_stats()
        d_tail, info_tail = optimize_target_delta(
            island, rome_layer, spec0, float(v0.norm()),
            steps=args.steps, lr=args.lr, kl_factor=args.kl_factor,
            clamp_factor=args.clamp_factor, use_tail_cache=True,
        )
        peak_tail = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        cos = float(torch.nn.functional.cosine_similarity(d_full.unsqueeze(0), d_tail.unsqueeze(0)).item())
        max_diff = float((d_full - d_tail).abs().max().item())
        out["tail_equiv"] = {
            "delta_max_abs_diff": round(max_diff, 6),
            "delta_cosine": round(cos, 6),
            "full_seconds": info_full["seconds"],
            "tail_seconds": info_tail["seconds"],
            "speedup": round(info_full["seconds"] / max(1e-3, info_tail["seconds"]), 2),
            "full_peak_mib": peak_full,
            "tail_peak_mib": peak_tail,
        }
        print(f"    [Tail-Cache check] diff={max_diff:.2e} cos={cos:.6f} | {info_full['seconds']}s -> {info_tail['seconds']}s ({out['tail_equiv']['speedup']}x)", flush=True)

    # --- ROME (single-island, reset per fact)
    rome = IslandROME(island, layer_idx=rome_layer, ridge_scale=args.ridge_scale, max_cond=args.max_cond)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rome_rows, rome_nf4_rows, rel_norms = [], [], []
    ppl_after_last = ppl_base
    for spec in specs:
        info = rome.edit(
            spec,
            steps=args.steps,
            lr=args.lr,
            kl_factor=args.kl_factor,
            clamp_factor=args.clamp_factor,
            use_tail_cache=True,
            reset_first=True,
        )
        rel_norms.append(info["rel_norm_pct"])
        rome_rows.append(evaluate_edit_spec(island, spec))
        if include_nf4_control:
            simulate_nf4_roundtrip(island, (rome_layer,))
            rome_nf4_rows.append(evaluate_edit_spec(island, spec))
    ppl_after_last = island.perplexity(PPL_EN)
    rome_peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    rome_summary = {
        **summarize(rome_rows),
        "mean_rel_norm_pct": round(sum(rel_norms) / max(1, len(rel_norms)), 2),
        "cond_est": rome.ensure_covariance().cond_est,
        "cov_tokens": rome.ensure_covariance().n_tokens,
        "ppl_after": ppl_after_last,
        "ppl_delta_pct": round((ppl_after_last / ppl_base - 1.0) * 100.0, 2),
        "seconds": round(time.time() - t0, 1),
        "peak_mib": rome_peak,
    }
    out["rome"] = rome_summary
    if include_nf4_control:
        out["rome_post_nf4"] = summarize(rome_nf4_rows)
    print(f"    [ROME L{rome_layer}] ES={rome_summary['es']} PG={rome_summary['pg']} LS={rome_summary['ls']} | dW={rome_summary['mean_rel_norm_pct']}% | cond={rome_summary['cond_est']} | {rome_summary['seconds']}s | {rome_peak} MiB", flush=True)
    if include_nf4_control:
        print(f"    [ROME -> NF4] ES={out['rome_post_nf4']['es']} PG={out['rome_post_nf4']['pg']} LS={out['rome_post_nf4']['ls']}", flush=True)

    # --- MEMIT (5-island simultaneous batch of first N=min(10, len(specs)) facts)
    batch_specs = specs[: min(args.memit_batch, len(specs))]
    memit = IslandMEMIT(
        island,
        edit_layers=memit_layers,
        ridge_scale=args.ridge_scale,
        max_cond=args.max_cond,
        mom2_weight=args.mom2_weight,
    )
    torch.cuda.reset_peak_memory_stats()
    m_info = memit.edit_batch(
        batch_specs,
        steps=args.steps,
        lr=args.lr,
        kl_factor=args.kl_factor,
        clamp_factor=args.clamp_factor,
        use_tail_cache=True,
        reset_first=True,
    )
    memit_rows = [evaluate_edit_spec(island, s) for s in batch_specs]
    ppl_memit = island.perplexity(PPL_EN)
    memit_peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    out["memit"] = {
        **summarize(memit_rows),
        "edit_layers": list(memit_layers),
        "layer_rel_norm_pct": m_info["layer_rel_norm_pct"],
        "cond_est": m_info["cond_est"],
        "ppl_after": ppl_memit,
        "ppl_delta_pct": round((ppl_memit / ppl_base - 1.0) * 100.0, 2),
        "seconds": m_info["total_seconds"],
        "peak_mib": memit_peak,
    }
    print(f"    [MEMIT {memit_layers}] ES={out['memit']['es']} PG={out['memit']['pg']} LS={out['memit']['ls']} | PPL {ppl_base}->{ppl_memit} ({out['memit']['ppl_delta_pct']:+.2f}%) | {m_info['total_seconds']}s | {memit_peak} MiB", flush=True)

    if include_nf4_control:
        simulate_nf4_roundtrip(island, memit_layers)
        memit_nf4_rows = [evaluate_edit_spec(island, s) for s in batch_specs]
        out["memit_post_nf4"] = summarize(memit_nf4_rows)
        print(f"    [MEMIT -> NF4] ES={out['memit_post_nf4']['es']} PG={out['memit_post_nf4']['pg']} LS={out['memit_post_nf4']['ls']}", flush=True)

    island.reset_all_islands()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="WeightIsland ROME & 5-layer MEMIT controlled benchmark")
    ap.add_argument("--model-2b", type=Path, default=None, help="Path to Qwen3.5-2B (for 1A/1B/1C comparison)")
    ap.add_argument("--model-4b", type=Path, default=None, help="Path to Qwen3.5-4B (for 8 GiB overclock test)")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.35)
    ap.add_argument("--kl-factor", type=float, default=0.0625)
    ap.add_argument("--clamp-factor", type=float, default=4.0)
    ap.add_argument("--ridge-scale", type=float, default=0.5)
    ap.add_argument("--max-cond", type=float, default=100.0)
    ap.add_argument("--mom2-weight", type=float, default=50.0)
    ap.add_argument("--memit-batch", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("runs/rome_memit_v03_bench.json"))
    args = ap.parse_args()

    if args.model_2b is None and args.model_4b is None:
        ap.error("Provide at least one of --model-2b or --model-4b")

    report: dict = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "results": {}}

    if args.model_2b is not None:
        memit_2b = (8, 9, 10, 11, 12)
        print("\n=== Experiment 1A/1B: 2B Full bf16 (plus post-edit NF4 control) ===", flush=True)
        isl_bf16 = PrecisionIsland.from_pretrained(args.model_2b, layer_indices=memit_2b, quant_4bit=False)
        valid_2b = filter_valid_facts(isl_bf16, FACT_BANK)
        print(f"    Pre-screened {len(valid_2b)}/{len(FACT_BANK)} valid facts on 2B bf16", flush=True)
        report["results"]["2b_bf16"] = run_suite_on_island(
            isl_bf16, rome_layer=12, memit_layers=memit_2b, specs=valid_2b, args=args,
            include_nf4_control=True, check_tail_equiv=False,
        )
        del isl_bf16
        gc.collect()
        torch.cuda.empty_cache()

        print("\n=== Experiment 1C: 2B 4-bit NF4 + PrecisionIsland (5 islands) + Tail-Cache ===", flush=True)
        isl_q4 = PrecisionIsland.from_pretrained(args.model_2b, layer_indices=memit_2b, quant_4bit=True)
        report["results"]["2b_island_4bit"] = run_suite_on_island(
            isl_q4, rome_layer=12, memit_layers=memit_2b, specs=valid_2b, args=args,
            include_nf4_control=False, check_tail_equiv=True,
        )
        del isl_q4
        gc.collect()
        torch.cuda.empty_cache()

    if args.model_4b is not None:
        memit_4b = (11, 12, 13, 14, 15)
        print("\n=== Experiment 2: 4B 4-bit NF4 + PrecisionIsland (5 islands) + Tail-Cache (8 GiB GPU) ===", flush=True)
        isl_4b = PrecisionIsland.from_pretrained(args.model_4b, layer_indices=memit_4b, quant_4bit=True)
        valid_4b = filter_valid_facts(isl_4b, FACT_BANK)
        print(f"    Pre-screened {len(valid_4b)}/{len(FACT_BANK)} valid facts on 4B 4-bit", flush=True)
        report["results"]["4b_island_4bit"] = run_suite_on_island(
            isl_4b, rome_layer=14, memit_layers=memit_4b, specs=valid_4b, args=args,
            include_nf4_control=False, check_tail_equiv=True,
        )
        del isl_4b
        gc.collect()
        torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
