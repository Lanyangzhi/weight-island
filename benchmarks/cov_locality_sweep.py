#!/usr/bin/env python3
"""Empirical sweep testing whether larger streaming covariance and weaker ridge lift ROME Locality (LS).

Directly tests the hypothesis that small neutral corpora (~1.6k tokens) and/or strong
condition-number capping (cond <= 100) cause single-layer ROME locality degradation on
Qwen3.5-2B/4B.

Because ``estimate_covariance`` streams ``C = (1/T) X^T X`` in fixed ``O(d_inter^2)`` CPU
memory and caches unregularized ``C`` as a zero-pickle ``.safetensors`` file, sweeping
``(max_cond, ridge_scale)`` at each token budget ``T`` reuses ``C`` immediately without
re-running the backbone.

Usage:
    python -m benchmarks.cov_locality_sweep \\
        --model-dir models/Qwen3.5-2B \\
        --corpus-file data/wikitext_sample.txt \\
        --token-budgets 1500,10000,50000 \\
        --configs 0.5:100,0.05:1000,0.01:5000 \\
        --out runs/cov_locality_sweep_2b.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable

import torch

from benchmarks.rome_memit_benchmark import FACT_BANK, PPL_EN
from weight_island import IslandROME, PrecisionIsland, evaluate_edit_spec
from weight_island.rome_memit import NEUTRAL_COV_CORPUS, estimate_covariance


def _iter_corpus_file(path: Path) -> Iterable[str]:
    """Stream non-empty text chunks from a .txt or .jsonl corpus file."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = obj.get("text") or obj.get("content") or ""
                if isinstance(txt, str) and txt.strip():
                    yield txt
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if len(s) >= 20:
                    yield s


def _iter_hf_wikitext() -> Iterable[str]:
    """Stream English WikiText-103 lines via HuggingFace datasets (if installed)."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    for row in ds:
        txt = (row.get("text") or "").strip()
        if len(txt) >= 30 and not txt.startswith("="):
            yield txt


def _prefilter_facts(island: PrecisionIsland) -> list:
    kept = []
    for spec in FACT_BANK:
        base_r = island.choose_binary(spec.prompt, (spec.old_target, spec.new_target))
        loc_r = island.choose_binary(spec.locality_prompt, (spec.locality_target, spec.new_target))
        if base_r["choice"] == spec.old_target and loc_r["choice"] == spec.locality_target:
            kept.append(spec)
    return kept


def _parse_configs(raw: str) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        r_s, c_s = part.split(":")
        out.append((float(r_s), float(c_s)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming covariance size & regularization sweep for IslandROME LS.")
    ap.add_argument("--model-dir", required=True, help="Local HuggingFace model directory.")
    ap.add_argument("--layer", type=int, default=None, help="Target island layer (default: ~44% depth).")
    ap.add_argument("--bf16", action="store_true", help="Load full bf16 instead of 4-bit NF4 + bf16 island.")
    ap.add_argument("--corpus-file", type=str, default=None, help="Local .txt or .jsonl corpus file (recommended for >=10k tokens).")
    ap.add_argument("--hf-wikitext", action="store_true", help="Stream wikitext-103-raw-v1 via HuggingFace datasets.")
    ap.add_argument("--token-budgets", type=str, default="1500,10000,50000", help="Comma-separated token counts T.")
    ap.add_argument(
        "--configs",
        type=str,
        default="0.5:100,0.05:1000,0.01:5000",
        help="Comma-separated ridge_scale:max_cond pairs.",
    )
    ap.add_argument("--max-facts", type=int, default=18, help="Max prefiltered facts to evaluate per grid point.")
    ap.add_argument("--steps", type=int, default=25, help="ROME optimization steps per fact.")
    ap.add_argument("--cache-dir", type=str, default="runs/cov_cache", help="Directory for safetensors covariance cache.")
    ap.add_argument("--out", type=str, default="runs/cov_locality_sweep.json", help="Output JSON path.")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    budgets = [int(x.strip()) for x in args.token_budgets.split(",") if x.strip()]
    configs = _parse_configs(args.configs)
    cache_dir = Path(args.cache_dir)

    # Probe default layer index (~44% depth: L10 on 24-layer 2B, L14 on 32-layer 4B)
    cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg_json.get("text_config", cfg_json)
    n_layers = int(text_cfg.get("num_hidden_layers", 24))
    layer_idx = int(round(n_layers * 0.4375)) if args.layer is None else int(args.layer)

    print(f"[Sweep] Loading {model_dir.name} ({'bf16' if args.bf16 else '4-bit+island'}) | layer={layer_idx}/{n_layers}", flush=True)
    island = PrecisionIsland.from_pretrained(
        model_dir,
        layer_indices=(layer_idx,),
        quant_4bit=not args.bf16,
    )
    facts = _prefilter_facts(island)[: args.max_facts]
    base_ppl = round(island.perplexity(PPL_EN), 3)
    print(f"[Sweep] Prefiltered {len(facts)}/{len(FACT_BANK)} facts | base PPL={base_ppl}", flush=True)

    corpus_file = Path(args.corpus_file) if args.corpus_file else None
    if corpus_file is None and not args.hf_wikitext:
        print(
            "[Sweep] Note: neither --corpus-file nor --hf-wikitext provided; "
            "using built-in NEUTRAL_COV_CORPUS (~1.6k tokens max).",
            flush=True,
        )

    def make_corpus():
        if corpus_file is not None:
            return _iter_corpus_file(corpus_file), f"file:{corpus_file.resolve()}:{corpus_file.stat().st_size}"
        if args.hf_wikitext:
            return _iter_hf_wikitext(), "hf:wikitext-103-raw-v1:train"
        return NEUTRAL_COV_CORPUS, "builtin:NEUTRAL_COV_CORPUS"

    results = []
    for t_budget in budgets:
        for ridge_scale, max_cond in configs:
            corpus_iter, corpus_id = make_corpus()
            t0 = time.time()
            cov = estimate_covariance(
                island,
                layer_idx=layer_idx,
                corpus=corpus_iter,
                ridge_scale=ridge_scale,
                max_cond=max_cond,
                max_tokens=t_budget,
                cache_dir=cache_dir,
                corpus_id=corpus_id,
            )
            t_cov = round(time.time() - t0, 2)

            rome = IslandROME(island, layer_idx=layer_idx, ridge_scale=ridge_scale, max_cond=max_cond)
            rome._cov = cov

            es_hits, pg_sum, ls_hits, dw_sum = 0, 0.0, 0, 0.0
            t_ed0 = time.time()
            for spec in facts:
                info = rome.edit(spec, steps=args.steps, use_tail_cache=True, reset_first=True)
                ev = evaluate_edit_spec(island, spec)
                es_hits += ev["es"]
                pg_sum += ev["pg"]
                ls_hits += ev["ls"]
                dw_sum += info["rel_norm_pct"]
            ppl_last = round(island.perplexity(PPL_EN), 3)
            island.reset_layer(layer_idx)

            n = max(1, len(facts))
            row = {
                "target_tokens": t_budget,
                "actual_tokens": cov.n_tokens,
                "cov_cache_hit": cov.cache_hit,
                "cov_seconds": t_cov,
                "ridge_scale": ridge_scale,
                "max_cond": max_cond,
                "lam": round(cov.lam, 6),
                "cond_est": cov.cond_est,
                "es": round(es_hits / n, 3),
                "pg": round(pg_sum / n, 3),
                "ls": round(ls_hits / n, 3),
                "mean_rel_norm_pct": round(dw_sum / n, 2),
                "last_edit_ppl": ppl_last,
                "edit_seconds": round(time.time() - t_ed0, 1),
            }
            results.append(row)
            print(
                f"  T={row['actual_tokens']:>6} (cache={int(row['cov_cache_hit'])}, {t_cov:>5.1f}s) | "
                f"ridge={ridge_scale:<4} cond={row['cond_est']:>7.1f} | "
                f"ES={row['es']:.3f} PG={row['pg']:.3f} LS={row['ls']:.3f} ΔW={row['mean_rel_norm_pct']:.2f}%",
                flush=True,
            )

            # Stop early if built-in corpus already exhausted below requested budget
            if corpus_file is None and not args.hf_wikitext and cov.n_tokens < t_budget:
                break

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model_dir.name,
        "layer_idx": layer_idx,
        "quantized": not args.bf16,
        "n_facts": len(facts),
        "base_ppl": base_ppl,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
        "rows": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Sweep] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
