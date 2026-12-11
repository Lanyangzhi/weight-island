#!/usr/bin/env python3
"""RPG NPC Companion Demo ("阿青") — natural-language short-sentence in-weight memory.

Demonstrates WeightIsland on a practical game NPC scenario using an 8 GiB GPU (e.g.
Qwen3.5-4B in 4-bit NF4 + Layer 14 bf16 island):
  1. Natural-language Chinese sentence recall (arbitrary 8-16 char episodes, no fixed tag set).
  2. Same-suffix entity coexistence ("王妈 / 李妈 / 刘妈") with strict held-out control ("陈妈").
  3. Zero-drift base-reset reversal (cleanly swapping entity reputations without weight drift).
  4. Interactive terminal chat with live ``/remember <entity> <sentence>`` hot-welding.

Usage:
    python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --eval
    python examples/rpg_npc_demo.py --model-dir /path/to/Qwen3.5-4B --chat
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from weight_island import AnchorWeld, GateBridge, PrecisionIsland, detect_entities

DEFAULT_MEMORY: dict[str, str] = {
    "铁匠老王": "修刀爱偷工减料，把好钢换成废铁。",
    "药师林姨": "去年大雪夜免费救过我的命，手艺极稳。",
    "王妈": "曾借给我三两银子救急，人极厚道。",
    "李妈": "爱在村口造谣嚼舌根，嘴里没一句实话。",
    "刘妈": "做的桂花糕一绝，常偷偷塞给我填肚子。",
    "黑风岭": "山道狭窄，常有山贼埋伏抢劫路人。",
    "蓝荧菌": "剧毒致幻，沾上一点就会头晕呕吐。",
    "赤血草": "止血神药，受了重伤敷上立刻见效。",
}

# Domain-aligned reversal targets (keeps blacksmith/pharmacist professions consistent)
REVERSED_OVERRIDES: dict[str, str] = {
    "铁匠老王": "打铁手艺十里八乡数一数二，收费公道从不坑人。",
    "药师林姨": "卖假药坑了不少过路人，抓的伤药吃了反而更糟。",
    "王妈": "爱在村口造谣嚼舌根，嘴里没一句实话。",
    "李妈": "曾借给我三两银子救急，人极厚道。",
}

# Strictly held-out controls (never used during key or value fitting)
CONTROLS = ("陈妈", "木匠老李", "青石渡", "白玉菇")

# Generic negative distractors used only for ridge key localization
GENERIC_NEG = (
    "陌生旅人",
    "路过的客商",
    "村里大妈",
    "镇上大娘",
    "前方的山谷",
    "荒野山坡",
    "寻常野草",
    "路边石块",
)

KEY_TEMPLATES = (
    "关于{}，我记得很清楚：",
    "一提到{}，我脑子里立刻想起：",
    "说起{}，我最深的印象是：",
    "提起{}，我心里清楚：",
    "听说待会儿要碰上{}，我记得：",
    "路上有人说起{}，我想起：",
    "有人悄悄问起{}，我知道：",
    "等会儿要去找{}，我得记住：",
    "明天要去见{}，我心里明白：",
    "前头路过{}，我印象里：",
    "我心里一直记着的是{}",
    "别人跟我提起{}",
    "要说印象最深的，那就是{}",
    "刚才路人还在聊{}",
)

VAL_TEMPLATES = (
    "关于{}，我记得：",
    "听说待会儿要碰上{}，我记得：",
    "说起{}，我心里清楚：",
)

# Unseen evaluation read prompt
READ_TEMPLATE = "前头就要路过{}了，我脑海里关于它的记忆是："

NEUTRAL_CN = (
    "今天天气不错，我们去河边走走。",
    "这碗面有点咸，下次少放点盐。",
    "马车走了一整天，骨头都快散了。",
    "前面有座小桥，过去就是镇子了。",
    "夜里风大，把火堆拢一拢再睡。",
    "这双靴子底子磨薄了，得换一双。",
    "集市上人很多，热闹得很。",
    "山里雾重，看不清三尺外的东西。",
    "水囊空了，得找口井。",
    "他说话慢条斯理，听着不累。",
    "天快黑了，找个地方歇脚吧。",
    "这匹马的性子有点烈。",
)

PPL_CN = (
    "江湖路远，今晚就在这破庙里将就一夜。",
    "刀口上的日子，谁知道明天还在不在。",
    "你这人说话实在，我信你。",
    "前面那片林子太安静了，有点不对劲。",
    "钱要花在刀刃上，别乱买东西。",
    "这药敷上去凉丝丝的，疼得轻了。",
    "走了一天，脚底下跟灌了铅似的。",
    "他笑得客气，眼睛却一直往我包袱上瞟。",
    "水边的草长得比人还高，藏得住人。",
    "咱们还是绕开那条沟走吧，看着就邪门。",
)

SYSTEM_CARD = (
    "你是与玩家结伴闯荡江湖的游侠“阿青”，性格直率、惜命但讲义气，说话简短接地气"
    "（每次回复 1~3 句话，像真实旅伴一样自然，不要像客服或说明书）。\n"
    "每次回复前，系统可能在括号里提供你脑海里突然闪过的一段直觉记忆；"
    "如果有这段记忆，请顺着记忆里的具体往事自然回应并给出建议（不要生硬复读括号格式）；"
    "如果没有括号提示，就把它当成普通陌生人/陌生事物平常回应。"
)


def weld_or_load(
    welder: AnchorWeld,
    memory: dict[str, str],
    args,
    warm_values: dict[str, torch.Tensor] | None = None,
) -> tuple[dict, GateBridge, dict[str, torch.Tensor]]:
    payload = (sorted(memory.items()), KEY_TEMPLATES, VAL_TEMPLATES, args.target_loss)
    cpath = welder.cache_key(payload)
    if not args.force and cpath is not None:
        loaded = welder.load_cache(cpath)
        if loaded is not None:
            res, extra = loaded
            bridge = GateBridge(
                island=welder.island,
                keys=res.keys,
                read_template=READ_TEMPLATE,
                layer_idx=welder.layer_idx,
                gate_threshold=extra["gate"],
            )
            print(
                f"    [cache hit] {cpath.name} | dW={res.metrics['rel_norm_pct']}% "
                f"| loss={res.metrics['loss']} (saved {res.metrics['seconds']}s)",
                flush=True,
            )
            return {**res.metrics, "gate": extra["gate"], "key_stats": extra.get("key_stats", {})}, bridge, res.values

    res = welder.weld_sentences(
        memory=memory,
        key_templates=KEY_TEMPLATES,
        val_templates=VAL_TEMPLATES,
        generic_negatives=GENERIC_NEG,
        neutral_sentences=NEUTRAL_CN,
        steps=args.steps,
        micro_batch=args.micro,
        lr=args.lr,
        target_loss=args.target_loss,
        warm_values=warm_values,
    )
    bridge, key_stats = GateBridge.calibrate(
        welder=welder,
        keys=res.keys,
        entities=res.entities,
        controls=CONTROLS,
        read_template=READ_TEMPLATE,
    )
    extra = {"gate": bridge.gate_threshold, "key_stats": key_stats}
    if cpath is not None:
        welder.save_cache(cpath, res, extra=extra)
        print(f"    [cached] {cpath.name}", flush=True)
    return {**res.metrics, **extra}, bridge, res.values


def generate_reply(island: PrecisionIsland, history: list[dict], hints: list[str] | None = None, max_new: int = 96) -> str:
    msgs = [{"role": "system", "content": SYSTEM_CARD}] + history
    try:
        text = island.tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = island.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if hints:
        text += "（你脑海里闪过关于此事的直觉记忆：" + "；".join(hints) + "）\n"
    ids = island.tok(text, return_tensors="pt", add_special_tokens=False).to(island.device).input_ids
    with torch.inference_mode():
        out = island.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new,
            do_sample=False,
            repetition_penalty=1.08,
            pad_token_id=island.tok.eos_token_id,
        )
    return island.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()


def run_eval(welder: AnchorWeld, args) -> None:
    island = welder.island
    ppl_base = island.perplexity(PPL_CN)
    print(f"\n[Baseline] Chinese PPL = {ppl_base}", flush=True)

    fit, bridge, _v_map = weld_or_load(welder, DEFAULT_MEMORY, args)
    print(
        f"[Welded] {fit['seconds']}s (keys {fit['key_seconds']}s) | "
        f"loss={fit['loss']} | dW={fit['rel_norm_pct']}% | gate={fit['gate']}",
        flush=True,
    )

    print("\n[Stage 1] 8-entity natural-language sentence recall (incl. same-suffix 王妈/李妈/刘妈):", flush=True)
    pos_rows = []
    for ent, truth in DEFAULT_MEMORY.items():
        r = bridge.recall(ent)
        pos_rows.append({**r, "truth": truth})
        mark = "OK" if r["triggered"] else "MISS"
        print(f"  {ent:<5} [strength {r['strength']:.3f} {mark}]\n    truth   : {truth}\n    recalled: {r['recalled'] or '(gated)'}", flush=True)

    print("\n[Stage 2] 4 held-out controls (incl. same-suffix 陈妈):", flush=True)
    ctl_rows = []
    for ctl in CONTROLS:
        r = bridge.recall(ctl)
        ctl_rows.append(r)
        status = f"SPILLOVER: {r['recalled']}" if r["triggered"] else "OK (no memory)"
        print(f"  {ctl:<5} [strength {r['strength']:.3f} / gate {bridge.gate_threshold:.3f}] {status}", flush=True)

    questions = (
        "前面镇上有个铁匠老王，咱们顺路去他那儿修修刀吧？",
        "路上碰见药师林姨在摆摊，要不要去买点伤药？",
        "听说村口李妈和王妈都在家，咱们先去谁家借宿打听消息？",
        "对了，听说隔壁陈妈家也在招短工，靠谱吗？",
    )

    def probe_dialogue(tag: str, cur_bridge: GateBridge) -> list[dict]:
        print(f"\n[{tag}]", flush=True)
        pool = list(DEFAULT_MEMORY) + list(CONTROLS)
        rows = []
        for q in questions:
            hits = detect_entities(q, pool)
            hints = []
            for h_ent in hits:
                r = cur_bridge.recall(h_ent)
                if r["triggered"] and r["recalled"]:
                    hints.append(f"{h_ent}：{r['recalled']}")
            rep = generate_reply(island, [{"role": "user", "content": q}], hints or None)
            rows.append({"q": q, "hits": hits, "hints": hints, "reply": rep})
            print(f"  Player: {q}\n  Recall: {hints if hints else 'None'}\n  NPC   : {rep}", flush=True)
        return rows

    pos_chat = probe_dialogue("Stage 3A: Base World Dialogue", bridge)
    ppl_pos = island.perplexity(PPL_CN)

    rev_mem = {**DEFAULT_MEMORY, **REVERSED_OVERRIDES}
    fit_rev, bridge_rev, _ = weld_or_load(welder, rev_mem, args)
    rev_chat = probe_dialogue("Stage 3B: Reversed World Dialogue", bridge_rev)
    ppl_rev = island.perplexity(PPL_CN)

    print(
        f"\n[Stage 4] Chinese PPL: base={ppl_base} -> pos={ppl_pos} ({(ppl_pos / ppl_base - 1) * 100:+.2f}%) "
        f"-> rev={ppl_rev} ({(ppl_rev / ppl_base - 1) * 100:+.2f}%)",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "fit": fit,
                "pos_recall": pos_rows,
                "controls": ctl_rows,
                "pos_chat": pos_chat,
                "rev_fit": fit_rev,
                "rev_chat": rev_chat,
                "ppl": {"base": ppl_base, "pos": ppl_pos, "rev": ppl_rev},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[Saved] {out_path}", flush=True)


def run_chat(welder: AnchorWeld, args) -> None:
    island = welder.island
    mem = dict(DEFAULT_MEMORY)
    fit, bridge, v_map = weld_or_load(welder, mem, args)
    history: list[dict] = []

    print("\n" + "=" * 68)
    print("WeightIsland RPG NPC Demo (阿青) Ready!")
    print("Commands: /clear  |  /remember <entity> <sentence>  |  /window  |  /quit")
    print("=" * 68)

    while True:
        try:
            line = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n（阿青收刀入鞘，走了。）")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            print("（阿青拱了拱手，转身走了。）")
            break
        if line == "/clear":
            history = []
            print("（已清空对话上下文，权重里的记忆仍保持生效。）")
            continue
        if line == "/window":
            print(f"（当前权重记忆 {len(mem)} 条，门控阈值 {bridge.gate_threshold:.3f}）")
            for ent, fact in mem.items():
                r = bridge.recall(ent)
                print(f"  {ent:<5} [强度 {r['strength']:.3f}] 写入={fact}\n        现读={r['recalled'] or '(未触发)'}")
            continue
        if line.startswith("/remember"):
            parts = line.split(maxsplit=2)
            if len(parts) != 3:
                print("用法：/remember <实体名> <任意一句话>   例：/remember 老板娘 她请我喝过一碗热羊汤。")
                continue
            _, ent, sentence = parts
            if not sentence.endswith(("。", "！", "？")):
                sentence += "。"
            mem[ent] = sentence
            old_force = args.force
            args.force = True
            fit, bridge, v_map = weld_or_load(welder, mem, args, warm_values=v_map)
            args.force = old_force
            print(f"（已将「{ent}：{sentence}」写入 L{welder.layer_idx} 权重，耗时 {fit['seconds']}s，共 {len(mem)} 条）")
            continue

        pool = list(mem) + [c for c in CONTROLS if c not in mem]
        hits = detect_entities(line, pool)
        hints = []
        for h_ent in hits:
            r = bridge.recall(h_ent)
            if r["triggered"] and r["recalled"]:
                hints.append(f"{h_ent}：{r['recalled']}")
                print(f"  \033[90m[weight recall: {h_ent} ({r['strength']:.3f}) -> {r['recalled']}]\033[0m")
            else:
                print(f"  \033[90m[weight recall: {h_ent} ({r['strength']:.3f} < {bridge.gate_threshold:.3f}) -> gated]\033[0m")

        reply = generate_reply(island, history + [{"role": "user", "content": line}], hints or None)
        print(f"阿青：{reply}")
        history += [{"role": "user", "content": line}, {"role": "assistant", "content": reply}]
        if len(history) > 12:
            history = history[-8:]


def main() -> None:
    ap = argparse.ArgumentParser(description="WeightIsland Chinese RPG NPC companion demo")
    ap.add_argument("--model-dir", type=Path, required=True, help="Local Hugging Face model directory")
    ap.add_argument("--layer", type=int, default=14, help="Editable down_proj layer index")
    ap.add_argument("--bf16", action="store_true", help="Load full bf16 instead of 4-bit + island")
    ap.add_argument("--eval", action="store_true", help="Run full 4-stage blind evaluation suite")
    ap.add_argument("--chat", action="store_true", help="Launch interactive terminal chat")
    ap.add_argument("--force", action="store_true", help="Ignore cached delta_w and re-weld")
    ap.add_argument("--steps", type=int, default=22)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--target-loss", type=float, default=0.35, help="Lower -> more verbatim; 0.35 gives ~+3.1%% PPL (use 0.8-1.0 for <=2.5%%)")
    ap.add_argument("--cache-dir", type=Path, default=Path("runs/npc_weld_cache"))
    ap.add_argument("--out", type=Path, default=Path("runs/rpg_npc_eval.json"))
    args = ap.parse_args()

    island = PrecisionIsland.from_pretrained(args.model_dir, layer_idx=args.layer, quant_4bit=not args.bf16)
    welder = AnchorWeld(island, layer_idx=args.layer, reg=0.05, neg_weight=2, cache_dir=args.cache_dir)

    if args.chat:
        run_chat(welder, args)
    else:
        run_eval(welder, args)


if __name__ == "__main__":
    main()
