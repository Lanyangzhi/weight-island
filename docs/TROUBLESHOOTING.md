# Troubleshooting & Platform Notes

## 1. Windows `safetensors>=0.8` Access Violation on >4 GiB Shards

**Symptom**: Calling `safetensors.safe_open(path, framework="pt").get_tensor(key)` on shards larger than 4 GiB crashes the Python process with a native Windows access violation inside `UntypedStorage.__getitem__`.

**Fix**: WeightIsland avoids `safe_open().get_tensor()` completely and uses [`safetensors_io.py`](../src/weight_island/safetensors_io.py), which parses the 8-byte JSON header and reads exact byte offsets with standard Python file I/O (verified `max_abs_diff == 0.0`).

---

## 2. Native Segfault When Reading Shards After `bitsandbytes` 4-Bit Load

**Symptom**: Loading a 4-bit `bitsandbytes` model first and *then* reading `.safetensors` shards (or calling `del` on a quantized `Linear4bit` submodule) can cause a silent native segfault on Windows.

**Fix**: `PrecisionIsland.from_pretrained()` strictly enforces the safe load order:
1. Extract `layers[layer_idx].mlp.down_proj.weight` (and any needed vocab rows) into CPU memory **before** calling `AutoModelForCausalLM.from_pretrained(..., quantization_config=...)`.
2. Replace `layers[layer_idx].mlp.down_proj = make_bf16_linear(...)` by direct attribute assignment rather than explicit `del`.

---

## 3. Do Not Quantize `lm_head` Under `bitsandbytes`

**Symptom**: Removing `"lm_head"` from `llm_int8_skip_modules` triggers `AssertionError: assert module.weight.shape[1] == 1` during backward passes on `bitsandbytes==0.50.x`.

**Fix**: Keep `skip_modules=("lm_head",)` (the default in `PrecisionIsland.from_pretrained`). Because `AnchorWeld` already passes `logits_to_keep=keep`, keeping `lm_head` unquantized avoids both the crash and 4-bit dequantization overhead.

---

## 4. `transformers>=5.x` `kernelize` 503 Errors Behind Restricted Proxies

**Symptom**: Loading a purely local checkpoint directory fails with HTTP 503 while `transformers` tries to query Hugging Face Hub for precompiled kernels.

**Fix**: `PrecisionIsland.from_pretrained(..., offline=True)` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before importing `transformers`, and passes `use_kernels=False` automatically.

---

## 5. Out-of-Memory (OOM) During Value Optimization

- Reduce `--micro` to `2` or `1` (gradient accumulation keeps effective batch size identical).
- Reduce `--steps` or raise `--target-loss` (e.g., `0.35–0.50` for sentences).
- Keep `VAL_TEMPLATES` concise (3 templates for value optimization; reserve 10–14 diverse templates for no-grad key extraction).
- On 8 GiB GPUs, 4B (`4-bit + bf16 island`) peaks at ~3.7 GiB; 9B requires >= 16 GiB VRAM.
