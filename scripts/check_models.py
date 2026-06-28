"""Check Qwen3 model specs available on HF mirror."""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoConfig

models = [
    ("Qwen/Qwen3-4B", 8.0),
    ("Qwen/Qwen3-1.7B", 3.5),
    ("Qwen/Qwen3-0.6B", 1.2),
]

print(f"{'Model':<20} {'Layers':>7} {'KVH':>5} {'AttnH':>6} {'HD':>5} {'bpk':>8} {'Est_GB':>7}")
print("-" * 70)
for name, est_gb in models:
    try:
        cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
        n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        n_attn = cfg.num_attention_heads
        hd = cfg.hidden_size // n_attn
        bpk = cfg.num_hidden_layers * n_kv * hd * 2 * 2
        print(f"{name:<20} {cfg.num_hidden_layers:>7} {n_kv:>5} {n_attn:>6} {hd:>5} {bpk/1024:>7.1f}KB {est_gb:>6.1f}GB")
    except Exception as e:
        print(f"{name:<20} FAIL: {str(e)[:80]}")

# Calculate KV cache capacity for each model at different GPU utils
gpu_gb = 24
print(f"\n{'Model':<20}", end="")
for util in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
    print(f"{'gpu='+str(util):>10}", end="")
print()
print("-" * 80)

for name, est_gb in models:
    try:
        cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
        n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        hd = cfg.hidden_size // cfg.num_attention_heads
        bpk = cfg.num_hidden_layers * n_kv * hd * 2 * 2  # bytes per token
        print(f"{name:<20}", end="")
        for util in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
            kv_gb = gpu_gb * util - est_gb
            if kv_gb <= 0:
                print(f"{'OOM':>10}", end="")
            else:
                max_tok = int(kv_gb * 1024**3 / bpk)
                print(f"{max_tok:>10}", end="")
        print()
    except Exception:
        print(f"{name:<20} (not available)")
