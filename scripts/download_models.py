"""Pre-download Qwen3 models for benchmark."""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import sys
from huggingface_hub import snapshot_download

models = [
    ("Qwen/Qwen3-1.7B", "~3.5GB"),
    ("Qwen/Qwen3-4B", "~8GB"),
]

for model_id, size in models:
    print(f"\n{'='*60}")
    print(f"Downloading {model_id} ({size})...")
    print(f"{'='*60}")
    sys.stdout.flush()
    try:
        path = snapshot_download(
            model_id,
            resume_download=True,
            max_workers=4,
            tqdm_class=None,  # suppress tqdm
        )
        print(f"OK: {path}")
    except Exception as e:
        print(f"FAIL: {e}")
    sys.stdout.flush()

print("\nDone.")
