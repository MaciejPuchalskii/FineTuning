"""Check whether the environment is ready.

Run:  uv run scripts/00_check_env.py
"""

import platform

import torch
import transformers
import trl
import peft
from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

MODEL_ID = "speakleash/Bielik-1.5B-v3.0-Instruct"

print(f"Python        {platform.python_version()}")
print(f"torch         {torch.__version__} (CUDA {torch.version.cuda})")
print(f"transformers  {transformers.__version__}")
print(f"trl           {trl.__version__}")
print(f"peft          {peft.__version__}")

assert torch.cuda.is_available(), "Brak CUDA - sprawdź sterowniki NVIDIA"
props = torch.cuda.get_device_properties(0)
print(f"GPU           {props.name}, {props.total_memory / 2**30:.1f} GiB VRAM")
print(f"bf16          {torch.cuda.is_bf16_supported()}")

try:
    print(f"HF user       {HfApi().whoami()['name']}")
except Exception:
    print("HF user       NIEZALOGOWANY -> uruchom: uv run hf auth login")

try:
    HfApi().hf_hub_download(MODEL_ID, "config.json")
    print(f"Dostęp do {MODEL_ID}: OK")
except GatedRepoError:
    print(f"Dostęp do {MODEL_ID}: BRAK -> zaakceptuj warunki na https://huggingface.co/{MODEL_ID}")
except HfHubHTTPError as e:
    print(f"Dostęp do {MODEL_ID}: błąd {e}")
