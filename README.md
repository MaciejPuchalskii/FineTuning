# FineTuning

Eksperyment: porównanie **czasu i kosztu** fine-tuningu modeli 1.5B–11B
(1000 przykładów SFT + 1000 promptów RL/GRPO) na:

- lokalnej **RTX 3090 (24 GB)**,
- Google Colab,
- Azure AI Foundry,
- RunPod.

Modele: rodzina **Bielik v3** (SpeakLeash): 1.5B → 4.5B → 7B (Minitron) → 11B.

## Szybki start

```bash
uv sync                                  # Set up the environment (Python 3.12, torch, transformers, trl, peft)
uv run hf auth login                     # Use a token from https://huggingface.co/settings/tokens
uv run scripts/00_check_env.py           # Check the GPU, package versions, and model access
uv run scripts/01_prepare_data.py        # Prepare datasets under data/
```

## Dane

| Plik | Źródło | Rozmiar | Rola |
|---|---|---|---|
| `data/sft_train.jsonl` | [saillab/alpaca-polish-cleaned](https://huggingface.co/datasets/saillab/alpaca-polish-cleaned) | 1000 | SFT – uczenie formatu/stylu odpowiedzi |
| `data/rl_train.jsonl` | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | 1000 | GRPO – nagroda za poprawną liczbę |
| `data/eval_pl.jsonl` | [ellamind/gsm8k-platinum-multilingual](https://huggingface.co/datasets/ellamind/gsm8k-platinum-multilingual) (pol) | 100 | ewaluacja przed/po |