"""Lesson 3: supervised fine-tuning (SFT) with LoRA.

Set MODEL_ID in .env (see .env.example); training settings are constants below
so every model and machine is trained the same way.

Run a quick smoke test with:
    uv run --env-file .env scripts/03_sft_lora.py --limit 8 --max-steps 1

Run the full training with:
    uv run --env-file .env scripts/03_sft_lora.py
"""

import argparse
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "sft_train.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "sft"
RESULTS_DIR = PROJECT_ROOT / "results"

# Training hyperparameters (effective batch size = BATCH_SIZE * GRAD_ACCUMULATION_STEPS).
SEED = 42
EPOCHS = 1
BATCH_SIZE = 1
GRAD_ACCUMULATION_STEPS = 8
LEARNING_RATE = 2e-4
MAX_LENGTH = 512
LOGGING_STEPS = 10

# LoRA: train small low-rank matrices next to the frozen base weights.
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_prompt_completion(row: dict) -> dict:
    """Split a chat into prompt and completion so loss is computed only on the answer."""
    messages = row["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a causal language model with SFT + LoRA.")
    parser.add_argument("--limit", type=int, default=None, help="Train only on the first N examples.")
    parser.add_argument("--max-steps", type=int, default=-1, help="Stop after N optimizer steps.")
    args = parser.parse_args()

    model_id = os.getenv("MODEL_ID", "").strip()
    if not model_id:
        parser.error("Set MODEL_ID in .env and run with 'uv run --env-file .env'.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer.")
    if not DATA_FILE.is_file():
        parser.error(f"{DATA_FILE} not found. Run scripts/01_prepare_data.py first.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this lesson expects an NVIDIA GPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16.")

    rows = read_jsonl(DATA_FILE)
    if args.limit is not None:
        rows = rows[:args.limit]
    dataset = Dataset.from_list([to_prompt_completion(row) for row in rows])

    model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_id).strip(".-")[:100] or "model"
    run_kind = "smoke" if args.limit is not None or args.max_steps > 0 else "full"
    run_name = f"sft_{model_slug}_{run_kind}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S.%fZ')}"
    adapter_dir = OUTPUT_DIR / run_name

    device = torch.device("cuda", torch.cuda.current_device())
    print(f"Loading {model_id} on {device}...")
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": device})
    load_seconds = time.perf_counter() - load_start

    peft_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    training_args = SFTConfig(
        output_dir=str(adapter_dir),
        num_train_epochs=EPOCHS,
        max_steps=args.max_steps,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        max_length=MAX_LENGTH,
        completion_only_loss=True,
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=LOGGING_STEPS,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=SEED,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()
    train_result = trainer.train()
    torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - train_start
    trainer.save_model(str(adapter_dir))

    summary = {
        "model": model_id,
        "gpu": torch.cuda.get_device_name(device),
        "examples": len(dataset),
        "epochs": EPOCHS,
        "max_steps": args.max_steps,
        "batch_size": BATCH_SIZE,
        "grad_accumulation_steps": GRAD_ACCUMULATION_STEPS,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "optimizer_steps": train_result.global_step,
        "train_loss": round(train_result.training_loss, 4),
        "load_seconds": round(load_seconds, 2),
        "train_seconds": round(train_seconds, 2),
        "seconds_per_example": round(train_seconds / len(dataset), 3),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        "adapter_dir": display_path(adapter_dir),
    }
    run_dir = RESULTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nSFT summary ({display_path(summary_path)})")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
