"""Lesson 2: evaluate a causal language model before fine-tuning.

Set MODEL_ID and other settings in .env (see .env.example).

Run the full evaluation with:
    uv run --env-file .env scripts/02_baseline.py
"""

import argparse
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def extract_prediction(text: str) -> str | None:
    """Return the final numeric answer from a generated response."""
    matches = re.findall(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)", text)
    return matches[-1].replace(",", "") if matches else None


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def display_path(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a causal language model on one CUDA GPU.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N examples (useful for a smoke test).",
    )
    args = parser.parse_args()

    model_id = os.getenv("MODEL_ID", "").strip()
    if not model_id:
        parser.error("Set MODEL_ID in .env and run with 'uv run --env-file .env'.")
    dtype_name = os.getenv("MODEL_DTYPE", "bfloat16")
    if dtype_name not in DTYPES:
        parser.error(f"MODEL_DTYPE must be one of: {', '.join(DTYPES)}.")
    try:
        max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "512"))
        if max_new_tokens < 1:
            raise ValueError
    except ValueError:
        parser.error("MAX_NEW_TOKENS must be a positive integer.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer.")

    eval_setting = os.getenv("EVAL_FILE", "data/eval_pl.jsonl")
    results_setting = os.getenv("RESULTS_DIR", "results")
    if not eval_setting.strip() or not results_setting.strip():
        parser.error("EVAL_FILE and RESULTS_DIR must not be empty.")
    eval_file = PROJECT_ROOT / Path(eval_setting).expanduser()
    results_dir = PROJECT_ROOT / Path(results_setting).expanduser()
    if not eval_file.is_file():
        parser.error(f"EVAL_FILE not found: {eval_file}. Run scripts/01_prepare_data.py if needed.")
    if results_dir.exists() and not results_dir.is_dir():
        parser.error(f"RESULTS_DIR is not a directory: {results_dir}.")

    eval_rows = read_jsonl(eval_file)
    if args.limit is not None:
        eval_rows = eval_rows[:args.limit]
    if not eval_rows:
        raise ValueError("The evaluation dataset is empty.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this lesson expects an NVIDIA GPU.")
    if dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16. Set MODEL_DTYPE=float16.")
    device = torch.device("cuda", torch.cuda.current_device())

    run_timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    print(f"Loading {model_id} in {dtype_name} on {device}...")
    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=DTYPES[dtype_name],
        device_map={"": device},
    )
    model.eval()
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - load_start

    print(f"Loaded in {load_seconds:.1f}s.")
    chat_template = tokenizer.get_chat_template() if tokenizer.chat_template else None
    if chat_template is not None:
        print(f"Chat template:\n{chat_template[:500]}\n")
    else:
        print("No chat template found; passing each question as plain text.")

    eos_token_id = model.generation_config.eos_token_id
    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id
    pad_token_id = model.generation_config.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id

    torch.cuda.reset_peak_memory_stats(device)
    results = []
    generated_token_count = 0
    correct_count = 0
    eval_start = time.perf_counter()

    for index, row in enumerate(eval_rows, start=1):
        if chat_template is not None:
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["question"]}],
                chat_template=chat_template,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        else:
            inputs = tokenizer(row["question"], return_tensors="pt")
        inputs = inputs.to(device)

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                return_dict_in_generate=False,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
            )

        prompt_length = inputs["input_ids"].shape[1]
        completion_ids = output_ids[0, prompt_length:]
        response = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        prediction = extract_prediction(response)
        expected = str(row["answer"]).strip().replace(",", "")
        is_correct = prediction == expected

        generated_token_count += completion_ids.numel()
        correct_count += int(is_correct)
        results.append(
            {
                "question": row["question"],
                "expected": expected,
                "prediction": prediction,
                "correct": is_correct,
                "response": response,
            }
        )

        print(
            f"[{index}/{len(eval_rows)}] {prediction=} {expected=} correct={is_correct}",
            flush=True,
        )

    torch.cuda.synchronize(device)
    eval_seconds = time.perf_counter() - eval_start
    model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_id).strip(".-")[:100] or "model"
    run_kind = "smoke" if args.limit is not None else "full"
    run_dir = results_dir / f"baseline_{model_slug}_{run_kind}_{run_timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    output_path = run_dir / "predictions.jsonl"
    with output_path.open("w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    summary = {
        "model": model_id,
        "dtype": dtype_name,
        "gpu": torch.cuda.get_device_name(device),
        "max_new_tokens": max_new_tokens,
        "eval_file": display_path(eval_file),
        "prompt_format": "chat" if chat_template is not None else "plain",
        "examples": len(eval_rows),
        "correct": correct_count,
        "accuracy": correct_count / len(eval_rows),
        "load_seconds": round(load_seconds, 2),
        "evaluation_seconds": round(eval_seconds, 2),
        "seconds_per_example": round(eval_seconds / len(eval_rows), 2),
        "generated_tokens": generated_token_count,
        "generated_tokens_per_second": round(generated_token_count / eval_seconds, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
        "results_file": display_path(output_path),
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nBaseline summary ({display_path(summary_path)})")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
