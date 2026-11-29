"""Lesson 1: prepare the datasets.

Download datasets from Hugging Face and save them in a consistent format under data/:

  data/sft_train.jsonl  - 1000 Polish instructions (Alpaca PL) in "messages" chat format
  data/rl_train.jsonl   - 1000 math problems (GSM8K) with a single correct number
  data/eval_pl.jsonl    - 100 Polish problems (GSM8K Platinum PL) for evaluation after RL

Run:  uv run scripts/01_prepare_data.py
"""

import json
import random
from pathlib import Path

from datasets import load_dataset

SEED = 42
N_SFT = 1000
N_RL = 1000
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def alpaca_to_messages(example: dict) -> dict:
    instruction = example["instruction"].strip()
    input_text = example["input"].strip()
    output_text = example["output"].strip()

    if input_text and input_text.lower() != "nan":
        instruction += "\n\n" + input_text

    return {"messages": [{"role": "user", "content": instruction},
                        {"role": "assistant", "content": output_text}]}


def is_good_sft_example(messages: list[dict]) -> bool:
    """Apply a simple quality filter: reject empty and very long examples."""
    user, assistant = messages[0]["content"], messages[1]["content"]
    return bool(user) and bool(assistant) and len(user) + len(assistant) < 4000


def extract_gsm8k_answer(answer_text: str) -> str:
    answer_text = answer_text.split("####")[-1].strip().replace(",", "")
    return answer_text


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  zapisano {len(rows):>5} rekordów -> {path.relative_to(DATA_DIR.parent)}")


def main() -> None:
    random.seed(SEED)
    DATA_DIR.mkdir(exist_ok=True)

    print("SFT: saillab/alpaca-polish-cleaned")
    alpaca = load_dataset("saillab/alpaca-polish-cleaned", split="train").shuffle(seed=SEED)
    sft = []
    for ex in alpaca:
        msgs = alpaca_to_messages(ex)["messages"]
        if is_good_sft_example(msgs):
            sft.append({"messages": msgs})
        if len(sft) == N_SFT:
            break
    write_jsonl(DATA_DIR / "sft_train.jsonl", sft)

    print("RL: openai/gsm8k (main/train)")
    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=SEED).select(range(N_RL))
    rl = [{"question": ex["question"], "answer": extract_gsm8k_answer(ex["answer"])} for ex in gsm]
    write_jsonl(DATA_DIR / "rl_train.jsonl", rl)

    print("Eval: ellamind/gsm8k-platinum-multilingual (pol)")
    plat = load_dataset("ellamind/gsm8k-platinum-multilingual", "pol", split="test")
    ev = [{"question": ex["question"], "answer": ex["final_answer"].replace(",", "").strip()} for ex in plat]
    write_jsonl(DATA_DIR / "eval_pl.jsonl", ev)

    print("\nPrzykład SFT:", json.dumps(sft[0], ensure_ascii=False, indent=2)[:600])
    print("\nPrzykład RL: ", rl[0])
    chars = sorted(sum(len(m["content"]) for m in r["messages"]) for r in sft)
    print(f"\nDługość SFT (znaki): mediana={chars[len(chars) // 2]}, p95={chars[int(len(chars) * 0.95)]}, max={chars[-1]}")


if __name__ == "__main__":
    main()
