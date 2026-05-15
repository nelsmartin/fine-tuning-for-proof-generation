"""
Reload the LoRA adapter from ./lora_leanworkbook and run inference over every
theorem in the training set used by train_LeanWorkbook.py. For each one, print
the elaborated theorem (name + type + reference proof term) next to the
model-generated term.

The training set is reconstructed deterministically by re-running the same
seed/subset/split logic as train_LeanWorkbook.py. This assumes the synthesized
.lean files and their .olean artifacts from the last training run still exist
under /Users/nelsmartin/Lean/miniF2F-lean4/MiniF2F/LeanWorkbook/.

Usage:
  python eval_train_set.py
"""
import random
from pathlib import Path

from datasets import load_dataset
from mlx_lm import generate, load

from DataExtraction import _run_extraction

# ---- Must match train_LeanWorkbook.py ----
MINIF2F_REPO = Path("/Users/nelsmartin/Lean/miniF2F-lean4/")
SYNTH_SUBDIR = MINIF2F_REPO / "MiniF2F" / "LeanWorkbook"
BUILD_LIB = MINIF2F_REPO / ".lake" / "build" / "lib" / "lean" / "MiniF2F" / "LeanWorkbook"
TARGET_TOTAL = 2000
TEST_FRACTION = 0.10
SEED = 42
MODEL_NAME = "mlx-community/Llama-3.2-1B-Instruct-4bit"
LORA_DIR = "lora_leanworkbook"
MAX_SEQ_LENGTH = 4096
OUTPUT_FILE = "eval_train_set.txt"

SYSTEM_PROMPT = (
    "You are a Lean 4 proof term generator. Given a theorem name and its type "
    "signature, produce the proof term that proves the theorem."
)


# ---- 1. Reconstruct training set ----

def get_proof_text(row):
    val = row.get("tactic")
    return val.strip() if val and isinstance(val, str) and val.strip() else None


def get_statement(row):
    val = row.get("formal_statement")
    return val.strip() if val and isinstance(val, str) and val.strip() else None


def is_proved(row):
    status = row.get("status")
    return status is None or str(status).lower() in ("proved", "true", "1", "yes")


print("Reconstructing training set...")
ds = load_dataset("internlm/Lean-Workbook", split="train")
candidates = [r for r in ds if is_proved(r) and get_statement(r) and get_proof_text(r)]

rng = random.Random(SEED)
rng.shuffle(candidates)
subset = candidates[:TARGET_TOTAL]

module_names = [f"MiniF2F.LeanWorkbook.lw_{i:04d}" for i in range(len(subset))]
built_modules = [
    m for i, m in enumerate(module_names)
    if (BUILD_LIB / f"lw_{i:04d}.olean").exists()
]
print(f"  subset: {len(subset)}   compiled .olean: {len(built_modules)}")

# Map theorem name -> original LeanWorkbook row, so we can surface the
# natural-language statement and original Lean statement alongside the
# elaborated versions below.
source_row_by_name: dict[str, dict] = {
    f"lw_{i:04d}": dict(subset[i])
    for i in range(len(subset))
}

print("Extracting elaborated proof terms (reuses existing build)...")
all_theorems = _run_extraction(MINIF2F_REPO, built_modules, pp_all=False)
lw_theorems = [
    t for t in all_theorems
    if t.get("proof_term") and "sorryAx" not in t["proof_term"]
]

rng = random.Random(SEED)
rng.shuffle(lw_theorems)
n_test = max(1, int(len(lw_theorems) * TEST_FRACTION))
train_theorems = lw_theorems[n_test:]
print(f"  train: {len(train_theorems)}   (skipping {n_test} test examples)")


# ---- 2. Load base model + adapter ----

print(f"\nLoading {MODEL_NAME} with adapter from ./{LORA_DIR} ...")
loaded = load(MODEL_NAME, adapter_path=LORA_DIR)
model, tokenizer = loaded[0], loaded[1]


# ---- 3. Generate + print ----

def build_prompt(name: str, type_: str) -> str:
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{SYSTEM_PROMPT}\n"
        f"<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Theorem: {name}\n"
        f"Type: {type_}\n"
        f"<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def strip_stop_tokens(s: str) -> str:
    for stop in ("<|eot_id|>", "<|end_of_text|>"):
        if stop in s:
            s = s[: s.index(stop)]
    return s.strip()


bar = "=" * 80
print(f"\nWriting inference results to {OUTPUT_FILE} ...")
with open(OUTPUT_FILE, "w") as f:
    for i, t in enumerate(train_theorems, 1):
        prompt = build_prompt(t["name"], t["type"])
        generated = strip_stop_tokens(generate(
            model, tokenizer,
            prompt=prompt,
            max_tokens=MAX_SEQ_LENGTH // 2,
            verbose=False,
        ))

        short_name = t["name"].rsplit(".", 1)[-1]
        row = source_row_by_name.get(short_name, {})
        nl = row.get("natural_language_statement", "<missing>")
        lean_stmt = row.get("formal_statement", "<missing>")

        f.write(f"\n{bar}\n[{i}/{len(train_theorems)}] {t['name']}\n{bar}\n")
        f.write(f"Natural-language statement:\n  {nl}\n")
        f.write(f"\nOriginal Lean theorem:\n  {lean_stmt}\n")
        f.write(f"\nElaborated type:\n  {t['type']}\n")
        f.write(f"\nReference proof term:\n  {t['proof_term']}\n")
        f.write(f"\nGenerated proof term:\n  {generated}\n")
        f.flush()  # so you can `tail -f` while it runs
        print(f"  [{i}/{len(train_theorems)}] {t['name']}")
print(f"\nDone. Wrote {len(train_theorems)} entries to {OUTPUT_FILE}.")
