"""
Fine-tune on proof terms derived from a ~2000-theorem subset of LeanWorkbook.

LeanWorkbook ships tactic proofs, not proof terms. To train on term-level
output, this script:
  1. Downloads the LeanWorkbook dataset from HuggingFace.
  2. Writes each chosen theorem as a standalone .lean file into an existing
     miniF2F-lean4 checkout (which already has Mathlib cached).
  3. Runs `lake build` so Lean elaborates the tactic proofs into kernel terms.
  4. Uses DataExtraction.extract_theorems to recover (name, type, proof_term).
  5. LoRA-fine-tunes Llama-3.2-1B on the successfully-elaborated subset.
  6. Evaluates on a held-out split with exact-match / sequence / token-F1.

Prerequisites:
  - /Users/nelsmartin/Lean/miniF2F-lean4/ exists and has been built once
    (lake exe cache get && lake build).
  - pip install mlx-tune datasets

Usage:
  python train_LeanWorkbook.py
"""
#%%
import json
import random
import re
import subprocess
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from datasets import Dataset, load_dataset
from mlx_tune import FastLanguageModel, SFTTrainer, SFTConfig

from DataExtraction import _run_extraction
#%%
# =============================================================================
# Configuration
# =============================================================================
MINIF2F_REPO = Path("/Users/nelsmartin/Lean/miniF2F-lean4/")
SYNTH_SUBDIR = MINIF2F_REPO / "MiniF2F" / "LeanWorkbook"
MODULE_PREFIX = "MiniF2F.LeanWorkbook."

TARGET_TOTAL = 100
TEST_FRACTION = 0.10
SEED = 42

MODEL_NAME = "mlx-community/Llama-3.2-1B-Instruct-4bit"
MAX_SEQ_LENGTH = 4096
OUTPUT_DIR = "outputs_leanworkbook"
LORA_OUTPUT = "lora_leanworkbook"
RESULTS_FILE = "eval_results_leanworkbook.json"

SYSTEM_PROMPT = (
    "You are a Lean 4 proof term generator. Given a theorem name and its type "
    "signature, produce the proof term that proves the theorem."
)
#%%
# =============================================================================
# 1. Load LeanWorkbook and pick a subset
# =============================================================================
print("Loading LeanWorkbook from HuggingFace...")
ds = load_dataset("internlm/Lean-Workbook", split="train")
print(f"Dataset size: {len(ds)}  columns: {ds.column_names}")
print(f"First row keys: {list(ds[0].keys())}")
print(f"First row sample:\n{json.dumps(ds[0], indent=2)[:600]}...")


def get_proof_text(row: dict) -> str | None:
    """In LeanWorkbook the Lean proof is the `tactic` field.
    `answer` is natural-language (e.g. "x in (-4, 6)") — do not use it."""
    val = row.get("tactic")
    if val and isinstance(val, str) and val.strip():
        return val.strip()
    return None


def get_statement(row: dict) -> str | None:
    val = row.get("formal_statement")
    if val and isinstance(val, str) and val.strip():
        return val.strip()
    return None


def is_proved(row: dict) -> bool:
    status = row.get("status")
    if status is None:
        return True
    return str(status).lower() in ("proved", "true", "1", "yes")


candidates = [
    r for r in ds
    if is_proved(r) and get_statement(r) and get_proof_text(r)
]
print(f"Candidates with statement + proof: {len(candidates)}")

rng = random.Random(SEED)
rng.shuffle(candidates)
subset = candidates[:TARGET_TOTAL]
print(f"Picked subset: {len(subset)}")
#%%
# =============================================================================
# 2. Synthesize one .lean file per theorem in miniF2F-lean4
# =============================================================================
SYNTH_SUBDIR.mkdir(parents=True, exist_ok=True)

# LeanWorkbook's formal_statement typically looks like:
#   theorem lean_workbook_plus_0 (x : ℝ) : x^2 ≥ 0 := by sorry
# We strip trailing `:= by sorry` (or `:= sorry`) and replace with the real proof.
_SORRY_SUFFIX = re.compile(r"\s*:=\s*(by\s+)?sorry\s*$")


def build_lean_source(idx: int, row: dict) -> str:
    statement = get_statement(row)
    proof = get_proof_text(row)

    stem = _SORRY_SUFFIX.sub("", statement)

    # Rename the theorem so it's guaranteed unique in our namespace.
    stem = re.sub(
        r"^(theorem|lemma)\s+\S+",
        f"theorem lw_{idx:04d}",
        stem,
        count=1,
    )

    body = proof.strip()
    if not body.lstrip().startswith(("by", ":=")):
        body = "by\n  " + body.replace("\n", "\n  ")
    elif body.lstrip().startswith("by"):
        body = body  # already starts with by
    # If body starts with `:=`, splice it in directly

    if body.startswith(":="):
        proof_block = f" {body}"
    else:
        proof_block = f" := {body}"

    return (
        "import Mathlib\n"
        "\n"
        "set_option maxHeartbeats 400000\n"
        "\n"
        f"{stem}{proof_block}\n"
    )


print(f"\nWriting {len(subset)} .lean files to {SYNTH_SUBDIR} ...")
written = 0
module_names = []
for i, row in enumerate(subset):
    src = build_lean_source(i, row)
    path = SYNTH_SUBDIR / f"lw_{i:04d}.lean"
    module_names.append(f"MiniF2F.LeanWorkbook.lw_{i:04d}")
    if path.exists() and path.read_text() == src:
        continue
    path.write_text(src)
    written += 1
print(f"  wrote/updated: {written} (skipped {len(subset) - written} unchanged)")

# Generate an index file so lake has a root that transitively imports all
# lw_NNNN modules. Without this, orphan files in MiniF2F/LeanWorkbook/ are
# ignored because MiniF2F.lean doesn't import them.
index_path = MINIF2F_REPO / "MiniF2F" / "LeanWorkbook.lean"
index_src = "\n".join(f"import {m}" for m in module_names) + "\n"
if not index_path.exists() or index_path.read_text() != index_src:
    index_path.write_text(index_src)
print(f"  index: {index_path}")
#%%
# =============================================================================
# 3. Build with lake. Many will fail; we extract whatever succeeds.
# =============================================================================
print(f"\nRunning `lake build {' '.join(module_names[:2])} ...` ({len(module_names)} modules, parallel, failures expected)...")
subprocess.run(
    ["lake", "build", *module_names],
    cwd=MINIF2F_REPO,
    capture_output=True,
    text=True,
)
# Identify which modules actually produced a .olean — extract only those.
# Otherwise the Lean extractor blows up trying to import a missing module.
build_lib = MINIF2F_REPO / ".lake" / "build" / "lib" / "lean" / "MiniF2F" / "LeanWorkbook"
built_modules = [
    m for i, m in enumerate(module_names)
    if (build_lib / f"lw_{i:04d}.olean").exists()
]
print(f"  .olean files produced: {len(built_modules)}/{len(module_names)}")
#%%
# =============================================================================
# 4. Extract elaborated proof terms
# =============================================================================
print("\nExtracting elaborated proof terms...")
all_theorems = _run_extraction(MINIF2F_REPO, built_modules, pp_all=False)

lw_theorems = [
    t for t in all_theorems
    if t.get("proof_term")
    and "sorryAx" not in t["proof_term"]
]
print(f"Extracted from LeanWorkbook subdir: {len(lw_theorems)}")

assert len(lw_theorems) > 0, (
    "No usable theorems extracted. Check `lake build` output and "
    f"{SYNTH_SUBDIR} for syntax errors."
)
#%%
# =============================================================================
# 5. Train / test split
# =============================================================================
rng = random.Random(SEED)
rng.shuffle(lw_theorems)
n_test = max(1, int(len(lw_theorems) * TEST_FRACTION))
test_theorems = lw_theorems[:n_test]
train_theorems = lw_theorems[n_test:]

print(f"Train: {len(train_theorems)}   Test: {len(test_theorems)}")
#%%
# =============================================================================
# 6. Format dataset
# =============================================================================
def format_example(t):
    return {
        "text": (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{SYSTEM_PROMPT}\n"
            f"<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n"
            f"Theorem: {t['name']}\n"
            f"Type: {t['type']}\n"
            f"<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{t['proof_term']}"
            f"<|eot_id|>"
        )
    }


train_dataset = Dataset.from_list([format_example(t) for t in train_theorems])

print(f"\nTraining dataset size: {len(train_dataset)}")
print("--- Sample training example (first 400 chars) ---")
print(train_dataset[0]["text"][:400])
print("...\n")
#%%
# =============================================================================
# 7. Load model + LoRA
# =============================================================================
print(f"Loading model: {MODEL_NAME}")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=64,
    lora_dropout=0.05,
)
#%%
# =============================================================================
# 8. Train
# =============================================================================
print("\n=== Starting training on LeanWorkbook subset ===")
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    tokenizer=tokenizer,
    args=SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        num_train_epochs=3,
        logging_steps=5,
        save_steps=50,
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
    ),
)

trainer.train()
model.save_pretrained(LORA_OUTPUT)
print(f"\nTraining complete. Adapters saved to ./{LORA_OUTPUT}")
#%%
# =============================================================================
# 9. Evaluate on held-out split
# =============================================================================
print("\n=== Evaluating on held-out split ===")
FastLanguageModel.for_inference(model)

from mlx_lm import generate


def generate_proof(theorem_name: str, theorem_type: str) -> str:
    prompt = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{SYSTEM_PROMPT}\n"
        f"<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"Theorem: {theorem_name}\n"
        f"Type: {theorem_type}\n"
        f"<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    generated = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=MAX_SEQ_LENGTH // 2,
        verbose=False,
    )
    for stop_tok in ["<|eot_id|>", "<|end_of_text|>"]:
        if stop_tok in generated:
            generated = generated[:generated.index(stop_tok)]
    return generated.strip()


def sequence_match_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def token_level_accuracy(generated: str, reference: str) -> dict:
    gen_tokens = generated.split()
    ref_tokens = reference.split()
    gen_counts = Counter(gen_tokens)
    ref_counts = Counter(ref_tokens)
    common = sum((gen_counts & ref_counts).values())
    precision = common / len(gen_tokens) if gen_tokens else 0.0
    recall = common / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def exact_match(generated: str, reference: str) -> bool:
    return " ".join(generated.split()) == " ".join(reference.split())


results = []
for i, t in enumerate(test_theorems):
    print(f"  [{i+1}/{len(test_theorems)}] {t['name']}...", end=" ", flush=True)

    generated = generate_proof(t["name"], t["type"])
    reference = t["proof_term"]

    em = exact_match(generated, reference)
    seq_ratio = sequence_match_ratio(generated, reference)
    tok_metrics = token_level_accuracy(generated, reference)

    results.append({
        "name": t["name"],
        "type": t["type"],
        "reference": reference,
        "generated": generated,
        "exact_match": em,
        "sequence_similarity": round(seq_ratio, 4),
        "token_precision": round(tok_metrics["precision"], 4),
        "token_recall": round(tok_metrics["recall"], 4),
        "token_f1": round(tok_metrics["f1"], 4),
    })

    status = "EXACT" if em else f"sim={seq_ratio:.2f} F1={tok_metrics['f1']:.2f}"
    print(status)
#%%
# =============================================================================
# 10. Aggregate and report
# =============================================================================
n = len(results)
exact_matches = sum(1 for r in results if r["exact_match"])
avg_seq_sim = sum(r["sequence_similarity"] for r in results) / n if n else 0
avg_tok_f1 = sum(r["token_f1"] for r in results) / n if n else 0
avg_tok_prec = sum(r["token_precision"] for r in results) / n if n else 0
avg_tok_rec = sum(r["token_recall"] for r in results) / n if n else 0

summary = {
    "num_test_theorems": n,
    "exact_match_count": exact_matches,
    "exact_match_rate": round(exact_matches / n, 4) if n else 0,
    "avg_sequence_similarity": round(avg_seq_sim, 4),
    "avg_token_precision": round(avg_tok_prec, 4),
    "avg_token_recall": round(avg_tok_rec, 4),
    "avg_token_f1": round(avg_tok_f1, 4),
}

print("\n" + "=" * 60)
print("EVALUATION SUMMARY")
print("=" * 60)
print(f"  Test theorems evaluated:  {n}")
print(f"  Exact matches:            {exact_matches} ({summary['exact_match_rate']*100:.1f}%)")
print(f"  Avg sequence similarity:  {avg_seq_sim:.4f}")
print(f"  Avg token precision:      {avg_tok_prec:.4f}")
print(f"  Avg token recall:         {avg_tok_rec:.4f}")
print(f"  Avg token F1:             {avg_tok_f1:.4f}")
print("=" * 60)

with open(RESULTS_FILE, "w") as f:
    json.dump({"summary": summary, "per_theorem": results}, f, indent=2)
print(f"\nDetailed results saved to {RESULTS_FILE}")

sorted_results = sorted(results, key=lambda r: r["sequence_similarity"])

print("\n--- 3 LOWEST similarity ---")
for r in sorted_results[:3]:
    print(f"  {r['name']}: sim={r['sequence_similarity']}, F1={r['token_f1']}")
    print(f"    Reference: {r['reference'][:120]}...")
    print(f"    Generated: {r['generated'][:120]}...")
    print()

print("--- 3 HIGHEST similarity ---")
for r in sorted_results[-3:]:
    print(f"  {r['name']}: sim={r['sequence_similarity']}, F1={r['token_f1']}")
    print(f"    Reference: {r['reference'][:120]}...")
    print(f"    Generated: {r['generated'][:120]}...")
    print()
# %%
