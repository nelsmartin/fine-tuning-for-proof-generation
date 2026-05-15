"""
Fine-tune on miniF2F Valid theorems, evaluate on miniF2F Test theorems.
Compares model-generated proof terms against ground-truth extracted proof terms.

Prerequisites:
  - Clone miniF2F-lean4 and build it:
      git clone https://github.com/yangky11/miniF2F-lean4
      cd miniF2F-lean4 && lake exe cache get && lake build
  - Your DataExtraction module must be importable and work against that repo.
  - pip install mlx-tune datasets rouge-score nltk

Usage:
  python train_minif2f.py
"""
#%%
import json
import os
from difflib import SequenceMatcher
from collections import Counter

from mlx_tune import FastLanguageModel, SFTTrainer, SFTConfig
from datasets import Dataset
from DataExtraction import extract_theorems
#%%
# =============================================================================
# Configuration
# =============================================================================
MINIF2F_REPO = "/Users/nelsmartin/Lean/miniF2F-lean4/"
MODEL_NAME = "mlx-community/Llama-3.2-1B-Instruct-4bit"
MAX_SEQ_LENGTH = 4096
OUTPUT_DIR = "outputs_minif2f"
LORA_OUTPUT = "lora_minif2f"
RESULTS_FILE = "eval_results.json"

# =============================================================================
# 1. Extract theorems and split into train (Valid) / test (Test)
# =============================================================================
print("Extracting theorems from miniF2F-lean4...")
all_theorems = extract_theorems(repo=MINIF2F_REPO, pp_all=False)
#%%
# Filter by module path — Valid.lean vs Test.lean
# Adjust the filter strings to match what your extract_theorems returns in the
# "module" field. Common patterns: "MiniF2F.Valid", "MiniF2F.Test", or the
# theorem name might start with a prefix. Inspect and adjust if needed.
train_theorems = [
    t for t in all_theorems
    if t.get("proof_term") and t["proof_term"].strip()
    and ("Valid" in t.get("module", "") or ".Valid." in t.get("name", ""))
]
test_theorems = [
    t for t in all_theorems
    if t.get("proof_term") and t["proof_term"].strip()
    and ("Test" in t.get("module", "") or ".Test." in t.get("name", ""))
]

print(f"Total extracted:    {len(all_theorems)}")
print(f"Train (Valid) with proofs: {len(train_theorems)}")
print(f"Test  (Test)  with proofs: {len(test_theorems)}")

if len(train_theorems) == 0:
    # Fallback: try splitting by name prefix if module didn't work
    print("\nWARNING: Module-based split found 0 train theorems.")
    print("Attempting name-based split...")
    train_theorems = [
        t for t in all_theorems
        if t.get("proof_term") and t["proof_term"].strip()
        and not t["name"].startswith("MiniF2F.Test")
    ]
    test_theorems = [
        t for t in all_theorems
        if t.get("proof_term") and t["proof_term"].strip()
        and t["name"].startswith("MiniF2F.Test")
    ]
    print(f"Train (name-based): {len(train_theorems)}")
    print(f"Test  (name-based): {len(test_theorems)}")

assert len(train_theorems) > 0, "No training theorems found — check your extract_theorems output"
assert len(test_theorems) > 0, "No test theorems found — check your extract_theorems output"
#%%

# =============================================================================
# 2. Format datasets
# =============================================================================
SYSTEM_PROMPT = (
    "You are a Lean 4 proof term generator. Given a theorem name and its type "
    "signature, produce the proof term that proves the theorem."
)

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
# We don't format test as training data — we'll use it for generation + comparison

print(f"\nTraining dataset size: {len(train_dataset)}")
print("--- Sample training example (first 400 chars) ---")
print(train_dataset[0]["text"][:400])
print("...\n")
#%%
# =============================================================================
# 3. Load model and add LoRA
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

# =============================================================================
# 4. Train on Valid split
# =============================================================================
#%%
print("\n=== Starting training on Valid split ===")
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
        num_train_epochs=3,         # 3 full passes over Valid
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
dir(FastLanguageModel)
#%%
# =============================================================================
# 5. Evaluate on Test split
# =============================================================================
print("\n=== Evaluating on Test split ===")

# Put model in inference mode
FastLanguageModel.for_inference(model)


import mlx.core as mx
from mlx_lm import generate

def generate_proof(theorem_name: str, theorem_type: str) -> str:
    """Generate a proof term for a given theorem using the fine-tuned model."""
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
    # Clean up any trailing special tokens
    for stop_tok in ["<|eot_id|>", "<|end_of_text|>"]:
        if stop_tok in generated:
            generated = generated[:generated.index(stop_tok)]
    return generated.strip()


# ---------- Similarity metrics ----------

def sequence_match_ratio(a: str, b: str) -> float:
    """SequenceMatcher ratio: longest contiguous matching subsequence."""
    return SequenceMatcher(None, a, b).ratio()


def token_level_accuracy(generated: str, reference: str) -> dict:
    """
    Token-level precision, recall, F1.
    Treats each whitespace-delimited token as a unit.
    """
    gen_tokens = generated.split()
    ref_tokens = reference.split()
    gen_counts = Counter(gen_tokens)
    ref_counts = Counter(ref_tokens)

    # Intersection: min count per token
    common = sum((gen_counts & ref_counts).values())
    precision = common / len(gen_tokens) if gen_tokens else 0.0
    recall = common / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def exact_match(generated: str, reference: str) -> bool:
    """Normalize whitespace and compare."""
    return " ".join(generated.split()) == " ".join(reference.split())


# ---------- Run evaluation ----------
results = []

for i, t in enumerate(test_theorems):
    print(f"  [{i+1}/{len(test_theorems)}] {t['name']}...", end=" ", flush=True)

    generated = generate_proof(t["name"], t["type"])
    reference = t["proof_term"]

    em = exact_match(generated, reference)
    seq_ratio = sequence_match_ratio(generated, reference)
    tok_metrics = token_level_accuracy(generated, reference)

    result = {
        "name": t["name"],
        "type": t["type"],
        "reference": reference,
        "generated": generated,
        "exact_match": em,
        "sequence_similarity": round(seq_ratio, 4),
        "token_precision": round(tok_metrics["precision"], 4),
        "token_recall": round(tok_metrics["recall"], 4),
        "token_f1": round(tok_metrics["f1"], 4),
    }
    results.append(result)

    status = "EXACT" if em else f"sim={seq_ratio:.2f} F1={tok_metrics['f1']:.2f}"
    print(status)
#%%
# =============================================================================
# 6. Aggregate and report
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

# Save detailed results
output = {"summary": summary, "per_theorem": results}
with open(RESULTS_FILE, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nDetailed results saved to {RESULTS_FILE}")

# =============================================================================
# 7. Show worst and best examples
# =============================================================================
sorted_results = sorted(results, key=lambda r: r["sequence_similarity"])

print("\n--- 3 LOWEST similarity (hardest for the model) ---")
for r in sorted_results[:3]:
    print(f"  {r['name']}: sim={r['sequence_similarity']}, F1={r['token_f1']}")
    print(f"    Reference: {r['reference'][:120]}...")
    print(f"    Generated: {r['generated'][:120]}...")
    print()

print("--- 3 HIGHEST similarity (best reproduced) ---")
for r in sorted_results[-3:]:
    print(f"  {r['name']}: sim={r['sequence_similarity']}, F1={r['token_f1']}")
    print(f"    Reference: {r['reference'][:120]}...")
    print(f"    Generated: {r['generated'][:120]}...")
    print()
# %%
