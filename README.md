# FineTuning

Fine-tune a small LLM to generate Lean 4 **kernel-level proof terms** from a theorem name and type signature.

The pipeline extracts elaborated proofs from real Lean 4 repositories (Mathlib-backed), formats them as a chat dataset, LoRA-fine-tunes Llama-3.2-1B on Apple Silicon via MLX, and evaluates against held-out proof terms with exact-match, sequence similarity, and token-F1 metrics.

## Pipeline

1. **Build** a Lean 4 project with `lake build` (uses `lake exe cache get` for Mathlib).
2. **Extract** every theorem's pretty-printed type and proof term using `extract_theorems.lean`, which loads the compiled environment and walks `env.constants` for `thmInfo`.
3. **Format** each `(name, type, proof_term)` triple into a Llama-3 chat template.
4. **Train** a LoRA adapter (r=32, α=64) on attention + MLP projections.
5. **Evaluate** generated proof terms vs. ground truth.

## Files

| File | Purpose |
| --- | --- |
| `DataExtraction.py` | Build a Lean repo and extract `(name, type, proof_term, module)` records. Accepts a GitHub URL or local path. |
| `extract_theorems.lean` | Lean script run via `lake env lean --run` that emits a JSON array of theorems. Supports `pp.all` for fully explicit terms. |
| `FineTuning.py` | Minimal end-to-end demo: extract from a local Lean repo, format, train, save merged model. |
| `train_miniF2F.py` | Train on miniF2F Valid split, evaluate on Test split. |
| `train_LeanWorkbook.py` | Synthesize ~2000 LeanWorkbook theorems into a miniF2F-lean4 checkout, build them so tactic proofs get elaborated into terms, then train. |
| `eval_train_set.py` | Reload the LoRA adapter and run inference over every training example for inspection. |
| `eval_results*.json` | Per-theorem metrics + summary. |
| `lora_*/`, `merged/`, `outputs*/` | Saved adapters, merged weights, and training checkpoints. |

## Prerequisites

- Python ≥ 3.13, `uv` (or pip) for `mlx-tune`, `datasets`, `mlx-lm`.
- Lean 4 + `lake` on PATH.
- For `train_miniF2F.py` / `train_LeanWorkbook.py`: a pre-built clone of [miniF2F-lean4](https://github.com/yangky11/miniF2F-lean4) at `/Users/nelsmartin/Lean/miniF2F-lean4/`:
  ```
  git clone https://github.com/yangky11/miniF2F-lean4
  cd miniF2F-lean4 && lake exe cache get && lake build
  ```
- Apple Silicon (training uses MLX via `mlx_tune` / `mlx_lm`).

## Usage

Extract proof terms from any Lean 4 repo:

```python
from DataExtraction import extract_theorems
theorems = extract_theorems("https://github.com/some/lean-repo", pp_all=False)
# -> [{"name", "type", "proof_term", "module"}, ...]
```

Train on miniF2F:

```
python train_miniF2F.py
```

Train on the LeanWorkbook subset (synthesizes `.lean` files inside the miniF2F checkout, builds them, extracts elaborated terms — many proofs fail to elaborate and are dropped):

```
python train_LeanWorkbook.py
```

Inspect predictions on the training set:

```
python eval_train_set.py   # writes eval_train_set.txt
```

## Model

Base: `mlx-community/Llama-3.2-1B-Instruct-4bit`. LoRA targets `q/k/v/o_proj`, `gate/up/down_proj`. Max sequence length 4096 (elaborated terms get long).

## Notes

- `extract_theorems.lean` writes diagnostics to stderr to keep stdout pure JSON.
- LeanWorkbook ships **tactic** proofs in the `tactic` field; the natural-language `answer` field is not used.
- `train_LeanWorkbook.py` renames each theorem to `lw_NNNN` and writes one file per theorem so `lake build` failures are isolated.
