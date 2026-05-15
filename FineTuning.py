#%%
from DataExtraction import extract_theorems
from mlx_tune import FastLanguageModel, SFTTrainer, SFTConfig
from datasets import Dataset

#%%
MODULE_NAME = "CurriculumTest"

all_theorems = extract_theorems(repo="/Users/nelsmartin/Lean/RL-Testbed/", pp_all=False)                       
all_theorems = [t for t in all_theorems if t["module"] == "CurriculumTest"]



#%%

def format_example(t):
    return {
        "text": (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "You are a Lean 4 elaboration engine. Given a theorem name and its type signature, "
            "produce the fully elaborated kernel-level proof term that Lean's kernel would check.\n"
            "<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"Theorem: {t['name']}\n"
            f"Type: {t['type']}\n"
            "<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{t['proof_term']}"
            "<|eot_id|>"
        )
    }

theorems = [t for t in all_theorems if t.get("proof_term") and t["proof_term"].strip()]

formatted = [format_example(t) for t in theorems]
dataset = Dataset.from_list(formatted)


print(f"Total theorems extracted: {len(all_theorems)}")
print(f"Theorems with proof terms: {len(theorems)}")

# %%

print("\n--- Sample ---")
print(formatted[0]["text"][:500])
print("...")
 
# %%

MODEL_NAME = "mlx-community/Llama-3.2-1B-Instruct-4bit"
MAX_SEQ_LENGTH = 4096  # bump up from 2048 — elaborated terms can be long
 
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
)

# %%

model = FastLanguageModel.get_peft_model(
    model,
    r=32,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",  # attention
        "gate_proj", "up_proj", "down_proj",       # MLP
    ],
    lora_alpha=64,   # 2x rank
    lora_dropout=0.05,
)

# %%
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    tokenizer=tokenizer,
    args=SFTConfig(
        output_dir="outputs",
        per_device_train_batch_size=1,    # keep at 1 for long sequences on Mac
        gradient_accumulation_steps=4,    # effective batch size = 4
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        max_steps=100,                    # bump to num_epochs=3 for real training
        logging_steps=5,
        save_steps=50,
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",        # points to our formatted column
    ),
)
# %%
trainer.train()

# %%
model.save_pretrained("lora_model")                    # LoRA adapters only (~few MB)
model.save_pretrained_merged("merged", tokenizer)      # full merged model
# %%
