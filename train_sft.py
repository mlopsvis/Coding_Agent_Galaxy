import os
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTTrainer, SFTConfig
from datasets import load_from_disk
from transformers.trainer_utils import get_last_checkpoint

MODEL = os.environ.get("MODEL_PATH", "Qwen/Qwen3-8B")
OUT = "qwen3-8b-refactor-lora"
MAX_LEN = 16384

model, tok = FastLanguageModel.from_pretrained(MODEL, max_seq_length=MAX_LEN, load_in_4bit=False)
model = FastLanguageModel.get_peft_model(
    model, r=32, lora_alpha=64, lora_dropout=0, random_state=42,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth")

ds = load_from_disk("sft_data")

cfg = dict(
    dataset_text_field="text", output_dir=OUT, seed=42,
    per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=16,
    num_train_epochs=1, max_steps=int(os.environ.get("MAX_STEPS", -1)),
    learning_rate=1e-4, lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=True,
    logging_steps=5, eval_strategy="steps", eval_steps=50,
    save_strategy="steps", save_steps=25, save_total_limit=2, report_to="none")
# TRL renamed max_seq_length -> max_length; set whichever this version supports
cfg["max_length" if "max_length" in SFTConfig.__dataclass_fields__ else "max_seq_length"] = MAX_LEN

trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds["train"], eval_dataset=ds["test"],
                     args=SFTConfig(**cfg))
# Loss only on assistant turns; Qwen3 wraps tool outputs in user turns, so those are masked too
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                  response_part="<|im_start|>assistant\n")

last = get_last_checkpoint(OUT) if os.path.isdir(OUT) else None
print("Resuming from:", last)
trainer.train(resume_from_checkpoint=last)
model.save_pretrained(f"{OUT}/final")
tok.save_pretrained(f"{OUT}/final")
print("Saved adapter to", f"{OUT}/final")
