import argparse
import json
import os

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

from app.extractor import chat_prompt, load_model, load_processor
from training.cord import cord_to_target

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="checkpoints")
parser.add_argument("--epochs", type=float, default=2)
parser.add_argument("--push", default="")
args = parser.parse_args()

processor = load_processor()
model = load_model(adapter="")
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
))
model.print_trainable_parameters()

PROMPT = chat_prompt(processor)


def collate(batch):
    example = batch[0]
    image = example["image"].convert("RGB")
    answer = json.dumps(cord_to_target(example["ground_truth"]), ensure_ascii=False) + "<|im_end|>"
    inputs = processor(text=[PROMPT + answer], images=[image], return_tensors="pt")
    prompt_len = processor(text=[PROMPT], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels = inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100
    inputs["labels"] = labels
    return inputs


trainer = Trainer(
    model=model,
    train_dataset=load_dataset("naver-clova-ix/cord-v2", split="train"),
    data_collator=collate,
    args=TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        fp16=True,
        optim="paged_adamw_8bit",
        logging_steps=10,
        save_steps=25,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=2,
    ),
)
resume = os.path.isdir(args.out) and any(d.startswith("checkpoint-") for d in os.listdir(args.out))
trainer.train(resume_from_checkpoint=resume or None)

model.save_pretrained(f"{args.out}/final")
if args.push:
    model.push_to_hub(args.push)
    print("Adapter uploaded to https://huggingface.co/" + args.push)
