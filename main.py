import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling

# 1. Load CSV
df = pd.read_csv("poe_poems.csv")

# Combine by line (each line is one sample)
texts = df["line_text"].astype(str).tolist()

dataset = Dataset.from_dict({"text": texts})

# 2. Tokenizer + model
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained("distilgpt2")

# 3. Tokenization
def tokenize_function(examples):
    encodings = tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    encodings["labels"] = encodings["input_ids"].copy()
    return encodings

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# 4. Data collator
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 5. Training
training_args = TrainingArguments(
    output_dir="./poe-finetuned",
    overwrite_output_dir=True,
    per_device_train_batch_size=4,
    num_train_epochs=5,
    logging_steps=50,
    save_strategy="epoch",
    weight_decay=0.01,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

trainer.train()

# 6. Generation
model.eval()
inputs = tokenizer("The love of years", return_tensors="pt", padding=True)

with torch.no_grad():
    output = model.generate(
        input_ids=inputs["input_ids"].to(model.device),
        attention_mask=inputs["attention_mask"].to(model.device),
        max_length=100,
        temperature=0.9,
        top_k=40,
        repetition_penalty=1.2,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

print(tokenizer.decode(output[0], skip_special_tokens=True))