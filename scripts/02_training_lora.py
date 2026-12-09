# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "evaluate",
#     "huggingface_hub",
#     "nltk",
#     "numpy",
#     "peft",
#     "protobuf",
#     "rouge_score",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S09 · Résumé d'articles tech en français · Fine-tuning + publication du modèle
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\02_training_lora.py -Flavor a10g-small

import os

# 02 · Fine-tuning LoRA
# LoRA sur les matrices d'attention de mT5 pour tenir dans la mémoire du T4. ⚠️ mT5 ne supporte pas le fp16 (pertes NaN) : on reste en fp32.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s09-resume-articles-{GROUPE}"
DATASET_ID = "csebuetnlp/xlsum"
CHECKPOINT = "google/mt5-small"
MAX_SRC, MAX_TGT = 512, 96

# Création des repos dans le resource group Ynov du labo (sinon le Hub refuse l'écriture)
from huggingface_hub import create_repo
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
def creer_repo(repo_id, repo_type="model"):
    create_repo(repo_id, repo_type=repo_type, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)
creer_repo(MODEL_ID)
creer_repo(MODEL_ID + "-lora")

from datasets import load_dataset
# Le repo utilise un ancien script de chargement : on lit directement sa version Parquet (branche refs/convert/parquet)
BASE = f"hf://datasets/{DATASET_ID}@refs%2Fconvert%2Fparquet/french"
ds = load_dataset("parquet", data_files={k: f"{BASE}/{k}/*.parquet" for k in ["train", "validation", "test"]})
print(ds)

import re, evaluate, nltk
nltk.download("punkt", quiet=True); nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize
rouge = evaluate.load("rouge")

def trois_phrases(t):
    return " ".join(sent_tokenize(t, language="french")[:3])

def score_rouge(preds, refs):
    r = rouge.compute(predictions=preds, references=refs, use_stemmer=False)
    return {k: round(v * 100, 1) for k, v in r.items()}

N_TRAIN = 4000   # sous-échantillon pour tenir dans le temps, à ajuster
train = ds["train"].shuffle(seed=42).select(range(N_TRAIN))
valid = ds["validation"].select(range(200))

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(CHECKPOINT)
def preparer(b):
    enc = tok(b["text"], max_length=MAX_SRC, truncation=True)
    enc["labels"] = tok(text_target=b["summary"], max_length=MAX_TGT, truncation=True)["input_ids"]
    return enc
cols = ds["train"].column_names
train_tok = train.map(preparer, batched=True, remove_columns=cols)
valid_tok = valid.map(preparer, batched=True, remove_columns=cols)

import numpy as np, torch
from transformers import AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer
from peft import LoraConfig, get_peft_model, TaskType

base = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT)
lora = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q", "k", "v", "o"])
model = get_peft_model(base, lora)
model.print_trainable_parameters()

def metrics(p):
    preds = np.where(p.predictions != -100, p.predictions, tok.pad_token_id)
    labels = np.where(p.label_ids != -100, p.label_ids, tok.pad_token_id)
    return score_rouge([trois_phrases(t) for t in tok.batch_decode(preds, skip_special_tokens=True)],
                       tok.batch_decode(labels, skip_special_tokens=True))

args = Seq2SeqTrainingArguments(
    output_dir="outputs", per_device_train_batch_size=8, per_device_eval_batch_size=16,
    num_train_epochs=4, learning_rate=1e-3, warmup_ratio=0.05, fp16=False,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    predict_with_generate=True, generation_max_length=MAX_TGT,
    load_best_model_at_end=True, metric_for_best_model="rougeL", label_names=["labels"], report_to="none")
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_tok, eval_dataset=valid_tok,
                         data_collator=DataCollatorForSeq2Seq(tok, model=model), compute_metrics=metrics)
trainer.train()

# Publication
# Adaptateur seul → `MODEL_ID-lora` ; modèle fusionné (utilisable par `pipeline` et le Space) → `MODEL_ID`.

model.push_to_hub(MODEL_ID + "-lora")
merged = model.merge_and_unload()
merged.push_to_hub(MODEL_ID); tok.push_to_hub(MODEL_ID)
print("https://huggingface.co/" + MODEL_ID)

# Journal des essais
# | Essai | N_TRAIN | r | lr | epochs | rougeL val | remarque |
# |---|---|---|---|---|---|---|
# | 1 | 4000 | 16 | 1e-3 | 4 | | |
# > Comparaison possible : fine-tuning complet de mT5-small (300 M params, tient sur le T4 en batch 4).
