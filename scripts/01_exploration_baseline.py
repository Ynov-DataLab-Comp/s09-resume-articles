# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "evaluate",
#     "nltk",
#     "pandas",
#     "protobuf",
#     "rouge_score",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S09 · Résumé d'articles tech en français · Exploration + baseline du modèle de base
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\01_exploration_baseline.py -Flavor a10g-small

import os
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 01 · Exploration + baselines
# Longueur des articles et résumés, puis 2 baselines : **lead-3** (les 3 premières phrases) et le modèle de base sans fine-tuning.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "datalab-comp-ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/s09-resume-articles-{GROUPE}"
DATASET_ID = "csebuetnlp/xlsum"
CHECKPOINT = "google/mt5-small"
MAX_SRC, MAX_TGT = 512, 96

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

import pandas as pd
print(pd.DataFrame({"mots_article": [len(t.split()) for t in ds["train"]["text"][:2000]],
              "mots_resume": [len(t.split()) for t in ds["train"]["summary"][:2000]]}).describe())

print(ds["train"][0]["text"][:800]); print("\n→ RÉSUMÉ :", ds["train"][0]["summary"])

# Baseline 1 : lead-3

N_EVAL = 200
test = ds["test"].select(range(N_EVAL))
lead3 = [trois_phrases(t) for t in test["text"]]
print("lead-3 :", score_rouge(lead3, test["summary"]))

# Baseline 2 : modèle de base sans fine-tuning
# mT5 n'a jamais appris à résumer : le résultat est mauvais, c'est normal et c'est le point de départ.

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
dev = "cuda" if torch.cuda.is_available() else "cpu"

def resumer(model_id, textes, bs=8):
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(dev).eval()
    out = []
    for k in range(0, len(textes), bs):
        enc = tok(textes[k:k + bs], max_length=MAX_SRC, truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            ids = m.generate(**enc, max_new_tokens=MAX_TGT, num_beams=4, no_repeat_ngram_size=3)
        out += [trois_phrases(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
    return out

base = resumer(CHECKPOINT, test["text"][:50])
print("base (50 ex.) :", score_rouge(base, test["summary"][:50]))
print(base[:3])
