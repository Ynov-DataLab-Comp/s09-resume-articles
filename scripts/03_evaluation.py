# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "evaluate",
#     "huggingface_hub",
#     "nltk",
#     "pandas",
#     "protobuf",
#     "rouge_score",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S09 · Résumé d'articles tech en français · Évaluation, figures, analyse d'erreurs
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\03_evaluation.py -Flavor a10g-small

import os
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 03 · Évaluation automatique et humaine
# ROUGE vs baselines, puis grille humaine sur 20 résumés (fidélité, clarté, hallucinations).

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

from huggingface_hub import upload_file
def publier_figure(path):
    """Envoie une figure / un CSV dans le repo du modèle (dossier eval/) pour la récupérer et la mettre dans docs/figures/."""
    upload_file(path_or_fileobj=path, path_in_repo=f"eval/{path}", repo_id=MODEL_ID)
    print("→", f"https://huggingface.co/{MODEL_ID}/blob/main/eval/{path}")

import pandas as pd
N_EVAL = 200
test = ds["test"].select(range(N_EVAL))
preds = resumer(MODEL_ID, test["text"])
base = resumer(CHECKPOINT, test["text"])
lead3 = [trois_phrases(t) for t in test["text"]]
comp = pd.DataFrame([score_rouge(lead3, test["summary"]), score_rouge(base, test["summary"]), score_rouge(preds, test["summary"])],
                    index=["lead-3", "base non fine-tuné", "fine-tuné LoRA"])
comp.to_csv("rouge.csv"); publier_figure("rouge.csv")
print(comp)

# Grille d'évaluation humaine (20 résumés)
# Le CSV est envoyé dans le repo du modèle (`eval/grille_humaine.csv`) : le télécharger, le remplir à plusieurs dans `eval/` du repo GitHub, puis analyser ci-dessous.
# - **fidélite** (1-5) : le résumé dit-il vrai par rapport à l'article ?
# - **clarte** (1-5) : se lit-il bien ?
# - **hallucination** (oui/non) : contient-il une info absente de l'article (nom, chiffre, date) ?

grille = pd.DataFrame({"id": test["id"][:20], "article": [t[:1500] for t in test["text"][:20]],
                       "resume_reference": test["summary"][:20], "resume_modele": preds[:20],
                       "fidelite_1a5": "", "clarte_1a5": "", "hallucination_oui_non": "", "commentaire": ""})
grille.to_csv("grille_humaine.csv", index=False); publier_figure("grille_humaine.csv")

# Une fois la grille remplie et commitée dans eval/ du repo GitHub (public) :
GITHUB_REPO = f"Ynov-DataLab-Comp/s09-resume-articles-{GROUPE}"
g = pd.read_csv(f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/eval/grille_humaine.csv")
print(g[["fidelite_1a5", "clarte_1a5"]].astype(float).describe().round(2))
print("Taux d'hallucination :", (g["hallucination_oui_non"].str.lower() == "oui").mean())
