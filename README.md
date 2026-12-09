# S09 · Résumé d'articles tech en français

Datalab Comp. · YLabs Ynov · Projet Hugging Face n°09

Résumer en 3 phrases un article tech. Bon terrain pour comparer métriques automatiques et avis humain.

| Tâche ML | Durée | Difficulté | Modèle de base | Métrique |
|---|---|---|---|---|
| Résumé | 12 h (3 demi-journées) | Difficile | `google/mt5-small` | ROUGE + évaluation humaine sur un échantillon |

## Liens du projet (à compléter)
| | Lien |
|---|---|
| Modèle | https://huggingface.co/datalab-comp-ynov/s09-resume-articles-groupeA |
| Dataset | https://huggingface.co/datasets/csebuetnlp/xlsum |
| Space | https://huggingface.co/spaces/datalab-comp-ynov/s09-resume-articles-groupeA-demo |

## Démarrer
1. Sur GitHub : **Use this template** > owner `Ynov-DataLab-Comp` > nom `s09-resume-articles-<groupe>`
2. Cloner le repo, puis dans le dossier : `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
3. `code .` > ouvrir un notebook > **Select Kernel** > **Colab** > **New Colab Server** > **GPU T4**
4. Remplir la cellule de config (`HF_ORG`, `GROUPE`) en haut de chaque notebook
5. Dupliquer le "Modèle de projet" dans Notion et y coller le lien de ce repo

## Organisation
```
notebooks/    01_exploration_baseline · 02_training_lora · 03_evaluation
app/          Space Gradio (app.py, requirements.txt, README du Space)
docs/         cahier des charges, analyse, REX, mémoire, figures/
eval/         grille d'évaluation humaine (CSV généré par 03)
```

## Avancement
### Demi-journée 1
- [ ] Cahier des charges validé
- [ ] Préparation du dataset (01)
- [ ] Baselines : lead-3 + modèle de base (01)

### Demi-journée 2
- [ ] Fine-tuning LoRA (02)
- [ ] Premières évaluations ROUGE

### Demi-journée 3
- [ ] ROUGE final vs baselines (03)
- [ ] Grille humaine sur 20 résumés + hallucinations
- [ ] Model card + Space
- [ ] REX + mémoire

## Règles Git du groupe
- 1 issue par tâche, 1 branche par tâche (`feat/...`), PR relue par un autre membre avant merge
- 1 notebook = 1 personne à la fois (un `.ipynb` modifié à deux = conflit JSON)
- Les sorties des notebooks sont nettoyées au commit (nbstripout, installé par `setup.ps1`)
- Poids des modèles et gros fichiers de données : sur le Hub, jamais sur Git
- Le runtime Colab ne voit pas les fichiers du PC : passer par le Hub ou par GitHub

## Livrables
1. Cahier des charges validé par le directeur de labo (`docs/cahier_des_charges.md`)
2. Analyse du sujet (`docs/analyse.md`)
3. Réalisation : dataset, notebooks reproductibles, modèle publié sur le Hub avec sa model card
4. REX (`docs/rex.md`)
5. Mémoire technique, 5 à 10 pages (`docs/memoire_technique.md`)

Rendu : fin de la 3e demi-journée. Renseigner les liens du dataset, du modèle et du Space dans la fiche projet Notion.
