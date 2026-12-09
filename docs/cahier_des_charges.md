# Cahier des charges · S09 Résumé d'articles tech en français

- **Groupe** :
- **Membres** :
- **Validé par le directeur de labo le** :

## Contexte
Une newsletter tech veut gagner du temps en générant un premier résumé des articles qu'elle relaie.

## Objectif
Fine-tuner un modèle de résumé en français (3 phrases maximum).

## Périmètre
| Dans le périmètre | Hors périmètre |
|---|---|
| Résumé abstractif, LoRA pour tenir dans la mémoire GPU, évaluation automatique et humaine | Résumé de PDF ou de vidéos, multilingue |

## Données
Dataset `csebuetnlp/xlsum`, config `french` (articles BBC Afrique, 8 697 train / 1 086 validation / 1 086 test, colonnes `text` et `summary`, licence CC BY-NC-SA 4.0). Chargé depuis sa version Parquet. Possibilité d'ajouter quelques articles tech pour l'évaluation humaine.

## Solution technique
| | |
|---|---|
| Modèle de base | `google/mt5-small` |
| Techniques | Trainer, LoRA / PEFT |
| Métrique | ROUGE + évaluation humaine sur un échantillon |
| Démo | Space Gradio |

## Critères de réussite
- [ ] ROUGE meilleur que le modèle de base
- [ ] Grille d'évaluation humaine remplie sur 20 résumés (fidélité, clarté)

## Découpage
| Demi-journée | Contenu |
|---|---|
| 1 | Analyse du sujet et validation du cahier des charges, préparation du dataset, baseline sans fine-tuning |
| 2 | Fine-tuning LoRA, premières évaluations ROUGE |
| 3 | Évaluation humaine, model card, publication et Space, REX et mémoire technique |

## Points d'attention
- Repérer les hallucinations (informations inventées) : c'est le point clé de l'analyse d'erreurs.

## Répartition des rôles
| Membre | Rôle principal | Notebook / fichier |
|---|---|---|
| | | |
| | | |
| | | |
