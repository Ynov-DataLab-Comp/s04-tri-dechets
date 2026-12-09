# S04 · Tri des déchets par photo

Datalab Comp. · YLabs Ynov · Projet Hugging Face n°04

Dire dans quelle poubelle va un déchet (plastique, verre, papier, métal...) à partir d'une photo.

| Tâche ML | Durée | Difficulté | Modèle de base | Métrique |
|---|---|---|---|---|
| Vision (classification d'images) | 8 h (2 demi-journées) | Moyen | `facebook/convnext-tiny-224` | Accuracy, F1 macro |

## Liens du projet (à compléter)
| | Lien |
|---|---|
| Modèle | https://huggingface.co/ynov/datalab-s04-tri-dechets-groupeA |
| Dataset | https://huggingface.co/datasets/garythung/trashnet |
| Space | https://huggingface.co/spaces/ynov/datalab-s04-tri-dechets-groupeA-demo |

## Démarrer
1. Sur GitHub : **Use this template** > owner `Ynov-DataLab-Comp` > nom `s04-tri-dechets-<groupe>`
2. Cloner le repo, l'ouvrir dans VS Code, puis dans le terminal : `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
   (installe `uv` et la CLI Hugging Face, puis connexion HF avec un token en écriture)
3. Remplir `projet.env` : `GROUPE` et `RESOURCE_GROUP_ID` (ID du resource group du labo dans l'orga HF Ynov, donné par le directeur de labo)
4. Lancer les scripts depuis VS Code : `Ctrl+Shift+P` > **Tasks: Run Task** > tâche `HF Job` (GPU Hugging Face) ou `Local`
5. Dupliquer le "Modèle de projet" dans Notion et y coller le lien de ce repo

## Scripts
Les calculs lourds tournent sur les GPU Hugging Face (**Jobs**, facturés à la seconde sur les crédits). Rien à installer pour le GPU.

| Script | Où | Rôle |
|---|---|---|
| `scripts/01_exploration.py` | local | Exploration des données |
| `scripts/02_training_full.py` | GPU HF (Job) | Fine-tuning + publication du modèle |
| `scripts/02b_training_lora.py` | GPU HF (Job) | Fine-tuning LoRA + publication |
| `scripts/03_evaluation.py` | GPU HF (Job) | Évaluation, figures, analyse d'erreurs |

En ligne de commande : `.\job.ps1 -Script scripts\02_xxx.py -Flavor t4-small` ou `.\local.ps1 -Script scripts\00_xxx.py`.
Suivi : tâche `HF Job : lister mes jobs` / `logs` / `annuler`, ou https://huggingface.co/settings/jobs.
Figures et tableaux produits par l'évaluation : tâche `Récupérer les figures d'évaluation` (→ `docs/figures/`).

## Organisation
```
scripts/      01_exploration · 02_training_full · 02b_training_lora · 03_evaluation
app/          Space Gradio (app.py, requirements.txt, README du Space)
docs/         cahier des charges, analyse, REX, mémoire, figures/
test_images/  photos maison (lues par 03 via GitHub raw)
```

## Avancement
### Demi-journée 1
- [ ] Cahier des charges validé
- [ ] Catégories choisies (01)
- [ ] Photos maison dans test_images/
- [ ] Fine-tuning complet (02)

### Demi-journée 2
- [ ] Fine-tuning LoRA (02b)
- [ ] Tableau comparatif complet vs LoRA (03)
- [ ] F1 par classe + analyse d'erreurs
- [ ] Model card + Space
- [ ] REX + mémoire

## Règles Git du groupe
- 1 issue par tâche, 1 branche par tâche (`feat/...`), PR relue par un autre membre avant merge
- 1 script = 1 responsable à la fois ; pair programming possible avec Live Share
- Poids des modèles, datasets et audios : sur le Hub, jamais sur Git
- Un job GPU ne voit pas les fichiers du PC : les données passent par le Hub (ou par GitHub pour les petites images de test)
- Un job oublié coûte des crédits : vérifier `hf jobs ls` en fin de séance, annuler avec `hf jobs cancel <id>`

## Livrables
1. Cahier des charges validé par le directeur de labo (`docs/cahier_des_charges.md`)
2. Analyse du sujet (`docs/analyse.md`)
3. Réalisation : dataset, scripts reproductibles, modèle publié sur le Hub avec sa model card
4. REX (`docs/rex.md`)
5. Mémoire technique, 5 à 10 pages (`docs/memoire_technique.md`)

Rendu : fin de la 2e demi-journée. Renseigner les liens du dataset, du modèle et du Space dans la fiche projet Notion.
