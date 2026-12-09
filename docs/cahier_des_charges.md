# Cahier des charges · S04 Tri des déchets par photo

- **Groupe** :
- **Membres** :
- **Validé par le directeur de labo le** :

## Contexte
Une collectivité veut une appli qui aide les habitants à trier leurs déchets correctement.

## Objectif
Fine-tuner un modèle de vision qui indique la catégorie de tri à partir d'une photo.

## Périmètre
| Dans le périmètre | Hors périmètre |
|---|---|
| 5 à 6 catégories, comparaison fine-tuning complet vs LoRA, démo Gradio | Détection de plusieurs objets sur une même photo, règles de tri par commune |

## Données
Dataset `garythung/trashnet` (Hub, MIT) : 5 054 photos, 6 classes (cardboard, glass, metal, paper, plastic, trash), un seul split à découper. + quelques photos maison du groupe dans `test_images/`.

## Solution technique
| | |
|---|---|
| Modèle de base | `facebook/convnext-tiny-224` |
| Techniques | Trainer, LoRA / PEFT |
| Métrique | Accuracy, F1 macro |
| Démo | Space Gradio |

## Critères de réussite
- [ ] F1 macro ≥ 0,80
- [ ] Comparaison chiffrée fine-tuning complet vs LoRA (score, temps d'entraînement, taille du modèle)

## Découpage
| Demi-journée | Contenu |
|---|---|
| 1 | Analyse du sujet et validation du cahier des charges, choix des catégories, dataset + quelques photos maison, fine-tuning complet |
| 2 | Fine-tuning LoRA et comparaison, analyse d'erreurs, model card, publication et Space, REX et mémoire technique |

## Points d'attention
- Classes déséquilibrées : regarder le F1 par classe, pas seulement l'accuracy.

## Répartition des rôles
| Membre | Rôle principal | Notebook / fichier |
|---|---|---|
| | | |
| | | |
| | | |
