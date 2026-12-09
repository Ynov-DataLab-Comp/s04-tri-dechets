---
title: S04 Tri des déchets
emoji: ♻️
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

Démo du projet S04 (Datalab Comp. · YLabs Ynov) : Dire dans quelle poubelle va un déchet (plastique, verre, papier, métal...) à partir d'une photo.

Pour publier : créer un Space Gradio `ynov/datalab-s04-tri-dechets-<groupe>-demo`, puis y pousser le contenu de ce dossier
(`hf repo create ynov/datalab-s04-tri-dechets-<groupe>-demo --repo-type space --space-sdk gradio --resource-group-id <ID>` puis `hf upload ynov/datalab-s04-tri-dechets-<groupe>-demo app/ . --repo-type space`).
Copier quelques photos de `test_images/` dans `app/examples/` pour avoir des exemples cliquables.
