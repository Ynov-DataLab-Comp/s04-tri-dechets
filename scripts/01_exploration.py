# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
#     "matplotlib",
#     "pandas",
# ]
# ///

# S04 · Tri des déchets par photo · Exploration des données
# Lancer en LOCAL (lit les fichiers du repo) : tâche VS Code "Local : lancer un script"
#   ou  .\local.ps1 -Script scripts\01_exploration.py

import os
import matplotlib
matplotlib.use("Agg")   # pas d'écran : les figures sont enregistrées en fichiers
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 01 · Exploration des images
# Répartition des classes, aperçu des images, conditions de prise de vue.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "datalab-comp-ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/s04-tri-dechets-{GROUPE}"
DATASET_ID = "garythung/trashnet"
CHECKPOINT = "facebook/convnext-tiny-224"
GITHUB_REPO = f"Ynov-DataLab-Comp/s04-tri-dechets-{GROUPE}"   # repo du groupe (public) pour lire test_images/

from datasets import load_dataset, DatasetDict
raw = load_dataset(DATASET_ID, split="train")
tmp = raw.train_test_split(test_size=0.3, stratify_by_column="label", seed=42)
vt = tmp["test"].train_test_split(test_size=0.5, stratify_by_column="label", seed=42)
ds = DatasetDict({"train": tmp["train"], "validation": vt["train"], "test": vt["test"]})
LABELS = ds["train"].features["label"].names
print(ds); print(LABELS)

# Répartition des classes

import pandas as pd
pd.DataFrame({k: pd.Series(ds[k]["label"]).map(dict(enumerate(LABELS))).value_counts() for k in ds})

# Aperçu : 4 images par classe

import matplotlib.pyplot as plt
fig, axes = plt.subplots(len(LABELS), 4, figsize=(12, 2.6 * len(LABELS)))
labels_train = ds["train"]["label"]
for c, name in enumerate(LABELS):
    idx = [k for k, l in enumerate(labels_train) if l == c][:4]
    for j, k in enumerate(idx):
        axes[c, j].imshow(ds["train"][k]["image"]); axes[c, j].axis("off")
    axes[c, 0].set_title(name, loc="left")
plt.tight_layout(); plt.savefig("docs/figures/apercu_classes.png", dpi=110)

# Observations (→ `docs/analyse.md`)
# - Équilibre des classes :
# - Fonds / lumière / cadrage :
# - Ce qui risque de poser problème sur des photos réelles :
