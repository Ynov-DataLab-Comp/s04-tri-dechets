# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "pillow",
#     "protobuf",
#     "requests",
#     "scikit-learn",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S04 · Tri des déchets par photo · Évaluation, figures, analyse d'erreurs
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\03_evaluation.py -Flavor t4-small

import os
import matplotlib
matplotlib.use("Agg")   # pas d'écran : les figures sont enregistrées en fichiers
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 03 · Évaluation
# Matrice de confusion, F1 par classe, erreurs, et test sur des photos hors dataset.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s04-tri-dechets-{GROUPE}"
DATASET_ID = "garythung/trashnet"
CHECKPOINT = "facebook/convnext-tiny-224"
GITHUB_REPO = f"Ynov-DataLab-Comp/s04-tri-dechets-{GROUPE}"   # repo du groupe (public) pour lire test_images/

# Création des repos dans le resource group Ynov du labo (sinon le Hub refuse l'écriture)
from huggingface_hub import create_repo
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
def creer_repo(repo_id, repo_type="model"):
    create_repo(repo_id, repo_type=repo_type, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)
creer_repo(MODEL_ID)
creer_repo(MODEL_ID + "-lora-merged")

from datasets import load_dataset, DatasetDict
raw = load_dataset(DATASET_ID, split="train")
tmp = raw.train_test_split(test_size=0.3, stratify_by_column="label", seed=42)
vt = tmp["test"].train_test_split(test_size=0.5, stratify_by_column="label", seed=42)
ds = DatasetDict({"train": tmp["train"], "validation": vt["train"], "test": vt["test"]})
LABELS = ds["train"].features["label"].names
print(ds); print(LABELS)

from huggingface_hub import upload_file
def publier_figure(path):
    """Envoie une figure / un CSV dans le repo du modèle (dossier eval/) pour la récupérer et la mettre dans docs/figures/."""
    upload_file(path_or_fileobj=path, path_in_repo=f"eval/{path}", repo_id=MODEL_ID)
    print("→", f"https://huggingface.co/{MODEL_ID}/blob/main/eval/{path}")

import torch, numpy as np, pandas as pd, matplotlib.pyplot as plt
from transformers import pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, f1_score
dev = 0 if torch.cuda.is_available() else -1

def evaluer(model_id):
    clf = pipeline("image-classification", model=model_id, device=dev)
    l2i = {l: i for i, l in enumerate(LABELS)}
    preds = clf([x["image"].convert("RGB") for x in ds["test"]], batch_size=32)
    return clf, np.array([l2i[p[0]["label"]] for p in preds])

clf, y_pred = evaluer(MODEL_ID)
y_true = np.array(ds["test"]["label"])
print("Accuracy :", round(accuracy_score(y_true, y_pred), 3), "| F1 macro :", round(f1_score(y_true, y_pred, average="macro"), 3))
print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=LABELS, xticks_rotation=30)
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=120); publier_figure("confusion_matrix.png")

# Images mal classées

errs = np.where(y_true != y_pred)[0]
print(len(errs), "erreurs")
fig, axes = plt.subplots(1, max(1, min(6, len(errs))), figsize=(18, 3.5), squeeze=False)
for ax, k in zip(axes[0], errs[:6]):
    ax.imshow(ds["test"][int(k)]["image"]); ax.axis("off")
    ax.set_title(f"vrai: {LABELS[y_true[k]]}\nprédit: {LABELS[y_pred[k]]}", fontsize=9)
plt.tight_layout(); plt.savefig("erreurs.png", dpi=110); publier_figure("erreurs.png")

# Comparaison fine-tuning complet vs LoRA
# Score recalculé ici, temps et taille repris des sorties de `02_training_full` et `02b_training_lora`.

_, y_lora = evaluer(MODEL_ID + "-lora-merged")
comp = pd.DataFrame({
    "f1_macro_test": [f1_score(y_true, y_pred, average="macro"), f1_score(y_true, y_lora, average="macro")],
    "temps_min": [None, None],            # à reporter depuis 02 / 02b
    "params_entraînés_M": [None, None],   # idem
    "taille_Mo": [None, None],            # idem (adaptateur seul pour LoRA)
}, index=["complet", "LoRA"]).round(3)
comp.to_csv("comparaison_full_lora.csv"); publier_figure("comparaison_full_lora.csv")
print(comp)

# Photos hors dataset
# Mettre les photos dans `test_images/` du repo GitHub (public), les commiter, puis lancer cette cellule.

from PIL import Image
import requests, io
RAW = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/test_images"
PHOTOS = {
"01_bouteille_plastique.jpg": "plastique maison",
"02_bocal_verre.jpg": "verre maison",
"03_canette.jpg": "métal maison",
"04_carton.jpg": "carton maison",
"05_deux_objets.jpg": "2 objets (hors périmètre)",
}
fig, axes = plt.subplots(1, len(PHOTOS), figsize=(18, 4))
for ax, (f, cond) in zip(axes, PHOTOS.items()):
    rep = requests.get(f"{RAW}/{f}")
    if rep.status_code != 200:
        ax.set_title(f"{f} introuvable", fontsize=8); ax.axis("off"); continue
    img = Image.open(io.BytesIO(rep.content)).convert("RGB")
    top = clf(img)[0]
    ax.imshow(img); ax.axis("off"); ax.set_title(f"{cond}\n{top['label']} ({top['score']:.0%})", fontsize=9)
plt.tight_layout(); plt.savefig("photos_reelles.png", dpi=110); publier_figure("photos_reelles.png")

# Commentaire (→ mémoire)
# - Confusions principales :
# - Comportement hors conditions du dataset :
# - Le modèle n'a pas de classe "inconnu" : il répond toujours une des classes, même hors périmètre.
