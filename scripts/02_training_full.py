# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "numpy",
#     "protobuf",
#     "scikit-learn",
#     "sentencepiece",
#     "torch",
#     "torchvision",
#     "transformers",
# ]
# ///

# S04 · Tri des déchets par photo · Fine-tuning + publication du modèle
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\02_training_full.py -Flavor t4-small

import os

# 02 · Fine-tuning complet
# Fine-tuning de `facebook/convnext-tiny-224` avec le Trainer. `ColorJitter` = robustesse à la lumière.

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

from datasets import load_dataset, DatasetDict
raw = load_dataset(DATASET_ID, split="train")
tmp = raw.train_test_split(test_size=0.3, stratify_by_column="label", seed=42)
vt = tmp["test"].train_test_split(test_size=0.5, stratify_by_column="label", seed=42)
ds = DatasetDict({"train": tmp["train"], "validation": vt["train"], "test": vt["test"]})
LABELS = ds["train"].features["label"].names
print(ds); print(LABELS)

from transformers import AutoImageProcessor
from torchvision.transforms import (Compose, RandomResizedCrop, RandomHorizontalFlip, ColorJitter,
                                    Resize, CenterCrop, ToTensor, Normalize)
proc = AutoImageProcessor.from_pretrained(CHECKPOINT)
size = proc.size.get("height") or proc.size.get("shortest_edge")
norm = Normalize(proc.image_mean, proc.image_std)
train_tf = Compose([RandomResizedCrop(size), RandomHorizontalFlip(), ColorJitter(0.3, 0.3, 0.3), ToTensor(), norm])
eval_tf = Compose([Resize(size), CenterCrop(size), ToTensor(), norm])

def apply(tf):
    def f(batch):
        batch["pixel_values"] = [tf(img.convert("RGB")) for img in batch["image"]]
        return batch
    return f

ds["train"].set_transform(apply(train_tf))
ds["validation"].set_transform(apply(eval_tf))
ds["test"].set_transform(apply(eval_tf))

import torch, numpy as np, time, os
from sklearn.metrics import accuracy_score, f1_score

def collate(b):
    return {"pixel_values": torch.stack([x["pixel_values"] for x in b]),
            "labels": torch.tensor([x["label"] for x in b])}

def metrics(p):
    y_pred, y = np.argmax(p.predictions, 1), p.label_ids
    return {"accuracy": accuracy_score(y, y_pred), "f1_macro": f1_score(y, y_pred, average="macro")}

from transformers import AutoModelForImageClassification, TrainingArguments, Trainer
model = AutoModelForImageClassification.from_pretrained(
    CHECKPOINT, num_labels=len(LABELS),
    id2label={i: l for i, l in enumerate(LABELS)}, label2id={l: i for i, l in enumerate(LABELS)},
    ignore_mismatched_sizes=True)   # remplace la tête ImageNet par la nôtre
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Paramètres entraînés : {n_train / 1e6:.1f} M")

args = TrainingArguments(
    output_dir="outputs", per_device_train_batch_size=32, per_device_eval_batch_size=64,
    num_train_epochs=4, learning_rate=5e-5, fp16=torch.cuda.is_available(),
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="f1_macro",
    remove_unused_columns=False,   # sinon la colonne image est supprimée
    push_to_hub=True, hub_model_id=MODEL_ID, report_to="none")
trainer = Trainer(model=model, args=args, data_collator=collate, train_dataset=ds["train"],
                  eval_dataset=ds["validation"], processing_class=proc, compute_metrics=metrics)

t0 = time.time(); trainer.train(); duree = time.time() - t0
test = trainer.evaluate(ds["test"], metric_key_prefix="test")
trainer.save_model("outputs/final")
taille = sum(os.path.getsize(os.path.join("outputs/final", f)) for f in os.listdir("outputs/final")) / 1e6
print({"méthode": "complet", "f1_macro_test": round(test["test_f1_macro"], 3), "temps_min": round(duree / 60, 1),
       "params_entraînés_M": round(n_train / 1e6, 1), "taille_Mo": round(taille)})

trainer.push_to_hub(finetuned_from=CHECKPOINT, dataset=DATASET_ID, tasks="image-classification")
print("https://huggingface.co/" + MODEL_ID)

# Journal des essais
# | Essai | epochs | lr | batch | augmentation | f1 val | f1 test | remarque |
# |---|---|---|---|---|---|---|---|
# | 1 | 4 | 5e-5 | 32 | crop+flip+jitter | | | |
