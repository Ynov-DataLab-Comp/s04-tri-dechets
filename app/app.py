import gradio as gr
from pathlib import Path
from transformers import pipeline

MODEL_ID = "datalab-comp-ynov/s04-tri-dechets-groupeA"  # à adapter
clf = pipeline("image-classification", model=MODEL_ID)

def predict(img):
    return {r["label"]: r["score"] for r in clf(img)}

exemples = [[str(p)] for p in sorted(Path("examples").glob("*.jpg"))]

gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Photo"),
    outputs=gr.Label(num_top_classes=3, label="Prédiction"),
    title="Tri des déchets par photo",
    description="Dire dans quelle poubelle va un déchet (plastique, verre, papier, métal...) à partir d'une photo.",
    examples=exemples or None,
).launch()
