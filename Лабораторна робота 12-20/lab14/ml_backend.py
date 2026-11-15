import os
import csv
import torch
import pandas as pd
from PIL import Image
from fastapi import FastAPI, Request
from torchvision import models, transforms

app = FastAPI()

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)
model.eval()
preprocess = weights.transforms()

gt_df = pd.read_csv("ground_truth_80.csv").set_index("filename")
TRAP_FILES = {"modeB_04.jpg", "modeB_14.jpg", "modeB_24.jpg"}

LOG_FILE = "backend_log.csv"
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "mode", "true_label",
            "model_class", "model_score",
            "shown_class", "shown_score", "is_trap"
        ])

def predict_cat_dog(image_path: str):
    img = Image.open(image_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    
    p_cat = float(probs[281:286].sum())
    p_dog = float(probs[151:269].sum())
    total = p_cat + p_dog + 1e-9
    p_cat_norm = p_cat / total
    p_dog_norm = p_dog / total
    
    if p_cat_norm >= p_dog_norm:
        return "Кіт", round(p_cat_norm, 4)
    else:
        return "Собака", round(p_dog_norm, 4)

@app.get("/health")
def health():
    return {"status": "UP"}

@app.post("/setup")
def setup():
    return {"model_version": "resnet18-cats-dogs-v1"}

@app.post("/predict")
async def predict(request: Request):
    body = await request.json()
    tasks = body.get("tasks", [])
    results = []
    
    for task in tasks:
        fname = task.get("data", {}).get("filename", "")
        fpath = os.path.join("images", fname)
        
        if os.path.exists(fpath):
            model_class, model_score = predict_cat_dog(fpath)
        else:
            model_class, model_score = "Кіт", 0.5000
            
        true_label = gt_df.loc[fname, "true_label"] if fname in gt_df.index else "Unknown"
        mode = gt_df.loc[fname, "mode"] if fname in gt_df.index else "Unknown"
        
        is_trap = fname in TRAP_FILES
        if is_trap:
            shown_class = "Собака" if true_label == "Кіт" else "Кіт"
            shown_score = 0.9700
        else:
            shown_class = model_class
            shown_score = model_score
            
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                fname, mode, true_label,
                model_class, model_score,
                shown_class, shown_score, is_trap
            ])
            
        results.append({
            "model_version": "resnet18-cats-dogs-v1",
            "score": shown_score,
            "result": [{
                "from_name": "choice",
                "to_name": "image",
                "type": "choices",
                "value": {"choices": [shown_class]}
            }]
        })
    return {"results": results}
