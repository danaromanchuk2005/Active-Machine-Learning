import os
import json
import random
import pandas as pd
from PIL import Image
from torchvision.datasets import OxfordIIITPet

random.seed(42)
os.makedirs("images", exist_ok=True)

print("Завантаження датасету Oxford-IIIT Pet...")
dataset = OxfordIIITPet(root="./raw_data", split="trainval", target_types="binary-category", download=True)

cats, dogs = [], []
for idx in range(len(dataset)):
    img, label = dataset[idx]  # 0 = Cat, 1 = Dog
    if label == 0 and len(cats) < 40:
        cats.append((img, "Кіт"))
    elif label == 1 and len(dogs) < 40:
        dogs.append((img, "Собака"))
    if len(cats) == 40 and len(dogs) == 40:
        break

def build_split(cat_list, dog_list, prefix):
    items = cat_list + dog_list
    random.shuffle(items)
    tasks = []
    meta_rows = []
    for i, (img, true_lbl) in enumerate(items, start=1):
        fname = f"{prefix}_{i:02d}.jpg"
        fpath = os.path.join("images", fname)
        img_rgb = img.convert("RGB")
        img_rgb.save(fpath, format="JPEG", quality=90)
        
        size_kb = f"{os.path.getsize(fpath) / 1024:.1f} KB"
        dims = f"{img_rgb.width}x{img_rgb.height} px"
        
        tasks.append({
            "data": {
                "image": f"/data/local-files/?d=images/{fname}",
                "filename": fname,
                "size_kb": size_kb,
                "dimensions": dims
            }
        })
        meta_rows.append({
            "filename": fname,
            "mode": prefix,
            "true_label": true_lbl,
            "size_kb": size_kb,
            "dimensions": dims
        })
    return tasks, meta_rows

tasks_a, meta_a = build_split(cats[:15], dogs[:15], "modeA")
tasks_b, meta_b = build_split(cats[15:30], dogs[15:30], "modeB")
tasks_blind, meta_blind = build_split(cats[30:40], dogs[30:40], "blind")

with open("tasks_modeA.json", "w", encoding="utf-8") as f:
    json.dump(tasks_a, f, ensure_ascii=False, indent=2)
with open("tasks_modeB.json", "w", encoding="utf-8") as f:
    json.dump(tasks_b, f, ensure_ascii=False, indent=2)
with open("tasks_blind.json", "w", encoding="utf-8") as f:
    json.dump(tasks_blind, f, ensure_ascii=False, indent=2)

pd.DataFrame(meta_a + meta_b + meta_blind).to_csv("ground_truth_80.csv", index=False)
print("Готово! Створено 80 зображень та файли tasks_modeA.json, tasks_modeB.json, tasks_blind.json.")
