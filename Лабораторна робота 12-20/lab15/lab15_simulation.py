import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score

np.random.seed(42)
n_objects = 1000
n_classes = 4

# Золотий стандарт (Ground Truth)
true_labels = np.random.randint(0, n_classes, size=n_objects)

# Симуляція 5 анотаторів
annotations = np.zeros((n_objects, 5), dtype=int)

for i in range(n_objects):
    # A1: Експерт (~95%)[cite: 11]
    annotations[i, 0] = true_labels[i] if np.random.rand() < 0.95 else np.random.randint(0, n_classes)
    # A2: Середній (~80%)[cite: 11]
    annotations[i, 1] = true_labels[i] if np.random.rand() < 0.80 else np.random.randint(0, n_classes)
    # A3: Неуважний (втома в другій половині)[cite: 11]
    acc_a3 = 0.85 if i < n_objects / 2 else 0.45
    annotations[i, 2] = true_labels[i] if np.random.rand() < acc_a3 else np.random.randint(0, n_classes)
    # A4: Упереджений (плутає клас 0 на 1)[cite: 11]
    if np.random.rand() < 0.85:
        annotations[i, 3] = 1 if true_labels[i] == 0 else true_labels[i]
    else:
        annotations[i, 3] = np.random.randint(0, n_classes)
    # A5: Спамер (повний рандом)[cite: 11]
    annotations[i, 4] = np.random.randint(0, n_classes)

# Majority Vote
mv_labels = []
for row in annotations:
    vals, counts = np.unique(row, return_counts=True)
    mv_labels.append(vals[np.argmax(counts)])
mv_labels = np.array(mv_labels)

# Зважений метод (Dawid-Skene симуляція)
def weighted_ds(ann_matrix, true_sample):
    weights = []
    for j in range(ann_matrix.shape[1]):
        acc = accuracy_score(true_sample[:50], ann_matrix[:50, j])
        weights.append(max(acc, 0.1))
    weights = np.array(weights)
    weights = weights / np.sum(weights)
    
    agg = []
    for row in ann_matrix:
        scores = np.zeros(n_classes)
        for j, label in enumerate(row):
            scores[label] += weights[j]
        agg.append(np.argmax(scores))
    return np.array(agg)

ds_labels = weighted_ds(annotations, true_labels)

# Метрики
annotator_names = ['A1 (Експерт)', 'A2 (Середній)', 'A3 (Неуважний)', 'A4 (Упереджений)', 'A5 (Спамер)']
metrics_data = []
for j, name in enumerate(annotator_names):
    acc = accuracy_score(true_labels, annotations[:, j])
    kappa = cohen_kappa_score(true_labels, annotations[:, j])
    metrics_data.append({'Анотатор': name, 'Точність': round(acc, 4), 'Каппа Коена': round(kappa, 4)})

df_metrics = pd.DataFrame(metrics_data)
print("=== МЕТРИКИ АНОТАТОРІВ ===")
print(df_metrics)
print(f"\nТочність Majority Vote: {accuracy_score(true_labels, mv_labels):.4f}")
print(f"Точність Dawid-Skene: {accuracy_score(true_labels, ds_labels):.4f}")
