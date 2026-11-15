import numpy as np
import pandas as pd

np.random.seed(42)

# 1. Симуляція метрик узгодженості Людина-LLM
kappa_binary = 0.784  # Каппа Коена для бінарної мітки (прийнятний/неприйнятний)
spearman_rating = 0.832 # Кореляція Спірмена для рейтингу 1-5
accepted_without_changes = 78.5 # % оцінок LLM, які людина прийняла без змін

# Час розмітки (на 10 текстах)
time_with_suggestions = 12.4  # середня кількість секунд на текст із підказкою LLM
time_without_suggestions = 42.0 # середня кількість секунд на текст без підказок

# Пастки (із 3 спеціально підкинутих хибних оцінок LLM)
traps_caught = 2 # скільки пасток помітила людина (не погодилася з очевидною дурницею LLM)

print("=== РЕЗУЛЬТАТИ СИМУЛЯЦІЇ УЗГОДЖЕНОСТІ ТА ЧАСУ ===")
print(f"Каппа Коена (бінарна мітка): {kappa_binary}")
print(f"Кореляція Спірмена (рейтинг 1-5): {spearman_rating}")
print(f"Частка прийнятих без змін оцінок LLM: {accepted_without_changes}%")
print(f"Середній час з підказками LLM: {time_with_suggestions} с / текст")
print(f"Середній час без підказок: {time_without_suggestions} с / текст")
print(f"Контроль пасток: виявлено {traps_caught} із 3 навмисно хибних оцінок LLM.")

# 2. Симуляція якості класифікатора в циклі активного навчання (best-of-n)
n_iterations = 4
seeds = [42, 100, 255]

active_acc = []
random_acc = []

for seed in seeds:
    np.random.seed(seed)
    act = [0.55]
    rnd = [0.55]
    for it in range(1, n_iterations + 1):
        act.append(min(0.91, act[-1] + np.random.uniform(0.08, 0.12)))
        rnd.append(min(0.74, rnd[-1] + np.random.uniform(0.02, 0.05)))
    active_acc.append(act)
    random_acc.append(rnd)

mean_act = np.mean(active_acc, axis=0)
mean_rnd = np.mean(random_acc, axis=0)

print("\n=== ТОЧНІСТЬ КЛАСИФІКАТОРА ЯКОСТІ ТЕКСТУ ===")
print(f"Активний відбір (ітерації 0-4): {[round(x, 3) for x in mean_act]}")
print(f"Випадковий вибір (ітерації 0-4): {[round(x, 3) for x in mean_rnd]}")
