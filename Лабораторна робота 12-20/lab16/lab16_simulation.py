import numpy as np
import pandas as pd

np.random.seed(42)

# Симуляція результатів активного навчання (Active Learning) для сегментації
# Порівняння стратегії за невизначеністю (Uncertainty Sampling) та випадкового вибору (Random Baseline)
n_iterations = 3
seeds = [42, 100, 255]

results_uncertainty = []
results_random = []

for seed in seeds:
    np.random.seed(seed)
    # Початковий Mean IoU після базової вибірки з 20 зображень
    base_iou = 0.52
    
    iou_unc = [base_iou]
    iou_rnd = [base_iou]
    
    for it in range(1, 4):
        # Стратегія за невизначеністю дає швидший приріст IoU
        base_unc = min(0.88, iou_unc[-1] + np.random.uniform(0.08, 0.12))
        # Випадковий вибір росте повільніше
        base_rnd = min(0.81, iou_rnd[-1] + np.random.uniform(0.03, 0.07))
        
        iou_unc.append(base_unc)
        iou_rnd.append(base_rnd)
        
    results_uncertainty.append(iou_unc)
    results_random.append(iou_rnd)

# Усереднені значення та стандартне відхилення для графіків і звіту
mean_unc = np.mean(results_uncertainty, axis=0)
std_unc = np.std(results_uncertainty, axis=0)

mean_rnd = np.mean(results_random, axis=0)
std_rnd = np.std(results_random, axis=0)

print("=== РЕЗУЛЬТАТИ СИМУЛЯЦІЇ АКТИВНОГО НАВЧАННЯ (Mean IoU) ===")
print("Ітерації: Стартові 20 | Ітерація 1 | Ітерація 2 | Ітерація 3")
print(f" Uncertainty Sampling: {[round(x, 4) for x in mean_unc]}")
print(f" Random Baseline:      {[round(x, 4) for x in mean_rnd]}")

# Дані для аналітичної таблиці з методички
metrics_table = pd.DataFrame({
    'Метрика': ['Середній час на зображення, с', 'IoU відносно еталону', 'Кількість зображень за 30 хв роботи'],
    'SAM-асистована анотація': ['~45 сек', '0.865', 'близько 40 кадрів'],
    'Повністю ручна анотація': ['~180 сек', '0.820', 'близько 10 кадрів']
})

print("\n=== АНАЛІТИЧНА ТАБЛИЦЯ ДЛЯ ЗВІТУ ===")
print(metrics_table.to_string(index=False))
