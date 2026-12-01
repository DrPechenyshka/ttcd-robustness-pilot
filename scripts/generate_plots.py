"""
Генерация графиков для статьи с корректными результатами оценки.
"""
import matplotlib.pyplot as plt
import numpy as np

# Настройка стиля для научной публикации
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelweight': 'bold',
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'legend.frameon': True,
    'legend.edgecolor': 'black'
})

# === НОВЫЕ КОРРЕКТНЫЕ ДАННЫЕ ===
levels = ['Clean', 'Medium', 'High']
x = np.arange(len(levels))
width = 0.35

# mAP@0.5
map50_baseline = [0.9793, 0.7707, 0.6779]
map50_proposed = [0.9691, 0.7491, 0.6677]

# mAP@0.5:0.95
map5095_baseline = [0.8455, 0.6629, 0.5365]
map5095_proposed = [0.7212, 0.5306, 0.4938]

# Recall (точка максимума F1)
recall_baseline = [0.9695, 0.6985, 0.5830]
recall_proposed = [0.9063, 0.6869, 0.5749]


# ==========================================
# График 1: Сравнение mAP@0.5 по уровням искажений
# ==========================================
fig1, ax1 = plt.subplots(figsize=(8, 5))
rects1 = ax1.bar(x - width/2, map50_baseline, width, label='Baseline', 
                 color='#1f77b4', edgecolor='black')
rects2 = ax1.bar(x + width/2, map50_proposed, width, label='Proposed (усиленные аугм.)', 
                 color='#ff7f0e', edgecolor='black')

ax1.set_ylabel('mAP@0.5')
ax1.set_title('Влияние синтетических искажений на точность детекции (mAP@0.5)')
ax1.set_xticks(x)
ax1.set_xticklabels(levels)
ax1.legend(loc='upper right')
ax1.set_ylim(0, 1.1)
ax1.grid(axis='y', alpha=0.3)

# Добавление значений на столбцы
for rect in rects1 + rects2:
    height = rect.get_height()
    ax1.annotate(f'{height:.3f}',
                 xy=(rect.get_x() + rect.get_width() / 2, height),
                 xytext=(0, 3),
                 textcoords="offset points",
                 ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('results/pilot/plot_map50_comparison_v2.png', bbox_inches='tight')
print("График 1 сохранён: results/pilot/plot_map50_comparison_v2.png")
plt.close()


# ==========================================
# График 2: Все три метрики по уровням искажений
# ==========================================
fig2, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

metrics_data = [
    ('mAP@0.5', map50_baseline, map50_proposed),
    ('mAP@0.5:0.95', map5095_baseline, map5095_proposed),
    ('Recall (F1 max)', recall_baseline, recall_proposed),
]

for ax, (title, base_vals, prop_vals) in zip(axes, metrics_data):
    bars1 = ax.bar(x - width/2, base_vals, width, label='Baseline', 
                   color='#1f77b4', edgecolor='black')
    bars2 = ax.bar(x + width/2, prop_vals, width, label='Proposed', 
                   color='#ff7f0e', edgecolor='black')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(levels)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    for rect in bars1 + bars2:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

axes[0].set_ylabel('Значение метрики')
axes[1].legend(loc='upper right')

plt.suptitle('Сравнение метрик Baseline и Proposed по уровням искажений', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('results/pilot/plot_all_metrics_v2.png', bbox_inches='tight')
print("График 2 сохранён: results/pilot/plot_all_metrics_v2.png")
plt.close()


# ==========================================
# График 3: "Цена улучшения" на Clean данных
# ==========================================
metrics = ['mAP@0.5', 'mAP@0.5:0.95', 'Recall']
baseline_vals = [0.9793, 0.8455, 0.9695]
proposed_vals = [0.9691, 0.7212, 0.9063]
drop = [b - p for b, p in zip(baseline_vals, proposed_vals)]
drop_pct = [d * 100 for d in drop]

fig3, ax3 = plt.subplots(figsize=(8, 5))
x3 = np.arange(len(metrics))

bars = ax3.bar(x3, proposed_vals, width=0.6, label='Proposed', 
               color='#2ca02c', edgecolor='black')
ax3.plot(x3, baseline_vals, color='#d62728', marker='o', linewidth=2.5, 
         markersize=10, label='Baseline', zorder=5)

ax3.set_ylabel('Значение метрики')
ax3.set_title('Деградация качества на "чистых" данных\n(цена усиленных аугментаций)')
ax3.set_xticks(x3)
ax3.set_xticklabels(metrics)
ax3.legend(loc='lower left')
ax3.set_ylim(0.6, 1.05)
ax3.grid(axis='y', alpha=0.3)

# Аннотация падения
for i, (b, p, d, dp) in enumerate(zip(baseline_vals, proposed_vals, drop, drop_pct)):
    ax3.annotate(f'↓ {dp:.2f} п.п.', 
                 xy=(i, p), 
                 xytext=(0, -25), 
                 textcoords="offset points",
                 ha='center', va='top', color='#d62728', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig('results/pilot/plot_clean_degradation_v2.png', bbox_inches='tight')
print("График 3 сохранён: results/pilot/plot_clean_degradation_v2.png")
plt.close()


print("\nВсе графики успешно сгенерированы.")