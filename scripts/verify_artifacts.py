"""
Вычисление контрольных сумм весов и поиск эпохи best.pt.
Учитывает, что в Proposed может быть два блока эпох (старый + новый запуск).
best.pt в Ultralytics выбирается по fitness = 0.1*mAP50 + 0.9*mAP50-95.
"""
import hashlib
import pandas as pd
from pathlib import Path


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def find_best_epoch(results_csv, model_name):
    """
    Находит эпоху best.pt. Для Proposed берёт ПОСЛЕДНИЙ блок эпох
    (после второго появления epoch=1), так как первый блок — старый запуск.
    """
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    # Ищем колонки (имена могут отличаться в разных версиях Ultralytics)
    col_map50 = None
    col_map50_95 = None
    for c in df.columns:
        if 'mAP50-95' in c:
            col_map50_95 = c
        elif 'mAP50' in c and 'mAP50-95' not in c:
            col_map50 = c

    if col_map50 is None or col_map50_95 is None:
        print(f"  ⚠️  Колонки mAP не найдены. Доступные: {list(df.columns)}")
        return None, None, None, None, None

    # Для Proposed: берём последний блок эпох
    if model_name == 'proposed':
        first_rows = df[df['epoch'] == 1].index.tolist()
        if len(first_rows) > 1:
            # Есть два блока — берём второй (после второго появления epoch=1)
            df = df.iloc[first_rows[-1]:].reset_index(drop=True)
            print(f"  ⚠️  Обнаружено {len(first_rows)} блоков эпох. Взят последний (новый запуск).")

    # Считаем fitness
    df['fitness'] = 0.1 * df[col_map50] + 0.9 * df[col_map50_95]
    best_idx = df['fitness'].idxmax()

    best_epoch = int(df.loc[best_idx, 'epoch'])
    best_map50 = df.loc[best_idx, col_map50]
    best_map50_95 = df.loc[best_idx, col_map50_95]
    best_fitness = df.loc[best_idx, 'fitness']
    total_epochs = len(df)

    return best_epoch, best_map50, best_map50_95, best_fitness, total_epochs


def main():
    print("=" * 70)
    print("ВЕРИФИКАЦИЯ АРТЕФАКТОВ ПИЛОТА")
    print("=" * 70)

    # Контрольные суммы
    files_to_hash = [
        'yolov8m.pt',
        'results/pilot/baseline/weights/best.pt',
        'results/pilot/proposed/weights/best.pt',
    ]

    print("\nКонтрольные суммы SHA256:")
    print("-" * 70)
    for f in files_to_hash:
        if Path(f).exists():
            sha = sha256_file(f)
            print(f"  {f:<50} {sha}")
        else:
            print(f"  {f:<50} НЕ НАЙДЕН")

    # Поиск эпохи best.pt
    print("\n" + "=" * 70)
    print("ЭПОХА best.pt (по формуле fitness = 0.1*mAP50 + 0.9*mAP50-95)")
    print("=" * 70)

    for model_name in ['baseline', 'proposed']:
        csv_path = f'results/pilot/{model_name}/results.csv'
        if Path(csv_path).exists():
            print(f"\n{model_name.upper()}:")
            print(f"  Файл: {csv_path}")
            epoch, map50, map50_95, fitness, total = find_best_epoch(csv_path, model_name)
            if epoch is not None:
                print(f"  Всего эпох в взятом блоке: {total}")
                print(f"  Эпоха best.pt: {epoch}")
                print(f"  mAP50: {map50:.4f}")
                print(f"  mAP50-95: {map50_95:.4f}")
                print(f"  fitness: {fitness:.4f}")
        else:
            print(f"\n{model_name.upper()}: {csv_path} НЕ НАЙДЕН")

    # Итоговая таблица для README
    print("\n" + "=" * 70)
    print("ИТОГОВАЯ ТАБЛИЦА ДЛЯ README")
    print("=" * 70)
    print("| Модель | Эпоха best.pt | mAP50 | mAP50-95 | fitness |")
    print("|--------|---------------|-------|----------|---------|")
    for model_name in ['baseline', 'proposed']:
        csv_path = f'results/pilot/{model_name}/results.csv'
        if Path(csv_path).exists():
            epoch, map50, map50_95, fitness, total = find_best_epoch(csv_path, model_name)
            if epoch is not None:
                print(f"| {model_name} | {epoch} | {map50:.4f} | {map50_95:.4f} | {fitness:.4f} |")


if __name__ == "__main__":
    main()