"""
Стратифицированная оценка с корректной трансформацией GT через гомографию.
"""
import shutil
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import json


def apply_corruption_with_gt_transform(img_path, label_path, output_img_path, output_label_path, severity, img_index):
    """
    Применяет искажения к изображению И трансформирует GT-метки через ту же матрицу.
    Возвращает True если успешно, False если изображение не прочитано.
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return False
    
    h, w = img.shape[:2]
    rng = np.random.default_rng(42 + img_index)
    
    # Загружаем GT в формате YOLO (class_id, cx, cy, bw, bh нормализованные)
    gt_boxes = []  # список (class_id, x1, y1, x2, y2) в пикселях
    if label_path.exists():
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                # Конвертируем в пиксельные координаты (x1, y1, x2, y2)
                x1 = (cx - bw / 2) * w
                y1 = (cy - bh / 2) * h
                x2 = (cx + bw / 2) * w
                y2 = (cy + bh / 2) * h
                gt_boxes.append((cls, x1, y1, x2, y2))
    
    M = np.eye(3, dtype=np.float32)  # по умолчанию — единичная матрица
    
    if severity == 1:  # Medium
        img = cv2.GaussianBlur(img, (5, 5), 1.5)
        for _ in range(rng.integers(1, 3)):
            pts = rng.integers(0, min(h, w), size=(rng.integers(4, 7), 2))
            hull = cv2.convexHull(pts)
            color = (int(rng.integers(50, 150)), int(rng.integers(50, 150)), int(rng.integers(50, 150)))
            cv2.fillPoly(img, [hull], color)
        # Для Medium перспектива не применяется, M остается единичной
            
    elif severity == 2:  # High
        img = cv2.GaussianBlur(img, (9, 9), 3.0)
        for _ in range(rng.integers(2, 5)):
            pts = rng.integers(0, min(h, w), size=(rng.integers(5, 10), 2))
            hull = cv2.convexHull(pts)
            color = (int(rng.integers(30, 100)), int(rng.integers(30, 100)), int(rng.integers(30, 100)))
            cv2.fillPoly(img, [hull], color)
        # Перспективное искажение
        max_offset = int(min(w, h) * 0.1)
        src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst_pts = src_pts + rng.integers(-max_offset, max_offset, size=src_pts.shape).astype(np.float32)
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        img = cv2.warpPerspective(img, M, (w, h))
    
    # Трансформируем GT-боксы через ту же матрицу M
    gt_transformed = []
    for cls, x1, y1, x2, y2 in gt_boxes:
        # 4 угла bounding box
        pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        pts_transformed = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
        
        # Новый bounding box через min/max
        x1_new, y1_new = pts_transformed.min(axis=0)
        x2_new, y2_new = pts_transformed.max(axis=0)
        
        # Обрезка по границам изображения
        x1_new = max(0, x1_new)
        y1_new = max(0, y1_new)
        x2_new = min(w, x2_new)
        y2_new = min(h, y2_new)
        
        # Исключение рамок с нулевой или микроскопической площадью
        if (x2_new - x1_new) > 1.0 and (y2_new - y1_new) > 1.0:
            # Конвертируем обратно в YOLO формат (нормализованный)
            cx_new = ((x1_new + x2_new) / 2) / w
            cy_new = ((y1_new + y2_new) / 2) / h
            bw_new = (x2_new - x1_new) / w
            bh_new = (y2_new - y1_new) / h
            gt_transformed.append((cls, cx_new, cy_new, bw_new, bh_new))
    
    # Сохраняем изображение
    cv2.imwrite(str(output_img_path), img)
    
    # Сохраняем трансформированные GT
    with open(output_label_path, 'w') as f:
        for cls, cx, cy, bw, bh in gt_transformed:
            f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
    
    return True


def get_scalar(val):
    if isinstance(val, list):
        return float(sum(val) / len(val)) if len(val) > 0 else 0.0
    if isinstance(val, np.ndarray):
        return float(val.mean()) if val.size > 0 else 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def evaluate_stratified(model_path, output_dir_name):
    print("=" * 70)
    print(f"СТРАТИФИЦИРОВАННАЯ ОЦЕНКА ({output_dir_name})")
    print("=" * 70)
    
    test_images_dir = Path("data/processed/gtsdb_yolo/test/images")
    test_labels_dir = Path("data/processed/gtsdb_yolo/test/labels")
    
    print(f"Загрузка модели: {model_path}")
    model = YOLO(model_path)
    
    severity_levels = {
        0: "Clean (Без искажений)",
        1: "Medium (Средние искажения)",
        2: "High (Сильные искажения)"
    }
    
    results_summary = []
    
    for severity, name in severity_levels.items():
        print(f"\n[{severity}] Оценка уровня: {name}")
        
        temp_test_dir = Path(f"data/processed/temp_test_v2_{output_dir_name}_sev_{severity}")
        temp_images_dir = temp_test_dir / "images"
        temp_labels_dir = temp_test_dir / "labels"
        
        if temp_test_dir.exists():
            shutil.rmtree(temp_test_dir)
        
        temp_images_dir.mkdir(parents=True, exist_ok=True)
        temp_labels_dir.mkdir(parents=True, exist_ok=True)
        
        print("  Применение искажений с трансформацией GT...")
        valid_count = 0
        for idx, img_file in enumerate(sorted(test_images_dir.glob("*.jpg"))):
            label_file = test_labels_dir / (img_file.stem + ".txt")
            out_img = temp_images_dir / img_file.name
            out_label = temp_labels_dir / (img_file.stem + ".txt")
            
            if apply_corruption_with_gt_transform(img_file, label_file, out_img, out_label, severity, idx):
                valid_count += 1
        
        print(f"  Обработано изображений: {valid_count}")
        
        # Создаем data.yaml
        temp_data_yaml = temp_test_dir / "data.yaml"
        with open(temp_data_yaml, 'w') as f:
            f.write(f"path: {temp_test_dir.absolute()}\n")
            f.write("train: images\n")
            f.write("val: images\n")
            f.write("nc: 4\n")
            f.write("names:\n  0: prohibitory\n  1: danger\n  2: mandatory\n  3: other\n")
        
        print("  Запуск оценки...")
        metrics = model.val(
            data=str(temp_data_yaml),
            split="val",
            imgsz=640,
            batch=8,
            verbose=False,
            plots=False
        )
        
        map50 = get_scalar(metrics.box.map50)
        map50_95 = get_scalar(metrics.box.map)
        recall = get_scalar(metrics.box.r)
        
        print(f"  -> mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f} | Recall: {recall:.4f}")
        
        results_summary.append({
            "Level": name,
            "mAP50": map50,
            "mAP50-95": map50_95,
            "Recall": recall
        })
        
        shutil.rmtree(temp_test_dir)
    
    print("\n" + "=" * 70)
    print(f"СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ ({output_dir_name})")
    print("=" * 70)
    print(f"{'Уровень искажений':<30} | {'mAP50':<8} | {'mAP50-95':<8} | {'Recall':<8}")
    print("-" * 70)
    for res in results_summary:
        print(f"{res['Level']:<30} | {res['mAP50']:<8.4f} | {res['mAP50-95']:<8.4f} | {res['Recall']:<8.4f}")
    print("=" * 70)
    
    results_dir = Path(f"results/pilot/{output_dir_name}")
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "stratified_results_v2.json", "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"Результаты сохранены в {results_dir / 'stratified_results_v2.json'}")


if __name__ == "__main__":
    # Оценка Baseline
    evaluate_stratified("results/pilot/baseline/weights/best.pt", "baseline")
    
    # Оценка Proposed
    evaluate_stratified("results/pilot/proposed/weights/best.pt", "proposed")