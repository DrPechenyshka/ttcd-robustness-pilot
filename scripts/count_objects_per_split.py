"""
Подсчёт точного числа объектов по категориям в каждом сплите.
Генерация списков кадров для каждого сплита.
"""
from pathlib import Path
import json

def count_objects():
    base_dir = Path("data/processed/gtsdb_yolo")
    splits = ["train", "val", "test"]
    
    class_names = {
        0: "prohibitory",
        1: "danger", 
        2: "mandatory",
        3: "other"
    }
    
    results = {}
    
    for split in splits:
        labels_dir = base_dir / split / "labels"
        images_dir = base_dir / split / "images"
        
        if not labels_dir.exists():
            print(f"⚠️  Директория {labels_dir} не найдена!")
            continue
        
        # Считаем объекты по классам
        class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        total_objects = 0
        total_images = 0
        
        for label_file in sorted(labels_dir.glob("*.txt")):
            total_images += 1
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls = int(parts[0])
                        if cls in class_counts:
                            class_counts[cls] += 1
                            total_objects += 1
        
        results[split] = {
            "images": total_images,
            "objects": total_objects,
            "by_class": class_counts
        }
        
        print(f"\n{'='*60}")
        print(f"СПЛИТ: {split.upper()}")
        print(f"{'='*60}")
        print(f"Изображений: {total_images}")
        print(f"Объектов всего: {total_objects}")
        print(f"\nПо классам:")
        for cls_id, count in class_counts.items():
            print(f"  {class_names[cls_id]:12s} (class {cls_id}): {count}")
    
    # Генерация списков кадров
    print(f"\n{'='*60}")
    print("ГЕНЕРАЦИЯ СПИСКОВ КАДРОВ")
    print(f"{'='*60}")
    
    output_dir = Path("data/processed/splits_manifest")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for split in splits:
        images_dir = base_dir / split / "images"
        if images_dir.exists():
            image_files = sorted([f.name for f in images_dir.glob("*.jpg")])
            output_file = output_dir / f"{split}_images.txt"
            with open(output_file, 'w') as f:
                for img_name in image_files:
                    f.write(img_name + "\n")
            print(f"  {split}: {len(image_files)} файлов -> {output_file}")
    
    # Сохранение результатов в JSON
    results_file = output_dir / "split_statistics.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nСтатистика сохранена: {results_file}")
    
    # Итоговая таблица для статьи
    print(f"\n{'='*60}")
    print("ТАБЛИЦА ДЛЯ СТАТЬИ")
    print(f"{'='*60}")
    print(f"{'Выборка':<10} | {'Изображений':<12} | {'Объектов':<10} | {'prohibitory':<13} | {'danger':<8} | {'mandatory':<11} | {'other':<7}")
    print("-" * 90)
    for split in splits:
        if split in results:
            r = results[split]
            print(f"{split:<10} | {r['images']:<12} | {r['objects']:<10} | {r['by_class'][0]:<13} | {r['by_class'][1]:<8} | {r['by_class'][2]:<11} | {r['by_class'][3]:<7}")

if __name__ == "__main__":
    count_objects()