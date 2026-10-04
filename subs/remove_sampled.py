import csv
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
labeled_file = os.path.join(current_dir, 'subs_sample_labeled.csv')
clean_file = os.path.join(current_dir, 'subs_clean.csv')
output_file = os.path.join(current_dir, 'subs_clean_copy.csv')

def main():
    print("Собираем ID из размеченного файла...")
    labeled_ids = set()
    with open(labeled_file, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='|')
        for row in reader:
            labeled_ids.add(row['sub_id'])
            
    print(f"Найдено {len(labeled_ids)} уникальных ID для удаления.")

    print("Фильтруем основной датасет...")
    removed_count = 0
    kept_count = 0
    
    with open(clean_file, mode='r', encoding='utf-8') as f_in, \
         open(output_file, mode='w', encoding='utf-8', newline='') as f_out:
        
        reader = csv.reader(f_in, delimiter='|')
        writer = csv.writer(f_out, delimiter='|')
        
        header = next(reader)
        writer.writerow(header)
        
        id_index = header.index('sub_id')
        
        for row in reader:
            if not row:
                continue
            if row[id_index] not in labeled_ids:
                writer.writerow(row)
                kept_count += 1
            else:
                removed_count += 1

    print("Готово!")
    print(f"Оставлено строк: {kept_count}")
    print(f"Удалено строк: {removed_count}")
    print(f"Результат сохранен в файл: {output_file}")

if __name__ == '__main__':
    main()
