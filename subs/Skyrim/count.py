import os
import glob

def count_lines_in_csvs(directory):
    total_lines = 0
    csv_files = glob.glob(os.path.join(directory, '*.csv'))
    
    if not csv_files:
        print(f"В папке {directory} не найдено CSV файлов.")
        return 0

    for filepath in csv_files:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = sum(1 for _ in f)
                total_lines += lines
                print(f"{os.path.basename(filepath)}: {lines} строк")
        except Exception as e:
            print(f"Ошибка при чтении {filepath}: {e}")
            
    return total_lines

if __name__ == "__main__":
    target_directory = os.path.join(os.path.dirname(__file__), 'filtered_datasets')
    
    if os.path.exists(target_directory) and os.path.isdir(target_directory):
        total = count_lines_in_csvs(target_directory)
        print(f"\nОбщее количество строк во всех CSV файлах: {total}")
    else:
        print(f"Папка '{target_directory}' не найдена в текущей директории.")

