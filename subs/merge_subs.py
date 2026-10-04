import os
import re

def main():
    folder_path = os.path.dirname(os.path.abspath(__file__))
    pattern = re.compile(r'^subs_sample_(\d+)_labeled\.csv$')
    
    files_to_merge = []
    for filename in os.listdir(folder_path):
        match = pattern.match(filename)
        if match:
            file_id = int(match.group(1))
            files_to_merge.append((file_id, filename))
            
    files_to_merge.sort(key=lambda x: x[0])
    
    if not files_to_merge:
        print("Files are not found.")
        return

    output_file = os.path.join(folder_path, "subs_sample_labeled.csv")
    
    with open(output_file, 'w', encoding='utf-8') as outfile:
        header_written = False
        for _, filename in files_to_merge:
            filepath = os.path.join(folder_path, filename)
            with open(filepath, 'r', encoding='utf-8') as infile:
                lines = infile.readlines()
                
                if not lines:
                    continue
                
                if not header_written:
                    outfile.write(lines[0])
                    header_written = True
                
                for line in lines[1:]:
                    outfile.write(line)
                    
            if lines and not lines[-1].endswith('\n'):
                outfile.write('\n')

    print(f"Successfully merged {len(files_to_merge)} files in {os.path.basename(output_file)}")

if __name__ == "__main__":
    main()
