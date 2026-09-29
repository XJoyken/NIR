import os
from itertools import islice

CHUNK_SIZE = 50_000
index = 0


with open(os.path.join(os.path.dirname(__file__), 'text_ui_dialog.xml'), 'r') as f:
    while True:
        chunk = islice(f, CHUNK_SIZE)
        try:
            next_line = next(chunk)
        except StopIteration:
            break
        new_path = f'text_ui_dialog_{index}.xml'
        index += 1
        with open(os.path.join(os.path.dirname(__file__), new_path), 'w') as nf:
            nf.write(next_line)
            for line in chunk:
                nf.write(line)

    print('Done!')
    
