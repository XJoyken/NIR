import os
from pathlib import Path
from itertools import islice

ORIGINAL = Path(__file__).parent / 'subs_sample.csv'
LINES = 500

with open(ORIGINAL, 'r', encoding='utf-8') as f:
    fn = 1
    f.readlines(1)
    while True:
        chunk = list(islice(f, LINES))
        if not chunk:
            break
        new_file = Path(__file__).parent / f'subs_sample_{fn}.csv'
        with open(new_file, 'w', encoding='utf-8') as wf:
            wf.write('sub_id|english|russian|sentiment|intent\n')
            wf.writelines(chunk)
        fn += 1