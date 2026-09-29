import os
import xml.etree.ElementTree as ET
from itertools import batched

DIR = os.path.join(os.path.dirname(__file__), 'Russian_xml', 'text_ui_dialog.xml')

tree = ET.parse(DIR)
table = tree.getroot()

with open(os.path.join(os.path.dirname(__file__), 'kcd1_subs.csv'), 'w') as f:
    f.write('sub_id|english|russian|sentiment|intent\n')
    for row in table:
        for cell1, cell2, cell3 in batched(row, 3):
            f.write(f'{cell1.text}|{cell2.text}|{cell3.text}|sentiment|intent\n')