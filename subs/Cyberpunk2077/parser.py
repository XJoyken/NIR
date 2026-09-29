import os
from pathlib import Path
import json

base_main_en_dir = Path(os.path.join(os.path.dirname(__file__), 'base', 'localization', 'en-us'))
base_main_ru_dir = Path(os.path.join(os.path.dirname(__file__), 'base', 'localization', 'ru-ru'))
ep1_main_en_dir = Path(os.path.join(os.path.dirname(__file__), 'ep1', 'localization', 'en-us'))
ep1_main_ru_dir = Path(os.path.join(os.path.dirname(__file__), 'ep1', 'localization', 'ru-ru'))

with open(os.path.join(os.path.dirname(__file__), 'base_jsons_en.csv'), 'w') as f:
    f.write('sub_id|english|sentiment|intent\n')
    for file_path in base_main_en_dir.rglob('*.json.json'):
        with file_path.open('r') as rf:
            try:
                json_data = json.load(rf)
                data = json_data.get('Data', {})
                root_chunk = data.get('RootChunk', {})
                root = root_chunk.get('root', {})
                root_data = root.get('Data', {})
                entries = root_data.get('entries')
                
                for item in entries:
                    string_id = item.get('stringId')
                    replica = item.get('femaleVariant')
                    f.write(f'{string_id}|{replica}|sentiment|intent\n')
            except json.JSONDecodeError as e:
                print(f'Error: {e}\nFile: {file_path}')

with open(os.path.join(os.path.dirname(__file__), 'base_jsons_ru.csv'), 'w') as f:
    f.write('sub_id|russian|sentiment|intent\n')
    for file_path in base_main_ru_dir.rglob('*.json.json'):
        with file_path.open('r') as rf:
            try:
                json_data = json.load(rf)
                data = json_data.get('Data', {})
                root_chunk = data.get('RootChunk', {})
                root = root_chunk.get('root', {})
                root_data = root.get('Data', {})
                entries = root_data.get('entries')
                
                for item in entries:
                    string_id = item.get('stringId')
                    replica = item.get('femaleVariant')
                    f.write(f'{string_id}|{replica}|sentiment|intent\n')
            except json.JSONDecodeError as e:
                print(f'Error: {e}\nFile: {file_path}')

with open(os.path.join(os.path.dirname(__file__), 'ep1_jsons_en.csv'), 'w') as f:
    f.write('sub_id|english|sentiment|intent\n')
    for file_path in ep1_main_en_dir.rglob('*.json.json'):
        with file_path.open('r') as rf:
            try:
                json_data = json.load(rf)
                data = json_data.get('Data', {})
                root_chunk = data.get('RootChunk', {})
                root = root_chunk.get('root', {})
                root_data = root.get('Data', {})
                entries = root_data.get('entries')
                
                for item in entries:
                    string_id = item.get('stringId')
                    replica = item.get('femaleVariant')
                    f.write(f'{string_id}|{replica}|sentiment|intent\n')
            except json.JSONDecodeError as e:
                print(f'Error: {e}\nFile: {file_path}')

with open(os.path.join(os.path.dirname(__file__), 'ep1_jsons_ru.csv'), 'w') as f:
    f.write('sub_id|russian|sentiment|intent\n')
    for file_path in ep1_main_ru_dir.rglob('*.json.json'):
        with file_path.open('r') as rf:
            try:
                json_data = json.load(rf)
                data = json_data.get('Data', {})
                root_chunk = data.get('RootChunk', {})
                root = root_chunk.get('root', {})
                root_data = root.get('Data', {})
                entries = root_data.get('entries')
                
                for item in entries:
                    string_id = item.get('stringId')
                    replica = item.get('femaleVariant')
                    f.write(f'{string_id}|{replica}|sentiment|intent\n')
            except json.JSONDecodeError as e:
                print(f'Error: {e}\nFile: {file_path}')