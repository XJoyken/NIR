import os
import re

with open(os.path.join(os.path.dirname(__file__), 'text_ui_dialog.xml'), 'r') as f:
    trade_path = os.path.join(os.path.dirname(__file__), 'datasets', 'trade.csv')
    threat_path = os.path.join(os.path.dirname(__file__), 'datasets', 'threat.csv')
    greeting_path = os.path.join(os.path.dirname(__file__), 'datasets', 'greeting.csv')
    farewell_path = os.path.join(os.path.dirname(__file__), 'datasets', 'farewell.csv')
    lore_path = os.path.join(os.path.dirname(__file__), 'datasets', 'lore.csv')
    quest_path = os.path.join(os.path.dirname(__file__), 'datasets', 'quest.csv')
    other_path = os.path.join(os.path.dirname(__file__), 'datasets', 'other.csv')

    with open(trade_path, 'w') as nf:
        nf.write('sub_id|english|russian|sentiment|intent\n')
        pattern = r"kupec_henry_|koup_henry_|obch_henry_|prod_henry_|money_henry_|_koupit_|_prodat_|_penize_|_cena_|_zaplat_"
        for line in f:
            if re.search(pattern=pattern, string=line):
                internal_pattern = r"<Cell>(?P<sub_id>.*?)</Cell><Cell>(?P<english>.*?)</Cell><Cell>(?P<russian>.*?)</Cell>"
                match = re.search(pattern=internal_pattern, string=line)
                string = f'{match.group("sub_id")}|{match.group("english")}|{match.group("russian")}|sentiment|trade\n'
                nf.write(string)
    print(f'Trade converter done! Path: {os.path.abspath(trade_path)}')
    f.seek(0)
    with open(threat_path, 'w') as nf:
        nf.write('sub_id|english|russian|sentiment|intent\n')
        pattern = r"muci_henry_|pobi_henry_|zast_henry_|_zabi_|_umre_|_rozbiju_|_drz_hubu_|_zmlat_|_penize_"
        for line in f:
            if re.search(pattern=pattern, string=line):
                internal_pattern = r"<Cell>(?P<sub_id>.*?)</Cell><Cell>(?P<english>.*?)</Cell><Cell>(?P<russian>.*?)</Cell>"
                match = re.search(pattern=internal_pattern, string=line)
                string = f'{match.group("sub_id")}|{match.group("english")}|{match.group("russian")}|sentiment|threat\n'
                nf.write(string)
    print(f'Threat converter done! Path: {os.path.abspath(threat_path)}')
    f.seek(0)
    with open(greeting_path, 'w') as nf:
        nf.write('sub_id|english|russian|sentiment|intent\n')
        pattern = r"uvit_henry_|priv_henry_|pozd_henry_|prij_henry_|_zdravim_|_ahoj_|_dobry_rano_|_dobry_den_|_nazdar_|_bud_zdrav_"
        for line in f:
            if re.search(pattern=pattern, string=line):
                internal_pattern = r"<Cell>(?P<sub_id>.*?)</Cell><Cell>(?P<english>.*?)</Cell><Cell>(?P<russian>.*?)</Cell>"
                match = re.search(pattern=internal_pattern, string=line)
                string = f'{match.group("sub_id")}|{match.group("english")}|{match.group("russian")}|sentiment|greeting\n'
                nf.write(string)
    print(f'Greeting converter done! Path: {os.path.abspath(greeting_path)}')
    f.seek(0)
    with open(farewell_path, 'w') as nf:
        nf.write('sub_id|english|russian|sentiment|intent\n')
        pattern = r"louc_henry_|_sbohem_|_musim_jit_|_odejit_|_odchod_|_vodchod_"
        for line in f:
            if re.search(pattern=pattern, string=line):
                internal_pattern = r"<Cell>(?P<sub_id>.*?)</Cell><Cell>(?P<english>.*?)</Cell><Cell>(?P<russian>.*?)</Cell>"
                match = re.search(pattern=internal_pattern, string=line)
                string = f'{match.group("sub_id")}|{match.group("english")}|{match.group("russian")}|sentiment|farewell\n'
                nf.write(string)
    print(f'Farewell converter done! Path: {os.path.abspath(farewell_path)}')
    f.seek(0)
    with open(lore_path, 'w') as nf:
        nf.write('sub_id|english|russian|sentiment|intent\n')
        pattern = r"lore_henry_|hosp_henry_|_co_se_deje_|_slysel_jsem_|_co_vis_|_co_nov_"
        for line in f:
            if re.search(pattern=pattern, string=line):
                internal_pattern = r"<Cell>(?P<sub_id>.*?)</Cell><Cell>(?P<english>.*?)</Cell><Cell>(?P<russian>.*?)</Cell>"
                match = re.search(pattern=internal_pattern, string=line)
                string = f'{match.group("sub_id")}|{match.group("english")}|{match.group("russian")}|sentiment|lore\n'
                nf.write(string)
    print(f'Lore converter done! Path: {os.path.abspath(lore_path)}')
    f.seek(0)
    with open(quest_path, 'w') as nf:
        nf.write('sub_id|english|russian|sentiment|intent\n')
        pattern = r"ques_henry_|zada_henry_|zave_henry_|_nasel_|_nasla_|_hledam_|_hotovo_|_prines_"
        for line in f:
            if re.search(pattern=pattern, string=line):
                internal_pattern = r"<Cell>(?P<sub_id>.*?)</Cell><Cell>(?P<english>.*?)</Cell><Cell>(?P<russian>.*?)</Cell>"
                match = re.search(pattern=internal_pattern, string=line)
                string = f'{match.group("sub_id")}|{match.group("english")}|{match.group("russian")}|sentiment|quest\n'
                nf.write(string)
    print(f'Quest converter done! Path: {os.path.abspath(quest_path)}')
    f.seek(0)
    with open(other_path, 'w') as nf:
        nf.write('sub_id|english|russian|sentiment|intent\n')
        pattern = r"opil_henry_|chat_henry_|bark_henry_|keca_henry_"
        for line in f:
            if re.search(pattern=pattern, string=line):
                internal_pattern = r"<Cell>(?P<sub_id>.*?)</Cell><Cell>(?P<english>.*?)</Cell><Cell>(?P<russian>.*?)</Cell>"
                match = re.search(pattern=internal_pattern, string=line)
                string = f'{match.group("sub_id")}|{match.group("english")}|{match.group("russian")}|sentiment|other\n'
                nf.write(string)
    print(f'Other converter done! Path: {os.path.abspath(other_path)}')