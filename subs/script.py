import os

cyb_subs = os.path.join(os.path.dirname(__file__), 'Cyberpunk2077', 'cyb_subs.csv')
kcd1_subs = os.path.join(os.path.dirname(__file__), 'KingdomComeDeliverance.I', 'kcd1_subs.csv')
kcd2_subs = os.path.join(os.path.dirname(__file__), 'Kingdom.Come.Deliverance.II.Royal.Edition', 'Localization', 'Russian_xml', 'kcd2_subs.csv')
skyrim_subs = os.path.join(os.path.dirname(__file__), 'Skyrim', 'skyrim_subs.csv')
syb_list = [cyb_subs, kcd1_subs, kcd2_subs, skyrim_subs]
new_csv = os.path.join(os.path.dirname(__file__), 'subs.csv')

with open(new_csv, 'w', encoding='utf-8') as wf:
    wf.write('sub_id|english|russian|sentiment|intent\n')
    for i in syb_list:
        with open(i, 'r', encoding='utf-8') as f:
            f.readlines(1)
            print(f"Adding {i}...")
            wf.write(f.read())
            print(f"Added: {i}")
    print("Done!")