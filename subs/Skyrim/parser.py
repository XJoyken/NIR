import struct
import os
input_file = os.path.join(os.path.dirname(__file__), "hearthfires_english.ilstrings")
output_file = os.path.join(os.path.dirname(__file__), "en_subs_hearthfires.csv")

with open(input_file, "rb") as f:
    count, data_size = struct.unpack("<II", f.read(8))

    directory = []
    for _ in range(count):
        string_id, offset = struct.unpack("<II", f.read(8))
        directory.append((string_id, offset))

    data_start = f.tell()

    subtitles = []
    for string_id, offset in directory:
        f.seek(data_start + offset)
        length = struct.unpack("<I", f.read(4))[0]
        raw_bytes = f.read(length)

        text = raw_bytes.rstrip(b"\x00").decode("utf-8", errors="replace").strip()
        if text:
            subtitles.append(f"{text}|sentiment|intent")

with open(output_file, "w", encoding="utf-8") as out:
    out.write('english|sentiment|intent\n')
    out.write("\n".join(subtitles))

print(f"Done {len(subtitles)} subs")
