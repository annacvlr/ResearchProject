
"""
Description:
This script matches and renames audio + JSON annotation files for BatDetect2.

Code steps:
1. . Matches .wav files with corresponding .json annotation files.
2. Renames files:
   - Removes '_suspected' and '_feeding' from filenames.
   - Files starting with 'Cynomops' are renamed to 'Cynomops_planirostris_#.wav/.json'.
   - Other files are renamed to sequential numbers: '1.wav/.json', '2.wav/.json', etc.
3. Updates JSON files:
   - Sets 'id' field to match the new .wav filename.
   - Updates 'file_path' field to point to the new location

"""

import os
import json
import shutil
import re
import csv

# --- CONFIGURATION --- 
audio_folder = "../data/10July/audios"
anno_folder = "../data/10July/annotated_json"
out_audio = "../data/10July/renamed_audio"
out_anno = "../data/10July/renamed_annotations"

# output folders - if they dont exist
os.makedirs(out_audio, exist_ok=True)
os.makedirs(out_anno, exist_ok=True)

# --- FILE LISTS LOAD ---
audio_files = os.listdir(audio_folder)
anno_files = os.listdir(anno_folder)

# Match files by base name (exclude extension)
audio_bases = {os.path.splitext(f)[0] for f in audio_files if f.endswith(".wav")}
anno_bases = {os.path.splitext(f)[0] for f in anno_files if f.endswith(".json")}
matched_bases = sorted(audio_bases & anno_bases)

# --- DETERMINE NEXT NUM ---
# Find max numbers for existing regular and Cynomops files
regular_max = 0
cyno_max = 0

for base in matched_bases:
    if m := re.fullmatch(r'(\d+)', base):
        regular_max = max(regular_max, int(m.group(1)))
    elif m := re.fullmatch(r'Cynomops_planirostris_(\d+)', base):
        cyno_max = max(cyno_max, int(m.group(1)))

next_regular = regular_max + 1
next_cyno = cyno_max + 1

renamed_bases = set()

# --- MAIN RENAMING LOOP ---
# First pass: handle known pattern matches
for base in matched_bases:
    renamed_bases.add(base)

    if "_suspected" in base or "_feeding" in base:

        # remove unwanted substrings
        clean_base = base.replace("_suspected", "").replace("_feeding", "")
        if clean_base.startswith("Cynomops_planirostris_"):
            new_base = f"Cynomops_planirostris_{next_cyno}"
            next_cyno += 1
        else:
            new_base = str(next_regular)
            next_regular += 1
    elif re.fullmatch(r'\d+', base) or base.startswith("Cynomops_planirostris_"):
        new_base = base  # already numbered or Cynomops with ID
    else:
        # Any other base (like SMU) gets numbered
        new_base = str(next_regular)
        next_regular += 1

    # Input and output paths
    src_wav = os.path.join(audio_folder, base + ".wav")
    src_json = os.path.join(anno_folder, base + ".json")
    dst_wav = os.path.join(out_audio, new_base + ".wav")
    dst_json = os.path.join(out_anno, new_base + ".json")

    # Copy files
    shutil.copy(src_wav, dst_wav)
    shutil.copy(src_json, dst_json)

    print(f"Renamed {base} -> {new_base}")

# --- HANDLING ADDITIONAL SMU FILES ---
# Second pass: check for any additional SMU files not matched above
for base in audio_bases:
    if base in renamed_bases:
        continue
    if not base.startswith("SMU"):
        continue
    if base not in anno_bases:
        print(f"Skipping {base} (no matching JSON)")
        continue

    new_base = str(next_regular)
    next_regular += 1

    src_wav = os.path.join(audio_folder, base + ".wav")
    src_json = os.path.join(anno_folder, base + ".json")
    dst_wav = os.path.join(out_audio, new_base + ".wav")
    dst_json = os.path.join(out_anno, new_base + ".json")

    shutil.copy(src_wav, dst_wav)
    shutil.copy(src_json, dst_json)

    print(f"Renamed SMU file {base} -> {new_base}")
