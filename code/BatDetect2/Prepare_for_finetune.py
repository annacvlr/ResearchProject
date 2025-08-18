
"""
Description:
This script converts individual JSON annotation files into a single BatDetect2-style JSON
file, suitable for training or fine-tuning BatDetect2 models.

Code steps:
1) Places all individual JSON annotation files in a folder (INPUT_DIR).
2) Prepares train/test file lists with one .wav filename per line.
3) Runs this script to generate:
   - Combined JSON for all files
   - Separate train/test JSONs if train/test lists are provided
4) Use these JSONs to fine-tune/train BatDetect2.

Terminal example for fine-tuning:
python finetune_model.py <AUDIO_DIR> <TRAIN_JSON> <TEST_JSON> <OUTPUT_MODEL_PATH>

in my case this was done in the terminal:
python /home/anna/Documents/researchproject/data/BatDetect/batdetect2-main_2/batdetect2-main/batdetect2/finetune/finetune_model.py /home/anna/Documents/researchproject/data/10July/renamed_audio/ /home/anna/Documents/researchproject/data/10July/output/all_batdetect2_TRAIN.json /home/anna/Documents/researchproject/data/10July/output/all_batdetect2_TEST.json /home/anna/Documents/researchproject/data/BatDetect/batdetect2-main_2/batdetect2-main/batdetect2/models/Net2DFast_UK_same.pth.tar

"""


# -- LIBRARIES ---
import json
import os
from glob import glob

# --- CONFIGURATION ---
INPUT_DIR = "../data/10July/Json_Annotations"  # Folder with individual JSON files
OUTPUT_PATH = "../data/10July/output/all_batdetect2.json"  # Final combined output
AUDIO_DIR = "home/anna/Documents/researchproject/data/10July/renamed_audio"  # Base path to the audio files

# --- COLLECT & FORMAT JSON ENTRIES ---
all_entries = []

for json_file in sorted(glob(os.path.join(INPUT_DIR, "*.json"))):
    with open(json_file, "r") as f:
        data = json.load(f)

    # Ensure `issues` is a boolean
    if isinstance(data.get("issues"), str):
        data["issues"] = data["issues"].lower() == "true"

    # Set class_name to "" if missing or incorrect
    if "class_name" not in data or not isinstance(data["class_name"], str):
        data["class_name"] = ""

    # Add file_path based on the id
    filename = data["id"]
    data["file_path"] = os.path.join(AUDIO_DIR, filename).replace("\\", "/")

    all_entries.append(data)

# === SAVE COMBINED OUTPUT ===
with open(OUTPUT_PATH, "w") as out_f:
    json.dump(all_entries, out_f, indent=2)

print(f"✅ Combined BatDetect2-style JSON saved to: {OUTPUT_PATH}")



# --- CONFIGURATION ---
INPUT_DIR = "../data/10July/Json_Annotations"  # Folder with individual JSON files
AUDIO_DIR = "home/anna/Documents/researchproject/data/10July/renamed_audio"  # Base path to the audio files
TRAIN_LIST = "../data/10July/list_of_train_files.txt"  # Text file with train .wav filenames
TEST_LIST = "../data/10July/list_of_test_files.txt"    # Text file with test .wav filenames
OUTPUT_TRAIN_JSON = "../data/10July/output/all_batdetect2_TRAIN.json"
OUTPUT_TEST_JSON = "../data/10July/output/all_batdetect2_TEST.json"

# --- LOAD TRAIN/TEST LISTS ---
def load_file_list(path):
    """ 
        Load a tet file with one filename per line and return a set.    
    """
    with open(path, "r") as f:
        return set(line.strip() for line in f if line.strip())

train_files = load_file_list(TRAIN_LIST)
test_files = load_file_list(TEST_LIST)

# --- CONVERT SINGLE FILE ---
def convert_json(json_file):
    """
        Converts a single JSON annotation file to Batdetect2 format.
        Ensures:
            - issues is boolean
            - class name is a string
            - file path is added relative to AUDIO_DIR
    """
    with open(json_file, "r") as f:
        data = json.load(f)

    # Convert string "false"/"true" to bool
    if isinstance(data.get("issues"), str):
        data["issues"] = data["issues"].lower() == "true"

    # Ensure class_name is a string
    if "class_name" not in data or not isinstance(data["class_name"], str):
        data["class_name"] = ""

    # Add file_path based on ID
    filename = data["id"]
    data["file_path"] = os.path.join(AUDIO_DIR, filename).replace("\\", "/")

    return data

# --- COLLECT & COMBINE JSON FILES ---
train_data = []
test_data = []

for json_path in sorted(glob(os.path.join(INPUT_DIR, "*.json"))):
    basename = os.path.basename(json_path)
    wav_name = basename.replace(".json", "")  # e.g., 123.wav
    if wav_name in train_files:
        train_data.append(convert_json(json_path))
    elif wav_name in test_files:
        test_data.append(convert_json(json_path))

# --- SAVE OUTPUT FILES ---
os.makedirs(os.path.dirname(OUTPUT_TRAIN_JSON), exist_ok=True)

with open(OUTPUT_TRAIN_JSON, "w") as f:
    json.dump(train_data, f, indent=2)

with open(OUTPUT_TEST_JSON, "w") as f:
    json.dump(test_data, f, indent=2)

# --- PRINT ---
print(f" Saved train JSON: {OUTPUT_TRAIN_JSON} ({len(train_data)} items)")
print(f" Saved test JSON:  {OUTPUT_TEST_JSON} ({len(test_data)} items)")



