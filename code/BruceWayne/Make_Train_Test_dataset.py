"""
Script to prepare audio datsets for bat call detection:


make train/test/validation datasets
    1. Preprocess and slice audio into spectogram segments
    2. Collect file paths and assign binary labels
    3. Convert audio into Mel spectograms
    4. Organise audio files by Class-specific folders
    5. Create mixed folders with both classes
    6. Generate text files of file names (list_of_train_files.txt)
    7. Check which files are annotated and which are missing
    8. Cleans the annotations and saves them in a new folder
"""


import os
import glob
import shutil
import numpy as np
import librosa
from sklearn.model_selection import train_test_split

# ========== AUDIO PREPROCESSING FUNCTION ==========
def preprocess_audio_segments(file_path, sr=256000, duration=0.2, n_mels=128, fmin=20000, fmax=100000):
    """
    Load an audio file, slice it into fixed-length segments, and compute Mel spectrograms.

    Args:
        file_path (str): Path to the audio file (.wav).
        sr (int): Sampling rate for loading audio.
        duration (float): Duration in seconds for each segment.
        n_mels (int): Number of Mel bands for the spectrogram.
        fmin (int): Minimum frequency for Mel filterbank.
        fmax (int): Maximum frequency for Mel filterbank.

    Returns:
        segments (list of np.ndarray): List of Mel spectrograms (in dB) for each segment.
    """
    y, sr = librosa.load(file_path, sr=sr, mono=True)
    target_length = int(sr * duration)

    segments = []
    for start in range(0, len(y), target_length):
        segment = y[start:start + target_length]
        if len(segment) < target_length:
            segment = np.pad(segment, (0, target_length - len(segment)))
        # Compute Mel spectrogram
        S = librosa.feature.melspectrogram(y=segment, sr=sr, n_mels=n_mels, fmin=fmin, fmax=fmax)
        S_dB = librosa.power_to_db(S, ref=np.max)
        segments.append(S_dB)

    return segments

# ========== DEFINE DATA FOLDER ==========
audio_folder = "../data/10July/renamed_audio"

# ========== STEP 1: COLLECT FILE PATHS & LABELS ==========
all_file_paths = []
all_labels = []

for fname in os.listdir(audio_folder):
    if fname.endswith(".wav"):
        path = os.path.join(audio_folder, fname)
        all_file_paths.append(path)
        if fname.startswith("Cynomops_planirostris"):
            all_labels.append(1)
        else:
            all_labels.append(0)

all_file_paths = np.array(all_file_paths)
all_labels = np.array(all_labels)

print(f"Total files found: {len(all_file_paths)}")
print(f"Cynomops_planirostris files: {np.sum(all_labels == 1)}")
print(f"Non-Cynomops files: {np.sum(all_labels == 0)}")

# ========== STEP 2: SPLIT INTO TRAIN / VAL / TEST ==========
# First split: 85% train_val, 15% test
file_train_val, file_test, y_train_val_labels, y_test_labels = train_test_split(
    all_file_paths, all_labels, stratify=all_labels, test_size=0.15, random_state=42
)

# Second split: 70% train, 15% val from train_val
file_train, file_val, y_train_labels, y_val_labels = train_test_split(
    file_train_val, y_train_val_labels, stratify=y_train_val_labels, test_size=0.1765, random_state=42
)
# 0.1765 ≈ 15 / 85 to maintain 70/15/15 total split

print(f"Train files: {len(file_train)}")
print(f"Validation files: {len(file_val)}")
print(f"Test files: {len(file_test)}")

# ========== STEP 3: PROCESS AUDIO TO MEL SPECTROGRAMS ==========
def process_files(file_list, label_list):
     """
    Process a list of audio files into Mel spectrograms and associate them with labels.

    Args:
        file_list (list of str): List of audio file paths.
        label_list (list of int): Corresponding list of binary labels.

    Returns:
        X_local (np.ndarray): Spectrogram array with shape (num_segments, n_mels, time, 1).
        y_local (np.ndarray): Labels array.
        paths_local (np.ndarray): Original file paths for each segment.
    """
     
    X_local, y_local, paths_local = [], [], []
    for file_path, label in zip(file_list, label_list):
        try:
            specs = preprocess_audio_segments(file_path)
            for spec in specs:
                X_local.append(spec)
                y_local.append(label)
                paths_local.append(file_path)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
    return np.array(X_local)[..., np.newaxis], np.array(y_local), np.array(paths_local)

print("Processing training files...")
X_train, y_train, files_train = process_files(file_train, y_train_labels)

print("Processing validation files...")
X_val, y_val, files_val = process_files(file_val, y_val_labels)

print("Processing test files...")
X_test, y_test, files_test = process_files(file_test, y_test_labels)

# ========== STEP 4: COPY FILES TO TRAIN_VAL / TEST FOLDERS ==========
def copy_files_to_folder(files, target_dir):
    """
    Copy audio files into a target folder, organized by class subfolders.

    Args:
        files (list of str): List of file paths to copy.
        target_dir (str): Target directory to copy files into.

    Returns:
        int: Number of unique files copied.
    """

    os.makedirs(os.path.join(target_dir, "Cynomops_planirostris"), exist_ok=True)
    os.makedirs(os.path.join(target_dir, "not_cynomops_planirostris"), exist_ok=True)
    copied = set()
    for file_path in set(files):
        if file_path not in copied:
            copied.add(file_path)
            fname = os.path.basename(file_path)
            if fname.startswith("Cynomops_planirostris"):
                label_folder = "Cynomops_planirostris"
            else:
                label_folder = "not_cynomops_planirostris"
            dest_path = os.path.join(target_dir, label_folder, fname)
            shutil.copy(file_path, dest_path)
    return len(copied)

train_val_dir = "../data/10July/TRAIN"
test_dir = "../data/10July/TEST"

# Merge train + val for .wav file export
train_val_files = np.concatenate([files_train, files_val])
num_train_val_copied = copy_files_to_folder(train_val_files, train_val_dir)
num_test_copied = copy_files_to_folder(files_test, test_dir)

# ========== SUMMARY ==========
print("\n===== SPLIT COMPLETE =====")
print(f"Train files:      {len(set(files_train))}")
print(f"Validation files: {len(set(files_val))}")
print(f"Test files:       {len(set(files_test))}")
print(f"Train+Val copied: {num_train_val_copied} → {train_val_dir}")
print(f"Test copied:      {num_test_copied} → {test_dir}")




"""Make a folder with files in Train&Val and Test - mixed (having both binary results)"""
import os
import shutil
# Define source and target folders
base_pairs = [
    ("../data/10July/TRAIN", "mixed_train"),
    ("../data/10July/TEST", "mixed_test")
]

for base_dir, mixed_folder_name in base_pairs:
    mixed_folder = os.path.join(base_dir, mixed_folder_name)
    os.makedirs(mixed_folder, exist_ok=True)

    # Copy from both class folders
    for class_folder in ["Cynomops_planirostris", "not_cynomops_planirostris"]:
        source_folder = os.path.join(base_dir, class_folder)
        for filename in os.listdir(source_folder):
            source_path = os.path.join(source_folder, filename)
            target_path = os.path.join(mixed_folder, filename)

            if os.path.isfile(source_path) and filename.lower().endswith(".wav"):
                shutil.copy(source_path, target_path)
                print(f"Copied: {filename} → {mixed_folder_name}")





"""Make a text file with the names of each file in both the mixed train and mixed test folders
    to then use in the terminal to split train and test datasets for Batdetect"""
import os

# Define source folders and where to save the list files
tasks = [
    {
        "folder": "../data/10July/TRAIN/mixed_train",
        "output_file": "../data/10July/list_of_train_files.txt"
    },
    {
        "folder": "../data/10July/TEST/mixed_test",
        "output_file": "../data/10July/list_of_test_files.txt"
    }
]

for task in tasks:
    folder = task["folder"]
    output_file = task["output_file"]

    if not os.path.exists(folder):
        print(f"Warning: folder not found → {folder}")
        continue

    # Get all .wav filenames
    filenames = [
        f for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f)) and f.lower().endswith(".wav")
    ]
    filenames.sort()

    # Write to text file
    with open(output_file, "w") as f:
        for name in filenames:
            f.write(name + "\n")

    print(f"Saved {len(filenames)} filenames to {output_file}")







"""Checking the # of audio files that are in the list_of_test_files and list_of_train_files 
        that have been annotated (and are therefore in Batdetect_annotated_jsons)
        all of these are within the data/SORTED_datasets folder """
import os

# Paths
ml_folder = "../data/10July"
json_folder = os.path.join(ml_folder, "renamed_annotations")
train_list_file = os.path.join(ml_folder, "list_of_train_files.txt")
test_list_file = os.path.join(ml_folder, "list_of_test_files.txt")

def check_coverage(list_file):
    """
    Check which .wav files from a train/test list have corresponding annotation JSONs.

    Args:
        list_file (str): Path to text file containing audio filenames.

    Prints:
        Summary of total files, annotated files, and missing annotations.
    """
    with open(list_file, "r") as f:
        wav_files = [line.strip() for line in f if line.strip()]
    
    # List all .json files (without extension)
    json_files = [os.path.splitext(f)[0] for f in os.listdir(json_folder) if f.lower().endswith(".json")]

    # Remove file extensions from wav filenames for matching
    wav_basenames = [os.path.splitext(f)[0] for f in wav_files]

    # Check coverage
    annotated = set(json_files)
    wav_set = set(wav_basenames)

    in_json = wav_set.intersection(annotated)
    missing = wav_set.difference(annotated)

    print(f"Checking {list_file}:")
    print(f"  Total wav files: {len(wav_files)}")
    print(f"  Annotated files found: {len(in_json)}")
    print(f"  Missing annotations: {len(missing)}")
    if missing:
        print("  Missing files:")
        for m in sorted(missing):
            print("   -", m)
    print("\n")

check_coverage(train_list_file)
check_coverage(test_list_file)



 #PYTHONPATH=/home/anna/Documents/researchproject/data/BatDetect/batdetect2-main python /home/anna/Documents/researchproject/data/BatDetect/batdetect2-main/batdetect2/finetune/prep_data_finetune.py BATS /home/anna/Documents/researchproject/data/10July/renamed_audio /home/anna/Documents/researchproject/data/10July/renamed_annotations /home/anna/Documents/researchproject/data/10July/output --train_file /home/anna/Documents/researchproject/data/10July/list_of_train_files.txt --test_file /home/anna/Documents/researchproject/data/10July/list_of_test_files.txt



###convert json files 
import os
import json

in_dir = "../data/10July/renamed_annotations"   # Your current folder
out_dir = "../data/10July/converted_annotations"  # Save cleaned versions

os.makedirs(out_dir, exist_ok=True)

for fname in os.listdir(in_dir):
    if not fname.endswith(".json"):
        continue
    path = os.path.join(in_dir, fname)
    with open(path, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            print(f"Invalid JSON: {fname}")
            continue

    if isinstance(data, dict) and "annotation" in data:
        new_data = data["annotation"]
    elif isinstance(data, list):
        new_data = data
    else:
        print(f"Unexpected format in {fname}")
        continue

    out_path = os.path.join(out_dir, fname)
    with open(out_path, "w") as f:
        json.dump(new_data, f, indent=2)

    print(f"Converted {fname}")
