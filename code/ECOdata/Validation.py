"""
Script for manual validation of Cynomops planirostris predictions from BatDetect2 (or similar model outputs).

Workflow:
1. Loads a CSV file containing model predictions (presence/absence, confidence, etc.).
2. Flags potentially problematic predictions for manual review (e.g., low confidence positives, suspicious negatives).
3. Randomly samples a subset of positive and negative files for validation.
4. Plots mel spectrograms of the sampled audio files for visual/manual inspection.
5. Prompts the user to manually confirm whether Cynomops is present (`y` = yes, `n` = no, `u` = unsure).
6. Saves the updated DataFrame with a new column `"Manual Verification"` into a new CSV file.

This script is useful for quality control of automated bat call detection models.
"""

import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import os
import numpy as np

# === Load predictions CSV ===
csv_path = "../../data/ECOdata/outputs/BatDetect_Turmalina2024_Bat_005.csv"  # ⬅️ Change if needed
df = pd.read_csv(csv_path)

# === Path to audio files ===
audio_dir = "../../data/ECOdata/TURMALINA_2024/Bat_005"  # ⬅️ Change this

# === Flag potential issues for review ===
def flag_manual_review(row):
    """
    Flag rows from the predictions DataFrame that are suspicious and may require manual review.

    Criteria:
        - False positives (FPs):
            * Very low mean confidence (< 0.1).
            * Only one segment with maximum confidence = 1.0.
        - False negatives (FNs):
            * Predicted negative but max confidence > 0.2.
            * Predicted negative but mean confidence > 0.01.

    Args:
        row (pd.Series): A row from the predictions DataFrame.

    Returns:
        str: A flag label ('FP_low_mean', 'FP_single_peak', 'FN_high_peak', 'FN_high_mean', or '').
    """
    # potential false positives
    if row['Cynomops Present'] == True:
        if row['Cynomops Mean Confidence'] < 0.1:
            return 'FP_low_mean'
        if row['Number of Positive Segments'] == 1 and row['Cynomops Max Confidence'] == 1.0:
            return 'FP_single_peak'
    # potential false negatives
    if row['Cynomops Present'] == False:
        if row['Cynomops Max Confidence'] > 0.2:
            return 'FN_high_peak'
        if row['Cynomops Mean Confidence'] > 0.01:
            return 'FN_high_mean'
    return ''

#flagging function
df['Flag for Manual Review'] = df.apply(flag_manual_review, axis=1)

# === Sample 20 positives and 20 negatives ===
positives = df[df['Cynomops Present'] == True].sample(n=20, random_state=42)
negatives = df[df['Cynomops Present'] == False].sample(n=20, random_state=42)
subset = pd.concat([positives, negatives]).reset_index(drop=True)

# === Initialize manual validation column if not already there ===
if 'Manual Verification' not in df.columns:
    df['Manual Verification'] = None

# === Define spectrogram plotting ===
def plot_spectrogram(file_path, title=None):
    """
    Generate and display a mel spectrogram for a given audio file.

    Args:
        file_path (str): Path to the audio file (.wav).
        title (str, optional): Title for the plot (e.g., filename and prediction info).

    Returns:
        None. Displays the spectrogram using matplotlib.
    """
    y, sr = librosa.load(file_path, sr=None)
    S = librosa.feature.melspectrogram(y, sr=sr, n_fft=1024, hop_length=512, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)

    plt.figure(figsize=(10, 4))
    librosa.display.specshow(S_dB, sr=sr, hop_length=512, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    plt.show()

# === Manual validation loop ===
for idx, row in subset.iterrows():
    file_name = row['File Name']
    file_path = os.path.join(audio_dir, file_name)
    if not os.path.exists(file_path):
        print(f" Missing file: {file_name}")
        continue

    title = f"{file_name} — Model: {row['Cynomops Present']}, Conf: {row['Cynomops Mean Confidence']:.3f}"
    plot_spectrogram(file_path, title=title)

    # Manual input
    while True:
        decision = input("Is Cynomops planirostris present? [y/n/u] → ").strip().lower()
        if decision in ['y', 'n', 'u']:
            break
        print("Please enter y (yes), n (no), or u (unsure).")

    # Update manual validation in full DataFrame
    df.loc[df['File Name'] == file_name, 'Manual Verification'] = decision

# === Save updated CSV with all fields ===
output_path = "../../data/ECOdata/outputs/BruceWayne_Turmalina2024_Bat_005_updated.csv"
df.to_csv(output_path, index=False)
print(f"\n Validation complete. Updated CSV saved to: {output_path}")

