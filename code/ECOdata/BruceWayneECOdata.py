"""
    Script to determine presence of Cynomops planirostris using the CNN model BruceWayne. 
    The model has previously been trained and saved as BruceWayne_model.h5
    It now iterates through a folder to determine which file has a Cynomops planirostris bat call, 
    and saves a .csv file with a table with file name and data on the detection.

    
Environment: Bats_env
    
Workflow:
1. Load the pre-trained CNN model with a custom binary focal loss function.
2. Iterate through all .wav files in a specified folder.
3. For each audio file:
   - Load the audio and split it into fixed-length segments.
   - Convert each segment into a mel spectrogram.
   - Predict presence of Cynomops planirostris on each segment using the CNN model.
   - Apply a threshold to determine positive segments.
   - Calculate presence/absence, number of positive segments, mean confidence, and max confidence for Cynomops and other classes.
4. Compile results from all files into a summary table.
5. Save the summary table as a CSV file with file names and detection metrics.
"""




import os
import numpy as np
import pandas as pd
import librosa
from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K

def binary_focal_loss(alpha=0.75, gamma=2.0):
    """
    Creates a binary focal loss function to address class imbalance.

    Parameters
    ----------
    alpha : float, default=0.75
        Weighting factor for the positive class.
    gamma : float, default=2.0
        Focusing parameter to reduce loss contribution from easy examples.

    Returns
    -------
    focal_loss : function
        A loss function compatible with Keras models.
    """
    def focal_loss(y_true, y_pred):
        y_true = K.cast(y_true, dtype='float32')
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce = - (y_true * K.log(y_pred) + (1 - y_true) * K.log(1 - y_pred))
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)
        mod_factor = K.pow(1 - p_t, gamma)
        loss = alpha_t * mod_factor * ce
        return K.mean(loss, axis=0)
    return focal_loss

# Load your trained model with the custom loss function
model = load_model(
    "/home/anna/Documents/researchproject/code/BruceWayne_model/BruceWayne_model.h5",
    custom_objects={'loss_fn': binary_focal_loss(alpha=0.75, gamma=2.0)}
)

def preprocess_audio_segments(file_path, sr=256000, duration=0.2, n_mels=128, fmin=20000, fmax=100000):
    """
    Converts an audio file into a series of mel spectrogram segments suitable for model input.

    Parameters
    ----------
    file_path : str
        Path to the WAV audio file.
    sr : int, default=256000
        Sampling rate for audio loading.
    duration : float, default=0.2
        Duration (in seconds) of each audio segment.
    n_mels : int, default=128
        Number of mel bands for spectrogram computation.
    fmin : int, default=20000
        Minimum frequency for mel spectrogram.
    fmax : int, default=100000
        Maximum frequency for mel spectrogram.

    Returns
    -------
    np.ndarray
        Array of shape (num_segments, n_mels, time_steps, 1) containing mel spectrograms.
    """
    y, sr = librosa.load(file_path, sr=sr, mono=True)
    target_length = int(sr * duration)
    segments = []
    for start in range(0, len(y), target_length):
        segment = y[start:start + target_length]
        if len(segment) < target_length:
            segment = np.pad(segment, (0, target_length - len(segment)))
        S = librosa.feature.melspectrogram(y=segment, sr=sr, n_mels=n_mels, fmin=fmin, fmax=fmax)
        S_dB = librosa.power_to_db(S, ref=np.max)
        segments.append(S_dB)
    return np.array(segments)[..., np.newaxis]

def process_and_predict(file_path, threshold=0.9):
    """
    Processes an audio file and predicts Cynomops planirostris presence using the CNN model.

    Parameters
    ----------
    file_path : str
        Path to the WAV audio file.
    threshold : float, default=0.9
        Probability threshold to classify a segment as positive.

    Returns
    -------
    tuple
        (has_cynomops, num_positive_segments, has_others,
         mean_conf_cynomops, max_conf_cynomops,
         mean_conf_others, max_conf_others)
    """
    specs = preprocess_audio_segments(file_path)
    preds = model.predict(specs, verbose=0).ravel()

    binary_preds = (preds >= threshold).astype(int)
    has_cynomops = np.any(binary_preds)
    num_segments_positive = np.sum(binary_preds)

    # Others predicted as below threshold
    binary_preds_others = (preds < threshold).astype(int)
    has_others = np.any(binary_preds_others) and len(specs) > 0

    # Confidence scores for Cynomops
    mean_conf_cynomops = float(np.mean(preds)) if len(preds) > 0 else 0.0
    max_conf_cynomops = float(np.max(preds)) if len(preds) > 0 else 0.0

    # Confidence scores for Others (1 - pred)
    others_confidences = 1 - preds
    mean_conf_others = float(np.mean(others_confidences)) if len(preds) > 0 else 0.0
    max_conf_others = float(np.max(others_confidences)) if len(preds) > 0 else 0.0

    
    return (has_cynomops, int(num_segments_positive), has_others,
            mean_conf_cynomops, max_conf_cynomops,
            mean_conf_others, max_conf_others,
            )

def analyze_folder(folder_path, threshold=0.9):
    """
    Analyzes all WAV files in a folder and summarizes model predictions in a CSV.

    Parameters
    ----------
    folder_path : str
        Path to the folder containing WAV files.
    threshold : float, default=0.9
        Probability threshold to classify a segment as positive.

    Returns
    -------
    None
        Saves a CSV summary of predictions to disk.
    """
    results = []
    for fname in os.listdir(folder_path):
        if fname.lower().endswith(".wav"):
            full_path = os.path.join(folder_path, fname)
            print(f"Processing: {fname}")
            try:
                (has_cyno, num_pos, has_others,
                 mean_conf_cyno, max_conf_cyno,
                 mean_conf_others, max_conf_others,
                 ) = process_and_predict(full_path, threshold=threshold)
            except Exception as e:
                print(f"Error processing {fname}: {e}")
                has_cyno = num_pos = has_others = False
                mean_conf_cyno = max_conf_cyno = mean_conf_others = max_conf_others = "N/A"

            results.append({
                "File_name": fname,
                "Cynomops_Present": has_cyno,
                "Number_of_Positive_Segments": num_pos,
                "Cynomops_Mean_Confidence": mean_conf_cyno,
                "Cynomops_Max_Confidence": max_conf_cyno,
                "Other_Present": has_others,
                "Other_Mean_Confidence": mean_conf_others,
                "Others_Max_Confidence": max_conf_others               
            })

    df = pd.DataFrame(results)

    folder_name = os.path.basename(os.path.dirname(os.path.normpath(folder_path)))
    output_csv = f"/home/anna/Documents/researchproject/data/ECOdata/outputs/BruceWayne_Turmalina2024_{folder_name}.csv"
    df.to_csv(output_csv, index=False)
    print(f"Saved results to: {output_csv}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python BruceWayneECOdata.py <folder_path>")
        sys.exit(1)
    
    folder_path = sys.argv[1]
    threshold = 0.9
    analyze_folder(folder_path, threshold)
