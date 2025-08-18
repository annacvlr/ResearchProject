"""
Script to determine presence of Cynomops planirostris using the open source model BatDetect. 
    The model has previously been trained with my own data and saved. 
    It now iterates through a folder to determine which file has a Cynomops planirostris bat call, 
    and saves a .csv file with a table with file name and data on the detection.

Environment: BatDetect2

Workflow:
1. Load a previously trained BatDetect2 model.
2. Iterate through all .wav files in a specified folder.
3. For each file:
   - Process the audio to detect bat calls.
   - Filter detections based on a confidence threshold.
   - Separate detections into Cynomops planirostris and other classes.
   - Calculate presence/absence, mean confidence, and max confidence for each class.
4. Compile results from all files into a summary table.
5. Save the summary table as a CSV file with file names and detection metrics.
"""




import os
import pandas as pd
import sys
sys.path.append('/home/anna/Documents/researchproject/data/BatDetect/batdetect2-main_2/batdetect2-main')
from batdetect2 import api

# === CONFIGURATION ===
MODEL_PATH = "/home/anna/Documents/researchproject/data/10July/experiments/2025_07_12__11_02_03/2025_07_12__11_02_03.pth.tar"
DETECTION_THRESHOLD = 0.5  # Adjust as needed

# === LOAD MODEL ===
model, _ = api.load_model(MODEL_PATH)
def analyze_folder(folder_path, detection_threshold=DETECTION_THRESHOLD):
    summary = []

    for file_name in sorted(os.listdir(folder_path)):
        if not file_name.lower().endswith(".wav"):
            print(f"Skipping non-WAV file: {file_name}")
            continue

        file_path = os.path.join(folder_path, file_name)
        print(f"Processing: {file_name}")

        try:
            detections_dict = api.process_file(file_path, model=model)
            raw_detections = detections_dict.get("detections", [])

            # Filter detections above threshold
            filtered_detections = [d for d in raw_detections if d["det_prob"] >= detection_threshold]

            # Initialize tracking variables
            cynomops_scores = []
            other_scores = []

            for det in filtered_detections:
                if det["class"] == "Cynomops_planirostris":
                    cynomops_scores.append(det["score"])
                elif det["class"] == "Other":
                    other_scores.append(det["score"])

            has_cynomops = len(cynomops_scores) > 0
            has_other = len(other_scores) > 0

            mean_cynomops_score = round(sum(cynomops_scores) / len(cynomops_scores), 4) if has_cynomops else 0.0
            max_cynomops_score = round(max(cynomops_scores), 4) if has_cynomops else 0.0

            mean_other_score = round(sum(other_scores) / len(other_scores), 4) if has_other else 0.0
            max_other_score = round(max(other_scores), 4) if has_other else 0.0

        except Exception as e:
            print(f"!!! Error processing {file_name}: {e}")
            has_cynomops = has_other = False
            mean_cynomops_score = max_cynomops_score = 0.0
            mean_other_score = max_other_score = 0.0

        summary.append({
            "file_name": file_name,
            "Cynomops_Present": has_cynomops,
            "Cynomops_Mean_Confidence": mean_cynomops_score,
            "Cynomops_Max_Confidence": max_cynomops_score,
            "Other_Present": has_other,
            "Other_Mean_Confidence": mean_other_score,
            "Other_Max_Confidence": max_other_score           
        })

    # Save CSV with folder name included
    folder_name = os.path.basename(os.path.dirname(os.path.normpath(folder_path)))
    output_path = f"/home/anna/Documents/researchproject/data/ECOdata/outputs/BatDetect_Turmalina2024_{folder_name}_thresh05.csv"
    df_summary = pd.DataFrame(summary)
    df_summary.to_csv(output_path, index=False)
    print(f"\n✅ Detection summary saved to: {output_path}")

# === MAIN SCRIPT ===
#if __name__ == "__main__":
 #   folder_path = "/home/anna/Documents/researchproject/data/ECOdata/TURMALINA_2024/Bat_005"  # Define folder here
  #  analyze_folder(folder_path, detection_threshold=DETECTION_THRESHOLD)


# === MAIN SCRIPT ===
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python BatDetectECOdata.py /path/to/folder")
        sys.exit(1)

    folder_path = sys.argv[1]
    print(f"📁 Folder passed as argument: {folder_path}")  # <- Add this print
    analyze_folder(folder_path, detection_threshold=DETECTION_THRESHOLD)

