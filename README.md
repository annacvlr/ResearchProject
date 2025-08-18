# BruceWayne_bat_detection

This repository contains scripts and tools for detecting the presence of Cynomops planirostris bats from audio recordings. It supports preprocessing, annotation management, model training/fine-tuning, automated detection, manual validation, and ecological analysis using two models: BatDetect2 (open-source) and BruceWayne (custom CNN).

# Dataset
- bruce_path_pattern = "/path/to/BruceWayne_Turmalina2024_SM_*.csv"
- batdetect_path_pattern = "/path/to/BatDetect_Turmalina2024_SM_*.csv"
- ods_path = "/path/to/Baseline_variables.ods"
- Dataset available on request.



# Objectives
- Develop a species-specific CNN model for C. planirostris call detection
- Compare model performance with general bat call classifiers
- Analyse the influence of environmental variables on bat activity
- Provide an accessible tool for ecologists and conservation practitioners

# Languages used
Python v3.10.18, Bash, LaTeX, Jupyter Notebook

# Dependencies
Python v3.10.18 environment with the following libraries:
- numpy
- pandas
- librosa
- scikit-learn
- tensorflow / keras (for BruceWayne CNN)
- matplotlib
- seaborn
- statsmodels


**BatDetect2 environment:** Required for running and training the open-source model.  
  [BatDetect2 GitHub Repository](https://github.com/macaodha/batdetect2.git)

**Code**
## Scripts Overview

## BatDetect2/Prepare_for_finetune.py
- **Purpose:** Aggregates individual JSON annotation files into a BatDetect2-style JSON for training/fine-tuning.
- **Functionality:**
  - Collects JSON files from a folder.
  - Prepares train/test file lists.
  - Generates combined JSON and separate train/test JSONs.
- **Example:**
python finetune_model.py <AUDIO_DIR> <TRAIN_JSON> <TEST_JSON> <OUTPUT_MODEL_PATH>


## `BatDetect2/Rename_Annotations.py`

* **Purpose:** Matches and renames audio + JSON annotation files for BatDetect2.
* **Functionality:**
  * Matches `.wav` files with corresponding `.json` annotation files.
  * Renames files:

    * Removes `_suspected` and `_feeding`.
    * `Cynomops` files → `Cynomops_planirostris_#.wav/.json`.
    * Others → sequential numbers (`1.wav/.json`, `2.wav/.json`, etc.).
  * Updates JSON:

    * Sets `id` field to new `.wav` filename.
    * Updates `file_path` to point to the new location.

### `BruceWayne/BruceWayne_model.ipynb`

* **Purpose:** Trains a custom CNN (“BruceWayne”) for detecting *Cynomops planirostris* calls.
* **Functionality:**

  * Preprocesses audio into mel spectrograms.
  * Implements CNN with custom binary focal loss.
  * Uses AdamW optimizer for training.
  * Saves trained model as `BruceWayne_model.h5`.
  
### `BruceWayne/Make_Train_Test_dataset.py`

* **Purpose:** Prepares audio datasets for bat call detection (train/test/validation).
* **Functionality:**

  * Preprocesses and slices audio into spectrogram segments.
  * Collects file paths and assigns binary labels.
  * Converts audio into mel spectrograms.
  * Organizes files into class-specific folders.
  * Creates mixed folders with both classes.
  * Generates `list_of_train_files.txt`, `list_of_test_files.txt`.
  * Cleans and saves updated annotations.


### `ECOdata/BatdetectECOdata.py`

* **Purpose:** Runs BatDetect2 on ecological recordings to detect *Cynomops planirostris*.
* **Functionality:**

  * Loads a trained BatDetect2 model.
  * Iterates through `.wav` files in a folder.
  * Detects bat calls and filters by confidence.
  * Separates Cynomops detections from other species.
  * Calculates presence/absence, mean, and max confidence.
  * Outputs summary CSV with detection metrics.


### `ECOdata/BruceWayneECOdata.py`

* **Purpose:** Runs the custom CNN (BruceWayne) on ecological recordings.
* **Functionality:**

  * Loads the pre-trained `BruceWayne_model.h5`.
  * Splits audio into fixed-length segments.
  * Converts each segment into mel spectrograms.
  * Predicts Cynomops presence for each segment.
  * Thresholds positive detections.
  * Summarizes presence/absence, positives count, mean/max confidence.
  * Saves results in a CSV file.


### `ECOdata/run_it.sh`

* **Purpose:** Automates running both BatDetect2 and BruceWayne across multiple ECOdata folders.
* **Functionality:**

  * Iterates through site subfolders with `.wav` files.
  * Runs `Batdetect_ecodata.py` and `BruceWayne_Ecodata.py`.
  * Saves results into per-site CSVs.
* **Example:**
bash
chmod +x run_it.sh
./run_it.sh


### `ECOdata/validation.py`

* **Purpose:** Manual validation of *Cynomops planirostris* detections from model predictions.
* **Functionality:**

  * Loads predictions CSV.
  * Flags low-confidence or suspicious predictions.
  * Randomly samples positives and negatives.
  * Plots mel spectrograms for inspection.
  * User manually confirms (`y/n/u`).
  * Saves updated CSV with `"Manual Verification"` column.


### `Model_comparisons/env_variables.py`

* **Purpose:** Compares BruceWayne vs BatDetect2 predictions and links detections to ecological variables.
* **Functionality:**

  * Loads per-site CSVs from both models.
  * Merges predictions into a master dataset.
  * Generates confusion matrix and model agreement stats.
  * Loads environmental variables (distance to forest, water, roads).
  * Summarizes detections per site.
  * Fits Poisson regression (GLM) of detections \~ environment.
  * Computes McFadden’s pseudo R².
  * Creates visualizations:

    * Scatterplots with regression lines.
    * Overlapping Poisson fits with CI.
    * Multi-panel figures with predictors + significance.



**Author: Anna Cavalieri Canosa**
acavaliericanosa@gmail.com
