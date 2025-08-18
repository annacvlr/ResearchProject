#!/bin/bash
# =============================================================================
# Script: run_it.sh
# Purpose: Run BatDetect and BruceWayne models on multiple ECOdata folders
# Usage: chmod +x run_it.sh
#        ./run_it.sh
# =============================================================================

# loop thru each folder and run on BatDetect and BruceWayne
for folder in Test Test1 SM_002 SM_005 SM_007 SM_008 SM_009 SM_014 SM_015 SM_016 SM_018 SM_023 SM_024 SM_025 SM_026 SM_027; do
    echo "processing folder: $folder"

    python BatDetectECOdata_test.py  "/home/anna/Documents/researchproject/data/ECOdata/TURMALINA_2024/$folder/Data"
    python BruceWayneECOdata.py "/home/anna/Documents/researchproject/data/ECOdata/TURMALINA_2024/$folder/Data"
done

