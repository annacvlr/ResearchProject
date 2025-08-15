# BruceWayne_bat_detection

This project developed the first species-specific acoustic detection tool for Cynomops planirostris (southern dog-faced bat) in the Amazon. Using a convolutional neural network (CNN), the model identifies bat calls from field recordings. Performance was compared with two general classifiers, BatDetect2 and KaleidoscopePRO, and ecological predictors of bat activity (forest edges, roads, water) were analysed. The project aims to improve automated monitoring of data-deficient tropical bat species and provide guidance for their ecological study and conservation.

# Objectives

Develop a species-specific CNN model for C. planirostris call detection

Compare model performance with general bat call classifiers

Analyse the influence of environmental variables on bat activity

Provide an accessible tool for ecologists and conservation practitioners

# Languages used
Python (v3.12.9), Bash, LaTeX

# Dependencies

TensorFlow: model training and inference

scikit-learn: logistic regression and evaluation metrics

librosa: audio processing and feature extraction

pandas, numpy: data wrangling and analysis

matplotlib, seaborn: visualisation

**Code**

prep_data_finetune.py: Converts and prepares audio/annotation files for training

train_model.py: Trains the BruceWayne CNN model

evaluate_model.py: Evaluates BruceWayne and general classifiers, produces predictions and summary statistics

merge_annotations.py: Aggregates individual JSON annotation files into a single dataset

analysis_scripts/: Scripts for ecological analyses of model outputs (e.g., effect of distance to forest, roads, water)

report.tex: LaTeX report summarising methods, results, and discussion

**Results**

Predictions: CSV files with presence/absence, number of positive segments, and confidence scores

Figures: Detection probability vs. environmental variables, spatial distribution maps

Summary statistics: Model performance metrics and ecological insights

Report: PDF summarising methodology, results, and discussion

**Author: Anna Cavalieri Canosa**
acavaliericanosa@gmail.com
