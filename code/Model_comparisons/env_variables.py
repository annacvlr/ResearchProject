"""
Script to compare Cynomops planirostris detections from two models: BruceWayne (custom CNN) 
and BatDetect2 (open-source model). The script performs the following steps:

Workflow:

1. Load per-site prediction CSVs for both models using glob patterns.
2. Merge predictions into a master dataset, aligned by filename and site.
3. Generate a confusion matrix comparing presence/absence predictions between models.
4. Calculate overall model agreement on Cynomops presence.
5. Load baseline environmental variables per site (e.g., distance to forest, water, and roads).
6. Merge environmental variables with detection data.
7. Summarize detections per site for each model.
8. Perform Poisson regression (GLM) to model BruceWayne detections 
   as a function of landscape distances (Dist_forest, Dist_water, Dist_road).
9. Compute McFadden's pseudo R² for model goodness-of-fit.
10. Visualize relationships between Cynomops detections and landscape variables:
    - Scatterplots with regression lines for individual predictors.
    - Overlapping Poisson fit lines with confidence intervals.
    - Multi-panel subplot showing Poisson fits for all predictors with significance annotations.

Outputs include summary statistics, model comparison metrics (and barchart), ecological visualizations.
"""


import pandas as pd
import glob
import re
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

# --- Helper functions ---

def extract_site_code(filename):
    """Extract site code from filename e.g. 'SM_23'."""
    match = re.search(r'_SM_(\d+)', filename)
    return f"SM_{match.group(1)}" if match else "Unknown"

def load_and_merge_site_data(bruce_path_pattern, batdetect_path_pattern):
    """Load CSVs per site and merge them on file_name."""
    # Find files
    bruce_files = glob.glob(bruce_path_pattern)
    batdetect_files = glob.glob(batdetect_path_pattern)

    # Map site codes to filenames
    bruce_dict = {extract_site_code(f): f for f in bruce_files}
    batdetect_dict = {extract_site_code(f): f for f in batdetect_files}

    merged_sites = []
    for site in bruce_dict:
        if site not in batdetect_dict:
            print(f"Warning: no BatDetect file for site {site}")
            continue

        bruce_df = pd.read_csv(bruce_dict[site])
        bat_df = pd.read_csv(batdetect_dict[site])

        # Normalize column names
        bruce_df.rename(columns={"File_name": "file_name"}, inplace=True)

        # Prefix columns for clarity
        bruce_df = bruce_df.set_index("file_name").add_prefix("BruceWayne_").reset_index()
        bat_df = bat_df.set_index("file_name").add_prefix("BatDetect_").reset_index()

        # Merge on file_name
        merged = pd.merge(bat_df, bruce_df, on="file_name", how="inner")

        # Add site identifier
        merged["Site"] = site
        merged_sites.append(merged)

    # Concatenate all sites into one dataframe
    return pd.concat(merged_sites, ignore_index=True)

def plot_detections_vs_distance(detections_df, distance_col, detection_col, model_name, xlabel, title, save_path=None):
    """Plot scatterplot with regression line for detections vs distance."""
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=detections_df, x=distance_col, y=detection_col, color="darkorange", label=model_name)

    # Fit linear regression for trend line
    X = sm.add_constant(detections_df[distance_col])
    y = detections_df[detection_col]
    model = sm.OLS(y, X, missing='drop').fit()
    x_pred = pd.DataFrame({distance_col: sorted(detections_df[distance_col].dropna())})
    x_pred = sm.add_constant(x_pred)
    y_pred = model.predict(x_pred)

    plt.plot(x_pred[distance_col], y_pred, color='blue', label="Fitted line")

    plt.xlabel(xlabel)
    plt.ylabel("Number of Cynomops Detections")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to {save_path}")
    plt.show()

# --- Main script ---

# Load and merge prediction files
master_df = load_and_merge_site_data(
    bruce_path_pattern="/home/anna/Documents/researchproject/data/ECOdata/outputs/BruceWayne_Turmalina2024_SM_*.csv",
    batdetect_path_pattern="/home/anna/Documents/researchproject/data/ECOdata/outputs/BatDetect_Turmalina2024_SM_*.csv"
)

# Confusion matrix to compare models
y_true = master_df["BatDetect_Cynomops_Present"].astype(bool)
y_pred = master_df["BruceWayne_Cynomops_Present"].astype(bool)

cm = confusion_matrix(y_true, y_pred, labels=[True, False])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Cynomops Present", "Other Present"])

fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(cmap="Blues", ax=ax, colorbar=False)
ax.set_xlabel("BruceWayne Prediction", fontsize=12)
ax.set_ylabel("BatDetect Prediction", fontsize=12)
plt.title("Confusion Matrix: BatDetect vs BruceWayne", fontsize=14)
plt.tight_layout()
plt.show()

agreement = (y_true == y_pred).mean()
print(f"Overall model agreement on Cynomops presence: {agreement:.2%}")

# Load site baseline variables
ods_path = "/home/anna/Documents/researchproject/data/ECOdata/Baseline_variables.ods"
site_info = pd.read_excel(ods_path, engine="odf")

# Merge site info with master predictions
merged_df = master_df.merge(site_info, on="Site", how="left")

# Summarize detections per site
detections_summary = merged_df.groupby("Site")[["BatDetect_Cynomops_Present", "BruceWayne_Cynomops_Present"]].sum().reset_index()

# Add environmental variables to summary
detections_summary = detections_summary.merge(
    site_info[["Site", "Dist_forest", "Dist_water", "Dist_road"]],
    on="Site",
    how="left"
)


# === POISSON STAT ANALYSIS and plotting ===
# Poisson regression with multiple predictors (multivariable)


# === OVERLAPPING POISSON FITS W DISTANCE TO LANDSCAPE ===
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# === Fit the multivariable Poisson GLM ===
poisson_model_multi = smf.glm(
    formula='BruceWayne_Cynomops_Present ~ Dist_forest + Dist_road + Dist_water',
    data=detections_summary,
    family=sm.families.Poisson()
).fit()

# Compute McFadden's pseudo R²
llf = poisson_model_multi.llf
llnull = poisson_model_multi.llnull
pseudo_r2 = 1 - (llf / llnull)

# Predictor variables, colors, and markers
predictors = ['Dist_forest', 'Dist_road', 'Dist_water']
colors = ['forestgreen', 'firebrick', 'royalblue']
markers = ['o', 's', '^']  # circle, square, triangle
# Map variables to nicer names for legend
# Map variables to nicer names for legend
nice_names = {
    'Dist_forest': 'Distance to forest',
    'Dist_road': 'Distance to road',
    'Dist_water': 'Distance to water'
}

markers = ['o', 's', '^']  # Different markers for scatter points

plt.figure(figsize=(8,6))

for i, var in enumerate(predictors):
    color = colors[i]
    marker = markers[i]

    # Create a range of values for plotting
    x_vals = np.linspace(detections_summary[var].min(), detections_summary[var].max(), 100)
    
    # Create DataFrame with mean values for other predictors
    plot_df = pd.DataFrame({
        'Dist_forest': detections_summary['Dist_forest'].mean(),
        'Dist_road': detections_summary['Dist_road'].mean(),
        'Dist_water': detections_summary['Dist_water'].mean()
    }, index=range(100))
    plot_df[var] = x_vals

    # Predicted counts and confidence intervals
    pred = poisson_model_multi.get_prediction(plot_df)
    pred_summary = pred.summary_frame(alpha=0.05)

    # Plot Poisson fit line
    plt.plot(x_vals, pred_summary['mean'], color=color,
             label=f"Poisson fit ({nice_names[var]})", linewidth=2)
    plt.fill_between(x_vals, pred_summary['mean_ci_lower'], pred_summary['mean_ci_upper'],
                     color=color, alpha=0.2)

    # Scatter observed points with different markers, all labeled
    plt.scatter(detections_summary[var], detections_summary['BruceWayne_Cynomops_Present'],
                color=color, alpha=0.6, edgecolor='k', marker=marker,
                label=r"$\it{C. planirostris}$ detections")
    # Add red asterisk at the right end of the fit if p < 0.05
    
    if poisson_model_multi.pvalues[var] < 0.05:
        plt.text(
            x_vals[-1],                      # rightmost x of the fit line
            pred_summary['mean'].iloc[-1],   # corresponding y value
            '*',                             # asterisk
            color='red',
            fontsize=20,
            fontweight='bold',
            va='center',
            ha='left'                        # slight offset to the right
        )

# Labels and axes
plt.xlabel('Distance (m)', fontsize=14)
plt.ylabel('Expected detections', fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.grid(True, alpha=0.3)  # lighter grid

# Add pseudo R² above legend
plt.text(1.02, 0.69, f"Pseudo R² = {pseudo_r2:.3f}", transform=plt.gca().transAxes,
         fontsize=12, fontweight='bold', ha='left')

plt.tight_layout()  # ensures figure elements are arranged nicely

# Single legend on the right
plt.legend(bbox_to_anchor=(1.05, 0.5), loc='center left', borderaxespad=0., fontsize=12)


plt.savefig("../../results/poisson_plotsoverlapped.png", dpi=300, bbox_inches='tight')
plt.show()



# === SUBPLOTS SHOWING POISSON FITS W DISTANCE TO LANDSCAPE ===

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# === Fit the multivariable Poisson GLM ===
poisson_model_multi = smf.glm(
    formula='BruceWayne_Cynomops_Present ~ Dist_forest + Dist_road + Dist_water',
    data=detections_summary,
    family=sm.families.Poisson()
).fit()

# Compute McFadden's pseudo R²
llf = poisson_model_multi.llf
llnull = poisson_model_multi.llnull
pseudo_r2 = 1 - (llf / llnull)
print(f"McFadden's pseudo R² = {pseudo_r2:.3f}")

predictors = ['Dist_forest', 'Dist_road', 'Dist_water']
colors = ['tab:green', 'tab:red', 'tab:blue']

# Map variables to nicer names for labels
nice_names = {
    'Dist_forest': 'Distance to forest',
    'Dist_road': 'Distance to road',
    'Dist_water': 'Distance to water'
}

# === Create figure ===
fig = plt.figure(figsize=(14, 12))

# Top row: 2 plots
ax1 = fig.add_subplot(2, 2, 1)
ax2 = fig.add_subplot(2, 2, 2)

# Bottom row: centered horizontally
ax3 = fig.add_axes([0.25, 0.05, 0.5, 0.35])  # left, bottom, width, height

axes = [ax1, ax2, ax3]

# Flag to plot "Observed" only once
observed_plotted = False
observed_label = r"$\it{C. planirostris}$ detections"

for i, var in enumerate(predictors):
    ax = axes[i]
    
    x_vals = np.linspace(detections_summary[var].min(), detections_summary[var].max(), 100)
    
    plot_df = pd.DataFrame({
        'Dist_forest': detections_summary['Dist_forest'].mean(),
        'Dist_road': detections_summary['Dist_road'].mean(),
        'Dist_water': detections_summary['Dist_water'].mean()
    }, index=range(100))
    plot_df[var] = x_vals
    
    pred = poisson_model_multi.get_prediction(plot_df)
    pred_summary = pred.summary_frame(alpha=0.05)
    
    # Poisson fit line with nice legend label
    ax.plot(x_vals, pred_summary['mean'], color=colors[i],
            label=f"Poisson fit ({nice_names[var]})", linewidth=2)
    ax.fill_between(x_vals, pred_summary['mean_ci_lower'], pred_summary['mean_ci_upper'],
                    color=colors[i], alpha=0.2)
    
    # Observed points (only once)
    if not observed_plotted:
        ax.scatter(detections_summary[var], detections_summary['BruceWayne_Cynomops_Present'],
                   color='black', alpha=0.6, label=observed_label)
        observed_plotted = True
    else:
        ax.scatter(detections_summary[var], detections_summary['BruceWayne_Cynomops_Present'],
                   color='black', alpha=0.6)
    
    ax.set_xlabel(nice_names[var], fontsize=20)
    ax.set_ylabel('Expected detections', fontsize=20)
    ax.tick_params(axis='both', labelsize=16)
    
    # Remove y-axis label for second plot
    if i == 1:
        ax.set_ylabel('')
    
    # Significance asterisk
    if poisson_model_multi.pvalues[var] < 0.05:
        ax.text(0.95, 0.9, '*', transform=ax.transAxes,
                fontsize=24, color='red', fontweight='bold', ha='right')
# Add subplot labels
subplot_labels = ['A', 'B', 'C']
for ax, label in zip(axes, subplot_labels):
    ax.text(-0.08, 1.02, label, transform=ax.transAxes,
            fontsize=20, fontweight='bold', ha='left', va='top')


# === Create single legend with dot first ===
handles, labels = [], []
for ax in axes:
    h, l = ax.get_legend_handles_labels()
    handles += h
    labels += l

# Keep only unique labels
unique_labels = {}
for handle, label in zip(handles, labels):
    if label not in unique_labels:
        unique_labels[label] = handle

# Reorder: observed dot first
ordered_labels = [observed_label] + [lbl for lbl in unique_labels.keys() if lbl != observed_label]
ordered_handles = [unique_labels[lbl] for lbl in ordered_labels]

# Add legend near bottom-right plot
legend = fig.legend(ordered_handles, ordered_labels,
                    loc='lower right', bbox_to_anchor=(0.99, 0.25), fontsize=16)

# Add pseudo R² text just above legend
fig.text(0.99, 0.20, f"Pseudo R² = {pseudo_r2:.3f}", ha='right', fontsize=16, fontweight='bold')

plt.tight_layout()
fig.savefig("../../results/poisson_plots2.png", dpi=300, bbox_inches='tight')
plt.show()


# === BAR CHART of model metrics ===
import matplotlib.pyplot as plt
import numpy as np

# Models and metrics
models = ['BruceWayne', 'BatDetect2']
accuracy = [0.85, 0.68]  # file-level accuracy
precision = [0.90, 0.36]  # average precision
recall = [0.55, 0.29]  # recall

x = np.arange(len(models))  # label locations
width = 0.2  # thinner bars for publication style

# Colors for clarity
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

fig, ax = plt.subplots(figsize=(8,5), dpi=120)

# Plot bars
rects1 = ax.bar(x - width, accuracy, width, label='Accuracy', color=colors[0])
rects2 = ax.bar(x, precision, width, label='Precision', color=colors[1])
rects3 = ax.bar(x + width, recall, width, label='Recall', color=colors[2])

# Titles and labels
ax.set_ylabel('Score', fontsize=12)
#ax.set_title('Performance of Bat Detection Models', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=12)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=11)

# Add value labels above bars
for rects in [rects1, rects2, rects3]:
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0,5),
                    textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=10)

# Clean layout
plt.tight_layout()
plt.savefig("../../results/modelcomparisons.png", dpi=300, bbox_inches='tight')
plt.show()
