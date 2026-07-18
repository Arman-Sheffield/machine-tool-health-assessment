# README for `create_plots.py`

## Purpose

`create_plots.py` creates figures from the feature tables and machine-learning
outputs produced in the project.

The code keeps the original technical feature names in the calculations, but
uses descriptive labels in the figures so they are suitable for a professional
engineering report.

For example:

```text
PlateLFAccX_rms
```

is displayed as:

```text
X-direction plate vibration - Overall signal strength
```

This change affects only the figure labels. It does not change the data,
statistical calculations, model outputs, or feature values.

## Inputs

The feature directory should contain files such as:

```text
linear/linear_features.csv
machining/machining_features.csv
spindle5000/spindle5000_features.csv
spindle12000/spindle12000_features.csv
```

The analysis directory should contain:

```text
model_summary_by_group.csv
machining_class_counts.csv
machining_feature_importance.csv
machining_confusion_matrix.csv
```

## Outputs

The script creates separate PNG figures and the following supporting files:

```text
plot_manifest.csv
feature_name_guide.csv
figure_explanations.txt
```

`plot_manifest.csv` records whether each planned figure was created.

`feature_name_guide.csv` links the original feature names to the labels used in
the report.

`figure_explanations.txt` explains the purpose of each figure and how it should
be interpreted.

## Example command

```powershell
& "C:\Program Files\Python313\python.exe" "C:\Users\MAP25AM\Desktop\Data Science\machine-tool-health-assessment_github\create_plots.py" --features-dir "C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data" --analysis-dir "C:\Users\MAP25AM\Desktop\Data Science\machine-tool-health-assessment_github\analysis_outputs" --output-dir "C:\Users\MAP25AM\Desktop\Data Science\machine-tool-health-assessment_github\figures"
```

## Standardised feature-profile heatmap

The feature-profile heatmap places different measurements on one common scale:

```text
0 = close to the overall average
positive value = above the overall average
negative value = below the overall average
```

These values are not the original sensor units. Standardisation allows
measurements with different units to be compared in the same figure.
