# Machine Tool Health Assessment

Author: Arman Mozaffary  
Programme: EngD Student  
Institution: The University of Sheffield  
Module: MAC4112 Data Science and Coding Project

## About this project

This project uses sensor data to investigate the health of a machine tool and a machining process. The source dataset contains vibration, power, spindle, and machine-position signals collected during controlled machine-tool experiments.

The main aim is to check whether useful statistical features can be extracted from the raw signals and used to identify different machine or process conditions. The machining dataset is the main focus of the defect analysis. Its conditions are baseline machining, misalignment, surface cracks, and tool wear.

This repository contains the Python code, documentation, tests, selected sample outputs, and plotting workflow used in the project.

## Public repository

The public GitHub repository is:

```text
https://github.com/Arman-Sheffield/machine-tool-health-assessment
```

## Important note about the data

The raw MATLAB `.mat` files are not included in this repository. The assessment requires the code to be stored on GitHub, not the raw data.

The raw data should be stored locally using a structure such as:

```text
Data Science_Data/
├── linear/
├── machining/
├── spindle5000/
└── spindle12000/
```

The full generated feature tables are also kept outside GitHub because they can be recreated by running the extraction script.

## Project workflow

```text
raw MATLAB .mat files stored locally
        ↓
extract_all_features.py
        ↓
CSV feature tables
        ↓
check_extracted_dataset.py
        ↓
analyse_features.py
        ↓
classification results
        ↓
create_plots.py
        ↓
report figures and explanation files
```

## Repository structure

```text
machine-tool-health-assessment/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── extract_all_features.py
├── check_extracted_dataset.py
├── analyse_features.py
├── create_plots.py
├── docs/
│   ├── README_extract_all_features.md
│   ├── README_check_extracted_dataset.md
│   └── README_create_plots.md
├── tests/
│   └── test_project_code.py
├── figures/
│   └── README.md
└── sample_outputs/
    ├── validation_summary.txt
    ├── model_summary_by_group.csv
    ├── machining_classification_metrics.csv
    ├── machining_confusion_matrix.csv
    └── machining_feature_importance.csv
```

## Installation

Install the required packages with:

```bash
pip install -r requirements.txt
```

The main packages are `h5py`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, and `pytest`.

## 1. Extracting the features

To process all four local dataset groups:

```bash
python extract_all_features.py
```

To process only the machining group:

```bash
python extract_all_features.py --groups machining
```

To choose the local data folder manually:

```bash
python extract_all_features.py --data-dir "C:/Users/MAP25AM/Desktop/Data Science/Data Science_Data"
```

The main outputs are:

```text
all_features.csv
dataset_overview.csv
linear/linear_features.csv
machining/machining_features.csv
spindle5000/spindle5000_features.csv
spindle12000/spindle12000_features.csv
```

## 2. Checking the extracted dataset

After extraction, run:

```bash
python check_extracted_dataset.py
```

The completed validation check confirmed:

```text
7593 rows in all_features.csv
15 rows in dataset_overview.csv
all four dataset groups
all four machining conditions
260 feature columns
```

## 3. Running the analysis

Run the analysis using the combined feature file:

```bash
python analyse_features.py --features-file "C:/Users/MAP25AM/Desktop/Data Science/Data Science_Data/all_features.csv"
```

The analysis produces classification metrics, confusion matrices, feature-importance tables, and a model summary.

## 4. Creating the figures

`create_plots.py` reads the extracted feature CSV files and analysis-result CSV files. It does not require the large raw MATLAB files.

Example:

```bash
python create_plots.py \
  --features-dir "C:/Users/MAP25AM/Desktop/Data Science/Data Science_Data" \
  --analysis-dir "C:/Users/MAP25AM/Desktop/Data Science/analysis_outputs" \
  --output-dir "figures"
```

On Windows PowerShell, the command can be written on one line:

```powershell
& "C:\Program Files\Python313\python.exe" "create_plots.py" --features-dir "C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data" --analysis-dir "C:\Users\MAP25AM\Desktop\Data Science\analysis_outputs" --output-dir "figures"
```

The plotting script can create:

- dataset-size charts,
- machining class-distribution charts,
- missing-value charts,
- a PCA plot,
- important-feature box plots,
- a correlation heatmap,
- a Random Forest feature-importance chart,
- a confusion matrix,
- an accuracy comparison,
- and a simplified feature-profile heatmap.

The plotting script also creates:

```text
plot_manifest.csv
feature_name_guide.csv
figure_explanations.txt
```

These files explain which figures were created and translate technical feature names into simpler wording.

## Simple figure labels

The CSV feature columns use technical names such as:

```text
PlateLFAccX_rms
PowerWatts_kurtosis
SpindleX_mean
```

The plotting script keeps those original column names for the calculations, but uses simpler labels on the figures, such as:

```text
X-direction plate vibration - Overall signal strength
Power - Sharp peak level
X-direction spindle vibration - Average value
```

This makes the figures easier to understand without changing the underlying data.

## Selected figures in GitHub

Selected report figures can be copied into the `figures` folder. The strongest figures to include are:

```text
dataset rows by group
machining class distribution
machining PCA
one or two feature box plots
feature importance
confusion matrix
model accuracy by group
```

The raw data and full generated CSV datasets should still remain outside GitHub.

## Why Random Forest was used

Random Forest was used because the extracted data is tabular. Each row represents a signal segment, and each numerical column represents a calculated feature.

It can model nonlinear relationships, work with many input features, and provide feature-importance values. The feature-importance results help show which sensor measurements were most useful for separating the conditions.

The results should still be interpreted carefully because the dataset was collected under controlled experimental conditions.

## Testing

Run the tests with:

```bash
pytest
```

The tests use small known examples and do not require the large `.mat` files. They check feature calculation, condition-name extraction, command-line parsing, model-input selection, and the simpler plotting labels.

## Documentation

Detailed explanations are stored in the `docs` folder:

- `README_extract_all_features.md`
- `README_check_extracted_dataset.md`
- `README_create_plots.md`

## Licence

The code is shared under the MIT Licence.

The licence applies to the code in this repository. The original dataset remains the work of its original authors and should be accessed from the original published source.
