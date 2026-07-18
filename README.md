# Machine Tool Health Assessment

**Author:** Arman Mozaffary  
**Programme:** EngD  
**Institution:** The University of Sheffield  
**Module:** MAC4112 Data Science and Coding Project  

## Project purpose

This project uses machine-tool sensor data to investigate machine and process health. The source dataset contains vibration, power, spindle and machine-position signals collected during controlled experiments.

The main objective is to extract statistical features from the raw sensor signals and use them to identify different machine or process conditions. The machining dataset is the main focus of the defect analysis and contains four conditions:

- baseline machining;
- misalignment;
- surface cracks;
- tool wear.

The repository contains the Python source code, documentation, tests, selected output examples and report figures used in the project.

## Public repository

```text
https://github.com/Arman-Sheffield/machine-tool-health-assessment
```

## Source dataset

The dataset is available from The University of Sheffield Research Data Repository:

**Dominguez Caballero, J.A., Moore, J. and Stammers, J. (2023), _Sensor signals for machine tool and process health assessment_.**

DOI:

```text
https://doi.org/10.15131/shef.data.24125715.v1
```

## Data storage

The raw MATLAB `.mat` files are not stored in this repository. They must be downloaded from the published dataset and stored locally.

Recommended local folder structure:

```text
Data Science_Data/
├── linear/
├── machining/
├── spindle5000/
└── spindle12000/
```

The full generated feature tables and complete analysis-output folders are also kept outside GitHub because they can be recreated by running the software.

## Workflow

```text
Raw MATLAB files stored locally
        ↓
extract_all_features.py
        ↓
CSV feature tables
        ↓
check_extracted_dataset.py
        ↓
analyse_features.py
        ↓
Classification results
        ↓
create_plots.py
        ↓
Report figures and supporting files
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
│   ├── test_project_code.py
│   └── test_project_paths.py
├── figures/
│   ├── README.md
│   └── report figures
└── sample_outputs/
    ├── validation_summary.txt
    ├── test_result.txt
    ├── model_summary_by_group.csv
    ├── machining_classification_metrics.csv
    ├── machining_confusion_matrix.csv
    └── machining_feature_importance.csv
```

## Software design

The code is divided into separate scripts so that each stage has a clear responsibility:

- `extract_all_features.py` reads the MATLAB files and extracts statistical features;
- `check_extracted_dataset.py` validates the extracted CSV files;
- `analyse_features.py` trains and evaluates the Random Forest models;
- `create_plots.py` creates report figures from the extracted features and model outputs.

Common operations are organised into functions with consistent names and documentation.

The plotting workflow also contains a `ProjectPaths` class. This class stores and validates the feature-data, analysis-output and figure-output folders. Keeping the folder configuration in one class reduces repeated path-handling code and makes the plotting software easier to configure and test.

## Installation

Python 3.13 was used during the final validation.

Install the required packages with:

```bash
python -m pip install -r requirements.txt
```

The required packages are:

```text
h5py
numpy
pandas
scipy
scikit-learn
matplotlib
pytest
```

## Command-line interfaces

The main scripts provide command-line interfaces, so the user can select input folders, output folders and dataset groups without editing the source code.

Display the available options with:

```bash
python extract_all_features.py --help
python analyse_features.py --help
python create_plots.py --help
```

## 1. Extracting statistical features

Process all available dataset groups:

```bash
python extract_all_features.py
```

Process only the machining dataset:

```bash
python extract_all_features.py --groups machining
```

Process selected groups:

```bash
python extract_all_features.py --groups machining spindle5000
```

Choose the local data and output folders:

```bash
python extract_all_features.py   --data-dir "C:/Users/MAP25AM/Desktop/Data Science/Data Science_Data"   --output-dir "C:/Users/MAP25AM/Desktop/Data Science/extraction_outputs"
```

Main outputs:

```text
all_features.csv
dataset_overview.csv
linear/linear_features.csv
machining/machining_features.csv
spindle5000/spindle5000_features.csv
spindle12000/spindle12000_features.csv
```

The extraction script calculates features including:

```text
mean
standard deviation
minimum
maximum
root mean square
kurtosis
skewness
peak-to-peak range
crest factor
shape factor
impulse factor
energy
sample count
```

## 2. Validating the extracted dataset

Run:

```bash
python check_extracted_dataset.py
```

The completed validation check confirmed:

```text
7593 rows in all_features.csv
15 rows in dataset_overview.csv
4 dataset groups
4 machining conditions
260 extracted feature columns
```

## 3. Running the machine-learning analysis

Run the analysis using the combined feature file:

```bash
python analyse_features.py   --features-file "C:/Users/MAP25AM/Desktop/Data Science/Data Science_Data/all_features.csv"   --output-dir "C:/Users/MAP25AM/Desktop/Data Science/analysis_outputs"
```

Analyse only the machining group:

```bash
python analyse_features.py   --features-file "C:/Users/MAP25AM/Desktop/Data Science/Data Science_Data/all_features.csv"   --output-dir "C:/Users/MAP25AM/Desktop/Data Science/analysis_outputs"   --groups machining
```

The analysis creates:

```text
classification metrics
confusion matrices
feature-importance tables
model summary by dataset group
```

A fixed random seed and stratified train-test split are used to support repeatability.

## 4. Creating report figures

`create_plots.py` reads the extracted feature CSV files and analysis-result CSV files. It does not read the original MATLAB files.

Example:

```bash
python create_plots.py   --features-dir "C:/Users/MAP25AM/Desktop/Data Science/Data Science_Data"   --analysis-dir "C:/Users/MAP25AM/Desktop/Data Science/analysis_outputs"   --output-dir "figures"
```

Windows PowerShell example:

```powershell
& "C:\Program Files\Python313\python.exe" "create_plots.py" --features-dir "C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data" --analysis-dir "C:\Users\MAP25AM\Desktop\Data Science\analysis_outputs" --output-dir "figures"
```

The plotting script creates:

- dataset-size charts;
- machining class-distribution charts;
- missing-value charts;
- a principal component analysis plot;
- important-feature box plots;
- a feature-correlation heatmap;
- a Random Forest feature-importance chart;
- a confusion matrix;
- an accuracy comparison;
- a machining feature-profile heatmap.

It also creates:

```text
plot_manifest.csv
feature_name_guide.csv
figure_explanations.txt
```

The original feature names are retained for calculations. Descriptive reporting labels are used on the figures to improve readability without changing the underlying data.

## Random Forest model

Random Forest was selected because the extracted dataset is tabular, contains many numerical features and may include nonlinear relationships.

The method can:

- classify multiple machine and process conditions;
- handle many input features;
- model nonlinear relationships;
- provide feature-importance values.

The results must be interpreted carefully because the data was collected under controlled experimental conditions. High accuracy in this dataset does not guarantee the same performance in an industrial production environment.

## Testing and validation

Run all tests from the repository root:

```bash
python -m pytest
```

The final test run produced:

```text
10 passed
```

The tests cover:

- statistical feature calculations;
- condition-name extraction;
- command-line argument parsing;
- model-input selection;
- plotting-label conversion;
- `ProjectPaths` path resolution;
- creation of the figure-output folder.

The tests use small known examples and do not require the full raw dataset.

## Reproducibility

The workflow is repeatable because:

- raw data locations are supplied through command-line arguments;
- dataset groups can be selected without editing the code;
- output folders are configurable;
- validation checks confirm the expected dataset structure;
- model settings use a fixed random seed;
- tests verify important software behaviour;
- generated results can be recreated from the original published dataset.

## Documentation

Detailed script documentation is stored in the `docs` folder:

- `README_extract_all_features.md`;
- `README_check_extracted_dataset.md`;
- `README_create_plots.md`.

## Licence

This software is released under the **MIT Licence**. See the `LICENSE` file in the repository.

The licence applies to the code in this repository. It does not change the ownership or licence conditions of the original dataset, which must be obtained from its published source.
