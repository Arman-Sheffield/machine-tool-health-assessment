# README for `extract_all_features.py`

## What this code is for

`extract_all_features.py` is the main data preparation script for the machine-tool health assessment project.

The raw data for this project is stored in MATLAB `.mat` files. These files contain long sensor signals from different machine-tool and machining-process experiments. The problem is that raw signal files are not convenient for normal data analysis or machine-learning work. They are large, difficult to inspect quickly, and not in a simple row-and-column format.

This script solves that problem by reading the raw `.mat` files and turning the sensor signals into CSV feature tables.

In simple terms, this script changes the data from:

```text
large raw MATLAB sensor files
```

into:

```text
clean CSV tables with numerical features
```

Those CSV files can then be used later for statistical analysis, classification, figures, and the project report.

---

## Where this code fits in the project

This code is used at the start of the data pipeline.

The project workflow is:

```text
raw MATLAB .mat files
        ↓
extract_all_features.py
        ↓
CSV feature tables
        ↓
analysis / classification code
        ↓
results for the report
```

So this script is not the final machine-learning model. Its job is to prepare the dataset so the analysis can be done properly.

---

## Expected folder structure

The script is designed to work with the local project folder called `Data Science_Data`.

Inside that folder, the raw data is organised into four subfolders:

```text
Data Science_Data/
├── linear/
├── machining/
├── spindle5000/
├── spindle12000/
└── extract_all_features.py
```

Each of the four folders contains MATLAB `.mat` files for that dataset group.

The four groups are:

| Folder | What it represents |
|---|---|
| `linear` | Linear-axis machine fingerprint data |
| `machining` | Machining process data, including defect conditions |
| `spindle5000` | Spindle fingerprint data at 5000 rpm |
| `spindle12000` | Spindle fingerprint data at 12000 rpm |

The machining folder is especially important for the data science report because it contains the main process conditions:

```text
baseline
misalignment
surface_cracks
tool_wear
```

---

## How to run the code

The easiest way to run the script is to open PowerShell and move into the data folder:

```powershell
cd "C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data"
```

Then run:

```powershell
python extract_all_features.py
```

This processes all four dataset groups by default.

The script can also be run directly with a full file path:

```powershell
& "C:\Program Files\Python313\python.exe" "C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data\extract_all_features.py"
```

---

## Command line interface

The script includes a command line interface. This is important because the assessment asks for the software to be able to load different datasets without editing the code.

For example, to process only the machining folder:

```powershell
python extract_all_features.py --groups machining
```

To process two selected groups:

```powershell
python extract_all_features.py --groups machining spindle5000
```

To choose the data folder manually:

```powershell
python extract_all_features.py --data-dir "C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data"
```

To choose a different output folder:

```powershell
python extract_all_features.py --output-dir "C:\Users\MAP25AM\Desktop\Data Science\extracted_outputs"
```

This makes the code more flexible because the user does not need to change the Python file every time they want to process a different dataset group.

---

## Main outputs

When the script runs successfully, it creates these two main files in the data folder:

```text
all_features.csv
dataset_overview.csv
```

### `all_features.csv`

This is the main extracted dataset.

It contains all rows from all four dataset groups in one combined table.

Each row represents one signal segment. Each column is either a metadata column or a calculated feature.

Metadata columns include:

```text
group_type
condition
source_file
main_group
segment_index
```

Feature columns include values such as:

```text
SpindleX_mean
SpindleX_rms
PowerWatts_kurtosis
PlateLFAccZ_energy
```

In the final check, this file contained:

```text
7593 rows
260 feature columns
```

This means the script successfully created a large feature table from the raw sensor data.

### `dataset_overview.csv`

This file is a summary of the files that were processed.

It records information such as:

```text
dataset group
condition
source file name
main MATLAB group
number of segments
sensor fields used
```

In the final check, this file contained:

```text
15 rows
```

This means 15 source-file entries were recorded in the overview.

---

## Group-specific outputs

The script also creates separate output files inside each dataset folder.

For example, inside the `machining` folder, it creates:

```text
machining_features.csv
machining_class_counts.csv
machining_feature_means_by_condition.csv
```

The same structure is used for the other groups:

```text
linear_features.csv
spindle5000_features.csv
spindle12000_features.csv
```

### Feature files

The feature files contain the extracted features for one dataset group only.

For example:

```text
machining_features.csv
```

contains only the machining data.

### Class count files

The class count files show how many rows belong to each condition.

For example, in the machining group, the expected conditions are:

```text
baseline
misalignment
surface_cracks
tool_wear
```

This is useful because it shows whether the dataset is balanced or imbalanced.

### Feature means by condition

The feature mean files calculate the average feature value for each condition.

This is useful for early inspection because it gives a simple way to compare conditions before running the full machine-learning analysis.

---

## What happens inside the code

The code is divided into smaller functions so it is easier to read and maintain.

### 1. Text cleaning

The code includes helper functions to clean condition names.

For example:

```text
SurfaceCracks
```

is converted to:

```text
surface_cracks
```

This keeps the labels consistent.

### 2. Reading MATLAB files

The code uses `h5py` to read the MATLAB `.mat` files. This is needed because MATLAB v7.3 files are stored in HDF5 format.

The script finds the main data group inside each file and ignores internal MATLAB reference groups such as `#refs#`.

### 3. Selecting sensor fields

The script removes time fields because they are not treated as signal values.

It keeps fields such as vibration, power, spindle, and position signals.

### 4. Reading signal segments

Each MATLAB file contains many signal segments. The code reads each segment one at a time.

Each segment becomes one row in the final CSV dataset.

### 5. Calculating statistical features

For every signal segment, the code calculates features such as:

```text
mean
standard deviation
minimum
maximum
RMS
kurtosis
skewness
peak-to-peak range
crest factor
shape factor
impulse factor
energy
sample count
```

These features are useful because they summarise the signal into numerical values. For example, RMS and energy describe signal size, while kurtosis and crest factor can show sharp peaks or unusual behaviour.

### 6. Converting power to watts

If the sensor field is called `Power`, the script converts the raw voltage signal into watts using:

```text
PowerWatts = ((RawPowerinVolts × 2500) / 10) × 3
```

This makes the output more meaningful because it uses an engineering unit rather than just raw voltage.

### 7. Saving CSV files

After all files are processed, the code saves:

```text
all_features.csv
dataset_overview.csv
group-specific feature files
class count files
feature mean files
```

These files are then ready for checking and analysis.

---

## Why this code is useful for the assessment

This script supports the data science and research software parts of the assessment.

It shows that the project has a repeatable data pipeline from raw data to analysis-ready CSV files.

It also shows that the code is organised into functions, uses a command line interface, and can process different dataset groups.

The output from this code was later checked using `check_extracted_dataset.py`, which confirmed that the extracted dataset contained:

```text
7593 rows
260 feature columns
all four dataset groups
all four machining conditions
```

This gives evidence that the extraction stage worked correctly.

---

## Short summary

`extract_all_features.py` is the script that creates the dataset used for the analysis.

It reads the raw `.mat` files, extracts statistical features from the sensor signals, and saves the results as CSV files.

The most important output is:

```text
all_features.csv
```

because this combined feature table is used for the next stage of the project.
