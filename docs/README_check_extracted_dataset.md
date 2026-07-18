# README for `check_extracted_dataset.py`

## What this code is for

`check_extracted_dataset.py` is a validation script.

It is used after running `extract_all_features.py`.

The extraction script creates the CSV dataset files. This check script then makes sure that the important files were created correctly and that the extracted dataset contains the expected groups and machining conditions.

This script does not create new features and it does not run machine learning. Its job is simply to check that the dataset is usable before moving on to the analysis stage.

---

## Why this script is needed

The extraction stage creates a large number of rows and many feature columns. Because of this, it is easy to miss a problem if one folder, one condition, or one output file is missing.

This check script gives a quick way to confirm that the extraction worked properly.

It checks the dataset before the analysis stage, which makes the workflow safer and more repeatable.

In simple terms:

```text
extract_all_features.py creates the data
check_extracted_dataset.py checks the data
```

---

## Where this script should be saved

This file should be saved in the same folder as:

```text
all_features.csv
dataset_overview.csv
```

For this project, the folder is:

```text
C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data
```

The folder should look like this:

```text
Data Science_Data/
├── all_features.csv
├── dataset_overview.csv
├── check_extracted_dataset.py
├── extract_all_features.py
├── linear/
├── machining/
├── spindle5000/
└── spindle12000/
```

The script uses the folder where the Python file is saved. This is important because VS Code sometimes opens the terminal in a different location, such as the Microsoft VS Code program folder. Using the script location prevents the code from looking in the wrong place.

---

## How to run the code

After `extract_all_features.py` has finished, run:

```powershell
& "C:\Program Files\Python313\python.exe" "C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data\check_extracted_dataset.py"
```

Or, if the terminal is already inside the data folder:

```powershell
python check_extracted_dataset.py
```

---

## What the script checks

The script checks six main things.

### 1. `all_features.csv` exists

This is the main combined feature table.

If this file is missing, then the extraction stage has not created the main dataset.

### 2. `dataset_overview.csv` exists

This file records which source files were processed and how many segments were extracted.

If this file is missing, then the extraction summary is incomplete.

### 3. The four dataset groups are present

The expected groups are:

```text
linear
machining
spindle5000
spindle12000
```

The script checks that all four appear in the `group_type` column of `all_features.csv`.

### 4. The machining conditions are present

The expected machining conditions are:

```text
baseline
misalignment
surface_cracks
tool_wear
```

These are important because the machining dataset is the main dataset used for defect identification in the report.

### 5. The dataset has rows

The script checks that `all_features.csv` is not empty.

A CSV file with zero rows would mean that the extraction did not actually produce usable data.

### 6. The dataset has feature columns

The script removes metadata columns such as:

```text
group_type
condition
source_file
main_group
segment_index
```

The remaining columns are treated as feature columns.

If there are no feature columns, then the dataset is not useful for analysis.

---

## Expected output

When the script works correctly, it prints a summary like this:

```text
Checking folder: C:\Users\MAP25AM\Desktop\Data Science\Data Science_Data

Extraction check
----------------
Rows in all_features.csv: 7593
Rows in dataset_overview.csv: 15
Dataset groups found: ['linear', 'machining', 'spindle12000', 'spindle5000']
Machining conditions found: ['baseline', 'misalignment', 'surface_cracks', 'tool_wear']
Number of feature columns: 260

Check passed. The extracted dataset files look usable.
```

This output means that the extraction worked correctly.

---

## What the final result confirmed

The final check confirmed that:

```text
all_features.csv exists
dataset_overview.csv exists
7593 rows were extracted
15 dataset overview rows were created
all four dataset groups were present
all four machining conditions were present
260 feature columns were created
```

This is useful evidence for the assessment because it shows that the data extraction workflow was tested and validated.

---

## How this supports the assessment

The assessment asks for reliable, understandable, and repeatable code.

This script supports that requirement because it checks that the data pipeline has produced the expected output.

It also acts as a simple test case for the extraction stage. Instead of only assuming that the extraction worked, the script verifies the result.

This is especially useful before running machine-learning analysis because it reduces the chance of using an incomplete or incorrect dataset.

---

## Short summary

`check_extracted_dataset.py` checks the outputs from `extract_all_features.py`.

It confirms that the main CSV files exist, the expected dataset groups are present, the machining conditions are present, and the extracted feature table has usable rows and columns.

The most important final message is:

```text
Check passed. The extracted dataset files look usable.
```

That means the extracted dataset is ready for the next analysis stage.
