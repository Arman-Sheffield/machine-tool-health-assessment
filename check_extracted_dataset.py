"""
check_extracted_dataset.py

This is the second code file in the extraction workflow.

The first script, `extract_all_features.py`, creates the CSV dataset files.
This script checks those CSV files afterwards to make sure the extraction worked
properly.

It checks that:

    1. all_features.csv exists,
    2. dataset_overview.csv exists,
    3. the four expected dataset groups are present,
    4. the machining group contains the four expected machining conditions,
    5. the feature table has rows,
    6. the feature table has feature columns.

This version uses the folder where this file is saved. This avoids the VS Code
problem where the terminal starts inside the Microsoft VS Code program folder.
"""

from pathlib import Path
import pandas as pd


# These are the four dataset groups that should normally appear after the full
# extraction has been run.
EXPECTED_GROUPS = {"linear", "machining", "spindle5000", "spindle12000"}

# These are the main machining conditions used in the data science report.
EXPECTED_MACHINING_CONDITIONS = {
    "baseline",
    "misalignment",
    "surface_cracks",
    "tool_wear",
}


def main():
    """
    Run the dataset check.

    This script should be saved in the same folder as:

        all_features.csv
        dataset_overview.csv

    It uses the script location rather than the terminal location, so it works
    even if VS Code opens the terminal somewhere else.
    """
    folder = Path(__file__).resolve().parent

    all_features_path = folder / "all_features.csv"
    overview_path = folder / "dataset_overview.csv"

    print(f"Checking folder: {folder}")

    if not all_features_path.exists():
        raise FileNotFoundError(f"all_features.csv was not found in {folder}")

    if not overview_path.exists():
        raise FileNotFoundError(f"dataset_overview.csv was not found in {folder}")

    all_features = pd.read_csv(all_features_path)
    overview = pd.read_csv(overview_path)

    groups_found = set(all_features["group_type"].unique())
    missing_groups = EXPECTED_GROUPS - groups_found

    machining = all_features[all_features["group_type"] == "machining"]
    machining_conditions = set(machining["condition"].unique())
    missing_machining_conditions = EXPECTED_MACHINING_CONDITIONS - machining_conditions

    metadata_columns = [
        "group_type",
        "condition",
        "source_file",
        "main_group",
        "segment_index",
    ]

    feature_columns = [
        column
        for column in all_features.columns
        if column not in metadata_columns
    ]

    print("Extraction check")
    print("----------------")
    print(f"Rows in all_features.csv: {len(all_features)}")
    print(f"Rows in dataset_overview.csv: {len(overview)}")
    print(f"Dataset groups found: {sorted(groups_found)}")
    print(f"Machining conditions found: {sorted(machining_conditions)}")
    print(f"Number of feature columns: {len(feature_columns)}")

    if missing_groups:
        raise ValueError(f"Missing dataset groups: {sorted(missing_groups)}")

    if missing_machining_conditions:
        raise ValueError(
            f"Missing machining conditions: {sorted(missing_machining_conditions)}"
        )

    if len(all_features) == 0:
        raise ValueError("all_features.csv has no rows.")

    if len(feature_columns) == 0:
        raise ValueError("No feature columns were found.")

    print("\nCheck passed. The extracted dataset files look usable.")


if __name__ == "__main__":
    main()
