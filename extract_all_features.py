"""
extract_all_features.py

This script is the first main code file in my project.

The raw dataset is stored as MATLAB `.mat` files. Those files are not easy to
use directly for data science work, because each file contains long sensor
signals rather than a normal table.

This script reads the raw `.mat` files from four folders:

    linear/
    machining/
    spindle5000/
    spindle12000/

For each signal segment, it calculates a set of statistical features. The
result is saved as CSV files, including:

    all_features.csv
    dataset_overview.csv
    linear/linear_features.csv
    machining/machining_features.csv
    spindle5000/spindle5000_features.csv
    spindle12000/spindle12000_features.csv

The main reason for doing this is to convert the raw signal data into a cleaner
tabular dataset that can be used later for classification and analysis.

The script also includes a command line interface. This means I can choose the
input folder, output folder, or dataset groups from the terminal without editing
the code each time.
"""

from pathlib import Path
import argparse
import re

import h5py
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


# ---------------------------------------------------------------------------
# Basic project settings
# ---------------------------------------------------------------------------
# These fields are time fields in the MATLAB files. I do not calculate signal
# features from them because the aim is to summarise the sensor values, not the
# time stamps.
TIME_FIELDS = {"TimeAcc", "TimePower", "MTTime", "Time"}

# These are the four folders used in my local dataset structure. If the user
# does not specify a group in the command line, the script will try to process
# all four of these groups.
DEFAULT_GROUPS = ["linear", "machining", "spindle5000", "spindle12000"]


# ---------------------------------------------------------------------------
# Small text helper functions
# ---------------------------------------------------------------------------
def camel_to_snake(text):
    """
    Convert CamelCase text into snake_case.

    This is mainly used to make condition labels consistent.

    Example:
        SurfaceCracks -> surface_cracks
        ToolWear      -> tool_wear

    Consistent condition names are important because later scripts use these
    labels for the classification target.
    """
    text = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    return text.lower()


def get_condition_from_filename(file_path):
    """
    Extract the experimental condition from the MATLAB file name.

    The raw files are named in a structured way, for example:

        Segmented_Machining_Baseline.mat
        Segmented_Machining_SurfaceCracks.mat
        Segmented_Machining_ToolWear.mat

    I only need the final part of the name, because that tells me the class or
    condition of the data.
    """
    parts = file_path.stem.split("_")

    if len(parts) >= 3:
        condition_text = "_".join(parts[2:])
    else:
        condition_text = file_path.stem

    return camel_to_snake(condition_text)


# ---------------------------------------------------------------------------
# MATLAB/HDF5 reading helper functions
# ---------------------------------------------------------------------------
def find_main_group(file_handle):
    """
    Find the main data group inside a MATLAB v7.3 file.

    MATLAB v7.3 `.mat` files are stored using HDF5. This means the file is not
    just one flat table; it contains groups and datasets.
    """
    group_names = [
        key
        for key in file_handle.keys()
        if key != "#refs#" and isinstance(file_handle[key], h5py.Group)
    ]

    if len(group_names) != 1:
        raise ValueError(f"Expected one main data group, found {group_names}")

    return group_names[0]


def get_sensor_fields(main_group):
    """
    Decide which fields in the MATLAB file should be treated as sensor signals.

    Time fields are removed because they are not physical sensor signals. The
    remaining fields are used for feature extraction.
    """
    return [field for field in main_group.keys() if field not in TIME_FIELDS]


def get_number_of_segments(main_group, sensor_fields):
    """
    Estimate how many signal segments are available in a MATLAB file.

    Each sensor field normally contains many segments. I check the number of
    segments for each field and use the smallest number. This avoids trying to
    read a segment that exists for one sensor but not another.
    """
    segment_counts = []

    for field in sensor_fields:
        field_data = main_group[field]

        if hasattr(field_data, "shape") and len(field_data.shape) > 0:
            segment_counts.append(field_data.shape[0])

    if not segment_counts:
        return 0

    return min(segment_counts)


def read_segment_signal(file_handle, field_data, segment_index):
    """
    Read one signal segment from one sensor field.

    Some MATLAB/HDF5 values are stored as references. This function follows the
    reference and returns the actual signal as a NumPy array.
    """
    value = field_data[segment_index, 0]

    if isinstance(value, h5py.Reference):
        signal = np.array(file_handle[value]).squeeze()
    else:
        try:
            signal = np.array(file_handle[value]).squeeze()
        except Exception:
            signal = np.array(value).squeeze()

    return signal.astype(float)


# ---------------------------------------------------------------------------
# Feature calculation
# ---------------------------------------------------------------------------
def calculate_features(signal):
    """
    Calculate statistical features for one sensor signal.

    The features describe the size, spread, shape, and impulsiveness of the
    signal. These are useful for vibration and power signals in manufacturing.
    """
    signal = np.asarray(signal, dtype=float)
    signal = signal[np.isfinite(signal)]

    if signal.size == 0:
        return {
            "mean": np.nan,
            "std": np.nan,
            "min": np.nan,
            "max": np.nan,
            "rms": np.nan,
            "kurtosis": np.nan,
            "skewness": np.nan,
            "peak_to_peak": np.nan,
            "crest_factor": np.nan,
            "shape_factor": np.nan,
            "impulse_factor": np.nan,
            "energy": np.nan,
            "sample_count": 0,
        }

    abs_mean = np.mean(np.abs(signal))
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(np.abs(signal))

    return {
        "mean": np.mean(signal),
        "std": np.std(signal),
        "min": np.min(signal),
        "max": np.max(signal),
        "rms": rms,
        "kurtosis": kurtosis(signal, fisher=True, bias=False) if signal.size > 3 else np.nan,
        "skewness": skew(signal, bias=False) if signal.size > 2 else np.nan,
        "peak_to_peak": np.ptp(signal),
        "crest_factor": peak / rms if rms != 0 else np.nan,
        "shape_factor": rms / abs_mean if abs_mean != 0 else np.nan,
        "impulse_factor": peak / abs_mean if abs_mean != 0 else np.nan,
        "energy": np.mean(signal ** 2),
        "sample_count": signal.size,
    }


# ---------------------------------------------------------------------------
# Processing one MATLAB file
# ---------------------------------------------------------------------------
def process_mat_file(file_path):
    """
    Process one MATLAB `.mat` file and return feature rows.

    Each segment becomes one row in the final CSV dataset.
    """
    group_type = file_path.parent.name
    condition = get_condition_from_filename(file_path)

    print(f"Processing {file_path.name}")
    print(f"  Dataset group: {group_type}")
    print(f"  Condition: {condition}")

    feature_rows = []
    overview_rows = []

    with h5py.File(file_path, "r") as file_handle:
        main_group_name = find_main_group(file_handle)
        main_group = file_handle[main_group_name]
        sensor_fields = get_sensor_fields(main_group)
        number_of_segments = get_number_of_segments(main_group, sensor_fields)

        overview_rows.append(
            {
                "group_type": group_type,
                "condition": condition,
                "source_file": file_path.name,
                "main_group": main_group_name,
                "segments": number_of_segments,
                "fields_used": "; ".join(sensor_fields),
            }
        )

        for segment_index in range(number_of_segments):
            row = {
                "group_type": group_type,
                "condition": condition,
                "source_file": file_path.name,
                "main_group": main_group_name,
                "segment_index": segment_index,
            }

            for field_name in sensor_fields:
                try:
                    signal = read_segment_signal(
                        file_handle,
                        main_group[field_name],
                        segment_index,
                    )
                except Exception as error:
                    print(f"  Could not read {field_name}, segment {segment_index}: {error}")
                    continue

                output_field_name = field_name

                # Convert the raw power voltage signal into watts.
                if field_name.lower() == "power":
                    signal = ((signal * 2500) / 10) * 3
                    output_field_name = "PowerWatts"

                for feature_name, feature_value in calculate_features(signal).items():
                    row[f"{output_field_name}_{feature_name}"] = feature_value

            feature_rows.append(row)

    return feature_rows, overview_rows


# ---------------------------------------------------------------------------
# Writing CSV outputs
# ---------------------------------------------------------------------------
def write_group_outputs(output_dir, group_name, group_df):
    """
    Save the CSV outputs for one dataset group.
    """
    group_output_dir = output_dir / group_name
    group_output_dir.mkdir(parents=True, exist_ok=True)

    group_df.to_csv(group_output_dir / f"{group_name}_features.csv", index=False)

    class_counts = (
        group_df["condition"]
        .value_counts()
        .rename_axis("condition")
        .reset_index(name="segment_count")
    )
    class_counts.to_csv(group_output_dir / f"{group_name}_class_counts.csv", index=False)

    numeric_columns = group_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_columns = [column for column in numeric_columns if column != "segment_index"]

    feature_means = group_df.groupby("condition")[numeric_columns].mean().reset_index()
    feature_means.to_csv(
        group_output_dir / f"{group_name}_feature_means_by_condition.csv",
        index=False,
    )


# ---------------------------------------------------------------------------
# Full extraction workflow
# ---------------------------------------------------------------------------
def find_mat_files(data_dir, groups):
    """
    Find all `.mat` files inside the selected dataset folders.
    """
    mat_files = []

    for group in groups:
        group_dir = data_dir / group

        if not group_dir.exists():
            print(f"Missing folder, skipped: {group_dir}")
            continue

        mat_files.extend(sorted(group_dir.glob("*.mat")))

    return mat_files


def run_extraction(data_dir, output_dir, groups):
    """
    Run the complete extraction process.
    """
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()

    print(f"Using data folder: {data_dir}")
    print(f"Using output folder: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    mat_files = find_mat_files(data_dir, groups)

    if not mat_files:
        raise FileNotFoundError(
            "No .mat files were found. Check that the four folders are inside the data directory."
        )

    all_feature_rows = []
    all_overview_rows = []

    for mat_file in mat_files:
        feature_rows, overview_rows = process_mat_file(mat_file)
        all_feature_rows.extend(feature_rows)
        all_overview_rows.extend(overview_rows)

    all_features_df = pd.DataFrame(all_feature_rows)
    dataset_overview_df = pd.DataFrame(all_overview_rows)

    all_features_df.to_csv(output_dir / "all_features.csv", index=False)
    dataset_overview_df.to_csv(output_dir / "dataset_overview.csv", index=False)

    for group_name, group_df in all_features_df.groupby("group_type"):
        write_group_outputs(output_dir, group_name, group_df)

    print("\nFeature extraction complete.")
    print(f"Saved: {output_dir / 'all_features.csv'}")
    print(f"Saved: {output_dir / 'dataset_overview.csv'}")


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------
def build_parser():
    """
    Build the command line interface.
    """
    parser = argparse.ArgumentParser(
        description="Extract statistical features from machine-tool health MATLAB files."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help=(
            "Folder containing the linear, machining, spindle5000, and "
            "spindle12000 folders. Default: the folder where this script is saved."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Folder where CSV files will be saved. Default: same as data-dir.",
    )

    parser.add_argument(
        "--groups",
        nargs="+",
        default=DEFAULT_GROUPS,
        help="Dataset groups to process. Example: --groups machining spindle5000",
    )

    return parser


def main():
    """
    Entry point for running the script.
    """
    parser = build_parser()
    args = parser.parse_args()

    output_dir = args.output_dir if args.output_dir is not None else args.data_dir

    run_extraction(
        data_dir=args.data_dir,
        output_dir=output_dir,
        groups=args.groups,
    )


if __name__ == "__main__":
    main()
