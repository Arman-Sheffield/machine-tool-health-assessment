"""
create_plots.py

This script creates figures for the machine-tool health assessment project.

The CSV files use technical column names because each feature must have a clear
and unique identifier in the analysis. For example:

    PlateLFAccX_rms
    PowerWatts_kurtosis
    SpindleX_mean

The calculations continue to use these original feature names. For reporting,
the figures use descriptive labels such as:

    X-direction plate vibration - Overall signal strength
    Power - Sharp peak level
    X-direction spindle vibration - Average value

The script reads the CSV files created by:

    extract_all_features.py
    analyse_features.py

The raw MATLAB `.mat` files are not required at this stage.

The script creates separate PNG figures for the report. It also creates:

    plot_manifest.csv
        Records which figures were created and which were skipped.

    feature_name_guide.csv
        Links each original feature name to its report label and meaning.

    figure_explanations.txt
        Provides a plain-language explanation of how each figure should be read.

The purpose of this script is to produce technically accurate figures with
clear labels suitable for a professional engineering report.
"""

from pathlib import Path
from dataclasses import dataclass
import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


DEFAULT_GROUPS = ["linear", "machining", "spindle5000", "spindle12000"]


@dataclass(frozen=True)
class ProjectPaths:
    """
    Store the main folders used by the plotting workflow.

    Keeping these paths in one class avoids repeating folder-handling code
    throughout the script. It also makes the program easier to configure and
    test.

    Attributes:
        features_dir:
            Folder containing the extracted feature CSV files.

        analysis_dir:
            Folder containing the model results created by analyse_features.py.

        output_dir:
            Folder where figures and supporting files will be saved.
    """

    features_dir: Path
    analysis_dir: Path
    output_dir: Path

    @classmethod
    def from_arguments(cls, features_dir, analysis_dir, output_dir):
        """
        Create a ProjectPaths object from command-line values.

        All paths are converted to absolute paths so the script behaves
        consistently even when VS Code opens the terminal in another folder.
        """
        return cls(
            features_dir=Path(features_dir).expanduser().resolve(),
            analysis_dir=Path(analysis_dir).expanduser().resolve(),
            output_dir=Path(output_dir).expanduser().resolve(),
        )

    def prepare_output_folder(self):
        """Create the output folder when it does not already exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def describe(self):
        """Return the folder locations in a clear form for terminal output."""
        return (
            f"Features folder: {self.features_dir}\n"
            f"Analysis folder: {self.analysis_dir}\n"
            f"Figure output folder: {self.output_dir}"
        )

METADATA_COLUMNS = {
    "group_type",
    "condition",
    "source_file",
    "main_group",
    "segment_index",
}

PREFERRED_BOXPLOT_FEATURES = [
    "PowerWatts_skewness",
    "PowerWatts_kurtosis",
    "PowerWatts_impulse_factor",
    "PlateLFAccZ_mean",
    "SpindleX_mean",
    "PowerWatts_crest_factor",
]


# ---------------------------------------------------------------------------
# clear names used on the figures
# ---------------------------------------------------------------------------
# The CSV files need short code-style column names, but the report figures do
# not. These dictionaries translate the technical names into descriptive wording.

SENSOR_LABELS = {
    "PlateLFAccX": "X-direction plate vibration",
    "PlateLFAccY": "Y-direction plate vibration",
    "PlateLFAccZ": "Z-direction plate vibration",
    "PlateHFAccZ": "High-frequency Z plate vibration",
    "SpindleX": "X-direction spindle vibration",
    "SpindleY": "Y-direction spindle vibration",
    "SpindleZ": "Z-direction spindle vibration",
    "PowerWatts": "Power",
    "SpindleLoad": "Spindle load",
    "SpindleSpeed": "Spindle speed",
    "Xpos": "X-axis position",
    "Ypos": "Y-axis position",
    "Zpos": "Z-axis position",
    "Bpos": "B-axis position",
    "Cpos": "C-axis position",
}

MEASUREMENT_LABELS = {
    "mean": "Average value",
    "std": "Amount of variation",
    "min": "Lowest value",
    "max": "Highest value",
    "rms": "Overall signal strength",
    "kurtosis": "Sharp peak level",
    "skewness": "Signal imbalance",
    "peak_to_peak": "Full signal range",
    "crest_factor": "Largest peak compared with normal level",
    "shape_factor": "Signal shape",
    "impulse_factor": "Sudden impact strength",
    "energy": "Signal energy",
    "sample_count": "Number of samples",
}


def split_feature_name(feature):
    """
    Split one code-style feature name into the sensor part and measurement part.

    Example:
        PlateLFAccX_rms
            sensor      = PlateLFAccX
            measurement = rms

    Some measurement names contain more than one word, such as
    `peak_to_peak`. The function checks the longest names first so they are
    recognised correctly.
    """
    feature = str(feature)

    for measurement in sorted(MEASUREMENT_LABELS, key=len, reverse=True):
        ending = f"_{measurement}"
        if feature.endswith(ending):
            sensor = feature[: -len(ending)]
            return sensor, measurement

    # If the feature does not follow the expected pattern, return the original
    # name rather than failing. This keeps the plotting script flexible.
    return feature, ""


def friendly_sensor_name(sensor):
    """Return a descriptive sensor name for use in a title or axis label."""
    return SENSOR_LABELS.get(sensor, clean_label(sensor))


def friendly_measurement_name(measurement):
    """Return a plain-language explanation of one statistical measurement."""
    return MEASUREMENT_LABELS.get(measurement, clean_label(measurement))


def friendly_feature_label(feature, include_sensor=True):
    """
    Convert a technical CSV column name into a label that is easier to read.

    If `include_sensor` is True:
        PlateLFAccX_rms
        becomes
        X-direction plate vibration - Overall signal strength

    If `include_sensor` is False:
        PlateLFAccX_rms
        becomes
        Overall signal strength

    The second form is useful when every feature in a figure comes from the
    same sensor, because repeating the sensor name would make the axis crowded.
    """
    sensor, measurement = split_feature_name(feature)

    if not measurement:
        return clean_label(feature)

    measurement_label = friendly_measurement_name(measurement)

    if include_sensor:
        return f"{friendly_sensor_name(sensor)} - {measurement_label}"

    return measurement_label


def friendly_labels_for_features(features):
    """
    Create readable labels for a list of feature columns.

    If all selected features come from the same sensor, only the measurement
    names are shown. For example:

        Average value
        Amount of variation
        Highest value
        Overall signal strength

    If the features come from different sensors, the sensor is included so the
    reader can still tell them apart.
    """
    sensors = [split_feature_name(feature)[0] for feature in features]
    use_sensor_name = len(set(sensors)) > 1

    return [
        friendly_feature_label(feature, include_sensor=use_sensor_name)
        for feature in features
    ]


def feature_meaning(feature):
    """
    Return a short plain-English explanation for the feature-name guide.
    """
    sensor, measurement = split_feature_name(feature)

    if not measurement:
        return "This feature did not match the standard sensor_measurement naming pattern."

    sensor_text = friendly_sensor_name(sensor)
    measurement_text = {
        "mean": "the average recorded level",
        "std": "how much the signal changes around its average",
        "min": "the lowest recorded value",
        "max": "the highest recorded value",
        "rms": "the overall strength of the signal",
        "kurtosis": "whether the signal contains unusually sharp peaks",
        "skewness": "whether the signal values are uneven toward one side",
        "peak_to_peak": "the distance between the lowest and highest values",
        "crest_factor": "how large the strongest peak is compared with the normal signal level",
        "shape_factor": "the general shape of the signal compared with its average level",
        "impulse_factor": "how strong sudden impacts are",
        "energy": "the overall activity in the signal",
        "sample_count": "the number of valid signal samples used",
    }.get(measurement, friendly_measurement_name(measurement).lower())

    return f"This measures {measurement_text} for {sensor_text.lower()}."


def clean_label(text):
    """Turn a code-style name into a label that is easier to read."""
    return str(text).replace("_", " ").strip().title()


def save_figure(fig, output_path, dpi):
    """Save one figure and close it so memory is released."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def locate_file(root, candidate_paths, filename):
    """
    Find a file in one of the expected locations.

    The project files may be stored directly in the selected folder or inside
    group/output subfolders. This function checks the common locations first.
    It then uses a recursive search as a final fallback.
    """
    root = Path(root)

    for candidate in candidate_paths:
        path = root / candidate
        if path.exists():
            return path

    matches = list(root.rglob(filename))
    if matches:
        return matches[0]

    return None


def locate_group_feature_file(features_dir, group_name):
    """Find the feature CSV for one dataset group."""
    filename = f"{group_name}_features.csv"

    candidates = [
        Path(group_name) / filename,
        Path(filename),
        Path("extracted_results") / group_name / filename,
    ]

    return locate_file(features_dir, candidates, filename)


def locate_analysis_file(analysis_dir, filename):
    """Find one analysis output CSV."""
    candidates = [
        Path(filename),
        Path("analysis_outputs") / filename,
        Path("MAC4112_analysis_outputs_v2") / filename,
    ]
    return locate_file(analysis_dir, candidates, filename)


def load_group_features(features_dir, group_name):
    """Read the feature table for one group."""
    path = locate_group_feature_file(features_dir, group_name)

    if path is None:
        raise FileNotFoundError(
            f"Could not find {group_name}_features.csv inside {features_dir}"
        )

    return pd.read_csv(path), path


def numerical_feature_columns(df):
    """
    Return usable numerical feature columns.

    Metadata columns and columns containing no usable values are removed.
    """
    columns = df.select_dtypes(include=[np.number]).columns.tolist()
    columns = [column for column in columns if column not in METADATA_COLUMNS]
    columns = [column for column in columns if df[column].notna().sum() > 0]
    return columns


def record_result(manifest, figure_name, status, output_path="", note=""):
    """Add one line to the plot manifest."""
    manifest.append(
        {
            "figure": figure_name,
            "status": status,
            "output_file": str(output_path),
            "note": note,
        }
    )


def plot_dataset_rows(model_summary, output_path, dpi):
    """Create a bar chart showing the number of rows in each dataset group."""
    required = {"group_type", "rows"}
    if not required.issubset(model_summary.columns):
        raise ValueError(f"model summary is missing columns: {sorted(required)}")

    data = model_summary.sort_values("rows", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(data["group_type"], data["rows"])

    ax.set_title("Extracted rows by dataset group")
    ax.set_xlabel("Dataset group")
    ax.set_ylabel("Number of rows")

    for bar, value in zip(bars, data["rows"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(value):,}",
            ha="center",
            va="bottom",
        )

    save_figure(fig, output_path, dpi)


def plot_machining_class_distribution(class_counts, output_path, dpi):
    """Create a bar chart showing the number of machining rows per condition."""
    required = {"condition", "segment_count"}
    if not required.issubset(class_counts.columns):
        raise ValueError(f"class counts are missing columns: {sorted(required)}")

    data = class_counts.copy()
    data["display_condition"] = data["condition"].map(clean_label)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(data["display_condition"], data["segment_count"])

    ax.set_title("Machining class distribution")
    ax.set_xlabel("Machining condition")
    ax.set_ylabel("Number of segments")
    ax.tick_params(axis="x", rotation=20)

    for bar, value in zip(bars, data["segment_count"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(value):,}",
            ha="center",
            va="bottom",
        )

    save_figure(fig, output_path, dpi)


def plot_missing_values(features_dir, groups, output_path, dpi):
    """
    Plot the percentage of missing feature values in each dataset group.

    Only numerical feature columns are included. Metadata columns are not part
    of this calculation.
    """
    rows = []

    for group in groups:
        df, _ = load_group_features(features_dir, group)
        feature_columns = numerical_feature_columns(df)

        if not feature_columns:
            missing_percentage = np.nan
        else:
            total_cells = df[feature_columns].size
            missing_cells = int(df[feature_columns].isna().sum().sum())
            missing_percentage = 100 * missing_cells / total_cells

        rows.append(
            {
                "group": group,
                "missing_percentage": missing_percentage,
            }
        )

    data = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(data["group"], data["missing_percentage"])

    ax.set_title("Missing feature values by dataset group")
    ax.set_xlabel("Dataset group")
    ax.set_ylabel("Missing values (%)")

    for bar, value in zip(bars, data["missing_percentage"]):
        label = "N/A" if pd.isna(value) else f"{value:.2f}%"
        height = 0 if pd.isna(value) else value
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            label,
            ha="center",
            va="bottom",
        )

    save_figure(fig, output_path, dpi)


def prepare_machining_matrix(machining_df):
    """Prepare the numerical machining feature matrix for PCA and heatmaps."""
    if "condition" not in machining_df.columns:
        raise ValueError("machining feature file does not contain a condition column")

    feature_columns = numerical_feature_columns(machining_df)

    if len(feature_columns) < 2:
        raise ValueError("At least two numerical feature columns are needed")

    X = machining_df[feature_columns]
    y = machining_df["condition"].astype(str)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_imputed = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_imputed)

    return X_scaled, y, feature_columns


def plot_machining_pca(machining_df, output_path, dpi):
    """Create a two-dimensional PCA scatter plot for machining conditions."""
    X_scaled, y, _ = prepare_machining_matrix(machining_df)

    pca = PCA(n_components=2)
    coordinates = pca.fit_transform(X_scaled)

    plot_df = pd.DataFrame(
        {
            "PC1": coordinates[:, 0],
            "PC2": coordinates[:, 1],
            "condition": y.values,
        }
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    for condition in sorted(plot_df["condition"].unique()):
        subset = plot_df[plot_df["condition"] == condition]
        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            label=clean_label(condition),
            alpha=0.65,
            s=24,
        )

    explained = pca.explained_variance_ratio_ * 100

    ax.set_title("PCA view of machining conditions")
    ax.set_xlabel(f"Principal component 1 ({explained[0]:.1f}% variance)")
    ax.set_ylabel(f"Principal component 2 ({explained[1]:.1f}% variance)")
    ax.legend(title="Condition")

    save_figure(fig, output_path, dpi)


def choose_boxplot_features(machining_df, importance_df, count):
    """
    Choose useful features for box plots.

    Preferred engineering features are used first. If some are not available,
    the script fills the list using the highest-ranked Random Forest features.
    """
    available = set(machining_df.columns)
    selected = [
        feature
        for feature in PREFERRED_BOXPLOT_FEATURES
        if feature in available
    ]

    if importance_df is not None and {"feature", "importance"}.issubset(importance_df.columns):
        ranked = importance_df.sort_values("importance", ascending=False)["feature"]
        for feature in ranked:
            if feature in available and feature not in selected:
                selected.append(feature)
            if len(selected) >= count:
                break

    return selected[:count]


def safe_filename(text):
    """Create a safe file name from a feature name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text))
    return cleaned.strip("_").lower()



def plot_feature_boxplot(machining_df, feature, output_path, dpi):
    """
    Create one box plot comparing a feature across machining conditions.

    A box plot shows the typical value, the spread of the values, and whether
    one condition is generally higher or lower than another.

    The original technical feature name is kept in the file name, but the
    figure uses a clear title and axis label.
    """
    if feature not in machining_df.columns:
        raise ValueError(f"Feature not found: {feature}")

    conditions = sorted(machining_df["condition"].dropna().astype(str).unique())
    values = [
        machining_df.loc[
            machining_df["condition"].astype(str) == condition,
            feature,
        ].dropna().values
        for condition in conditions
    ]

    if not any(len(group_values) for group_values in values):
        raise ValueError(f"Feature contains no usable values: {feature}")

    sensor, measurement = split_feature_name(feature)
    measurement_label = friendly_measurement_name(measurement)
    sensor_label = friendly_sensor_name(sensor)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.boxplot(
        values,
        labels=[clean_label(value) for value in conditions],
        showfliers=False,
    )

    ax.set_title(f"{measurement_label} by machining condition")
    ax.set_xlabel("Machining condition")
    ax.set_ylabel(f"{sensor_label}: {measurement_label}")
    ax.tick_params(axis="x", rotation=20)

    # This note helps a reader understand what the figure is comparing.
    fig.text(
        0.5,
        0.01,
        "The box shows the middle range of the values. The line inside the box is the median.",
        ha="center",
        fontsize=9,
    )

    save_figure(fig, output_path, dpi)

def top_available_features(machining_df, importance_df, top_n):
    """Return the highest-ranked important features that exist in the CSV."""
    if importance_df is None:
        return numerical_feature_columns(machining_df)[:top_n]

    required = {"feature", "importance"}
    if not required.issubset(importance_df.columns):
        return numerical_feature_columns(machining_df)[:top_n]

    ranked = importance_df.sort_values("importance", ascending=False)
    features = [
        feature
        for feature in ranked["feature"]
        if feature in machining_df.columns
    ]
    return features[:top_n]



def plot_correlation_heatmap(machining_df, features, output_path, dpi):
    """
    Create a correlation heatmap for selected machining features.

    Correlation describes whether two features tend to rise and fall together.

        close to 1   = they usually increase together
        close to 0   = there is little clear relationship
        close to -1  = one tends to increase when the other decreases

    This does not prove that one feature causes another. It only shows how
    strongly their values move together in this dataset.
    """
    if len(features) < 2:
        raise ValueError("At least two available features are needed")

    correlation = machining_df[features].corr()
    display_labels = friendly_labels_for_features(features)

    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(correlation.values, vmin=-1, vmax=1)

    ax.set_title("Relationship between important machining measurements")
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(display_labels, rotation=75, ha="right", fontsize=8)
    ax.set_yticklabels(display_labels, fontsize=8)

    for row in range(len(features)):
        for column in range(len(features)):
            value = correlation.iloc[row, column]
            if pd.notna(value):
                ax.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                )

    fig.colorbar(image, ax=ax, label="Relationship strength (-1 to 1)")
    fig.text(
        0.5,
        0.01,
        "Values near 1 mean the two measurements change together. Values near 0 mean little clear relationship.",
        ha="center",
        fontsize=9,
    )

    save_figure(fig, output_path, dpi)


def plot_feature_importance(importance_df, output_path, dpi, top_n):
    """
    Create a horizontal bar chart for the most important model features.

    Random Forest feature importance shows which inputs the model used most
    when separating the machining conditions.

    A larger bar means the feature had more influence on the model. It does not
    automatically mean the feature caused the fault.
    """
    required = {"feature", "importance"}
    if not required.issubset(importance_df.columns):
        raise ValueError(f"importance file is missing columns: {sorted(required)}")

    data = (
        importance_df.sort_values("importance", ascending=False)
        .head(top_n)
        .sort_values("importance", ascending=True)
        .copy()
    )

    data["display_label"] = [
        friendly_feature_label(feature, include_sensor=True)
        for feature in data["feature"]
    ]

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(data["display_label"], data["importance"])

    ax.set_title(f"Measurements used most by the machining model")
    ax.set_xlabel("Relative importance in the Random Forest model")
    ax.set_ylabel("Sensor measurement")

    fig.text(
        0.5,
        0.01,
        "A longer bar means the model relied more on that measurement when separating the conditions.",
        ha="center",
        fontsize=9,
    )

    save_figure(fig, output_path, dpi)

def plot_confusion_matrix(confusion_df, output_path, dpi):
    """Create a labelled confusion-matrix figure."""
    if "actual_condition" not in confusion_df.columns:
        raise ValueError("confusion matrix does not contain actual_condition")

    labels = confusion_df["actual_condition"].astype(str).tolist()
    values = confusion_df.drop(columns=["actual_condition"]).to_numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(values)

    ax.set_title("Machining Random Forest confusion matrix")
    ax.set_xlabel("Predicted condition")
    ax.set_ylabel("Actual condition")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([clean_label(label) for label in labels], rotation=35, ha="right")
    ax.set_yticklabels([clean_label(label) for label in labels])

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(
                column,
                row,
                str(int(values[row, column])),
                ha="center",
                va="center",
            )

    fig.colorbar(image, ax=ax, label="Number of test samples")
    save_figure(fig, output_path, dpi)


def find_accuracy_column(model_summary):
    """Find the accuracy column used by different versions of the analysis code."""
    for column in ["holdout_accuracy", "test_accuracy", "accuracy"]:
        if column in model_summary.columns:
            return column
    raise ValueError("No accuracy column was found in model_summary_by_group.csv")


def plot_model_accuracy(model_summary, output_path, dpi):
    """Create a bar chart comparing model accuracy across dataset groups."""
    accuracy_column = find_accuracy_column(model_summary)

    data = model_summary.sort_values(accuracy_column, ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(data["group_type"], data[accuracy_column] * 100)

    ax.set_title("Model test accuracy by dataset group")
    ax.set_xlabel("Dataset group")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)

    for bar, value in zip(bars, data[accuracy_column]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value * 100:.1f}%",
            ha="center",
            va="bottom",
        )

    save_figure(fig, output_path, dpi)



def plot_feature_profile(machining_df, features, output_path, dpi):
    """
    Create a clear heatmap comparing machining conditions.

    This figure compares the average value of each selected feature for:

        Baseline
        Misalignment
        Surface cracks
        Tool wear

    The values are standardised so different measurements can be shown on the
    same scale.

    How to read the numbers:

        0     = close to the overall average
        above 0 = higher than the overall average
        below 0 = lower than the overall average

    A value of 1.7 does not mean 1.7 units of vibration. It means the condition
    average is clearly above the overall average for that feature.

    The figure uses descriptive feature labels so the reader does not need to
    understand names such as `PlateLFAccX_rms`.
    """
    if len(features) < 2:
        raise ValueError("At least two features are needed")

    means = machining_df.groupby("condition")[features].mean()

    # Standardising is needed because the selected columns may use very
    # different numerical scales. Without this step, a large-valued feature
    # could dominate the heatmap simply because of its unit.
    feature_mean = means.mean(axis=0)
    feature_std = means.std(axis=0, ddof=0).replace(0, 1)
    standardised = (means - feature_mean) / feature_std

    display_labels = friendly_labels_for_features(features)

    # Use a balanced range around zero so above-average and below-average
    # values are shown fairly.
    limit = float(np.nanmax(np.abs(standardised.values)))
    if not np.isfinite(limit) or limit == 0:
        limit = 1.0

    fig, ax = plt.subplots(figsize=(13, 7))
    image = ax.imshow(
        standardised.values,
        aspect="auto",
        vmin=-limit,
        vmax=limit,
    )

    ax.set_title("Comparison of important sensor measurements across machining conditions")
    ax.set_xlabel("Sensor measurement")
    ax.set_ylabel("Machining condition")
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(standardised.index)))
    ax.set_xticklabels(display_labels, rotation=65, ha="right", fontsize=9)
    ax.set_yticklabels(
        [clean_label(condition) for condition in standardised.index]
    )

    for row in range(standardised.shape[0]):
        for column in range(standardised.shape[1]):
            ax.text(
                column,
                row,
                f"{standardised.iloc[row, column]:.1f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Compared with the overall average",
    )

    fig.text(
        0.5,
        0.01,
        "0 = close to average. Positive values = above average. Negative values = below average.",
        ha="center",
        fontsize=10,
    )

    save_figure(fig, output_path, dpi)


def write_feature_name_guide(feature_names, output_dir):
    """
    Save a guide that translates technical feature names into clear reporting labels.

    This file is useful when writing the report because it keeps both versions:

        Original code name
        clear report label
        Plain-English meaning
    """
    unique_features = sorted(set(str(feature) for feature in feature_names))

    rows = []
    for feature in unique_features:
        sensor, measurement = split_feature_name(feature)
        rows.append(
            {
                "original_feature_name": feature,
                "display_label": friendly_feature_label(feature, include_sensor=True),
                "sensor": friendly_sensor_name(sensor),
                "measurement": friendly_measurement_name(measurement),
                "plain_english_meaning": feature_meaning(feature),
            }
        )

    guide_path = output_dir / "feature_name_guide.csv"
    pd.DataFrame(rows).to_csv(guide_path, index=False)
    return guide_path


def write_figure_explanations(output_dir):
    """
    Save a text file explaining what each figure does in plain English.

    This is not used by the calculations. It is included to make the workflow
    clearer for the reader and to help with writing figure captions later.
    """
    explanation = """
PLAIN-ENGLISH GUIDE TO THE FIGURES
==================================

Figure 01 - Extracted rows by dataset group
This shows how many rows were available in each processed dataset group.
It gives a quick summary of the size of the data used in the project.

Figure 02 - Machining class distribution
This shows how many machining segments belong to baseline, misalignment,
surface cracks, and tool wear. It helps identify class imbalance.

Figure 03 - Missing values
This shows the percentage of missing feature values in each dataset group.
It supports the explanation of data cleaning and median imputation.

Figure 04 - PCA view
PCA reduces the large number of feature columns to two summary directions.
Each point is one machining segment. Points that form separate groups suggest
that the conditions have different feature patterns.

Feature box plots
Each box plot compares one measurement across the four machining conditions.
The line in the box is the median. The box shows the middle part of the data.
Clear differences between boxes suggest the feature may help identify a fault.

Feature correlation
This shows which measurements change together. A value near 1 means two
measurements generally rise and fall together. A value near 0 means there is
little clear relationship. Correlation does not prove cause.

Feature importance
This shows which measurements the Random Forest model used most. A longer bar
means the model relied more on that feature. Importance does not prove that the
feature caused the machining condition.

Confusion matrix
Rows are the actual machining conditions. Columns are the predicted conditions.
Values on the main diagonal are correct predictions. Values away from the
diagonal are mistakes.

Model accuracy
This compares the percentage of correct test predictions for each dataset
group. Very high accuracy on controlled data should not be treated as a
guarantee of the same result in production.

Machining feature profile
This compares the condition averages using one common standardised scale.

    0        = close to the overall average
    positive = above the overall average
    negative = below the overall average

The numbers are not the original vibration or power units. Standardisation is
used only so measurements with different units can be compared in one heatmap.
""".strip()

    path = output_dir / "figure_explanations.txt"
    path.write_text(explanation, encoding="utf-8")
    return path

def build_parser():
    """Build the command line interface."""
    script_folder = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Create report figures from extracted feature and analysis CSV files."
    )

    parser.add_argument(
        "--features-dir",
        type=Path,
        default=script_folder,
        help=(
            "Folder containing the group feature CSV files. "
            "Default: the folder where this script is saved."
        ),
    )

    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=script_folder / "analysis_outputs",
        help="Folder containing model summary, confusion matrix, and feature importance CSV files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_folder / "figures",
        help="Folder where PNG figures and the manifest will be saved.",
    )

    parser.add_argument(
        "--groups",
        nargs="+",
        default=DEFAULT_GROUPS,
        help="Dataset groups used for the missing-value plot.",
    )

    parser.add_argument(
        "--top-features",
        type=int,
        default=12,
        help="Number of top features used in importance and heatmap figures.",
    )

    parser.add_argument(
        "--boxplot-count",
        type=int,
        default=6,
        help="Number of important feature box plots to create.",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Resolution of saved PNG figures.",
    )

    return parser


def main():
    """Create all available figures and save a manifest."""
    args = build_parser().parse_args()

    paths = ProjectPaths.from_arguments(
        features_dir=args.features_dir,
        analysis_dir=args.analysis_dir,
        output_dir=args.output_dir,
    )
    paths.prepare_output_folder()

    features_dir = paths.features_dir
    analysis_dir = paths.analysis_dir
    output_dir = paths.output_dir

    print(paths.describe())

    manifest = []

    # Load the files that are reused by several plots.
    machining_df = None
    importance_df = None
    model_summary = None

    try:
        machining_df, machining_path = load_group_features(features_dir, "machining")
        print(f"Loaded machining features: {machining_path}")
    except Exception as error:
        print(f"Machining feature file not loaded: {error}")

    importance_path = locate_analysis_file(
        analysis_dir,
        "machining_feature_importance.csv",
    )
    if importance_path is not None:
        importance_df = pd.read_csv(importance_path)
        print(f"Loaded machining importance: {importance_path}")

    model_summary_path = locate_analysis_file(
        analysis_dir,
        "model_summary_by_group.csv",
    )
    if model_summary_path is not None:
        model_summary = pd.read_csv(model_summary_path)
        print(f"Loaded model summary: {model_summary_path}")

    # Figure 1: rows by group
    figure_name = "Figure 01 - Dataset rows by group"
    try:
        if model_summary is None:
            rows = []
            for group in args.groups:
                group_df, _ = load_group_features(features_dir, group)
                rows.append({"group_type": group, "rows": len(group_df)})
            summary_for_plot = pd.DataFrame(rows)
        else:
            summary_for_plot = model_summary

        path = output_dir / "figure_01_dataset_rows_by_group.png"
        plot_dataset_rows(summary_for_plot, path, args.dpi)
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))

    # Figure 2: machining class distribution
    figure_name = "Figure 02 - Machining class distribution"
    try:
        class_count_path = locate_analysis_file(
            analysis_dir,
            "machining_class_counts.csv",
        )

        if class_count_path is not None:
            class_counts = pd.read_csv(class_count_path)
        elif machining_df is not None:
            class_counts = (
                machining_df["condition"]
                .value_counts()
                .rename_axis("condition")
                .reset_index(name="segment_count")
            )
        else:
            raise FileNotFoundError("No machining class count or feature file was found")

        path = output_dir / "figure_02_machining_class_distribution.png"
        plot_machining_class_distribution(class_counts, path, args.dpi)
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))

    # Figure 3: missing values
    figure_name = "Figure 03 - Missing values by group"
    try:
        path = output_dir / "figure_03_missing_values_by_group.png"
        plot_missing_values(features_dir, args.groups, path, args.dpi)
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))

    # Figure 4: PCA
    figure_name = "Figure 04 - Machining PCA"
    try:
        if machining_df is None:
            raise FileNotFoundError("machining_features.csv was not found")
        path = output_dir / "figure_04_machining_pca.png"
        plot_machining_pca(machining_df, path, args.dpi)
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))

    # Figures 5 onwards: feature box plots
    try:
        if machining_df is None:
            raise FileNotFoundError("machining_features.csv was not found")

        selected_boxplot_features = choose_boxplot_features(
            machining_df,
            importance_df,
            args.boxplot_count,
        )

        if not selected_boxplot_features:
            raise ValueError("No suitable box-plot features were found")

        for index, feature in enumerate(selected_boxplot_features, start=5):
            figure_name = f"Figure {index:02d} - Box plot for {feature}"
            try:
                path = output_dir / (
                    f"figure_{index:02d}_boxplot_{safe_filename(feature)}.png"
                )
                plot_feature_boxplot(machining_df, feature, path, args.dpi)
                record_result(manifest, figure_name, "created", path)
            except Exception as error:
                record_result(manifest, figure_name, "skipped", note=str(error))

        next_figure_number = 5 + len(selected_boxplot_features)
    except Exception as error:
        record_result(
            manifest,
            "Figures 05 onwards - Feature box plots",
            "skipped",
            note=str(error),
        )
        selected_boxplot_features = []
        next_figure_number = 5

    # Correlation heatmap
    figure_name = f"Figure {next_figure_number:02d} - Feature correlation"
    try:
        if machining_df is None:
            raise FileNotFoundError("machining_features.csv was not found")
        selected_features = top_available_features(
            machining_df,
            importance_df,
            args.top_features,
        )
        path = output_dir / (
            f"figure_{next_figure_number:02d}_top_feature_correlation.png"
        )
        plot_correlation_heatmap(
            machining_df,
            selected_features,
            path,
            args.dpi,
        )
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))
    next_figure_number += 1

    # Feature importance
    figure_name = f"Figure {next_figure_number:02d} - Feature importance"
    try:
        if importance_df is None:
            raise FileNotFoundError("machining_feature_importance.csv was not found")
        path = output_dir / (
            f"figure_{next_figure_number:02d}_machining_feature_importance.png"
        )
        plot_feature_importance(
            importance_df,
            path,
            args.dpi,
            args.top_features,
        )
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))
    next_figure_number += 1

    # Confusion matrix
    figure_name = f"Figure {next_figure_number:02d} - Confusion matrix"
    try:
        confusion_path = locate_analysis_file(
            analysis_dir,
            "machining_confusion_matrix.csv",
        )
        if confusion_path is None:
            raise FileNotFoundError("machining_confusion_matrix.csv was not found")
        confusion_df = pd.read_csv(confusion_path)
        path = output_dir / (
            f"figure_{next_figure_number:02d}_machining_confusion_matrix.png"
        )
        plot_confusion_matrix(confusion_df, path, args.dpi)
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))
    next_figure_number += 1

    # Accuracy comparison
    figure_name = f"Figure {next_figure_number:02d} - Model accuracy"
    try:
        if model_summary is None:
            raise FileNotFoundError("model_summary_by_group.csv was not found")
        path = output_dir / (
            f"figure_{next_figure_number:02d}_model_accuracy_by_group.png"
        )
        plot_model_accuracy(model_summary, path, args.dpi)
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))
    next_figure_number += 1

    # Feature profile
    figure_name = f"Figure {next_figure_number:02d} - Feature profile"
    try:
        if machining_df is None:
            raise FileNotFoundError("machining_features.csv was not found")
        selected_features = top_available_features(
            machining_df,
            importance_df,
            args.top_features,
        )
        path = output_dir / (
            f"figure_{next_figure_number:02d}_machining_feature_profile.png"
        )
        plot_feature_profile(
            machining_df,
            selected_features,
            path,
            args.dpi,
        )
        record_result(manifest, figure_name, "created", path)
    except Exception as error:
        record_result(manifest, figure_name, "skipped", note=str(error))

    manifest_df = pd.DataFrame(manifest)
    manifest_path = output_dir / "plot_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    # Create two extra files to make the outputs clearer for the reader.
    # These files do not affect the analysis; they are documentation.
    all_feature_names = []
    if machining_df is not None:
        all_feature_names.extend(numerical_feature_columns(machining_df))
    if importance_df is not None and "feature" in importance_df.columns:
        all_feature_names.extend(importance_df["feature"].dropna().astype(str).tolist())

    feature_guide_path = write_feature_name_guide(
        all_feature_names,
        output_dir,
    )
    explanation_path = write_figure_explanations(output_dir)

    created_count = int((manifest_df["status"] == "created").sum())
    skipped_count = int((manifest_df["status"] == "skipped").sum())

    print()
    print("Plot creation finished.")
    print(f"Figures created: {created_count}")
    print(f"Figures skipped: {skipped_count}")
    print(f"Manifest saved: {manifest_path}")
    print(f"Feature-name guide saved: {feature_guide_path}")
    print(f"Figure explanations saved: {explanation_path}")

    if skipped_count:
        print(
            "Open plot_manifest.csv to see why any figures were skipped. "
            "Usually this means a required CSV file was not found."
        )


if __name__ == "__main__":
    main()
