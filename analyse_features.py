"""
analyse_features.py

This script is used after extract_all_features.py has created all_features.csv.

It trains a Random Forest classifier for each dataset group and saves simple
analysis outputs such as classification metrics, confusion matrices, and
feature-importance tables.

The script has a command line interface, so the user can choose the feature file,
output folder, and dataset groups without editing the Python code.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_GROUPS = ["linear", "machining", "spindle5000", "spindle12000"]
METADATA_COLUMNS = {"group_type", "condition", "source_file", "main_group", "segment_index"}


def select_model_inputs(dataframe):
    """
    Separate numerical feature columns from the condition labels.

    Metadata columns are not used as model inputs because they describe where the
    row came from rather than the signal behaviour itself.
    """
    numeric_columns = dataframe.select_dtypes(include=[np.number]).columns.tolist()
    feature_columns = [column for column in numeric_columns if column not in METADATA_COLUMNS]
    feature_columns = [column for column in feature_columns if dataframe[column].notna().sum() > 0]

    features = dataframe[feature_columns]
    labels = dataframe["condition"]

    return features, labels, feature_columns


def analyse_group(group_name, group_dataframe, output_dir):
    """
    Train and test one Random Forest model for one dataset group.
    """
    features, labels, feature_columns = select_model_inputs(group_dataframe)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.30,
        random_state=42,
        stratify=labels,
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    report_dataframe = pd.DataFrame(report).T.reset_index().rename(columns={"index": "class_or_average"})
    report_dataframe.insert(0, "group_type", group_name)
    report_dataframe.insert(1, "holdout_accuracy", accuracy)

    labels_sorted = sorted(labels.unique())
    matrix = confusion_matrix(y_test, predictions, labels=labels_sorted)
    confusion_dataframe = pd.DataFrame(matrix, index=labels_sorted, columns=labels_sorted)
    confusion_dataframe.index.name = "actual_condition"
    confusion_dataframe.columns.name = "predicted_condition"

    classifier = model.named_steps["classifier"]
    importance_dataframe = pd.DataFrame(
        {
            "group_type": group_name,
            "feature": feature_columns,
            "importance": classifier.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    report_dataframe.to_csv(output_dir / f"{group_name}_classification_metrics.csv", index=False)
    confusion_dataframe.to_csv(output_dir / f"{group_name}_confusion_matrix.csv")
    importance_dataframe.to_csv(output_dir / f"{group_name}_feature_importance.csv", index=False)

    return {
        "group_type": group_name,
        "rows": len(group_dataframe),
        "n_classes": labels.nunique(),
        "n_features": len(feature_columns),
        "holdout_accuracy": accuracy,
    }, report_dataframe, importance_dataframe


def run_analysis(features_file, output_dir, groups):
    """
    Run the analysis for the selected dataset groups.
    """
    features_file = Path(features_file).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using feature file: {features_file}")
    print(f"Using output folder: {output_dir}")

    if not features_file.exists():
        raise FileNotFoundError(f"Feature file was not found: {features_file}")

    all_features = pd.read_csv(features_file)

    summaries = []
    all_reports = []
    all_importances = []

    for group_name in groups:
        group_dataframe = all_features[all_features["group_type"] == group_name].copy()

        if group_dataframe.empty:
            print(f"Skipping {group_name}: no rows found in all_features.csv")
            continue

        print(f"Analysing {group_name}")
        summary, report_dataframe, importance_dataframe = analyse_group(group_name, group_dataframe, output_dir)
        summaries.append(summary)
        all_reports.append(report_dataframe)
        all_importances.append(importance_dataframe)

    if summaries:
        pd.DataFrame(summaries).to_csv(output_dir / "model_summary_by_group.csv", index=False)
        pd.concat(all_reports, ignore_index=True).to_csv(output_dir / "all_classification_metrics.csv", index=False)
        pd.concat(all_importances, ignore_index=True).to_csv(output_dir / "all_feature_importance.csv", index=False)

    print("Analysis complete.")
    print(f"Saved outputs in: {output_dir}")


def build_parser():
    """
    Build the command line interface.
    """
    parser = argparse.ArgumentParser(
        description="Train Random Forest models using extracted machine-tool health features."
    )

    parser.add_argument(
        "--features-file",
        type=Path,
        default=Path(__file__).resolve().parent / "all_features.csv",
        help="Path to all_features.csv. Default: all_features.csv next to this script.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "analysis_outputs",
        help="Folder where analysis outputs will be saved.",
    )

    parser.add_argument(
        "--groups",
        nargs="+",
        default=DEFAULT_GROUPS,
        help="Dataset groups to analyse. Example: --groups machining",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    run_analysis(
        features_file=args.features_file,
        output_dir=args.output_dir,
        groups=args.groups,
    )


if __name__ == "__main__":
    main()
