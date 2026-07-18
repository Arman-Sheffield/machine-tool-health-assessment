"""
Simple tests for the project code.

These tests do not need the large MATLAB `.mat` files. They use small examples
to check that the helper functions behave as expected.
"""

from pathlib import Path
import numpy as np

from extract_all_features import calculate_features, camel_to_snake, get_condition_from_filename, build_parser
from analyse_features import select_model_inputs
import pandas as pd


def test_camel_to_snake():
    assert camel_to_snake("SurfaceCracks") == "surface_cracks"
    assert camel_to_snake("ToolWear") == "tool_wear"


def test_get_condition_from_filename():
    assert get_condition_from_filename(Path("Segmented_Machining_ToolWear.mat")) == "tool_wear"
    assert get_condition_from_filename(Path("Segmented_Machining_SurfaceCracks.mat")) == "surface_cracks"


def test_calculate_features_known_signal():
    signal = np.array([1, 2, 3, 4], dtype=float)
    features = calculate_features(signal)

    assert features["mean"] == 2.5
    assert features["min"] == 1
    assert features["max"] == 4
    assert features["sample_count"] == 4


def test_calculate_features_empty_signal():
    signal = np.array([np.nan, np.nan])
    features = calculate_features(signal)

    assert features["sample_count"] == 0
    assert np.isnan(features["mean"])


def test_command_line_parser_groups():
    parser = build_parser()
    args = parser.parse_args(["--groups", "machining", "spindle12000"])

    assert args.groups == ["machining", "spindle12000"]


def test_select_model_inputs_removes_metadata():
    dataframe = pd.DataFrame(
        {
            "group_type": ["machining", "machining"],
            "condition": ["baseline", "tool_wear"],
            "source_file": ["a.mat", "b.mat"],
            "main_group": ["a", "b"],
            "segment_index": [0, 1],
            "PowerWatts_mean": [1.0, 2.0],
            "SpindleX_rms": [0.1, 0.2],
        }
    )

    features, labels, feature_columns = select_model_inputs(dataframe)

    assert feature_columns == ["PowerWatts_mean", "SpindleX_rms"]
    assert list(labels) == ["baseline", "tool_wear"]
    assert features.shape == (2, 2)



from create_plots import split_feature_name, friendly_feature_label


def test_split_feature_name():
    sensor, measurement = split_feature_name("PlateLFAccX_peak_to_peak")

    assert sensor == "PlateLFAccX"
    assert measurement == "peak_to_peak"


def test_friendly_feature_label():
    label = friendly_feature_label("PlateLFAccX_rms", include_sensor=True)

    assert label == "X-direction plate vibration - Overall signal strength"
