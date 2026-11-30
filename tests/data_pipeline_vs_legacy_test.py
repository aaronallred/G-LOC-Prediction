import pytest

from src.models.model_factory import ModelFactory


@pytest.mark.parametrize(
    "model_name, expected_hyperparameters",
    [
        (
            "LogReg",
            {
                "baseline_window": 5,
                "window_size": 12.5,
                "stride": 0.25,
                "feature_reduction_type": "lasso",
                "baseline_methods_to_use": ["v0", "v1", "v2", "v5", "v6", "v7", "v8"],
                "imbalance_type": "none",
            },
        ),
        (
            "RF",
            {
                "baseline_window": 18.75,
                "window_size": 7.5,
                "stride": 0.25,
                "feature_reduction_type": "none",
                "baseline_methods_to_use": ["v0", "v1", "v2", "v5", "v6", "v7", "v8"],
                "imbalance_type": "none",
            },
        ),
        (
            "LDA",
            {
                "baseline_window": 46.25,
                "window_size": 15,
                "stride": 0.25,
                "feature_reduction_type": "lasso",
                "baseline_methods_to_use": ["v0", "v1", "v2"],
                "imbalance_type": "none",
            },
        ),
        (
            "SVM",
            {
                "baseline_window": 32.5,
                "window_size": 15,
                "stride": 0.25,
                "feature_reduction_type": "ridge",
                "baseline_methods_to_use": ["v0", "v1", "v2"],
                "imbalance_type": "none",
            },
        ),
        (
            "EGB",
            {
                "baseline_window": 46.25,
                "window_size": 12.5,
                "stride": 0.25,
                "feature_reduction_type": "lasso",
                "baseline_methods_to_use": ["v0", "v1", "v2", "v5", "v6", "v7", "v8"],
                "imbalance_type": "none",
            },
        ),
        (
            "KNN",
            {
                "baseline_window": 32.5,
                "window_size": 15,
                "stride": 0.25,
                "feature_reduction_type": "performance",
                "baseline_methods_to_use": ["v0", "v1", "v2"],
                "imbalance_type": "ros",
            },
        ),
    ],
)
def test_traditional_models_expose_legacy_hyperparameters(model_name, expected_hyperparameters):
    model = ModelFactory.create_model(model_name)
    assert model.data_pipeline_hyperparameters == expected_hyperparameters
