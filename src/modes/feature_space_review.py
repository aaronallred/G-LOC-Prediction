from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib_venn import venn2, venn3
from upsetplot import from_contents, UpSet

from src.experiment_utils import get_hyperparameters_from_json
from src.models.model_factory import ModelFactory


def run_feature_space_review(
        config: dict,
        model_factory: ModelFactory
) -> None:
    """Analyze selected feature overlap across classifiers with Venn or UpSet plots."""
    review_config = config["feature_space_review"]
    model_type = review_config["model_type"]
    models = [model_factory.create_model(name) for name in review_config["models"]]
    if not models:
        raise ValueError("feature_space_review.models must be a non-empty list when enabled.")

    median_hyperparameters_folder = Path(review_config["median_hyperparameters_folder"])
    features_dict = {
        model.name: set(
            get_hyperparameters_from_json(median_hyperparameters_folder, model_type, model.name)[1]
        )
        for model in models
    }

    shared_features = set.intersection(*features_dict.values())
    print(f"\nShared features across all ({len(shared_features)}):")
    for feat in sorted(shared_features):
        print(f"  - {feat}")

    for classifier, features in features_dict.items():
        unique = features - shared_features
        print(f"\nFeatures unique to {classifier} ({len(unique)}):")
        for feat in sorted(unique):
            print(f"  - {feat}")

    names = [model.name for model in models]
    if len(names) in (2, 3):
        plt.figure(figsize=(6, 5))
        (venn2 if len(names) == 2 else venn3)([features_dict[n] for n in names], set_labels=tuple(names))
        plt.title(f"Feature Overlap: {' vs '.join(names)}")
        plt.show()
    elif len(names) >= 4:
        UpSet(from_contents(features_dict)).plot()
        plt.title("Feature Overlap Across Classifiers")
        plt.show()
