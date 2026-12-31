
import numpy as np


def analyse_dataset(points, dataset_name):

    points = np.asarray(points)

    feature_names = ["X", "Y", "Z", "Time"]

    print(f"\n--- {dataset_name.upper()} ANALYSIS ---")

    for index, feature in enumerate(feature_names):

        values = points[:, index]

        print(f"\nFeature: {feature}")
        print(f"Mean: {np.mean(values):.4f}")
        print(f"Standard Deviation: {np.std(values):.4f}")
        print(f"Minimum: {np.min(values):.4f}")
        print(f"Maximum: {np.max(values):.4f}")


def analyse_all_datasets(training_data):

    print("\n========== AEROTWIN DATA ANALYSIS ==========")

    for name, points in training_data.items():
        analyse_dataset(points, name)

    print("\n========== ANALYSIS COMPLETED ==========")


if __name__ == "__main__":

    from sciml_engine.data_pipeline import prepare_training_data

    data = prepare_training_data()
    analyse_all_datasets(data)
