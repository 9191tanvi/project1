
import numpy as np


def generate_data_report(training_data):

    print("\n========== AEROTWIN DATA REPORT ==========")

    for name, points in training_data.items():

        print(f"\nDataset: {name.upper()}")
        print(f"Number of points: {len(points)}")
        print(f"Number of features: {points.shape[1]}")

        print(f"Minimum value: {np.min(points):.4f}")
        print(f"Maximum value: {np.max(points):.4f}")

        feature_names = ["X", "Y", "Z", "Time"]

        print("Feature-wise mean values:")

        for index, feature in enumerate(feature_names):
            mean_value = np.mean(points[:, index])
            print(f"{feature}: {mean_value:.4f}")

    print("\n========== REPORT COMPLETED ==========")


if __name__ == "__main__":
    from sciml_engine.data_pipeline import prepare_training_data

    data = prepare_training_data()
    generate_data_report(data)
