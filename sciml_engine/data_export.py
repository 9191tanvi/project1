
import csv
from pathlib import Path
import numpy as np


def export_dataset(points, dataset_name, output_dir="data/generated"):

    points = np.asarray(points)

    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("Dataset must contain four features: x, y, z and time.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / f"{dataset_name}.csv"

    headers = ["X", "Y", "Z", "Time"]

    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(points)

    print(f"{dataset_name} exported successfully: {file_path}")


def export_all_datasets(training_data):

    print("\n========== AEROTWIN DATA EXPORT ==========")

    for name, points in training_data.items():
        export_dataset(points, name)

    print("\nAll datasets exported successfully!")


if __name__ == "__main__":

    from sciml_engine.data_pipeline import prepare_training_data

    data = prepare_training_data()
    export_all_datasets(data)
