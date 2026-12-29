
import unittest
import numpy as np

from sciml_engine.data_pipeline import prepare_training_data


class TestDataPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = prepare_training_data()

    def test_dataset_names(self):
        expected = {
            "collocation",
            "initial",
            "boundary",
            "sensors"
        }

        self.assertEqual(set(self.data.keys()), expected)

    def test_dataset_shapes(self):
        self.assertEqual(self.data["collocation"].shape, (1500, 4))
        self.assertEqual(self.data["initial"].shape, (200, 4))
        self.assertEqual(self.data["boundary"].shape, (200, 4))
        self.assertEqual(self.data["sensors"].shape, (80, 4))

    def test_coordinate_ranges(self):
        for points in self.data.values():
            self.assertTrue(np.all(points >= 0))
            self.assertTrue(np.all(points <= 1))

    def test_initial_time_condition(self):
        initial_points = self.data["initial"]

        self.assertTrue(
            np.all(initial_points[:, 3] == 0)
        )

    def test_boundary_conditions(self):
        boundary = self.data["boundary"]

        is_boundary = (
            np.isclose(boundary[:, 0], 0) |
            np.isclose(boundary[:, 0], 1) |
            np.isclose(boundary[:, 1], 0) |
            np.isclose(boundary[:, 1], 1) |
            np.isclose(boundary[:, 2], 0) |
            np.isclose(boundary[:, 2], 1)
        )

        self.assertTrue(np.all(is_boundary))


if __name__ == "__main__":
    unittest.main(verbosity=2)
