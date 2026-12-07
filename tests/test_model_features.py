import unittest

import numpy as np
import pandas as pd

from scripts.model_features import HistoricalPersonFeatures


class HistoricalPersonFeaturesTests(unittest.TestCase):
    def test_person_ratings_use_only_strictly_earlier_title_years(self):
        features = pd.DataFrame(
            {
                "startYear": [2000, 2001, 2001, 2002],
                "directors": ["nm1", "nm1", "nm1", "nm1"],
                "writers": ["", "", "", ""],
                "cast": ["nm2", "nm2", "nm2", "nm2"],
            }
        )
        ratings = np.array([2.0, 10.0, 1.0, 9.0])
        encoder = HistoricalPersonFeatures(smoothing=0)

        encoded = encoder.fit_transform(features, ratings)
        changed_future_ratings = ratings.copy()
        changed_future_ratings[1:] = [1.0, 10.0, 1.0]
        changed = HistoricalPersonFeatures(smoothing=0).fit_transform(
            features, changed_future_ratings
        )

        self.assertEqual(encoded[1, 0], 2.0)
        self.assertEqual(encoded[2, 0], 2.0)
        np.testing.assert_array_equal(encoded[1], changed[1])
        self.assertEqual(encoded[3, 0], 13.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
