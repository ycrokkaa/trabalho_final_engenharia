"""Leakage-safe historical features for IMDb people."""

from __future__ import annotations

from bisect import bisect_left

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


OPTIONAL_TEXT_FEATURES = ("countries", "languages", "directors", "writers", "cast")
UNAVAILABLE_CATEGORY_TOKEN = "__unavailable__"


def normalize_optional_features(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize optional text features and mark unavailable categories."""
    normalized = data.copy()
    for column in OPTIONAL_TEXT_FEATURES:
        if column in normalized.columns:
            normalized[column] = normalized[column].fillna("").astype(str)
    for column in ("countries", "languages"):
        if column in normalized.columns:
            missing = normalized[column].str.strip().eq("")
            normalized.loc[missing, column] = UNAVAILABLE_CATEGORY_TOKEN
    return normalized


class HistoricalPersonFeatures(BaseEstimator, TransformerMixin):
    """Encode people using ratings from strictly earlier title years only."""

    def __init__(
        self,
        role_columns: tuple[str, ...] = ("directors", "writers", "cast"),
        default_rating: float = 5.5,
        smoothing: float = 10.0,
    ) -> None:
        self.role_columns = role_columns
        self.default_rating = default_rating
        self.smoothing = smoothing

    @staticmethod
    def _parse_ids(value: object) -> list[str]:
        if pd.isna(value):
            return []
        return sorted(
            {
                person_id.strip()
                for person_id in str(value).split(",")
                if person_id.strip() and person_id.strip() != "\\N"
            }
        )

    @staticmethod
    def _cumulative_history(
        years: np.ndarray, sums: np.ndarray, counts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        order = np.argsort(years)
        years = years[order]
        sums = sums[order]
        counts = counts[order]
        return years, np.cumsum(sums), np.cumsum(counts)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> HistoricalPersonFeatures:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HistoricalPersonFeatures requires a pandas DataFrame.")
        missing = {"startYear", *self.role_columns} - set(X.columns)
        if missing:
            raise ValueError(
                f"Historical person features are missing columns: {', '.join(sorted(missing))}"
            )

        years = pd.to_numeric(X["startYear"], errors="raise").to_numpy(dtype=int)
        targets = np.asarray(y, dtype=float)
        if len(years) != len(targets):
            raise ValueError("The number of targets must match the input rows.")
        if not np.isfinite(targets).all():
            raise ValueError("Historical person features require finite targets.")

        global_frame = pd.DataFrame({"year": years, "rating": targets})
        global_by_year = global_frame.groupby("year")["rating"].agg(["sum", "count"])
        self._global_history_ = self._cumulative_history(
            global_by_year.index.to_numpy(dtype=int),
            global_by_year["sum"].to_numpy(dtype=float),
            global_by_year["count"].to_numpy(dtype=float),
        )

        self._person_history_ = {}
        for column in self.role_columns:
            person_rows = []
            for row_year, value, target in zip(
                years, X[column].to_numpy(), targets, strict=True
            ):
                person_rows.extend(
                    (person_id, row_year, target)
                    for person_id in self._parse_ids(value)
                )

            if not person_rows:
                self._person_history_[column] = {}
                continue

            people = pd.DataFrame(
                person_rows, columns=["person_id", "year", "rating"]
            )
            yearly = (
                people.groupby(["person_id", "year"])["rating"]
                .agg(["sum", "count"])
                .reset_index()
                .sort_values(["person_id", "year"])
            )
            histories = {}
            for person_id, rows in yearly.groupby("person_id", sort=False):
                histories[person_id] = self._cumulative_history(
                    rows["year"].to_numpy(dtype=int),
                    rows["sum"].to_numpy(dtype=float),
                    rows["count"].to_numpy(dtype=float),
                )
            self._person_history_[column] = histories
        return self

    def _global_mean_before(self, year: int) -> float:
        years, sums, counts = self._global_history_
        index = bisect_left(years, year) - 1
        if index < 0:
            return self.default_rating
        return float(sums[index] / counts[index])

    @staticmethod
    def _person_totals_before(
        history: tuple[np.ndarray, np.ndarray, np.ndarray] | None, year: int
    ) -> tuple[float, float]:
        if history is None:
            return 0.0, 0.0
        years, sums, counts = history
        index = bisect_left(years, year) - 1
        if index < 0:
            return 0.0, 0.0
        return float(sums[index]), float(counts[index])

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, ["_global_history_", "_person_history_"])
        if not isinstance(X, pd.DataFrame):
            raise TypeError("HistoricalPersonFeatures requires a pandas DataFrame.")

        years = pd.to_numeric(X["startYear"], errors="raise").to_numpy(dtype=int)
        output = np.empty((len(X), len(self.role_columns) * 2), dtype=float)
        for row_index, (year, row) in enumerate(zip(years, X.to_dict("records"), strict=True)):
            global_mean = self._global_mean_before(year)
            for role_index, column in enumerate(self.role_columns):
                ids = self._parse_ids(row[column])
                histories = self._person_history_[column]
                estimates = []
                known_count = 0
                for person_id in ids:
                    total, count = self._person_totals_before(
                        histories.get(person_id), year
                    )
                    if count:
                        known_count += 1
                    denominator = count + self.smoothing
                    estimate = (
                        (total + global_mean * self.smoothing) / denominator
                        if denominator
                        else global_mean
                    )
                    estimates.append(estimate)
                output[row_index, role_index * 2] = (
                    float(np.mean(estimates)) if estimates else global_mean
                )
                output[row_index, role_index * 2 + 1] = known_count
        return output

    def fit_transform(
        self, X: pd.DataFrame, y: np.ndarray, **fit_params: object
    ) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def get_feature_names_out(
        self, input_features: list[str] | None = None
    ) -> np.ndarray:
        names = []
        for column in self.role_columns:
            names.extend((f"{column}_historical_rating", f"{column}_known_count"))
        return np.asarray(names, dtype=object)
