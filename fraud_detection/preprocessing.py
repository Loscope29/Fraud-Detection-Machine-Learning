from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler
from sklearn.utils.validation import check_is_fitted

from fraud_detection.feature_schema import FEATURE_COLUMNS, validate_feature_frame


class FraudPreprocessor(TransformerMixin, BaseEstimator):
    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FraudPreprocessor:
        features = validate_feature_frame(X)
        first_quartile, third_quartile = features["Amount"].quantile([0.25, 0.75])
        interquartile_range = third_quartile - first_quartile
        self.amount_lower_bound_ = float(first_quartile - 1.5 * interquartile_range)
        self.amount_upper_bound_ = float(third_quartile + 1.5 * interquartile_range)
        if not np.isfinite([self.amount_lower_bound_, self.amount_upper_bound_]).all():
            raise ValueError("Les bornes IQR d'Amount ne sont pas finies.")
        if self.amount_lower_bound_ > self.amount_upper_bound_:
            raise ValueError("Les bornes IQR d'Amount sont incoherentes.")

        clipped_features = self._clip_amount(features)
        self.scaler_ = RobustScaler()
        self.scaler_.fit(clipped_features)
        self.feature_names_in_ = np.asarray(FEATURE_COLUMNS, dtype=object)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(
            self,
            attributes=["amount_lower_bound_", "amount_upper_bound_", "scaler_"],
        )
        features = validate_feature_frame(X)
        clipped_features = self._clip_amount(features)
        transformed = self.scaler_.transform(clipped_features)
        return pd.DataFrame(
            transformed,
            columns=FEATURE_COLUMNS,
            index=features.index,
        )

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        check_is_fitted(self, attributes=["feature_names_in_"])
        if input_features is not None and tuple(input_features) != FEATURE_COLUMNS:
            raise ValueError("Les noms de variables ne correspondent pas au schema attendu.")
        return self.feature_names_in_.copy()

    def _clip_amount(self, features: pd.DataFrame) -> pd.DataFrame:
        clipped = features.copy()
        clipped["Amount"] = clipped["Amount"].clip(
            lower=self.amount_lower_bound_,
            upper=self.amount_upper_bound_,
        )
        return clipped
