import numpy as np
import pandas as pd
import pytest

from fraud_detection.feature_schema import FEATURE_COLUMNS, validate_feature_frame
from fraud_detection.preprocessing import FraudPreprocessor


def feature_frame(row_count: int = 4) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            column: np.arange(row_count, dtype=float)
            for column in FEATURE_COLUMNS
        }
    )
    frame["Amount"] = np.arange(1, row_count + 1, dtype=float)
    return frame


def test_feature_schema_accepts_reordered_columns_and_returns_canonical_order():
    frame = feature_frame().loc[:, list(reversed(FEATURE_COLUMNS))]

    validated = validate_feature_frame(frame)

    assert tuple(validated.columns) == FEATURE_COLUMNS
    assert validated.dtypes.eq(np.dtype("float64")).all()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda frame: frame.drop(columns="V1"),
        lambda frame: frame.assign(unexpected=1.0),
        lambda frame: frame.assign(V1=np.inf),
    ],
)
def test_feature_schema_rejects_invalid_input(mutate):
    with pytest.raises(ValueError):
        validate_feature_frame(mutate(feature_frame()))


def test_preprocessor_fits_amount_bounds_on_training_data_only():
    train = feature_frame()
    validation = feature_frame(1)
    validation["Amount"] = 1_000_000

    preprocessor = FraudPreprocessor().fit(train)
    transformed = preprocessor.transform(validation)
    clipped_validation = validation.copy()
    clipped_validation["Amount"] = clipped_validation["Amount"].clip(
        preprocessor.amount_lower_bound_,
        preprocessor.amount_upper_bound_,
    )

    assert preprocessor.amount_lower_bound_ <= preprocessor.amount_upper_bound_
    assert transformed.loc[0, "Amount"] == pytest.approx(
        preprocessor.scaler_.transform(clipped_validation)[0, -1]
    )
