from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = tuple([f"V{i}" for i in range(1, 29)] + ["Amount"])


def validate_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Les variables d'entree doivent etre fournies dans un DataFrame.")
    if frame.empty:
        raise ValueError("Au moins une transaction est requise.")
    if not frame.columns.is_unique:
        raise ValueError("Les noms de colonnes doivent etre uniques.")

    missing_columns = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    unexpected_columns = sorted(set(frame.columns) - set(FEATURE_COLUMNS))
    if missing_columns or unexpected_columns:
        raise ValueError(
            f"Schema invalide. Colonnes manquantes: {missing_columns}; "
            f"colonnes inattendues: {unexpected_columns}."
        )

    for column in FEATURE_COLUMNS:
        if pd.api.types.is_bool_dtype(frame[column].dtype):
            raise ValueError(f"La variable {column} doit etre numerique, pas booleenne.")

    try:
        numeric_frame = frame.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Toutes les variables doivent etre numeriques.") from error

    values = numeric_frame.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Les variables ne doivent contenir ni valeurs manquantes ni infinies.")

    return numeric_frame.astype(np.float64)
