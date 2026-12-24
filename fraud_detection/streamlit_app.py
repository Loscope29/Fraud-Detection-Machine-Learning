from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

from fraud_detection.feature_schema import FEATURE_COLUMNS, validate_feature_frame

MAX_API_BATCH_SIZE = 1000
API_URL = os.environ.get("FRAUD_API_URL", "http://127.0.0.1:8000").rstrip("/")
ASSET_DIRECTORY = Path(__file__).parent / "assets"


def _apply_styles() -> None:
    css = "\n".join(
        (ASSET_DIRECTORY / name).read_text(encoding="utf-8")
        for name in ("tokens.css", "base.css", "app.css")
    )
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _api_health() -> tuple[bool, str]:
    try:
        response = httpx.get(f"{API_URL}/health", timeout=2.0)
        response.raise_for_status()
    except httpx.HTTPError as error:
        return False, str(error)

    if response.json().get("status") != "ok":
        return False, "L’API répond, mais le modèle n’est pas prêt."
    return True, ""


def _score_features(features: pd.DataFrame) -> pd.DataFrame:
    prediction_rows: list[dict[str, float | bool]] = []
    with httpx.Client(base_url=API_URL, timeout=90.0) as client:
        for start in range(0, len(features), MAX_API_BATCH_SIZE):
            batch = features.iloc[start : start + MAX_API_BATCH_SIZE]
            response = client.post(
                "/predict",
                json={"transactions": batch.to_dict(orient="records")},
            )
            response.raise_for_status()
            payload = response.json()
            batch_predictions = payload.get("predictions")
            if not isinstance(batch_predictions, list) or len(batch_predictions) != len(batch):
                raise ValueError("La reponse de l’API ne correspond pas au lot envoye.")
            prediction_rows.extend(batch_predictions)

    return pd.DataFrame(prediction_rows)


def _show_results(features: pd.DataFrame, predictions: pd.DataFrame) -> None:
    scored = features.copy()
    scored.insert(0, "Transaction", range(1, len(features) + 1))
    scored["Probabilité"] = predictions["fraud_probability"].to_numpy()
    scored["Décision"] = predictions["is_fraud"].map(
        {True: "À examiner", False: "Sous le seuil"}
    )
    scored["Montant"] = features["Amount"].to_numpy()

    flagged_count = int(predictions["is_fraud"].sum())
    with st.container():
        total_column, flagged_column, share_column = st.columns(3)
        total_column.metric("Transactions analysées", f"{len(scored):,}".replace(",", " "))
        flagged_column.metric("Alertes à examiner", f"{flagged_count:,}".replace(",", " "))
        share_column.metric(
            "Part du lot signalée",
            f"{flagged_count / len(scored):.1%}",
        )

    threshold = float(predictions["decision_threshold"].iloc[0])
    st.caption(f"Seuil de décision appliqué : {threshold:.2%}")
    filter_alerts = st.checkbox("Afficher uniquement les alertes")
    review = scored.sort_values("Probabilité", ascending=False)
    if filter_alerts:
        review = review.loc[review["Décision"].eq("À examiner")]
        if review.empty:
            st.info("Aucune transaction ne dépasse le seuil dans ce lot.")

    st.dataframe(
        review[["Transaction", "Montant", "Probabilité", "Décision"]],
        hide_index=True,
        width="stretch",
        height=440,
        column_config={
            "Transaction": st.column_config.NumberColumn(format="%d"),
            "Montant": st.column_config.NumberColumn(format="%.2f"),
            "Probabilité": st.column_config.NumberColumn(format="percent"),
        },
    )

    download = scored.drop(columns=["Transaction", "Probabilité", "Décision", "Montant"])
    download["fraud_probability"] = predictions["fraud_probability"].to_numpy()
    download["decision_threshold"] = predictions["decision_threshold"].to_numpy()
    download["is_fraud"] = predictions["is_fraud"].to_numpy()
    st.download_button(
        "Télécharger le CSV scoré",
        data=download.to_csv(index=False).encode("utf-8"),
        file_name="transactions_scorees.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="Revue des transactions · Fraud Detection",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _apply_styles()

    api_ready, api_error = _api_health()
    api_label = "API prête" if api_ready else "API indisponible"
    st.markdown(
        (
            '<header class="workbench-topbar">'
            '<a class="workbench-brand" href="/" aria-label="Fraud Detection, accueil">'
            "<span>Fraud Detection</span></a>"
            f'<span class="api-state" role="status">{api_label}</span>'
            "</header>"
        ),
        unsafe_allow_html=True,
    )

    st.title("Revue des transactions")
    st.markdown(
        '<p class="page-lead">Importez un lot pour examiner les scores de risque '
        "et récupérer les décisions du modèle.</p>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Fichier CSV",
        type=["csv"],
        help="Le fichier doit contenir V1 à V28 et Amount, sans cible ni index.",
    )
    if not api_ready:
        st.error(
            f"Connexion impossible à {API_URL}. Démarrez le service API. Détail : {api_error}"
        )
    if uploaded_file is None:
        st.info("Sélectionnez un CSV de transactions pour commencer la revue.")
        return

    file_bytes = uploaded_file.getvalue()
    file_signature = sha256(file_bytes).hexdigest()
    if st.session_state.get("file_signature") != file_signature:
        st.session_state["file_signature"] = file_signature
        st.session_state.pop("scored_features", None)
        st.session_state.pop("scored_predictions", None)

    try:
        input_frame = pd.read_csv(BytesIO(file_bytes))
        features = validate_feature_frame(input_frame)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, TypeError, ValueError) as error:
        st.error(f"CSV invalide : {error}")
        return

    st.caption(
        f"{len(features):,} lignes · {len(FEATURE_COLUMNS)} variables requises".replace(",", " ")
    )
    if st.button("Scorer le fichier", type="primary", disabled=not api_ready):
        try:
            with st.spinner("Scoring en cours…"):
                predictions = _score_features(features)
        except httpx.HTTPStatusError as error:
            st.error(f"L’API a refusé le lot : HTTP {error.response.status_code}.")
        except httpx.RequestError as error:
            st.error(f"Erreur de connexion à l’API : {error}")
        except ValueError as error:
            st.error(f"Impossible d’interpréter la réponse de l’API : {error}")
        else:
            st.session_state["scored_features"] = features
            st.session_state["scored_predictions"] = predictions

    scored_features = st.session_state.get("scored_features")
    scored_predictions = st.session_state.get("scored_predictions")
    if scored_features is not None and scored_predictions is not None:
        _show_results(scored_features, scored_predictions)


if __name__ == "__main__":
    main()
