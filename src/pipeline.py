"""Logique de préparation des données (fonction pure + étapes fichiers)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

from src.schema import COLONNES_NUMERIQUES, schema

RACINE = Path(__file__).resolve().parents[1]
RAW = RACINE / "data" / "raw" / "clients.csv"
STAGING = RACINE / "data" / "staging"
CLEAN = RACINE / "data" / "clean" / "clients_clean.csv"

CATEGORIELLES = ["contrat", "forfait", "region"]


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Doublons -> négatifs en manquants -> imputation (médiane / mode)."""
    df = df.copy()
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="client_id", keep="first")
    df = df.dropna(subset=["client_id", "churn"])

    for col in COLONNES_NUMERIQUES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] < 0, col] = np.nan
        df[col] = df[col].fillna(df[col].median())

    for col in CATEGORIELLES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    return df.reset_index(drop=True)


def etape_extraire(source: Path = RAW) -> str:
    STAGING.mkdir(parents=True, exist_ok=True)
    cible = STAGING / "clients_extrait.csv"
    pd.read_csv(source).to_csv(cible, index=False)
    return str(cible)


def etape_nettoyer(chemin_entree: str) -> str:
    cible = STAGING / "clients_nettoye.csv"
    nettoyer(pd.read_csv(chemin_entree)).to_csv(cible, index=False)
    return str(cible)


def etape_valider(chemin_entree: str) -> str:
    df = pd.read_csv(chemin_entree)
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        raise ValueError(
            f"Contrat de données violé ({len(err.failure_cases)} cas) :\n"
            f"{err.failure_cases[['column', 'check', 'failure_case']].head(20)}"
        ) from err
    return chemin_entree


def etape_publier(chemin_entree: str) -> str:
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    pd.read_csv(chemin_entree).to_csv(CLEAN, index=False)
    return str(CLEAN)


def preparer() -> str:
    """Enchaîne les 4 étapes (utilisé par dvc repro)."""
    return etape_publier(etape_valider(etape_nettoyer(etape_extraire())))


if __name__ == "__main__":
    print("Publié :", preparer())
