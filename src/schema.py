"""Contrat de données (Pandera) pour les clients propres."""
from pandera.pandas import Check, Column, DataFrameSchema

# --- À ADAPTER si besoin : vérifiez avec  df[col].value_counts() ---
CONTRATS = ["Mensuel", "Annuel", "Biennal"]
FORFAITS = ["Prepaye", "Postpaye", "Pro"]
REGIONS = ["Nord", "Sud", "Centre", "Oriental"]

# Colonnes numériques (hors identifiant et cible) : doivent être >= 0
COLONNES_NUMERIQUES = [
    "anciennete_mois",
    "charges_mensuelles",
    "data_go_mois",
    "nb_appels_service_client",
]

schema = DataFrameSchema(
    columns={
        "client_id": Column(str, unique=True, nullable=False),
        "contrat": Column(str, Check.isin(CONTRATS), nullable=False),
        "forfait": Column(str, Check.isin(FORFAITS), nullable=False),
        "region": Column(str, Check.isin(REGIONS), nullable=False),
        **{
            col: Column(float, Check.ge(0), nullable=False, coerce=True)
            for col in COLONNES_NUMERIQUES
        },
        "churn": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
    },
    strict=True,  # aucune colonne en trop
)
