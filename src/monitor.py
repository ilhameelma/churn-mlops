"""TP7 : surveillance du modèle (dérive, performance, décision, réentraînement)."""
import json

import mlflow
import mlflow.sklearn
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score

from src.generate_data import generate
from src.pipeline import nettoyer
from src.schema import schema
from src.train import (CATEGORIELLES, CIBLE, COLONNES_NUMERIQUES, DONNEES,
                       FEATURES, MODELE, ROOT, TRACKING_URI, entrainer, preparer_X)

MONITORING = ROOT / "data" / "monitoring"
LOT = MONITORING / "lot.csv"
RAPPORTS = ROOT / "reports"

SEUIL_DERIVE = 0.30      # part des variables en dérive
SEUIL_PERTE_AUC = 0.05   # perte d'AUC tolérée


# ---------- Étape 1 : dérive ----------
def collecter_lot(drift: float = 0.0, seed: int = 100, n: int = 2000) -> str:
    """Génère un nouveau lot de clients, le nettoie, le valide et l'enregistre."""
    lot = nettoyer(generate(n, seed, drift))
    schema.validate(lot, lazy=True)
    MONITORING.mkdir(parents=True, exist_ok=True)
    lot.to_csv(LOT, index=False)
    return str(LOT)


def analyser_derive(chemin: str = str(LOT)) -> float:
    """Compare le lot aux données d'entraînement ; renvoie la part de variables en dérive."""
    definition = DataDefinition(numerical_columns=COLONNES_NUMERIQUES,
                                categorical_columns=CATEGORIELLES)
    reference = Dataset.from_pandas(preparer_X(pd.read_csv(DONNEES)), data_definition=definition)
    courant = Dataset.from_pandas(preparer_X(pd.read_csv(chemin)), data_definition=definition)
    resultat = Report([DataDriftPreset()]).run(current_data=courant, reference_data=reference)

    RAPPORTS.mkdir(exist_ok=True)
    resultat.save_html(str(RAPPORTS / "derive.html"))
    # La 1re métrique du preset est DriftedColumnsCount : {"count": ..., "share": ...}
    return float(resultat.dict()["metrics"][0]["value"]["share"])


# ---------- Étape 2 : performance et décision ----------
def _client() -> MlflowClient:
    mlflow.set_tracking_uri(TRACKING_URI)
    return MlflowClient()


def _auc(version, df: pd.DataFrame) -> float:
    modele = mlflow.sklearn.load_model(f"models:/{MODELE}/{version}")
    return float(roc_auc_score(df[CIBLE], modele.predict_proba(preparer_X(df))[:, 1]))


def auc_champion_sur_lot(chemin: str = str(LOT)) -> dict:
    """AUC enregistrée à l'entraînement du champion vs AUC sur le nouveau lot."""
    client = _client()
    champion = client.get_model_version_by_alias(MODELE, "champion")
    auc_train = client.get_run(champion.run_id).data.metrics["auc"]
    auc_lot = _auc(champion.version, pd.read_csv(chemin))
    return {"version": int(champion.version), "auc_entrainement": auc_train,
            "auc_lot": auc_lot, "perte_auc": auc_train - auc_lot}


def _ecrire_bilan(**infos) -> None:
    RAPPORTS.mkdir(exist_ok=True)
    fichier = RAPPORTS / "bilan.json"
    bilan = json.loads(fichier.read_text()) if fichier.exists() else {}
    bilan.update(infos)
    fichier.write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")


def decider(part_derive: float, perf: dict) -> bool:
    """Réentraîner si plus de 30 % des variables dérivent OU si l'AUC perd plus de 0,05."""
    raisons = []
    if part_derive > SEUIL_DERIVE:
        raisons.append("dérive des données")
    if perf["perte_auc"] > SEUIL_PERTE_AUC:
        raisons.append("baisse de performance")

    (RAPPORTS / "bilan.json").unlink(missing_ok=True)   # nouveau bilan à chaque analyse
    _ecrire_bilan(part_derive=part_derive, **perf,
                  reentrainer=bool(raisons), raisons=raisons)
    return bool(raisons)


# ---------- Étape 3 : réentraînement prudent ----------
def _moities(chemin: str):
    lot = pd.read_csv(chemin)
    milieu = len(lot) // 2
    return lot.iloc[:milieu], lot.iloc[milieu:]


def reentrainer(chemin: str = str(LOT)) -> int:
    """Entraîne un challenger : anciennes données + 1re moitié du lot."""
    client = _client()
    champion = client.get_model_version_by_alias(MODELE, "champion")
    p = client.get_run(champion.run_id).data.params      # mêmes réglages que le champion

    if p["model"] == "logreg":
        config = {"model": "logreg", "C": float(p["C"])}
    else:
        config = {"model": "rf", "n_estimators": int(p["n_estimators"]),
                  "max_depth": None if p["max_depth"] == "None" else int(p["max_depth"])}

    premiere, _ = _moities(chemin)
    donnees = pd.concat([pd.read_csv(DONNEES), premiere], ignore_index=True)
    run_id = entrainer(donnees[FEATURES + [CIBLE]], **config)["run_id"]
    return int(client.search_model_versions(f"run_id='{run_id}'")[0].version)


def comparer_et_promouvoir(version: int, chemin: str = str(LOT)) -> dict:
    """Champion et challenger évalués sur la 2e moitié du lot, jamais vue."""
    client = _client()
    champion = int(client.get_model_version_by_alias(MODELE, "champion").version)
    _, test = _moities(chemin)
    auc_champion, auc_challenger = _auc(champion, test), _auc(version, test)

    promu = auc_challenger > auc_champion
    if promu:
        client.set_registered_model_alias(MODELE, "champion", str(version))

    resultat = {"champion_avant": champion, "challenger": version,
                "auc_champion": auc_champion, "auc_challenger": auc_challenger,
                "promu": promu}
    _ecrire_bilan(comparaison=resultat)
    return resultat
