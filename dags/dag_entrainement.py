"""DAG mlops_entrainement : verifier -> entrainer x4 (expand) -> porte qualite -> promouvoir -> exporter."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:  # Airflow 3.x
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2.x
    from airflow.decorators import dag, task

CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,                       # déclenché à la main
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=10)},
)
def mlops_entrainement():

    @task
    def verifier_donnees() -> str:
        import pandas as pd
        from src.schema import schema
        from src.train import DONNEES
        schema.validate(pd.read_csv(DONNEES), lazy=True)   # erreur si le contrat est violé
        return str(DONNEES)

    @task
    def entrainer_modele(chemin: str, config: dict) -> dict:
        from src.train import entrainer
        return entrainer(chemin, **config)

    @task
    def porte_qualite(resultats: list[dict], seuil: float = 0.75) -> float:
        from airflow.exceptions import AirflowFailException
        meilleure = max(r["auc"] for r in resultats)
        if meilleure < seuil:
            raise AirflowFailException(f"Meilleure AUC {meilleure:.3f} < {seuil}")
        return meilleure

    @task
    def promouvoir() -> dict:
        from src.promote import promouvoir_meilleur
        return promouvoir_meilleur()

    @task
    def exporter() -> str:
        from src.promote import exporter_champion
        return exporter_champion()

    chemin = verifier_donnees()
    runs = entrainer_modele.partial(chemin=chemin).expand(config=CONFIGS)
    porte_qualite(runs) >> promouvoir() >> exporter()


mlops_entrainement()