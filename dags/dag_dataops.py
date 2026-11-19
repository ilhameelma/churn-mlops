"""DAG dataops_preparation : extraire -> nettoyer -> valider -> publier."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:  # Airflow 3.x
    from airflow.sdk import dag, task
except ImportError:  # Airflow 2.x
    from airflow.decorators import dag, task

from src import pipeline


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["dataops", "churn"],
)
def dataops_preparation():
    @task
    def extraire() -> str:
        return pipeline.etape_extraire()

    @task
    def nettoyer_donnees(chemin: str) -> str:
        return pipeline.etape_nettoyer(chemin)

    @task
    def valider_donnees(chemin: str) -> str:
        return pipeline.etape_valider(chemin)

    @task
    def publier(chemin: str) -> str:
        return pipeline.etape_publier(chemin)

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
