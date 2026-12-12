"""DAG mlops_surveillance : collecter -> (derive // performance) -> decider -> ..."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:  # Airflow 3.x
    from airflow.sdk import Param, dag, task
except ImportError:  # Airflow 2.x
    from airflow.decorators import dag, task
    from airflow.models.param import Param


ALERTES = Path(__file__).resolve().parents[1] / "reports" / "alertes.log"


def journaliser(message: str) -> None:
    ALERTES.parent.mkdir(exist_ok=True)
    with ALERTES.open("a", encoding="utf-8") as fichier:
        fichier.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {message}\n")


def alerte_echec(context) -> None:
    journaliser(f"ECHEC de la tâche {context['task_instance'].task_id}")


@dag(
    dag_id="mlops_surveillance",
    schedule="@weekly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=10),
                  "on_failure_callback": alerte_echec},
    params={
        "drift": Param(0.0, type="number", minimum=0, maximum=1),
        "seed": Param(100, type="integer"),
    },
    tags=["mlops", "churn"],
)
def mlops_surveillance():

    @task
    def collecter(params: dict) -> str:
        from src.monitor import collecter_lot
        return collecter_lot(drift=params["drift"], seed=params["seed"])

    @task
    def derive(chemin: str) -> float:
        from src.monitor import analyser_derive
        return analyser_derive(chemin)

    @task
    def performance(chemin: str) -> dict:
        from src.monitor import auc_champion_sur_lot
        return auc_champion_sur_lot(chemin)

    @task.branch
    def decider(part_derive: float, perf: dict):
        from src import monitor
        return ["reentrainer", "alerter"] if monitor.decider(part_derive, perf) else "rien_a_faire"

    @task
    def alerter(part_derive: float, perf: dict) -> None:
        journaliser(f"REENTRAINEMENT décidé : part en dérive = {part_derive:.2f}, "
                    f"perte d'AUC = {perf['perte_auc']:.4f}, champion = v{perf['version']}")

    @task
    def reentrainer(chemin: str) -> int:
        from src import monitor
        return monitor.reentrainer(chemin)

    @task
    def comparer_promouvoir(version: int, chemin: str) -> dict:
        from src.monitor import comparer_et_promouvoir
        return comparer_et_promouvoir(version, chemin)

    @task
    def exporter() -> str:
        from src.promote import exporter_champion
        return exporter_champion()

    @task
    def rien_a_faire() -> None:
        print("Modèle stable : aucun réentraînement.")

    chemin = collecter()
    part, perf = derive(chemin), performance(chemin)
    decision = decider(part, perf)

    version = reentrainer(chemin)
    comparer_promouvoir(version, chemin) >> exporter()
    decision >> [version, alerter(part, perf), rien_a_faire()]


mlops_surveillance()
