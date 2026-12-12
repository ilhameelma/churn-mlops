import os
import sys

os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "False")

try:
    from airflow.dag_processing.dagbag import DagBag
except ImportError:
    from airflow.models.dagbag import DagBag

ATTENDUS = {"dataops_preparation", "mlops_entrainement", "mlops_surveillance"}

bag = DagBag(dag_folder="dags")

if bag.import_errors:
    for fichier, erreur in bag.import_errors.items():
        print(f"ERREUR d'import dans {fichier} :\n{erreur}")
    sys.exit(1)

print(f"{len(bag.dags)} DAG(s) chargé(s) :", sorted(bag.dags))
manquants = ATTENDUS - set(bag.dags)
if manquants:
    sys.exit(f"DAG(s) manquant(s) : {sorted(manquants)}")
