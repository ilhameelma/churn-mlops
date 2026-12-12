import joblib, mlflow, mlflow.sklearn
from mlflow import MlflowClient
from src.train import TRACKING_URI, MODELE, ROOT
import json
from pathlib import Path
from mlflow import MlflowClient

def promouvoir_meilleur():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODELE}'")
    scores = [(client.get_run(v.run_id).data.metrics["auc"], int(v.version)) for v in versions]
    auc, version = max(scores)            # meilleure AUC, puis version la plus récente
    client.set_registered_model_alias(MODELE, "champion", str(version))
    print(f"champion = version {version} (AUC {auc:.4f})")
    return {"version": version, "auc": auc}

def exporter_champion():
    mlflow.set_tracking_uri(TRACKING_URI)
    modele = mlflow.sklearn.load_model(f"models:/{MODELE}@champion")
    (ROOT / "model").mkdir(exist_ok=True)
    joblib.dump(modele, ROOT / "model/model.joblib")
    v = MlflowClient().get_model_version_by_alias("churn-model", "champion").version
    (ROOT / "model/meta.json").write_text(json.dumps({"version": str(v)}))
    return str(ROOT / "model/model.joblib")

if __name__ == "__main__":
    promouvoir_meilleur()
    exporter_champion()