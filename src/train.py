import argparse, hashlib, json
from pathlib import Path

import mlflow, mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.pipeline import COLONNES_NUMERIQUES

ROOT = Path(__file__).resolve().parent.parent
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIENCE = "churn-telecom"
MODELE = "churn-model"
DONNEES = ROOT / "data/clean/clients_clean.csv"
CATEGORIELLES = ["contrat", "forfait", "region"]
FEATURES = COLONNES_NUMERIQUES + CATEGORIELLES
CIBLE = "churn"
SEED = 42


def preparer_X(df: pd.DataFrame) -> pd.DataFrame:
    """Même préparation à l'entraînement et à la prédiction."""
    X = df[FEATURES].copy()
    X[COLONNES_NUMERIQUES] = X[COLONNES_NUMERIQUES].astype("float64")
    return X


def _init_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(
            EXPERIENCE, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIENCE)


def entrainer(data=DONNEES, model="logreg", C=1.0, n_estimators=100, max_depth=None):
    _init_mlflow()
    df = pd.read_csv(data) if not isinstance(data, pd.DataFrame) else data
    X, y = preparer_X(df), df[CIBLE]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    prepro = ColumnTransformer([
        ("num", StandardScaler(), COLONNES_NUMERIQUES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORIELLES),
    ])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
        params = {"model": "logreg", "C": C}
    else:
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                     random_state=SEED, n_jobs=1)
        params = {"model": "rf", "n_estimators": n_estimators,
                  "max_depth": str(max_depth)}   # "None" = illimitée
    pipe = Pipeline([("prepro", prepro), ("clf", clf)])

    with mlflow.start_run(run_name=f"{model}") as run:
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = pipe.predict(X_te)
        auc = roc_auc_score(y_te, proba)

        mlflow.log_params({**params, "seed": SEED, "test_size": 0.2,
                           "n_lignes": len(df)})
        mlflow.log_metrics({
            "auc": auc,
            "f1": f1_score(y_te, pred),
            "accuracy": accuracy_score(y_te, pred),
            "auc_train": roc_auc_score(y_tr, pipe.predict_proba(X_tr)[:, 1]),
        })
        # traçabilité des données (utile pour la question 3)
        if isinstance(data, (str, Path)):
            mlflow.set_tag("data_md5", hashlib.md5(Path(data).read_bytes()).hexdigest())

        mlflow.sklearn.log_model(
            pipe, name="model",                       # MLflow 2.x : artifact_path="model"
            signature=infer_signature(X_te, pred),
            input_example=X_te.head(3),
            registered_model_name=MODELE,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        return {"run_id": run.info.run_id, "auc": auc, "model": model}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="logreg")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--n_estimators", type=int, default=100)
    p.add_argument("--max_depth", type=int, default=None)
    print(json.dumps(entrainer(**vars(p.parse_args())), indent=2))