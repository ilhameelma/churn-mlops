import mlflow, mlflow.sklearn, pandas as pd
from src.train import TRACKING_URI, DONNEES, preparer_X

mlflow.set_tracking_uri(TRACKING_URI)
modele = mlflow.sklearn.load_model("models:/churn-model@champion")

clients = pd.read_csv(DONNEES).sample(3, random_state=0)
proba = modele.predict_proba(preparer_X(clients))[:, 1]
for cid, p, reel in zip(clients["client_id"], proba, clients["churn"]):
    print(f"{cid} : P(churn) = {p:.2%}  (réel : {reel})")