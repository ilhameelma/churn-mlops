from fastapi.testclient import TestClient

from src.app import app

CLIENT_OK = dict(
    anciennete_mois=2, contrat="Mensuel", forfait="Prepaye", region="Nord",
    charges_mensuelles=90.0, data_go_mois=5.0, nb_appels_service_client=5,
)


def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_probabilite_dans_0_1():
    with TestClient(app) as c:
        r = c.post("/predict", json=CLIENT_OK)
        assert r.status_code == 200
        corps = r.json()
        assert 0.0 <= corps["probabilite"] <= 1.0
        assert corps["classe"] in (0, 1)
        assert corps["version_modele"]


def test_client_recent_mensuel_a_risque():
    with TestClient(app) as c:
        assert c.post("/predict", json=CLIENT_OK).json()["classe"] == 1


def test_contrat_inconnu_422():
    with TestClient(app) as c:
        r = c.post("/predict", json={**CLIENT_OK, "contrat": "Trimestriel"})
        assert r.status_code == 422

def test_predict_batch_coherent_avec_predict():
    lot = [CLIENT_OK, {**CLIENT_OK, "contrat": "Biennal", "anciennete_mois": 60}]
    with TestClient(app) as c:
        r = c.post("/predict_batch", json=lot)
        assert r.status_code == 200
        corps = r.json()
        assert len(corps) == 2
        assert all(0.0 <= p["probabilite"] <= 1.0 for p in corps)
        seul = c.post("/predict", json=CLIENT_OK).json()["probabilite"]
        assert abs(corps[0]["probabilite"] - seul) < 1e-9


def test_predict_batch_vide_422():
    with TestClient(app) as c:
        assert c.post("/predict_batch", json=[]).status_code == 422


def test_predict_batch_element_invalide_422():
    with TestClient(app) as c:
        lot = [CLIENT_OK, {**CLIENT_OK, "contrat": "Trimestriel"}]
        assert c.post("/predict_batch", json=lot).status_code == 422
