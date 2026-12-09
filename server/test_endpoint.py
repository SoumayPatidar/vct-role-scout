# test_endpoint.py: quick checks that the server works
# start the server first (uvicorn server:app), then run: python test_endpoint.py

import requests

URL = "http://127.0.0.1:8000"

print("1. health:", requests.get(f"{URL}/health").status_code)

info = requests.get(f"{URL}/model-info").json()
print("2. model-info: test accuracy", info["forest_accuracy"], "baseline", info["baseline_accuracy"])

entry_player = {"acs": 244, "kd": 1.25, "kast": 72, "adr": 158, "kpr": 0.86,
                "apr": 0.2, "fkpr": 0.15, "fdpr": 0.09, "hs": 27}
r = requests.post(f"{URL}/predict", json=entry_player).json()
print("3. entry style player ->", r["predicted_group"], r["probabilities"], r["confidence"])

support_player = {"acs": 180, "kd": 0.95, "kast": 74, "adr": 120, "kpr": 0.64,
                  "apr": 0.42, "fkpr": 0.06, "fdpr": 0.07, "hs": 22}
r = requests.post(f"{URL}/predict", json=support_player).json()
print("4. support style player ->", r["predicted_group"], r["probabilities"], r["confidence"])

odd_player = dict(entry_player, acs=420, adr=260)
r = requests.post(f"{URL}/predict", json=odd_player).json()
print("5. unusual numbers -> warnings:", len(r["warnings"]))

bad = requests.post(f"{URL}/predict", json={"acs": -5})
print("6. bad input -> status", bad.status_code, "(422 expected)")
