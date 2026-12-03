"""Step 10 - Test the running API, the way a client (the Streamlit UI of step 11) will use it.

Start the API first (other terminal):
    powershell -ExecutionPolicy Bypass -File scripts\\start_api.ps1
Then:
    .venv\\Scripts\\python.exe scripts\\10_test_api.py            # all tests (~1 min, uses the LLM)
    .venv\\Scripts\\python.exe scripts\\10_test_api.py --rapide   # without the LLM tests (~1 s)
"""

import json
import sys
import time

import httpx

from bdnb_rag import config

client = httpx.Client(base_url=config.API_URL, timeout=300)
results = []


def check(name, condition, detail=""):
    results.append(condition)
    print(f"  [{'OK ' if condition else 'ÉCHEC'}] {name}" + (f"  ->  {detail}" if detail else ""))


def timed(method, url, **kwargs):
    start = time.time()
    response = client.request(method, url, **kwargs)
    return response, round((time.time() - start) * 1000)


def main():
    fast = "--rapide" in sys.argv
    try:
        client.get("/health")
    except httpx.ConnectError:
        sys.exit(f"L'API ne répond pas sur {config.API_URL}. Lance d'abord : "
                 "powershell -ExecutionPolicy Bypass -File scripts\\start_api.ps1")

    print("\n1. Système")
    r, ms = timed("GET", "/health")
    check("GET /health : tout fonctionne", r.status_code == 200, f"{r.json()}")
    r, ms = timed("GET", "/meta")
    meta = r.json()
    check("GET /meta : listes pour l'interface", "Massy" in meta["communes"],
          f"{len(meta['communes'])} communes, {len(meta['mesures'])} mesures")

    print("\n2. Recherche (sans LLM)")
    r, ms = timed("POST", "/search", json={"query": "6 rue Maurice Utrillo Massy", "limit": 3})
    hits = r.json()["hits"]
    first = hits[0]["metadata"].get("adresse", "") if hits else ""
    check("adresse exacte en 1er", "Utrillo" in first and "Massy" in first, f"{first} ({ms} ms)")
    building_id = hits[0]["doc_id"] if hits else ""

    r, ms = timed("POST", "/search", json={"query": "immeuble", "commune": "evry",
                                           "dpe_classes": ["F", "G"], "limit": 5})
    body = r.json()
    ok = body["hits"] and all(h["metadata"]["dpe_classe"] in ("F", "G") and
                              h["metadata"]["commune"] == "Évry-Courcouronnes" for h in body["hits"])
    check("filtres commune + DPE respectés", bool(ok), f"{body['filters']} ({ms} ms)")

    r, ms = timed("POST", "/search", json={"query": "pavillon", "near": {
        "latitude": 48.7305, "longitude": 2.2711, "rayon_m": 300}})
    check("recherche autour d'un point (300 m)", r.status_code == 200 and len(r.json()["hits"]) > 0,
          f"{len(r.json()['hits'])} résultats ({ms} ms)")

    r, _ = timed("POST", "/search", json={"query": "maison", "dpe_classes": ["Z"]})
    check("valeur interdite refusée (DPE 'Z')", r.status_code == 422, f"statut {r.status_code}")
    r, _ = timed("POST", "/search", json={"query": "x" * 1000})
    check("texte trop long refusé", r.status_code == 422, f"statut {r.status_code}")

    print("\n3. Bâtiment, documentation, statistiques (sans LLM)")
    r, ms = timed("GET", f"/buildings/{building_id}")
    check("GET /buildings/{id}", r.status_code == 200 and r.json().get("dpe_classe") is not None,
          f"{r.json().get('adresse')} : DPE {r.json().get('dpe_classe')} ({ms} ms)")
    r, _ = timed("GET", "/buildings/bdnb-bg-0000-0000-0000")
    check("bâtiment inconnu -> 404", r.status_code == 404, r.json()["detail"])

    r, ms = timed("GET", "/documentation", params={"q": "retrait gonflement des argiles"})
    hits = r.json()["hits"]
    check("documentation trouvée", r.status_code == 200 and len(hits) > 0,
          f"{hits[0]['titre'] if hits else '-'} ({ms} ms)")

    r, ms = timed("POST", "/stats", json={"mesure": "nombre_passoires_thermiques",
                                          "filtres": {"commune": "Massy"}})
    value = r.json()["lignes"][0][0]
    check("statistique : passoires à Massy = 150", value == 150, f"{value} ({ms} ms)")
    r, ms = timed("POST", "/stats", json={"mesure": "part_passoires_thermiques",
                                          "regrouper_par": "chauffage_energie"})
    rows = r.json()["lignes"]
    check("statistique regroupée", len(rows) > 1,
          f"{len(rows)} groupes, ex. {rows[0][0]} = {rows[0][1]} % ({ms} ms)")
    r, _ = timed("POST", "/stats", json={"mesure": "DROP TABLE batiment"})
    check("mesure hors liste refusée", r.status_code == 422, f"statut {r.status_code}")

    if fast:
        return

    print("\n4. Assistant (LLM local)")
    r, ms = timed("POST", "/ask", json={"question": "Donne-moi une recette de crêpes"})
    check("POST /ask hors sujet", r.json()["intention"] == "hors_sujet", f"{ms / 1000:.1f} s")

    question = "Combien de passoires thermiques à Massy ?"
    print(f"\n  POST /ask/stream : « {question} »")
    start, events, first_token = time.time(), [], None
    with client.stream("POST", "/ask/stream", json={"question": question}) as response:
        for line in response.iter_lines():
            event = json.loads(line)
            events.append(event["type"])
            elapsed = time.time() - start
            if event["type"] == "plan":
                print(f"    {elapsed:5.1f} s  plan     : {event['intention']}, {event['plan']}")
            elif event["type"] == "context":
                print(f"    {elapsed:5.1f} s  contexte : {len(event['sources'])} sources, "
                      f"statistique = {bool(event['statistics'])}")
                print(f"    {elapsed:5.1f} s  réponse  : ", end="", flush=True)
            elif event["type"] == "token":
                first_token = first_token or elapsed
                print(event["text"], end="", flush=True)
            elif event["type"] == "done":
                answer = event["response"]["answer"]
                print(f"\n    {elapsed:5.1f} s  terminé  : {event['response']['timings']}")
            elif event["type"] == "error":
                print(f"\n    ERREUR : {event['message']}")
    order_ok = events[0] == "plan" and events[1] == "context" and events[-1] == "done"
    check("événements dans l'ordre plan -> context -> token... -> done", order_ok,
          f"{events.count('token')} morceaux de texte")
    check("la réponse contient 150", "150" in answer)
    check("le texte commence à arriver bien avant la fin", first_token < time.time() - start - 2,
          f"1er mot après {first_token:.1f} s, fin après {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
    print(f"\n{sum(results)}/{len(results)} tests réussis")
