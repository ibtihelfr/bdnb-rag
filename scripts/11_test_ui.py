r"""Step 11 - Test the interface without a browser, with Streamlit's AppTest.

AppTest runs ui/app.py like the real server does, clicks / types like a user, and lets us
check what would be displayed. The API (scripts\start_api.ps1) must be running.
    .venv\Scripts\python.exe scripts\11_test_ui.py            # all tests (~1 min, uses the LLM)
    .venv\Scripts\python.exe scripts\11_test_ui.py --rapide   # without the assistant (~10 s)
"""

from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
results = []


def check(name, condition, detail=""):
    results.append(bool(condition))
    print(f"  [{'OK ' if condition else 'ÉCHEC'}] {name}" + (f"  ->  {detail}" if detail else ""))


def no_error(at):
    errors = [e.value for e in at.exception] + [e.value for e in at.error]
    return not errors, (errors[0][:200] if errors else "")


def main():
    fast = "--rapide" in sys.argv
    at = AppTest.from_file(APP, default_timeout=60)

    print("\n1. Ouverture de la page")
    at.run()
    ok, detail = no_error(at)
    check("la page s'affiche sans erreur", ok, detail)
    check("3 onglets", len(at.tabs) == 3, ", ".join(t.label for t in at.tabs))
    status = [m.value for m in at.sidebar.markdown if m.value.startswith(("✅", "❌"))]
    check("état du système : 3 composants OK", len(status) == 3 and all(s.startswith("✅") for s in status),
          " | ".join(status))

    print("\n2. Onglet Recherche")
    at.text_input(key="search_query").set_value("6 rue Maurice Utrillo Massy")
    at.button(key="search_submit").click().run()
    ok, detail = no_error(at)
    hits = at.session_state["search_result"]["hits"] if "search_result" in at.session_state else []
    first = hits[0]["metadata"].get("adresse", "") if hits else ""
    check("recherche d'adresse", ok and "Massy" in first, detail or first)
    check("une carte est affichée", len(at.get("deck_gl_json_chart")) >= 1)
    at.selectbox(key="search_commune").set_value("Étampes")
    at.checkbox(key="search_mh").check()
    at.text_input(key="search_query").set_value("")
    at.button(key="search_submit").click().run()
    hits = at.session_state["search_result"]["hits"]
    check("filtres commune + monument", hits and all(h["metadata"].get("monument_historique") for h in hits),
          f"{len(hits)} monuments à Étampes")
    at.selectbox(key="building_choice").set_value(0).run()
    ok, detail = no_error(at)
    check("fiche complète d'un bâtiment", ok and len(at.dataframe) >= 1, detail)

    print("\n3. Onglet Statistiques")
    at.selectbox(key="stats_measure").set_value("nombre_passoires_thermiques")
    at.selectbox(key="stats_commune").set_value("Massy")
    at.button(key="stats_submit").click().run()
    ok, detail = no_error(at)
    metric = at.metric[0].value if at.metric else None
    check("un seul chiffre : passoires à Massy", ok and metric == "150", detail or f"affiché : {metric}")
    at.selectbox(key="stats_measure").set_value("part_passoires_thermiques")
    at.selectbox(key="stats_group").set_value("chauffage_energie")
    at.selectbox(key="stats_commune").set_value(None)
    at.button(key="stats_submit").click().run()
    ok, detail = no_error(at)
    rows = at.session_state["stats_result"]["lignes"]
    check("regroupement : graphique affiché", ok and len(at.get("vega_lite_chart")) >= 1,
          detail or f"{len(rows)} groupes")

    if fast:
        return

    print("\n4. Onglet Assistant (LLM local, environ 1 min)")
    for question, expected in [("Combien de passoires thermiques à Massy ?", "150"),
                               ("Quels monuments historiques y a-t-il à Étampes ?", "[1]")]:
        at.chat_input(key="chat").set_value(question).run(timeout=300)
        ok, detail = no_error(at)
        message = at.session_state["messages"][-1]
        check(f"« {question} »", ok and expected in message["answer"],
              detail or f"{message['response']['timings']['total_s']} s : {message['answer'][:110]}…")
    check("l'historique garde les 2 échanges", len(at.session_state["messages"]) == 2)
    check("la carte des sources est affichée", len(at.get("deck_gl_json_chart")) >= 1)


if __name__ == "__main__":
    main()
    print(f"\n{sum(results)}/{len(results)} tests réussis")
