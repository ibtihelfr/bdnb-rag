"""Step 11 - User interface (Streamlit).

Start:  powershell -ExecutionPolicy Bypass -File scripts\\start_ui.ps1   ->  http://127.0.0.1:8501
Needs the API of step 10 (which needs Qdrant and Ollama).

Three tabs:
    Assistant      chat in French; the answer is written word by word (POST /ask/stream),
                   with its sources, a map of the buildings and the exact statistics
    Recherche      search buildings with filters, map, full data of one building (no LLM)
    Statistiques   count / average / share, optionally grouped, with a chart (no LLM)

How Streamlit works: the WHOLE script runs again from top to bottom at every click.
Anything that must survive a click (the conversation, the last search) lives in
st.session_state; slow and stable things (lists of communes) are cached.
"""

from pathlib import Path
import statistics
import sys

import altair as alt
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the bdnb_rag package (cloud demo)
# Online demo: the app's "Secrets" become environment variables only once loaded. Load them
# NOW, before bdnb_rag.config reads the environment (no secrets file on the PC: does nothing).
st.secrets.load_if_toml_exists()

from api_client import APIClient, APIError
from bdnb_rag import config
from cloud import start_backend

st.set_page_config(page_title="BDNB Essonne - assistant bâtiments", page_icon="🏠", layout="wide")
if config.CLOUD_DEMO:
    start_backend()      # online demo: data + API started inside this app (once)

# Official colours of the French energy label (A = best, G = worst)
DPE_COLORS = {"A": [0, 156, 109], "B": [82, 177, 83], "C": [120, 189, 118], "D": [244, 231, 15],
              "E": [240, 181, 15], "F": [235, 130, 53], "G": [215, 34, 31]}
NO_DPE_COLOR = [140, 140, 140]
BAR_COLOR = "#257de0"     # one measure = one colour for every bar
LOW_SAMPLE = 30           # below this many buildings with the information, a result is fragile

INTENTIONS = {
    "statistiques": "📊 Statistique",
    "recherche_batiments": "🔎 Recherche de bâtiments",
    "documentation": "📖 Documentation",
    "hors_sujet": "🚫 Hors sujet",
    "detail_batiment": "🏠 Fiche d'un bâtiment",
}
EXAMPLES = [
    "Combien de passoires thermiques à Massy ?",
    "Quelle est l'étiquette DPE du 6 rue Maurice Utrillo à Massy ?",
    "Quels monuments historiques y a-t-il à Étampes ?",
    "Répartition des énergies de chauffage des maisons construites avant 1950",
    "Quelles maisons chauffées au fioul classées F ou G à Dourdan ?",
    "Que signifie l'aléa retrait-gonflement des argiles ?",
]


# ---------------------------------------------------------------------------
# Connection to the API
# ---------------------------------------------------------------------------

@st.cache_resource
def api():
    return APIClient()


@st.cache_data(ttl=30, show_spinner=False)
def health():
    return api().health()


@st.cache_data(ttl=3600, show_spinner=False)
def meta():
    return api().meta()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def fmt(value, unit=""):
    """1054 -> '1 054', 12.0 -> '12', None -> 'non disponible' (French style)."""
    if value is None:
        return "non disponible"
    if isinstance(value, float):
        value = int(value) if value.is_integer() else round(value, 1)
    text = f"{value:,}".replace(",", " ").replace(".", ",")
    return f"{text} {unit}".strip()


def describe_filters(filters):
    labels = []
    for key, value in (filters or {}).items():
        if key == "commune":
            labels.append(value)
        elif key == "code_postal":
            labels.append(f"code postal {value}")
        elif key == "usage_principal":
            labels.append(value.lower())
        elif key == "dpe_classes":
            labels.append("DPE " + ", ".join(value))
        elif key == "annee_min":
            labels.append(f"construit à partir de {value}")
        elif key == "annee_max":
            labels.append(f"construit jusqu'en {value}")
        elif key == "annee_construction":
            low, high = value
            labels.append(f"construit entre {low or '…'} et {high or '…'}")
        elif key == "monument_historique" and value:
            labels.append("monuments historiques")
    return ", ".join(labels)


def describe_plan(intention, plan):
    """What the assistant understood, in one sentence (shown while it works)."""
    filters = describe_filters(plan.get("filtres"))
    suffix = f" ({filters})" if filters else ""
    if intention == "statistiques":
        label = meta()["mesures"].get(plan.get("mesure"), plan.get("mesure"))
        group = plan.get("regrouper_par")
        by = f", par {meta()['regroupements'][group].lower()}" if group else ""
        return f"Je calcule : {label}{by}{suffix}"
    if intention == "recherche_batiments":
        return f"Je cherche : « {plan.get('texte_recherche')} »{suffix}"
    if intention == "documentation":
        return f"Je cherche dans la documentation BDNB : « {plan.get('texte_recherche')} »"
    if intention == "detail_batiment":
        return f"Je lis la fiche du bâtiment {plan.get('batiment_id')}"
    return "Question hors du domaine des bâtiments"


def fiche_markdown(text):
    # Markdown merges single line breaks: force them, and neutralise "$" (LaTeX in Streamlit)
    return text.replace("$", "\\$").replace("\n", "  \n")


# ---------------------------------------------------------------------------
# Map and chart
# ---------------------------------------------------------------------------

def dpe_legend():
    chips = "".join(
        f'<span style="background:rgb{tuple(color)};color:#191919;padding:1px 7px;margin-right:3px;'
        f'border-radius:4px;font-weight:600">{letter}</span>' for letter, color in DPE_COLORS.items())
    st.markdown(f'<div style="font-size:0.8rem">Étiquette DPE : {chips}'
                f'<span style="color:rgb{tuple(NO_DPE_COLOR)}"> ● gris = pas de DPE</span></div>',
                unsafe_allow_html=True)


def building_map(hits, key):
    """Numbered points ([1], [2]... as in the answer), coloured by energy label."""
    points = []
    for number, hit in enumerate(hits, start=1):
        meta_ = hit.get("metadata", {})
        location = meta_.get("location") or {}
        lat = location.get("lat", meta_.get("latitude"))
        lon = location.get("lon", meta_.get("longitude"))
        if lat is None or lon is None:
            continue
        dpe = meta_.get("dpe_classe")
        points.append({
            "lat": lat, "lon": lon, "numero": str(number),
            "adresse": meta_.get("adresse") or meta_.get("commune") or "adresse inconnue",
            "dpe": dpe or "pas de DPE", "annee": meta_.get("annee_construction") or "inconnue",
            "couleur": DPE_COLORS.get(dpe, NO_DPE_COLOR),
        })
    if not points:
        return

    lats, lons = [p["lat"] for p in points], [p["lon"] for p in points]
    spread = max(max(lats) - min(lats), max(lons) - min(lons))
    zoom = 16 if spread < 0.003 else 14 if spread < 0.02 else 12 if spread < 0.08 else 10.5 if spread < 0.25 else 9.5

    layers = [
        pdk.Layer("ScatterplotLayer", data=points, get_position="[lon, lat]", get_fill_color="couleur",
                  get_radius=15, radius_min_pixels=8, radius_max_pixels=16, stroked=True,
                  get_line_color=[255, 255, 255], line_width_min_pixels=2, pickable=True),
        pdk.Layer("TextLayer", data=points, get_position="[lon, lat]", get_text="numero",
                  get_size=13, get_color=[25, 25, 25], get_pixel_offset=[0, -20],
                  get_text_anchor="'middle'", font_weight=700),
    ]
    deck = pdk.Deck(
        layers=layers, map_provider="carto", map_style="light",
        initial_view_state=pdk.ViewState(latitude=statistics.mean(lats), longitude=statistics.mean(lons),
                                         zoom=zoom),
        tooltip={"html": "<b>[{numero}] {adresse}</b><br/>DPE : {dpe}<br/>Construit en : {annee}"},
    )
    st.pydeck_chart(deck, height=360, key=key)
    dpe_legend()


def statistics_view(result, key):
    """A single number -> a big figure. A grouping -> horizontal bars + a table."""
    measures, groupings = meta()["mesures"], meta()["regroupements"]
    label = measures.get(result["mesure"], result["mesure"])
    unit = result["unite"] if not result["unite"].startswith(("%", "bâtiments")) else ""
    for warning in result["avertissements"]:
        st.warning(warning, icon="⚠️")

    if result["regroupement"] is None:
        value, total, with_info = result["lignes"][0]
        st.metric(label, fmt(value, unit))
        st.caption(f"Calculé sur **{fmt(with_info)}** bâtiments pour lesquels l'information est connue, "
                   f"parmi {fmt(total)} bâtiments dans le périmètre"
                   f" ({describe_filters(result['filtres']) or 'toute l’Essonne'}).")
    else:
        group = groupings.get(result["regroupement"], result["regroupement"])
        low = f"moins de {LOW_SAMPLE} bâtiments renseignés"
        rows = [{"groupe": g, "valeur": v, "nb_batiments": n, "nb_avec_info": k,
                 "fiabilite": "suffisant" if k >= LOW_SAMPLE else low}
                for g, v, n, k in result["lignes"] if v is not None]
        if not rows:
            st.info("Aucune valeur disponible pour ce calcul.")
            return
        encoding = dict(
            y=alt.Y("groupe:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("valeur:Q", title=label),
            tooltip=[alt.Tooltip("groupe:N", title=group),
                     alt.Tooltip("valeur:Q", title=label, format=",.1~f"),
                     alt.Tooltip("nb_avec_info:Q", title="Bâtiments avec l'information", format=","),
                     alt.Tooltip("nb_batiments:Q", title="Bâtiments dans le périmètre", format=",")],
        )
        if any(r["fiabilite"] == low for r in rows):   # fragile results drawn paler, with a legend
            encoding["opacity"] = alt.Opacity("fiabilite:N", title="Échantillon",
                                              scale=alt.Scale(domain=["suffisant", low], range=[1, 0.35]),
                                              legend=alt.Legend(orient="bottom"))
        chart = (alt.Chart(alt.Data(values=rows))
                 .mark_bar(color=BAR_COLOR, size=18, cornerRadiusEnd=4)
                 .encode(**encoding)
                 .properties(height=max(120, 30 * len(rows))))
        st.altair_chart(chart, key=f"{key}_chart")
        st.caption(f"Périmètre : {describe_filters(result['filtres']) or 'toute l’Essonne'}. "
                   f"Survole une barre pour voir sur combien de bâtiments elle est calculée.")
        with st.expander("Tableau"):
            st.dataframe([{group: r["groupe"], label: r["valeur"],
                           "Bâtiments avec l'information": r["nb_avec_info"],
                           "Bâtiments dans le périmètre": r["nb_batiments"]} for r in rows],
                         hide_index=True, key=f"{key}_table")
    with st.expander("Requête SQL exécutée"):
        st.code(result["sql"], language="sql")
        st.caption(f"Paramètres : {result['parametres']}")


def sources_view(hits):
    for number, hit in enumerate(hits, start=1):
        with st.expander(f"[{number}] {hit['titre']}"):
            st.markdown(fiche_markdown(hit["texte"]))
            st.caption(f"Identifiant : {hit['doc_id']} · score de pertinence : {hit['score']}")


def response_details(response, key):
    """Everything below an answer: warnings, statistics, map, sources, how it was found."""
    intention = response["intention"]
    for warning in response.get("warnings") or []:
        if not response.get("statistics"):     # statistics_view shows its own warnings
            st.caption(f"⚠️ {warning}")
    if response.get("statistics"):
        with st.expander("📊 Résultat exact (calculé en SQL)", expanded=response["statistics"]["regroupement"] is not None):
            statistics_view(response["statistics"], key)
    sources = response.get("sources") or []
    if sources and intention in ("recherche_batiments", "detail_batiment"):
        with st.expander(f"🗺️ Carte et fiches des {len(sources)} bâtiments utilisés"):
            building_map(sources, key=f"{key}_map")
            sources_view(sources)
    elif sources:
        with st.expander(f"📖 {len(sources)} extraits de la documentation utilisés"):
            sources_view(sources)
    with st.expander("🔍 Comment j'ai répondu"):
        st.markdown(f"**Type de question :** {INTENTIONS.get(intention, intention)}  \n"
                    f"**Ce que j'ai compris :** {describe_plan(intention, response['plan'])}")
        timings = response.get("timings", {})
        st.caption(f"Compréhension {timings.get('plan_s', 0)} s · recherche {timings.get('retrieval_s', 0)} s"
                   f" · rédaction {timings.get('answer_s', 0)} s · total {timings.get('total_s', 0)} s")
        st.json(response["plan"], expanded=False)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar():
    with st.sidebar:
        st.title("🏠 BDNB Essonne")
        st.caption("Base de Données Nationale des Bâtiments, département 91. "
                   + ("Démo en ligne : base et index sur le serveur, réponses rédigées par un LLM via API."
                      if config.LLM_PROVIDER != "ollama" else
                      "Tout tourne sur ce PC : base, index et modèle de langage."))
        st.subheader("État du système")
        try:
            checks = health()
        except APIError as error:
            st.error(str(error))
            checks = {}
        labels = {"duckdb": "Base DuckDB", "qdrant": "Index Qdrant", "llm": "LLM"}
        details = {"duckdb": lambda c: f"{fmt(c.get('batiments'))} bâtiments",
                   "qdrant": lambda c: f"{fmt(c.get('points'))} documents",
                   "llm": lambda c: c.get("modele", "")}
        for name, label in labels.items():
            check = checks.get(name)
            if check is None:
                continue
            if check["ok"]:
                st.markdown(f"✅ **{label}** · {details[name](check)}")
            else:
                st.markdown(f"❌ **{label}** · {check.get('erreur', 'indisponible')}")
        if st.button("Revérifier", key="recheck"):
            health.clear()
            st.rerun()

        st.subheader("Exemples de questions")
        for number, example in enumerate(EXAMPLES):
            if st.button(example, key=f"example_{number}", width="stretch"):
                st.session_state.pending_question = example
        st.divider()
        if st.button("🗑️ Effacer la conversation", key="clear", width="stretch"):
            st.session_state.messages = []
            st.rerun()
        st.caption("Les réponses sont rédigées par un petit modèle local (environ 20 à 70 s) : "
                   "vérifie les chiffres dans « Résultat exact » et les fiches sources.")


# ---------------------------------------------------------------------------
# Tab 1: the assistant
# ---------------------------------------------------------------------------

def ask(question, container):
    """Send a question, show progress and the answer word by word, store the result."""
    with container:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            status = st.status("Je lis ta question…", expanded=False)
            outcome = {}

            def answer_pieces():
                for event in api().ask_stream(question):
                    if event["type"] == "plan":
                        sentence = describe_plan(event["intention"], event["plan"])
                        status.update(label=sentence + "…")
                        status.markdown(f"1. {sentence}")
                    elif event["type"] == "context":
                        found = len(event["sources"])
                        step = "Calcul terminé" if event["statistics"] else f"{found} documents trouvés"
                        status.update(label=f"{step}, je rédige la réponse…")
                        status.markdown(f"2. {step}")
                    elif event["type"] == "token":
                        yield event["text"]
                    elif event["type"] == "done":
                        outcome["response"] = event["response"]
                    elif event["type"] == "error":
                        outcome["error"] = event["message"]

            try:
                text = st.write_stream(answer_pieces())
            except APIError as error:
                outcome["error"] = str(error)
                text = ""

            if "error" in outcome:
                status.update(label="Erreur", state="error")
                st.error(outcome["error"])
                return
            response = outcome["response"]
            status.update(label=f"{INTENTIONS.get(response['intention'], '')} · "
                                f"réponse en {response['timings'].get('total_s', '?')} s", state="complete")
            number = len(st.session_state.messages)
            response_details(response, key=f"msg{number}")
            st.session_state.messages.append({"question": question, "answer": text or response["answer"],
                                              "response": response})


def assistant_tab():
    st.session_state.setdefault("messages", [])
    history = st.container()         # messages are drawn here, ABOVE the input box
    question = st.chat_input("Pose ta question sur les bâtiments de l'Essonne…", max_chars=500, key="chat")
    question = question or st.session_state.pop("pending_question", None)
    with history:
        if not st.session_state.messages and not question:
            st.info("Pose une question en français sur les bâtiments de l'Essonne : une adresse, "
                    "un DPE, des statistiques, le sens d'un indicateur… "
                    "ou clique sur un exemple dans la barre de gauche.")
        for number, message in enumerate(st.session_state.messages):
            with st.chat_message("user"):
                st.markdown(message["question"])
            with st.chat_message("assistant"):
                response = message["response"]
                st.caption(f"{INTENTIONS.get(response['intention'], '')} · "
                           f"réponse en {response['timings'].get('total_s', '?')} s")
                st.markdown(message["answer"])
                response_details(response, key=f"msg{number}")

    if question:
        ask(question, history)


# ---------------------------------------------------------------------------
# Tabs 2 and 3: search and statistics (no LLM: instant)
# ---------------------------------------------------------------------------

def filter_widgets(prefix):
    """Filters shared by the search and statistics forms. Returns only the filled ones."""
    m = meta()
    c1, c2, c3 = st.columns(3)
    commune = c1.selectbox("Commune", m["communes"], index=None, placeholder="Toutes", key=f"{prefix}_commune")
    usage = c2.selectbox("Usage", m["usages"], index=None, placeholder="Tous", key=f"{prefix}_usage")
    dpe = c3.multiselect("Étiquettes DPE", m["dpe_classes"], placeholder="Toutes", key=f"{prefix}_dpe")
    c4, c5, c6 = st.columns(3)
    annee_min = c4.number_input("Construit à partir de", 1000, 2030, value=None, step=1,
                                placeholder="ex. 1950", key=f"{prefix}_min")
    annee_max = c5.number_input("Construit jusqu'en", 1000, 2030, value=None, step=1,
                                placeholder="ex. 1974", key=f"{prefix}_max")
    c6.write("")
    monument = c6.checkbox("Monuments historiques uniquement", key=f"{prefix}_mh")
    filters = {"commune": commune, "usage_principal": usage, "dpe_classes": dpe or None,
               "annee_min": annee_min, "annee_max": annee_max,
               "monument_historique": True if monument else None}
    return {k: v for k, v in filters.items() if v is not None}


def search_tab():
    st.markdown("Recherche directe dans les fiches (sens + mots exacts), **sans LLM : résultat immédiat**.")
    with st.form("search_form"):
        query = st.text_input("Que cherches-tu ?", max_chars=300, key="search_query",
                              placeholder="ex. « maison en meulière chauffée au fioul » ou « 6 rue Maurice Utrillo Massy »")
        filters = filter_widgets("search")
        limit = st.slider("Nombre de résultats", 1, 20, 10, key="search_limit")
        submitted = st.form_submit_button("Rechercher", type="primary", key="search_submit")
    if submitted:
        try:
            st.session_state.search_result = api().search({"query": query, "limit": limit, **filters})
        except APIError as error:
            st.error(str(error))
            return

    result = st.session_state.get("search_result")
    if not result:
        return
    for warning in result["warnings"]:
        st.caption(f"⚠️ {warning}")
    hits = result["hits"]
    if not hits:
        return
    left, right = st.columns([3, 2])
    with left:
        building_map(hits, key="search_map")
    with right:
        sources_view(hits)

    st.subheader("Toutes les données d'un bâtiment")
    choice = st.selectbox("Bâtiment", range(len(hits)), index=None, placeholder="Choisis un bâtiment…",
                          format_func=lambda i: f"[{i + 1}] {hits[i]['titre']}", key="building_choice")
    if choice is not None:
        try:
            building = api().building(hits[choice]["doc_id"])
        except APIError as error:
            st.error(str(error))
            return
        rows = [{"Champ": name.replace("_", " "), "Valeur": str(value)}
                for name, value in building.items() if name != "texte"]
        st.dataframe(rows, hide_index=True, height=420, key="building_table")


def stats_tab():
    st.markdown("Statistiques calculées directement dans la base, **sans LLM : résultat immédiat**.")
    m = meta()
    with st.form("stats_form"):
        c1, c2 = st.columns(2)
        measure = c1.selectbox("Mesure", list(m["mesures"]), format_func=m["mesures"].get, key="stats_measure")
        grouping = c2.selectbox("Regrouper par", [None, *m["regroupements"]], key="stats_group",
                                format_func=lambda g: "Pas de regroupement (un seul chiffre)" if g is None
                                else m["regroupements"][g])
        filters = filter_widgets("stats")
        submitted = st.form_submit_button("Calculer", type="primary", key="stats_submit")
    if submitted:
        try:
            st.session_state.stats_result = api().stats(
                {"mesure": measure, "regrouper_par": grouping, "filtres": filters})
        except APIError as error:
            st.error(str(error))
            return
    if st.session_state.get("stats_result"):
        statistics_view(st.session_state.stats_result, key="stats_tab")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

try:
    meta()
except APIError as error:
    st.title("🏠 BDNB Essonne")
    st.error(str(error))
    if st.button("Réessayer"):
        st.rerun()
    st.stop()

sidebar()
tab_chat, tab_search, tab_stats = st.tabs(["💬 Assistant", "🔎 Recherche", "📊 Statistiques"])
with tab_chat:
    assistant_tab()
with tab_search:
    search_tab()
with tab_stats:
    stats_tab()
