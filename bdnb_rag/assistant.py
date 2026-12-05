"""Step 9 - The assistant: question -> plan -> retrieval / statistics -> answer.

    question ──► rules (Python)  : filters  (commune, DPE, years, usage, monument)
             ──► LLM planner     : intention, text to search, measure, grouping (JSON form)
             ──► Python          : hybrid search (step 8) or whitelisted SQL statistics
             ──► LLM writer      : short French answer from the data, citing sources

Why this split? Measured on qwen3:4b-instruct (CPU):
  - the model reliably understands WHAT is asked (intention, measure)...
  - ...but often forgets or invents filters (commune missing, "maison" for an apartment
    building). Filters follow simple patterns / a closed list -> rules do it perfectly.
  - writing is the bottleneck (~6 tokens/s): a 4-field form is much faster than 11 fields.
"""

from dataclasses import asdict, dataclass, field
import json
import re
import time
from typing import Literal

from pydantic import BaseModel, Field

from bdnb_rag.extraction import FilterExtractor
from bdnb_rag.llm import make_llm
from bdnb_rag.retriever import Retriever, normalize
from bdnb_rag.stats import GROUPINGS, MEASURES, compute_stats, format_stats

BUILDING_ID_RE = re.compile(r"bdnb-bg-[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{4}", re.IGNORECASE)
MAX_SOURCES = 4      # fiches given to the LLM: more = slower answer on a CPU
PASSOIRE_MEASURES = {"nombre_passoires_thermiques", "part_passoires_thermiques"}
OFF_TOPIC_ANSWER = ("Je suis spécialisé dans les bâtiments de l'Essonne (91) : adresses, "
                    "performance énergétique (DPE), risques, patrimoine, statistiques... "
                    "Pose-moi une question sur ces sujets.")


# ---------------------------------------------------------------------------
# 1. The plan: the small form the LLM fills (JSON schema enforced by the LLM server)
# ---------------------------------------------------------------------------

class Plan(BaseModel):
    intention: Literal["recherche_batiments", "statistiques", "documentation", "hors_sujet"]
    texte_recherche: str = Field("", description="ce qu'on cherche (description ou adresse)")
    mesure: Literal[("",) + tuple(MEASURES)] = ""
    regrouper_par: Literal[("",) + tuple(GROUPINGS)] = ""


PLANNER_PROMPT = f"""Tu analyses des questions sur les bâtiments du département de l'Essonne (91), \
issues de la Base de Données Nationale des Bâtiments (BDNB). Tu ne réponds PAS à la question : \
tu remplis uniquement le formulaire JSON demandé, avec seulement les champs utiles.

intention :
- "recherche_batiments" : trouver ou décrire des bâtiments précis (une adresse, un type de bâtiment...)
- "statistiques" : compter, moyenne, médiane, part, répartition, classement ("combien", "moyenne", "quelle commune a le plus")
- "documentation" : sens d'un terme ou d'un indicateur (DPE, ITE, aléa argile, passoire thermique...)
- "hors_sujet" : sans rapport avec les bâtiments
Les monuments, églises, écoles, mairies, gares, commerces, logements... sont des bâtiments : jamais "hors_sujet".

texte_recherche : ce qu'il faut chercher, avec les mots de la question. Pour une adresse, l'adresse complète.
mesure (statistiques) : {", ".join(MEASURES)}.
  Compter des maisons, immeubles ou bâtiments = "nombre_batiments" ; "nombre_logements" seulement si on parle de logements.
regrouper_par (répartition, comparaison, classement) : {", ".join(GROUPINGS)}.
"""

PLANNER_EXAMPLES = [
    ("Quelles maisons en meulière chauffées au fioul y a-t-il à Montgeron ?",
     {"intention": "recherche_batiments", "texte_recherche": "maison en meulière chauffée au fioul"}),
    ("Quelle est l'étiquette énergie du 3 avenue de la République à Palaiseau ?",
     {"intention": "recherche_batiments", "texte_recherche": "3 avenue de la République Palaiseau"}),
    ("Combien de passoires thermiques à Massy ?",
     {"intention": "statistiques", "mesure": "nombre_passoires_thermiques"}),
    ("Combien de maisons construites avant 1950 à Palaiseau ?",
     {"intention": "statistiques", "mesure": "nombre_batiments"}),
    ("Quelle est la répartition des étiquettes DPE des immeubles d'Évry ?",
     {"intention": "statistiques", "mesure": "nombre_batiments", "regrouper_par": "dpe_classe"}),
    ("Quelles communes ont les prix au m² les plus élevés ?",
     {"intention": "statistiques", "mesure": "prix_m2_median", "regrouper_par": "commune"}),
    ("Que veut dire ITE dans un DPE ?",
     {"intention": "documentation", "texte_recherche": "ITE isolation thermique par l'extérieur"}),
    ("Donne-moi une recette de crêpes",
     {"intention": "hors_sujet"}),
]


def search_text_is_grounded(search_text, question):
    """Guard against a classic small-model error: copying words from the few-shot examples
    ("maison en meulière" for a question that never mentions meulière). The search text is
    kept only if ALL its significant words (>= 4 letters, compared on their first 5 letters
    to tolerate plurals) come from the question."""
    question_words = {w[:5] for w in normalize(question).split() if len(w) >= 4}
    search_words = [w[:5] for w in normalize(search_text).split() if len(w) >= 4]
    return all(w in question_words for w in search_words)


ANSWER_PROMPT = """Tu es un assistant expert du bâtiment et de l'énergie pour le département de \
l'Essonne (91). Tu t'appuies sur la Base de Données Nationale des Bâtiments (BDNB).

Règles :
1. Réponds UNIQUEMENT avec les informations des DONNÉES fournies. N'invente aucun chiffre, aucune adresse.
2. Pour des fiches de bâtiments numérotées, cite-les avec leur numéro entre crochets, par exemple [1].
3. Pour une statistique, donne le RÉSULTAT exact et précise sur combien de bâtiments il est calculé.
4. Si les données ne répondent qu'en partie, donne ce qu'elles contiennent (avec les numéros des fiches) puis dis en une phrase ce qui manque. Si elles ne contiennent rien d'utile, dis-le en une phrase.
5. N'ajoute AUCUNE remarque ou avertissement de ton invention (fraîcheur ou limites des données...) : uniquement les avertissements écrits dans les DONNÉES.
6. Va droit au but : 2 à 5 phrases en français, sans titre, sans phrase de conclusion."""


# ---------------------------------------------------------------------------
# 2. The response object (what the API / UI will receive)
# ---------------------------------------------------------------------------

@dataclass
class AssistantResponse:
    question: str
    answer: str
    intention: str
    plan: dict = field(default_factory=dict)          # LLM plan + rule-based filters
    sources: list = field(default_factory=list)       # buildings / docs used, with metadata
    statistics: dict | None = None
    warnings: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# 3. The assistant
# ---------------------------------------------------------------------------

class Assistant:

    def __init__(self, retriever=None, llm=None):
        self.retriever = retriever or Retriever()
        self.llm = llm or make_llm()
        communes = [name for name, _ in self.retriever._communes.values()]
        self.extractor = FilterExtractor(communes)

    # -- stage 1: understand the question
    def plan(self, question):
        """Returns (plan from the LLM, filters from the rules)."""
        messages = [{"role": "system", "content": PLANNER_PROMPT}]
        for example_question, example_plan in PLANNER_EXAMPLES:
            messages.append({"role": "user", "content": example_question})
            messages.append({"role": "assistant",
                             "content": json.dumps(example_plan, ensure_ascii=False, separators=(",", ":"))})
        messages.append({"role": "user", "content": question})
        plan = Plan.model_validate(self.llm.chat(messages, schema=Plan.model_json_schema(), temperature=0))

        if (plan.intention == "recherche_batiments" and plan.texte_recherche
                and not search_text_is_grounded(plan.texte_recherche, question)):
            plan.texte_recherche = question     # invented words -> search with the question itself

        filters = self.extractor.extract(question)
        # Safety net, measured in step 11: the small model classified "Quels monuments
        # historiques y a-t-il à Étampes ?" as off-topic. If the rules recognised a commune,
        # a DPE label, a usage or "monument historique", the question IS about buildings.
        if plan.intention == "hors_sujet" and any(v is not None for v in filters.values()):
            plan.intention, plan.texte_recherche = "recherche_batiments", question
        if plan.intention == "statistiques":
            rule_grouping = self.extractor.grouping(normalize(question))
            if rule_grouping:
                plan.regrouper_par = rule_grouping
            plan.mesure = plan.mesure or "nombre_batiments"
            # "Which commune has the most passoires?" counts F/G: filtering on F/G as well
            # would make a share of passoires = 100 % everywhere.
            if plan.mesure in PASSOIRE_MEASURES:
                filters["dpe_classes"] = None
        return plan, filters

    # -- stage 3: write the answer
    def _answer_messages(self, question, data):
        return [
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": f"QUESTION : {question}\n\nDONNÉES :\n{data}" + (
                # Measured in step 11: the rule in the system prompt alone was sometimes
                # forgotten. A small model follows the LAST instruction it read best.
                "\n\nCite chaque fiche utilisée avec son numéro entre crochets, par exemple [1]."
                if "[1]" in data else "")},
        ]

    def write_answer(self, question, data):
        return self.llm.chat(self._answer_messages(question, data), temperature=0.2)

    def write_answer_stream(self, question, data):
        yield from self.llm.chat_stream(self._answer_messages(question, data), temperature=0.2)

    # -- the whole pipeline, split in stages so ask() and ask_stream() share them
    def _understand(self, question):
        """Stage 1. Returns (response skeleton, plan, filters). plan is None for the shortcut."""
        building_id = BUILDING_ID_RE.search(question)
        if building_id:                       # shortcut: an identifier needs no planning
            response = AssistantResponse(question=question, answer="", intention="detail_batiment",
                                         plan={"batiment_id": building_id.group(0)})
            return response, None, {}

        start = time.time()
        plan, filters = self.plan(question)
        response = AssistantResponse(
            question=question, answer="", intention=plan.intention,
            plan={**plan.model_dump(), "filtres": {k: v for k, v in filters.items() if v is not None}},
        )
        response.timings["plan_s"] = round(time.time() - start, 1)
        return response, plan, filters

    def _execute(self, response, plan, filters):
        """Stage 2, deterministic (no LLM): fills sources / statistics / warnings and returns
        the DATA text the LLM will read. Returns None when the answer is fixed (no LLM needed)."""
        step = time.time()

        if response.intention == "detail_batiment":
            building_id = response.plan["batiment_id"]
            building = self.retriever.get_building(building_id)
            if building is None:
                response.answer = f"Je ne trouve pas le bâtiment {building_id} dans la base (département 91)."
                return None
            response.sources = [{"doc_id": building_id, "score": 1.0,
                                 "titre": building.get("adresse") or building.get("commune"),
                                 "texte": building["texte"], "metadata": building}]
            data = f"[1] {building_id}\n{building['texte']}"

        elif response.intention == "hors_sujet":
            response.answer = OFF_TOPIC_ANSWER
            return None

        elif response.intention == "statistiques":
            stats = compute_stats(self.retriever, plan.mesure, plan.regrouper_par or None, filters)
            response.statistics = stats
            response.warnings = stats["avertissements"]
            data = format_stats(stats)

        elif response.intention == "documentation":
            result = self.retriever.search_documentation(plan.texte_recherche or response.question, limit=3)
            response.sources = [asdict(h) for h in result.hits]
            data = self._numbered(result.hits)

        else:   # recherche_batiments
            result = self.retriever.search_buildings(plan.texte_recherche or response.question,
                                                     limit=MAX_SOURCES, **filters)
            response.sources = [asdict(h) for h in result.hits]
            response.warnings = result.warnings
            data = self._numbered(result.hits)
            if result.filters:
                data = f"Filtres appliqués à la recherche : {result.filters}\n\n" + data
            if result.warnings:
                data = "Avertissements : " + " ; ".join(result.warnings) + "\n\n" + data

        response.timings["retrieval_s"] = round(time.time() - step, 2)
        return data

    def ask(self, question):
        """Full answer at once (CLI, POST /ask)."""
        start = time.time()
        response, plan, filters = self._understand(question)
        data = self._execute(response, plan, filters)
        if data is not None:
            step = time.time()
            response.answer = self.write_answer(question, data)
            response.timings["answer_s"] = round(time.time() - step, 1)
        response.timings["total_s"] = round(time.time() - start, 1)
        return response

    def ask_stream(self, question):
        """Same pipeline, as a sequence of events (POST /ask/stream, the UI):
            {"type": "plan", ...}      what the assistant understood        (after ~5 s)
            {"type": "context", ...}   sources / statistics it found        (a few ms later)
            {"type": "token", ...}     the answer, piece by piece           (~6 tokens/s)
            {"type": "done", ...}      the complete response, as with ask()
        """
        start = time.time()
        response, plan, filters = self._understand(question)
        yield {"type": "plan", "intention": response.intention, "plan": response.plan}

        data = self._execute(response, plan, filters)
        yield {"type": "context", "sources": response.sources, "statistics": response.statistics,
               "warnings": response.warnings}

        if data is None:
            yield {"type": "token", "text": response.answer}
        else:
            step, pieces = time.time(), []
            for piece in self.write_answer_stream(question, data):
                pieces.append(piece)
                yield {"type": "token", "text": piece}
            response.answer = "".join(pieces).strip()
            response.timings["answer_s"] = round(time.time() - step, 1)
        response.timings["total_s"] = round(time.time() - start, 1)
        yield {"type": "done", "response": response.to_dict()}

    # -- helpers
    @staticmethod
    def _numbered(hits):
        if not hits:
            return "Aucun résultat trouvé."
        return "\n\n".join(f"[{i}] {h.titre}\n{h.texte}" for i, h in enumerate(hits, start=1))
