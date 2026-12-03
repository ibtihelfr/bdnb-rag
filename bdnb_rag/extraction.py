"""Rule-based extraction of search filters from a French question.

Measured in step 9: the small local LLM forgot the commune in most building searches and
invented usage filters ("maison" for an apartment building). These filters follow simple
patterns, or come from a closed list (194 communes), so plain Python extracts them reliably
and instantly. The LLM keeps the parts that need understanding (intention, measure, grouping).
"""

import re

from bdnb_rag.retriever import normalize

# Words that never identify a commune on their own (first words of compound names)
_NOT_ALIASES = {"saint", "sainte", "les", "le", "la", "villiers", "boissy", "villeneuve",
                "chatillon", "vert", "bois", "fontenay", "saint-germain", "longpont"}

USAGE_WORDS = {
    "Résidentiel individuel": ["maison", "maisons", "pavillon", "pavillons"],
    "Résidentiel collectif": ["immeuble", "immeubles", "appartement", "appartements",
                              "collectif", "collectifs", "copropriete", "coproprietes"],
    "Tertiaire": ["bureau", "bureaux", "commerce", "commerces", "tertiaire"],
}

GROUPING_WORDS = [            # checked in this order
    ("chauffag", "chauffage_energie"),
    ("etiquette", "dpe_classe"), ("dpe", "dpe_classe"), ("classe energ", "dpe_classe"),
    ("materiau", "materiau_murs"), ("murs", "materiau_murs"),
    ("periode", "periode_construction"), ("epoque", "periode_construction"),
    ("argile", "risque_argile"),
    ("usage", "usage_principal"),
    ("commune", "commune"), ("ville", "commune"),
]

_LETTERS = r"[a-g](?:\s*(?:,|/|ou|et|a)\s*[a-g])*"
DPE_RE = re.compile(rf"\b(?:dpe|classe[es]*|etiquette[s]?|note|lettre)\s*(?:energie\s*)?(?:en\s*)?({_LETTERS})\b")
DPE_RE_AFTER = re.compile(rf"\b({_LETTERS})\s*(?:au\s*)?dpe\b")


class FilterExtractor:

    def __init__(self, communes):
        """communes: list of official commune names."""
        self.patterns = {}
        first_words = {}
        for name in communes:
            key = normalize(name)
            self.patterns[key] = name
            first = key.split()[0]
            first_words.setdefault(first, []).append(name)
        # "Évry" -> "Évry-Courcouronnes", "Corbeil" -> "Corbeil-Essonnes" (if unambiguous)
        for first, names in first_words.items():
            if len(names) == 1 and len(first) >= 4 and first not in _NOT_ALIASES:
                self.patterns.setdefault(first, names[0])
        # longest names first: "Saint-Michel-sur-Orge" before "Orge"
        self.ordered = sorted(self.patterns, key=len, reverse=True)

    def commune(self, text):
        padded = f" {text} "
        for key in self.ordered:
            if f" {key} " in padded:
                return self.patterns[key]
        return None

    @staticmethod
    def dpe_classes(text):
        letters = set()
        for regex in (DPE_RE, DPE_RE_AFTER):
            for match in regex.finditer(text):
                letters |= set(re.findall(r"\b[a-g]\b", match.group(1)))
        if "passoire" in text:
            letters |= {"f", "g"}
        return sorted(l.upper() for l in letters)

    @staticmethod
    def years(text):
        annee_min = annee_max = None
        if m := re.search(r"\bentre\s+(\d{4})\s+et\s+(\d{4})\b", text):
            return int(m.group(1)), int(m.group(2))
        if m := re.search(r"\bannees?\s+(\d{2})\b", text):              # "années 60"
            start = 1900 + int(m.group(1))
            return start, start + 9
        if m := re.search(r"\bannees?\s+(1[89]\d0|20[0-2]0)\b", text):    # "années 1960"
            return int(m.group(1)), int(m.group(1)) + 9
        if m := re.search(r"\b(?:avant|anterieur[es]* a)\s+(\d{4})\b", text):
            annee_max = int(m.group(1)) - 1
        if m := re.search(r"\b(?:apres|depuis|posterieur[es]* a|a partir de)\s+(\d{4})\b", text):
            annee_min = int(m.group(1)) + (0 if "depuis" in m.group(0) or "partir" in m.group(0) else 1)
        if m := re.search(r"\b(?:construit[es]*|bati[es]*|datant de|de)\s+(1[5-9]\d\d|20[0-2]\d)\b", text):
            if annee_min is None and annee_max is None:
                annee_min = annee_max = int(m.group(1))
        return annee_min, annee_max

    @staticmethod
    def usage(text):
        words = set(text.split())
        found = [usage for usage, keys in USAGE_WORDS.items() if words & set(keys)]
        return found[0] if len(found) == 1 else None

    @staticmethod
    def grouping(text):
        if not re.search(r"\b(repartition|par|selon|chaque|compar\w*|quelle commune|quelles communes|"
                         r"quelle ville|classement)\b", text):
            return None
        for word, grouping in GROUPING_WORDS:
            if word in text:
                return grouping
        return None

    def extract(self, question):
        text = normalize(question)
        annee_min, annee_max = self.years(text)
        return {
            "commune": self.commune(text),
            "code_postal": (m.group(0) if (m := re.search(r"\b91\d{3}\b", text)) else None),
            "usage_principal": self.usage(text),
            "dpe_classes": self.dpe_classes(text) or None,
            "annee_min": annee_min,
            "annee_max": annee_max,
            "monument_historique": True if re.search(r"monuments? historiques?|classes? monument", text) else None,
        }
