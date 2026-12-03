"""Statistics over the `batiment` table, for questions vector search can't answer
("how many...", "average...", "distribution of...").

The LLM never writes SQL: it only picks a MEASURE and a GROUPING from the whitelists
below, plus filters. Python builds the SQL with bound parameters. A small local model
writes wrong SQL too often, and free SQL from a model is a security risk anyway.
"""

# measure name -> (SQL aggregate, column that must be known for the measure, unit)
MEASURES = {
    "nombre_batiments": ("count(*)", None, "bâtiments"),
    "nombre_logements": ("sum(nb_logements)", "nb_logements", "logements"),
    "annee_construction_moyenne": ("round(avg(annee_construction))", "annee_construction", ""),
    "annee_construction_mediane": ("median(annee_construction)", "annee_construction", ""),
    "prix_m2_median": ("round(median(dvf_prix_m2_median))", "dvf_prix_m2_median", "€/m²"),
    "consommation_energie_moyenne": ("round(avg(dpe_conso_kwhep_m2_an))", "dpe_conso_kwhep_m2_an",
                                     "kWhep/m²/an"),
    "hauteur_moyenne": ("round(avg(hauteur_max_m), 1)", "hauteur_max_m", "m"),
    "nombre_passoires_thermiques": ("count(*) FILTER (WHERE dpe_classe IN ('F', 'G'))", "dpe_classe",
                                    "bâtiments en DPE F ou G"),
    "part_passoires_thermiques": (
        "round(100.0 * count(*) FILTER (WHERE dpe_classe IN ('F', 'G')) / nullif(count(dpe_classe), 0), 1)",
        "dpe_classe", "% des bâtiments ayant un DPE"),
}

# grouping name -> column of `batiment`
GROUPINGS = {
    "commune": "commune",
    "dpe_classe": "dpe_classe",
    "usage_principal": "usage_principal",
    "periode_construction": "periode_construction",
    "materiau_murs": "materiau_murs",
    "chauffage_energie": "chauffage_energie",
    "risque_argile": "risque_argile",
}

MAX_GROUPS = 15


def build_where(filters, retriever):
    """Turn the plan's filters into a SQL WHERE clause with bound parameters."""
    clauses, params, applied, warnings = [], [], {}, []

    if filters.get("commune"):
        resolved = retriever.resolve_commune(filters["commune"])
        if resolved:
            name, code = resolved
            clauses.append("code_commune = ?")
            params.append(code)
            applied["commune"] = name
        else:
            warnings.append(f"Commune '{filters['commune']}' inconnue dans la base (département 91) : filtre ignoré.")
    if filters.get("code_postal"):
        clauses.append("code_postal = ?")
        params.append(filters["code_postal"])
        applied["code_postal"] = filters["code_postal"]
    if filters.get("usage_principal"):
        clauses.append("usage_principal = ?")
        params.append(filters["usage_principal"])
        applied["usage_principal"] = filters["usage_principal"]
    if filters.get("dpe_classes"):
        clauses.append("dpe_classe IN (SELECT unnest(?))")
        params.append(list(filters["dpe_classes"]))
        applied["dpe_classes"] = list(filters["dpe_classes"])
    if filters.get("annee_min"):
        clauses.append("annee_construction >= ?")
        params.append(filters["annee_min"])
        applied["annee_min"] = filters["annee_min"]
    if filters.get("annee_max"):
        clauses.append("annee_construction <= ?")
        params.append(filters["annee_max"])
        applied["annee_max"] = filters["annee_max"]
    if filters.get("monument_historique") is not None:
        clauses.append("monument_historique = ?")
        params.append(filters["monument_historique"])
        applied["monument_historique"] = filters["monument_historique"]

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params, applied, warnings


def compute_stats(retriever, measure, grouping=None, filters=None):
    """Run one whitelisted aggregate. Returns a dict ready to show to the LLM and the user."""
    filters = filters or {}
    if measure not in MEASURES:
        measure = "nombre_batiments"
    aggregate, needed_column, unit = MEASURES[measure]
    where, params, applied, warnings = build_where(filters, retriever)

    # How many buildings actually have the information: an average over 17% of buildings
    # (DPE) must be presented as such, not as a fact about all buildings.
    coverage = f"count({needed_column})" if needed_column else "count(*)"

    if grouping in GROUPINGS:
        column = GROUPINGS[grouping]
        order = "groupe" if grouping == "dpe_classe" else "valeur DESC NULLS LAST"
        sql = (f"SELECT coalesce({column}::VARCHAR, 'non renseigné') AS groupe, {aggregate} AS valeur, "
               f"count(*) AS nb_batiments, {coverage} AS nb_avec_info "
               f"FROM batiment {where} GROUP BY 1 ORDER BY {order} LIMIT {MAX_GROUPS}")
    else:
        grouping = None
        sql = (f"SELECT {aggregate} AS valeur, count(*) AS nb_batiments, {coverage} AS nb_avec_info "
               f"FROM batiment {where}")

    cursor = retriever.db.cursor()
    rows = cursor.execute(sql, params).fetchall()
    columns = [d[0] for d in cursor.description]

    return {
        "mesure": measure,
        "unite": unit,
        "regroupement": grouping,
        "filtres": applied,
        "avertissements": warnings,
        "colonnes": columns,
        "lignes": [list(r) for r in rows],
        "sql": sql,
        "parametres": params,
    }


# Human-readable name of each measure: a small model understands
# "Nombre de passoires thermiques (DPE F ou G)" much better than "valeur".
MEASURE_LABELS = {
    "nombre_batiments": "Nombre de bâtiments",
    "nombre_logements": "Nombre de logements",
    "annee_construction_moyenne": "Année de construction moyenne",
    "annee_construction_mediane": "Année de construction médiane",
    "prix_m2_median": "Prix médian au m² (ventes DVF, en €/m²)",
    "consommation_energie_moyenne": "Consommation d'énergie moyenne du DPE (kWhep/m²/an)",
    "hauteur_moyenne": "Hauteur moyenne (m)",
    "nombre_passoires_thermiques": "Nombre de passoires thermiques (bâtiments en DPE F ou G)",
    "part_passoires_thermiques": "Part de passoires thermiques parmi les bâtiments ayant un DPE (%)",
}
GROUP_LABELS = {
    "commune": "Commune", "dpe_classe": "Étiquette DPE", "usage_principal": "Usage",
    "periode_construction": "Période de construction", "materiau_murs": "Matériau des murs",
    "chauffage_energie": "Énergie de chauffage", "risque_argile": "Risque argile",
}


def _fmt(value):
    if value is None:
        return "non disponible"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{value:,}".replace(",", " ") if isinstance(value, (int, float)) else str(value)


def format_stats(result):
    """Plain-French description of a statistics result, for the LLM and the UI."""
    label = MEASURE_LABELS.get(result["mesure"], result["mesure"])
    filters = result["filtres"]
    scope = ", ".join(f"{k} = {v}" for k, v in filters.items()) if filters else "tout le département de l'Essonne (91)"
    lines = [f"Statistique calculée sur la base BDNB. Périmètre : {scope}."]
    for warning in result["avertissements"]:
        lines.append(f"Avertissement : {warning}")

    if result["regroupement"] is None:
        value, nb_batiments, nb_avec_info = result["lignes"][0]
        lines.append(f"RÉSULTAT : {label} = {_fmt(value)}.")
        lines.append(f"Calculé sur {_fmt(nb_avec_info)} bâtiments pour lesquels l'information est connue, "
                     f"parmi {_fmt(nb_batiments)} bâtiments dans le périmètre.")
    else:
        group = GROUP_LABELS.get(result["regroupement"], result["regroupement"])
        lines.append(f"RÉSULTAT par {group.lower()} (au plus {MAX_GROUPS} lignes) :")
        lines.append(f"| {group} | {label} | Bâtiments dans le périmètre | Bâtiments avec l'information |")
        lines.append("|---|---|---|---|")
        for groupe, value, nb_batiments, nb_avec_info in result["lignes"]:
            lines.append(f"| {groupe} | {_fmt(value)} | {_fmt(nb_batiments)} | {_fmt(nb_avec_info)} |")
    return "\n".join(lines)
