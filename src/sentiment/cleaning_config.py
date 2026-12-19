# Parametrage du nettoyage pour la classification des sentiments (partie A).
# Ici, on choisit les traitements a appliquer. Le nettoyage est fait dans
# text_cleaning.py.

# Toutes les options sont desactivees par defaut : on active seulement
# les traitements dont on a besoin pour une experience.
OPTIONS_PAR_DEFAUT = {
    # Texte de depart : commentaire original ou nettoyage leger fait en R.
    "colonne_source": "review_clean",

    "supprimer_html": False,
    "normaliser_unicode": False,
    "supprimer_urls": False,
    "minuscules": False,
    "gestion_emojis": "garder",  # garder, supprimer ou convertir
    "developper_contractions": False,
    "reduire_repetitions": False,
    "supprimer_ponctuation": False,
    "corriger_orthographe": False,  # option experimentale, non activee par defaut
    "supprimer_mots_vides": False,
    "lemmatiser": False,
    "normaliser_espaces": False,
}

COLONNES_SOURCE = {"review", "review_clean"}
MODES_EMOJIS = {"garder", "supprimer", "convertir"}


def verifier_config(config):
    """Verifie que les options et leurs valeurs sont correctes."""
    if not isinstance(config, dict):
        raise TypeError("La configuration doit etre un dictionnaire.")

    inconnues = set(config) - set(OPTIONS_PAR_DEFAUT)
    if inconnues:
        raise ValueError(f"Options inconnues : {sorted(inconnues)}")

    manquantes = set(OPTIONS_PAR_DEFAUT) - set(config)
    if manquantes:
        raise ValueError(
            f"Options manquantes : {sorted(manquantes)}. "
            "Utilise creer_config() ou obtenir_config()."
        )

    if config["colonne_source"] not in COLONNES_SOURCE:
        raise ValueError("colonne_source doit valoir 'review' ou 'review_clean'.")

    if config["gestion_emojis"] not in MODES_EMOJIS:
        raise ValueError(
            "gestion_emojis doit valoir 'garder', 'supprimer' ou 'convertir'."
        )

    for nom, valeur in config.items():
        if nom not in {"colonne_source", "gestion_emojis"} and type(valeur) is not bool:
            raise ValueError(f"L'option '{nom}' doit valoir True ou False.")


def creer_config(**options):
    """Cree une configuration en partant des options par defaut."""
    config = {**OPTIONS_PAR_DEFAUT, **options}
    verifier_config(config)
    return config


# Profils de depart : ils pourront etre ajustes selon les resultats obtenus.
CONFIGS = {
    # Commentaire original : aucun traitement supplementaire.
    "brut": creer_config(colonne_source="review"),

    # Nettoyage leger deja effectue en R avec str_squish().
    "leger": creer_config(colonne_source="review_clean"),

    # Nettoyage intermediaire : on retire les elements techniques, mais on
    # garde les emojis, la ponctuation et les mots qui portent le sentiment.
    "intermediaire": creer_config(
        colonne_source="review_clean",
        supprimer_html=True,
        normaliser_unicode=True,
        supprimer_urls=True,
        minuscules=True,
        developper_contractions=True,
        normaliser_espaces=True,
    ),

    # Nettoyage avance : ces traitements plus forts sont a tester, pas a
    # considerer automatiquement comme meilleurs.
    "avance": creer_config(
        colonne_source="review_clean",
        supprimer_html=True,
        normaliser_unicode=True,
        supprimer_urls=True,
        minuscules=True,
        gestion_emojis="convertir",
        developper_contractions=True,
        reduire_repetitions=True,
        supprimer_ponctuation=True,
        supprimer_mots_vides=True,
        lemmatiser=True,
        normaliser_espaces=True,
    ),
}


def obtenir_config(nom, **modifications):
    """Recupere un profil et permet de modifier quelques options."""
    if nom not in CONFIGS:
        raise ValueError(
            f"Configuration inconnue : {nom!r}. Choix possibles : {list(CONFIGS)}"
        )

    config = {**CONFIGS[nom], **modifications}
    verifier_config(config)
    return config


def decrire_config(config):
    """Donne un resume simple des traitements actifs."""
    verifier_config(config)
    actives = [nom for nom, valeur in config.items() if valeur is True]
    return (
        f"source={config['colonne_source']} | emojis={config['gestion_emojis']} | "
        f"traitements actifs : {', '.join(actives) if actives else 'aucun'}"
    )
