# Nettoyage parametrable des commentaires pour la classification des sentiments.
# Chaque fonction realise un traitement precis. Le fichier cleaning_config.py
# permet de choisir les traitements a appliquer pour chaque experience.
# Ce fichier ne lit et n'ecrit aucun CSV.

import html
import re
import string
import unicodedata
from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Import compatible avec une execution directe ou un import depuis un autre fichier.
try:
    from .cleaning_config import CONFIGS, decrire_config, verifier_config
except ImportError:
    from cleaning_config import CONFIGS, decrire_config, verifier_config


# Ces mots changent ou precisent le sentiment. On les garde lors du retrait
# des mots vides : "not good" n'a pas le meme sens que "good".
NEGATIONS = {
    "no", "not", "nor", "never", "none", "nobody", "noone", "nothing",
    "nowhere", "neither", "cannot", "without"
}

# Ces mots donnent une intensite ou marquent une opposition dans un avis.
INTENSIFICATEURS = {
    "very", "too", "so", "really", "quite", "pretty", "extremely",
    "highly", "super", "barely", "hardly", "much", "more", "most",
    "less", "least"
}
MOTS_OPPOSITION = {"but", "however", "although", "though", "yet", "except"}
MOTS_A_CONSERVER = NEGATIONS | INTENSIFICATEURS | MOTS_OPPOSITION
MOTS_VIDES = set(ENGLISH_STOP_WORDS) - MOTS_A_CONSERVER


# ----------------------------------------------------------------------
# Expressions utilisees par les fonctions
# ----------------------------------------------------------------------
BALISES_HTML = re.compile(r"</?[a-zA-Z][^>]*>")
URLS = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)

# Caracteres qui accompagnent les emojis (variation, liaison, couleur de peau).
RESTES_EMOJIS = re.compile(r"[\uFE0E\uFE0F\u200D\u20E3\U0001F3FB-\U0001F3FF]")
EMOJIS = re.compile(
    "["
    "\\U0001F000-\\U0001FAFF"
    "\\u2300-\\u23FF"
    "\\u2600-\\u27BF"
    "\\u2B00-\\u2BFF"
    "]"
)

# Les smileys faits avec des caracteres classiques sont aussi pris en compte.
EMOTICONS = [
    (":-)", "emoticon_positive"),
    (":)", "emoticon_positive"),
    (":-D", "emoticon_positive"),
    (":D", "emoticon_positive"),
    (";)", "emoticon_positive"),
    ("<3", "emoji_heart"),
    (":-(", "emoticon_negative"),
    (":'(", "emoticon_negative"),
    (":(", "emoticon_negative"),
    (":/", "emoticon_uncertain"),
]

REPETITIONS = re.compile(r"([A-Za-z])\1{2,}", re.IGNORECASE)
PONCTUATION = re.compile(r"[^\w\s]", re.UNICODE)
APOSTROPHES_TYPO = str.maketrans({"’": "'", "‘": "'", "´": "'", "`": "'"})

# On ne met pas de regle generale pour "'s" : elle abimerait des noms comme
# "McDonald's". Seules les contractions reconnues sont developpees.
REGLES_CONTRACTIONS = [
    (re.compile(r"\bcan't\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bain't\b", re.IGNORECASE), "is not"),
    (re.compile(r"\bcannot\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bit's\b", re.IGNORECASE), "it is"),
    (re.compile(r"\bthat's\b", re.IGNORECASE), "that is"),
    (re.compile(r"\bthere's\b", re.IGNORECASE), "there is"),
    (re.compile(r"\bhere's\b", re.IGNORECASE), "here is"),
    (re.compile(r"\bwhat's\b", re.IGNORECASE), "what is"),
    (re.compile(r"\bwho's\b", re.IGNORECASE), "who is"),
    (re.compile(r"\bwhere's\b", re.IGNORECASE), "where is"),
    (re.compile(r"\bhow's\b", re.IGNORECASE), "how is"),
    (re.compile(r"\bhe's\b", re.IGNORECASE), "he is"),
    (re.compile(r"\bshe's\b", re.IGNORECASE), "she is"),
    (re.compile(r"\blet's\b", re.IGNORECASE), "let us"),
    (re.compile(r"\bi'm\b", re.IGNORECASE), "i am"),
    (re.compile(r"\bim\b", re.IGNORECASE), "i am"),
    (re.compile(r"\bdont\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bdoesnt\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bdidnt\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bisnt\b", re.IGNORECASE), "is not"),
    (re.compile(r"\barent\b", re.IGNORECASE), "are not"),
    (re.compile(r"\bwasnt\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bwerent\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bhasnt\b", re.IGNORECASE), "has not"),
    (re.compile(r"\bhavent\b", re.IGNORECASE), "have not"),
    (re.compile(r"\bhadnt\b", re.IGNORECASE), "had not"),
    (re.compile(r"\bcouldnt\b", re.IGNORECASE), "could not"),
    (re.compile(r"\bwouldnt\b", re.IGNORECASE), "would not"),
    (re.compile(r"\bshouldnt\b", re.IGNORECASE), "should not"),
    (re.compile(r"\bmustnt\b", re.IGNORECASE), "must not"),
    (re.compile(r"\bneednt\b", re.IGNORECASE), "need not"),
    (re.compile(r"\bcant\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bwont\b", re.IGNORECASE), "will not"),
    (re.compile(r"\b(\w+)'re\b", re.IGNORECASE), r"\1 are"),
    (re.compile(r"\b(\w+)'ve\b", re.IGNORECASE), r"\1 have"),
    (re.compile(r"\b(\w+)'ll\b", re.IGNORECASE), r"\1 will"),
]
REGLE_NT = re.compile(r"\b(\w+)n't\b", re.IGNORECASE)

# Le correcteur est optionnel. On protege quelques noms et mots frequents
# dans les avis pour limiter les corrections inappropriees.
MOTS_A_NE_PAS_CORRIGER = {
    "mcdonald", "mcdonalds", "mcds", "mcflurry", "mcnugget", "mcnuggets",
    "doordash", "doordasher", "doordashers", "thru", "lmao", "lol", "omg",
    "idk", "tbh", "imo"
}
_correcteur = None


# ----------------------------------------------------------------------
# Les fonctions de nettoyage
# ----------------------------------------------------------------------
def supprimer_html(texte):
    # On decode les entites HTML avant de retirer les balises.
    texte = html.unescape(texte)
    return BALISES_HTML.sub(" ", texte)


def normaliser_unicode(texte):
    # On uniformise les caracteres Unicode et les apostrophes typographiques.
    texte = unicodedata.normalize("NFKC", texte)
    return texte.translate(APOSTROPHES_TYPO)


def supprimer_urls(texte):
    return URLS.sub(" ", texte)


def gerer_emojis(texte, mode):
    if mode == "garder":
        return texte

    # On remplace aussi les smileys classiques comme :) ou :(.
    for emoticone, remplacement in sorted(
        EMOTICONS, key=lambda element: len(element[0]), reverse=True
    ):
        valeur = f" {remplacement} " if mode == "convertir" else " "
        texte = re.sub(re.escape(emoticone), valeur, texte, flags=re.IGNORECASE)

    # On retire les caracteres techniques qui accompagnent certains emojis.
    texte = RESTES_EMOJIS.sub("", texte)

    if mode == "supprimer":
        return EMOJIS.sub(" ", texte)

    # On remplace chaque emoji par un seul terme, sans separer up/down par exemple.
    def convertir_en_mot(correspondance):
        nom = unicodedata.name(correspondance.group(), "emoji")
        nom = nom.lower().replace(" ", "_").replace("-", "_")
        return f" emoji_{nom} "

    return EMOJIS.sub(convertir_en_mot, texte)


def developper_contractions(texte):
    # On uniformise les apostrophes puis on developpe les contractions connues.
    texte = texte.translate(APOSTROPHES_TYPO)
    for motif, remplacement in REGLES_CONTRACTIONS:
        texte = motif.sub(remplacement, texte)

    # Cette regle couvre les autres formes en n't : didn't, isn't, couldn't...
    return REGLE_NT.sub(r"\1 not", texte)


def reduire_repetitions(texte):
    # Exemple : "soooo" devient "soo" sans faire disparaitre l'emphase.
    return REPETITIONS.sub(r"\1\1", texte)


def supprimer_ponctuation(texte):
    # Les contractions ont deja ete developpees. On peut donc retirer les apostrophes.
    # Dans un nom comme McDonald's, on obtient McDonalds, pas McDonald.
    texte = re.sub(r"(?<=\w)'(?=\w)", "", texte)
    return PONCTUATION.sub(" ", texte)


def corriger_orthographe(texte):
    # Cette option reste experimentale : un correcteur peut modifier des noms,
    # des marques ou de l'argot. Elle est donc desactivee dans les profils par defaut.
    global _correcteur
    if _correcteur is None:
        try:
            from spellchecker import SpellChecker
        except ImportError as erreur:
            raise ImportError(
                "La correction orthographique necessite pyspellchecker : "
                "pip install pyspellchecker"
            ) from erreur

        _correcteur = SpellChecker(language="en")
        _correcteur.word_frequency.load_words(MOTS_A_NE_PAS_CORRIGER)

    def corriger_mot(correspondance):
        mot = correspondance.group()
        mot_minuscule = mot.lower()

        if len(mot_minuscule) < 4 or mot_minuscule in MOTS_A_NE_PAS_CORRIGER:
            return mot

        if mot_minuscule not in _correcteur:
            proposition = _correcteur.correction(mot_minuscule)
            if proposition:
                # On conserve une majuscule initiale si le mot en avait une.
                if mot[0].isupper():
                    return proposition.capitalize()
                return proposition

        return mot

    return re.sub(r"\b[A-Za-z]{4,}\b", corriger_mot, texte)


def retirer_mots_vides(texte):
    # On retire les mots tres frequents, mais on garde les negations,
    # les intensificateurs et les mots qui marquent une opposition.
    mots = texte.split()
    return " ".join(
        mot for mot in mots
        if mot.lower().strip(string.punctuation) not in MOTS_VIDES
    )


_lemmatiseur = None


def obtenir_lemmatiseur():
    global _lemmatiseur
    if _lemmatiseur is None:
        try:
            from nltk.stem import WordNetLemmatizer
        except ImportError as erreur:
            raise ImportError(
                "La lemmatisation necessite NLTK : pip install nltk"
            ) from erreur

        _lemmatiseur = WordNetLemmatizer()
        try:
            _lemmatiseur.lemmatize("reviews")
        except LookupError as erreur:
            raise LookupError(
                "Le dictionnaire WordNet est absent. Lance : "
                "python -m nltk.downloader wordnet omw-1.4"
            ) from erreur

    return _lemmatiseur


@lru_cache(maxsize=50000)
def lemmatiser_mot(mot):
    # On essaie le mot comme verbe, puis comme nom.
    # Cette methode est simple, mais elle ne fait pas d'analyse grammaticale complete.
    lemmatiseur = obtenir_lemmatiseur()
    mot_verbe = lemmatiseur.lemmatize(mot, pos="v")
    return lemmatiseur.lemmatize(mot_verbe, pos="n")


def lemmatiser_texte(texte):
    resultat = []
    for mot in texte.split():
        mot_minuscule = mot.lower()

        # On ne modifie pas les negations ni les mots composes comme les emojis convertis.
        if mot_minuscule in MOTS_A_CONSERVER or "_" in mot or not mot.isalpha():
            resultat.append(mot)
        else:
            resultat.append(lemmatiser_mot(mot_minuscule))

    return " ".join(resultat)


def nettoyer_texte(texte, config):
    """Applique les traitements actives dans la configuration choisie."""
    verifier_config(config)

    if texte is None or pd.isna(texte):
        return ""

    texte = str(texte)

    if config["supprimer_html"]:
        texte = supprimer_html(texte)
    if config["normaliser_unicode"]:
        texte = normaliser_unicode(texte)
    if config["supprimer_urls"]:
        texte = supprimer_urls(texte)
    if config["minuscules"]:
        texte = texte.lower()

    # Les emojis sont traites avant la suppression de ponctuation.
    texte = gerer_emojis(texte, config["gestion_emojis"])

    # Les contractions sont developpees avant de retirer les apostrophes.
    if config["developper_contractions"]:
        texte = developper_contractions(texte)
    if config["reduire_repetitions"]:
        texte = reduire_repetitions(texte)
    if config["supprimer_ponctuation"]:
        texte = supprimer_ponctuation(texte)
    if config["corriger_orthographe"]:
        texte = corriger_orthographe(texte)
    if config["supprimer_mots_vides"]:
        texte = retirer_mots_vides(texte)
    if config["lemmatiser"]:
        texte = lemmatiser_texte(texte)
    if config["normaliser_espaces"]:
        texte = " ".join(texte.split())

    return texte


def appliquer_config(df, config):
    """Nettoie une colonne du DataFrame sans supprimer ni deplacer de lignes."""
    verifier_config(config)
    colonne = config["colonne_source"]

    if colonne not in df.columns:
        raise ValueError(
            f"Colonne '{colonne}' absente. Colonnes disponibles : {list(df.columns)}"
        )

    # On garde une ligne par observation : seuls les textes sont transformes.
    textes = df[colonne].fillna("").astype(str)
    textes_nettoyes = textes.map(lambda texte: nettoyer_texte(texte, config))

    nb_vides = int((textes_nettoyes.str.strip() == "").sum())
    print(
        f"Nettoyage termine : {len(textes_nettoyes)} textes. "
        f"Textes devenus vides : {nb_vides}."
    )
    return textes_nettoyes


# Ces exemples permettent de voir les transformations sans charger les CSV.
EXEMPLES = [
    "I didn't like it!!! 😡 Soooo bad, can't believe it. <br> More at https://example.com",
    "Don't go there... the burgers were cold &amp; the staff wasn't friendly 👎",
    "NOT very good, but the fries were great. McDonald's was clean.",
    "The food was soooo good!!! 😍",
]


if __name__ == "__main__":
    for nom, config in CONFIGS.items():
        print(f"\n=== {nom} ===")
        print(decrire_config(config))
        try:
            for exemple in EXEMPLES:
                print("-", nettoyer_texte(exemple, config))
        except (ImportError, LookupError) as erreur:
            print(f"Configuration non testee : {erreur}")
