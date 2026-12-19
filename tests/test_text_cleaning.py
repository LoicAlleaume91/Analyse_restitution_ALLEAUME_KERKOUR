# Tests du nettoyage paramétrable pour la classification des sentiments (partie A).
# On utilise des phrases et un petit DataFrame inventés : aucun CSV du projet
# n'est lu ou modifié pendant ces tests.
#
# Depuis la racine du dépôt :
#     python -m unittest discover -s tests -p "test_text_cleaning.py" -v

import contextlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

# On évite de créer des fichiers __pycache__ dans le dépôt pendant les tests.
sys.dont_write_bytecode = True

# Les deux fichiers à tester se trouvent dans src/sentiment/.
RACINE = Path(__file__).resolve().parents[1]
DOSSIER_SENTIMENT = RACINE / "src" / "sentiment"
sys.path.insert(0, str(DOSSIER_SENTIMENT))

from cleaning_config import (  # noqa: E402
    CONFIGS,
    OPTIONS_PAR_DEFAUT,
    creer_config,
    obtenir_config,
    verifier_config,
)
from text_cleaning import appliquer_config, nettoyer_texte  # noqa: E402


# Ces ressources sont facultatives. On vérifie leur présence sans rien télécharger.
def wordnet_est_disponible():
    try:
        from nltk.stem import WordNetLemmatizer

        WordNetLemmatizer().lemmatize("burgers")
        return True
    except (ImportError, LookupError, OSError):
        return False


WORDNET_DISPONIBLE = wordnet_est_disponible()
SPELLCHECKER_DISPONIBLE = importlib.util.find_spec("spellchecker") is not None


def setUpModule():
    # Aucun test ne doit essayer de télécharger une ressource sur Internet.
    blocage_reseau = mock.patch(
        "socket.socket.connect",
        side_effect=OSError("Accès réseau désactivé pendant les tests."),
    )
    blocage_reseau.start()
    unittest.addModuleCleanup(blocage_reseau.stop)


def mots(texte):
    return texte.split()


def config_avancee_sans_ressources():
    # On peut tester les autres traitements même si WordNet ou pyspellchecker manque.
    return obtenir_config(
        "avance", lemmatiser=False, corriger_orthographe=False
    )


def sans_affichage(fonction, *arguments):
    # appliquer_config affiche un bilan ; on masque cet affichage dans les tests.
    with contextlib.redirect_stdout(io.StringIO()):
        return fonction(*arguments)


# ----------------------------------------------------------------------
# 1. Vérification des configurations
# ----------------------------------------------------------------------
class TestConfiguration(unittest.TestCase):
    def test_noms_des_options_utilisees_dans_le_projet(self):
        for nom in [
            "developper_contractions",
            "corriger_orthographe",
            "normaliser_espaces",
        ]:
            with self.subTest(option=nom):
                self.assertIn(nom, OPTIONS_PAR_DEFAUT)

    def test_ancien_nom_option_refuse(self):
        # Le nom actuel est developper_contractions, pas expandre_contractions.
        with self.assertRaises(ValueError):
            creer_config(expandre_contractions=True)

    def test_quatre_configurations_disponibles(self):
        self.assertEqual(
            set(CONFIGS), {"brut", "leger", "intermediaire", "avance"}
        )
        for nom, config in CONFIGS.items():
            with self.subTest(configuration=nom):
                verifier_config(config)
                self.assertEqual(obtenir_config(nom), config)

    def test_correction_orthographique_desactivee_par_defaut(self):
        self.assertFalse(OPTIONS_PAR_DEFAUT["corriger_orthographe"])
        self.assertFalse(creer_config()["corriger_orthographe"])

    def test_modifier_un_profil_ne_modifie_pas_le_profil_initial(self):
        profil_initial = dict(CONFIGS["avance"])
        profil_modifie = obtenir_config("avance", lemmatiser=False)

        self.assertFalse(profil_modifie["lemmatiser"])
        self.assertEqual(CONFIGS["avance"], profil_initial)

    def test_valeurs_invalides_declenchent_une_erreur(self):
        cas = {
            "option inconnue": lambda: creer_config(lemmatisation=True),
            "mode emoji invalide": lambda: creer_config(gestion_emojis="effacer"),
            "option non booleenne": lambda: creer_config(minuscules="oui"),
            "colonne source invalide": lambda: creer_config(colonne_source="texte"),
            "profil inconnu": lambda: obtenir_config("expert"),
        }
        for description, action in cas.items():
            with self.subTest(cas=description):
                with self.assertRaises((ValueError, TypeError)):
                    action()


class TestConfigurationsBruteEtLegere(unittest.TestCase):
    def test_brut_ne_modifie_pas_le_texte(self):
        texte = "  I DIDN'T like it 😡 <br> McDonald's &amp; co\n"
        self.assertEqual(nettoyer_texte(texte, CONFIGS["brut"]), texte)

    def test_leger_utilise_la_colonne_review_clean_sans_autre_traitement(self):
        texte = "  I   DIDN'T like it 😡\n"
        resultat = nettoyer_texte(texte, CONFIGS["leger"])
        self.assertEqual(resultat, texte)

    def test_profils_choisissent_les_bonnes_colonnes(self):
        self.assertEqual(CONFIGS["brut"]["colonne_source"], "review")
        for nom in ["leger", "intermediaire", "avance"]:
            with self.subTest(configuration=nom):
                self.assertEqual(CONFIGS[nom]["colonne_source"], "review_clean")


# ----------------------------------------------------------------------
# 2. HTML, URL et normalisation
# ----------------------------------------------------------------------
class TestNettoyageTechnique(unittest.TestCase):
    def test_balises_html_et_entites_html_supprimees(self):
        config = creer_config(supprimer_html=True, normaliser_espaces=True)
        texte = "Great<br>food &amp; service"
        self.assertEqual(nettoyer_texte(texte, config), "Great food & service")

    def test_urls_supprimees(self):
        config = creer_config(supprimer_urls=True, normaliser_espaces=True)
        texte = "Great food https://example.com/review today"
        self.assertEqual(nettoyer_texte(texte, config), "Great food today")

    def test_normalisation_unicode_et_apostrophes_typographiques(self):
        config = creer_config(normaliser_unicode=True)
        texte = "Ｈｅｌｌｏ didn’t"
        self.assertEqual(nettoyer_texte(texte, config), "Hello didn't")

    def test_passage_en_minuscules(self):
        config = creer_config(minuscules=True)
        self.assertEqual(nettoyer_texte("VERY GOOD", config), "very good")

    def test_reduction_des_lettres_repetees(self):
        config = creer_config(reduire_repetitions=True)
        self.assertEqual(nettoyer_texte("soooo good", config), "soo good")

    def test_suppression_ponctuation_sans_couper_le_nom_mcdonalds(self):
        config = creer_config(
            supprimer_ponctuation=True, normaliser_espaces=True
        )
        resultat = nettoyer_texte("McDonald's!!!", config)
        # Le nettoyage retire l'apostrophe, mais garde le nom en un seul mot.
        self.assertEqual(resultat, "McDonalds")
        self.assertNotEqual(resultat, "McDonald")


# ----------------------------------------------------------------------
# 3. Contractions et noms propres
# ----------------------------------------------------------------------
class TestContractions(unittest.TestCase):
    def setUp(self):
        self.config = creer_config(developper_contractions=True)

    def test_mcdonalds_reste_un_seul_nom(self):
        resultat = nettoyer_texte("I love McDonald's fries", self.config)
        self.assertIn("McDonald's", mots(resultat))
        self.assertNotIn("McDonald", mots(resultat))

    def test_mcdonalds_reste_un_seul_jeton_dans_avance(self):
        # En avancé, la ponctuation est retirée : McDonald's devient McDonalds.
        resultat = nettoyer_texte(
            "I love McDonald's fries", config_avancee_sans_ressources()
        )
        jetons = [mot.lower() for mot in mots(resultat)]
        self.assertIn("mcdonalds", jetons)
        self.assertNotIn("mcdonald", jetons)

    def test_contractions_negatives_developpees(self):
        attendus = {
            "don't": "do not",
            "wasn't": "was not",
            "didn't": "did not",
            "isn't": "is not",
        }
        for contraction, resultat_attendu in attendus.items():
            with self.subTest(contraction=contraction):
                self.assertEqual(
                    nettoyer_texte(contraction, self.config), resultat_attendu
                )

    def test_cant_developpe(self):
        resultat = nettoyer_texte("can't", self.config)
        self.assertIn(resultat, ("can not", "cannot"))

    def test_apostrophe_typographique_reconnue(self):
        config = creer_config(
            developper_contractions=True, normaliser_unicode=True
        )
        self.assertEqual(nettoyer_texte("didn’t", config), "did not")

    def test_negations_des_contractions_preservees(self):
        texte = "I don't like it and I can't wait to leave"
        resultat = nettoyer_texte(texte, self.config)
        self.assertEqual(mots(resultat).count("not"), 2)


# ----------------------------------------------------------------------
# 4. Préservation des informations utiles au sentiment
# ----------------------------------------------------------------------
class TestPreservationDuSentiment(unittest.TestCase):
    def configurations_a_tester(self):
        config_personnalisee = creer_config(
            minuscules=True,
            developper_contractions=True,
            supprimer_ponctuation=True,
            supprimer_mots_vides=True,
            normaliser_espaces=True,
        )
        return {
            "personnalisee": config_personnalisee,
            "avance": config_avancee_sans_ressources(),
        }

    def verifier_mots_conserves(self, phrase, mots_attendus):
        for nom, config in self.configurations_a_tester().items():
            with self.subTest(configuration=nom):
                resultat = mots(nettoyer_texte(phrase, config))
                for mot in mots_attendus:
                    self.assertIn(mot, resultat)

    def test_phrase_avec_negation_et_opposition(self):
        self.verifier_mots_conserves(
            "not very good, but the fries were great",
            ["not", "very", "good", "but", "great"],
        )

    def test_mots_vides_sont_effectivement_retires(self):
        for nom, config in self.configurations_a_tester().items():
            with self.subTest(configuration=nom):
                resultat = mots(
                    nettoyer_texte(
                        "not very good, but the fries were great", config
                    )
                )
                self.assertNotIn("the", resultat)
                self.assertNotIn("were", resultat)

    def test_liste_de_negations_preservees(self):
        phrase = "no never nothing nobody nowhere neither nor none without not"
        self.verifier_mots_conserves(
            phrase,
            [
                "no", "never", "nothing", "nobody", "nowhere", "neither",
                "nor", "none", "without", "not",
            ],
        )

    def test_negation_issue_d_une_contraction(self):
        self.verifier_mots_conserves(
            "the burger isn't good", ["not", "burger", "good"]
        )

    def test_intensificateurs_conserves(self):
        self.verifier_mots_conserves(
            "the burger was really good but the service was too slow and very rude",
            ["really", "good", "too", "slow", "very", "rude"],
        )

    def test_mots_d_opposition_conserves(self):
        self.verifier_mots_conserves(
            "the food was good however the service was bad although the staff was nice but slow",
            ["however", "although", "but"],
        )


# ----------------------------------------------------------------------
# 5. Gestion des emojis et des emoticones
# ----------------------------------------------------------------------
class TestEmojis(unittest.TestCase):
    TEXTE = "great food 😀 but awful service 😡"

    def test_mode_garder(self):
        resultat = nettoyer_texte(
            self.TEXTE, creer_config(gestion_emojis="garder")
        )
        self.assertIn("😀", resultat)
        self.assertIn("😡", resultat)

    def test_mode_supprimer(self):
        config = creer_config(
            gestion_emojis="supprimer", normaliser_espaces=True
        )
        resultat = nettoyer_texte(self.TEXTE, config)
        self.assertNotIn("😀", resultat)
        self.assertNotIn("😡", resultat)
        self.assertEqual(resultat, "great food but awful service")

    def test_mode_convertir_cree_des_termes_distincts(self):
        config = creer_config(
            gestion_emojis="convertir", normaliser_espaces=True
        )
        resultat = nettoyer_texte(self.TEXTE, config)
        termes = [mot for mot in mots(resultat) if mot.startswith("emoji_")]
        self.assertEqual(len(termes), 2)
        self.assertNotEqual(termes[0], termes[1])

    def test_emojis_positifs_et_negatifs_ne_sont_pas_confondus(self):
        config = creer_config(
            gestion_emojis="convertir", normaliser_espaces=True
        )
        termes = {}
        for emoji in ["😀", "😡", "👍", "👎"]:
            resultat = nettoyer_texte(emoji, config)
            trouves = [mot for mot in mots(resultat) if mot.startswith("emoji_")]
            self.assertEqual(len(trouves), 1)
            termes[emoji] = trouves[0]
        self.assertEqual(len(set(termes.values())), 4)

    def test_termes_emoji_resistent_aux_mots_vides(self):
        config = config_avancee_sans_ressources()
        positif = mots(nettoyer_texte("great 👍", config))
        negatif = mots(nettoyer_texte("great 👎", config))
        termes_positifs = [mot for mot in positif if mot.startswith("emoji_")]
        termes_negatifs = [mot for mot in negatif if mot.startswith("emoji_")]
        self.assertEqual(len(termes_positifs), 1)
        self.assertEqual(len(termes_negatifs), 1)
        self.assertNotEqual(termes_positifs, termes_negatifs)

    def test_emoticones_textuels_convertis(self):
        config = creer_config(
            gestion_emojis="convertir", normaliser_espaces=True
        )
        resultat = nettoyer_texte("good :) but bad :(", config)
        self.assertIn("emoticon_positive", resultat)
        self.assertIn("emoticon_negative", resultat)


# ----------------------------------------------------------------------
# 6. Lemmatisation : tests ignorés si WordNet n'est pas déjà disponible
# ----------------------------------------------------------------------
@unittest.skipUnless(
    WORDNET_DISPONIBLE,
    "WordNet n'est pas installé : test ignoré, aucun téléchargement tenté.",
)
class TestLemmatisation(unittest.TestCase):
    def test_burgers_devient_burger(self):
        config = creer_config(lemmatiser=True)
        self.assertEqual(nettoyer_texte("burgers", config), "burger")

    def test_negations_ne_sont_pas_lemmatisees(self):
        texte = "not no never nothing nobody neither nor none nowhere without cannot"
        resultat = nettoyer_texte(texte, creer_config(lemmatiser=True))
        self.assertEqual(mots(resultat), mots(texte))

    def test_termes_emoji_ne_sont_pas_lemmatisees(self):
        texte = "I loved the burgers 👍 and hated the fries 👎"
        sans_lemmatisation = creer_config(
            gestion_emojis="convertir", normaliser_espaces=True
        )
        avec_lemmatisation = creer_config(
            gestion_emojis="convertir", lemmatiser=True,
            normaliser_espaces=True,
        )
        termes_sans = [
            mot for mot in mots(nettoyer_texte(texte, sans_lemmatisation))
            if mot.startswith("emoji_")
        ]
        termes_avec = [
            mot for mot in mots(nettoyer_texte(texte, avec_lemmatisation))
            if mot.startswith("emoji_")
        ]
        self.assertEqual(termes_avec, termes_sans)
        self.assertIn("burger", mots(nettoyer_texte(texte, avec_lemmatisation)))


# ----------------------------------------------------------------------
# 7. Correction orthographique : option facultative et désactivée par défaut
# ----------------------------------------------------------------------
class TestCorrectionOrthographique(unittest.TestCase):
    def test_correction_desactivee_par_defaut(self):
        config = creer_config(minuscules=True)
        self.assertEqual(nettoyer_texte("recieve", config), "recieve")

    def test_autres_configurations_fonctionnent_sans_spellchecker(self):
        profils = [
            CONFIGS["brut"],
            CONFIGS["leger"],
            CONFIGS["intermediaire"],
            config_avancee_sans_ressources(),
        ]
        with mock.patch.dict(sys.modules, {"spellchecker": None}):
            for config in profils:
                with self.subTest(configuration=config["colonne_source"]):
                    nettoyer_texte("I didn't recieve my burgers", config)

    @unittest.skipUnless(
        SPELLCHECKER_DISPONIBLE,
        "pyspellchecker n'est pas installé : test ignoré.",
    )
    def test_correction_activee_garde_les_negations(self):
        config = creer_config(corriger_orthographe=True)
        resultat = mots(
            nettoyer_texte("I did not recieve my food, never again", config)
        )
        self.assertIn("receive", resultat)
        self.assertIn("not", resultat)
        self.assertIn("never", resultat)


# ----------------------------------------------------------------------
# 8. Application du nettoyage à un DataFrame
# ----------------------------------------------------------------------
def fabriquer_dataframe():
    # L'index n'est pas dans l'ordre pour vérifier qu'il reste inchangé.
    textes = [
        "I didn't like it 😡 <br>",
        "Great, very good!!!",
        "McDonald's fries were great",
        "Not bad ...",
    ]
    return pd.DataFrame(
        {
            "review": textes,
            "review_clean": textes,
            "sentiment": ["negatif", "positif", "positif", "neutre"],
            "group_id": [101, 102, 103, 104],
        },
        index=[7, 3, 12, 5],
    )


class TestAppliquerConfig(unittest.TestCase):
    def configurations_sans_ressources(self):
        return {
            nom: config_avancee_sans_ressources()
            if nom == "avance"
            else config
            for nom, config in CONFIGS.items()
        }

    def test_nombre_de_lignes_et_index_conserves(self):
        for nom, config in self.configurations_sans_ressources().items():
            with self.subTest(configuration=nom):
                df = fabriquer_dataframe()
                resultat = sans_affichage(appliquer_config, df, config)
                self.assertEqual(len(resultat), len(df))
                self.assertTrue(resultat.index.equals(df.index))

    def test_dataframe_source_n_est_jamais_modifie(self):
        for nom, config in self.configurations_sans_ressources().items():
            with self.subTest(configuration=nom):
                df = fabriquer_dataframe()
                copie = df.copy(deep=True)
                sans_affichage(appliquer_config, df, config)
                pd.testing.assert_frame_equal(df, copie)

    def test_resultat_associe_a_la_bonne_ligne(self):
        df = fabriquer_dataframe()
        config = obtenir_config("intermediaire")
        resultat = sans_affichage(appliquer_config, df, config)

        for index in df.index:
            attendu = nettoyer_texte(df.loc[index, "review_clean"], config)
            self.assertEqual(resultat.loc[index], attendu)

    def test_configuration_brute_utilise_review(self):
        df = fabriquer_dataframe()
        resultat = sans_affichage(appliquer_config, df, CONFIGS["brut"])
        self.assertEqual(list(resultat), list(df["review"]))

    def test_valeur_manquante_ne_supprime_pas_la_ligne(self):
        df = fabriquer_dataframe()
        df.loc[5, "review"] = None
        resultat = sans_affichage(appliquer_config, df, CONFIGS["brut"])
        self.assertEqual(len(resultat), len(df))
        self.assertTrue(resultat.index.equals(df.index))
        self.assertEqual(resultat.loc[5], "")

    def test_texte_devenu_vide_est_conserve(self):
        df = fabriquer_dataframe()
        df["review_clean"] = ["😡😡", "Great", "Fine", "Bad"]
        config = creer_config(
            gestion_emojis="supprimer", normaliser_espaces=True
        )
        resultat = sans_affichage(appliquer_config, df, config)
        self.assertEqual(len(resultat), len(df))
        self.assertEqual(resultat.loc[7].strip(), "")

    def test_colonne_source_absente_declenche_une_erreur_claire(self):
        for colonne in ["review", "review_clean"]:
            with self.subTest(colonne=colonne):
                df = fabriquer_dataframe().drop(columns=[colonne])
                config = creer_config(colonne_source=colonne)
                with self.assertRaises(ValueError) as contexte:
                    sans_affichage(appliquer_config, df, config)
                self.assertIn(colonne, str(contexte.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
