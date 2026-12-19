# Préparation des données pour la classification des sentiments (partie A).
# On part du CSV préparé en R et on crée train, validation et test.
# On garde les textes brut et légèrement nettoyé pour les comparer plus tard.
# Ici, on ne fait pas encore de nettoyage NLP supplémentaire ni de modèle.

from pathlib import Path
import unicodedata

import pandas as pd
from sklearn.model_selection import train_test_split


# Paramètres du projet

RACINE = Path(__file__).resolve().parents[2]
CSV_SOURCE = RACINE / "src" / "data" / "McDonald_s_Reviews_prepared.csv"
DOSSIER_SORTIE = RACINE / "results" / "sentiment"

# On fixe une graine pour obtenir le même découpage à chaque exécution.
GRAINE = 42

COLONNES_INDISPENSABLES = [
    "review", "review_clean", "sentiment", "group_id", "statut_groupe"
]

# On conserve les deux textes et les informations utiles pour les contrôles.
# rating_num est gardée si elle existe dans le CSV.
COLONNES_A_GARDER = [
    "review", "review_clean", "sentiment", "group_id", "rating_num"
]

SENTIMENTS_ATTENDUS = {"positif", "négatif", "neutre"}


def normaliser_valeur(valeur):
    """Permet de comparer des valeurs sans tenir compte des accents ni de la casse."""
    valeur = str(valeur).strip().lower()
    valeur = unicodedata.normalize("NFKD", valeur)
    return "".join(c for c in valeur if not unicodedata.combining(c))


def verifier_pas_de_fuite(ensembles):
    """Vérifie qu'un groupe ou un commentaire n'est pas partagé entre deux ensembles."""
    paires = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    for colonne in ["group_id", "review_clean", "review"]:
        for nom_a, nom_b in paires:
            valeurs_a = set(ensembles[nom_a][colonne].astype(str))
            valeurs_b = set(ensembles[nom_b][colonne].astype(str))
            valeurs_communes = valeurs_a & valeurs_b

            if valeurs_communes:
                raise ValueError(
                    f"Fuite de données : {len(valeurs_communes)} valeur(s) de "
                    f"'{colonne}' sont présentes dans {nom_a} et {nom_b}."
                )

    # On vérifie aussi que les trois sentiments sont présents partout.
    for nom, donnees in ensembles.items():
        sentiments = set(donnees["sentiment"].unique())
        if sentiments != SENTIMENTS_ATTENDUS:
            raise ValueError(
                f"Les trois sentiments ne sont pas présents dans {nom} : {sentiments}"
            )

    print("OK : aucun groupe/commentaire partagé et les trois classes sont présentes.")


def main():
    # 1. On charge le fichier préparé en R. Le fichier source n'est jamais modifié.
    if not CSV_SOURCE.is_file():
        raise FileNotFoundError(
            f"Fichier introuvable : {CSV_SOURCE}\n"
            "Vérifie que le CSV est bien placé dans src/data/."
        )

    df = pd.read_csv(CSV_SOURCE, encoding="utf-8-sig")
    print(f"Nombre de lignes chargées : {len(df)}")

    # 2. On vérifie que les colonnes nécessaires sont présentes.
    manquantes = [c for c in COLONNES_INDISPENSABLES if c not in df.columns]
    if manquantes:
        raise ValueError(
            f"Colonnes manquantes : {manquantes}\n"
            f"Colonnes disponibles : {list(df.columns)}"
        )

    # 3. On garde uniquement les groupes cohérents pour éviter d'avoir
    # plusieurs sentiments pour un même commentaire.
    print("Valeurs de statut_groupe :", df["statut_groupe"].value_counts().to_dict())
    statut = df["statut_groupe"].map(normaliser_valeur)
    df = df.loc[statut == "coherent"].copy()
    print(f"Lignes dans des groupes cohérents : {len(df)}")

    if df.empty:
        raise ValueError("Aucun groupe cohérent trouvé dans statut_groupe.")

    # 4. On retire les lignes où une information nécessaire est manquante.
    avant = len(df)
    df = df.dropna(
        subset=["review", "review_clean", "sentiment", "group_id"]
    ).copy()
    print(f"Valeurs manquantes retirées : {avant - len(df)}")

    # On retire aussi les commentaires vides ou composés uniquement d'espaces.
    avant = len(df)
    textes_non_vides = (
        df["review"].astype("string").str.strip().ne("")
        & df["review_clean"].astype("string").str.strip().ne("")
    )
    df = df.loc[textes_non_vides].copy()
    print(f"Commentaires vides retirés : {avant - len(df)}")

    # 5. On écarte les textes nettoyés qui ne contiennent aucune lettre.
    # On vérifie seulement le contenu : on ne modifie pas les commentaires.
    avant = len(df)
    contient_une_lettre = df["review_clean"].astype("string").str.contains(
        r"[^\W\d_]", regex=True, na=False
    )
    df = df.loc[contient_une_lettre].copy()
    print(f"Commentaires sans lettre retirés : {avant - len(df)}")

    # 6. On vérifie qu'un group_id cohérent ne possède qu'un seul sentiment.
    nb_sentiments_par_groupe = df.groupby("group_id")["sentiment"].nunique()
    groupes_a_verifier = nb_sentiments_par_groupe[nb_sentiments_par_groupe > 1]
    if not groupes_a_verifier.empty:
        raise ValueError(
            "Certains group_id ont plusieurs sentiments : "
            f"{groupes_a_verifier.index[:5].tolist()}"
        )

    # On garde un seul commentaire par group_id.
    avant = len(df)
    df = df.drop_duplicates(subset="group_id", keep="first").copy()
    print(f"Doublons retirés : {avant - len(df)}")
    print(f"Nombre de commentaires uniques : {len(df)}")

    # On vérifie qu'un même texte nettoyé ne possède pas plusieurs group_id.
    if df["review_clean"].duplicated().any():
        raise ValueError(
            "Des review_clean identiques sont associés à des group_id différents. "
            "Il faut vérifier le regroupement réalisé en R."
        )

    # 7. On vérifie que les trois sentiments attendus sont présents.
    sentiments_trouves = {normaliser_valeur(v) for v in df["sentiment"].unique()}
    sentiments_attendus_normalises = {
        normaliser_valeur(v) for v in SENTIMENTS_ATTENDUS
    }
    if sentiments_trouves != sentiments_attendus_normalises:
        raise ValueError(
            "Les sentiments trouvés ne correspondent pas aux trois classes attendues. "
            f"Valeurs trouvées : {df['sentiment'].value_counts().to_dict()}"
        )

    print("Répartition des sentiments avant le découpage :")
    print(df["sentiment"].value_counts().to_string())

    # 8. On garde les deux versions du commentaire pour comparer leur effet plus tard.
    colonnes = [c for c in COLONNES_A_GARDER if c in df.columns]
    df = df[colonnes].copy()

    # 9. On sépare les données en 70 % train et 30 % temporaires.
    # stratify conserve les proportions des sentiments.
    train, reste = train_test_split(
        df,
        test_size=0.30,
        stratify=df["sentiment"],
        random_state=GRAINE,
    )

    # On partage les 30 % restants en deux : 15 % validation et 15 % test.
    validation, test = train_test_split(
        reste,
        test_size=0.50,
        stratify=reste["sentiment"],
        random_state=GRAINE,
    )

    ensembles = {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }

    print("\nNombre de lignes dans chaque ensemble :")
    for nom, donnees in ensembles.items():
        print(f"{nom} : {len(donnees)}")

    # 10. On vérifie qu'un groupe ou un commentaire ne se retrouve pas
    # à la fois dans train, validation et test.
    verifier_pas_de_fuite(ensembles)

    # 11. On calcule les effectifs et les proportions de chaque sentiment.
    lignes_distribution = []
    for nom, donnees in ensembles.items():
        effectifs = donnees["sentiment"].value_counts()
        for sentiment in sorted(SENTIMENTS_ATTENDUS):
            nombre = int(effectifs.get(sentiment, 0))
            lignes_distribution.append({
                "ensemble": nom,
                "sentiment": sentiment,
                "effectif": nombre,
                "proportion": round(nombre / len(donnees), 4),
            })

    distribution = pd.DataFrame(lignes_distribution)
    print("\nRépartition des sentiments :")
    print(distribution.to_string(index=False))

    # 12. On crée le dossier de sortie et on enregistre les quatre fichiers.
    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)

    for nom, donnees in ensembles.items():
        chemin = DOSSIER_SORTIE / f"{nom}.csv"
        donnees.to_csv(chemin, index=False, encoding="utf-8-sig")
        print(f"Fichier créé : {chemin}")

    chemin_distribution = DOSSIER_SORTIE / "distribution.csv"
    distribution.to_csv(chemin_distribution, index=False, encoding="utf-8-sig")
    print(f"Fichier créé : {chemin_distribution}")

    print("\nPréparation terminée.")


if __name__ == "__main__":
    main()
