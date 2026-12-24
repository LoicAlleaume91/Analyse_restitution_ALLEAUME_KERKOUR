# À lancer seulement si l'on souhaite recalculer la cohérence du LDA.
# Le CSV final ne contient pas la matrice de probabilités des mots (beta).
# Ce script réestime donc le modèle avec les paramètres du Rmd initial,
# sans écraser ses données ni ses résultats. Une nouvelle estimation
# peut différer selon l'environnement et les versions des packages.
library(quanteda)
library(text2vec)
library(Matrix)
library(ggplot2)

# Importation des données
racines <- c(".", "..", "../..")
chemins <- file.path(racines, "src", "data", "McDonald_s_Reviews_themes.csv")
positions <- which(file.exists(chemins))
if (!length(positions)) stop("Fichier McDonald_s_Reviews_themes.csv introuvable dans src/data/.")
racine <- racines[positions[1]]
donnees <- read.csv(chemins[positions[1]], stringsAsFactors = FALSE,
                    check.names = FALSE, fileEncoding = "UTF-8", na.strings = "")

dossier <- file.path(racine, "results", "themes")
dir.create(dossier, recursive = TRUE, showWarnings = FALSE)

dossier <- file.path(dossier, "reestimation_LDA")
dir.create(dossier, recursive = TRUE, showWarnings = FALSE)
exporter <- function(x, nom) {
  write.csv(x, file.path(dossier, nom), row.names = FALSE, na = "",
            fileEncoding = "UTF-8")
}

stopifnot(all(c("reviewer_id", "review_theme") %in% names(donnees)),
          !anyNA(donnees$reviewer_id), !anyDuplicated(donnees$reviewer_id))
indices <- which(!is.na(donnees$review_theme) & nzchar(trimws(donnees$review_theme)))
mots <- strsplit(trimws(donnees$review_theme[indices]), "[[:space:]]+")

# Matrice documents-termes et filtrage du vocabulaire
# Termes de jugement génériques, sans sujet précis.
# Les termes comme cold, slow, clean, rude restent utiles aux aspects.
mots_evaluatifs <- c("excellent", "good", "great", "bad", "poor",
  "terrible", "neutral", "okay", "ok", "awesome", "amazing", "nice",
  "wonderful", "fantastic", "perfect", "horrible", "awful", "love",
  "hate", "like", "disappoint", "disapointed", "disappointed", "fine",
  "average", "mediocre", "best", "worst", "satisfaction", "satisfy",
  "really", "very", "superb", "pleasant", "unpleasant", "unacceptable", "impressive", "pathetic", "suck", "sucks", "recommend", "recommendation", "happy", "unhappy", "satisfied", "unsatisfied", "disgusting", "pretty", "overall", "not", "never", "always",
  "it", "so", "much", "nothing", "special", "experience")
# Les noms de l'enseigne ne distinguent pas les sujets.
mots_generiques <- c(mots_evaluatifs, "mcdonald", "mcdonalds", "mcdonald's")
tokens_avis <- quanteda::as.tokens(mots)
tokens_avis <- quanteda::tokens_remove(tokens_avis, pattern = mots_generiques,
                                       valuetype = "fixed")
quanteda::docnames(tokens_avis) <- as.character(donnees$reviewer_id[indices])
matrice_initiale <- quanteda::dfm(tokens_avis)
matrice <- quanteda::dfm_trim(matrice_initiale, min_docfreq = 5,
                              docfreq_type = "count")
# Un avis sans terme restant après retrait des jugements est non spécifique.
# Ce statut est distinct des avis contenant uniquement des mots rares.
sans_sujet <- indices[Matrix::rowSums(matrice_initiale) == 0]
non_vide <- Matrix::rowSums(matrice) > 0
indices_lda <- indices[non_vide]
dtm <- methods::as(matrice[non_vide, ], "dgCMatrix")
stopifnot(ncol(dtm) >= 15, nrow(dtm) > 10,
          identical(rownames(dtm), as.character(donnees$reviewer_id[indices_lda])))

# Pondération des mots d’ancrage
ancres <- list(
  qualite_produits = c("food", "burger", "fry", "fries", "chicken", "taste", "fresh", "cold", "coffee", "nugget", "delicious"),
  personnel_accueil = c("staff", "employee", "manager", "worker", "cashier", "friendly", "rude", "polite", "crew"),
  rapidite_service = c("wait", "minute", "slow", "fast", "quick", "delay", "queue", "speed"),
  gestion_commandes = c("order", "wrong", "missing", "forget", "mistake", "receipt", "incorrect"),
  proprete_hygiene = c("clean", "dirty", "bathroom", "restroom", "trash", "hygiene", "filthy"),
  prix = c("price", "expensive", "cheap", "cost", "dollar", "deal", "discount", "coupon", "overcharge"),
  drive = c("drive", "thru", "car", "lane", "window", "speaker"),
  horaires_disponibilite = c("open", "close", "closed", "hour", "midnight", "morning", "night", "available", "availability"),
  equipements = c("machine", "kiosk", "wifi", "app", "broken", "screen", "mcflurry"),
  amenagement = c("parking", "seat", "playground", "playplace", "space", "chair", "room", "accessible")
)
# Vérifier que les mots d'ancrage existent après le nettoyage.
ancres <- lapply(ancres, intersect, y = colnames(dtm))
stopifnot(all(lengths(ancres) >= 2), !anyDuplicated(unlist(ancres)))
# Sept thèmes : compromis exploratoire entre synthèse et détail.
# Le nombre d’aspects du dictionnaire ne fixe pas celui des thèmes.
k <- 7

# Estimation avec les mêmes paramètres que le premier LDA
# Doubler uniquement les occurrences des ancres existantes.
# Le facteur 2 est modéré et conserve les occurrences entières.
# Il ne constitue pas un véritable a priori Seeded LDA.
poids <- ifelse(colnames(dtm) %in% unlist(ancres), 2, 1)
dtm_ponderee <- dtm %*% Matrix::Diagonal(x = poids)
dimnames(dtm_ponderee) <- dimnames(dtm)
# Fixer la graine pour faciliter la reproduction des résultats.
set.seed(123)
# Alpha faible : favoriser quelques sujets par avis.
# Bêta faible : favoriser des mots caractéristiques par thème.
# Ces valeurs sont des choix exploratoires, non optimisés.
modele <- text2vec::LDA$new(n_topics = k, doc_topic_prior = 0.1,
                             topic_word_prior = 0.01)
# Plafond de 500 itérations et contrôle régulier de convergence.
theta <- modele$fit_transform(dtm_ponderee, n_iter = 500,
  convergence_tol = 0.001, n_check_convergence = 25, progressbar = FALSE)
beta <- as.matrix(modele$topic_word_distribution)
stopifnot(nrow(theta) == nrow(dtm), ncol(theta) == k,
          nrow(beta) == k, ncol(beta) == ncol(dtm))
colnames(beta) <- colnames(dtm)
beta <- beta / rowSums(beta)
stopifnot(all(is.finite(theta)), all(theta >= 0),
          all(abs(rowSums(theta) - 1) < 1e-5), all(is.finite(beta)))

# Identifiants des thèmes appris lors de cette réestimation
# Proposer un aspect selon la masse des ancres, sans correction de leur
# fréquence globale. Ne pas imposer de correspondance unique entre thèmes et aspects.
scores <- sapply(ancres, function(a) rowSums(beta[, a, drop = FALSE]))
# La matrice complète des scores reste disponible dans R.
# Seul le meilleur aspect indicatif est affiché dans le rapport.
# Les trois mots dominants restent visibles dans les noms provisoires.
noms_themes <- vapply(seq_len(k), function(i) {
  j <- head(order(beta[i, ], decreasing = TRUE), 3)
  paste(colnames(beta)[j], collapse = "_")
}, character(1))
noms_themes <- make.unique(gsub("[^a-z0-9_]+", "_", noms_themes))

# Les dix mots les plus probables par thème
principaux <- do.call(rbind, lapply(seq_len(k), function(i) {
  j <- head(order(beta[i, ], decreasing = TRUE), 10)
  data.frame(Theme = noms_themes[i], Rang = seq_along(j), Mot = colnames(beta)[j],
             Probabilite = beta[i, j])
}))

# NPMI calculée sur les présences de mots dans la matrice non pondérée.
coherence <- sapply(seq_len(k), function(i) {
  j <- head(order(beta[i, ], decreasing = TRUE), 10)
  x <- as.matrix(dtm[, j, drop = FALSE]) > 0
  p <- colSums(x) / nrow(x)
  conjoint <- crossprod(x * 1) / nrow(x)
  mean(apply(combn(seq_along(j), 2), 2, function(ab) {
    a <- ab[1]; b <- ab[2]; q <- conjoint[a, b]
    if (q == 0) return(-1)
    if (q == 1) return(0)
    log(q / (p[a] * p[b])) / (-log(q))
  }))
})
diversite <- length(unique(principaux$Mot)) / nrow(principaux)
scores <- data.frame(Theme = noms_themes, NPMI = coherence)
bilan <- data.frame(Indicateur = c("Nombre de thèmes", "NPMI moyenne", "Diversité",
                                  "Vocabulaire retenu", "Avis modélisables"),
                    Valeur = c(k, mean(coherence), diversite, ncol(dtm), nrow(dtm)))
exporter(principaux, "mots_par_theme.csv")
exporter(scores, "coherence_LDA.csv")
exporter(bilan, "evaluation_LDA.csv")
print(bilan)

# Graphiques de cette réestimation
g <- ggplot(scores, aes(reorder(Theme, NPMI), NPMI)) +
  geom_col(fill = "steelblue") + coord_flip() + theme_minimal() +
  labs(title = "Cohérence NPMI du LDA réestimé", x = NULL, y = "NPMI")
ggsave(file.path(dossier, "coherence_LDA.png"), g, width = 9, height = 5, dpi = 180, bg = "white")
mots_graph <- principaux[principaux$Rang <= 6, ]
mots_graph$Cle <- paste(mots_graph$Mot, mots_graph$Theme, sep = "___")
g <- ggplot(mots_graph, aes(Probabilite, reorder(Cle, Probabilite))) +
  geom_col(fill = "steelblue") +
  facet_wrap(~Theme, scales = "free_y", ncol = 2) +
  scale_y_discrete(labels = function(x) sub("___.*$", "", x)) +
  theme_minimal() + labs(title = "Les six mots les plus probables par thème",
                        x = "Probabilité mot-thème", y = NULL)
ggsave(file.path(dossier, "mots_principaux_par_theme.png"), g, width = 10, height = 9, dpi = 180, bg = "white")
