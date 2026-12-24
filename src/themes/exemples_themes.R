# Importation des données
racines <- c(".", "..", "../..")
chemins <- file.path(racines, "src", "data", "McDonald_s_Reviews_LDA.csv")
positions <- which(file.exists(chemins))
if (!length(positions)) stop("Fichier McDonald_s_Reviews_LDA.csv introuvable dans src/data/.")
racine <- racines[positions[1]]
donnees <- read.csv(chemins[positions[1]], stringsAsFactors = FALSE,
                    check.names = FALSE, fileEncoding = "UTF-8", na.strings = "")

dossier <- file.path(racine, "results", "themes")
dir.create(dossier, recursive = TRUE, showWarnings = FALSE)
# Les intitulés correspondent aux identifiants du premier LDA à sept thèmes.
noms <- c(food_fast_service = "Qualité et rapidité du service",
          order_get_wrong = "Gestion des commandes",
          fry_order_coffee = "Produits et menu",
          clean_staff_friendly = "Propreté et accueil",
          food_place_go = "Expérience en restaurant",
          drive_wait_thru = "Drive, attente et horaires",
          manager_rude_employee = "Personnel et management")

colonnes <- paste0("theme_", names(noms))
attendues <- c(colonnes, "theme_dominant", "reviewer_id")
if (!all(attendues %in% names(donnees))) {
  stop("Le fichier LDA ne correspond pas au modèle à sept thèmes.")
}
stopifnot(!anyNA(donnees$reviewer_id), !anyDuplicated(donnees$reviewer_id))
P <- as.matrix(donnees[, colonnes, drop = FALSE])
colnames(P) <- names(noms)
modelise <- complete.cases(P)
identifie <- donnees$theme_dominant %in% names(noms)
stopifnot(is.numeric(P), any(modelise),
          all(rowSums(is.na(P)) %in% c(0, length(colonnes))),
          all(is.finite(P[modelise, ])), all(P[modelise, ] >= 0),
          all(abs(rowSums(P[modelise, ]) - 1) < 1e-5),
          all(donnees$theme_dominant %in% c(names(noms), "general", "theme_incertain", NA)),
          all(modelise == (identifie | donnees$theme_dominant %in% "theme_incertain")))
donnees$Theme <- unname(noms[donnees$theme_dominant])
donnees$Theme[donnees$theme_dominant %in% "general"] <- "Général"
donnees$Theme[donnees$theme_dominant %in% "theme_incertain"] <- "Incertain"
donnees$Theme[is.na(donnees$theme_dominant)] <- "Non classé"
niveaux <- c(unname(noms), "Général", "Incertain", "Non classé")
exporter <- function(x, nom) {
  write.csv(x, file.path(dossier, nom), row.names = FALSE, na = "",
            fileEncoding = "UTF-8")
}

stopifnot(all(c("review_theme", "review_english") %in% names(donnees)))

# Un avis très associé et un avis proche de la médiane pour chaque thème.
exemples <- list()
vocabulaire <- list()
exclus <- c("good", "great", "bad", "excellent", "terrible", "nice", "awesome",
            "amazing", "neutral", "mcdonald", "mcdonalds", "mcdonald's", "get",
            "go", "make", "like", "really", "very")
for (id in names(noms)) {
  i <- which(donnees$theme_dominant %in% id & !is.na(donnees$review_english))
  i <- i[order(P[i, id], decreasing = TRUE)]
  i <- i[!duplicated(donnees$review_english[i])]
  if (length(i)) {
    j <- c(i[1], i[which.min(abs(P[i, id] - median(P[i, id])))])
    type <- c("Proportion élevée", "Proche de la médiane")
    garder <- !duplicated(j)
    j <- j[garder]
    exemples[[id]] <- data.frame(Theme = unname(noms[id]), Type = type[garder],
      reviewer_id = donnees$reviewer_id[j], Proportion = P[j, id],
      Extrait = substr(donnees$review_english[j], 1, 200))
  }
  # Fréquence documentaire des mots observés dans les avis du thème,
  # pas la probabilité mot-thème issue du LDA.
  textes <- donnees$review_theme[donnees$theme_dominant %in% id]
  mots <- strsplit(tolower(textes[!is.na(textes)]), "[[:space:]]+")
  mots <- lapply(mots, function(m) unique(m[nchar(m) > 1 & !m %in% exclus]))
  f <- head(sort(table(unlist(mots)), decreasing = TRUE), 6)
  if (length(f)) vocabulaire[[id]] <- data.frame(Theme = unname(noms[id]),
    Mot = names(f), Effectif_documents = as.integer(f))
}
# Relire les extraits avant publication.
if (length(exemples)) exporter(do.call(rbind, exemples), "exemples_themes.csv")
if (length(vocabulaire)) exporter(do.call(rbind, vocabulaire), "vocabulaire_observe_par_theme.csv")
