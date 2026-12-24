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

# Contrôles sur la distribution des thèmes du modèle existant.
# Les valeurs NPMI et beta ne figurent pas dans le CSV ; ce script ne les invente pas.
maximum <- marge <- rep(NA_real_, nrow(donnees))
maximum[modelise] <- apply(P[modelise, , drop = FALSE], 1, max)
marge[modelise] <- apply(P[modelise, , drop = FALSE], 1, function(x) {
  s <- sort(x, decreasing = TRUE)
  s[1] - s[2]
})
stopifnot(all(abs(P[cbind(which(identifie),
    match(donnees$theme_dominant[identifie], names(noms)))] - maximum[identifie]) < 1e-5))

incertain <- donnees$theme_dominant %in% "theme_incertain"
faible <- maximum < 0.35
proche <- marge < 0.05

bilan <- data.frame(
  Indicateur = c("Avis préparés", "Avis modélisés", "Thème dominant identifié",
                 "Avis généraux", "Avis incertains", "Avis non classés"),
  Effectif = c(nrow(donnees), sum(modelise), sum(identifie),
               sum(donnees$Theme == "Général"), sum(incertain),
               sum(donnees$Theme == "Non classé"))
)
bilan$Pourcentage <- 100 * bilan$Effectif / nrow(donnees)
exporter(bilan, "evaluation_affectations_LDA.csv")

# Conserver le statut initial du modèle, même si les proportions ont été
# arrondies lors de l'export du CSV.
bilan_incertitude <- data.frame(
  Indicateur = c("Avis incertains", "Maximum < 0,35 parmi les incertains",
                 "Marge < 0,05 parmi les incertains", "Deux critères parmi les incertains"),
  Effectif = c(sum(incertain), sum(incertain & faible, na.rm = TRUE),
               sum(incertain & proche, na.rm = TRUE),
               sum(incertain & faible & proche, na.rm = TRUE))
)
exporter(bilan_incertitude, "incertitude_themes.csv")
print(bilan)
