library(dplyr)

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

# Répartition sur l'ensemble du corpus préparé
repartition <- as.data.frame(table(Theme = factor(donnees$Theme, levels = niveaux)))
names(repartition)[2] <- "Effectif"
repartition$Pourcentage <- 100 * repartition$Effectif / nrow(donnees)

# Poids moyen des thèmes parmi les avis modélisés
importance <- data.frame(Theme = unname(noms), Part = 100 * colMeans(P[modelise, , drop = FALSE]))

# Sentiments issus des notes, parmi les avis dont le thème est identifié
avis <- donnees[identifie, ]
stopifnot(all(c("sentiment", "rating_num", "store_address") %in% names(avis)))
s <- avis[avis$sentiment %in% c("négatif", "neutre", "positif"), ]
tab <- as.data.frame(table(Theme = factor(s$Theme, levels = unname(noms)),
                           Sentiment = factor(s$sentiment, levels = c("négatif", "neutre", "positif"))))
names(tab)[3] <- "Effectif"
sentiments <- tab %>% group_by(Theme) %>%
  mutate(Part = ifelse(sum(Effectif) > 0, 100 * Effectif / sum(Effectif), 0)) %>% ungroup()

notes <- avis %>% filter(rating_num %in% 1:5) %>% group_by(Theme) %>%
  summarise(Effectif = n(), Moyenne = round(mean(rating_num), 2),
            Mediane = median(rating_num), .groups = "drop")

# Plusieurs thèmes peuvent dépasser le seuil de 20 % dans un même avis.
presence <- 1L * (P[modelise, , drop = FALSE] >= 0.20)
multi <- as.data.frame(table(Nb_themes = rowSums(presence)))
names(multi)[2] <- "Effectif"
multi$Pourcentage <- 100 * multi$Effectif / nrow(presence)
co <- crossprod(presence)
rownames(co) <- colnames(co) <- unname(noms)
associations <- as.data.frame(as.table(co))
names(associations) <- c("Theme1", "Theme2", "Effectif")
associations$Part <- 100 * associations$Effectif / nrow(presence)

# Dix restaurants ayant le plus d'avis identifiés parmi ceux avec au moins 30.
rest <- avis %>% filter(!is.na(store_address), nzchar(store_address))
selection <- rest %>% count(store_address, sort = TRUE) %>% filter(n >= 30) %>%
  slice_head(n = 10) %>% mutate(Restaurant = paste0("R", row_number()))
restaurants <- NULL
if (nrow(selection) > 0) {
  tab_rest <- as.data.frame(table(
    Restaurant = factor(rest$store_address, levels = selection$store_address,
                        labels = selection$Restaurant),
    Theme = factor(rest$Theme, levels = unname(noms))))
  names(tab_rest)[3] <- "Effectif"
  restaurants <- tab_rest %>% group_by(Restaurant) %>%
    mutate(Part = 100 * Effectif / sum(Effectif)) %>% ungroup() %>%
    left_join(selection[, c("Restaurant", "store_address")], by = "Restaurant")
}

# Exportation des tableaux
exporter(repartition, "repartition_themes.csv")
exporter(importance, "importance_themes.csv")
exporter(sentiments, "sentiments_par_theme.csv")
exporter(notes, "notes_par_theme.csv")
exporter(multi, "repartition_multithemes.csv")
exporter(associations, "associations_themes.csv")
if (!is.null(restaurants)) {
  exporter(selection, "selection_restaurants.csv")
  exporter(restaurants, "themes_par_restaurant.csv")
}
print(repartition)
