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
figures <- file.path(dossier, "figures")
dir.create(figures, recursive = TRUE, showWarnings = FALSE)

stopifnot(all(c("reviewer_id", "review_theme", "langue", "traduit") %in% names(donnees)),
          !anyNA(donnees$reviewer_id), !anyDuplicated(donnees$reviewer_id))
exporter <- function(x, nom) {
  write.csv(x, file.path(dossier, nom), row.names = FALSE, na = "",
            fileEncoding = "UTF-8")
}
style <- theme_minimal(base_size = 12) +
  theme(plot.title = element_text(hjust = 0.5), legend.position = "bottom")

enregistrer <- function(graphique, nom, largeur = 9, hauteur = 5) {
  ggsave(file.path(figures, nom), graphique, width = largeur,
         height = hauteur, dpi = 180, bg = "white")
}

# Bilan des textes conservés
texte <- trimws(ifelse(is.na(donnees$review_theme), "", donnees$review_theme))
present <- nzchar(texte)
mots <- strsplit(texte, "[[:space:]]+")
nb_mots <- lengths(mots)
nb_mots[!present] <- 0L
traduit <- tolower(as.character(donnees$traduit)) %in% c("true", "t", "1")
stopifnot(!anyNA(donnees$traduit))

bilan <- data.frame(
  Indicateur = c("Avis exportés", "Textes exploitables", "Textes distincts non vides",
                 "Longueur moyenne (mots)", "Longueur médiane (mots)", "Avis traduits"),
  Valeur = c(nrow(donnees), sum(present), length(unique(texte[present])),
             mean(nb_mots), median(nb_mots), sum(traduit))
)
exporter(bilan, "bilan_preparation.csv")

# Si la préparation commune est disponible, mesurer le nombre de lignes exclues.
# Le fichier final ne permet pas de retrouver la raison précise de chaque exclusion.
entree <- file.path(racine, "src", "data", "McDonald_s_Reviews_prepared.csv")
if (file.exists(entree)) {
  commun <- read.csv(entree, stringsAsFactors = FALSE, check.names = FALSE,
                     fileEncoding = "UTF-8", na.strings = "")
  if ("reviewer_id" %in% names(commun) && !anyNA(commun$reviewer_id) &&
      !anyDuplicated(commun$reviewer_id) && all(donnees$reviewer_id %in% commun$reviewer_id)) {
    exporter(data.frame(Indicateur = c("Avis en entrée", "Avis exportés", "Avis exclus"),
               Effectif = c(nrow(commun), nrow(donnees), nrow(commun) - nrow(donnees))),
             "bilan_entree_sortie.csv")
  } else warning("Les identifiants du fichier commun ne correspondent pas au fichier préparé.")
}

# Langues retenues et traductions effectuées (non validées manuellement)
langue <- ifelse(is.na(donnees$langue), "Non renseignée", donnees$langue)
langues <- as.data.frame(table(Langue = langue))
names(langues)[2] <- "Effectif"
langues$Pourcentage <- 100 * langues$Effectif / nrow(donnees)
exporter(langues, "langues_retenues.csv")

traductions <- as.data.frame(table(Langue = langue, Traduit = traduit))
names(traductions)[3] <- "Effectif"
traductions <- traductions[traductions$Effectif > 0, ]
traductions$Pourcentage <- 100 * traductions$Effectif / nrow(donnees)
exporter(traductions, "bilan_traductions.csv")

g <- ggplot(langues, aes(Langue, Pourcentage)) +
  geom_col(fill = "steelblue", width = 0.6) +
  geom_text(aes(label = sprintf("%.2f %% (%d)", Pourcentage, Effectif)), vjust = -0.5) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(title = "Langues retenues dans les avis exportés", x = "Langue", y = "Avis (%)") + style
enregistrer(g, "langues_retenues.png")

# Mots les plus fréquents après préparation
frequences <- sort(table(unlist(mots[present], use.names = FALSE)), decreasing = TRUE)
vocabulaire <- data.frame(Mot = names(frequences), Effectif = as.integer(frequences))
exporter(vocabulaire, "vocabulaire_prepare.csv")
g <- ggplot(head(vocabulaire, 20), aes(reorder(Mot, Effectif), Effectif)) +
  geom_col(fill = "steelblue") + coord_flip() +
  labs(title = "Les 20 mots les plus fréquents après préparation",
       x = NULL, y = "Occurrences") + style
enregistrer(g, "vocabulaire_prepare.png", 9, 6)

# Longueur des avis préparés
classes <- cut(nb_mots[present], c(0, 1, 3, 10, 30, Inf),
               labels = c("1", "2-3", "4-10", "11-30", "31 et +"))
longueurs <- as.data.frame(table(Classe = classes))
names(longueurs)[2] <- "Effectif"
longueurs$Pourcentage <- 100 * longueurs$Effectif / sum(longueurs$Effectif)
exporter(longueurs, "longueur_textes_prepares.csv")
g <- ggplot(longueurs, aes(Classe, Pourcentage)) +
  geom_col(fill = "steelblue") +
  geom_text(aes(label = sprintf("%.1f %% (%d)", Pourcentage, Effectif)), vjust = -0.4) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(title = "Longueur des avis après préparation", x = "Nombre de mots", y = "Avis (%)") + style
enregistrer(g, "longueur_textes_prepares.png")
print(bilan)
