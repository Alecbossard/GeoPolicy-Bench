# Preuves expérimentales V5.2

[Rapport et reproduction](report.md) · [Preuves V5.1](../v51/evidence.md)

| Écart ciblé | Statut | Preuve |
|---|---|---|
| Décision d'acquérir une observation avec coût | Démontré en simulation | Protocoles gelés, comparaisons appariées, budgets et informations d'entrée contrôlés sur 48 scènes inédites. [Mesures V5.2](../../results/v52/view/summary.json) |
| Supériorité du modèle appris face à une règle informée | À démontrer | À 36 acquisitions, la règle informée obtient 87/144 placements. Les régressions linéaire et quadratique obtiennent 85/144 et 83/144. La comparaison primaire ne met pas en évidence de gain. [Analyse V5.2](report.md#sélection-de-vue-avec-observations-imparfaites) |
| Charge, latence et reprise en présence de plusieurs répliques | Démontré sur un poste | Deux campagnes Windows–WSL2 et 12 essais d'arrêt. Trois répliques améliorent le p95 à 800 offres/s et réduisent les échecs pendant la reprise. [Réplication V5.1](../v51/service.md#seconde-campagne) |
| Capacité et disponibilité entre hôtes physiques | À démontrer | Mesures disponibles sur une seule machine. Aucun second hôte physique disponible pour cette étude. [Topologie V5.1](../../results/v51/service/protocol.json) |
| Apprentissage par imitation, diffusion et rejeu | Démontré dans le banc simulé | Placements stables avec détection de contacts, données et budgets d'entraînement appariés et confrontations à la règle géométrique. [Trajectoires V5.1](../v51/routes.md) |
| Parole humaine et interprétation de commandes robotiques | Démontré sur le corpus GRABO | 144 consignes de plusieurs mots et quatre locuteurs réservés. Sur audio humain, le rappel de cadres exacts en position 1 passe de 60/144 à 74/144 avec l'index de caractères. Le WER de 68 % et le périmètre néerlandophone bornent la généralisation. [Mesures V5.2](../../results/v52/grabo/summary.json) |
| Publication scientifique en premier auteur | Manuscrit local | Le candidat a fixé les objectifs de l'étude. Codex a réalisé les expériences et préparé les analyses. Le manuscrit et la contribution de l'auteur restent à relire avant décision éditoriale. [Attribution V5.1](../v51/report.md#6-portée-et-contribution-à-un-futur-article) |
