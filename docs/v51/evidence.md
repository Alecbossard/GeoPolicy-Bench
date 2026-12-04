# Preuves expérimentales V5.1

Les statuts décrivent les capacités évaluées et leurs limites.
[Manuscrit](report.md) · [Reproduction](README.md)

| Écart ciblé | Statut | Preuve et périmètre |
| --- | --- | --- |
| Valeur de l’observation sur entrées ambiguës | **Démontré** | 69/96 contre 57/96 à 24 achats et 4,20 unités, sur 32 scènes, trois seeds et des détections RGB-D altérées. Deux scènes à entrées effectives identiques ont une issue de fusion différente. [Mesures](../../results/v51/view/summary.json) · [Test d’ambiguïté](../../results/v51/view/verification.json) |
| Valeur ajoutée propre à l’apprentissage | **Manquant** | La règle diagnostique atteint aussi 69/96 avec exactement les décisions du modèle à budget égal. La régression est comparée aux deux checkpoints V5 et à LinUCB adapté. [Comparaison](view.md#résultats-définitifs) |
| Contribution originale en recherche ML | **Partiel** | Protocole d'acquisition à budgets et prix appariés, avec analyse des cas ambigus. La comparaison à LinUCB porte sur une adaptation et la valeur ajoutée face à la règle informée reste à établir. [Méthode](report.md#2-combien-vaut-la-vue-du-poignet) |
| Effet du guidage par démonstration | **Démontré** | Rejeu pertinent 54/54 contre 43/54 aléatoire sur un passage avec contacts MuJoCo. La règle géométrique obtient également 54/54. [Trajectoires et issues](../../results/v51/routes/final/rollouts.jsonl) |
| Génération face à BC, même budget d’entraînement | **Démontré** | Sans démo, diffusion 50/54 et BC 36/54. Avec démo pertinente, 54/54 pour les deux. Séquences de deux décalages au-dessus du contrôleur commun. [Contrastes](../../results/v51/routes/final/summary.json) · [Entraînement](../../results/v51/routes/final/training.json) |
| Consignes prononcées par des locuteurs réservés | **Partiel** | 52 clips authentiques et 42 identifiants de locuteurs réservés au total dans deux corpus. Directions : 20/32 placements humains contre 12/32 en synthèse. Phrases d’assistant adaptées : 11/20 contre 10/20. Les consignes robotiques naturelles multi-mots restent à mesurer. [Corpus et limites](speech.md) · [Mesures par cas](../../results/v51/speech/final/rows.jsonl) |
| Charge ouverte, plusieurs répliques, variabilité | **Démontré** | Deux campagnes de 24 fenêtres alternées à quatre paliers, sur un poste et deux contextes réseau. À 800 offres/s, trois répliques ramènent le p95 HTTP médian de 13,29 à 4,77 ms puis de 11,98 à 4,66 ms. Une réplique tient ce palier uniquement lors de la seconde campagne. [Campagne initiale](../../results/v51/service/summary.json) · [Réplication](../../results/v51/service_replication/summary.json) |
| Arrêt et résilience sous charge | **Démontré** | Douze arrêts à 500 offres/s. Pendant le redémarrage, 7–10 offres échouent par essai à trois répliques et 485–516 à une. [Synthèse](service.md#seconde-campagne) |
| Débit entre hôtes et résilience distribuée | **Manquant** | Windows → WSL2 NAT sur un seul laptop. Les répliques partagent les mêmes ressources physiques. [Topologie](../../results/v51/service/protocol.json) |
| Reproduction et contrôle logiciel | **Démontré** | Configurations gelées, checkpoints identifiés, audits bruts indépendants, tests de régression et rejeu d’une trajectoire générée. [Procédure](README.md) · [Contrôles](../../results/v51/local_checks.json) |
| Rédaction scientifique et premier auteur | **Partiel** | Manuscrit local, références et contribution déclarée. La validation scientifique humaine et les démarches éditoriales restent à faire. [Attribution](report.md#6-portée-et-contribution-à-un-futur-article) |
