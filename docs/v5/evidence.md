# Preuves expérimentales V5

Les statuts décrivent les preuves produites par GeoPolicy Bench V5 et leur périmètre.
[Manuscrit](report.md) · [Reproduction](reproduction.md)

| Compétence visée | Statut | Preuve et portée |
| --- | --- | --- |
| Prise de décision séquentielle et planification | Démontrée | 672 rollouts de placement Panda avec contrôleur commun. À 24 acquisitions, Q réussit 72/96 placements contre 51/96 et 60/96 pour les références appariées. [Protocole](../../results/v5/sequential/protocol.json) · [Analyse](../../results/v5/paired_analysis.json) |
| Apprentissage par renforcement | Démontrée | Q tabulaire et DQN sur retours physiques, trois seeds et rejeu des six historiques d’entraînement. [Vérification](../../results/v5/sequential/checkpoint_verification.json) |
| Conception expérimentale et analyse quantitative | Démontrée | Contrôles positif et négatifs, splits disjoints, test apparié, conclusions négatives et analyse bootstrap recalculable. [Analyse brute](../../results/v5/paired_analysis.json) |
| Vision et fusion multimodale | Démontrée | Détections géométriques issues de deux vues RGB-D, occultations synthétiques et recherche texte + scène. [Acquisition](sequential.md) · [Recherche](multimodal.md) |
| Recherche d’information et NLP | Démontrée | Sur 64 consignes réservées, le Recall@1 passe de 18/64 avec TF-IDF à 48/64 avec la scène RGB-D. Le Recall@5 passe de 59/64 à 48/64. [Évaluation écrite](../../results/v5/multimodal/final/written_rollouts.json) |
| Traitement de la parole | Partiellement démontrée | 512 transcriptions Vosk sur 256 signaux synthétiques eSpeak NG, filtre et SNR appariés, WER et mesures aval. La parole humaine reste à évaluer. [Évaluation parlée](../../results/v5/multimodal/final/spoken_rollouts.json) |
| Modélisation générative et imitation | Démontrée | Les quatre bras BC/diffusion × avec/sans démonstration donnent chacun 72/96 placements. Les données et mises à jour sont communes. [Rollouts d’actions](../../results/v5/multimodal/final/learned_rollouts.json) |
| Systèmes ML, déploiement et optimisation | Démontrée | Service du checkpoint Q, conteneur local, deux modes HTTP appariés, p50/p95/p99, débit, mémoire et erreurs à plusieurs concurrences. [Protocole et données](service.md) |
| Observabilité et résilience | Démontrée | Échéance dépassée, arrêt de worker, mesure de récupération et captures des métriques. [Injections](../../results/v5/service/failures.json) |
| Systèmes distribués à grande échelle | Manquante | Les mesures portent sur la boucle locale d’un seul poste et deux workers. [Périmètre](service.md) |
| Python et PyTorch | Démontrée | Composants séparés, simulations et apprentissages CPU exécutés, verrou et tests. [Code et tests](../../src/geopolicy_v5/) · [Tests](../../tests/v5/) |
| C | Démontrée | Filtre FIR 16 bits invoqué dans le flux parole et vérifié bit à bit contre NumPy sur les 256 signaux et les entrées limites. [Source du filtre](../../native/v5/audio/fir.c) · [Test](../../tests/v5/test_multimodal.py) |
| Java | Démontrée | Client JDK 17+ qui valide deux décisions et l’identité du checkpoint sur le service exécuté. [Client Java](../../deployment/v5/GeoPolicyClient.java) · [Journal](../../results/v5/service/java.txt) |
| Reproductibilité et qualité logicielle | Démontrée | Entrées d’exécution, verrous, checkpoints, contrôles CI définis et contrôles locaux exécutés. [Guide](reproduction.md) · [Workflow](../../.github/workflows/v5.yml) |
| Communication scientifique | Partiellement démontrée | Manuscrit local, tables traçables et comparaison aux travaux proches. Relecture externe et soumission restent à faire. [Manuscrit](report.md) |
