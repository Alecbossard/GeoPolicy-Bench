# Reproduire GeoPolicy Bench V5.1

V5.1 prolonge le banc V5 en trois études et un test de trajectoires. Les
résultats définitifs et les configurations gelées sont répartis par étude.
[Manuscrit](report.md) · [Preuves expérimentales](evidence.md) · [V5 historique](../v5/report.md)

| Étude | Commandes détaillées | Données et configurations |
| --- | --- | --- |
| Valeur de la vue du poignet | [Sélection de vue](view.md#reproduction) | [Protocole avant test](../../results/v51/view/frozen_test_protocol.json) · [Deux branches physiques](../../results/v51/view/test_pairs.jsonl) · [Politiques appariées](../../results/v51/view/test_policies.json) |
| Débit utile et pannes sous charge | [Service](service.md#reproduction-locale) | [Protocole](../../results/v51/service/protocol.json) · [Requêtes compressées](../../results/v51/service/requests.csv.gz) · [Seconde campagne](../../results/v51/service_replication/) |
| Parole humaine face à la synthèse | [Parole](speech.md#reproduction-locale) | [Sélection gelée](../../results/v51/speech/final/frozen.json) · [Lignes par source et modalité](../../results/v51/speech/final/rows.jsonl) |
| Trajectoires autour d'un passage | [Guidage](routes.md#reproduction) | [Protocole](../../results/v51/routes/final/protocol.json) · [Rollouts](../../results/v51/routes/final/rollouts.jsonl) · [Checkpoints](../../results/v51/routes/final/) |

## Vérifier les chiffres livrés

Depuis la racine du dépôt, ces commandes utilisent uniquement Python
standard et les fichiers de résultat versionnables.

```powershell
py -3.11 scripts/v51/check_delivery.py
py -3.11 scripts/v5/check_delivery.py
```

Chaque vérificateur de sous-étude est aussi invocable séparément. Le
vérificateur V5.1 contrôle les empreintes des fichiers livrés et recalcule
les totaux à partir des entrées brutes, notamment les placements et budgets
de chaque méthode ainsi que le plus haut palier de service qui satisfait
le seuil à toutes les répétitions. Les tests de simulation, de
reprise physique et de conteneur ont leurs propres commandes.

## Installer et rejouer

Sous Windows x64, utiliser Python 3.11.9, le verrou CPU V5 et OpenGL WGL.
Le poste des essais dispose d'un Ryzen 7 7435HS et d'une RTX 4060 Laptop
8 Go. Les petits entraînements, l'ASR et le service calculent sur CPU.
La RTX produit les rendus. La parole utilise en plus le verrou Vosk et
eSpeak NG 1.51. Le service peut se vérifier séparément et n'importe aucune
dépendance du simulateur dans la topologie WSL2 mesurée.
[Environnement V5 de référence](../v5/reproduction.md)

```powershell
py -3.11 -m venv .venv-v51
$py = ".\.venv-v51\Scripts\python.exe"
& $py -m pip install -r requirements-v5-windows-lock.txt -r requirements-v5-speech-lock.txt
& $py -m pip check
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -m pytest -q tests/v51
& $py scripts/v51/routes_audit.py --replay 632004 --seed 0
```

Le rejeu recharge le checkpoint diffusion seed 0, récupère sa démonstration
dans la galerie et compare points de passage, nombre de pas et verdict
physique au résultat initial. Les répétitions complètes des expériences
écrivent chacune dans un dossier vide sous `artifacts/v51`.
[Rejeu vérifié](../../results/v51/routes/final/audit.json) · [Vérifications locales](../../results/v51/local_checks.json)

Pour comparer les rejeux complets, placer les sorties des trois études dans
les sous-dossiers `view`, `routes` et `speech` d'un même répertoire.

```powershell
py -3.11 scripts/v51/compare_replays.py artifacts/v51/verification-20261204-132155
```

Cette vérification compare les décisions, résultats de simulation, points
de passage, transcriptions et rangs de recherche. Les temps d'exécution
sont exclus de la comparaison. Le rejeu des enregistrements a réutilisé
l'archive officielle Google et les fichiers Timers conservés localement
après contrôle des empreintes. [Résultat du rejeu complet](../../results/v51/replication.json)
