# GeoPolicy Bench V5.2

*Étude complémentaire sur la perception active et les commandes parlées · 4 décembre 2026*

Cette version complète [V5.1](../v51/report.md) avec un essai à budget
d'acquisition égal face à une règle informée et une évaluation de
commandes robotiques prononcées par de vrais locuteurs. Les fichiers V5.2
sont isolés. Les expériences de déploiement disponibles restent celles de
[V5.1](../v51/service.md).

## Sélection de vue avec observations imparfaites

Le Panda et le verdict de placement stable viennent de V5. Les positions
physiques sont générées avec de nouveaux identifiants. Le banc ajoute un
biais XY à la détection fixe, des pertes de détection et deux signaux
synthétiques accessibles avant la décision. Le proxy d'erreur fixe est
bruité et la disponibilité du poignet est un tirage conditionnel à deux
indices de télémétrie. Le sélecteur reçoit les indices, les supports pixels
et le prix. Le tirage latent, les mesures du poignet et les sorties
physiques restent à l'intérieur de l'évaluateur.

Les partitions comprennent 96 scènes d'entraînement, 24 de validation et
48 de test. L'entraînement des régressions linéaire et quadratique utilise
la différence de réussite des deux branches simulées. La pénalité est
choisie sur l'utilité de validation parmi les valeurs gelées. La règle
informée estime grossièrement le risque de la vue fixe multiplié par les
deux indices poignet. Les modèles et la règle exploitent les mêmes indices
disponibles. Les décisions de test sont écrites après les seules lectures
fixes et avant les lectures du poignet. Les comparaisons allouent une
fraction fixe de 25 % des scènes par prix et seed. Le protocole primaire
compare la régression quadratique et la règle informée. [Configuration](../../configs/v52/view.json) · [Plan gelé](../../results/v52/view/frozen.json) · [Décisions](../../results/v52/view/decisions_before_wrist.json)

| Méthode | Placements /144 | Vues achetées | Coût |
|---|---:|---:|---:|
| Fixe | 72 | 0 | 0 |
| Règle V5 | 82 | 36 | 6,30 |
| Diagnostic V5.1 | 82 | 36 | 6,30 |
| Heuristique informée | 87 | 36 | 6,30 |
| Régression linéaire | 85 | 36 | 6,30 |
| Régression quadratique | 83 | 36 | 6,30 |
| Fusion systématique | 96 | 144 | 25,20 |

Les 144 décisions par méthode correspondent à 48 scènes et trois
répétitions d'ajustement. L'évaluateur a effectué 60 appels de rollout
distincts sur le test. La différence appariée quadratique moins règle
informée est de **−2,78 points**. L'intervalle descriptif à 95 % est
[−8,33 ; +2,78] points après rééchantillonnage croisé des scènes par prix
et des seeds. Les régressions n'établissent aucun avantage face à la
règle informée dans cette expérience. La règle dépasse les deux versions
antérieures à budget identique. Huit scènes bénéficient de la vue
supplémentaire et leur répartition par prix rendrait toutes ces acquisitions
possibles pour une politique ayant accès aux deux verdicts. Cette borne
est un diagnostic rétrospectif. Les durées recomposées décrivent le banc
local, avec rendu désactivé quand l'évaluateur simule une vue inutilisable.
Elles excluent un délai physique de capteur. [Résultats bruts](../../results/v52/view/test.jsonl) · [Agrégats](../../results/v52/view/summary.json)

## Commandes robotiques humaines

Le corpus GRABO de KU Leuven fournit les enregistrements, les
transcriptions et les annotations d'action et de paramètres. Le test
emploie des commandes néerlandaises. La documentation de l'archive
identifie un seul locuteur anglophone, exclu de ce protocole. Les quatre
locuteurs de test sont réservés et l'index textuel utilise les
transcriptions de six autres locuteurs. Le tri déterministe choisit une
prise par locuteur et code de commande, avant toute reconnaissance.
L'analyse isole aussi les consignes multi-mots et le sous-ensemble des
formulations exactes absentes de l'index.

Le modèle Vosk néerlandais figé transcrit l'audio original ramené en mono
16 kHz. Un index de mots et un index de n-grammes de caractères classent
les cadres sémantiques possibles, avec l'action et tous ses paramètres.
Les transcriptions humaines de référence passent dans les mêmes index
pour localiser les erreurs du pipeline. Les sorties versionnables
contiennent des rangs et scores anonymisés. L'audio source et les poids
ASR sont conservés dans le cache local. [Conditions de réutilisation GRABO](https://www.esat.kuleuven.be/psi/speech/downloads) · [Modèles Vosk](https://alphacephei.com/vosk/models) · [Sélection figée](../../results/v52/grabo/frozen.json)

Les 144 clips sont tous des consignes de plusieurs mots. L'index de
153 couples formulation–cadre couvre 36 cadres. Le taux d'erreur de
transcription est de 68,0 % sur 650 mots, et de 74,4 % sur les 53
commandes dont la formulation exacte est absente de l'index.

| Entrée et index | Cadres exacts en tête /144 | Cadres dans les trois premiers /144 | Cadres exacts en tête sur formulations inédites /53 |
|---|---:|---:|---:|
| Transcription ASR, mots | 60 | 89 | 14 |
| Transcription ASR, caractères | 74 | 106 | 19 |
| Transcription de référence, mots | 130 | 144 | 39 |
| Transcription de référence, caractères | 139 | 144 | 48 |

Les n-grammes de caractères retrouvent plus souvent le cadre annoté en
tête sur ce banc. L'écart entre ASR et texte de référence fait de la
reconnaissance vocale le premier facteur limitant dans cette campagne.
L'unité d'échantillonnage pour la généralisation des voix reste le
locuteur, avec quatre personnes au test. Les cadres sont évalués jusqu'à
leur classement sémantique. Leur exécution par le Panda est hors de ce
nouveau banc. [Scores par clip](../../results/v52/grabo/rows.jsonl) · [Agrégats](../../results/v52/grabo/summary.json)

Alec Bossard a demandé l'extension et fixé les objectifs. Codex a réalisé
les scripts, les exécutions et la rédaction de ce complément. Le statut
des écarts et l'attribution sont repris dans le [tableau des preuves](evidence.md).

## Reproduction

Utiliser Python 3.11 et les dépendances Windows et parole de [V5.1](../v51/README.md).
Les commandes écrivent dans des destinations neuves. Pour le protocole audio,
télécharger l'archive GRABO et le modèle Vosk aux URL de la
[configuration audio](../../configs/v52/grabo.json), les placer dans
`artifacts/v52/speech` et conserver les noms de fichier indiqués. Le
programme exige les SHA-256 gelés avant d'ouvrir les archives.

```powershell
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$py = '.venv/Scripts/python.exe'
& $py scripts/v52/view.py --output artifacts/v52/view-reproduction
& $py scripts/v52/grabo.py --assets artifacts/v52/speech --output artifacts/v52/grabo-reproduction
& $py scripts/v52/check_results.py
```

Le dernier contrôle recalcule les métriques livrées. Il vérifie aussi
les splits et recompose les actions à partir des modèles gelés et des
seules informations disponibles avant achat.
