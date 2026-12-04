# Recherche de démonstrations, parole et génération de trajectoires V5

Cette expérience mesure le passage de la consigne au choix d'une démonstration et à l'exécution physique par le Panda V5. Elle compare la recherche textuelle, la recherche qui exploite aussi les détections RGB-D et une référence sans démonstration. La comparaison entre BC et diffusion porte sur des actions à l'échelle de huit points de passage.

## Reproduire

Installer l'environnement V5 de base avec Python 3.11 comme décrit dans le [README](../../README.md), puis ajouter les dépendances de parole.

```bash
uv pip install --python .venv-v5/bin/python -r requirements-v5-speech-lock.txt
```

Sous Windows, remplacer `.venv-v5/bin/python` par `.venv-v5/Scripts/python.exe`. Installer eSpeak NG 1.51 sur Linux. Pour reproduire le montage Windows mesuré, le script suivant prépare la version Ubuntu 24.04 de eSpeak NG dans un cache utilisateur WSL.

```powershell
$env:PYTHONPATH = 'src'
wsl -e bash scripts/v5/espeak_wsl.sh --bootstrap
```

Le téléchargement du modèle acoustique Vosk est vérifié à sa première utilisation. Le modèle `vosk-model-small-en-us-0.15` est réextrait d'une archive SHA-256 `30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498`. Les demandes de transcription utilisent le vocabulaire ouvert du modèle. [Modèles Vosk](https://alphacephei.com/vosk/models)

L'essai de validation emploie huit scènes réservées à la validation, une seed et 80 mises à jour. Sous Windows, lancer depuis la racine du dépôt.

```powershell
& .venv-v5/Scripts/python.exe -m geopolicy_v5.multimodal run --config configs/v5/multimodal_smoke.json --out artifacts/v5/reproduction/multimodal-smoke/results --artifacts artifacts/v5/reproduction/multimodal-smoke/run --espeak-wsl
```

Inclure la bibliothèque C dans la reproduction instrumentée. Ce sont les commandes utilisées sur Windows x64, où le GCC déjà installé ciblait 32 bits.

```powershell
uv venv --python 3.11 .venv-v5-native
uv pip install --python .venv-v5-native/Scripts/python.exe ziglang==0.15.2
New-Item -ItemType Directory -Force artifacts/v5/native
& .venv-v5-native/Scripts/python.exe -m ziglang cc -target x86_64-windows-gnu -O2 -std=c99 -Wall -Wextra -Werror -shared native/v5/audio/fir.c -o artifacts/v5/native/fir.dll
$env:GEOPOLICY_V5_FIR_LIBRARY = (Resolve-Path artifacts/v5/native/fir.dll).Path
& .venv-v5/Scripts/python.exe -m pytest -q tests/v5/test_multimodal.py
& .venv-v5/Scripts/python.exe -m geopolicy_v5.multimodal run --config configs/v5/multimodal_final.json --out artifacts/v5/reproduction/multimodal-final/results --artifacts artifacts/v5/reproduction/multimodal-final/run --espeak-wsl --native-fir artifacts/v5/native/fir.dll
```

Sous Linux, une installation fonctionnelle de la simulation V5 et de eSpeak NG suffit à exécuter la même expérience.

```bash
export PYTHONPATH=src
mkdir -p artifacts/v5/native
cc -std=c99 -O2 -Wall -Wextra -Werror -fPIC -shared native/v5/audio/fir.c -o artifacts/v5/native/libfir.so
GEOPOLICY_V5_FIR_LIBRARY="$PWD/artifacts/v5/native/libfir.so" .venv-v5/bin/python -m pytest -q tests/v5/test_multimodal.py
.venv-v5/bin/python -m geopolicy_v5.multimodal run --config configs/v5/multimodal_final.json --out artifacts/v5/reproduction/multimodal-final/results --artifacts artifacts/v5/reproduction/multimodal-final/run --native-fir artifacts/v5/native/libfir.so
```

L'option `--native-fir` utilise le filtre C et contrôle chacun de ses résultats PCM contre la référence Python entière. Le test vérifie les entrées vides, les petits tableaux, les amplitudes limites et des données aléatoires. La commande fonctionne aussi avec la seule référence Python. La version d'eSpeak, du moteur ASR, des bibliothèques et de l'implémentation du filtre apparaît dans `summary.json`.

Rejeu de BC après exécution du protocole final. Adapter le chemin Python à l'environnement.

```powershell
& .venv-v5/Scripts/python.exe -m geopolicy_v5.multimodal replay --checkpoint artifacts/v5/reproduction/multimodal-final/run/bc_seed0.pt --scene-id 612000 --phrase "Move the red cube into the tray." --seed 0
```

## Corpus et séparation

Le jeu comprend deux cubes de couleurs connues, une destination dont les coordonnées sont étalonnées et des scènes procédurales disjointes. Le protocole final réserve les identifiants 610000–610063 à la collecte, 611000–611015 à la validation des trajectoires et 612000–612031 à la mesure finale. Le script teste les bornes sur tous les splits. Les rangs de la galerie proviennent exclusivement de trajectoires train dont le placement physique a réussi. Le professeur utilise les coordonnées simulées du cube pour corriger l'approche, puis ajoute un petit dégagement au transport. Le journal conserve aussi ses essais infructueux.

Chaque scène d'évaluation reçoit une consigne de couleur avec synonymes et une consigne de position latérale. Les formulations d'évaluation emploient des patrons distincts de ceux qui annotent les démonstrations. Les alias et le lexique latéral sont écrits manuellement. Les détecteurs RGB-D produisent deux centroïdes indexés par couleur à partir de la vue du poignet. Les deux méthodes de recherche ont accès aux mêmes candidats au moment de l'action. Le texte seul ne voit pas ces centroïdes pour classer la galerie.

Les textes de référence sont les consignes utilisées pour synthétiser les clips. Les deux variantes de voix d'eSpeak NG et deux cadences sont synthétiques. Le signal est rééchantillonné à 16 kHz, puis mélangé à du bruit gaussien blanc déterministe à 15, 5 ou 0 dB de rapport signal/bruit RMS calculé sur les échantillons actifs. La condition propre utilise le même signal sans ajout. Un PCM commun alimente les deux traitements, le brut et un filtre passe-bas FIR cinq coefficients `[1, 4, 6, 4, 1]/16`. La comparaison porte sur la voix synthétique et ce bruit contrôlé. [eSpeak NG](https://github.com/espeak-ng/espeak-ng)

Les consignes, annotations, configs, trajectoires synthétiques et résultats générés pour l'étude sont distribués avec le code sous la [licence MIT du dépôt](../../LICENSE). Les clips sont construits localement avec eSpeak NG, un outil sous GPL-3.0 ou ultérieure, sans en incorporer le binaire au dépôt. Le modèle acoustique externe est sous Apache-2.0. Les résultats incluent les textes de référence et hypothèses ASR, les voix, cadences, seeds de bruit et sommes SHA-256 des WAV, générés dans `artifacts/v5/multimodal`. [Licence d'eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING), [licence des modèles Vosk](https://alphacephei.com/vosk/models)

## Méthodes et mesures

- **Sans démonstration.** Correspondance par couleur ou côté détecté, puis points de passage nominaux calculés par le contrôleur partagé.
- **Texte.** Similarité cosinus sur TF-IDF avec normalisation lexicale et filtre par couleur lorsqu'elle est explicite. Le top-1 choisit le cube et fournit son exemple de déplacements relatifs aux points de passage.
- **Texte et scène.** Même score lexical, filtré par détection et côté demandé. La similarité de la direction de trajet privilégie un exemple vers un bac du même côté ou du côté opposé, suivant la configuration observée. La ressemblance de la translation XY départ–bac départage les exemples compatibles.
- **Parole.** Vosk transcrit chaque signal avant recherche texte et scène. Le WER microagrégé est le nombre total de substitutions, insertions et suppressions divisé par le nombre total de mots de référence. Recall@k est la fraction de requêtes avec au moins une démonstration pertinente dans les k premiers rangs. Une démonstration pertinente associe la couleur cible à la famille de transfert correcte, vérifiées hors ligne sur les annotations. La réussite est mesurée par le critère stable de placement MuJoCo.
- **Génération.** Les deux MLP prédisent une séquence de huit déplacements cartésiens par rapport aux points de passage nominaux. BC effectue une régression directe. La diffusion prédit la séquence nette sous une perturbation gaussienne, puis la génère par 16 pas DDIM depuis un bruit seedé. Le calendrier cosinus reprend le choix de diffusion des versions antérieures. Le contrôleur commun garde la pince et l'asservissement. [Diffusion Policy](https://arxiv.org/abs/2303.04137), [calendrier cosinus](https://proceedings.mlr.press/v139/nichol21a.html), [DDIM](https://arxiv.org/abs/2010.02502)

Les deux modèles voient les mêmes démonstrations et les mêmes minibatchs d'optimisation pour une seed donnée. Pour chaque séquence d'entraînement, l'une des deux entrées omet le contexte de démonstration et l'autre récupère un exemple sans auto-correspondance. Le test apparié garde le même cube et le même contrôleur, puis ajoute ou retire le contexte pour le même checkpoint. Les deux architectures utilisent 600 mises à jour AdamW de taille 32. Le temps par prédiction et le coût itératif de la diffusion sont mesurés dans les traces de l'expérience et diffèrent d'un budget égal en données et mises à jour.

Les résultats bruts incluent les mesures de collecte, les trajectoires expérimentales, les échecs et le succès de manipulation, les rangs pertinents et les courbes d'entraînement. Les relectures qui soumettent des paramètres physiques identiques sur une même scène partagent une exécution MuJoCo déterministe consignée. Les comptes de requêtes et de répétitions seedées décrivent le protocole. Les scènes distinctes demeurent les unités expérimentales.

## Travaux proches et limites

R+X utilise un modèle vision-langage pour extraire des gestes de longues vidéos humaines puis conditionne l'imitation en contexte. RAM transfère des affordances récupérées dans des données hors domaine. Ici les démonstrations sont exécutées et annotées dans le même environnement Panda et la recherche exploite les centroïdes calibrés d'un domaine à deux couleurs. Les différences de données, de contrôleur et de tâches empêchent de comparer directement les taux de réussite. [R+X](https://arxiv.org/abs/2407.12957), [RAM](https://proceedings.mlr.press/v270/kuang25a.html)

Le protocole sépare l'estimation des erreurs de transcription, la pertinence des recherches et le comportement de la simulation. Les corpus à nouveaux objets, les enregistrements réels, la généralisation des consignes au-delà du lexique calibré et les actions apprises à la fréquence du contrôleur restent à étudier.

## Résultats mesurés

L'essai de validation a exécuté 16 requêtes écrites et 64 transcriptions de 32 clips avec le filtre Python. Les chiffres ci-dessous proviennent exclusivement du test final. La galerie finale retient 48 démonstrations sur 64 tentatives. Chaque échec de collecte vient d'une vue poignet bloquée. Douze exemples réussis sur seize servent à suivre l'erreur de validation, puis les six checkpoints sont évalués à l'issue de 600 mises à jour chacun. [Validation courte](../../results/v5/multimodal/smoke/summary.json), [résumé final](../../results/v5/multimodal/final/summary.json)

| Consignes écrites | Recall@1 | Recall@3 | Recall@5 | Placement stable |
| --- | ---: | ---: | ---: | ---: |
| Sans démonstration | — | — | — | 48/64 |
| TF-IDF | 18/64 | 51/64 | 59/64 | 30/64 |
| TF-IDF et RGB-D | 48/64 | 48/64 | 48/64 | 48/64 |

Le gain de placement par rapport au texte seul vient des consignes latérales. La réussite passe de 6/32 à 24/32 pour ces consignes et atteint 24/32 avec les trois approches pour les consignes de couleur. Le parseur direct atteint aussi 24/32 sur les requêtes latérales. Les huit scènes à poignet bloqué produisent seize requêtes sans détection disponible. La recherche visuelle s'abstient sur ces requêtes, ce qui explique son plafond aux rangs élevés. La recherche textuelle peut encore retrouver une démonstration de la bonne couleur et de la bonne famille même lorsque la caméra ne permet pas de choisir le cube à saisir. [Requêtes écrites](../../results/v5/multimodal/final/written_rollouts.json)

| Bruit | WER brut | WER FIR | Recall@1 brut | Recall@1 FIR | Placement brut | Placement FIR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Propre | 41,94 % | 54,61 % | 30/64 | 32/64 | 30/64 | 32/64 |
| 15 dB | 63,49 % | 69,24 % | 17/64 | 11/64 | 17/64 | 11/64 |
| 5 dB | 79,11 % | 84,70 % | 5/64 | 6/64 | 5/64 | 6/64 |
| 0 dB | 94,41 % | 93,09 % | 5/64 | 10/64 | 5/64 | 10/64 |

Les 512 transcriptions viennent de 256 clips synthétiques. Le filtre améliore le succès à 0 dB dans ce test et le dégrade à 15 dB. À trois niveaux sur quatre, le WER augmente après filtrage. À voix propre, le taux de placement peut monter malgré une transcription moins fidèle, car les mots d'intention utiles au contrôleur comptent davantage que les mots de liaison. Le filtre C a donné exactement le même PCM que la référence Python pour chacun des 256 clips. [Manifest audio](../../results/v5/multimodal/final/audio_manifest.json), [transcriptions et rollouts](../../results/v5/multimodal/final/spoken_rollouts.json)

![Erreur de transcription, Recall à un et placement sur parole de synthèse](../../results/v5/multimodal/final/speech_tradeoffs.svg)

*Les traitements partagent les mêmes 64 requêtes à chaque niveau de bruit. La condition propre correspond à l'absence de bruit ajouté.* [Script de la figure](../../scripts/v5/plot_multimodal.py)

```powershell
& .venv-v5/Scripts/python.exe scripts/v5/plot_multimodal.py results/v5/multimodal/final/summary.json artifacts/v5/reproduction/speech_tradeoffs.svg
```

BC et diffusion obtiennent chacune **72/96** avec et sans exemple récupéré, à raison de 24/32 pour chaque seed. Les 72 cas avec un cube détecté par condition réussissent et les 24 cas restants sont des abstentions pour défaut de détection. La séquence diffusée et le conditionnement n'apportent aucun gain de placement observable sur cette tâche saturée une fois la perception réussie. La prédiction prend en moyenne 0,36–0,38 ms pour BC et 2,96–3,01 ms pour la diffusion sur les cas détectés. Ces temps proviennent du processus d'évaluation qui exécute aussi l'ASR. [Trajectoires et prédictions](../../results/v5/multimodal/final/learned_rollouts.json), [entraînement](../../results/v5/multimodal/final/training.json)

Le protocole final a pris 605 s localement, avec PyTorch sur CPU et trois threads de reconnaissance au maximum. Le rejeu du checkpoint BC seed 0 sur la scène 612000 reproduit exactement quinze champs, dont les points de passage, le placement stable et le score strict en 127 pas, sans contact interdit. Le contrôle a également retrouvé les SHA-256 des six checkpoints et des 256 fichiers PCM locaux. [Contrôle de rejeu et d'intégrité](../../results/v5/multimodal/final/checkpoint_replay.json)
