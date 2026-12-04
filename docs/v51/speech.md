# Commandes parlées par des locuteurs réels

V5.1 compare des enregistrements humains, des commandes reproduites avec la
recette de synthèse V5 et une référence textuelle. Le même placement Panda
s'exécute pour les trois bras. Le test mesure la transcription, le rappel de
démonstrations et le placement stable comme trois issues distinctes. [Protocole avant évaluation](../../results/v51/speech/final/frozen.json)

## Sources et partitions

- **Google Speech Commands v0.02.** Le test officiel fournit 16 consignes
  « left » et 16 « right », une prise pour chacun de 32 locuteurs anonymes
  distincts. La sélection déterministe utilise les chemins et identifiants
  de l'archive, sans écouter ni transcrire les candidats. L'interprète
  sélectionne le cube du côté demandé. Les enregistrements d'un mot sont de
  la parole humaine et servent ici de commandes complètes d'une interface
  à deux choix. Pete Warden et Google distribuent l'archive sous CC BY 4.0.
  [Publication](https://arxiv.org/abs/1804.03209) · [Archive officielle](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz)
- **Timers and Such v1.0.** Le test humain officiel fournit deux
  demandes par locuteur, une alarme et un minuteur, pour chacun des dix
  identifiants de locuteurs. Le programme vérifie qu'ils sont absents des
  tables officielles d'entraînement et de validation, puis exclut les
  formulations exactes de ces deux tables et les doublons entre requêtes.
  La sélection par empreinte dépend seulement de l'identifiant, du chemin,
  de l'intention et du texte de référence. Elle ignore les sorties ASR
  fournies par le corpus. Le score de mots utilise la transcription
  officielle normalisée, où les nombres figurent en toutes lettres.
  Le protocole transfère ces demandes d'assistant vocal à une interface
  Panda, où « timer » et « alarm » sélectionnent respectivement le cube
  rouge et le cube vert. Loren Lugosch et al. publient le corpus sous CC0.
  [Article et licence](https://arxiv.org/abs/2104.01604) · [Archive officielle](https://zenodo.org/records/4623772)

Le test court a fait tourner quatre commandes synthétiques de mise au point
sur des scènes séparées. Cette phase utilise des formulations distinctes des
commandes finales. Les poids acoustiques du modèle Vosk sont figés et aucun
enregistrement humain n'intervient dans le réglage de cette expérience.
L'entraînement antérieur du modèle est celui de sa distribution amont.
Les mémoires audio et les archives téléchargées restent dans le cache local
V5.1. Le registre de test publie les références, les chemins dans les
archives et les empreintes des signaux. [Test court](../../results/v51/speech/smoke/summary.json) · [Configuration](../../configs/v51/speech_protocol.json)

## Protocole apparié

Chaque clip humain dispose d'une scène unique. Les trois modalités partagent
la scène, le texte de référence, la galerie V5 de 48 démonstrations, les
détections RGB-D du poignet et le contrôleur. Les variantes synthétiques
utilisent eSpeak NG 1.51, les deux voix et vitesses de la recette V5, puis
son prétraitement mono 16 kHz. Plusieurs scènes réutilisent une synthèse
identique. Les enregistrements humains gardent leur bruit d'origine. Le
contraste humain–synthétique mêle les différences de voix et d'environnement
acoustique. [Recette synthétique V5](../v5/multimodal.md) · [Modèle acoustique Vosk](https://alphacephei.com/vosk/models)

L'ASR est le même Vosk anglais à vocabulaire ouvert sur les deux origines
audio. Un lexique fixe ne déclenche la recherche que si la sortie contient
un côté ou un mot d'intention univoque, selon le corpus. Une sortie ambiguë
provoque l'abstention. L'étiquette cible n'est utilisée que pour positionner
la scène et mesurer l'issue. La recherche emploie les détections et le
classement V5. Le Recall@k requiert un exemple du bon objet et de la bonne
famille de déplacement parmi les k premiers. Le robot exécute la trajectoire
du premier candidat retrouvé avec le contrôleur V5. Les bras aux entrées
physiques identiques partagent un rollout. L'interface d'assistant vocal
évalue le choix d'un objet à partir d'un mot d'intention dans une phrase réelle. Le choix du geste
reste un placement commun et la demande d'origine s'adresse à un
assistant domestique. [Mesures par scène et par modalité](../../results/v51/speech/final/rows.jsonl)

## Résultats finaux

| Corpus et entrée | Erreurs de mots / mots (WER) | Rappel @1 / @3 / @5 | Placements stables |
| --- | ---: | ---: | ---: |
| Google, humain | 5/32 (15,63 %) | 20 / 20 / 20 sur 32 | 20/32 |
| Google, eSpeak V5 | 16/32 (50,00 %) | 12 / 12 / 12 sur 32 | 12/32 |
| Google, texte de référence | — | 24 / 24 / 24 sur 32 | 24/32 |
| Timers, humain | 64/176 (36,36 %) | 11 / 11 / 11 sur 20 | 11/20 |
| Timers, eSpeak V5 | 73/176 (41,48 %) | 10 / 10 / 10 sur 20 | 10/20 |
| Timers, texte de référence | — | 15 / 15 / 15 sur 20 | 15/20 |

Les 52 enregistrements totalisent 104 transcriptions appariées, 156
passages dans la chaîne de contrôle et 71 demandes physiques uniques
après réutilisation des entrées identiques. Les conditions entièrement
masquées limitent les références écrites à 24/32 et 15/20 placements.
Le rappel et le placement ont les mêmes numérateurs ici. Ils sont mesurés
séparément.

Sur Google, huit placements réussissent uniquement avec la voix humaine
et aucun uniquement avec la synthèse. Le modèle Vosk reconnaît « right »
dans les quatre configurations eSpeak et ne retrouve « left » dans
aucune. Cet écart humain–synthétique dépend donc fortement de ce mot et des
voix choisies. Sur Timers, les placements divergent dans les deux sens
(3 uniquement humains, 2 uniquement
synthétiques). Les erreurs qui laissent intact le mot d'intention
peuvent encore produire un placement. Les nombres et la formulation
complète comptent pour le WER. Le comparatif historique V5 porte sur
64 formulations de manipulation différentes en propre et à SNR fixé.
Le comparatif apparié ci-dessus contrôle la formulation et le scénario de
chaque clip en réappliquant sa recette de synthèse.

[Registre recalculé et appariement humain–synthétique](../../results/v51/speech/final/audit.json) · [Agrégats complets](../../results/v51/speech/final/summary.json)

## Reproduction locale

Installer l'environnement Windows Python 3.11.9, les deux verrous V5 et
eSpeak NG 1.51 selon le guide V5. Les archives officielles sont récupérées
et vérifiées dans `artifacts/v51/speech/data`. L'archive Google
d'environ 113 Mo et les trois tables Timers sont validées par SHA-256.
Le lecteur ZIP indexe l'archive Timers par plages d'octets HTTP et lit
les seuls fichiers WAV retenus, avec le CRC de chaque membre. Le registre
garde aussi le SHA-256 des fichiers WAV réellement utilisés. Le cache Vosk V5.1 peut
réutiliser une copie vérifiée de l'archive Vosk V5 déjà présente.
[Environnement V5 et eSpeak NG](../v5/reproduction.md)

```powershell
$py = ".\.venv-v5\Scripts\python.exe"
$env:PYTHONPATH = "src"
& $py -m pytest -q tests/v51/test_speech.py
& $py -m geopolicy_v51.speech --profile smoke --espeak-wsl --output artifacts/v51/speech/replay-smoke
& $py -m geopolicy_v51.speech --profile final --espeak-wsl --output artifacts/v51/speech/replay-final
& $py scripts/v51/speech_audit.py
```

Sous Linux, une installation V5 fonctionnelle et eSpeak NG 1.51 suffisent.
Lancer le module sans `--espeak-wsl` pour utiliser le binaire local.
La validation des fichiers livrés par `speech_audit.py` utilise
uniquement Python standard et les journaux fournis.
