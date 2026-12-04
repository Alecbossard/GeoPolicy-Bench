# Reproduire GeoPolicy Bench V5

Les commandes partent de la racine du dépôt. Le poste des mesures exécute
Windows, Python 3.11.9, le rendu MuJoCo OpenGL sur RTX 4060 Laptop (8 188 MiB)
et les réseaux et services V5 sur CPU. Les temps utilisent ce poste et les
profils indiqués. [Identité du poste](../../results/v5/host.json)

## Rejouer le sélecteur

Dans PowerShell, créer un environnement Python 3.11.9 x64 dédié et vérifier la
cohérence de ses dépendances. Le verrou V5 conserve les versions du simulateur
et utilise la roue PyTorch CPU. MuJoCo utilise toujours le rendu OpenGL.

```powershell
py -3.11 -m venv .venv-v5
$py = ".\.venv-v5\Scripts\python.exe"
& $py --version
& $py -m pip install -r requirements-v5-windows-lock.txt
& $py -m pip check
$env:PYTHONPATH = "src"
& $py -m geopolicy_v5.sequential replay --checkpoint results/v5/sequential/selector_seed0.json --scene 608002
```

La sortie JSON donne les deux détections fixes, le choix d'acquisition, la
détection au poignet si demandée et le verdict physique. Le répertoire
[results/v5/sequential](../../results/v5/sequential/) inclut le checkpoint,
le protocole et les résultats de la scène, seed 0, méthode `rl`. Les
durées du rejeu reflètent le poste et la charge du moment. Pour utiliser la
même roue PyTorch CUDA que lors des mesures, installer dans un environnement
séparé le verrou historique avec l'index cu128. Les entraînements V5 mesurés
ont eux-mêmes calculé sur CPU. [Verrou V5 Windows](../../requirements-v5-windows-lock.txt) · [Verrou des mesures](../../requirements-lock.txt) · [Contrôle de rejeu isolé](../../results/v5/reproduction_check.json)

## Vérifier et relancer l'étude de sélection de vue

```powershell
& $py scripts/v5/check_delivery.py
& $py -m pytest -q tests/v5 -m "not simulation and not gpu"
& $py -m geopolicy_v5.sequential smoke --output artifacts/v5/sequential-smoke-reproduction
& $py -m geopolicy_v5.sequential run --output artifacts/v5/sequential-reproduction
& $py scripts/v5/analyze_sequential.py --rollouts artifacts/v5/sequential-reproduction/test_rollouts.jsonl --output artifacts/v5/sequential-reproduction/paired_analysis.json
```

Pour recalculer les résultats livrés sans le simulateur ni les checkpoints en
mémoire, utiliser Python 3.11 seul avec `python scripts/v5/check_delivery.py`.
Ce contrôle vérifie les empreintes des fichiers, le protocole et les agrégats
recalculés sur les trois ensembles bruts. Pour reproduire la figure avec Matplotlib, exécuter
`python scripts/v5/analyze_sequential.py --figure artifacts/v5/selection.png`.
Une réexécution garde ses sorties dans un dossier vide sous `artifacts/v5`.

## Étude multimodale et composants natifs

Installer le [verrou parole](../../requirements-v5-speech-lock.txt) dans
l'environnement dédié. La première exécution vérifie les octets du modèle
Vosk téléchargé. Sur Windows, l'aide WSL utilise Ubuntu 24.04 pour lancer
eSpeak NG 1.51. Les WAV sont générés localement. Les modes de compilation du
filtre C, ses contrôles et les commandes de rejeu des trajectoires sont
décrits avec les données. [Reproduction multimodale](multimodal.md)

```powershell
& $py -m pip install -r requirements-v5-speech-lock.txt
wsl -e bash scripts/v5/espeak_wsl.sh --bootstrap
& $py -m geopolicy_v5.multimodal run --config configs/v5/multimodal_smoke.json --out artifacts/v5/multimodal-smoke-reproduction/results --artifacts artifacts/v5/multimodal-smoke-reproduction/model --espeak-wsl
```

## Service d'inférence

Sur un poste avec Docker Engine, construire l'image à partir de la racine et
publier son port sur la boucle locale. Exécuter `curl http://127.0.0.1:8080/healthz`
une fois le conteneur lancé. Les commandes de requête, de client Java, de charge
appariée et d'injection sont réunies avec la description du contrat HTTP.
[Reproduction du service](service.md)

```text
docker build -f deployment/v5/Dockerfile -t geopolicy-v5 .
docker run --rm -p 127.0.0.1:8080:8080 --mount "type=bind,src=$PWD/results/v5/sequential/selector_seed0.json,dst=/model/selector.json,readonly" geopolicy-v5
```
