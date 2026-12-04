# Guidage par démonstration autour d'un passage

V5.1 ajoute deux poteaux de collision au scénario Panda. Le poteau jaune
occupe le segment direct entre cube et bac. Selon la scène, le poteau magenta
bloque la voie latérale gauche, la voie droite ou est absent. Les deux voies
sont géométriquement plausibles avant d'observer l'obstacle. Le centre de
cible vient du poignet, le signal de voie vient du RGB-D fixe, et le bac est
calibré. La condition réelle sert au générateur et aux analyses.

Les deux cibles latérales de transport sont placées avant et après le
passage. Les variantes partagent le même accès haut à vide, le transport
abaissé, le recentrage au-dessus du bac avant descente, les commandes de
pince et l'asservissement V5 à 20 Hz. Un contact des poteaux détecté au
pas de contrôle termine l'épisode. La métrique exige un placement stable
selon V3/V5 et zéro contact de poteau observé. Les traces distinguent les
contacts de la pince, de l'objet ou de tout autre élément de collision.

## Comparaisons

La voie directe franchit le centre. La règle géométrique choisit le côté
opposé au bloqueur détecté et prend une voie déterministe lorsque les deux
sont libres. Le rejeu pertinent utilise la démonstration réussie la plus
proche par géométrie parmi celles qui partagent le signal de voie. Le rejeu
aléatoire pioche dans la même galerie d'entraînement et utilise ses deux
déplacements latéraux. Les deux utilisent les mêmes pose de prise, pose de
bac et contrôleur dans la scène courante.

Le BC régresse les deux décalages de transport. La diffusion génère les
mêmes deux coordonnées avec un calendrier cosinus en seize pas et un
échantillonnage DDIM seedé. Le suivi OSC et la séquence de pince restent
communs. BC et diffusion utilisent les mêmes données, lots, seeds et
mises à jour. Le nombre de paramètres et le coût d'inférence diffèrent.
Chaque checkpoint est évalué sans démonstration, avec le même exemple
pertinent ou avec le même tirage aléatoire sur une paire scène/seed. Les
exemples aléatoires sont une intervention de test.

La galerie ne contient que des routes d'entraînement exécutées avec succès.
La validation contrôle les voies ouverte, barrée et directe dans les
trois dispositions. Le protocole est écrit avant toute collecte et les
empreintes des checkpoints sont enregistrées avant l'ouverture du test.
Les simulations identiques sont mises en cache par scène et couple de
décalages à l'égalité numérique exacte. Les trajectoires, contacts,
latences de prédiction et verdicts restent dans les observations brutes.

## Reproduction

Utiliser l'environnement Windows Python 3.11.9 de la [reproduction V5.1](README.md).
Les deux commandes écrivent dans des destinations neuves.

```powershell
$env:PYTHONPATH = 'src'
python -m geopolicy_v51.routes --config configs/v51/routes_smoke.json --output artifacts/v51/routes/smoke-replication
python -m geopolicy_v51.routes --config configs/v51/routes_final.json --output artifacts/v51/routes/final-replication
python -m pytest -q tests/v51/test_routes.py
```

Le premier contrôle de géométrie a observé deux contacts bras–poteau dès
l'approche sur des voies qui devaient être libres. L'ajustement de la
hauteur des poteaux a été validé sur le smoke avant ouverture du test.
Le contrôle initial reste consultable. [Contrôle initial](../../results/v51/routes/smoke_initial/validation_controls.json) · [Smoke](../../results/v51/routes/smoke/) · [Données finales](../../results/v51/routes/final/)

Le rejeu d'une démonstration rejoint l'idée de recherche, alignement et
rejeu de Di Palo et Johns. Les modèles génératifs produisent ici une
séquence courte de deux coordonnées au-dessus d'un contrôleur. Diffusion
Policy entraîne des politiques visuo-motrices sur d'autres tâches, avec
des actions et réseaux plus complets. [Di Palo et Johns](https://arxiv.org/abs/2312.12345) · [Chi et al.](https://www.roboticsproceedings.org/rss19/p026.pdf)
