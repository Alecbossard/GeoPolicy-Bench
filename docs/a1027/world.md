# Modèle du monde

Le modèle prédit les huit prochaines positions du centre du cube dans le repère monde, à 20 Hz. À l’instant `t`, son historique contient les observations `t-5:t` incluses. Le décodeur reçoit les commandes à partir de `action[t]`. La première cible est la pose obtenue après l’application de cette action. À chaque pas de prédiction, le GRU consomme la commande et la somme des commandes jusqu’à ce pas.

## Données et contrôles

- Les deux vues RGB-D locales donnent des descripteurs du cube rouge ou vert à partir de seuils de couleur, de profondeur métrique, des intrinsèques et de la pose caméra à chaque instant. Les caractéristiques regroupent des estimations robustes de position et d’étendue, le nombre de points, ainsi que la position de l’effecteur et l’ouverture de la pince enregistrées.
- Une estimation fusionnée des deux vues sert d’ancre. Le calcul propage la dernière position valide en cas d’absence de détection. La persistance répète cette ancre aux huit pas.
- Le contrôle sans action conserve l’architecture et l’entraînement du modèle conditionné et remplace les sept commandes par des zéros. Les statistiques de normalisation sont ajustées sur les scènes d’entraînement. Les trois graines de chaque modèle utilisent la même règle de sélection d’époque sur les scènes de réglage. La prédiction principale est la moyenne des trois sorties.
- Les fichiers locaux fournissent 250 scènes d’entraînement (`1000–1249`). Les 24 scènes de la partition de validation historique constituent deux groupes réservés pour ce volet, avec huit scènes de réglage (`100000–100007`) et seize scènes de test (`100008–100023`). Les essais réussis et échoués restent dans leurs partitions.
- MuJoCo fournit les positions cibles par rejeu des commandes et contrôle l’alignement avec la proprioception, les horodatages et les poses caméra archivés. Les positions simulées servent à la supervision et à la mesure.

## Interventions sur le même état

Sur les scènes de test qui permettent de sélectionner les deux états, l’évaluation branche les huit commandes à partir d’une approche précédant la première prise et d’un transport sous prise au-dessus de 0,925 m. Elle mesure le plan enregistré, l’annulation des six composantes de mouvement, une correction latérale positive et négative, et l’ouverture de la pince. Les branches repartent du même préfixe et vérifient l’empreinte de l’état d’intégration initial. La branche enregistrée reproduit exactement le suffixe du rejeu complet. La satisfaction des critères d’approche et de transport limite la couverture de ce volet aux scènes admissibles.

Chaque prédicteur reçoit le même historique pour toutes les branches d’un état. Le rapport donne l’erreur euclidienne en millimètres après 1, 4 et 8 pas, l’erreur sur les fenêtres avec un mouvement réel d’au moins 20 mm, et les écarts entre fins de trajectoire pour toutes les paires d’actions depuis un même état. Les intervalles par bootstrap rééchantillonnent les scènes, avec le même poids pour chaque scène. La figure montre aussi les courbes latérales et verticales de la scène de démonstration `100012`.

## Résultats

| Évaluation à 0,40 s | Cas | Avec action | Sans action | Persistance |
|---|---:|---:|---:|---:|
| Fenêtres des épisodes enregistrés | 841 | 1,15 mm | 6,47 mm | 42,45 mm |
| Branches issues des 32 états communs | 160 | 8,00 mm | 26,94 mm | 36,18 mm |
| Plans modifiés | 128 | 9,81 mm | 30,15 mm | 34,85 mm |

Le réseau comporte 39 331 paramètres. L’entraînement utilise 13 296 fenêtres et le choix d’époque 342 fenêtres. Les 16 scènes réservées fournissent chacune deux états d’intervention. Sur les 320 paires d’actions, l’écart moyen de fin de trajectoire mesuré par MuJoCo est de 37,03 mm. L’erreur sur ce vecteur de déplacement relatif atteint 14,22 mm avec action, et 37,03 mm pour chacun des contrôles, qui prédisent un écart nul à observations identiques.

L’ouverture de la pince donne la plus forte erreur parmi les commandes, avec 24,36 mm en moyenne. Pendant l’approche, le contrôle sans action obtient 1,27 mm sur cette commande, contre 4,40 mm avec action. Pendant le transport, le modèle avec action atteint 44,31 mm sur l’ouverture. Sur la scène `100012` à l’image `50`, sa prévision verticale continue de monter alors que le cube tombe après le sixième pas. Les commandes vues pendant l’apprentissage proviennent de trajectoires du professeur. Les essais mesurent la généralisation à quatre modifications locales de ces commandes dans le même simulateur, sur un horizon de 0,4 s. Les seuils de couleur, les dimensions nominales du cube et le cadre de prise limitent le transfert vers d’autres objets, capteurs et environnements.

Les distributions, les écarts par graine et les intervalles sont conservés dans [world.json](../../results/a1027/world.json).

## Reproduction du volet

Dans le worktree, avec l’environnement GeoPolicy et le dossier HDF5 d’origine, les commandes PowerShell suivantes recréent les références, les six checkpoints, les distributions et la figure.

```powershell
$env:PYTHONPATH = "$PWD/src"
$py = "../GeoPolicy-Bench/.venv/Scripts/python.exe"
$data = "../GeoPolicy-Bench/artifacts/dataset"
$ref = "artifacts/a1027/world_reference"
& $py -m geopolicy_a1027.world_branches --dataset $data --out $ref --workers 2
& $py -m geopolicy_a1027.world --dataset-root $data --labels "$ref/positions.npz" --branches "$ref/branches.json" --output artifacts/a1027/world
```

Le dossier de sortie contient `metrics.json`, `branch_predictions.json`, `world.png`, `models/` et le cache des observations. La référence contient `replay_audit.json`, les trajectoires `positions.npz` et les interventions `branches.json`.
