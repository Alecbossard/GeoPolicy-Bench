# GeoPolicy Bench pour A1027

Cette extension réutilise les épisodes RGB-D locaux de la tâche Panda à deux cubes et deux réceptacles. Elle couvre la reconstruction 3D, la compréhension vidéo et la prédiction sous intervention. Ces trois axes figurent dans les compétences de l’équipe ARKit pour la reconstruction de scènes. [Offre publique Apple](https://jobs.apple.com/fr-fr/details/200696618-1731/internship-3d-scene-reconstruction-engineer?team=STDNT)

Les mesures portent sur 16 scènes réservées pour cette extension (`100008–100023`), issues de la partition de validation historique. Le modèle du monde utilise les 250 scènes d’entraînement d’origine (`1000–1249`) et huit scènes distinctes pour le réglage (`100000–100007`). Les essais ratés font partie des données. La scène `100012` illustre les trois expériences. [Manifeste des enregistrements](../../configs/dataset_manifest.json)

## Reconstruction 3D

Open3D intègre le RGB-D masqué des vues poignet dans un TSDF de voxels de 6 mm, avec troncature de 24 mm. Le nuage brut concatène les points déprojetés des mêmes pixels, puis utilise un z-buffer au pixel le plus proche. Les deux méthodes exploitent les intrinsèques et poses archivés. Le rejeu des actions fournit un masque de la table, des deux réceptacles et du distracteur statique. La caméra fixe est réservée en entier. Trois vues poignet par scène sont également réservées, à au moins 2 cm et cinq images de toute vue utilisée pour la fusion. [Code](../../src/geopolicy_a1027/reconstruction.py) · [Documentation Open3D](https://www.open3d.org/docs/0.19.0/python_api/open3d.pipelines.integration.ScalableTSDFVolume.html)

| Vues réservées | MAE TSDF / nuage (mm) | RMSE TSDF / nuage (mm) | Couverture TSDF / nuage |
| --- | ---: | ---: | ---: |
| Toutes, 64 vues | 1,395 / 1,756 | 8,227 / 12,045 | 91,42 % / 91,94 % |
| Poignet, 48 vues | 0,795 / 1,388 | 8,217 / 11,422 | 96,94 % / 97,01 % |
| Fixe, 16 vues | 3,890 / 3,286 | 8,265 / 14,349 | 73,94 % / 75,91 % |

Les erreurs comparent uniquement les pixels rendus par les deux méthodes, soit 693 756 pixels sur 764 989 pixels statiques admissibles. La couverture conserve tous les pixels admissibles au dénominateur. Un étalement du nuage à un pixel monte à 93,88 % de couverture, avec une MAE de 4,986 mm contre 1,424 mm pour le TSDF sur ce nouveau support commun. Le TSDF réduit la RMSE depuis la caméra fixe, où le nuage conserve une meilleure MAE et une meilleure couverture. Les 16 maillages contiennent entre 16 306 et 20 134 triangles. La profondeur simulée, la calibration connue et le masque statique du simulateur limitent la portée de l’expérience. [Mesures par vue](../../results/a1027/reconstruction_metrics.json) · [Diagnostic sur la scène 100012](../../results/a1027/reconstruction_depth.png)

## Compréhension vidéo

SAM 2.1 Hiera-Tiny propage un masque initial sur la caméra fixe. La comparaison image par image utilise les mêmes poids et une proposition de boîte calculée indépendamment à chaque image, à partir de la chromaticité du masque initial. Les deux méthodes estiment le centre 3D par déprojection de la surface RGB-D segmentée, avec une correction de 21 mm dans la direction du rayon. Le centre de référence vient du simulateur. [Code](../../src/geopolicy_a1027/video.py) · [SAM 2, révision utilisée](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4)

L’audit de 1 883 images par caméra n’a trouvé aucune disparition complète naturelle. Le test ajoute donc un plan opaque cohérent en RGB et en profondeur pendant 12 images, soit 600 ms, dans un clip apparié à sa version telle qu’enregistrée. Ce plan masque entièrement la trajectoire du cube pendant le créneau. Le masque initial reste la seule annotation d’objet fournie aux prédicteurs.

| Fenêtre de réapparition | Erreur 3D moyenne vidéo / image (mm) | IoU moyenne vidéo / image | Centres obtenus vidéo / image |
| --- | ---: | ---: | ---: |
| Première image | 4,757 / 4,959 | 0,9051 / 0,9096 | 16/16 et 16/16 |
| Cinq premières images | 4,875 / 4,993 | 0,9089 / 0,9134 | 80/80 et 80/80 |

L’écart apparié vidéo moins image vaut −0,201 mm à la première image, intervalle bootstrap par scène à 95 % [−0,402 ; −0,038]. Sur cinq images, l’intervalle [−0,391 ; +0,148] inclut zéro. L’IoU favorise la segmentation image par image. Au seuil conjoint IoU ≥ 0,5 et erreur 3D ≤ 50 mm, les deux méthodes réussissent 80/80 fois. Chacune produit zéro fausse détection d’au moins quatre pixels sur les 192 images masquées. Les clips sans occultation ajoutée donnent 5,029 mm en vidéo et 4,993 mm image par image sur les mêmes cinq instants. Le cube garde une couleur distinctive et le test mesure une occultation synthétique sur une caméra fixe. [Mesures SAM 2](../../results/a1027/video.json) · [Avant, pendant et après l’occultation](../../results/a1027/video.png)

## Modèle du monde

Un petit GRU PyTorch prédit le centre du cube sur huit pas à 20 Hz. L’encodeur reçoit les six dernières observations avec des descripteurs de position issus des deux caméras RGB-D et de la proprioception. À chaque pas futur, le décodeur reçoit l’action envisagée et son cumul causal. La persistance répète la dernière position RGB-D et le contrôle sans action conserve la même architecture avec des actions mises à zéro. Les modèles sont ajustés sur les trajectoires enregistrées. Les prédictions agrégées moyennent trois graines par méthode apprise. [Protocole du modèle et détails](world.md) · [Code](../../src/geopolicy_a1027/world.py)

Les 274 épisodes fournissent 32 377 positions cibles avant action, obtenues par rejeu. La proprioception est reproduite exactement et l’écart maximal sur un coefficient de la pose poignet vaut 6,76 × 10⁻⁸. Les 32 états réservés couvrent l’approche et le transport. Depuis chacun, le simulateur rejoue le même préfixe et mesure cinq plans de 400 ms. L’empreinte de l’état initial est identique sur les cinq branches, et la branche enregistrée reproduit exactement le suffixe factuel. Les 320 paires d’actions ont un écart final réel de 37,03 mm en moyenne, dont 217 atteignent au moins 20 mm. La réduction de l’arène de travail MuJoCo à 32 Mio a résolu les échecs d’allocation Windows en parallèle. Le pic observé est de 86 528 octets dans l’arène. [Code du rejeu et des interventions](../../src/geopolicy_a1027/world_branches.py)

| Évaluation à 400 ms | Avec action (mm) | Sans action (mm) | Persistance (mm) |
| --- | ---: | ---: | ---: |
| Positions sur les trajectoires enregistrées, 841 fenêtres | 1,15 | 6,47 | 42,45 |
| Positions sous les cinq plans par état, 160 trajectoires | 8,00 | 26,94 | 36,18 |
| Positions sous interventions seules, 128 trajectoires | 9,81 | 30,15 | 34,85 |
| Erreurs sur l’effet d’un changement d’action, 320 paires | 14,22 | 37,03 | 37,03 |

La dernière ligne mesure l’erreur sur le vecteur séparant les positions finales de deux plans. Les deux contrôles prédisent un effet nul à état initial identique. L’ouverture de pince reste le cas le plus difficile pour le modèle avec action, avec 24,36 mm d’erreur moyenne sur les 32 états et 44,31 mm pendant le transport. Pendant l’approche, le contrôle sans action est meilleur sur cette branche (1,27 contre 4,40 mm). La sélection des états utilise les phases observées lors du rejeu factuel. Ces résultats couvrent un horizon court, la tâche du simulateur et les interventions spécifiées. [Mesures du modèle](../../results/a1027/world.json) · [Trajectoires de la scène 100012](../../results/a1027/world.png)

## Reproduction sous Windows

Les commandes utilisent Python 3.11.9, NumPy 1.26.4, MuJoCo 3.3.7, robosuite 1.5.2 et PyTorch 2.7.1+cu128 dans l’environnement GeoPolicy existant. Open3D s’exécute sur CPU et SAM 2 sur un RTX 4060 Laptop 8 Go dans le run mesuré. Le script requiert Git et `uv`. Il installe Open3D et les dépendances SAM sous le dossier de sortie et vérifie l’empreinte des poids officiels. Les 274 fichiers HDF5 sont lus depuis le dépôt source. La galerie générée est `artifacts/a1027/index.html`.

```powershell
Set-Location C:/Users/Alec/Documents/ChatGPT/GeoPolicy-Bench-A1027
.\scripts\a1027\reproduce.ps1
```

Le script accepte `-Dataset`, `-Python` et `-Output` pour des chemins différents. `-Stage` permet de reprendre `Prepare`, `Dataset`, `Reconstruction`, `Video`, `WorldReference`, `World`, `Verify` ou `Gallery`. Les poids, maillages, trajectoires, masques et checkpoints restent dans le dossier local `artifacts/a1027`. [Script de reproduction](../../scripts/a1027/reproduce.ps1)

L’audit intégré vérifie les empreintes des 274 fichiers HDF5, les 64 vues réservées et les 32 fichiers PLY, recalcule les mesures vidéo et recharge les six checkpoints pour reproduire les résultats PyTorch. Un second rejeu des états et un second entraînement ont reproduit octet pour octet les références MuJoCo et les prédictions des branches. Les 59 tests CPU du worktree passent. Deux tests marqués GPU ou simulation sont exclus de ce passage Pytest. [Vérificateur](../../src/geopolicy_a1027/verify.py) · [Résultat de la vérification](../../results/a1027/verification.json)
