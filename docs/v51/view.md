# V5.1 · Valeur d’une observation supplémentaire

La règle contextuelle V5 demande une vue si le support de la cible est nul et
celui du distracteur positif. Nous avons conservé sa définition et contrôlé
l’accord exact avec les 96 décisions de Q et les 96 du DQN sur l’ancien test.
Les six checkpoints V5 ont été relus et contrôlés par leur SHA-256. Test et
entraînement V5.1 utilisent de nouvelles scènes. [Référence gelée et contrôle V5](../../results/v51/view/frozen_rule.json)

## Tâche et information accessible

Chaque scène utilise le Panda, l’asservissement, le rendu RGB-D et le critère
de placement stable de V5. Les positions des cubes et du bac proviennent
du générateur procédural V5 sur des identifiants réservés à V5.1. Le capteur
fixe masque indépendamment la cible et le distracteur au niveau des
détections. Un tirage peut réduire le support retourné pour les objets
visibles. Le centroïde d’un objet restant visible provient du rendu
calibré. Ces altérations synthétiques représentent des pertes d’information
et ne modifient pas les contacts du monde physique.

Le diagnostic avant achat vaut 0 ou 1. La vue poignet est effectivement
utilisable dans 75 % des tirages avec un diagnostic positif et 25 % avec
un diagnostic négatif.
Ainsi, même quand les entrées visibles du sélecteur coïncident, le poignet
peut apporter une observation utile ou être indisponible. Lorsque la vue est
indisponible, le paquet ne fournit aucune détection. Les frais annoncés sont
0,05 ou 0,30 unité de placement, associés à des délais modélisés de 20 ou
100 ms. Ces coûts sont des paramètres expérimentaux. Le moteur ne dort pas pour
simuler le délai.

L’interface du sélecteur reçoit l’indice de la cible, les supports pixels
fixes, le diagnostic et le prix. Les poses, la condition réelle, les
détections du poignet et les issues physiques restent dans l’évaluateur.
Pour les 32 scènes de test, le fichier des décisions est écrit après
l’acquisition des vues fixes et avant le premier accès aux vues poignet.
La planification par lot reçoit les seuls contextes fixes. [Interface du sélecteur](../../src/geopolicy_v51/view_policy.py) · [Décisions avant acquisition](../../results/v51/view/decisions_before_wrist.json)

## Protocole comparatif

Les 48 scènes d’entraînement, 16 de validation et 32 de test ont des
identifiants disjoints. Les scènes finales équilibrent la visibilité des
deux objets, les deux diagnostics et les deux prix. L’ordre de passage
est mélangé dans chaque split par une graine fixe. Le smoke test utilise
8 scènes d’entraînement, 4 de validation et 8 de test sur d’autres
identifiants. Deux contrôles ciblés de validation par version exécutent
chacun prise correcte, prise du mauvais cube et abstention.

Le modèle de valeur régresse par ridge l’écart de réussite bout en bout
entre fusion et vue fixe sur les deux issues physiques appariées. Le score
d’achat soustrait le coût annoncé. Q et DQN appliquent exactement leurs
tables V5 avec seuil nul. La règle gelée, caméra fixe, fusion systématique
et une règle utilisant le diagnostic complètent les comparaisons. La règle
diagnostique est informée des deux probabilités nominales du générateur.
Les rapports séparent ainsi le gain de l’information disponible et
l’avantage propre de l’apprentissage.

La référence publiée adapte le LinUCB à modèles disjoints de Li et al.
à deux actions, avec prix connu et exploration durant le rejeu du cache
d’entraînement. Les coefficients moyens sont gelés pour le test. Le modèle
de valeur et LinUCB voient le même échantillon bootstrap de scènes par
graine et 96 retours dans le protocole final. Le premier lit les deux
retours de chaque scène échantillonnée tandis que LinUCB lit un retour par
choix sur deux passages. Cette adaptation ne reproduit pas l’application
de recommandation de l’article. [Li et al., WWW 2010](https://arxiv.org/abs/1003.0146)

Pour le contraste principal, chaque méthode appariée obtient le même nombre
de requêtes que la règle gelée pour chaque graine et chacun des deux prix.
Le total déboursé est donc également égal. La méthode classe les cas dans
chaque strate de prix par score fixe pré-acquisition. Un ordre aléatoire
seedé départage les égalités, et sert d’allocation uniforme quantifiée.
La fusion systématique et la caméra fixe servent de bornes de consommation.
Une allocation exactement appariée est un choix par lot sur des contextes
connus. Le modèle natif prend quant à lui une décision par scène sans lot.
[Configuration](../../configs/v51/view_protocol.json) · [Gel avant test](../../results/v51/view/frozen_test_protocol.json)

Chaque paire physique exécute les deux options depuis la même configuration
initiale. Les branches partagent un résultat uniquement quand leurs
coordonnées 3D de prise coïncident exactement, ou quand toutes deux
s’abstiennent. Les répétitions entre modèles et graines utilisent ces
issues appariées. Le temps par méthode recompose la réinitialisation, le
temps du capteur fixe, le coût mesuré de décision, le temps du capteur
poignet si demandé et le temps du roll-out correspondant. Les délais
annoncés figurent aussi dans une métrique distincte de durée simulée. La
durée recomposée mesure les étapes observées sur ce poste et pénalise
les stratégies qui réussissent là où d’autres s’abstiennent immédiatement.

## Résultats définitifs

Le test contient 32 scènes uniques × 3 graines × 14 bras, soit
**1 344 décisions**, appariées à 50 appels de trajectoire dont 34 exécutent
une prise et 16 s’abstiennent. Le smoke test séparé contient 336 décisions sur huit scènes et
trois graines. Les prises correctes dans les contrôles de validation
passent 2/2, contre 0/2 pour les prises du distracteur et 0/2 pour
l’abstention. [Smoke test](../../results/v51/view_smoke.json) · [Contrôles physiques](../../results/v51/view/physical_controls.json)

| Méthode | Placements /96 | Demandes /96 | Coût total | Utilité moyenne | Tâche médiane (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixe | 48 | 0 | 0,00 | 0,500 | 0,421 |
| Fusion systématique | 72 | 96 | 16,80 | 0,575 | 0,937 |
| Règle V5 gelée | 57 | 24 | 4,20 | 0,550 | 0,872 |
| Q V5 natif | 51 | 9 | 1,20 | 0,519 | 0,847 |
| DQN V5 natif | 57 | 24 | 4,20 | 0,550 | 0,872 |
| Règle diagnostique native | 69 | 36 | 4,80 | 0,669 | 0,911 |
| LinUCB natif | 70 | 60 | 9,75 | 0,628 | 0,915 |
| Valeur native | 69 | 41 | 6,05 | 0,656 | 0,911 |
| Q V5 apparié | 54 | 24 | 4,20 | 0,519 | 0,864 |
| DQN V5 apparié | 57 | 24 | 4,20 | 0,550 | 0,872 |
| Uniforme apparié | 55 | 24 | 4,20 | 0,529 | 0,864 |
| LinUCB apparié | 62 | 24 | 4,20 | 0,602 | 0,911 |
| Règle diagnostique appariée | 69 | 24 | 4,20 | 0,675 | 0,911 |
| Valeur appariée | 69 | 24 | 4,20 | 0,675 | 0,911 |

À **24 achats et 4,20 unités** par méthode, la régression de valeur
obtient **69/96** placements contre **57/96** pour la règle V5 gelée.
La règle diagnostique, qui connaît le prior du générateur, suit
exactement les mêmes décisions que la régression appariée sur ce test
et obtient également **69/96**. L’avantage observé porte sur le contexte
et l’allocation d’acquisition. Cette étude ne met pas en évidence un
bénéfice propre à l’apprentissage face à une règle informée. À budget
apparié, LinUCB obtient 62/96, DQN V5 57/96 et Q V5 54/96.

Le gain apparié face à la règle V5 vaut +12,50 points de pourcentage
avec un intervalle descriptif de [12,50 ; 12,50] à 95 %. Le bootstrap
croise graines et scènes et rééchantillonne les scènes à l’intérieur des
16 strates du dessin expérimental. Les deux scènes de chaque strate
apportent ici les mêmes écarts de réussite. L’intervalle dégénéré ne
quantifie pas l’incertitude hors de cette composition. Le gain face au
LinUCB apparié vaut +7,29 points, intervalle descriptif [0 ; 21,88].
La durée recomposée moyenne de la régression sous budget est de 0,728 s,
contre 0,611 s pour la règle gelée, car davantage d’épisodes vont
jusqu’au placement. La fusion systématique mesure 0,763 s en moyenne
sur ce poste. [Écarts et durées](../../results/v51/view/summary.json)

La vue fixe suffit sur les 16 scènes où la cible reste détectable. La
règle gelée récupère trois placements parmi les quatre scènes où la cible
est absente, le distracteur visible et le diagnostic positif. Dans les
quatre scènes qui gardent ce distracteur mais ont un diagnostic négatif,
elle paie systématiquement une vue sans réussir de placement. Elle
n’achète rien si les deux objets sont invisibles, alors que la fusion
permet d’y réussir cinq placements sur huit. En particulier, les scènes
623001 et 623017 donnent exactement les mêmes entrées effectives aux
modèles de valeur et à la règle diagnostique. Le poignet permet un
placement dans une des deux scènes. Ce contrôle confirme une ambiguïté
persistante même après ajout du diagnostic. [Vérification indépendante des entrées et décisions](../../results/v51/view/verification.json)

## Reproduction

Toutes les commandes partent de la racine du dépôt. L’expérience mesurée
utilise Python 3.11.9, le verrou Windows CPU de V5 et OpenGL WGL sur la RTX 4060
Laptop. Réserver un répertoire vide lors d’une nouvelle exécution. [Environnement V5](../v5/reproduction.md)

```
$env:PYTHONPATH = "src"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$py = ".\.venv-v5\Scripts\python.exe"
& $py -m pytest -q tests/v51/test_view.py
& $py -m geopolicy_v51.view smoke --out artifacts/v51/view-smoke-reproduction
& $py -m geopolicy_v51.view run --out artifacts/v51/view-reproduction
& $py -m geopolicy_v51.view_stats results/v51/view
& $py scripts/v51/check_view.py
```

Les données brutes incluent les deux branches de test, les décisions préalables
à l’observation, les temps par étape et les verdicts physiques pour chaque
politique. Le contrôle recalcule les agrégats et vérifie l’égalité des
budgets par graine et prix. [Données brutes](../../results/v51/view/test_pairs.jsonl) · [Résultats par politique](../../results/v51/view/test_policies.json) · [Résumé et écarts appariés](../../results/v51/view/summary.json)
