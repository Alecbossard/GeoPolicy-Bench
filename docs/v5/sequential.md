# Acquisition conditionnelle de la vue poignet

Le Panda doit placer le cube rouge ou vert dans un bac calibré. Les deux cubes
changent de position indépendamment de leur identité, et le bac occupe une des
deux zones latérales. On utilise le contrôleur OSC à 20 Hz et les critères de
placement de GeoPolicy-Bench V3. Les sélecteurs partagent les mêmes étapes
d'approche, de prise, de levage, de transport, de libération et de retrait.

Le contrôleur de manipulation reçoit une estimation XYZ du cube demandé et la
position calibrée du bac. Les étapes fixent des cibles cartésiennes, puis une
boucle de retour proprioceptif produit les commandes de déplacement et de
pince. Les positions exactes des cubes sont utilisées pour la génération des
scènes et leur score. Elles sont aussi utilisées dans les contrôles de validation
explicitement étiquetés. Les sélecteurs de l'expérience et du service voient le
nombre de pixels de surface supérieure classés pour chaque couleur. Une
observation en fusion estime le centre du cube avec une moyenne pondérée par
ce support dans chaque vue. Sans détection de la cible, le contrôleur s'abstient.

## Plan expérimental

Chaque condition représente un quart des scènes. L'expérience comprend la
vue nominale, un masque partiel sur la cible dans la vue fixe, un masque total
sur cette cible dans la vue fixe, et une occultation complète des deux images.
Les masques sont appliqués au rendu RGB au niveau des pixels. Leur emplacement
utilise la projection dans la vue lors de la génération. Le détecteur ne reçoit
ni paramètre de masque ni pose simulée d'objet. Cela fournit des occultations
contrôlées du flux d'image sans ajouter d'obstacle physique, de contact ou de
déplacement de la caméra dans le simulateur. Le masque complet des deux
images est reconnaissable par l'absence des deux couleurs.

Les identifiants d'entraînement, de validation et de test sont contigus dans
chaque partition et disjoints. Un identifiant détermine entièrement la scène.
Les 16 scènes de validation contrôlent les positions, les supports RGB-D, la
réussite de la prise correcte avec pose de référence, l'échec quand l'autre
cube est visé et l'abstention. La réussite physique exige un cube cible ayant
franchi 0,89 m pendant la trajectoire, entièrement contenu dans le bac, une
libération observée, puis une seconde de stabilité sans contact des doigts.
Les seuils géométriques et cinématiques figurent dans `protocol.json`.

L'agent a droit à une décision d'acquisition avant d'engager sa séquence d'actions.
Une simulation appariée des deux options sur les 64 scènes d'entraînement
fournit les récompenses terminales. Chaque entraînement reçoit 1 024 retours
choisis par exploration epsilon-greedy à partir de ce jeu de transitions. Ces
retours réutilisent des rollouts simulés mesurés. Une fois la décision prise,
le sélecteur ne peut plus s'interrompre, déplacer la caméra ni demander une
autre vue. Cette réduction à une acquisition correspond à un bandit contextuel
suivi d'une trajectoire de manipulation. Le retour est binaire pour le placement,
avec une charge de 0,08
pour l'acquisition et 0,4 multiplié par 0,05 seconde de délai modélisé. Ce délai
représente une hypothèse du protocole et ne bloque pas l'horloge de MuJoCo.
Les deux approches apprises partagent retours, entrées et budget de décisions
d'exploration. Elles utilisent leurs propres graines et des budgets
d'optimisation distincts. La première apprend les moyennes par action et état
discret. La seconde utilise un réseau de 24 unités et un tampon de replay sur
des transitions terminales, en suivant la formulation d'acquisition payante
de Janisch et al. dans ce cas à une acquisition.

Les 32 nouvelles scènes de test interviennent après la validation, l'entraînement
et l'écriture du protocole gelé et de ses empreintes de checkpoints. Les mêmes
scènes sont répétées pour les trois graines d'apprentissage et comparées à
état initial apparié. La référence à fusion systématique reprend
la stratégie de consommation des deux vues de V4 avec le contrôleur partagé
de V5. Elle mesure l'effet de la sélection de vue sur V5. La référence
heuristique s'appuie sur le seul support de la cible. Deux références ont
exactement le nombre de vues demandées par le Q tabulaire pour chaque graine.
L'une choisit ces scènes aléatoirement, l'autre les classe par support croissant
de la cible. Le classement regarde uniquement la vue fixe et le budget du
Q tabulaire. Cela suppose un budget collectif disponible sur le lot de scènes.

Le générateur, les contrôles et les données de cette étude sont issus du dépôt
et distribués avec sa [licence MIT](../../LICENSE). Les nuages, les détections et
les trajectoires proviennent entièrement de MuJoCo. La sélection utilise quatre
niveaux de support par candidat, avec coupures à 1, 70 et 130 pixels au rendu
de 192 × 192. Un score Q égal privilégie l'action immédiate.

Le moteur rend la caméra fixe systématiquement. Il rend le poignet à la demande
et garde la configuration physique initiale constante pendant l'acquisition.
Le temps de perception englobe le rendu RGB et profondeur, la géométrie,
la décision et la fusion. Le temps par tâche ajoute la réinitialisation et le
rollout du Panda. Une abstention termine la tâche immédiatement. Le temps
simulé décrit uniquement le mouvement et le temps modélisé y ajoute la charge
de 50 ms lors d'une demande. Les temps d'exécution excluent le calcul préalable
du budget des deux références. Les différences de durée de trajectoire et les
abstentions influencent aussi le temps moyen par tâche.

## Reproduction

Depuis la racine du dépôt avec l'environnement de simulation verrouillé, exécuter
les contrôles courts puis une réplication complète dans un nouveau dossier.
Les expériences mesurées ici utilisent Python 3.11.9, Windows et WGL. Pour tester
la réplication Linux headless, définir `MUJOCO_GL=egl` avant d'importer MuJoCo.

```powershell
python -m geopolicy_v5.sequential smoke --output artifacts/v5/simulation-smoke
python -m geopolicy_v5.sequential run --output artifacts/v5/simulation-replication
python -m geopolicy_v5.sequential replay --checkpoint results/v5/sequential/selector_seed0.json --scene 608002
python scripts/v5/check_sequential_replay.py
python -m pytest -q tests/v5/test_sequential.py
```

Le test court produit 56 rollouts à une graine et utilise des identifiants
distincts du plan final. [Résultats du test court](../../results/v5/sequential_smoke.json)

La commande d'étude journalise la validation, les
retours d'entraînement, les actions d'exploration, les checkpoints, une ligne
JSON par rollout et un résumé par méthode et par type d'occultation. Les
résultats finaux et leurs entrées de rejeu sont dans
[`results/v5/sequential/`](../../results/v5/sequential/).

La vérification recalcule les six checkpoints et leurs séquences de 1 024
transitions depuis le cache d'entraînement. Elle vérifie aussi la correspondance
des détections, de la prise, des cibles cartésiennes, du nombre de pas, du
temps simulé et des deux scores physiques entre le rejeu de la scène 608002
et l'essai de référence. [Vérification](../../results/v5/sequential/checkpoint_verification.json)

Le diagnostic post-hoc vérifie une règle qui demande le poignet lorsque
la cible est invisible et que le distracteur est visible dans l'image fixe.
Le Q tabulaire et le DQN prennent chacun exactement les mêmes 96 décisions
que cette règle. L'expérience mesure la valeur de l'acquisition conditionnelle
sur ces masques. Elle laisse ouverte la valeur de l'apprentissage par rapport à
une règle de scène sur des occultations plus complexes.

## Travaux proches

- Janisch, Pevný et Lisý formulent la classification comme un processus de
  décision avec achat de variables et décision terminale. Le DQN de ce banc
  adapte cette idée aux pixels de deux caméras et à un placement physique,
  avec un seul achat possible et une cible TD terminale. [AAAI 2019](https://arxiv.org/abs/1711.07364)
- Cheng, Agarwal et Fragkiadaki apprennent les commandes conjointes de la
  caméra et du manipulateur sous occultations. Leur caméra mobile, leurs
  tâches et leurs récompenses diffèrent du choix binaire étudié ici.
  [CoRL 2018](https://proceedings.mlr.press/v87/cheng18a.html)
- Kerr et al. associent imitation du geste et apprentissage par renforcement
  du regard avec un œil orientable. Cette comparaison motive l'étude du
  coût d'une nouvelle observation et reste qualitative.
  [CoRL 2025](https://proceedings.mlr.press/v305/kerr25a.html)
