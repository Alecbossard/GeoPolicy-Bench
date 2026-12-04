# Quand demander une vue du poignet avant d’agir ?

*GeoPolicy Bench V5 — manuscrit de recherche · 4 décembre 2026*

## Résumé

Nous évaluons l'achat d'une vue supplémentaire avant la manipulation sur un
Panda MuJoCo à deux cubes. Sur 32 scènes réservées et trois seeds, le Q
tabulaire atteint **72/96 placements avec 24 vues du poignet**, contre
**72/96 avec 96 vues** en fusion systématique et **51/96 avec 24 vues**
pour une allocation aléatoire. Le temps de perception diminue. La mesure
ne met pas en évidence de baisse du temps de tâche face à la fusion. Une
règle contextuelle formulée après coup retrouve les décisions de Q et du
DQN, ce qui borne l'apport démontré de l'apprentissage. La recherche texte
et scène améliore Recall@1 de 18/64 à 48/64 face au texte seul, avec 48/64
placements pour la méthode multimodale et la commande directe. Sur parole
synthétique, le filtre testé a des effets différents selon le bruit. Les
politiques BC et diffusion atteignent chacune 72/96 avec ou sans
démonstration. Un service CPU de la politique Q mesure le coût HTTP de
ces décisions et vérifie localement la récupération après deux pannes.

## 1. Question et contribution

Quand un Panda simulé doit-il consulter sa caméra au poignet avant de s'engager
dans un placement, et quel coût d'acquisition justifie le gain de réussite ?
V5 isole cette décision en gardant le contrôleur de manipulation commun. L'apport
est un protocole apparié sur un placement multicandidat, avec des acquisitions
mesurées à l'exécution, des allocations au même budget et une analyse de la
valeur de l'information à partir de résultats physiques. Deux études
complémentaires suivent la consigne jusqu'au placement et la décision jusqu'à
une API mesurable. [Plan d'analyse](protocole.md)

V3 fournit le Panda et le score de stabilité. V4 fournit la comparaison
fixe/fusion et documente les perturbations RGB-D historiques. V5 conserve
l'idée de fusion systématique comme référence et l'évalue avec son propre
contrôleur partagé. Les checkpoints V4 sont des politiques apprises sur un
cube et une consigne fixe. Les taux historiques se rapportent à une
population et à un protocole distincts. [V3](../v3/report.md) · [V4](../v4/report.md)

## 2. Méthodes

### 2.1 Acquisition conditionnelle

Le Panda place l'un de deux cubes colorés de 42 mm dans un bac calibré. Les
positions des cubes et du bac varient par scène. Le détecteur extrait des
centres 3D de surface et des supports colorés à partir de rendus RGB-D de
192 × 192 pixels. Le flux fixe peut garder toute l'image, masquer une partie
de la cible ou la supprimer derrière un masque synthétique. Un quatrième
cas masque les deux flux. Le générateur utilise la géométrie simulée pour
placer les masques, puis fournit au sélecteur les supports observés de la
cible et du distracteur. Le bac reste calibré. Cette construction teste la
valeur d'une deuxième vue dans des conditions reproductibles de visibilité.

Le placement exige que le bon cube soit levé puis entièrement contenu dans
le bac et stable pendant une seconde après la libération, sans contact de
doigt. Le contrôleur OSC à 20 Hz exécute les étapes de trajectoire à partir
de l'estimation visuelle et de la proprioception. La référence physique en
validation utilise aussi des prises délibérées sur la pose du distracteur
et des abstentions. Le replay d'un checkpoint et les contrôles de génération
sont sauvegardés avec le protocole. [Tâche et contrats](sequential.md) · [Validation brute](../../results/v5/sequential/validation.json)

Le problème comporte une décision d'acquisition par épisode. À partir de la
vue fixe, \(A=0\) engage la manipulation et \(A=1\) fait rendre une image
supplémentaire, puis engage le même contrôleur. La récompense terminale vaut
\(R=\mathbf{1}_{\text{placement}}-0{,}10A\). Le coût additionne une charge
de calcul de 0,08 unité et 50 ms de délai modélisé valorisés à 0,4 unité/s.
Une décision devrait acheter la vue quand son gain de probabilité de
placement excède ce coût. Le délai et la charge sont des paramètres d'étude.
Le temps de rendu et de traitement est mesuré séparément.

Le choix d'acquisition se ramène ici à un bandit contextualisé suivi du
contrôle physique séquentiel. La politique de vue ne choisit plus d'action
après cet embranchement.

Les 64 scènes d'entraînement produisent deux issues physiques chacune. Le Q
tabulaire et le DQN consomment chacun 1 024 transitions échantillonnées de ce
cache sur chacune des trois seeds. Le DQN adapte le cadre d'acquisition payante
de Janisch et al. à une acquisition suivie d'un retour terminal. Les budgets
d'interactions échantillonnées sont égaux, avec une optimisation distincte
pour l'estimateur neuronal. Le protocole est gelé après validation sur 16 scènes
distinctes, avant l'ouverture de 32 scènes de test. Chaque seed examine les
mêmes scènes et méthodes. Les allocations à budget égal choisissent les scènes
par tirage aléatoire ou par classement du support fixe de la cible, avec
exactement autant de demandes au poignet que RL pour la même seed.
[DQN pour l'acquisition payante](https://arxiv.org/abs/1711.07364) · [Protocole gelé](../../results/v5/sequential/protocol.json)

Cheng et al. optimisent les mouvements conjoints d'une caméra et d'un effecteur
sous occultation. Kerr et al. combinent imitation du geste et apprentissage du
regard sur un robot équipé d'une caméra orientable. Ces approches contextualisent
la question d'acquisition. V5 étudie le choix discret d'une vue supplémentaire
à contrôleur fixé dans un robot et un budget d'observation différents.
[Cheng et al., CoRL 2018](https://proceedings.mlr.press/v87/cheng18a.html) · [Kerr et al., CoRL 2025](https://proceedings.mlr.press/v305/kerr25a.html)

### 2.2 Consigne, recherche et trajectoires

Un index des démonstrations d'entraînement associe texte et géométrie d'un
mouvement exécuté. La référence textuelle calcule une similarité TF-IDF avec
un lexique déclaré. La variante de scène exploite aussi les détections RGB-D et
le déplacement cible-bac. Un résultat est pertinent lorsqu'il correspond à la
couleur et à la famille de déplacement du test. Des paraphrases par couleur
ou côté désignent le cube sur des scènes distinctes de l'index. Le même banc
exécute les consignes synthétisées en anglais par eSpeak NG avec Vosk comme
transcripteur hors ligne. Le signal est évalué intact et après un filtre FIR de
cinq coefficients, aux mêmes SNR et avec les mêmes réalisations de bruit.
Les cas de bruit utilisent un mélange gaussien contrôlé.

La politique générative produit huit corrections cartésiennes de points de
passage pour le contrôleur OSC. Le BC prédit le même vecteur directement.
Les modèles reçoivent les mêmes exemples avec et sans référence, le même
nombre de mises à jour et les mêmes lots. La génération par diffusion utilise
plusieurs passes et un nombre de paramètres différent. L'ablation fournit ou
retire la démonstration au même modèle sur la même scène de test. Cette
formulation s'inspire de la génération d'actions de Chi et al. La recherche d'une
référence pour l'exécution est apparentée à l'approche de Di Palo et Johns.
[Données, licences et modèles](multimodal.md) · [Chi et al., RSS 2023](https://www.roboticsproceedings.org/rss19/p026.pdf) · [Di Palo et Johns, RA-L 2024](https://arxiv.org/abs/2312.12345)

### 2.3 Service d'inférence

L'API sert le checkpoint Q et la décision de vue, puis peut retourner la cible
XYZ déduite des observations. La simulation, le rendu des capteurs et
l'exécution OSC sont en amont ou en aval de cet appel. Le profil de charge
rejoue les paquets issus des scènes réservées sur la boucle locale HTTP/1.1.
Deux workers CPU traitent la même charge en modes connexion neuve et connexion
persistante. L'optimisation est fondée sur le profil du coût d'inférence
interne comparé au coût HTTP. Chaque cellule répète les mêmes durées
d'échauffement et de mesure. Le p99 décrit des fenêtres finies sur ce poste.
La mesure de mémoire est le pic de RSS échantillonné du service et de ses
processus enfants. [Contrat HTTP et protocole de charge](service.md)

## 3. Résultats

### 3.1 La vue utile se reconnaît dans ce banc

Les contrôles ont réussi sur les 16 scènes de validation. La prise du bon
cube entraîne toujours un placement stable. La prise du distracteur et
l'abstention en produisent zéro chacune. L'essai court a exécuté 56 rollouts
sur ses propres scènes et une seule seed. Le test final contient 672
rollouts, soit sept méthodes × 32 nouvelles scènes × trois seeds. Les
détections initiales appariées concordent pour la caméra fixe et, lorsqu'il
est rendu, le poignet. [Essai court](../../results/v5/sequential_smoke.json) · [Rollouts finaux](../../results/v5/sequential/test_rollouts.jsonl)

| Méthode | Placements /96 | Demandes poignet /96 | Perception médiane (ms) | Tâche médiane (s) | Récompense moyenne |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixe | 48 | 0 | 7,57 | 0,684 | 0,500 |
| Fusion systématique | 72 | 96 | 15,88 | 1,313 | 0,650 |
| Heuristique du support cible | 72 | 66 | 13,26 | 1,238 | 0,681 |
| Q tabulaire | 72 | 24 | 8,52 | 1,305 | 0,725 |
| DQN avec coût | 72 | 24 | 8,62 | 1,315 | 0,725 |
| Aléatoire, budget Q | 51 | 24 | 9,17 | 1,021 | 0,506 |
| Heuristique, budget Q | 60 | 24 | 8,74 | 1,104 | 0,600 |

![Placements et demandes par occultation](../../results/v5/selection.png)

*Figure 1. Chaque cellule répète huit scènes sur trois seeds, soit 24 rollouts.
Le budget des comparateurs appariés est égal par seed sur l'ensemble des
strates. Il peut varier à l'intérieur d'une strate.*

Le Q conserve les 72 placements observés avec la fusion systématique et
économise 72 des 96 demandes de vue au poignet. À 24 demandes, il obtient
21 placements de plus que l'allocation aléatoire, soit **+21,88 points**
[15,63 ; 25,00], et 12 de plus que le classement par support cible, soit
**+12,50 points** [6,25 ; 18,75]. Les intervalles percentiles à 95 % sont
descriptifs et issus de 4 000 tirages de bootstrap apparié croisé, stratifié
par occultation. Le coût de préallocation des références à budget égal
n'entre pas dans leur latence par tâche. [Recalcul et intervalles](../../results/v5/paired_analysis.json)

La disparition de la cible dans la vue fixe explique le gain. Q et DQN
récupèrent 24/24 placements dans cette strate et demandent le poignet
uniquement dans cette strate. Toutes les méthodes obtiennent 24/24 sur
chacune des strates nominale et partiellement occultée, et 0/24 lorsque les
deux images sont masquées. Les échecs enregistrés sont des cibles sans
détection. Une règle formulée après le test, demander la vue si la cible
a zéro pixel et que le distracteur est visible, reproduit les 96 décisions
de Q et les 96 du DQN. Le résultat établit l'intérêt du signal de contexte
sur ces scènes et laisse ouverte la valeur ajoutée de l'apprentissage
face à cette règle sur des masques moins distinctifs.
[Diagnostic et rejeu](../../results/v5/sequential/checkpoint_verification.json)

À coût modélisé de 0,10, le Q vaut 0,725 contre 0,650 pour la fusion et 0,500
pour la vue fixe. En conservant les décisions mesurées, la frontière
Q–fixe se situe à une pénalité d'une unité de placement par vue
supplémentaire. C'est l'arithmétique de ces succès et acquisitions, avec
les mêmes décisions à chaque coût. Comparé à la fusion systématique, le
Q réduit le temps de perception apparié moyen de **9,30 ms** [5,36 ; 18,02].
L'écart Q moins fusion pour la tâche complète vaut **−5,23 ms**
[−37,80 ; +33,06]. Ces mesures ne permettent pas d'établir une accélération
de la tâche. Les méthodes qui s'abstiennent plus souvent passent moins de
temps dans l'exécution physique. [Sensibilité et mesures brutes](../../results/v5/paired_analysis.json)

### 3.2 Recherche, parole et génération

La galerie d'entraînement retient 48 démonstrations réussies sur 64 tentatives
et l'évaluation utilise 64 consignes sur 32 scènes réservées. Les huit scènes
avec poignet occulté limitent les méthodes qui exigent un centroïde. Les
méthodes écrites utilisent le même contrôleur physique.

| Méthode | Recall@1 | Recall@3 | Recall@5 | Placements /64 |
| --- | ---: | ---: | ---: | ---: |
| Sans démonstration | — | — | — | 48 |
| Texte | 28,1 % | 79,7 % | 92,2 % | 30 |
| Texte et scène | 75,0 % | 75,0 % | 75,0 % | 48 |

Le texte et la scène placent le bon exemple plus souvent en premier. La
référence texte conserve davantage de résultats pertinents parmi les cinq
premiers, car le classement avec scène s'abstient lorsqu'elle est masquée.
Pour les 32 consignes par côté, la scène porte le nombre de placements de
6 à 24 face au texte seul. Le texte et la scène retrouvent les 48 réussites
du contrôleur direct sans démonstration. La comparaison directe avec la
recherche fait intervenir à la fois le choix du cube et le guidage du geste.
[Sorties écrites](../../results/v5/multimodal/final/written_rollouts.json) · [Résumé](../../results/v5/multimodal/final/summary.json)

| SNR | WER brut | WER FIR | Recall@1 brut | Recall@1 FIR | Placements brut /64 | Placements FIR /64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Propre | 41,94 % | 54,61 % | 46,88 % | 50,00 % | 30 | 32 |
| 15 dB | 63,49 % | 69,24 % | 26,56 % | 17,19 % | 17 | 11 |
| 5 dB | 79,11 % | 84,70 % | 7,81 % | 9,38 % | 5 | 6 |
| 0 dB | 94,41 % | 93,09 % | 7,81 % | 15,63 % | 5 | 10 |

![Effets du filtre et du bruit sur la transcription, le rappel et le placement](../../results/v5/multimodal/final/speech_tradeoffs.svg)

*Figure 2. Les points comparent les deux traitements sur les mêmes signaux
et les mêmes scènes à chaque niveau de bruit.*

Les 512 transcriptions proviennent de 256 signaux synthétiques. Le filtre
génère deux placements supplémentaires en propre malgré une hausse du WER,
et six de moins à 15 dB. À 0 dB, il augmente le nombre de placements de
5 à 10. Les mots d'ancrage ont un effet disproportionné sur la recherche.
Les résultats ne montrent aucun traitement uniformément meilleur. Le
Recall@1 et la réussite coïncident dans ces cellules, mais mesurent
respectivement le rang d'une démonstration pertinente et le placement
physique. Le filtre C produit les mêmes échantillons 16 bits que la
référence Python sur les 256 signaux et sur les cas limites de la suite
de tests. [Transcriptions et rollouts](../../results/v5/multimodal/final/spoken_rollouts.json) · [Manifeste audio](../../results/v5/multimodal/final/audio_manifest.json)

Le BC et la diffusion réussissent chacun **72/96** avec et sans référence,
soit 24/32 pour chaque seed et bras. Les 72 cas scène × seed où le cube est
détecté réussissent dans les quatre bras. Le test n'observe aucun gain
de placement imputable à la démonstration ni à la diffusion. Sur ces
cas détectés, les moyennes par prédiction vont de 0,36 à 0,38 ms pour BC et
de 2,96 à 3,01 ms pour diffusion, dans le processus expérimental CPU.
BC et diffusion consomment les mêmes 96 exemples conditionnés et 600
mises à jour de taille 32 par seed. Les modèles ont respectivement 7 768
et 9 368 paramètres entraînés. Le banc mesure la génération de points
de passage au-dessus d'un contrôleur commun. [Entraînement](../../results/v5/multimodal/final/training.json) · [Trajectoires et issues](../../results/v5/multimodal/final/learned_rollouts.json)

### 3.3 Débit, latence et récupération du service

Sur deux répétitions de chaque cellule, le client enregistre **149 462
requêtes terminées dans la fenêtre**, dont **114 522 HTTP 200**. Le chemin
interne de décision prend de l'ordre de 8 à 18 µs au p50 selon la cellule.
Les deux modes reproduisent exactement les 40 réponses directes (32
actions et huit demandes de vue). Le transport HTTP représente l'essentiel
de la latence mesurée. [Mesures et protocole](../../results/v5/service/summary.json)

| Connexion | Clients | p50 (ms) | p95 (ms) | p99 (ms) | HTTP 200/s | Pic RSS (MiB) | Erreurs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Neuve | 1 | 9,95 | 21,92 | 28,74 | 66,1 | 78,41 | 27,42 % |
| Neuve | 4 | 4,27 | 25,73 | 29,44 | 360,6 | 78,37 | 42,10 % |
| Neuve | 16 | 12,22 | 30,80 | 38,32 | 853,9 | 78,59 | 47,51 % |
| Neuve | 32 | 31,20 | 53,13 | 60,91 | 791,9 | 78,43 | 49,35 % |
| Neuve | 64 | 19,83 | 80,62 | 108,54 | 193,6 | 78,60 | 91,46 % |
| Persistante | 1 | 0,47 | 7,92 | 9,61 | 1 262,1 | 78,34 | 6,22 % |
| Persistante | 4 | 1,18 | 2,05 | 5,48 | 2 863,1 | 78,82 | 3,48 % |
| Persistante | 16 | 2,81 | 16,36 | 20,09 | 2 867,1 | 79,13 | 9,40 % |
| Persistante | 32 | 6,40 | 28,28 | 37,19 | 3 000,1 | 79,57 | 8,99 % |
| Persistante | 64 | 1,40 | 118,41 | 132,47 | 2 056,6 | 80,19 | 26,97 % |

Chaque cellule affiche la médiane des deux répétitions. À quatre clients,
la connexion persistante augmente le débit observé de 361 à 2 863
réponses HTTP 200/s, et ramène la latence p95 de 25,73 à 2,05 ms et le
taux d'erreur de 42,10 % à 3,48 %. Les **34 940 erreurs du test de charge**
sont des erreurs de transport observées côté générateur de charge
(HTTP 0, classe `OSError`), avec une forte variation selon la répétition.
À 64 clients, les deux modes perdent en débit. Le protocole repère un
premier coude à **16 clients** en connexion neuve et **4** en connexion
persistante, lorsque le palier suivant gagne moins de 10 % de débit et
augmente son p95 de plus de 25 %. Les fenêtres sont courtes, les modes
rencontrent l'état réseau laissé par les essais précédents et le client
partage l'hôte avec le serveur. Ces résultats décrivent le scénario local
et ne permettent pas d'attribuer les erreurs à une cause OS précise.
[Requêtes brutes](../../results/v5/service/raw_requests.csv.gz) · [RSS brut](../../results/v5/service/memory.csv)

L'injection d'un délai de 450 ms, avec une échéance de 125 ms, produit
trois HTTP 504 en comptant les sondes, puis un HTTP 200 à **477,0 ms**
après l'injection. L'arrêt d'un worker occupé produit un HTTP 503 pour
la requête en cours, puis 13 autres sondes à 503. Le premier HTTP 200
arrive **235,2 ms** après l'arrêt et le PID est remplacé. L'histogramme,
les compteurs par statut, l'état de la file et le compteur de redémarrage
sont capturés. Chaque injection mesure un scénario à un seul worker.
[Injections et sondes](../../results/v5/service/failures.json) · [Métriques](../../results/v5/service/metrics.txt)

Le conteneur Linux a été construit et lancé sous WSL2. Son test vérifie la
disponibilité, le checkpoint monté en lecture seule et les deux réponses
HTTP à l'intérieur du conteneur. Le client Java vérifie les décisions
`request_wrist` et `act` ainsi que l'identité du checkpoint sur l'API
lancée localement. Les mesures de la table proviennent du serveur natif
Windows. [Conteneur](../../results/v5/service/container.json) · [Client Java](../../results/v5/service/java.txt)

## 4. Validité et suites expérimentales

Le choix des masques crée quatre cas prédéfinis et balance les couleurs.
Les trois seeds répètent les mêmes scènes. La règle contextuelle qui rejoint
Q et DQN montre que ce dessin expérimental ne tranche pas entre une stratégie
apprise et une logique à deux indices. Les taux au plafond ou au plancher
limitent aussi le bootstrap. Un test suivant pourrait introduire une
occultation géométrique mobile, un poignet lui-même ambigu, davantage de
candidats et plusieurs décisions en cours de tâche. Cela permettrait de
comparer une règle contextuelle préenregistrée et un apprentissage sous
plusieurs budgets d'acquisition.

Le corpus linguistique utilise des patrons anglais et un petit lexique
d'alias déclarés. Le banc teste des scènes réservées à objets connus et des
conditions de bruit contrôlées. Les nouveaux objets et la parole humaine
restent à mesurer. La manipulation avec détection atteint le plafond sur
cette tâche. Des scènes où plusieurs séquences donnent des issues distinctes
seraient nécessaires pour évaluer un avantage de la diffusion ou du
guidage par démonstration.

Le service mesure l'exécution d'une décision sur des détections déjà
calculées. Les injections locales et la charge en boucle fermée donnent des
mesures du runtime et du transport sur l'hôte testé. Les latences réseau
distant, une chaîne caméra–contrôleur déployée et la résilience distribuée
restent à mesurer.

## 5. Reproduction et intégrité

Le poste dispose de 8 cœurs CPU, 16 threads matériels et d'une RTX 4060 Laptop
de 8 Go. La vérification OpenGL identifie le GPU NVIDIA pour le rendu. Le
sélecteur, les réseaux compacts, le transcripteur et le service calculent sur
CPU. Le banc permet de mesurer le coût de perception, le temps de tâche et
le comportement du service sur cette machine. Le profil porte sur un poste
local et ne donne ni utilisation GPU isolée par épisode ni capacité d'une
infrastructure distante. [Poste](../../results/v5/host.json) · [Reproduction](reproduction.md)

Les commandes du dépôt partent des dépendances verrouillées et de checkpoints
identifiés. Les résultats bruts incluent les échecs. Le contrôle de livraison
recalcule les estimations de sélection et les agrégats de parole, recherche,
trajectoires et service. Les validations courtes précèdent les lectures des
jeux finaux et gardent leurs propres sorties. Les mesures historiques restent
dans leurs répertoires d'origine. [Vérification des fichiers](../../results/v5/delivery_manifest.json) · [Intégrité V1–V4](../../results/v5/preservation.json)

La suite locale complète passe **65 tests**, dont les cas de simulation,
de reprise CUDA et de parité du filtre C. Le workflow V5 prévoit aussi la
vérification de la livraison, la suite Windows et le scénario Java sur
conteneur. [Contrôles locaux](../../results/v5/local_checks.json) · [Workflow](../../.github/workflows/v5.yml)

[Preuves expérimentales et périmètre](evidence.md)
