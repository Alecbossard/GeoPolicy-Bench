# Valeur d’une vue supplémentaire, choix de trajectoire et capacité de service

*GeoPolicy Bench V5.1 · manuscrit de travail pour atelier · 4 décembre 2026*

## Résumé

GeoPolicy Bench V5.1 teste trois limites du banc V5. Dans une tâche de
placement à deux cubes, à nombre et coût de vues identiques, une régression
de la valeur du poignet obtient 69/96 placements contre 57/96 pour la règle
V5 gelée. Une règle informée par le diagnostic du poignet reproduit toutes
les décisions du modèle à ce budget. Dans une tâche de contournement de
poteaux, le rejeu pertinent obtient 54/54 placements sans contact contre
43/54 avec un exemple aléatoire. Une règle géométrique obtient aussi
54/54. Sans démonstration, la diffusion obtient 50/54 contre 36/54 pour
BC. Sur un seul poste, à 800 offres/s, trois répliques réduisent le p95
HTTP médian des succès de 13,29 à 4,77 ms puis de 11,98 à 4,66 ms
dans deux campagnes. Dans la seconde, une réplique satisfait aussi le
seuil de service à 800 offres/s.
Sur 52 enregistrements à locuteurs réservés, l'effet de la source sonore
sur l’exécution dépend du corpus. Les commandes directionnelles humaines
donnent 20/32 placements contre 12/32 en synthèse appariée. Le contraste
est de 11/20 contre 10/20 pour des demandes complètes d’un assistant vocal
adaptées au robot.

## 1. Questions et contribution

V5 a isolé la décision d’acquérir une vue du poignet avant d’agir, mais
son test rendait cette décision exactement reproductible par une règle
à deux indices. V5.1 pose trois questions. La valeur de la vue peut-elle
être apprise lorsque ces indices sont ambigus ? La démonstration aide-t-elle
lorsqu'une mauvaise trajectoire provoque une collision ? Quel débit utile
reste observable quand le client impose les arrivées et qu'une réplique
s'arrête ? Une comparaison appariée de parole humaine et synthétique
élargit l’étude de la commande vocale. [Rapport V5](../v5/report.md)

L'unité d'analyse est la scène ou le cas audio apparié. Les répétitions
par seed et les commandes audio appariées partagent leur contexte
physique. Le protocole du service traite chaque fenêtre indépendante
comme une répétition et publie les trois valeurs. Les sorties livrées
conservent les échecs et les contrôles courts dans des dossiers séparés.

## 2. Combien vaut la vue du poignet ?

Le Panda conserve le contrôleur et le critère de placement stable de V5.
Le générateur varie indépendamment les supports de la cible et du
distracteur, la disponibilité latente du poignet et le prix annoncé de
l’acquisition. Un diagnostic de santé bruité précède la décision. Les
pertes artificielles agissent sur les détections RGB-D. Le sélecteur
reçoit les seuls signaux accessibles à cet instant. Le fichier des
décisions est figé avant le calcul des branches poignet du test. La règle
« cible invisible et distracteur visible » est gelée et vérifiée contre
les décisions historiques de V5 avant ouverture des nouvelles scènes.
[Spécification et gel](view.md) · [Règle gelée](../../results/v51/view/frozen_rule.json) · [Décisions avant acquisition](../../results/v51/view/decisions_before_wrist.json)

Sur 48 scènes d'entraînement et 16 de validation, le modèle apprend la
différence entre les deux issues physiques. Au test, les scores de priorité
allouent des vues sur le lot de scènes. Pour chaque seed et prix, les
comparateurs appariés dépensent exactement autant de vues que la règle gelée.
La référence LinUCB adapte les modèles linéaires disjoints de Li et al. à
ce banc, avec un retour choisi par occurrence d'entraînement. La régression
accède aux deux branches simulées. La comparaison porte sur les stratégies
et leurs budgets de test, avec cette différence de supervision.
[LinUCB](https://arxiv.org/abs/1003.0146) · [Protocole avant test](../../results/v51/view/frozen_test_protocol.json)

| Méthode | Placements /96 | Demandes | Coût total | Tâche médiane (s) |
| --- | ---: | ---: | ---: | ---: |
| Fixe | 48 | 0 | 0,00 | 0,421 |
| Règle V5 gelée | 57 | 24 | 4,20 | 0,872 |
| Q V5, budget apparié | 54 | 24 | 4,20 | 0,864 |
| DQN V5, budget apparié | 57 | 24 | 4,20 | 0,872 |
| Uniforme, budget apparié | 55 | 24 | 4,20 | 0,864 |
| LinUCB, budget apparié | 62 | 24 | 4,20 | 0,911 |
| Règle diagnostique, budget apparié | 69 | 24 | 4,20 | 0,911 |
| Régression de valeur, budget apparié | 69 | 24 | 4,20 | 0,911 |
| Fusion systématique | 72 | 96 | 16,80 | 0,937 |

Le test final compte 32 scènes, trois seeds et 14 bras, soit 1 344
décisions évaluées sur 50 appels de trajectoire, dont 34 prises simulées
et 16 abstentions. Face à la règle V5 gelée, la régression gagne
12,50 points à budget égal. L'intervalle descriptif stratifié
[12,50 ; 12,50] reflète l'identité des écarts dans chaque petite strate de
deux scènes. Face à LinUCB, l'écart est de +7,29 points [0 ; 21,88]. La
règle diagnostique, construite avec le prior du générateur, suit exactement
l'allocation apprise. Le test met en évidence l'intérêt des informations
supplémentaires et laisse ouverte la valeur propre de l'apprentissage.
Le temps réel par tâche est recomposé à partir des mesures par branche.
Il augmente de 0,611 à 0,728 s en moyenne entre règle gelée et modèle
apparié, avec davantage de trajectoires de placement exécutées. Le
temps simulé avec le délai annoncé, mesuré séparément, passe de
3,467 à 4,204 s en moyenne.
[Résultats et temps](../../results/v51/view/summary.json)

La vue fixe suffit sur les 16 scènes avec cible détectée. Lorsque la cible
est absente, le distracteur visible et le diagnostic positif, la règle
gelée récupère trois placements sur quatre. Les quatre scènes où seuls les
signaux de diagnostic sont défavorables consomment une vue sans réussir.
Parmi les huit scènes où les deux cubes sont invisibles dans la vue fixe,
la fusion réussit cinq placements. Sur deux scènes, les six entrées
effectives sont rigoureusement identiques alors qu'une seule vue du
poignet permet le placement. Une mesure de confiance calibrée hors de ce
générateur reste à établir. [Contrôle indépendant](../../results/v51/view/verification.json)

## 3. La démonstration aide quand les trajectoires changent l’issue

Un poteau jaune bloque la ligne directe. Un poteau magenta peut barrer
l’une des deux voies latérales. Les coordonnées de cible viennent du
poignet, le signal de voie vient du RGB-D fixe et le bac est calibré.
L’issue exige un placement stable et aucun contact de poteau observé aux
pas de contrôle. Les 18 contrôles de validation couvrent les trois voies
de chaque scène. La mise au point a montré deux contacts bras–poteau sur
des voies prévues libres. La hauteur a été corrigée avant le test. Le
contrôle initial reste dans les preuves.
[Contrôles initiaux](../../results/v51/routes/smoke_initial/validation_controls.json) · [Validation finale](../../results/v51/routes/final/validation_controls.json)

La galerie retient 48 démonstrations réussies sur 72 tentatives dans
36 scènes d’entraînement. Les modèles BC et diffusion utilisent les mêmes
96 entrées supervisées et 800 mises à jour AdamW de taille 32 par seed.
Ils prédisent deux décalages latéraux, avec le même contrôleur.
L’inférence de diffusion effectue 16 pas DDIM seedés. Chaque modèle est
testé avec la géométrie seule, un exemple pertinent ou le même exemple
aléatoire pour la paire scène–seed. Le rejeu suit les deux décalages de
l’exemple, avec la cible et le bac de la scène courante. L’approche reprend
l’idée de récupération et rejeu de Di Palo et Johns et la génération
conditionnelle d’actions étudiée par Chi et al. [Méthode](routes.md) · [Di Palo et Johns](https://arxiv.org/abs/2312.12345) · [Chi et al.](https://www.roboticsproceedings.org/rss19/p026.pdf)

| Méthode | Sans démonstration /54 | Démonstration pertinente /54 | Démonstration aléatoire /54 |
| --- | ---: | ---: | ---: |
| Commande directe, ligne centrale | 0 | — | — |
| Règle géométrique RGB-D | 54 | — | — |
| Rejeu de déplacements | — | 54 | 43 |
| BC | 36 | 54 | 42 |
| Diffusion | 50 | 54 | 47 |

Les mesures couvrent 18 scènes inédites × trois seeds × dix bras, soit
540 issues appariées fondées sur 179 rollouts physiques distincts,
contrôles test inclus. Tous les échecs test correspondent à un contact.
Le rejeu pertinent gagne **20,37 points** [5,56 ; 35,19] face au rejeu
aléatoire. Sans démo, diffusion dépasse BC de **25,93 points**
[12,96 ; 33,33], tous les écarts se produisant sur les scènes où les deux
voies sont ouvertes. Dans cette strate, le BC déterministe tend à
moyenner les deux décalages. Sa trajectoire moyenne touche le poteau dans
18/18 répétitions, contre 4/18 pour diffusion. Avec une démo pertinente,
les deux obtiennent 54/54 et rejoignent la règle géométrique.
L’intervalle diffusion avec moins sans démo comprend zéro
[0 ; 20,37] points. La génération n'établit aucun avantage sur la règle
géométrique dans ce banc. [Résultats et intervalles](../../results/v51/routes/final/summary.json) · [Rollouts bruts](../../results/v51/routes/final/rollouts.jsonl)

## 4. Parole humaine, transcription et exécution

L'évaluation fige le Vosk à vocabulaire ouvert, la galerie V5 de 48
démonstrations et le contrôleur. Elle compare 52 enregistrements réels,
leur reformulation synthétique avec les mêmes mots et la recette eSpeak
V5, et l'entrée textuelle de référence. Elle réutilise la même scène par
cas. Les 32 commandes d'un mot « left » et « right » de Google Speech
Commands proviennent de 32 identifiants distincts du test officiel. Les 20
demandes complètes d'alarme ou de minuterie de Timers and Such proviennent
de dix identifiants de test, avec vérification d'absence de chevauchement
des locuteurs et des formulations exactes avec le train et le dev du
corpus. Pour ces demandes, le banc associe des mots d'ancrage à la couleur
cible. Le test porte sur un vocabulaire adapté, avec les transcriptions
formatées fournies par le corpus. [Corpus Google](https://arxiv.org/abs/1804.03209) · [Timers and Such](https://zenodo.org/records/4623772) · [Sélection et licences](speech.md)

| Corpus | Source | Erreurs de mots | Recall@1 / @3 / @5 | Placements |
| --- | --- | ---: | --- | ---: |
| Directions, 32 cas | Humaine | 5/32 (15,63 %) | 20 / 20 / 20 sur 32 | 20/32 |
| Directions, 32 cas | Synthèse V5 | 16/32 (50,00 %) | 12 / 12 / 12 sur 32 | 12/32 |
| Directions, 32 cas | Texte de référence | — | 24 / 24 / 24 sur 32 | 24/32 |
| Alarmes et minuteries, 20 cas | Humaine | 64/176 (36,36 %) | 11 / 11 / 11 sur 20 | 11/20 |
| Alarmes et minuteries, 20 cas | Synthèse V5 | 73/176 (41,48 %) | 10 / 10 / 10 sur 20 | 10/20 |
| Alarmes et minuteries, 20 cas | Texte de référence | — | 15 / 15 / 15 sur 20 | 15/20 |

Les 156 comparaisons appariées reposent sur 71 appels physiques distincts.
L'écart humain–synthétique est plus marqué sur les commandes directionnelles
que sur les phrases complètes. Les effets de la voix, des conditions
acoustiques du corpus et de la distribution des formulations restent liés.
Ces mesures ne couvrent pas les consignes robotiques parlées libres.
[Transcriptions et rollouts](../../results/v51/speech/final/rows.jsonl) · [Audit des paires et locuteurs](../../results/v51/speech/final/audit.json)

## 5. Débit utile et récupération après arrêt

Le générateur Windows et les répliques Ubuntu tournent dans deux
environnements réseau reliés par le NAT WSL2 d’un seul laptop. La
passerelle distribue les connexions persistantes entre une ou trois
répliques, chacune avec un worker. Les répliques servent le sélecteur
tabulaire V5 et la fusion de détections. Leur réponse correspond
exactement aux 40 entrées de référence sur chaque réplique. Le profil de
charge exclut le rendu, l'exécution robotique et le sélecteur contextuel
expérimental. Un modèle à arrivées ouvertes dissocie les requêtes offertes
des réponses. [Protocole](../../results/v51/service/protocol.json) · [Schroeder et al., NSDI](https://www.usenix.org/conference/nsdi-06/open-versus-closed-cautionary-tale)

Les 24 fenêtres alternées de huit secondes représentent 261 600
offres, 200 755 requêtes remises au transport et 200 438 HTTP 200 dans
leur fenêtre. Le client refuse 60 845 offres au plafond de concurrence,
sans erreur HTTP ni réseau pendant le régime stable. Le seuil de tenue
est fixé à au plus 1 % d'offres en échec, au moins 98 % de débit utile et
p95 HTTP de succès au plus 30 ms dans chacune des trois répétitions.

| Répliques | Palier testé qui tient (offres/s) | HTTP 200/s médian | Plage HTTP 200/s | Échecs | p95 HTTP médian |
| --- | ---: | ---: | ---: | ---: | ---: |
| Une | 250 | 249,6 | 249,6–250,0 | 0 % | 4,75 ms |
| Trois | 800 | 799,0 | 798,3–799,6 | 0 % | 4,77 ms |

À même palier de 800 offres/s, passer d’une à trois répliques porte le
débit utile de 778,9 à 799,0/s et réduit le p95 HTTP des succès de 13,29
à 4,77 ms. Les échecs médians sur les offres passent de 2,48 % à zéro.
À 3 000 offres/s, trois répliques donnent 2 717 HTTP 200/s avec 9,38 %
d’abandons du générateur. Ce palier dépasse le seuil d'erreur. À 800
offres/s et trois répliques, les médianes de traitement valent 0,024 ms
pour lecture/décodage/validation, 0,009 ms pour la décision, 1,963 ms
pour le reste interne et 1,438 ms hors backend. Ce dernier terme
comprend le transport, la passerelle et le traitement client. La décision
ne domine pas le coût observé. [Mesures par cellule](../../results/v51/service/summary.json) · [Requêtes brutes](../../results/v51/service/requests.csv.gz)

Les six essais d’arrêt poussent 500 offres/s. Pendant le redémarrage,
trois répliques perdent 7 à 10 offres par essai, contre 491 à 516 avec
une réplique. Le premier HTTP 200 de la réplique remplacée survient
après 0,96–1,04 s toutes topologies confondues, avec une pause imposée
de 600 ms. Les autres répliques laissent passer une première réponse
en 1,64–2,93 ms après la commande d'arrêt, en présence d'échecs sur
des connexions déjà orientées vers la réplique arrêtée. Cela mesure
la continuité sur le poste testé. La capacité absolue du serveur,
le transport entre deux hôtes physiques et un objectif de service de
longue durée restent à mesurer. [Observabilité et récupération](service.md)

Une seconde campagne à protocole identique retrouve la baisse du p95
à 800 offres/s (11,98 à 4,66 ms) et la réduction des échecs pendant le
redémarrage (485 à 505 avec une réplique, 10 avec trois à chaque essai).
Le plus haut palier qui passe le seuil dans cette répétition est de
800 offres/s pour les deux topologies. Les deux campagnes soutiennent
le gain de latence et de continuité avec trois répliques sur ce poste.
Le gain du plus haut palier testé varie selon la campagne.
[Seconde campagne et données brutes](service.md#seconde-campagne)

## 6. Portée et contribution à un futur article

Les deux expériences robot emploient des géométries calibrées, deux
objets connus et un contrôleur commun. Le diagnostic synthétique du
poignet et les marqueurs colorés des poteaux rendent certains cas
accessibles à des règles simples. Les comparaisons portent sur les
splits spécifiés et des lois de coût et de visibilité contrôlées.
Des objets et des capteurs réels, une acquisition à plusieurs étapes,
un deuxième hôte et des tâches additionnelles font partie des
expériences qui restent à mener. Les résultats disponibles justifient
des comparaisons locales et appariées. Un rejeu complet reproduit les
1 344 décisions de sélection, les 540 résultats de trajectoires et les
156 observations appariées de parole et texte, hors temps d'exécution.
[Vérification des rejeux](../../results/v51/replication.json)

**Attribution pour la version préparatoire.** Alec Bossard a demandé
l’étude et choisi les objectifs de validation en transmettant le cahier
des charges V5.1. Codex a proposé le protocole détaillé et réalisé le code,
les exécutions, les analyses et ce brouillon. La mention du candidat
comme premier auteur est préparatoire. La relecture critique, les
contributions à déclarer et la responsabilité scientifique devront être
confirmées par les contributeurs humains avant une éventuelle soumission.
[Taxonomie CRediT](https://credit.niso.org/implementing-credit/)

[Reproduction](README.md) · [Contrôles locaux](../../results/v51/local_checks.json) · [Intégrité V1–V5](../../results/v51/preservation.json) · [Preuves expérimentales](evidence.md)
