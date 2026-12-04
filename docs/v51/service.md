# Capacité et reprise du service V5.1

Le test utilise un seul poste physique Windows, Ryzen 7 7435HS, 8 cœurs et
16 threads. Le générateur s'exécute sous Windows avec CPython 3.11.9. Les
répliques et leur passerelle s'exécutent de l'autre côté de l'interface
réseau virtuelle, dans Ubuntu 24.04 WSL2 en mode NAT. Le générateur
adresse l'IPv4 privée du système invité. Cela sépare les processus et
les contextes réseau. Les deux environnements partagent le matériel,
donc les résultats portent sur ce couple hôte–invité. Une charge entre
machines physiques et les effets d'un réseau distant restent à vérifier.
[Topologie et manifeste](../../results/v51/service/protocol.json)

Chaque réplique comprend un serveur HTTP V5 instrumenté et un worker
d'inférence. Les paquets de perception, le checkpoint et les sorties
attendues viennent des 40 requêtes de référence V5. Le même programme
supervise une ou trois répliques. Le périmètre mesuré est le sélecteur
tabulaire V5 et sa fusion de détections. Le sélecteur expérimental V5.1,
le rendu et la commande du robot restent des volets distincts. La passerelle distribue les connexions
TCP persistantes en tourniquet. Les requêtes d'une connexion établie
restent sur sa réplique et le client ne retente pas une requête échouée.

## Plan de mesure

- Les paliers visent 250, 800, 1 400 et 3 000 requêtes/s. Chaque bras
  comporte trois répétitions, une seconde et demie de préchauffage et
  huit secondes de mesure en boucle ouverte.
- À chaque palier, les deux déploiements passent l'un après l'autre.
  Le protocole inverse l'ordre des déploiements et des paliers dans la
  deuxième répétition. Les essais recréent la passerelle, les répliques
  et les pools de connexions. Les connexions ouvertes au préchauffage
  sont disponibles pendant la fenêtre mesurée.
- Trente connexions simultanées sont possibles. Les arrivées suivent un
  calendrier indépendant des réponses. Le générateur journalise une
  offre rejetée s'il atteint le plafond de concurrence ou dépasse 50 ms
  de retard de planification. Le débit offert compte ces rejets. Le débit
  envoyé compte les requêtes remises au transport dans la fenêtre. Le débit
  utile compte les HTTP 200 terminés avant la fin de la fenêtre.
- Le seuil descriptif de tenue du débit exige, à chaque répétition,
  un débit utile d'au moins 98 % du débit offert, au plus 1 % de requêtes
  offertes sans succès et un p95 HTTP des succès d'au plus 30 ms.
  Le maximum rapporté est le plus haut palier testé qui passe ce seuil.

Les p50, p95 et p99 des succès couvrent la réponse HTTP entière, en
incluant les succès tardifs de la cohorte offerte. Le journal conserve
séparément les erreurs HTTP, réseau et protocole et les refus du
générateur. Les durées prétraitement et décision proviennent des en-têtes
`Server-Timing` ajoutés aux réponses. Le prétraitement inclut la lecture
du corps, le décodage JSON et la validation. Le reste interne couvre
notamment la file, l'IPC et la préparation de la réponse. Le temps hors
backend est le temps HTTP client moins le temps serveur instrumenté.
Il inclut la passerelle, le transport et une partie du traitement client.
Une latence depuis l'arrivée prévue indique aussi le retard du générateur.
[Plan gelé](../../configs/v51/service.json)

## Arrêt et reprise

Pour chacune des deux topologies, trois essais arrêtent brutalement
la réplique zéro pendant une charge offerte de 500 requêtes/s. La
passerelle continue d'accepter des connexions vers les répliques
survivantes. Si aucune réplique n'est disponible pour une nouvelle
connexion, elle répond HTTP 503. Les connexions déjà orientées vers
la réplique arrêtée peuvent échouer au niveau transport.

Le superviseur lance la nouvelle réplique 600 ms après confirmation
de l'arrêt. Le chronomètre part de la commande d'arrêt envoyée par
le pilote. Il distingue le prochain HTTP 200 du flux de charge et le
premier HTTP 200 sur la réplique remplacée, vérifié via une nouvelle
connexion. Le second délai inclut la pause de 600 ms introduite par le
protocole. La santé de la réplique est confirmée avant que la
passerelle reprenne son routage. Les essais enregistrent ancienne et
nouvelle identités de processus et conservent les erreurs de chaque
requête. La commande d'arrêt passe uniquement par le canal d'entrée
du superviseur lancé par le test.

## Résultats finaux

Les 24 fenêtres stables ont offert 261 600 requêtes. Le client en a remis
200 755 au transport et 200 438 ont obtenu HTTP 200 dans leur fenêtre.
Les 60 845 échecs de cette phase proviennent tous du plafond de concurrence
du générateur. Aucune erreur HTTP, réseau ou protocole n'est observée dans
ces fenêtres. Les deux déploiements reproduisent exactement les 40 sorties
directes de référence sur chacune de leurs répliques, soit 160 vérifications.
[Mesures par répétition](../../results/v51/service/summary.json)

| Répliques | Offert/s | Envoyé/s | Utile/s [min–max] | Échec de l’offre | p50 / p95 / p99 HTTP (ms), succès |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 250 | 249,6 | 249,6 [249,6–250,0] | 0,00 % | 3,51 / 4,75 / 5,31 |
| 1 | 800 | 780,0 | 778,9 [773,1–787,5] | 2,48 % | 7,98 / 13,29 / 14,90 |
| 1 | 1 400 | 953,0 | 949,2 [947,0–964,6] | 31,93 % | 10,22 / 15,34 / 16,90 |
| 1 | 3 000 | 1 315,6 | 1 312,0 [1 296,4–1 319,2] | 56,14 % | 12,07 / 17,18 / 19,26 |
| 3 | 250 | 249,8 | 249,8 [249,5–250,0] | 0,00 % | 2,56 / 3,95 / 4,61 |
| 3 | 800 | 799,6 | 799,0 [798,2–799,6] | 0,00 % | 3,42 / 4,77 / 5,44 |
| 3 | 1 400 | 1 293,9 | 1 290,2 [1 282,6–1 293,5] | 7,57 % | 4,04 / 5,42 / 6,18 |
| 3 | 3 000 | 2 718,6 | 2 717,0 [2 698,2–2 749,8] | 9,38 % | 2,44 / 5,62 / 6,57 |

Chaque cellule donne la médiane des trois répétitions, avec l'étendue pour
le débit utile. Le plus haut palier qui respecte le seuil de tenue pour
toutes les répétitions est **250 offres/s** avec une réplique et
**800 offres/s** avec trois répliques. Ces deux cellules ont 0 % d'échec.
À 800 offres/s, le p95 HTTP des succès passe de 13,29 à 4,77 ms. La
latence p95 depuis l'instant prévu de l'offre passe de 25,00 à 14,96 ms.
Le débit de 2 717 succès/s mesuré à trois répliques avec 3 000 offres/s
s'accompagne de 9,38 % de refus du générateur. La campagne repère les
limites du système de test, y compris le plafond de concurrence et la
précision de planification du client. Elle ne localise pas le débit
maximal absolu du serveur.

À 800 offres/s et trois répliques, les médianes par répétition donnent
environ 24 µs pour la lecture et la validation et 9 µs pour la décision.
Le reste du temps interne atteint 1,96 ms et le résidu hors backend
atteint 1,44 ms. Ces médianes sont agrégées séparément. Le prétraitement
et la décision représentent une faible part de la latence. L'expérience
mesure donc l'effet de la réplication en gardant le calcul identique.
Le résidu hors backend regroupe le transport, le proxy et du travail
côté client. Il ne donne pas une latence de propagation isolée.

Les six incidents ont offert 15 000 requêtes. Sur les fenêtres complètes,
les trois essais à une réplique enregistrent 1 430 réponses HTTP 503 et
90 erreurs réseau. Les trois essais à trois répliques enregistrent
30 erreurs réseau. Pendant l'intervalle de redémarrage, parmi les offres
planifiées, le nombre d'échecs par essai va de **491 à 516** avec une
réplique et de **7 à 10** avec trois. Le premier HTTP 200 sur la réplique
remplacée arrive en **994 à 1 044 ms** dans le premier cas et en
**959 à 1 026 ms** dans le second, en incluant la pause de reprise
configurée. Avec trois répliques, le flux de charge obtient à nouveau
HTTP 200 en 1,64 à 2,93 ms à compter de la commande d'arrêt, pendant
que le processus est remplacé. Les chiffres décrivent la marche du
superviseur local et une passerelle unique.
[Traces de charge et reprise](../../results/v51/service/requests.csv.gz) · [Détail des six incidents](../../results/v51/service/summary.json)

## Seconde campagne

La seconde campagne a repris les mêmes paliers, les mêmes seuils et les
mêmes budgets de répétition sur la topologie Windows et WSL2. Les données
des deux campagnes restent séparées.

| Campagne | Répliques | Plus haut palier conforme, offres/s | Débit utile médian à 800, HTTP 200/s | P95 HTTP médian à 800 | Échecs à 800, médiane |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initiale | 1 | 250 | 778,88 | 13,29 ms | 2,48 % |
| Initiale | 3 | 800 | 799,00 | 4,77 ms | 0 % |
| Réplication | 1 | 800 | 793,50 | 11,98 ms | 0,53 % |
| Réplication | 3 | 800 | 798,50 | 4,66 ms | 0 % |

Dans la réplication, le taux d'échec à 800 offres/s avec une réplique
va de 0,23 à 0,97 % selon l'essai. Le passage à trois répliques réduit
la latence et le taux d'échec à ce palier dans les deux campagnes. Le
plus haut palier conforme d'une seule réplique varie. Le test ne
détermine pas une capacité absolue.

Au cours de la seconde campagne, pendant le redémarrage, une réplique
perd de 485 à 505 offres par essai et trois répliques en perdent 10 par
essai. Le pilote Windows signale trois fermetures de connexion lors des
arrêts forcés. La campagne se termine et les requêtes restent comptées
dans l'audit. [Protocole](../../results/v51/service_replication/protocol.json) ·
[Résultats](../../results/v51/service_replication/summary.json) ·
[Requêtes brutes](../../results/v51/service_replication/requests.csv.gz)

## Reproduction locale

Prérequis de la topologie mesurée : Windows, Ubuntu WSL2 avec Python
système 3.12.3, Python Windows 3.11.9, et accès de Windows à l'adresse IPv4
privée de l'invité. Le pilote et le serveur utilisent la bibliothèque
standard Python. Exécuter depuis la racine du dépôt.

```powershell
$env:PYTHONPATH = 'src'
py -3.11 scripts/v51/service_bench.py --profile smoke --output artifacts/v51/service-smoke-reproduction
py -3.11 scripts/v51/service_bench.py --profile final --output artifacts/v51/service-final-reproduction
py -3.11 scripts/v51/service_audit.py --results artifacts/v51/service-final-reproduction
```
`--distribution` permet de désigner une distribution WSL différente.
Sous Linux, `--topology local` exécute la passerelle et le générateur
en boucle locale et conserve le même plan de charge. Cette variante
produit une topologie de mesure différente.

Le journal `requests.csv.gz` contient une ligne par arrivée offerte.
`summary.json` conserve chaque répétition, les agrégats min/médiane/max
et les événements des six incidents. Le vérificateur indépendant
recompte les cellules, les taux et erreurs, les quantiles HTTP et les
offres pendant la reprise. [Journal compressé](../../results/v51/service/requests.csv.gz)
· [Agrégats et incidents](../../results/v51/service/summary.json)
· [Vérificateur](../../scripts/v51/service_audit.py)
