# Service d’inférence V5

Le service exécute le même sélecteur tabulaire et la même fusion de centroïdes que l’étude MuJoCo. La requête transmet l’indice de la cible et deux candidats ordonnés par couleur, rouge puis vert. Chaque candidat contient le nombre de pixels visibles et le centroïde RGB-D en coordonnées monde, exprimé en mètres. Pour un candidat absent, le nombre de pixels vaut zéro et le centroïde vaut `null`.

Le premier appel utilise la caméra fixe. Si la réponse vaut `request_wrist`, le client peut consulter la caméra au poignet et rappeler le service avec les deux vues. Le service renvoie alors `act` et le centroïde retenu, ou `null` lorsqu’aucune vue ne permet de localiser la cible. Le client ou la simulation prend en charge les caméras, le calcul des détections et le contrôle du robot. Chaque réponse valide contient le SHA-256 du checkpoint.

## Lancer le service et vérifier une décision

Depuis la racine du dépôt, utiliser le Python de l’environnement activé avec `PYTHONPATH=src`. Sous PowerShell, le [guide de reproduction](reproduction.md) définit `$env:PYTHONPATH` et `$py`. Remplacer `python` par `& $py` dans les commandes ci-dessous.

```sh
python -m geopolicy_v5.serve --checkpoint results/v5/sequential/selector_seed0.json
```

Le premier exemple et sa réponse avec la vue poignet proviennent de la scène de test 608002. Exécuter les deux requêtes depuis un autre terminal.

```sh
curl -fsS http://127.0.0.1:8080/healthz
curl -fsS -H 'Content-Type: application/json' --data-binary @deployment/v5/example-fixed.json http://127.0.0.1:8080/v1/infer
curl -fsS -H 'Content-Type: application/json' --data-binary @deployment/v5/example-wrist.json http://127.0.0.1:8080/v1/infer
curl -fsS http://127.0.0.1:8080/metrics
```

Sous PowerShell, utiliser `curl.exe` et entourer les valeurs `@deployment/…` de guillemets. Le client Java utilise le JDK 17 ou ultérieur et vérifie le statut, le type de réponse, les deux décisions, l’indice de la cible et l’identité du checkpoint.

```sh
digest=$(sha256sum results/v5/sequential/selector_seed0.json | cut -d' ' -f1)
java deployment/v5/GeoPolicyClient.java http://127.0.0.1:8080 deployment/v5/example-fixed.json 0 request_wrist "$digest" deployment/v5/example-wrist.json
```

Sous PowerShell, calculer le digest avec `$digest = (Get-FileHash results/v5/sequential/selector_seed0.json).Hash.ToLowerInvariant()` et lancer la même commande Java.

## Construire le conteneur

L’image fixe le digest de l’image Python de base. Le serveur requiert uniquement la bibliothèque standard. Le conteneur exécute le serveur avec l’UID 65532 et monte le checkpoint en lecture seule. La commande applique le fichier d’exclusion propre à ce Dockerfile avec BuildKit.

```sh
docker build -f deployment/v5/Dockerfile -t geopolicy-v5 .
docker run --rm -p 127.0.0.1:8080:8080 --mount "type=bind,src=$PWD/results/v5/sequential/selector_seed0.json,dst=/model/selector.json,readonly" geopolicy-v5
```

Le déploiement vérifié se limite à un poste local. Les mesures de charge utilisent le serveur Python natif sous Windows, sur l’interface de bouclage. L’image Linux amd64 a été construite avec Docker Engine 28.5.2 dans Ubuntu 24.04 via WSL2. Son démarrage et les deux requêtes ont été testés sur la boucle interne du conteneur, avec le mode réseau Docker `none`. Le débit mesuré exclut l’acquisition des vues, le contrôle du robot et le coût d’un réseau distant. Le client a été testé sous Windows avec OpenJDK 23.0.2, en mode source et après compilation pour Java 17.

## Refaire les mesures

Le script démarre et arrête ses propres services sur des ports éphémères. Il demande la configuration et le checkpoint V5, les observations tirées des scènes réservées, et un répertoire de résultats. L’option `--profile smoke` exécute le contrôle court. Utiliser un répertoire distinct lors d’une nouvelle mesure.

```sh
python scripts/v5/load_service.py --checkpoint results/v5/sequential/selector_seed0.json --requests results/v5/sequential/fixtures.json --profile final --output artifacts/v5/service-reproduction
```

Le profilage court a chronométré l’inférence de la table en dizaines de microsecondes. L’optimisation porte sur la connexion HTTP/1.1. La référence ferme chaque connexion après la réponse. Le service optimisé la conserve pour les requêtes suivantes d’un même client. Le script compare exactement le JSON des deux modes au calcul local sur les scénarios retenus, y compris les demandes de vue au poignet et le second appel qui les suit.

Le protocole final compare 1, 4, 16, 32 et 64 clients concurrents en boucle fermée, avec deux workers, une file de 128 tâches et une échéance de 250 ms. Chaque répétition utilise une seconde de préchauffage et quatre secondes mesurées. Chaque client parcourt la même séquence circulaire de requêtes dans les deux modes. Le second passage inverse l’ordre des modes. Le serveur fonctionne sur CPU et le générateur de charge partage la machine.

Les latences p50, p95 et p99 couvrent la requête HTTP complète et la lecture de la réponse, pour tous les statuts achevés dans la fenêtre. Le débit principal compte les réponses HTTP 200 terminées dans cette même fenêtre. Les requêtes achevées après la fenêtre sont conservées et identifiées dans les traces. La mémoire représente le maximum échantillonné de la somme des RSS du processus de service et de ses descendants. La somme peut compter des pages partagées plusieurs fois. Les tableaux agrègent les deux répétitions par la médiane. Le point de saturation opérationnel est le premier palier dont le suivant accroît le débit médian de moins de 10 % et la latence p95 médiane de plus de 25 %.

Les deux injections de faute utilisent un worker local. Le premier essai retarde une requête de 450 ms, avec une échéance de 125 ms. Le second arrête le worker pendant une requête, puis vérifie la relance et le changement de PID. Le délai de récupération s’étend du début de l’injection ou de l’arrêt à la fin de la première requête de contrôle réussie. Le point `/metrics` expose des compteurs par statut, un histogramme de latence interne jusqu’au choix du statut, le temps de calcul dans les workers, la file, les requêtes en cours et les relances. Le test interroge ces métriques pendant et après l’incident.

## Résultats du profil final

Les 20 essais du 4 décembre 2026 comptent 149 462 requêtes achevées dans les fenêtres de mesure. Chaque mode reproduit exactement les 40 réponses directes attendues sur les entrées de parité. À quatre clients, les connexions persistantes atteignent 2 863 réponses 200/s avec un p95 de 2,05 ms, contre 361 réponses 200/s et 25,73 ms p95 avec une connexion neuve. Le critère de saturation situe les points de fonctionnement à 4 clients avec les connexions persistantes et à 16 avec les connexions neuves. Ces points concernent le couple client et serveur local. [Agrégats et essais individuels](../../results/v5/service/summary.json)

Les 34 940 erreurs du profil principal sont enregistrées côté client comme `OSError` sans réponse HTTP. La seconde répétition présente davantage d’erreurs de transport, notamment avec les connexions neuves. Les mesures conservent cette variabilité. Elles ne localisent pas la cause système de ces erreurs. Les deux injections contrôlées ont produit respectivement HTTP 504 et 503. La première réponse 200 après chaque événement survient à 477 et 235 ms sur ces essais. Le compteur de relances atteint 1 après l’arrêt du worker et reste à 0 après le dépassement de délai. [Requêtes brutes](../../results/v5/service/raw_requests.csv.gz) · [RSS et CPU échantillonnés](../../results/v5/service/memory.csv) · [Récupération](../../results/v5/service/failures.json) · [Métriques](../../results/v5/service/metrics.txt)

Les contrôles Java et Docker ont rejoué la demande de vue poignet puis la décision `act` pour le même checkpoint. [Journal Java](../../results/v5/service/java.txt) · [Vérification du conteneur](../../results/v5/service/container.json)
