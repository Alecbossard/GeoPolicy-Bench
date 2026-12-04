# Protocole d’analyse GeoPolicy Bench V5

## Hypothèses

1. Une vue du poignet peut améliorer le placement sur des scènes où la vue fixe omet des indices utiles. Le choix de la demander doit tenir compte de son coût.
2. Une représentation de scène peut améliorer la recherche d’une démonstration quand le texte laisse plusieurs correspondances plausibles. Les erreurs de transcription, de recherche et de contrôle doivent être comptées à leur propre niveau.
3. Une optimisation du service peut déplacer son point de saturation. Ses effets sur les requêtes courtes et sur les queues de distribution doivent être mesurés à part.

## Contrastes et unités

Le contraste principal de la première étude compare le sélecteur RL à une allocation aléatoire du même nombre de vues du poignet, seed par seed. La politique de manipulation et les scènes sont appariées. Une allocation heuristique de même budget teste le rôle d’un indice visuel simple. La caméra fixe et la fusion systématique bornent le budget d’acquisition à 0 et 1 vue, respectivement. L’heuristique indépendante par scène et l’adaptation à Q-réseau sont comparées au même coût nominal dans la récompense, avec leur taux d’acquisition effectivement observé.

La réussite est définie par le placement physique stable du cube désigné. Les estimations de réussite s’expriment par épisode. Le nombre de vues du poignet exprime le coût d’acquisition, et les temps réels de perception et de tâche en expriment les conséquences sur ce poste. Le temps simulé mesure un horizon de contrôle. Les temps de tâche peuvent être réduits par un échec précoce. Interpréter le temps conjointement avec la réussite et le coût de perception.

Pour la réussite, les vues et les durées, calculer les écarts appariés par seed et scène. Le bootstrap descriptif croise seeds et scènes, stratifiées par type d’occultation, et réutilise le même tirage de scènes pour tous les bras. Les intervalles percentiles à 95 % décrivent cette expérience. Les comparaisons secondaires et strates servent à l’interprétation et au diagnostic. Une égalité observée ne permet pas de conclure à l’équivalence.

Pour la série multimodale, les requêtes et les démonstrations indexées ont des identités distinctes. Rapporter le Recall@k sur les requêtes, le taux d’erreur de mots sur la transcription et le score de placement sur les rollouts. Une même scène revisitée sous plusieurs paraphrases ou niveaux de bruit demeure une seule scène source. Les comparaisons de politiques d’action ont à conserver données, splits et budgets déclarés.

Pour le service, compter les résultats HTTP et les erreurs par configuration et concurrence. Mesurer des fenêtres stationnaires séparées de l’échauffement et des injections. Les latences client, le débit réalisé et les pics de RSS concernent le matériel et la charge documentés. Les injections locales vérifient un scénario de délai et un arrêt contrôlé de worker. Le point de saturation décrit les concurrences effectivement échantillonnées.

## Traçabilité

- Les essais de mise au point et de validation portent des chemins ou profils distincts des tests finaux.
- Les modules V5 résident sous le paquet [geopolicy_v5](../../src/geopolicy_v5/) pour conserver les manifestes de source historiques de V4. Les expériences V5 utilisent [configs/v5](../../configs/v5/) et [results/v5](../../results/v5/).
- Les hypothèses, choix de conception et comparaisons avec des travaux publiés sont des éléments du protocole. Les chiffres rapportés sont dérivés des fichiers bruts. Le dépôt fournit des programmes de simulation et des tests de service locaux.
