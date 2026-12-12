# Préparation orale

## Résumé et code à présenter

Le TP étudie si un SFT avec LoRA aide Qwen2.5-1.5B-Instruct à classifier une description de tâche en trois champs JSON.

- **01.** Exploration des données et mesure du modèle d'origine. Dans `classification.py`, `predire` applique le chat template aux deux messages d'entrée puis décode les nouveaux tokens.
- **02.** Entraînement supervisé avec LoRA. `preparer` construit le masque du prompt, `preparer_trainer` contrôle les seules matrices entraînables, puis un pas d'essai vérifie la loss et les labels.
- **03.** Rechargement de LoRA et comparaison. `examiner` valide la sortie brute et `calculer_metriques` conserve le même dénominateur pour tous les exemples.
- **04.** Fusion, rechargement autonome et scénarios libres. `merge_and_unload` produit un checkpoint Transformers qui contient les corrections.

## Observations et difficultés

Les données contiennent 24 exemples d'entraînement et 7 de validation, sans description commune détectée. La clé des données, `categorie`, diffère de la clé demandée, `category`. La conversion en mémoire laisse les fichiers d'origine intacts. Le GPU local a 4 Go de VRAM et l'installation locale des dépendances a échoué. L'essai et l'entraînement ont réussi sur Tesla T4 dans Colab. L'entraînement a duré 98,0 secondes. L'Exact Match est passé de 1/7 à 6/7 et la conformité JSON de 1/7 à 7/7. Le modèle fusionné se recharge et produit des objets conformes sur 11/11 scénarios, avec le même objet que LoRA sur 3/11.

## Quinze questions possibles

1. **Quel est l'objectif de sortie ?** Un objet JSON avec `category`, `priorite` et `bloquant`. Les deux premiers champs sont des chaînes et le dernier un booléen.
2. **Pourquoi conserver Qwen 1.5B ?** C'est le checkpoint précisé par l'énoncé. La comparaison part de ce même checkpoint avant et après.
3. **Qu'est-ce que le SFT ?** Un apprentissage supervisé qui utilise la réponse de référence pour calculer une erreur sur les tokens à prédire.
4. **Que fait LoRA ?** LoRA apprend une correction à l'aide de deux petites matrices dont le produit est mis à l'échelle. Les matrices d'origine restent gelées.
5. **Que signifie un rang de 16 ?** La correction passe par une représentation intermédiaire de dimension 16.
6. **Quelles couches sont ciblées ?** Les projections linéaires des blocs d'attention et du réseau feed-forward. La tête de vocabulaire est exclue par le mode `all-linear` de PEFT.
7. **À quoi sert le chat template ?** Il met les rôles et séparateurs dans le format que Qwen attend et marque le début du tour assistant.
8. **Comment la loss est-elle ciblée ?** Les labels des tokens du prompt et du padding valent `-100`. Les labels utiles correspondent à la réponse assistant et à sa fin.
9. **Quel est le batch effectif ?** Sur un GPU, un exemple par micro-batch et huit accumulations donnent huit exemples par mise à jour complète.
10. **Pourquoi un smoke test ?** Un pas réel vérifie la préparation des labels, la mémoire et la possibilité de calculer une loss finie avant l'entraînement entier.
11. **Pourquoi réserver les mêmes 7 exemples ?** Les deux modèles répondent aux mêmes tâches et les références restent absentes de l'apprentissage et des prompts d'évaluation.
12. **Que deviennent les sorties invalides ?** Elles restent au dénominateur et comptent comme des erreurs sur chaque champ. Un JSON syntaxiquement valide peut échouer au contrôle des types ou des classes.
13. **Que mesure l'Exact Match ?** La proportion de sorties conformes où les trois valeurs correspondent simultanément à la référence.
14. **Pourquoi ajouter le F1 macro ?** Chaque classe observée en validation pèse autant dans la moyenne des F1. Un modèle qui favorise uniquement une classe majoritaire est pénalisé.
15. **Pourquoi vérifier la fusion ?** Le modèle fusionné doit fonctionner à partir de son propre dossier. En précision réduite, les arrondis peuvent modifier certaines générations.

Pour expliquer le diagnostic, comparer d'abord LoRA et la fusion en mémoire à précision identique, puis comparer la fusion en mémoire et après rechargement. Les logits se comparent sur le même préfixe. Dès que deux générations choisissent un token différent, leurs préfixes divergent. Le journal a aussi montré que Transformers réactivait l'échantillonnage après rechargement. Le code force désormais le décodage glouton. L'extraction des balises Markdown donne 2/7 pour la base et 6/7 pour LoRA en Exact Match, contre 1/7 et 6/7 en sortie stricte.

**Résultat à présenter.** En FP32, les logits de la fusion en mémoire et après rechargement sont identiques sur les 90 préfixes sondés. En imposant la même génération aux mêmes poids, LoRA et le modèle relu donnent les mêmes tokens sur 18 entrées sur 18. La fusion en mémoire en BF16 donne 17 objets identiques sur 18, ce qui distingue un effet numérique résiduel du problème de réglage après rechargement. Sur la validation officielle, le modèle FP32 corrigé retrouve 6/7 en Exact Match.

## Présentation orale de trois minutes

« Mon travail porte sur l’adaptation de Qwen2.5-1.5B-Instruct à une tâche de gestion de tâches. Le modèle reçoit une description en français et doit produire trois valeurs dans un objet JSON. La catégorie décrit la nature de la tâche, la priorité exprime son urgence et le booléen indique si elle bloque le travail.

J’ai commencé par lire les ressources et vérifier les données. Le professeur fournit vingt-quatre exemples pour apprendre et sept pour évaluer. Chaque exemple contient une consigne système, la description utilisateur et la réponse assistant. Dans les fichiers, la clé française est `categorie`. L’énoncé demande `category`. Je fais cette conversion lors de la lecture, pour que la consigne et la réponse attendue soient cohérentes.

Le premier notebook mesure Qwen tel qu’il a été publié. Le modèle reçoit la consigne et la description, puis le code analyse sa réponse brute. Le JSON peut être bien formé tout en ayant une clé supplémentaire ou une valeur invalide. Je mesure ces deux aspects, les erreurs par champ et la réussite sur les trois valeurs à la fois.

Le deuxième notebook adapte le modèle avec LoRA. Les poids de départ sont gelés et seules les petites matrices de correction sont entraînées. La perte porte sur les tokens de la réponse assistant. Avant l’entraînement complet, un essai sur deux exemples contrôle le masque de loss et vérifie qu’un pas d’optimisation est possible sur le GPU.

Le troisième notebook repart du checkpoint d’origine, charge l’adaptateur sauvegardé et mesure le résultat sur les mêmes sept lignes. La conformité JSON passe d’une réponse sur sept à sept sur sept. L’Exact Match passe d’une sur sept à six sur sept. Le seul cas qui se dégrade est une demande de support que LoRA considère comme bloquante. Chaque exemple représente environ quatorze points d’accuracy, donc je présente les effectifs avec les pourcentages.

Enfin, je fusionne les corrections dans les poids de Qwen et recharge le résultat comme un modèle autonome. Les onze descriptions de test produisent du JSON conforme. Trois seulement donnent exactement les mêmes valeurs que LoRA. Les écarts restent à expliquer, et la taille du jeu de validation limite ce que l’on peut conclure sur de nouvelles tâches. »
