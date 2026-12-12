# Analyse des ressources et des données

## Fichiers

Le dossier initial contenait `train.jsonl`, `val.jsonl`, `fine_tuning_v1.ipynb`, `fine_tune_test.ipynb` et `finetune_classification.ipynb`. Le support `Fine Tuning des LLMs V2.pdf` (44 pages) a été récupéré depuis l’activité Classroom. La page de l’activité référence aussi une vidéo de cours. Le fichier de validation fourni porte le nom `val.jsonl`. Aucun `test.jsonl` n’a été fourni. Les notebooks contiennent des illustrations intégrées. Aucune autorisation de redistribution des ressources pédagogiques n'a été fournie.

## Format et intégrité

Chaque ligne UTF-8 est un objet avec une seule clé `messages`. Les trois messages sont dans l'ordre `system`, `user`, `assistant`. Chaque message contient exactement `role` et `content`, deux chaînes. La consigne système est identique sur les 31 lignes. Le contenu assistant est une chaîne qui encode un objet JSON avec `categorie` et `priorite` de type chaîne, et `bloquant` de type booléen JSON.

La mission impose la clé `category`. Le projet renomme donc `categorie` en mémoire dans les cibles et dans la consigne système. Les descriptions et valeurs sont conservées. L'évaluation exige ensuite exactement `category`, `priorite` et `bloquant`.

Les 24 lignes d'entraînement et les 7 de validation ont été lues. Aucun JSON invalide, champ manquant ou contenu vide n'a été détecté. Aucun doublon exact ou doublon de description après normalisation Unicode NFKC, des espaces et de la casse. Aucun exemple exact ni description normalisée commune. Ce contrôle ne mesure pas la similarité sémantique.

| Champ | Valeur | Train | Validation |
|---|---|---:|---:|
| category | developpement | 3 | 1 |
| category | bug | 3 | 1 |
| category | reunion | 3 | 0 |
| category | redaction | 3 | 1 |
| category | analyse_donnees | 3 | 1 |
| category | administratif | 4 | 1 |
| category | support_client | 3 | 1 |
| category | autre | 2 | 1 |
| priorite | haute | 7 | 2 |
| priorite | moyenne | 8 | 3 |
| priorite | basse | 9 | 2 |
| bloquant | true | 4 | 1 |
| bloquant | false | 20 | 6 |

En validation, une seule ligne fait varier une accuracy de 14,29 points. La classe `reunion` ne peut pas être évaluée comme vérité terrain sur ce fichier. Prédire toujours `false` donne 6/7 pour `bloquant`, ce qui motive l'usage du F1 macro en plus de l'accuracy.

## Méthodes du professeur

| Notebook | Méthode lue |
|---|---|
| `fine_tuning_v1.ipynb` | Exemple juridique. PyTorch, Transformers, Datasets, PEFT et TRL. LoRA 16/32/0,05 sur `all-linear`, 2 epochs, batch 4 × 8, LR 2e-4, cosinus et warmup 3 %. Génération gloutonne avec chat template, comparaison par désactivation de LoRA, puis fusion et rechargement. |
| `fine_tune_test.ipynb` | PyTorch et Transformers. Un exemple de validation, template Qwen avec amorce assistant, tokenisation sans ajout de tokens spéciaux, décodage des nouveaux tokens, 64 tokens maximum. Le notebook enlève les balises Markdown avant `json.loads` et compare les trois champs. Son test BF16 référence la fonction sans l'appeler. |
| `finetune_classification.ipynb` | Référence directe. PyTorch, Transformers, Datasets, PEFT, TRL, Accelerate et Matplotlib. Format conversationnel `prompt` / `completion`, LoRA 16/32/0,05 sur `all-linear`, 5 epochs, batch 4 × 2, LR 2e-4, cosinus, warmup 10 %, longueur 512, seed 42. Sélection du checkpoint par loss de validation. JSON strict, accuracy par champ et Exact Match, adaptation rechargée puis fusionnée avec PEFT. |
| `Fine Tuning des LLMs V2.pdf` | Le support introduit le SFT, le masquage du prompt, LoRA, QLoRA et la fusion (p. 2–23). Le cas de classification reprend Qwen, le chat template, le décodage des nouveaux tokens, les métriques par champ et la comparaison avant/après (p. 24–44). L’énoncé de l’activité spécifie `category`, tandis que le PDF et les exemples JSONL utilisent `categorie`. |

Le projet reprend les cinq epochs du notebook de classification et conserve un batch effectif de 8 avec un micro-batch de 1. Les 7 lignes de validation servent à la comparaison avant/après. Elles ne pilotent pas la sélection du checkpoint, ce qui évite d'optimiser sur les mêmes exemples que ceux utilisés pour mesurer le résultat. Les éventuelles sorties enregistrées dans les notebooks du professeur appartiennent à leur expérience.
