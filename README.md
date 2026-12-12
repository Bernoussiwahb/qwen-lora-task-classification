# Classification de tâches avec Qwen et LoRA

Activité pratique nº 6 du cycle ingénieur en Intelligence Artificielle et Data Analyste. À partir d'une tâche décrite en français, **Qwen/Qwen2.5-1.5B-Instruct** doit générer un objet JSON avec trois champs.

```json
{"category": "bug", "priorite": "haute", "bloquant": true}
```

Qwen2.5-1.5B-Instruct est un modèle causal ajusté pour suivre des instructions. Son tokenizer fournit un format de conversation qui distingue les messages système, utilisateur et assistant. Le TP compare le checkpoint d'origine à une version adaptée en **Supervised Fine-Tuning (SFT)**. LoRA apprend des corrections de faible rang sur les projections linéaires et conserve les poids de départ gelés. [Fiche du modèle Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

## Données

Le professeur fournit 24 conversations d'entraînement et 7 de validation. Les catégories sont `developpement`, `bug`, `reunion`, `redaction`, `analyse_donnees`, `administratif`, `support_client` et `autre`. La priorité est `haute`, `moyenne` ou `basse`. Le champ `bloquant` est un booléen JSON. Le lecteur transforme en mémoire la clé source `categorie` en `category`, conformément à l'énoncé. Voir [l'analyse des données](ANALYSE_DONNEES.md).

## Structure

```text
classification.py            Lecture, validation JSON, génération et scores
requirements.txt             Environnement Python
notebooks/
  01_evaluation_baseline.ipynb
  02_fine_tuning_lora.ipynb
  03_evaluation_comparaison.ipynb
  04_merge_model.ipynb
results/                     Résultats historiques et synthèses publiées
models/
  <experience>/
    lora_adapter/            Adaptateur produit par 02
    merged_model/            Modèle autonome FP32 produit par 04
    results/                 Rapports complets de l'expérience
ANALYSE_DONNEES.md
PREPARATION_ORALE.md
AUDIT.md
```

Les bibliothèques sont PyTorch, Transformers, Datasets, TRL, PEFT, Accelerate, Pandas, Matplotlib et Scikit-learn. Les dépendances Hugging Face qui déterminent les API sont épinglées. Colab fournit PyTorch CUDA. Pour une installation locale avec un environnement Python déjà équipé de PyTorch CUDA, exécuter `python -m pip install -r requirements.txt`.

## Reproduire le TP dans Colab

1. Créer `Mon Drive/qwen-lora-task-classification`. Y déposer le dossier `notebooks`, `classification.py`, `requirements.txt` ainsi que les fichiers originaux `train.jsonl` et `val.jsonl` récupérés auprès du professeur. Prévoir environ 7 Go de place dans Drive pour les poids FP32 et l'adaptateur. Les quatre notebooks doivent utiliser le même nom d'expérience.
2. Ouvrir le notebook 01 dans Colab. Choisir **Exécution → Modifier le type d'environnement d'exécution → GPU**. Exécuter les cellules dans l'ordre et autoriser le montage de Drive pour ce dossier de travail. En cas de demande de redémarrage après l'installation, redémarrer puis reprendre depuis la première cellule.
3. Exécuter 02 dans une nouvelle session GPU pour libérer la mémoire du modèle de base. Le smoke test doit produire une mise à jour LoRA finie avant l'entraînement complet. Le réglage par défaut utilise BF16 avec support natif et FP16 sinon. Pour reproduire le calcul historique en BF16 sur T4, sélectionner `reproduction-bf16` dans les quatre notebooks. Chaque expérience écrit dans son propre dossier `models/<experience>/`. Les rapports historiques restent dans `results/`.
4. Exécuter 03 dans une nouvelle session. Pour conserver le même protocole, sélectionner le même type de GPU et la même version de runtime qu'en 01. Vérifier le tableau et les cas corrigés, persistants ou dégradés.
5. Exécuter 04 dans une nouvelle session. Tester les scénarios guidés, puis modifier `description` dans la dernière cellule pour essayer une autre formulation.

| Notebook | Sorties à vérifier |
|---|---|
| 01 | `baseline_metrics.json` et `baseline_predictions.jsonl` |
| 02 | `training_history.json`, `training_loss.png` et le dossier `lora_adapter/` de l'expérience |
| 03 | `finetuned_metrics.json`, `finetuned_predictions.jsonl`, `comparison.csv`, `comparison.png`, trois matrices de confusion et les transitions d'Exact Match |
| 04 | Dossier `merged_model/` de l'expérience, empreintes et mesures de fusion dans `diagnostic_fusion.json`, détails par cas et précision |

La fusion PEFT ajoute les corrections de LoRA aux poids de base. Le diagnostic compare LoRA, la fusion en mémoire et le modèle relu sur disque. Il utilise les mêmes tokens d'entrée, des préfixes communs pour mesurer les écarts de logits et les mêmes règles de génération. Il sauvegarde la version FP32 et teste les variantes FP16 et BF16 dans des dossiers temporaires. [Documentation PEFT](https://huggingface.co/docs/peft/v0.16.0/en/developer_guides/lora)

## Résultats et limites

Les quatre notebooks ont été exécutés sur un Tesla T4 dans Colab. Le smoke test a terminé un pas. L'entraînement sur 24 exemples a duré **98,0 s** pour 5 epochs et 15 pas d'optimisation. LoRA a entraîné **18 464 768 paramètres sur 1 562 179 072**, soit **1,182 %**. La loss du premier au dernier pas enregistré est passée de 0,5685 à 0,0391.

| Métrique | Base | LoRA | Écart en points |
|---|---:|---:|---:|
| JSON syntaxiquement valide | 14,29 % | 100,00 % | +85,71 |
| JSON conforme au schéma | 14,29 % | 100,00 % | +85,71 |
| Exact Match | 14,29 % | 85,71 % | +71,43 |
| Accuracy category | 14,29 % | 100,00 % | +85,71 |
| Accuracy priorite | 14,29 % | 100,00 % | +85,71 |
| Accuracy bloquant | 14,29 % | 85,71 % | +71,43 |
| F1 macro category | 14,29 % | 100,00 % | +85,71 |
| F1 macro priorite | 22,22 % | 100,00 % | +77,78 |
| F1 macro bloquant | 14,29 % | 78,79 % | +64,50 |

![Comparaison des scores sur les sept exemples de validation](results/comparison.png)

LoRA corrige les six échecs initiaux en Exact Match. Plusieurs sorties de base sont entourées de balises Markdown, et certaines comportent des champs inattendus ou sont incomplètes. Le seul exemple où la base réussissait se dégrade après adaptation. Il s'agit d'un cas de support client où LoRA prédit `bloquant: true` contre `false` attendu. Aucun cas n'est identique en réussite ou en échec entre les deux modèles sur l'Exact Match.

Dans l'essai historique en BF16, le modèle fusionné a produit 11 JSON conformes et le même objet que LoRA sur 3 des 11 scénarios. Le journal de reproduction a mis en évidence une autre source de divergence. Après rechargement, Transformers pouvait rétablir les paramètres du checkpoint Qwen, dont `do_sample=True`. Le code impose désormais le décodage glouton et enregistre ce réglage dans le checkpoint fusionné. Les écarts de logits en précision réduite se mesurent séparément. [Code de génération de Transformers 4.53.2](https://github.com/huggingface/transformers/blob/v4.53.2/src/transformers/generation/utils.py#L1591-L1670)

### Reproduction et contrôle de la fusion

La reproduction BF16 sur T4 a duré 101,2 s. Elle retrouve les mêmes poids LoRA et les mêmes fichiers de prédictions que l'expérience historique, vérifiés par SHA-256. La configuration PEFT reproduite référence la même révision Qwen avec une empreinte de fichier distincte. Le smoke test FP16 a ensuite produit une mise à jour finie sur T4, avec une loss de 0,4862. [Reproduction BF16](results/reproduction_bf16.json) · [Smoke test FP16](results/smoke_fp16.json)

| Calcul | Même JSON, LoRA et fusion en mémoire | Écart absolu maximal de logits |
|---|---:|---:|
| FP32 | 18/18 | 0,000232 |
| FP16 | 18/18 | 0,158203 |
| BF16 | 17/18 | 1,257813 |

Les 18 entrées combinent les 7 exemples officiels et les 11 scénarios. Pour chaque précision, la fusion en mémoire et sa relecture ont des logits identiques sur les 90 préfixes contrôlés. En FP32, avant le correctif, le modèle relu correspondait néanmoins à la fusion en mémoire sur seulement 8/18 objets avec les paramètres Qwen rétablis. Avec le décodage glouton forcé et les **mêmes poids FP32**, il donne les mêmes tokens et les mêmes objets que LoRA sur **18/18** entrées, dont **11/11** scénarios. L'Exact Match officiel revient de 2/7 à 6/7 et la conformité reste à 7/7. L'écart isolé en BF16 avant toute sauvegarde montre que la précision peut aussi influencer une sortie. [Diagnostic initial](results/diagnostic_fusion_avant_correctif.json) · [Contrôle FP32 corrigé](results/controle_generation_fp32.json)

### Extraction tolérante sur les prédictions historiques

| Contrôle, sur 7 exemples | Base | LoRA |
|---|---:|---:|
| Objet JSON entier extrait, avec ou sans bloc Markdown | 5 | 7 |
| Schéma conforme après extraction | 4 | 7 |
| Exact Match strict | 1 | 6 |
| Exact Match après extraction | 2 | 6 |
| Trois valeurs métier exactes, champs supplémentaires tolérés | 2 | 6 |

Le format strict exige un document JSON nu et trois clés exactes. L'extraction retire uniquement un bloc Markdown complet. Le score sémantique compare les valeurs et leurs types, en tolérant les champs supplémentaires. Les règles s'appliquent aux deux séries et tous les exemples restent au dénominateur. Les calculs utilisent les prédictions historiques enregistrées. [Rapport complémentaire](results/evaluation_tolerante_historique.json)

Les JSONL d'évaluation, ainsi que les transitions qui reprennent les descriptions originales, sont conservés en local et exclus de Git.

Les sorties non conformes comptent comme erreurs sur tous les champs. Les F1 macro moyennent les classes représentées dans les références. Les 7 lignes de validation donnent un pas de 14,29 points d'accuracy par exemple. Un seul cas est bloquant et `reunion` est absente. Avec 24 exemples d'entraînement, une loss qui baisse peut aussi traduire une mémorisation. La comparaison mesure ce jeu précis, avec une incertitude importante sur des tâches nouvelles.

## Publication

Le checkpoint FP32 autonome est sauvegardé dans `Mon Drive/qwen-lora-task-classification/models/reproduction-bf16/merged_model/`. Ce dossier privé contient les poids, le tokenizer, la configuration de décodage glouton et le manifeste `manifest_sha256.json`. Les SHA-256 des 12 fichiers correspondent au checkpoint vérifié dans Colab. Un nouveau runtime Colab a relu le modèle en FP32 depuis Drive et a produit un token en décodage glouton.

Conserver les sources du professeur, les poids et les prédictions détaillées dans le dossier de travail. Le fichier `.gitignore` les exclut. Pour reproduire l'expérience depuis une copie Git, ajouter soi-même les deux JSONL à la racine. L'audit détaille l'état de la publication dans [AUDIT.md](AUDIT.md).

## Conclusion

Sur les sept tâches officielles, LoRA a surtout amélioré la conformité JSON, passée de 1/7 à 7/7. L'Exact Match passe de 1/7 à 6/7, avec une erreur sur le caractère bloquant d'une tâche. Le modèle fusionné fonctionne de façon autonome, avec des sorties parfois différentes de celles de l'adaptateur.
