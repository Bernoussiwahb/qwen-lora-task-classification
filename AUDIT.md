# Audit du TP

## Environnement observé

| Élément | Machine locale | Exécution de référence |
|---|---|---|
| Python | 3.12.10 | Colab, Python 3.13 |
| RAM | 26,84 Gio au total, 5,42 Gio disponibles au relevé | Non relevée |
| GPU | GeForce GTX 1650, 4 096 Mio | Tesla T4 |
| CUDA | Pilote NVIDIA 592.82, compatible CUDA 13.1 selon `nvidia-smi`. `nvcc` absent du PATH, PyTorch absent. | PyTorch 2.14.1+cu130, calcul BF16 observé |
| Git / GitHub | Git 2.55.0, GitHub CLI présent avec authentification invalide | Session Chrome et connecteur GitHub fonctionnels |

## Contrôles

| Contrôle | Statut | Preuve |
|---|---|---|
| Énoncé et supports | PASS | Énoncé vérifié dans Classroom, trois notebooks lus et PDF de 44 pages récupéré. Modèle 1.5B et clé `category` repris. |
| Données d'origine | PASS | 24 lignes et 7 lignes contrôlées. Empreintes identiques avant et après préparation. Source intacte. |
| Séparation train/validation | PASS | Aucune ligne ou description normalisée commune. Seul le train est fourni à SFTTrainer. La validation ne pilote aucun checkpoint. |
| Compatibilité des API et dépendances GPU | PASS | Installation Colab et exécution des quatre suites de cellules métier, dans l'ordre, dans un notebook d'exécution privé. |
| Montage Drive et quatre notebooks exécutés chacun dans leur propre runtime | NOT TESTED | L'exécution automatisée a utilisé des fichiers dans le runtime Colab et un contexte Python vidé entre étapes. Le chemin recommandé dans le README monte Drive dans chaque session. |
| Calcul des métriques | PASS | Cas manuels valides, invalides et hors schéma. Les deux rapports ont été recalculés depuis leurs 7 prédictions et les empreintes correspondent. |
| Protocole identique | PASS | Même empreinte de validation et de code, mêmes versions et réglages de génération enregistrés. |
| Smoke test et loss supervisée | PASS | Un pas avec loss finie. Les labels affichés ne contiennent que le JSON assistant et la fin du message. |
| Entraînement complet | PASS | 5 epochs, 15 pas, durée observée de 97,998 s. 18 464 768 paramètres entraînables (1,182 %). |
| Rechargement de l'adaptateur | PASS | L'adaptateur et sa configuration ont été vérifiés par empreinte et rechargés pour les 7 prédictions LoRA. |
| Fusion et rechargement autonome | PASS | Les poids et le tokenizer ont été sauvegardés et relus dans le runtime GPU. Onze scénarios ont produit des objets conformes. |
| Copie durable des poids | FAIL | Les résultats ont été téléchargés. Les deux dossiers de poids sont restés dans le stockage temporaire de Colab. Le contrôle du navigateur s'est arrêté avant l'export. Pour une copie persistante, exécuter les notebooks avec le dossier Drive décrit dans le README. |
| Parité des sorties après fusion | FAIL | 3 objets identiques sur 11 scénarios. Les huit divergences sont enregistrées dans le fichier local `merge_checks.jsonl`. La cause précise reste à isoler. |
| Graphiques | PASS | Générés par les notebooks à partir des métriques, prédictions et logs réels. Les matrices couvrent chacune les 7 lignes. |
| Environnement Python local complet | FAIL | Installation des dépendances échouée avec l'index PyPI désactivé par l'environnement. Aucun entraînement CPU lancé. |
| Commits Git locaux | FAIL | Le bac à sable autorise la lecture de `.git` et bloque `index.lock`. Publication par commits créés sur GitHub, sans push depuis ce poste. |
| Confidentialité des livrables publiés | PASS | Sélection de fichiers explicite, ressources du professeur et prédictions détaillées exclues, notebooks sans sorties embarquées, contrôle de motifs de secrets et chemins personnels. |

## Finalisation

| Contrôle | Statut | Preuve |
|---|---|---|
| Résultats historiques et données d'origine | PASS | Empreintes identiques, scores stricts recalculés depuis les prédictions originales. |
| Extraction tolérante | PASS | JSON nu ou bloc Markdown complet, même règle pour les deux modèles. Tests de balises, doublons de clés et objets invalides. |
| Détection BF16 native | PASS | Les chemins avec et sans argument `including_emulation` ont été vérifiés par substitution de l'API CUDA. Le contrôle logiciel local est distinct d'un essai d'entraînement. |
| Récupération du runtime historique | FAIL | Colab a alloué un nouveau T4 dont le dossier de travail était vide. Les poids historiques n'étaient plus présents. |
| Reproduction BF16 | PASS | Les 4 suites métier ont été exécutées sur T4 en une session. Entraînement de 101,2 s. SHA-256 des poids LoRA et des deux fichiers de prédictions identiques à l'historique. La configuration de l'adaptateur reproduit référence la même révision Qwen avec une empreinte distincte. |
| Smoke test FP16 sur T4 | PASS | BF16 natif indisponible. Un pas avec mise à jour finie et loss de 0,4862. Entraînement complet FP16 non lancé. |
| Diagnostic numérique | PASS | Trois précisions, même adaptateur et révision, tokenizer et entrées vérifiés. Logits mesurés en mode évaluation sur 90 préfixes par précision. Fusion en mémoire et après rechargement identiques sur ces logits. |
| Contrôle du décodage FP32 | PASS | Rechargement avec l'ancien réglage `do_sample=True`, puis avec décodage glouton explicite sur les mêmes poids. Le réglage corrigé donne les mêmes tokens et objets que LoRA sur 18/18 entrées. |
| Sauvegarde Drive de l'adaptateur | PASS | Archive de 73 912 783 octets importée et retrouvée dans Mon Drive. SHA-256 de l'archive source `439cb15bd3442a0a98dcc2392435e42d549869249082ec8be2ec7e2bb31c84cd`. SHA-256 des poids `356ec923ebdd626d12a8fbfdf08da7876164a004ae7c14c247116c675e8933a6`. |
| Sauvegarde Drive du modèle fusionné | PASS | Le runtime avait conservé le checkpoint FP32 corrigé, révision de base `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Copie directe dans `Mon Drive/qwen-lora-task-classification/models/reproduction-bf16/merged_model/`. Relecture des 12 fichiers et comparaison SHA-256 avec le manifeste de l'expérience FP32. Taille totale hors manifeste de 6 190 803 582 octets. |
| Rechargement du checkpoint Drive dans un nouveau runtime | PASS | Runtime Colab CPU distinct, 12 SHA-256 revérifiés, chargement autonome en FP32 et génération gloutonne d'un token réussie. Rapport `verification_rechargement_fp32.json` dans le dossier Drive parent. |
| Exécution dans quatre sessions distinctes avec Drive | NOT TESTED | Les cellules métier ont été exécutées dans le même runtime. Le test avec changement de runtime dépend d'un montage Drive réussi. |
