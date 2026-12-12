"""Données, génération et métriques communes aux notebooks."""

import hashlib
import json
import unicodedata
from pathlib import Path

MODELE = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
GENERATION = {"do_sample": False, "max_new_tokens": 64, "num_beams": 1}
CLASSES = {
    "category": ("developpement", "bug", "reunion", "redaction", "analyse_donnees",
                 "administratif", "support_client", "autre"),
    "priorite": ("haute", "moyenne", "basse"),
    "bloquant": (True, False),
}
INVALIDE = "<invalide>"


def empreinte(chemin):
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()


def description_normalisee(texte):
    return " ".join(unicodedata.normalize("NFKC", texte).casefold().split())


def refuser_constante(valeur):
    raise ValueError(f"Constante hors JSON : {valeur}")


def lire_json(texte):
    def objet(paires):
        resultat = dict(paires)
        if len(resultat) != len(paires):
            raise ValueError("Clé répétée")
        return resultat

    return json.loads(texte, object_pairs_hook=objet, parse_constant=refuser_constante)


def conforme(objet):
    return (
        isinstance(objet, dict)
        and objet.keys() == CLASSES.keys()
        and all(type(objet[champ]) is type(classes[0]) and objet[champ] in classes
                for champ, classes in CLASSES.items())
    )


def examiner(reponse):
    """Exige un document JSON entier, sans texte ajouté ni correction."""
    try:
        json.loads(reponse, parse_constant=refuser_constante)
    except ValueError:
        return {"json_valide": False, "schema_conforme": False, "prediction": None}
    try:
        objet = lire_json(reponse)
    except ValueError:
        return {"json_valide": True, "schema_conforme": False, "prediction": None}
    schema_conforme = conforme(objet)
    return {
        "json_valide": True,
        "schema_conforme": schema_conforme,
        "prediction": objet if schema_conforme else None,
    }


def lire_donnees(chemin, afficher_anomalies=False):
    exemples, anomalies = [], []
    for numero, ligne in enumerate(Path(chemin).read_text(encoding="utf-8").splitlines(), 1):
        try:
            objet = lire_json(ligne)
            messages = objet["messages"]
            if (set(objet) != {"messages"} or len(messages) != 3
                or [msg["role"] for msg in messages] != ["system", "user", "assistant"]
                or any(set(msg) != {"role", "content"} or type(msg["content"]) is not str
                       or not msg["content"].strip() for msg in messages)):
                raise ValueError("Structure de conversation inattendue")
            cible = lire_json(messages[2]["content"])
            if not isinstance(cible, dict) or set(cible) != {"categorie", "priorite", "bloquant"}:
                raise ValueError("Clés source inattendues")
            cible["category"] = cible.pop("categorie")
            if not conforme(cible):
                raise ValueError("Réponse de référence hors schéma")
            systeme = messages[0]["content"]
            if "categorie (" not in systeme:
                raise ValueError("Consigne système source inattendue")
            exemples.append({
                "ligne": numero,
                "prompt": [{"role": "system", "content": systeme.replace("categorie (", "category (")},
                           messages[1]],
                "attendu": {champ: cible[champ] for champ in CLASSES},
            })
        except (ValueError, TypeError, KeyError, AttributeError) as erreur:
            anomalies.append(f"Ligne {numero} : {erreur}")
    if afficher_anomalies:
        print(Path(chemin).name, "→", anomalies or "aucune anomalie de format")
    if anomalies or not exemples:
        raise ValueError(f"Données inutilisables dans {Path(chemin).name} : {anomalies}")
    return exemples


def verifier_separation(train, validation):
    descriptions_train = [description_normalisee(ex["prompt"][1]["content"]) for ex in train]
    descriptions_val = [description_normalisee(ex["prompt"][1]["content"]) for ex in validation]
    bilan = {
        "doublons_train": len(train) - len(set(descriptions_train)),
        "doublons_val": len(validation) - len(set(descriptions_val)),
        "descriptions_communes": len(set(descriptions_train) & set(descriptions_val)),
    }
    return bilan


def charger_tokenizer(source=MODELE):
    from transformers import AutoTokenizer

    options = {"revision": REVISION} if source == MODELE else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def charger_modele(source=MODELE):
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("Activer un runtime GPU CUDA dans Colab.")
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    options = {"revision": REVISION} if source == MODELE else {"local_files_only": True}
    modele = AutoModelForCausalLM.from_pretrained(
        source, torch_dtype=precision, use_safetensors=True, **options
    ).to("cuda")
    return modele.eval()


def predire(modele, tokenizer, prompt):
    import torch
    from transformers import GenerationConfig

    texte = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    entree = tokenizer(texte, return_tensors="pt", add_special_tokens=False).to(modele.device)
    configuration = GenerationConfig(
        **GENERATION, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id
    )
    with torch.inference_mode():
        sortie = modele.generate(**entree, generation_config=configuration)
    nouveaux_tokens = sortie[0, entree["input_ids"].shape[1]:]
    return tokenizer.decode(nouveaux_tokens, skip_special_tokens=True).strip()


def evaluer(modele, tokenizer, exemples):
    predictions = []
    for exemple in exemples:
        brut = predire(modele, tokenizer, exemple["prompt"])
        controle = examiner(brut)
        predictions.append({
            "ligne": exemple["ligne"],
            "description": exemple["prompt"][1]["content"],
            "attendu": exemple["attendu"],
            "reponse_brute": brut,
            **controle,
            "exact": controle["schema_conforme"] and controle["prediction"] == exemple["attendu"],
        })
    return predictions


def classes_par_champ(predictions, champ):
    attendus = [ligne["attendu"][champ] for ligne in predictions]
    obtenus = [ligne["prediction"][champ] if ligne["schema_conforme"] else INVALIDE
               for ligne in predictions]
    return attendus, obtenus


def calculer_metriques(predictions):
    nombre = len(predictions)
    if nombre == 0:
        raise ValueError("Aucune prédiction à évaluer.")
    valeurs = {cle: sum(ligne[cle] for ligne in predictions) / nombre
               for cle in ("json_valide", "schema_conforme", "exact")}
    support = {}
    for champ, classes in CLASSES.items():
        attendus, obtenus = classes_par_champ(predictions, champ)
        valeurs[f"accuracy_{champ}"] = sum(a == p for a, p in zip(attendus, obtenus)) / nombre
        support[champ] = {str(classe): attendus.count(classe) for classe in classes}
        # Le macro-F1 fait la moyenne des classes représentées dans les références.
        f1 = []
        for classe in classes:
            nombre_attendu = attendus.count(classe)
            if nombre_attendu:
                vrais_positifs = sum(a == p == classe for a, p in zip(attendus, obtenus))
                f1.append(2 * vrais_positifs / (nombre_attendu + obtenus.count(classe)))
        valeurs[f"f1_macro_{champ}"] = sum(f1) / len(f1)
    return {"nombre": nombre, "metriques": valeurs, "support": support}


def protocole(chemin_validation, modele, tokenizer):
    import torch
    from importlib.metadata import version

    return {
        "validation_sha256": empreinte(chemin_validation),
        "modele": MODELE, "revision": REVISION,
        "code_sha256": empreinte(Path(__file__)),
        "precision": str(modele.dtype),
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "versions": {nom: version(nom) for nom in ("torch", "transformers", "peft")},
        "generation": {**GENERATION, "eos_token_id": tokenizer.eos_token_id,
                       "pad_token_id": tokenizer.pad_token_id},
    }


def ecrire_json(chemin, valeur):
    Path(chemin).write_text(json.dumps(valeur, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")


def ecrire_jsonl(chemin, lignes):
    with Path(chemin).open("w", encoding="utf-8") as fichier:
        for ligne in lignes:
            fichier.write(json.dumps(ligne, ensure_ascii=False, allow_nan=False) + "\n")


def sauvegarder_evaluation(dossier, nom, predictions, configuration):
    metriques = calculer_metriques(predictions)
    chemin_predictions = dossier / f"{nom}_predictions.jsonl"
    ecrire_jsonl(chemin_predictions, predictions)
    rapport = {**metriques, "protocole": configuration,
               "predictions_sha256": empreinte(chemin_predictions)}
    ecrire_json(dossier / f"{nom}_metrics.json", rapport)
    return rapport
