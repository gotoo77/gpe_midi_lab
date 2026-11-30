# gpe_midi_lab
Experimental audio-to-MIDI transcription and musical intelligence laboratory.

## MIDI-P0.2 — laboratoire de qualification

Qualification reproductible de **Basic Pitch 0.4.0, ONNX CPU exclusivement**.
Ce dépôt contient des expériences, pas un produit de transcription.

Depuis la racine du dépôt, avec `uv` installé :

```sh
uv lock --check
uv sync --locked
uv pip check
make check
make smoke
make corpus
make qualify
make benchmark
git diff --check
```

`.python-version` sélectionne Python 3.11.15. Le lockfile conserve notamment
NumPy 1.26.4 (compatibilité ABI TensorFlow) et setuptools 80.9.0
(`pkg_resources` encore utilisé par une dépendance). Aucune nouvelle dépendance
n'a été ajoutée pour MIDI-P0.2 ; les scripts réutilisent les bibliothèques du lockfile.
Ne pas mettre à jour ces contraintes pour faire disparaître des avertissements.

- `make check` : tests `unittest` et compilation des scripts, sans inférence.
- `make smoke` : smoke test P0.1 intact, lancé dans un nouveau répertoire.
- `make corpus` : dix références WAV/MIDI/JSON déterministes.
- `make qualify` : génération/vérification du corpus, un modèle chargé une fois,
  dix inférences aux paramètres par défaut, métriques par cas et micro-agrégées.
- `make benchmark` : six passages sur le WAV du dernier smoke complet, ou
  génération d'un smoke si nécessaire ; premier passage et cinq passages à chaud séparés.

Les références sont dans `artifacts/midi_p02/corpus/`. Chaque exécution crée un
nouveau dossier `smoke-*`, `qualify-*` ou `benchmark-*` sous `artifacts/midi_p02/`.
Les anciens résultats `artifacts/basic_pitch_smoke/` restent préservés.
Un corpus existant différent provoque un arrêt sans écrasement.
Les artefacts et l'environnement sont exclus de Git ; les sources restent visibles.

Voir [docs/qualification.md](docs/qualification.md) pour le protocole, les scores,
les temps observés, les conventions de métriques et leurs limites.
