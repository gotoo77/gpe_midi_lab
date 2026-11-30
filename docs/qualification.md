# Qualification MIDI-P0.2

Laboratoire local de qualification de Basic Pitch ONNX CPU. Aucun seuil de
qualité musicale n'est posé a posteriori ; les scores faibles restent des
résultats. Le succès technique signifie que génération, inférence, sérialisation
et évaluation fonctionnent selon ce protocole. Il ne démontre aucune aptitude
générale à transcrire de la musique réelle.

## État initial et reproduction

Préflight du 30 novembre 2026 : `gotoo77/gpe_midi_lab`, `main`, `1a78de5`.
Les fichiers `.python-version`, `pyproject.toml`, `uv.lock`, le smoke test et
`artifacts/basic_pitch_smoke/` préexistaient sans commit. Inspection de tous ces
fichiers et du lockfile, vérifications uv réussies. Le script P0.1 et tous ses
artefacts initiaux sont conservés octet pour octet. README initial étendu.

Python 3.11.15 ; Basic Pitch 0.4.0 ; NumPy 1.26.4 ; setuptools 80.9.0 ;
ONNX Runtime 1.32.0. Les versions complètes des distributions installées, le CPU,
l'affinité, les variables de threads et les empreintes des sources/contraintes
sont consignés dans chaque rapport de qualification et de benchmark.
Les dépendances transitives `pretty_midi`, `soundfile` et ONNX Runtime sont déjà
dans le lockfile ; aucune dépendance n'a été ajoutée.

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

Les cibles utilisent `.venv/bin/python` et masquent les GPU avec
`CUDA_VISIBLE_DEVICES=-1`. Le modèle empaqueté est explicitement
`basic_pitch/saved_models/icassp_2022/nmp.onnx` :

```text
SHA256 2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec
```

La campagne vérifie ce hash, `Model.MODEL_TYPES.ONNX`, le type
`onnxruntime.InferenceSession` et la liste exacte `["CPUExecutionProvider"]`.
Le constructeur Basic Pitch est réutilisé sans modification ; il teste les
formats disponibles avant ONNX. Un seul objet modèle est chargé dans le processus
de campagne, puis utilisé pour tous les cas. Le benchmark charge son propre objet
une seule fois. Aucune session CUDA, aucun téléchargement de modèle.

Les appels à `predict` ne passent que le chemin audio et le modèle :
`onset_threshold=0.5`, `frame_threshold=0.3`, `minimum_note_length=127.7` ms,
fréquences min/max `None`, `multiple_pitch_bends=False`, `melodia_trick=True`,
`debug_file=None`, `midi_tempo=120`. La signature réellement installée est
enregistrée dans `metadata.predict_defaults`. Aucun réglage sur ce corpus.

## Corpus original déterministe

Dix WAV mono, 22050 Hz, PCM16, **8 secondes chacun**. Les partitions sont définies
explicitement dans `generate_corpus.py`, sans tirage aléatoire ni échantillon
externe. Chaque cas possède un MIDI de référence et un JSON qui donne chaque
hauteur MIDI, début, fin, amplitude relative, vélocité et timbre. Le manifeste
donne les paramètres de synthèse et les SHA256 des 30 fichiers.

| Cas | Partition : hauteurs MIDI | Débuts / durée de note (s) | Intensité relative / timbre |
|---|---|---|---|
| S01 | 62,65,69,67,64,71,68,74 | 0,3 + 0,8i / 0,55 | 0,8 / mellow |
| S02 | (60,64,67), (62,65,69), (57,60,64), (63,67,70) | 0,3 + 1,8i / 1,25 | 0,8 / mellow ; majeur, mineur, mineur, majeur |
| S03 | [60,64,67,71,74,67] répété quatre fois | 0,4 + 0,19i / 0,145 | 0,8 / mellow |
| S04 | 67 répété douze fois | 0,3 + 0,48i / 0,28 | 0,8 / mellow |
| S05 | 48,55,60,64,67,72 | 0,3 + 1,1i / 0,75 | 0,8 / rich |
| S06 | 60,60,64,64,67,67,72,72 | 0,3 + 0,8i / 0,55 | 1,0 puis 0,14 alternativement / mellow |
| S07 | accompagnement (48,55,60), (50,57,62), (45,52,57), (51,58,63) ; mélodie 74,77,76,81,79,75,78,83 | accompagnement 0,3 + 1,8i / 1,4 ; mélodie 0,45 + 0,8i / 0,5 | accompagnement 0,85 ; mélodie 0,16 / mellow |
| S08 | 28,31,35,40,43,47 | 0,3 + 1,1i / 0,8 | 0,8 / mellow |
| S09 | 88,91,95,100,103,106 | 0,3 + 1,1i / 0,8 | 0,8 / mellow |
| S10 | aucune | silence 8 s | zéro |

`i` commence à zéro. Les temps effectifs sont arrondis à l'échantillon le plus
proche et inscrits dans les JSON ; aucune tolérance n'est calculée depuis des
temps idéalisés différents. MIDI à 120 BPM, résolution 22050 ticks par noire,
pour représenter la grille audio (deux ticks par échantillon). Relecture MIDI
contrôlée, hauteurs/vélocités identiques et temps à un échantillon près.
La vélocité MIDI vaut `max(1, round(amplitude * 100))`, simple encodage indicatif,
sans prétendre modéliser la réponse dynamique d'un instrument.

Synthèse : fréquence `440 * 2**((pitch-69)/12)`, phase initiale zéro, somme de
sinusoïdes. Coefficients des harmoniques successives :

- `mellow` : `[1, 0.22, 0.09, 0.04]` ;
- `rich` : `[1, 0.8, 0.65, 0.5, 0.35, 0.25, 0.2, 0.15]`.

Les harmoniques à Nyquist ou au-delà sont omises, notamment dans S09. Enveloppe
linéaire : `min(t/0.015, 1) * clip((durée-t)/0.040, 0, 1)` ; attaque 15 ms,
relâchement pendant les 40 dernières ms, aucune queue après la fin annotée.
Toutes les voix sont sommées avec **gain maître fixe 0,18** multiplié par
l'amplitude de chaque note. Aucune normalisation par fichier, aucune division
par le pic, y compris sur le silence. Le générateur refuse un signal non fini ou
un pic flottant supérieur ou égal à 1 ; le JSON donne aussi pic PCM et RMS.
Pic PCM maximal observé : 0,477142 (S07). S10 : pic et RMS nuls.

Deux générations indépendantes ont donné **31 fichiers identiques octet pour
octet**, manifeste compris, dans cet environnement. `make corpus` compare un
nouveau rendu à l'existant ; une divergence arrête le script en préservant les
références. Cette détermination n'est pas une garantie interplateforme pour les
fonctions trigonométriques ou les futures versions des bibliothèques.

Limites : sons stationnaires additifs, mêmes enveloppes, pas de bruit, réverbération,
inharmonicité, articulations acoustiques ou expressivité. L'équilibre amplitude /
vélocité ne représente pas un piano réel. Corpus petit et construit pour mettre
en évidence des modes d'échec, pas pour estimer une distribution musicale.

## Évaluation

Entrées JSON : `start`, `end` en secondes, `pitch` entier MIDI entre 0 et 127.
Début non négatif, fin strictement postérieure ; les nombres non finis,
booléens employés comme nombres et enregistrements invalides sont rejetés.
Amplitude facultative dans [0,1], vélocité facultative entière dans [1,127].
Les champs optionnels doivent aussi être sérialisables en JSON fini.
Une somme d'erreurs impossible à représenter comme nombre JSON flottant fini
est explicitement rejetée ; l'optimisation des paires reste en rationnels exacts.

Une arête de correspondance requiert une **hauteur exacte** et une erreur
absolue de début **inférieure ou égale à 0,050 s**. Calcul des distances depuis
les représentations décimales des valeurs JSON (`Fraction(str(x))`, rationnels
exacts sans arrondi intermédiaire) : `1.05 - 1`
appartient bien à la frontière ; aucune marge numérique supplémentaire.

Les notes sont triées canoniquement par hauteur, début, fin puis contenu JSON.
Par hauteur, une programmation dynamique sur les préfixes triés minimise
lexicographiquement `(-nombre de paires, somme des erreurs de début, paires)`.
Ce n'est pas un appariement glouton. Justification : deux arêtes croisées entre
débuts triés peuvent être décroisées sans perdre leur validité sous la tolérance
et sans augmenter la somme des distances absolues. Il existe donc un optimum
sans croisement, couvert par la programmation dynamique. Les égalités restantes
sont départagées par les paires d'indices canoniques ; doublons identiques
indiscernables. Le rapport fournit les tableaux canoniques et leurs indices.
Le stockage de chemins de départage est adapté à ce petit laboratoire, sans
prétention de passer à des partitions arbitrairement grandes.

`TP` = paires, `FP` = prédictions non appariées, `FN` = références non appariées.
`P=TP/(TP+FP)`, `R=TP/(TP+FN)`, `F1=2TP/(2TP+FP+FN)`.
Deux ensembles vides : P/R/F1 = 1. Sinon un dénominateur nul donne 0.
Les faux positifs sur le silence restent comptés dans les scores micro.

Sur les seules notes appariées : moyennes des erreurs absolues de début, de fin
et de durée (`end-start`). Sans paire, ces trois moyennes valent JSON `null`.
La fin et la durée ne participent **pas** à l'appariement ni au F1. Les rapports
gardent les sommes d'erreurs pour calculer les moyennes agrégées en pondérant
par TP. Les scores micro proviennent des comptes totaux, jamais de la moyenne
des scores des cas.

Les tests couvrent silence, faux positif silencieux dans les comptes micro,
aucune correspondance, doublons, tolérance inclusive, valeur immédiatement
au-delà, contre-exemple glouton, coût minimal, départage, permutations, erreurs
temporelles et entrées invalides. Un oracle exhaustif vérifie les cardinalités
et coûts sur 160 petits graphes reproductibles. Les tests runtime couvrent
les scalaires NumPy du MIDI, les prédictions vides, les tenseurs non finis,
les fins MIDI incohérentes et la provenance périmée du smoke. Deux tests
supplémentaires couvrent les ordres de grandeur extrêmes et le débordement
des sommes : **17 tests** au total, framework `unittest` standard.

## Artefacts et mesures

`artifacts/` est ignoré par Git, pas supprimé. Les dossiers d'exécution portent
un horodatage UTC et un suffixe unique. Aucun rapport précédent n'est remplacé.
Le smoke P0.1, inchangé, tourne avec un nouveau répertoire courant, ce qui isole
ses chemins relatifs ; son log complet et ses sorties sont conservés.

Chaque qualification écrit `Sxx.predicted.mid`, `Sxx.events.json`,
`Sxx.metrics.json` et `report.json`. Les tenseurs et événements sont vérifiés
finis ; chaque MIDI est relu et confronté aux événements (hauteurs, débuts,
fins et comptes ; tolérance MIDI de 5 ms, indépendante des 50 ms d'évaluation).
Une prédiction vide
est acceptée. Les rapports incluent modèle, versions, configuration, empreintes
des références, événements et MIDI, temps par cas et métriques agrégées.

Le chargement chronométré couvre le constructeur `Model`, après import Python et
vérification du hash. Le premier passage est le premier `predict` de ce
processus, avec ses éventuelles initialisations/JIT. Les passages suivants sont
à chaud dans le même processus ; ni cache disque système ni température CPU
ne sont contrôlés. Le chronométrage `predict` inclut lecture audio, préparation,
inférence et post-traitement, et exclut contrôles de sortie et écritures de
rapports/MIDI. Les cas de qualification diffèrent, leurs temps chauds ne sont
donc pas une série de répétitions d'un même signal.

Le benchmark répète **six fois le même WAV de smoke de 8 s**, premier passage
séparé des cinq suivants. Il fournit médiane/min/max à chaud, facteur temps réel
`secondes / durée audio` et six empreintes SHA256 des événements canoniques,
incluant les pitch bends. Les empreintes doivent être identiques dans une série ;
le hash du script smoke, celui de son rapport et la cohérence de sa vérité
terrain sont vérifiés avant réutilisation. Leur provenance est conservée dans
le rapport du benchmark. Si ces contrôles échouent, le script arrête la mesure
et indique de relancer `make smoke`.
Elles ne sont pas directement comparables aux anciens hashes P0.1 dont
l'encodage n'était pas documenté par un script conservé.

Aucune mémoire propre au modèle n'est estimée. Le `process_peak_rss_mib` hérité
du smoke décrit le pic RSS **du processus complet**, incluant les bibliothèques
importées, TensorFlow et les buffers ; ce n'est pas la mémoire du modèle ONNX.

## Résultats observés

Mesures finales du 30 novembre 2026, Intel Core i7-4790K @ 4 GHz, Linux/WSL2,
versions ci-dessus. Qualification :
[`qualify-20261130T085042.351182Z-bekzshth/report.json`](evidence/midi-p02/qualify-20261130T085042.351182Z-bekzshth/report.json).
Les temps ne sont pas des garanties ; activité de l'hôte et caches non maîtrisés.

Erreurs absolues moyennes en **ms**, temps `predict` en **ms**.

| Cas | TP | FP | FN | P | R | F1 | Attaque | Fin | Durée | Temps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S01 | 8 | 1 | 0 | 0,8889 | 1 | 0,9412 | 4,335 | 39,390 | 36,791 | 1181,395 (premier) |
| S02 | 12 | 7 | 0 | 0,6316 | 1 | 0,7742 | 5,366 | 28,245 | 22,879 | 122,781 |
| S03 | 24 | 0 | 0 | 1 | 1 | 1 | 5,681 | 30,965 | 32,647 | 139,397 |
| S04 | 12 | 6 | 0 | 0,6667 | 1 | 0,8000 | 5,583 | 38,097 | 34,651 | 110,927 |
| S05 | 6 | 11 | 0 | 0,3529 | 1 | 0,5217 | 7,899 | 54,511 | 53,673 | 114,937 |
| S06 | 8 | 1 | 0 | 0,8889 | 1 | 0,9412 | 8,742 | 29,231 | 30,986 | 117,434 |
| S07 | 20 | 8 | 0 | 0,7143 | 1 | 0,8333 | 5,771 | 35,820 | 37,979 | 136,821 |
| S08 | 6 | 10 | 0 | 0,3750 | 1 | 0,5455 | 20,447 | 160,113 | 156,735 | 115,663 |
| S09 | 6 | 3 | 0 | 0,6667 | 1 | 0,8000 | 5,676 | 27,723 | 30,755 | 157,401 |
| S10 | 0 | 0 | 0 | 1 | 1 | 1 | null | null | null | 113,009 |
| **Micro** | **102** | **47** | **0** | **0,6846** | **1** | **0,8127** | **6,783** | **41,752** | **41,399** | — |

Chargement modèle campagne : **24,671 ms**, séparé du premier `predict`
(**1181,395 ms**). Les neuf cas suivants : **110,927 à 157,401 ms** chacun.

Benchmark :
[`benchmark-20261130T085049.279913Z-whvqoir_/report.json`](evidence/midi-p02/benchmark-20261130T085049.279913Z-whvqoir_/report.json).
Chargement : **22,742 ms**. Premier passage : **1158,623 ms**. Cinq passages à
chaud : **126,851 ; 135,103 ; 115,696 ; 108,726 ; 124,364 ms**.
Médiane **124,364 ms**, min **108,726 ms**, max **135,103 ms** ; RTF médian
**0,015546** (8 s d'audio). Les six empreintes d'événements sont identiques.

Le nouveau smoke conserve **9 notes attendues, 14 prédites, TP=9, FP=5, FN=0**.
Ses métriques sont dans
[`smoke-20261130T085031.184907Z-3copfdfi/metrics.json`](evidence/midi-p02/smoke-20261130T085031.184907Z-3copfdfi/metrics.json).
Les anciens rapports P0.1 restent disponibles : médiane chaude **113,171 ms**,
six empreintes identiques, et ancien premier smoke à **15,871 s**. Ce dernier
ne doit pas être confondu avec un coût ONNX pur : initialisations et caches
diffèrent. Ni cette mesure ni la nouvelle médiane ne deviennent des seuils.

### Interprétation et anomalies

Le rappel est de 100 % sur **ces 102 notes synthétiques** à 50 ms. La précision
est limitée par les 47 notes supplémentaires, notamment S05 (11 FP pour 6 TP),
S08 (10 FP pour 6 TP), S07 et S02. Le grave S08 présente aussi une erreur
moyenne de fin de 160 ms. Un F1 d'attaque parfait, comme S03, ne prouve pas que
les durées ou le rendu musical sont fidèles. S10 n'a pas de faux positif ici ;
le calcul les compterait s'il en avait. Aucun filtre harmonique ni ajustement
de seuil n'a été appliqué.

Basic Pitch importe opportunément TensorFlow et affiche des messages CUDA /
cuDNN / cuFFT, ainsi que des avertissements de backends optionnels manquants.
La session réellement utilisée reste ONNX CPU seulement, contrôlée à l'exécution.
`pkg_resources` est déprécié ; la contrainte setuptools existante est conservée.
ONNX Runtime peut avertir que son identifiant de télémétrie ne peut pas être
persisté dans le bac à sable ; cet avertissement n'empêche pas l'inférence CPU.

Un premier lancement de qualification a échoué parce que le nouveau validateur
JSON recevait directement des entiers NumPy du MIDI. Correction à la frontière
runtime, test reproduisant l'échec puis passant ; le contrat JSON reste strict.
La revue a ensuite fait ajouter les contrôles de fin MIDI et de provenance du
smoke, ainsi que l'arithmétique rationnelle exacte et le rejet des sommes non
représentables. Quatre tests de régression ont été vus échouer avant correction.
La campagne finale a été rejouée après ces changements ; sorties antérieures
préservées. Aucun échec requis restant.

### Validation et périmètre final

| Commande / contrôle | Résultat |
|---|---|
| `uv lock --check` | PASS |
| `uv sync --locked` | PASS |
| `uv pip check` | PASS |
| `make check` | PASS — 17 tests, compilation Python |
| `make smoke` | PASS — script P0.1 intact, nouveau dossier |
| `make corpus` | PASS — 10 cas, 31 fichiers |
| `make qualify` | PASS — 10 MIDI relus, sorties finies et rapports cohérents |
| `make benchmark` | PASS — six passages, empreintes identiques |
| Génération indépendante et corpus divergent préservé | PASS |
| Recalcul des métriques, agrégats et vérification des hashes | PASS |
| Empreintes des neuf fichiers initiaux inspectés | PASS — inchangées |
| `git diff --check` et contrôle d'espaces des nouvelles sources | PASS |
| Clippy | NOT RUN — dépôt Python, aucun `Cargo.toml` ni code Rust |
| CI distante | NOT RUN — aucune CI préexistante, ni publication demandée |

Fichiers créés : `.gitignore`, `Makefile`, les quatre scripts demandés,
`experiments/basic_pitch/lab.py` (fonctions runtime communes),
`tests/test_evaluate.py`, `tests/test_lab.py`, ce document et
`docs/superpowers/plans/2026-11-30-midi-p02.md`. Seul fichier suivi modifié :
`README.md`. `.python-version`, `pyproject.toml`, `uv.lock`, le smoke test et les
artefacts initiaux restent inchangés ; leurs fichiers sources sont toujours
non suivis comme au préflight. `.venv/`, caches Python et `artifacts/` sont ignorés.
Branche `main`, HEAD `1a78de5`, aucun commit ni push, aucune modification de GPE
Audio Lab ou d'un autre dépôt.

**Verdict technique : PASS. Qualité musicale : descriptive et limitée à ce
corpus, avec faux positifs significatifs ; aucune qualification générale ni
décision produit. Arrêt après MIDI-P0.2.**
