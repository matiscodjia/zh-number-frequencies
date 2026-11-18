# Fréquences des expressions numériques en chinois et en anglais

Projet 2 du devoir *Four projects on number frequencies* (EPITA ING3, IASC).

Question : les régularités observées par Pajot, Sablé-Meyer et Dehaene (2025) sur
les mots-nombres 1–99 dans Google Books (décroissance ~1/n², effets de divisibilité)
se retrouvent-elles dans une écriture non alphabétique (chinois), sur un autre
corpus (Wikipédia, version 20231101), et séparément pour les nombres écrits en
toutes lettres et en chiffres ?

## Données

* Wikipédia chinois et anglais, version **20231101** (`wikimedia/wikipedia` sur Hugging Face).
* Appariement thématique par identifiants de page, via les liens interlangues de zhwiki et enwiki (tables `langlinks`) et la table `page` de zhwiki.
* Échantillons de 50 000 articles par langue : appariés (mêmes sujets) et aléatoires.

## Reproduire

```bash
uv sync
cd scripts
uv run python 01_download.py      # dump zh (~1,7 Go) + tables SQL langlinks/page (~1,2 Go)
uv run python 02_build_sample.py  # échantillons -> data/sample/, identifiants -> data/sample_ids.csv
uv run python 03_extract.py       # mentions 2–99 -> data/mentions/, data/counts.csv (≈ 3 min)
uv run python 04_analysis.py      # régressions, bootstrap, figures, Excel -> results/ (≈ 15 s)
uv run python 05_build_notebook.py  # construit et exécute analyse.ipynb
cd .. && uv run python tests/test_numparse.py   # tests du repérage des nombres
```

## Rendu

* **`analyse.ipynb`** : notebook compilé (méthode, résultats, interprétation, difficultés).
* **`results/resume.xlsx`** : synthèse (parts par nombre, régressions et contrastes avec IC 95 %, référence
  Google Books, corrélations zh–en, part des mentions en lettres).
* **`results/figures/`** : figures principales.
* `scripts/numparse.py` : repérage des expressions numériques complètes (anglais et chinois, mots et chiffres).

## Résultats en bref

* Loi de puissance dans les deux langues (R² ≈ 0,95) ; pente ≈ −2 en lettres, ≈ −1 en chiffres, ≈ −1,2
  toutes formes. Mêmes valeurs que Google Books selon la forme.
* Effets de divisibilité (multiples de 10 et 5, plus faiblement 2 et 3 ; pas de 7) ; 24 > 26, 36 > 34.
* Chinois et anglais presque identiques une fois les formes réunies (résidus corrélés à r = 0,96) ; les
  différences tiennent aux conventions d'écriture (lettres ou chiffres) et à quelques nombres culturels.
* Artefact repéré : les gabarits de recensement générés par bot gonflent 18, 24, 25, 44, 45, 64 et 65.

Les textes ne sont pas versionnés (taille) ; `data/sample_ids.csv` permet de
reconstruire exactement les échantillons.
