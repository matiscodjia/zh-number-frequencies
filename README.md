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
```

Les textes ne sont pas versionnés (taille) ; `data/sample_ids.csv` permet de
reconstruire exactement les échantillons.
