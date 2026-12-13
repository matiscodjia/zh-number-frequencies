"""Construit et exécute le notebook de rendu (analyse.ipynb, à la racine du projet).

    uv run python 05_build_notebook.py
"""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from config import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md(r"""# Fréquences des nombres 2–99 en chinois et en anglais (Wikipédia)

**Projet 2 — *Four projects on number frequencies*** (EPITA ING3, IASC)

**Question.** Pajot, Sablé-Meyer et Dehaene (2025) montrent que, dans Google Books, la fréquence des
mots-nombres 1–99 décroît à peu près comme $1/n^2$, avec en plus des effets de divisibilité (multiples de 10,
de 5, de 2, de 3 ; 24 plus fréquent que 26, 36 plus que 34), et l'interprètent comme la trace d'une
représentation *compositionnelle* des nombres. Ces régularités se retrouvent-elles :

1. dans une écriture **non alphabétique** (le chinois),
2. sur un **autre corpus** (Wikipédia, version 20231101, au lieu des livres),
3. séparément pour les nombres **écrits en toutes lettres** et **en chiffres** ?

**Plan.** 0. Reproduction d'une figure de l'article · 1. Données · 2. Repérage des expressions numériques ·
3. Résultats · 4. Robustesse · 5. Interprétation · 6. Difficultés et limites.

Le code est dans `scripts/` (01 téléchargement → 02 échantillons → 03 extraction → 04 analyses) ; ce notebook
relance l'étape 04 (≈ 15 s) et lit les sorties de `results/`. Le fichier Excel de synthèse est
`results/resume.xlsx`, les figures sont dans `results/figures/`."""),
code(r"""import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display

ROOT = Path.cwd()
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
pd.set_option("display.precision", 2)
# Relance des analyses (bootstrap B = 1000) ; l'extraction (03) n'est pas relancée ici (≈ 3 min).
r = subprocess.run([sys.executable, "04_analysis.py"], cwd=ROOT / "scripts", capture_output=True, text=True)
print("04_analysis.py :", "ok" if r.returncode == 0 else r.stderr[-2000:])
T = pd.read_csv(RES / "regressions_et_contrastes.csv")
S = pd.read_csv(RES / "parts_par_nombre.csv")

def ic(df):
    out = df.copy()
    out["valeur [IC 95 %]"] = [f"{e:.2f} [{a:.2f} ; {b:.2f}]" if pd.notna(a) else f"{e:.2f}"
                               for e, a, b in zip(df.estimation, df.ic95_bas, df.ic95_haut)]
    return out"""),

md(r"""## 0. Reproduction d'une figure de l'article (données Google Books du dépôt officiel)

Le dépôt [MaxencePajot/number_frequencies](https://github.com/MaxencePajot/number_frequencies) fournit
`data_ngram_allLangsPerMilion.csv`. On refait leur régression de l'anglais (leur figure 3) :
`log10(fréq) ~ log10(n)` puis `+ mult2 + mult3 + mult5 + mult10` (indicatrices non exclusives), sur n = 1…99."""),
code(r"""import statsmodels.api as sm
ref = pd.read_csv(ROOT / "data/reference/data_ngram_allLangsPerMilion.csv")
en = ref[ref.lang == "en"].sort_values("number")
y = en.log_freq.to_numpy()
m1 = sm.OLS(y, sm.add_constant(en[["log10"]])).fit()
m2 = sm.OLS(y, sm.add_constant(en[["log10", "mult2", "mult3", "mult5", "mult10"]])).fit()
print(f"pente seule : {m1.params['log10']:.2f} (R² = {m1.rsquared:.2f})")
print(m2.params.round(2).to_string(), f"\nR² = {m2.rsquared:.2f}")
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(en.number, y, "o", ms=3, color="#2a78d6", label="Google Books anglais (log10 fréq. par million)")
ax.plot(en.number, m1.fittedvalues, color="#9a9893", label=f"log10(n) seul, R² = {m1.rsquared:.2f}")
ax.plot(en.number, m2.fittedvalues, color="#eb6834", lw=1, label=f"+ divisibilité, R² = {m2.rsquared:.2f}")
ax.set_xlabel("n"); ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
plt.show()"""),
md(r"""On retrouve les valeurs de l'article (pente ≈ −2,1, R² ≈ 0,97 ; multiples de 10 et de 5 nettement
au-dessus de la loi de puissance). Ces données servent ensuite de **référence** : mots anglais (`en`) et,
fait utile pour nous, chiffres anglais (`en_arabic_numerals`)."""),

md(r"""## 1. Données

* **Corpus** : Wikipédia chinois et anglais, version **20231101** (`wikimedia/wikipedia`, Hugging Face).
  Le dump chinois est téléchargé en entier (1,38 M articles) ; le dump anglais (≈ 20 Go) est lu à distance :
  480 groupes de 1 000 articles tirés au hasard (477 153 articles).
* **Appariement thématique** par les liens interlangues (`langlinks`). Les tables SQL de 2023 n'étant plus
  publiées, on utilise celles d'aujourd'hui et on apparie **par identifiants de page** (stables lors d'un
  renommage) selon deux voies réunies (en→zh et zh→en) : 56 181 paires, dont 50 000 tirées.
* **Échantillons** (50 000 articles chacun, le maximum autorisé) :
  `matched_zh` / `matched_en` (mêmes sujets) et `random_zh` / `random_en` (tirage uniforme).
  Les articles appariés anglais sont plus longs (médiane 2 044 caractères contre 271 pour le chinois) : on
  compare donc des **parts** (compte de n / total des mentions 2–99), jamais des fréquences brutes.
* `data/sample_ids.csv` (versionné) permet de reconstruire exactement les échantillons."""),
code(r"""ids = pd.read_csv(ROOT / "data/sample_ids.csv")
ids.groupby("sample").size().rename("articles").to_frame()"""),

md(r"""## 2. Repérage des expressions numériques (`scripts/numparse.py`)

**Principe : on repère l'expression complète avant de filtrer 2–99.** « twenty-five », « 二十五 » et « 25 »
donnent 25 ; « one hundred and five », « 一百二十 », « 1,250 », « 2.5 », « 5 million », « 5万 » sont écartés
(ce ne sont pas des mentions de 5 ou de 2).

| | anglais | chinois |
|---|---|---|
| **mots** | suites maximales de mots-nombres (espace, tiret, « and » après hundred) analysées en valeur ; formes non canoniques (« twenty twenty », « one two ») rejetées | suites maximales de numéraux 一…九 两 十 百 千 万 亿 (texte converti en simplifié, OpenCC) ; seules les formes canoniques X, 十X, X十, X十Y ; approximations (三四, 二三十), 廿/卅 rejetées |
| **chiffres** | entiers sans séparateur interne, hors identifiants (COVID-19, F-16, A4), négatifs, décimales | idem, chiffres pleine chasse inclus |
| **ordinaux exclus** | twenty-first, 21st, fractions (two-thirds) | 第三, 二十世纪, 星期三, 初三, 路易十四, 中共十八大, fractions 四分之一 |
| **ambiguïtés propres au chinois** | — | un numéral d'**un seul caractère** n'est retenu que s'il est suivi d'un **classificateur ou d'une unité** (三个, 两次, 五岁) : sinon 四川, 统一, 一些, 九州 seraient comptés ; 十分 (« très ») exclu |
| **contexte calendaire** (marqué) | May 3, 3 June, 5 pm, o'clock | 3月, 5日, 号, 时 ; années d'ère : 民国38年, 崇祯十六年（1643年） |

**Analyse principale** : hors contextes calendaires (les jours du mois gonflent 1–31 et relèvent du calendrier,
pas du dénombrement) **et** hors articles à gabarit de recensement (voir § 4).

Les tests unitaires (`tests/test_numparse.py`) couvrent ces cas :"""),
code(r"""r = subprocess.run([sys.executable, "tests/test_numparse.py"], cwd=ROOT, capture_output=True, text=True)
print(r.stdout or r.stderr)"""),
md(r"""**Audit de précision.** Des contextes de mentions tirés au hasard (`data/contexts_audit.csv`) ont été relus
à chaque version du parseur ; chaque série d'erreurs a donné une règle (classificateurs retirés : 州 河 山 国 级
元… ; numéros de règne ; 十字 ; rangs de cour 从五位). Sur la version finale, l'annotation manuelle de 80
mentions chinoises en caractères (`results/audit_precision_zh_mots.csv`) donne :"""),
code(r"""pd.read_csv(RES / "audit_precision_zh_mots.csv").jugement.value_counts().to_frame("mentions")"""),
md(r"""Soit **≈ 94 % de mentions correctes** pour la forme la plus difficile (5 erreurs : années d'ère hors liste,
noms propres comme 九条 *Kujō*), plus ≈ 7 % d'étiquettes ou d'ordinaux implicites (卷五十四, 红十五军) —
l'équivalent des « Chapter 32 » ou « Vol. 5 » que l'anglais compte aussi. En anglais, les erreurs relevées sont
surtout des noms propres qui contiennent un nombre (« Seven Lions », « Big Ten »).

Volumes retenus (analyse principale) :"""),
code(r"""v = T[(T.mentions == "principale") & (T.stat == "r2") & T.langue.isin(["zh", "en"])]
v.pivot_table(index=["echantillon", "langue"], columns="forme", values="n_mentions").astype(int)"""),

md(r"""## 3. Résultats

### 3.1 Les parts décroissent selon une loi de puissance dans les deux langues"""),
code(r"""display(Image(FIG / "1_parts_loglog.png"))"""),
md(r"""Les courbes chinoise et anglaise sont presque superposées, avec les mêmes pics (10, 20, 30, 50…). La
**pente dépend surtout de la forme d'écriture** : en lettres, la décroissance est raide et proche de celle des
mots de Google Books ; en chiffres, elle est bien plus douce et colle à celle des chiffres de Google Books."""),
code(r"""main = ic(T[(T.mentions == "principale") & T.stat.isin(["log10", "r2"])])
tab = main.pivot_table(index=["echantillon", "forme"], columns=["stat", "langue"],
                       values="valeur [IC 95 %]", aggfunc="first")
tab"""),
code(r"""refT = pd.read_excel(RES / "resume.xlsx", sheet_name="Référence Google Books")
refT[refT.stat.isin(["log10", "r2", "mult10", "mult5", "log10(24/26)", "log10(36/34)"])] \
    .pivot_table(index="langue", columns="stat", values="estimation").round(2)"""),
md(r"""* **Pentes (modèle complet)**, articles appariés : mots −2,12 (zh) et −2,55 (en) ; chiffres −1,07 (zh) et
  −0,93 (en) ; toutes formes −1,19 (zh) et −1,13 (en). Google Books : −2,10 (mots), −1,06 (chiffres).
* Une fois les deux formes réunies, **la différence chinois − anglais est minime** : −0,06 [−0,09 ; −0,03] en
  apparié et 0,00 [−0,04 ; 0,04] en aléatoire. Les écarts zh/en n'apparaissent qu'à l'intérieur de chaque forme,
  ce qui renvoie aux conventions d'écriture (§ 3.5).
* R² de 0,92 à 0,97 : log10(n) et la divisibilité expliquent l'essentiel de la variance, comme dans l'article.

### 3.2 Effets de divisibilité"""),
code(r"""display(Image(FIG / "2_residus_divisibilite.png"))"""),
code(r"""display(Image(FIG / "3_coefficients.png"))"""),
code(r"""d = ic(T[(T.mentions == "principale") & T.stat.isin(["mult10", "mult5", "mult3", "mult2", "mult7"])])
d.pivot_table(index=["echantillon", "forme", "langue"], columns="stat", values="valeur [IC 95 %]",
              aggfunc="first")[["mult10", "mult5", "mult3", "mult2", "mult7"]]"""),
md(r"""* Les résidus de la loi de puissance forment le même « peigne » dans les deux langues : pics aux multiples
  de 10, puis de 5, creux ailleurs.
* **mult10 et mult5** sont positifs et très significatifs partout. En lettres, mult10 ≈ 0,7–0,8 (×5 environ),
  un peu au-dessus de Google Books (0,65). En chiffres, ≈ 0,25–0,28 (Google Books : 0,20).
* **mult2 et mult3** : effets faibles (0,03–0,14) mais significatifs dans presque toutes les conditions, comme
  dans l'article ; **mult7** est nul (contrôle négatif, comme dans l'article).
* Chinois et anglais ont des coefficients très proches ; en chiffres, le chinois est un peu plus « rond »
  (mult5 : +0,05 [0,03 ; 0,06] en apparié), un écart petit devant les effets eux-mêmes.

### 3.3 Contrastes à magnitude égale : 24 vs 26 et 36 vs 34"""),
code(r"""display(Image(FIG / "4_contrastes_24_26_34_36.png"))
c = ic(T[(T.mentions == "principale") & T.stat.isin(["log10(24/26)", "log10(36/34)", "log10(12/14)"])])
c.pivot_table(index=["echantillon", "forme", "langue"], columns="stat", values="valeur [IC 95 %]", aggfunc="first")"""),
md(r"""* **24 > 26**, positif et significatif en chiffres et en toutes formes : log10(24/26) ≈ 0,21–0,27 en chiffres et en
  toutes formes (24 environ 1,7 fois plus fréquent que 26), identique en chinois et en anglais
  (différence −0,01 [−0,06 ; 0,05]). C'est plus que Google Books en chiffres (0,10). En lettres, l'anglais
  apparié n'est pas significatif (0,07 [−0,04 ; 0,16], peu de mentions), l'aléatoire l'est (0,26).
* **36 > 34** : plus faible (0,04–0,13 en chiffres et toutes formes) mais positif, et en général significatif.
* **12 > 14** : robuste partout (0,17–0,55).
* En **caractères chinois**, les contrastes sont très forts (24/26 = 0,49 ; 36/34 = 0,68). Une partie vient
  d'ensembles culturels figés : 二十四节气 / 二十四史, 三十六计 / 三十六洞天, 七十二福地 / 七十二变 — 24, 36 et
  72 sont justement des nombres très divisibles. La culture amplifie ici l'effet de divisibilité au lieu de
  s'y opposer.

### 3.4 Chinois et anglais, nombre par nombre"""),
code(r"""display(Image(FIG / "5_zh_vs_en.png"))"""),
md(r"""Sur les articles appariés, les parts log des deux langues sont corrélées à r = 0,99 (chiffres, toutes
formes). Surtout, **les résidus** (une fois la magnitude retirée) le sont aussi à **r = 0,96** : la
structure fine (multiples, 24 vs 26…) est presque identique dans deux systèmes d'écriture sans rapport. En
lettres, la corrélation des résidus est un peu plus basse (0,86) : petits effectifs pour les grands nombres
et nombres culturels propres au chinois.

### 3.5 Lettres ou chiffres : une question de conventions de style"""),
code(r"""display(Image(FIG / "6_lettres_vs_chiffres.png"))"""),
md(r"""* En anglais, le *Manual of Style* de Wikipédia demande d'écrire en lettres de zéro à neuf et en chiffres à
  partir de 10 : 40 à 67 % des mentions de 2–9 sont en lettres, puis on chute sous 20 % à partir de 11.
* En chinois, la norme GB/T 15835-2011 privilégie les chiffres arabes pour les dénombrements et les mesures, et
  garde les caractères pour les expressions figées : on écrit moins souvent 2–9 en caractères (24–58 %) que
  l'anglais en lettres, mais **plus souvent les grands nombres** (pics à 50, 70, 80, 99 : 五十年, 七十岁, 九十九).
* D'où la pente en lettres plus douce en chinois (−2,12) qu'en anglais (−2,55), alors que les deux langues ont
  la même distribution une fois les formes réunies. **La forme d'écriture trie les nombres selon leur taille** :
  la pente « en lettres » mesure en partie cette convention, pas seulement la fréquence des concepts.

## 4. Robustesse"""),
code(r"""rb = ic(T[(T.echantillon == "matched") & (T.forme == "tous") & T.stat.isin(["log10", "mult10", "mult5", "log10(24/26)"])])
rb.pivot_table(index=["mentions", "langue"], columns="stat", values="valeur [IC 95 %]", aggfunc="first")"""),
md(r"""* **Dates.** En gardant les contextes calendaires (`tout`), la pente du chinois devient bien plus raide
  (−1,56 contre −1,19 en toutes formes) : 月 et 日 s'écrivent en chiffres (3月5日), ce qui gonfle 1–31. Les dates
  forment donc une source de nombres à part, qu'il faut retirer pour comparer les langues.
* **Gabarits de recensement : l'anomalie la plus instructive.** Les résidus montraient des pics inattendus à
  18, 24, 25, 44, 45, 64 et 65. Ils viennent des articles de communes américaines **générés par bot** à partir
  du recensement : « *…under the age of 18, … from 18 to 24, 25 to 44, 45 to 64, and … 65 years of age or older* »
  (et leurs traductions chinoises « 65岁及以上 »). En excluant ces articles (706 sur 50 000 en anglais apparié,
  65 en chinois), le contraste 24/26 anglais passe de 0,35 à 0,26 et l'écart zh − en sur mult10 de 0,13 à 0,04.
  **Un petit nombre de textes répétitifs peut donc imiter un « effet de divisibilité »** ; dans Google Books, de
  tels gabarits (tableaux, annuaires) existent sans doute aussi.
* **Apparié ou aléatoire** : mêmes conclusions qualitatives. Les écarts (pente des mots chinois −2,12 contre
  −1,86) reflètent les sujets : les articles chinois qui ont un équivalent anglais sont plus « internationaux »,
  les articles chinois quelconques plus souvent historiques ou littéraires, où les caractères dominent.

## 5. Interprétation

Dans l'ensemble, le patron de l'article se retrouve bien sur Wikipédia, en chinois comme en anglais, avec
une nuance importante sur la pente.

La fréquence des nombres 2–99 suit une loi de puissance dans les deux langues (R² ≈ 0,95), mais l'exposant
dépend de la forme d'écriture : il est proche de 2 pour les nombres écrits en mots, proche de 1 pour les
chiffres, et vaut environ 1,15–1,2 quand on réunit tout. Le « 1/n² » de l'article porte sur des mots-nombres ;
sur Wikipédia, où 65 à 73 % des mentions sont en chiffres, la décroissance est donc logiquement plus douce. La
référence Google Books en chiffres va d'ailleurs dans le même sens (−1,06).

Les effets de divisibilité sont, eux, très proches de ceux de l'article : les multiples de 10 et de 5 sont
nettement surreprésentés, ceux de 2 et de 3 un peu moins, et on ne voit rien pour 7. À magnitude presque égale,
24 l'emporte sur 26, 36 sur 34 et 12 sur 14. On retrouve donc ces effets dans une langue sans lien avec
l'anglais et dans une écriture non alphabétique.

Le résultat qui nous a le plus surpris est la proximité entre les deux langues une fois les formes réunies :
les pentes diffèrent de 0,06 et les résidus sont corrélés à 0,96. Or les noms de nombres chinois sont
complètement réguliers (十一 se lit « dix-un »), alors que l'anglais a des formes lexicalisées comme eleven,
twelve ou twenty. La morphologie des mots ne semble donc pas peser sur ces fréquences, ce qui va dans le sens
de l'article : ce qui compte serait plutôt la façon dont les concepts se construisent (1, +, ×) et ce qu'on en
fait (arrondir, compter par dizaines, grouper).

Les différences entre les deux langues tiennent surtout à la notation. Les conventions de style sont opposées
pour 2–9, que l'anglais écrit volontiers en lettres, et pour les grands nombres ronds, que le chinois écrit
plus souvent en caractères. En caractères, le chinois fait aussi ressortir quelques nombres à valeur
culturelle (24, 36, 72, 99). Ces nombres sont aussi très divisibles : on pourrait imaginer que la culture
retient de préférence des nombres faciles à construire, mais nos données ne permettent pas de le vérifier.
Enfin, les arrondis sont un peu plus marqués en chinois (multiples de 5 et de 10 légèrement plus fréquents
en chiffres).

## 6. Difficultés rencontrées et limites

* **Segmentation du chinois** : sans espaces, un numéral peut faire partie d'un mot (四川, 统一, 十分, 九州,
  三元宫). La règle « classificateur obligatoire pour un numéral d'un caractère » est linguistiquement fondée,
  mais elle a dû être affinée par plusieurs passes d'audit. Il reste ≈ 6 % d'erreurs et ≈ 7 % d'emplois
  d'étiquette.
* **Ordinaux implicites** : le chinois marque souvent l'ordinal sans 第 (十八大, 二十六师, 五届, années d'ère) ;
  une liste d'ères ne peut pas être exhaustive.
* **Écritures traditionnelle et simplifiée** mélangées dans Wikipédia chinois → conversion OpenCC.
* **Données** : les tables `langlinks` de 2023 ne sont plus publiées ; on a apparié par identifiants de page
  avec les tables actuelles. Le dump anglais (20 Go) a été échantillonné en grappes (groupes de 1 000
  articles), d'où un échantillon « aléatoire » anglais en grappes.
* **Texte généré** (recensements, tableaux sportifs, listes d'astéroïdes avec dates) : Wikipédia n'est pas un
  corpus « naturel » homogène, il faut chercher ces gabarits dans les résidus.
* **Statistique** : comptes lissés (+0,5) pour les rares zéros (grands nombres en lettres). Les IC bootstrap
  par percentiles sont un peu décentrés quand les effectifs sont petits (formes en lettres), car le lissage
  biaise légèrement le log : les écarts sur les mots doivent être lus avec prudence.

**Pistes** : remplacer les indicatrices par la longueur de description minimale (MDL) du modèle 1, +, × de
l'article ; ajouter le japonais (mêmes caractères, autres conventions) ; étendre au-delà de 99, où le chinois
groupe par 10⁴ (万) et l'anglais par 10³."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT)}})
nbf.write(nb, ROOT / "analyse.ipynb")
print("ok", ROOT / "analyse.ipynb")
