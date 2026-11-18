"""Analyses : parts de chaque nombre, pentes, effets de divisibilité, contrastes.

Modèle (repris de Pajot, Sablé-Meyer & Dehaene, 2025, dépôt officiel) :
    log10(part) ~ log10(n) + mult10 + mult5 + mult3 + mult2 + mult7
avec des indicatrices non exclusives (20 est à la fois mult2, mult5 et mult10).
Ici n = 2…99 et part = compte(n) / total des mentions 2–99 retenues (en %) ;
on lisse par +0,5 pour éviter log(0) (quelques grands nombres écrits en lettres).

Intervalles de confiance : bootstrap par article (poids de Poisson, B = 1000). Pour
les échantillons appariés, les deux articles d'une paire reçoivent le même poids,
ce qui donne des IC valides pour la différence zh − en.

Entrées : data/mentions/*.parquet, data/sample/matched_*.parquet (paires),
          data/reference/data_ngram_allLangsPerMilion.csv (Google Books, dépôt officiel).
Sorties : results/*.csv, results/resume.xlsx, results/figures/*.png
"""
from itertools import product

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA, ROOT, SAMPLE, SEED

matplotlib.use("Agg")
RES = ROOT / "results"
FIG = RES / "figures"
NS = np.arange(2, 100)
B = 1000
MAIN = "principale"   # hors dates et sans gabarits de recensement
SMOOTH = 0.5
PREDICTORS = ["log10", "mult10", "mult5", "mult3", "mult2", "mult7"]
CONTRASTS = [(24, 26), (36, 34), (12, 14), (60, 70), (48, 46)]
FORMS = {"mots": ["mots"], "chiffres": ["chiffres"], "tous": ["mots", "chiffres"]}
COLORS = {"zh": "#2a78d6", "en": "#eb6834", "ref": "#52514e", "ref2": "#9a9893"}
LANG_FR = {"zh": "chinois", "en": "anglais"}


def design(ns: np.ndarray) -> np.ndarray:
    cols = [np.ones(len(ns)), np.log10(ns)] + [(ns % k == 0).astype(float) for k in (10, 5, 3, 2, 7)]
    return np.column_stack(cols)


X = design(NS)
XtX_inv_Xt = np.linalg.solve(X.T @ X, X.T)          # MCO vectorisée sur toutes les répliques
X_SLOPE = np.column_stack([np.ones(len(NS)), np.log10(NS)])
XS_inv = np.linalg.solve(X_SLOPE.T @ X_SLOPE, X_SLOPE.T)


def log_share(counts: np.ndarray) -> np.ndarray:
    """counts : (..., 98) → log10 de la part en %, lissée."""
    c = counts + SMOOTH
    return np.log10(100 * c / c.sum(axis=-1, keepdims=True))


def fit(counts: np.ndarray) -> dict[str, np.ndarray]:
    """Coefficients (modèle complet et pente seule), R², contrastes pour (…, 98) comptes."""
    y = log_share(counts)
    beta = y @ XtX_inv_Xt.T
    slope = (y @ XS_inv.T)[..., 1]
    resid = y - beta @ X.T
    r2 = 1 - resid.var(axis=-1) / y.var(axis=-1)
    out = {"pente_seule": slope, "r2": r2}
    out |= {p: beta[..., i + 1] for i, p in enumerate(PREDICTORS)}
    for a, b in CONTRASTS:
        out[f"log10({a}/{b})"] = y[..., a - 2] - y[..., b - 2]
    return out


# --------------------------------------------------------------------------- données
# Gabarits de recensement (articles de communes générés par bot, puis traduits) :
# « under the age of 18 … from 18 to 24, 25 to 44, 45 to 64, and 65 years of age or older »
CENSUS_RE = {"en": r"years of age or older|under the age of 18 living|who were 65 years|age 18 and over",
             "zh": r"65岁及以上|65歲及以上|18岁以下|18歲以下|岁及以上的独居"}


def census_articles(sample: str, lang: str) -> set:
    t = pd.read_parquet(SAMPLE / f"{sample}_{lang}.parquet", columns=["id", "text"])
    return set(t.loc[t["text"].str.contains(CENSUS_RE[lang], regex=True), "id"])


def load_matrices(cal_mode: str) -> dict:
    """Matrices article × n pour chaque (échantillon, langue, forme).

    cal_mode = "principale" (hors dates et sans les articles à gabarit de recensement),
    "hors_dates" (hors dates seulement) ou "tout" (toutes mentions).
    Renvoie {(sample, lang, form): (article_keys, matrix)}.
    """
    pairs = {lang: pd.read_parquet(SAMPLE / f"matched_{lang}.parquet", columns=["id", "pair_id"])
             .set_index("id")["pair_id"] for lang in ("zh", "en")}
    out = {}
    for sample, lang in product(("matched", "random"), ("zh", "en")):
        m = pd.read_parquet(DATA / "mentions" / f"{sample}_{lang}.parquet")
        if cal_mode in ("principale", "hors_dates"):
            m = m[~m["cal"]]
        if cal_mode == "principale":
            census = census_articles(sample, lang)
            print(f"{sample}_{lang} : {len(census):,} articles à gabarit de recensement exclus")
            m = m[~m["article"].isin(census)]
        # clé d'article : identifiant de paire (apparié) ou de page (aléatoire)
        m["key"] = m["article"].map(pairs[lang]) if sample == "matched" else m["article"]
        for form, forms in FORMS.items():
            sub = m[m["form"].isin(forms)]
            mat = (sub.pivot_table(index="key", columns="n", values="count", aggfunc="sum", fill_value=0)
                   .reindex(columns=NS, fill_value=0))
            out[(sample, lang, form)] = (mat.index.to_numpy(), mat.to_numpy(dtype=float))
    return out


def bootstrap(mats: dict, rng: np.random.Generator) -> dict:
    """Répliques bootstrap ; poids partagés entre langues pour les paires appariées."""
    keys_all = {}
    for (sample, lang, form), (keys, _) in mats.items():
        keys_all.setdefault(sample, set()).update(keys)
    weights = {}
    for sample, keys in keys_all.items():
        keys = np.array(sorted(keys))
        if sample == "matched":
            w = rng.poisson(1.0, size=(B, len(keys))).astype(float)
            weights[(sample, "zh")] = weights[(sample, "en")] = (keys, w)
        else:  # échantillons aléatoires indépendants : poids propres à chaque langue
            for lang in ("zh", "en"):
                weights[(sample, lang)] = (keys, rng.poisson(1.0, size=(B, len(keys))).astype(float))
    reps = {}
    for (sample, lang, form), (keys, mat) in mats.items():
        all_keys, w = weights[(sample, lang)]
        idx = np.searchsorted(all_keys, keys)
        reps[(sample, lang, form)] = fit(w[:, idx] @ mat)
    return reps


def reference() -> pd.DataFrame:
    """Google Books (Pajot et al.) : comptes par million, n = 2…99, anglais mots/chiffres."""
    ref = pd.read_csv(DATA / "reference" / "data_ngram_allLangsPerMilion.csv")
    ref = ref[ref["number"].between(2, 99)]
    rows = {}
    for lang, label in [("en", "Google Books anglais (mots)"),
                        ("en_arabic_numerals", "Google Books anglais (chiffres)")]:
        f = 10 ** ref[ref["lang"] == lang].set_index("number")["log_freq"].reindex(NS)  # log_freq : variable régressée dans l'article
        rows[label] = f.to_numpy()
    return pd.DataFrame(rows, index=NS)


# --------------------------------------------------------------------------- tableaux
def summarise(mats: dict, reps: dict, cal_mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    shares = {}
    for (sample, lang, form), (keys, mat) in mats.items():
        counts = mat.sum(axis=0)
        point = fit(counts)
        shares[(cal_mode, sample, lang, form)] = counts
        for stat, val in point.items():
            bs = reps[(sample, lang, form)][stat]
            rows.append({"mentions": cal_mode, "echantillon": sample, "langue": lang, "forme": form,
                         "stat": stat, "estimation": float(val),
                         "ic95_bas": float(np.percentile(bs, 2.5)), "ic95_haut": float(np.percentile(bs, 97.5)),
                         "n_mentions": int(counts.sum()), "n_articles": len(keys)})
        # différence zh − en (même échantillon et même forme)
    for sample, form in product(("matched", "random"), FORMS):
        if (sample, "zh", form) not in reps:
            continue
        pz = fit(mats[(sample, "zh", form)][1].sum(axis=0))
        pe = fit(mats[(sample, "en", form)][1].sum(axis=0))
        for stat in pz:
            d = reps[(sample, "zh", form)][stat] - reps[(sample, "en", form)][stat]
            rows.append({"mentions": cal_mode, "echantillon": sample, "langue": "zh − en", "forme": form,
                         "stat": stat, "estimation": float(pz[stat] - pe[stat]),
                         "ic95_bas": float(np.percentile(d, 2.5)), "ic95_haut": float(np.percentile(d, 97.5)),
                         "n_mentions": np.nan, "n_articles": np.nan})
    long = []
    for (cm, sample, lang, form), counts in shares.items():
        long.append(pd.DataFrame({"mentions": cm, "echantillon": sample, "langue": lang, "forme": form,
                                  "n": NS, "compte": counts.astype(int),
                                  "part_pct": 100 * counts / counts.sum()}))
    return pd.DataFrame(rows), pd.concat(long)


def reference_table(ref: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ref:
        f = ref[col].to_numpy()
        point = fit(f / f.sum() * 1e6)  # même modèle (le lissage +0,5 est négligeable ici)
        for stat, val in point.items():
            rows.append({"mentions": "référence", "echantillon": "Google Books 1950–2000",
                         "langue": col, "forme": "", "stat": stat, "estimation": float(val)})
    return pd.DataFrame(rows)


def form_split(cal_mode_shares: pd.DataFrame) -> pd.DataFrame:
    """Proportion de mentions écrites en lettres, par nombre (échantillons appariés)."""
    s = cal_mode_shares[(cal_mode_shares["mentions"] == MAIN) & (cal_mode_shares["forme"] != "tous")]
    p = s.pivot_table(index=["echantillon", "langue", "n"], columns="forme", values="compte").reset_index()
    p["prop_mots"] = p["mots"] / (p["mots"] + p["chiffres"])
    return p


# --------------------------------------------------------------------------- figures
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.4, color="#d9d8d4")
    ax.tick_params(labelsize=8)


def fig_shares(shares: pd.DataFrame, ref: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    s = shares[(shares["mentions"] == MAIN) & (shares["echantillon"] == "matched")]
    for ax, form in zip(axes, FORMS):
        for lang in ("zh", "en"):
            d = s[(s["langue"] == lang) & (s["forme"] == form)]
            ax.plot(d["n"], d["part_pct"], "-o", ms=2.5, lw=1.2, color=COLORS[lang], label=LANG_FR[lang])
        refcol = "Google Books anglais (chiffres)" if form == "chiffres" else "Google Books anglais (mots)"
        r = ref[refcol]
        ax.plot(NS, 100 * r / r.sum(), lw=1, color=COLORS["ref"], ls="--", label=refcol)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([2, 5, 10, 20, 50, 99]); ax.set_xticklabels([2, 5, 10, 20, 50, 99])
        ax.set_title({"mots": "En toutes lettres / caractères", "chiffres": "En chiffres arabes",
                      "tous": "Toutes formes"}[form], fontsize=10)
        ax.set_xlabel("n (échelle log)", fontsize=9)
        style(ax)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
    axes[0].set_ylabel("part des mentions 2–99 (%, échelle log)", fontsize=9)
    fig.suptitle("Fréquence de chaque nombre — articles appariés, hors dates et recensements", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "1_parts_loglog.png", dpi=160)
    plt.close(fig)


def fig_residuals(shares: pd.DataFrame) -> None:
    """Résidus du modèle « pente seule » : font apparaître les effets de divisibilité."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    s = shares[(shares["mentions"] == MAIN) & (shares["echantillon"] == "matched")]
    for ax, form in zip(axes, FORMS):
        for k, lang in enumerate(("zh", "en")):
            c = s[(s["langue"] == lang) & (s["forme"] == form)]["compte"].to_numpy()
            y = log_share(c)
            res = y - X_SLOPE @ (XS_inv @ y)
            off = -0.2 if lang == "zh" else 0.2
            ax.bar(NS + off, res, width=0.4, color=COLORS[lang], label=LANG_FR[lang])
        for m in range(10, 100, 10):
            ax.axvline(m, color="#d9d8d4", lw=0.6, zorder=0)
        ax.axhline(0, color="#52514e", lw=0.6)
        ax.set_ylabel(f"résidu log10\n({form})", fontsize=9)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, ncol=2)
    axes[-1].set_xticks(range(0, 101, 5)); axes[-1].set_xlabel("n", fontsize=9)
    fig.suptitle("Écart à la loi de puissance log10(part) ~ log10(n) — pics aux multiples de 5 et 10",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "2_residus_divisibilite.png", dpi=160)
    plt.close(fig)


def fig_coefs(table: pd.DataFrame, reft: pd.DataFrame) -> None:
    stats = ["log10", "mult10", "mult5", "mult3", "mult2", "mult7"]
    t = table[(table["mentions"] == MAIN) & table["langue"].isin(["zh", "en"])]
    fig, axes = plt.subplots(1, len(stats), figsize=(15, 4.6), sharey=True)
    combos = [(s, f) for s in ("matched", "random") for f in FORMS]
    ylabels = [f"{'apparié' if s == 'matched' else 'aléatoire'} · {f}" for s, f in combos]
    refs = ["Google Books anglais (mots)", "Google Books anglais (chiffres)"]
    for ax, stat in zip(axes, stats):
        for i, (s, f) in enumerate(combos):
            for lang, dy in (("zh", -0.15), ("en", 0.15)):
                r = t[(t["echantillon"] == s) & (t["forme"] == f) & (t["langue"] == lang) & (t["stat"] == stat)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.errorbar(r["estimation"], i + dy, xerr=[[r["estimation"] - r["ic95_bas"]],
                                                            [r["ic95_haut"] - r["estimation"]]],
                            fmt="o", ms=4, color=COLORS[lang], lw=1.2,
                            label=LANG_FR[lang] if (i == 0 and stat == "log10") else None)
        for j, rc in enumerate(refs):
            v = reft[(reft["langue"] == rc) & (reft["stat"] == stat)]["estimation"].iloc[0]
            ax.plot(v, len(combos) + j, "D", color=COLORS["ref"], ms=4)
        ax.axvline(0, color="#52514e", lw=0.6)
        ax.set_title(stat if stat != "log10" else "pente log10(n)", fontsize=10)
        style(ax)
        ax.grid(axis="x", lw=0.4, color="#ecebe8")
    axes[0].set_yticks(range(len(combos) + 2)); axes[0].set_yticklabels(ylabels + refs, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Coefficients du modèle log10(part) ~ log10(n) + multiples (IC 95 % bootstrap par article)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "3_coefficients.png", dpi=160)
    plt.close(fig)


def fig_contrasts(shares: pd.DataFrame, ref: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    s = shares[(shares["mentions"] == MAIN) & (shares["echantillon"] == "matched")]
    for ax, form in zip(axes, FORMS):
        for lang in ("zh", "en"):
            d = s[(s["langue"] == lang) & (s["forme"] == form)].set_index("n")["compte"]
            ls = log_share(d.to_numpy()); ls = pd.Series(ls, index=NS)
            ax.plot([0, 1], [ls[24], ls[26]], "-o", color=COLORS[lang], label=LANG_FR[lang])
            ax.plot([2, 3], [ls[34], ls[36]], "-o", color=COLORS[lang])
        r = ref["Google Books anglais (chiffres)" if form == "chiffres" else "Google Books anglais (mots)"]
        lr = pd.Series(np.log10(100 * r / r.sum()), index=NS)
        ax.plot([0, 1], [lr[24], lr[26]], "--D", ms=4, color=COLORS["ref"], label="Google Books anglais")
        ax.plot([2, 3], [lr[34], lr[36]], "--D", ms=4, color=COLORS["ref"])
        ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["24", "26", "34", "36"])
        ax.set_title(form, fontsize=10)
        style(ax)
    axes[0].set_ylabel("log10(part en %)", fontsize=9)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Contrastes à magnitude égale : 24 > 26 et 36 > 34 ? (articles appariés, hors dates et recensements)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "4_contrastes_24_26_34_36.png", dpi=160)
    plt.close(fig)


def fig_zh_vs_en(shares: pd.DataFrame) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    s = shares[(shares["mentions"] == MAIN) & (shares["echantillon"] == "matched")]
    rows = []
    for ax, form in zip(axes, FORMS):
        z = s[(s["langue"] == "zh") & (s["forme"] == form)]["compte"].to_numpy()
        e = s[(s["langue"] == "en") & (s["forme"] == form)]["compte"].to_numpy()
        lz, le = log_share(z), log_share(e)
        r = np.corrcoef(lz, le)[0, 1]
        # corrélation des résidus (une fois la magnitude retirée)
        rz, re_ = lz - X_SLOPE @ (XS_inv @ lz), le - X_SLOPE @ (XS_inv @ le)
        rr = np.corrcoef(rz, re_)[0, 1]
        rows.append({"forme": form, "r_log_parts": r, "r_residus": rr})
        ax.scatter(le, lz, s=12, color=COLORS["zh"], edgecolor="white", lw=0.5)
        for n in (2, 10, 12, 20, 24, 26, 50, 99):
            ax.annotate(str(n), (le[n - 2], lz[n - 2]), fontsize=7, color="#52514e",
                        xytext=(3, 2), textcoords="offset points")
        lo, hi = min(lz.min(), le.min()), max(lz.max(), le.max())
        ax.plot([lo, hi], [lo, hi], color="#9a9893", lw=0.8, ls="--")
        ax.set_xlabel("anglais : log10(part %)", fontsize=9)
        ax.set_title(f"{form} — r = {r:.2f} ; résidus r = {rr:.2f}", fontsize=10)
        style(ax)
    axes[0].set_ylabel("chinois : log10(part %)", fontsize=9)
    fig.suptitle("Chinois vs anglais, nombre par nombre (articles appariés)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "5_zh_vs_en.png", dpi=160)
    plt.close(fig)
    return pd.DataFrame(rows)


def fig_form_split(split: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    d = split[split["echantillon"] == "matched"]
    for lang in ("zh", "en"):
        x = d[d["langue"] == lang]
        ax.plot(x["n"], 100 * x["prop_mots"], "-o", ms=2.5, lw=1.2, color=COLORS[lang], label=LANG_FR[lang])
    ax.axvline(9.5, color="#9a9893", lw=0.8, ls=":")
    ax.text(9.8, 92, "convention anglaise :\nlettres ≤ 9, chiffres ≥ 10", fontsize=8, color="#52514e", va="top")
    ax.set_xlabel("n", fontsize=9); ax.set_ylabel("% écrit en lettres / caractères", fontsize=9)
    ax.set_xticks(range(0, 101, 10)); ax.set_ylim(0, 100)
    style(ax)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Part des mentions écrites en toutes lettres selon n (articles appariés, hors dates et recensements)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "6_lettres_vs_chiffres.png", dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- main
README_XLSX = [
    ("Projet", "Fréquences des nombres 2–99 dans Wikipédia chinois et anglais (version 20231101)"),
    ("Échantillons", "matched = 50 000 paires d'articles zh/en sur le même sujet (liens interlangues) ; "
                     "random = 50 000 articles tirés au hasard par langue"),
    ("Formes", "mots = en toutes lettres (anglais) ou en caractères chinois ; chiffres = chiffres arabes ; "
               "tous = somme des deux"),
    ("Mentions", "principale = hors dates/heures/années d'ère ET sans les articles à gabarit de recensement "
                 "(« under the age of 18 … 65 years of age or older ») ; hors_dates = hors dates seulement ; "
                 "tout = toutes mentions"),
    ("Modèle", "log10(part %) ~ log10(n) + mult10 + mult5 + mult3 + mult2 + mult7 (MCO, n = 2…99, "
               "comptes lissés +0,5) ; indicatrices non exclusives comme dans Pajot et al. (2025)"),
    ("pente_seule", "pente du modèle log10(part) ~ log10(n) sans indicatrices"),
    ("log10(a/b)", "contraste log10(part(a)/part(b)) ; > 0 si a est plus fréquent"),
    ("IC 95 %", "bootstrap par article (poids de Poisson, B = 1000) ; paires appariées rééchantillonnées "
                "ensemble, d'où des IC valides pour zh − en"),
    ("Référence", "Google Books 1950–2000, données du dépôt officiel github.com/MaxencePajot/number_frequencies, "
                  "réajustées sur n = 2…99"),
]


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    ref = reference()
    reft = reference_table(ref)
    tables, shares = [], []
    for cal_mode in ("principale", "hors_dates", "tout"):
        mats = load_matrices(cal_mode)
        reps = bootstrap(mats, rng)
        t, s = summarise(mats, reps, cal_mode)
        tables.append(t); shares.append(s)
    table = pd.concat(tables, ignore_index=True)
    shares = pd.concat(shares, ignore_index=True)
    split = form_split(shares)

    fig_shares(shares, ref)
    fig_residuals(shares)
    fig_coefs(table, reft)
    fig_contrasts(shares, ref)
    corr = fig_zh_vs_en(shares)
    fig_form_split(split)

    regs = table[~table["stat"].str.startswith("log10(")]
    contr = table[table["stat"].str.startswith("log10(")]
    wide = (shares[shares["mentions"] == MAIN]
            .pivot_table(index="n", columns=["echantillon", "langue", "forme"], values="part_pct"))
    wide.columns = [" ".join(c) for c in wide.columns]
    wide = wide.join(100 * ref / ref.sum())

    table.to_csv(RES / "regressions_et_contrastes.csv", index=False)
    shares.to_csv(RES / "parts_par_nombre.csv", index=False)
    with pd.ExcelWriter(RES / "resume.xlsx") as xw:
        pd.DataFrame(README_XLSX, columns=["Élément", "Description"]).to_excel(xw, sheet_name="Lisez-moi", index=False)
        wide.round(4).to_excel(xw, sheet_name="Parts (%) principale")
        shares.to_excel(xw, sheet_name="Comptes et parts", index=False)
        regs.round(4).to_excel(xw, sheet_name="Régressions", index=False)
        contr.round(4).to_excel(xw, sheet_name="Contrastes", index=False)
        reft.round(4).to_excel(xw, sheet_name="Référence Google Books", index=False)
        corr.round(3).to_excel(xw, sheet_name="Corrélations zh-en", index=False)
        split.round(4).to_excel(xw, sheet_name="Lettres vs chiffres", index=False)
    # affichage court
    key = table[(table["mentions"] == MAIN) & table["stat"].isin(["pente_seule", "log10", "mult10", "mult5",
                                                                         "r2", "log10(24/26)", "log10(36/34)"])]
    print(key.pivot_table(index=["echantillon", "langue", "forme"], columns="stat", values="estimation").round(2))
    print(reft[reft["stat"].isin(["pente_seule", "log10", "mult10", "mult5", "r2"])]
          .pivot_table(index="langue", columns="stat", values="estimation").round(2))
    print(corr.round(3))


if __name__ == "__main__":
    main()
