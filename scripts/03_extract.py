"""Extrait les mentions de nombres 2–99 dans les quatre échantillons.

* Le chinois est d'abord converti en caractères simplifiés (OpenCC t2s) : Wikipédia
  chinois mélange les deux écritures (兩/两, 萬/万, 個/个…).
* Sorties :
  - data/mentions/<échantillon>.parquet : comptes par article (article, forme, n, cal,
    count), pour le bootstrap par article (non versionné) ;
  - data/counts.csv : comptes agrégés (échantillon, langue, forme, cal, n, count), versionné ;
  - data/contexts_audit.csv : contextes tirés au hasard pour vérifier la précision.
"""
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import opencc
import pandas as pd
from tqdm import tqdm

from config import DATA, SAMPLE, SEED
from numparse import iter_en, iter_zh

SAMPLES = ["matched_zh", "matched_en", "random_zh", "random_en"]
OUT = DATA / "mentions"
_t2s = None


def to_simplified(text: str) -> str:
    global _t2s
    if _t2s is None:
        _t2s = opencc.OpenCC("t2s")
    return _t2s.convert(text)


def mentions(lang: str, text: str):
    return iter_zh(to_simplified(text)) if lang == "zh" else iter_en(text)


def process(args: tuple[str, list[str]]) -> list[Counter]:
    lang, texts = args
    return [Counter((n, f, c) for n, f, c, _ in mentions(lang, t)) for t in texts]


def audit_contexts(name: str, lang: str, texts: list[str], k: int = 200) -> pd.DataFrame:
    """k mentions par forme tirées au hasard, avec leur contexte (±25 caractères)."""
    rng = random.Random(SEED)
    rows = []
    for t in rng.sample(texts, 3000):
        if lang == "zh":
            t = to_simplified(t)
        for n, f, c, s in (iter_zh(t) if lang == "zh" else iter_en(t)):
            ctx = t[max(0, s - 25):s + 25].replace("\n", " ")
            rows.append({"sample": name, "form": f, "n": n, "cal": c, "context": ctx})
    df = pd.DataFrame(rows)
    return pd.concat(g.sample(min(k, len(g)), random_state=SEED) for _, g in df.groupby("form"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    agg, audit = [], []
    for name in SAMPLES:
        lang = name.split("_")[1]
        df = pd.read_parquet(SAMPLE / f"{name}.parquet", columns=["id", "text"])
        texts = df["text"].tolist()
        chunks = [(lang, texts[i:i + 500]) for i in range(0, len(texts), 500)]
        rows = []
        with ProcessPoolExecutor(6) as ex:
            k = 0
            for res in tqdm(ex.map(process, chunks), total=len(chunks), desc=name, mininterval=5):
                for counter in res:
                    art = df["id"].iat[k]
                    rows.extend((art, f, n, c, cnt) for (n, f, c), cnt in counter.items())
                    k += 1
        if name.startswith("random"):
            audit.append(audit_contexts(name, lang, texts))
        m = pd.DataFrame(rows, columns=["article", "form", "n", "cal", "count"])
        m.to_parquet(OUT / f"{name}.parquet")
        g = m.groupby(["form", "cal", "n"], as_index=False)["count"].sum()
        g.insert(0, "lang", lang)
        g.insert(0, "sample", name.split("_")[0])
        agg.append(g)
        tot = m.groupby("form")["count"].sum().to_dict()
        print(f"{name:11s} mentions 2–99 : {tot}  | articles avec ≥1 mention : {m['article'].nunique():,}")
    pd.concat(agg).sort_values(["sample", "lang", "form", "cal", "n"]).to_csv(DATA / "counts.csv", index=False)
    pd.concat(audit).to_csv(DATA / "contexts_audit.csv", index=False)


if __name__ == "__main__":
    main()
