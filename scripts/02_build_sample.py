"""Construit les échantillons d'articles (chinois / anglais, appariés et aléatoires).

Stratégie
---------
* Appariement par les liens interlangues : la table `langlinks` de zhwiki donne,
  pour chaque page chinoise (identifiant), le titre de l'article anglais lié.
* Côté anglais, on tire au hasard EN_ROW_GROUPS groupes de 1 000 articles dans les
  41 fichiers du dump 20231101 (lecture distante, sans télécharger 20 Go).
* « apparié » : paires (zh, en) dont l'article anglais est dans les groupes tirés et
  l'article chinois dans le dump zh 20231101 → même sujet dans les deux langues.
  Les tables SQL étant plus récentes que le dump (celles de 2023 ne sont plus
  publiées), un titre renommé depuis 2023 ne correspond plus. On apparie donc par
  identifiants de page (stables lors d'un renommage), par deux voies réunies :
    A. enwiki langlinks : id en -> titre zh actuel -> id zh (table page de zhwiki)
    B. zhwiki langlinks : id zh -> titre en actuel -> titre du dump en
  Seules les pages supprimées ou fusionnées depuis 2023 restent perdues.
* « aléatoire » : N_TARGET articles zh tirés uniformément dans tout le dump zh, et
  N_TARGET articles en tirés dans les groupes lus (échantillon en grappes).

Sorties : data/sample/*.parquet (textes, non versionnés) et data/sample_ids.csv
(identifiants, versionné, pour reproduire l'échantillon).
"""
import gzip
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tqdm import tqdm

from config import (DATA, EN_ROW_GROUPS, EN_SHARDS, HF_REPO, N_TARGET, RAW,
                    RELEASE, SAMPLE, SEED, ZH_SHARDS)

CACHE = DATA / "cache"
SQL_STR = rb"'((?:[^'\\]|\\.)*)'"
UNESCAPE_RE = re.compile(r"\\(.)")


def parse_sql(name: str, needle: bytes, pattern: bytes, columns: list[str]) -> pd.DataFrame:
    """Extrait des tuples d'un dump SQL MediaWiki (un tuple par ligne), avec cache."""
    out = CACHE / (name.replace(".sql.gz", "") + ".parquet")
    if out.exists():
        return pd.read_parquet(out)
    rx = re.compile(pattern)
    rows = []
    with gzip.open(RAW / name, "rb") as f:
        for line in tqdm(f, desc=name, mininterval=5):
            if needle in line and (m := rx.match(line)):
                rows.append(m.groups())
    df = pd.DataFrame(rows, columns=columns)
    for c in columns:
        if c.endswith("_id"):
            df[c] = df[c].astype(np.int64)
        else:
            df[c] = [UNESCAPE_RE.sub(r"\1", v.decode("utf-8", "replace")).replace("_", " ") for v in df[c]]
    df.to_parquet(out)
    return df


def load_links() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    zh_ll = parse_sql("zhwiki-latest-langlinks.sql.gz", b",'en','",
                      rb"\((\d+),'en'," + SQL_STR + rb"\)", ["zh_id", "en_title"])
    en_ll = parse_sql("enwiki-latest-langlinks.sql.gz", b",'zh','",
                      rb"\((\d+),'zh'," + SQL_STR + rb"\)", ["en_id", "zh_title"])
    zh_page = parse_sql("zhwiki-latest-page.sql.gz", b",0,'",
                        rb"\((\d+),0," + SQL_STR + rb",", ["zh_id", "zh_title"])
    zh_ll = zh_ll[zh_ll["en_title"] != ""].drop_duplicates("zh_id")
    en_ll = en_ll[en_ll["zh_title"] != ""].drop_duplicates("en_id")
    return zh_ll, en_ll, zh_page


def load_zh() -> pd.DataFrame:
    files = [RAW / f"{RELEASE}.zh/train-{i:05d}-of-{ZH_SHARDS:05d}.parquet" for i in range(ZH_SHARDS)]
    df = pd.concat([pd.read_parquet(p, columns=["id", "title", "text"]) for p in files], ignore_index=True)
    df["id"] = df["id"].astype(np.int64)
    return df


def load_en_row_groups(rng: np.random.Generator) -> pd.DataFrame:
    out = CACHE / f"en_rowgroups_{EN_ROW_GROUPS}_seed{SEED}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    fs = HfFileSystem()
    paths = [f"datasets/{HF_REPO}/{RELEASE}.en/train-{i:05d}-of-{EN_SHARDS:05d}.parquet"
             for i in range(EN_SHARDS)]
    with ThreadPoolExecutor(8) as ex:
        n_rg = list(ex.map(lambda p: pq.ParquetFile(fs.open(p)).metadata.num_row_groups, paths))
    all_rg = [(p, g) for p, n in zip(paths, n_rg) for g in range(n)]
    print(f"dump anglais : {len(all_rg)} groupes de lignes")
    picked = rng.permutation(len(all_rg))[:EN_ROW_GROUPS]  # préfixe stable si on augmente N
    by_file: dict[str, list[int]] = {}
    for k in sorted(picked):
        p, g = all_rg[k]
        by_file.setdefault(p, []).append(g)

    def read(item):
        p, groups = item
        pf = pq.ParquetFile(HfFileSystem().open(p, block_size=8 << 20))
        return pf.read_row_groups(groups, columns=["id", "title", "text"])

    with ThreadPoolExecutor(6) as ex:
        tables = list(tqdm(ex.map(read, by_file.items()), total=len(by_file), desc="en"))
    df = pa.concat_tables(tables).to_pandas()
    df["id"] = df["id"].astype(np.int64)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return df


def main() -> None:
    rng = np.random.default_rng(SEED)
    CACHE.mkdir(parents=True, exist_ok=True)
    SAMPLE.mkdir(parents=True, exist_ok=True)

    zh_ll, en_ll, zh_page = load_links()
    zh = load_zh()
    en = load_en_row_groups(rng)
    print(f"articles zh : {len(zh):,} | articles en lus : {len(en):,}")
    print(f"liens zh→en : {len(zh_ll):,} | liens en→zh : {len(en_ll):,} | pages zh (ns 0) : {len(zh_page):,}")

    zh_ids, en_ids = set(zh["id"]), set(en["id"])
    # voie A : id en -> titre zh actuel -> id zh
    a = (en_ll[en_ll["en_id"].isin(en_ids)]
         .merge(zh_page.drop_duplicates("zh_title"), on="zh_title")[["zh_id", "en_id"]])
    a = a[a["zh_id"].isin(zh_ids)]
    # voie B : id zh -> titre en actuel -> titre du dump en
    b = (zh_ll[zh_ll["zh_id"].isin(zh_ids)]
         .merge(en[["id", "title"]].rename(columns={"id": "en_id", "title": "en_title"}), on="en_title")
         [["zh_id", "en_id"]])
    pairs = pd.concat([a, b]).drop_duplicates()
    pairs = pairs.drop_duplicates("en_id").drop_duplicates("zh_id")
    ka, kb = set(map(tuple, a.values)), set(map(tuple, b.values))
    print(f"paires : voie A {len(a):,} | voie B {len(b):,} | communes {len(ka & kb):,} "
          f"| union (1-1) {len(pairs):,}")
    if len(pairs) > N_TARGET:
        pairs = pairs.sample(N_TARGET, random_state=SEED)
    pairs = pairs.reset_index(drop=True)
    pairs["pair_id"] = pairs.index

    zh_idx, en_idx = zh.set_index("id"), en.set_index("id")
    matched_zh = zh_idx.loc[pairs["zh_id"]].reset_index().assign(pair_id=pairs["pair_id"].values)
    matched_en = en_idx.loc[pairs["en_id"]].reset_index().assign(pair_id=pairs["pair_id"].values)
    random_zh = zh.sample(N_TARGET, random_state=SEED).reset_index(drop=True)
    random_en = en.sample(min(N_TARGET, len(en)), random_state=SEED).reset_index(drop=True)

    samples = {"matched_zh": matched_zh, "matched_en": matched_en,
               "random_zh": random_zh, "random_en": random_en}
    rows = []
    for name, df in samples.items():
        df.to_parquet(SAMPLE / f"{name}.parquet")
        chars = df["text"].str.len()
        print(f"{name:11s} n={len(df):6,}  caractères : total={chars.sum():,}  médiane={int(chars.median()):,}")
        rows.append(df[["id", "title"]].assign(sample=name,
                                               pair_id=df.get("pair_id", pd.Series(pd.NA, index=df.index))))
    pd.concat(rows)[["sample", "pair_id", "id", "title"]].to_csv(DATA / "sample_ids.csv", index=False)


if __name__ == "__main__":
    main()
