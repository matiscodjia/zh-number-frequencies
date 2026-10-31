"""Construit les échantillons d'articles (chinois / anglais, appariés et aléatoires).

Stratégie
---------
* Appariement par les liens interlangues : la table `langlinks` de zhwiki donne,
  pour chaque page chinoise (identifiant), le titre de l'article anglais lié.
* Côté anglais, on tire au hasard EN_ROW_GROUPS groupes de 1 000 articles dans les
  41 fichiers du dump 20231101 (lecture distante, sans télécharger 20 Go).
* « apparié » : paires (zh, en) dont l'article anglais est dans les groupes tirés et
  l'article chinois dans le dump zh 20231101 → même sujet dans les deux langues.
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
LL_RE = re.compile(rb"\((\d+),'en','((?:[^'\\]|\\.)*)'\)")
UNESCAPE_RE = re.compile(r"\\(.)")


def load_langlinks() -> pd.DataFrame:
    out = CACHE / "langlinks_zh_en.parquet"
    if out.exists():
        return pd.read_parquet(out)
    ids, titles = [], []
    with gzip.open(RAW / "zhwiki-latest-langlinks.sql.gz", "rb") as f:
        for line in tqdm(f, desc="langlinks"):
            if b",'en','" not in line:  # le dump met un tuple par ligne
                continue
            for m in LL_RE.finditer(line):
                ids.append(int(m.group(1)))
                titles.append(UNESCAPE_RE.sub(r"\1", m.group(2).decode("utf-8", "replace")))
    df = pd.DataFrame({"zh_id": ids, "en_title": titles})
    df = df[df["en_title"] != ""].drop_duplicates("zh_id")
    df.to_parquet(out)
    return df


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
    picked = rng.choice(len(all_rg), size=EN_ROW_GROUPS, replace=False)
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

    ll = load_langlinks()
    zh = load_zh()
    en = load_en_row_groups(rng)
    print(f"langlinks zh→en : {len(ll):,} | articles zh : {len(zh):,} | articles en lus : {len(en):,}")

    zh_linked = zh.merge(ll, left_on="id", right_on="zh_id")
    print(f"articles zh ayant un lien vers en : {len(zh_linked):,} ({len(zh_linked)/len(zh):.1%})")

    pairs = (zh_linked[["id", "en_title"]].rename(columns={"id": "zh_id"})
             .merge(en[["id", "title"]].rename(columns={"id": "en_id", "title": "en_title"}), on="en_title")
             .drop_duplicates("en_id").drop_duplicates("zh_id"))
    print(f"paires trouvées dans les groupes anglais tirés : {len(pairs):,}")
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
