"""Télécharge le dump Wikipédia chinois (20231101) et les tables SQL d'appariement.

Le dump anglais (~20 Go) n'est pas téléchargé en entier : 02_build_sample.py
lit à distance un sous-ensemble aléatoire de ses groupes de lignes.
"""
import shutil

import requests
from huggingface_hub import hf_hub_download

from config import DATA, DUMPS, HF_REPO, RAW, RELEASE, SQL_TABLES, USER_AGENT, ZH_SHARDS


def download_zh() -> None:
    for i in range(ZH_SHARDS):
        name = f"{RELEASE}.zh/train-{i:05d}-of-{ZH_SHARDS:05d}.parquet"
        path = hf_hub_download(HF_REPO, name, repo_type="dataset", local_dir=RAW)
        print("ok", path)


REFERENCE_URL = ("https://raw.githubusercontent.com/MaxencePajot/number_frequencies/HEAD/"
                 "data_ngram_allLangsPerMilion.csv")


def download_reference() -> None:
    """Fréquences Google Books de Pajot, Sablé-Meyer & Dehaene (2025), dépôt officiel."""
    out = DATA / "reference" / "data_ngram_allLangsPerMilion.csv"
    if out.exists():
        print("déjà présent", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(REFERENCE_URL, timeout=60, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    out.write_bytes(r.content)
    print("ok", out)


def download_sql(name: str) -> None:
    out = RAW / name
    if out.exists():
        print("déjà présent", out)
        return
    wiki = name.split("-")[0]
    with requests.get(f"{DUMPS}/{wiki}/latest/{name}", stream=True, timeout=60,
                      headers={"User-Agent": USER_AGENT}) as r:
        r.raise_for_status()
        tmp = out.with_suffix(".part")
        with open(tmp, "wb") as f:
            shutil.copyfileobj(r.raw, f, length=1 << 20)
        tmp.rename(out)
    print("ok", out)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    download_reference()
    for name in SQL_TABLES:
        download_sql(name)
    download_zh()
