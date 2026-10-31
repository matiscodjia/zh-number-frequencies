"""Télécharge le dump Wikipédia chinois (20231101) et la table des liens interlangues.

Le dump anglais (~20 Go) n'est pas téléchargé en entier : 02_build_sample.py
lit à distance un sous-ensemble aléatoire de ses groupes de lignes.
"""
import shutil

import requests
from huggingface_hub import hf_hub_download

from config import HF_REPO, LANGLINKS_URL, RAW, RELEASE, ZH_SHARDS


def download_zh() -> None:
    for i in range(ZH_SHARDS):
        name = f"{RELEASE}.zh/train-{i:05d}-of-{ZH_SHARDS:05d}.parquet"
        path = hf_hub_download(HF_REPO, name, repo_type="dataset", local_dir=RAW)
        print("ok", path)


def download_langlinks() -> None:
    out = RAW / "zhwiki-latest-langlinks.sql.gz"
    if out.exists():
        print("déjà présent", out)
        return
    with requests.get(LANGLINKS_URL, stream=True, timeout=60,
                      headers={"User-Agent": "zh-number-frequencies/0.1 (EPITA student homework)"}) as r:
        r.raise_for_status()
        tmp = out.with_suffix(".part")
        with open(tmp, "wb") as f:
            shutil.copyfileobj(r.raw, f, length=1 << 20)
        tmp.rename(out)
    print("ok", out)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    download_langlinks()
    download_zh()
