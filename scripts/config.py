"""Paramètres partagés par les scripts du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
SAMPLE = DATA / "sample"

HF_REPO = "wikimedia/wikipedia"
RELEASE = "20231101"
ZH_SHARDS = 6
EN_SHARDS = 41

DUMPS = "https://dumps.wikimedia.org"
# Tables SQL (version « latest » : celles de 2023 ne sont plus publiées)
SQL_TABLES = [
    "zhwiki-latest-langlinks.sql.gz",   # page zh (id) -> titre en
    "enwiki-latest-langlinks.sql.gz",   # page en (id) -> titre zh
    "zhwiki-latest-page.sql.gz",        # page zh : id <-> titre actuel
]

SEED = 42
N_TARGET = 50_000          # articles par langue et par condition (maximum autorisé)
EN_ROW_GROUPS = 480        # groupes de 1 000 lignes tirés dans le dump anglais
USER_AGENT = "zh-number-frequencies/0.1 (EPITA student homework)"
