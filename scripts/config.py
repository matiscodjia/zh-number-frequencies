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

LANGLINKS_URL = "https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-langlinks.sql.gz"

SEED = 42
N_TARGET = 30_000          # articles par langue et par condition
EN_ROW_GROUPS = 260        # groupes de 1 000 lignes tirés dans le dump anglais
