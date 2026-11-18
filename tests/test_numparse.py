"""Tests du repérage des expressions numériques : uv run pytest tests (ou python tests/test_numparse.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from numparse import iter_en, iter_zh, parse_zh  # noqa: E402


def en(t):
    return [(n, f) for n, f, *_ in iter_en(t)]


def zh(t):
    return [(n, f) for n, f, *_ in iter_zh(t)]


CASES_EN = [
    ("He had twenty-five cats and 3 dogs.", [(25, "mots"), (3, "chiffres")]),
    ("one hundred and five people", []),
    ("two hundred", []),
    ("forty two years", [(42, "mots")]),
    ("The twenty-first century", []),
    ("the 21st century", []),
    ("about two-thirds of", []),
    ("one of them", []),
    ("costs 1,250 or 2.5 or 12:30", []),
    ("COVID-19 and F-16 and A4", []),
    ("pages 10-20", [(10, "chiffres"), (20, "chiffres")]),
    ("5 million people, five million", []),
    ("someone often", []),
    ("Seven Years' War", [(7, "mots")]),
    ("seventy", [(70, "mots")]),
    ("twenty twenty", []),
    ("in 1999, then 07", []),
    ("a five-year plan", [(5, "mots")]),
]
CASES_ZH = [
    ("他有三个孩子和25只猫。", [(3, "mots"), (25, "chiffres")]),
    ("四川省", []),
    ("统一", []),
    ("第三次", []),
    ("二十世纪", []),
    ("二十五年", [(25, "mots")]),
    ("十二生肖", [(12, "mots")]),
    ("三四个人", []),
    ("一百二十人", []),
    ("两个人", [(2, "mots")]),
    ("5万人", []),
    ("3.5米和1,200", []),
    ("星期三", []),
    ("十个", [(10, "mots")]),
    ("九州", []),
    ("十分重要，十分钟", [(10, "mots")]),
    ("四分之三", []),
    ("路易十四和红十字会，从五位下", []),
    ("两河乡", []),
    ("廿二县", []),
    ("中共十八大代表", []),
]


def test_parse_zh():
    assert parse_zh("十") == 10
    assert parse_zh("十三") == 13
    assert parse_zh("九十九") == 99
    assert parse_zh("三十") == 30
    assert parse_zh("三四") is None
    assert parse_zh("一十二") is None


def test_en():
    for text, exp in CASES_EN:
        assert en(text) == exp, (text, en(text))


def test_zh():
    for text, exp in CASES_ZH:
        assert zh(text) == exp, (text, zh(text))


def test_calendar_flag():
    assert [c for _, _, c, _ in iter_en("on May 3 and 3 June, at 5 pm, 4 cats")] == [True, True, True, False]
    # mots d'abord, puis chiffres
    assert [c for _, _, c, _ in iter_zh("3月5日有三个人，十二月")] == [False, True, True, True]
    assert [c for _, _, c, _ in iter_zh("崇祯十六年（1643年），民国38年，三年后")] == [True, False, True]


if __name__ == "__main__":
    test_parse_zh(); test_en(); test_zh(); test_calendar_flag()
    print("ok")
