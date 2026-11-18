"""Repérage et analyse des expressions numériques complètes (anglais et chinois).

Principe commun : on repère d'abord l'expression numérique *complète* (suite maximale
de mots-nombres, de caractères numéraux ou de chiffres), on calcule sa valeur, puis on
ne retient que les cardinaux de 2 à 99. Ainsi « twenty-five », « 二十五 » et « 25 »
donnent 25, tandis que « one hundred twenty », « 一百二十 », « 1,250 » ou « 2.5 » sont
écartés (ils ne sont pas des mentions de 25 ou de 2).

Chaque mention reçoit :
* une forme : ``mots`` (écrit en toutes lettres / en caractères chinois) ou ``chiffres`` ;
* un drapeau ``cal`` (contexte calendaire ou horaire : « May 3 », « 3月 », « 十二日 »…),
  utilisé pour une analyse de robustesse.

Les ordinaux sont exclus (« twenty-first », « 21st », « 第三 », « 二十世纪 »).
"""
from __future__ import annotations

import re
from collections.abc import Iterator

LO, HI = 2, 99

# --------------------------------------------------------------------------- chiffres
FULLWIDTH = str.maketrans("０１２３４５６７８９", "0123456789")
# séquence de chiffres avec séparateurs internes (décimales, milliers, heures, dates)
DIGIT_RE = re.compile(r"\d+(?:[.,:/]\d+)*")

# --------------------------------------------------------------------------- anglais
EN_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine".split())}
EN_TEENS = {w: 10 + i for i, w in enumerate(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
EN_TENS = {w: 10 * i for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
EN_SCALES = {"hundred": 100, "thousand": 1_000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
EN_ORDINALS = set(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth "
    "thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth hundredth thousandth "
    "millionth billionth".split())
EN_NUMWORDS = {**EN_UNITS, **EN_TEENS, **EN_TENS, **EN_SCALES}
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
          "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec")
EN_TOKEN_RE = re.compile(r"[A-Za-z]+|[-‐‑]|\s+|.", re.S)
MONTH_BEFORE_RE = re.compile(rf"\b(?:{MONTHS})\.?\s+$")
MONTH_AFTER_RE = re.compile(rf"^(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{MONTHS})\b")
EN_FRACTION_AFTER_RE = re.compile(
    r"[-‐‑ ](?:halves|thirds|quarters|fourths|fifths|sixths|sevenths|eighths|ninths|tenths)\b",
    re.I)
EN_SCALE_AFTER_RE =re.compile(r"^\s*(?:hundred|thousand|million|billion|trillion|bn|m)\b", re.I)
EN_WORD_RE = re.compile(
    r"\b(?:" + "|".join(sorted(EN_NUMWORDS | {w: 0 for w in EN_ORDINALS}, key=len, reverse=True))
    + r")\b", re.I)


def parse_en_words(words: list[str]) -> int | None:
    """Valeur d'une suite de mots-nombres anglais ; None si forme non canonique."""
    total, cur, last = 0, 0, None  # last : catégorie du mot précédent
    for w in words:
        if w == "and":
            if last != "scale":
                return None
            last = "and"
            continue
        if w in EN_UNITS:
            if last in ("unit", "teen"):
                return None
            if last == "tens" and EN_UNITS[w] == 0:
                return None
            cur += EN_UNITS[w]
            last = "unit"
        elif w in EN_TEENS:
            if last in ("unit", "teen", "tens"):
                return None
            cur += EN_TEENS[w]
            last = "teen"
        elif w in EN_TENS:
            if last in ("unit", "teen", "tens"):
                return None
            cur += EN_TENS[w]
            last = "tens"
        else:  # échelle
            s = EN_SCALES[w]
            if cur == 0:
                cur = 1  # « hundred » seul, « a hundred »
            if s == 100:
                cur *= 100
            else:
                total += cur * s
                cur = 0
            last = "scale"
    if last == "and":
        return None
    return total + cur


def iter_en(text: str) -> Iterator[tuple[int, str, bool, int]]:
    """Mentions (n, forme, cal, position) dans un texte anglais."""
    # --- mots-nombres : suites maximales séparées par espace simple, tiret ou « and »
    pos = 0
    for m in EN_WORD_RE.finditer(text):
        if m.start() < pos:
            continue
        words, end = [m.group().lower()], m.end()
        while True:
            m2 = re.match(r"(?:\s+and\s+|[ \u00a0]|[-\u2010\u2011])", text[end:end + 6])
            if not m2:
                break
            nxt = EN_WORD_RE.match(text, end + m2.end())
            if not nxt:
                break
            if "and" in m2.group():
                words.append("and")
            words.append(nxt.group().lower())
            end = nxt.end()
        pos = end
        start = m.start()
        if any(w in EN_ORDINALS for w in words):
            continue
        n = parse_en_words(words)
        if n is None or not LO <= n <= HI:
            continue
        before, after = text[max(0, start - 12):start], text[end:end + 16]
        if EN_FRACTION_AFTER_RE.match(after):
            continue  # fraction : « two-thirds », « three quarters »
        cal = bool(MONTH_BEFORE_RE.search(before) or MONTH_AFTER_RE.match(after)
                   or re.match(r"\s*o'clock", after))
        yield n, "mots", cal, start
    # --- chiffres
    yield from iter_digits(text, lang="en")


# --------------------------------------------------------------------------- chinois
ZH_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}
ZH_SCALES = {"十": 10, "百": 100, "千": 1_000, "万": 10**4, "亿": 10**8}
# 廿 (20) et 卅 (30) sont inclus dans les suites pour ne pas lire « 廿二 » comme 2 ;
# ces formes archaïques sont ensuite écartées par parse_zh.
ZH_RUN_RE = re.compile("[" + "".join(ZH_DIGITS) + "".join(ZH_SCALES) + "廿卅]+")
# Classificateurs et unités (texte simplifié) : en chinois, un cardinal devant un nom
# passe normalement par un classificateur ; un numéral isolé d'un seul caractère
# (« 四 » dans « 四川 », « 一 » dans « 统一 ») n'est retenu que s'il en est suivi.
ZH_CLASSIFIERS = set(
    "个位名人口户岁年天月日周次回遍趟下种类样条只头匹本部册卷集篇章节首句字段座栋所家间"
    "项届场支队组对双套批张份层度倍分秒米吨件块辆艘架门枚颗片棵株根道处席票股"
    "省市县区镇村乡号点声步轮局盘季期"
)
# (exclus après audit : 州 河 山 湖 岛 线 路 站 国 角 级 粒 代 任 元, trop souvent dans des
#  noms propres ou des emplois ordinaux : 九州, 两河乡, 四国, 二级, 二代…)
ZH_MULTI_UNITS = ("小时", "公里", "公斤", "公尺", "公顷", "英里", "英尺", "千米", "厘米",
                  "毫米", "平方", "立方", "分钟", "星期", "礼拜", "世纪", "美元", "港元")
ZH_ORDINAL_BEFORE = ("第", "初", "星期", "礼拜", "周")
ZH_ORDINAL_AFTER = ("世纪", "世")  # « 二十世纪 », « 路易十四世 »
# Numéros de règne (« 路易十四 », « 查理十世 ») : ordinaux sans marque
ZH_REGNAL_BEFORE = ("路易", "亨利", "查理", "爱德华", "乔治", "威廉", "腓力", "腓特烈", "卡洛斯",
                    "古斯塔夫", "本笃", "庇护", "格列高利", "克莱孟", "若望", "保禄", "利奥",
                    "费尔南多", "阿方索", "约翰", "詹姆斯", "理查", "拉美西斯", "托勒密", "克里斯蒂安")
ZH_CAL_AFTER = ("月", "日", "号", "时", "点钟")
# Années d'ère (崇祯十六年, 明治四十二年, 民国38年) : calendrier, pas des durées.
ZH_ERAS = ("民国", "昭和", "平成", "明治", "大正", "令和", "光绪", "康熙", "乾隆", "嘉庆",
           "道光", "咸丰", "同治", "宣统", "雍正", "顺治", "崇祯", "万历", "嘉靖", "洪武",
           "永乐", "天启", "正德", "弘治", "成化", "贞观", "开元", "天宝", "至正", "建安",
           "绍兴", "淳熙", "庆长", "宽永", "元禄", "享保", "天保", "文政", "安政", "庆应")
ZH_ERA_GREGORIAN_RE = re.compile(r"年\s*[（(]\s*(?:公元|西元|前)?\s*\d{3,4}")


def zh_is_calendar(text: str, s: int, e: int) -> bool:
    """Contexte calendaire : date, heure, jour de la semaine, année d'ère."""
    after = text[e:e + 12]
    if (after.startswith(ZH_CAL_AFTER) or text[max(0, s - 2):s].endswith(("星期", "礼拜", "周"))
            or text[s - 1:s] == "月"):  # jour après le mois : « 六月三十 »
        return True
    if after.startswith("年"):
        return text[max(0, s - 2):s] in ZH_ERAS or bool(ZH_ERA_GREGORIAN_RE.match(after))
    return False
ZH_SCALE_AFTER = set("百千万亿兆")


def parse_zh(run: str) -> int | None:
    """Valeur d'une suite canonique de numéraux chinois ≤ 99 ; None sinon.

    Formes acceptées : X (一…九, 两), 十, 十X, X十, X十Y (X ≠ 一, 两). Les formes
    approximatives (« 三四 », « 二三十 ») et les nombres ≥ 100 sont écartés.
    """
    if run == "十":
        return 10
    if len(run) == 1:
        return ZH_DIGITS.get(run) or None  # 零/〇 → None ; 廿/卅 seuls → None
    if any(c in run for c in "百千万亿廿卅") or "十" not in run:
        return None
    if run.count("十") != 1 or "两" in run or "零" in run or "〇" in run:
        return None
    a, b = run.split("十")
    if len(a) > 1 or len(b) > 1:
        return None
    tens = ZH_DIGITS[a] if a else 1
    if a == "一":  # « 一十二 » : non standard hors calcul
        return None
    return 10 * tens + (ZH_DIGITS[b] if b else 0)


def iter_zh(text: str) -> Iterator[tuple[int, str, bool, int]]:
    """Mentions (n, forme, cal, position) dans un texte chinois simplifié."""
    for m in ZH_RUN_RE.finditer(text):
        run, s, e = m.group(), m.start(), m.end()
        before, after = text[max(0, s - 2):s], text[e:e + 2]
        if re.search(r"\d$", before) or re.match(r"\d", after):
            continue  # mélange chiffres/caractères (« 5十 »)
        n = parse_zh(run)
        if n is None or not LO <= n <= HI:
            continue
        if before.endswith(ZH_ORDINAL_BEFORE) or after.startswith(ZH_ORDINAL_AFTER):
            continue
        if text[max(0, s - 5):s].endswith(ZH_REGNAL_BEFORE):
            continue
        if run == "十" and after[:1] == "字":
            continue  # « 十字 » : croix (十字架, 红十字会, 十字军)
        if before[-1:] in "从正" and after[:1] == "位":
            continue  # rang de cour japonais « 从五位 »
        if before == "中共" or after == "大代":
            continue  # « 中共十八大 » : 18e congrès (ordinal)
        if text.startswith("分之", e) or (run == "十" and after[:1] == "分" and text[e + 1:e + 2] != "钟"):
            continue  # fraction « 四分之一 » ; adverbe « 十分 » (très), sauf « 十分钟 »
        is_classified = after[:1] in ZH_CLASSIFIERS or after.startswith(ZH_MULTI_UNITS)
        if len(run) == 1 and not is_classified:
            continue
        yield n, "mots", zh_is_calendar(text, s, e), s
    yield from iter_digits(text, lang="zh")


# --------------------------------------------------------------------------- chiffres (commun)
def iter_digits(text: str, lang: str) -> Iterator[tuple[int, str, bool, int]]:
    for m in DIGIT_RE.finditer(text):
        tok, s, e = m.group(), m.start(), m.end()
        if not tok.isdigit() or len(tok) > 2 or tok.startswith("0"):
            continue  # décimal, milliers, heure, date, ≥ 100, « 05 »
        prev, nxt = (text[s - 1] if s else " "), text[e:e + 1]
        # identifiants (« A4 », « COVID-19 », « F-16 »), négatifs, décimales « .5 »
        if (prev.isascii() and prev.isalpha()) or prev in ".,·#№":
            continue
        if prev in "-−–‐":
            prev2 = text[s - 2] if s >= 2 else " "
            if not prev2.isdigit():
                continue  # « COVID-19 », « F-16 », nombre négatif ; « 10-20 » est gardé
        n = int(tok)
        if not LO <= n <= HI:
            continue
        after = text[e:e + 20]
        if lang == "en":
            if re.match(r"(?:st|nd|rd|th)\b", after, re.I):
                continue  # ordinal « 21st »
            if EN_SCALE_AFTER_RE.match(after):
                continue  # « 5 million »
            before = text[max(0, s - 12):s]
            cal = bool(MONTH_BEFORE_RE.search(before) or MONTH_AFTER_RE.match(after)
                       or re.match(r"\s*(?:a\.?m\.?|p\.?m\.?)\b", after, re.I))
        else:
            if nxt in ZH_SCALE_AFTER or text[s - 1:s] == "第" or after.startswith(ZH_ORDINAL_AFTER):
                continue
            cal = zh_is_calendar(text, s, e)
        yield n, "chiffres", cal, s
