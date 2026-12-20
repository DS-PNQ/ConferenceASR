"""ConfLive ITN: a verbatim copy of OnSpeak47 `backend/streaming_asr/script_lid.py`
(D:/onspeak47-motion; Java twin `asr/ScriptLid.java`). Copy it over again to update; ConfLive
uses only `written_form` (ITN) and `keep_emails`. Its original docstring follows.

Language of a 2e Zipformer transcript, read off the model's own output format.

Port of ConfLive ``app/langid.py``; Java twin ``asr/ScriptLid.java``. The zh-en-vi
model writes every word in its language's script: Chinese as characters, English
in UPPERCASE, Vietnamese in lowercase. So the language is known per word, not
guessed, and costs no model.
"""
from __future__ import annotations

import re
import unicodedata

_CJK = re.compile(r"[㐀-鿿]")
_W = r"[^\W㐀-鿿]"  # word char; CJK is not one: Qwen glues Latin to Chinese ("寄到ANDERSON")
_CAPS_WORD = re.compile(rf"(?<!{_W})[A-Z][A-Z']*(?!{_W})")
_SENTENCE_END = re.compile(r"(^|[.!?]\s)\s*$")  # the "." of X@Y.COM ends no sentence
_UNREADABLE = {("zh", "vi"), ("zh", "en"), ("zh", "ko"), ("vi", "zh"), ("vi", "ko"),
               ("ko", "vi"), ("ko", "en"), ("ko", "zh")}  # (minority, row language)
_SCRIPT = re.compile(r"[㐀-鿿\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")  # first CJK or Hangul char decides


def word_lang(word: str) -> str | None:
    if m := _SCRIPT.search(word):
        return "zh" if _CJK.match(m.group()) else "ko"
    if not any(c.isalpha() for c in word):
        return None  # digits/punctuation say nothing
    return "en" if word.isascii() and word.isupper() else "vi"


def detect(text: str | None) -> str | None:
    """Row language, or None = mixed/unsure (keep the router's label, translate).

    Majority language unless the row also holds words its reader can't read:
    Chinese in a vi/en row, Vietnamese in a zh row.
    """
    n: dict[str, int] = {}
    for w in _CJK.sub(r" \g<0> ", text or "").split():  # one unit per CJK char / vi syllable / en word
        if lang := word_lang(w):
            n[lang] = n.get(lang, 0) + 1
    if not n:
        return None
    dom = max(n, key=n.get)
    if 2 * n[dom] <= sum(n.values()) or any((o, dom) in _UNREADABLE for o in n if o != dom):
        return None
    return dom


def label(text: str | None) -> str | None:
    """detect() for committing the pipeline's language label. Lowercase is the
    catch-all (any non-CAPS Latin reads as vi), so a vi verdict also needs one
    diacritic letter: "o a e o" @0.3 stays unlabelled (the field-log VI-bias
    regression). ponytail: diacritic test, not a lexicon; diacritic-free real
    Vietnamese ("con ga") waits for the acoustic LID instead.
    """
    lang = detect(text)
    if lang == "vi" and not any(c.isalpha() and not c.isascii() for c in text):
        return None
    return lang


def foreign(text: str | None, tgt: str) -> str | None:
    """Most frequent word language other than tgt, None when every word is tgt.
    A row labelled with the target is only a copy when this is None."""
    n: dict[str, int] = {}
    for w in _CJK.sub(r" \g<0> ", text or "").split():
        if (lang := word_lang(w)) and lang != tgt:
            n[lang] = n.get(lang, 0) + 1
    return max(n, key=n.get) if n else None


# Glossary acronyms (Java: Glossary.set fills ScriptLid.keepCaps): one standing alone keeps its caps;
# next to another caps word it is 2e English and lowers as before.
KEEP_CAPS: set[str] = set()
_CAPS_BEFORE = re.compile(rf"(?<!{_W})([A-Z][A-Z']*)[^\w]*$")
_CAPS_AFTER = re.compile(rf"^[^\w]*([A-Z][A-Z']*)(?!{_W})")


def _caps_beside(text: str, start: int, end: int) -> bool:
    """A caps word next to this one that is not itself a glossary acronym ("CCCD, AI" stays)."""
    b, a = _CAPS_BEFORE.search(text[:start]), _CAPS_AFTER.search(text[end:])
    return bool(b and b.group(1) not in KEEP_CAPS or a and a.group(1) not in KEEP_CAPS)


def lower_english(text: str) -> str:
    """Lowercase the ASR's ALL-CAPS English before MT; I and sentence starts capitalized."""
    text = text or ""

    def low(m: re.Match) -> str:
        if m.group() in KEEP_CAPS and not _caps_beside(text, m.start(), m.end()):
            return m.group()
        w = m.group().lower()
        if w == "i" or w.startswith("i'") or _SENTENCE_END.search(text[:m.start()]):
            w = w[0].upper() + w[1:]
        return w
    return _CAPS_WORD.sub(low, text)


_DOT = r"(?:\s+(?:dot|chấm)\s+|\s*\.?\s*点\s*)"  # Qwen writes the dot twice: RONWENAN.点TECH
_LABEL = r"[A-Za-z0-9_-]+"
_LOCAL = rf"(?:{_LABEL}|(?:(?![至到是给向或和及的为在点])[㐀-鿿]){{1,6}})"  # Han: Java LOCAL
_SPOKEN_EMAIL = re.compile(
    rf"(?<!{_W})(?<![.@'-])({_LOCAL}(?:{_DOT}{_LOCAL})*)(?:\s+at\s+|(?<=[㐀-鿿])\s*at\s+|\s*艾特\s*)"
    rf"({_LABEL}(?:{_DOT}{_LABEL})*{_DOT}(?:com|net|org|edu|gov|vn|io|co|info|me))(?!{_W})", re.I)
_WRITTEN_EMAIL = re.compile(r"[A-Za-z0-9_.%+-]+(?:@[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)+")  # a second "@" is a dot
_PHONE_PLUS = re.compile(r"(?:加|(?<!\w)(?:cộng|plus)\s+)(?=\d{9,})", re.I)  # Java PHONE_PLUS
# Vietnamese addresses as Qwen hears them (Java VI_EMAIL)
_VI_STOP = r"(?!(?:qua|là|về|đến|tới|cho|vào|tại|ở|gửi|email|mail|thư|chỉ|hệ|và|hoặc|của|tôi|mình|chấm|dot)\b(?!\s+(?:chấm|dot)\s))"
_VI_WORDS = rf"{_VI_STOP}[\w-]+(?:\s+{_VI_STOP}[\w-]+){{0,3}}?"
_VI_SEP = r"(?:\s+(?:chấm|dot)\s+|\s?\.\s?)"
_VI_EMAIL = re.compile(
    rf"(?<![\w.@'-])({_VI_WORDS}(?:{_VI_SEP}{_VI_WORDS})*?)\s*(?:a\s*c+[aoòóỏõọôồốổỗộ][mn](?:g(?!m))?|a\s*m[oóốô]c)\s*"
    rf"(?:(g[ờừ]?\s?m(?:ai|â|e|ê|ư)\w*)(?:{_VI_SEP}|\s+)com|({_LABEL}(?:{_VI_SEP}{_LABEL})*{_VI_SEP}"
    rf"(?:com|net|org|edu|gov|vn|io|co|info|me)))(?!{_W})", re.I)
_VI_DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
_EN_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_ZH_DIGITS = "零一二三四五六七八九"
_DIGIT_WORD = {w: i for lst in (_VI_DIGITS, _EN_DIGITS) for i, w in enumerate(lst)}
_DIGIT_WORD.update({"bẩy": 7, "oh": 0, "〇": 0, "幺": 1}, **{c: i for i, c in enumerate(_ZH_DIGITS)})
_DIGIT = "(?:(?:double|triple)\\s+)?(?:" + "|".join(_VI_DIGITS + _EN_DIGITS) + "|bẩy|oh)"
_DIGIT_RUN = re.compile(rf"(?<!\w){_DIGIT}(?:[\s,]+{_DIGIT}){{4,}}(?!\w)", re.I)  # 5+ words, = Java
_ZH_RUN = re.compile("(?<![点十百千万亿])[零〇一二三四五六七八九幺]{5,}(?![十百千万亿])")  # 幺二三零六 = 12306

# Numbers are written only in a frame that says what they are (Java: same names). Bare ones stay
# words: "năm ba", "một vài", 一个, 三心二意, 星期一. Vietnamese: dot thousands, comma decimal.
_VI_NUM = {w: _DIGIT_WORD[w] for w in _VI_DIGITS + ["bẩy"]}
_VI_NUM.update({"lăm": 5, "mốt": 1, "tư": 4, "lẻ": 0, "linh": 0, "mười": 10, "mươi": 10, "trăm": 100,
                "nghìn": 1000, "ngàn": 1000, "triệu": 10**6, "tỷ": 10**9, "tỉ": 10**9})
_VI_SCALE = {1000, 10**6, 10**9}
_VW = "|".join(sorted(_VI_NUM, key=len, reverse=True))
_VN = rf"(?:{_VW})(?:\s+(?:{_VW}))*"
_VI_UNIT = r"đồng|đô la|đô(?!\s*thị)|usd|vnđ|vnd|euro|yên|nhân dân tệ|bảng anh"
_VI_AMOUNT = re.compile(rf"(?<!{_W})({_VN})(?:\s+phẩy\s+({_VN}))?\s+(phần trăm|{_VI_UNIT})(?!{_W})", re.I)
_VI_MONTH = "mười một|mười hai|mười|một|hai|ba|bốn|tư|năm|sáu|bảy|bẩy|tám|chín"
_VI_DATE = re.compile(rf"(?<!{_W})ngày\s+({_VN})\s+tháng\s+({_VI_MONTH})(?!{_W})", re.I)
_VI_MONTH_YEAR = re.compile(rf"(?<!{_W})tháng\s+({_VI_MONTH})(?=\s+năm\s+\d{{4}})", re.I)
_VI_YEAR = re.compile(rf"(?<!{_W})năm\s+({_VN})(?!{_W})", re.I)
_VI_TIME = re.compile(rf"(?<!{_W})({_VN})\s+giờ\s+(?:({_VN})(\s+phút)?|rưỡi)(?!{_W})", re.I)
_ZH_NUM = {"〇": 0, "两": 2, "十": 10, "百": 100, "千": 1000, "万": 10**4, "亿": 10**8}
_ZH_NUM.update({c: i for i, c in enumerate(_ZH_DIGITS)})
_ZH_SCALE = {10**4, 10**8}
_ZD = "零〇一二两三四五六七八九"
_ZN = f"[{_ZD}十百千万亿]+"
_ZH_PERCENT = re.compile(rf"百分之({_ZN})(?:点([{_ZD}]+))?")
# ponytail: 元 not before 一二三组里 (二元一次, 三元组, 三元里); add a word when another compound shows up.
_ZH_AMOUNT = re.compile(rf"({_ZN})(?:点([{_ZD}]+)([万亿]?))?(元(?![一二三组里])|块钱|美元|欧元|日元|英镑|港币|韩元)")
_ZH_YEAR = re.compile(rf"({_ZN})年")
_ZH_DATE = re.compile(rf"({_ZN})月({_ZN})([日号])")
_ZH_TIME = re.compile(rf"(上午|下午|早上|晚上|中午|凌晨)?({_ZN})点(?:({_ZN})分|半)")
_ZH_TEMP = re.compile(rf"摄氏({_ZN})度|({_ZN})摄氏度")


def _cardinal(t, scales):
    """Number from digit (0-9), unit (10, 100…) and scale tokens, None if it reads as no number.
    "hai nghìn không trăm hai mươi lăm" = 2025; "ba triệu hai", 一百二 = 3200000, 120."""
    total = sec = num = unit = top = 0
    have = zero = False
    for x in t:
        if x == 0:
            zero = True
        elif x < 10:
            if have:
                return None
            num, have = x, True
        elif x in scales:
            sec += num
            if sec == 0 and total == 0:
                return None
            total = (total + sec) * x if total and x > top else total + sec * x
            top, unit, sec, num, have, zero = x, x, 0, 0, False, False
        else:
            if not have and not zero and x != 10:
                return None
            sec += (num if have or zero else 1) * x
            unit, num, have, zero = x, 0, False, False
    if have and unit >= 100 and not zero:
        num *= unit // 10
    return total + sec + num


def _vi_tokens(s):
    return [_VI_NUM[w] for w in s.lower().split()]


def _vi_cardinal(s):
    """(words before the number, value): "năm hai mươi" = ("năm", 20)."""
    w = s.split()
    for i in range(len(w)):
        v = _cardinal(_vi_tokens(" ".join(w[i:])), _VI_SCALE)
        if v is not None:
            return " ".join(w[:i]), v
    return None


def _digits_or_cardinal(t, scales):
    return "".join(map(str, t)) if all(x < 10 for x in t) else _cardinal(t, scales)


def _vi_amount(m):
    head = _vi_cardinal(m[1])
    if head is None:
        return m[0]
    frac, scale = "", ""
    if m[2]:
        w = m[2].split()
        if _VI_NUM[w[-1].lower()] in _VI_SCALE:
            scale = " " + w.pop()
        frac = _digits_or_cardinal(_vi_tokens(" ".join(w)), _VI_SCALE) if w else None
        if frac is None:
            return m[0]
    num = f"{head[1]:,}".replace(",", ".") + (f",{frac}" if frac else "") + scale
    if m[3].lower() == "phần trăm":
        num += "%"
    elif not m[2] and head[1] < 100:  # "hai đồng nghiệp", "ba đồng"
        return m[0]
    else:
        num += " " + m[3]
    return f"{head[0]} {num}" if head[0] else num


def _vi_date(m):
    head, month = _vi_cardinal(m[1]), _cardinal(_vi_tokens(m[2]), _VI_SCALE)
    return f"{m[0].split()[0]} {head[1]} tháng {month}" if head and not head[0] and 1 <= head[1] <= 31 else m[0]


def _vi_year(m):
    v = _digits_or_cardinal(_vi_tokens(m[1]), _VI_SCALE)
    return f"{m[0].split()[0]} {v}" if v is not None and 1000 <= int(v) <= 2999 else m[0]


def _vi_month_year(m):
    return f"{m[0].split()[0]} {_cardinal(_vi_tokens(m[1]), _VI_SCALE)}"


def _vi_time(m):
    head = _vi_cardinal(m[1])
    mins = 30 if m[2] is None else _cardinal(_vi_tokens(m[2]), _VI_SCALE)
    # "ba giờ hai người": a small number with no "phút" is not the minutes
    if head is None or mins is None or head[1] > 24 or mins > 59 or (m[2] and not m[3] and mins < 10):
        return m[0]
    t = f"{head[1]}h{mins:02d}"
    return f"{head[0]} {t}" if head[0] else t


def _zh(s):
    return _cardinal([_ZH_NUM[c] for c in s], _ZH_SCALE)


def _zh_digits(s):
    return "".join(str(_ZH_NUM[c]) for c in s or "")


def _zh_percent(m):
    v = _zh(m[1])
    return m[0] if v is None else f"{v}.{_zh_digits(m[2])}%" if m[2] else f"{v}%"


def _zh_amount(m):
    s, frac, scale = m[1], _zh_digits(m[2]), m[3] or ""
    if s[-1] in "万亿" and not frac:
        s, scale = s[:-1], s[-1]
    v = _zh(s) if s else None
    if v is None or (v < 2 and not frac and not scale):  # 一元
        return m[0]
    return f"{v}{'.' + frac if frac else ''}{scale}{m[4]}"


def _zh_year(m):
    v = _digits_or_cardinal([_ZH_NUM[c] for c in m[1]], _ZH_SCALE)
    return f"{v}年" if v is not None and 1000 <= int(v) <= 2999 else m[0]


def _zh_date(m):
    mo, d = _zh(m[1]), _zh(m[2])
    return f"{mo}月{d}{m[3]}" if mo and d and 1 <= mo <= 12 and 1 <= d <= 31 else m[0]


def _zh_time(m):
    h = _zh(m[2])
    mins = 30 if m[3] is None else _zh(m[3])
    # 半 needs 下午…; a bare 九点五分 is a score (9.5), 五点零二分 and 十五分 are clock times
    if h is None or mins is None or h > 24 or mins > 59 or (m[3] is None and not m[1]) \
            or (m[3] and not m[1] and mins < 10 and m[3][0] not in "零〇"):
        return m[0]
    return f"{m[1] or ''}{h}:{mins:02d}"


def _zh_temp(m):
    v = _zh(m[1] or m[2])
    return m[0] if v is None else f"{v}°C"


def digit_word(w: str) -> bool:
    """A spoken digit, punctuation aside (Java ScriptLid.digitWord)."""
    return re.sub(r"[.,!?…。！？，]+$", "", w).lower() in _DIGIT_WORD


def number_word(w: str) -> bool:
    """A spoken number word, digit or mươi/trăm/nghìn/... (Java ScriptLid.numberWord)."""
    k = re.sub(r"[.,!?…。！？，]+$", "", w).lower()
    return k in _DIGIT_WORD or k in _VI_NUM


def _ascii(s: str) -> str:
    """Lowercase without diacritics (Java ScriptLid.ascii)."""
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if not unicodedata.combining(c)).replace("đ", "d")


def _digits(run: str) -> str:
    """"không chín một hai, ba bốn năm" → "0912 345"; double/triple repeat the next digit."""
    groups = []
    for g in re.split(r"\s*,[\s,]*", run):
        num, times = "", 1
        for w in g.split():
            w = w.lower()
            if w in ("double", "triple"):
                times = 2 if w == "double" else 3
            else:
                num, times = num + str(_DIGIT_WORD[w]) * times, 1
        groups.append(num)
    num = " ".join(groups)
    return re.sub(r"(.{10})(?=.)", r"\1 ", num) if re.fullmatch(r"(?:0\d{9}){2,}", num) else num


_VI_DAD = re.compile(
    r"(?<!\w)(?:([Cc]ó|[Mm]ua|[Nn]hững|[Mm]ấy|[Đđ]ược|[Cc]ả|[Hh]ơn|[Gg]ần|[Kk]hoảng|[Mm]ột|[Hh]ai|[Bb]ốn|[Nn]ăm) )?([Bb])a "
    r"(?=(?:mẹ|má)(?!\w)(?! con(?!\w))|của(?!\w)|(?:anh|em|chị|tôi|mình)(?:[,.?!]|$| (?:thì|là|nha"
    r"|cũng|vẫn|sẽ|đã|mà|làm|ở|không|đi|năm|nói|bảo|rồi|với|hay|có)(?!\w)))")


_VI_OPENER = re.compile(r"^[^\W\d_](?=[^\W\d_]*(?:[\s,?!]|\.(?![^\W\d_])|$))")


def vi_mt_form(text: str) -> str:
    """Vietnamese MT input only: `ba` = dad not 3, row opener capitalized (Java ScriptLid.viMtForm)."""
    s = _VI_DAD.sub(lambda m: m[0] if m[1] else ("Bố " if m[2] == "B" else "bố "), text)
    s = re.sub(r"^[Aa]i cũng (?!được)", "Mọi người đều ", s)
    word = re.match(r"[^\W\d_]+", s)
    return _VI_OPENER.sub(lambda m: m[0].upper(), s) if word and word[0].islower() else s


_ZH_TA = re.compile(
    r"(她|女|妈|母亲|伯母|姐(?!夫)|妹(?!夫)|老婆|妻|太太|夫人|媳妇|奶奶|外婆|姥姥|阿姨|姑|婶|嫂)"
    r"|(男|爸|父亲|哥|弟|儿子|老公|丈夫|姐夫|妹夫|先生|爷爷|外公|姥爷|叔|伯|舅)"
    r"|(?<![其吉利排])他(?![们人乡日国方处妈])")


def zh_mt_form(text: str, before: str = "") -> str:
    """Chinese MT input only: 他 -> 她 after a female word, here or in the previous commit `before`,
    unless a male word or a kept 他 came first (Java ScriptLid.zhMtForm)."""
    female = male = False

    def step(m):
        nonlocal female, male
        if m[1]:
            female = True
        elif m[2] or not female or male:
            male = True
        else:
            return "她"
        return m[0]

    _ZH_TA.sub(step, before or "")
    return _ZH_TA.sub(step, text)


def pinyin(s: str) -> str:
    """Han to pinyin for addresses; the app uses android.icu (Java ScriptLid.pinyin), Han stays here."""
    return s


def _written_email(m):
    e = m[0].lower()
    at = e.rindex("@")
    return e[:at].replace("@", ".") + e[at:]


def _spoken_email(m):
    address = re.sub(_DOT, ".", f"{m[1]}@{m[2]}", flags=re.I)
    return (re.sub(r"\s+", "", pinyin(address)) if _CJK.search(address) else address).lower()


def written_form(text: str) -> str:
    """Spoken emails, framed numbers and digit runs to written form (Java ScriptLid.writtenForm)."""
    text = _VI_EMAIL.sub(lambda m: _ascii(re.sub(r"\s+", "", re.sub(_VI_SEP, ".", m[1], flags=re.I))) + "@"
                         + ("gmail.com" if m[2] else re.sub(_VI_SEP, ".", m[3], flags=re.I).lower()), text or "")
    text = _SPOKEN_EMAIL.sub(_spoken_email, text)
    text = _WRITTEN_EMAIL.sub(_written_email, text)
    for p, f in ((_VI_AMOUNT, _vi_amount), (_VI_DATE, _vi_date), (_VI_YEAR, _vi_year),
                 (_VI_MONTH_YEAR, _vi_month_year), (_VI_TIME, _vi_time), (_ZH_PERCENT, _zh_percent),
                 (_ZH_AMOUNT, _zh_amount), (_ZH_YEAR, _zh_year), (_ZH_DATE, _zh_date), (_ZH_TIME, _zh_time),
                 (_ZH_TEMP, _zh_temp)):
        text = p.sub(f, text)
    text = _DIGIT_RUN.sub(lambda m: _digits(m[0]), text)
    return _PHONE_PLUS.sub("+", _ZH_RUN.sub(lambda m: _digits(" ".join(m[0])), text))


_EMAIL = re.compile(r"[A-Za-z0-9_.%+-]+@[A-Za-z0-9_-]+(?:\s?\.[A-Za-z0-9_-]+)*")  # ASCII (Java EMAIL)


def keep_emails(src: str, translation: str) -> str:
    """The source's emails copied over the translation's, in order (Java ScriptLid.keepEmails):
    Hy-MT2 rewrites addresses ("anderson.one@gmail.com" -> "Anderson_one@gmail.com")."""
    it = iter(_EMAIL.findall(src or ""))
    return _EMAIL.sub(lambda m: next(it, m[0]), translation) if translation else translation


if __name__ == "__main__":
    assert keep_emails("发票已寄到anderson.one@gmail.com，有问题", "Đã gửi đến Anderson_one@gmail .com. Nếu") \
        == "Đã gửi đến anderson.one@gmail.com. Nếu"
    assert keep_emails("không có email", "x@y.z") == "x@y.z"
    assert detect("hôm nay chúng ta sẽ xem xét ngân sách") == "vi"
    assert detect("THE SECOND RELEASE FIXES THE LEAK") == "en"
    assert detect("我们需要在下个月之前完成") == "zh"
    assert detect("WE NEED TO FINISH THE 测试 BEFORE NEXT MONTH") is None
    assert detect("em thấy cái MEETING này hơi dài") == "vi"
    assert detect("这个 PROJECT 的 DEADLINE 是下周") == "zh"
    assert detect("cái này tiếng trung gọi là 预算 đúng không") is None
    assert detect("THE MEETING IS ABOUT ngân sách") == "en"
    assert detect("THE MEETING IS ABOUT ngân sách quý này") is None
    assert detect("我们 下周 开会 sau đó") is None
    assert detect("") is None and detect("123") is None and detect(None) is None
    assert label("o a e o") is None and label("xin chào các bạn") == "vi"
    assert word_lang("안녕하세요") == "ko" and word_lang("ㅋㅋ") == "ko"  # dev mode 1.2, same vectors as ScriptLidTest
    assert label("오늘 회의는 세 시에 시작합니다") == "ko" and label("이번 PROJECT 마감은 다음 주입니다") == "ko"
    assert detect("chúng ta họp với 김민수 팀장님 vào thứ hai") is None and detect("오늘 회의는 trong phòng") is None
    assert detect("我们和 김민수 开会") is None and foreign("오늘 회의 OK", "vi") == "ko" and foreign("오늘 회의", "ko") is None
    assert label("LET US START") == "en"
    assert vi_mt_form("Đúng là ba anh thì là người") == "Đúng là bố anh thì là người"
    assert vi_mt_form("Ba mẹ anh, ba của em, sợ ba anh, ba em năm nay") == "Bố mẹ anh, bố của em, sợ bố anh, bố em năm nay"
    for three in ("Có ba anh em", "Ba em học sinh mới", "Ba mẹ con tôi", "Ba người", "Có ba em thì", "Hai ba em là"):
        assert vi_mt_form(three) == three, three
    assert vi_mt_form("ai cũng phải ngồi") == "Mọi người đều phải ngồi"
    assert vi_mt_form("ai cũng được") == "Ai cũng được" and vi_mt_form("đó.") == "Đó."
    for keep in ("an@gmail.com là email", "iPhone mới", "abc.com nhé", "123 người", ""):
        assert vi_mt_form(keep) == keep, keep
    assert zh_mt_form("我姐姐是医生，他每天都很忙。") == "我姐姐是医生，她每天都很忙。"
    assert zh_mt_form("他的老师很喜欢他。", "我女儿今年上小学。") == "她的老师很喜欢她。"
    assert zh_mt_form("她是我姐姐。他很忙。") == "她是我姐姐。她很忙。"
    for keep, before in (("我爸爸是医生，他很忙。", ""), ("他是我哥哥。", ""), ("他每天去公园。", "今天天气很好。"),
                         ("他每天去公园。", "我爸爸退休了。"), ("我姐姐的男朋友很帅，他是医生。", ""),
                         ("我姐夫来了，他想见你。", ""), ("我妈妈说其他人都来了，他们很忙。", ""),
                         ("王先生的太太来了，他想见你。", ""), ("他明天来接你。", "他的秘书是张小姐。")):
        assert zh_mt_form(keep, before) == keep, keep
    assert lower_english("I SAW THE MEETING ở Hà Nội") == "I saw the meeting ở Hà Nội"
    assert lower_english("GET DOWN FROM A VERY HAPPY G2. OKAY, I'M SURE I'LL ASK A POST-MATCH QUESTION.") \
        == "Get down from a very happy G2. Okay, I'm sure I'll ask a post-match question."
    assert foreign("MAYBE WE CAN HANG UP LATER bạn nghĩ sao", "en") == "vi"
    assert foreign("LET US START", "en") is None and foreign("", "vi") is None
    assert written_form("gửi file cho tôi qua pos a còng gmail chấm com nhé") == "gửi file cho tôi qua pos@gmail.com nhé"
    assert written_form("Please email me at pos at gmail dot com before 5 p.m.") \
        == "Please email me at pos@gmail.com before 5 p.m."
    assert written_form("Pos at Gmail dot com") == "pos@gmail.com"
    assert written_form("john dot smith at company dot com dot vn") == "john.smith@company.com.vn"
    assert written_form("nguyễn văn an chấm techacong gmail com rất hân hạnh") == "nguyenvanan.tech@gmail.com rất hân hạnh"
    assert written_form("nguyễnvanan.tic accomgmail.com cho") == "nguyenvanan.tic@gmail.com cho"
    assert written_form("Văn an chấm tích a cộng g mươi chấm com cho.") == "vanan.tich@gmail.com cho."
    assert written_form("Nguyên vanan chấm tích a cổng gừmêu chấm com cao dướp chấm dịch vụ a cổng gừmêu chấm com") \
        == "nguyenvanan.tich@gmail.com caoduop.dichvu@gmail.com"
    assert written_form("liên hệ dịch vụ a còng fpt chấm com chấm vn") == "liên hệ dichvu@fpt.com.vn"
    assert written_form("không chín không một hai ba bốn năm sáu bảy không chín tám bảy sáu năm bốn ba hai một") \
        == "0901234567 0987654321"
    assert written_form("nguyễn văn an chấm dứt hợp đồng") == "nguyễn văn an chấm dứt hợp đồng"
    assert written_form("nguyễnvanan tách a còng gmail com cao dướp dịch vụ acong gmail com hoặc liên hệ chấm "
                        "khách trăng acong gmail com") \
        == "nguyenvanantach@gmail.com caoduopdichvu@gmail.com hoặc lienhe.khachtrang@gmail.com"
    for spoken, written in (
            ("tăng mười hai phẩy năm phần trăm", "tăng 12,5%"), ("giảm ba mươi phần trăm", "giảm 30%"),
            ("một trăm phần trăm", "100%"), ("năm trăm nghìn đồng", "500.000 đồng"),
            ("hai triệu ba trăm nghìn đồng", "2.300.000 đồng"), ("ba triệu hai đồng", "3.200.000 đồng"),
            ("ba phẩy năm triệu đồng", "3,5 triệu đồng"), ("một trăm lẻ năm usd", "105 usd"),
            ("hai nghìn không trăm hai mươi lăm đồng", "2.025 đồng"), ("một tỷ hai trăm triệu đồng", "1.200.000.000 đồng"),
            ("ngày ba tháng tư năm hai nghìn không trăm hai mươi lăm", "ngày 3 tháng 4 năm 2025"),
            ("Ngày mười lăm tháng mười hai năm hai không hai lăm", "Ngày 15 tháng 12 năm 2025"),
            ("tháng ba năm hai nghìn", "tháng 3 năm 2000"), ("năm hai nghìn lẻ năm", "năm 2005"),
            ("lúc mười bốn giờ ba mươi phút", "lúc 14h30"), ("hai giờ rưỡi chiều", "2h30 chiều"),
            ("tám giờ chín phút", "8h09"), ("mười giờ mười lăm", "10h15"),
            ("Call oh nine one two three four five six seven eight", "Call 0912345678"),
            ("double five one two three four", "551234"), ("triple nine one two three four", "9991234"),
            ("请拨打零九一二三四五六七八", "请拨打0912345678"), ("可以拨打幺二三零六", "可以拨打12306"),
            ("百分之七十", "70%"), ("百分之三点五", "3.5%"), ("一千二百九十九元", "1299元"), ("三点五万元", "3.5万元"),
            ("五万元", "5万元"), ("一百二十万元", "120万元"), ("三万五千元", "35000元"), ("十三点五美元", "13.5美元"),
            ("二零二四年三月十五日", "2024年3月15日"), ("二〇二四年", "2024年"), ("两千零二十四年", "2024年"),
            ("五点零二分", "5:02"), ("下午三点半", "下午3:30"), ("十点十五分", "10:15"),
            ("今天气温摄氏二十八度", "今天气温28°C"), ("三十八摄氏度", "38°C"),
            ("发票寄到anderson艾特gmail点com", "发票寄到anderson@gmail.com")):
        assert written_form(spoken) == written, (spoken, written_form(spoken))
    for keep in ("một vài người", "năm ba người", "mười mấy người", "hai đồng nghiệp", "ba đô thị", "hai ba bốn năm rồi",
                 "ba giờ hai người", "cuộc họp lúc ba giờ", "mình gặp nhau lúc năm giờ chiều", "hai năm trước", "năm ngoái",
                 "ba tháng tư năm", "one of the five", "a hundred times", "我有一个问题", "看一下", "三心二意", "一年后",
                 "星期一", "十一号五楼", "九点五分", "一点", "一块去", "二元一次方程", "二三年开始", "千万别去", "百分百"):
        assert written_form(keep) == keep, (keep, written_form(keep))
    assert written_form("Số của tôi là không chín một hai ba bốn năm sáu bảy tám.") == "Số của tôi là 0912345678."
    assert written_form("Không chín một hai, ba bốn năm, sáu bẩy tám") == "0912 345 678"
    assert written_form(lower_english("发票已寄到ANDERSON DOT ONE AT GMAIL DOT COM，订单号AB1234CD")) \
        == "发票已寄到anderson.one@gmail.com，订单号AB1234CD"
    # D:\apk34*mail.txt: Qwen's addresses and phones
    assert lower_english("我的邮箱是INFO@MANDARINHQ.COM。") == "我的邮箱是info@mandarinhq.com。"
    assert written_form("也可以发送邮件至RONWENAN.点TECH AT GMAIL.点COM。") == "也可以发送邮件至ronwenan.tech@gmail.com。"
    assert written_form("EMAIL AT DAVID.MILLER@TECH@GMAIL.COM.") == "EMAIL AT david.miller.tech@gmail.com."
    assert written_form("SUPPORT@SERVICES@GMAIL.COM, OR CONTACT@CUSTOMERCARE@GMAIL.COM.") \
        == "support.services@gmail.com, OR contact.customercare@gmail.com."
    assert written_form("电话加八六一三八零零一三八零零零，或加八六一三五八八八八九九九九。") \
        == "电话+8613800138000，或+8613588889999。"
    assert written_form("gọi cộng tám bốn chín không một hai ba bốn năm sáu bảy") == "gọi +84901234567"
    assert written_form("再加一二三四五六") == "再加123456"   # too short for a phone
    assert written_form("发送邮件至如安文安点TECH AT GMAIL点COM，") == "发送邮件至如安文安.tech@gmail.com，"
    assert written_form("服务点科辅AT GMAIL点COM，或科辅点自勋AT GMAIL点COM。") == "服务.科辅@gmail.com，或科辅.自勋@gmail.com。"
    for keep in ("hai ba bốn năm rồi", "I'm at home dot com", "look at the dot", "cuộc họp lúc ba giờ",
                 "mình gặp nhau lúc năm giờ chiều", "pos@gmail.com"):
        assert written_form(keep) == keep, keep
    print("script_lid OK")


# ---- ConfLive addition (not in OnSpeak47's file: keep it when copying the file over again)
_MIXED_CASE = re.compile(r"[A-Z][a-z]")


def mt_form(text: str, src: str | None, before: str = "") -> str:
    """MT input as OnSpeak47's orchestrator builds it: CAPS English lowercased, then the
    Vietnamese / Chinese rewrites (`before` = the previous committed row, for 他/她).
    Only a Zipformer row (no mixed-case word) is lowercased: Cohere writes normal case,
    where CAPS words are acronyms (CEO, GPU) and stay."""
    s = text if _MIXED_CASE.search(text or "") else lower_english(text)
    return vi_mt_form(s) if src == "vi" else zh_mt_form(s, before) if src == "zh" else s


if __name__ == "__main__":  # python -m app.itn: OnSpeak47's checks above, then these
    assert mt_form("THE MEETING IS AT NOON", "en") == "The meeting is at noon"
    assert mt_form("Our CEO met the GPU team.", "en") == "Our CEO met the GPU team."
    assert mt_form("ba tôi nói ai cũng phải đi họp", "vi") == "Bố tôi nói ai cũng phải đi họp"
    assert mt_form("他说明天来", "zh", "我妈妈昨天打电话") == "她说明天来"
    print("mt_form OK")
