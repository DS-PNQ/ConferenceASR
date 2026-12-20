"""Language of a Zipformer transcript, read off the model's own output format.

The zh-en-vi model writes every word in its language's script: Chinese as characters,
English in UPPERCASE, Vietnamese in lowercase. So the language is known per word, not
guessed. Cohere writes normal case, so a plain ASCII word (`card`, also `xin`) says
nothing alone: it joins Vietnamese when enough of the row's Latin words carry Vietnamese
letters (VI_MARKED), else English. A code-switched row that holds a script some reader can't read
(`WE NEED THE 测试 BEFORE NEXT MONTH`) returns None, so every target is translated;
lingua had called that one `en` and copied 测试 into the English row untranslated.
"""
from __future__ import annotations

import re

_CJK = re.compile(r"[㐀-鿿]")
_KANA = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
_HANGUL = re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")
_UNIT_CHAR = re.compile(r"[㐀-鿿\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f]")  # one unit each: Han, kana


def word_lang(word: str) -> str | None:
    if _HANGUL.search(word):
        return "ko"  # OnSpeak47 ScriptLid: Hangul is Korean (Cohere writes it; Zipformer can't)
    if _KANA.search(word):
        return "ja"
    if _CJK.search(word):
        return "zh"  # Han; joins ja in a row that has kana (Japanese kanji)
    if not any(c.isalpha() for c in word):
        return None  # digits/punctuation say nothing
    if word.isascii():
        return "en" if word.isupper() else "?"  # Zipformer: English is UPPERCASE; Cohere: unknown
    return "vi"


# share of a row's Latin words with Vietnamese letters (ơ, đ, tones) above which plain ASCII
# words are Vietnamese too. Vietnamese prose runs ~60 %; an English row with a name ~25 %.
VI_MARKED = 0.3


def detect(text: str) -> str | None:
    """Row language for the copy shortcut; None = translate every target.

    The copy goes to the majority language unless the row also holds words its reader
    can't read: Chinese in a vi/en row, Vietnamese in a zh row. Latin-script minorities
    stay in the copy: English terms in vi/zh speech are how people talk, and the ASR's
    stray Vietnamese fillers in English speech (`sau đó`, `là`, 3 of 7 rows of two
    English ads) would otherwise cost an en->en MT call each.
    """
    n: dict[str, int] = {}
    for w in _UNIT_CHAR.sub(r" \g<0> ", text or "").split():  # one unit per CJK char / vi syllable / en word
        if lang := word_lang(w):
            n[lang] = n.get(lang, 0) + 1
    if "ja" in n and "zh" in n:
        n["ja"] += n.pop("zh")  # kanji in a row with kana: Japanese, not a Chinese minority
    amb = n.pop("?", 0)
    if amb:
        vi = n.get("vi", 0)
        side = "vi" if vi and vi / (vi + amb) >= VI_MARKED else "en"
        n[side] = n.get(side, 0) + amb
    if not n:
        return None
    dom = max(n, key=n.get)
    if 2 * n[dom] <= sum(n.values()) or any((o, dom) in _UNREADABLE for o in n if o != dom):
        return None
    return dom


# (minority, row language): ko as OnSpeak47's ScriptLid; ja the same way. English terms in a
# zh/ko/ja row stay in the copy, as they do in vi rows.
_CJK_LANGS = ("zh", "ko", "ja")
_UNREADABLE = {("zh", "vi"), ("zh", "en"), ("vi", "zh")} | {
    (a, b) for a in _CJK_LANGS for b in ("vi", "en", *_CJK_LANGS) if a != b} | {("vi", "ko"), ("vi", "ja")}


if __name__ == "__main__":
    assert detect("hôm nay chúng ta sẽ xem xét ngân sách") == "vi"
    assert detect("THE SECOND RELEASE FIXES THE LEAK") == "en"
    assert detect("我们需要在下个月之前完成") == "zh"
    assert detect("WE NEED TO FINISH THE 测试 BEFORE NEXT MONTH") is None
    assert detect("em thấy cái MEETING này hơi dài") == "vi"  # English term: vi row stays a copy
    assert detect("这个 PROJECT 的 DEADLINE 是下周") == "zh"
    assert detect("WE NEED TO FINISH THE 测试工作 BEFORE 下个月") == "zh"  # en 6 < zh 7
    assert detect("cái này tiếng trung gọi là 预算 đúng không") is None  # vi + zh
    assert detect("THE MEETING IS ABOUT ngân sách") == "en"  # Latin minority: copy
    assert detect("THE MEETING IS ABOUT ngân sách quý này") is None  # no majority
    assert detect("我们 下周 开会 sau đó") is None  # vi in a zh row
    assert detect("") is None and detect("123") is None
    # Cohere: normal case, punctuated
    assert detect("I would like to renew my citizen card.") == "en"
    assert detect("Xin vui lòng cho tôi biết khí xử lý.") == "vi"
    assert detect("I met Nguyễn yesterday at the office.") == "en"
    assert detect("Chúng ta cần thêm thuật ngữ vào bảng chú giải trước buổi họp.") == "vi"
    # Korean / Japanese (Cohere output)
    assert detect("다음 분기에는 겹치는 음성의 화자 표시에 집중하겠습니다.") == "ko"
    assert detect("会議は午後3時に始まります。資料を事前に確認してください。") == "ja"
    assert detect("来半期は重なった音声のラベルに集中します。") == "ja"
    assert detect("我们的延迟已经降到一秒以内。") == "zh"  # Han without kana stays Chinese
    assert detect("이번 GPU 서버는 빠릅니다") == "ko"  # English term: ko row stays a copy
    assert detect("hôm nay 회의 có ngân sách quý này") is None  # Korean in a vi row: translate all
    assert detect("このPROJECTの締め切りは来週です") == "ja"
    print("langid OK")
