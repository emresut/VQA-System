import re

_CLASS_ALIASES = {
    "forest": ["forest", "orman", "ağaçlık", "ormanlık", "ormanlık alan"],
    "water":  ["water", "su", "göl", "birikinti", "gölcük", "nehir", "ırmak", "su birikintisi", "sulak alan"],
    "rocky":  ["rocky", "taş", "kaya", "kayalık", "stone", "rock", "taşlık", "taşlık alan"],
    "soil":   ["soil", "toprak", "çamur", "toprak alan", "kum", "topraklık alan"],
}


_INTENT_KEYWORDS = {
    "percentages": [
        "yüzdelik", "yüzde", "percent", "percentage", "oran", "yüzdelikleri", "dağılım", "distribution"
    ],
    "presence": [
        "var mı", "görünüyor mu", "mevcut mu", "is there", "present"
    ],
    "time_range": [
        "ne zaman", "hangi zamanda", "hangi anda", "hangi saniyede", "zaman aralığı",
        "nerede", "hangi kısım", "hangi bölüm", "hangi frame", "hangi kare",
        "when", "where", "time range", "timestamp", "başlangıç", "bitiş"
    ],
    "sequence": [
        "sırasıyla", "sirasiyla", "sıra", "order", "sequence", "hangi önce", "ilk", "önce"
    ],
    "dominant": [
        "baskın", "dominant", "daha çok", "hangisi baskın", "en çok", "major"
    ],
}

def _contains_any(text: str, phrases) -> bool:
    return any(p in text for p in phrases)

def _find_targets_in_text(text: str, class_names):
    found = []
    for cname in class_names:
        aliases = _CLASS_ALIASES.get(cname, [cname])
        for a in aliases:
            if re.search(r"\b" + re.escape(a) + r"\b", text):
                found.append(cname)
                break
    return found

def _extract_percentage(text: str):
    m = re.search(r"(\d{1,3})\s*%", text)
    if m:
        return int(m.group(1))
    return None

def parse_question(question: str, class_names):
    q = question.lower().strip()
    targets = _find_targets_in_text(q, class_names)

    intent = None
    meta = {}

    if _contains_any(q, _INTENT_KEYWORDS["percentages"]):
        intent = "percentages"
        pct = _extract_percentage(q)
        if pct is not None:
            meta["requested_percentage"] = pct

    elif _contains_any(q, _INTENT_KEYWORDS["presence"]):
        intent = "presence"

    elif _contains_any(q, _INTENT_KEYWORDS["time_range"]):
        intent = "time_range"

    elif _contains_any(q, _INTENT_KEYWORDS["sequence"]):
        intent = "sequence"

    elif _contains_any(q, _INTENT_KEYWORDS["dominant"]):
        intent = "dominant"

    else:
        # default is percentages
        intent = "percentages"

    if not targets:
        targets = class_names.copy()
    
    return {"intent": intent, "targets": targets, "meta": meta}




"""
import re

_CLASS_ALIASES = {
    "forest": ["forest", "orman", "ağaçlık", "ormanlık"],
    "water":  ["water", "su", "göl", "birikinti", "gölcük", "nehir", "ırmak"],
    "rocky":  ["rocky", "taş", "kaya", "kayalık", "stone", "rock"],
    "soil":   ["soil", "toprak", "çamur", "soil"]
}

def _find_targets_in_text(text, class_names):
    found = []
    for cname in class_names:
        aliases = _CLASS_ALIASES.get(cname, [cname])
        for a in aliases:
            if re.search(r"\b" + re.escape(a) + r"\b", text):
                found.append(cname)
                break
    return found

def _extract_percentage(text):
    m = re.search(r"(\d{1,3})\s*%", text)
    if m:
        return int(m.group(1))
    return None

def _contains_any(text, words):
    return any(w in text for w in words)


def parse_question(question, class_names):
    q = question.lower()
    targets = _find_targets_in_text(q, class_names)

    where_words = ["nerede", "hangi kısım", "hangi bölüm", "hangi frame", "hangi kare", "hangi bölgede", "hangi alanda", "where"]
    when_words = ["ne zaman", "hangi zamanda", "hangi anda", "hangi saniyede", "which time", "when", "zaman aralığı"]
    which_first_words = ["hangi önce", "hangi önce geliyor", "ilk", "önce", "which comes first", "which first"]
    which_last_words = ["son", "hangi sonra", "hangi sonra geliyor", "sonra", "which last"]
    dominant_words = ["daha ağır", "daha baskın", "dominant", "daha çok", "hangisi baskın", "hangisi daha çok", "baskın"]
    percentages_words = ["yüzdelik", "yüzde", "percent", "percentage", "oran", "yüzdelikleri"]
    sequence_words = ["sırasıyla", "sirasiyla", "sıra", "order", "sequence"]
    presence_words = ["var mı", "görünüyor mu", "var mı bu videoda", "mevcut mu"]
    compare_words = ["daha önce", "önce mi", "sonra mı", "hangisi önce", "hangisi sonra"]
    duration_words = ["ne kadar süre", "kaç saniye", "süre", "duration"]

    intent = None
    meta = {}

    if _contains_any(q, percentages_words):
        intent = "percentages"
        pct = _extract_percentage(q)
        if pct is not None:
            meta["requested_percentage"] = pct

    elif _contains_any(q, when_words):
        intent = "when"

    elif _contains_any(q, where_words):
        intent = "where"

    elif _contains_any(q, which_first_words):
        intent = "which_first"

    elif _contains_any(q, which_last_words):
        intent = "which_last"

    elif _contains_any(q, sequence_words):
        intent = "sequence"

    elif _contains_any(q, presence_words):
        intent = "presence"

    elif _contains_any(q, compare_words):
        intent = "which_first"

    elif _contains_any(q, dominant_words):
        intent = "dominant"

    elif _contains_any(q, duration_words):
        intent = "duration"

    else:
        # en kötü ihtimalle percentages versin.
            intent = "percentages"

    if not targets:
        targets = class_names.copy()

    return {"intent": intent, "targets": targets, "meta": meta}
"""