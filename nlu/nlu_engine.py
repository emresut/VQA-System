import json
import re
from rapidfuzz import process
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer



BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "intent_examples.json", "r", encoding="utf-8") as f:
    INTENT_EXAMPLES = json.load(f)

with open(BASE_DIR / "class_synonyms.json", "r", encoding="utf-8") as f:
    CLASS_SYNONYMS = json.load(f)


EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def build_vocab(intent_examples):
    vocab = set()

    for examples in intent_examples.values():
        for example in examples:
            clean_example = re.sub(r"[^\w\sçğıöşü]", " ", example.lower(), flags=re.UNICODE)
            words = clean_example.split()

            for word in words:
                if len(word) >= 4:
                    vocab.add(word)

    return list(vocab)


VOCAB = build_vocab(INTENT_EXAMPLES)

def correct_word(word: str) -> str:
    if len(word) < 4:
        return word

    result = process.extractOne(word, VOCAB)

    if result is None:
        return word

    match, score, _ = result

    if score >= 78:
        return match

    return word


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\sçğıöşü]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    corrected_words = [correct_word(word) for word in words]

    return " ".join(corrected_words)


def contains_phrase(text: str, phrase: str) -> bool:
    text = f" {normalize_text(text)} "
    phrase = f" {normalize_text(phrase)} "
    return phrase in text


class IntentEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.intent_examples = self._flatten_intent_examples(INTENT_EXAMPLES)
        self.example_texts = [item["text"] for item in self.intent_examples]
        self.example_embeddings = self._encode(self.example_texts)

    def _flatten_intent_examples(self, intent_examples: Dict[str, List[str]]) -> List[Dict]:
        flat = []
        for intent, examples in intent_examples.items():
            for ex in examples:
                flat.append({
                    "intent": intent,
                    "text": normalize_text(ex)
                })
        return flat

    def _encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    def detect_intent(
        self,
        question: str,
        confidence_threshold: float = 0.70
    ) -> Tuple[str, float, List[Dict]]:
        q = normalize_text(question)
        q_emb = self._encode([q])[0]

        scored = []
        for item, emb in zip(self.intent_examples, self.example_embeddings):
            sim = float(np.dot(q_emb, emb))
            scored.append({
                "intent": item["intent"],
                "example": item["text"],
                "score": sim
            })

        scored.sort(key=lambda x: x["score"], reverse=True)

        best = scored[0]
        best_intent = best["intent"]
        best_score = best["score"]

        if best_score < confidence_threshold:
            return "unknown", best_score, scored[:5]

        return best_intent, best_score, scored[:5]


_INTENT_ENGINE = IntentEmbedder()


def extract_targets(question: str, class_names: List[str]) -> List[str]:
    q = normalize_text(question)
    found = []

    for class_name in class_names:
        aliases = CLASS_SYNONYMS.get(class_name, [class_name])
        aliases = sorted(aliases, key=len, reverse=True)

        for alias in aliases:
            if contains_phrase(q, alias):
                found.append(class_name)
                break

    return found



def validate_intent_targets(intent: str, targets: List[str], class_names: List[str]) -> Tuple[str, List[str]]:
    """
    Intent ile target yapısı uyumlu mu kontrol eder.

    Kurallar:
    - presence: tam 1 target bekler
    - time_range: tam 1 target bekler
    - dominant: target yoksa tüm class'lar olabilir
    - percentages: target yoksa tüm class'lar olabilir
    - sequence: target yoksa tüm class'lar olabilir
    - order_compare: TAM 2 target bekler
    """

    # Presence için tam 1 class daha güvenli
    if intent == "presence":
        if len(targets) != 1:
            return "unknown", targets

    # Time range için tam 1 class daha güvenli
    if intent == "time_range":
        if len(targets) != 1:
            return "unknown", targets

    # Order compare için tam 2 class zorunlu
    if intent == "order_compare":
        if len(targets) != 2:
            return "unknown", targets

    # Dominant / percentages / sequence için target yoksa tüm class'lar kullanılabilir
    if intent in ["dominant", "percentages", "sequence"]:
        if not targets:
            return intent, class_names.copy()

    return intent, targets



def parse_question(question: str, class_names: List[str]) -> Dict:
    intent, confidence, top_matches = _INTENT_ENGINE.detect_intent(question)
    targets = extract_targets(question, class_names)

    if not targets:
        targets = class_names.copy()


    #return intent, float(round(confidence, 4))
   
    return {
            "intent": intent,
            "targets": targets,
            "meta": {
                "intent_confidence": float(round(confidence, 4)),
                "top_intent_matches": top_matches
            }
        }


if __name__ == "__main__":
    test_questions = [
    # dominant
    ("Videoda en baskın doğal unsur hangisi?", "dominant"),
    ("Baskın olan doğal unsur ne?", "dominant"),
    ("Baskın olan doğral unsur ne?", "dominant"),
    ("Bu videoda en yoğun görülen sınıf hangisi?", "dominant"),
    ("Ana doğal unsur hangisi?", "dominant"),
    ("En fazla görülen unsur nedir?", "dominant"),
    ("Videoda ağırlıklı olarak ne var?", "dominant"),
    ("En çok bulunan şey hangisi?", "dominant"),

    # percentages
    ("Doğal unsurların dağılımı nedir?", "percentages"),
    ("Videodaki sınıf oranlarını söyler misin?", "percentages"),
    ("Hangi doğal unsur ne kadar var?", "percentages"),
    ("Videonun yüzdelik dağılımı nedir?", "percentages"),
    ("Yüzde nedir videoda?", "percentages"),
    ("Yüzdelk dağılım nasıl?", "percentages"),
    ("Dağılm nasıl?", "percentages"),
    ("Doğal unsur oranları ne durumda?", "percentages"),

    # presence
    ("Videoda su var mı?", "presence"),
    ("Bu videoda ormanlık alan görünüyor mu?", "presence"),
    ("Kayalık bölge mevcut mu?", "presence"),
    ("Topraklık alan videoda bulunuyor mu?", "presence"),
    ("Sulak alan var mıdır?", "presence"),
    ("Varmıdır orman?", "presence"),
    ("Kayalik alan var mi?", "presence"),
    ("Videoda çıplak toprak bulunuyor mu?", "presence"),

    # time_range
    ("Sulak alan hangi saniyelerde görünüyor?", "time_range"),
    ("Ağaçlık alan ne zaman ortaya çıkıyor?", "time_range"),
    ("Taşlık alan hangi saniyelerde gözüküyor?", "time_range"),
    ("Çıplak toprak videonun hangi kısmında var?", "time_range"),
    ("Ormanlık alan videonun hangi bölümünde ortaya çıkıyor?", "time_range"),
    ("Su videonun neresinde belirgin?", "time_range"),
    ("Kayalık alan hangi karelerde görünüyor?", "time_range"),
    ("Topraklık alan ne zmn çıkıyor?", "time_range"),

    # sequence
    ("Videodaki doğal unsurları sırasıyla söyler misin?", "sequence"),
    ("Doğal unsurlar hangi sırayla ortaya çıkıyor?", "sequence"),
    ("Videodaki unsurları sırayla açıklar mısın?", "sequence"),
    ("Hangi doğal unsur önce beliriyor?", "sequence"),
    ("Sınıfların görünme sırası nasıl?", "sequence"),
    ("Unsurların sırası ne?", "sequence"),
    ("Önce hangi doğal unsur görünüyor?", "sequence"),
    ("Sıralama ver", "sequence"),

    # order_compare
    ("Su mu daha önce ormanlık alan mı?", "order_compare"),
    ("Su mu daha sonra orman mı?", "order_compare"),
    ("Önce su mu geliyor orman mı?", "order_compare"),
    ("Orman mı önce görünüyor su mu?", "order_compare"),
    ("Taşlık alan mı daha önce beliriyor toprak mı?", "order_compare"),
    ("Toprak mı daha sonra ortaya çıkıyor kayalık alan mı?", "order_compare"),
    ("Su ile orman arasında hangisi önce görünüyor?", "order_compare"),
    ("Kayalık alan suya göre sonra mı geliyor?", "order_compare"),

    # unknown olması beklenenler
    ("Video", "unknown"),
    ("Default", "unknown"),
    ("Ne seviyede?", "unknown"),
    ("Bunu açıklar mısın?", "unknown"),
    ("Model iyi mi?", "unknown"),
    ("Su mu önce geliyor?", "unknown"),  # tek class olduğu için order_compare kabul edilmemeli
    ("Su mu orman mı kayalık alan mı daha önce geliyor?", "unknown"),  # üç class
    ("Orman hakkında bilgi ver", "unknown"),
]

   
   
    class_names = ["forest", "water", "rocky", "soil"]

    for question, expected in test_questions:
        result = parse_question(question, class_names)
        predicted = result["intent"]

        status = "OK" if predicted == expected else "FAIL"

        print(f"{status} | expected={expected:13s} | predicted={predicted:13s} | question={question}")

"""
    q = "baskın olan doğral unsur ne?"
    result = parse_question(q, ["forest", "water", "rocky", "soil"])
    print(result["intent"],"\n")
    print(result["meta"]["intent_confidence"],"\n")
    for item in result["meta"]["top_intent_matches"]:
        print(item)
"""

"""
    for q in test_questions:
        result = parse_question(q, class_names)
        print(f"\nSoru: {q}")
        print(result,"\n")
"""