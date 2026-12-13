import math
import re
from collections import Counter


STOP_WORDS = set("""
а в во не на по за из от до об обо про при для или и что чтобы как какая какое какие
когда где почему сколько можно нужно есть это этот эта эти тот та те его ее её их мне нам вам
вы мы он она они оно ли бы было были был быть со с к ко но же уже если у о над под между
законом документы документ сведений информации вопросу вопрос ответ какой-либо
""".split())

WORD_RE = re.compile(r"[a-zа-яё0-9]+", re.I)

SUFFIXES = (
    "иями", "ями", "ами", "ого", "ему", "ыми", "ими", "иях",
    "ией", "ий", "ый", "ой", "ая", "яя", "ое", "ее",
    "ов", "ев", "ей", "ах", "ях", "ом", "ем", "ым", "им",
    "ию", "ью", "ия", "ие", "ые", "ую", "юю",
    "а", "я", "ы", "и", "у", "ю", "е",
)


def cut_suffix(word):
    if word.startswith("оплач") or word.startswith("оплат"):
        return "оплат"
    if word.startswith("согласован") or word.startswith("согласовыва"):
        return "согласован"

    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]

    return word


def words(text):
    result = []

    for raw in WORD_RE.findall(text.lower()):
        word = raw.replace("ё", "е")
        if len(word) >= 6 and word.isalpha():
            word = cut_suffix(word)
        result.append(word)

    return result


def build_bm25(chunks):
    tfs = []
    lengths = []
    df = Counter()

    for chunk in chunks:
        text = chunk["document"] + "\n" + chunk["clause"] + "\n" + chunk["text"]
        tokens = words(text)

        freq = Counter(tokens)
        tfs.append(freq)
        lengths.append(len(tokens))

        for term in freq:
            df[term] += 1

    total = len(lengths)
    avg_length = sum(lengths) / total if total else 1.0

    return {
        "chunks": chunks,
        "tfs": tfs,
        "lengths": lengths,
        "df": df,
        "avg_length": avg_length,
    }


def question_terms(question):
    terms = set(words(question)) - STOP_WORDS

    if "договор" in terms and ("пеня" in terms or "пени" in terms or "штраф" in terms):
        terms.add("неустойк")

    return terms


def bm25_scores(model, question):
    terms = question_terms(question)
    count = len(model["chunks"])
    scores = []

    for i in range(count):
        freq = model["tfs"][i]
        length = model["lengths"][i]
        norm = 0.25 + 0.75 * length / model["avg_length"]

        score = 0.0
        for term in terms:
            tf = freq.get(term, 0)
            if tf == 0:
                continue

            df = model["df"].get(term, 0)
            idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
            score += idf * tf * 2.2 / (tf + 1.2 * norm)

        scores.append(score)

    return scores


def search_lexical(model, question, limit=60):
    scores = bm25_scores(model, question)

    ranked = [i for i in range(len(scores)) if scores[i] > 0]
    ranked.sort(key=lambda i: (-scores[i], i))

    return [(i, scores[i]) for i in ranked[:limit]]