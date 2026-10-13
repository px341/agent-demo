"""Transparent local answer and evidence metrics for the two RAG datasets."""
import re
import string
from collections import Counter


def rgb_score(prediction, answer):
    # RGB evalue.py: Chinese whitespace handling and answer-group substring match.
    prediction = prediction.replace(" ", "").lower()
    if "信息不足" in prediction or "insufficient information" in prediction:
        return False
    if not isinstance(answer, list):
        answer = [answer]
    return all(
        any(str(alias).lower() in prediction for alias in group)
        if isinstance(group, list) else str(group).lower() in prediction
        for group in answer
    )


def extract_answer(text):
    match = re.search(r'The answer to the question is "(.*?)"', text)
    return match.group(1) if match else text.strip()


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_score(prediction, answer):
    prediction = extract_answer(prediction)
    # The upstream QA evaluator uses ANY shared whitespace-delimited word,
    # rather than exact match or standard token F1. Report it with an explicit label.
    upstream_hit = bool(set(prediction.lower().split()) & set(answer.lower().split()))
    predicted, gold = normalize(prediction), normalize(answer)
    p_tokens, g_tokens = predicted.split(), gold.split()
    common = sum((Counter(p_tokens) & Counter(g_tokens)).values())
    if not p_tokens or not g_tokens:
        f1 = float(p_tokens == g_tokens)
    elif not common:
        f1 = 0.0
    else:
        precision, recall = common / len(p_tokens), common / len(g_tokens)
        f1 = 2 * precision * recall / (precision + recall)
    return {"exact_match": float(predicted == gold), "token_f1": f1,
            "upstream_word_overlap_hit": float(upstream_hit)}


def compact(text):
    return text.replace(" ", "").replace("\n", "")


def retrieval_score(texts, facts):
    # Same fact-substring matching and official Hits/MAP/MRR definitions.
    gold, retrieved = [compact(f) for f in facts], [compact(t) for t in texts[:10]]
    assert gold
    found = set()
    first = None
    hits4 = False
    ap_sum = 0.0
    for rank, text in enumerate(retrieved, 1):
        matching = {fact for fact in gold if fact in text}
        if matching:
            first = rank if first is None else first
            hits4 |= rank <= 4
            new = matching - found
            found.update(new)
            ap_sum += len(new) / rank
    return {
        "Hits@4": float(hits4), "Hits@10": float(first is not None),
        "MRR@10": 1 / first if first else 0.0,
        "upstream_MAP@10": ap_sum / min(len(gold), 10),
        "evidence_recall@10": sum(f in found for f in gold) / len(gold),
        "all_evidence_coverage@10": float(all(f in found for f in gold)),
    }
