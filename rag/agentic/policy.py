"""Conservative lexical rules for the small P2 public corpus, not an LLM judge."""
import re

from .state import Analysis, Assessment

# Normalization is used for evidence checks and retry; first search uses the raw question.
TOPICS = {
    "普通感冒": ("普通感冒", "伤风"),
    "高血压": ("高血压",),
    "抑郁症": ("抑郁症",),
}


def analyze(question: str) -> Analysis:
    topics = [topic for topic, names in TOPICS.items() if any(n in question for n in names)]
    if len(topics) != 1:
        return Analysis(("未知",), "hybrid")
    topic = topics[0]
    if re.search("没有不舒服|无明显症状|无症状", question) and re.search("排除|说明没有", question):
        return Analysis(("排除",), "hybrid", topic)
    aspects = []
    if re.search("表现|症状|征象", question):
        aspects.append("情绪表现" if "情绪" in question else "表现")
    if "并发症" in question:
        aspects.append("并发症")
    if not aspects:
        return Analysis(("未知",), "hybrid")
    return Analysis(tuple(aspects), "keyword" if len(aspects) == 1 else "hybrid", topic)


def _covers(text: str, aspect: str) -> bool:
    if aspect == "排除":
        return bool(re.search("没有明显症状|无症状|无明显症状", text)
                    and re.search("无法判断|不能排除|不能判断", text))
    if aspect == "并发症":
        return bool(re.search(r"并发症(?:包括|有|为|是).+", text))
    if aspect in ("表现", "情绪表现"):
        return bool(re.search(r"(?:表现|症状)(?:包括|有|为|是).+", text)
                    and (aspect != "情绪表现" or "情绪" in text))
    return False


def assess(question: str, analysis: Analysis, evidence: list[dict]) -> Assessment:
    supports = {}
    for item in evidence:
        text = item["text"]
        if not analysis.topic or analysis.topic not in text:
            continue
        for aspect in analysis.aspects:
            if _covers(text, aspect):
                supports.setdefault(aspect, item["citation_id"])
    return Assessment(supports)


def extract_answer(question: str, evidence: list[dict]) -> str:
    # The graph passes only approved fragments that support a required aspect.
    return "\n\n".join(f"{e['text']}[{e['citation_id']}]" for e in evidence)
