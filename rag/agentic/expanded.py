"""Conservative local evidence checks for the P6 public teaching corpus."""
import re
from dataclasses import replace

from .state import Analysis, Assessment

TOPICS = {
    "普通感冒": "普通感冒|伤风", "高血压": "高血压|血压没问题",
    "抑郁症": "抑郁症|抑郁障碍", "流感": "季节性流感|流感",
    "慢阻肺": "慢性阻塞性肺病|慢阻肺", "糖尿病": "糖尿病", "哮喘": "哮喘",
}
# Each intent has separate question and document patterns. Neither sees qrels.
RULES = {
    "表现": ("表现|症状|征象", "(?:表现|症状)(?:包括|有|为|是)"),
    "病因": ("病因|什么引起", "病因包括|由.+导致"),
    "风险因素": ("增加.*风险|风险因素", "风险因素包括"),
    "并发症": ("并发症", "并发症可|并发症包括"),
    "传播": ("传播|传染途径", "时传播|途径包括"),
    "潜伏期": ("潜伏期|感染.*多久.*症状", "潜伏期通常"),
    "诱因": ("诱因|诱发", "诱因"),
    "睡眠影响": ("睡眠", "影响睡眠"),
    "生活影响": ("影响.*生活", "影响学习|影响工作"),
    "预防": ("预防", "预防或延缓|预防手段"),
    "相关健康问题": ("健康问题", "发生.+风险较高"),
    "定义": ("是什么[，,]|什么疾病|指的是什么|胰岛素", "是一种"),
    "情绪区别": ("短暂.*波动", "短暂.*波动不同"),
    "血压判断": ("如何判断|判断方法|只凭|排除|感觉|不难受|没有不舒服|(?:没有|无)(?:明显)?症状", "血压测量.*专业评估"),
}
UNSUPPORTED = re.compile("住院天数|生存率|多少种|价格|遗传吗|肺结核|病程|剂量|治疗|用药|手术")


def analyze(question):
    found = []
    for topic, pattern in TOPICS.items():
        match = re.search(pattern, question)
        if match:
            found.append((match.start(), topic))
    found.sort()
    aspects = []
    for i, (start, topic) in enumerate(found):
        part = question[start:found[i + 1][0]] if i + 1 < len(found) else question[start:]
        if len(found) == 1:
            part = question
        if not any(re.search(p, part) for p, _ in RULES.values()):
            part = question[found[-1][0]:]
        intents = [key for key, (p, _) in RULES.items() if re.search(p, part)]
        if topic != "高血压" and "血压判断" in intents:
            intents.remove("血压判断")
        if "血压判断" in intents or "潜伏期" in intents:
            intents = [k for k in intents if k != "表现"]
        if "定义" in intents and any(s in part for s in ("症状是什么，", "表现是什么，")):
            intents.remove("定义")
        aspects.extend(f"{topic}·{key}" for key in intents or ["未知"])
    if not found or UNSUPPORTED.search(question):
        aspects.append("未知")
    mode = "keyword" if len(aspects) == 1 and aspects[0].endswith("·表现") else "hybrid"
    return Analysis(tuple(aspects), mode, " ".join(topic for _, topic in found))


def assess(question, analysis, evidence):
    supports = {}
    for key in analysis.aspects:
        topic, _, aspect = key.partition("·")
        if topic not in TOPICS or aspect not in RULES:
            continue
        for item in evidence:
            text = item["text"]
            if topic not in text or not re.search(RULES[aspect][1], text):
                continue
            if aspect == "血压判断" and not (
                "没有明显症状" in text and "无法判断" in text
            ):
                continue
            if aspect == "预防" and topic == "糖尿病" and not re.search("[2二]型", question):
                continue
            supports[key] = item["citation_id"]
            break
    return Assessment(supports)


def rewrite(question, analysis, missing):
    if any("未知" in a for a in missing):
        return question
    terms = " ".join(k.replace("·", " ") for k in missing)
    return terms + " " + question


def extract(question, evidence):
    # Keep verbatim facts, grouped in question order. Cite each supported fragment once.
    support = assess(question, analyze(question), evidence).supports
    by_id = {e["citation_id"]: e["text"] for e in evidence}
    return "\n\n".join(f"{by_id[cid]}[{cid}]" for cid in dict.fromkeys(support.values()))


def check_extract(answer, citations):
    """Every local sentence must equal its referenced text, including negation."""
    from .verification import pair_claims
    pairs = pair_claims(answer, citations)
    return bool(pairs) and all(p["claim"].strip().rstrip("。") == p["evidence"].strip().rstrip("。")
                               for p in pairs)


def upgrade(deps):
    return replace(deps, analyze=analyze, assess=assess, rewrite=rewrite, generate=extract,
                   check_support=check_extract)
