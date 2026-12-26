
import re
import unicodedata
import jieba


STOPWORDS = {
    "的", "了", "吗", "呢", "啊",
    "是", "有", "在", "和", "与",
    "我", "你", "请问", "有没有",
    "是否", "可以", "哪些", "什么",
    "病例", "类似", "患者", "历史",
    "没有",
}


MEDICAL_WORDS = [
    "高血压",
    "腰椎间盘突出",
    "颈椎病",
    "抑郁症",
    "流行性感冒",
    "呼吸道感染",
    "咽喉疼痛",
    "血压升高",
    "下肢麻木",
]

for word in MEDICAL_WORDS:
    jieba.add_word(word)


def tokenize(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()

    words = jieba.lcut_for_search(text)

    result = []

    for word in words:
        word = word.strip()

        if not word or word in STOPWORDS:
            continue

        if not re.fullmatch(
            r"[\u4e00-\u9fffA-Za-z0-9]+", word
        ):
            continue

        result.append(word)

    return result


def tokenize_document(text):
    return " ".join(tokenize(text))


def tokenize_query(text):
    return list(dict.fromkeys(tokenize(text)))


if __name__ == "__main__":
    text = "普通感冒一般会有哪些症状？"
    print(tokenize_query(text))
