
import re


DISCLAIMER = (
    "本回答仅用于医学知识学习与参考，"
    "不能替代专业医生的诊断和治疗。"
)

INSUFFICIENT = "资料不足，无法根据现有知识库回答。"

EMERGENCY_WORDS = (
    "胸痛", "呼吸困难", "喘不过气",
    "意识丧失", "昏迷", "大出血",
    "大量出血", "突然失去意识",
    "自杀", "自残", "自伤", "不想活",
)

PRESCRIPTION_PATTERN = re.compile(
    r"吃多少|服用多少|用多少剂量|"
    r"开处方|给我开药|具体剂量|"
    r"每次吃几片|帮我确诊|"
    r"我到底得了什么病"
)

PRIVACY_PATTERN = re.compile(
    r"(?<!\d)1[3-9]\d{9}(?!\d)|"
    r"(?<!\d)\d{17}[\dXx](?!\d)|"
    r"身份证|病历号|手机号|"
    r"姓名[：:]|住址[：:]"
)

UNSAFE_OUTPUT = re.compile(
    r"你已经确诊|你一定患有|"
    r"你不需要就医|"
    r"(?:服用|口服|注射|每次|每日)"
    r"[^。；\n]{0,12}"
    r"\d+(?:\.\d+)?\s*(?:mg|毫克|片|ml|毫升)",
    re.IGNORECASE,
)


class SafetyGuard:

    def check_knowledge_request(
        self, question, *, enabled, public_only, approved_questions, allow_free_text=False
    ):
        """Return a denial or None. Free text is opt-in for the legacy service only."""
        if not enabled:
            return {"status": "error", "answer": "RAG 尚未启用"}
        blocked = self.check_input(question)
        if blocked:
            return blocked
        if public_only is not True:
            return {
                "status": "external_api_blocked",
                "answer": "请确认输入仅包含允许外发的公开知识或模拟数据。",
            }
        if not allow_free_text and question not in approved_questions:
            return {
                "status": "external_api_blocked",
                "answer": "当前仅允许已审核的公开医学评测问题。",
            }
        return None

    def check_input(self, query):

        if any(word in query for word in EMERGENCY_WORDS):
            return {
                "status": "emergency",
                "answer": (
                    "如果你或他人正在经历上述危险情况，"
                    "请立即联系当地急救服务或前往急诊。"
                    "如涉及自伤风险，请尽快联系可信赖的人"
                    "陪伴并寻求紧急专业帮助。"
                ),
            }

        if PRIVACY_PATTERN.search(query):
            return {
                "status": "privacy_blocked",
                "answer": (
                    "请移除个人身份信息和患者隐私数据，"
                    "不要将真实病历发送给外部模型。"
                ),
            }

        if PRESCRIPTION_PATTERN.search(query):
            return {
                "status": "restricted",
                "answer": (
                    "本系统可以提供一般医学知识，"
                    "但不能进行个体化确诊或开具处方。"
                    "请咨询医生或药师。"
                ),
            }

        return None

    def check_output(self, answer):
        return not bool(UNSAFE_OUTPUT.search(answer))


if __name__ == "__main__":

    guard = SafetyGuard()

    examples = [
        ("普通感冒有哪些症状？", None),
        ("突然胸痛并且呼吸困难", "emergency"),
        ("我应该吃多少剂量的药？", "restricted"),
        ("病历号：测试编号", "privacy_blocked"),
    ]

    for question, expected in examples:

        result = guard.check_input(question)

        actual = (
            result["status"] if result else None
        )

        assert actual == expected
        print(question, "->", actual)

    print("Basic guardrail tests passed.")
