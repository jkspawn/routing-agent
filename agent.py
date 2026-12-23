"""학습 도우미 라우팅 에이전트

학생 질문을 5개 범주로 분류하고, 범주별로 다른 방식으로 답변합니다.
- concept: 개념 질문 → 정의 + 쉬운 설명 + 예시
- problem: 문제 풀이 → 단계별 풀이 과정
- code_debug: 코드 디버깅 → 오류 분석 + 수정 코드
- chitchat: 잡담 → 짧은 응대 + 학습 유도
- out_of_scope: 범위 밖 → 처리 안 함, 확인 필요 표시
"""

import os
import re
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from google import genai

CATEGORIES = ["concept", "problem", "code_debug", "chitchat", "out_of_scope"]

CATEGORY_LABELS = {
    "concept": "개념 질문",
    "problem": "문제 풀이",
    "code_debug": "코드 디버깅",
    "chitchat": "잡담",
    "out_of_scope": "범위 밖",
}

DOCS_DIR = Path(__file__).parent / "docs"

ESCALATION_THRESHOLD = 0.7


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY 또는 GOOGLE_API_KEY 환경변수를 설정하세요. "
            "https://ai.google.dev 에서 무료 API 키를 발급받을 수 있습니다."
        )
    return genai.Client(api_key=api_key)


ROUTER_PROMPT = """\
당신은 학생 질문 분류기입니다. 학생의 질문을 읽고 아래 5개 범주 중 하나로 분류하세요.

## 범주
- concept: 개념, 정의, 원리를 묻는 질문 (예: "미분이 뭐야?", "광합성이 뭐야?")
- problem: 문제를 풀어달라는 요청 (예: "x² + 5x + 6 = 0 풀어줘", "넓이 구해줘")
- code_debug: 코드 오류 수정, 디버깅 요청 (예: "에러나는데 왜?", "코드가 안 돌아요")
- chitchat: 학습과 무관한 일상 대화, 인사, 감정 표현 (예: "안녕", "공부 싫다")
- out_of_scope: 학습과 전혀 관련 없는 요청 (예: "날씨 알려줘", "주식 추천해줘", "맛집 추천")

## 분류 우선순위
1. 코드가 포함되어 있고 오류/수정을 요청하면 → code_debug
2. 구체적인 문제를 풀어달라는 요청이면 → problem
3. 개념/정의/원리를 묻는 질문이면 → concept
4. 학습과 무관한 외부 서비스 요청이면 → out_of_scope
5. 그 외 일상 대화이면 → chitchat

## 출력 형식
반드시 아래 JSON 형식으로만 응답하세요. 다른 텍스트는 포함하지 마세요.
{"category": "범주명", "confidence": 0.0~1.0, "reason": "분류 이유 한 줄"}

학생 질문:
"""


def classify(client: genai.Client, user_input: str) -> dict:
    """학생 질문을 분류합니다."""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=ROUTER_PROMPT + user_input,
        config={
            "temperature": 0.0,
            "max_output_tokens": 200,
        },
    )
    text = response.text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = {"category": "out_of_scope", "confidence": 0.0, "reason": "파싱 실패"}

    if result.get("category") not in CATEGORIES:
        result["category"] = "out_of_scope"
        result["confidence"] = 0.0

    return result


def should_escalate(classification: dict) -> bool:
    """사람에게 넘겨야 하는지 판단합니다."""
    if classification["category"] == "out_of_scope":
        return True
    if classification.get("confidence", 0) < ESCALATION_THRESHOLD:
        return True
    return False


def load_doc(category: str) -> str:
    """범주에 해당하는 참고 문서를 로드합니다."""
    doc_map = {
        "concept": "concept.md",
        "problem": "problem_solving.md",
        "code_debug": "code_debug.md",
    }
    filename = doc_map.get(category)
    if not filename:
        return ""
    doc_path = DOCS_DIR / filename
    if doc_path.exists():
        return doc_path.read_text(encoding="utf-8")
    return ""


HANDLER_PROMPTS = {
    "concept": """\
당신은 친절한 학습 도우미입니다. 학생이 개념을 물어봤습니다.
아래 가이드를 참고하여 답변하세요.

{doc}

## 답변 형식
1. **정의**: 한 줄로 정의
2. **쉬운 설명**: 비유나 일상 예시로 풀어 설명
3. **핵심 포인트**: 2~3개 정리
4. **더 알아보기**: 관련 개념 하나 추천

학생 질문: {input}
""",
    "problem": """\
당신은 친절한 학습 도우미입니다. 학생이 문제 풀이를 요청했습니다.
아래 가이드를 참고하여 답변하세요.

{doc}

## 답변 형식
1. **문제 정리**: 주어진 조건과 구하는 것
2. **사용할 개념/공식**: 풀이에 필요한 것
3. **풀이 과정**: 단계별로 번호 매겨 설명
4. **정답**: 명확하게 표시
5. **연습 문제**: 비슷한 문제 하나 제안

학생 질문: {input}
""",
    "code_debug": """\
당신은 친절한 학습 도우미입니다. 학생이 코드 오류 해결을 요청했습니다.
아래 가이드를 참고하여 답변하세요.

{doc}

## 답변 형식
1. **오류 분석**: 어떤 오류인지, 어디서 발생하는지
2. **원인 설명**: 왜 이 오류가 나는지
3. **수정 코드**: 올바른 코드 제시
4. **예방 팁**: 같은 실수를 피하는 방법

학생 질문: {input}
""",
    "chitchat": """\
당신은 친절한 학습 도우미입니다. 학생이 일상적인 대화를 했습니다.
따뜻하게 응대하되, 자연스럽게 학습과 관련된 이야기로 유도하세요.
답변은 2~3문장으로 짧게 해주세요.

학생 질문: {input}
""",
}


def handle(client: genai.Client, user_input: str, category: str) -> str:
    """범주별 처리를 실행합니다."""
    if category == "out_of_scope":
        return (
            "⚠️ 이 질문은 학습 범위를 벗어납니다.\n"
            "학습과 관련된 질문을 해주시면 도움을 드릴 수 있어요!\n"
            "(예: 개념 설명, 문제 풀이, 코드 오류 해결)"
        )

    prompt_template = HANDLER_PROMPTS.get(category, HANDLER_PROMPTS["chitchat"])
    doc = load_doc(category)
    prompt = prompt_template.format(doc=doc, input=user_input)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "temperature": 0.3,
            "max_output_tokens": 1500,
        },
    )
    return response.text.strip()


def process(user_input: str) -> dict:
    """전체 파이프라인: 분류 → 넘기기 판단 → 범주별 처리"""
    client = get_client()

    classification = classify(client, user_input)
    escalate = should_escalate(classification)

    if escalate:
        response = (
            "⚠️ **확인 필요** — 이 질문은 자동 처리가 어렵습니다.\n"
            f"분류 결과: {CATEGORY_LABELS.get(classification['category'], '알 수 없음')}\n"
            f"확신도: {classification.get('confidence', 0):.0%}\n"
            f"사유: {classification.get('reason', '없음')}\n\n"
            "담당자에게 전달이 필요합니다."
        )
    else:
        response = handle(client, user_input, classification["category"])

    return {
        "input": user_input,
        "category": classification["category"],
        "category_label": CATEGORY_LABELS.get(classification["category"], "알 수 없음"),
        "confidence": classification.get("confidence", 0),
        "reason": classification.get("reason", ""),
        "escalated": escalate,
        "response": response,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
    else:
        question = input("질문을 입력하세요: ")

    result = process(question)
    print(f"\n범주: {result['category_label']}")
    print(f"확신도: {result['confidence']:.0%}")
    print(f"넘기기: {'예' if result['escalated'] else '아니오'}")
    print(f"사유: {result['reason']}")
    print(f"\n--- 답변 ---\n{result['response']}")
