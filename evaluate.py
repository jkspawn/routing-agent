"""평가 코드: 라우터 정확도 측정 및 범주별 처리 결과 채점"""

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from agent import classify, handle, get_client, CATEGORIES, CATEGORY_LABELS
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


DATA_PATH = Path(__file__).parent / "data" / "evalset.csv"


def load_evalset(split: str = None) -> list[dict]:
    rows = []
    with open(DATA_PATH, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if split and row["split"] != split:
                continue
            rows.append(row)
    return rows


def evaluate_router(split: str = "dev") -> dict:
    """라우터 분류 성능을 평가합니다."""
    client = get_client()
    data = load_evalset(split)

    y_true = []
    y_pred = []
    details = []

    print(f"\n{'='*60}")
    print(f"라우터 평가 ({split}, {len(data)}건)")
    print(f"{'='*60}")

    for i, row in enumerate(data):
        if i > 0 and i % 14 == 0:
            print("  (rate limit 대기 60초...)")
            time.sleep(60)
        result = classify(client, row["input"])
        predicted = result["category"]
        expected = row["expected_category"]

        y_true.append(expected)
        y_pred.append(predicted)

        status = "✓" if predicted == expected else "✗"
        details.append(
            {
                "id": row["id"],
                "input": row["input"][:40],
                "expected": expected,
                "predicted": predicted,
                "confidence": result.get("confidence", 0),
                "correct": predicted == expected,
            }
        )
        print(f"  {status} [{row['id']}] {row['input'][:35]}... → {predicted} (기대: {expected}, 확신: {result.get('confidence', 0):.0%})")

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", labels=CATEGORIES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)

    print(f"\n--- 결과 ---")
    print(f"정확도: {acc:.1%}")
    print(f"Macro F1: {f1_macro:.3f}")

    print(f"\n--- 혼동 행렬 ---")
    header = "예측→  " + "  ".join(f"{c[:8]:>8}" for c in CATEGORIES)
    print(header)
    for i, cat in enumerate(CATEGORIES):
        row_str = f"{cat[:8]:<8} " + "  ".join(f"{cm[i][j]:>8}" for j in range(len(CATEGORIES)))
        print(row_str)

    print(f"\n--- 분류 보고서 ---")
    print(classification_report(y_true, y_pred, labels=CATEGORIES, target_names=[CATEGORY_LABELS[c] for c in CATEGORIES], zero_division=0))

    errors = [d for d in details if not d["correct"]]
    if errors:
        print(f"\n--- 오분류 사례 ({len(errors)}건) ---")
        for e in errors:
            print(f"  [{e['id']}] \"{e['input']}...\"")
            print(f"      기대: {e['expected']} → 예측: {e['predicted']} (확신: {e['confidence']:.0%})")

    return {
        "split": split,
        "count": len(data),
        "accuracy": acc,
        "f1_macro": f1_macro,
        "confusion_matrix": cm.tolist(),
        "details": details,
        "errors": errors,
    }


GRADER_PROMPT = """\
당신은 학습 도우미의 답변 품질을 채점하는 평가자입니다.

## 채점 기준
1. must_include (필수 포함): 답변에 반드시 포함되어야 하는 내용입니다. 각 항목이 답변에 포함되어 있는지 확인하세요.
2. must_not_include (포함 금지): 답변에 포함되면 안 되는 내용입니다. 각 항목이 답변에 없는지 확인하세요.
3. 답변이 질문에 적절하게 대답하고 있는지 전반적으로 평가하세요.

## 입력 정보
- 학생 질문: {input}
- 분류된 범주: {category}
- 답변: {response}
- 필수 포함 항목: {must_include}
- 포함 금지 항목: {must_not_include}

## 출력 형식 (JSON만 출력하세요)
{{"score": 1~5, "must_include_met": true/false, "must_not_include_met": true/false, "feedback": "평가 의견 한 줄"}}
"""


def evaluate_responses(split: str = "dev", max_items: int = None) -> list[dict]:
    """범주별 처리 결과를 채점합니다."""
    import re

    client = get_client()
    data = load_evalset(split)
    if max_items:
        data = data[:max_items]

    results = []

    print(f"\n{'='*60}")
    print(f"답변 품질 평가 ({split}, {len(data)}건)")
    print(f"{'='*60}")

    for row in data:
        time.sleep(5)
        classification = classify(client, row["input"])
        category = classification["category"]

        if category == "out_of_scope" or classification.get("confidence", 0) < 0.7:
            response_text = "확인 필요 (에스컬레이션)"
        else:
            time.sleep(5)
            response_text = handle(client, row["input"], category)

        time.sleep(5)

        prompt = GRADER_PROMPT.format(
            input=row["input"],
            category=category,
            response=response_text[:1000],
            must_include=row.get("must_include", ""),
            must_not_include=row.get("must_not_include", ""),
        )

        grading_response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config={"temperature": 0.0, "max_output_tokens": 300},
        )

        text = grading_response.text.strip()
        text = re.sub(r"^```json\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        try:
            grade = json.loads(text)
        except json.JSONDecodeError:
            grade = {"score": 0, "must_include_met": False, "must_not_include_met": False, "feedback": "채점 실패"}

        result = {
            "id": row["id"],
            "input": row["input"][:40],
            "expected_category": row["expected_category"],
            "predicted_category": category,
            "score": grade.get("score", 0),
            "must_include_met": grade.get("must_include_met", False),
            "must_not_include_met": grade.get("must_not_include_met", False),
            "feedback": grade.get("feedback", ""),
        }
        results.append(result)

        status = "✓" if grade.get("score", 0) >= 4 else "△" if grade.get("score", 0) >= 3 else "✗"
        print(f"  {status} [{row['id']}] 점수:{grade.get('score',0)}/5 | 필수포함:{grade.get('must_include_met')} | 금지미포함:{grade.get('must_not_include_met')} | {grade.get('feedback','')[:50]}")

    scores = [r["score"] for r in results]
    avg_score = sum(scores) / len(scores) if scores else 0
    print(f"\n평균 점수: {avg_score:.1f}/5")
    print(f"필수 포함 충족률: {sum(1 for r in results if r['must_include_met'])}/{len(results)}")
    print(f"금지 미포함 충족률: {sum(1 for r in results if r['must_not_include_met'])}/{len(results)}")

    return results


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    mode = sys.argv[2] if len(sys.argv) > 2 else "all"

    if mode in ("router", "all"):
        router_results = evaluate_router(split)

    if mode in ("response", "all"):
        response_results = evaluate_responses(split)
