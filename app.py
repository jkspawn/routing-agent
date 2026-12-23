"""학습 도우미 라우팅 에이전트 - Streamlit 데모 화면"""

import streamlit as st
from agent import process, CATEGORY_LABELS

st.set_page_config(page_title="학습 도우미", page_icon="📚", layout="wide")

st.title("📚 학습 도우미 라우팅 에이전트")
st.markdown(
    "학생의 질문을 자동으로 분류하고, 범주에 맞는 방식으로 답변합니다. "
    "개념 설명, 문제 풀이, 코드 디버깅, 잡담을 구분하며 범위 밖 질문은 사람에게 넘깁니다."
)

st.divider()

examples = {
    "개념 질문": "미분이 뭐야? 고등학교 수학 시간에 배운다는데 하나도 모르겠어",
    "문제 풀이": "x² + 5x + 6 = 0 풀어줘",
    "코드 디버깅": "파이썬에서 for i in range(10) print(i) 하면 에러나는데 왜?",
    "잡담": "안녕! 오늘 공부하기 싫다ㅠㅠ",
    "범위 밖": "주식 추천 좀 해줘",
}

col_input, col_result = st.columns([1, 1])

with col_input:
    st.subheader("질문 입력")
    selected_example = st.selectbox(
        "예시 질문 선택 (또는 직접 입력)",
        ["직접 입력"] + list(examples.keys()),
    )

    if selected_example == "직접 입력":
        user_input = st.text_area("질문을 입력하세요:", height=120, placeholder="예: 재귀함수가 뭐야?")
    else:
        user_input = st.text_area(
            "질문을 입력하세요:",
            value=examples[selected_example],
            height=120,
        )

    submit = st.button("질문하기", type="primary", use_container_width=True)

with col_result:
    st.subheader("처리 결과")

    if submit and user_input.strip():
        with st.spinner("분석 중..."):
            try:
                result = process(user_input.strip())

                meta_col1, meta_col2, meta_col3 = st.columns(3)
                with meta_col1:
                    cat_emoji = {
                        "concept": "📖",
                        "problem": "✏️",
                        "code_debug": "🐛",
                        "chitchat": "💬",
                        "out_of_scope": "🚫",
                    }
                    emoji = cat_emoji.get(result["category"], "❓")
                    st.metric("분류 범주", f"{emoji} {result['category_label']}")

                with meta_col2:
                    conf = result["confidence"]
                    st.metric("확신도", f"{conf:.0%}")

                with meta_col3:
                    if result["escalated"]:
                        st.metric("넘기기", "⚠️ 확인 필요")
                    else:
                        st.metric("넘기기", "✅ 자동 처리")

                st.caption(f"분류 사유: {result['reason']}")
                st.divider()

                if result["escalated"]:
                    st.warning(result["response"])
                else:
                    st.markdown(result["response"])

            except Exception as e:
                st.error(f"오류가 발생했습니다: {e}")

    elif submit:
        st.warning("질문을 입력해주세요.")
    else:
        st.info("왼쪽에서 질문을 입력하고 '질문하기' 버튼을 누르세요.")

st.divider()
with st.expander("범주별 처리 방식 안내"):
    st.markdown("""
| 범주 | 처리 방식 | 출력 형식 | 참고 문서 |
|------|-----------|-----------|-----------|
| 📖 개념 질문 | 정의 → 쉬운 설명 → 예시 | 개념 카드 형태 | concept.md |
| ✏️ 문제 풀이 | 문제 분석 → 단계별 풀이 → 정답 | 번호 매긴 풀이 | problem_solving.md |
| 🐛 코드 디버깅 | 오류 분석 → 원인 → 수정 코드 | 오류 설명 + 코드 블록 | code_debug.md |
| 💬 잡담 | 간단 응대 후 학습 유도 | 짧은 대화 | 없음 |
| 🚫 범위 밖 | 처리 안 함 | 확인 필요 표시 | 없음 |
""")
