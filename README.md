# 📚 학습 도우미 라우팅 에이전트

학생의 질문을 자동으로 분류하고, 범주에 맞는 방식으로 답변하는 라우팅 에이전트입니다.

## 범주별 처리

| 범주 | 설명 | 처리 방식 | 참고 문서 |
|------|------|-----------|-----------|
| 📖 개념 질문 | 정의, 원리를 묻는 질문 | 정의 → 쉬운 설명 → 예시 | concept.md |
| ✏️ 문제 풀이 | 문제를 풀어달라는 요청 | 단계별 풀이 과정 | problem_solving.md |
| 🐛 코드 디버깅 | 코드 오류 수정 요청 | 오류 분석 → 수정 코드 | code_debug.md |
| 💬 잡담 | 일상 대화 | 짧은 응대 + 학습 유도 | - |
| 🚫 범위 밖 | 학습 무관 요청 | 확인 필요 표시 (사람에게 넘김) | - |

## 데모 화면

![데모 화면](images/demo_concept.jpg)

## 실행 방법

```bash
# 1. 패키지 설치
pip install -r requirements.txt

# 2. API 키 설정 (.env 파일 생성)
cp .env.example .env
# .env 파일에 Gemini API 키 입력 (https://ai.google.dev 에서 무료 발급)

# 3. 데모 실행
streamlit run app.py

# 4. 평가 실행
python evaluate.py dev all       # 조정용 평가
python evaluate.py holdout all   # holdout 평가
```

## 프로젝트 구조

```
├── agent.py              # 라우터 + 넘기기 + 범주별 처리
├── evaluate.py            # 평가셋 채점 (정확도, F1, 혼동행렬, 답변 품질)
├── app.py                 # Streamlit 데모 화면
├── data/evalset.csv       # 평가셋 30건 (dev 20 / holdout 10)
├── docs/                  # 범주별 참고 문서
├── images/                # 데모 화면 캡처
├── REPORT.md              # 프로젝트 보고서
└── requirements.txt
```

## 성능

- 라우터 정확도: dev 100%, holdout 100%
- Macro F1: 1.000
- 답변 품질: 평균 5.0/5

자세한 내용은 [REPORT.md](REPORT.md)를 참고하세요.
