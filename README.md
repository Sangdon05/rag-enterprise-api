# rag-enterprise-api

## 1. 개요

RAG(Retrieval-Augmented Generation) 실습 과제입니다. 강의에서 다룬 실습 내용을 **FastAPI 기반 API로 구현**해서, 각 실습 단계를 엔드포인트 호출로 직접 실행하고 결과를 확인할 수 있게 만들었습니다.

| 실습 | 주제 | 주요 내용 | API Prefix |
|---|---|---|---|
| 실습 1 | 사내 규정 챗봇 | 청킹 전략 비교, 해시 기반 증분 인덱싱, 부서 필터·유사도 임계값 검색, 출처 인용 답변 | `/v1/chatbot` |
| 실습 2 | 활동 로그 기반 하이브리드 상품 추천 | 한국어 상품 카탈로그(1,000건) 적재, BM25 + Vector 하이브리드 검색(RRF), 활동 로그 기반 쿼리 재작성, LLM 리랭킹·압축 | `/v1/recommend` |
| 실습 3 | RAGAS 정량 평가 및 회귀 검증 | Golden QA 평가셋, RAGAS 지표 측정, 실패 원인 진단, 개선 전후(Vector only ↔ Hybrid+Rerank) 회귀 비교 | `/v1/evaluations` |

### 기술 스택
- **Python 3.13**, 패키지 관리 **uv**
- **FastAPI** / Uvicorn
- **LangChain** (langchain-openai, langchain-postgres)
- **PostgreSQL + pgvector** (벡터 스토어, Docker Compose로 실행)
- **rank-bm25** (키워드 검색), **RAGAS** (평가)
- LLM: `gpt-6-luna` / Embedding: `text-embedding-3-small`

### 아키텍처: FSD (Feature-Sliced Design)

이 프로젝트는 **FSD(Feature-Sliced Design)** 구조를 따릅니다. 코드를 기술 계층(controllers/services/models)으로 나누지 않고, **기능(feature) 단위의 슬라이스**로 나눕니다. 실습 하나가 슬라이스 하나이고, 그 실습에 필요한 API·스키마·비즈니스 로직이 모두 한 폴더 안에 있습니다.

```
.
├── main.py                     # [app 레이어] 앱 조립: 라우터 등록, 예외 핸들러, lifespan 초기화
├── feature/                    # [feature 레이어] 실습별 독립 슬라이스
│   ├── chatbot/                #   [실습 1] 사내 규정 챗봇
│   │   ├── router.py           #     API 진입점 (/v1/chatbot)
│   │   ├── schemas.py          #     요청/응답·메타데이터 모델
│   │   ├── chunker.py          #     문서 로딩·청킹·SHA-256 해시 부여
│   │   ├── indexer.py          #     해시 비교 기반 증분 인덱싱
│   │   ├── retriever.py        #     부서 필터 + 임계값 벡터 검색
│   │   └── generator.py        #     출처 인용 답변 생성 (Structured Output)
│   ├── recommend/              #   [실습 2] 하이브리드 상품 추천
│   │   ├── router.py           #     API 진입점 (/v1/recommend)
│   │   ├── schemas.py
│   │   ├── catalog_loader.py   #     상품 카탈로그 배치 적재
│   │   ├── bm25_retriever.py   #     BM25 키워드 검색
│   │   ├── hybrid_rrf.py       #     BM25 + Vector 가중 RRF 융합
│   │   ├── query_rewriter.py   #     활동 로그 기반 쿼리 재작성
│   │   └── reranker.py         #     LLM 리랭킹 및 맥락 압축
│   └── evaluation/             #   [실습 3] RAGAS 평가
│       ├── router.py           #     API 진입점 (/v1/evaluations)
│       ├── schemas.py
│       ├── dataset_builder.py  #     Golden QA 평가셋 + 파이프라인 출력 수집
│       ├── metrics_runner.py   #     RAGAS 지표 계산
│       ├── failure_analyzer.py #     실패 유형 분류·처방 생성
│       └── regression_service.py #   단일 평가 / 개선 전후 회귀 비교
├── shared/core/                # [shared 레이어] 특정 기능에 속하지 않는 공통 인프라
│   ├── config.py               #   환경 변수 설정
│   ├── vector_store.py         #   LLM·Embedding·PGVector·DB 커넥션 팩토리
│   ├── schemas.py              #   공통 응답 포맷 APIResponse
│   ├── exceptions.py           #   공통 예외 계층
│   ├── exception_handler.py    #   전역 예외 핸들러
│   └── logger.py               #   로거 설정
└── data/                       # 실습용 샘플 데이터 (사내 규정, 상품 카탈로그, 평가셋)
```

**레이어 규칙**
| 레이어 | 역할 | 의존 방향 |
|---|---|---|
| `app` (`main.py`) | 슬라이스를 조립해 하나의 애플리케이션으로 구성 | → feature, shared |
| `feature` | 실습(기능) 단위 슬라이스. `router.py`가 공개 진입점이고, 나머지 모듈은 슬라이스 내부 구현 | → shared |
| `shared` | 비즈니스 지식이 없는 공통 인프라 | 상위 레이어를 참조하지 않음 |

- 의존성은 **위에서 아래로만** 흐릅니다 (`app → feature → shared`).
- 슬라이스는 원칙적으로 서로 독립적입니다. 예외로 `evaluation`은 평가 대상인 `recommend` 파이프라인(`hybrid_rrf`, `query_rewriter`, `reranker`)을 직접 호출합니다.
- 새 실습을 추가할 때는 `feature/<이름>/`에 슬라이스를 만들고 `main.py`에 라우터만 등록하면 됩니다.

## 2. 환경 설정

### 2-1. 사전 요구사항
- Python 3.13 이상
- [uv](https://docs.astral.sh/uv/)
- Docker / Docker Compose
- OpenAI API Key

### 2-2. 의존성 설치
```bash
uv sync
```

### 2-3. 환경 변수 (`.env`)
`.env.example`을 복사해 `.env`를 만들고 `OPENAI_API_KEY`를 채웁니다. (`.env`는 git에 올라가지 않습니다.)

```bash
cp .env.example .env
```

| 변수 | 기본값 | 설명 |
|---|---|---|
| `OPENAI_API_KEY` | - | OpenAI API 키 (**필수**) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | 임베딩 모델 |
| `LLM_PROVIDER` | `openai` | `init_chat_model`에 전달하는 LLM 공급자 |
| `LLM_MODEL` | `gpt-6-luna` | 답변 생성·쿼리 재작성·리랭킹·RAGAS 평가에 쓰는 LLM |
| `REASONING_EFFORT` | `none` | 추론 강도. **`none`만 허용** (다른 값이면 서버 시작 시 오류) |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `postgres` | Docker Compose로 띄우는 PostgreSQL 계정·DB |
| `POSTGRES_PORT` | `5432` | 호스트에 노출할 PostgreSQL 포트 |
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5432/postgres` | 애플리케이션이 접속할 DB URL (위 값과 맞춰야 함) |
| `CHATBOT_COLLECTION` | `company_policies` | 실습 1 벡터 컬렉션 이름 |
| `RECOMMEND_COLLECTION` | `product_catalog` | 실습 2 벡터 컬렉션 이름 |
| `LOGGING_MODE` | `info` | 로그 레벨 (`info` / `debug`) |
| `LOGGER_NAME` | `rag-api` | 기본 로거 이름 |

> **LLM 출력 고정 설정**
> 같은 입력에 대해 최대한 같은 결과가 나오도록 LLM은 `temperature=0`, `reasoning_effort=none`으로 고정합니다 (`shared/core/vector_store.py`의 `get_llm()`).
> `gpt-6-luna`는 `reasoning_effort`가 `none`일 때만 `temperature=0`을 받고, `low` 이상이면 `temperature`는 기본값 1만 허용합니다(400 오류). 그래서 `REASONING_EFFORT`는 `none`만 허용합니다.
> RAGAS 평가에서도 같은 LLM을 쓰며, RAGAS가 temperature를 덮어쓰지 않도록 `bypass_temperature=True`를 설정했습니다.

### 2-4. PostgreSQL + pgvector 실행 (Docker Compose)
```bash
docker compose up -d
docker compose ps        # STATUS가 healthy인지 확인
```
- 이미지: `pgvector/pgvector:pg18` (컨테이너 이름 `rag-postgres`)
- 포트는 `127.0.0.1:5432`에만 바인딩되어 외부에서 접근할 수 없습니다.
- 데이터는 `pgdata` 볼륨(`/var/lib/postgresql`)에 저장되어 컨테이너를 재시작해도 유지됩니다.
- 이미 5432 포트를 쓰는 다른 PostgreSQL(pgvector 확장 포함)이 있다면 그것을 그대로 써도 됩니다. 이 경우 compose는 띄우지 말고 `DATABASE_URL`만 맞춰 주세요.
- pgvector 확장(`vector`)은 애플리케이션이 처음 시작할 때 LangChain `PGVector`가 자동으로 생성합니다.

```bash
docker compose down      # 중지
docker compose down -v   # 중지 + 벡터 데이터 초기화
```

## 3. 실행 방법

### 3-1. 서버 실행
```bash
uv run uvicorn main:app --reload
```
서버가 시작되면 샘플 사내 규정 문서(`data/hr_policy.txt`, `data/security_guide.txt`)를 만들고 PGVector 컬렉션을 초기화합니다.

- Swagger UI: http://localhost:8000/docs
- 모든 요청 Body에 기본값이 들어 있어서, Swagger에서 **Try it out → Execute**만 눌러도 실습을 진행할 수 있습니다.

### 3-2. 실습 1 — 사내 규정 챗봇
| 순서 | Method | Endpoint | 설명 |
|---|---|---|---|
| 1 | POST | `/v1/chatbot/chunks/preview` | 작은/큰 청크 크기에 따른 청킹 결과 비교 |
| 2 | POST | `/v1/chatbot/documents/index` | 규정 문서 증분 인덱싱 (변경된 청크만 임베딩) |
| 3 | POST | `/v1/chatbot/ask` | 부서 필터 + 임계값 기반 검색 후 출처 인용 답변 |

```bash
curl -X POST localhost:8000/v1/chatbot/documents/index \
  -H "Content-Type: application/json" \
  -d '{"file_path": "data/hr_policy.txt", "doc_id": "hr_policy_2026", "department": "인사팀"}'

curl -X POST localhost:8000/v1/chatbot/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "재택근무 코어타임은 몇시부터 몇시까지인가요?", "department": "인사팀"}'
```
> 같은 문서를 다시 인덱싱하면 `skipped_chunks`로 중복 청크가 스킵되는지 확인할 수 있습니다.

### 3-3. 실습 2 — 하이브리드 상품 추천
| 순서 | Method | Endpoint | 설명 |
|---|---|---|---|
| 1 | POST | `/v1/recommend/catalog/sync` | `data/korean_products.json` 상품 1,000건 임베딩 적재 (이미 적재된 상품은 스킵) |
| 2 | POST | `/v1/recommend/search/hybrid` | BM25 + Vector 결과를 RRF로 융합한 하이브리드 검색 |
| 3 | POST | `/v1/recommend/personalized` | 활동 로그 기반 쿼리 재작성 → 하이브리드 검색 → LLM 리랭킹 |

```bash
curl -X POST localhost:8000/v1/recommend/catalog/sync \
  -H "Content-Type: application/json" -d '{}'

curl -X POST localhost:8000/v1/recommend/search/hybrid \
  -H "Content-Type: application/json" \
  -d '{"query": "16ZD90SP-KR0193 코어 울트라7 64GB 노트북", "category": "노트북", "bm25_weight": 0.6, "vector_weight": 0.4}'

curl -X POST localhost:8000/v1/recommend/personalized \
  -H "Content-Type: application/json" -d '{}'
```

### 3-4. 실습 3 — RAGAS 정량 평가 및 회귀 검증
> 실습 2의 카탈로그 적재(`/v1/recommend/catalog/sync`)가 끝난 뒤에 실행합니다.

| 순서 | Method | Endpoint | 설명 |
|---|---|---|---|
| 1 | GET | `/v1/evaluations/dataset` | Golden QA 평가셋 조회 (`data/eval_golden_dataset.json`) |
| 2 | POST | `/v1/evaluations/run` | 선택한 파이프라인(`vector_only` / `hybrid_rerank`)의 RAGAS 평가와 실패 원인 진단 |
| 3 | POST | `/v1/evaluations/regression` | 개선 전후 파이프라인 회귀 비교 |

```bash
curl -X POST localhost:8000/v1/evaluations/run \
  -H "Content-Type: application/json" -d '{"pipeline_mode": "hybrid_rerank"}'

curl -X POST localhost:8000/v1/evaluations/regression \
  -H "Content-Type: application/json" -d '{"top_k": 3}'
```

> ⚠️ 카탈로그 동기화와 평가 API는 OpenAI 임베딩·LLM을 여러 번 호출하므로 API 사용 요금이 발생합니다.
