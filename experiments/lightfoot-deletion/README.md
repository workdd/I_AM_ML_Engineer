# Lightfoot 문서 삭제 검증

논문 [Lightfoot (arXiv 2611.11010v4)](https://arxiv.org/abs/2611.11010v4)의 주장 하나를 작은 표본으로 확인한다: 문서를 지운 뒤의 그래프는 남은 문서로 새로 만든 그래프와 같다.
"같다"의 정의와 삭제 집합을 고르는 방법은 실행 전에 [PROTOCOL.md](PROTOCOL.md)에 적어 커밋했다.

## 결과

| 비교 | 결과 |
| --- | --- |
| (a) Lightfoot, 같은 추출 결과 (논문의 주장) | 삭제 집합 16개 모두 새 색인과 같다. 행 57,522개 중 다른 행 0개, 모델 호출 0회 |
| (b) Lightfoot, 추출을 새로 호출 (논문이 주장하지 않음) | 엔티티 이름 겹침 26.0% (기본 온도), 97.9% (온도 0). 삭제 집합 7개 평균 |
| LightRAG 1.5.7, 같은 추출 결과 | 삭제 집합 4개를 합쳐 엔티티 1,415개 중 15개의 설명이나 타입이 다르다. 관계 491개는 같다. 모델 호출 0회 |
| 손으로 만든 두 문서 (Lightfoot) | 표는 모두 같지만 지운 문서의 인용문으로 만든 사실 벡터가 남는다 |

LightRAG의 모델 호출이 0회인 이유는 표본이 작기 때문이다. 엔티티 하나에 설명이 8개 이상 모여야 요약을 부르는데 최대 4개였다. 논문의 2,187회와 비교할 수 있는 수치가 아니다.

원본 수치는 `results/`에 있다. 파일 이름이 `a_`로 시작하면 같은 추출 캐시, `b_`는 추출을 새로 호출한 비교, `lightrag_`는 LightRAG다.

## 재실행 방법

공식 코드는 복사하지 않고 clone 해서 쓴다. 아래에서 `$EXP`는 레포 밖의 빈 폴더, `$HERE`는 이 폴더다.

```bash
cd $EXP
git clone https://github.com/udayallu-ml/Lightfoot-GraphRAG official
git -C official checkout fbba969e73eaeaf45e1e8a8ad33a96cfeadbb66d
uv venv --python 3.14 venv && uv pip install --python venv/bin/python -r $HERE/requirements.txt
uv venv --python 3.13 venv-lightrag && uv pip install --python venv-lightrag/bin/python -r $HERE/requirements-lightrag.txt
export LIGHTFOOT_REPO=$EXP/official LIGHTFOOT_WORK=$EXP/work

# 로컬 모델 (Ollama 0.32.0)
OLLAMA_NUM_PARALLEL=2 OLLAMA_CONTEXT_LENGTH=8192 ollama serve &
ollama pull llama3.2:3b

(cd official && ../venv/bin/python -m pytest -q tests)      # 공식 테스트. 81개 통과, 1개 건너뜀

P=venv/bin/python
$P $HERE/extract.py A default; $P $HERE/extract.py B default   # 추출 100회씩, 온도 지정 없음
$P $HERE/extract.py C 0;       $P $HERE/extract.py D 0         # 온도 0
$P $HERE/rerank_scores.py      # 질문 30개 x 문서 100개 리랭커 점수
$P $HERE/sets.py               # 삭제 집합 16개
$P $HERE/identity.py 0 1       # (a) 같은 추출 캐시
$P $HERE/controls.py           # 비교 도구가 차이를 잡는지 확인
$P $HERE/cross_process.py      # 삭제본과 새 색인을 다른 프로세스에서 fingerprint
$P $HERE/probe_shared_fact.py  # 손으로 만든 두 문서 사례
$P $HERE/reextract.py A B; $P $HERE/reextract.py C D           # (b) 추출을 새로 호출

L=venv-lightrag/bin/python
$L $HERE/lightrag_run.py index
$L $HERE/lightrag_run.py base     # 같은 추출 결과로 다시 색인하고 모든 응답을 기록
SETS="random_1 shared_entity_1 random_2 shared_entity_2"
for s in $(echo $SETS); do $L $HERE/lightrag_run.py delete $s; $L $HERE/lightrag_run.py control $s; done
$P $HERE/lightrag_why.py $(echo $SETS)   # 달라진 엔티티와 그 문자열의 출처

$P $HERE/chart.py              # results/ 만 읽어 chart.png 를 만든다
$P -m pytest -q $HERE          # 노트와 README에 쓴 수치가 results/ 와 같은지 확인
```

온도를 지정하지 않은 추출(A, B)과 LightRAG 추출은 매번 다르게 나오므로 (b)와 LightRAG 수치는 다시 실행하면 조금 달라진다. (a)는 추출 캐시가 무엇이든 성립해야 하는 비교다.

## 논문 설정과의 차이

| 항목 | 논문 | 이 실험 |
| --- | --- | --- |
| 코퍼스 | MuSiQue 11,402개 문서, 1,140개 삭제 | 그중 100개, 10개씩 삭제 |
| 추출 모델 | Llama 3.3 70B (OpenRouter) | llama3.2:3b (Ollama 기본 양자화) |
| 임베딩, 리랭커 | bge-base-en-v1.5, bge-reranker-base | 같은 모델 |
| 코드 | v4 본문이 설명하는 구현 | 공개 저장소의 유일한 커밋 fbba969 (2026-11-08) |
| LightRAG 저장소 | PostgreSQL | 기본 파일 저장소 |

## 표본

`musique_1000`의 앞 30개 질문의 정답 문서 80개에, 이 문서들과 제목이 같은 문서 중 20개를 seed 7 로 뽑아 더했다. 문서 id, 질문 id, 삭제 집합은 `results/sets.json`에 모두 있다.

## 출처와 라이선스

- 공식 코드 [udayallu-ml/Lightfoot-GraphRAG](https://github.com/udayallu-ml/Lightfoot-GraphRAG): MIT, Copyright (c) 2026 Uday Allu. 이 폴더에는 그 코드가 들어 있지 않고 공개 API 를 불러 쓴다
- MuSiQue (Trivedi et al., 2022): CC BY 4.0. 원문은 싣지 않고 id 만 기록했다
- [LightRAG](https://github.com/HKUDS/LightRAG) `lightrag-hku` 1.5.7: MIT
