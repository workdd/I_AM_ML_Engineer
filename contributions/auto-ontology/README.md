# NVIDIA auto-ontology 기여 정리: semantic FK (#646, #647 → #764, #645 → #952)

[NVIDIA/auto-ontology](https://github.com/NVIDIA/auto-ontology)에서 내가 보고한 이슈 #646과 수정 PR #647이 메인테이너 PR #764로 머지되어 닫혔습니다. 그 과정에서 내가 기여한 부분을 정리합니다. semantic FK evidence 저장 PR #645가 #674를 거쳐 #952로 머지되고 co-author로 남은 기록은 [evidence.md](evidence.md)에 따로 있습니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | 버그 발견, 재현, 해결 방향, 실제 데이터 검증이 내 기여입니다. #764가 머지되면서 버그는 고쳐졌고, 메인테이너는 #647의 warehouse 확인이 #764에 "in a broader form" 으로 들어갔다고 밝혔습니다 |
| 근거 핵심 | #646은 "Closing by #764"로, #647은 "superseded by #764"로 2026-12-01에 닫혔습니다 ([#647 댓글](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7305025001), [#646 댓글](https://github.com/NVIDIA/auto-ontology/issues/646#issuecomment-7305052522)). #764에는 #646 재현 사례와 같은 상황의 테스트가 있고, FK 값 상한 1000개와 text cast 재시도도 #647과 같습니다 |
| 형식상 크레딧 | #764의 커밋 26개는 모두 polazilber 작성입니다. #764 본문에는 #646, #647 링크가 없습니다. 기여 기록은 두 닫는 댓글에 남아 있습니다 |
| #647이 닫힌 이유 | 메인테이너가 밝힌 이유는 "#764가 같은 확인을 더 넓은 형태로 담았고, Spider2에서 #647이 되살린 2건과 나머지 대부분을 처리한다" 입니다. 코드로 보면 #647은 LLM pick 한 경우만 다뤘고, ClickHouse에서 틀리는 `LEFT JOIN` 측정과 표본 1000개 측정이 남아 있었습니다. 절차로 보면 #647은 code owner 리뷰를 한 번도 받지 못했고, #764는 code owner 승인을 43분 만에 받았습니다. 자세한 내용은 아래 「#647이 닫히고 #764로 대체된 이유」 절에 있습니다 |

## 내가 기여한 부분

| # | 기여 | 어디에 남았나 |
| --- | --- | --- |
| 1 | **버그 발견**: semantic FK 확인이 컬럼마다 저장된 가장 작은 값 20개만 비교해서, LLM이 맞게 고른 FK를 버린다는 것을 실제 데이터에서 찾음 | [#646](https://github.com/NVIDIA/auto-ontology/issues/646), 라벨 `bug`, `correctness` |
| 2 | **원인 두 가지 정리**: ① FK 값이 key 저장 범위 밖이면 비교 불가 (`None`) ② 저장 범위에 걸린 값이 고아 코드뿐이면 0% | #646 본문, #647 Why 절 |
| 3 | **합성 재현 코드**: key `P10000`~`P19999`, FK `P15000`~`P15499`. 실제 containment 1.0인데 `_resolve_via_vdb`가 `None` | #646 본문. #764의 `test_pick_beyond_the_stored_values_is_decided_by_the_full_columns`가 같은 상황 (FK 값이 key 저장 값 20개 뒤에서 시작) |
| 4 | **해결 방향**: 저장 값 비교가 안 되면 LLM의 pick을 warehouse 전체 컬럼으로 다시 잼. pick에만 적용해 우연한 일치를 막는 기존 장치는 유지 | #647. #764 `_confirm_by_values`가 같은 방향 ("The full columns also decide when the stored values cannot be compared at all") |
| 5 | **측정 방식**: FK distinct 값 최대 1000개, `COUNT(DISTINCT)`로 total과 held, 타입 오류 시 text cast 재시도, 측정 실패 시 확인하지 않음 | #647. #764 `_full_counts`, `_containment_sql`에 같은 요소 (`_CAPPED_FK_VALUES = 1000`, `(False, True)` 재시도) |
| 6 | **테스트 8개**: 재현, 고아 코드, 기준 미달, 측정 실패, pick 외 hit 미측정, SQLite 실측 SQL, mock 방어, 자기 참조 계층 | #647 (자기 참조 계층 테스트는 cafzal 패치, 공동 작성) |
| 7 | **실제 데이터 검증**: 원본 private DB를 #647로 다시 컴파일해 버려졌던 FK가 생기고, 틀린 pick은 모두 0%로 측정돼 잘못된 edge가 없음을 확인. #669의 자기 참조 parent 연결도 확인 | #647 Testing 절, [#669 댓글](https://github.com/NVIDIA/auto-ontology/issues/669#issuecomment-7179198756) |
| 8 | **남은 한계 보고**: FK 1개는 distinct 값 기준 containment가 row 기준보다 낮아 여전히 기준 아래 | #647 Testing 절. #764의 `_beats_chance`(우연 기준 대비 3배 이상이면 낮은 containment도 받아들임)가 이 경우를 다룸 |

Spider2에서 #647이 거부된 pick 15개 중 2개를 되살렸다는 수치는 메인테이너가 측정해 닫는 댓글에 적은 값입니다.

## #647이 닫히고 #764로 대체된 이유

### 1. 메인테이너가 밝힌 이유 (사실)

polazilber가 #647을 닫으며 남긴 [댓글](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7305025001) 원문입니다.

> Closing as superseded by #764. Its warehouse containment check for the LLM's FK pick is included there in a broader form: when the stored key values are cut off or can't be compared, the pick is measured against the full columns (with a text-cast retry after a type error). #764 also adds a chance-based test for picks with low but meaningful containment, trimming of padded values, and safe handling of capped counts after a timeout. On Spider2 this PR rescued 2 of the 15 rejected picks; #764 covers those and most of the rest.

| 요지 | 뜻 |
| --- | --- |
| superseded | #647을 틀렸다고 거절한 것이 아니라, 같은 확인을 포함하는 더 큰 수정이 머지되어 따로 넣을 이유가 없어짐 |
| included in a broader form | #647의 warehouse 확인이 #764에 들어 있음 |
| 2 of the 15 vs most of the rest | 메인테이너가 #647을 Spider2로 직접 돌려 봄. 같은 벤치마크에서 #764가 더 많이 되살림 |

### 2. 코드로 본 차이 (코드 대조에서 나온 판단)

#764가 더 넓게 처리하는 경우들입니다. 자세한 코드는 [code.md](code.md) 3절에 있습니다.

| #647의 한계 | #764의 처리 | 영향 |
| --- | --- | --- |
| containment가 기준 아래면 무조건 버림 | `_beats_chance`: 우연 기준(값 이동, 무관한 key 컬럼)보다 3배 이상 많이 맞으면 받아들임 | Spider2의 나머지 13건 대부분이 여기에 해당했을 가능성이 큼 (미검증). 내가 #647에 적은 "FK 1개는 여전히 기준 아래" 도 이 경우 |
| `LEFT JOIN ... k.v IS NOT NULL`로 셈 | `IN`으로 셈 | ClickHouse는 `join_use_nulls`가 없으면 안 맞은 행을 NULL 대신 기본값으로 채워, #647 SQL은 모든 FK 값을 held로 셈. 잘못된 FK를 확인할 수 있는 결함 |
| FK distinct 값 1000개 표본만 잼 (`LIMIT 1000`, 정렬 없음) | 전체 컬럼을 먼저 재고, timeout일 때만 1000개로 재시도하며 그 결과는 `complete=False`로 구분 | 표본은 임의 부분집합이라 비율이 전체를 대표하지 못할 수 있음 |
| 앞뒤 공백이 붙은 값 처리 없음 | `is_padded`면 `TRIM`한 text로 비교 | 공백 때문에 0%로 읽히던 FK |
| LLM pick 외 hit는 저장 값으로만 판단 | 다른 hit가 LLM을 뒤집으려면 전체 컬럼으로 재야 함. 전체 컬럼이 거부한 key는 `rejected`에 넣어 다시 제안하지 않음 | 저장 값 몇 개로 LLM 판단이 뒤집히는 반대 방향 오류 |
| timeout 처리 없음 | timeout 뒤 1000개 재시도, 그 결과로는 LLM을 뒤집거나 우연 검정에 쓰지 않음 | 큰 테이블에서의 안정성 |

두 PR은 같은 함수 `_confirm_by_values`를 고칩니다. #764가 이 함수를 다시 짰기 때문에 #647은 그 위에 그대로 얹을 수 없습니다.

### 3. 절차로 본 차이 (사실)

| 항목 | #647 | #764 |
| --- | --- | --- |
| 작성자 | 외부 기여자 (라벨 `external`) | polazilber. 이 레포에서 Spider2 평가와 text-to-SQL PR을 여러 번 머지한 내부 기여자 |
| code owner 리뷰 | 리뷰 요청(yuvalshkolar, tomer-levin-nv, liavnave, liofnv)만 있고 리뷰 없음. 열린 지 7일 | tomer-levin-nv가 열린 지 43분 만에 승인 (11-29 14:26) |
| 원본 레포 CI | 4개 workflow(Auto Ontology CI, DCO, OpenAPI CI, NVSkills)가 job 0개인 채로 failure. 실제로 돈 적 없음. fork에서 돌린 같은 workflow는 통과 | 정상 실행 |
| 리뷰 진행 | CodeRabbit 리뷰 1회 반영 | CodeRabbit 리뷰 15회. polazilber가 반박하거나 반영 |

CONTRIBUTING.md 규칙상 외부 기여자 PR은 메인테이너가 workflow를 승인해야 CI가 돌고, code owner가 승인해야 머지됩니다. #647은 두 단계 모두 거치지 못한 상태에서 #764가 먼저 머지됐습니다.

### 정리

| 구분 | 내용 |
| --- | --- |
| 거절 여부 | 거절이 아니라 대체. 메인테이너가 #647을 직접 평가했고, 그 확인 방식이 #764에 들어갔다고 밝힘 |
| 대체된 직접 이유 | 범위. #764는 같은 확인에 우연 검정, `TRIM`, timeout, 반대 방향 overrule 처리까지 담아 Spider2에서 더 많이 되살림 |
| #647에 실제로 있던 결함 | ClickHouse에서 `LEFT JOIN` 측정이 모든 값을 held로 셈. 1000개 표본 측정 |
| 순서상 이유 | #647은 code owner 리뷰를 받기 전이었고, 내부 PR #764가 같은 함수를 다시 짜서 먼저 머지됨 |

## 더 보기

| 문서 | 내용 |
| --- | --- |
| [history.md](history.md) | #646 등록부터 #764 머지와 두 항목이 닫히기까지의 타임라인 |
| [code.md](code.md) | 버그 코드, #647 코드, #764 코드를 함수와 테스트 단위로 대조 |
| [evidence.md](evidence.md) | #645 → #674 → #952 타임라인, #952에 남은 #645 코드, co-author와 저작권 줄 |
