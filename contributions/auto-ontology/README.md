# NVIDIA auto-ontology 기여 정리: semantic FK 확인 버그 (#646, #647 → #764)

[NVIDIA/auto-ontology](https://github.com/NVIDIA/auto-ontology)에서 내가 보고한 이슈 #646과 수정 PR #647이 메인테이너 PR #764로 머지되어 닫혔습니다. 그 과정에서 내가 기여한 부분을 정리합니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | 버그 발견, 재현, 해결 방향, 실제 데이터 검증이 내 기여입니다. #764가 머지되면서 버그는 고쳐졌고, 메인테이너는 #647의 warehouse 확인이 #764에 "in a broader form" 으로 들어갔다고 밝혔습니다 |
| 근거 핵심 | #646은 "Closing by #764"로, #647은 "superseded by #764"로 2026-12-01에 닫혔습니다 ([#647 댓글](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7305025001), [#646 댓글](https://github.com/NVIDIA/auto-ontology/issues/646#issuecomment-7305052522)). #764에는 #646 재현 사례와 같은 상황의 테스트가 있고, FK 값 상한 1000개와 text cast 재시도도 #647과 같습니다 |
| 형식상 크레딧 | #764의 커밋 26개는 모두 polazilber 작성입니다. #764 본문에는 #646, #647 링크가 없습니다. 기여 기록은 두 닫는 댓글에 남아 있습니다 |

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

## 더 보기

| 문서 | 내용 |
| --- | --- |
| [history.md](history.md) | #646 등록부터 #764 머지와 두 항목이 닫히기까지의 타임라인 |
| [code.md](code.md) | 버그 코드, #647 코드, #764 코드를 함수와 테스트 단위로 대조 |
