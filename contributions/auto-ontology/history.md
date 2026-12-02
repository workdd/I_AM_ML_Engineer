# 닫힌 이슈와 PR 히스토리: #646, #647

semantic FK 확인 버그 #646과 수정 PR #647이 열리고 닫힐 때까지의 기록입니다. 둘 다 2026-12-01에 메인테이너 PR #764로 정리됐습니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | 버그(#646)는 고쳐졌고, 수정 PR(#647)은 머지되지 않았습니다. 고친 코드는 #764이고 작성자는 polazilber 한 명입니다 |
| 근거 핵심 | 메인테이너가 닫으면서 #647의 warehouse 확인을 #764가 "in a broader form" 으로 담았다고 적었습니다. #764 본문과 커밋에는 #646, #647 링크나 Co-authored-by 표기가 없습니다 |
| 지금 할 일 | 없습니다 |

## 무엇이 문제였나

auto-ontology는 LLM이 고른 semantic FK를 값으로 다시 확인합니다. 그런데 비교에 쓰는 값은 각 컬럼에 저장된 **가장 작은 distinct 값 20개**(`KEY_DISTINCT_VALUES_LIMIT`)뿐이었습니다.

- key 테이블이 크면 그 20개는 좁은 범위만 덮습니다
- FK 값이 key 안에 모두 있어도 그 범위 밖에 있으면 비교할 것이 없어 `containment()`가 `None`이 됩니다
- 범위 안에 들어온 몇 개가 마침 고아 코드면 0%로 읽힙니다
- 어느 쪽이든 LLM이 맞게 고른 FK가 버려지고 edge가 만들어지지 않습니다

## 타임라인

| 날짜 (UTC) | 누가 | 무엇 |
| --- | --- | --- |
| 2026-11-24 | workdd | [#260에 재현 보고](https://github.com/NVIDIA/auto-ontology/issues/260#issuecomment-7119627910): 자기 참조 parent 코드가 연결되지 않음 |
| 2026-11-24 02:29 | workdd | [#646](https://github.com/NVIDIA/auto-ontology/issues/646) 등록. `c96048c4` 기준 합성 재현 코드 포함. 라벨 `bug`, `correctness` |
| 2026-11-24 02:40 | workdd | [#647](https://github.com/NVIDIA/auto-ontology/pull/647) 등록 (Fixes #646). +308/-1, 파일 2개 |
| 2026-11-24 02:47 | workdd | CodeRabbit 지적 반영 `1dd1e33b`: FK 값을 `COUNT(DISTINCT ...)`로 세도록 고침 |
| 2026-11-24 02:52 | workdd | 원본 레포 workflow는 메인테이너 승인을 기다려야 해서, fork에서 같은 workflow를 돌려 모두 통과함을 [댓글](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7120563011)로 알림 |
| 2026-11-24 16:00 | cafzal | 우리 #260 보고를 근거로 [#669](https://github.com/NVIDIA/auto-ontology/issues/669) 등록 ("Reported by @workdd") |
| 2026-11-24 23:31 | cafzal | #669 합성 사례로 테스트 전용 패치를 [#647에 제공](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7147495959). main에서는 실패, #647에서는 통과 |
| 2026-11-26 00:52 | workdd | 패치를 `517186c8`로 적용 (cafzal 공동 작성자). [#669에 재컴파일 결과](https://github.com/NVIDIA/auto-ontology/issues/669#issuecomment-7179198756): #647 적용 후 parent 연결됨 |
| 2026-11-29 13:43 | polazilber | #764 "Feat/semantic fk value confirmation" 등록 |
| 2026-12-01 07:21 | tomer-levin-nv | #764 머지. +1762/-83, 커밋 26개 |
| 2026-12-01 08:12 | polazilber | #647을 "superseded by #764"로 [닫음](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7305025001) |
| 2026-12-01 08:14 | polazilber | #646을 "Closing by #764"로 [닫음](https://github.com/NVIDIA/auto-ontology/issues/646#issuecomment-7305052522) |

## #647이 한 일

| 변경 | 내용 |
| --- | --- |
| warehouse 확인 | 저장 값 비교가 LLM의 pick을 확인하지 못하면 `_pick_held_in_warehouse()`가 FK distinct 값 최대 1000개를 key와 `LEFT JOIN`해 containment를 잽니다. `MIN_CONTAINMENT` 이상이면 확인합니다 |
| 타입 재시도 | 타입 오류가 나면 양쪽을 text로 cast해 다시 시도합니다 |
| 범위 제한 | LLM의 pick만 확인합니다. 다른 vector hit와 ambiguous 컬럼 처리는 그대로라 우연한 일치를 막는 장치(`VoteTypeId` in `comments.Id`)가 바뀌지 않습니다 |
| 실패 처리 | 확인 쿼리가 실패하면 아무것도 확인하지 않습니다 |
| 비용 | 확인되지 않은 pick 하나당 쿼리 최대 1번 |

| 검증 | 결과 |
| --- | --- |
| 새 테스트 | 7개, 그중 5개는 main에서 실패 |
| 전체 테스트 | `uv run pytest auto_ontology dev_tools -q` 2559개 통과 (kumo extra가 필요한 18개 제외) |
| cafzal 패치 적용 후 | semantic 테스트 246개 통과, Ruff check, format 통과 |
| 실제 데이터 | 원본 private DB를 다시 컴파일하니 버려졌던 FK가 생김. 틀린 pick은 모두 0%로 측정되어 잘못된 edge 없음. 1개는 distinct 값 기준 containment가 낮아 여전히 기준 아래 |
| CI | CodeRabbit 통과. 원본 레포 workflow는 승인 대기, fork에서는 모두 통과 |

## #764가 더 넣은 것

polazilber의 닫는 댓글 기준입니다.

- 저장 key 값이 잘렸거나 비교할 수 없으면 전체 컬럼을 대상으로 pick을 잽니다 (타입 오류 시 text cast 재시도). #647과 같은 방향입니다
- containment가 낮지만 의미 있는 pick을 위한 우연 확률 기반 검정
- 앞뒤 공백이 붙은 값 trim
- timeout 뒤 상한에 걸린 count 처리
- Spider2에서 #647은 거부된 pick 15개 중 2개를 되살렸고, #764는 그 2개와 나머지 대부분을 처리한다고 밝혔습니다 (메인테이너 측정)

## 크레딧

| 위치 | workdd 표기 |
| --- | --- |
| #764 커밋 26개 | 없음 (모두 polazilber 작성) |
| #764 본문 | #646, #647 링크 없음. `closingIssuesReferences`도 비어 있음 |
| #647, #646 닫는 댓글 | #647의 확인 로직이 #764에 포함됐다고 명시 |
| #669 본문 | "Reported by @workdd" |
