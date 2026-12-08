# semantic FK evidence 저장: #645 → #674 → #952

semantic FK 마다 어떻게 정해졌는지(method, containment, vector distance, rationale)를 저장하자는 내 PR #645가, cafzal의 #674를 거쳐 메인테이너 ftatiana-nv의 #952로 넘어가기까지의 기록입니다. 시각은 UTC입니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | #952의 저장 구조와 추적 코드는 #645 설계 그대로입니다. 다만 #952 커밋 4개는 모두 ftatiana-nv 작성이라, #952가 머지되면 main 커밋 기록에는 내 이름이 남지 않을 가능성이 큽니다 |
| 근거 핵심 | #952 head `733f4922`의 마이그레이션은 #645의 revision `56fca9b01e20`을 그대로 쓰고, 파일 머리에 `Copyright (c) 2026 workdd`가 남아 있습니다. `_Trace`, `SemanticFkEvidence`, `method` 값 4개도 #645에서 온 것입니다. #674 본문에 있던 `Co-authored-by: 최재강` 줄과 "Thanks to @workdd" 문장은 #952 본문에 없습니다 |
| 출발점 | provenance와 confidence라는 큰 방향은 cafzal의 #260(09-13)입니다. 그 가운데 semantic FK evidence를 어떤 컬럼에 어떤 값으로 저장할지 정하고 처음 구현한 것이 #645입니다. cafzal은 이것으로 #663을 만들며 "reference implementation in #645"라고 적었습니다 |
| 현재 (12-08) | #952 OPEN, MERGEABLE, 리뷰 대기. #674 OPEN, CONFLICTING. #645 OPEN |

## 타임라인

| 날짜 | 누가 | 무엇 |
| --- | --- | --- |
| 09-13 | cafzal | [#260](https://github.com/NVIDIA/auto-ontology/issues/260) "Element-level provenance and confidence for generated ontology elements" 등록 |
| 11-24 01:39 | workdd | [#645](https://github.com/NVIDIA/auto-ontology/pull/645) "Persist how each semantic FK was resolved" 등록. 커밋 `2c3235e9`. +574/-28, 새 테스트 12개 |
| 11-24 01:47 | workdd | CodeRabbit 지적 2건을 `513109c7`로 반영 (ambiguous column의 distance 기록, 재import 테스트) |
| 11-24 01:59 | workdd | 원본 레포 workflow가 승인 대기라 fork에서 같은 workflow를 돌려 모두 통과함을 알림 ([댓글](https://github.com/NVIDIA/auto-ontology/pull/645#issuecomment-7119641286)) |
| 11-24 04:10 | workdd | `18cf4b42` "Attribute the new migration to its author". 마이그레이션 머리에 SPDX 저작자 줄 추가 |
| 11-24 16:00 | cafzal | [#663](https://github.com/NVIDIA/auto-ontology/issues/663) 등록: "Reported by @workdd in #260, with a reference implementation in #645. This is the first deliverable of #260." |
| 11-24 16:11 | cafzal | [#674](https://github.com/NVIDIA/auto-ontology/pull/674) 등록. #645 커밋 3개를 저자 그대로 담고 `join_verified`, table details의 `semantic_fks`를 더함. 본문 끝에 "Thanks to @workdd for #645, which this supersedes"와 `Co-authored-by: 최재강` |
| 11-24 16:12 | cafzal | #645 [댓글](https://github.com/NVIDIA/auto-ontology/pull/645#issuecomment-7137299805): "We'll decide which of the two gets merged; either way your commits land as yours." |
| 11-24 17:37 | cafzal | #674 [댓글](https://github.com/NVIDIA/auto-ontology/pull/674#issuecomment-7139469448): "This PR also contains #645 (@workdd's three commits, unchanged), so reviewing this one covers both." |
| 11-24 ~ 12-07 | | #674, #645 모두 리뷰 없음. 그사이 #764가 `_confirm_by_values`를 다시 짜서 머지됨 (12-01) |
| 12-07 14:26 | ftatiana-nv | [#952](https://github.com/NVIDIA/auto-ontology/pull/952) "Record how each semantic FK edge was chosen" 등록. 커밋 4개 모두 ftatiana-nv. +1554/-49. "Fixes #663, Part of #672, Builds on #674" |
| 12-07 14:28 | ftatiana-nv | #674 [댓글](https://github.com/NVIDIA/auto-ontology/pull/674#issuecomment-7485142938): "Continued in #952, which builds on this PR: rebased onto current main ... Thanks for the work here." |

## #952에 남은 #645 코드

#645 마지막 커밋 `18cf4b42`과 #952 head `733f4922`를 비교한 결과입니다.

| #645에서 만든 것 | #952에서 | 비고 |
| --- | --- | --- |
| `column__semantic_fk`의 nullable 컬럼 `method`, `containment`, `vector_distance`, `rationale` | 그대로 | #674가 `join_verified`를 더함 |
| `method` 값 `declared`, `llm_pick`, `value_confirmed`, `value_match`와 check constraint | 그대로 | #952가 `meaning_judged`, `extension_key`를 더함 |
| 마이그레이션 `56fca9b01e20_add_semantic_fk_evidence.py` | revision ID와 파일 이름 그대로. 머리의 `Copyright (c) 2026 workdd` 유지, NVIDIA 줄 추가 | 부모 revision만 `caee572fa81c` → `29ae19060929`로 바뀜 (main rebase) |
| `semantic_fk.py`의 `_Trace` 클래스와 `trace.evidence()` → `SemanticFkEvidence` | 그대로 (L573 → L711) | |
| 경로마다 기록: `declared` fast path, `llm_pick` + `_hit_distance`, `value_match` + containment | 그대로 | |
| `value_confirmed` 기록 (`trace.method`, `containment`, `vector_distance`를 한 자리에서 설정) | `trace.confirmed(...)` 메서드로 바뀜 | #764가 `_confirm_by_values`를 다시 짜서 기록할 자리가 세 곳으로 늘어남 |
| 값이 모델 pick과 다른 hit를 확인하면 rationale을 버림 | 그대로 | #952 본문에 같은 설명 |
| model export, import에 evidence 포함 | 그대로 | |

## #674와 #952가 더한 것

| PR | 더한 것 |
| --- | --- |
| #674 (cafzal) | `join_verified` (#505 join 확인 결과), `GET /api/exploration/tables/{table_id}/details`의 `semantic_fks`, MCP `describe_table` 노출 |
| #952 (ftatiana-nv) | 현재 main으로 rebase. full-count와 chance-test 확인 경로의 containment와 distance 기록. coincidence guard가 의미만으로 남긴 edge를 `meaning_judged`로 구분. extension table 처리 결과를 `extension_key`로 기록 |

## 이름이 남는 자리

| 자리 | #674로 머지됐다면 | #952로 머지되면 |
| --- | --- | --- |
| 커밋 작성자 | workdd 3개, cafzal 3개 | ftatiana-nv 4개 |
| squash 커밋의 `Co-authored-by` | 커밋 작성자에서 자동으로 붙음. 본문에도 직접 적혀 있음 | 붙을 커밋 작성자가 없음. 메인테이너가 직접 넣지 않으면 남지 않음 (판단) |
| PR 본문 | "builds on @workdd's #645", "Thanks to @workdd" | #645, workdd 언급 없음. "Builds on #674"만 있음 |
| 코드 | 마이그레이션 SPDX 줄 `Copyright (c) 2026 workdd` | 같은 줄이 남아 있음 |
| 이슈 | #663 "Reported by @workdd ... reference implementation in #645" | 같음 (이슈는 그대로) |

이 레포는 squash 머지를 쓰고, PR 안에 다른 사람이 작성한 커밋이 있으면 squash 커밋에 `Co-authored-by`가 붙습니다 (예: #854, #868 머지 커밋). #764도 커밋을 새로 써서 #647 공로가 커밋 기록에 남지 않았습니다. 이번이 같은 경우의 두 번째입니다.
