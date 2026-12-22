# semantic FK evidence 저장: #645 → #674 → #952

semantic FK 마다 어떻게 정해졌는지(method, containment, vector distance, rationale)를 저장하자는 내 PR #645가, cafzal의 #674를 거쳐 메인테이너 ftatiana-nv의 #952로 머지되기까지의 기록입니다. 시각은 UTC입니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | #952가 2026-12-08에 main에 머지됐고, 첫 커밋 [`7b8602cf`](https://github.com/NVIDIA/auto-ontology/commit/7b8602cfca251253a1ebc5d5c9d56bcd71ab0bef)에 `Co-authored-by: 최재강`이 들어가 있습니다. NVIDIA/auto-ontology main에 내 이름이 커밋으로 남은 첫 기여입니다 |
| 근거 핵심 | main의 마이그레이션 [`56fca9b01e20_add_semantic_fk_evidence.py`](https://github.com/NVIDIA/auto-ontology/blob/30d2800eb8468c84a299d7978cc409f1c6b07759/alembic/versions/56fca9b01e20_add_semantic_fk_evidence.py#L1-L3) 첫 줄이 `Copyright (c) 2026 workdd`입니다. `_Trace`, `SemanticFkEvidence`, `method` 값 4개도 #645에서 온 것입니다 |
| 경위 | #952는 처음에 커밋을 새로 쓰면서 내 저자 표시가 빠져 있었습니다. 내가 확인을 요청하자 ftatiana-nv가 "squashing the work into one commit dropped your authorship, which wasn't intended"라며 4시간 46분 만에 co-author를 추가하고 머지했습니다 |
| 출발점 | provenance와 confidence라는 큰 방향은 cafzal의 #260(09-13)입니다. 그 가운데 semantic FK evidence를 어떤 컬럼에 어떤 값으로 저장할지 정하고 처음 구현한 것이 #645입니다. cafzal은 이것으로 #663을 만들며 "reference implementation in #645"라고 적었습니다 |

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
| 12-08 04:10 | workdd | #952 [댓글](https://github.com/NVIDIA/auto-ontology/pull/952#issuecomment-7505593471): #674가 내 커밋 3개를 저자 그대로 담았고 cafzal이 공로가 남는다고 했던 점을 밝히고, co-author 추가를 요청 |
| 12-08 08:56 | ftatiana-nv | 답변: "you're right: squashing the work into one commit dropped your authorship, which wasn't intended." 첫 커밋 `7b8602cf`에 workdd, cafzal `Co-authored-by` 추가, 본문에 #645와 #674 크레딧 추가. "The code is unchanged." |
| 12-08 09:00 | ftatiana-nv | #952 머지 (merge commit `db8f4c49`). `7b8602cf`가 main에 들어감 |

## #952에 남은 #645 코드

#645 마지막 커밋 `18cf4b42`과 #952 head `733f4922`(co-author 추가 전, 코드는 머지본과 같음)를 비교한 결과입니다.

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

## 이름이 남은 자리

| 자리 | 내용 |
| --- | --- |
| 커밋 | [`7b8602cf`](https://github.com/NVIDIA/auto-ontology/commit/7b8602cfca251253a1ebc5d5c9d56bcd71ab0bef) `Co-authored-by: 최재강 <28581495+workdd@users.noreply.github.com>`, `Co-authored-by: Cameron Afzal` |
| 코드 | main 마이그레이션 첫 줄 `# SPDX-FileCopyrightText: Copyright (c) 2026 workdd` |
| PR 본문 | #952 본문에 #645, #674 크레딧 |
| 이슈 | #663 "Reported by @workdd in #260, with a reference implementation in #645" |
| LinkedIn | [기여 후기 게시글](https://www.linkedin.com/feed/update/urn:li:activity:7541000033182203904/) (2026-12-22) |

커밋을 새로 쓰는 대체 PR은 원작자 커밋이 빠지기 쉽습니다. 이 레포에서도 #764가 #647을 대체할 때 커밋 기록에 #647 공로가 남지 않았습니다. 반대로 #868은 #799의 커밋을 "unchanged, with its author" 그대로 살렸습니다. #952는 처음에 커밋을 새로 썼다가, 요청을 받고 co-author를 추가했습니다.
