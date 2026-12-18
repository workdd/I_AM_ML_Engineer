# join 경로 순위: #501 → #567 → #969

두 테이블 사이에 길이가 같은 join 경로가 여러 개일 때 하나를 임의로 고르는 문제를 내가 #501로 제안하고 #567로 구현했습니다. 메인테이너 ftatiana-nv의 #969가 같은 문제를 다른 방식으로 풀어 머지되면서 #567은 닫혔습니다. 시각은 UTC입니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | 문제 제기와 측정이 내 기여로 인정됐습니다. #969는 "같은 길이면 근거가 가장 강한 경로"를 고르게 했고, 본문에 "Related: #567 by @workdd"를 남겼습니다. 대안 경로를 에이전트에게 함께 보여 주는 부분은 #969에 없고, 메인테이너가 #969 위에 새 PR로 다시 내도 된다고 했습니다 |
| 근거 핵심 | 닫는 [댓글](https://github.com/NVIDIA/auto-ontology/pull/567#issuecomment-7546357569): "thank you for this, and for measuring how often the tie happens: 146 of 763 pairs on WideWorldImporters made the case clearly." |
| 크레딧 | #969 커밋 9개는 모두 ftatiana-nv 작성이고, #567 코드는 들어가지 않았습니다. 이름은 #969 본문 링크로 남았습니다. #969에 들어간 커밋 [`04921307`](https://github.com/NVIDIA/auto-ontology/commit/04921307ecb727987d17f1b8f40cef86ab69f251)의 `Co-authored-by: 최재강`은 #567이 아니라 #645, #674(테이블 상세의 FK 근거) 몫입니다 |
| 남은 기회 | "대안 경로 표시"를 #969의 `semantic_fk_rank` 위에 작게 다시 내는 PR. 메인테이너가 열어 둔 부분입니다. #567 닫는 댓글에는 아직 답하지 않았습니다 |

## 타임라인

| 날짜 | 누가 | 무엇 |
| --- | --- | --- |
| 11-12 08:07 | workdd | [#501](https://github.com/NVIDIA/auto-ontology/issues/501) 등록. 같은 길이 경로 중 하나가 테이블 UUID 순서로 정해지고, 프롬프트는 그 경로를 `VERIFIED OPTION`으로 보여 줌. 경로 뜻이 틀리면 SQL은 실행되지만 답이 틀림. PathRAG(Chen et al., 2025, arXiv:2502.14902) 방식 순위를 제안 |
| 11-12 08:55 | workdd | fork 프로토타입(workdd/auto-ontology#2) 공유 |
| 11-16 21:54 | cafzal | #488로 text-to-SQL이 ReAct 루프가 됐으니, 순위는 `find_join_path`와 `retrieve`에 연결하면 된다고 안내 |
| 11-18 13:33 | workdd | [#567](https://github.com/NVIDIA/auto-ontology/pull/567) 등록. 커밋 8개, +1459/-84 |
| 11-18 ~ 12-08 | | 리뷰 없음 (`REVIEW_REQUIRED`) |
| 12-08 12:06 | ftatiana-nv | [#969](https://github.com/NVIDIA/auto-ontology/pull/969) 등록. "Part of #672", "Builds on #952", "Related: #567 by @workdd" |
| 12-09 09:21 | ftatiana-nv | #567 닫음 (위 댓글) |
| 12-09 09:51 | ftatiana-nv | #969 머지 (merge commit `13e1fe67`). 커밋 9개, +402/-44 |

## #567이 한 것

| 부분 | 내용 |
| --- | --- |
| 측정 | WideWorldImporters를 `auto-ontology-eval`로 compile한 semantic join 그래프: 테이블 44개, 2홉 이상 떨어진 쌍 763개 중 **146개(19%)**에 가장 짧은 경로가 둘 이상. gold 질문 41개 중 **16개**의 SQL이 그런 쌍을 join |
| 순위 | `dal/join_route_ranking.py`: 가장 짧은 경로보다 한 홉 긴 것까지 나열하고 PathRAG 흐름 전파(α=0.7, θ=0.005)로 점수. 질문이 언급한 중간 테이블은 1.5배 |
| API | `find_join_paths(anchor, dest, k, boost_table_ids)`. `find_join_path`는 그대로 |
| 설정 | `TEXT_TO_SQL_REACT_JOIN_ROUTES`, 기본 1이면 출력이 지금과 바이트 단위로 같음 |
| 표시 | 2 이상이면 `retrieve`가 테이블 쌍마다 경로를 좋은 순서로 보여 주고, "경로마다 뜻이 다르다"는 줄을 붙임. `ctx.join_paths`에는 최선 경로만 넣음 |

## #969가 한 것과 #567과의 차이

| 항목 | #567 | #969 |
| --- | --- | --- |
| 순위 기준 | 그래프 흐름 점수(PathRAG)와 질문 테이블 가중 | 엣지 근거 순서 `semantic_fk_rank`: `declared`, `extension_key`, `value_confirmed`, `value_match`, `meaning_judged`, `llm_pick`, 근거 없음. 경로의 가장 약한 엣지로 비교 |
| 근거 데이터 | 그래프 구조만 사용 | #952가 저장한 엣지 근거(내 #645에서 시작한 `method`, containment, vector distance)를 사용 |
| 에이전트가 보는 경로 | 설정하면 여러 개 | 여전히 하나 |
| 검증 표시 | 없음 | `llm_pick`, `meaning_judged`, 근거 없는 엣지를 건너는 join에 `(unverified)` |
| 규모 | +1459/-84 | +402/-44 |

#969의 순위는 내 #645가 만든 `method` 컬럼 위에 서 있습니다. #567의 그래프 점수 대신 이미 저장된 근거를 쓰는 쪽이 코드가 작고 설명하기 쉬워서 선택된 것으로 보입니다 (판단).

## 다음에 할 수 있는 것

| 할 일 | 근거 |
| --- | --- |
| #567 닫는 댓글에 답글 | 감사 인사와 함께 대안 경로 표시를 #969 위에 다시 내겠다는 의사를 남김 |
| 대안 경로 표시 PR | 닫는 댓글: "Showing the alternatives, like your salesperson versus contact person example, is not in #969; if it's still worth having, it can come back as a new PR on top of it." 순위는 `semantic_fk_rank`를 그대로 쓰고, 표시 부분만 새로 냄 |
