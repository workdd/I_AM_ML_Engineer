# NVIDIA auto-ontology 기여 정리

[NVIDIA/auto-ontology](https://github.com/NVIDIA/auto-ontology)에 올린 이슈와 PR이 어떻게 처리됐는지, 최종적으로 무엇이 기여로 남았는지 정리합니다. 기준일은 2026-12-02입니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | 지금까지 main에 workdd 작성 커밋으로 머지된 것은 없습니다. 다만 제가 보고한 버그 #646은 메인테이너 PR #764로 고쳐졌고, 이 PR이 제 #647의 확인 로직을 더 넓은 형태로 담았습니다. 커밋으로 이름이 남는 첫 기여는 #674가 머지될 때입니다 |
| 근거 핵심 | #647은 2026-12-01에 "superseded by #764"로 닫혔습니다 ([댓글](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7305025001)). #764의 커밋 26개는 모두 polazilber 작성이고 #646, #647 링크가 없습니다. #674에는 workdd 작성 커밋 3개가 작성자 그대로 들어 있습니다 |
| 지금 할 일 | 없습니다. #674, #645, #567, #562는 메인테이너 리뷰를 기다립니다 |
| 미루면 생기는 일 | 없습니다. 기다리는 동안 손해 보는 것은 없습니다 |

## 기여로 남은 것

| 구분 | 항목 | 결과 | 기여 성격 |
| --- | --- | --- | --- |
| 버그 보고 | [#646](https://github.com/NVIDIA/auto-ontology/issues/646) 저장 값 20개만 비교해서 실제 semantic FK가 버려짐 | 2026-12-01 #764로 해결되어 닫힘 | 버그를 처음 찾아 재현 코드와 함께 보고 |
| 수정 PR | [#647](https://github.com/NVIDIA/auto-ontology/pull/647) LLM이 고른 FK를 warehouse에서 다시 확인 | 머지되지 않고 닫힘. #764가 대체 | 수정 방향을 먼저 구현. 메인테이너가 #764에 "더 넓은 형태로" 들어갔다고 밝힘 |
| 재현 보고 | [#260 댓글](https://github.com/NVIDIA/auto-ontology/issues/260#issuecomment-7119627910) 자기 참조 parent 코드가 연결되지 않음 | cafzal이 이를 근거로 [#669](https://github.com/NVIDIA/auto-ontology/issues/669)를 열고 "Reported by @workdd" 로 적음. 열림 | 실제 데이터에서 문제를 찾아 보고 |
| 원인 확인 | [#669 댓글](https://github.com/NVIDIA/auto-ontology/issues/669#issuecomment-7179198756) #647을 적용해 다시 컴파일 | parent가 연결됨을 확인. 열림 | 원인을 좁혀 이슈를 닫아도 된다고 밝힘 |
| 코드 (진행 중) | [#645](https://github.com/NVIDIA/auto-ontology/pull/645) semantic FK가 어떻게 해석됐는지 저장 | cafzal이 커밋 3개를 [#674](https://github.com/NVIDIA/auto-ontology/pull/674)로 가져감. 둘 다 리뷰 대기 | #674가 머지되면 workdd 커밋 3개가 main에 들어감 |
| 기능 제안 | [#500](https://github.com/NVIDIA/auto-ontology/issues/500), [#501](https://github.com/NVIDIA/auto-ontology/issues/501) | 트래커 #668, #660에 들어감. 열림 | 제안이 로드맵에 반영 |
| 기능 PR | [#562](https://github.com/NVIDIA/auto-ontology/pull/562), [#567](https://github.com/NVIDIA/auto-ontology/pull/567) | 리뷰 대기 | 아직 없음 |

#674에 들어 있는 workdd 커밋은 다음 3개입니다.

| 커밋 | 내용 |
| --- | --- |
| `2c3235e9` | Persist how each semantic FK was resolved |
| `513109c7` | Record the pick's distance when an ambiguous column confirms it |
| `18cf4b42` | Attribute the new migration to its author |

## 외부에 쓸 때의 표현

| 맞는 표현 | 과장인 표현 |
| --- | --- |
| semantic FK 확인 단계에서 실제 FK가 버려지는 버그를 보고하고 수정 PR을 제출했으며, 메인테이너가 이를 확장한 수정(#764)으로 반영함 | #764 공동 작성 |
| 실제 데이터에서 자기 참조 키 누락을 보고해 이슈(#669)로 등록됨 | 커밋이 머지됨 (#674 머지 전까지) |

Spider2에서 "rescued 2 of the 15 rejected picks" 라는 수치는 메인테이너가 측정한 값입니다. 제가 측정한 값이 아닙니다.

## 더 보기

| 문서 | 내용 |
| --- | --- |
| [history.md](history.md) | 닫힌 #646, #647의 타임라인과 크레딧 |
| [code.md](code.md) | #647 코드와 #764 코드 함수 단위 대조, #645 코드가 #674에 들어간 모습 |
