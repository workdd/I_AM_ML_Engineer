# 히스토리: #646 보고부터 #764 머지까지

semantic FK 확인 버그 #646과 수정 PR #647이 열리고, 메인테이너 PR #764로 머지되어 닫히기까지의 기록입니다. 시각은 UTC입니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | 11-24에 버그를 보고하고 같은 날 수정 PR을 올렸습니다. 리뷰 반영, fork CI 통과, 공동 테스트, 실제 데이터 재검증까지 마친 뒤, 메인테이너가 11-29에 같은 방향을 더 넓게 구현한 #764를 열었고 12-01에 머지했습니다. 같은 날 #646, #647이 닫혔습니다 |
| 근거 핵심 | 이슈 등록부터 닫힘까지 7일. #647 커밋 4개, +308/-1. #764는 커밋 26개, +1762/-83 |

## 타임라인

| 날짜 | 누가 | 무엇 |
| --- | --- | --- |
| 11-24 | workdd | [#260 댓글](https://github.com/NVIDIA/auto-ontology/issues/260#issuecomment-7119627910): private DB에서 부서 테이블의 parent 코드가 자기 코드 key에 연결되지 않는다고 보고 (값의 95~100%가 key에 있음) |
| 11-24 02:29 | workdd | [#646](https://github.com/NVIDIA/auto-ontology/issues/646) 등록. `c96048c4` 기준 합성 재현 코드와 실제 데이터 관찰 포함 |
| 11-24 02:40 | workdd | [#647](https://github.com/NVIDIA/auto-ontology/pull/647) 등록 (Fixes #646). 커밋 `65acf0e6`, `cabe7284` |
| 11-24 02:47 | coderabbitai | 리뷰: implicit cast로 FK 값 하나가 key 값 여러 개와 붙으면 비율이 부풀 수 있음 |
| 11-24 02:47 | workdd | `1dd1e33b`로 반영. total과 held를 모두 `COUNT(DISTINCT ...)`로 셈 ([댓글](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7120485567)) |
| 11-24 02:52 | workdd | 원본 레포 workflow는 메인테이너 승인을 기다려야 해서, fork에서 같은 workflow를 돌려 모두 통과함을 알림 ([댓글](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7120563011)) |
| 11-24 16:00 | cafzal | 내 #260 보고로 [#669](https://github.com/NVIDIA/auto-ontology/issues/669) 등록 ("Reported by @workdd") |
| 11-24 23:31 | cafzal | #669 상황을 SQLite 자기 조인 테스트로 만들어 [#647에 제공](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7147495959). main `a12fec75`에서는 실패, #647에서는 통과. semantic 테스트 248개 통과 |
| 11-26 00:52 | workdd | 패치를 `517186c8`로 적용 (Co-authored-by cafzal). [#647 댓글](https://github.com/NVIDIA/auto-ontology/pull/647#issuecomment-7179199243) |
| 11-26 00:52 | workdd | [#669 댓글](https://github.com/NVIDIA/auto-ontology/issues/669#issuecomment-7179198756): #647 head로 private DB를 다시 컴파일하니 parent 코드가 연결됨 |
| 11-29 13:43 | polazilber | #764 "Feat/semantic fk value confirmation" 등록. 첫 커밋 `60d1e663` "Check semantic FK value overrides over the full columns" |
| 11-29 ~ 11-30 | polazilber | 우연 검정(`_beats_chance`), `IN` 기반 측정, `TRIM`, timeout 뒤 1000개 재시도, 거부된 key 기록, PII 컬럼 범위 미조회 등 커밋 26개 |
| 12-01 07:21 | tomer-levin-nv | #764 머지 (`47412241`) |
| 12-01 08:12 | polazilber | #647을 닫음: "Closing as superseded by #764. Its warehouse containment check for the LLM's FK pick is included there in a broader form ... On Spider2 this PR rescued 2 of the 15 rejected picks; #764 covers those and most of the rest." |
| 12-01 08:14 | polazilber | #646을 닫음: "Closing by #764." (state reason `COMPLETED`) |

## #647의 검증 기록

| 검증 | 결과 |
| --- | --- |
| 새 테스트 | 7개 (cafzal 패치 전), 그중 5개는 main에서 실패 |
| 전체 테스트 | `uv run pytest auto_ontology dev_tools -q` 2559개 통과. kumo extra가 필요한 18개는 main에서도 같은 이유로 실패 |
| 정적 검사 | `ruff check`, `ruff format --check` 통과 |
| CI | CodeRabbit 통과. fork에서 Ruff, Pytest (Postgres fixture), 서버 이미지 빌드, backend spec 검사 모두 통과. 원본 레포의 workflow 4개는 job 0개인 채로 failure로 표시되어 실제로 돈 적이 없음 (`1dd1e33b`, `517186c8` 모두) |
| code owner 리뷰 | 리뷰 요청만 있고 리뷰 없음 |
| cafzal 패치 적용 후 | semantic 테스트 246개 통과 |
| 실제 데이터 | 원본 private DB 재컴파일: 버려졌던 FK가 생성됨. 틀린 pick은 모두 0%로 측정되어 잘못된 edge 없음. FK 1개는 여전히 기준 아래 |
