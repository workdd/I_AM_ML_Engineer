# Open Ontologies: 온톨로지 변경 계획과 검증 가능한 추론 증명서

- **레포**: [fabio-rovai/open-ontologies](https://github.com/fabio-rovai/open-ontologies), [브라우저 체험 페이지](https://open-ontologies-try.vercel.app/), 논문 [arXiv:2605.09184](https://arxiv.org/abs/2605.09184), [arXiv:2605.09168](https://arxiv.org/abs/2605.09168) (CIVeX). 논문 본문은 읽지 않았다
- **제작**: Fabio Rovai (Tesseract Semantics). 기여자 14명이지만 커밋 1,083건이 한 사람이고 2위는 55건이다 (2026-11-30 GitHub API 기준)
- **코드**: Rust, MIT. 2026-03-09 저장소 생성, 별 3,135개, 포크 348개 (2026-11-30 기준). 증명서 검사기는 Lean 4 v4.33.1(core만, Mathlib 없음)로 따로 빌드한다
- **읽은 시점**: 커밋 `ef583f5` (2026-11-24). 최신 릴리즈는 여전히 `v2.1.0` (2026-10-23)이고, 이 노트가 다루는 새 기능 상당수는 CHANGELOG `Unreleased` 에만 있다
- **형태**: 단일 바이너리. CLI이자 MCP 서버(`serve`, `serve-http`). `onto_*` MCP 도구 118개
- **읽은 날짜**: 2026-10-27 처음 작성, 2026-11-30 갱신
- **태그**: #Ontology #OWL #SHACL #KnowledgeGraph #MCP #FormalVerification #GraphRAG

!!! note "핵심 요약"
    운영 중인 RDF/OWL 온톨로지를 바꿀 때 쓰는 Terraform식 변경 관리 도구다. `plan` 이 바뀌는 클래스와 트리플, 위험도에 더해 **새로 생기는 결론**까지 보여 주고(한 줄 변경으로 결론 901개 증가), `apply`, `drift`, `rollback` 으로 적용과 복구를 한다. 추론 결과마다 전제와 규칙을 한 줄씩 적은 증명서 파일을 남기고, 엔진과 코드를 공유하지 않는 Lean 4 검사기가 그 파일을 다시 확인한다. 위조된 결론은 exit 1 과 규칙 이름으로 거부된다. 보증 범위는 좁다. 엔진 규칙 표는 OWL 2 RL 78개 규칙 중 29개이고, 불만족 판정은 17개 clash 규칙 중 10개만 증명서를 받는다. v2.1.0 이후에는 불만족 증명서 자동 검사, 논리 결함을 반영한 위험도, 최소 비용 복구(`repair`), disjointness 예외 컴파일, SHACL 경로 7종이 들어왔다.

!!! info "2026-11-30 갱신에서 바뀐 점"
    - 이전 노트(커밋 `9e73d95`) 이후 커밋 274개, 파일 505개가 바뀌었다. 별은 1,499개에서 3,135개가 됐다
    - `plan` 이 논리 결함(불만족 클래스, ABox 비일관)을 보고 위험도를 `high` 로 올린다. 이전에는 삭제 수만 봤다
    - 추론기가 쓴 불만족 증명서(refutation)를 `oo-refute` 로 바로 검사한다. 이전에는 쓰기만 하고 검사하지 않았다
    - `repair`, 예외 컴파일, SHACL 경로 7종, OFN 쓰기, SHACL RDF 보고서가 새로 들어왔다
    - NVIDIA Auto Ontology 와의 비교 절(11절)을 더했다

## 1. 개요: 텍스트 diff 와 의미 diff 가 갈리는 지점

README 첫 예시는 `ex:hasParent rdfs:domain ex:Person` 한 줄을 추가하는 변경이다. 모양만 보는 diff 로는 추가 클래스 0, 삭제 클래스 0, 영향 트리플 0, 위험도 low 다. 그런데 owl-rl 규칙 표로 끝까지 추론하면 **새 결론이 901개** 생긴다(0.04초). 이 속성을 가진 모든 개체가 `Person` 타입을 새로 얻기 때문이다. 판정은 `not_conservative_under_rule_table`, 즉 기존 이름들에 대한 결론이 달라졌다는 뜻이다.

README 는 이 간극을 도구의 존재 이유로 든다: "A text diff cannot show you the gap. The change is one correct line, and the text diff is one line long." 스스로를 편집기가 아니라고 못 박는 것도 같은 맥락이다. "This is not an ontology editor." 클래스 계층은 Protégé 같은 편집기로 그리고, 이 도구는 그 변경이 운영에 들어가기 전에 돌린다.

두 번째 축은 증명이다. 일반 추론기는 "추론기가 그렇다고 했다" 이상을 주지 못한다. 이 도구는 추론 결과와 함께 증명서 파일을 남기고, 검사기가 엔진을 믿지 않고도 그 파일을 다시 확인할 수 있게 한다. README 는 이 부분을 "the part that survives examination" 이라고 부른다.

![원문 그림 1. ies-core.ttl 에서 단언 420, 인증 257, 거부 1](https://raw.githubusercontent.com/fabio-rovai/open-ontologies/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/assets/knowledge-graph.svg)
출처: [Open Ontologies README 첫 그림](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/README.md)

- 회색은 사람이 단언한 엣지, 초록은 엔진이 도출하고 증명서 하나로 Lean 검사기를 통과한 257개, 빨강은 위조한 한 줄이 `rdfs11` 규칙 위반으로 거부된 것이다
- README 는 캡션 수치를 실행 결과가 채운다고 밝힌다("Nobody writes a count into the caption"). 이 노트는 수치를 README 에서 옮겼고 직접 실행하지 않았다

## 2. 구성

| 구성 요소 | 내용 |
|---|---|
| 저장소와 질의 | Oxigraph 0.5 위 RDF 저장소, SPARQL 1.1. 상태와 계보는 SQLite |
| 추론 | RDFS, OWL 2 RL 일부(78개 규칙 중 29개), OWL-DL 타블로. SWRL, RIF Core, Horn 규칙표를 사용자 규칙으로 받는다 |
| 검증 | SHACL(W3C 테스트 스위트로 측정), `defects` 설계 결함 검사, `vocab-check` 용어 역할 검사 |
| 변경 관리 | `plan` → `apply` → `monitor` → `drift` → `rollback`. 잠금 IRI 로 실수 삭제를 막는다 |
| 데이터 적재 | CSV, JSON, XML, YAML, XLSX, Parquet, PostgreSQL 과 DuckDB SELECT 결과를 매핑 설정으로 RDF 변환 |
| Lean 검사기 | 실행 파일 10개: `oo-cert`, `oo-horn`, `oo-shacl`, `oo-refute`, `oo-dlmodel`, `oo-dlrefute`, `oo-folmodel`, `oo-lrat`, `oo-resolution`, `oo-matcert`. Isabelle/HOL 이 같은 바이트를 두 번째로 검사 |
| 외부 증명기 내보내기 | TPTP, CLIF, SMT-LIB, LADR. 옮기지 못한 항목을 이름과 수로 보고 |
| MCP | `onto_*` 118개. `embeddings` 기능 4개, `plugins` 2개, `postgres`/`duckdb` 2개는 기능 플래그가 있어야 동작한다. 릴리즈 바이너리는 앞 두 플래그를, GHCR 이미지는 셋 모두를 포함한다 |
| 두 번째 엔진 | 순수 Python `open-ontologies-lite`. 같은 Lean 검사기가 증명서를 검사한다 |
| 기타 | 표준 온톨로지 33종 마켓플레이스, 임상 crosswalk, 임베딩, 계보 기록, Tauri 2 + React 19 데스크톱 Studio |

엔진 코드에는 생성 LLM 호출이 없다. 원격 호출은 선택 기능 `embeddings` 의 OpenAI 호환 `/embeddings` 클라이언트뿐이다. LLM 은 MCP 클라이언트(Claude, Cursor 등) 쪽에서 `onto_*` 도구를 부르는 구조다. 설계 판단은 `docs/decisions/` 에 규칙 하나당 문서 하나로 18개(0001~0019, 0004 없음)가 쌓여 있다.

## 3. 변경 관리 루프와 논리 검사

README 는 "One loop" 를 도구의 전부라고 말한다: `plan` 으로 변경을 보고, `apply` 하고, `drift` 를 감시하고, 도출 결과를 `certify` 하고, 틀렸으면 `rollback` 한다. 정렬(alignment), 임베딩, PDDL 계획, 임상 crosswalk 같은 나머지 기능은 별도 문서로 미루고 첫 화면에 나열하지 않는다("A large list of features is not the argument").

이번 갱신에서 가장 실용적인 변화는 `plan` 의 논리 검사다(#336). 이전에는 `risk_score` 가 삭제 수만으로 정해져서, 아무것도 지우지 않고 온톨로지를 깨는 변경이 `low` 로 나왔다. 이슈의 두 재현은 다음과 같다.

| 재현 | 변경 | 이전 | 이후 |
|---|---|---|---|
| R1 | `Manager ⊑ Person ⊑ Agent` 에 `Manager ⊥ Agent` 추가. `Manager` 가 불만족 클래스가 됨 | low | high |
| R2 | `alice a Person` 인 상태에서 `Machine ⊥ Person`, `alice a Machine` 추가. ABox 비일관 | low | high |

`plan` 결과에는 이제 `logic` 블록이 붙는다. `new_defects` 는 저장소에 없던 `defects` 결과이고, `abox_consistent` 는 제안된 그래프에 OWL-DL 타블로를 돌린 결과다. 새 오류나 경고급 결함, 또는 기존 저장소에서 증명되지 않았던 비일관이 생기면 `risk_score` 가 `high` 가 되고 `risk_reasons` 가 이유를 적는다. 예산을 넘었거나 타블로가 다루지 않는 구문이 있으면 `abox_consistent: null` 과 이유를 내고 `true` 로 쓰지 않는다. 기본으로 켜져 있고 `--no-logic-check` 로 끌 수 있으며, 그때는 블록이 `not_checked` 라고 적는다.

주의할 점은 `apply` 가 이 판정으로 막히지 않는다는 것이다. `plan` 의 종료 코드도 그대로(오류일 때만 1)이고, 위험도는 보고일 뿐이다. CI 에서 게이트로 쓰려면 `risk_score` 를 직접 읽어 막아야 한다.

보존 확장 검사(`plan --check_conservativity`)는 1절의 901개 예시를 만든 기능이다. 비싼 연산이라 선택이고, 꺼져 있으면 `ran: false` 를 명시해 "검사 안 함" 과 "문제 없음" 이 같아 보이지 않게 한다.

## 4. 증명서: 파일 두 개와 검사기 하나

`reason --certificate <dir>` 은 두 TSV 파일을 쓴다. `asserted.tsv` 는 입력 트리플이고, `derivations.tsv` 는 한 줄에 규칙, 결론, 전제를 적는다. README 의 커피 예시는 트리플 3개를 넣어 3개를 도출하고 두 파일 합이 1.3 KB 다.

```
rdfs9    <ex:myCup> <rdf:type> <ex:Coffee>          <ex:myCup> <rdf:type> <ex:Espresso>     <ex:Espresso> <rdfs:subClassOf> <ex:Coffee>
rdfs11   <ex:Espresso> <rdfs:subClassOf> <ex:Drink> <ex:Espresso> <rdfs:subClassOf> <ex:Coffee> <ex:Coffee> <rdfs:subClassOf> <ex:Drink>
rdfs9    <ex:myCup> <rdf:type> <ex:Drink>           <ex:myCup> <rdf:type> <ex:Coffee>       <ex:Coffee> <rdfs:subClassOf> <ex:Drink>
```

검사기는 각 줄에서 두 가지를 확인한다. 그 규칙과 전제로부터 결론이 다시 나오는지, 그리고 각 전제가 입력이거나 **앞줄**의 결론인지다. 컵을 Beer 로 바꾼 위조 증명서는 `first_rejected: 2`, `rule: rdfs9` 와 함께 exit 1 로 거부된다. 검사기 `oo-cert` 에는 Lean 정리 `OOCert.certificate_sound` 가 붙어 있다.

![원문 그림 2. 공급사 그래프에서 단언 3, 도출 3, 위조 1 거부](https://raw.githubusercontent.com/fabio-rovai/open-ontologies/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/assets/demo-certify.svg)
출처: [Open Ontologies README "See the engine at work"](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/README.md#see-the-engine-at-work)

- 사람이 단언한 것은 `ex:Northwind` 가 제재 관할에 있다는 사실 하나이고, 강화 실사(enhanced due diligence) 필요성은 엔진이 도출했다
- 마지막에 전제는 그대로 두고 결론 하나만 위조한다. README 는 테스트가 그림과 검사기 출력이 다르면 실패한다고 적는다

판정 단어를 섞지 않는 규율이 눈에 띈다. 표준 규칙만 썼으면 `entailed`(`OOCert.entails_of_builtin_horn`), 사용자 규칙이 끼면 `entailed_under_supplied_rules`(`OOCert.horn_certificate_sound`)로 단어가 바뀐다. "모든 공급사는 적합하다" 같은 규칙을 넣으면 증명서는 언제나 통과하므로, 그 규칙이 가정이라는 사실을 판정에 싣는 것이다. README 표현은 "the rule is an assumption that the certificate carries, and it is not a fact that the certificate establishes" 다.

증명서가 파일이라는 점이 검사 시점을 넓힌다. 실행 직후의 사용자, 변경을 검토하는 CI, 몇 달 뒤의 감사자, 다른 에이전트가 보낸 주장을 받는 에이전트가 모두 같은 명령으로 검사한다. `asserted.sha256` 다이제스트로 증명서를 저장소 바이트에 묶을 수 있지만, README 는 이것이 바이트에 묶일 뿐 세계 상태에 묶이지 않는다고 한계를 적는다(바뀌었다가 되돌아간 저장소는 같은 답을 낸다, decision 0010 은 열린 과제). 이번 갱신에서는 같은 저장소에 대해 매번 같은 `derivations.tsv` 를 쓰도록 고쳤다(#427).

| 질문 | 돌려받는 것 | 검사 정리 |
|---|---|---|
| OWL 추론 | 도출 증명서 | `OOCert.certificate_sound` |
| 사용자 규칙으로 추론 | 증명서 + 다른 판정 단어 | `OOCert.horn_certificate_sound` |
| 만족 가능한가 | 유한 모델 | `Dl.satisfiable_of_checkModel` |
| 솔버 모델이 진짜인가 | 재생한 모델 | `Fol.satisfiable_of_check` |
| 비일관인가 | refutation | `OOCert.refutation_sound` |
| 데이터가 shape 에 맞는가 | 검증 보고서 | `Shacl.validate_spec` |
| 검색 슬라이스가 답을 지지하는가 | 주장별 보존 판정 | `OOCert.certificate_sound` |

## 5. 불만족 판정과 oo-refute

README 비교표에서 일반 추론기 대비 불만족(unsatisfiability) 답의 보증 칸은 "none, and the tool says so" 다. 이번 갱신에서 이 칸 일부가 채워졌다. 추론기는 이전에도 `refutation.tsv` 를 썼지만 `src/` 어디서도 검사기를 부르지 않아 보고가 `refutation_written_not_yet_checked` 에서 끝났다. 이제 실행이 `oo-refute` 를 찾아(`$OO_REFUTE`, Lean 빌드 경로, `PATH` 순) 직접 검사한다.

| 결과 | 판정 단어 |
|---|---|
| 검사기가 수락 | `refutation_accepted_by_this_machines_checker`, `checked_by_lean: true` |
| 거부하거나 읽을 수 없음 | `clash_found_by_this_engine` 유지, 검사기 출력은 `checker.stdout` 에 |
| 검사기가 없음 | `checker_absent_nothing_was_checked` ("which is not a pass") |

![증명서를 받을 수 있는 clash 규칙 수](assets/oo_refute_funnel.svg)

- OWL 2 RL 에서 `false` 를 결론하는 규칙 17개 중 Lean 쪽 조건(`OOCert.RefuteConditions`)이 있는 것은 12개, 엔진이 실제로 감지하는 것은 10개다
- 증명 가능성은 규칙이 아니라 증거(witness)마다 정해진다. `owl:maxCardinality 0` 처럼 `xsd:integer` 로 쓴 0 은 감지는 되지만 `certifiable: false` 다. 검사기가 `"0"^^xsd:nonNegativeInteger` 표기를 문자 그대로 비교하기 때문이다
- 감지하지 않은 규칙은 `rules_not_detected` 에 이유와 함께 나열된다. 따라서 clash 가 없다는 결과는 일관성 증명이 아니다

`onto_pack` 은 내보내기 전에, `onto_unpack` 은 받은 뒤에 같은 검사를 돌리고 거부되면 멈춘다. 엔진은 검사기의 판정 단어나 정리 이름을 엔진 필드에 복사하지 않는다. 누가 무엇을 확인했는지를 섞지 않는 규율이 여기서도 유지된다.

## 6. 검색 슬라이스: coverage 대신 주장 단위 보존

[decision 0007](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/decisions/0007-a-slice-preserves-a-conclusion-or-it-does-not.md) 이 GraphRAG 관점에서 가장 쓸모 있다. 원본 그래프 G 에서 잘라 낸 슬라이스 P 를 "트리플을 몇 % 담았나"(coverage)로 재면 함정에 빠진다.

- 레포의 피자 온톨로지에서 `NamedPizza rdfs:subClassOf Pizza` 한 줄만 뺀 슬라이스는 named-pizza 시드 23개에 대해 `aggregate_coverage_ratio: 1.0`, `ok: true` 지만, 원본이 도출하는 `Veneziana rdfs:subClassOf Food` 를 잃는다
- 반대로 트리플 3개짜리 슬라이스는 coverage 0.00128 인데 물어본 주장을 모두 유지하고, 각각 Lean 검사 증명서를 받는다
- coverage 는 슬라이스가 클수록 오르므로, 이 지표로 튜닝한 검색기는 맞는 것이 아니라 많이 가져오도록 배운다

대신 답이 기대는 주장 q 마다 G 와 P 가 각각 q 를 함의하는지 보고 판정한다.

| G 가 q 를 함의 | P 가 q 를 함의 | 판정 | 고칠 쪽 |
|---|---|---|---|
| 예 | 예 | `preserved_checked` 등 (증명서 첨부 여부로 세분) | 없음 |
| 예 | 아니오 | `lost_under_profile_unchecked` (29/78 규칙 범위 안에서) | 검색기 |
| 아니오 | 예 | P 가 G 의 부분집합이 아니거나 엔진 버그 | 파이프라인, 엔진 |
| 아니오 | 아니오 | `ungrounded_in_source` | 생성기 (근거 없는 주장) |

마지막 두 칸을 "유지 안 됨" 하나로 묶으면 검색기 문제와 환각 문제를 같은 담당에게 보내게 된다는 지적이 핵심이다. 보존 판정도 증명서 유무로 나뉜다. `preserved_checked` 는 Lean 검사를 거친 것, `preserved_asserted` 는 슬라이스에 글자 그대로 있어 조회만 한 것, `preserved_unchecked` 는 엔진이 도출했지만 검사기가 보지 않은 것이다. 10월 28일 #335 이후 저장소가 리터럴을 정규화하지 않아 `"1"` 을 가진 원본에 `"01"` 을 물으면 `ungrounded` 로 나온다는 부분 수정도 문서에 덧붙었다.

손실을 재는 것보다 나은 답은 잃을 수 없는 부분집합이다. `onto_module_extract` 는 서명(signature)에 대한 syntactic locality module 을 계산한다. 그 서명 위의 결론이 원본과 같다는 보장은 Cuenca Grau, Horrocks, Kazakov, Sattler (JAIR 31, 2008)의 정리이고, 도구는 이를 **인용만** 하며 Lean 으로 검사하지 않는다고 밝힌다. 대신 측정을 낸다. 피자 온톨로지에서 모듈은 공리 1,345개 중 238개였고, 결론 차이 2,583개 중 잃은 것은 0개였다([decision 0011](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/decisions/0011-a-module-carries-a-theorem-and-a-slice-carries-a-measurement.md)).

## 7. 복구와 예외: repair, 예외 컴파일

`defects` 는 어떤 클래스가 인스턴스를 가질 수 없는지 말하고, `onto_justify` 는 책임 있는 공리를 말한다. 무엇을 지울지는 아무도 말하지 않았다. 새 `repair`(#346)가 그 빈칸을 채운다. 모든 클래스를 coherent 하게 만드는 **최소 비용 공리 제거 집합**을 돌려준다. 탐색은 Davies and Bacchus (CP 2011)의 implicit hitting set 루프다. 지금까지 모은 충돌들의 hitting set 을 지우고 다시 검사하며, 중간에는 greedy 로, greedy 결과가 coherent 해지면 branch and bound 로 정확히 푼다.

가중치는 `owl:Axiom` reification 에서 읽는다. 기본 `cost` 는 지운 공리의 가중치 합을 줄이고, `--weights probability` 는 지운 공리의 log-odds 합을 줄인다. 확률을 그냥 더하면 "가장 그럴듯한 coherent 부분집합" 이 되지 않기 때문이다. CHANGELOG 의 예는 다음과 같다.

| 충돌 | `cost` | `probability` |
|---|---|---|
| `{a=0.6, c=0.9}`, `{b=0.6, c=0.9}` | c 하나 제거 | a, b 제거 |

`p = 1` 은 지울 수 없는 공리이고 그들끼리 충돌하면 `unrepairable` 이다. `--certificate-dir` 을 주면 최적성을 CNF 로 써서 picosat 으로 반박하고 `oo-lrat`(`Lrat.unsat_of_check`)으로 검사한다. 두 도구가 없으면 상태는 `undetermined` 이고 `refuted` 라고 쓰지 않는다. coherence 판정은 `defects` 가 보는 원자 named-class 조각(`subClassOf`, `disjointWith`, `equivalentClass`)에서만 한다.

예외 컴파일(#347, [decision 0019](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/decisions/0019-an-exception-is-compiled-and-not-inferred.md))은 기본값으로 만든 분류 체계 문제다. `Vehicle owl:disjointWith Building` 아래 `Houseboat` 을 둘 다에 넣으면 고전 논리에서 `Houseboat` 은 불만족이다. 이슈는 disjointness 를 defeasible(예외 허용)로 바꾸자고 했지만 그렇게 만들지 않고, `exc:exceptFor` 로 예외를 이름 붙여 선언한 뒤 **고전 공리로 컴파일**하는 길을 택했다. `X ⊥ Y` 를 지우고 예외 바깥의 하위 클래스 쌍마다 disjointness 를 다시 쓴다. 비용은 보고서에 남는다. 예시에서는 예외가 아닌 `Vehicle` 과 `Building` 도 `exempted_beyond_the_exceptions` 에 이름이 오른다.

decision 0019 가 defeasible 설계를 거부한 이유는 네 가지다.

1. 기계로 추출한 분류 체계에서 `inherited_disjoint` 대부분은 잘못된 부모라는 추출 오류다. defeasible 로 바꾸면 그 오류를 모두 예외로 덮는다
2. 대칭 disjointness 를 defeasible 로 읽으면 strict 판으로 붕괴한다. 살리려면 방향 있는 기본값 두 개로 나눠야 하는데, 그것은 사용자가 쓴 것과 다른 온톨로지다
3. rational closure (Casini and Straccia, JELIA 2010)는 예외 클래스가 충돌하지 않는 기본값까지 모두 잃는다
4. `defects` 만 예외를 읽으면 `reason`, `shacl`, 타블로, Lean 증명서가 서로 다른 답을 낸다. Lean 검사기는 monotone Horn 도출만 다루므로 비단조 결론에는 증명서가 없다

## 8. SHACL: 측정한 만큼만 말한다

SHACL 경로 7종 번역(#418)으로 W3C SHACL 테스트 120건 결과가 움직였다. 이전에는 직접 IRI 와 `sh:inversePath` 만 번역했고, 나머지 경로가 있으면 보고서 전체가 `conforms: null` 이 됐다.

![W3C SHACL 테스트 판정 변화](assets/oo_shacl_w3c.svg)

- PASS 가 62건에서 73건으로 늘고 FAIL 은 15건에서 13건, UNDETERMINED 는 43건에서 34건으로 줄었다. `core/path` 11건이 모두 PASS 로 바뀐 몫이 크다
- 전체 튜플을 비교하는 열은 PASS 54 에서 65 다. 여전히 120건 중 3분의 1 가까이는 판정 보류다

SHACL 결과를 W3C `sh:ValidationReport` RDF 로 쓰는 기능(#318)도 들어왔다. 현재 통과하는 `core/` 56건 중 48건이 RDFC-1.0 정규화 뒤 기대 보고서와 일치하고, 다른 8건은 테스트 파일에 원인과 함께 이름이 적혀 있다. 판정 보류는 `sh:conforms false` 와 `oo:undetermined true` 로 쓰고 `true` 로 쓰지 않는다.

[decision 0018](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/decisions/0018-conformance-is-not-truth.md) 은 이 영역의 전제를 정한다. SHACL 통과는 shapes 그래프와 데이터 그래프에 대한 진술일 뿐 데이터가 참이라는 뜻이 아니다. 문서는 이를 "the dual of reward hacking on a verifier" 라고 부르고, 검증기를 통과하지만 사실은 빠진 데이터를 만드는 적대적 테스트 14개를 둔다.

## 9. 실제 파일 감사 예: HQDM 과 세 주장

![원문 그림 3. HQDM 의 RDFS 판과 OWL 판 감사 결과](https://raw.githubusercontent.com/fabio-rovai/open-ontologies/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/assets/hqdm-audit.svg)
출처: [Open Ontologies README 두 번째 그림](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/README.md), 방법은 [docs/assets/hqdm/PROVENANCE.md](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/assets/hqdm/PROVENANCE.md)

- 왼쪽 RDFS 판은 `owl:` 용어가 없어 불만족 클래스가 생길 수 없지만, 클래스로 쓰고 선언하지 않은 용어 23개, 관계를 가리키는 `rdfs:range` 12개, 밑줄 하나 차이 이름 쌍 13개가 있다
- 오른쪽 OWL 판은 그 세 검사를 통과하지만 이름 있는 클래스 중 190개가 만족, 39개가 불만족이다. HermiT 도 같은 39개를 불만족이라 한다
- README 는 HermiT 결과를 "opinion" 으로 부르고, 이 그림이 증명이 아니라고 스스로 적는다. 외부 추론기와의 일치는 증거이지 보증이 아니라는 구분이다

![원문 그림 4. 실제 실행으로 확인한 세 주장](https://raw.githubusercontent.com/fabio-rovai/open-ontologies/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/assets/certified-claims.svg)
출처: [Open Ontologies README "Three claims that used to travel on trust"](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/README.md#three-claims-that-used-to-travel-on-trust)

- crosswalk: 양쪽을 따로 추론해 entailment 가 지지하지 않는 `exactMatch` 를 강등하고 SSSOM 으로 출력한다. 계층 위치를 비교할 뿐 의미를 비교하지 않으므로 반박만 하고 주장을 강화하지 않는다. `crosswalk-probe` 는 대상 쪽 clash 가 나면 exit 1
- 모듈별 추론: 모순되는 맥락(새는 난다, 펭귄은 새이고 날지 않는다)을 모듈마다 따로 추론해 n 개 중 k 개가 함의하면 참으로 본다
- 행렬곱: `oo-matcert` 가 정수 행렬곱을 정의대로 다시 계산한다(`MatCert.mul_of_check`). Freivalds 는 확률 의견, 부동소수점은 허용 오차로만 보고한다

## 10. 활동과 성숙도

![Open Ontologies 월별 커밋 수와 릴리즈](assets/oo_activity.svg)

- 9월에 릴리즈 7개(v1.2.1 ~ v2.0.1)가 몰렸고, 10월 23일 v2.1.0 이후 한 달 넘게 태그가 없다. 11월 커밋 222개는 대부분 `Unreleased` 에 쌓여 있다
- 이전 노트 이후 별은 약 2.1배가 됐다. 관심도 지표이지 운영 검증의 근거는 아니다

CHANGELOG `Unreleased` 는 1,228줄이다. Added 외에 Fixed 항목이 길고, 그중에는 타블로가 공리를 빠뜨렸는데도 OWL-DL 이 `consistent: true` 를 내던 문제(#356), 손상된 스냅숏으로 롤백하면 저장소가 빈 채로 남던 문제(#377), rmcp 1.4 → 3.9 보안 업데이트처럼 운영 판단에 영향이 큰 것도 있다. 고친 기록을 공개하는 태도는 장점이지만, 반대로 한 달 사이 이런 결함이 계속 발견된다는 뜻이기도 하다.

README 는 ASD-STE100 Simplified Technical English 규칙(문장 25단어 이하, 문단 6문장 이하)을 따르고 테스트가 이를 검사한다. 수치가 든 그림도 실행 결과로 다시 계산하는 테스트를 두고 있어, 문서와 코드가 어긋나는 것을 막는 장치가 촘촘하다.

## 11. NVIDIA Auto Ontology 와의 비교

둘 다 "온톨로지" 와 MCP 를 내세우지만 다루는 단계가 다르다. Auto Ontology 는 관계형 DB 메타데이터에서 LLM 으로 시맨틱 레이어를 **만들고** Text-to-SQL 로 답한다. Open Ontologies 는 이미 있는 RDF/OWL 온톨로지의 **변경과 추론을 검증**한다. 아래 Auto Ontology 쪽 내용은 [같은 레포의 Auto Ontology 노트](%5B20260427%5D%20NVIDIA_auto-ontology_에이전트용_시맨틱레이어_TextToSQL.md)(커밋 `eb8dd06` 기준, 2026-11-12 재확인)에서 옮겼고, 별 수만 2026-11-30 GitHub API 로 다시 확인했다.

| 항목 | Open Ontologies | NVIDIA Auto Ontology |
|---|---|---|
| 출발점 | 사람이 쓴 RDF/OWL 온톨로지 파일 | 연결한 관계형 DB 의 테이블, 컬럼, 키, 쿼리 이력 |
| 산출물 | `plan` 보고서, 추론 결과, 증명서 파일 | 시맨틱 레이어(Term, 컬럼 속성, SQL 식 속성, 추론 외래키), YAML |
| 데이터 모델 | RDF 트리플, OWL, SHACL | RDF 를 쓰지 않음. Postgres 테이블 + pgvector |
| LLM 의 자리 | 엔진 밖. MCP 클라이언트가 도구를 부름. 엔진 원격 호출은 선택 임베딩뿐 | 엔진 안. 설명, Term, 외래키 선택, 속성 판정, 연결 SQL, 최종 SQL 을 LLM 이 정함 |
| deterministic 한 부분 | 추론, 검사, 증명서 검사 전체 | 추출, 파싱, 프로파일링, 커밋 순서, 선언 외래키, SQL 사후 검사와 probe |
| 검증 방식 | Lean 검사기로 도출 단계를 다시 확인. 판정 단어에 가정을 실음 | SQL 구문, 정적 검사, 리터럴과 조인 경로를 실제 DB 에 probe. `check_answerable` 커버리지로 되묻기 |
| 인증 | 증명서 파일과 검사 정리 | `certified` 불리언 칸. 승격 workflow 는 로드맵(#268) |
| 변경 관리 | plan, apply, drift, rollback, 보존 확장 검사 | YAML 가져오기와 내보내기. 증분 갱신은 로드맵(#258) |
| MCP | `onto_*` 118개 (읽기와 쓰기) | 읽기 전용 9개 + CLI + REST, 스킬 3종 |
| 배포 형태 | Rust 단일 바이너리, Docker 이미지 | 서비스 4개(FastAPI, Next.js, 수집 워커, Postgres) + 선택 Vault |
| 공개 수치 | W3C SHACL 테스트, ORE 2015 OFN round-trip, 실제 온톨로지 감사 수치 | Text-to-SQL 정확도 없음. 스킬 평가만 |
| 라이선스, 별 | MIT, 3,135개 | Apache-2.0, 17,852개 |

가장 큰 차이는 **LLM 이 만든 것을 누가 확인하느냐** 다. Auto Ontology 는 LLM 이 용어와 외래키를 추론해 레이어를 채우고, 확인은 SQL 을 실행해 보는 사후 probe 와 사람이 켜는 불리언 칸에 맡긴다. Open Ontologies 는 무엇을 넣었는지는 묻지 않고, 넣은 것으로부터 나온 결론이 규칙대로인지를 기계가 다시 검사할 수 있게 한다. 앞쪽은 "빈 스키마를 빨리 채우기" 에 강하고, 뒤쪽은 "이미 있는 정의를 안전하게 바꾸기" 에 강하다.

그래서 두 도구는 경쟁보다 앞뒤 단계에 가깝다. 일반론으로 보면, LLM 이 뽑은 용어와 관계를 RDF/OWL 로 옮길 수 있는 시스템이라면 Open Ontologies 의 `plan` 과 `defects` 로 그 초안의 불만족 클래스와 결론 변화를 검토하는 흐름을 생각할 수 있다. decision 0019 가 "기계로 추출한 분류 체계의 disjointness 충돌은 대부분 추출 오류" 라고 본 것도 이 흐름과 맞닿는다. 다만 Auto Ontology 의 레이어는 RDF 가 아니어서 바로 연결되지 않고 변환 단계가 필요하다. 이 결합은 두 레포 어디에도 구현돼 있지 않다.

두 도구가 공유하는 규율도 있다. 둘 다 "근거가 모자라면 답을 만들지 않는다" 를 장치로 둔다. Auto Ontology 의 `check_answerable` 은 후보 커버리지가 낮으면 되묻고, Open Ontologies 는 꺼진 검사를 `ran: false`, 검사기 부재를 `checker_absent_nothing_was_checked` 로 적는다. 차이는 Auto Ontology 가 coverage 를 판단 근거로 쓰는 반면, Open Ontologies 의 decision 0007 은 coverage 를 보증으로 쓰지 말라고 하는 점이다. 같은 단어가 두 레포에서 반대 역할을 한다.

같은 계열 노트로 [auto-ontology-eval 대조 평가](%5B20260702%5D%20NVIDIA_auto-ontology-eval_TextToSQL_온톨로지효과_대조평가.md)와 [auto-ontology-mcp](%5B20261106%5D%20gogoymh_auto-ontology-mcp_MCP_시맨틱레이어_개인지식저장소.md)가 있다.

## 12. 읽을 때 감안할 것

!!! warning "보증의 범위"
    - Lean 검사기가 보증하는 것은 **증명서에 적힌 도출 단계가 규칙대로라는 것**이다. 엔진이 결론을 빠뜨리지 않았다는 완전성은 보증하지 않는다
    - 규칙 표는 OWL 2 RL 78개 중 29개다. `lost_under_profile_unchecked` 나 `ungrounded_in_source` 는 "이 규칙 범위에서 도출 안 됨" 이지 거짓이라는 뜻이 아니다
    - 불만족 판정은 17개 clash 규칙 중 10개만 증명서를 받는다. clash 가 없다는 결과는 일관성 증명이 아니다
    - locality module 의 보존 보장은 논문 정리를 인용한 것이고 레포 안에서 기계 검사하지 않는다
    - Rust 엔진과 Python 엔진의 일치는 독립 검증이 아니다. README 스스로 "The two engines are not independent" 라고 적는다. 같은 알고리즘이고 Python 주석이 Rust 줄을 인용한다. 독립된 쪽은 Lean 검사기다

- 사실상 1인 프로젝트이고 기능 범위가 넓다(MCP 도구 118개, 인과 검증, PDDL 계획, 임상 매핑까지). 변경 관리 루프와 증명서 검사기 외의 성숙도는 확인하지 않았다
- 이번 갱신의 새 기능 다수는 릴리즈되지 않았다. 릴리즈 바이너리(v2.1.0)로는 `repair`, 예외 컴파일, oo-refute 연결을 쓸 수 없고 소스 빌드가 필요하다
- `apply` 는 `plan` 의 위험도로 막히지 않는다. 게이트는 사용자가 만들어야 한다
- 기본 저장 모드가 메모리라서 `load` 와 `reason` 을 따로 실행하면 빈 저장소에서 추론한다. `--data-dir` 을 빼면 `~/.open-ontologies` 에 쓴다. README 가 직접 경고한다
- 이 노트의 수치(901, 0.00128, 257, SHACL 120건 등)는 README, CHANGELOG, 문서에서 옮겼고 직접 실행하지 않았다

## 13. 생태계와 파생 자료

| 자료 | 내용 |
|---|---|
| [open-ontologies-lite](https://github.com/fabio-rovai/open-ontologies/tree/ef583f5ed26d73bce447d0c659d783d3a74e4925/python) | 순수 Python 두 번째 엔진. Rust 없이 추론하고 같은 Lean 검사기로 증명서를 검사 |
| [OpenCheir](https://github.com/fabio-rovai/opencheir) | 같은 저자의 동반 MCP 서버. 온톨로지 작업 세션에 저장 후 검증, 푸시 전 버전 같은 규칙을 강제 |
| [Obsidian 플러그인](https://github.com/fabio-rovai/obsidian-open-ontologies) | Obsidian 노트를 지식 그래프로 다루는 연결 |
| [ECOSYSTEM.md](https://github.com/fabio-rovai/open-ontologies/blob/ef583f5ed26d73bce447d0c659d783d3a74e4925/ECOSYSTEM.md) | 커뮤니티 팩, 스킬, WASM 플러그인 기여 경로 |
| [docs/decisions](https://github.com/fabio-rovai/open-ontologies/tree/ef583f5ed26d73bce447d0c659d783d3a74e4925/docs/decisions) | 설계 판단 18개. "An inference is not an assertion", "A prover is an oracle and a translation is a theorem" 처럼 제목이 곧 규칙이다 |
| [CIVeX (arXiv:2605.09168)](https://arxiv.org/abs/2605.09168) | 같은 저자의 언어 에이전트 인과 개입 검증 논문. 본문은 읽지 않았다 |

관련 노트: 검색 평가는 [GraphRAG-Bench 정리](../papers/[20260929]%20GraphRAG-Bench_When_to_use_Graphs_in_RAG.md)와 함께 볼 만하다. 온톨로지를 만드는 쪽인 [OpenCrab 정리]([20260322]%20AlexAI-MCP_OpenCrab_MCP로_붙이는_온톨로지_공장.md)와 대비된다.

## 14. 결론

RDF/OWL 온톨로지를 운영하면서 변경 이력과 추론 결과를 감사해야 하는 환경이라면 `plan` 의 결론 변화 보고와 Lean 증명서가 바로 쓸모 있다. 이번 갱신으로 `plan` 이 논리 결함을 위험도에 반영하고, 불만족 판정 일부가 증명서를 받고, `repair` 가 무엇을 지울지까지 제안하면서 "변경 전에 결과를 본다" 는 루프가 한층 닫혔다. 다만 새 기능 대부분이 아직 릴리즈되지 않았고, 보증 범위는 규칙 29/78 과 clash 10/17 로 좁다.

NVIDIA Auto Ontology 와 나란히 보면 역할이 분명해진다. Auto Ontology 는 LLM 으로 빈 시맨틱 레이어를 빠르게 채우는 도구이고, Open Ontologies 는 이미 있는 정의를 바꿀 때 결과를 기계로 다시 확인하게 하는 도구다. 추론 단계가 없는 속성 그래프나 SQL 중심 환경이라면 도구 자체보다 규율 쪽이 가져갈 만하다. coverage 대신 주장 단위 판정, 가정을 실은 판정 단어, `ran: false` 와 `checker_absent` 처럼 확인하지 않은 것을 확인하지 않았다고 적는 습관은 어떤 검색 평가와 생성 파이프라인에도 옮겨 쓸 수 있다.
