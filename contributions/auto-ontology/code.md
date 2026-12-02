# 코드로 본 기여: #647과 #764, #645와 #674

내가 쓴 코드가 어디에 있고, 메인테이너 코드와 어떻게 이어지는지 함수 단위로 대조합니다. 코드 링크는 모두 커밋 고정 링크입니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | #647의 핵심 아이디어인 "LLM이 고른 key는 저장 값 대신 warehouse 전체 컬럼으로 다시 잰다"는 #764 `_confirm_by_values`에 그대로 살아 있습니다. FK 값 상한 1000개, text cast 재시도도 같습니다. #645의 evidence 저장 코드는 #674에 workdd 작성 커밋 3개로 들어가 있습니다 |
| 근거 핵심 | #647 `_PROBE_FK_VALUES = 1000`과 #764 `_CAPPED_FK_VALUES = 1000`. #647 `for as_text in (False, True)`와 #764 `_full_counts`의 같은 반복. #674 커밋 `2c3235e9`의 작성자는 workdd |
| 지금 할 일 | 없습니다. #674 머지를 기다립니다 |

| 기준 커밋 | 링크 |
| --- | --- |
| #647 시작점 (main) | [`c96048c4`](https://github.com/NVIDIA/auto-ontology/commit/c96048c4aefd7a9355647fec2c2518b1d436a536) |
| #647 마지막 head | [`517186c8`](https://github.com/NVIDIA/auto-ontology/pull/647/commits/517186c82cbb6a298a1aedfbe6a29ec2c3f1ddd5) |
| #764 머지 커밋 | [`47412241`](https://github.com/NVIDIA/auto-ontology/commit/474122419385f24d116590557012959e49532d65) |

## 1. 버그가 있던 코드 (main `c96048c4`)

`_confirm_by_values`는 LLM의 pick부터 vector hit 순서로 돌면서, 각 hit의 **저장된 값 20개**와 FK의 저장된 값 20개를 비교했습니다.

```python
# auto_ontology/semantic/semantic_fk.py (c96048c4)
for attribute_id in ordered:
    if contains(
        fk_values, keys.values(attribute_id), limit=KEY_DISTINCT_VALUES_LIMIT
    ):
        ...
        return attribute_id
```

`keys.values()`는 key 컬럼의 가장 작은 distinct 값 20개입니다. #646 재현 코드로 보면 이렇습니다.

| 값 | 내용 |
| --- | --- |
| key 전체 | `P10000` ~ `P19999` (1만 개) |
| FK 전체 | `P15000` ~ `P15499`, 모두 key에 있음. 실제 containment 1.0 |
| key 저장 값 | `P10000` ~ `P10019` |
| FK 저장 값 | `P15000` ~ `P15019` |
| `containment(fk_stored, key_stored)` | `None` (겹치는 범위가 없음) |
| `_resolve_via_vdb(...)` | `None`. LLM이 `products-code`를 맞게 골랐는데 버려짐 |

## 2. #647이 바꾼 코드

변경은 `semantic_fk.py` +112줄, 테스트 +196줄입니다 ([diff](https://github.com/NVIDIA/auto-ontology/pull/647/files)).

### 2-1. 진입점: pick에만 warehouse 확인을 붙임

```python
# _confirm_by_values (517186c8 L656)
if contains(
    fk_values, keys.values(attribute_id), limit=KEY_DISTINCT_VALUES_LIMIT
) or (attribute_id == selected and _held_in_warehouse(keys, col, selected)):
```

- 저장 값 비교가 실패했을 때만 `or` 오른쪽이 실행됩니다
- `attribute_id == selected` 조건 때문에 **LLM의 pick만** warehouse로 잽니다. 다른 hit는 저장 값 비교 그대로라, LLM 판단을 값으로 뒤집는 경로는 늘지 않습니다
- 우연한 일치를 막는 기존 장치(`votes.VoteTypeId`가 `comments.Id`에 우연히 담기는 경우)를 건드리지 않으려는 선택입니다

### 2-2. 판정과 측정 분리

```python
_PROBE_FK_VALUES = 1000

def _held_in_warehouse(keys, col, attribute_id) -> bool:
    share = _warehouse_containment(keys, col, attribute_id)
    return share is not None and share >= MIN_CONTAINMENT
```

`_warehouse_containment`는 비율만 돌려주고, 기준(`MIN_CONTAINMENT`) 비교는 `_held_in_warehouse`가 합니다. 두 번째 커밋 [`cabe7284`](https://github.com/NVIDIA/auto-ontology/pull/647/commits/cabe7284d40fabf739ba91a62e12d79a6d105b9a) "Return the measured share" 가 이렇게 나눴습니다. 측정값을 로그에 남기고 테스트에서 비율을 직접 확인하기 위해서입니다.

### 2-3. 측정: 타입이 안 맞으면 text로 다시

```python
for as_text in (False, True):
    sql = _containment_probe_sql(keys.connector, col, target, as_text=as_text)
    try:
        df = execute_capped(keys.connector, sql)
    except Exception as exc:
        logger.info("... containment probe %s failed%s (%s)", ...)
        continue
    share = _probe_share(df)
    return share
return None
```

- 처음에는 원래 타입끼리, 실패하면 양쪽을 `TEXT`로 cast해서 한 번 더 돌립니다. 기존 `_join_returns_rows`와 같은 방식입니다
- 둘 다 실패하면 `None`이고, `None`은 확인하지 않음으로 처리됩니다

### 2-4. SQL: FK 값 1000개를 key와 LEFT JOIN

```sql
SELECT COUNT(DISTINCT f.v) AS total,
       COUNT(DISTINCT CASE WHEN k.v IS NOT NULL THEN f.v END) AS held
FROM (SELECT DISTINCT "fk_col" AS v FROM fk_table
      WHERE "fk_col" IS NOT NULL LIMIT 1000) f
LEFT JOIN (SELECT DISTINCT "key_col" AS v FROM key_table) k
  ON f.v = k.v          -- as_text 이면 CAST(f.v AS TEXT) = CAST(k.v AS TEXT)
```

- 식별자는 sqlglot `exp.to_identifier(..., quoted=True)`로 만들고 dialect별로 렌더링합니다
- 세 번째 커밋 [`1dd1e33b`](https://github.com/NVIDIA/auto-ontology/pull/647/commits/1dd1e33b1bbfd87845f2b77082273f8b173d22a0)는 CodeRabbit 지적을 반영해 `COUNT`를 `COUNT(DISTINCT ...)`로 바꿨습니다. key에 `'100'`과 `'0100'`이 있고 implicit numeric cast로 FK 값 하나에 둘 다 붙으면, FK 값 하나가 두 번 세져 비율이 부풀기 때문입니다

### 2-5. 결과 해석: 진짜 DataFrame만 믿음

```python
def _probe_share(df) -> float | None:
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    total, held = int(df.iloc[0, 0]), int(df.iloc[0, 1])
    return held / total if total > 0 else None
```

테스트에서 쓰는 `MagicMock`은 `iloc`에 아무 값이나 돌려주고, `int()`가 그것을 1로 바꿉니다. 그러면 containment 100%로 읽혀 기존 테스트의 mock connector가 모든 pick을 확인해 버립니다. `isinstance` 검사는 그것을 막습니다.

### 2-6. 테스트 8개

| 테스트 | 확인하는 것 |
| --- | --- |
| `test_pick_outside_the_stored_key_range_is_confirmed_in_the_warehouse` | #646 재현. 저장 범위 밖 pick이 warehouse로 확인됨 |
| `test_pick_whose_stored_overlap_is_only_orphans_is_confirmed_in_the_warehouse` | 저장 범위에 걸린 값이 고아 코드뿐이라 0%로 읽히던 경우 |
| `test_pick_the_warehouse_finds_below_the_threshold_is_not_confirmed` | warehouse 비율이 기준 아래면 버림 |
| `test_a_probe_that_cannot_run_confirms_nothing_after_a_text_retry` | 두 번 다 실패하면 확인하지 않음, text 재시도가 일어남 |
| `test_hits_the_llm_did_not_pick_are_not_probed` | pick이 아닌 hit에는 쿼리를 보내지 않음 |
| `test_containment_probe_counts_distinct_fk_values_held_by_the_key` | 실제 SQLite에서 SQL이 맞는 비율을 냄 |
| `test_probe_share_ignores_anything_but_a_frame` | mock 결과를 100%로 읽지 않음 |
| `test_department_self_reference_outside_stored_key_range` | cafzal 패치 (`517186c8`, Co-authored-by cafzal). #669의 자기 참조 계층. 10/11은 확인, 9/11은 join이 행을 돌려줘도 거부 |

## 3. #764는 이것을 어떻게 넓혔나

[#764 머지 커밋의 `_confirm_by_values`](https://github.com/NVIDIA/auto-ontology/blob/474122419385f24d116590557012959e49532d65/auto_ontology/semantic/semantic_fk.py#L722-L830)입니다. `semantic_fk.py` 한 파일만 +721줄입니다.

### 3-1. 같은 것

| #647 | #764 | 비고 |
| --- | --- | --- |
| 저장 값 비교가 안 되면 pick을 warehouse로 잼 | "The full columns also decide when the stored values cannot be compared at all" | 같은 아이디어 |
| `_PROBE_FK_VALUES = 1000` | `_CAPPED_FK_VALUES = 1000` | 같은 상한 |
| `for as_text in (False, True)` | `_full_counts`의 `for as_text in (False, True)` | 같은 text cast 재시도 |
| `COUNT(DISTINCT ...)` 두 개로 total, held | `_containment_sql`이 같은 두 값을 셈 | 같은 측정 |
| 실패하면 확인하지 않음 | `full is None` 이면 `continue` | 같은 실패 처리 |

### 3-2. 다른 것

| 주제 | #647 | #764 |
| --- | --- | --- |
| 기본 범위 | FK 값 최대 1000개만 항상 잼 | 전체 컬럼을 먼저 재고, timeout이 나면 1000개로 한 번 더 (`_full_counts`). 1000개로 잰 결과는 `complete=False` |
| 언제 재나 | 저장 비교가 실패하면 잼 | 저장 값을 비교할 수 없거나, 비교가 기준 아래인데 key 저장 값이 20개로 잘렸으면 (`truncated`) 잼 |
| pick이 아닌 hit | 저장 값 비교만 | 전체 컬럼으로 잼. 다만 timeout으로 잘린 count로는 LLM을 뒤집지 못함 |
| 낮은 containment | 기준 아래면 버림 | `_beats_chance`: 정수는 FK 값을 ±1~±5 밀어 본 비율, text는 무관한 key 컬럼(decoy) 비율을 우연 기준으로 삼고, 실제 비율이 그 3배 이상이고 (`_CHANCE_FACTOR = 3.0`), 이름이 단어 하나를 공유하고, 3개 이상 맞으면 받아들임 |
| 공백 | 없음 | `is_padded`면 양쪽을 `TRIM`한 text로만 비교 |
| 비교 연산 | `LEFT JOIN ... ON f.v = k.v` | `IN`. ClickHouse는 `join_use_nulls`가 없으면 안 맞은 join 행을 NULL 대신 기본값으로 채워 전부 held로 세기 때문 |
| 버린 hit 기록 | 없음 | 전체 컬럼이 거부한 hit를 `rejected`에 넣어, 값만으로 찾는 단계가 다시 내놓지 않게 함 |

#647에서 한계로 적어 둔 것("distinct 값 기준 containment가 row 기준보다 낮아 FK 1개가 여전히 기준 아래")은 #764의 `_beats_chance`가 다루는 경우입니다.

## 4. #645 코드가 #674에 들어간 모습

[#674](https://github.com/NVIDIA/auto-ontology/pull/674)의 커밋 6개 중 앞 3개가 workdd 작성입니다.

| 커밋 | 작성자 | 변경 |
| --- | --- | --- |
| `2c3235e9` Persist how each semantic FK was resolved | workdd | 12개 파일, +550/-25 |
| `513109c7` Record the pick's distance when an ambiguous column confirms it | workdd | 3개 파일, +25/-3 |
| `18cf4b42` Attribute the new migration to its author | workdd | migration 저작권 표기 |
| `f3537cb7` Record whether the join check confirmed each semantic FK | cafzal | 위에 join 확인 여부 추가 |
| `8af4e957` List a table's semantic FKs and their evidence in its details | cafzal | 테이블 상세 화면에 표시 |
| `ae33cc19` Annotate the semantic FK evidence test helpers | cafzal | 테스트 정리 |

### 4-1. 저장 스키마 (`2c3235e9`)

alembic migration `56fca9b01e20_add_semantic_fk_evidence.py`가 `column__semantic_fk`에 컬럼 4개와 check constraint를 더합니다.

```python
op.add_column("column__semantic_fk", sa.Column("method", sa.Text(), nullable=True))
op.add_column("column__semantic_fk", sa.Column("containment", sa.Float(), nullable=True))
op.add_column("column__semantic_fk", sa.Column("vector_distance", sa.Float(), nullable=True))
op.add_column("column__semantic_fk", sa.Column("rationale", sa.Text(), nullable=True))
op.create_check_constraint(
    op.f("ck_column__semantic_fk_method_value"),
    "column__semantic_fk",
    "method IS NULL OR method IN "
    "('declared', 'llm_pick', 'value_confirmed', 'value_match')",
)
```

| 컬럼 | 뜻 |
| --- | --- |
| `method` | `declared`, `llm_pick`, `value_confirmed`, `value_match` 중 하나. 선언된 FK인지 추론인지 구분 |
| `containment` | FK의 비교 가능한 값 중 key에 있는 비율 |
| `vector_distance` | 고른 vector hit의 retriever 거리 |
| `rationale` | LLM이 밝힌 pick 이유 |

이전에 만든 edge, evidence 없이 import된 edge는 넷 다 `NULL`입니다.

### 4-2. 측정값을 버리지 않고 모으기 (`2c3235e9`)

compile은 원래 containment, 거리, LLM 이유를 다 계산하고 버렸습니다. resolver는 attribute id만 돌려주므로, 호출하는 쪽이 `_Trace`를 넘겨 채우게 했습니다.

```python
@dataclass
class _Trace:
    method: str | None = None
    containment: float | None = None
    vector_distance: float | None = None
    rationale: str | None = None

    def evidence(self) -> SemanticFkEvidence | None:
        if self.method is None:
            return None
        return SemanticFkEvidence(method=self.method, containment=self.containment,
                                  vector_distance=self.vector_distance,
                                  rationale=self.rationale)
```

```python
# _resolve_semantic_fks
trace = _Trace()
attr_id = _resolve_via_vdb(col, retriever, database_name, keys, families, trace=trace)
if attr_id and merge_semantic_fk(col["id"], attr_id, trace.evidence()):
    ...
# 선언된 FK
merge_semantic_fk(col["id"], attr_id, SemanticFkEvidence(method="declared"))
```

model export와 import(`dal/model_interchange.py`, `server/model_interchange/schemas.py`)에도 네 값을 실어, 모델을 옮겨도 근거가 따라가게 했습니다.

### 4-3. 리뷰 반영 (`513109c7`)

ambiguous 컬럼이면 hit 목록을 비웠는데, 그 바람에 확인된 pick의 거리도 사라졌습니다. 목록은 그대로 두고 대체 후보만 비우게 고쳤습니다.

```python
# 전
if is_value_search_ambiguous(str(col.get("name") or ""), fk_values):
    hits = []
for hit in sorted(hits, key=_hit_score):
# 후
fallbacks = (
    [] if is_value_search_ambiguous(str(col.get("name") or ""), fk_values) else hits
)
for hit in sorted(fallbacks, key=_hit_score):
```
