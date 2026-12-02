# 코드로 본 기여: #647과 #764

버그가 있던 코드, 내가 고친 #647 코드, 머지된 #764 코드를 함수와 테스트 단위로 대조합니다. 코드 링크는 모두 커밋 고정 링크입니다.

## 결론

| 항목 | 내용 |
| --- | --- |
| 답 | #647의 핵심 아이디어인 "저장 값으로 확인할 수 없는 LLM pick은 warehouse 전체 컬럼으로 다시 잰다"가 #764 `_confirm_by_values`에 있습니다. FK 값 상한 1000개, text cast 재시도, distinct 값 기준 total과 held 측정도 같습니다. #764는 여기에 우연 검정, `TRIM`, timeout 처리, `IN` 기반 측정을 더했습니다 |
| 근거 핵심 | #647 `_PROBE_FK_VALUES = 1000`과 #764 `_CAPPED_FK_VALUES = 1000`. #647 `for as_text in (False, True)`와 #764 `_full_counts`의 같은 반복. #646 재현 상황과 같은 #764 테스트 `test_pick_beyond_the_stored_values_is_decided_by_the_full_columns` |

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

## 4. 테스트 대조

#647 테스트와 같은 상황을 다루는 #764 테스트입니다. #764 테스트 파일은 [머지 커밋 기준](https://github.com/NVIDIA/auto-ontology/blob/474122419385f24d116590557012959e49532d65/auto_ontology/semantic/tests/test_semantic_fk.py)입니다.

| 상황 | #647 | #764 |
| --- | --- | --- |
| FK 값이 key 저장 값 20개 범위 밖 (#646 재현) | `test_pick_outside_the_stored_key_range_is_confirmed_in_the_warehouse` | `test_pick_beyond_the_stored_values_is_decided_by_the_full_columns` (L354) |
| 저장 범위에 걸린 값이 고아 코드뿐 | `test_pick_whose_stored_overlap_is_only_orphans_is_confirmed_in_the_warehouse` | `_confirm_by_values`의 `truncated` 분기 |
| 실제 SQLite에서 distinct 값 기준 비율 | `test_containment_probe_counts_distinct_fk_values_held_by_the_key` | `test_full_containment_counts_distinct_values_over_both_columns` (L380) |
| 타입 오류 뒤 text 재시도 | `test_a_probe_that_cannot_run_confirms_nothing_after_a_text_retry` | `test_a_type_mismatch_is_retried_as_text` (L662) |
| 기준 아래면 버림 | `test_pick_the_warehouse_finds_below_the_threshold_is_not_confirmed` | `test_pick_held_as_often_as_chance_is_not_taken` (우연 검정까지 통과 못 하면 버림) |
| pick 외 hit | `test_hits_the_llm_did_not_pick_are_not_probed` (재지 않음) | `test_a_hit_overruling_the_llm_needs_the_full_columns` (전체 컬럼으로 재야만 LLM을 뒤집음) |

#764의 L354 테스트는 FK `manager.player_id`의 값(`actama99`, `adairbi99`)이 key `player.player_id`의 저장 값 20개(`aa00`~`aa19`) 뒤에서 시작하는 상황입니다. #646 재현 코드의 `P15000`이 `P10000`~`P10019` 뒤에 있는 것과 같은 구조입니다.

```python
def test_pick_beyond_the_stored_values_is_decided_by_the_full_columns() -> None:
    """``manager.player_id`` starts after ``player.player_id``'s 20 lowest ids."""
    key_values = [f"aa{i:02d}" for i in range(20)]
    keys = _keys([_key_row("player-id", "table-2", key_values)])
    values = ["actama99", "adairbi99"]
    hits = [_hit("player-id", "table-2")]

    with patch("auto_ontology.semantic.semantic_fk._full_counts",
               return_value=semantic_fk._Counts(99, 100)):
        assert semantic_fk._confirm_by_values(
            _fk_column(values), values, hits, "player-id", keys) == "player-id"
    with patch("auto_ontology.semantic.semantic_fk._full_counts", return_value=None):
        assert semantic_fk._confirm_by_values(
            _fk_column(values), values, hits, "player-id", keys) is None
```

#647에만 있고 #764에는 없는 테스트는 자기 참조 계층(`test_department_self_reference_outside_stored_key_range`, cafzal 공동 작성)과 mock 결과 방어(`test_probe_share_ignores_anything_but_a_frame`)입니다.
