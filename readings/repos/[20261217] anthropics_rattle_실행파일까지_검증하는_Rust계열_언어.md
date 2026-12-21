# Rattle: 실행 파일의 바이트까지 증명하는 Rust 계열 언어와 증명 보조기 AnTT, x86 형식 모델

- **원문**: [anthropics/rattle](https://github.com/anthropics/rattle) (Anthropic PBC). README 첫 줄이 "Research preview. Not maintained and not accepting contributions." 이고, 보안 감사를 받지 않았으니 신뢰할 수 없는 코드의 배포나 검증에 쓰지 말라는 경고가 붙어 있다
- **저장소 생성**: 2026-12-17. 읽은 커밋 [`3237c14`](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) (2026-12-17), 커밋 1개, 기여자 1명
- **코드**: 라이선스 Apache-2.0, GitHub 언어 표시 Rust. 파일 수 `rattle/` 33,182개, `antt/` 23,392개, `x86-model/` 1,286개. `.rt` 파일 8,002개, `.antt` 파일 41,355개, `.lean` 파일 689개. 별 25,800개, 포크 1,979개 (2026-12-21 기준)
- **실행 환경**: x86-64 Linux 전용. 컴파일러 소스 빌드는 12코어, 32 GiB 에서 4~6시간
- **검증 범위**: 이 노트는 README 와 하위 문서, 벤치마크 문서를 읽어 쓴 것이다. 빌드와 증명, 벤치마크는 직접 돌리지 않았고 성능 수치는 원문의 preliminary 값이다
- **읽은 날짜**: 2026-12-21
- **태그**: #FormalVerification #VerifiedCompiler #ProofAssistant #Rust #AIGeneratedCode

!!! note "핵심 요약"
    Rattle 은 Rust 문법과 타입 시스템, MIR 을 따르는 dependently typed 언어다. 함수에 `requires`, `ensures` contract 를 붙이면 컴파일러가 그것을 MIR 위 증명 의무로 바꾸고, 검증된 백엔드의 정리 `IsCompiledFrom` 이 그 결과를 x86-64 Linux 실행 파일까지 끌고 내려간다. contract 와 증명은 같이 공개된 증명 보조기 AnTT(Cartesian cubical type theory)로 쓰고, 증명의 바닥은 Lean 과 AnTT 로 쓴 x86 프로세서, Linux 프로세스 형식 모델이다. 예제로 검증된 식 컴파일러, zlib, ray tracer 를 보여 준다. zlib 의 faster 구현은 held-out 파일 해제에서 libdeflate 의 1.51배, 레벨 6 압축에서 1.69배지만 fresh 4 KiB 조각에서는 0.21~0.35배로 진다. ray tracer 는 수백만 도형 장면에서 Embree 의 0.9~1.0배 시간, 작은 장면에서 1.2~1.6배 시간이 걸린다. 한계도 분명하다. 소스에서 MIR 로 가는 프런트엔드는 신뢰 대상이고 일부 프로그램을 조용히 잘못 컴파일한다. AnTT 와 `rattle` 실행 파일 자체도 검증되지 않았고, x86 모델이 실제 기계와 맞는지는 시험했을 뿐 증명하지 않았다. 스택 overflow 는 어느 호출에서든 허용된다.

## 1. 개요

README 는 목표를 세 가지로 적는다. 첫째는 정확성이다. 범용 프로그램을 "all the way down to their executable's bytes running on the target processor" 까지 검증하고, 기본으로 메모리 안전을 주되 큰 시스템의 기능 정확성 증명까지 늘릴 수 있게 한다. 둘째는 빠른 컴파일로, Rust 보다 10배 빠른 디버그 빌드와 incremental 모드에서 편집부터 바이너리까지 100ms 미만을 "aims" 로 적는다. 측정값이 아니라 목표다. 셋째는 빠른 바이너리로, LLVM O3 와 견줄 만한 검증된 self-hosted O3 백엔드를 갖췄다고 한다.

만든 이유는 마지막 문단에 있다.

> "We believe formal verification of programs is a critical technology for enabling the correct and secure development of software when LLMs write most code."

설계도 이 전제를 따른다. 증명이 많아질수록 더 똑똑한 모델이 증명 기계화를 돕는다는 가정 아래, 신뢰해야 하는 코드는 작게 두고 증명 작성은 에이전트에게 맡길 수 있게 한다. AnTT 의 README 도 "designed for large-scale verification projects consisting primarily of agent-authored code" 라고 쓴다. 저장소에는 에이전트용 Agent Skill 두 개(`skills/rattle`, `skills/antt`)가 들어 있다.

## 2. 저장소 구성

| 폴더 | 내용 |
| --- | --- |
| `rattle/` | 언어: 컴파일러(Rattle 로 작성), 프로그램 로직, 표준 라이브러리, 예제 |
| `antt/` | AnTT: contract 와 증명을 쓰는 dependent type theory 와 증명 보조기 (Rust 라이브러리) |
| `x86-model/` | x86 프로세서와 Linux 프로세스의 형식 모델 (Lean, AnTT) |
| `skills/` | Rattle 과 AnTT 를 쓰는 에이전트용 Agent Skill |

세 덩어리는 위아래로 쌓인다. Rattle 프로그램의 contract 는 AnTT 로 쓰고, AnTT 가 증명을 검사하며, 증명의 결론은 x86 모델 위 프로세스의 동작으로 표현된다. 각 크레이트는 명세를 `specs/` 에, 증명을 `proofs/` 에 둔다. 위협 모델 문서는 명세가 `proofs/` 를 참조할 수 없게 막았다고 적는다. 그래서 프로그램을 믿으려면 contract 와 명세만 읽으면 되고 증명은 읽지 않아도 된다.

## 3. contract 에서 실행 파일까지

README 예시는 `Vec` 의 접근자다. 경계 검사가 없고, 대신 모든 호출자가 인덱스가 범위 안이라는 것을 증명한다.

```rattle
#[total]
pub fn at(&self, index: usize) -> &T
    requires { index < length self.now }
    ensures { specs.IsAt self.now index result.now }
{
    unsafe { &*self.buffer.as_ptr().add(index) }
}
```

동작 순서는 다음과 같다.

1. **contract 를 증명 의무로**: 컴파일러가 함수마다 MIR 위 증명 의무를 만든다. 일상적인 의무는 borrow checker 결과로 풀고, 남은 것은 tactic 이나 손으로 쓴 증명에 맡긴다. borrow checker 와 proof generator 는 신뢰 대상이 아니다. AnTT 가 그 출력을 다시 검사하기 때문이다
2. **unsafe 도 검증**: `unsafe` 블록도 같이 검증하므로 외부 코드가 없는 검증된 프로그램에는 undefined behavior 가 없다
3. **Rust dialect**: Rust 의 edition 처럼 dialect 를 지원해, contract 없는 일반 Rust 에서 시작해도 메모리 안전 증명을 얻는 경우가 많다고 한다
4. **백엔드 정리**: MIR 의미론이 형식으로 정의돼 있고, 백엔드마다 정리 `IsCompiledFrom` 을 증명한다. 실행 파일의 모든 fair run 은 MIR 의 fair run 에 대응하고, 스레드마다 같은 시스템 콜을 같은 순서로 하며 같은 방식으로 끝난다. 무한 실행까지 다루므로 종료성과 deadlock freedom 도 보존된다

다만 소스에서 MIR 로 가는 프런트엔드는 "we trust it to be correct" 다. 프런트엔드의 메모리 안전은 증명했지만 번역이 맞는지는 증명하지 않았다. `#![total]` 을 붙인 크레이트는 종료하고 panic 하지 않는다는 것까지 증명해야 한다.

증명을 건너뛰는 `rattle build --unproved` 도 있다. 가장 빠른 반복 방법이지만 보장이 없고, 원문 표현으로 "even safe code can corrupt memory" 다.

## 4. 부트스트랩

컴파일러가 Rattle 로 쓰여 있으니 처음 컴파일할 다른 무언가가 필요하다. Rattle 은 그 자리에 AnTT 를 쓴다.

1. **AnTT 빌드**: Cargo 로 AnTT 를 빌드한다. AnTT 는 증명 검사뿐 아니라 프로그램 실행도 한다. 이 단계는 Rust 로 쓴 AnTT 구현을 신뢰한다
2. **첫 컴파일러**: AnTT 가 AnTT 로 쓴 작은 Rattle 컴파일러(참조 프런트엔드와 단순한 검증 백엔드)를 실행해 실제 컴파일러 소스를 실행 파일로 만든다
3. **self-host**: 컴파일러가 자기 자신을 네 번 다시 빌드하고, 마지막 두 O3 빌드가 바이트 단위로 같아야 한다

결과물 `rattle` 실행 파일은 검증되지 않았다. AnTT 와 musl 을 정적 링크하고 증명 검사 없이 빌드하기 때문이다. 실행 파일이 자기 백엔드 증명을 스스로 검사하는 순환을 피하려고, 백엔드 증명은 AnTT 만으로 다시 검사(recheck)할 수 있게 했다. 소스 빌드는 4~6시간, 컴파일러나 로직을 고친 뒤 재빌드는 약 45분, 첫 빌드의 로직과 표준 라이브러리 검사는 12코어에서 약 5분이다.

## 5. AnTT

AnTT("ant" 로 읽는다)는 predicative [Cartesian cubical type theory](https://www.cambridge.org/core/journals/mathematical-structures-in-computer-science/article/syntax-and-models-of-cartesian-cubical-type-theory/01B9E98DF997F0861E4BA13A34B72A7D) 를 구현한 증명 보조기다. Cubical Agda 와 cooltt 에 가장 가깝다.

![원문 그림 1. AnTT 코드 예시: 순서 없는 자연수 모음 Bag 고차 귀납 타입과 합 함수 sum](https://raw.githubusercontent.com/anthropics/rattle/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt/docs/images/example-light.svg)
출처: [AnTT README 예시](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt/README.md#example) (Apache-2.0)

- `swap` 이 path constructor 다. "x ∷ y ∷ xs 와 y ∷ x ∷ xs 는 같다" 를 타입에 넣어 순서를 없앤다
- `sum` 은 `swap` 경우까지 정의해야 하고, 그 자리에 덧셈 교환 보조정리 `add_left_comm` 를 넣는다
- `sum` 은 기본으로 opaque 라 `unfolding sum` 을 적어야 계산된다. 캐시를 지키려는 설계다

에이전트가 쓴 코드를 대규모로 검사한다는 목표가 설계 곳곳에 드러난다.

| 특징 | 내용 |
| --- | --- |
| 예측 가능한 solver | implicit, instance solver 를 예측 가능한 알고리즘으로 만들고, 대신 사용자가 주석을 더 써야 할 때가 있다 |
| goal state 없음 | tactic(`rw`, `simp`, 선형 산술 `omega`)은 bidirectional 검사기의 checking, synthesis 규칙이다. Lean 과 달리 mutable goal state 가 없다 |
| controlled unfolding | Gratzer 등의 [controlled unfolding](https://doi.org/10.1017/S0960129525100327) 으로 opacity 를 다룬다 |
| 규모 | 선언 단위 병렬 검사와 캐시. Mathlib 번역을 cold run 16코어 약 6분에 검사 (preliminary) |
| 작은 kernel | elaborator 가 만든 항을 kernel 이 모두 다시 검사. fast kernel 과 slow kernel 이 있고, slow kernel 은 [Aeneas](https://github.com/AeneasVerif/aeneas) 로 검증 |
| 임베딩 | Rust 라이브러리로 패키징. 모듈, 문법, tactic 을 plugin 으로 더할 수 있다 |

slow kernel 검증의 범위는 좁다. 각주에 따르면 axiom 없는 정의를 Lean 으로 옮겼을 때 모델이 있음을, 즉 거짓의 증명이 없음을 증명했고, 규칙 바깥 코드는 다루지 않으며 증명 자체는 공개하지 않았다.

### Mathlib 과 GRH

AnTT 가 연구 수준 수학까지 감당한다는 것을 보이려고 두 번역을 실었다. Lean Mathlib 은 tactic 과 deprecated 이름 밖의 정리 230,940개 중 88개를 뺀 전부를 AnTT 라이브러리로 옮겼다. 일반화 리만 가설(GRH)은 Dirichlet L-function 에 대한 기존 [Lean 증명](https://github.com/lsernau/grh-lean) 을 1.4 GB 의 증명 항으로 옮겨 검사한다. 그 증명 저장소는 "The proof is Levent Alpöge's, with Claude." 라고 적고, Rattle README 는 피어 리뷰를 거치지 않았다고 밝힌다. `grh` 검사는 16코어에서 약 10분, 메모리 26 GiB, 디스크 9 GB 이고 Lean 증명 빌드에 약 1시간이 따로 든다.

신뢰 범위도 적혀 있다. 가설 진술은 AnTT 자체 실수 위에서 약 50줄로 다시 썼으므로 Lean 이나 번역기를 믿을 필요가 없다. 대신 그 진술, 두 kernel, axiom 두 개(excluded middle, 자체 choice 함수), 실행 스크립트를 믿어야 한다. 번역한 Mathlib 진술이 Lean 원본과 같은 뜻이라는 증명은 없다. 원문도 "None of this is new mathematics." 라고 선을 긋는다.

## 6. x86 형식 모델

증명의 바닥은 Lean 과 AnTT 두 벌로 쓴 x86 모델이다. 디코더, 인코더, 명령어, memory order, paging, 인터럽트, 가상 머신을 담은 `x86`, 그 위에서 Linux 프로세스를 모델링한 `x86-user`, 모델 위에서 바이너리를 실행하는 Lean runner `x86-run` 으로 나뉜다. Intel, AMD 매뉴얼을 따르되 매뉴얼과 다르게 동작하는 칩 계열은 따로 특화했다. 검증은 Claude 의 red-teaming 과 실제 하드웨어 fuzz 테스트다. 실제 시스템이 모델대로 동작한다는 것은 "tested, not proved" 다.

모델은 실행할 수 있어서, 실제 소프트웨어를 돌린 예제가 있다 (Sapphire Rapids 서버 기준).

| 예제 | 실행 내용 | 단계 | 분 |
| --- | --- | --- | --- |
| `linux` | Linux 7.0 이 리셋부터 프로세서 넷으로 shell 까지 부팅 | 52 million | 9 |
| `kvm` | 같은 커널이 가상 머신 안에 두 번째 Linux 부팅 | 48 million | 15 |
| `doom` | Doom 70 프레임 | 250 million | 15 |
| `gcc` | GCC 로 ray tracer 빌드 후 실행 | 230 million | 14 |
| `java` | OpenJDK, JIT 컴파일러와 collector | 150 million | 11 |
| `lean` | 모델 위 Lean 이 모델에 대한 증명 검사 | 720 million | 50 |
| `nginx` | TLS 1.3 웹 서버 응답 | 43 million | 3 |
| `python` | 스레드, SQLite, NumPy 를 쓰는 CPython | 340 million | 17 |

원문은 이 실행이 무엇을 보여 주지 않는지도 적는다. 실행은 모델이 그 프로그램을 돌릴 수 있다는 것만 보일 뿐 프로그램의 정확성을 보이지 않는다. 예제는 모델 규칙에 대한 약한 테스트여서, 규칙을 일부러 깬 모델 사본에서도 많은 실행이 통과했고 산술이 parity flag 를 설정하지 않아도 아무 예제도 알아채지 못했다. fork, `execve` 를 쓰는 예제가 없고 memory order 를 시험하는 예제도 없다.

## 7. 예제 1: 검증된 식 컴파일러 (exprc)

64비트 정수 산술과 비트 연산 식을 x86 Linux 실행 파일로 컴파일한다. `1 2 add 7 mul neg` 를 넣으면 -21 을 출력하는 실행 파일이 나온다. 같은 언어의 Lean 판 검증 컴파일러가 `x86-model/x86-demo` 에 있다.

명세는 인터프리터이고 정리는 `compile` 의 contract 한 줄이다. "Linux 가 이 바이트를 로드해 실행하면 인터프리터가 돌려주는 문자열을 출력한다."

```rattle
pub fn compile(expr: Expr) -> Vec<u8>
    ensures { Prints result (twin.interpret expr) }
{
    link(&evaluate(expr))
}
```

이 예제에서 Rattle 증명의 기본 구성 요소가 모두 보인다.

- **twin**: contract 는 아직 Rattle 함수를 직접 부를 수 없어, contract 에 필요한 함수마다 AnTT 판 복제(twin)를 `specs/Twins.antt` 에 둔다. 원문도 "We admit that this duplication is a little ugly." 라고 인정한다. twin 은 신뢰할 필요가 없다. `interpret` 의 contract 가 twin 과 같은 값을 돌려준다고 주장하므로, twin 이 틀리면 그 증명이 실패한다
- **증명 의무**: 컴파일러가 함수마다 호출한 함수들의 contract 를 항목으로 담은 의무를 만들고, 손 증명은 그 contract 들로 차례로 rewrite 한다. 손 증명이 없는 의무는 기본 tactic 이 푼다
- **분해**: `evaluate` 는 식의 값을 `rax` 에 남기는 코드를 만들고, `link` 는 그런 코드를 값을 출력하는 실행 파일로 만든다. 그 아래 코드 생성 함수는 모델 위 Hoare triple 로 contract 를 적고, 맨 아래 `encode` 는 모델 디코더가 바이트를 의도한 명령으로 읽는다는 것을 증명한다
- **환경 가정**: `Prints` 는 x86 user 모델의 `Correct` 를 쓴다. 실행 조건 `Ready` 와 stdout 쓰기가 실패하지 않는다는 `writes_succeed` 가 가정으로 진술에 드러나 있다

정리를 믿으려면 `src/lib.rt`, `src/expr.rt`, `specs/Process.antt` 만 읽으면 된다.

## 8. 예제 2: 검증된 zlib

Leo de Moura 의 [lean-zip 실험](https://leodemoura.github.io/static/etaps2026/#/1) 을 Rattle 로 다시 한 것이다. RFC 1950, 1951 의 zlib 압축기와 해제기를 실행 파일까지 증명한다. 원문은 목표가 더 좋은 zlib 배포가 아니라, 작은 명세에 대해 검증하면서도 구현을 공격적으로 최적화할 수 있다는 것을 보이는 데 있다고 적는다.

명세는 RFC 를 따르는 약 500줄의 느린 참조 디코더다. `compress` 는 참조 디코더가 입력으로 되돌리는 스트림을 쓰고, `decompress` 는 참조 디코더의 결과를 쓰거나 `TooSmall`, `Invalid` 를 돌려준다. 왕복 정리 `round_trip` 은 이 두 contract 에서 손 증명 없이 나온다.

같은 정리를 만족하는 구현이 셋이다.

| 구현 | 내용 |
| --- | --- |
| `lean-zip` | lean-zip 알고리즘을 Rattle 로 옮긴 것 |
| `faster` | 다른 알고리즘. 레벨 6 부터 4 KiB 단위로 위치마다 이전 후보를 연결하고, `plan` 이 추정 비용으로 거꾸로 경로를 고른다 |
| `assembly` | faster 에 AVX-512 inline assembly kernel 여섯 개를 더한 것. 기계어와 Rattle 본문을 둘 다 twin 과 같다고 증명한다 |

호출자는 contract 만 보므로 구현 교체는 `BUILD.bazel` 의 선택일 뿐이고 그 위 증명은 바뀌지 않는다.

검증 부담을 줄이는 방식이 흥미롭다. 압축기의 대부분은 반복 데이터를 찾는 휴리스틱인데, 이 부분에는 기능 명세가 없다. 출력은 `Blocks` 를 통해서만 나가고, `Blocks.repeat` 의 contract 가 각 토큰이 입력의 다음 바이트와 맞는지 요구한다. 원문 표현으로 "A poor heuristic can then produce a larger stream, but never a wrong one." 이다. `plan` 에는 `ensures` 가 아예 없다. 해제는 사후 검사가 불가능해서 simulation 으로 증명한다. 한 엔트리가 리터럴 둘이나 match 하나를 담는 테이블의 각 엔트리가 참조 디코더를 같은 비트만큼 진행시키고 같은 바이트를 만든다는 것을 보인다.

### 성능 (preliminary)

벤치마크는 lean-zip 방식을 따라 모든 레벨의 압축 속도와 압축 크기를 비교한다. 비교 대상은 lean-zip(그대로 빌드한 것과 PGO 빌드), zlib, zlib-ng, zlib-rs, miniz_oxide, libdeflate, Intel ISA-L 이다. faster 구현을 Silesia, Canterbury 에서 튜닝했기 때문에 튜닝에 쓰지 않은 공개 파일 42개(held-out)로 보고한다.

![원문 그림 2. held-out 42개 파일 압축: 압축 크기(%)와 MiB/s(로그 축), 큰 점이 레벨 6](https://raw.githubusercontent.com/anthropics/rattle/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/zlib/plots/compression.svg)
출처: [Rattle zlib README Performance](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/zlib/README.md#performance-preliminary) (Apache-2.0)

![원문 그림 3. held-out 42개 파일 해제: 출력 MiB/s, 가장 느린 반복과 가장 빠른 반복 범위](https://raw.githubusercontent.com/anthropics/rattle/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/zlib/plots/decompression.svg)
출처: [Rattle zlib README Performance](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/zlib/README.md#performance-preliminary) (Apache-2.0)

- 해제 그림에서 rattle-assembly 와 rattle-faster 는 1880 MiB/s, libdeflate 1179, isa-l 1071, rattle-lean-zip 1014 다. 두 그림 모두 raw format, warm process, AMD EPYC 9R45 기준이다
- README 요약의 "about 1.5x as fast as libdeflate" 는 벤치마크 문서 표의 zlib format held-out 해제 1.51배다. 그림의 MiB/s 비율과는 format 이 달라 값이 조금 다르다
- 두 그림은 held-out, warm 한 조건만 보여 준다. 아래 생성 그림이 나머지 조건을 모았다

![rattle-faster 의 libdeflate 대비 속도 배수](assets/rattle_zlib_multiples.svg)

- 벤치마크 문서 표에서 faster 구현의 libdeflate 대비 배수만 뽑았다. held-out, Silesia, Canterbury, 32 KiB 의 warm 조건에서는 압축 1.23~1.80배, 해제 1.42~1.60배로 앞선다
- fresh 조건(프로세스마다 파일 하나, 출력 페이지를 처음 건드리는 비용 포함)과 작은 조각에서는 진다. fresh 4 KiB 에서 압축 0.21배, 해제 0.35배이고, 원문도 "On fresh 4 KiB pieces, every codec but lean-zip is faster than all of ours." 라고 적는다
- 레벨 1 에서 ISA-L 대비로는 held-out 에서 1.08배지만 Canterbury 0.85배, 32 KiB 0.95배로 비슷하거나 느리다

원문은 공정성 조건을 양쪽으로 나열한다. 다른 코덱에 유리한 점은 상태 재사용, huge page, profile 빌드이고, Rattle 쪽에 유리한 점은 같은 AMD Zen 5 에서 튜닝했고 held-out 과 비슷한 혼합의 파일로 튜닝했다는 것이다. 반복 사이 속도는 약 5% 움직였다. streaming 과 preset dictionary 는 구현하지 않았다.

## 9. 예제 3: 검증된 ray tracer

![원문 그림 4. room 장면, fast 구현으로 렌더링](https://raw.githubusercontent.com/anthropics/rattle/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer/room.jpg)
출처: [Rattle ray tracer README](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer/README.md) (Apache-2.0)

부동소수점 코드를 실수 위 명세에 대해 검증하는 예제다. 검증을 세 층으로 쌓는다.

1. **rendering equation** (`solution`): [Kajiya 1986](https://doi.org/10.1145/15922.15902) 의 빛 전달 방정식으로 각 픽셀 값을 적분으로 정의한다. 표면을 거울과 diffuse 재질의 혼합으로 모델링한다
2. **명세** (`picture`): 실수 위 비결정 path tracer, AnTT 약 170줄. 실수와 무한 집합을 다루므로 실행할 수 있는 Rattle 프로그램이 아니다
3. **구현** (`render`): 부동소수점으로 계산하는 Rattle 프로그램

정리는 두 개다. `SpecConverges` 는 excluded middle 을 가정하고, 퇴화하지 않은 장면에서 rendering equation 이 각 픽셀에 유일한 값을 주며 명세의 기댓값이 bounce 수와 난수 정밀도를 늘리고 ε 를 줄일 때 그 값으로 수렴한다고 말한다. 다른 하나는 각 구현이 명세를 refine 한다는 것이다. fast 구현의 contract 는 결과가 허용 오차 $3 \times 10^{-5}$ 인 `picture` 의 원소라는 것이다.

명세는 교차 계산 알고리즘을 담지 않는다. 교차점을 비결정적으로 고른 뒤 그 앞을 막는 물체가 없다는 조건만 건다. 그래서 구현에 허용되는 편차가 네 가지로 정해진다. 도형 주변 ε 두께 여백 안 어디서든 멈춰도 되고, 조준 벡터 끝이 ε 만큼 흔들려도 되며, 차원과 차원 쌍마다 stratified 된 256 sample 이상 pattern 이면 어느 것이든 되고, 출력 바이트를 어느 방향으로 반올림해도 된다.

형식화가 버그를 찾아낸 사례도 있다. 수렴을 증명하려면 퇴화 장면을 정확히 정의해야 했고, 그 조건 중 하나(노출된 면을 공유하는 도형은 같은 재질)가 그래픽스의 z-fighting 을 배제한다. 조건을 검사하자 데모 장면 `town` 에서 색이 다른 도형이 면 조각을 공유한 곳 64개, `hall` 에서 한 색 채널의 빛을 전부 반사하는 도형 675개가 나왔다. 고친 뒤에는 조건을 만족하는 장면만 받는다고 증명된 검사기를 렌더링 전에 돌린다.

fast 구현은 8-wide AVX2 벡터화, 다중 스레드 BVH 구축, 8-wide BVH, wavefront scheduling, AoSoA 레이아웃, 손으로 쓴 AVX2와 FMA inline assembly traversal kernel 을 모두 쓰면서 같은 명세에 대해 검증된다. 데이터 레이스와 deadlock 이 없다는 것도 증명에 포함된다. 각 최적화는 명세가 열어 둔 선택을 쓴다. 허용 오차 덕분에 단정밀도 벡터 연산을 쓸 수 있고(연산마다 IEEE 754 반올림 오차를 bound 한다), 명세가 교차 계산 방법을 정하지 않으므로 BVH 검증은 traversal 이 광선을 막는 도형을 건너뛰지 않는다는 것만 보이면 된다. 장면 분할 휴리스틱에는 contract 가 없다.

![원문 그림 5. Embree 대비 렌더 시간 (낮을수록 좋음): Embree AVX-512 미검증, Rattle AVX2 검증](https://raw.githubusercontent.com/anthropics/rattle/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer/embree.png)
출처: [Rattle ray tracer README Performance](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/examples/ray_tracer/README.md#performance-preliminary) (Apache-2.0)

- 도형이 수백만 개인 `desk`(5.2M), `room`(5.9M), `hall`(11.4M)에서 0.9~1.0배 시간으로 Embree 와 비슷하고, 작은 `stairs`(27), `town`(6,251)에서 1.6배, 1.2배 시간이 걸린다
- 비교 대상은 Embree 로 BVH 를 만들고 traversal 하는 C++ 포팅판이다. Embree 렌더러는 장면마다 따로 튜닝했고 fast 는 다섯 장면에 하나로 튜닝했다. 시간에 BVH 구축이 포함되는데 구축만 보면 큰 장면에서 4~5배 느리다
- 이전 버전 컴파일러로 쟀고 벤치마크 코드는 저장소에 없다. 실행 사이 비율 변동은 약 10% 다

두 정리를 합쳐도 이미지 한 장의 오차는 bound 하지 않는다. `render` 는 고정 허용 오차, 4 bounce, 16비트 난수를 쓰기 때문이다. 고정 ε 에서 4 bounce 로 자른 rendering equation 대비 픽셀 편향 bound 는 증명했지만, 그 bound 가 작다는 것은 테스트 장면 하나에서만 보였다.

## 10. 신뢰 기반과 알려진 구멍

위협 모델 문서는 증명을 읽지 않아도 프로그램을 믿을 수 있게 설계했다고 한다. 증명에는 구멍(hole)이나 자체 axiom 을 넣을 수 없다. 대신 contract 와 명세는 사람이 읽어야 한다. 검증된 빌드가 보장하는 것과 신뢰해야 하는 것은 다음과 같다.

| 구분 | 내용 |
| --- | --- |
| 보장 | 어떤 입력, 어떤 스레드 스케줄에서도 undefined behavior 없음. `main` 의 contract 충족. `main` 이 total 이고 스레드가 굶지 않으면 종료 |
| 보장하지 않음 | 시간, 메모리 사용량, side channel. IO contract 는 시스템 콜을 기술할 뿐 디스크에 남는 내용이 아니다 |
| 신뢰: AnTT | kernel, elaborator, cache. "no person has read the kernel line by line" |
| 신뢰: 프런트엔드 | 소스를 MIR 로 내리는 과정과 contract 읽기. 버그가 있으면 엉뚱한 프로그램을 검증한다 |
| 신뢰: 정의 | MIR 의미론, 프로그램 로직 정의, 정리 진술, 표준 라이브러리 contract |
| 신뢰: 기계 모델 | x86, Linux 모델. Lean 판은 시험했고 AnTT 판과 같다고 가정한다 |
| 신뢰: 도구 | 드라이버, `rattle` 실행 파일과 부트스트랩, Bazel, 빌드 규칙, 캐시, SHA-256 |

기계 가정도 있다. 디버거가 붙지 않고, 다른 프로세스가 메모리를 바꾸지 않으며, 프로그램이 `/proc` 의 자기 메모리 같은 특수 파일을 열지 않고, 파일 디스크립터 0, 1, 2 가 열려 있다는 것 등이다. 실행 중에 이 가정을 확인하는 장치는 없다. 외부 함수의 contract 는 axiom 이 되고, 원문 표현으로 거짓 axiom 하나가 메모리 안전까지 포함한 모든 보장을 무효로 만든다.

알려진 구멍도 숨기지 않는다. AnTT 는 오래된 캐시 때문에 거짓 진술을 받아들인 적이 있고, 그 결함으로 증명 단계를 손으로 돌려 거짓 contract 를 검증해 보였다고 적는다. 사용자 정의 axiom 의 일부를 AnTT 가 추론하게 두면 그 의미가 라이브러리 빌드 순서에 따라 달라질 수 있고, 이 방법으로 Bazel 아래에서도 거짓 contract 를 검증했다. 빌드 중 파일을 저장하면 이전 내용에 대한 결과가 남을 수 있고, contract 가 보이는 것보다 적게 말할 수 있다(패턴 속 `Some LIMIT` 이 새 변수를 묶어 어떤 `Some` 이든 맞는 경우).

테스트 이력도 있다. 프런트엔드를 독립 컴파일러와 비교했고, 백엔드를 MIR 인터프리터에 대해 fuzz 했으며, AI 에이전트가 `rattle/` 대부분을 공격하고 감사했다. 감사는 외부 코드 없는 프로그램에서 검증 백엔드의 miscompilation 을 찾지 못했지만, 프런트엔드, FFI 지원, contract 에서 버그 수십 개를 찾았다. 일부는 아직 열려 있고 목록에도 없다.

## 11. 아직 없는 것과 열린 질문

가이드의 "What is missing" 이 빠진 기능을 적는다.

- 언어 기능: `static mut`, `union`, `repr(packed)`, `asm!`, `core::arch`, `include_bytes!`, 절차적 매크로, build script, 패키지 매니저
- 표준 라이브러리: 대부분 모듈은 안전성이 증명됐지만 기능 contract 는 대부분 없다. 반복자가 무엇을 내놓는지에 기대는 성질은 증명할 수 없다
- 증명 생성: 일부 safe 코드는 증명을 만들지 못하고, 아주 큰 함수와 크레이트는 AnTT 의 step limit 을 넘을 수 있다
- 디버그 정보: 함수 이름만 있고 줄 테이블, unwind 테이블이 없다
- 타깃: x86-64 Linux, glibc 없음

README 의 열린 질문은 열 가지다. effect system 으로 시스템 콜, panic, 비종료 기술 통합하기, AnTT 를 모르는 사람도 읽을 수 있는 contract, 스택과 힙 overflow 배제, liveness 와 constant time 증명, 언어 사이 정리 합성(FFI), 커널 개발용 freestanding 타깃, 다중 타깃, 분산 시스템으로의 확장, 기존 Rust 크레이트 그래프에 점진 도입, 패키지 관리다.

## 12. 관련 연구

README 감사 절이 빚진 연구를 분야별로 든다.

| 분야 | 연구 |
| --- | --- |
| 언어 | Rust (문법, 타입 시스템, MIR, 표준 라이브러리), Polonius (borrow checker), withoutboats 의 Pinned Places |
| 프로그램 로직 | Iris, RustBelt, RustHornBelt, RefinedRust, Nola |
| 의미론 | MiniRust, Miri, Interaction Trees, Choice Trees |
| 검증 컴파일 | CompCert, Concurrent CompCert |
| 컴파일러와 런타임 | Swift 의 generics, LLVM 최적화, Zig 의 data-oriented 설계, Mimalloc |
| 타입 이론 | Cartesian cubical type theory, cooltt, redtt, Agda, Lean 과 Mathlib |
| 프로세서 모델 | x86-TSO (Sewell et al.), Stratified Synthesis |

전체 목록은 [RELATED_WORK.md](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/RELATED_WORK.md) 에 있다. zlib 예제의 출발점인 lean-zip 은 Lean 으로 zlib 을 검증한 실험이다 ([ETAPS 2026 발표](https://leodemoura.github.io/static/etaps2026/#/1)).

## 13. 해석 시 주의

!!! warning "읽을 때 가를 것"
    - **"바이트까지 검증" 의 범위**: 증명은 MIR 에서 시작한다. 소스를 MIR 로 내리는 프런트엔드는 신뢰 대상이고 일부 프로그램을 조용히 잘못 컴파일한다고 원문이 밝힌다. 그 경우에도 증명은 통과한다. 증명이 기술하는 대상은 프런트엔드가 만든 MIR 이기 때문이다
    - **도구 자체는 미검증**: AnTT 는 검증되지 않았고, `rattle` 실행 파일도 AnTT 와 musl 을 링크해 검증 대상이 아니다. 백엔드 증명은 AnTT 단독 recheck 로 보완한다
    - **모델과 실기의 차이**: 증명은 x86, Linux 모델에서 끝나고, 모델이 실제와 맞는다는 것은 시험했을 뿐이다. 예제 실행도 모델 규칙에 대한 약한 테스트라고 원문이 적는다
    - **overflow 허용**: 백엔드 정리는 어느 호출에서든 stack overflow 를 허용하므로, 바로 overflow 하는 프로그램도 모든 contract 를 만족한다. 진행 여부는 실행해 봐야 안다
    - **성능은 preliminary**: zlib 은 같은 Zen 5 에서 튜닝하고 쟀고, 작은 입력과 fresh 프로세스에서는 진다. ray tracer 수치는 이전 컴파일러로 쟀고 벤치마크가 저장소에 없다
    - **컴파일 속도는 목표**: 디버그 빌드 10배, 100ms 미만은 "aims" 로 적힌 목표이고 측정 결과가 문서에 없다
    - **GRH**: 새 수학이 아니라 기존 Lean 증명의 번역 검사이고, 그 증명은 피어 리뷰 전이다

## 14. 파생 자료와 커뮤니티

- Hacker News [Anthropic's Rattle Language](https://news.ycombinator.com/item?id=50953345): 810점, 댓글 461개 (2026-12-21 조회)
- [Bringing Anthropic's Rattle proof checker to Rust](https://gavinray97.github.io/blog/bringing-anthropics-rattle-proof-checker-rust): AnTT 검사기를 Rust 쪽에서 쓰는 방법을 다룬 블로그
- GeekNews 에서는 항목을 찾지 못했다

## 15. 결론

Rattle 이 보여 주는 것은 언어 하나보다 넓다. 검증 가능한 언어, 그 언어의 contract 를 검사하는 증명 보조기, 증명이 끝나는 바닥인 프로세서와 OS 모델을 한 저장소에 함께 내놓았고, 각 층의 신뢰 기반과 구멍을 문서로 적었다. 예제의 설계 패턴은 다른 검증 작업에도 옮길 수 있다. 작은 참조 구현을 명세로 삼고, 성능을 좌우하는 휴리스틱은 contract 없이 두되 출력 경로 한 곳의 contract 로 정확성을 강제하며, 명세가 일부러 열어 둔 선택(허용 오차, 교차 계산 방법, 처리 순서)을 최적화의 여지로 쓴다.

현실적인 위치는 연구 미리보기다. 유지보수와 기여를 받지 않고, 프런트엔드와 도구 체인은 신뢰 대상이며, 빌드에 몇 시간이 든다. 그래도 "LLM 이 코드 대부분을 쓰는 시대에 정확성은 증명으로 확보한다" 는 주장을 수치와 함께 시험할 수 있는 형태로 낸 사례다. 에이전트가 쓰는 증명이 실제로 얼마나 확장되는지는 열린 질문 목록이 그대로 남겨 두었다.
