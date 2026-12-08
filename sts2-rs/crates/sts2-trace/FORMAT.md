# S2T v1 바이트 규격

설계서 `docs/sts2_trace_format_design.md`(3–5절, 부록 B)가 정하지 않은 부분까지 고정한다. Rust `sts2-trace`와 Python `sts2trace`가 함께 따르며, 기준은 `tests/vectors/`다.

- 정수는 리틀 엔디언이다.
- `varint`는 부호 없는 LEB128이고 **최단형만 허용**한다. 리더는 늘려 쓴 형태를 거부한다.
- `hash64`는 blake2b 8바이트 다이제스트다. `u64`로 다룰 때는 다이제스트를 리틀 엔디언으로 읽는다. 그래서 `fixed64` 와이어 바이트와 `hexdigest()` 문자열이 다이제스트 그대로다.
- `canonical JSON`은 `json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`의 출력이다.

## 1. 컨테이너

```text
segment := SKIP(FileHead) block* SKIP(Footer)?
block   := SKIP(BlockHead) ZFRAME(CORE) ZFRAME(ACTS)? ZFRAME(EXT)?
SKIP(x) := u32 magic, u32 len(x), x
```

| 스키퍼블 매직 | 내용 |
| :--- | :--- |
| `0x184D2A50` | `FileHead` |
| `0x184D2A51` | `BlockHead` |
| `0x184D2A52` | `Footer` |

세 헤더 모두 본문 끝 4바이트가 그 앞 바이트 전부의 CRC32C다.

### 1.1 `FileHead` (본문 36바이트)

| 위치 | 형 | 필드 |
| ---: | :--- | :--- |
| 0 | 4바이트 | `S2T1` |
| 4 | u16 | 컨테이너 버전 1 |
| 6 | u16 | 플래그 0 |
| 8 | u64 | 데이터셋 지문 (`hash64`) |
| 16 | u32 | 작성자 번호 |
| 20 | u32 | 순번 |
| 24 | u64 | 생성 시각 (ms) |
| 32 | u32 | CRC32C |

### 1.2 `BlockHead` (본문 52바이트, 프레임 전체 60바이트)

| 위치 | 형 | 필드 |
| ---: | :--- | :--- |
| 0 | u8 | 종류: 1 `RUNS`, 2 `META`, 3 `BLOB`, 4 `SIDE` |
| 1 | u8 | 프레임 마스크: 1 `CORE`(항상), 2 `ACTS`, 4 `EXT` |
| 2 | u16 | 0 |
| 4 | u32 | 레코드 수 |
| 8 | u64 | 이 블록 앞에 있는 `RUNS` 레코드 수 (모든 종류의 블록에 적는다) |
| 16 | u32 | zstd 사전 id, v1은 0 |
| 20 | 3 × (u32, u32) | `CORE`, `ACTS`, `EXT`의 (압축 길이, 원본 길이). 없으면 (0, 0) |
| 44 | u32 | 본문 CRC32C: 디스크에 놓인 압축 프레임 `CORE`‖`ACTS`‖`EXT` 전체 |
| 48 | u32 | CRC32C (앞 48바이트) |

- 본문 CRC는 설계서에 없던 추가 필드다. zstd 프레임 헤더에는 바꿔도 해제 결과가 같은 비트가 있어, 콘텐츠 체크섬만으로는 모든 변조를 잡지 못한다.
- `ZFRAME`은 콘텐츠 체크섬과 콘텐츠 크기를 켠 표준 zstd 프레임이다. 쓰는 중에는 수준 3, 컴팩션은 19다. 원본 길이는 프레임당 1 GiB 이하다.
- 압축 바이트는 libzstd 판에 따라 달라질 수 있다. 벡터는 libzstd 1.6.0, 수준 3, 단발 압축(`ZSTD_compress2`)이다.

### 1.3 `Footer`

```text
"S2TF", u32 n_blocks,
n_blocks × (u64 BlockHead 프레임의 파일 오프셋, u32 레코드 수, u8 종류, 3바이트 0),
u64 총 RUNS 레코드 수, u64 봉인 시각(ms), u32 CRC32C
```

### 1.4 프레임 안의 레코드

해제한 프레임은 모두 `u32 offsets[n+1]` 뒤에 데이터가 온다. 오프셋은 데이터 시작 기준이고 `offsets[0] = 0`, `offsets[n]`은 데이터 길이다. `n`은 `BlockHead`의 레코드 수다.

| 블록 | 프레임 | 레코드 |
| :--- | :--- | :--- |
| `RUNS` | `CORE`, `ACTS`, 선택 `EXT` | 런 하나. `ACTS`는 항상 쓰고, `EXT`는 확장이 있는 런이 하나라도 있을 때만 쓴다 (리더는 `ACTS`가 없는 블록도 받는다) |
| `META` | `CORE`, 레코드 1개 | `META` JSON (4절) |
| `BLOB` | `CORE` | 16바이트 blake2b-16(내용) + 내용 |
| `SIDE` | `CORE` | `u64 key_hash`, `varint step`, `varint ns_id`, `u8 codec`, `varint len`, 바이트 |

### 1.5 손상 판정과 복구

`FileHead`부터 `BlockHead`의 길이를 따라간다.

| 상황 | 판정 |
| :--- | :--- |
| 온전한 `BlockHead`의 본문이 파일 끝을 넘음 | 잘린 꼬리 |
| 헤더 또는 본문이 틀렸고, 뒤에 CRC까지 맞는 `BlockHead`나 `Footer`가 없음 | 잘린 꼬리 (미봉인 파일의 끝 블록, 또는 손상된 `Footer`) |
| 헤더 또는 본문이 틀렸고, 뒤에 온전한 `BlockHead`나 `Footer`가 있음 | 파손 오류. 파일을 건드리지 않는다 |
| `Footer` 뒤의 바이트, 블록과 다른 `Footer` 색인, 어긋난 레코드 서수 | 파손 오류 |

엄격 읽기는 잘린 꼬리도 오류다. 관용 읽기와 복구는 꼬리 앞의 블록을 전부 살린다. 봉인된 세그먼트의 블록은 어떤 경우에도 잘라 내지 않는다.

## 2. `CORE` 레코드: `RunCore`

부록 B의 필드 번호를 그대로 쓴다. 인코딩은 `prost` 기본값이다.

- 필드는 태그 번호 순으로 쓴다. proto3 기본값(0, 빈 문자열, 빈 배열)인 일반 필드는 생략한다. **생략된 enum은 0이다** (`kind` 생략 = `COMBAT`).
- `origin`(10)은 항상 쓴다. `SEED` 기원은 빈 메시지다.
- `optional` 필드는 값이 0이어도 있으면 쓴다: 18–21, 23–32, 36, 80, 81, 96–99. 나머지는 일반 proto3 필드다.
- `enc_step0`, `map_step`, `map_floor`는 델타다. 첫 값은 그대로, 이후는 `u32` 감김 뺄셈이다.
- `enc_*` 배열은 비어 있거나(모름) 길이가 모두 같다. `map_step`, `map_floor`, `map_room`, `map_hp`, `chk_map`도 같다. `map_fork_ok`는 비어 있거나 `ceil(n/8)`바이트이고 j번째 비트는 `(b[j/8] >> (j%8)) & 1`이다.
- `character`, `enc_id`, `dominion`은 세그먼트 사전 id다. 0은 없음이다.
- `NO_TAPE`가 아니고 행동이 있으면 `steps`는 행동 수와 같다. `NO_TAPE` 런은 테이프가 비어 있고 `tape_hash`는 원본 기록의 값을 그대로 둘 수 있다.

### 2.1 부록 B가 이름 붙이지 않은 코드값

0은 모두 "모름"이다.

| 열 | 값 |
| :--- | :--- |
| `seed_class` | 1 eval, 2 train, 3 scout, 4 parity, 5 label, 6 live |
| `enc_room` | 1 일반, 2 엘리트, 3 보스, 4 이벤트 전투 |
| `enc_outcome` | 1 승리, 2 사망, 3 무진전 판패, 4 미완 |
| `map_room` | 1 일반, 2 엘리트, 3 휴식, 4 상점, 5 보물, 6 물음표, 7 보스, 8 고대 존재 |
| `flags` 비트 | 0 `hard_case`, 1 `hc_fallback`, 2 `no_tape`, 3 `eval_seed`, 4 `tainted` |

사전 문자열의 형태는 조우 `ENCOUNTER.<ENTRY>`, 포션 `POTION.<ENTRY>`, 캐릭터는 접두사 없는 `FOOL`이다.

## 3. `ACTS`와 `EXT` 레코드

### 3.1 `ACTS`

```text
varint n_steps, n_steps × varint 후보 인덱스,
varint n_ctl, n_ctl × (varint step_delta, varint op, varint arg, varint blob_len, blob)
```

`step_delta`는 앞 이벤트의 `pos`와의 차이다(첫 이벤트는 0 기준). `pos`는 `acts[:pos]`를 밟고 멈춘 결정에서 `acts[pos]`를 밟기 전을 뜻한다. `PREFIX`·`REF` 기원에서는 접두를 포함한 전체 결정 열 기준이다.

| op | 이름 | `arg` | `blob` |
| :---: | :--- | :--- | :--- |
| 1 | `RESEED` | `seed` (u32) | `u8 keep_top`, `u8 rewards` (0 또는 1) |
| 2 | `BRANCH` | `salt` (u32) | 비움 |
| 3 | `RESEED_OOC` | `seed` (u32) | 비움 |
| 4 | `RESOLVE` | `hp` | `varint n`, n × `varint` 포션 사전 id |

모르는 op는 원문 그대로 보존한다.

### 3.2 `tape_hash`

```text
tape_hash = hash64( 행동마다 i32 LE  ‖  (n_ctl > 0일 때만) 제어부 )
제어부    = varint n_ctl, 이벤트마다 3.1의 바이트
```

제어부에서 `RESOLVE`만 다르게 접는다. `blob`을 `varint n`, n × (`varint 바이트 길이`, UTF-8 포션 문자열)로 바꾸고 `blob_len`도 이 길이를 쓴다. 해시가 세그먼트 사전에 의존하지 않게 하기 위해서다.

### 3.3 `EXT`

레코드 끝까지 `(varint ns_id, u8 codec, varint len, 바이트)`를 반복한다. `ns_id`는 네임스페이스 문자열의 사전 id다. 코덱은 0 `raw`, 1 `json`, 2 `cbor`, 3 `protobuf`다. 항목은 네임스페이스 문자열 순이고 한 레코드에 같은 네임스페이스는 한 번이다. 확장이 없는 런의 레코드는 길이 0이다.

## 4. `META`

레코드는 `canonical JSON` 한 개다.

```json
{"schema": "sts2trace.meta/1", "engines": [], "ifaces": [], "obs": [], "producers": [],
 "seed_policy": {}, "purpose": "eval", "strings": {"1": "FOOL"}}
```

- `schema` 외에는 모두 선택이다. `ext_registry`, `lineage` 같은 다른 키도 둘 수 있다. `strings`가 비면 키를 생략한다.
- Rust 리더는 표 항목을 형 검사한다. `id`(모든 표), `ifaces[].engine`·`kind`, `producers[].arm`은 필수다. `ascension`, `stall_turns`, `obs_format`, `bonus_hp`, `param_count`는 정수, `loop_cut`, `auto_gold`, `auto_relics`, `route_summary`, `privileged`, `future_content`는 불리언이거나 `null`이다. 모르는 키는 보존한다.
- 레코드를 다른 세그먼트로 옮길 때는 원문 바이트를 그대로 쓴다 (`write_meta_bytes`). 명시한 `null`이 남는다.
- 블록을 순서대로 합친다. `strings`는 합집합이고(id의 뜻은 바뀌지 않는다), 나머지 키는 뒤 블록의 값이 통째로 대신한다.
- 문자열 id는 1부터다. 새 문자열을 담은 `META`는 그 문자열을 쓰는 블록보다 앞에 둔다.
- `producers[]`의 `model_card`는 선택이다: `model_id`, `display_name`, `project`, `param_count`, `active_param_count`, `arch`, `search_budget`, `source_url`.

## 5. 지문과 키 해시

모두 `hash64(canonical JSON)`이다. 지문은 16진 16자로 적는다.

- `replay_fp`: 평평한 객체 하나. 아래 키를 **모두** 넣고 값이 없으면 `null`이다.
  - 엔진 항목에서: `engine_commit`, `adapter_source_sha256`, `vocab_sha256`, `tables_sha256`, `game_version`, `target`, `headless_sha256`, `sts2_sha256`
  - 인터페이스 항목에서: `kind`, `character`, `ascension`, `game_mode`, `loop_cut`, `stall_turns`, `auto_gold`, `auto_relics`, `auto_single`, `bonus_hp`, `host_profile`
- `obs_fp`: 같은 방식으로 `obs_format`, `route_summary`, `privileged`, `future_content`, `oracle`.
- `key_hash`: 아래 객체.

```text
{"arm": 생산자 arm 이름, "asc": 승천, "character": 문자열, "kind": Kind 정수,
 "parent": 호출자가 주는 문자열 또는 null, "tag": RunCore.tag를 파싱한 JSON 또는 null,
 "origin": {"kind": OriginKind 정수, "seed": 시드}}
SEED가 아닌 기원은 origin에 "blob"(16진 문자열 또는 null), "prefix_len", "prefix_hash"(정수)를 더한다.
```
