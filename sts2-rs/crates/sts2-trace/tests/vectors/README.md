# S2T 교차 언어 벡터

고정 세그먼트와, 규격을 따르는 리더가 얻어야 하는 값이다. 바이트 규격은 [`../../FORMAT.md`](../../FORMAT.md)에 있다.

| 파일 | 내용 |
| :--- | :--- |
| `full_run.s2t` | 봉인. `META` 2개, `RUNS` 1개(승리 644스텝, 패배 231스텝 풀런). `EXT` 프레임 없음 |
| `ctl_ext.s2t` | 봉인. `META`, `BLOB`, `RUNS` 2개, `SIDE`. 제어 이벤트 4종, `PREFIX`·`COMBAT_SPEC` 기원, `NO_TAPE` 가져오기 런, 드레드 런, 뒤늦게 늘어나는 사전 |
| `torn_tail.s2t` | `ctl_ext`를 두 번째 `RUNS` 블록 중간에서 자른 것. 런 3개가 살아남는다 |

`*.json`은 같은 이름 세그먼트의 기대값이다.

- `blocks[].frames`: 해제한 프레임의 16진 문자열. 압축 라이브러리가 달라도 이 값은 같아야 한다.
- `blocks[].runs[]`: `core`(와이어에 있는 필드만, 64비트 해시는 16진), `core_record`, `actions`, `controls`, `ext`, `key`(`compute_key_hash` 입력).
- `valid_len`, `tail_damage_offset`: 온전한 앞부분의 길이와 잘린 꼬리의 시작.

재인코딩 검사: `libzstd`가 파일에 적힌 판과 같으면 블록 단위로 다시 쓴 파일이 바이트 단위로 같아야 한다.

데이터는 합성값이다(엔진 커밋, 해시, 행동 열 포함). 재생에는 쓸 수 없다.

형식을 의도적으로 바꿨을 때만 다시 만든다.

```bash
S2T_REGEN_VECTORS=1 cargo nextest run --cargo-profile dev-opt -p sts2-trace --test vectors
```
