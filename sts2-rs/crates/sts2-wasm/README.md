# sts2-wasm

sts2bench.com의 브라우저 내 리플레이용 WebAssembly 크레이트다. 시드와 행동 테이프를 받아 엔진에서 런을 다시 진행하고 `SceneReplay v1` JSON을 돌려준다.

```ts
import init, { replay_run_json } from "./pkg/sts2_wasm.js";
await init();
const doc = JSON.parse(replay_run_json(seed, "FOOL", dread, JSON.stringify(actions)));
```

`replay_run_json(seed: string, character: string, dread: boolean, actions_json: string): string`

- 항상 승천 10, 게임 버전 v0.114.0.
- `character`: `FOOL`, `IRONCLAD`, `SILENT`, `DEFECT`, `REGENT`, `NECROBINDER`.
- 입력 오류와 불일치는 문서의 `status: "error"` / `error`로 보고한다. 엔진 패닉은 예외가 되며, 그 wasm 인스턴스는 버리고 다시 만들어야 한다.

## 빌드·검증

```bash
./scripts/build.sh                       # pkg/ 생성 (wasm-bindgen-cli 0.2.120, 있으면 wasm-opt)
cargo +1.99.1 test --release --manifest-path Cargo.toml
cargo +1.99.1 run --release --example verify_tapes -- [--dread] --out DIR records.jsonl
node scripts/replay_node.mjs DIR         # wasm 출력이 네이티브와 바이트 단위로 같은지 확인
```

`crates/sts2-alphadefect`처럼 워크스페이스 밖에 있고, 옆의 `fool-cloud/alphadefect-rv1/rust-adapter`와 `AlphaDefect-Public` 체크아웃이 필요하다.

## 행동 테이프

`actions_json`은 JSON 배열이며 **결정 1개당 항목 1개**다. 후보가 하나뿐인 강제 결정과 최종 보스 뒤의 엔딩 화면도 포함한다. 호스트가 자동 처리하는 단계(보상 골드, 단점 없는 유물 수령, 20턴 교착 전투 해소)는 항목이 없다.

각 항목은 둘 중 하나다.

1. **정수**: 그 시점 후보 목록의 인덱스. `FOOL`에서는 `run_eval`의 `act`, 즉 AlphaDefect `Host::step(rm, i)`의 인자와 같다. `run_eval --record-actions`가 레코드의 `actions`로 남기는 형식이다.
2. **객체**: 엔진 `RunAction`의 와이어 표기(`sts2_wire::emit::run_action_to_value`). 예: `{"action":"rest_option","idx":1}`, `{"action":"play_card","hand_idx":0,"target_index":0}`. `null` 필드는 생략할 수 있다. 현재 후보 중에 없으면 오류가 난다. 수정 구슬 칸과 엔딩 화면은 엔진 행동이 아니므로 정수만 쓸 수 있다.

객체의 `action` 이름: `move`(col), `play_card`(hand_idx, target_index), `end_turn`, `drink_potion`(potion_slot, target_index), `combat_resolve_choice`(option), `event_choice`(idx), `pick_boss_relic`(idx), `pick_card_reward`(idx), `reroll_card_reward`, `sacrifice_card_reward`, `take_reward`(idx), `proceed_rewards`, `collect_treasure`, `take_chest_relic`(idx), `skip_relic`, `rest_option`(idx), `smith_card`(idx), `shop_buy_card` / `shop_buy_relic` / `shop_buy_potion`(idx), `shop_remove_card`(deck_idx), `leave_shop`, `remove_deck_card` / `upgrade_deck_card` / `transform_deck_card` / `enchant_deck_card` / `grant_deck_card`(idx), `confirm_deck_selection`, `use_potion_ooc`(potion_slot), `discard_potion`(potion_slot), `potion_swap`(discard_slot).

`FOOL` 이외 캐릭터는 AlphaDefect 호스트가 지원하지 않아 엔진의 `get_available_actions()`를 직접 쓴다(자동 수령 없음, 수정 구슬은 자동 해소, 후보 순서가 다름). `run_eval`은 이 캐릭터들의 테이프를 만들지 않는다.

## SceneReplay v1

최상위: `format: "SceneReplay"`, `v: 1`, `seed`, `character`, `dread`, `ascension`, `game_version`, `engine {core, content}`(소스 해시), `status`, `error`, `steps`, `scenes[]`.

`status`: `victory`, `defeat`, `stuck`, `incomplete`(런이 끝나기 전에 테이프가 끝남), `error`.

모든 scene의 공통 필드(결정 **직전** 상태):

- `screen`, `step`(테이프 위치), `floor`(게임 표기 층), `act`(1부터), `act_id`, `room`
- `hp`, `max_hp`, `gold`, `potion_slots`, `potions`(슬롯 순서의 ID 또는 `null`)
- `relics`: `{id, counter, used, wax?}`. `counter`는 아이콘에 표시되는 숫자(없으면 `null`), `used`는 게임에서 회색 처리되는 상태(소진·비활성·녹은 밀랍)
- `choice`: `{index, action}`. 이 결정에서 고른 것. 테이프가 여기서 끝나면 없다
- `deck_diff?`: `{added?, removed?, upgraded?}`. 이 scene부터 **다음 scene**(마지막은 `summary`) 직전까지의 덱 변화. 변화가 없으면 키 자체가 없고, 빈 배열도 생략한다. `summary` scene에는 없다
  - `added` / `removed`: 카드 ID이며 강화본은 `ID+`(2회 이상은 `ID+2`). `upgraded`: 강화된 카드의 ID(접미사 없음), 장당 1개
  - 사이에 낀 scene 없는 단계(보상, 보물, 덱 선택 등)의 변화도 포함하므로, 전부가 `choice`의 결과인 것은 아니다. 인챈트만 바뀐 것은 나오지 않는다

`screen` 값과 같은 이름의 키에 화면 내용이 담긴다. `idx`는 `choice.action.idx`를 가리킨다.

| screen | 시점 | 내용 |
| :--- | :--- | :--- |
| `ancient` | 고대의 존재 선택 | `id`, `options[{relic}]` |
| `card_reward` | 카드 보상 | `cards[{id, upgraded, enchantment?}]` |
| `shop` | 상점의 결정마다 | `cards[{id, upgraded, price, colorless, sale}]`(`shop_buy_card`의 idx 순서), `relics[{id, price}]`, `potions[{id, price}]`, `removal_price`, `removal_used`. 팔린 항목은 `price: null` |
| `rest` | 휴식 장소 선택 | `options[{id, enabled}]`, `heal` |
| `event` | 이벤트 선택지마다 | `id`, `page`, `options[{key, label, enabled, vars?}]` |
| `boss` | 보스전 첫 결정 | `encounter`, `second`, `entry_hp`, `enemies[{id, hp, max_hp}]` |
| `summary` | 항상 마지막 | `result`, `death`(패배한 전투의 encounter), `deck`, `relics`, `smith_cards`, `removed_cards` |

해석 시 주의:

- ID는 게임 모델 ID다(`localization_kor`의 `id` 열). `run_eval` 텔레메트리는 엔진 이름을 써서 일부 카드에 `_CARD`가 붙는다(`CALAMITY_CARD` ↔ `CALAMITY`).
- `act`는 1부터지만 `run_eval` 레코드의 `act`는 0부터다. `floor`는 둘이 같다.
- 보스의 `hp`는 전투 시작 회복이 반영된 화면 값이고, `entry_hp`가 `run_eval`의 `hp0`다.
- `smith_cards`는 휴식 장소 제련으로 강화한 카드, `removed_cards`는 **상점 방에서** 제거한 카드만 센다(`run_eval --telemetry`와 같은 정의).
- 카드 묶음·"1장 고르기" 화면, 보상·보물·지도·덱 선택 화면은 scene을 만들지 않는다.

## 테이프와 엔진 버전

정수 테이프는 기록한 엔진·어댑터에서만 유효하다. `run_eval --record-actions`는 레코드에 `engine {core, content}`를 남기므로 문서의 `engine`과 비교해 불일치를 걸러야 한다. 이 해시는 AlphaDefect 어댑터의 호스트 규칙 변경까지는 잡지 못한다. 엔진 동작이 바뀌면 `tests/fixtures/`의 테이프를 다시 기록한다.
