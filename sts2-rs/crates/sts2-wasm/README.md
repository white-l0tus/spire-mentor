# sts2-wasm

sts2bench.com의 브라우저 내 리플레이용 WebAssembly 크레이트다. 시드와 행동 테이프를 받아 엔진에서 런을 다시 진행하고 `SceneReplay v1` JSON을 돌려준다. 한 층의 전투만 턴 단위로 보려면 `replay_combat_json`을 쓴다(`CombatReplay v1`).

```ts
import init, { replay_run_json, replay_combat_json } from "./pkg/sts2_wasm.js";
await init();
const doc = JSON.parse(replay_run_json(seed, "FOOL", dread, JSON.stringify(actions), record.game_version));
const fight = JSON.parse(replay_combat_json(seed, "FOOL", dread, JSON.stringify(actions), 17, record.game_version));
```

`replay_run_json(seed: string, character: string, dread: boolean, actions_json: string, game_version?: string): string`

`replay_combat_json(seed: string, character: string, dread: boolean, actions_json: string, target_floor: number, game_version?: string): string`

- 항상 승천 10.
- `game_version`: 테이프를 기록한 게임 버전 `v0.115.0` 또는 `v0.114.0`. 생략하면 v0.114.0(`game_version` 필드가 없는 `run_eval` 레코드의 버전)이다. 문서의 `game_version`은 `0.115.0`처럼 `v` 없이 쓴다.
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
- `deck?`: 결정 직전 덱 스냅샷(`summary` 제외). 각 카드는 `ID`, `ID+`, `ID+2` 형식이며 인챈트가 있으면 `@ENCHANT` 또는 `@ENCHANT:AMT`(`amount > 0`)를 붙인다(예: `QUIVER@SWIFT:2`, `KI_WHIP+@SHARP:2`)
- `choice`: `{index, action}`. 이 결정에서 고른 것. 테이프가 여기서 끝나면 없다
- `deck_diff?`: `{added?, removed?, upgraded?, enchanted?}`. 이 scene부터 **다음 scene**(마지막은 `summary`) 직전까지의 덱 변화. 변화가 없으면 키 자체가 없고, 빈 배열도 생략한다. `summary` scene에는 없다
  - `added` / `removed`: 카드 ID이며 강화본은 `ID+`(2회 이상은 `ID+2`). `upgraded`: 강화된 카드의 ID(접미사 없음), 장당 1개
  - `enchanted`: `{card, enchantment, amount}`. 기존 카드에 인챈트가 부여·변경된 항목(`card`는 `ID` / `ID+` / `ID+2`, `enchantment`는 대문자 인챈트 ID, `amount`는 중첩 수치)
  - 사이에 낀 scene 없는 단계(보상, 보물, 덱 선택 등)의 변화도 포함하므로, 전부가 `choice`의 결과인 것은 아니다
- `rewards?`: 전투 후 `card_reward` scene에만 붙는 `{gold?, relics[]?, potions[{id, taken}]?, discarded_potions[]?}`. 해당 층 보상 단계의 골드·유물·제시된 포션(획득/건너뛰기 여부)·포션 교체를 위해 버린 포션을 요약하며, 비어 있는 필드는 생략한다

`screen` 값과 같은 이름의 키에 화면 내용이 담긴다. `idx`는 `choice.action.idx`를 가리킨다.

| screen | 시점 | 내용 |
| :--- | :--- | :--- |
| `ancient` | 고대의 존재 선택 | `id`, `options[{relic}]` |
| `card_reward` | 카드 보상 | `cards[{id, upgraded, enchantment?}]` |
| `shop` | 상점의 결정마다 | `cards[{id, upgraded, price, colorless, sale}]`(`shop_buy_card`의 idx 순서), `relics[{id, price}]`, `potions[{id, price}]`, `removal_price`, `removal_used`. 팔린 항목은 `price: null` |
| `rest` | 휴식 장소 선택 | `options[{id, enabled}]`, `heal` |
| `event` | 이벤트 선택지마다 | `id`, `page`, `options[{key, label, enabled, vars?}]` |
| `boss` | 보스전 첫 결정 | `encounter`, `won`, `second`, `entry_hp`, `enemies[{id, hp, max_hp}]` |
| `combat` | 보스가 아닌 모든 전투(일반·엘리트·이벤트)의 첫 결정 | `encounter`, `won`, `entry_hp`, `enemies[{id, hp, max_hp}]` |
| `treasure` | 보물 방 진입 | `relics_gained[]`, `gold_gained` |
| `summary` | 항상 마지막 | `result`, `death`(패배한 전투의 encounter), `deck`, `relics`, `smith_cards`, `removed_cards` |

해석 시 주의:

- ID는 게임 모델 ID다(`localization_kor`의 `id` 열). `run_eval` 텔레메트리는 엔진 이름을 써서 일부 카드에 `_CARD`가 붙는다(`CALAMITY_CARD` ↔ `CALAMITY`).
- `act`는 1부터지만 `run_eval` 레코드의 `act`는 0부터다. `floor`는 둘이 같다.
- 보스의 `hp`는 전투 시작 회복이 반영된 화면 값이고, `entry_hp`가 `run_eval`의 `hp0`다.
- `smith_cards`는 휴식 장소 제련으로 강화한 카드, `removed_cards`는 **상점 방에서** 제거한 카드만 센다(`run_eval --telemetry`와 같은 정의).
- `won`: 전투가 끝난 뒤의 결과. 테이프가 전투 중에 끝나면 `null`이다. 첫 결정 전에 끝나는 전투는 scene이 없다.
- `treasure` scene은 결정이 아니므로 `choice`가 없다. HUD와 `step`은 상자를 여는 **지도 이동 직전**이고, `floor`·`act`·`room`은 보물 방의 것이다. `room`은 다른 scene과 달리 `"Treasure"`(대문자 시작)다. `relics_gained`·`gold_gained`는 그 이동부터 다음 지도 이동까지의 증가분이라, 상자 외에 방 진입 효과와 퀘스트 보상 골드(전리품 지도 등)도 포함한다. 유물을 거절하면 목록이 비어 있다.
- 카드 묶음·"1장 고르기" 화면, 보상·지도·덱 선택 화면은 scene을 만들지 않는다.

## CombatReplay v1

`target_floor`(scene의 `floor`)에서 처음 벌어진 전투를 같은 루프로 재생하고, 그 전투가 끝나면 멈춘다. 일반·엘리트·보스·이벤트 전투 모두 가능하다.

최상위: `format: "CombatReplay"`, `v: 1`, `seed`, `character`, `dread`, `ascension`, `game_version`, `engine`, `error`, `floor`, `act`, `room`(`Monster` / `Elite` / `Boss` / `Event`), `encounter`, `won`, `turns[]`.

- `error`: 입력 오류, 테이프 불일치, `no combat on floor N`. 이때 `turns`는 거기까지의 것만 담긴다.
- `won`: 테이프가 전투 중에 끝나면 `null`.

`turns[]`: `{turn, start, events[], end}`.

- `start`: `hp`, `max_hp`, `block`, `energy`, `max_energy`, `hand[]`, `draw_count`, `discard_count`, `exhaust_count`, `powers[]?`, `enemies[]`. 턴 시작 선택(도구 상자 등)이 있으면 선택을 마친 뒤의 상태다.
- `hand`의 카드는 `deck_diff`처럼 `ID`, `ID+`, `ID+2`로 쓴다.
- `events[]`: 결정 1개당 1개.
  - `play_card`: `card`(접미사 없음), `upgraded`, `target`
  - `drink_potion`: `potion`, `target`
  - `choose`: 전투 중 선택. `card`(`null`은 건너뛰기·확정), `upgraded`. 여러 장을 한 번에 고르는 행동은 `cards[]`
  - `end_turn`: 다른 필드 없음
  - `end_turn` 외에는 행동 **직후**의 `hp`, `block`, `energy`, `hand[]`, `draw_count`, `discard_count`, `powers[]?`, `enemies[]`가 붙는다
- `target`은 행동 **직전** `enemies` 배열의 인덱스(없으면 `null`).
- `end`: `hp`, `block`, `powers[]?`, `enemies[]`. 턴이 넘어간 첫 시점이므로 적의 행동뿐 아니라 다음 턴 시작 효과까지 반영되고, `intent`는 다음 턴의 것이다.
- `powers[]?`: 활성 버프·디버프 `{id, amount}` 배열(`amount == 0` 제외, 비어 있으면 키 생략). `id`는 대문자 게임 파워 ID(`WEAK`, `VULNERABLE`, `STRENGTH`, `AIM` 등).
- `enemies[]`: `{id, hp, max_hp, block, intent, intent_dmg, intent_hits, powers[]?}`. 죽은 적도 `hp: 0`으로 남는다. `intent`는 `Attack`, `Defend`, `Buff`, `Debuff`, `DebuffStrong`, `StatusCard`, `Summon`, `Heal`, `Sleep`, `Stun`, `Escape`, `DeathBlow`, `Unknown` 중 하나이며 복합 의도는 첫 번째만 나온다. `intent_dmg`는 보정이 반영된 타격당 피해로, 공격이 아니면 `intent_hits`와 함께 `null`이다.

## 테이프와 엔진 버전

정수 테이프는 기록한 엔진·어댑터에서만 유효하다. `run_eval --record-actions`는 레코드에 `engine {core, content}`를 남기므로 문서의 `engine`과 비교해 불일치를 걸러야 한다. 이 해시는 AlphaDefect 어댑터의 호스트 규칙 변경까지는 잡지 못한다. 엔진 동작이 바뀌면 `tests/fixtures/`의 테이프를 다시 기록한다.
