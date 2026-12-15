# The Fool simulator parity ledger

Updated 2026-11-24. These records cover our Fool A10 comparisons of Spire Mentor's Rust simulator and AlphaDefect's C# headless host, including fixes to the benchmark itself. The historical boss payloads run under the Rust v0.113.0 ruleset. The RV1 full-run audit uses AlphaDefect-Public revision `800db3039162647bf0ad13ed379f155cc5806f5f`, the Spire Mentor working tree based on `94afba05880bad68ece0407ec6be1b5fed94c4cf`, and greedy `fool_ema_v24181.pt`, SHA-256 `6ea4fdc5fbb49cb61558f45269a3b2194b54b9dce5969662bc64745a0e99241d`. The Spire Mentor base commit alone predates the working-tree fixes.

## Reading a record

Numeric seeds identify archived games. The boss entry carries the deck, relic counters, encounter, RNG seeds and stream positions from that particular trajectory. Restore that entry or the derived C# combat spec to reproduce the fight. The alphanumeric seeds identify fresh RV1 games. Steps and frames are zero-based. Where an old experiment changed several mechanisms together, the table identifies the validating panel and calls out which causal assignments remain uncertain.

The commands below run from the workspace containing `spire-mentor`, `fool-cloud` and `AlphaDefect-Public`. The benchmark data is in the sibling [experiment directory](../../fool-cloud/alphadefect-rv1/engine-benchmark). A standalone clone of the simulator needs that directory and the parity panels for the archived reproductions. The lookup searches every per-seed CSV, including intermediate runs, and prints both recorded values where a holdout captured them.

```bash
D=fool-cloud/alphadefect-rv1/engine-benchmark
python3 "$D/seed_history.py" 20012479
python3 "$D/seed_history.py" GBHF9D7GP0
```

## Boss combat and reference-host repairs

| ID | Game seed and trigger | Mismatch and fix target | Verification |
|---|---|---|---|
| B01 | 20010200, frame 33, creature roster | Removed corpses were still compared as active enemies. Filter by the combat roster, preserve living pets, normalize Byrdine's shared Byrdpip identity. Target the frame exporter and comparator. | Earlier and corrected first-panel CSVs, same seed. |
| B02 | 20010265 (Wuppy), 20010224 (tea), 20011316 (wax/melted), 20010149 (Mad Science) | Reconstruct player HP/max HP, gold, real potion slots, upgraded and enchanted deck instances, card-specific saved properties, relic counters/booleans and Wuppy's persistent HP in the C# spec. | Import witnesses in the first panel. These inputs exercise the affected properties. Per-property pre-fix differences were not all retained. |
| B03 | 20010265, frame 12, energy; 20011995, opening energy | Reconstruct map history with the opening Ancient in each act, boss floor, master seed and 12 run stream seeds/cursors. Target `prepare.py` and `patch_reference.py`. | Both cases reached terminal after the bundled corrections. The files do not isolate a single cause per seed. |
| B04 | 20010634, Whittling Knife | Card-effect reshuffles must notify shuffle relics once, including Whittling Knife's Aim gain. | First-panel relic witness and Rust regression `whittling_knife_grants_aim_once_on_card_effect_reshuffle`. |
| B05 | 20010286, frames 0 and 1 | C# reported 3 energy during a grid prompt and Rust reported 4. The test selector skipped the normal hook pause. Restore the grid/hand pause semantics, including the hand-specific cancellation of queued plays. | 122 strict terminal retests. The frame table retains old and expected values, exact choices and the first subsequent match. |
| B06 | 20011398, frame 1 | A maximum-size selection auto-completed. The replay sent the previous confirmation into the next prompt. Fix confirmation ownership in the reference driver. | Five affected games in the 17-case retest. |
| B07 | 20011643, frame 1; 20019156, frame 8 | C# test host postponed side-start generation through Toolbox/opening draw or a full-hand choice. Restore the normal order around the selection pause. | Nine affected games in the 17-case retest. |
| B08 | 20010079, frame 15; 20024078, frame 75 | An extra player turn in the same round retained melody counts. Use the player-turn stamp for melody history and Lullaby. | Both seeds matched terminal. |
| B09 | 20015765, Aeonglass frame 9 | Interactive Entropy used the first hand card. Expose a pending choice, transform the selected UID and resume remaining listeners. Update choice serialization and wire names. | All 75 frames matched. Regression `entropy_transforms_the_selected_card_even_if_it_is_not_first`. |
| B10 | 20014850, frame 35 after Wah Hammer; 20029131, frame 22 after Melodic Shot | Discard differed. Music Box cloning a History Course duplicate needs the source card's flags and must clear duplicate status. Target `listener_music_box_card_played`. | Both Music Box seeds matched terminal in holdout 1. |
| B11 | 20015118, frame 67; 20025681, frame 28; 20022978, frame 52 | Energy differed after end turn on the first two seeds. Block differed after Wah Hammer on the third. The combat fixes preserve the originating play sequence through nested Song Path/Violent Chord listeners and preserve the pause before relics when Motif draws into a Stratagem choice. | All three matched terminal in holdout 1. Per-seed attribution between the bundled hook changes was not isolated. |
| B12 | 20012479, Queen frame 4; 20018669, Aeonglass frame 27 | Genetic Algorithm yielded 30 versus 24 block after import. Save its grown block and Show Off's increased Aim in the C# importer. The Aeonglass case differed in creature state after Foolish Shot. | Both matched terminal in holdout 2. The latter is a panel witness for the same patch set. |
| B13 | 20017104 and 20020383, frame 0 | Comparing after the policy driver auto-advanced skipped forced opening actions. Split out `boss_state::restore_entry` to compare the actual room entry. | Both openings and subsequent terminal frames matched. |
| B14 | 20021697, frame 6 after Wah Ki; 20024399, frame 48 after Ki Whip | Hand/block and discard/draw differed. Claim and spend Rebound/Nostalgia at play start before nested auto-plays, exclude unstarted batch siblings, and resume listeners after a parked auto-play. | Both matched terminal in holdout 2. Regression `rebound_is_spent_before_cascade_auto_plays_a_card` isolates the stack timing. |
| B15 | 20014149, Aeonglass frame 8 after end turn | Entropic Brew drew from the wrong player RNG state in the reference host. Restore all four player-specific streams in addition to the run streams. Different potions affected later HP. | All 64 captured C# action tapes matched terminal in Rust, 3,813 frames and 57 wins. |

AlphaDefect's earlier external Aeonglass report has a separate run seed `RT0355` and combat seed `BX0003`. It is retained as [a cross-engine observation](../../fool-cloud/alphadefect-rv1/parity-BX0003/comparison.json). Its original AlphaDefect Rust engine is distinct from the Spire Mentor adapter.

The [original panel](../../fool-cloud/parity-1000) matched 599/1,000 at baseline and 802/1,000 in the archived intermediate report. The [122-case grid retest](../../fool-cloud/parity-1000/corrected/simple-grid-122-retest.csv) and [17-case follow-up](../../fool-cloud/parity-1000/corrected/opening-prompt-17-retest.csv) give later results for named seeds. The [grid frame record](../../fool-cloud/parity-1000/corrected/opening-prompt-122-frames.csv) lists each differing prompt. The two independent holdouts matched 1,000/1,000 each through terminal, covering 49,610 and 50,017 frames respectively. [Holdout 1](../../fool-cloud/parity-1000-holdout/corrected/per-seed.csv) · [Holdout 2](../../fool-cloud/parity-1000-holdout-2/corrected/per-seed.csv)

## Full-run rules, actions and model inputs

Use the RV1 replay below for these cases. The first 16 games have a complete C# action recording. The remaining games use the seeded 64-game policy audit. Where the recorded-action replayer stops on an earlier missing or ambiguous option, the linked historical comparison still exposes the reported trigger. Matching a terminal outcome alone cannot verify observation features.

| ID | RV1 seed and trigger | Mismatch and fix target |
|---|---|---|
| R01 | GBHF9D7GP0, step 19 | C# waited on Rewards while Rust advanced to Map. Preserve the explicit exit after the last gold/relic, combine card offers into the expected item, separate opening a card offer from picking it and expose the correct skip. Target run manager, wire emitter and adapter reward menu. |
| R02 | 54JSAJKCHN step 253, treasure; UWUCC86TG0 step 323, potion reward | Expose chest take/skip with the actual relic followed by leave. Mirror automatic gold/free relic collection and preserve unclaimed potions and belt discard choices. Record physical potion slots, usage restrictions and self/enemy target types. See also the exact potion reward witness R13. |
| R03 | 6XNRJK4QKE step 187, SX6RYAG2BG 199, NDKAR6VVWL 206 | New-act transition exposed the wrong screen or option metadata. Restore Ancient entry and healing, correct Ancient identity, offer ordinal and relic/card hovers on the opening event. |
| R04 | BENJ0DXE6U step 43, rest; 26JEZ91PEG steps 29–32, shop | Correct visible healing on Rest. Collapse shop removal into one purchase followed by cancelable instance selection, correct Membership Card removal pricing and locked item availability. Rest has a recorded step. Shop fixes were validated in the combined RV1 audit. |
| R05 | WBLVP7EQSL step 45; 2SM2XU3P8J step 63 | Encode eligible deck instances in selection order for enchant/transform. Slippery Bridge's repeated choices need their current page key and actual deck card. |
| R06 | KN7TQQ9QMW step 41; 54JSAJKCHN step 202; BENJ0DXE6U step 213 | Supply the visible card hover for Waterfall of Obvious Secrets and potion hovers for Future of Potions and Stone of All Time. |
| R07 | LZ26KQL4KV step 323 and M90FD4C74G step 283; DVZQLNL37L steps 286 and 316; BENJ0DXE6U step 268; X4DB1HAF0M step 596 | Encode Amalgamator's resulting card and event-specific options/pages for Colossal Flower, Bugslayer, Doll Room and Fragrant Mushroom. |
| R08 | WBLVP7EQSL step 27; 2SM2XU3P8J step 45 | Defend showed 5 block against C#'s 12 and 11 respectively. Include Stretch and card-specific block/hit effects in the visible card and candidate projections. |
| R09 | 6XNRJK4QKE step 51; X4DB1HAF0M step 54 | Encode Slow, Shrink, Vulnerable and Impaled display values, usable arrows/conditional card glow, multi-block cards and visible attack modifiers. Fortifier's block projection was 0 versus C#'s 16. |
| R10 | LZ26KQL4KV step 42; GBHF9D7GP0 step 71 | Potion of Binding showed 8 incoming instead of 4. Hobbling Shot applying Weak projected 20 incoming instead of 15. Use post-action enemy damage in candidate features. GBHF9D7GP0 now agrees at step 71 and diverges at step 72. |
| R11 | 26JEZ91PEG step 332 and GBHF9D7GP0 step 360, multi-enemy rooms | Reconcile live target ordering and action identity for enemy segments, pets and removed enemies. Preserve the arrow-shot combat event and encounter look-ahead used by the observation. These cases exercise the combined encoder and action changes. |
| R12 | UWUCC86TG0 floor 29 step 320; X4DB1HAF0M floor 20 step 218 | Crystal Sphere ran ahead of the player's reveals. Implement the interactive board, encode visible cells and pay/reveal/leave decisions. |
| R13 | UWUCC86TG0 step 323; X4DB1HAF0M step 223 | Leaving the sphere skipped its reward screen and auto-advanced to Map. Keep the potion/relic pending until claimed or skipped. UWUCC86TG0 now replays all 455 decisions. |
| R14 | 4KA7589FF9 floor 43 | A looping combat reached the 6,000-decision cap. Implement C#'s 20-turn stall and repeated-hand rule, reset between fights. Two focused tests in `combat_limits.rs`. |
| R15 | GBHF9D7GP0 step 866; 54JSAJKCHN step 665; 26JEZ91PEG step 744 | Rust terminated immediately after the last boss. On the recorded fresh-save Architect path C# emits the empty reward screen and three dialogue transitions, then records victory. GBHF9D7GP0 now reaches the same terminal at 870 decisions on recorded actions. |
| R16 | GBHF9D7GP0, recorded combat decisions through step 870; WBLVP7EQSL step 45, card selection | Reconstruct visible combat-history counters for opening and later draws, damage received, generated Sadness, orb channels and arrows shot. Encode available arrow slots and in-progress selection indices. Resolve removal and upgrade candidates against actual master-deck positions. Targets are the combat event log, wire emitter and adapter observation builder. These seeds exercise the bundled patch. |

Raw comparisons from successive builds are in [the history directory](../../fool-cloud/alphadefect-rv1/engine-benchmark/corrected/history). They include the exact menu and feature values where captured. The [recorded-action result](../../fool-cloud/alphadefect-rv1/engine-benchmark/corrected/replay-16.csv) identifies the first remaining obstacle for each recording. Four of 16 matched through terminal on the fields checked by that replayer.

## Remaining independent-policy mismatches

On the same 64 seeds the original adapter won 0 games and the corrected adapter won 16. C# won 36 and reproduced the published win/floor/act/stuck tuple on all 64. After the patches, win/loss agreed on 38 seeds and the terminal tuple agreed on 19. Different greedy actions were observed on 63 seeds. Every first differing choice was on the same screen in both engines, compared with 44 screen disagreements at baseline. The median first different choice moved from decision 15 to 39. See the [baseline rows](../../fool-cloud/alphadefect-rv1/engine-benchmark/paired-policy-runs.csv) and [latest rows including the exact choices](../../fool-cloud/alphadefect-rv1/engine-benchmark/corrected/paired-policy-runs.csv).

## Local lockstep audit (2026-11-25)

A local run of both engines side by side on the same seed, a WSL machine with an RTX 4090. The C# side is the unpatched AlphaDefect-Public host at `800db30`, game v0.113.1 (`sts2.dll` SHA-256 `62ecbe91…`, `Sts2Headless.dll` `cf65b7bc…`). The Rust side is `fool-alphadefect-adapter` over this working tree. Policy: `fool_ema_v24181.pt`, temperature 1. Each seed draws from its own RNG, seeded from the seed string. The policy chooses from the C# frame. That choice is mapped onto the Rust menu by `action_identity`. Every frame compares the header, token and candidate arrays. A seed stops at the first menu difference. Observation-only differences are logged, and play continues. Seeds are `LS00000`… at Ascension 10. Steps are zero-based decisions.

The baseline (48 seeds, `LS00000`–`LS00047`) reached terminal on 1/48 and diverged in the menu on the other 47. The median seed stopped after 50 decisions. As the fixes below landed, the same 48 seeds reached terminal on 8/48, then 26/48, then 46/48. After L01–L19 (except the L04, L19 and L11 Architect fixes), a 192-seed run (`LS00000`–`LS00191`) reached terminal on 175/192 (91%). The median seed lasted 694 decisions. Fresh seeds after L01–L19 (`LS00192`–`LS00383`, adapter SHA-256 `e08bf706…` before the L11 Architect lookup) reached terminal on 182/192 (94.8%), including 85 wins. The 10 remaining first menu differences are L22. L20–L22 landed after that run. The fresh-seed check after all fixes is the next paragraph.

| ID | Seed and first difference | C# / Rust | Fix target | Check |
|---|---|---|---|---|
| L01 | LS00089 step 189, Lagavulin Matriarch | Powdered Demise's turn-end damage woke the boss. C# shows the generic STUNNED move then SLASH (`AsleepPower` → `CreatureCmd.Stun`, `MustPerformOnceBeforeTransitioning`, `Creature.StunInternal`). Rust rolled past the forced `WAKE_UP_MOVE` in `roll_next_enemy_intents`, attacked for 21, and the player later died on step 214. | Engine: Lagavulin Matriarch's and Slumbering Beetle's `WAKE_UP_MOVE` and Thieving Hopper's `STUNNED_MOVE` are must-perform-once stun states (`sts2-content/src/monsters`). | `tests/asleep_wake_at_turn_end.rs` (fails before: `SLASH` vs `WAKE_UP_MOVE`). Seed matches through step 214. |
| L02 | LS00105 step 720, Knights elite | Wah Blast's first hit killed the Magi Knight, so Dampen lifted and re-upgraded the card mid-attack. Flail Knight HP: C# 17 (2×14), Rust 13 (14+18). | Engine: `play_wah_blast`, `play_lunar_blast` and `play_heavenly_drill` read the damage once (`DamageCmd.Attack(Damage.BaseValue).WithHitCount`). | `tests/attack_damage_fixed_at_start.rs` (fails before: 32 vs 28). HP matches at step 725. |
| L03 | LS00028 step 264; LS00141 step 4 | A skipped card reward in an event's own reward set. C# keeps the rewards screen with only Leave (`RewardsFlow.Select` closes a non-combat set only when `IsRewardsSetCompleted`). Rust went to the map. | Engine (`set_explicit_combat_reward_proceed` runs only): `custom_reward_skipped` keeps the custom screen open; `run_manager.rs`. | Both seeds show Leave at the reported step. |
| L04 | LS00163 step 424, Trial NONDESCRIPT/INNOCENT | `FromDeckForTransformation(2)`: C# prompt min=max=2 with the first pick selected. Rust transformed one card at a time, and the second menu listed the new card (24 vs 23 options). | Engine: `PendingDeckTransform::same_select` groups the two queued picks (distinct event-stream reads) into one pick-2 select. | Seed matches at 425. |
| L05 | LS00156 step 215; LS00190 step 221 | Driftwood (`TryModifyRewardsLate` → `CanReroll`): C# offers ALT:REROLL on card rewards; Rust did not implement it. | Engine: `RunAction::RerollCardReward` behind `RunState::card_reward_reroll_actions` (off by default). It re-rolls with the room's odds (`roll_hook_card_reward`), or base odds for non-combat sets. Wire name `reroll_card_reward`. | Menus match at the reported steps. No recorded tape takes REROLL yet, so the re-rolled cards are unverified. |
| L06 | LS00001 step 53 | Potion reward with a full belt: C# does not list it (`RewardsFlow`: `HasOpenPotionSlots`). | Adapter `main.rs` menu filter. | Matches. |
| L07 | LS00007 step 31 | Rest-site Smith: C# never offers a cancel for `FromDeckForUpgrade`. It shows another cancelable select's close as Leave, once per room (`RunSession.CardSelectDecision`). | Adapter: drop or remap `ConfirmDeckSelection`. Cook's cancel maps to Leave. | Matches. |
| L08 | LS00030 step 42 | Full HP with Smith available: C# hides HEAL (`RunSession.RestDecision`). | Adapter menu filter. | Matches. |
| L09 | LS00012 steps 1–2 (Precarious Shears) | Pick-N deck select: C# prompt min=max=2, shows the first pick as selected and excludes it from the options. The adapter mapped option *i* onto the full offer. | Adapter: map through `deck_select_picked`, plus the new engine accessor `RunManager::deck_select_target`. | Matches. |
| L10 | LS00001 header 12 (2 vs 4 by floor 6) | `CombatsWon` counted a finished combat again on later floors. | Adapter: count the live-to-won transition. | Matches. |
| L11 | LS00001 header 14; LS00030 | Missing-vocabulary counter: C# looks up the generic STUNNED move and the Architect's options quietly. The Tunneler and Infested Prism move aliases were stale for v0.113.1 (`FROM_BELOW_MOVE`, `JAB_MOVE_2`). | Adapter `vocab`, `moves_alias`, event options. | No missing keys in the 192-seed log. |
| L12 | LS00010 step 194 and 20 other seeds, act 2/3 Ancients; Neow | The relic option's hover object (`HoverObject` = the first card, potion or other relic in the relic's `ExtraHoverTips`) was missing. The Dusty Tome card is shown upgraded; Archaic Tooth follows the deck's Foolish Shot. | Adapter: `RELIC_HOVER` table generated from the v0.113.1 decompilation. | Matches. |
| L13 | LS00011 step 38; LS00008 182; LS00037 73; LS00018 240; LS00093 401 and others | Event option hover objects were missing (static ones such as Potion Courier, Wuppy, Lost Wisp, Tinker Time, Spirit Grafter and Crystal Sphere; dynamic ones for Relic Trader, Wongo, Ranwid, Museum, Thermae). Slippery Bridge's card is the deck card itself (zone 7). | Adapter `EVENT_HOVER` table regenerated from `new EventOption(..)`, plus engine read-only accessors (`relic_trader_owned_hover`, `wongo_featured_hover`, `ranwid_hover`, `museum_offered_hover`, `thermae_drink_hover`, `slippery_bridge_hover_index`). | Matches. |
| L14 | LS00004 step 122, Razor Tooth | Dingy Dagger at upgrade level 2: C# feature 3 is `CurrentUpgradeLevel` (2); the adapter encoded the flag (1). The engine was already right. | Adapter card features. | Matches. |
| L15 | LS00002 step 7, Neow's Fury | In-combat select: C# lists Confirm after the picks and shows the resolving card in the play pile. | Adapter: reorder `CombatResolveChoice`, emit `player.play`. | Matches. |
| L16 | LS00017 steps 207–208 | Card-reward zones: C# numbers a reward by its position among all card rewards in the set, taken or skipped ones included (`RunInfo.RewardZone`). While a card reward is open it also shows the set's other unclaimed rewards. Header 24/25 counted bosses run-wide. | Adapter. | Matches. |
| L17 | LS00030 step 330, Claws | C# resolves an up-to-6 select at its maximum and names the relic in the prompt. Rust waited for a confirmation. | Adapter auto-confirms and builds the prompt. | Matches. |
| L18 | LS00111 step 14; LS00154; LS00099; LS00123 | Out-of-combat potions on the card-reward screen: C# offers none (`AddPotionActions` callers). | Adapter menu filter. | Matches. |
| L19 | LS00124 step 504, Kifuda | Up-to-3 enchant: C# shows Confirm from the start and keeps picks selected. The engine applies each pick at once, and early confirmation exists only as `decline_optional_deck_enchants`. | Adapter: offer Confirm, then route it to `decline_optional_deck_enchants`. Build the prompt and selected tokens. | Matches. |
| L20 | LS00059 step 372; LS00177 step 512 (HP: C# Turret Operator 42/25 block, Rust 51/16) | A turn-1 selection from `AfterPlayerTurnStart` (Gambling Chip, Toasty Mittens). The AlphaDefect host's selector does not pause `StartTurn`, so it runs the `AfterSideTurnStart` hooks (Rampart block, a draw) and Whispering Earring's autoplay only after the selection and the rest of setup. Rust followed the game's order, which runs them while the selection is pending. This is the B07 class. | Engine, opt-in: `CombatState::defer_side_turn_start_on_pick` (from `RunState::host_defers_side_turn_start`, set only by the adapter) skips the early fire in `fire_side_turn_start_on_setup_pause`, so the hooks run in the normal tail. The game's order stays the default. | Both seeds match, as do LS00311 541, LS00325 646, LS00292 718, LS00375 487, LS00252 827 and LS00210 448 (all the same class). `tests: regent::deferred_side_turn_start_waits_for_the_foregone_conclusion_pick`. |
| L21 | LS00126 step 812; LS00175 step 426; LS00148 step 663; LS00122 and LS00180 (same options, different order) | Not yet analysed. | — | Open. |
| L22 | Fresh-seed run: see L23–L37 | Analysed in the second round below. | — | — |
| L23 | LS00303 step 375, rest with Dream Catcher and Tiny Mailbox | The card reward's cards differed (Motif/Recall/Bow Smack vs Mourning Blow/Rhythm Strike/Heavy Shot). `Hook.ModifyRestSiteHealRewards` walks the owned relics in order, so Dream Catcher's card was rolled before Tiny Mailbox's potions. Rust walked the listener registry. | Engine: `dispatch_modify_rest_site_heal_rewards` walks `run_state.relics` in order (`run_effects.rs`). | Cards match. |
| L24 | LS00303 step 375 | A full belt: C# still shows the unclaimed potion rewards (`RunSession.RewardsDecision`). | Adapter tokens. | Matches. |
| L25 | LS00341 step 242, Sozu at a shop | C# lists the shop's potions while the belt has room. A purchase Sozu refuses is hidden for the visit (`AddShopEntries`, `_failed`). The engine hid the whole row. | Adapter: offer the rows and track refused purchases. | Matches. |
| L26 | LS00360 step 705, Calamity | An attack auto-played inside another attack's play (Arrow Stab, via Lost Lute) conjured once in Rust and twice in C#. `amountsForPlayedCards` is keyed by card, while Rust kept one armed flag. A missing Epic Retrieval changed the deck from then on. | Engine: Calamity's `counter` counts the attack plays begun and not yet finished (`hooks.rs`). | Cards match. `tests/cynilyn_card_power_fixes.rs::calamity_conjures_for_each_nested_attack_play` fails before the fix. |
| L27 | LS00360 step 391 | `catalog/aliases.txt` gives renamed keys their old IDs (Infested Prism `JAB_MOVE_2`, Tunneler `FROM_BELOW_MOVE`, Rocket moves, Extra Turn power). Observation only. | Adapter `vocab` loads the aliases. | Matches. |
| L28 | LS00503 step 451; LS00395 502; LS00519 444, Claws | The deck order of the Mauls differed: the upgraded one was 3rd in C# and 5th in Rust. That changes later shuffles. `CardCmd.Transform` reads each original's pile index after the earlier picks left, in pick order, then sorts on it stably. Rust appended in original deck order. | Engine: `RunState::transform_append_order` and `transform_specific_cards_in_select_order`, used by Claws' confirmation. | All three match. `runstate::tests::transform_append_order_follows_the_index_read_at_removal`. |
| L29 | (from L28's analysis) pick-N transforms such as Trial's | C# transforms the selected list one card at a time in pick order. Rust sorted the picks by deck position first. | Engine: `do_deferred_deck_pick` transforms in pick order. | No seed has picked out of deck order yet. |
| L30 | LS00608 step 72, Phantasmal Gardener | Foolish Shot with Explosive Arrows: C# 27 → 6 HP with 1 block. Rust killed the gardener. `ArrowCmd.ImpaleTarget` finishes the attack command, and with it Skittish's `AfterAttack` block, before `AfterArrowImpaled` deals the explosive damage. | Engine: `fool::shoot_arrow_at_target_with` grants the latched Skittish block before `impale`. | Matches. `tests/cards_fool.rs::skittish_blocks_explosive_arrows_after_the_shot` fails before the fix. |
| L31 | LS00550 step 583, Dolly's Mirror | C# selects a deck card (`FromDeckGeneric`) under the relic's own prompt. The engine offers copies, which the adapter encoded as offered cards. | Adapter: the "Mirror" select maps the copies onto deck records. | Matches. |
| L32 | LS00659 step 444, Pandora's Box | Strikes carrying Tezcatara's Ember (Eternal) stay in C# (`IsBasicStrikeOrDefend && IsRemovable`). Rust transformed them. | Engine `listener_pandoras_box`. | Deck matches. `relics::shop_event::tests::listener_pandoras_box_keeps_an_eternal_strike` fails before the fix. |
| L33 | LS00634 step 454, Driftwood with Lasting Candy | After the re-roll C# offers 4 cards, the 4th Lasting Candy's Power. The re-roll used the Prayer Wheel roll without `IsFromCombat`. | Engine: new `ContentCallbacks::reroll_combat_card_reward`, which uses the room reward's options. | The re-rolled cards match C#, the first recorded check of L05's re-roll. |
| L34 | LS00762 step 171, Pael's Wing | The sacrifice is ALT:SACRIFICE; the adapter encoded it as a second Skip. | Adapter. | Matches. |
| L35 | LS00385 step 882; LS00689 481; LS00741 239 | Analysis only, no game effect. After the final boss C# also offers an out-of-combat potion on its reward screen; the adapter's ending shows only Leave. The Lovers: the same playable cards in a different order (Rust lists the generated Rage first). Brain Leech's Share Knowledge: C# previews the egg-relic upgrade on the offered cards. The picked card gets it in both engines. | — | The harness now logs a same-options order difference and continues. |
| L36 | LS00416 step 682 | Resolved by L38's Calamity part. Ki Whip (the turn's first Ki) made Lost Lute auto-play Strike and Arrow Stab. Arrow Stab's discard select opened while Rust also ran Ki Whip's Calamity, the next listener after Lost Lute, and conjured a Ki Hop into the hand (header[27] cs=1 rs=0). The earlier focused test looked at the wrong card. | Engine: see L38. | Step 682 matches after L38 (hand and counts). What remains is observation only: CARDMOD:COPY tokens shift the token indices. `tests/cards_fool.rs::lost_lute_select_is_answered_before_calamity_conjures` fails if Calamity is not deferred. |
| L37 | LS00848 step 221, Pael's Tooth (b10) | The stash keeps equal `Id.Entry` cards in selection-result order (`PaelsTooth.cs:83-88`, stable `OrderBy`). AlphaDefect's host returns the selection in pick order, so the enchanted Strike (picked 4th, offer slot 2) was stashed at a different slot than in Rust, which assumed offer order; the post-combat roll then returned a different Strike (Strike damage 11 vs 9 from step 314). | Engine, opt-in: `RunState::host_selections_in_pick_order` (set only by the adapter) sorts the picks by pick order before the entry sort. | After the fix, replaying `b10.jsonl LS00848 --at 316` shows no hand or deck differences; what remains is predicted-damage features and the relic's stash counter (observation only). `run_manager::tests::paels_tooth_stash_follows_pick_order_when_the_host_returns_it` fails without the sort. |
| L38 | LS00939 step 590 (b11), Lost Lute + Motif | Cho Firm (the turn's first Cho) made Lost Lute auto-play Ki Chant, which opens a top-card select. C# awaits the auto-play inside `LostLutePower.AfterCardPlayed` (`LostLutePower.cs:24-49`), so Motif's draw (the next power in the walk) runs after the select is answered. Rust kept walking: Motif drew a Maul into the hand, and the select offered that Maul from the hand (C# zone 4 draw, Rust zone 3 hand; header[27] cs=4 rs=3). | Engine: the after-card-played walk (`hooks.rs`) stops its Fool listeners once a Lost Lute auto-play surfaces a select and parks the rest in `FoolState::deferred_walks`. The choice resolver runs them, innermost first, after the auto-play finishes (`fool::run_deferred_walks`). Calamity is deferred too (`fool::walk_defers`, `hooks::calamity_after_card_played`); the walk's other kinds are not. | Step 590 matches after the fix (hand, draw pile and offer). What remains is observation only: Tinker Time's TINKER tokens on Mad Science and the k12 source-card token. `tests/cards_fool.rs::lost_lute_select_is_answered_before_motif_draws` fails without the fix. The Motif-only version left L36 unresolved; adding Calamity resolved it. |
| L39 | LS01090 step 439 (b12); LS01061 step 730 (b12) | LS01090: resolved by L46. Wah Cho Ki made Lost Lute auto-play a Strike with 2 cards left in the draw pile, and a Stratagem select from a reshuffle opened. Before that select Rust already had Vitriol in the hand (drawn from the reshuffled pile) and one fewer card play counted (header[27] cs=6 rs=5). Probably the collect / draw suspension (`pending_collect_resume` / `pending_draw_resume`) path, which L38's deferral does not cover. LS01061: the same class as L35, an out-of-combat potion (Entropic Brew) on the final reward screen; analysis only. | See L46. | LS01090 matches at step 439 after L46. |
| L40 | LS01160 step 417; LS01169 384; LS01184 367 (b13), Pael's Wing | Every card reward after the second sacrifice differed (all three options). `PaelsWing.OnSacrifice` obtains `RelicFactory.PullNextRelicForRewardFromFront`, which first rolls the rarity on `PlayerRng.Rewards` (`RollRarityForReward`). Rust pulled a Common without the roll, so the rewards stream stayed one float behind and the relic could differ. | Engine: `do_card_reward_sacrifice` rolls `roll_reward_relic_rarity` and pulls from that bucket. | All three seeds match at the reported step. `run_manager::tests::paels_wing_relic_rolls_its_rarity_on_the_rewards_stream` checks the single roll and the bucket. |
| L41 | LS01213 step 271 (b13), Driftwood + Colorful Philosophers | The re-roll of the event's Silent card reward: C# Acrobatics, Expertise, Leg Sweep (the reward's own `CardCreationOptions`: Silent pool, Uniform odds, one rarity). Rust re-rolled a non-combat Fool reward. | Engine: `CardReward::reroll_uniform` records `(pool, rarity, count)`. The reward screen keeps it, and `do_card_reward_reroll` re-rolls through the new `ContentCallbacks::reroll_uniform_card_reward` (`events::shared::reroll_uniform_card_reward`). | Matches at step 271. `events::shared::colorful_philosophers_tests::colorful_philosophers_reward_rerolls_from_its_own_pool`. |
| L42 | LS01393 step 362 (b15), Driftwood + Crystal Sphere | The second card reward on the screen came from Crystal Sphere, not from the combat. Its Driftwood re-roll: C# Bow Smack, Mourning Blow, Wah Sweep; Rust Harmonic Shield, Rain Shot, Wah Sweep. `CrystalSphereCardReward.ToReward` builds the reward with the owner's pool, Uniform odds, the item's rarity and the event Rng as `WithRngOverride`, and `CardReward.Reroll` re-populates with those options (`CardReward.cs`). Rust re-rolled a base-odds reward on the rewards stream. | Engine: L41's `CardReward::reroll_uniform` now carries flags (`REROLL_ALLOWS_POOL_MODIFICATIONS`, `REROLL_CRYSTAL_SPHERE_RNG`). `crystal_sphere::offer_rewards` sets them and keeps the event Rng in `RunState::crystal_sphere_reward_rng`, which a re-roll draws on. | Matches at step 362, and LS01213 (L41) still matches. `events::crystal_sphere::tests::card_reward_rerolls_on_the_event_rng_at_its_rarity`. |
| L43 | LS01541 step 840 (b17), Heirloom Hammer; LS01537 step 847 (b17) | LS01541: Heirloom Hammer's hand select (`VisualCardPool.IsColorless`) found The Moon in C# and copied it (7 vs 6 options). The Fool's tarot tokens are in v0.113.1's `TokenCardPool`, a colorless pool, but Rust's colorless lists stopped at v0.111.0's token pool. LS01537: the same class as L35, a potion on the final reward screen; analysis only. | Engine: `pool_order::V0113_COLORLESS_POOL_ADDITIONS` adds the 24 tarot tokens. Sloth is left out because its Rust id is not confirmed. | Step 840 matches. `cards::pool_order::tests::fool_tarot_tokens_are_colorless`. |
| L44 | LS01608 step 412 (b18), Fur Coat; LS01644 step 266; LS01640 step 821 (b18) | LS01608: after Nonupeipe's Fur Coat, C# map nodes carry the relic as a quest marker (`FurCoat.AddMarkedRooms` → `MapPoint.Quests`, token aux `RELIC.FUR_COAT`), so the map menu identities differed. The engine's marked coords already match. LS01644 (analysis only): the same order difference as L35. Rust lists a generated Rage first in the hand, and the policy's pick between two Defends became ambiguous for the harness. LS01640: L35's final-reward potion. | Adapter (`obs/run.rs` map nodes): Fur Coat's marked rooms (`ActMap::is_marked_by`) carry the relic's id. | LS01608 matches at step 412. |
| L45 | Pilot audit (no seed yet), nested Lost Lute | Cho Firm auto-plays Wah Touch, and Wah Touch's Lost Lute auto-plays Ki Chant. C# awaits Ki Chant's select inside Wah Touch's `AfterCardPlayed` before Wah Touch's relics. Rust's auto-play path (`dispatch_after_card_played_buses`, no `park_on_draw`) ran Wah Touch's relics first: Iron Club drew a card, which the select then offered from the hand. | Engine: an auto-played card's relic, card, other-creature, enchantment and `AfterCardPlayedLate` listeners join the parked walk (`fool::DeferredWalk::tail`, `combat_loop::run_deferred_after_played_tail`). Parked walks resume innermost first, by play sequence. | `tests/cards_fool.rs::nested_lost_lute_select_waits_for_the_auto_played_cards_relics` fails without the tail deferral. Re-running `LS01600`–`LS01695` gives 94/96: L44's LS01608 now matches, and the two analysis-only seeds remain. The first version left the auto-played card's result-pile move (Play → discard) ahead of the select, so a reshuffle during the select took it. Now the rest of the auto-play's tail parks as `TailResume::AfterPlayedWalk(seq)`: the walk, the relics and the rest, then the replays and the result-pile move. `nested_lost_lute_keeps_the_waiting_auto_play_on_play` fails without it. |
| L46 | LS01090 step 439 (b12), Lost Lute + Stratagem | Wah Cho Ki drew Cho Firm. Lost Lute collected the last draw card (Strike), and the next collect reshuffled into Stratagem's pick inside `AutoPlayFromDrawPile`, which C# awaits. Rust parks that collect as `pending_collect_resume`, which L38's check (`pending_autoplay_resume` only) missed, so Motif drew Vitriol from the new pile before the pick (header[27] hand space cs=6 rs=5). | Engine: `fool::walk_suspended` also counts a parked collect. The hand play's relic park checks it too. After `resume_collect` finishes, the resolver runs the parked walks. | Step 439 matches. What remains is observation only: header[32], where the adapter does not count Mythic Form's pre-draw tarot, and the k12 selection-source token. `tests/cards_fool.rs::lost_lute_reshuffle_pick_is_answered_before_motif_draws` fails without it. The fresh seeds `LS01696`–`LS01791` reached terminal on 96/96 (42 wins). |
| L47 | LS01982 step 452 (b20, temperature 1.6), Dual Wield | C# `FromHand` over the Attack and Power cards offered Rhythm Strike and Mythic Form. Rust cloned the leftmost candidate without a screen (a Python-port simplification) and ignored the upgrade's second copy (`CardsVar(1)` +1). | Engine: `play_dual_wield` takes a single candidate without a screen and opens `AddGeneratedToHand` for two or more. The new `PostChoiceEffect::CloneCopies(n)` clones the pick n times. A scan of every C# card whose `OnPlay` calls `CardSelectCmd` against the Rust ports found no other card missing its select. Potions use the shared helpers. | Step 452 matches. `cards_fool.rs::dual_wield_upgraded_clones_twice_and_picks_between_candidates`; the colorless test now checks the pick (it pinned the leftmost behaviour). |
| L48 | LS02186 step 642 (b22, found by the new state check), Stretch + Lost Lute | Cho Ki with Stretch 17 and Lost Lute: C# block +71, and Stretch is gone; Rust block +54, and Stretch 17 is left. `StretchPower.AfterCardPlayed` spends the latched card's Stretch at its place in the power walk. With Stretch applied before Lost Lute, the auto-played block card then takes and spends the Stretch. Rust released the latch after the whole walk, so the auto-played card got no bonus. | Engine: Stretch joins the ordered after-card-played walk (`AFTER_CARD_PLAYED_ORDERED_ENEMY_HIT_KINDS`, `release_stretch` at its place). A Lost Lute deferral holds it too (`DeferredWalk::card`). The lanes now only clear a latch whose power is gone. | Steps 642–646 match (block 75 → 17 → 22). `cards_fool.rs::stretch_releases_in_power_order_before_a_later_lost_lute` covers both power orders and fails with the old release point. |
| L49 | Analysis only (b20–b23) | Not outcome-affecting. (1) Draw-pile cards whose position the player knows: C# zones 16–18 (`Observation.DrawTop`, tracked by patches on every `CardPile` operation); the adapter always uses zone 4. This also changes candidate identities, so LS02346 stopped at a menu difference. (2) The adapter emits no per-card sub-tokens: `CARDMOD:*`, `TINKER:*`, or a disabled one-shot enchantment (Swift after its draw, LS01982). The engine tracks the state; the adapter does not encode it. (3) A multi-pick event (Room Full of Cheese, LS02184): Rust adds the first pick to the deck, and its gold, before the second pick; the states match once both picks are in. (4) The Future of Potions (LS02250): C# shares one potion token between options that name the same potion. (5) LS02308 (egg preview) and LS02328 (final-reward potion) are the L35 classes. | — | The harness's new state check found these. Only (1) can stop a seed. |

Fresh-seed checks, each on new seeds with the fixes landed so far, counting seeds that reached terminal without a menu difference: `LS00384`–`LS00543` 155/160 (86 wins); `LS00544`–`LS00735` 187/192 (100 wins); `LS00736`–`LS00927` 187/192 (93 wins), before L37; `LS00928`–`LS01023` 93/96 (51 wins), before L37 and L38 (first differences: L38 LS00939; L35 egg preview LS00945 and LS01020); `LS01024`–`LS01119` 94/96 (46 wins), with L37 and L38's Motif part (first differences: L39); `LS01120`–`LS01215` 92/96 (52 wins), with L37 and all of L38 (first differences: L40, L41). `LS01216`–`LS01311` 96/96 (51 wins), with L37–L41. `LS01312`–`LS01407` 95/96 (45 wins), same build (first difference: L42). `LS01408`–`LS01503` 96/96 (50 wins), with L37–L42. `LS01504`–`LS01599` 94/96 (52 wins), same build (first differences: L43). `LS01600`–`LS01695` 93/96 (43 wins), with L43 (first differences: L44). `LS01696`–`LS01791` 96/96 (42 wins), with L44–L46. At temperature 1.6 for more varied play: `LS01792`–`LS01983` 191/192 (64 wins; first difference L47) and `LS01984`–`LS02175` 192/192 (72 wins). With L47–L48 at temperature 1: `LS02224`–`LS02415` 189/192 (96 wins; the three stops are L49 (1) and the L35 classes).

### Async-suspension audit (pilot, 2026-11-25)

C# hook methods in `Models.*` that can open a player choice mid-combat (excluding `OnPlay` and the out-of-combat `AfterObtained` deck selects), from a scan of the v0.113.1 decompilation:

- `AfterCardPlayed`: Lost Lute and Imitation Learning auto-play. Motif, Game Piece and Iron Club draw, which can reshuffle into Stratagem.
- Turn start (`AfterPlayerTurnStart`): Entropy, Tools of the Trade, Tyranny, Choices Paradox, Gambling Chip, Toasty Mittens.
- `BeforeHandDraw`: Foregone Conclusion, Toolbox, Knowledge Demon Dominion.
- Auto phases: Bombardment, Howl from Beyond, I Am Invincible, Imbued, Mayhem, Simpleton, Stampede, History Course, Whispering Earring.
- `AfterCardDrawn`: Hellraiser, Iteration, Pagestorm.
- `AfterShuffle`: Stratagem.
- Other draws: Dark Embrace, Vicious, Centennial Puzzle, Gremlin Horn, Unceasing Top.

C# builds the listener list once per dispatch (`CombatState.IterateHookListeners`): each creature's powers, then that player's relics, then the cards in the piles, then the next creature. It awaits each listener, then runs a second pass for `AfterCardPlayedLate`.

The pilot covered `AfterCardPlayed`:

- A hand play already parks its relic walk (`TailResume::AfterPlayedRelic`).
- L38 added the parked power walk.
- L45 added the auto-play tail.

Follow-ups:

- The result-pile move is now in place (L45).
- The collect path is now in place (L46).
- Still open: the order of the unordered player-power lanes (Rage, Afterimage, Devour Life, …) around a surfaced select. These are mostly block and energy, so the order rarely shows.

Turn-start selects (Entropy, Tyranny, Tools of the Trade, Gambling Chip, Toasty Mittens) were probed with the adapter's flags (`interactive_turn_start_picks`, `defer_side_turn_start_on_pick`). Each pair opened both screens in C#'s order, powers before relics, and no bug was found. The AlphaDefect host surfaces every `ICardSelector` call as a decision (`AgentCardSelector`), so these flags must stay on in the adapter. The `BeforeHandDraw`, auto-phase and `AfterCardDrawn` groups are not audited yet.

Since b22, `lockstep.py` also records outcome-relevant state differences per frame (`state_diffs`, `nstate`). It compares HP, max HP and gold, the card, relic and potion multiset per zone, and each creature's HP and block. A seed whose menus stay the same can still be flagged, as LS02186 was (L48).


Not fixed, observation features only (the policy input differs, the menus do not): end-turn projections on creature features 16–19 and candidate features 10–11, map-node odds on route summaries, relic counters out of combat (Pollinous Core, Sword of Stone, Ornamental Fan), Toy Box's wax flags, C#'s `CARDMOD:COPY` records on generated cards, and a transient block difference while a nested select is pending (Song Path after Lost Lute, LS00360 step 705; the block matches once the pick resolves).

```bash
cd parity-local   # results directory; scripts live in the engine-benchmark directory
B=../fool-cloud/alphadefect-rv1/engine-benchmark
export CARGO_TARGET_DIR=$PWD/../spire-mentor/sts2-rs/target
cargo +1.99.1 build --offline --release --manifest-path ../fool-cloud/alphadefect-rv1/rust-adapter/Cargo.toml
# C# host: dotnet build -c Release in AlphaDefect-Public/engine/Sts2Headless against ~/.local/share/sls2/game/v0.113.1
../.venv-fool-cuda/bin/python $B/lockstep.py --start 0 --count 192 --pairs 14 --temp 1 --out run.jsonl
python3 $B/summarize_lockstep.py run.jsonl
../.venv-fool-cuda/bin/python $B/replay_lockstep.py run.jsonl LS00089 --at 189 --prev 3   # decoded frames and differences
```

## Game v0.114.0 port (2026-11-25)

The C# host moved to game v0.114.0 (`AlphaDefect-Public/engine/game_version.txt`; its observation changes are in `Engine/Obs/{Gains26,Gains29,Characters/Fool}.cs`). The engine now has `GameVersion::V0_114_0`. Every v0.114.0 behaviour branches on `>= V0_114_0`, so v0.113.0 runs are unchanged. The port follows a file diff of `sts2-wiki/decompiled/v0.113.1` against `v0.114.0`.

- **Content.**
  - New cards: Optimism and TwinShot (`CardId::V0114_ONLY`). TwinShot takes RapidShot's `FoolCardPool` slot, and Optimism goes after Nock (`FOOL_POOL_V0114`, 91 cards).
  - Spec and upgrade overlay: `cards/v0111.rs` `v0114_spec`, `v0114_upgrade_delta`, `v0114_pods`.
  - Handler values for every changed Fool card. Each cites `v0.114.0/MegaCrit.Sts2.Core.Models.Cards/<File>.cs`.
  - Reworked effects: ArrowStab (Aim), Recall (dislodge only), TrickShot (draw), TheShot (flat damage), Florescence (transform a hand card into TheShot, new `ChoiceKind::TransformInHandToTheShot`), Growth (block, then a Sadness becomes a clone), PunchOfJoy (`Cards` transforms), WahKi (discard pick to draw top), TheSun (2 Soot at random draw positions), TheFool (no fallback to unplayable cards), TheHierophant (no discount), BlotOutTheSky (always `FoolCardPool`), MyShinies.
- **Powers and commands.**
  - `MelodyCmd.PlayedXThisTurn` reads `CardPlaysStarted`.
  - TunePower upgrades random hand cards on the turn's first Ki play; there is no FreeCard any more.
  - KiVerse ignores Ki cards.
  - Stretch gives its amount latched at card start.
  - Quietus no longer destroys arrows.
  - HeavyShot's Aim multiplier is 3 (+1).
  - MythicForm no longer upgrades its tarots.
  - HardToKill caps HP loss after block (`ModifyHpLostBeforeOstyLate`); before, it capped the damage.
  - Unmovable counts distinct earlier card plays (`DistinctBy(CardPlay)`).
  - The Clone rest option comes from a Clone-enchanted deck card, no longer from Pael's Growth.
  - Wuppy's summon sets HP without the `CreatureCmd` death rider.
- **Adapter.**
  - Runs on v0.114.0.
  - `tables.json` cards, moves and follow tables come from `Sts2Headless obs-tables` on v0.114.0. That export is also how RepeatShot (15/20 to 13/16) was caught: every v0.114 card POD was compared against it.
  - `combat.rs` card gains mirror the `Gains26.cs` changes: Florescence, Vitriol, Optimism, TrickShot, ArrowStab.
- **Tests.** `sts2-content/tests/v0114_fool.rs` (17 tests).

| ID | Seed and first difference | C# / Rust | Fix target | Check |
|---|---|---|---|---|
| V01 | LS02434 step 19 (and 21 more b24 stops, all `CARD_SELECT` over generated cards) | Discovery options: C# Archery, Uproot, Vitriol; Rust PunchOfJoy, WahKi, Growth. v0.114.0 `MythicForm.cs` dropped `CanBeGeneratedInCombat => false`, so the Fool combat-generation pool has one more card, and every shuffle over it differs. | Engine: `colorless/helpers.rs` `combat_generatable_pool_in` puts MythicForm and Optimism into the v0.114 Fool pool at their `FoolCardPool` slots. | `LS02416`–`LS02463`: 24/48 terminal before, 46/48 after. |
| V02 | LS02446 step 156, Gremlin Merc vs Thorns | Gold: C# 201, Rust 221. Thorns killed the Merc during its attack. v0.114.0 keeps a creature's powers until its move ends (`CreatureCmd.Kill` skips `RemoveAllPowersAfterDeath` while `IsPerformingMove`/`IsAttacking`; `MonsterModel.PerformMove` strips them after), so the dead Merc's `Steal()` still finds Thievery. | Engine: `act1_underdocks.rs` `thievery_steal` skips its dead-owner return from v0.114.0. | Same 48 seeds: 48/48 terminal. |
| V03 | LS02421 step 742, TestSubject | A Wound in the C# hand only, and MULTI_CLAW hit count C# 4 vs Rust 3. The first port stripped PainfulStabs from a dead TestSubject in v0.114 (C# removed the power's survive-death override). Rust keeps `ExtraMultiClawCount` on that power's counter, and C# keeps adding the Wounds. | Engine: reverted; PainfulStabs survives on every build (`damage.rs` `strip_powers_on_adaptable_death`). | Same 48 seeds: 48/48 terminal. |
| V04 | LS02475 step 512, The Future of Potions | A REROLL of the event's card reward. C# rolls the same options again: Recall, ChoFirm, KiChant, all Common Skills, all upgraded. Rust rolled a normal combat reward: DeepStretch, HiddenRoots, BowSmack, mostly un-upgraded. The reward had no reroll spec. This predates v0.114. | Engine: `act2_hive_wave_b.rs` `future_of_potions_reward` is shared by the trade and the reroll. The reward carries `reroll_uniform` with the card type and the upgrade (`REROLL_TYPED_UPGRADED_SHIFT`). | `the_future_of_potions_trade_eats_the_potion_for_upgraded_matched_cards` now rerolls. `LS02464`–`LS02559` rerun: LS02475 reaches terminal. |
| V05 | LS02515 step 504, Lord's Parasol + Sozu | On shop entry C# ends `PurchaseEverything` with the forced card removal (`CARD_SELECT`, 30 options). Rust queued the removal too. But the adapter's Sozu shim (which lists potion buys a procure veto will refuse) re-added the three potion buys during the forced removal, so the decision read as `SHOP` with 33 options. | Adapter: `main.rs` applies the Sozu potion shim only while `LeaveShop` is offered. Engine test `lords_parasol_with_sozu_still_forces_the_removal`. | LS02515 now passes step 504. |

Analysis only (not outcome-affecting in the Fool lockstep, or not reachable there):
1. `CreatureCmd.Damage` now computes the damage results (dry run) before `BeforeDamageReceived` (Thorns), applies them after it, and orders the results original → block redirect → pre-block redirect → unblocked redirect. It differs only with Osty or Wuppy redirects.
2. A dead attacker's powers outlive its `AttackCommand` (`IsAttacking`). The engine keeps corpse powers anyway; V02 was the one explicit early return.
3. Timber's on-kill hit now shares one `AttackContext` with the first hit: one BeforeAttack/AfterAttack, so Vigor reaches both hits.
4. HappyFlower and FakeHappyFlower grant at `AfterPlayerTurnStartEarly`; they count turns at `BeforeSideTurnStart`. The energy total is the same.
5. `ImpaledPower` ticks on the card owner, not the damage dealer (Osty).
6. `EnsemblePower` ticks only on `IsLastInSeries` (co-op).
7. `CardCmd.Downgrade` removes one level (Reflections, Welcome to Wongos; matters only for multi-upgrade cards).
8. Dread applies its dominion at `BeforeActEntered`.
9. Damage previews go through `GetDamageResultsPreview`.
10. The workbench reads the v0.113.0 data bundle for v0.114.0, so the new cards have no localized names there.

Fresh seeds on v0.114.0 after V01–V03: `LS02464`–`LS02559` 91/96 (15 wins). With V04: 92/96. The four remaining stops are LS02479, LS02496 and LS02513, the L49 (1) DrawTop zone class, and LS02515 (V05). The other state differences are Room Full of Cheese mid-selection (L49 (3), LS02461, LS02534) and selection previews (LS02424).

## Observation accuracy pass (2026-11-25)

The model trains on the C# frames, so every field the adapter encodes differently is a training-input error, even when the game state matches. `lockstep.py` now aggregates per seed a signature for every differing frame (`sigs`: header index, token feature column by token name, inserted or deleted tokens, candidate feature column; `LOCKSTEP_FULL_SIGS=1` keeps card, relic and move names). On `LS02560`–`LS02571` (12 seeds, 6172 frames, all terminal), 85.5% of frames differed somewhere.

| Fix | Where | Effect |
|---|---|---|
| Known draw-pile top (C# zones 16–18, `Observation.DrawTop`) | Adapter: the prefix of the engine's `pinned_top` that matches the draw pile is emitted as zones 16–18. Engine: a random draw-pile insert clears `pinned_top` (exact mode only; C# forgets the known top on a `Random` add, and the player cannot know it either). Ki Chant's re-add after its shuffle no longer pins: C# adds those cards from a lazy sequence, which the C# tracker does not record. | LS02346, LS02479, LS02496, LS02515 reach terminal (the L49 (1) stops). |
| TestSubject MULTI_CLAW preview | Adapter `emit_move`: every MULTI_CLAW token shows `Base + ExtraMultiClawCount` (the engine keeps the extra on the PainfulStabs counter). The game state was already right. | LS02421 move tokens match. |
| Card features 7–8 | Adapter `card_feats`: the C# rule from format 12 on. `Calculated*` vars come first, with the preview value in hand. `CalculationBase` and `CalculationExtra` take no slot. Then the other vars. | RhythmStrike, SteadyCadence, MelodicShot, WahSymphony, TheTower. |
| Calculated values of Fool cards | Engine `cards/fool/preview.rs`, registered in `preview_of`: RhythmStrike, MelodicShot, SteadyCadence, HarmonicShield, TheTower, WahSymphony, Anguish (raw `Calculate`; the table's `ValueKind` folds in the hooks). Used by hand previews and by the adapter's out-of-hand 16–17 (C# F113). | Hand and out-of-hand damage, block and hit counts. |
| Out-of-hand enchantment bonus on 16–17 | Adapter (C# format 15): damage additive and multiplier, block additive. | Nimble or Sharp cards in the draw and discard piles. |
| Card sub-tokens | Adapter `card_subtokens`: affliction (on the card, or the power-modelled Hexed, Ringing, Entangled, Galvanized), disabled one-shot enchantment (new engine helper `enchantment_hooks::enchantment_disabled`), `CARDMOD:COPY` (combat-generated card whose id is in the deck), `CARDMOD:RETURN_NEXT_TURN`, `CARDMOD:REPLAY`, `TINKER:TYPE.*`/`TINKER:RIDER.*`. Mad Science's damage and block are zeroed by its type, and its 7–8 carry the rider values. | The L49 (2) gap. |
| Power features 4–5 | Adapter: the first two `DynamicVars` for powers whose values are fixed (catalog: Weak 0.75, Plating 1, …) and Thievery's stolen gold. | `WEAK_POWER[4]` (1075 frames). |
| Relic features 4–5 | Adapter `relics::status`: Active ("fires next", counter-mod relics, Pollinous Core, Pael's Flesh from turn 3) and Disabled (Ember Tea, Lizard Tail used up). Displays for Pollinous Core, Iron Club and Pael's Flesh; Ember Tea always shows its counter. | |

Same seeds after these: 73.1% of frames differ. The end-of-turn preview (player 16–19, combat stat 12–13, candidates 10–11) is the next largest group and is being ported from `EndTurn.cs`.

Second round (same seeds; runs `b26m`…`b26t` in `parity-local/`):

| Fix | Where | Effect |
|---|---|---|
| End-of-turn preview | Adapter: player end-of-turn row, combat stats 12/13/19 and candidates 10–11 ported from `EndTurn.cs`. | 73.1% → 64.2% |
| Header 32 (cards kept for next turn) | Adapter `main.rs`: kept (non-ethereal, retained or no flush; turn-end-in-hand cards excluded), Hatchet/Bolas/Bounce returning, and the pre-draw powers, capped at the hand limit (C# `Header.cs`). | |
| Gold glow, prompt source, `deck_ids` | Adapter: Ki Rest, Cho Limbs, Wah Blast, Coda and Epic Retrieval glow rules; Arrow Stab only before v0.114.0; generic prompts name their source; `run_info` now carries the deck, so `CARDMOD:COPY` fires. | |
| Relic display and status | Adapter: Pael's Flesh, Sword of Stone, Pael's Legion displays; used-this-combat (Permafrost, Vambrace); Pael's Flesh adds to the shown max energy from turn 3. | → 47.8% (`b26m`) |
| Monster move gains | Adapter `emit_move`: move features 14 (`StatusIntent` card count), 15–17 (self strength, ally strength, block) per C# `MoveGains` (`Creatures.cs`) for Aeonglass, Queen, TestSubject, KnowledgeDemon, TheInsatiable, Crusher, Rocket and the status-card movers. Ascension 9+ values; Soul Fysh's Beckon (runtime amount) stays 0. | → 39.4% (`b26n`) |
| Power features | Adapter: Withering Presence and Panache `CardsLeft` (display and var), Panache `alreadyApplied` (8), Toric Toughness block var, Surrounded facing and BackAttack "behind" (8), Encore (debuff; `PlaysRemaining`; plays in 8), Lullaby fired this turn (6), Skittish (6, 8), Reattach reviving (8). | |
| Surrounded order | Adapter `relic_power_order`: C# applies Surrounded in the Kaiser Crab's `AfterAddedToRoom`, after the relics' `AfterRoomEntered` powers; the engine creates it with the creature. | LS02565 step 370 |
| Room type 8, Pael's Flesh and Permafrost outside combat | Adapter: the act-opening map is C# `RoomType.Map` (8) and the Ancient an event room (`in_ancient_room`); Pael's Flesh shows the last combat's turn count (C# `PlayerCombatState` outlives the combat); Permafrost stays "used" until the next combat room (`AfterRoomEntered`), while the engine resets it at combat end. | |
| `?` node odds | Engine `RunManager::unknown_room_candidates` (no RNG draw) plus `RunState::unknown_room_types`, split out of `resolve_unknown_room`; adapter computes the C# `UnknownRoomProbs` 16–18 for travelable `?` nodes. | `MAPNODE:Unknown[16–18]` |
| Header 21 after an event fight | Adapter: C# history records the event encounter (Dense Vegetation etc., all `RoomType.Monster`) as the act's last monster room. | LS02562 step 24 |
| Header 31 (next hand draw) | Adapter: turn-limited draw relics (Bag of Preparation, Ring of the Snake, …) are evaluated at the next round. | LS02566 step 102 |
| Relic Active | Meat on the Bone (HP at or under the threshold in combat), Venerable Tea Set (rest-site latch); outside combat the run encoder now writes Active too. | |
| Unclaimed special card reward | Adapter: the card-reward screen lists an unclaimed `SpecialCardReward` (C# `RewardsFlow.Unclaimed`). | header 2 (229 frames) |
| Potion gains | Adapter: candidate 12/13 for Energy Potion and Swift Potion (C# `CandGains`). | |
| Relic rider block | Adapter `relic_rider_block`: Ornamental Fan, Tuning Fork, Permafrost, Intimidating Helmet block in candidate 8 (C# `RelicRiders`). The damage riders (Kusarigama, Letter Opener) are not ported. | |
| `TINKER` sub-tokens outside combat | Adapter: deck Mad Science cards carry their type and rider tokens. | |

Same seeds now: 18.7% of frames differ (`b26t`), with no state diffs.

Game-state fixes in this round:

- **Room Full of Cheese / Sea Glass grid (both builds).** C# `EventModel.SelectCardsToAddToDeckFromGrid` adds the selected cards to the deck only after the grid closes. The engine added each pick at once, so the deck between picks already held the first card (LS02561 step 29, LS02565 step 52, LS02567 step 359, LS02570 step 256: `rs_only CARD.KI_WHIP`/`WAH_TOUCH` in the deck). `PendingCardGrant.picked` now holds the picks; the deck-add hooks run in pick order when the grid closes. Test: `run_manager.rs` grant test asserts the deck is unchanged after the first of two picks. The adapter shows the picks as selected cards with C#'s min/max.
- **Happy Flower (v0.114.0).** The energy now comes in the early turn-start pass (`happy_flowers_turn_start_early_v0114`), before the post-autoplay cluster. Test: `v0114_fool.rs` `happy_flower_grants_in_the_early_turn_start_pass_from_v0114`.
- **Transform stamp.** `CombatState::transform_card` marks the new card as generated in combat (it counts toward the generated-card checks such as `CARDMOD:COPY`).
- **HardToKill preview (v0.114.0).** A targeted damage preview applies the HP-loss cap when it changes the value.

Third round (`b26u`…`b26x`):

| Fix | Where | Effect |
|---|---|---|
| Self-hit damage log (game-state log, both builds) | Engine `hooks.rs` `apply_dealhploss`: the player branch (Disintegration, Constrict, Poison and other self `CreatureCmd.Damage`) now records a `DamageReceived` event-log row, as C# records a `DamageReceivedEntry` for every damage command. Test: `reflective_player_damage_records_a_damage_received_row`. | Combat stats 7–8 (HP lost this combat / last round) on LS02562, LS02570, LS02571 |
| Test Subject forms | Adapter: C# `AddForms` record (form index, forms left, their HP, total HP left), form read from max HP. | `k15` enemy-zone token |
| Orbs | Adapter: orb 3 (passive triggers, +1 front with Gold-Plated Cables), combat stats 15–18 (slots full, evoke pushed out, Loop on the front orb). | |
| Play count | Adapter `play_count`: replays, enchantment plays and the powers' `ModifyCardPlayCount` (Ki Verse, Duplication) multiply candidate damage, kills and block. | Ki Verse turns |
| Fool riders | Adapter: Violent Chord (first Wah card of the turn hits every enemy), Song Path and Lullaby block in candidate 8; Mad Science's non-Skill forms give no candidate block. | |
| Candidate 13 | Withering Presence's Wither card when the countdown runs out within this play. | |
| Header 32 | Enemy moves that put cards in the hand (Myte Toxic 2, Mecha Knight Flamethrower 4, C# `HandAdds`). | |
| Wah Ki prompt | A put-back pick from the discard pile is a pile select (C# `FromCombatPile`), not a hand select. | `WAH_KI[12–13]` |
| Hex | Hand cards are Ethereal while Hex is up (`HexPower.TryModifyKeywordsInCombat`). | |
| Relic and power status | Pollinous Core and Happy Flower Active only in combat; Iron Club Active outside combat too; Ripple Basin Active until an attack is played; Hardened Shell display and damage taken (8); a used-up Ember Tea grants no Strength (Surrounded order). | |

Same seeds now: 8.7% of frames differ (`b26x`), no state diffs.

Remaining: candidate 5–6 for Mad Science and Ki Chant, Aeonglass round 7 HP-lost count (LS02565: Rust logs 7 more than C#; Wither hits 3 and 9 plus Ebb 35), enemy end-of-turn row 18, a select prompt during the enemy turn counting the player's turn stats (LS02571 step 404), Chains of Binding and Illusion internal data, Harmonic Shield's out-of-hand block, Tinker Time event preview cards.

Fourth round (two-hour loop; original set `LS02560`–`LS02571` plus fresh sets `LS02572`–`LS02595` and `LS02596`–`LS02619`):

| Set | Before | After |
|---|---|---|
| `LS02560`–`LS02571` (12 seeds) | 8.7% (`b26x`) | 3.6% (`d1`) |
| `LS02572`–`LS02595` (24 seeds, fresh) | 28.1% (`b27a`) | 3.3% (`d2`) |
| `LS02596`–`LS02619` (24 seeds, fresh) | 23.9% (`b28a`) | 4.0% (`d3`) |

No state diffs in any set.

Game-state fixes:

- **Queen BURN_BRIGHT_FOR_ME and The Obscura SAIL buffed player-side monsters.** C# `GetTeammatesOf` / `GetCreaturesOnSide(Enemy)` is the caster's side; the engine buffed every living Monster, including Pael's Legion (LS02604 step 694: `rs_only POWER.STRENGTH_POWER` on the ally). Both now filter on the enemy side. Tests: `queen_burn_bright_skips_player_side_monsters`, `obscura_sail_skips_player_side_monsters`.
- **Letter Opener and Ornamental Fan kept their per-turn count after combat.** C# `AfterCombatEnd` only clears `IsActivating`; the engine (from the Python port) zeroed the counter, so the screens after a fight showed 0. The turn-start resets are unchanged. Tests renamed to `*_keeps_its_count_after_combat_end`.
- **Event-log rows carry the player turn number.** C# `HappenedThisTurn` also compares `PlayerCombatState.TurnNumber`, so an extra turn inside one round is a new turn; `EventLogRow.turn` is stamped by `event_log::record`.
- **Stretch `amountWhenCardStarted`.** `FoolState.stretch_last_start` keeps the amount the last block card started with (C# never clears it; a spent-out Stretch resets it). Observation only; not on the wire.

Observation fixes (adapter):

| Fix | Where |
|---|---|
| Per-run globals reset | `obs::reset_run_globals` on `reset`: the lockstep adapter serves many runs in one process, and the last-event-fight, last-turn, Permafrost and Ember Tea globals leaked from one seed to the next (header 21). |
| Wax relics | Relic 3 (wax) and 7 (melt order) for Toy Box relics; melted relics Disabled. |
| Relic display and status | Toy Box, Fake Happy Flower, Maw Bank, Lava Rock, Centennial Puzzle, Music Box (used this turn), Pocketwatch, Pendulum, Throwing Axe, Fake Venerable Tea Set, Regal Pillow (rest-site decisions), Silver Crucible (packed counter: uses and treasure rooms), Winged Boots, Tea of Discourtesy, Unsettling Lamp, Stone Calendar. |
| Power features | Automation, Tender, Sloth, Adaptable and Illusion reviving, Ennui, Chains of Binding, Hardened Shell, Stretch, Doom 12–13 (C# `DoomInfo`). |
| Auto-plays | C# `AutoPlays`/`AutoPlayEffect` for Cho Chorus, The Fool, The Devil: their damage, block, energy and cards in candidates 4–8, 12–13. |
| Play count | Throwing Axe adds a play; Shoot cards only fire while arrows last; Stretch adds to the first play's block only (C# `CardBlockTotal`); the reach knapsack multiplies by play count. |
| X-cost hits | C# `XHits`: Volley, Skewer, Eradicate, Whirlwind, Repeat Shot, Stardust, Heavenly Drill; Mad Science's Violence rider hits. |
| HP-loss caps in previews | Every targeted preview (Calculated damage too) and the damage potions go through `ModifyHpLost` (Hard to Kill); The Boot's minimum 5 on powered attacks. |
| Riders | Serpent Form, Outbreak (C# `SilentPreview`), Violent Chord kills on other enemies. |
| Reach knapsack | Arrow dimension, Chains of Binding (one Bound card). |
| Prompts | Entropy and Toasty Mittens / Tyranny sources; potion choose-a-card screens have no own prompt; option cards carry their afflictions. |
| Rooms | An event fight's reward and map screens are a combat room (C#), tracked by the floor where the fight was seen. |
| Soul Fysh | Beckon puts 2 cards (3 in Dread). |

Later in the same loop (final runs `n1`–`n5`, all terminal, no state diffs; Toric Toughness's block var now carries the unfloored value too):

| Set | Final |
|---|---|
| `LS02560`–`LS02571` | 2.3% (`n1`) |
| `LS02572`–`LS02595` | 2.3% (`n2`) |
| `LS02596`–`LS02619` | 3.4% (`n3`) |
| `LS02620`–`LS02643` (fresh, 19.9% at first run) | 2.9% (`n4`) |
| `LS02644`–`LS02667` (fresh) | 4.1% (`n5`) |

- **HP lost this combat (combat stats 6–8).** Settled with a temporary C# history print (reverted): C# `DamageResult.UnblockedDamage` is `LoseHpInternal`'s `hpLost`, clamped to the HP the target had (overkill is `OverkillDamage`). The engine's log row keeps the unclamped value (the workbench golden fixtures pin it), so the adapter now takes `hp_before - hp_after`. A revived player (28 HP, hit for 35) counted 35 instead of 28.
- **Event log armed from combat start.** `event_log::arm_new_combats` (engine) arms every new combat's log before its first event; the adapter used to arm it after the first decision, so turn-1 start events (Royal Poison's self-hit, the opening draw) were missing.
- Slippery Bridge pool: engine `slippery_bridge_peek_card` peeks the card C# `GenerateInitialOptions` has already rolled (a copy of the event stream, nothing consumed); the adapter emits `CARDMOD:BRIDGE_POOL`.
- Lost Lute auto-plays from the known draw-pile top (C# `KnownTop`: the known prefix, or the whole pile when every card is the same); draw-pile auto-plays use the printed block; a targeted card's auto-play damage counts on the target only; cards an auto-play takes out of the hand (The Devil's exhaust, Cho Chorus) lose their turn-end self-damage in candidate 10.
- Knowledge Demon's curse choice happens on the enemy turn: the player's this-turn stats, `CARDMOD:RETURN_NEXT_TURN` and header 32's returning cards are zero there.
- Dismantle hits once unless the target is Vulnerable; Spite once unless HP was lost this turn; Mad Science Sapping's Weak lowers the target's attack in candidate 10; Outbreak's ticks go through the damage cap (Intangible); Conductor's Baton used this turn; Eternal from an enchantment (Tezcatara's Ember, card 19); melted wax relics are never Active.

Remaining: Plating decrement timing relative to a turn-start select (LS02594), event-level DynamicVars on event options (C# 8–11, 16–19), The Tinker Time preview cards, header 32 edge cases, Regal Pillow after Smith.

Earlier remaining list: candidate 6/8/10/11 for Wah Cho and Mad Science previews, the enemy-zone combat-stat token (`k15` zone 2), Wah Ki's select-prompt flags 12–13, a Strength order case (LS02560 step 412), Pollinous Core and Ripple Basin Active, header 32 edge cases.

Game-state fix found on the way (v0.114.0): `PaperCutsPower` on an attacker killed by Thorns mid-attack still fires, because v0.114.0 keeps the dying attacker's powers until its `AttackCommand` ends (`hooks.rs`, after-damage-given lane).

Timber (game state, both builds): the engine latches Vigor and Gigantification for the whole card play. v0.113.0 `Timber.cs` makes the on-kill hit a second `AttackCommand`, whose first command's `AfterAttack` has already spent Vigor, so that build now ends the first command before the on-kill hit. v0.114.0 runs both hits in one `AttackContext` (Vigor reaches both), which the whole-play latch already models. Test: `v0114_fool.rs` `timber_on_kill_hit_keeps_vigor_in_one_attack_context`.

Test harness: `sts2-cli` `scripted_replay` ignores `BrokenPipe` when the `random` agent exits before reading its script (the intermittent `random_seed42_30steps_nibbit` failure).

### Second loop (2026-11-25, 20:44–22:44)

Adapter-only observation fixes; no engine change and no state diffs on any run. The starting point was the `n` builds above plus a fresh set `LS02668`–`LS02691` (4.3% at its first run). Each item names the seed and step that exposed it, the C# value against the Rust value, and the fix. Every witness was rechecked with `replay_lockstep.py <run>.jsonl <seed> --at <step>`, and no DIFF remained.

- **Plating during turn-start picks** (LS02571 step 200 regression guard): the AlphaDefect host defers `AfterSideTurnStart`, so C# still shows the undecremented Plating while a turn-start pick (Toasty Mittens, Gambling Chip) is open. The adapter adds 1 to the player's Plating on such frames, only when no card or potion is the source of the pick (`obs/run.rs`).
- **Tinker Time option hover**: the option encodes a real Mad Science card with the option's type and rider.
- **Event-level DynamicVars on event options** (C# `Events.cs` `AddEventOption` 8–11, 16–19): `obs/event_vars.json` holds the canonical event vars exported from the C# host (temporary `obs-tables` export, reverted). Each value is overridden by a same-named Int var on any presented option (This or That's Gold). Slippery Bridge HpLoss is 3 + page, and the Vakuu ancient sets 8.
- **Map, relics and rooms**: Winged Boots off-map targets use the whole next row (C# `MapTravel.GetTravelablePointsFrom`). Regal Pillow covers the rest-site Smith select. Pantograph is Active one node before the boss. Rainbow Ring is Active once it has fired this turn. An event fight's floor is recorded only on the fight itself, not on the event resume.
- **Candidates**: All Is Well's Sadness block rider; Epic Retrieval's energy for each arrow it dislodges; in-hand enchantment block added after the multiplier (Defend 5 + Stretch 14, Frail, Nimble 3 gives 17). Generated choose-a-card prompts (AddGenerated*) have no card source. Header 32 `stay` drops Ethereal-this-combat cards and every card under Hex.
- **Harmonic Shield in hand** (LS02569 step 317, card 17: C# 4, Rust 11): C# `Cards.cs` overrides 16–17 with `CalculatedVar.Calculate(null)` whenever there is no damage preview (`pd < 0`), which includes a hand card with no damage. In-hand enchantment block is likewise added only in that case.
- **Toric Toughness power 4** (LS02582 step 506; LS02602 step 407: C# 20.25, Rust 20): C# keeps the unfloored block from the play, which includes the Stretch spent on it: (7 + 20) × 0.75. The adapter memoises the value per power instance when the power first appears (reset per run). When the card face 5/7 does not floor to the counter, it uses the smallest integer base that does.
- **Violent Chord drops the generic riders** (LS02579 step 377, candidate 6: C# 34, Rust 38): when Violent Chord fires, C# `Fool.cs` recomputes 6 as the card's own damage plus the chord, which discards Serpent Form. Serpent Form is now skipped in that case.
- **Ringing and other `ShouldPlay` blocks on card 4** (LS02582 step 196: C# 0, Rust 1 during Wah Ki's discard pick): `sts2_core::legal_actions` does not apply `player_should_play_blocked`, because `play_card` rejects the play later. `playable_cards` now filters with it. A first attempt that treated any card in the play pile as mid-play was wrong: Discovery's pick keeps cards playable (LS02564 step 101), so it was reverted.
- **Death in combat** (LS02599 step 781: Pocketwatch 5 and Throwing Axe 6, C# 1, Rust 0): C# skips `AfterCombatEnd` on death, so the game-over frame keeps the relics' in-combat status. The adapter passes in-combat to relic status when the run ended at 0 HP in a combat room.
- **Regal Pillow after Smith** (LS02577 step 622, relic 5: C# 1, Rust 0): C# `RegalPillow` sets Active on entering a rest site and resets only after a heal (`AfterRestSiteHeal`) or the next `AfterRoomEntered`. The map decision after a Smith therefore stays Active. The adapter compares HP with the rest-site decision.

- **Serpent Form with several hittable enemies** (LS02579 step 540, Cho Limbs candidates 5–6: C# 1/4, Rust 0/0): C# `RandomHit` spreads the hit as an expectation over the hittable enemies (`extra[f] += dmg / count`). Rust now adds that share, where before it only handled a single enemy.
- **Pocketwatch and Pael's Legion during turn-start picks** (LS02668 step 376; LS02633 step 483: relic 5, C# 0, Rust 1): both set Status only in `AfterSideTurnStart` (and Pocketwatch also after card plays), which the host runs after the pick. On turn 1 the Status is still the Normal left by `AfterCombatEnd`. On a later turn, Pocketwatch shows the previous turn's count against the threshold. `obs::turn_start_pick` is shared with the Plating bump.
- **Playable with only a reviving enemy** (LS02577 step 664: Strike and Wah Touch card 4, C# 1, Rust 0): C# `CanPlay` does not need a target, and the engine's legal actions need a living one. While every enemy is reviving (Adaptable), `playable_cards` evaluates a clone in which one enemy has 1 HP.
- **Conductor's Baton after combat** (LS02634 step 715, relic 8: C# 1, Rust 0): `ConductorsBaton` has no `AfterCombatEnd`, so `_triggeredThisTurn` shows on the reward screens. The last in-combat value is kept in `obs::BATON_TRIGGERED` (reset per run).
- **Event options**: The Future of Potions 12–13 is the card type and card rarity of each potion (C# `FuturePotionInfo`; LS02571 step 249), read from the engine option's `Type` and `Rarity` text vars. Options made by `EventModel.RelicOption` carry that relic's DynamicVars in 2–7 (Hungry for Mushrooms 20/2 and 15/2; LS02560 step 486). Outside the ancients, that event is the only `RelicOption` user. The first version keyed on any option named after a relic and wrongly filled Tea Master and Colossal Flower (LS02560 step 40, LS02565 step 301). Relic Trader's 15 is the vocabulary id of the new relic (LS02565 step 501). An offered Sword of Stone shows 0 elites, not the engine's remaining-5 counter (LS02569 step 23).
- **Fiend Fire `CalculatedHits`** (LS02579 step 673: candidate 5 C# 9, Rust 1; the Aeonglass 18 followed): the engine's preview table has no Fiend Fire. The adapter supplies the count of other hand cards.
- **v0.114.0 debuffs missing from the catalog table** (LS02574 step 671, Dislike You power 1): Dislike You, Amnesia, You Are Mine and the three Dominion powers are `PowerType.Debuff` in v0.114.0 but are absent from the v0.111.0 catalog that `tables.json` merges. They are added next to Encore.
- **Yah** (LS02610 steps 244–245): power 6/8 is `triggeredThisTurn` (the engine counter holds the round it fired). An attack that dislodges an arrow gains Yah's energy in candidate 12 the first time each turn (C# `Gains29.cs`).

| Set | Start | `s` (21:06) | `t` (21:33) | Final (22:12) |
|---|---|---|---|---|
| `LS02560`–`LS02571` | 2.3% | 1.4% | 0.8% | 0.7% (`z1`) |
| `LS02572`–`LS02595` | 2.3% | 1.1% | 0.8% | 0.6% (`z2`) |
| `LS02596`–`LS02619` | 3.4% | 1.9% | 1.7% | 1.2% (`z3`) |
| `LS02620`–`LS02643` | 2.9% | 1.6% | 1.4% | 1.0% (`z4`) |
| `LS02644`–`LS02667` | 4.1% | 2.0% | 1.5% | 1.1% (`z5`) |
| `LS02668`–`LS02691` (fresh) | 4.3% | 2.5% | 2.1% | 1.1% (`z6`) |

Follow-up (22:15–22:40). The remaining items above, fixed and measured with runs `a` and `b`:

- **Calculated damage skipped relic additive damage** (LS02649 step 315, Wah Symphony 16: C# 35, Rust 32): the engine's `cards::preview::calculated_value` folds `hooks::modify_damage`, which omits relic `ModifyDamageAdditive` (Miniature Cannon's +3 on upgraded attacks). The adapter now passes `calculated_raw` through the same `card_damage` as a `DamageVar` card (C# `CalculatedDamageVar` runs the full `Hook.ModifyDamage`). Osty cards keep the engine path.
- **End-turn knapsack card cap** (LS02565 step 592, monster 18: C# 32/22, Rust 62/42): C# `Knap29.cs` caps the cards played at Encore's remaining plays and Sloth's remaining count. The Rust knapsack gains a card-count dimension when a cap applies, and a Bound card takes one of the slots.
- **Tender reorder** (LS02649 step 269; LS02589 step 332): the adapter's `reorder_like_game` rotated any three consecutive power ids ending in Tender. It now rotates only when the first two are the negative Strength and Dexterity that Tender's drain created. Plating and Song Path, or Prowess's +2 Strength and Dexterity followed by an enemy-applied Tender, keep their id order.
- **Plating at 1 removed before a turn-start pick** (LS02594 step 284: `cs_only` Plating, header 2, character 17/19): when the previous turn ended with Plating 1, the engine removes it at the enemy turn's end. C# removes it only in the deferred `AfterSideTurnStart`. The pick frame restores it on a clone with its old id and amount 1, using the last Plating seen per floor and turn (`LAST_PLATING`, reset per run).
- **Relic damage riders** (LS02579 step 436, Decimillipede block cards 10–11: C# 10, Rust 19): C# `Riders113.cs` `RelicRiders` also deals relic damage. Letter Opener does 5 to all enemies on every 3rd skill of the turn, Kusarigama 6 on every 3rd attack when one enemy is hittable, and Lost Wisp 8 to all enemies on a power. Enemies this kills, here the 3-HP front segment, leave candidate 10. Previously only the block part was ported (`relic_rider_kills`).

| Set | `z` | `a` | `b` (22:37) |
|---|---|---|---|
| `LS02560`–`LS02571` | 0.7% | 0.5% | 0.5% |
| `LS02572`–`LS02595` | 0.6% | 0.6% | 0.5% |
| `LS02596`–`LS02619` | 1.2% | 1.1% | 1.0% |
| `LS02620`–`LS02643` | 1.0% | 0.9% | 0.9% |
| `LS02644`–`LS02667` | 1.1% | 0.8% | 0.8% |
| `LS02668`–`LS02691` | 1.1% | 1.1% | 1.0% |

All runs reached the terminal state with no state diffs.

Remaining:

- Strike 16 after Ki Whip killed Test Subject (LS02592 step 909: C# 9, Rust 6). C# seems to keep Vulnerable on the reviving body for the untargeted preview; this needs a C# print.
- Lost Lute auto-play candidates against a 1-HP Intangible Test Subject (LS02585 steps 750/841).
- Candidate 6 on multi-target Divine Shot and Melodic Shot (LS02643 step 625: C# 8 more per target).
- Wah Cho and Ki Whip against The Insatiable (LS02683 step 408: Rust about double).
- Wah Cho Ki and Nail with Motif or Bounce (LS02679 step 454, candidates 8/10).
- Monster 18 on Queen, Mecha Knight and constructs (LS02573 step 529, LS02576 step 707, LS02602 step 595).
- Test Subject 18 (LS02577 step 700).
- Retain Hand power order (LS02643 step 664).

### Third loop (2026-11-25 22:48–, ten hours)

Eight seed sets: the six above plus fresh `LS02692`–`LS02715` (`c7`) and `LS02716`–`LS02739` (`c8`). The engine fixes are committed one per fix on branch `fool-parity-v0114`. Adapter fixes are committed in the adapter's own repository (`fool-cloud/alphadefect-rv1/rust-adapter`).

Game-state fixes (engine). Both first showed up as state diffs on the fresh set `c7`:

- **Shop card removal closes Maw Bank** (LS02713 step 122, gold: C# 126, Rust 138). C# `MerchantCardRemovalEntry` is a `MerchantEntry`, so a successful removal runs `Hook.AfterItemPurchased(goldSpent)` (`MerchantEntry.cs:116`), and Maw Bank stops paying 12 gold per room. `shop::purchase_card_removal` did not dispatch the purchase hook. Test: `listener_maw_bank_latches_on_shop_card_removal`.
- **Wah Cho Ki attacks before gaining block on v0.114.0** (LS02700 step 518, player block: C# 22, Rust 20). v0.114.0 `WahChoKi.cs:45-48` moved the attack ahead of `GainBlock`; v0.113.x gains block first. Here the attack killed Magi Knight, Dampen's `AfterRemoved` re-upgraded the card, and C# gained the upgraded 10 + 1. Test: `v0114_fool.rs` `wah_cho_ki_attacks_before_block_on_v0114`, which pins the order against Thorns on both builds.

- **v0.114.0 fixes a hit's block absorption before `BeforeDamageReceived`** (LS03206 step 181, player HP: C# 58, Rust 59; state diff on fresh set `p28`). v0.114.0 `CreatureCmd.Damage` dry-runs `GetDamageResults` and only then fires `BeforeDamageReceived` and applies the results (CreatureCmd.cs:312-335); v0.113.x fired the hook first. Here the player's Thorns killed the 3-HP attacker, its Impaled arrow came back, and Twine gave 4 block. In C# the hit still met the 5 block it saw first. `apply_damage_to_player` now snapshots the absorption before the hook on v0.114.0. Test: `v0114_fool.rs` `twine_block_from_a_thorns_kill_does_not_soak_the_hit_on_v0114`.

- **Potions after the final boss** (LS03282, an interface stop on the fresh set `p32`: C# offered Fruit Juice on the victory reward screen, Rust only Proceed). The game keeps the potion popup open there (`NPotionPopup`, `CanUseOrRemovePotions`), so an `AnyTime` potion can still be drunk before the Architect. The new `RunManager::use_potion_after_victory` drinks one in `Phase::RunOver` once the run is won; Foul Potion is excluded because it has no merchant to hit there. Test: `run_manager` `fruit_juice_can_be_drunk_after_the_final_boss`.

- **Punch of Joy+ places its two Joys like one batch transform** (LS04486 step 517, an interface stop on the fresh set `fj11`: hand order differed, so the lockstep mapping of the two Defends was ambiguous). v0.114.0 `PunchOfJoy.OnPlay` hands every pick to one `CardCmd.Transform(list)` (CardCmd.cs:394-475). That removes the originals in shuffle order, noting each index at removal time, sorts by index (`PileIndexSort`), and inserts each Joy at its noted index. The engine transformed each Sadness in its own slot. C# `[Sadness, Wah Hammer, Defend, Defend, Sadness, …]` became `[Joy, Wah Hammer, Defend, Joy, Defend, …]`; Rust put the second Joy after both Defends. Test: `v0114_fool.rs` `punch_of_joy_places_two_joys_like_a_batch_transform`.

- **The potion lock of The Future of Potions, Stone of All Time and Ranwid the Elder covers their reward screen** (LS04774 step 25, an interface stop on the fresh set `fk11`: Rust offered Entropic Brew on the card reward that The Future of Potions opened; C# offered none). These events set `CanUseOrRemovePotions = false` in `BeforeEventStarted` and clear it only in `OnEventFinished` (`TheFutureOfPotions.cs:90-99`). The option awaits `RewardsCmd.OfferCustom` before `Done()` finishes the event. The engine finishes the event before draining its rewards, so the lock now holds on the `CardReward`/`Rewards` phases of the floor where one of them was chosen. Test: `run_manager` `potion_lock_events_keep_the_belt_shut_on_their_reward_screen`.

- **Yah re-arms on every player turn, extra turns included** (LS04869, an interface stop on the fresh set `fn3`: after a Pael's Eye extra turn the energy differed, C# 2, Rust 1, and the move sets split at step 741). `YahPower.BeforeSideTurnStart` clears `triggeredThisTurn` for each player turn (`YahPower.cs:33-40`). The engine stored the round it fired in the counter; an extra turn keeps the round, so Yah paid no energy on the first dislodge of that turn. It now stores `turn_number()`, and the adapter's Yah readers follow. Test: `v0113_fool_core.rs` `yah_grants_energy_once_per_turn` (extended with an extra turn).

- **An event room's event is pulled before the room-entry hooks** (LS05276 floor 39, a state divergence on the fresh set `fp8`: C# rolled Thermae Nonupeipe on a `?` node, Rust the Fake Merchant). C# `RunManager.CreateRoom` (RunManager.cs:1059) calls `ActModel.PullNextEvent`, whose `EnsureNextEventIsValid` checks `IsAllowed`, before `EnterRoom` fires `AfterRoomEntered`. There Planisphere heals on a `?` node. HP was 61/83 at the pull (Thermae needs HP ≤ 75%) and 66 after the heal. The engine entered the room first and bound the event lazily afterwards, so the heal had already run. `do_map_move` now records the coordinate (floor bump), then binds the event, then enters the room. A temporary C# print of the act's event list and cursor confirmed the pick; since reverted. Tests: `event_room_entered_once.rs` `an_event_is_pulled_before_the_room_entry_heal`; the two existing tests now expect the event bound by the move.
- **A lethal out-of-combat HP loss is survived by Fairy in a Bottle, then by Lizard Tail** (LS05384 step 376, a state divergence on the fresh set `fq1`: a Slippery Bridge hold-on at floor 30 left C# at 38/77 with Lizard Tail spent, while Rust ended the run). C# event and relic damage goes through `CreatureCmd.Damage`, whose kill check asks `Hook.ShouldDie` and then `ShouldDieLate` outside combat too: `FairyInABottle.ShouldDie` revives at `max(MaxHp × 0.3, 1)`, `LizardTail.ShouldDieLate` at `max(1, MaxHp / 2)` and sets `WasUsed` (`Models.Potions/FairyInABottle.cs`, `Models.Relics/LizardTail.cs`). Only the combat side did this. `RunState::lose_hp` now runs the same prevention when HP reaches 0 (the tail's flag is the run-side `relic_counters` 1, the Fairy leaves its belt slot). Test: `runstate.rs` `lethal_event_damage_is_prevented_by_fairy_then_lizard_tail`. Post-fix, LS05384 runs to its terminal step with no state diff.
- **The combat records a win decided at the enemy turn end** (observation support for LS05579 step 301; no game-state change). C# `ExecuteEnemyTurn` returns as soon as an enemy's move wins the fight, but a win inside `EndEnemyTurnInternal` (Doom's `BeforeSideTurnEnd`) still reaches `SwitchSides` in `EndEnemyTurn`, which bumps the player's `TurnNumber` (CombatManager.cs:1135-1155, 1499-1532). Pael's Flesh shows that number after the fight. The engine notices a Thorns kill only at the turn end's combat-end check, so the final state could not tell the two apart. `CombatState::ended_at_enemy_turn_end` is set when `enemy_turn_end` ends the fight and an enemy was still alive when the turn end began. Test: `combat_loop.rs` `enemy_turn_end_flags_only_wins_decided_at_the_turn_end`.
- **Vambrace keeps its triggering card when another card's block is not doubled** (LS05712 step 301, a state divergence on the fresh set `fr2`: player block C# 20, Rust 25, then 240 frames of HP diffs). Lost Lute auto-played Cho Limbs (two 5-block gains) after Wah Cho had opened Vambrace's window. C# `Hook.ModifyBlock` lists only the modifiers whose factor was not 1, and `Hook.AfterModifyingBlockAmount` calls only those (Hook.cs:1520-1548, 856-866), so Cho Limbs' undoubled gain never set `Vambrace.TriggeringCard` and its second gain stayed 5. The engine re-pointed the window on every card-sourced gain and doubled the second gain. `on_after_block_gained_vambrace` now moves the window only when it is armed or already this card's. Test: `relic_effects/tests.rs` `vambrace_does_not_double_different_card_while_window_open` (a second gain by the other card). Post-fix, LS05712 has no state diff.
- **Driftwood rerolls a relic's card reward with that reward's own options** (LS06144 step 668, an interface stop on the fresh set `fs8`: after a rest-site heal, Driftwood rerolled Dream Catcher's card reward; C# offered Ki Hop first, Rust Hobbling Shot). `CardReward.Reroll` repopulates with `RerollOptions`, the options the reward was built with (CardReward.cs:115-120, 329-338): Dream Catcher's `CardCreationOptions.ForRoom(player, RoomType.Monster)`. On a custom reward screen the engine dropped the room and rerolled a base-odds slate. The populated slate now keeps `for_room`, and a reroll off a custom screen rolls it with `roll_hook_card_reward` (the first roll's callback), not the combat reroll. Test: `run_manager.rs` `a_hook_card_reward_rerolls_as_it_was_first_rolled`. Post-fix, LS06144 runs to its terminal step with no diffs. Prayer Wheel's extra combat reward (`PrayerWheel.cs:24`, also `ForRoom(Monster)`) had the same problem on the combat reward screen: its reroll went through the combat reroll with `IsFromCombat`, so Lasting Candy added a Power card (LS06608 step 283, an interface stop on `fu4`: Rust offered Tune as a fourth card). The Prayer Wheel and White Star slates now carry their room too, and the reroll follows the reward's own `for_room` on any screen.
- **An empty random upgrade still draws its shuffle seed on v0.113.0+** (LS06338, an interface stop on the fresh set `ft4`: after an elite at floor 45, War Hammer upgraded Ki Hop in C# and a Ki Whip in Rust; the boss-start pick then differed at step 739). v0.113.0 `ListExtensions.UnstableShuffle` seeds its child stream with `rng.NextUnsignedLong()` before the loop (ListExtensions.cs:45-47), even for an empty list. War Paint, obtained with no upgradable Skill, still advanced `PlayerRng.NonCombatGeneration`. The engine returned before shuffling an empty candidate list. A temporary C# print of the `NonCombatGeneration` counter showed 0 → 2 at the floor-40 elite reward (War Paint, then War Hammer) where Rust read it once; since reverted. `upgrade_random_cards_stable_inner` now shuffles an empty list on v0.113.0+ (older builds shuffle in place and draw nothing). Test: `runstate.rs` `an_empty_random_upgrade_still_draws_the_shuffle_seed`. Post-fix, LS06338 runs to its terminal step with no state diff. Other `shuffle_for` callers that return early on an empty pool were not audited.
- **A monster killed during its own move keeps its powers until the move ends** (LS06721 step 221, a state divergence on the fresh set `fu8`: after Cho Barbs' Thorns killed the Waterfall Giant on its attack, C# kept Demise on the revived giant and its turn-end tick took it to 999999936; Rust had stripped it). C# `CreatureCmd.Kill` skips `RemoveAllPowersAfterDeath` while the creature `IsPerformingMove` (CreatureCmd.cs:752-769); `MonsterModel.PerformMove` removes the powers after the move only if the creature is still dead (MonsterModel.cs:580-610). Steam Eruption's `AfterDeath` had revived the giant by then. The engine stripped every non-surviving power on the kill. `TurnEvents::monster_performing_move` now marks the monster around `perform_intent`, and the Steam Eruption kill tail skips the strip for that monster. Test: `act1_underdocks.rs` `a_giant_killed_during_its_own_move_keeps_its_powers`. Post-fix, LS06721 has no state diff. LS04520 (the open Waterfall Giant note above) still differs on one frame.
- **An event's first page is built with the gold from before the room-entry hooks** (LS07380 step 44, an interface stop on the fresh set `fw12`: Waterlogged Scriptorium offered Prickly Sponge (120 gold) in Rust but showed it locked in C#). Maw Bank's `AfterRoomEntered` +12 took the gold from 118 to 130 after C# had run `GenerateInitialOptions` (`WaterloggedScriptorium.cs:40-65`). The engine builds the options on demand from the live gold. The map move now records `MultiPageEventState::initial_gold` when it binds the event, and `dispatch::present` / `resolve_by_index` build page 0 from that gold. Test: `events/dispatch.rs` `the_first_page_is_built_with_the_gold_before_room_entry`. Post-fix, LS07380 has no diffs.
- **A Debt after the lethal turn-end card still takes its gold** (LS07334 step 695, a state divergence on `fw10`: the game-over screen showed C# 42 gold, Rust 52). C# `DoTurnEndCards` starts every turn-end card's effect without checking for the end (CombatManager.cs:1736-1766), so after a Wither in hand killed the player, the Debt behind it still ran `PlayerCmd.LoseGold(10)`. The engine stopped at the death. On a loss, `run_turn_end_in_hand_cards` now still applies the later Debts' gold loss (the run is over, so nothing else of the later cards is observable). Test: `combat_loop.rs` `debt_after_a_lethal_turn_end_card_still_takes_gold`. The adapter also reads the combat gold on a lost fight's game-over frame, since the engine writes combat gold back to the run only on a win.
- **Skittish grants its block before an auto-played card's select** (LS07499 step 206, a state divergence on the fresh set `fx5`: a Phantasmal Gardener had 7 block in C#, 0 in Rust). At turn start Mayhem auto-played Wah Ki, whose two hits landed on the Gardener before its v0.114.0 discard pick (`WahKi.cs`). C# `SkittishPower.AfterAttack` grants the block when the attack command ends, before the pick. The played-card path already grants the latched block before a pause; the turn-start auto-play batch (`auto_play_collect_suspending`) did not. Test: `skittish_gardener_block.rs` `skittish_block_shows_at_an_auto_played_cards_selection` (fails without the fix). Post-fix, LS07499 has no diffs.
- **A killing hit does not count toward the Impaled hit counter** (LS07720, an interface stop on the fresh set `fy2`: after Epic Retrieval killed the Magi Knight, energy was C# 4, Rust 3, and the move sets split at step 704). C# `CreatureCmd.Damage` skips `Hook.AfterDamageReceived` for a result that killed its target (CreatureCmd.cs:439-446), so `ImpaledPower.AfterDamageReceived` does not dislodge on the killing hit; the arrows come out in `ImpaledPower.AfterDeath`, after the player's Dampen `AfterDeath` has removed itself and re-upgraded the cards. Epic Retrieval's `AfterArrowDislodged` then reads the upgraded `EnergyVar` (4). The engine ran the Fool hit hook on the killing hit, before the Dampen lift. `damage.rs` now skips `fool::on_damage_received` for a dead target. Test: `attack_damage_fixed_at_start.rs` `epic_retrieval_killing_the_dampen_caster_gains_upgraded_energy` (fails without the fix). Post-fix, LS07720 runs to its terminal step with no state diff.
- **An Aim instance that outlives its attack keeps its latch** (LS08367 step 645, an observation diff on the fresh set `ga5`: Aim's internal `amountWhenAttackStarted` C# 3, Rust 0). `AimPower.BeforeAttack` latches the first powered arrow attack into `Data.commandToModify`, and `AfterAttack` subtracts the latched amount, but nothing clears the latch (`AimPower.cs`). When Aim is gained during that attack (3 → 3 + 5 → 5 here), the instance survives and keeps the old command: it latches no later attack, and its `ModifyDamageAdditive` gives arrow damage from any other card 0. The engine cleared its latch after every attack, so the leftover Aim boosted the next card. `FoolState::aim_spent` now keeps `(power id, card, amount)` while that instance stands; `begin_arrow_attack` and `aim_blocked_for_source` honour it. The adapter shows the amount as power feature 8. Test: `v0113_fool_core.rs` `aim_that_outlives_its_attack_boosts_no_other_card`. The wire format does not carry the new field.
- **A Doom kill on the player ignores Tungsten Rod** (LS08575 step 469, a state divergence on the fresh set `gb2`: Doom 33 on a 10-HP player at the turn end killed C#'s player; Rust's survived at 1 HP and kept fighting the Knowledge Demon). `DoomPower.DoomKill` calls `CreatureCmd.Kill`, a direct HP zero that skips `ModifyHpLostAfterOsty`, so Tungsten Rod's -1 does not apply. The engine's player branch dealt the HP as unblockable HP loss, which the Rod cut by 1. `doom_kill` now adds the Rod's 1 for the player. Test: `hooks.rs` `doom_kill_on_the_player_ignores_tungsten_rod`. Post-fix, LS08575 has no state diff.
- **Stretch boosts Sovereign Blade while the player has Parry** (LS09932 step 485, a state divergence on the fresh set `gf10`: after Sovereign Blade with Parry 10 and Stretch 7, player block C# 28, Rust 14, and Stretch stayed on in Rust). `SovereignBlade.GainsBlock => GetOwnerParryAmount(this) > 0`, and `StretchPower` latches and boosts every card whose `GainsBlock` is true. The engine's `stretch_counts_block` read the card's static gains-block flag. It now also counts Sovereign Blade while Parry is up. The adapter's hand preview runs Sovereign Blade's `CalculatedBlockVar` through the staged Stretch, and outside the hand shows `Calculate(null)` = Parry. Test: `cards_fool.rs` `sovereign_blade_with_parry_takes_the_stretch_bonus`. Post-fix, LS09932 has no diffs.
- **A Rage that Lost Lute auto-plays does not react to the card that played it** (LS10130 step 429, a state divergence on the fresh set `gg6`: after Ki Hop, The Insatiable had C# 67, Rust 61 HP and the player C# 0, Rust 3 block). Ki Hop's `AfterCardPlayed` ran Lost Lute, which auto-played Rage from the draw pile. C# walks the hook's listener snapshot taken before Rage's power existed, so Ki Hop (an Attack) got no Rage block and Juggernaut did not fire. The engine collected the Rage power for Ki Hop's own reaction. `play_rage` now stamps a fresh Rage with its play sequence, and the after-card-played lane skips a Rage stamped at or after the current finished play. Test: `cards_fool.rs` `a_rage_that_lost_lute_auto_plays_ignores_the_card_that_played_it` (fails without the fix). Post-fix, LS10130 runs to its terminal step with no state diff. Other powers a nested auto-play can create mid-walk are not covered.
- **Curl Up latches the first card that hit it** (LS10839, an interface stop on the fresh set `gi12`: after Wah Cho and the attack Lost Lute auto-played from it, Louse Progenitor had C# 115 HP / 18 block, Rust 124 / 9). `CurlUpPower.AfterDamageReceived` stores the hitting card in `Data.playedCard` and ignores hits from other cards; `AfterCardPlayed` grants the block only when that card's play ends. The auto-played card ran inside Wah Cho's `AfterCardPlayed`, so its hit and its own play end left the latch alone, and the block came after both hits. The engine's latch was a bare flag that the auto-played card's play end granted early. The CurlUp counter now holds the latched card's uid. Tests: `act2_hive.rs` `curl_up_keeps_the_first_card_that_hit_it`; the existing latch test sets its hitting card. Post-fix, LS10839 runs to its terminal step with no diffs.
- **An Osty card attack counts toward the Impaled hit counter** (LS11458 step 842, a state divergence on the fresh set `gl2`: after Poke, the Queen's Impaled counter was C# 1, Rust 2, and the later dislodges and damage split at step 845). `ImpaledPower.AfterDamageReceived` requires `dealer != null`, a card source and `source.Owner.Creature == Applier`; an Osty attack (`AttackCommand.FromOsty(osty, card)`) has the player's card as its source. The engine counted only hits dealt by the player. `fool::on_damage_received` now also counts a powered hit from the player's Osty while a card resolves. Test: `v0113_fool_core.rs` `an_osty_card_attack_counts_toward_the_impaled_hit_counter`. Post-fix, LS11458 runs to its terminal step with no state diff.
- **Afterimage counts each nested play** (LS11706 step 668, a state divergence on the fresh set `gl12`: final player block C# 37, Rust 36). Cho Limbs' `AfterCardPlayed` ran Lost Lute, which auto-played Begone; Begone opened a pick. `AfterimagePower` keeps one `amountsForPlayedCards` entry per card, so both plays gain their block. The engine kept one armed snapshot in the counter: Begone's arm overwrote Cho Limbs', and Begone's grant cleared it. The counter now sums the armed plays' snapshots, and each grant takes one play's share. Test: `cards_fool.rs` `afterimage_counts_a_lost_lute_auto_play_and_its_outer_card` (Begone's pick; fails without the fix). Post-fix, the final block matches; the pick frame itself still shows C# 35, Rust 36 (Rust grants Cho Limbs' share before Lost Lute; C# after).

Observation fixes (adapter):

- **Explosive Arrows** (LS02643 step 625, candidate 6: C# 8 more per target). C# `Fool.cs` FoolPreview adds the power's Unpowered damage to every hittable enemy for each shot a targeted Shoot card fires (`shots = min(plays, available arrows)`). The target is skipped once that round killed it. Kills on other enemies leave candidate 10. As with Violent Chord, the recompute drops Serpent Form.
- **Auto-plays from the draw pile** (LS02683 step 408: Lost Lute auto-playing Wah Hammer; LS02585 steps 750/841). Three differences from C#:
  - Damage uses the printed value. A draw-pile card's preview does not run global hooks (`CardModel.UpdateDynamicVarPreview`), so Wah Hammer counts 9, not 18 with its Impaled ×2.
  - Hits stop counting once the target is dead (C# `if (!Dead(f)) Add`). The target's death check includes the card's own damage and Intangible's 1-per-hit cap.
  - Auto-play block includes `BlockGains` (Cho Limbs twice; Cho Firm twice with arrows).
- **One hover record per canonical model** (LS02747 step 427, LS02781 step 444; first reported as item state diffs on the fresh sets `d9`/`d10`). C# `Observation.Ref` caches records by object, so two Future of Potions options offering the same potion share one hover record. The adapter now caches event-option hover records per frame for relics and potions only. A first version also cached cards and broke Trial (LS02640 step 535 and four other seeds, `cs_only CARD.DOUBT`), because C# builds a fresh card per option.
- **Pael's Wing counter** (LS02758 step 244, relic 1: C# 1, Rust 0). `ShowCounter` is always true and `DisplayAmount` = `RewardsSacrificed % Sacrifices(2)`. The adapter reads the engine's `pael_state.sacrificed_count`, a run-level counter.
- **Relic rider damage feeds `hl`** (LS02576 step 461, candidates 10–11 on skills: C# 0/38, Rust 2–14/24–36). C# `RelicRiders` adds Letter Opener's 5 to each enemy's hp lost this step, and the end-of-turn sure hits (Parrying Shield here) then finish the 9-HP Louse Progenitor. The adapter now adds the rider damage to `hl` in `cand_loss` (`relic_rider_hits`).
- **Relic additive damage with no living enemy** (LS02592 step 909, Strike 16: C# 9, Rust 6). With the only enemy reviving, C# `Hook.ModifyDamage(target: null)` still adds Strike Dummy's +3. The adapter's `card_damage` skipped relic additives when no living enemy was available as the context target. It now falls back to the first enemy slot.
- **Replayed block without Stretch** (LS02610 step 551, Wah Cho and Cho Firm candidate 8 under Ki Verse: C# 16/19, Rust 14/17). C# `PbNoStretch` takes the floored block with and without Stretch and subtracts the difference (Wah Cho 10 − (10 − 2) = 2; Cho Ki keeps the full value). The adapter subtracted the raw Stretch amount, which drove the replay's block to 0 under Frail.
- **Play count in the remaining candidate pieces** (LS02600 step 308, under Duplication). Three fixes:
  - Vital Spark and Enrage enemy Strength now count once per play (C# `AfterCardPlayed` per play).
  - `CardGains` energy and draw are multiplied by plays, as in C# (Double Energy is `left × (2^plays − 1)`).
  - Replays drop Aim and Quietus (C# `PdNoAim`) in both the candidate's own damage (Twin Shot 40, not 52) and the end-turn knapsack (Infested Prism monster 18).
- **Unpowered damage vars and zero hits** (LS02620 step 685). Capture Spirit, Cacophony and God Byrd carry `DamageVar(…, Unpowered)`, so Strength does not apply (Capture Spirit 3, not 4). `CalculatedHits` may be 0: Barrage with no orbs hits nothing, as in C# version 13.
- **Replays from enchantments** (LS02748 steps 515–602, `cs_only CARDMOD:REPLAY`). C# `Cards.cs` emits `CARDMOD:REPLAY` from `GetEnchantedReplayCount`, which includes Glam (while unused) and Spiral, on every card record: hand, deck, run screens and card rewards. The adapter emitted only `base_replay_count`, and only on combat cards.
- **Enchantment stage before relic additive damage** (LS02767 step 457, Instinct Strike with Strike Dummy: C# 15, Rust 18). C# `Hook.ModifyDamage` applies the card's enchantment to the base first, then the listeners' additive damage: 6 × 2 + 3. The adapter's `card_damage` added the relic additive before the composed multiplier. It now folds the relic additive into `DamageParts::value_frac`.
- **Twine block and melted relics off combat** (LS02624 step 187: C# 4, Rust 0; LS02768 step 295). Twine's Block for each arrow a targeted attack dislodges (C# `Fool.cs`, `ArrowsOut` count) now goes into candidate 8, using the same `arrows_dislodged` as Yah and Epic Retrieval. On run screens, a melted wax relic (Nunchaku) is never Active, matching the combat path.
- **Philosopher's Stone Strength comes first on enemies** (LS02696 steps 423/514/587: Rampart, Enrage, Minion order). C# `PhilosophersStone.AfterCreatureAddedToCombat` gives the Strength as each enemy enters combat, before the monster's own `AfterAddedToRoom` powers. The engine applies it at `BeforeCombatStart`, so its id sorts later. The adapter moves that Strength to the front only for enemies present on turn 1. Summons go through `CreatureCmd.Add` (own `AfterAddedToRoom` first; Zapbot, LS02696 step 505), and a revived Test Subject lost every power (LS02699 step 783); both keep the id order.
- **Unlifted Girya grants no Strength** (LS02764 step 554: player Thorns/Strength order once Aim was spent). C# `Girya.AfterRoomEntered` applies Strength only when `TimesLifted > 0`, so Vajra's Strength (after Bronze Scales in relic order) set the position. The adapter's `relic_power_order` ranked the unlifted Girya first.
- **Song Bow Aim and Ringing Triangle Retain Hand are room-entry grants** (LS02643 step 664). Both are `AfterRoomEntered`, so `relic_power_order` ranks them by relic order. Aim counts only while older than another granted power: a card's later Aim (fresh id) is not the relic's. Ranking it unconditionally cost 680 frames on `g`.
- **Spiraling Whirlpool heal is a decimal** (LS02591 step 40, event option 8: C# 25.41, Rust 25). `CalculateVars` sets `Heal` = MaxHp × 0.33 without rounding.
- **Simpleton's end-of-turn auto-plays** (LS02594 steps 361/382: candidates 10–11, character 17/19, monster 16–17). C# `SimpletonPlays` picks the cheapest playable group in hand for each stack: the first card when the group is identical, the whole group when it fits the remaining stacks, otherwise nothing more. These cards leave the hand's end-of-turn effects (and Regret's count). Their block (with `BlockGains`) and damage (all enemies, or a single target when one enemy is hittable, else spread) join the end-of-turn sure and passive damage. Ported as `simpleton_plays` in `end_turn_preview`.
- **Decimal event vars** (LS02575 step 21, Jungle Maze: C# 154.73/43.0993, Rust 154/43; LS02566 step 94, Wuppy in Trouble: 2.25, not 2). Jungle Maze adds the event RNG's `NextFloat(±15)` to its gold bases. The engine already kept the exact decimal and now exposes it as `events::act2_hive::jungle_maze_gold_decimal`. Wuppy's `GetHpLoss` is CurrentHp × 0.05.
- **Judgement executes** (LS02593 step 118, candidate 7: C# 1, Rust 0). C# `Fool.cs` treats a living target at or below `Threshold` HP as killed (`Judgement.OnPlay` sets HP to 0). It now counts in candidate 7 and leaves candidate 10.
- **Small observation ports** (LS02624 step 231; LS02611 step 319):
  - `arrows_dislodged` is now an exact port of C# `ArrowsOut`: per play and per hit, the counter resets to 3 and each shot adds an arrow; Shoot cards only hit on plays that have arrows; on a kill every remaining arrow comes out. 0-damage hits still count (Wah Ki at −4 Strength; Twine pays). The first relaxation counted arrowless Shoot cards (LS02739 step 88, Repeat Shot) and was corrected in the same session.
  - Poison power 12–13: C# `PoisonNext`, the HP the next enemy-turn poison takes (min(amount, 1 + Accelerant) ticks, each through the damage hooks; Slippery makes each tick 1, Buffer absorbs one, Hardened Shell caps the total) and whether that kills.
  - Card 18 (Sly) uses the versioned `card_sly_in`; Haze lost Sly in v0.111.0.
- **Upgraded options on choose-a-card screens** (LS02806 step 60, an interface stop on the fresh set `k11`: Brain Leech's Share Knowledge offered Tune+ under Frozen Egg; C# candidate `aux (1,)`, Rust `(0,)`). The engine already upgrades the slate (`offer_card_slate` → `TryModifyCardRewardOptionsLate`; test `brain_leech_share_knowledge_frozen_egg_upgrades_powers` pins it). The adapter's `ChooseCard` candidate ignored `card_reward_upgraded_flags`.
- **Combats won counted per combat identity** (LS02869 step 411, header 12: C# 19, Rust 18, then every later frame; 1092 frames on `k14`). A fight that starts and ends within one step (no undecided combat frame) never set the adapter's live-combat flag. The adapter now counts a won combat once per identity (combat RNG seed and counter, round, enemies).
- **Lava Lamp's took-damage flag** (LS02873 step 597, relic 6): `TookDamageThisCombat` (engine counter 1) shows in combat and on the screens after it, until the next room clears it.
- **Brilliant Scarf and Crimson Mantle** (LS02823 steps 383/437/438). Brilliant Scarf shows `CardsPlayedThisTurn` (engine counter) in combat while below `Cards` (6 in v0.114.0; the catalog table still says 5) and is Active at 5. Crimson Mantle and Inferno power 4 is the `SelfDamage` var (engine counter).
- **Toric Toughness with the previous frame's Stretch** (LS02825 step 298: C# 6.75, Rust 6). (5 + 1 Dexterity + 3 Stretch) × 0.75 and the upgraded base 7 both floor to 6. The adapter now keeps the previous combat frame's Stretch amount and tries the bases with it first.
- **Hardened Shell caps candidate 7** (LS02599 step 70): a 3-HP Skulking Colony with 2 HP left on its shell this turn cannot die; the targeted kill check now caps the HP lost at `shell_left`.
- **Recall, Wrest and Uproot pull every arrow** (LS02712 step 227): C# `ArrowsOut` returns all of the target's arrows for these cards, which pays Twine and Yah.
- **End-turn knapsack with special constraints** (LS02712 step 227 and monster 18 on Queen, Aeonglass, Mecha Knight, Torch Head and Test Subject). Port of C# `KnapForFoe`/`KnapX`: a per-foe knapsack with at most one option per card over energy, arrows, Ki Verse stacks, first-shot Aim, card count and one Bound card. Arrows may be negative: Recall-type cards return the target's arrows, and an arrowless Shoot card is then valued at its printed damage. Used when Ki Verse, Aim/Quietus with a Shoot card, or a recall card is in play. Stars and free-play stacks (not Fool) are left out.
- **Mad Science preview by type and generic Weak skills** (LS02706 step 768; LS02611 step 318). The preview now returns no damage for non-Attack and no block for non-Skill Mad Science (C# `PreviewCore`), so The Fool's auto-play of an Attack Mad Science adds no block. Skills with a `WeakPower` var (Haze: all hittable enemies) lower enemy attacks in candidate 10, like the hand-listed Weak cards.
- **Toy Box Disabled and Afterimage block** (LS02853 step 694, LS02788 step 849; LS02857 step 426). Toy Box becomes Disabled once `CombatsSeen` reaches 15 (`IsUsedUp`). Afterimage's Unpowered block per play (C# `SilentPreview`, applies to every character) now counts in candidate 8.
- **Burning Sticks status; per-combat trackers keyed by floor** (LS02890 steps 476/497; LS02934 step 323, LS02630 step 318). Burning Sticks is Active in a combat room until it copies an exhausted Skill; relic 6 is its `WasUsedThisCombat`. Only the Aim present at combat start is Song Bow's: the Surrounded rule and the relic order now treat a card's later Aim as ordinary. The per-combat trackers (initial enemies, initial Aim) are keyed by total floor; the combat RNG seed is shared by every combat in a run, and a turn-count key went stale after a one-turn fight.
- **Fresh-seed sweep LS02980–LS03171 (192 seeds, all terminal, no state diffs; 0.3–1.2%)**: fixes from its top signatures.
  - Brilliant Scarf shows 0 outside combat.
  - Art of War is Active only when neither the this-turn nor the last-turn attack bit is set (C# Status stays at the end of the player turn through the enemy turn and the death frame).
  - Meat on the Bone is Active on a death frame.
  - `STAT:STARS` 1/8/9: stars lost this turn, and stars gained and lost this combat, accumulated per floor from per-frame values (the engine keeps only gained-this-turn).
  - Pale Blue Dot: display `max(0, 5 − plays finished)`, `alreadyActivatedThisTurn`, CardPlay var.
  - Juggling 8 is attacks played this turn.
  - Red glow for Osty cards (and Sacrifice) when Osty is missing, and for Enthralled.
  - `CARDMOD:REPLAY` on card-reward pick options with Glam/Spiral.
- **Arrow payouts after every rider; Dense Vegetation heal** (LS02739 step 289; LS02562 step 22). Epic Retrieval and Yah energy and Twine block are now computed last in the candidate, so a kill that only a rider (Violent Chord) lands still pulls every arrow (C# `Fool.cs` uses the final `tgtDead`). Dense Vegetation's `Heal` is the rest-site heal as a decimal: MaxHp × 0.3, plus 15 with Regal Pillow (`HealRestSiteOption.GetHealAmount`).

Engine gates after the engine commits of this loop: nextest 10762 passed (21 skipped), doctests 6, fmt, clippy `-D warnings`.
- **Victory-screen potions and hand-order plays** (LS03282; LS03337 step 442, `p33`). The adapter now lists `UsePotion` actions on the post-victory screens (Rewards, then the Architect dialogue) and routes them to `use_potion_after_victory`. The engine emits zero-cost buff cards (Rage) first among the plays as an MCTS heuristic. The C# host lists plays in hand order, so with two Cho Limbs in hand the lockstep mapping was ambiguous. The adapter now sorts PlayCard actions by hand index, keeping target order and the positions of other actions.
- **Fresh-seed sweep LS03364–LS03651 (288 seeds, all terminal, no state diffs; 0.2–1.3% before, 0.1–0.3% after)**. Fixes for its top signatures (adapter only):
  - Show Off's `AimPower` var is `BaseAim + IncreasedAim` (`ShowOff.cs` `UpdateAim`; the engine keeps the increase in the card's `Generic` var). LS03445 step 653: C# 7, Rust 5.
  - A play that auto-plays other hand cards (The Fool, Cho Chorus, The Devil) shrinks the end-of-turn hand by those cards too: C# `Cand29.cs` `hd = −1 + _autoHand`. This counts for Cloak Clasp (LS03367 step 258, candidate 10: C# 10, Rust 8). The candidate's draws are capped by the space left after the auto-plays, so Motif draws from Cho Chorus's auto-plays count (LS03608 step 681, candidate 13: C# 4, Rust 2).
  - Event vars fall back to the current event when the option key is not an event key. Doll Room's relic options carry `TakeTimeHpLoss`/`ExamineHpLoss` (LS03372 step 214: 5/15, Rust 0).
  - When the engine's option vars repeat a name (`option_vars` = `default_vars`, then `vars_fn`), the last one is the build's value. Zen Weaver's Breathing Techniques shows 25, not the pre-v0.113 50 (LS03368 step 230). Waterlogged Scriptorium's Prickly Sponge shows 120, not 99 (LS03367 step 15).
  - Rampage's damage includes its per-play growth (`Rampage.cs`: `Damage.BaseValue += Increase`; the engine's `RampageDamage` var). LS03570 step 247: C# 15, Rust 10.
  - Dense Vegetation `Gold` = `NextInt(61, 100)` and Punch Off `Gold` = `NextInt(91, 99)`, both off the shared event stream (`CalculateVars`; the engine rolls Dense Vegetation's only on Trudge On and never rolls Punch Off's). LS03365 step 42: 85, Rust 0; LS03375 step 42: 91, Rust 0.
  - Encore's `PlaysRemaining` counts only finished plays (`EncorePower.AfterCardPlayed`). The engine counts plays as they start, so a mid-play selection showed one play too many (LS03369 step 342).
  - Endless Conveyor options carry `NumOfGrabs` in 14 (`Events.cs`; the engine keeps it in the event's `scratch[0]`). LS03390 step 116.
  - Slippery in the end-of-turn preview: sure hits are cut to 1 per stack (`slipCut`); the knapsack's `most` drops `slip × (minPd − 1)`; and a Slippery enemy's sure hits stay out of the candidate kill check (C# `EndTurn.cs`). LS03446 step 130, Vantom with Parrying Shield: C# 182, Rust 177.
  - Combat stat 14 is C# `_luckyKills`: enemies only a random-target passive can kill. It was never set (LS03376 step 738).
  - Shroud and Pillar of Creation have an `Unpowered` BlockVar, so Dexterity does not apply (LS03423 step 688: C# 3, Rust 4).
  - With a full potion belt, the shelf potions' price goes through `ModifyMerchantPrice` (The Courier). LS03423 step 146: C# 38, Rust 48.
  - Brilliant Scarf's `Cards` is 6 on v0.114.0. `tables.json` still had 5, which Nonupeipe's option showed (LS03416 step 447).
  - Left open: the Knowledge Demon enemy-turn preview (LS03371 step 408), Trial `EntrantNumber`, and the shop-removal count during a removal pick (LS03378 step 515: C# 1, Rust 2). Also left open: Pael's Tooth while its obtain selection is open (Disabled in Rust, Normal in C#) and Music Box's used flag on the game-over frame.
- **Fresh-seed sweep LS03652–LS03939 (288 seeds, all terminal, no state diffs; 0.1–1.0% before, 0.1–0.4% after)**. Fixes (adapter only):
  - Each The Bomb instance shows its own `Damage` (40, or 50 upgraded; the engine keeps it in the power's counter). LS03785 step 503: C# 50, Rust 40.
  - Stardust is the one `HasStarCostX` card. C# `Cards.cs` writes 1 = 2, and 2 = the stars it would spend in hand (`GetStarCostWithModifiers` returns the current stars), 0 elsewhere. LS03915 step 649.
  - Aeonglass Increasing Intensity's Strength is `base + AdditionalStrength`, read from the AI counter (`WitherUpgradeCount`, kept equal). The adapter counted the move log, which already holds the move on display. LS03768 steps 693/718: C# 4/5, Rust 5/6.
  - Header 32's `back` counts finished plays this turn, not cards (C# `CardPlaysFinished.Count`). A Bounce that The World pulled back and that was played again counts twice. The adapter records the PlayCard actions of Thrumming Hatchet, Bolas and Bounce per floor and turn. LS03720 step 611: C# 3, Rust 2; confirmed with a temporary C# print, since reverted.
  - Candidate 10 applies the Strength-loss cards of C# `Fx23` (F113): Dark Shackles, Enfeebling Touch, Mangle, Piercing Wail, Crush Under and Dying Star are temporary and last until the enemy turn ends; Shared Fate and Resonance are permanent. The Weak attacks are Uppercut, Putrefy, Comet, Falling Star, Gamma Blast, Defy, Know Thy Place, Sucker Punch, Leg Sweep, and Go for the Eyes when the target intends to attack. LS03678 step 531, Dark Shackles: C# 23, Rust 32; LS03695 step 191, Uppercut: C# 5, Rust 8.
  - Left open: LS02650 step 113 (Rain Shot's kill gives candidate 10 = 0 in C#, 4 in Rust); Hotfix candidate 9 (LS03695 step 191); Iteration power 6; Pael's Flesh counter; Hatch/Strength order (LS03796 step 417); Slippery Bridge's pool mark order (LS03698 step 407).
- **Fresh-seed sweep LS03940–LS04227 (288 seeds; 0.2–1.0% before, 0.2–0.4% after)**. Fixes (adapter only):
  - Lethality's first-attack bonus is in the hand preview (`LethalityPower.ModifyDamageMultiplicative`: a card in hand passes `num2 = 0`). The engine applies it only to a card on the Play pile. LS04154 step 285: Strike 9, Rust 6.
  - Rain Shot hits every other hittable enemy with its preview damage on the target (`RainShot.OnPlay`). Kills from that splash join candidate 10's skip list. LS03948 step 477: C# 16, Rust 28. This also fixes LS02650 step 113 from the baseline (C# 0, Rust 4).
  - Iteration power 6 = a Status card drawn this turn (`StatusDrawnThisTurn`; the engine's `status_cards_drawn_this_turn`).
  - Pael's Flesh off combat: a fight that ends on the enemy turn with the player alive still runs `SwitchSides`, so `TurnNumber` is one higher (LS03981 step 891: 12, Rust 11). On a player death the turn number stays.
  - Well-Laid Plans (v0.111.0+) keeps the whole hand (`ShouldFlush` false), as in the engine. Header 32 now counts it (LS03981 step 220: C# 9, Rust 3).
  - Pael's Eye is Active on the player's turn until a non-auto card is played (the engine's extra-turn check), and 6 = `UsedThisCombat` (relic counter bit 0). LS03999 steps 269/327.
  - Tools of the Trade's turn-start discard names its power as the selection source (LS04147 step 264).
  - Mad Science's block variant goes through Dexterity and Frail (the engine card has `base_block` 0). LS03995 step 516: C# 6, Rust 8.
  - Header 32's Bounce count includes replays (a Glam Bounce finishes twice). LS03967 step 709.
  - **State divergence left open**: LS04159 floor 43 (C# Fabricator, Rust Scrolls of Biting). After a Battleworn Dummy fight that ended in the same step, C# had `normalEncountersVisited` 2 (room stack back to EventRoom), Rust 1. A temporary C# print confirmed it. A Dense Vegetation fight does not do this (LS03365), and the decompilation only marks visits at room count 1. This happened once in about 1,000 seeds.
  - Left open: The Devil candidate 4/6 (LS04110 step 665, known draw-top count); Plating during a turn-start pick (LS03954 step 755); Pael's Flesh Active on the death frame.
- **Fresh-seed sweep LS04228–LS04515 (288 seeds; 0.1–0.7%; one interface stop, LS04486, fixed in the engine above)**. Adapter fixes:
  - Pael's Flesh's enemy-turn rule excludes Battleworn Dummy fights: its time limit ends the fight at the player's turn end, before `SwitchSides`. LS04239 step 538: C# 3, Rust 4.
  - Hardened Shell caps the all-enemy kill check too, not only the targeted one. LS04239 step 216, Wah Blast on Skulking Colony: C# 0 kills, Rust 1.
  - Left open: LS04254 step 536, energy and Pael's Flesh display during a turn-start pick (C# energy 4, Rust 3).
- **Fresh-seed sweep LS04516–LS04803 (288 seeds; 0.1–4.2%; one interface stop, LS04774, fixed in the engine above)**. Adapter fixes:
  - A melted wax relic gets no more hooks, `AfterRoomEntered` included, so its this-combat flag stays at its value at melt time. A melted Permafrost that had fired kept 6 = 1 for the rest of the run (LS04632, 431 frames). `PERMAFROST_USED` is no longer refreshed once it melts. The freeze is Permafrost-only: first applying it to every this-combat relic regressed Vambrace, which shows 0 once melted (LS04579, LS04721; 777 frames on the re-measure `fm`).
  - Relic room-entry grants are ranked only for powers present at the fight's first frame. A card's later Strength (Vajra in the relic list) jumped ahead of Dexterity once Stretch was used up (LS04631 step 625, 131 frames).
  - Obsidian Vice joins the end-of-turn passive damage: hand size × Damage to a random hittable enemy (C# `EndTurn.cs`, `Spread`). LS04591, monster 16–17 on most frames of the run.
- **Fresh-seed sweep LS04804–LS05091 (288 seeds; 0.2–8.3%; one interface stop, LS04869, fixed in the engine above)**. Adapter fixes:
  - Header 12 (combats won): a win the adapter saw in progress always counts, even when its identity matches the previous win. Two Nibbit fights with the same RNG counter, round and HP total counted once (LS04884 step 129: C# 6, Rust 5; then every later frame, 1098 frames).
  - Pael's Flesh off combat takes the finished fight's own `TurnNumber`. A fight that a turn-start effect ended is already on the next turn (LS04517 step 648: C# 15, Rust 14).
  - Upgraded Bone Shards' Block is the table's 12. The engine applies the upgrade in its handler and keeps `base_block` 9 (LS04833 step 550).
  - Void Form 8 = `cardsPlayedThisTurn` (counted from when it is applied, reset at turn start), 11 = plays still free (C# `Powers.cs`). LS04900 step 661. Left open: a 1-play gap at some turn starts (LS04900 step 681).
- **Fresh-seed sweep LS05092–LS05379 (288 seeds; 0.2–1.6%)**. Adapter fixes:
  - Velvet Choker shows this turn's started plays (`CardPlaysStarted`) whenever a fight is in progress (LS05326 step 481, 218 frames).
  - Philosopher's Stone Strength goes first only when it existed at the fight's first frame. A Decimillipede segment that died and revived got its Strength later from a move (LS05116 step 262, 150 frames).
  - LS05276 (state divergence) is fixed in the engine above: the event is pulled before Planisphere's heal.
- **Fresh-seed sweep LS05380–LS05667 (288 seeds; 0.1–0.5%; one interface stop, LS05384, fixed in the engine above)**. The event-pull reorder kept the 14-set baseline at 0.1–0.5% (`ev`). Adapter fix:
  - Philosopher's Stone Strength is recognized by instance: the Strength powers on enemies at the fight's first frame, dropped once they leave their creature. The engine's new power ID is the highest live ID + 1, so after the top IDs are removed a move's new Strength can get an ID no larger than the first frame's maximum, and the ID comparison moved it to the front (LS05482 step 503, Decimillipede Bulk). LS05116 stays clean.
  - Pael's Flesh off combat adds the enemy-turn `SwitchSides` only for a win at the enemy turn end (the engine flag above). A Cho Barbs Thorns kill during Entomancer's attack keeps the turn (LS05579 step 301: C# 7, Rust 8; 34 frames). LS03981 (Doom) and LS04239 stay clean.
  - Left open: LS05397 step 701 (state diff on one frame only). Cho Firm with arrows gains block twice, and a shuffle during the card opens Stratagem's pick (cause of the shuffle not traced). C# shows the pick after the first gain (block 6, Stretch still on), Rust after the whole card (block 10). The state after the pick is the same.
- **Fresh-seed sweep LS05668–LS05955 (288 seeds; 0.1–1.8%; one state divergence, LS05712, fixed in the engine above)**. Adapter fix:
  - The hidden draw pile is sorted by card key, then `CurrentUpgradeLevel` (C# `Observation.cs`), not by the upgraded flag. Two Dingy Daggers at levels 1 and 2 came out in pile order (LS05859 step 622, 26 frames).
- **Fresh-seed sweep LS05956–LS06243 (288 seeds; 0.1–0.5%; one interface stop, LS06144, fixed in the engine above)**. The Vambrace fix kept the 14-set baseline at 0.1–0.5% (`ew`).
- **Fresh-seed sweep LS06244–LS06531 (288 seeds; 0.1–0.4%; one interface stop, LS06338, fixed in the engine above)**.
- **Fresh-seed sweep LS06532–LS06819 (288 seeds; 0.1–0.3%; one interface stop, LS06608, and one state divergence, LS06721, both fixed in the engine above)**. The empty-shuffle fix kept the 14-set baseline at 0.1–0.5% (`ex`).
- **Fresh-seed sweep LS06820–LS07107 (288 seeds; 0.1–0.3%; no state divergence)**. The giant and reroll fixes kept the 14-set baseline at 0.1–0.5% (`ey`). Adapter fixes:
  - Pael's Tooth stays Normal during its obtain pick: C# sets `Disabled` from the stash count only in `UpdateCardList` after the selection (LS06338 step 196, LS06884 step 253).
  - Header 29 (card-removal price) drops relic modifiers once the run is over: `CreatureCmd.Kill` deactivates the dead player's hooks, and the finished-run screen shows the same (LS06825 step 665: C# 200, Rust 160 with The Courier). Lord's Parasol's free shop removal counts only after its pick; the engine bumps the count when it queues the pick (LS06869 step 448: C# 1, Rust 2). This also covers the earlier open note on LS03378.
  - During Knowledge Demon's enemy-turn curse pick, C# reads this turn's history on the enemy side: no attack this turn, so Ripple Basin's 4 block is in the end-turn preview (LS06850 step 336), and the turn's discard count is 0. This covers part of the open Knowledge Demon note.
  - Left open: Ice Lance and other orb-channeling cards in a Fool run. The adapter has no C# `OrbFx` (candidate 9, the Frost passive block a channel adds; LS06841 step 799, 35 frames).
- **Fresh-seed sweep LS07108–LS07395 (288 seeds; 0.0–0.2%; one interface stop, LS07380, and one state divergence, LS07334, both fixed in the engine above)**.
- **Fresh-seed sweep LS07396–LS07683 (288 seeds; 0.1–0.7%; one state divergence, LS07499, fixed in the engine above)**. The event-gold and Debt fixes kept the 14-set baseline at 0.1–0.5% (`ez`).
- **Fresh-seed sweep LS07684–LS07971 (288 seeds; 0.1–0.3%; one interface stop, LS07720, fixed in the engine above)**. Adapter fixes:
  - Gold glow for Evil Eye and Forgotten Ritual (a card exhausted this turn), Impatience (no Attack in hand), Spite (unblocked damage taken this turn), Bubble Bubble and Dismantle (a hittable enemy with Poison or Vulnerable), from each card's `ShouldGlowGoldInternal` (LS07498 step 390).
  - NoBlock zeroes the hand block preview, the enchantment's bonus included (LS06872 step 843: C# 0, Rust 2).
  - A Skill that Master Planner marked shows Sly (`CardCmd.ApplyKeyword`; the engine's `sly_this_combat`). LS07507 step 661.
  - The C# host records select info only for `CardSelectCmd` methods that take `CardSelectorPrefs`; `FromHandForUpgrade` (Armaments) has none, so its prompt has no source, generic prompt or method (LS07507 step 656).
  - Conductor's Baton's this-turn flag counts the fight's final play: the card that won the fight can trigger it after the last decision frame (LS07892 step 452, 24 frames).
  - A picked deck card in a deck selection shows its enchantment id, like deck cards (Preserved Fog's removal, LS07786 step 434).
  - Header 29's death check reads the run and combat state: the ending marker can still read Playing on the game-over frame (LS07786 step 783).
- **Fresh-seed sweep LS07972–LS08259 (288 seeds; 0.1–0.2%; no state divergence)**. Adapter fixes:
  - Florescence's v0.114.0 pick (`FromHand` with `TransformSelectionPrompt`) shows the transform prompt (LS08029 step 212, 22 frames).
  - The threshold stuns (Plow, Shriek: HP at or below the stacks) count the candidate's total damage on its target, follow-up damage included, as C# `FoeHpLoss` does. Wah Cho's 3 plus a 7 follow-up broke Ceremonial Beast's Plow 160 (LS07995 step 190: C# 0 loss, Rust 20).
- **Fresh-seed sweep LS08260–LS08547 (288 seeds; 0.0–0.3%; no state divergence)**. The adapter's threshold-stun fix brought the 14-set baseline to 0.0–0.4% (`fb`). Left open: Ripple Basin shows Active on the game-over frame in Rust only (LS08367 step 744).
  - Adapter fixes found here: Aim power feature 8 (above), Stretch power feature 9 = `gaveBonusBlock` while its card's play is open (LS08276 step 406), and header 32 counts no Myte or Mecha Knight hand cards when an extra turn follows (LS08530 step 297). Left open: LS08530 step 374, card candidates' loss on a Pael's Eye turn (C# 0, Rust 20; the C# `_lossAfterNoExtra` path).
- **Fresh-seed sweep LS08548–LS08835 (288 seeds; 0.0–0.3%; one state divergence, LS08575, fixed in the engine above)**. The Aim fix kept the 14-set baseline at 0.0–0.4% (`fc`).
- **Fresh-seed sweep LS08836–LS09123 (288 seeds; 0.1–0.4%; one one-frame state diff, left open)**. The Doom fix kept the 14-set baseline at 0.0–0.4% (`fd`). Left open: LS09067 step 981. A turn-start Stratagem pick opens partway through Mayhem's auto-played Wah Cho: in C# after its attack (Queen 262) and before Violent Chord's `AfterCardPlayed` 9; in Rust after Violent Chord (253). The state after the pick is the same. Same family as LS05397.
  - Adapter fixes found here: Sovereign Blade's `CalculatedBlockVar` (0 + Parry × 1) still runs `ModifyBlock` in the hand preview, so Dexterity shows (LS08904 step 760: C# 3, Rust 0); Fetch glows until played this turn (`HasBeenPlayedThisTurn`, LS08904 step 784).
- **Fresh-seed sweep LS09124–LS09411 (288 seeds; 0.1–0.4%; no state divergence)**. Adapter fix: Orbit shows `DisplayAmount` 4 − energySpent % 4, `EnergyVar` 4, and its internal `energySpent` / `triggerCount` (the engine keeps the spent total in the counter; LS09147 step 659, 36 frames). Left open: LS09147 step 183, a CARDMOD:COPY on a Vexing Puzzlebox card in Rust only.
- **Fresh-seed sweep LS09412–LS09699 (288 seeds; 0.0–0.4%; no state divergence)**. Adapter fixes: gold glow for Go for the Eyes (a hittable enemy intends to attack) and FTL (fewer than `PlayMax` plays finished this turn), LS09487 / LS09580; the Dark Shackles / Strength swap only for the shackle's own Strength loss: a later positive Strength (Enrage) that got the next power id kept its order (LS09530 step 779).
- **Fresh-seed sweep LS09700–LS09987 (288 seeds; 0.0–0.5%; one state divergence, LS09932, fixed in the engine above)**.
- **Fresh-seed sweep LS09988–LS10275 (288 seeds; 0.0–0.2%; one state divergence, LS10130, fixed in the engine above)**. The Sovereign Blade fix brought the 14-set baseline to 0.1–0.3% (`fe`). Left open (not analysed): LS10001 step 712, a one-frame state diff on the game-over frame (C# still lists a Spectral Knight and the combat piles, Rust neither).
- **Fresh-seed sweep LS10276–LS10563 (288 seeds; 0.1–0.4%; no state divergence)**. The Rage fix kept the 14-set baseline at 0.1–0.3% (`ff`). Adapter fixes: a Swipe-stolen card that is not yet reclaimed is out of the deck (C# removes it), so a generated card of the same id is no CARDMOD:COPY (LS10550 step 242; also LS09147 step 183 and LS09845 step 212, the earlier open note); an out-of-hand cost is floored at 0 like `GetWithModifiers` (Banshee's Cry's combat reductions, LS10514 step 648).
- **Fresh-seed sweep LS10564–LS10851 (288 seeds; 0.1–5.0%; one interface stop, LS10839, fixed in the engine above; the 5.0% set was that seed)**. The adapter COPY and cost fixes kept the 14-set baseline at 0.0–0.3% (`fg`).
- **Fresh-seed sweep LS10852–LS11139 (288 seeds; 0.1–0.3%; no state divergence)**. The Curl Up fix kept the 14-set baseline at 0.0–0.3% (`fh`). Fixes: Unrest Site's options carry `UnrestSite.CalculateVars`' `Heal = MaxHp - CurrentHp` (engine `vars_fn`, display only; LS10887 step 28; test `dispatch.rs` `unrest_site_options_carry_the_missing_hp_as_heal`); in the adapter, a Strength created by a positive `TemporaryStrengthPower` (Setup Strike, Flex Potion, Coordinate, Reptile Trinket, Feeding Frenzy) lists before it, since `BeforeApplied` applies the Strength first (LS10590 step 252).
- **Fresh-seed sweep LS11140–LS11427 (288 seeds; 0.1–0.3%; no state divergence)**. Adapter fix: Pact's End glows once the Exhaust pile holds `Cards` cards (LS11308 step 666). Left open: LS11396 step 631, an enemy's end-turn `most` estimate (C# 49, Rust 50).
- **Fresh-seed sweep LS11428–LS11715 (288 seeds; 0.0–0.2%; two state divergences)**. LS11458 is fixed in the engine above. LS11706 is fixed in the engine below (Afterimage).
- **A Juggling clone keeps the Swift its card spends** (LS12193 step 557, an interface stop on the fresh set `gn8` at step 611: after the turn's 3rd Attack, a Swift Strike Fool, the Juggling clone in hand had a disabled-Swift record in Rust only, so its later play drew no cards and the hands parted). v0.113+ `JugglingPower.AfterCardPlayed` (`MegaCrit.Sts2.Core.Models.Powers/JugglingPower.cs`) clones the card before the card's own `Swift.AfterCardPlayed` (`MegaCrit.Sts2.Core.Models.Enchantments/Swift.cs`) disables it in the same `Hook.AfterCardPlayed` pass, because powers come before card enchantments in `IterateHookListeners`. Fix: `hooks::juggling_after_card_played_v0113` drops the pending Swift / Sown disable on the clones, as the Music Box clone already does. Test `enchantment_hooks.rs` `a_juggling_clone_keeps_the_swift_its_card_spends` (fails without the fix). Post-fix: LS12193 runs to the end (718 steps, no state divergence). In the adapter, Juggling's `attacksPlayedThisTurn` (feature 8) reads the power's own counter, which `BeforeCardPlayed` advances and `AfterSideTurnEnd` clears: 0 at an enemy-turn Knowledge Demon selection (LS12193 step 377), and counting an attack that is still resolving (step 688). LS12193 then has no diff frames.
- **A Toy Box melt comes before the victory heal** (LS12478 step 590, a state divergence on the fresh set `go8`: after the Soul Nexus fight the player had C# 47/96, Rust 59). The Toy Box's 3rd combat melted the wax Meat on the Bone in `ToyBox.AfterCombatEnd` (`MegaCrit.Sts2.Core.Models.Relics/ToyBox.cs`), and `CombatManager.EndCombatInternal` (`MegaCrit.Sts2.Core.Combat/CombatManager.cs`) runs `Hook.AfterCombatEnd` before `Hook.AfterCombatVictory`, so Meat's `AfterCombatVictoryEarly` heal never ran. Rust fired the victory walk first and melted only on the run side afterwards. Fix: `relic_effects::toy_box_melt_victim` names that combat's melt victim, and `combat_loop` melts it only around the victory dispatches (the run side still owns the melt and the count). Test `relic_effects/tests.rs` `a_toy_box_melt_comes_before_the_victory_heal`. Post-fix: LS12478 runs with no diff frames. The first version kept the victim melted through the combat-end hooks too, which skipped a melted Art of War's own `AfterCombatEnd` reset (`ArtOfWar.cs`; C#'s listener snapshot still visits it) and left its this-turn flag set into the next combat (baseline `fl11`: LS02788 step 390, 387 frames, 3.2%); with the victim back for the end hooks LS02788 and LS02789 match the earlier baseline again.
- **Skittish grants its block before any auto-played card's select** (LS12369 step 88, a one-frame state diff on the fresh set `go4`: at Distilled Chaos's Wah Ki pick the Phantasmal Gardener had C# 7 block, Rust 0). LS07499's fix covered only the turn-start batch; `combat_loop::park_auto_play_finish` now grants the latched Skittish block for every auto-played card that parks on a select. Test `skittish_gardener_block.rs` `skittish_block_shows_at_a_potion_auto_played_cards_selection` (fails without the fix). In the adapter, a select opened by a card a potion auto-played names that card as its source, as C#'s `info.Source` (the innermost model) does. Post-fix: LS12369 and LS07499 run with no diff frames.
- **Fresh-seed sweep LS11716–LS12003 (288 seeds; 0.0–0.3%; no state divergence)**. Adapter fixes: an enchanted card's block preview adds the enchant before the clamp at 0, `(base + enchant + Dexterity).max(0)` (LS11966 step 580); Feral Power shows `DisplayAmount` = Amount − `zeroCostAttacksPlayed` and that count as feature 8 (the engine's per-turn tally only advances on a redirect while Feral is held; LS11765 step 198).
- **The host's Rolling Boulder hits every enemy at once** (LS12721 step 417, an interface stop on the fresh set `gp6`: C# ended the Kaiser Crab fight at turn start, Rust left the Rocket at 6 HP behind 99 block). The AlphaDefect host runs the game with `TestMode.IsOn` (`Bootstrap.cs` `TestMode.TurnOnInternal`; `FidelityPatches.cs` turns it off only for five reward and shop methods), so `RollingBoulderPower.AfterPlayerTurnStart` (`MegaCrit.Sts2.Core.Models.Powers/RollingBoulderPower.cs`) takes its test-mode branch: one `CreatureCmd.Damage` over every hittable enemy, whose kills die after the last hit. The Rocket is hit before the Crusher's death gives it `CrabRagePower`'s block. Rust follows the real game's rolling order (one call per enemy, kept as the default; test `rolling_boulder_kills_each_enemy_before_it_reaches_the_next`). Fix: a host flag `RunState::host_test_mode` → `CombatState::host_test_mode`, set only by the adapter, picks the single-call branch. Test `aoe_kill_timing.rs` `a_test_mode_host_rolls_the_boulder_over_every_enemy_at_once`. Post-fix: LS12721 runs to the end with no diff frames.
- **Fresh-seed sweep LS12580–LS12867 (288 seeds; 0.1–0.3%; one interface stop, LS12721, fixed above)**.
- **Fresh-seed sweeps LS12004–LS12291 and LS12292–LS12579 (576 seeds; 0.0–1.0%; three state divergences, LS12193, LS12369 and LS12478, fixed above)**. The baseline before these fixes held 0.0–0.3% (`fk`). The sweep scripts' non-terminal count only matched `LS0` lines from LS10000 on; rescanning every log found no stop beyond the four already fixed (LS10130, LS10839, LS11458, LS12193).
- **Fresh-seed sweep LS12868–LS13155 (288 seeds; 0.1–0.2%; no state divergence)**. The baseline after the LS12193–LS12721 fixes held 0.1–0.3% except `fl11` (3.2%), the Toy Box regression fixed above. Adapter fix: Meat on the Bone's Active is the status of its last HP change, not a fresh check: C# `MeatOnTheBone` sets it in `BeforeCombatStart` (Active only), refreshes it in `AfterCurrentHpChanged` while combat runs, and clears it only when the victory heal runs, so an unhealed win keeps it Active after the fight, and a Max HP loss with no HP change leaves it as it was. When the HP and the Max HP both change in one step the adapter rechecks with the current Max HP: the order varies by move (baseline `fm7`, LS02694 step 570: the Max HP went first and C# shows Normal), so LS12919 step 569 (the hit went first, 64/92 → 44/86, C# Active) stays open, 18 frames. Stone Calendar is not yet Active at a turn-start pick, since the host runs its `AfterSideTurnStart` after the pick (LS12993 step 348, LS02809 step 359). Second Wind's per-card block preview takes Dexterity and Frail (the kernel keeps no `base_block` for it; LS12897 step 482). Left open: LS12986 step 288, Serpent Form's share in a two-enemy debuff card's damage estimate (`cand_feat` 6: C# 4, Rust 2). Left open: LS12889 step 255, the end-turn damage estimate after a play that kills The Obscura with a Parafright up (`cand_feat` 10/11: C# 28, Rust 12).
- **Song Bow's Aim lands before a later Ringing Triangle's RetainHand** (LS13220 step 497, an observation diff on the fresh set `gr3`, 68 frames: C# listed Aim, then RetainHand; Rust the reverse). Both relics apply their powers in `AfterRoomEntered` (`MegaCrit.Sts2.Core.Models.Relics/SongBow.cs`, `RingingTriangle.cs`), which walks the relics in order, but Rust fired the Triangle by itself before every room-entry relic on its `before_combat_start` channel. Fix: `combat_loop::start_combat` fires the room-entry relics that sit ahead of a live Ringing Triangle first (`room_entry_relics_before_triangle`; Philosopher's Stone keeps its place, since the adapter orders its enemy Strength itself). Test `v0113_fool_core.rs` `song_bow_aim_lands_before_a_later_ringing_triangle` (fails without the fix). Post-fix: LS13220 has 5 diff frames.
- **Fresh-seed sweep LS13156–LS13443 (288 seeds; 0.1–0.7%; no state divergence)**. The baseline `fm` held 0.0–0.3% except `fm7` (0.5%, the Meat on the Bone same-step regression, fixed above).
- **Fresh-seed sweep LS13444–LS13731 (288 seeds; 0.1–0.2%; no state divergence)**. The baseline held 0.0–0.3% (`fn`). Adapter fix: Toric Toughness's unfloored block (its `DynamicVars.Block` after Frail, e.g. 7 × 0.75 = 5.25) was cached by power id and count, and power ids are reused, so an earlier fight's 5.0 came back (LS02697 step 759; LS02795 step 601); the cache is now keyed by fight. Left open: LS13175 step 568, the end-turn loss estimate after Leg Sweep on an Artifact enemy (`cand_feat` 10/11: C# 67, Rust 80; the gap matches Leg Sweep's block).
- **A Battleworn Dummy fight won at entry counts as a visited normal encounter** (LS13967, an interface stop on the fresh set `gt10` at step 587: C#'s floor-40 fight was The Lost and Forgotten, Rust's Owl Magistrate; the same cause as the LS04159 divergence left open above). Its first diff is header 18 (`normalEncountersVisited`, C# 3, Rust 2) at step 581, right after a Setting 1 fight that ended in the step that started it. C# `RunManager.EnterRoomInternal` (`MegaCrit.Sts2.Core.Runs/RunManager.cs`) calls `MarkRoomVisited` only when `State.CurrentRoomCount == 1` after `room.Enter` returns. A resuming event fight already won by then has popped back to the EventRoom, so its Monster-type combat room (`BattlewornDummyEventV1Encounter.RoomType`) is counted and the next normal fight pulls the one after. A fight that asks for a decision first was checked while the stack was 2, and a non-resuming one (Dense Vegetation) never pops. Fix: `run_manager` bumps `monster_combats_this_act` for a resuming event fight that is won when built. Test `run_manager.rs` `an_event_fight_won_at_entry_counts_as_a_visited_normal_encounter` (fails without the fix). In the adapter, header 21 records that fight from the finished combat's Battle Friend (no frame shows its request). Post-fix: LS13967 and LS04159 run to the end with no diff frames.
- **Fresh-seed sweeps LS13732–LS14019 and LS14020–LS14307 (576 seeds; 0.0–0.2%; one interface stop, LS13967, fixed above)**.
- **Fresh-seed sweep LS14308–LS14595 (288 seeds; 0.0–0.5%; no state divergence)**. The baseline held 0.0–0.3% (`fo`, after the Battleworn Dummy fix).
- **Category audit (after LS14595).** Instead of waiting for seeds, each bug class found in this loop was checked against the whole decompilation:
  - *Room-entry order.* C# relics with `AfterRoomEntered` that act in a combat room (`MegaCrit.Sts2.Core.Models.Relics/*.cs`) against the engine's room-entry list (`dread::is_room_entry_relic`): Ghost Seed (Ethereal) and Stone Cracker (upgrades off `CombatCardSelection`) were missing, and outside a Dread combat the list was not fired first at all, so a `BeforeCombatStart` relic power (Snecko Eye's Confused, `SneckoEye.cs`; Wuppy) obtained earlier was listed before a later Vajra's Strength. Fix: `combat_loop::start_combat` fires every room-entry relic (Philosopher's Stone only in a Dread combat, as before) ahead of the rest of `before_combat_start`. Tests `v0113_fool_core.rs` `room_entry_strength_lands_before_a_combat_start_confused` (fails without the fix); `v0113_dread_dominions.rs` `player_dominion_powers_sit_between_room_entry_and_combat_start_relics` now expects that order without a dominion too.
  - *Effects owed before a select.* C# `AfterAttack` listeners (Vigor, Gigantification, Aim, Quietus, Skittish, Bone Flute; Suck and Painful Stabs are monster attacks; Flatten is Osty's): Vigor and Gigantification were already spent in `request_card_choice` for every card on the Play pile and Aim/Quietus at each arrow attack's end, but Skittish's block only at three park points. `request_card_choice` now grants it too (a no-op inside an open hit).
  - *Id-keyed caches.* Every adapter global (`src/obs/*.rs`, `src/*.rs`): the only cache keyed by a reusable power id was Toric Toughness's, fixed above; the others key by floor. In the engine only `FoolState::aim_spent` holds a power id, and it checks the instance is still live.
  - *Room-stack counters.* C# reads `CurrentRoomCount` / `BaseRoom` in `RunManager` (visit marking, fixed above), Winged Boots, Maw Bank, Planisphere and Dowsing; the engine's event fights do not go through the map-move room-entry dispatch, so Maw Bank and Planisphere do not fire again there.
  - Post-audit check: the 14-set baseline held 0.0–0.3% (`fp`) and fresh seeds LS14596–LS14739 (144 seeds) 0.1–0.2%, with no state divergence.
- **Exploration sets (LX seeds, `lockstep_explore.py`: the lockstep driver plus `--eps`, a chance of a uniform random legal action; 192 seeds over ascension 0/5/10, temp 1–2, eps 0–0.1; 0.0–0.2%, no state divergence, two interface stops).** The parity target is ascension 10; both stops are ascension-independent (LX00057 ran at ascension 10, temp 2).
  - Foul Potion in combat names no target: C# `FoulPotion.TargetType` is `AllEnemies` during combat (`MegaCrit.Sts2.Core.Models.Potions/FoulPotion.cs`); the engine spec says Self, so the adapter's candidate gave it the player as target (LX00010 step 237, LX00057 step 698). Adapter fix.
  - Foul Potion can be thrown from the map right after a shop: C#'s `CurrentRoom` stays the `MerchantRoom` until the next room entry, so `PassesCustomUsabilityCheck` holds and `OnUse` grants its 100 gold there too (LX00010 step 480: C# offered it, Rust did not). Fix: `run_manager::potion_usable_out_of_combat` allows it in `MapChoice` while the current room is a shop (not the Fake Merchant). Test `run_manager.rs` `foul_potion_can_be_thrown_from_the_map_after_a_shop` (fails without the fix). Post-fix: LX00010 runs to the end (its only diff is Trial's unseeded `EntrantNumber`), LX00057 with no diff frames.
- **Exploration sets at ascension 10 (LX00192–LX00383, 192 seeds; temp 1.5–3, eps 0–0.1; 0.0–0.2%; no state divergence or stop).** Adapter fixes: Pael's Flesh stays Active on the death frame from turn 3 (`PaelsFlesh.cs`: a lost fight runs no `AfterCombatEnd`; LX00249 step 339, the item left open earlier); header 32 counts every `CardPlayFinished` of Thrumming Hatchet, Bolas and Bounce this turn from the engine's event log, so a Distilled Chaos replay of a Bounce counts (LX00200 step 380: C# 2, Rust 1). LS03967 (the Glam Bounce case) stays clean.
- **Exploration sets at ascension 10 (LX00384–LX00575, 192 seeds; 0.1–0.2%; no state divergence or stop).** The baseline after the Pael's Flesh and header-32 fixes held 0.0–0.3% (`fq`).
- **Coverage-forced exploration (LX01000–LX01239, 240 seeds, ascension 10).** `lockstep_explore.py --cover FILE` reads the C# action labels (card reward picks, shop buys, relic/potion claims, event options incl. Ancient relic picks), keeps a persistent count of every item taken, and takes an offered item never taken before (at most 8 per run, `--max-forced`); `--targets` takes named items whenever offered; `--replay FILE` re-runs a seed along its recorded tape. The first sets ran at 5.9% and 10.5% diff frames (new relics), with three interface stops:
  - *Happy Flower counts its turn in `BeforeSideTurnStart`* (LX01185 step 544, then step 562: C# had one more energy and offered cards Rust did not). v0.114 `HappyFlower.BeforeSideTurnStart` (`MegaCrit.Sts2.Core.Models.Relics/HappyFlower.cs`) advances `TurnsSeen` before the hand draw and `AfterPlayerTurnStartEarly` grants; the engine advanced it in the grant pass, so a fight a drawn card ended (Hellraiser playing a drawn Strike) never counted the turn and the counter ran one behind. Fix: `relic_effects::happy_flower::happy_flowers_before_side_turn_start_v0114`, called from the player's `before_side_turn_start`. Test `v0114_fool.rs` `happy_flower_counts_the_turn_before_the_hand_draw_on_v0114`. Post-fix: LX01185 runs to the end with no diff frames.
  - *Sea Glass's grid confirm* (LX01048 step 226): the engine closes an optional grant grid with `GrantDeckCard { idx: options.len() }`; the adapter turned it into a card pick, and named no source (C#: Sea Glass, its own prompt). Adapter fix.
  - *Offered cards keep their stamped enchantment* (LX01028 steps 77, 79, 99): a Choose-a-Card option (Brain Leech's Share Knowledge) lost Fresnel Lens's Nimble, and an offered card's block preview now adds Nimble. Adapter fix.
  - Adapter fixes for relics first seen here: Wuppy (counter = `CurrentHp`, feature 9 = `MaxHp`, Disabled at 0; its live pet takes powered hits before block in the end-turn estimate, `EndTurn.cs` `Loss`; the Restore rest option shows the missing HP; LX01035), Pumpkin Candle (`KindleCount` from the run counter, LX01042), Silken Tress (Disabled once used, LX01010).
- **Coverage-forced exploration round 2 (LX01240–LX01479, 240 seeds; 0.1–4.7%, the high sets from Wongo's Mystery Ticket).** Re-running round 1 along its tapes after the fixes above brought every set to 0.0–0.5%; Bath Robes (Disabled once used; Active on the boss's parent node like Pantograph, `BathRobes.cs`; LX01203) was fixed in the adapter from that re-run.
  - *Wongo's Mystery Ticket keeps counting after its payout*: C# `WongosMysteryTicket.AfterCombatEnd` increments `CombatsFinished` unconditionally, so `DisplayAmount = 5 - CombatsFinished` goes negative after the payout (LX01282 step 480: C# −1); the engine latched its counter at −1. Fix: the paid-out encoding is `-(CombatsFinished + 1)` and keeps counting (`relics/event_reward.rs`, test `listener_wongos_mystery_ticket_grants_three_relics_after_five_combats` updated). In the adapter the relic shows `5 - CombatsFinished`, a counter while positive, and IsUsedUp / Disabled after the payout (LX01282 step 273). Post-fix: LX01282 runs with no diff frames (665 before).
  - Left open: LX01319 step 614, a known draw-top position (`Zone.DrawTop1`) the adapter drops during Beat Down's auto-played Wah Ki picks (3 frames; no game-state difference).
- **Coverage-forced exploration round 3 (LX01480–LX01719, 240 seeds; 0.0–0.6%; no state divergence or stop).** The baseline after the Happy Flower and Wongo's Mystery Ticket engine fixes held 0.1–0.2% (`fr`). Adapter fix: the out-of-combat encoder's empty combat state defaulted to game version v0.107.1, so version-gated card rules were wrong on deck and reward frames (Haze listed as Sly, which v0.111.0 dropped: `Models.Cards/Haze.cs`; LX01547 step 259, 80 → 6 frames); it now carries the run's version.
- **Coverage-forced exploration round 4 (LX01720–LX01959, 240 seeds; 0.1–0.5%; no state divergence or stop).** The baseline after the version fix held 0.1–0.2% (`fs`). Coverage grew 866 → 889 items over the round (823 → 862 the round before), so new items are now rare. Adapter fix: attack hit-count previews (`HitCount`, hand `CalculatedHits`, Wah Blast's two hits) pass `Hook.ModifyAttackHitCount`, as C#'s `HitCountVar.GetPreviewValue` does (Thumbscrew's +1 on a multi-hit attack; LX01751 step 312, Rhythm Strike, 51 → 0 frames). The engine already applies it when the card is played.
- **Targeted exploration (LX01960–LX02199, 240 seeds; 0.0–0.2%; no state divergence or stop).** Coverage reached 913 items. The Fool-pool cards never taken (`--targets`) were never offered either: Divine Shot and Lost Lute are Ancient-rarity, and Compost, Covering Fire, Enrapture, Ensemble, Self-Deprecate and Yoga are multiplayer-only (`cards/fool/mod.rs` notes; `FoolCardPool.cs`). The untracked shared relics (Bowler Hat, Lucky Fysh, Old Coin, The Courier: `IsAllowedInShops => false`) only come as combat or chest rewards, which the host collects without a decision, so the label-based coverage cannot see them. Single-player Fool's offerable items are effectively covered.
- **Scope from here on (2026-11-27).** State divergences (game state, RNG, action lists) are fixed; observation diffs that do not affect training are recorded here and left. Recorded, not fixed: end-turn loss estimates (LS12889 step 255, LS12986 step 288, LS13175 step 568, LX01007 step 300 and similar `cand_feat` 10/11 / creature 16–19 approximations); Meat on the Bone when HP and Max HP change in one step (LS12919 step 569); the known draw-top position during Beat Down's auto-played picks (LX01319 step 614); Trial's unseeded `EntrantNumber`.
- Not reproducible: Trial's `EntrantNumber` (event option 8) is rolled from `Rng.Chaotic` (unseeded, 101–999; `Trial.cs:213-215`), so the adapter keeps the canonical −1.

## 2026-12-05 자동 스캔 v3000_000000

풀 승천 10, v0.114.0, 형식 27, 체크포인트 3000의 greedy 정책을 사용했다. 수정 전 리비전은 시뮬레이터 `9b336e06`, 어댑터 `3944c6e`다. 체크포인트 SHA-256은 `e93963e3148baa96d52fea9b656d3a4760fb032f93c1ce51e9f9ca0dd9ec4fb8`이다. 아래 시드 번호에는 모두 `AUTOPAR` 접두사가 붙는다. 행동 번호와 스텝은 0부터 센다.

| 기록 | 시드·스텝 | 수정 전 C# / Rust | 수정 |
|---|---|---|---|
| AP3000-01 | 000025 · 737–746 | 여왕 HP가 737에서 140 / 136, 738에서 132 / 136 | 잃어버린 류트의 자동 사용 중 선택이 열리면 뒤에 있는 구렁이의 형상 훅도 대기시킨다. 응답 후 안쪽 카드와 바깥 카드의 피해 4를 각각 적용한다. |
| AP3000-02 | 000024 · 740 | 오한 후보 8–11열이 (5, 2, 13, 40) / (0, 0, 20, 33), 행동 5 / 9 | 적 둘에 대한 냉기 구체 두 개의 충전과 기존 구체 밀어내기를 미리 계산한다. |
| AP3000-03 | 000051 · 451 | 와 망치에 예리 0 / 3, 행동 0 / 5 | 울퉁불퉁한 망치 선택이 끝날 때까지 덱과 선택 목록 양쪽에 선택 직전 카드를 표시한다. |
| AP3000-04 | 000055 · 494 | 쥐어뜯기에 숙련 0 / 3, 행동 7 / 0 | 목패의 다중 선택에도 같은 시점 규칙을 적용한다. |
| AP3000-05 | 000078 · 418 | 휴식 미리보기의 전투 전 회복 2 / 0, 행동 1 / 0 | C# 관측기가 소지 유물 전체에서 읽는 피가 담긴 병의 회복량을 녹은 밀랍 사본에서도 읽는다. |
| AP3000-06 | 000087 · 891 | 행복한 꽃 8열이 1 / 0, 행동 22 / 17 | 세 번째 턴 시작에 에너지 지급을 예약한 뒤 책략 선택 중에도 예약 상태를 표시하고 실제 지급 시 해제한다. |

수정 전 C# 행동 테이프로 재생한 4,572프레임에서 위 분기는 모두 C# 공개 관측 해시와 일치했다. 기존에 일치하던 프레임에서 새 해시 차이는 없었다. 같은 체크포인트로 `experiments/parity/run_tier1.py`를 다시 실행한 결과 여섯 시드 모두 종료까지 P0·P1이 0건이었다. 기존 P2 관측 차이 18프레임은 남았다. 수정 전후 시드별 결과는 `experiments/parity/auto_scan/v3000_000000/recheck_0905/{before,after}/runs.jsonl`에 있다.

## 2026-12-05 Vast v800 패리티 재검증

풀 승천 10, 형식 27, C# greedy 행동을 두 엔진에 적용했다. 시드 번호의 접두사는 모두 `VASTPAR`다. 체크포인트 `run9_v3/keep/v800_ema.pt`의 SHA-256은 `d4b19c8af883d15d3b883fc67d4d5c8c47112123008c059ce63c1efefc8b3492`다.

| 기록 | 시드·스텝 | C# 기준과 수정 |
|---|---|---|
| V800-01 | 000039 · 778–779 | 메아리의 형상으로 초 키를 두 번째 사용할 때 스트레칭 44가 다시 적용된다. 두 사용의 방어도 합은 110이고 남은 스트레칭은 44다. Rust는 66과 88이었다. 재사용 시작 시 스트레칭을 다시 기록하고 후보 미리보기에도 메아리의 형상 횟수를 포함했다. |
| V800-02 | 000105 · 552 | 미니어처 텐트로 휴식 후 다음 행동을 고를 때 C# 화면 번호는 7이다. Rust는 나가기 행동이 상점과 공용이라 8을 기록했다. 휴식처 단계에서 나가기 후보를 인코딩할 때 화면 번호 7을 유지한다. |
| V800-03 | 000510 · 524, 000519 · 548 | 수정구에서 용암 램프가 카드 보상을 강화했다. C#은 전투 방에서만 강화한다. 미니게임 보상을 생성하는 동안 이벤트 방 문맥을 복원했다. |
| V800-04 | 000944 · 596–616 | 영웅적인 확보가 실험체에 21 피해를 준 뒤 사슬낫의 6 피해가 처치했다. C#에서 처치의 출처는 카드가 아니므로 화살 회수로 에너지를 얻지 않는다. Rust가 추가 지급한 4 에너지가 616번째 행동 목록까지 전파됐다. 사망 훅에 피해 출처를 전달했다. 후보 12열은 C# 관측기의 유물 피해를 포함한 처치 예측에 맞춰 4로 계산한다. |
| V800-05 | 000069 · 271 | 파엘의 살점의 추가 에너지는 최대 에너지에 포함된다. 책략 선택이 열렸을 때 C#은 4, Rust는 3이었다. v0.114.0에서는 에너지 초기화에 반영하고 이후 턴 시작 훅에서 중복 지급하지 않는다. |
| V800-06 | 000071 · 525, 000389 · 659, 000307 · 633 | 넘어간다의 처치 후 광역 피해, 빗발치는 사격의 확산과 폭발성 화살의 합산 피해, 폭발 피해와 턴 종료 확정 피해가 함께 처치하는 경우를 후보 10–11열에 반영했다. |
| V800-07 | 000148 · 388, 489, 000656 · 807, 000991 · 452 | 반복 사격의 타격 횟수가 0이면 폭발성 화살도 발동하지 않는다. 후보 6열은 11에서 C# 값 0으로 바뀌었다. 타격 횟수가 양수이고 직접 피해가 0일 때는 폭발 피해를 포함하며, 처치 판정에 단단한 껍질의 남은 HP 손실 한도를 적용한다(000148 · 170, 000613 · 148–150). |
| AP3000-03 재검증 | 000027 · 628, 000099 · 627 | 다중 마법부여 선택 중 와 망치의 차이는 09:05 수정이 있는 트리에서 재현되지 않았다. 두 시드 모두 수정 전 재검증부터 정책 분기가 0건이었다. |

09:05 트리와 최종 빌드에서 동일한 36개 시드를 비교했다. 27,025 → 27,446프레임, 상태 차이 18 → 0, 행동 목록 분기 3 → 0, 지정한 네 서명의 정책 분기 22 → 0, 전체 정책 분기 37 → 5였다. 최종 빌드는 36개 모두 종료했고, 공통 구간에서 새로 달라진 프레임과 새 정책 분기 스텝은 각각 0개였다. 시드별 결과는 워크스페이스의 `experiments/parity/vast_v800_1008/recheck_v800.tsv`에 있다.

릴리스 실행 파일 SHA-256은 `ea518034f3d718aec647850571c8b7750c63ccc9a9559a38316458278881ca92`, C# DLL은 `d23c6ffd1548188bf67cfa8c25b5eb77b2ace1be079fc0b595d76ef8bfb23eda`다. 새 단위 테스트 `vast_v800_oracle_witnesses`는 C#이 선택한 행동을 열 시드에서 재생하고, 해당 스텝의 화면 번호·토큰·후보 값을 직접 검사한다. Tier-0의 `PL00029` 스텝 435는 기존 예외의 Rust 해시가 C# 해시와 일치하게 되어 그 예외 한 건을 제거했다.

아래 명령은 워크스페이스 루트에서 동일한 시드 집합을 재검증한다. 모델과 실행 환경은 Tier-1 감사 때와 동일해야 한다.

```bash
scan=experiments/parity/vast_v800_1008
seeds=$(python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(",".join(dict.fromkeys(s["p0_seeds"] + s["p1_seeds"])))' "$scan/summary_all.json")
/tmp/lrank-env/bin/python experiments/parity/run_tier1.py --ckpt "$scan/v800_ema.pt" --seeds "$seeds" --out-dir "$(mktemp -d)"
```

### 마지막 정책 분기 5건

같은 체크포인트로 재현한 다섯 분기는 형식 27 관측 인코더에서 발생했다. 아래 값은 같은 스텝에서 수정 전 Rust와 실행 중인 C#을 비교한 결과다. 스텝은 0부터 센다.

| 시드 | 스텝 | 관측 | 수정 전 Rust | C# 기준 |
|---|---:|---|---|---|
| VASTPAR000190 | 621 | 적 토큰 18열, 묵직한 사격의 조준 배율을 포함한 손패 최대 피해 | 136 | 199 |
| VASTPAR000232 | 395 | 플레이어 능력 토큰 순서 | 포위됨 → 조준 12 | 조준 12 → 포위됨 |
| VASTPAR000285 | 613 | 적 토큰 18·19열, 본능이 부여된 얼빠진 사격을 포함한 최대 피해와 처치 가능 여부 | 31, 0 | 54, 1 |
| VASTPAR000725 | 782 | 동기화 후보 9열, 냉기 구체의 턴 종료 방어도 증가량 | 0 | 1 |
| VASTPAR000864 | 805 | 적 토큰 18·19열, 본능이 부여된 발목 사격을 포함한 최대 피해와 처치 가능 여부 | 67, 0 | 99, 1 |

- C#의 `EndTurn.cs::KnapForFoe`는 화살을 회수할 수 있으면 대상과 출처 카드가 설정된 피해 미리보기를 읽는다. Rust는 화살이 없을 때 기본 피해로 다시 계산하면서 묵직한 사격의 조준 배율과 본능의 피해 배율을 누락했다. 회수 후 사격을 평가할 때도 일반 카드와 같은 출처 문맥을 사용한다.
- 이야기꾼은 방 진입 시 조준을 12 부여한다. 관측 인코더가 이 최초 조준 인스턴스를 유물로 받은 능력으로 인식하도록 고쳐 포위됨보다 먼저 출력한다.
- C#의 `Defect.cs`는 동기화의 계산된 집중 증가량과 사용 횟수를 적용한 뒤 냉기 구체별 지속 방어도의 전후 차이를 합산한다. Rust 후보 9열에도 같은 계산을 적용했다.

다섯 시드 모두 수정 전후 같은 길이로 종료했다. Tier-1의 4,041프레임에서 P0는 0 → 0건, P1은 5 → 0건이었고, 수정 후 관측 배열 차이와 행동 순서 차이도 0건이었다. C# 행동 테이프와 해당 스텝의 오라클 값 8개를 Rust 회귀 테스트에 추가했다. 어댑터 릴리스 테스트는 수정 전후 각각 10건을 통과했다.

Tier-0은 골든 10런·7,871프레임을 통과했고 기존 허용 차이 12프레임을 유지했다. 어댑터 두 바이너리와 어댑터 테스트는 새로 빌드했다. 정책 테스트는 빌더에 준비된 실행 파일을 사용했다. 이 체크아웃에서 정책 테스트를 다시 빌드하면 `segment.rs`가 참조하는 `sts2_core::hashing::segment_content_hash` 심볼 누락으로 실패한다.

## Reproduce

**Historical C# boss replay (B01–B14).** Set P to `parity-1000`, `parity-1000-holdout` or `parity-1000-holdout-2` according to the seed lookup. Use the parity-instrumented C# headless DLL and the same game installation used to generate the combat specs. The host patch scripts are alongside `active.py`. On the configured benchmark pod the .NET executable lives at `/workspace/alphadefect/dotnet/dotnet`. The driver compares each normalized frame digest, applies its recorded action and reports the first divergence or terminal. The original pre-fix values remain in the panel files.

```bash
P=parity-1000-holdout-2
SEED=20012479
PARITY_SPECS="$PWD/fool-cloud/$P/corrected/reference-inputs.jsonl.gz" \
PARITY_TAPES="$PWD/fool-cloud/$P/corrected/replay-tapes.jsonl.gz" \
PARITY_DLL=/workspace/alphadefect/parity-player-fix/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll \
PYTHONPATH="$PWD/AlphaDefect-Public/python" \
python3 fool-cloud/parity-1000/active.py run /tmp/fool-combat-retest "seeds=$SEED"
cat /tmp/fool-combat-retest/result*.jsonl
```

**RV1 full run (R01–R16).** This local replay follows the C# choices and compares public run fields, screen and action identity. It stops explicitly on an ambiguous remapping. For the independent greedy-policy comparison, use the benchmark pod with the checkpoint above, set `STS2_RUST_BIN` to the adapter binary and run `compare_policy.py` from a fresh output directory. That audit compares header, token and candidate arrays before each greedy choice. The timed independent games use `run_policy.py csharp` and `run_policy.py rust`.

```bash
D=fool-cloud/alphadefect-rv1/engine-benchmark
export CARGO_TARGET_DIR="$PWD/spire-mentor/sts2-rs/target"
cargo +1.99.1 build --offline --release --manifest-path "$D/../rust-adapter/Cargo.toml"
R=$(mktemp -d)
tar -xf "$D/corrected/reference-16.tar" -C "$R"
.venv-fool-training/bin/python "$D/replay_full.py" --alphadefect AlphaDefect-Public \
  --binary "$CARGO_TARGET_DIR/release/fool-alphadefect-adapter" --output "$R/result.csv" \
  "$R/gold-GBHF9D7GP0.gz"
cat "$R/result.csv"
```

**Recorded C# boss tape (B15).** This replay checks the Rust build against each captured C# state and action without requiring a GPU, C# installation or model file. The corpus contains ordinary and player RNG state in the entry. The original fixtures are in `boss-reference-64.tar.gz`. For the current working tree, only the core/content build identity fields in a separate copy were migrated. All 64 complete frame sequences were then rechecked. Preserve the strict version check when the engine changes.

```bash
D=fool-cloud/alphadefect-rv1/engine-benchmark
export CARGO_TARGET_DIR="$PWD/spire-mentor/sts2-rs/target"
cargo +1.99.1 build --offline --release --manifest-path "$D/../rust-adapter/Cargo.toml" \
  --features sts2-e2e/boss-state --example replay_recorded_boss
R=$(mktemp -d)
tar xzf "$D/corrected/boss-reference-current-64.tar.gz" -C "$R"
(cd "$R" && "$CARGO_TARGET_DIR/release/examples/replay_recorded_boss" boss-fixed.jsonl >checked.jsonl)
python3 - "$R/checked.jsonl" <<'PYTHON'
import json, sys
with open(sys.argv[1]) as source:
    rows = list(map(json.loads, source))
assert len({r["seed"] for r in rows}) == len(rows) == 64
assert all(r["over"] and not r["error"] for r in rows)
assert sum(r["matched"] for r in rows) == 3813
assert sum(r["won"] for r in rows) == 57
PYTHON
```

## 2026-12-05 자동 스캔 v800_000100

풀 승천 10, v0.114.0, 형식 27에서 v800 EMA의 C# greedy 행동을 두 엔진에 적용했다. 시작 커밋은 시뮬레이터 `65231d89`, 어댑터 `c9e42c2`다. `AUTOPAR000100`–`AUTOPAR000299` 200개가 모두 종료됐다. 수정 전 143,644프레임에서 상태·행동 목록 분기(P0)는 0건, 정책 분기(P1)는 4건, 정책 분기 없이 관측만 달랐던 프레임(P2)은 94개였다.

| 기록 | 시드와 스텝 | C# 오라클과 수정 |
|---|---|---|
| AP800-01 | 000110 · 339 | 직전 행동 후 이번 턴에 시작한 카드 사용이 3회에 도달했다. 손패의 규칙 준수 토큰 21열은 C# 1, Rust 0이었고 행동 인덱스가 0과 1로 갈렸다. 인코더가 턴 내 카드 사용 시작 횟수로 빨간색 표시를 계산하도록 수정했다. |
| AP800-02 | 000238 · 354, 519, 942 | 광란을 다시 뽑았을 때 손패의 피해 미리보기는 각각 C# 20·20·15, Rust 10·10·7이었다. Rust가 대상별 피해를 예측할 때 전투 중 누적 증가량을 누락했다. 누적된 기본 피해에 대상별 보정을 적용해 후보 피해, 처치 예측, 적 토큰 18열을 함께 바로잡았다. |

영향 시드 재검사에서 375 + 951프레임 모두 공개 관측, 행동 목록 및 정책 선택이 일치했다. 두 오라클 단위 테스트는 수정 전에 두 바이너리 모두에서 실패했고 수정 후 모두 통과했다. Tier-0 골든 재생은 10/10런, 7,871프레임을 통과했다(기등록 차이 12프레임). 정책 크레이트의 별도 재빌드는 기존 `segment_content_hash` 참조 오류로 실패하여 Tier-0의 정책 단위 테스트는 기존 준비 바이너리로 실행했다. 어댑터 단위 테스트 및 골든 재생에는 이번 빌드를 사용했다.

워크스페이스 루트에서 두 시드를 재현하는 명령은 다음과 같다. 원자료는 `experiments/parity/auto_scan/v800_000100/`의 여섯 샤드와 `recheck/`에 있다.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1 DOTNET_GCHeapCount=1 DOTNET_PROCESSOR_COUNT=1 RAYON_NUM_THREADS=1 \
  nice -n 10 ionice -c 2 -n 7 /tmp/lrank-env/bin/python experiments/parity/run_tier1.py \
  --ckpt experiments/parity/vast_v800_1008/v800_ema.pt --seeds AUTOPAR000110,AUTOPAR000238 --out-dir "$(mktemp -d)"
```

## 2026-12-05 자동 스캔 v800_000300

풀 승천 10, v0.114.0 형식 27에서 v800 EMA의 greedy 행동을 C#과 Rust에 적용했다. 수정 전 시뮬레이터는 `2c1d573e`, 어댑터는 `6967bdd`다. 체크포인트 SHA-256은 `d4b19c8af883d15d3b883fc67d4d5c8c47112123008c059ce63c1efefc8b3492`다. 표의 수치는 수정 전 C#과 Rust 순이다.

| 우선순위 | AUTOPAR 시드 · 스텝 | 원인 및 수정 |
|---|---|---|
| P0 | 000380 · 658 | 전투 종료 시 엄선된 치즈로 체력이 40/80에서 41/81이 되면 고깃덩어리가 회복을 건너뛴다. Rust는 치즈 적용 전 체력을 검사해 53/81을 기록했다. 체력 임계값과 유물 활성 표시 판정에 치즈로 늘어날 체력을 반영했다. |
| P1 | 000341 · 977 | 편지 칼로 피해를 받은 실험체가 다음 중독 피해로 쓰러진다. 후보 10열의 예상 체력 손실은 0과 21이었다. 후보별 체력 손실과 확정 피해를 차감한 뒤 중독 처치를 판정한다. |
| P1 | 000360 · 736 | 사슬낫이 마무리한 적의 화살을 노끈 방어도로 계산해 후보 8열이 0과 4로 갈렸다. 방어도에는 카드 효과까지의 처치만 사용하고 에너지에는 유물 피해 후의 처치도 반영한다. |
| P1 | 000478 · 719 | 메아리의 형상으로 영원의 갑옷이 두 번 사용됐지만 방어 효과를 한 번만 적용해 예상 체력 손실이 1과 10으로 갈렸다. C# DefensiveGains에 맞춰 판금과 버퍼의 획득량에 사용 횟수를 곱한다. |
| P1 | 000633 · 639 | 방어도 3, 체력 31인 적에게 사격과 폭발로 체력 피해 25를 준 뒤 사슬낫으로 6을 주면 처치된다. Rust는 폭발을 유물 판정 뒤에 계산해 예상 체력 손실 50을 기록했다. 폭발을 유물 피해보다 먼저 합산한다. |
| P1 | 000726 · 312 | 적마다 한 타의 체력 손실이 9로 제한된 상태에서 조준 6의 기여분을 계산했다. Rust는 상한 적용 후의 차이를 사용해 두 발 모두에 조준을 배정했고, 적 토큰 18열에 12 대신 18을 기록했다. 피해 수정 직후에 조준 기여분을 구해 표시에 쓰는 피해에서 한 번만 차감한다. |
| P1 | 000787 · 796, 797 | 손기술로 선택한 수비에 이번 턴 키워드가 붙었다. C#의 카드 토큰 18열은 1, Rust는 0이었다. 턴 한정 부여까지 처리하는 시뮬레이터의 카드 인스턴스 판정을 인코더에서도 사용한다. |
| P1 | 000901 · 700 | 우주 먼지처럼 별 X 비용인 카드를 손패 최대 피해 계산에 포함해 여왕 토큰 18열이 56과 106으로 갈렸다. C#의 비용 필터를 적용했다. 같은 프레임에서 불쾌의 X값에 따른 힘 감소와 약화 적용도 누락돼 예상 체력 손실이 10과 16으로 갈렸다. 두 효과를 C# 순서로 적용한다. |
| P1 | 000914 · 554 | 체력 5인 기계 기사가 턴 종료 확정 피해로 쓰러지는데도 Rust는 상태 카드 4장이 손에 들어온다고 예측했다. 다음 드로우 전 손패와 실제 드로우 수는 C# 2·5장, Rust 6·4장이었다. 턴 종료 예측에서 적의 생존과 행동을 확인한 결과로 헤더를 채운다. |
| P1 | 001022 · 194 | 손패 네 장이 모두 공격 카드일 때 격돌의 금색 표시가 C# 1, Rust 0이었다. 손패 구성 조건을 카드 토큰 20열에 반영한다. |
| P0 | 001169 · 752 | 신성한 사격으로 여왕의 부하를 처치한 직후 그렘린 뿔의 드로우가 책략 선택을 열었다. C#은 체력 0인 부하와 여왕의 기존 행동을 표시했다. Rust는 처치 처리를 먼저 끝내 부하를 지우고 여왕의 다음 행동을 표시했다. 처치 드로우가 열리는 시점에서 상태를 보존하고, 선택한 카드로 사용 중이던 카드를 재실행한다. |
| P0 | 001170 · 626 | 비탄의 타격으로 실험체의 한 형태를 쓰러뜨린 순간에 같은 선택이 열렸다. Rust는 적 능력 제거와 부활 준비, 카드 사용 후 방어도 획득까지 먼저 진행해 방어도 8을 12로 표시했다. 드로우 선택 후에 처치와 카드 처리를 재개한다. |
| P1 | 001171 · 817 | 그림자 걸음으로 얻은 2배의 피해가 손패의 피해 미리보기에 빠졌다. C#의 와 터치 피해는 24, Rust는 12였다. C#이 미리보기에서도 원본 카드를 전달하는 동작을 반영했다. |
| P1 | 001283 · 742 | 무료로 생성된 일곱 개의 별이 손패에서 별 비용 0 대신 인쇄 비용 7을 표시했다. 비용 수정과 무료 사용 효과를 적용한 현재 값을 관측에 기록한다. |

수정 전 신규 1,000시드가 714,485프레임을 완주했다. P0는 3개 시드의 310프레임, P1은 12개 시드의 20프레임이며 8프레임이 중복된다. P2만 발생한 프레임은 372개였다. 수정 후 영향 시드 14개가 같은 길이인 11,052프레임을 완주했고 P0·P1·행동 목록 및 순서 차이는 0이었다. 기존 P2만 18프레임 남았다. 커서를 1300으로 갱신했고 미등록 서명 146개를 추가했다.

수정 전 실행 파일은 새 오라클 회귀 사례 14개에서 모두 실패했다. 수정 후 어댑터 라이브러리 8개와 두 바이너리의 테스트 각 17개가 통과했다. 별 비용 수정은 골든 시드 PL00115의 감마 세례에서도 기존 차이를 해소했다. C# 원본 테이프의 770개 프레임 해시를 새로 재생해 713번 프레임의 예외 하나를 제거했다. Tier-0 골든 10런·7,871프레임은 기존 허용 차이 11개로 통과했다. 정책 단위 테스트에는 빌더에 준비된 기존 실행 파일을 사용했다. 정책 테스트 크레이트의 새 빌드는 기존 `segment_content_hash` 참조 누락으로 막혔다. 코어의 그렘린 뿔·고깃덩어리·실험체 사망 관련 단위 테스트는 10/10개 통과했다. 전체 코어 테스트는 2,713개 통과, 78개 실패, 3개 무시였고, 실패한 테스트명 78개는 수정 전 보관 실행 파일과 동일했다.

재현은 빌더 작업공간 루트에서 아래 명령으로 실행한다. 시드별 Rust 행동 테이프와 C# 기대값은 어댑터의 `tests/data/autopar_*.json`에 있다. 집계는 `experiments/parity/auto_scan/v800_000300/cycle_summary.json`과 같은 디렉터리의 `recheck/summary.json`에 기록했다.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_NUM_THREADS=1
export RAYON_NUM_THREADS=1 DOTNET_GCHeapCount=1
nice -n 10 ionice -c 2 -n 7 /tmp/lrank-env/bin/python experiments/parity/run_tier1.py \
  --ckpt experiments/parity/vast_v800_1008/v800_ema.pt \
  --seeds AUTOPAR000341,AUTOPAR000360,AUTOPAR000380,AUTOPAR000478,AUTOPAR000633,AUTOPAR000726,AUTOPAR000787,AUTOPAR000901,AUTOPAR000914,AUTOPAR001022,AUTOPAR001169,AUTOPAR001170,AUTOPAR001171,AUTOPAR001283 \
  --out-dir "$(mktemp -d)"
```

## 2026-12-05 · v1600 EMA 풀 A10 자동 스캔

게임 v0.114.0, greedy. 수정 전 엔진은 `332b3ef0`, 어댑터는 `e35d350`이다. 모델 SHA-256은 `ea367fc52c89615bdbbdf10771772332f27251b33107d754730c9f88cdc7506e`다. 아래 시드 번호 앞에는 `AUTOPAR`가 붙는다. 각 회귀 테스트는 같은 번호의 `rust-adapter/tests/data/autopar_*.json`에 저장한 행동과 C# 관측값을 재생한다.

| 분류 | 시드 · 스텝 | C# 오라클과 수정 내용 |
| --- | --- | --- |
| P1 | 001351 · 319 | 뇌우가 가득 찬 구체 슬롯에서 서리를 밀어낼 때 즉시 방어도는 5, 턴 종료 방어도 변화는 −2였다. Rust의 후보 특징은 둘 다 0이었다. 생성하는 구체의 종류에 따라 서리 발현과 남은 지속 방어도를 계산한다. |
| P1 | 001400 · 366, 001952 · 690 | 독백의 능력 특징 4·5가 시드 001400에서 C#은 각각 1, Rust는 0이었다. 첫 발동 전인 001952에서는 누적 힘이 0이었다. 카드당 힘과 이 능력 인스턴스가 이미 부여한 힘을 각각 기록한다. |
| P1 | 001525 · 489 | 덱에서 여러 카드를 고를 때 이미 고른 카드의 재사용 하위 토큰 하나가 누락됐다. 선택한 카드와 일반 덱 카드가 같은 관측 생성 함수를 사용하도록 했다. |
| P1 | 001542 · 678 | 악마가 뽑을 카드 더미 위의 와 교향곡을 자동 사용한다고 예측할 때 Rust의 피해는 69, C#은 42였다. 손패 밖 카드의 계산형 피해에는 대상에게 공격할 때의 피해 수정을 추가하지 않는다. |
| P0 | 001573 · 855 | 와 세례가 횃불머리 융합체를 처치해 그렘린 뿔의 뽑기로 책략 선택창이 열렸다. C#은 체력 0인 적과 사용 중인 카드를 유지했지만 Rust는 적을 제거하고 카드를 버렸다. 광역 공격의 지연 처치도 단일 공격과 같은 처치 리스너를 거쳐 선택 시점에서 일시 중단한다. |
| P0 | 001753 · 483 | 상점 입장 직후 열린 보상 화면에서 C#은 역겨운 포션을 상인에게 사용하는 행동을 제공했다. Rust의 상인 판정을 현재 방에 맞춰 보상 화면에서도 해당 행동을 허용한다. |
| P1 | 001679 · 919 | 다리 걸기의 약화를 두 번 예측해 인공물 1을 소모한 뒤에도 약화가 적용됐다. 약화는 카드 사용 횟수당 한 번만 계산한다. C#의 예상 체력 손실은 7이었다. |
| P1 | 001725 · 252, 001879 · 518·622·743·781, 001950 · 507·512 | 목 조르기가 걸린 적에게 카드 사용마다 들어가는 추가 피해가 누락됐다. 공격 대상별 총피해와 처치 여부에 방어도를 무시하는 피해를 반영한다. 무형인 실험체에서는 6이 1로 줄어드는 사례를 함께 고정했다. |
| P1 | 001690 · 107 | 둘 중 한 적을 처치하는 후보에서 번개 구체의 지속 피해가 남은 한 적을 확정 처치한다. 행동 후 살아남는 적으로 구체 대상을 다시 판단해 해당 적의 공격을 예상 손실에서 제외한다. |
| P1 | 002172 · 445·456·487 | 엄지 나사를 보유한 괴짜 과학 공격 변형의 타격 횟수가 Rust는 3, C#은 4였다. 이 변형의 연타 횟수에도 공격 횟수 보정을 적용해 후보 총피해와 적별 최대 피해를 함께 수정했다. |
| P1 | 001889 · 564 | 꽃샘추위가 서리 구체를 밀어낼 때 방어도 5가 빠졌다. 같은 결정에서 쥐어짜기의 대상 피해는 Rust 25, C# 37이었다. 서리 생성 예측을 공유하고 소환물이 없을 때도 대상의 취약을 피해 미리보기에 반영한다. |
| P1 | 001850 · 603 | 고깃덩어리는 체력 58→48, 최대 체력 96일 때 활성화된다. 종이 베기가 뒤이어 최대 체력을 94로 낮춘 뒤에도 활성 상태를 유지하도록 마지막 피격 시점의 최대 체력을 기록한다. |
| P1 | 002014 · 381 | 잃어버린 류트가 자동 사용하는 타격의 기대 피해를 계산할 때 와 망치로 처치할 적을 미리 제외했다. 자동 카드의 대상부터 정한 뒤 원래 카드의 피해를 합산해 C#과 같은 12를 얻는다. |
| P1 | 001995 · 665 | 와 터치의 기본 피해 9에 격렬한 화음 7을 더하면 턴 종료 피해로 실험체의 현재 형태를 처치할 수 있다. 화음 피해를 적별 체력 손실에 넣어 예상 피격량을 67에서 0으로 고쳤다. |

신규 시드 `AUTOPAR001300`–`AUTOPAR002299` 1,000개·732,641프레임에서 P0 2건, P1 21건, P2 491건을 기록했다. 시드 001753은 수정 전 483번 스텝에서 행동 목록이 달라 중단됐고 나머지 999개는 완주했다. 중복을 제거해 P0 2개, P1 18개, P2 39개 시그니처를 추가하고 커서를 2300으로 갱신했다.

영향 시드 17개의 수정 전 12,930프레임에서 P0/P1/P2는 2/21/145였다. 수정 후 17개가 모두 완주한 13,178프레임에서 0/0/6였다. 수정 전후 공통 구간에서 새 차이가 생긴 스텝은 0개이며, 001753이 추가로 진행한 248프레임에서 P2는 0건이었다. P2는 상태·행동 집합과 greedy 선택이 같고 관측 차이 시그니처가 있는 프레임이다.

새 시드 회귀 사례 17개는 모두 수정 전 바이너리에서 실패했다. 수정 후 어댑터 라이브러리 8개와 두 바이너리의 테스트 각 34개, 코어 표적 테스트 22개가 통과했다. Tier-0 골든 10/10런·7,871프레임은 기존 허용 차이 11개로 통과했다. 어댑터와 `fool-envd`는 릴리스로 빌드했다. Tier-0의 정책 단위 테스트 1개는 기존 실행 파일로 통과했다. 현재 정책 테스트 소스의 재빌드는 `segment_content_hash` 참조 오류로 실패했다.

## 2026-12-05 · Vast v1600 EMA 영향 시드 재검증

게임 v0.114.0 풀 A10, greedy, 모델 SHA-256 `ea367fc52c89615bdbbdf10771772332f27251b33107d754730c9f88cdc7506e`. 시드 번호의 공통 접두어는 `VASTPAR`다. 원래 1,008런에서 P0 2개 시드, P1 9개 시드를 선별했다. 엔진 `3aba89f2`와 어댑터 `c8362a3`로 재검사했을 때 001699와 001694는 이미 완주했고 P0·P1은 0이었다. 001233의 기존 693·696·760번 차이도 해소됐지만 756번에서 새 정책 분기가 재현됐다.

| 분류 | 시드 · 스텝 | C# 관측값과 수정 |
| --- | --- | --- |
| P0 | 001766 · 838 | 모티프의 뽑기가 책략 선택을 열었을 때 후속 능력을 너무 일찍 처리했다. 선택 중에는 스트레칭 10과 방어도 14를 유지하고 뽑기가 끝나면 노래의 길과 스트레칭 처리를 재개한다. 531번 선택 화면의 스트레칭도 검사한다. |
| P1 | 001176 · 422 | 빙하의 서리 구체 2개가 후보 예측에서 빠졌다. 구체 슬롯 계산에 넣어 턴 종료 방어도 증가량 4를 반영했다. |
| P1 | 001233 · 756 | 빗발치는 사격의 피해를 다시 계산한 뒤 목 조르기 6을 중복 합산했다. 대상 피해 특징을 27에서 21로 수정했다. |
| P1 | 001555 · 224 | 현재 에너지가 천원돌파의 두 배 타격 조건을 충족하면 손패의 금색 강조 특징을 1로 기록한다. |
| P1 | 001679 · 754 | 쳐내기용 방패의 턴 종료 피해로 실험체를 처치한다고 예측했다. 확정 피해의 각 타격에서 방어도와 체력 손실 보정을 적용해 불가침을 반영한다. 예상 피격량은 36이다. |
| P1 | 001745 · 894 | 돌격!!이 두 장의 변환 대상을 고르는 화면에서 카드 전용 안내를 표시했다. 오라클의 일반 변환 안내와 출처 ID 0을 반영했다. |
| P1 | 001949 · 468, 002001 · 492 | 압축이 걸린 적에게 딱정벌레 주스를 다시 쓰는 후보에서 공격 감소가 빠졌다. C# 후보 계산처럼 기존 피해에 추가 배율을 적용한 뒤 정수화한다. 예상 피격량은 각각 23과 9다. |
| P1 | 001962 · 208–210 | 이중 사격과 폭발성 화살의 표시 피해 합계로 처치를 판정했다. 타격마다 남은 방어도와 질긴 생존력의 체력 손실 상한을 적용한다. |

수정 전후 11런이 각각 8,516프레임을 완주했다. P0 1→0, P1 10→0, P2 단독 12→2프레임이었다. 남은 두 프레임은 001233의 755번과 001745의 898번으로, 새로 생긴 관측 차이와 행동 순서 차이는 0이었다. Tier-0 골든은 10/10런·7,871프레임과 기존 허용 차이 11개로 통과했다. 정책 단위 검사는 기존 릴리스 테스트 실행 파일을 사용했다.

어댑터 라이브러리는 수정 전후 각각 8개, 두 바이너리는 각각 34→35개 테스트가 통과했다. 코어의 책략 표적 테스트 4개가 통과했다. 추가 코어 전체 검사 결과는 통과 2,715개, 실패 78개, 무시 3개였다. 실패 목록은 빌더의 이전 전체 검사 기록과 일치했다.

C# 행동과 해당 프레임의 관측값은 어댑터의 `tests/data/vast_v1600_oracle.jsonl`에 기록했다. 11개 시드 전체 재검사는 워크스페이스 루트에서 다음 명령으로 실행한다.

```bash
/tmp/lrank-env/bin/python experiments/parity/run_tier1.py \
  --ckpt experiments/parity/auto_scan/v1600_001300/v1600_ema.pt \
  --seeds VASTPAR001699,VASTPAR001766,VASTPAR001176,VASTPAR001233,VASTPAR001555,VASTPAR001679,VASTPAR001694,VASTPAR001745,VASTPAR001949,VASTPAR001962,VASTPAR002001 \
  --out-dir "$(mktemp -d)"
```

## 2026-12-05 · v2800 EMA · AUTOPAR002300–003299

게임 v0.114.0 풀 승천 10, 형식 27에서 두 엔진에 같은 정책을 적용했다. 각 스텝에서 양쪽 탐욕 행동을 비교한 뒤 C# 행동을 Rust의 대응 행동으로 매핑했다. 시작 커밋은 시뮬레이터 `55d5a9ea`, 어댑터 `cc3627b`다. 체크포인트 SHA-256은 `1e312629de8e77dde1debabf98fa89c4914b123b9ea5128d71a71e268903b7d8`이다.

| 등급 | 시드 끝자리 · 스텝 | 원인과 수정 |
| --- | --- | --- |
| P0 | 002343 · 774 | 화살 없이 고공 사격을 사용했을 때 Rust가 거대화 포션의 효과를 소모했다. 다음 키 깡총 뒤 실험체의 체력이 C# 233, Rust 285로 갈렸다. 실제 공격이 생략됐음을 턴 처리기에 전달해 거대화 효과를 보존한다. |
| P1 | 002372 · 666 | 구렁이의 형상과 화살이 없는 얼빠진 사격을 함께 예측할 때 후보 특징 4가 C# 0, Rust 4였다. 카드 자체의 타격이 있으면 그 피해가 0이어도 단일 타격 미리보기에 보존하고, 부가 피해는 총피해에 포함한다. |
| P1 | 002425 · 580, 002638 · 345 | 파엘의 군체가 활성화된 상태로 수비를 재사용할 때 두 번째 사용에서 카드 출처가 빠져 방어도 배율을 잃었다. 재사용분을 계산할 때도 카드 출처를 전달한다. C# 방어도는 각각 30과 34, 기존 Rust 값은 24와 29였다. |
| P1 | 002586 · 530 | 화살이 하나 남은 상태에서 묘기 사격을 재사용하면 Rust는 두 번째 사격까지 체력 손실에 더해 사슬낫이 적을 처치한다고 예측했다. 실제 화살 수로 사격 횟수를 제한해 C#의 턴 종료 예상 피해 23을 재현했다. |
| P0·P1 | 003166 · 569 | 턴 종료 중 책략 선택이 열릴 때 화상이 손에 남아 다음 후보의 피해 예측도 달라졌다. 턴 종료 카드를 사용 더미에 대기시켜 C#과 같은 위치와 예상 피해를 보존한다. |
| P0·P1 | 003224 · 907–911 | 플레이어가 연속 턴을 얻었을 때 Rust가 첫 턴 종료에 여왕의 목 조르기를 제거했다. C#의 턴 참가자 검사를 적용해 907스텝의 효과 2와 909스텝의 여왕 체력 62를 복원했다. `tests/data/autopar_003224.json`으로 두 값을 검사한다. v2800 EMA 재실행은 917프레임에서 상태·행동 분기와 정책 뒤집힘이 모두 0건이었다. |

## 2026-12-05 · v3200 EMA · AUTOPAR002300–004299

시작 어댑터 SHA-256은 `787141c6e578c06acfed4d52685db0351a32f5693e435c1c6e7936b9ae3a67ac`, 정책 SHA-256은 `ec8e2bd4ea779d2223a4422d1107424ffad5b3336448c9b8f2fe255f06df2fa5`이다. 각 픽스처는 어댑터의 `tests/data/autopar_<시드 끝자리>.json`에서 C# 관측값과 행동을 재생한다.

| 등급 | 시드 끝자리 · 스텝 | 원인과 수정 |
| --- | --- | --- |
| P1 | 002314 · 735 | 폭발성 화살의 비조준 대상 피해가 턴 종료 계산에서 빠졌다. 적별 피해를 전달해 묘기 사격 후의 예상 체력 손실을 20에서 0으로 바로잡았다. |
| P1 | 002408 · 890, 003733 · 950 | 그림자 소모가 턴 종료에 암흑의 지속 효과 직후 구체를 발현하는 순서를 예측에 반영했다. 실험체의 예상 피해가 0에서 12로 바뀌었다. 같은 효과로 냉기를 발현하는 사례에서 풀의 예상 방어도가 2에서 7로 바뀌었다. |
| P1 | 002823 · 801 | 파괴광선의 집중 감소가 냉기 방어도 예측에 빠졌다. 카드의 집중 변화와 재사용 횟수를 반영해 후보 특징 9를 0에서 −2로 바로잡았다. |
| P0 | 003022 · 864 | 잃어버린 류트의 중첩 자동 사용이 선택을 기다리는 동안 위풍당당이 먼저 발동했다. 선택이 끝난 뒤 효과를 재개해 실험체 체력 93과 남은 카드 카운터 2를 복원했다. |
| P1 | 003020 · 164, 003210 · 179, 003927 · 220, 004231 · 227 | 장난감 상자 보상에서 유물을 얻기 전 밀랍 여부가 빠졌다. 보상이 보유한 밀랍 표시를 관측으로 전달한다. 003020 픽스처가 획득 전 표시를, 004231 픽스처가 첫 보상 선택 후 남은 유물의 표시를 검사한다. |
| P1 | 003322 · 386 | 와 세례로 적을 처치한 뒤에도 잃어버린 류트가 자동 사용한 카드의 피해를 더했다. 광역 공격 피해를 대상별로 보존해 예상 총피해를 36에서 30으로 바로잡았다. |
| P1 | 003309 · 636–637 | 화살이 여러 개 남아 묘기 사격이 두 번 발사돼도 드로우를 한 번만 계산했다. 실제 발사 횟수를 곱한 뒤 손패 한도를 적용한다. |
| P1 | 003375 · 580 | 적 턴에 책략 선택이 열렸을 때 이전 플레이어 턴의 카드 사용 수와 에너지 소비량이 노출됐다. 적 턴의 관측에서 이전 턴 누계를 제외했다. |
| P1 | 003386 · 179, 003784 · 151 | 이도류가 손패 복제 대상을 선택할 때 생성 카드 선택 화면으로 분류돼 카드 출처가 사라졌다. 손패 복제 선택에는 카드 출처와 손패 선택 방식을 기록한다. 픽스처 시드는 003386이다. |
| P0 | 003410 · 75 | 빗발치는 사격에서 겁쟁이 방어도가 폭발성 화살보다 먼저 적용돼 허깨비 정원사가 살아남았다. C#처럼 관통과 폭발이 끝날 때까지 공격 처리를 유지해 생존 적 3명과 행동 후보 9개를 복원했다. |
| P1 | 003464 · 715 | 추가 턴에는 적 턴 종료가 없는데도 책략 선택 화면에서 판금을 1 보충해 2로 표시했다. 적 턴을 거친 경우에만 보충해 C#의 판금 1을 복원했다. |
| P0·P1 | 003917 · 125–126 | 곤경에 처한 워피 이벤트는 별자리판 회복 전에 피해를 계산한다. 진입 시 체력 35를 보존해 선택지의 피해 1.75와 선택 후 체력 39를 복원했다. |
| P1 | 003951 · 331 | 앞선 턴에 판금이 사라진 뒤에도 마지막 1중첩이 캐시에 남았다. 실제 전투 화면에서 효과가 사라지면 캐시를 비워 다음 따뜻한 장갑 선택 화면에 판금이 다시 나타나는 일을 막았다. |
| P1 | 003975 · 102 | 손패의 매달기 후보는 아직 사용 더미에 들어가지 않아 적의 매달기 2중첩 배율을 잃었다. 실행과 미리보기가 같은 카드 출처를 읽게 해 예상 피해 30과 처치 판정을 복원했다. |

## 2026-12-06 · 패턴 감사 2차 배치 (합성 회귀 사례만)

`experiments/parity/fable_parity_pattern_audit_20261206.md`의 후보를 C# v0.114.0 디컴파일과 AlphaDefect 관측 코드에 대조해 고쳤다. **재현 시드는 없다.** 모든 항목은 조건을 직접 만든 합성 단위 테스트로만 고정했고, 수정 전 시드 증거가 나오면 이 절에 덧붙인다.

| 감사 ID | 원인과 수정 | 회귀 테스트 |
| --- | --- | --- |
| A-1 | 그렘린 뿔 처치 선택의 스냅샷 포획이 손패 사용에만 있었다. 포획을 행동 단위(`CapturedAction`: 카드 사용, 포션, 선택 응답의 일반·원자 경로)로 일반화했다. 포션 처치, 카드 자체 선택 뒤 재개된 처치, 잃어버린 류트 보류 walk 재개 처치에서 책략 선택이 체력 0인 적을 남긴 채 열리고, 응답은 행동 전체를 스냅샷에서 재실행한다. 턴 종료 구간 처치(감사 A-1 4번)는 범위 밖이다. | `sts2-content/tests/action_capture_listener_draws.rs` 4건 |
| A-2 | 자기 턴 첫 피격의 백년퍼즐 뽑기가 책략 선택을 열 때, Rust는 카드 효과를 끝까지 실행한 뒤 선택을 띄웠다. 행동 포획이 있고 재셔플이 가능하면 세 번의 뽑기를 포획 활성 상태로 실행해 그 지점의 상태를 포획한다. 가시는 `BeforeDamageReceived`에서 반격하므로(`ThornsPower.cs`), 이중 타격의 첫 타격 전에 선택이 열린다. | 같은 파일 2건 |
| 독백 | 독백의 무장이 플레이어 능력 하나당 불리언이었다. 잃어버린 류트보다 먼저 얻은 독백은 보류되지 않아 바깥 카드의 레인이 플래그를 소비했고, 선택 응답 뒤 자동 사용 카드의 힘이 빠졌다. C# `amountsForPlayedCards`는 카드별 항목이므로, 인스턴스별 시작된 사용 수(`TurnEvents::monologue_armed`)로 바꿨다. 중첩 재생 종료 시 복원은 사용 실패 경로에만 남겼다. | `cards_fool.rs` `lost_lute_select_defers_afterimage_and_monologue_after_it`(대조군 힘 2 단언 추가), `monologue_before_lost_lute_counts_nested_auto_play` |
| C-2 | 플레이어 판금은 Rust에서 적 턴 종료에 깎이고, C#은 다음 플레이어 턴의 `AfterSideTurnStart`에서 깎는다. 어댑터의 `LAST_PLATING` 캐시 추정을 엔진의 관측 전용 래치(`TurnEvents::player_plating_early_tick`)로 바꿨다. 래치는 적 턴 종료마다 다시 쓰고, 플레이어의 첫 행동에서 지운다. 거상은 C#도 `AfterSideTurnEnd(Enemy)`에서 깎으므로 시점 차이가 없다. | `hooks.rs` `enemy_turn_end_plating_tick_leaves_the_early_tick_latch`, `colossus_ticks_at_the_enemy_turn_end_like_csharp`; 기존 오라클 003464, 003951 통과 |
| F-4, F-5 | 어댑터 `obs/combat.rs`에 형식 27 경로의 C# 항목을 이식했다. 알려진 맨 위의 나는 무적이다, 무료 공격·스킬·파워 층을 배낭 차원으로 반영, 벨벳 초커 장수 상한, Null·유성우의 약화, 죽음 인도자의 파멸→약화 순서, 독 카드 4장·중독 포션·촉진제의 독 처치 판정, 메멘토 모리의 최저 체력 대상, 죽음의 문턱 방어도 획득 횟수가 대상이다. | `obs/combat.rs` `audit_batch2_tests` 8건 |

이름 대조 허용 목록은 51개에서 36개로 줄었다. 남은 이름 중 소환 카드 8장과 강령의 극의는 C# `V22`(형식 22·28·29) 경로에서만 쓰여 형식 27과 무관하다. 난타·화력 증폭·파괴, 반사, 포석, 종이 베기, 고동치는 잔여물, 악마의 혓바닥, 공격성, 어둠의 포옹, 백년퍼즐은 `V29` 전용이다. 종이 핰과 쇠락은 엔진 피해 훅이 계산하고, 다리 걸기는 일반 `WeakPower` 경로로 계산해 값이 같다.

## 2026-12-06 · 패턴 H 선택 출처 4건 (코드 대조로 발견, 관측 프레임 0)

Phase 1.8에서 `PendingChoice::origin`(C# 호스트의 `SelectInfo`)을 필수화하면서, 어댑터가 추론하던 선택 출처를 C# v0.114.0 디컴파일의 `CardSelectCmd` 호출과 대조했다. 직전 커밋(`feat(core): require ChoiceOrigin on every PendingChoice`)은 옛 추론 값을 그대로 남겼고, 이 수정이 C# 값으로 바꾼다. **재현 시드는 없다.** 코드 대조로만 찾았고, 어댑터 테스트(선택 프롬프트 4,576개), 골든 10런 7871프레임, 무작위 플레이 6,000런(276,273스텝, 선택 프롬프트 1,755개)의 신구 대조에서 이 경우는 한 번도 나오지 않아 관측된 프레임 차이는 0이다. 선택 설명 레코드(`SelectPrompt`)의 ID와 특징 0–6·12–15만 바뀐다.

| 대상 | 수정 전 (옛 추론) | 수정 후 (C# 근거) |
| --- | --- | --- |
| 정화 | 손패 선택(특징 12), `TO_EXHAUST`, ID 정화 | `FromCombatPile`(특징 13), `TO_EXHAUST`, 출처 인자 없음이라 ID는 사용 중인 포션 또는 0 (`Cleanse.cs:33`) |
| 강령회 | 자기 안내(특징 6), ID 강령회 | `TO_TRANSFORM`(특징 0), 출처 인자 없음 (`Seance.cs:28`) |
| 선조의 망치 | 생성 카드 화면(특징 15), 안내 없음, ID는 포션 또는 0 | `FromHand`(특징 12), 자기 안내(특징 6), ID 선조의 망치 (`HeirloomHammer.cs:33`) |
| 따뜻한 장갑(독재와 동시 보유) | ID 독재 | ID 따뜻한 장갑 (`ToastyMittens.cs:38`, `source: this`) |

수정 위치는 `sts2-content`의 `cards/necrobinder/cleanse.rs`, `cards/necrobinder/seance.rs`, `cards/regent/heirloom_hammer.rs`, `relics/shop_event.rs`(따뜻한 장갑)와, 턴 시작 훅 선택을 주입하는 `sts2-alphadefect/src/backend.rs`다. 정책 선택이 바뀌는지는 측정하지 않았다. 앞의 세 장은 풀 카드가 아니고, 네 번째는 두 효과를 함께 가질 때만 생긴다. 시드 증거가 나오면 이 절에 덧붙인다.

## 2026-12-07 · C# 재현 트랙 (실엔진 차분 하네스)

Phase 3 완료 감사가 C# 대조로 넘긴 항목을 **C# v0.114.0 실엔진**(`AlphaDefect-Public/engine/Sts2Headless` + `sts2.dll`, AlphaDefect 호스트)으로 직접 돌려 확정했다. 게임 시드가 아니라 같은 시나리오 JSON(손패·뽑을 카드 더미·버린 카드 더미·파워·유물·구체, `RunRngSet.MockRng`로 고정한 `Shuffle`·`CombatCardSelection`·`CombatTargets` 시드, 카드 태그 기준 선택 정책)을 C#과 Rust에 넣어 선택 순서와 최종 상태를 비교했다. C# 쪽은 `Sts2Headless`의 스크래치 사본에 `repro` 모드를 더한 것이고, Rust 쪽은 같은 형식을 읽는 임시 테스트다(둘 다 저장소에 넣지 않았다). 무작위 시나리오 대조 결과와 하네스는 `experiments/parity/cs_repro_track_20261207.md`에 있다.

| ID | 재현 입력 (첫 분기) | C# 값 / 수정 전 Rust | 수정 위치 | 수정 후 확인 |
| --- | --- | --- | --- | --- |
| CR-1 | 사일런트, 손패 탈출구, 뽑을 카드 더미 [멍함], 버린 카드 더미 [타격, 수비], 책략·순회. 탈출구의 드로우가 멍함을 뽑고 순회 드로우가 재셔플로 책략 선택을 연다(타격 선택) | C# 방어도 0(`CardPileCmd.Draw`가 멍함을 반환) / Rust 3(재개된 순회 드로우의 수비로 판정) | `draw_resume.rs` `AfterCardDrawnWalk`·`OuterDraw` 단계: 기다리는 드로우의 반환 카드 복원 | `cs_repro_track.rs` `escape_plan_tests_its_own_card_behind_a_listener_draw` |
| CR-2 | 사일런트, 손패 미래 예지·타격, 뽑을 카드 더미 [수비, 폼멜 타격], 버린 카드 더미 [무력화, 탈출구], 책략·지옥검무. 미래 예지 드로우의 폼멜 타격을 지옥검무가 자동 사용하고 그 드로우가 책략 선택을 연다(무력화 선택) | C# 폼멜 타격이 탈출구를 뽑고 버린 더미로 간 뒤 되돌리기 선택(선택지 4장) / Rust 되돌리기 선택을 먼저 열어 선택지 3장, 탈출구는 그 뒤 | `lib.rs` 선택 응답: 자동 사용 재개가 자기 드로우(`inner_draw`)를 가진 경우 슬롯의 드로우 재개를 자동 사용보다 먼저 돌리지 않음 | `a_hellraiser_play_inside_a_draw_finishes_before_the_drawing_cards_tail` |
| CR-3 | 사일런트, 손패 갈취, 뽑을 카드 더미 [타격, 멍함], 버린 카드 더미 [언터처블, 예비, 플릭플랙], 책략·순회. 순회 드로우가 재셔플(예비 선택) 후 플릭플랙을 뽑음 | C# 갈취가 멍함에서 반복 종료, 언터처블은 뽑을 카드 더미에 남음 / Rust 플릭플랙(공격)으로 판정해 언터처블까지 뽑음 | CR-1과 같은 위치(갈취는 재개 후 `last_drawn_card`를 읽는다) | `pillage_stops_on_its_own_card_behind_a_listener_draw` |
| CR-4 | 디펙트, 깨작이 2마리(체력 3), 번개 구체 1, 그렘린 뿔, 책략, 손패 [멍함], 버린 카드 더미 [멍함, 타격]. 턴 종료 번개 패시브가 처치하고 그렘린 뿔 드로우가 책략 선택을 연다 | C# 선택이 `DoTurnEnd` 안에서 열림(손패 멍함, 쓰러진 적 잔류, 에너지 1), 이후 멍함 2장 모두 소멸 / Rust 턴 종료 단계를 마친 뒤 선택이 열려 휘발성 소멸이 지나감(소멸 1장, 멍함 1장이 다음 턴 손패) | `combat_loop.rs` `end_turn_dispatch`: 행동 포획을 `CapturedAction::EndTurn`(턴 종료 1·2단계)에도 적용. 감사 A-1 4번(턴 종료 구간 처치)의 해소. 처치만 포획하고 턴 종료 피격의 백년퍼즐 드로우는 기존 경로 유지(오라클 003166 · 569 보존) | `a_turn_end_kill_opens_gremlin_horns_grid_in_place`, Z-1 `ia3_uncaptured_action_select` 6 → 0 |

C#과 같아 바꾸지 않은 것: 드로우 재개 표의 `Stop::DropRest`(뒤 꼬리 버림)와 `CARRIED_AGAIN`(재승계)는 v0.114.0 카드로 도달하지 않는다(실카드 무작위 탐색 20만 회와 C# 대조 1만 9천 시나리오에서 0회). 서류 폭풍·순회 리스너 드로우와 책략이 겹친 동시 꼬리 순서, 1단계 재개(쇄도) 뒤 적 턴의 백년퍼즐 재셔플 선택은 C#과 같았다. 남은 차이(교활 자동 사용의 4단 중첩 1건, 적 턴·턴 시작 처치의 그렘린 뿔 선택 보류, 그렘린 뿔이 뽑은 카드의 리스너 재셔플)는 트랙 문서 5절에 기록했다.

## 2026-12-15 · 황금 나침반 협동 경로 길이 (GC-1, 합성 회귀 사례만)

C# `GoldenPathActMap`은 플레이어가 둘 이상이면 방 종류 목록에서 한 칸을 빼 15방짜리 길을 만든다(`MegaCrit.Sts2.Core.Map/GoldenPathActMap.cs`, v0.114.0과 v0.115.0 동일). Rust의 유물 리스너는 협동에서도 16방을 만들었다. 실게임 협동 런의 SimAdvisor 재구성 경로를 점검하다 코드 대조로 찾았고, **재현 게임 시드와 관측 프레임은 없다.** 단일 플레이 결과는 바뀌지 않으며, 모델과 정책 선택은 관여하지 않는다.

| 항목 | 값 |
| --- | --- |
| 엔진 기준 | 수정 전 `d155eb02` |
| 첫 분기 | 협동 2인, 2막 `황금 나침반` 지도: C# 보스 행 16 / Rust 보스 행 17 |
| 수정 위치 | `sts2-content/src/relics/shop_event.rs` `listener_golden_compass_modify_generated_map` (`RunState::coop_maps`일 때 2인 길이) |
| 재현·확인 | `cargo nextest run -p sts2-advisor a_coop_golden_path_is_one_room_shorter` (합성 사례, A10 사일런트 2인, 런 시드 문자열 `REFERENCE`) |

같은 패치의 나머지 수정(관전 재구성에서 유물을 놓기 전에 2막 지도를 만들던 문제)은 C#과 Rust 엔진의 불일치가 아니라 조언기 재구성 버그라 이 원장에 넣지 않는다.

## Maintaining the ledger

Give each new mismatch a stable ID and append it in the patch that addresses it. Record the engine revisions or binary digests, model digest and policy mode, ruleset, character, ascension, game seed, separate combat seed or saved RNG cursors, fixture path, and the first differing step. Include the previous action, expected and actual values, fix location and exact reproduction command. For an observation change, identify whether it changed the selected action. For a harness change, name the harness.

Keep the pre-fix witness and the post-fix result under different names. Record how far the new replay agrees and any later first divergence. Use a separate seed when checking generalization. If only a bundled retest or a synthetic regression exists, say so explicitly and add the missing seed or causal evidence when found. Add new experiment CSV directories to `seed_history.py` when their layout differs from the existing panels.
