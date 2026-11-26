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
- Not reproducible: Trial's `EntrantNumber` (event option 8) is rolled from `Rng.Chaotic` (unseeded, 101–999; `Trial.cs:213-215`), so the adapter keeps the canonical −1.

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

## Maintaining the ledger

Give each new mismatch a stable ID and append it in the patch that addresses it. Record the engine revisions or binary digests, model digest and policy mode, ruleset, character, ascension, game seed, separate combat seed or saved RNG cursors, fixture path, and the first differing step. Include the previous action, expected and actual values, fix location and exact reproduction command. For an observation change, identify whether it changed the selected action. For a harness change, name the harness.

Keep the pre-fix witness and the post-fix result under different names. Record how far the new replay agrees and any later first divergence. Use a separate seed when checking generalization. If only a bundled retest or a synthetic regression exists, say so explicitly and add the missing seed or causal evidence when found. Add new experiment CSV directories to `seed_history.py` when their layout differs from the existing panels.
