// The `alphadefect` block on every outbound state message (PROTOCOL.md s5,
// "AlphaDefect brain"): what AlphaDefect's observation reads off the live game
// that a rebuilt run cannot know -- the fight's history counts, the run's odds,
// shop removals and the act's beaten bosses. Each value is computed here the
// way AlphaDefect's own C# engine computes it from the same game objects
// (AlphaDefect-Public/engine/Sts2Headless/Engine/Obs/), so the advisor's frame
// matches the frames the model was trained on:
//
//   combat_stats["0"]  CombatStats.cs AddCombatStats (features 1-12)
//   combat_stats["2"]  Characters/Silent.cs AddSilentStats (1-2)
//   combat_stats["3"]  CombatStats.cs AddStats22 (1-5)
//   combat_stats["4"]  Characters/Fool.cs AddFoolStats (5-12)
//   stars              Characters/Regent.cs AddStarStats (0, 1, 8, 9)
//   header["24"/"25"]  RunInfo.cs BossCount
//   run.potion_odds    Observation.cs (_f[19] = PlayerOdds.PotionReward.CurrentValue)
//   run.unknown_odds   Observation.cs (_f[16-18] = Odds.UnknownMapPoint.*Odds)
//   run.card_shop_removals_used  Header.cs (Header[28] = ExtraFields.CardShopRemovalsUsed)
//   rewards            RunSession.cs CardRewardDecision (RewardsFlow.Unclaimed): on a
//                      card_reward opened off a reward screen, the set's other rewards
//
// Everything is read by reflection, by member name: the DLL binds against every
// supported game build, and several of these entry types (ArrowShotEntry,
// StarsModifiedEntry) exist only on newer builds. Any failure drops the block
// (or the part that failed); the advisor then falls back to its own values.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;

namespace SpireMentor;

internal static class AlphaDefectBlock
{
    private const BindingFlags Any =
        BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.FlattenHierarchy;

    private static readonly Dictionary<(Type, string), MemberInfo?> Members = new();

    /// <summary>A property or field of <paramref name="o"/> by name (public or not), or null.</summary>
    private static object? P(object? o, string name)
    {
        if (o == null) return null;
        Type t = o.GetType();
        if (!Members.TryGetValue((t, name), out MemberInfo? m))
        {
            m = (MemberInfo?)t.GetProperty(name, Any) ?? t.GetField(name, Any);
            Members[(t, name)] = m;
        }
        return m switch
        {
            PropertyInfo p => p.GetValue(o),
            FieldInfo f => f.GetValue(o),
            _ => null,
        };
    }

    private static double Num(object? v) => v switch
    {
        int i => i,
        long l => l,
        float f => f,
        double d => d,
        decimal m => (double)m,
        _ => 0,
    };

    /// <summary>The block for a message, or null when there is nothing to send.</summary>
    public static Dictionary<string, object>? Build(RunState? runState, Player? me,
        Dictionary<string, object>? msg = null)
    {
        if (runState == null || me == null) return null;
        var block = new Dictionary<string, object> { ["v"] = 1 };
        try
        {
            var rewards = msg != null ? Rewards(msg) : null;
            if (rewards != null) block["rewards"] = rewards;
        }
        catch { }
        try { block["run"] = Run(runState, me); } catch { }
        try
        {
            var header = Bosses(runState);
            if (header != null) block["header"] = header;
        }
        catch { }
        try { Combat(me, block); } catch { }
        return block;
    }

    /// <summary>
    /// The reward set behind a card reward opened off the reward screen, as C#
    /// CardRewardDecision shows it (RewardsFlow.Unclaimed): every reward of the set not yet
    /// taken, not the open one and not a card reward opened and skipped before
    /// (`pending`, each with its position in the set), and the positions of all the set's
    /// card rewards (`card_slots`: a card reward's group counts the taken ones too,
    /// RunInfo.RewardZone). Null on any other message, or with no reward screen open.
    /// </summary>
    private static Dictionary<string, object>? Rewards(Dictionary<string, object> msg)
    {
        if (!msg.TryGetValue(NonCombatBridgeProtocol.TypeField, out object? type)
            || type as string != NonCombatBridgeProtocol.CardRewardState)
            return null;
        if (msg.ContainsKey("surface")) return null; // a choose-a-card screen, no reward set
        if (P(MegaCrit.Sts2.Core.Nodes.Screens.Overlays.NOverlayStack.Instance, "_overlays") is not IEnumerable overlays)
            return null;
        object? screen = null;
        foreach (object? o in overlays)
            if (o?.GetType().Name == "NRewardsScreen") screen = o;
        if (P(screen, "_rewardsSet") is not MegaCrit.Sts2.Core.Rewards.RewardsSet set) return null;
        var skipped = new HashSet<object>();
        if (P(screen, "_skippedRewardButtons") is IEnumerable buttons)
            foreach (object? b in buttons)
                if (P(b, "Reward") is { } r) skipped.Add(r);
        var offered = new List<string>();
        if (msg.TryGetValue("cards", out object? cards) && cards is IEnumerable list)
            foreach (object? c in list)
                if (c is IDictionary<string, object?> d && d.TryGetValue("id", out object? id))
                    offered.Add(id?.ToString() ?? "");
        var slots = new List<object>();
        var pending = new List<object>();
        bool openFound = false;
        for (int i = 0; i < set.Rewards.Count; i++)
        {
            var r = set.Rewards[i];
            if (r is MegaCrit.Sts2.Core.Rewards.CardReward) slots.Add(i);
            if (r.SuccessfullySelected) continue;
            if (!openFound && r is MegaCrit.Sts2.Core.Rewards.CardReward open
                && open.Cards.Select(c => c.Id.Entry).SequenceEqual(offered))
            {
                openFound = true;
                continue;
            }
            if (skipped.Contains(r)) continue;
            Dictionary<string, object?>? row = r switch
            {
                MegaCrit.Sts2.Core.Rewards.CardReward cr => new()
                {
                    ["kind"] = "card",
                    ["cards"] = cr.Cards.Select(c => (object?)SimStateExtractor.SerializeCard(c)).ToList(),
                },
                MegaCrit.Sts2.Core.Rewards.PotionReward { Potion: not null } pr => new()
                {
                    ["kind"] = "potion", ["id"] = pr.Potion.Id.Entry,
                },
                MegaCrit.Sts2.Core.Rewards.RelicReward { Relic: not null } rr => new()
                {
                    ["kind"] = "relic", ["id"] = rr.Relic.Id.Entry, ["is_wax"] = rr.Relic.IsWax,
                },
                MegaCrit.Sts2.Core.Rewards.SpecialCardReward sr when P(sr, "_card") is MegaCrit.Sts2.Core.Models.CardModel card => new()
                {
                    ["kind"] = "special_card", ["card"] = SimStateExtractor.SerializeCard(card),
                },
                MegaCrit.Sts2.Core.Rewards.GoldReward gr => new()
                {
                    ["kind"] = "gold", ["amount"] = gr.Amount,
                },
                _ => null,
            };
            if (row == null) continue;
            row["slot"] = i;
            pending.Add(row);
        }
        if (!openFound) return null;
        return new Dictionary<string, object> { ["card_slots"] = slots, ["pending"] = pending };
    }

    /// <summary>The run's odds and shop removals (Observation.cs _f[16-19], Header.cs 28).</summary>
    private static Dictionary<string, object> Run(RunState runState, Player me)
    {
        var run = new Dictionary<string, object>();
        object? potion = P(P(P(me, "PlayerOdds"), "PotionReward"), "CurrentValue");
        if (potion != null) run["potion_odds"] = Num(potion);
        object? removals = P(P(me, "ExtraFields"), "CardShopRemovalsUsed");
        if (removals != null) run["card_shop_removals_used"] = (int)Num(removals);
        object? uo = P(P(runState, "Odds"), "UnknownMapPoint");
        if (uo != null)
        {
            run["unknown_odds"] = new Dictionary<string, object>
            {
                ["monster"] = Num(P(uo, "MonsterOdds")),
                ["elite"] = Num(P(uo, "EliteOdds")),
                ["treasure"] = Num(P(uo, "TreasureOdds")),
                ["shop"] = Num(P(uo, "ShopOdds")),
            };
        }
        return run;
    }

    /// <summary>RunInfo.cs BossCount: header 24 the act's beaten bosses (the boss room being fought
    /// not counted), 25 the bosses still to fight (it included).</summary>
    private static Dictionary<string, object>? Bosses(RunState s)
    {
        int act = s.CurrentActIndex;
        object? acts = P(s, "MapPointHistory");
        if (acts is not IList history) return null;
        int total = P(P(s, "Act"), "SecondBossEncounter") != null ? 2 : 1, rooms = 0;
        if (act < history.Count && history[act] is IEnumerable entries)
            foreach (object? e in entries)
                if (P(e, "Rooms") is IEnumerable rs)
                    foreach (object? room in rs)
                        if (P(room, "RoomType")?.ToString() == "Boss") rooms++;
        bool inCombat = CombatManager.Instance?.IsInProgress == true;
        bool fightingBoss = inCombat && P(s.CurrentRoom, "RoomType")?.ToString() == "Boss"
            && s.CurrentRoom?.GetType().Name == "CombatRoom";
        int done = Math.Max(0, rooms - (fightingBoss ? 1 : 0));
        return new Dictionary<string, object>
        {
            ["24"] = Math.Min(done, total),
            ["25"] = Math.Max(0, total - done),
        };
    }

    /// <summary>The Fool's arrows, which no board field shows: each slot of
    /// PlayerCombatState.Arrows (ArrowSlot.Status, in gain order), and per enemy of
    /// CombatState.Enemies (the board's `enemies` order) its ImpaledPower: the slots stuck
    /// in it (`Arrows`, first to dislodge first) and its HitCounter (ImpaledPower.cs).
    /// Absent without arrow slots.</summary>
    private static void Arrows(Player me, object cs, Dictionary<string, object> block)
    {
        if (P(P(me, "PlayerCombatState"), "Arrows") is not IList arrows || arrows.Count == 0) return;
        var slots = new List<object>();
        foreach (object? a in arrows)
        {
            object? flag = P(a, "DestroyAfterImpaled") ?? P(a, "destroyAfterImpaled");
            slots.Add(new Dictionary<string, object>
            {
                ["status"] = P(a, "Status")?.ToString() ?? "",
                ["destroy_after_impaled"] = flag is true,
            });
        }
        var impaled = new List<object>();
        int index = 0;
        foreach (object? enemy in P(cs, "Enemies") as IEnumerable ?? Array.Empty<object>())
        {
            foreach (object? power in P(enemy, "Powers") as IEnumerable ?? Array.Empty<object>())
            {
                if (power?.GetType().Name != "ImpaledPower") continue;
                var stuck = new List<object>();
                foreach (object? a in P(power, "Arrows") as IEnumerable ?? Array.Empty<object>())
                {
                    int k = -1;
                    for (int i = 0; i < arrows.Count; i++)
                        if (ReferenceEquals(arrows[i], a)) { k = i; break; }
                    stuck.Add(k);
                }
                impaled.Add(new Dictionary<string, object>
                {
                    ["enemy"] = index,
                    ["arrows"] = stuck,
                    ["hit_counter"] = Num(P(power, "HitCounter")),
                });
            }
            index++;
        }
        block["arrows"] = new Dictionary<string, object> { ["slots"] = slots, ["impaled"] = impaled };
    }

    /// <summary>The fight's history counts, as AlphaDefect's CombatStats.cs, Silent.cs, Fool.cs and
    /// Regent.cs count them from CombatManager.Instance.History.Entries.</summary>
    private static void Combat(Player me, Dictionary<string, object> block)
    {
        CombatManager? cm = CombatManager.Instance;
        if (cm == null || !cm.IsInProgress) return;
        CombatState? cs = cm.DebugOnlyGetState();
        var history = cm.History;
        if (cs == null || history == null) return;
        object? creature = me.Creature;
        object? osty = P(me, "Osty");
        int round = cs.RoundNumber;
        var s0 = new double[13];
        var s2 = new double[3];
        var s22 = new double[6];
        var fool = new double[13];
        var stars = new double[10];
        foreach (var e in history.Entries)
        {
            bool now = e.HappenedThisTurn(cs);
            switch (e.GetType().Name)
            {
                case "CardPlayFinishedEntry":
                {
                    object? play = P(e, "CardPlay");
                    if (!ReferenceEquals(P(play, "Player"), me)) break;
                    object? card = P(play, "Card");
                    if (now)
                    {
                        s0[1]++;
                        switch (P(card, "Type")?.ToString())
                        {
                            case "Attack": s0[2]++; break;
                            case "Skill": s0[3]++; break;
                            case "Power": s0[4]++; break;
                        }
                        // Fool.cs MelodyCardsPlayedThisTurn: finished plays this turn carrying a melody tag.
                        if (P(card, "Tags") is IEnumerable tags)
                            foreach (object? tag in tags)
                            {
                                string? t = tag?.ToString();
                                if (t is "Wah" or "Cho" or "Ki") { fool[11]++; break; }
                            }
                    }
                    if (P(e, "WasEthereal") is true) s22[3]++;
                    break;
                }
                case "EnergySpentEntry":
                    if (now && ReferenceEquals(P(P(e, "Actor"), "Player"), me)) s0[5] += Num(P(e, "Amount"));
                    break;
                case "DamageReceivedEntry":
                {
                    object? result = P(e, "Result");
                    if (!ReferenceEquals(P(result, "Receiver"), creature)) break;
                    double u = Num(P(result, "UnblockedDamage"));
                    s0[7] += u;
                    if (now) s0[6] += u;
                    else if (P(e, "RoundNumber") is int r && r == round - 1) s0[8] += u;
                    if (u > 0) s22[1]++;
                    break;
                }
                case "CardDrawnEntry":
                {
                    if (now && ReferenceEquals(P(P(e, "Card"), "Owner"), me)) s0[9]++;
                    bool mine = ReferenceEquals(P(e, "Actor"), creature);
                    if (mine) s2[2]++;
                    if (mine && now && P(e, "FromHandDraw") is false) s22[2]++;
                    break;
                }
                case "CardExhaustedEntry":
                    if (ReferenceEquals(P(P(e, "Card"), "Owner"), me))
                    {
                        s0[10]++;
                        if (now) s0[12]++;
                    }
                    break;
                case "OrbChanneledEntry":
                    if (ReferenceEquals(P(P(e, "Actor"), "Player"), me)) s0[11]++;
                    break;
                case "CardDiscardedEntry":
                    if (now && ReferenceEquals(P(e, "Actor"), creature)) s2[1]++;
                    break;
                case "CreatureAttackedEntry":
                    if (osty != null && now && ReferenceEquals(P(e, "Actor"), osty)) s22[4]++;
                    break;
                case "SummonedEntry":
                    if (ReferenceEquals(P(e, "Actor"), creature)) s22[5] += Num(P(e, "Amount"));
                    break;
                case "ArrowShotEntry":
                    if (ReferenceEquals(P(P(e, "Slot"), "owner"), me))
                    {
                        fool[6]++;
                        if (now) fool[5]++;
                    }
                    break;
                case "CardGeneratedEntry":
                    if (ReferenceEquals(P(e, "Creator"), me) && P(e, "Card")?.GetType().Name == "Sadness") fool[12]++;
                    break;
                case "StarsModifiedEntry":
                {
                    if (!ReferenceEquals(P(e, "Actor"), creature)) break;
                    double a = Num(P(e, "Amount"));
                    if (a > 0) { stars[8] += a; if (now) stars[0] += a; }
                    else { stars[9] -= a; if (now) stars[1] -= a; }
                    break;
                }
            }
        }
        // Fool.cs 7-10: the melodies played this turn (MelodyCmd, v0.113.0 on).
        Type? melody = typeof(CombatManager).Assembly.GetType("MegaCrit.Sts2.Core.Commands.MelodyCmd");
        object? Call(string name) => melody?.GetMethod(name, BindingFlags.Public | BindingFlags.Static)?.Invoke(null, new object[] { me });
        fool[7] = Call("PlayedWahThisTurn") is true ? 1 : 0;
        fool[8] = Call("PlayedChoThisTurn") is true ? 1 : 0;
        fool[9] = Call("PlayedKiThisTurn") is true ? 1 : 0;
        fool[10] = Num(Call("MelodiesThisTurn"));

        Arrows(me, cs, block);

        static Dictionary<string, object> Feats(double[] f, params int[] keys)
        {
            var d = new Dictionary<string, object>();
            foreach (int k in keys) d[k.ToString()] = f[k];
            return d;
        }
        block["combat_stats"] = new Dictionary<string, object>
        {
            ["0"] = Feats(s0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
            ["2"] = Feats(s2, 1, 2),
            ["3"] = Feats(s22, 1, 2, 3, 4, 5),
            ["4"] = Feats(fool, 5, 6, 7, 8, 9, 10, 11, 12),
        };
        block["stars"] = Feats(stars, 0, 1, 8, 9);
    }
}
