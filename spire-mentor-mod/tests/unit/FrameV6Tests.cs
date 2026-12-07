// FrameV6Tests.cs -- the Direct Frame Bridge wire v6 lane, game-free parts:
// the request's `frame` / `exclude` / `capabilities.frame` (FrameWire), the
// off / shadow / on route (FrameLaneRules.Route), the v6 reply reader and its
// conversion to the HUD's SimAdvice against live handles (AdviceV6), and the
// handle table / exclusion bookkeeping (FrameHandles). The board is a fake
// ICombatIndexView over plain objects standing in for cards, creatures and
// potions: the converter only ever compares references and UIDs.

using System.Text.Json;
using SpireMentor;

internal static class FrameV6Tests
{
    private sealed class Card
    {
        public Card(uint uid, string name) { Uid = uid; Name = name; }
        public uint Uid { get; }
        public string Name { get; }
    }

    private sealed class Mob
    {
        public Mob(uint cid, string name) { Cid = cid; Name = name; }
        public uint Cid { get; }
        public string Name { get; }
        public bool Alive = true;
    }

    private sealed class Potion
    {
    }

    /// <summary>The live board: hand, the fight's enemies (combat.Enemies, dead ones included), belt, player.</summary>
    private sealed class Board : ICombatIndexView
    {
        public readonly List<Card> Hand = new();
        public readonly List<Mob> Enemies = new();
        public readonly Potion?[] Belt = new Potion?[3];
        public readonly Mob Me = new(1, "me");

        public int? HandIndex(object? card, uint? cardUid)
        {
            int i = Hand.FindIndex(c => ReferenceEquals(c, card));
            if (i < 0 && cardUid is uint uid)
            {
                i = Hand.FindIndex(c => c.Uid == uid);
            }
            return i < 0 ? null : i;
        }

        public TargetAt Target(object? creature, uint? combatId)
        {
            if (creature == null && combatId == null)
            {
                return new TargetAt(true, null);
            }
            Mob? m = creature as Mob ?? Enemies.Find(e => e.Cid == combatId) ?? (Me.Cid == combatId ? Me : null);
            if (m == null || !m.Alive)
            {
                return new TargetAt(false, null);
            }
            int i = Enemies.FindIndex(e => ReferenceEquals(e, m));
            return new TargetAt(true, i < 0 ? null : i);
        }

        public int? PotionSlot(object? potion, int? slot)
        {
            if (potion == null)
            {
                return slot is int s && s >= 0 && s < Belt.Length && Belt[s] != null ? s : null;
            }
            int i = Array.FindIndex(Belt, p => ReferenceEquals(p, potion));
            return i < 0 ? null : i;
        }

        public string StepLabel(int kind, uint? cardUid, string? cardId, uint? targetUid, int? slot)
        {
            string what = kind switch
            {
                FrameActionKind.EndTurn => "End turn",
                FrameActionKind.PlayCard => Hand.Find(c => c.Uid == cardUid)?.Name ?? cardId ?? "?",
                FrameActionKind.UsePotion => $"potion@{slot}",
                _ => "?",
            };
            Mob? t = Enemies.Find(e => e.Cid == targetUid);
            return t == null ? what : $"{what} -> {t.Name}";
        }
    }

    public static void Run(Action<string, string?, string?> check)
    {
        Request(check);
        Capability(check);
        Routes(check);
        ReplyParse(check);
        Convert(check);
        DeadEnemyZero(check);
        Plan(check);
        Tables(check);
    }

    // ---- the fixture: Strike x2 targets, Defend, a potion at the 2nd enemy, End turn

    private static (Board board, HandleTable table, FrameCapture frame, Card strike, Card defend, Mob e0, Mob e1, Potion fire) Fixture()
    {
        var b = new Board();
        var strike = new Card(17, "Strike");
        var defend = new Card(21, "Defend");
        var bash = new Card(30, "Bash");
        b.Hand.AddRange(new[] { strike, defend, bash });
        var e0 = new Mob(3, "Louse");
        var e1 = new Mob(5, "Cultist");
        b.Enemies.AddRange(new[] { e0, e1 });
        var fire = new Potion();
        b.Belt[1] = fire;
        var handles = new List<FrameHandle>
        {
            new(0, FrameActionKind.PlayCard, 17, 3, null, strike, e0, "Strike -> Louse"),
            new(1, FrameActionKind.PlayCard, 17, 5, null, strike, e1, "Strike -> Cultist"),
            new(2, FrameActionKind.PlayCard, 21, null, null, defend, null, "Defend"),
            new(3, FrameActionKind.UsePotion, null, 5, 1, fire, e1, "Fire Potion -> Cultist"),
            new(4, FrameActionKind.EndTurn, null, null, null, null, null, "End turn"),
        };
        // As the live kit states it: no fixed format, so no widths (KitInfo 0), header_ints 34.
        var kit = new KitWire("v0.114.0", "9a84953", 27, 2559, "abc123", true, false, "full",
            KitWire.Stated(0), KitWire.Stated(0), KitWire.Stated(34));
        var frame = new FrameCapture(1, 71, handles.Count, new byte[] { 1, 2, 3, 4 }, 305419896u, false, kit, handles, 12, 3, 3);
        var combat = new object();
        var table = new HandleTable(412, combat, 12, 3, 3, frame.Crc32, handles) { RequestId = "a77" };
        return (b, table, frame, strike, defend, e0, e1, fire);
    }

    private static void Request(Action<string, string?, string?> check)
    {
        var (_, _, frame, _, _, _, _, _) = Fixture();
        var request = new Dictionary<string, object>
        {
            ["type"] = "advice_request",
            ["advice_for"] = "combat_action",
            ["state_id"] = 412L,
            ["hand"] = new List<object> { new Dictionary<string, object?> { ["id"] = "STRIKE", ["uid"] = 17u } },
            ["capabilities"] = new Dictionary<string, object> { ["coach"] = 2, [FrameWire.CapabilityKey] = FrameWire.ModCapability },
        };
        FrameWire.Attach(request, frame, Array.Empty<int>());
        using JsonDocument doc = JsonDocument.Parse(JsonSerializer.Serialize(request));
        JsonElement root = doc.RootElement;
        JsonElement f = root.GetProperty("frame");
        check("v6 request keeps the board", root.GetProperty("hand")[0].GetProperty("uid").GetUInt32().ToString(), "17");
        check("v6 request advertises frame", root.GetProperty("capabilities").GetProperty("frame").GetInt32().ToString(), "1");
        check("v6 request has no exclude by default", root.TryGetProperty("exclude", out _).ToString(), "False");
        check("frame field order (appendix A)", string.Join(",", f.EnumerateObject().Select(p => p.Name)),
            "v,kit,kind,n_tok,n_cand,b64,crc32,expect_route,handles,labels,combat");
        check("frame.v", f.GetProperty("v").GetInt32().ToString(), "1");
        check("frame.kit fields", string.Join(",", f.GetProperty("kit").EnumerateObject().Select(p => p.Name)),
            "game,encoder_rev,obs_format,header_ints,vocab_n,vocab_sha,route_summary,privileged,drawtop");
        check("frame.kit header_ints", f.GetProperty("kit").GetProperty("header_ints").GetInt32().ToString(), "34");
        var stated = new Dictionary<string, object>();
        FrameWire.Attach(stated, frame with { Kit = frame.Kit with { TokFeats = 22, CandFeats = 14 } }, Array.Empty<int>());
        using (JsonDocument sd = JsonDocument.Parse(JsonSerializer.Serialize(stated)))
        {
            check("frame.kit with stated widths", string.Join(",", sd.RootElement.GetProperty("frame").GetProperty("kit").EnumerateObject().Select(p => p.Name)),
                "game,encoder_rev,obs_format,tok_feats,cand_feats,header_ints,vocab_n,vocab_sha,route_summary,privileged,drawtop");
        }
        check("frame.kit values", $"{f.GetProperty("kit").GetProperty("game").GetString()} {f.GetProperty("kit").GetProperty("obs_format").GetInt32()} " +
            $"{f.GetProperty("kit").GetProperty("route_summary").GetBoolean()} {f.GetProperty("kit").GetProperty("privileged").GetBoolean()} " +
            $"{f.GetProperty("kit").GetProperty("drawtop").GetString()}", "v0.114.0 27 True False full");
        check("frame counts", $"{f.GetProperty("kind").GetInt32()} {f.GetProperty("n_tok").GetInt32()} {f.GetProperty("n_cand").GetInt32()}", "1 71 5");
        check("frame.b64", f.GetProperty("b64").GetString(), "AQIDBA==");
        check("frame.crc32 is unsigned", f.GetProperty("crc32").GetUInt32().ToString(), "305419896");
        check("frame.expect_route", f.GetProperty("expect_route").GetBoolean().ToString(), "False");
        JsonElement h = f.GetProperty("handles");
        check("one handle per candidate", h.GetArrayLength().ToString(), "5");
        check("card handle", $"{h[1].GetProperty("k").GetInt32()} {h[1].GetProperty("card").GetUInt32()} {h[1].GetProperty("tgt").GetUInt32()}", "2 17 5");
        check("untargeted card handle", string.Join(",", h[2].EnumerateObject().Select(p => p.Name)), "k,card");
        check("potion handle", string.Join(",", h[3].EnumerateObject().Select(p => $"{p.Name}={p.Value}")), "k=3,tgt=5,slot=1");
        check("end turn handle", string.Join(",", h[4].EnumerateObject().Select(p => p.Name)), "k");
        check("labels follow candidates", f.GetProperty("labels")[3].GetString(), "Fire Potion -> Cultist");
        check("frame.combat", string.Join(",", f.GetProperty("combat").EnumerateObject().Select(p => $"{p.Name}={p.Value}")),
            "combat_uid=12,round=3,turn=3");
        check("no position index on the request frame", (f.GetRawText().Contains("card_index") || f.GetRawText().Contains("target_index")).ToString(), "False");

        var again = new Dictionary<string, object>();
        FrameWire.Attach(again, frame, new[] { 1, 3 });
        using JsonDocument againDoc = JsonDocument.Parse(JsonSerializer.Serialize(again));
        check("re-ask carries exclude", againDoc.RootElement.GetProperty("exclude").GetRawText(), "[1,3]");

        var noTarget = frame with { CombatUid = null };
        using JsonDocument nt = JsonDocument.Parse(JsonSerializer.Serialize(FrameWire.FrameObject(noTarget)));
        check("unknown combat uid is null", nt.RootElement.GetProperty("combat").GetProperty("combat_uid").ValueKind.ToString(), "Null");
    }

    private static void Capability(Action<string, string?, string?> check)
    {
        int Cap(string json)
        {
            using JsonDocument d = JsonDocument.Parse(json);
            return FrameWire.Capability(d.RootElement);
        }
        check("frame capability at top level", Cap("""{"action":"advice","capabilities":{"coach":2,"frame":1},"advice":{}}""").ToString(), "1");
        check("frame capability inside advice", Cap("""{"action":"advice","advice":{"capabilities":{"frame":1}}}""").ToString(), "1");
        check("no frame capability", Cap("""{"action":"advice","capabilities":{"coach":2},"advice":{}}""").ToString(), "0");
        check("negative frame capability", Cap("""{"capabilities":{"frame":-3}}""").ToString(), "0");
        check("non-number frame capability", Cap("""{"capabilities":{"frame":"yes"}}""").ToString(), "0");
        check("not an object", Cap("[1]").ToString(), "0");
    }

    private static void Routes(Action<string, string?, string?> check)
    {
        string R(FrameLaneMode m, bool off, int cap, bool sus) => FrameLaneRules.Route(m, off, cap, sus).ToString();
        // off: today's path, whatever the advisor says
        check("route off", R(FrameLaneMode.Off, false, 1, false), "Legacy");
        // shadow: never v6, even with a v6 advisor
        check("route shadow, v6 advisor", R(FrameLaneMode.Shadow, false, 1, false), "Shadow");
        check("route shadow, kit failed", R(FrameLaneMode.Shadow, true, 1, false), "Legacy");
        // on: v6 only with the advisor's capability and a live kit
        check("route on, v6 advisor", R(FrameLaneMode.On, false, 1, false), "V6");
        check("route on, newer advisor", R(FrameLaneMode.On, false, 2, false), "V6");
        check("route on, advisor without frame", R(FrameLaneMode.On, false, 0, false), "Shadow");
        check("route on, kit refused (GameCompat)", R(FrameLaneMode.On, true, 1, false), "Legacy");
        check("route on, v6 suspended", R(FrameLaneMode.On, false, 1, true), "Shadow");
        check("v6 suspends after", FrameLaneRules.MaxV6FailuresInARow.ToString(), "3");
    }

    private const string V6Reply = """
        {"v":6,"stage":"final","brain":"instinct","model":"alphadefect-fool-v4_v5000","note":"AlphaDefect v5000",
         "best":{"cand":1},
         "options":[{"cand":3,"prob":0.10,"dv":-0.02,"ev":4.8,"d_hp":-3.5},
                    {"cand":1,"prob":0.71,"dv":0.03,"ev":4.9,"d_hp":-1.25,"is_best":true},
                    {"cand":4,"prob":0.05},
                    {"cand":1,"prob":0.5},
                    {"cand":9,"prob":0.14}],
         "plan":[{"cand":1},{"k":2,"card":21},{"k":3,"slot":1,"tgt":5},{"k":2,"card_id":"CARD.JOY"},{"k":1}],
         "estimate":{"p_run":0.30,"p_fight":0.93},
         "track_b":{"status":"skipped","why":"gate: bijection"},
         "search":{"ran":true,"changed":false,"sims":32},
         "contract":{"ok":false,"violations":["C-OUT-3"]}}
        """;

    private static AdviceV6Reply ParseReply(string json)
    {
        using JsonDocument d = JsonDocument.Parse(json);
        return AdviceV6.Parse(d.RootElement);
    }

    private static void ReplyParse(Action<string, string?, string?> check)
    {
        bool IsV6(string json)
        {
            using JsonDocument d = JsonDocument.Parse(json);
            return AdviceV6.IsV6(d.RootElement);
        }
        check("v6 reply is v6", IsV6(V6Reply).ToString(), "True");
        check("today's reply is not v6", IsV6("""{"best":{"action":"play","card_index":0}}""").ToString(), "False");
        check("v5 is not v6", IsV6("""{"v":5}""").ToString(), "False");

        AdviceV6Reply r = ParseReply(V6Reply);
        check("v6 best.cand", r.BestCand?.ToString(), "1");
        check("v6 stage/brain/model", $"{r.Stage}/{r.Brain}/{r.Model}", "final/instinct/alphadefect-fool-v4_v5000");
        check("v6 options read", r.Options.Count.ToString(), "5");
        check("v6 option fields", $"{r.Options[1].Prob} {r.Options[1].Dv} {r.Options[1].Ev} {r.Options[1].DHp} {r.Options[1].IsBest}", "0.71 0.03 4.9 -1.25 True");
        check("v6 plan read", r.Plan.Count.ToString(), "5");
        check("v6 plan uid step", $"{r.Plan[2].Kind} {r.Plan[2].Slot} {r.Plan[2].TargetUid}", "3 1 5");
        check("v6 plan name-only step", r.Plan[3].CardId, "CARD.JOY");
        check("v6 estimate", r.Estimate?.PRun.ToString(System.Globalization.CultureInfo.InvariantCulture), "0.3");
        check("v6 track_b", $"{r.TrackBStatus}: {r.TrackBWhy}", "skipped: gate: bijection");
        check("v6 contract", $"{r.ContractOk} {string.Join(",", r.Violations)}", "False C-OUT-3");
        check("v6 search", $"{r.SearchRan} {r.SearchChanged}", "True False");
        check("clean reply has no position fields", r.PositionFields.Count.ToString(), "0");

        AdviceV6Reply bad = ParseReply("""
            {"v":6,"best":{"cand":0,"card_index":2,"target_index":0},
             "options":[{"cand":0,"slot":1}],"plan":[{"cand":0},{"k":3,"slot":1,"card_index":4}]}
            """);
        check("C-OUT-6 position fields noted", string.Join(",", bad.PositionFields),
            "best.card_index,best.target_index,options[0].slot,plan[1].card_index");
    }

    private static void Convert(Action<string, string?, string?> check)
    {
        var (board, table, _, strike, defend, _, _, _) = Fixture();
        SimAdvice? a = AdviceV6.ToSimAdvice(ParseReply(V6Reply), table, board, out string? why, out string? stale);
        check("v6 converts", (a != null).ToString(), "True");
        check("v6 converts: no failure", why, null);
        check("v6 converts: not stale", stale, null);
        SimBestAction best = a!.Best!;
        check("best from handle", $"{best.Action} card={best.CardIndex} tgt={best.TargetIndex} slot={best.Slot}", "play card=0 tgt=1 slot=-1");
        check("best keeps the handle", $"{best.Cand} {ReferenceEquals(best.Frame, table)}", "1 True");
        check("best label from the frame", best.Label, "Strike -> Cultist");
        // options: unique, in range, best first then by prob; positions computed
        check("options deduped and in range", string.Join(",", a.Options.Select(o => o.Label)),
            "Strike -> Cultist,Fire Potion -> Cultist,End turn");
        check("option ranks", string.Join(",", a.Options.Select(o => o.PickRank)), "0,1,2");
        check("only the best is best", string.Join(",", a.Options.Select(o => o.IsBest)), "True,False,False");
        check("potion option slot + target", $"{a.Options[1].Action} {a.Options[1].Slot} {a.Options[1].TargetIndex}", "potion 1 1");
        check("end turn option has no positions", $"{a.Options[2].Action} {a.Options[2].CardIndex?.ToString() ?? "-"} {a.Options[2].TargetIndex?.ToString() ?? "-"}", "end_turn - -");
        check("prob drives the bar", a.Options[0].VisitShare?.ToString(System.Globalization.CultureInfo.InvariantCulture), "0.71");
        check("fight head values kept", $"{a.Options[0].Dv} {a.Options[0].Ev}", "0.03 4.9");
        check("estimate carried", (a.Estimate != null).ToString(), "True");
        check("v6 reply kept for the log", (a.V6 != null).ToString(), "True");

        // The hand moved under the reply (a card drawn in front): positions follow the objects.
        board.Hand.Insert(0, new Card(40, "Dazed"));
        a = AdviceV6.ToSimAdvice(ParseReply(V6Reply), table, board, out _, out _);
        check("hand index follows the card", a!.Best!.CardIndex.ToString(), "1");

        // Unusable replies: the caller falls back to today's path.
        check("no best.cand", (AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"options":[]}"""), table, board, out why, out _) == null).ToString(), "True");
        check("no best.cand says why", why, "v6 reply without best.cand");
        check("best.cand out of range", (AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":9}}"""), table, board, out why, out _) == null).ToString(), "True");
        check("best.cand out of range says why", why, "best.cand 9 outside the frame's 5 candidates");
        check("negative best.cand", (AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":-1}}"""), table, board, out _, out _) == null).ToString(), "True");

        // The card left the hand: shown, no executable best.
        board.Hand.Remove(defend);
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":2},"options":[{"cand":2,"prob":1}]}"""), table, board, out why, out stale);
        check("gone card: still rendered", (a != null && why == null).ToString(), "True");
        check("gone card: no best", (a!.Best == null).ToString(), "True");
        check("gone card: stale reason", stale, "cand 2 (Defend): the card is no longer in the hand");
        check("gone card: option has no hand mark", a.Options[0].CardIndex?.ToString() ?? "-", "-");

        // The potion moved slot (the belt was re-ordered): found by reference.
        var (b2, t2, _, _, _, _, _, fire) = Fixture();
        b2.Belt[1] = null;
        b2.Belt[2] = fire;
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":3}}"""), t2, b2, out _, out _);
        check("potion found by reference", $"{a!.Best!.Action} {a.Best.Slot} {a.Best.TargetIndex}", "potion 2 1");
        b2.Belt[2] = new Potion();
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":3}}"""), t2, b2, out _, out stale);
        check("potion gone: no best", $"{a!.Best == null} {stale}", "True cand 3 (Fire Potion -> Cultist): the potion is no longer on the belt");
    }

    /// <summary>Enemy 0 dies: the handle on enemy 1 must still aim at enemy 1 (by combat_id), never at a shifted index.</summary>
    private static void DeadEnemyZero(Action<string, string?, string?> check)
    {
        // The game keeps the dead enemy in combat.Enemies: enemy 1 stays index 1.
        var (board, table, _, _, _, e0, _, _) = Fixture();
        e0.Alive = false;
        SimAdvice a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":1}}"""), table, board, out _, out _)!;
        check("enemy 0 dead (kept in list): target stays enemy 1", a.Best!.TargetIndex.ToString(), "1");

        // The game dropped the dead enemy from the list: enemy 1 is now index 0, by combat_id.
        board.Enemies.Remove(e0);
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":1}}"""), table, board, out _, out _)!;
        check("enemy 0 dead (removed): target is the living enemy's new index", a.Best!.TargetIndex.ToString(), "0");
        check("enemy 0 dead (removed): potion at enemy 1 follows too",
            AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":3}}"""), table, board, out _, out _)!.Best!.TargetIndex.ToString(), "0");

        // The handle aimed at the dead enemy: no executable best, never redirected.
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":0}}"""), table, board, out _, out string? stale)!;
        check("handle on the dead enemy: no best", (a.Best == null).ToString(), "True");
        check("handle on the dead enemy: stale", stale, "cand 0 (Strike -> Louse): the target is gone");

        // Plan steps name targets by combat_id as well.
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":2},"plan":[{"cand":2},{"k":2,"card":17,"tgt":5}]}"""), table, board, out _, out _)!;
        check("plan target by combat_id after enemy 0 died", $"{a.Plan[1].CardIndex} {a.Plan[1].TargetIndex}", "0 0");
    }

    private static void Plan(Action<string, string?, string?> check)
    {
        var (board, table, _, _, _, _, _, _) = Fixture();
        SimAdvice a = AdviceV6.ToSimAdvice(ParseReply(V6Reply), table, board, out _, out _)!;
        check("plan steps", string.Join(" | ", a.Plan.Select(p => $"{p.Action}:{p.CardIndex?.ToString() ?? "-"}:{p.TargetIndex?.ToString() ?? "-"}:{p.Slot?.ToString() ?? "-"}")),
            "play:0:1:- | play:1:-:- | potion:-:1:1 | play:-:-:- | end_turn:-:-:-");
        check("plan labels", string.Join(" | ", a.Plan.Select(p => p.Label)),
            "Strike -> Cultist | Defend | potion@1 -> Cultist | CARD.JOY | End turn");

        // plan[0] is not best (C-OUT-4): best alone
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":1},"plan":[{"cand":2},{"k":1}]}"""), table, board, out _, out _)!;
        check("plan not starting at best is cut", string.Join(",", a.Plan.Select(p => p.Label)), "Strike -> Cultist");

        // a step whose card the hand does not have: the plan stops before it
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":1},"plan":[{"cand":1},{"k":2,"card":99},{"k":1}]}"""), table, board, out _, out _)!;
        check("unknown uid stops the plan", a.Plan.Count.ToString(), "1");

        // a step at a dead target stops the plan
        board.Enemies[1].Alive = false;
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":2},"plan":[{"cand":2},{"k":2,"card":17,"tgt":5},{"k":1}]}"""), table, board, out _, out _)!;
        check("dead target stops the plan", a.Plan.Count.ToString(), "1");

        // no plan in the reply: none in the advice
        a = AdviceV6.ToSimAdvice(ParseReply("""{"v":6,"best":{"cand":4}}"""), table, board, out _, out _)!;
        check("no plan", a.Plan.Count.ToString(), "0");
        check("end turn best", $"{a.Best!.Action} {a.Best.CardIndex} {a.Best.TargetIndex}", "end_turn -1 -1");
    }

    private static void Tables(Action<string, string?, string?> check)
    {
        var (_, table, _, strike, defend, e0, e1, fire) = Fixture();
        object combat = table.CombatRef!;
        check("same generation", table.SameGeneration("a77", combat, 3, 3, out _).ToString(), "True");
        check("other request", table.SameGeneration("a78", combat, 3, 3, out string? why).ToString(), "False");
        check("other request says why", why, "handle table of request a77 used for a78");
        check("other fight", table.SameGeneration("a77", new object(), 3, 3, out why).ToString() + " " + why, "False another fight");
        check("other turn", table.SameGeneration("a77", combat, 4, 4, out why).ToString() + " " + why, "False round/turn 4/4, captured at 3/3");
        check("unsent table", new HandleTable(1, combat, 1, 1, 1, 0, table.Handles).SameGeneration(null, combat, 1, 1, out _).ToString(), "False");

        // action record `cand` by reference
        check("cand of a targeted play", table.FindCand(FrameActionKind.PlayCard, strike, e1)?.ToString(), "1");
        check("cand of the other target", table.FindCand(FrameActionKind.PlayCard, strike, e0)?.ToString(), "0");
        check("cand of an untargeted play", table.FindCand(FrameActionKind.PlayCard, defend, null)?.ToString(), "2");
        check("ambiguous play without target", table.FindCand(FrameActionKind.PlayCard, strike, null)?.ToString(), null);
        check("cand of a potion", table.FindCand(FrameActionKind.UsePotion, fire, e1)?.ToString(), "3");
        check("cand of end turn", table.FindCand(FrameActionKind.EndTurn, null, null)?.ToString(), "4");
        check("a move the frame did not list", table.FindCand(FrameActionKind.PlayCard, new Card(17, "Strike"), e1)?.ToString(), null);
        check("handle out of range", (table.At(5) == null && table.At(-1) == null).ToString(), "True");

        // exclusion: once is a re-ask, twice excludes; kept by the move's
        // objects, so a re-capture of the same turn (new bytes, new table)
        // maps it onto its candidate there; another turn starts over.
        var ex = new ExcludeTracker();
        ex.Refused(table, 2);
        check("one refusal: no exclude", string.Join(",", ex.For(table)), "");
        ex.Refused(table, 2);
        ex.Refused(table, 0);
        ex.Refused(table, 0);
        check("two refusals: excluded", string.Join(",", ex.For(table)), "0,2");
        check("refusals counted", ex.Total.ToString(), "4");
        var reordered = new List<FrameHandle>
        {
            table.Handles[4] with { Index = 0 },
            table.Handles[2] with { Index = 1 },
            table.Handles[1] with { Index = 2 },
            table.Handles[0] with { Index = 3 },
        };
        var recapture = new HandleTable(413, combat, 12, 3, 3, 999u, reordered) { RequestId = "a78" };
        check("re-capture of the same turn: excluded by move", string.Join(",", ex.For(recapture)), "1,3");
        var nextTurn = new HandleTable(414, combat, 12, 4, 4, 999u, table.Handles) { RequestId = "a79" };
        check("another turn starts over", string.Join(",", ex.For(nextTurn)), "");
        check("another turn resets the count", ex.Total.ToString(), "0");
        ex.Refused(nextTurn, 9);
        check("out-of-range refusal ignored", ex.Total.ToString(), "0");
    }
}
