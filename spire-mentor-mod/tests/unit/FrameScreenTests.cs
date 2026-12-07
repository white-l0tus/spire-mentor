// FrameScreenTests.cs -- the Direct Frame Bridge lane's Wave 2 game-free
// parts (design 7 W2-3 / W2-5): frame_lane_kinds and the per-kind route
// (FrameLaneRules), a screen frame on the wire (no `combat` out of a fight),
// the frame log's screen record and automatic step (FrameLaneRules /
// FrameKitReader), the kit's LiveFrame read by reflection (FrameKitReader
// over stand-in kit objects), the screen handle table's generation check,
// and the v6 reply to a screen frame turned into the HUD's SimAdvice
// (AdviceV6.ToScreenAdvice) -- the G1 map with a usable potion among them.

using System.Text.Json;
using SpireMentor;

internal static class FrameScreenTests
{
    // ---- stand-ins for the kit's public types (FrameKit.cs): read by property name only

    public sealed class FakeHandle
    {
        public int Index { get; init; }
        public int Kind { get; init; }
        public object? A { get; init; }
        public object? B { get; init; }
        public int? Slot { get; init; }
        public object? Ref { get; init; }
        public string? Key { get; init; }
        public float F0 { get; init; }
        public float F1 { get; init; }
        public float F2 { get; init; }
        public uint? CardUid { get; init; }
        public uint? TargetUid { get; init; }
        public int? PotionSlot { get; init; }
    }

    public sealed class FakeMeta
    {
        public int Format { get; init; } = 27;
        public bool ExpectRoute { get; init; }
        public string DrawTop { get; init; } = "none";
        public double EncodeMs { get; init; } = 0.8;
        public bool PurityChecked { get; init; } = true;
        public bool PurityOk { get; init; } = true;
        public IReadOnlyList<string> PurityDiffs { get; init; } = Array.Empty<string>();
        public uint Crc32 { get; init; }
        public int? CombatUid { get; init; }
        public int Round { get; init; }
        public int Turn { get; init; }
        public int VocabMissing { get; init; }
        public int Step { get; init; }
        public string Screen { get; init; } = "";
        public double RulesMs { get; init; } = 0.1;
        public string? BudgetWarning { get; init; }
    }

    public sealed class FakeAuto
    {
        public string Kind { get; init; } = "";
        public int Count { get; init; }
        public int? Slot { get; init; }
        public object? Target { get; init; }
    }

    public sealed class FakeFrame
    {
        public byte[] Bytes { get; init; } = Array.Empty<byte>();
        public int Kind { get; init; }
        public int NumTokens { get; init; }
        public int NumCands { get; init; }
        public IReadOnlyList<FakeHandle> Handles { get; init; } = Array.Empty<FakeHandle>();
        public IReadOnlyList<string> Labels { get; init; } = Array.Empty<string>();
        public FakeMeta Meta { get; init; } = new();
        public FakeAuto? Auto { get; init; }
    }

    public sealed class FakeInfo
    {
        public string Game { get; init; } = "v0.114.0";
        public string EncoderRev { get; init; } = "9182e2b";
        public int TokFeats { get; init; }
        public int CandFeats { get; init; }
        public int HeaderInts { get; init; } = 32;
        public int VocabN { get; init; } = 2048;
        public string VocabSha { get; init; } = "ab12";
        public bool RouteSummary { get; init; } = true;
        public bool Privileged { get; init; }
    }

    private sealed class MapNode
    {
        public MapNode(int col, int row) { Col = col; Row = row; }
        public int Col { get; }
        public int Row { get; }
    }

    private sealed class Brew
    {
    }

    /// <summary>The screen as the HUD sees it: option objects in order, map nodes' places, the belt.</summary>
    private sealed class FakeScreen : IScreenOptionView
    {
        public readonly List<object?> Options = new();
        public readonly object?[] Belt = new object?[3];

        public int? OptionIndex(FrameHandle h)
        {
            object? o = h.Kind == FrameActionKind.Buy ? h.Ref : h.A;
            int i = o == null ? -1 : Options.FindIndex(x => ReferenceEquals(x, o));
            return FrameActionKind.ScreenVerb(h.Kind) == "choose" && i >= 0 ? i : null;
        }

        public (int Col, int Row)? MapCoord(FrameHandle h) => h.A is MapNode n ? (n.Col, n.Row) : null;

        public int? PotionSlot(FrameHandle h)
        {
            int i = Array.FindIndex(Belt, b => b != null && ReferenceEquals(b, h.A));
            return i >= 0 ? i : null;
        }

        public string? Gone(FrameHandle h) =>
            FrameActionKind.ScreenVerb(h.Kind) == "potion" && PotionSlot(h) == null ? "the potion is no longer on the belt" : null;
    }

    public static void Run(Action<string, string?, string?> check)
    {
        Kinds(check);
        Routes(check);
        ReaderAndRecords(check);
        WireScreenFrame(check);
        MapWithPotion(check);
        ScreenTables(check);
        Verbs(check);
        PileSelect(check);
        AutoStepFallback(check);
    }

    // A combat pile pick (Wah Ki, Headbutt): the options are the pile, not the
    // screen's always-empty _cards (DFB G2: "submit 0 cards" for ever).
    private static void PileSelect(Action<string, string?, string?> check)
    {
        var pile = new List<string> { "STRIKE_B", "BASH_C", "DEFEND_A", "WOUND_A" };
        int Rarity(string c) => c[^1] - 'A';
        string P(Func<string, bool>? filter, bool draw) =>
            string.Join(",", CardGridRules.PileOptions(pile, filter, draw, Rarity));
        check("pile: discard keeps pile order", P(null, false), "STRIKE_B,BASH_C,DEFEND_A,WOUND_A");
        check("pile: draw sorts by rarity then card, hiding its order", P(null, true), "DEFEND_A,WOUND_A,STRIKE_B,BASH_C");
        check("pile: the screen's filter applies", P(c => c != "WOUND_A", false), "STRIKE_B,BASH_C,DEFEND_A");
        check("pile: filter then sort", P(c => c != "DEFEND_A", true), "WOUND_A,STRIKE_B,BASH_C");

        var none = Array.Empty<string>();
        check("grid options: the empty _cards is refused", CardGridRules.OptionsGap(none, pile), "the screen's card list is empty");
        check("grid options: empty with no holders is refused too", CardGridRules.OptionsGap(none, none), "the screen's card list is empty");
        check("grid options: a shown card missing is refused",
            CardGridRules.OptionsGap(new List<string> { "STRIKE_B" }, pile), "a card on the grid is not in the screen's card list");
        check("grid options: whole list, part shown", CardGridRules.OptionsGap(pile, new[] { "BASH_C" }), null);
    }

    private static void AutoStepFallback(Action<string, string?, string?> check)
    {
        var failed = new FailedAutoSteps();
        check("auto fallback: nothing failed", failed.Blocks(7, 2).ToString(), "False");
        failed.Note(7, 2);
        check("auto fallback: that screen, that round", failed.Blocks(7, 2).ToString(), "True");
        check("auto fallback: asked again, still today's path", failed.Blocks(7, 2).ToString(), "True");
        check("auto fallback: another screen", failed.Blocks(8, 2).ToString(), "False");
        check("auto fallback: the hand next round", failed.Blocks(7, 3).ToString(), "False");
    }

    private static void Kinds(Action<string, string?, string?> check)
    {
        string K(string? raw) => string.Join(",", FrameLaneRules.ParseKinds(raw, out _).OrderBy(k => Array.IndexOf(FrameLaneRules.AllKinds, k)));
        string all = string.Join(",", FrameLaneRules.AllKinds);
        check("kinds: absent = all", K(null), all);
        check("kinds: blank = all", K("  "), all);
        check("kinds: eleven", FrameLaneRules.AllKinds.Length.ToString(), "11");
        check("kinds: none", K("none"), "");
        check("kinds: kit names", K("Map, CardSelect"), "CardSelect,Map");
        check("kinds: snake and wire names", K("card_select;crystal_sphere rest_site map_select reward_screen card_bundle combat_action"),
            "Combat,CardSelect,Bundle,Rewards,CrystalSphere,Rest,Map");
        check("kinds: case-insensitive", K("SHOP,treasure,Event"), "Event,Shop,Treasure");
        FrameLaneRules.ParseKinds("Map,Nonsense", out string? note);
        check("kinds: unknown noted", (note != null && note.Contains("Nonsense")).ToString(), "True");
        check("kinds: unknown dropped", K("Map,Nonsense"), "Map");
    }

    private static void Routes(Action<string, string?, string?> check)
    {
        check("route: kind on, v6", FrameLaneRules.Route(FrameLaneMode.On, false, 1, false, kindOn: true).ToString(), "V6");
        check("route: kind taken out = today's path", FrameLaneRules.Route(FrameLaneMode.On, false, 1, false, kindOn: false).ToString(), "Legacy");
        check("route: kind taken out in shadow", FrameLaneRules.Route(FrameLaneMode.Shadow, false, 1, false, kindOn: false).ToString(), "Legacy");
        check("route: kind on, no capability", FrameLaneRules.Route(FrameLaneMode.On, false, 0, false, kindOn: true).ToString(), "Shadow");
        check("route: lane off wins", FrameLaneRules.Route(FrameLaneMode.Off, false, 1, false, kindOn: true).ToString(), "Legacy");
    }

    private static FakeFrame MapFrame(MapNode n0, MapNode n1, Brew brew) => new()
    {
        Bytes = new byte[] { 27, 0, 0, 0, 11, 0, 0, 0 },
        Kind = FrameDecisionKind.Map,
        NumTokens = 6,
        NumCands = 3,
        Handles = new[]
        {
            new FakeHandle { Index = 0, Kind = FrameActionKind.MapMove, A = n0 },
            new FakeHandle { Index = 1, Kind = FrameActionKind.MapMove, A = n1 },
            new FakeHandle { Index = 2, Kind = FrameActionKind.UsePotion, A = brew, PotionSlot = 0 },
        },
        Labels = new[] { "→ (5,11) Monster", "→ (6,11) Monster", "用 ENTROPIC_BREW" },
        Meta = new FakeMeta { ExpectRoute = true, Crc32 = 77u, Step = 41, Screen = "Map", BudgetWarning = "encode 6.1 ms > soft budget 5 ms" },
    };

    private static void ReaderAndRecords(Action<string, string?, string?> check)
    {
        var n0 = new MapNode(5, 11);
        var n1 = new MapNode(6, 11);
        var brew = new Brew();
        KitRead read = FrameKitReader.Read(MapFrame(n0, n1, brew), new FakeInfo(),
            h => h.Kind == FrameActionKind.MapMove && h.A is MapNode m ? $"Monster ({m.Col}, {m.Row})" : h.Kind == FrameActionKind.UsePotion ? "Use Entropic Brew" : null);
        FrameCapture f = read.Frame!;
        check("reader: decision, not auto", (read.Auto == null && read.Error == null).ToString(), "True");
        check("reader: screen", f.Screen, "Map");
        check("reader: kind", f.Kind.ToString(), "11");
        check("reader: relabelled", string.Join(" | ", f.Handles.Select(h => h.Label)), "Monster (5, 11) | Monster (6, 11) | Use Entropic Brew");
        check("reader: references kept", (ReferenceEquals(f.Handles[0].A, n0) && ReferenceEquals(f.Handles[2].A, brew)).ToString(), "True");
        check("reader: potion slot", f.Handles[2].PotionSlot?.ToString(), "0");
        check("reader: expect_route", f.ExpectRoute.ToString(), "True");
        check("reader: kit widths left unstated", (f.Kit.TokFeats == null && f.Kit.CandFeats == null && f.Kit.HeaderInts == 32).ToString(), "True");
        check("reader: no fight", (f.CombatUid == null).ToString(), "True");

        string line = FrameKitReader.FrameRecord(read, new DateTime(2026, 12, 7, 0, 0, 0, DateTimeKind.Utc), 905, 0, "map_select", 1.4)!;
        using JsonDocument doc = JsonDocument.Parse(line);
        JsonElement root = doc.RootElement;
        check("record: screen", root.GetProperty("screen").GetString(), "Map");
        check("record: advice_for", root.GetProperty("advice_for").GetString(), "map_select");
        check("record: expect_route from the kit", root.GetProperty("frame").GetProperty("expect_route").GetBoolean().ToString(), "True");
        check("record: budget warning kept", root.GetProperty("meta").GetProperty("budget_warning").GetString(), "encode 6.1 ms > soft budget 5 ms");
        check("record: step", root.GetProperty("meta").GetProperty("step").GetInt32().ToString(), "41");
        check("record: potion handle on the wire shape", handles(root)[2], "k=3 slot=0");
        check("record: labels are the mod's", root.GetProperty("frame").GetProperty("labels")[2].GetString(), "Use Entropic Brew");

        // Screen positions go to the log, never to the wire.
        var reward = new object();
        var alt = FrameKitReader.Read(new FakeFrame
        {
            Bytes = new byte[] { 1 },
            Kind = FrameDecisionKind.CardReward,
            NumTokens = 1,
            NumCands = 2,
            Handles = new[]
            {
                new FakeHandle { Index = 0, Kind = FrameActionKind.PickCardReward, A = reward, Slot = 0 },
                new FakeHandle { Index = 1, Kind = FrameActionKind.CardRewardAlt, Slot = 1, Key = "ALT_SKIP" },
            },
            Labels = new[] { "拿 X", "SKIP" },
            Meta = new FakeMeta { Screen = "CardReward" },
        }, new FakeInfo());
        check("reader: screen position", alt.Frame!.Handles[1].At?.ToString(), "1");
        check("reader: alternative key", alt.Frame!.Handles[1].Key, "ALT_SKIP");
        using JsonDocument altDoc = JsonDocument.Parse(FrameKitReader.FrameRecord(alt, DateTime.UtcNow, 1, 0, "card_reward", 0)!);
        JsonElement h1 = altDoc.RootElement.GetProperty("frame").GetProperty("handles")[1];
        check("record: position and key in the log", $"{h1.GetProperty("at").GetInt32()} {h1.GetProperty("key").GetString()}", "1 ALT_SKIP");
        var wire = FrameWire.FrameObject(alt.Frame!);
        string wireHandle = JsonSerializer.Serialize(((List<Dictionary<string, object?>>)wire["handles"]!)[1]);
        check("wire: no screen position, no key", wireHandle, "{\"k\":8}");

        // A broken invariant: logged, never a frame to send.
        KitRead bad = FrameKitReader.Read(new FakeFrame
        {
            Kind = FrameDecisionKind.Map, NumCands = 2,
            Handles = new[] { new FakeHandle { Kind = FrameActionKind.MapMove, A = n0 } },
            Meta = new FakeMeta { Screen = "Map" },
        }, new FakeInfo());
        check("reader: handle count mismatch refused", $"{bad.Frame == null} {bad.Error}", "True 1 handles for 2 candidates");
        check("reader: mismatch still logged", (FrameKitReader.FrameRecord(bad, DateTime.UtcNow, 1, 0, "map_select", 0) != null).ToString(), "True");

        // Automatic step (LiveFrame.Auto): no frame, its own record.
        var gold = new object();
        KitRead auto = FrameKitReader.Read(new FakeFrame
        {
            Kind = FrameDecisionKind.Rewards,
            Auto = new FakeAuto { Kind = "TakeReward", Target = gold },
            Meta = new FakeMeta { Screen = "Rewards", Step = 7 },
        }, new FakeInfo());
        check("auto: read", $"{auto.Frame == null} {auto.Auto?.Kind} {ReferenceEquals(auto.Auto?.Target, gold)}", "True TakeReward True");
        check("auto: no frame record", (FrameKitReader.FrameRecord(auto, DateTime.UtcNow, 1, 0, "reward_screen", 0) == null).ToString(), "True");
        using JsonDocument autoDoc = JsonDocument.Parse(FrameKitReader.AutoRecord(auto.Auto!, DateTime.UtcNow, 12, "reward_screen", "GoldReward"));
        check("auto: record", $"{autoDoc.RootElement.GetProperty("type").GetString()} {autoDoc.RootElement.GetProperty("auto").GetString()} {autoDoc.RootElement.GetProperty("screen").GetString()} {autoDoc.RootElement.GetProperty("target").GetString()}",
            "auto_step TakeReward Rewards GoldReward");

        static string[] handles(JsonElement root) => root.GetProperty("frame").GetProperty("handles").EnumerateArray()
            .Select(h => string.Join(" ", h.EnumerateObject().Select(p => $"{p.Name}={p.Value}"))).ToArray();
    }

    private static void WireScreenFrame(Action<string, string?, string?> check)
    {
        var brew = new Brew();
        KitRead read = FrameKitReader.Read(MapFrame(new MapNode(5, 11), new MapNode(6, 11), brew), new FakeInfo());
        Dictionary<string, object?> frame = FrameWire.FrameObject(read.Frame!);
        check("wire: a screen out of a fight has no combat", frame.ContainsKey("combat").ToString(), "False");
        check("wire: screen expect_route", frame["expect_route"]?.ToString(), "True");
        // A card select in a fight names its fight.
        var inFight = read.Frame! with { Kind = FrameDecisionKind.CardSelect, CombatUid = 4, Round = 2, Turn = 2, Screen = "CardSelect" };
        check("wire: a card select in a fight names it", FrameWire.FrameObject(inFight).ContainsKey("combat").ToString(), "True");
        var request = new Dictionary<string, object> { ["type"] = "advice_request", ["advice_for"] = "map_select" };
        FrameWire.Attach(request, read.Frame!, Array.Empty<int>());
        check("wire: screen request has no exclude", request.ContainsKey("exclude").ToString(), "False");
        using JsonDocument doc = JsonDocument.Parse(JsonSerializer.Serialize(request));
        check("wire: the map's potion is a slot handle", doc.RootElement.GetProperty("frame").GetProperty("handles")[2].GetRawText(), "{\"k\":3,\"slot\":0}");
    }

    /// <summary>The G1 map screen (request a107, 2026-12-07): two moves and a usable Entropic Brew (use_potion_ooc).</summary>
    private static void MapWithPotion(Action<string, string?, string?> check)
    {
        var n0 = new MapNode(5, 11);
        var n1 = new MapNode(6, 11);
        var brew = new Brew();
        KitRead read = FrameKitReader.Read(MapFrame(n0, n1, brew), new FakeInfo(),
            h => h.Kind == FrameActionKind.UsePotion ? "Use Entropic Brew" : h.A is MapNode m ? $"Monster ({m.Col}, {m.Row})" : null);
        var table = HandleTable.ForScreen(905, FrameDecisionKind.Map, "map-node", "map:11:5,11|6,11", null, null, 0, 0, 77u, read.Frame!.Handles);
        table.RequestId = "a107";
        var screen = new FakeScreen();
        screen.Options.Add(n0);
        screen.Options.Add(n1);
        screen.Belt[0] = brew;

        const string drink = """
        {"v": 6, "stage": "instinct", "brain": "instinct", "model": "AlphaDefect v5000", "note": "AlphaDefect",
         "best": {"cand": 2, "label": "Use Entropic Brew"},
         "options": [{"cand": 0, "prob": 0.1}, {"cand": 1, "prob": 0.2, "dv": -0.01, "ev_at": "Monster"}, {"cand": 2, "prob": 0.7, "is_best": true}],
         "path": [{"col": 6, "row": 11, "type": "Monster", "hop": 0, "hp": 61}],
         "track_b": {"status": "skipped", "why": "map: track B runs on fight turns"},
         "contract": {"ok": true, "violations": []}}
        """;
        using JsonDocument d = JsonDocument.Parse(drink);
        AdviceV6Reply r = AdviceV6.Parse(d.RootElement);
        SimAdvice? a = AdviceV6.ToScreenAdvice(r, table, screen, out string? why, out string? stale);
        check("map potion: usable", $"{a != null} {why ?? "-"} {stale ?? "-"}", "True - -");
        check("map potion: best is the potion", $"{a!.Best!.Action} cand={a.Best.Cand} slot={a.Best.Slot} index={a.Best.Index}", "potion cand=2 slot=0 index=-1");
        check("map potion: best executes by handle", ReferenceEquals(a.Best.Frame, table).ToString(), "True");
        check("map potion: best label", a.Best.Label, "Use Entropic Brew");
        check("map potion: options ranked", string.Join(",", a.Options.Select(o => o.Label)), "Use Entropic Brew,Monster (6, 11),Monster (5, 11)");
        check("map potion: map marker on the moves", $"{a.Options[1].Action} {a.Options[1].Col},{a.Options[1].Row} index={a.Options[1].Index}", "choose 6,11 index=1");
        check("map potion: annotation values kept", $"{a.Options[1].Dv} {a.Options[1].EvAt}", "-0.01 Monster");
        check("map potion: route preview", $"{a.Path.Count} {a.Path[0].Col},{a.Path[0].Row} hp={a.Path[0].Hp}", "1 6,11 hp=61");
        check("map potion: no position fields", r.PositionFields.Count.ToString(), "0");

        const string walk = """{"v": 6, "best": {"cand": 1}, "options": [{"cand": 1, "prob": 0.9}, {"cand": 7, "prob": 0.1}]}""";
        using JsonDocument w = JsonDocument.Parse(walk);
        SimAdvice? m = AdviceV6.ToScreenAdvice(AdviceV6.Parse(w.RootElement), table, screen, out _, out _);
        check("map move: choose the node", $"{m!.Best!.Action} index={m.Best.Index} cand={m.Best.Cand}", "choose index=1 cand=1");
        check("map move: out-of-frame option dropped", m.Options.Count.ToString(), "1");

        // The potion was drunk by hand meanwhile: shown, not played.
        screen.Belt[0] = null;
        SimAdvice? gone = AdviceV6.ToScreenAdvice(r, table, screen, out _, out string? staleWhy);
        check("map potion gone: shown, not played", $"{gone != null} {gone?.Best == null} {staleWhy}", "True True cand 2 (Use Entropic Brew): the potion is no longer on the belt");

        // Unusable replies fall back to today's path.
        using JsonDocument far = JsonDocument.Parse("""{"v": 6, "best": {"cand": 3}}""");
        check("screen reply: cand outside the frame", (AdviceV6.ToScreenAdvice(AdviceV6.Parse(far.RootElement), table, screen, out string? w2, out _) == null ? w2 : "used"),
            "best.cand 3 outside the frame's 3 candidates");
        var fightTurn = HandleTable.ForScreen(1, FrameDecisionKind.Map, "x", "s", null, null, 0, 0, 0,
            new[] { new FrameHandle(0, FrameActionKind.PlayCard, 5, null, null, null, null, "Strike") });
        using JsonDocument play = JsonDocument.Parse("""{"v": 6, "best": {"cand": 0}}""");
        check("screen reply: a fight move is not a screen move", AdviceV6.ToScreenAdvice(AdviceV6.Parse(play.RootElement), fightTurn, screen, out string? w3, out _) == null ? w3 : "used",
            "best.cand 0 is kind 2, not a screen move");
    }

    private static void ScreenTables(Action<string, string?, string?> check)
    {
        var node = new object();
        var table = HandleTable.ForScreen(3, FrameDecisionKind.Event, node, "event:P1:A|B", null, null, 0, 0, 1u,
            new[] { new FrameHandle(0, FrameActionKind.EventOption, null, null, null, "A", null, "A") });
        check("screen table: is screen", $"{table.IsScreen} {table.Kind}", "True 6");
        check("screen table: unsent", table.SameScreen(null, node, "event:P1:A|B", out _).ToString(), "False");
        table.RequestId = "a9";
        check("screen table: same screen", table.SameScreen("a9", node, "event:P1:A|B", out _).ToString(), "True");
        table.SameScreen("a9", new object(), "event:P1:A|B", out string? other);
        check("screen table: another node", other, "another screen");
        table.SameScreen("a9", node, "event:P2:C", out string? moved);
        check("screen table: the page moved on", moved, "the screen moved on (signature changed)");
        check("screen table: another request", table.SameScreen("a10", node, "event:P1:A|B", out _).ToString(), "False");
        var fight = new HandleTable(1, null, 1, 1, 1, 0, Array.Empty<FrameHandle>());
        check("fight table is not a screen", fight.IsScreen.ToString(), "False");
    }

    private static void Verbs(Action<string, string?, string?> check)
    {
        string V(int k) => FrameActionKind.ScreenVerb(k) ?? "-";
        check("verbs: picks", string.Join(",", new[] { 5, 7, 9, 10, 12, 13, 14, 15, 16, 18 }.Select(V).Distinct()), "choose");
        check("verbs: ways out", string.Join(",", new[] { 6, 8, 11, 17 }.Select(V).Distinct()), "skip");
        check("verbs: belt", $"{V(3)},{V(4)}", "potion,potion");
        check("verbs: fight moves are not screen moves", $"{V(1)},{V(2)}", "-,-");
        check("verbs: names", $"{FrameActionKind.Name(15)} {FrameActionKind.Name(3)} {FrameActionKind.Name(99)}", "MapMove UsePotion k99");
    }
}
