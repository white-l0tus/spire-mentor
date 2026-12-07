// V6RoundTrip -- the wire v6 round trip, C# -> Rust -> C#, on a recorded
// real-game session (design 7 W1-4; run_v6_roundtrip.sh runs it end to end).
//
//   build <requests.jsonl> <frames.jsonl> <out.jsonl>
//       The advisor's request log (`--record-requests`) and the mod's frame
//       log (frame_lane = shadow) of the same session, joined on state_id:
//       every combat advice_request whose turn has a captured frame gets the
//       lane exactly as SimAdvisor.cs attaches it (capabilities with
//       `frame`, then FrameWire.Attach on a FrameCapture made the way
//       FrameLane.CaptureCombatCore makes it, kit fields from the log's
//       kit_info record). Every other message is copied as it was, so the
//       advisor's mirror follows the session.
//
//   check <built.jsonl> <replies.jsonl> [<legacy-replies.jsonl>]
//         [--require-kinds Map,CardSelect,...] [--require-map-potion]
//       The advisor's replies to the built log (SimAdvisor --replay --out),
//       read by the mod's AdviceV6: a fight turn with its board through
//       ToSimAdvice (positions from the request's board), every other frame
//       -- a card select in a fight, every screen out of one, as
//       FrameDump writes them (W2-5) -- through ToScreenAdvice. With a
//       second reply file (the same session replayed without frames), the
//       v6 best fight move is compared with the old path's.
//       Exit 0 only when every frame request came back as advice.v 6 with
//       contract.ok, a usable best and capabilities.frame >= 1; with
//       --require-kinds, when frames of each named DecisionKind were answered;
//       with --require-map-potion, when a map frame carried a potion
//       (use_potion_ooc) and came back usable.

using System.Text.Json;
using SpireMentor;

return args.Length switch
{
    4 when args[0] == "build" => RoundTrip.Build(args[1], args[2], args[3]),
    >= 3 when args[0] == "check" => RoundTrip.Check(
        args[1], args[2],
        args.Length >= 4 && !args[3].StartsWith("--", StringComparison.Ordinal) ? args[3] : null,
        Opt(args, "--require-kinds")?.Split(',', StringSplitOptions.RemoveEmptyEntries) ?? Array.Empty<string>(),
        args.Contains("--require-map-potion")),
    _ => Usage(),
};

static string? Opt(string[] a, string name)
{
    int i = Array.IndexOf(a, name);
    return i >= 0 && i + 1 < a.Length ? a[i + 1] : null;
}

static int Usage()
{
    Console.Error.WriteLine("usage: V6RoundTrip build <requests.jsonl> <frames.jsonl> <out.jsonl>");
    Console.Error.WriteLine("       V6RoundTrip check <built.jsonl> <replies.jsonl> [<legacy-replies.jsonl>] [--require-kinds K,...] [--require-map-potion]");
    return 2;
}

internal static class RoundTrip
{
    private static IEnumerable<JsonElement> Lines(string path)
    {
        foreach (string line in File.ReadLines(path))
        {
            if (!string.IsNullOrWhiteSpace(line))
            {
                using JsonDocument d = JsonDocument.Parse(line);
                yield return d.RootElement.Clone();
            }
        }
    }

    private static string? Str(JsonElement e, string k) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(k, out JsonElement v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static long? Long(JsonElement e, string k) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(k, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetInt64() : null;

    private static bool Bool(JsonElement e, string k) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(k, out JsonElement v) && v.ValueKind == JsonValueKind.True;

    private static bool IsFrameRequest(JsonElement m) =>
        Str(m, "type") == "advice_request" && m.TryGetProperty("frame", out JsonElement f) && f.ValueKind == JsonValueKind.Object;

    /// <summary>A fight turn with its board (the recorded session's): AdviceV6.ToSimAdvice; anything else is a screen frame.</summary>
    private static bool IsFightTurnWithBoard(JsonElement m) =>
        Str(m, "advice_for") == "combat_action" && m.TryGetProperty("hand", out JsonElement h) && h.ValueKind == JsonValueKind.Array;

    private static readonly string[] KindNames =
        { "Stuck", "Combat", "CardSelect", "CardReward", "Bundle", "Rewards", "Event", "RestSite", "Shop", "Treasure", "Minigame", "Map", "GameOver" };

    private static string KindName(int k) => k >= 0 && k < KindNames.Length ? KindNames[k] : "k" + k;

    /// <summary>
    /// The screen as the wire shows it (no game objects): a pick's option
    /// index is its candidate number, a potion its handle's belt slot.
    /// </summary>
    private sealed class WireView : IScreenOptionView
    {
        public int? OptionIndex(FrameHandle h) => FrameActionKind.ScreenVerb(h.Kind) == "choose" ? h.Index : null;

        public (int Col, int Row)? MapCoord(FrameHandle h) => null;

        public int? PotionSlot(FrameHandle h) => h.PotionSlot;

        public string? Gone(FrameHandle h) => null;
    }

    // -- build -----------------------------------------------------------

    /// <summary>A frame-log record as FrameLane.CaptureCombatCore turns the kit's frame into a FrameCapture.</summary>
    private static FrameCapture CaptureOf(JsonElement rec, JsonElement info)
    {
        JsonElement f = rec.GetProperty("frame");
        var handles = new List<FrameHandle>();
        JsonElement labels = f.GetProperty("labels");
        int i = 0;
        foreach (JsonElement h in f.GetProperty("handles").EnumerateArray())
        {
            uint? U(string k) => h.TryGetProperty(k, out JsonElement x) && x.ValueKind == JsonValueKind.Number ? x.GetUInt32() : null;
            int? slot = h.TryGetProperty("slot", out JsonElement s) && s.ValueKind == JsonValueKind.Number ? s.GetInt32() : null;
            string label = i < labels.GetArrayLength() ? labels[i].GetString() ?? "" : "";
            handles.Add(new FrameHandle(i, h.GetProperty("k").GetInt32(), U("card"), U("tgt"), slot, null, null, label));
            i++;
        }
        JsonElement combat = f.GetProperty("combat");
        int I(JsonElement e, string k) => e.TryGetProperty(k, out JsonElement x) && x.ValueKind == JsonValueKind.Number ? x.GetInt32() : 0;
        var kit = new KitWire(
            Str(info, "Game") ?? "", Str(info, "EncoderRev") ?? "", f.GetProperty("obs_format").GetInt32(),
            I(info, "VocabN"), Str(info, "VocabSha") ?? "", Bool(info, "RouteSummary"), Bool(info, "Privileged"),
            Str(rec.GetProperty("meta"), "drawtop") ?? "none",
            KitWire.Stated(I(info, "TokFeats")), KitWire.Stated(I(info, "CandFeats")), KitWire.Stated(I(info, "HeaderInts")));
        int? combatUid = combat.TryGetProperty("combat_uid", out JsonElement cu) && cu.ValueKind == JsonValueKind.Number ? cu.GetInt32() : null;
        return new FrameCapture(
            f.GetProperty("kind").GetInt32(), f.GetProperty("n_tok").GetInt32(), f.GetProperty("n_cand").GetInt32(),
            Convert.FromBase64String(f.GetProperty("b64").GetString()!), f.GetProperty("crc32").GetUInt32(),
            Bool(f, "expect_route"), kit, handles, combatUid, I(combat, "round"), I(combat, "turn"));
    }

    public static int Build(string requestsPath, string framesPath, string outPath)
    {
        JsonElement? info = null;
        var frames = new Dictionary<long, JsonElement>();
        foreach (JsonElement r in Lines(framesPath))
        {
            switch (Str(r, "type"))
            {
                case "kit_info":
                    info = r;
                    break;
                case "frame" when Long(r, "state_id") is long sid:
                    frames[sid] = r;
                    break;
            }
        }
        if (info is not JsonElement kitInfo || !Bool(kitInfo, "Ok"))
        {
            Console.Error.WriteLine("build: the frame log has no kit_info record with Ok = true");
            return 2;
        }
        int attached = 0, combat = 0, bytesSame = 0;
        using var w = new StreamWriter(outPath);
        foreach (JsonElement m in Lines(requestsPath))
        {
            if (Str(m, "type") == "advice_request" && Str(m, "advice_for") == "combat_action")
            {
                combat++;
                if (Long(m, "state_id") is long sid && frames.TryGetValue(sid, out JsonElement rec))
                {
                    FrameCapture c = CaptureOf(rec, kitInfo);
                    var state = JsonSerializer.Deserialize<Dictionary<string, object>>(m.GetRawText())!;
                    // SimAdvisor.ModCapabilities with frame_lane = on and the kit loaded.
                    state["capabilities"] = new Dictionary<string, object> { ["coach"] = 2, [FrameWire.CapabilityKey] = FrameWire.ModCapability };
                    FrameWire.Attach(state, c, Array.Empty<int>());
                    var fo = (Dictionary<string, object?>)state["frame"];
                    if ((string?)fo["b64"] == rec.GetProperty("frame").GetProperty("b64").GetString())
                    {
                        bytesSame++;
                    }
                    w.WriteLine(JsonSerializer.Serialize(state));
                    attached++;
                    continue;
                }
            }
            w.WriteLine(m.GetRawText());
        }
        Console.WriteLine($"build: {combat} combat requests, {attached} with the v6 lane attached ({bytesSame} frame bytes identical to the log), {frames.Count} frames");
        return attached > 0 && bytesSame == attached ? 0 : 1;
    }

    // -- check -----------------------------------------------------------

    /// <summary>The request's board as the live view would see it (HandleExec's LiveCombatIndexView, by UID).</summary>
    private sealed class BoardView : ICombatIndexView
    {
        private readonly List<uint?> _hand = new();
        private readonly List<(uint? Id, bool Alive)> _enemies = new();
        private readonly HashSet<int> _slots = new();

        public BoardView(JsonElement req)
        {
            uint? U(JsonElement e, string k) => e.TryGetProperty(k, out JsonElement x) && x.ValueKind == JsonValueKind.Number ? x.GetUInt32() : null;
            foreach (JsonElement c in req.GetProperty("hand").EnumerateArray())
            {
                _hand.Add(U(c, "uid"));
            }
            foreach (JsonElement e in req.GetProperty("enemies").EnumerateArray())
            {
                bool alive = !e.TryGetProperty("is_alive", out JsonElement a) || a.ValueKind != JsonValueKind.False;
                _enemies.Add((U(e, "combat_id"), alive));
            }
            if (req.TryGetProperty("potions", out JsonElement ps) && ps.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement p in ps.EnumerateArray())
                {
                    if (!Bool(p, "empty") && p.TryGetProperty("slot", out JsonElement s) && s.ValueKind == JsonValueKind.Number)
                    {
                        _slots.Add(s.GetInt32());
                    }
                }
            }
        }

        public int? HandIndex(object? card, uint? cardUid)
        {
            int i = cardUid is uint u ? _hand.IndexOf(u) : -1;
            return i >= 0 ? i : null;
        }

        public TargetAt Target(object? creature, uint? combatId)
        {
            if (combatId is not uint id)
            {
                return new TargetAt(true, null);
            }
            int i = _enemies.FindIndex(e => e.Id == id);
            if (i >= 0)
            {
                return new TargetAt(_enemies[i].Alive, i);
            }
            // Not an enemy: the player (a self-targeted potion) or an ally, as
            // LiveCombatIndexView reads it (the board has no player combat_id).
            return new TargetAt(true, null);
        }

        public int? PotionSlot(object? potion, int? slot) => slot is int s && _slots.Contains(s) ? s : null;

        public string StepLabel(int kind, uint? cardUid, string? cardId, uint? targetUid, int? slot) =>
            $"k{kind} card={cardUid?.ToString() ?? cardId ?? "-"} tgt={targetUid?.ToString() ?? "-"}";
    }

    private static HandleTable TableOf(JsonElement req)
    {
        JsonElement f = req.GetProperty("frame");
        var handles = new List<FrameHandle>();
        JsonElement labels = f.GetProperty("labels");
        int i = 0;
        foreach (JsonElement h in f.GetProperty("handles").EnumerateArray())
        {
            uint? U(string k) => h.TryGetProperty(k, out JsonElement x) && x.ValueKind == JsonValueKind.Number ? x.GetUInt32() : null;
            int? slot = h.TryGetProperty("slot", out JsonElement s) && s.ValueKind == JsonValueKind.Number ? s.GetInt32() : null;
            handles.Add(new FrameHandle(i, h.GetProperty("k").GetInt32(), U("card"), U("tgt"), slot, null, null, labels[i].GetString() ?? ""));
            i++;
        }
        int kind = f.GetProperty("kind").GetInt32();
        HandleTable table = kind == FrameDecisionKind.Combat
            ? new HandleTable(Long(req, "state_id") ?? -1, null, null, 0, 0, f.GetProperty("crc32").GetUInt32(), handles)
            : HandleTable.ForScreen(Long(req, "state_id") ?? -1, kind, null, "", null, null, 0, 0, f.GetProperty("crc32").GetUInt32(), handles);
        table.RequestId = Str(req, "request_id");
        return table;
    }

    private static Dictionary<string, JsonElement> AdviceByRequest(string path)
    {
        var by = new Dictionary<string, JsonElement>();
        foreach (JsonElement r in Lines(path))
        {
            if (Str(r, "request_id") is string id && r.TryGetProperty("advice", out _))
            {
                by[id] = r;
            }
        }
        return by;
    }

    private static string Move(string action, int? card, int? target, int? slot) =>
        $"{action} card={card?.ToString() ?? "-"} tgt={target?.ToString() ?? "-"} slot={slot?.ToString() ?? "-"}";

    public static int Check(string builtPath, string repliesPath, string? legacyPath, string[] requireKinds, bool requireMapPotion)
    {
        // per DecisionKind: frames, v6 + contract ok + usable, best verbs
        var perKind = new SortedDictionary<string, int[]>();
        var bestVerbs = new SortedDictionary<string, int>();
        int mapPotionFrames = 0, mapPotionUsable = 0, mapPotionBest = 0;
        var replies = AdviceByRequest(repliesPath);
        Dictionary<string, JsonElement>? legacy = legacyPath != null ? AdviceByRequest(legacyPath) : null;
        int n = 0, noReply = 0, notV6 = 0, capOk = 0, contractOk = 0, unusable = 0, stale = 0, planSteps = 0, positionFields = 0;
        int same = 0, compared = 0;
        var trackB = new SortedDictionary<string, int>();
        var violations = new SortedDictionary<string, int>();
        var problems = new List<string>();
        var diffs = new List<string>();
        foreach (JsonElement req in Lines(builtPath).Where(IsFrameRequest))
        {
            n++;
            string id = Str(req, "request_id") ?? "?";
            string kindName = KindName(req.GetProperty("frame").GetProperty("kind").GetInt32());
            int[] pk = perKind.TryGetValue(kindName, out int[]? have) ? have : perKind[kindName] = new int[2];
            pk[0]++;
            bool mapPotion = kindName == "Map" && req.GetProperty("frame").GetProperty("handles").EnumerateArray()
                .Any(h => h.GetProperty("k").GetInt32() == FrameActionKind.UsePotion);
            if (mapPotion)
            {
                mapPotionFrames++;
            }
            if (!replies.TryGetValue(id, out JsonElement root))
            {
                noReply++;
                problems.Add($"{id}: no advice reply");
                continue;
            }
            if (FrameWire.Capability(root) >= 1)
            {
                capOk++;
            }
            JsonElement adviceEl = root.GetProperty("advice");
            if (!AdviceV6.IsV6(adviceEl))
            {
                notV6++;
                string why = adviceEl.TryGetProperty("contract", out JsonElement c) ? c.GetRawText() : "(no contract)";
                problems.Add($"{id}: not a v6 reply: {why}");
                continue;
            }
            AdviceV6Reply r = AdviceV6.Parse(adviceEl);
            if (r.ContractOk == true)
            {
                contractOk++;
            }
            else
            {
                problems.Add($"{id}: contract.ok = {r.ContractOk?.ToString() ?? "absent"}: {string.Join("; ", r.Violations)}");
            }
            foreach (string v in r.Violations)
            {
                string key = JsonDocument.Parse(v).RootElement is { ValueKind: JsonValueKind.Object } o && Str(o, "id") is string vid ? vid : v;
                violations[key] = violations.GetValueOrDefault(key) + 1;
            }
            string tb = r.TrackBStatus ?? "absent";
            if (r.TrackBWhy != null && tb != "ok")
            {
                tb += ": " + (r.TrackBWhy.Length > 60 ? r.TrackBWhy[..60] : r.TrackBWhy);
            }
            trackB[tb] = trackB.GetValueOrDefault(tb) + 1;
            positionFields += r.PositionFields.Count;
            HandleTable table = TableOf(req);
            SimAdvice? sa = IsFightTurnWithBoard(req)
                ? AdviceV6.ToSimAdvice(r, table, new BoardView(req), out string? whyNot, out string? staleWhy)
                : AdviceV6.ToScreenAdvice(r, table, new WireView(), out whyNot, out staleWhy);
            if (sa == null)
            {
                unusable++;
                problems.Add($"{id}: AdviceV6.ToSimAdvice refused: {whyNot}");
                continue;
            }
            if (staleWhy != null || sa.Best == null)
            {
                stale++;
                problems.Add($"{id}: stale best: {staleWhy}");
                continue;
            }
            planSteps += sa.Plan.Count;
            if (r.ContractOk == true)
            {
                pk[1]++;
            }
            string verb = $"{kindName}:{FrameActionKind.Name(table.At(sa.Best.Cand)!.Kind)}";
            bestVerbs[verb] = bestVerbs.GetValueOrDefault(verb) + 1;
            if (mapPotion && r.ContractOk == true)
            {
                mapPotionUsable++;
                if (table.At(sa.Best.Cand)!.Kind == FrameActionKind.UsePotion)
                {
                    mapPotionBest++;
                }
            }
            if (legacy != null && legacy.TryGetValue(id, out JsonElement old) &&
                old.GetProperty("advice").TryGetProperty("best", out JsonElement ob) && ob.ValueKind == JsonValueKind.Object)
            {
                int? I(string k) => ob.TryGetProperty(k, out JsonElement x) && x.ValueKind == JsonValueKind.Number ? x.GetInt32() : null;
                string oldMove = Move(Str(ob, "action") ?? "?", I("card_index"), I("target_index"), Str(ob, "action") == "potion" ? I("slot") : null);
                SimBestAction b = sa.Best;
                string newMove = Move(b.Action, b.Action == "play" ? b.CardIndex : null, b.TargetIndex >= 0 ? b.TargetIndex : null, b.Action == "potion" ? b.Slot : null);
                compared++;
                if (oldMove == newMove)
                {
                    same++;
                }
                else
                {
                    diffs.Add($"{id} (state {Long(req, "state_id")}): v6 {newMove} [{b.Label}] vs old {oldMove}");
                }
            }
        }
        var summary = new Dictionary<string, object?>
        {
            ["frame_requests"] = n,
            ["no_reply"] = noReply,
            ["not_v6"] = notV6,
            ["capabilities_frame_ok"] = capOk,
            ["contract_ok"] = contractOk,
            ["adviceV6_unusable"] = unusable,
            ["stale_best"] = stale,
            ["plan_steps"] = planSteps,
            ["position_fields"] = positionFields,
            ["track_b"] = trackB,
            ["violations"] = violations,
            ["legacy_compared"] = legacy != null ? compared : null,
            ["legacy_same_best"] = legacy != null ? same : null,
            ["per_kind_frames_ok"] = perKind.ToDictionary(kv => kv.Key, kv => $"{kv.Value[1]}/{kv.Value[0]}"),
            ["best_moves"] = bestVerbs,
            ["map_potion_frames"] = mapPotionFrames,
            ["map_potion_usable"] = mapPotionUsable,
            ["map_potion_best"] = mapPotionBest,
        };
        Console.WriteLine(JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true, Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }));
        foreach (string p in problems.Take(20))
        {
            Console.WriteLine("PROBLEM " + p);
        }
        foreach (string d in diffs.Take(20))
        {
            Console.WriteLine("DIFF " + d);
        }
        var missingKinds = requireKinds.Where(k => !perKind.TryGetValue(k, out int[]? c) || c[1] == 0).ToList();
        foreach (string k in missingKinds)
        {
            Console.WriteLine($"PROBLEM no answered frame of kind {k}");
        }
        if (requireMapPotion && mapPotionUsable == 0)
        {
            Console.WriteLine("PROBLEM no map frame with a potion (use_potion_ooc) came back usable");
        }
        bool ok = n > 0 && noReply == 0 && notV6 == 0 && unusable == 0 && contractOk == n && capOk == n && positionFields == 0
                  && missingKinds.Count == 0 && (!requireMapPotion || mapPotionUsable > 0);
        Console.WriteLine(ok ? "V6RoundTrip: OK" : "V6RoundTrip: FAILED");
        return ok ? 0 : 1;
    }
}
