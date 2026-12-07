// FrameDump -- every decision kind's kit frame as the mod sends it (design 7
// W2-5; run_v6_roundtrip_screens.sh drives the whole round trip).
//
//   FrameDump --frames <frames.jsonl> --requests <v6_requests.jsonl>
//             [--runs FOOL:4] [--seed DFBW2] [--agent-seed 1] [--max-steps 4000] [--god]
//             [--grant SCROLL_BOXES,...] [--grant-potion ENTROPIC_BREW,BLOOD_POTION,...]
//             [--with-combat] [--kit <Sts2LiveFrame.dll>] [--id-prefix d]
//
// --grant-potion fills the belt at the start of each run with potions usable
// out of a fight, so map and screen frames carry use_potion_ooc candidates
// (the G1 map, request a107, had Entropic Brew); STS2_FORCE_CRYSTAL_SPHERE=1
// and --grant SCROLL_BOXES reach the crystal sphere and the card bundle, as
// the kit's own checker does.
//
// The AlphaDefect headless engine plays random legal runs. At every decision
// the live kit is handed a LiveContext built by reflection from the engine's
// own model objects -- the same property names and values the mod's screen
// describers put in FrameInputs (SimScreenAdvice) -- and its LiveFrame is
// read by the mod's own FrameKitReader. Decision frames go to the frame log
// (FrameKitReader.FrameRecord, the mod's record) and, as v6 advice_requests,
// to the request file (FrameWire.Attach, the mod's wire); automatic steps
// (LiveFrame.Auto) go to the frame log only, as the mod logs them.
// Fight turns are left out unless --with-combat: their round trip runs on a
// recorded real-game session (run_v6_roundtrip.sh), with its board.
//
// Exit 0 when frames of every kind the runs reached were written and the kit
// never switched itself off.

using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using SpireMentor;
using Sts2Headless;

GameAssemblies.Register();
return Dump.Run(args);

internal static class Dump
{
    private static string Arg(string[] args, string name, string def)
    {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : def;
    }

    /// <summary>The wire's advice_for for a decision kind (the mod's describers; Rust contract::surface_kinds).</summary>
    private static string AdviceFor(DecisionKind k) => k switch
    {
        DecisionKind.Combat => "combat_action",
        DecisionKind.CardSelect => "card_select",
        DecisionKind.CardReward => "card_reward",
        DecisionKind.Bundle => "card_bundle",
        DecisionKind.Rewards => "reward_screen",
        DecisionKind.Event => "event",
        DecisionKind.RestSite => "rest_site",
        DecisionKind.Shop => "shop",
        DecisionKind.Treasure => "treasure",
        DecisionKind.Minigame => "crystal_sphere",
        DecisionKind.Map => "map_select",
        _ => "unknown",
    };

    /// <summary>request_id prefix: corpora dumped apart and replayed together keep their ids apart.</summary>
    private static string _idPrefix = "d";

    [MethodImpl(MethodImplOptions.NoInlining)]
    public static int Run(string[] args)
    {
        string framesPath = Arg(args, "--frames", "frames.jsonl");
        string requestsPath = Arg(args, "--requests", "v6_requests.jsonl");
        var runs = Arg(args, "--runs", "FOOL:4").Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(x => x.Split(':')).Select(p => (ch: p[0], n: p.Length > 1 ? int.Parse(p[1]) : 1)).ToList();
        string seedPrefix = Arg(args, "--seed", "DFBW2");
        int agentSeed = int.Parse(Arg(args, "--agent-seed", "1"));
        int maxSteps = int.Parse(Arg(args, "--max-steps", "4000"));
        bool god = args.Contains("--god");
        bool withCombat = args.Contains("--with-combat");
        _idPrefix = Arg(args, "--id-prefix", "d");
        string[] grant = Arg(args, "--grant", "").Split(',', StringSplitOptions.RemoveEmptyEntries);
        string[] grantPotions = Arg(args, "--grant-potion", "").Split(',', StringSplitOptions.RemoveEmptyEntries);
        string kitDll = Arg(args, "--kit", AppContext.GetData("Sts2LiveFrameDll") as string ?? "Sts2LiveFrame.dll");

        Bootstrap.Init();
        Vocab.Load();
        Observation.RouteSummary = true; Observation.Privileged = false; Observation.FutureContent = false; Observation.Oracle = false;
        Observation.FormatOverride = null;
        RunSession.LoopCut = true; RunSession.StallTurns = 0;
        var kit = new Kit(kitDll, Path.GetDirectoryName(Path.GetFullPath(Vocab.DefaultPath))!, AppContext.GetData("Sts2GameVersion") as string);
        if (!FrameKitReader.Get<bool>(kit.Info, "Ok"))
        {
            Console.Error.WriteLine("FrameDump: the kit refused to start: " + FrameKitReader.Get<string?>(kit.Info, "Why"));
            return 1;
        }

        using var frames = new StreamWriter(framesPath);
        using var requests = new StreamWriter(requestsPath);
        var info = new Dictionary<string, object?> { ["dll"] = kitDll, ["load_context"] = "Default" };
        foreach (PropertyInfo p in kit.Info.GetType().GetProperties())
        {
            info[p.Name] = p.GetValue(kit.Info);
        }
        frames.WriteLine(FrameLaneRules.EventRecord(DateTime.UtcNow, "kit_info", info));

        var stats = new SortedDictionary<string, int[]>();      // kind -> frames, autos, nulls, potion handles
        long stateId = 0;
        int runNo = 0;
        foreach (var (ch, n) in runs)
        {
            for (int i = 0; i < n; i++, runNo++)
            {
                string seed = $"{seedPrefix}{runNo}";
                (Decision last, int steps) = PlayOne(ch, seed, agentSeed + runNo, maxSteps, god, withCombat, grant, grantPotions, kit, frames, requests, stats, ref stateId);
                Console.WriteLine($"[dump] {ch} {seed}: {last.Kind} floor {RunSession.State.TotalFloor}, {steps} decisions");
                if (kit.DisabledReason is { } off)
                {
                    Console.Error.WriteLine("FrameDump: the kit switched itself off: " + off);
                    return 1;
                }
            }
        }
        Console.WriteLine($"[dump] {"kind",-11} {"frames",6} {"auto",5} {"null",5} {"potion",6}");
        foreach (var (kind, s) in stats)
        {
            Console.WriteLine($"[dump] {kind,-11} {s[0],6} {s[1],5} {s[2],5} {s[3],6}");
        }
        int total = stats.Values.Sum(s => s[0]);
        Console.WriteLine($"[dump] {total} frame requests in {requestsPath}");
        return total > 0 ? 0 : 1;
    }

    private static (Decision last, int steps) PlayOne(
        string character, string seed, int agentSeed, int maxSteps, bool god, bool withCombat, string[] grant, string[] grantPotions, Kit kit,
        StreamWriter frames, StreamWriter requests, SortedDictionary<string, int[]> stats, ref long stateId)
    {
        using var run = RunSession.Start(character, 10, seed);
        foreach (string id in grant)
        {
            var me = RunSession.State.Players[0];
            var relic = (MegaCrit.Sts2.Core.Models.RelicModel)MegaCrit.Sts2.Core.Models.ModelDb.GetById<MegaCrit.Sts2.Core.Models.RelicModel>(
                new MegaCrit.Sts2.Core.Models.ModelId("RELIC", id)).ToMutable();
            var t = Pump.Instance.Start(() => MegaCrit.Sts2.Core.Commands.RelicCmd.Obtain(relic, me));
            Pump.Instance.RunUntilIdle();
            if (t.IsFaulted) throw new InvalidOperationException($"--grant {id}: " + t.Exception!.GetBaseException().Message);
        }
        foreach (string id in grantPotions)
        {
            var me = RunSession.State.Players[0];
            var potion = MegaCrit.Sts2.Core.Models.ModelDb.GetById<MegaCrit.Sts2.Core.Models.PotionModel>(
                new MegaCrit.Sts2.Core.Models.ModelId("POTION", id)).ToMutable();
            var t = Pump.Instance.Start(() => MegaCrit.Sts2.Core.Commands.PotionCmd.TryToProcure(potion, me));
            Pump.Instance.RunUntilIdle();
            if (t.IsFaulted) throw new InvalidOperationException($"--grant-potion {id}: " + t.Exception!.GetBaseException().Message);
        }
        var rng = new Random(agentSeed);
        object? buffed = null;
        for (int i = 0; i < maxSteps; i++)
        {
            Decision d = run.GetDecision();
            if (d.Kind is DecisionKind.GameOver or DecisionKind.Stuck)
            {
                return (d, i);
            }
            if (god && d.Kind == DecisionKind.Combat)
            {
                Buff(ref buffed);
            }
            if (withCombat || d.Kind != DecisionKind.Combat)
            {
                Capture(kit, run, d, character, seed, i, frames, requests, stats, ++stateId);
            }
            int j = rng.Next(d.Choices.Count);
            if (d.Kind == DecisionKind.Combat && d.Choices.Count > 1)
            {
                j = rng.NextDouble() < 0.15 ? d.Choices.Count - 1 : rng.Next(d.Choices.Count - 1);
            }
            if (d.Kind == DecisionKind.CardSelect && d.Choices[^1].Kind == ActionKind.ConfirmSelection && d.Choices.Count > 1)
            {
                j = rng.NextDouble() < 0.3 ? d.Choices.Count - 1 : rng.Next(d.Choices.Count - 1);
            }
            run.Choose(d, j);
        }
        return (new Decision(DecisionKind.Stuck) { Context = "step limit" }, maxSteps);
    }

    private static void Capture(
        Kit kit, RunSession run, Decision d, string character, string seed, int step,
        StreamWriter frames, StreamWriter requests, SortedDictionary<string, int[]> stats, long stateId)
    {
        string kind = d.Kind.ToString();
        int[] s = stats.TryGetValue(kind, out int[]? have) ? have : stats[kind] = new int[4];
        object? frame = kit.Capture(ContextFor(kit, run, d));
        if (frame == null)
        {
            s[2]++;
            Console.WriteLine($"[dump] {seed}#{step} {kind}: no frame ({kit.LastError ?? "no reason"})");
            return;
        }
        string adviceFor = AdviceFor(d.Kind);
        KitRead read = FrameKitReader.Read(frame, kit.Info, Label);
        if (read.Auto is KitAuto auto)
        {
            s[1]++;
            frames.WriteLine(FrameKitReader.AutoRecord(auto, DateTime.UtcNow, stateId, adviceFor, auto.Target?.GetType().Name));
            return;
        }
        if (FrameKitReader.FrameRecord(read, DateTime.UtcNow, stateId, read.Meta?.Turn ?? 0, adviceFor, 0) is string record)
        {
            frames.WriteLine(record);
        }
        if (read.Frame is not FrameCapture capture)
        {
            s[2]++;
            Console.WriteLine($"[dump] {seed}#{step} {kind}: {read.Error}");
            return;
        }
        s[0]++;
        if (capture.Handles.Any(h => h.Kind == FrameActionKind.UsePotion))
        {
            s[3]++;
        }
        var me = RunSession.State.Players[0];
        // The envelope the advisor's run tracking reads (SimStateExtractor's
        // ApplyEnvelope keys the brain routing looks at), then the lane as
        // SimAdvisor.RequestScreenAdvice attaches it.
        var request = new Dictionary<string, object>
        {
            ["type"] = "advice_request",
            ["advice_for"] = adviceFor,
            ["request_id"] = $"{_idPrefix}{stateId}",
            ["state_id"] = stateId,
            ["game_version"] = AppContext.GetData("Sts2GameVersion") as string ?? "",
            ["player_count"] = 1,
            ["floor"] = RunSession.State.TotalFloor,
            ["act"] = RunSession.State.CurrentActIndex + 1,
            ["run_state"] = new Dictionary<string, object?>
            {
                ["character"] = character,
                ["ascension"] = 10,
                ["hp"] = me.Creature.CurrentHp,
                ["max_hp"] = me.Creature.MaxHp,
                ["gold"] = me.Gold,
            },
            ["capabilities"] = new Dictionary<string, object> { ["coach"] = 2, [FrameWire.CapabilityKey] = FrameWire.ModCapability },
            ["brain"] = "instinct",
            ["frame_dump"] = new Dictionary<string, object> { ["seed"] = seed, ["step"] = step, ["kind"] = kind },
        };
        FrameWire.Attach(request, capture, Array.Empty<int>());
        requests.WriteLine(JsonSerializer.Serialize(request));
    }

    /// <summary>A plain label (the mod puts the game's localized names here; Rust does not read labels).</summary>
    private static string? Label(FrameHandle h) => h.A switch
    {
        MegaCrit.Sts2.Core.Models.AbstractModel m => $"{FrameActionKind.Name(h.Kind)} {m.Id.Entry}",
        _ => FrameActionKind.Name(h.Kind) + (h.At is int at ? $" #{at}" : ""),
    };

    // ---- the LiveContext of the engine's current decision, as the mod fills it (Golden.cs's ContextFor)

    private static readonly PropertyInfo SelectedIndicesProp = typeof(RunSession).GetProperty("SelectedIndices", BindingFlags.Instance | BindingFlags.NonPublic)!;
    private static readonly PropertyInfo CancelUsedProp = typeof(RunSession).GetProperty("SelectCancelUsedHere", BindingFlags.Instance | BindingFlags.NonPublic)!;
    private static readonly PropertyInfo FailedProp = typeof(RunSession).GetProperty("FailedInRoom", BindingFlags.Instance | BindingFlags.NonPublic)!;

    private static object ContextFor(Kit kit, RunSession run, Decision d)
    {
        if (d.Kind == DecisionKind.Combat)
        {
            return kit.CombatContext;
        }
        var p = new Dictionary<string, object?>();
        if (d.Kind != DecisionKind.Rewards && RewardsFlow.ActiveSet is { } aset)
        {
            p["RewardSet"] = aset;
            p["ActiveReward"] = RewardsFlow.ActiveChoice;
            p["RewardAttempted"] = RewardsFlow.ActiveAttempted?.ToList();
        }
        string screen;
        switch (d.Kind)
        {
            case DecisionKind.CardSelect:
            {
                screen = "CardSelect";
                var pc = run.Selector.Pending!;
                p["SelectOptions"] = pc.Options;
                p["SelectMin"] = pc.Min;
                p["SelectMax"] = pc.Max;
                p["SelectCancelable"] = pc.Cancelable;
                p["SelectedIndices"] = ((IReadOnlyList<int>)SelectedIndicesProp.GetValue(run)!).ToList();
                p["SelectPromptTable"] = pc.Info?.PromptTable;
                p["SelectPromptKey"] = pc.Info?.PromptKey;
                p["SelectMethod"] = pc.Info?.Method;
                p["SelectEnchantment"] = pc.Info?.Enchantment;
                p["SelectSource"] = pc.Info?.Source;
                p["SelectCancelUsed"] = (bool)CancelUsedProp.GetValue(run)!;
                break;
            }
            case DecisionKind.CardReward:
            {
                screen = "CardReward";
                var cr = FakeScreens.CardReward!;
                p["RewardCards"] = cr.Cards.Select(c => c.Card).ToList();
                p["RewardAlternatives"] = cr.Alternatives;
                break;
            }
            case DecisionKind.Bundle:
                screen = "Bundle";
                p["Bundles"] = FakeScreens.Bundle!.Bundles;
                break;
            case DecisionKind.Rewards:
                screen = "Rewards";
                p["RewardSet"] = RewardsFlow.Pending!.Set;
                p["RewardAttempted"] = RewardsFlow.Pending.Attempted.ToList();
                break;
            case DecisionKind.Minigame:
                screen = "CrystalSphere";
                p["Minigame"] = FakeScreens.CrystalSphere;
                break;
            case DecisionKind.Event:
                screen = "Event";
                break;
            case DecisionKind.RestSite:
                screen = "Rest";
                break;
            case DecisionKind.Shop:
                screen = "Shop";
                p["ShopFailed"] = ((IReadOnlyCollection<object>)FailedProp.GetValue(run)!).ToList();
                break;
            case DecisionKind.Treasure:
                screen = "Treasure";
                break;
            case DecisionKind.Map:
                screen = "Map";
                break;
            default:
                throw new InvalidOperationException("decision kind " + d.Kind);
        }
        return kit.NewContext(screen, p);
    }

    private static void Buff(ref object? buffed)
    {
        var cs = MegaCrit.Sts2.Core.Combat.CombatManager.Instance.DebugOnlyGetState();
        if (cs == null || ReferenceEquals(cs, buffed))
        {
            return;
        }
        buffed = cs;
        var me = RunSession.State.Players[0].Creature;
        var ctx = new MegaCrit.Sts2.Core.GameActions.Multiplayer.ThrowingPlayerChoiceContext();
        Pump.Instance.Start(async () =>
        {
            await MegaCrit.Sts2.Core.Commands.PowerCmd.Apply<MegaCrit.Sts2.Core.Models.Powers.PlatingPower>(ctx, me, 999m, me, null);
            await MegaCrit.Sts2.Core.Commands.PowerCmd.Apply<MegaCrit.Sts2.Core.Models.Powers.RegenPower>(ctx, me, 999m, me, null);
        });
        Pump.Instance.RunUntilIdle();
    }
}

/// <summary>The kit, loaded by path and called by reflection as FrameLane.cs does.</summary>
internal sealed class Kit
{
    private readonly MethodInfo _capture;
    private readonly Type _fk;
    private readonly Type _ctxType;
    private readonly Type _screenType;

    public readonly object CombatContext;
    public readonly object Info;

    public Kit(string dll, string kitDir, string? gameVersion)
    {
        Assembly asm = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(dll));
        _fk = asm.GetType("Sts2LiveFrame.FrameKit", throwOnError: true)!;
        Type optT = asm.GetType("Sts2LiveFrame.KitOptions", throwOnError: true)!;
        object opts = Activator.CreateInstance(optT)!;
        optT.GetProperty("RunningGameVersion")!.SetValue(opts, gameVersion);
        optT.GetProperty("HardBudgetMs")!.SetValue(opts, 0.0);     // this server's time is not the game PC's budget
        optT.GetProperty("HarmonyId")!.SetValue(opts, "spirementor.liveframe");
        Info = _fk.GetMethod("Init")!.Invoke(null, new[] { kitDir, opts })!;
        _capture = _fk.GetMethod("Capture")!;
        _ctxType = asm.GetType("Sts2LiveFrame.LiveContext", throwOnError: true)!;
        _screenType = asm.GetType("Sts2LiveFrame.LiveScreen", throwOnError: true)!;
        CombatContext = _ctxType.GetField("Combat")!.GetValue(null)!;
    }

    public object NewContext(string screen, IReadOnlyDictionary<string, object?> props)
    {
        object ctx = Activator.CreateInstance(_ctxType)!;
        _ctxType.GetProperty("Screen")!.SetValue(ctx, Enum.Parse(_screenType, screen));
        foreach (var (name, value) in props)
        {
            (_ctxType.GetProperty(name) ?? throw new MissingMemberException("Sts2LiveFrame.LiveContext", name)).SetValue(ctx, value);
        }
        return ctx;
    }

    public object? Capture(object ctx) => _capture.Invoke(null, new[] { ctx });

    public string? DisabledReason => (string?)_fk.GetProperty("DisabledReason")!.GetValue(null);

    public string? LastError => (string?)_fk.GetProperty("LastError")!.GetValue(null);
}
