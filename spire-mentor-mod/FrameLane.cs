// FrameLane.cs -- Direct Frame Bridge lane
// (research_notes/fable_simadvisor_direct_frame_design_20261207.md, 7 W0-2,
// W1-1).
//
// The kit (Sts2LiveFrame.dll, the AlphaDefect observation encoder compiled
// for one game build) encodes each settled combat turn IN PROCESS from the
// game's own objects: frame bytes plus one handle per candidate holding the
// live card / creature / potion references. Every captured frame -- bytes,
// handles with card/target UIDs and potion slot, timings, the I-PURE result
// -- is appended to %LOCALAPPDATA%\SpireMentor\logs\frames\frames-*.jsonl.
//
// frame_lane (SpireMentor.conf, FrameLaneRules.Route):
//   off    (the default) -- every entry point returns on its first line; the
//          kit is never loaded, no file is opened, no patch is installed.
//   shadow -- frames are captured and logged; advice is today's.
//   on     -- wire v6: the combat request also carries the frame and its
//          handles (FrameWire), the reply names a candidate (AdviceV6) and
//          the mod executes that candidate's handle (HandleExec). Shadow
//          while the advisor has not advertised `capabilities.frame`; and
//          when the kit cannot load (build, GameCompat, purity), today's
//          path, untouched.
//
// The kit is loaded as soon as a run is on screen (Warm: the run's first
// room, a screen advice request), not at the first fight, so its draw-pile
// tracking patch is in place before the first combat starts and every
// fight's frames report drawtop = "full".
//
// The kit is built against one game build (FrameLaneRules.KitGameBuild) while
// this DLL binds to several, so it is never a compile-time reference: it is
// loaded by path into THIS assembly's load context (the game's: ModManager
// loads mods with AssemblyLoadContext.GetLoadContext(sts2)), so the kit's
// sts2 / 0Harmony / GodotSharp references resolve to the instances the game
// already runs, and called through reflection.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;

namespace SpireMentor;

internal static class FrameLane
{
    private static readonly FrameLaneMode Mode = ResolveMode();
    private static bool _dead;
    private static bool _initTried;
    private static Kit? _kit;
    private static StreamWriter? _log;
    private static int _errors;
    private static string? _lastKitError;
    private const int MaxErrors = 5;

    private static bool _v6Suspended;
    private static int _v6FailuresInARow;
    private static string? _lastPositionWarning;

    /// <summary>The lane runs (shadow or on).</summary>
    internal static bool Enabled => Mode != FrameLaneMode.Off;

    /// <summary>
    /// The kit is loaded and alive: the mod may advertise
    /// `capabilities.frame` on its requests (mode on only).
    /// </summary>
    internal static bool AdvertiseFrame => Mode == FrameLaneMode.On && !_dead && _kit != null && !_v6Suspended;

    /// <summary>What to do for this combat-turn request, given the advisor's last `capabilities.frame`.</summary>
    internal static FrameRoute Route(int advisorCapability) =>
        FrameLaneRules.Route(Mode, _dead || (_initTried && _kit == null), advisorCapability, _v6Suspended);

    private static FrameLaneMode ResolveMode()
    {
        FrameLaneMode mode = FrameLaneRules.Parse(SimConfig.Instance.FrameLane, out string? note);
        if (note != null)
        {
            Logger.Log("[FrameLane] " + note);
        }
        if (mode == FrameLaneMode.On)
        {
            Logger.Log("[FrameLane] frame_lane = on: combat turns go to an advisor with capabilities.frame as wire v6 frames; today's path otherwise.");
        }
        else if (mode == FrameLaneMode.Shadow)
        {
            Logger.Log("[FrameLane] frame_lane = shadow: combat frames are encoded in process and logged; advice is unchanged.");
        }
        return mode;
    }

    /// <summary>
    /// Load the kit now if the lane runs and it has not been tried yet. Call
    /// on the main thread once a run is on screen and outside a fight (the
    /// run's first room, a screen advice request): the kit's draw-pile
    /// tracking then sees every fight from its first draw (drawtop "full").
    /// Never throws.
    /// </summary>
    internal static void Warm()
    {
        if (Mode == FrameLaneMode.Off || _dead || _initTried)
        {
            return;
        }
        try
        {
            EnsureKit();
        }
        catch (Exception ex)
        {
            Kill("kit warm-up failed: " + ex.GetBaseException().Message);
        }
    }

    /// <summary>
    /// Encode the current combat turn and log it; the frame (with its live
    /// handles) for a v6 request, or null when the lane is off, the kit
    /// cannot capture this position, or the kit switched itself off on this
    /// capture. Call on the main thread at the settled point where the combat
    /// advice_request is built (SimAdvisor); shadow ignores the result. Never
    /// throws.
    /// </summary>
    internal static FrameCapture? CaptureCombat(long stateId, int turn)
    {
        if (Mode == FrameLaneMode.Off || _dead)
        {
            return null;
        }
        try
        {
            FrameCapture? frame = CaptureCombatCore(stateId, turn);
            return _dead ? null : frame;
        }
        catch (Exception ex)
        {
            _errors++;
            Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "lane_error", new Dictionary<string, object?>
            {
                ["error"] = ex.GetBaseException().GetType().Name + ": " + ex.GetBaseException().Message,
                ["count"] = _errors,
            }));
            if (_errors >= MaxErrors)
            {
                Kill($"{_errors} lane errors; last: {ex.GetBaseException().Message}");
            }
            return null;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static FrameCapture? CaptureCombatCore(long stateId, int turn)
    {
        var sw = Stopwatch.StartNew();
        if (!EnsureKit() || _kit == null)
        {
            return null;
        }
        object? frame = _kit.Capture();
        if (frame == null)
        {
            string? err = _kit.LastError;
            if (err != null && err != _lastKitError)
            {
                _lastKitError = err;
                Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "capture_error", new Dictionary<string, object?>
                {
                    ["state_id"] = stateId,
                    ["error"] = err,
                }));
            }
            CheckKitAlive();
            return null;
        }

        object meta = Get<object>(frame, "Meta");
        var rows = new List<FrameLaneRules.HandleRow>();
        var handles = new List<FrameHandle>();
        var labels = new List<string>();
        foreach (object? l in Get<IEnumerable>(frame, "Labels"))
        {
            labels.Add(l as string ?? "");
        }
        foreach (object? h in Get<IEnumerable>(frame, "Handles"))
        {
            if (h == null)
            {
                continue;
            }
            var row = new FrameLaneRules.HandleRow(
                Get<int>(h, "Kind"), Get<uint?>(h, "CardUid"), Get<uint?>(h, "TargetUid"), Get<int?>(h, "PotionSlot"));
            rows.Add(row);
            int index = handles.Count;
            handles.Add(new FrameHandle(
                index, row.Kind, row.Card, row.Target, row.Slot,
                Get<object?>(h, "A"), Get<object?>(h, "B"), index < labels.Count ? labels[index] : ""));
        }
        var diffs = new List<string>();
        foreach (object? d in Get<IEnumerable>(meta, "PurityDiffs"))
        {
            diffs.Add(d as string ?? "");
        }
        byte[] bytes = Get<byte[]>(frame, "Bytes") ?? Array.Empty<byte>();
        int kind = Get<int>(frame, "Kind");
        int nTok = Get<int>(frame, "NumTokens");
        int nCand = Get<int>(frame, "NumCands");
        int format = Get<int>(meta, "Format");
        uint crc = Get<uint>(meta, "Crc32");
        int? combatUid = Get<int?>(meta, "CombatUid");
        int round = Get<int>(meta, "Round");
        string drawTop = Get<string>(meta, "DrawTop") ?? "none";
        double laneMs = sw.Elapsed.TotalMilliseconds;
        Write(FrameLaneRules.FrameRecord(
            DateTime.UtcNow, stateId, turn, kind, nTok, nCand, format, crc, bytes,
            rows, labels, combatUid, round, drawTop,
            Get<double>(meta, "EncodeMs"), laneMs,
            Get<bool>(meta, "PurityChecked"), Get<bool>(meta, "PurityOk"), diffs,
            Get<int>(meta, "VocabMissing"), Get<int>(meta, "Step")));
        CheckKitAlive();
        if (handles.Count != nCand)
        {
            // The kit's own invariant (one handle per candidate, same order);
            // a frame that breaks it must never drive the game.
            Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "capture_error", new Dictionary<string, object?>
            {
                ["state_id"] = stateId,
                ["error"] = $"{handles.Count} handles for {nCand} candidates",
            }));
            return null;
        }
        object info = _kit.Info;
        var kit = new KitWire(
            Get<string>(info, "Game") ?? "", Get<string>(info, "EncoderRev") ?? "", format,
            Get<int>(info, "VocabN"), Get<string>(info, "VocabSha") ?? "",
            Get<bool>(info, "RouteSummary"), Get<bool>(info, "Privileged"), drawTop,
            KitWire.Stated(Get<int>(info, "TokFeats")), KitWire.Stated(Get<int>(info, "CandFeats")),
            KitWire.Stated(Get<int>(info, "HeaderInts")));
        return new FrameCapture(kind, nTok, nCand, bytes, crc, Get<bool>(meta, "ExpectRoute"), kit, handles, combatUid, round, turn);
    }

    /// <summary>A v6 reply was used: the failure streak ends.</summary>
    internal static void NoteV6Ok() => _v6FailuresInARow = 0;

    /// <summary>
    /// A v6 reply could not be used (the caller re-asks on today's path).
    /// After <see cref="FrameLaneRules.MaxV6FailuresInARow"/> in a row the
    /// session stops sending frames (shadow from then on).
    /// </summary>
    internal static void NoteV6Failure(string why)
    {
        _v6FailuresInARow++;
        Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "v6_unusable", new Dictionary<string, object?>
        {
            ["why"] = why,
            ["in_a_row"] = _v6FailuresInARow,
        }));
        Logger.Log($"[FrameLane] v6 reply not usable ({why}); asking again on today's path.");
        if (_v6FailuresInARow >= FrameLaneRules.MaxV6FailuresInARow && !_v6Suspended)
        {
            _v6Suspended = true;
            Logger.Log($"[FrameLane] {_v6FailuresInARow} unusable v6 replies in a row: frames are logged only (shadow) for the rest of the session.");
            Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "v6_suspended", new Dictionary<string, object?> { ["why"] = why }));
        }
    }

    /// <summary>One line per used v6 reply in the frame log (what the advisor said about the frame).</summary>
    internal static void LogV6Reply(string? requestId, long stateId, AdviceV6Reply r, string? stale)
    {
        if (r.PositionFields.Count > 0)
        {
            string w = string.Join(", ", r.PositionFields);
            if (w != _lastPositionWarning)
            {
                _lastPositionWarning = w;
                Logger.Log($"[FrameLane] v6 reply carries position fields (C-OUT-6), ignored: {w}");
            }
        }
        Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "v6_advice", new Dictionary<string, object?>
        {
            ["request_id"] = requestId,
            ["state_id"] = stateId,
            ["stage"] = r.Stage,
            ["cand"] = r.BestCand,
            ["track_b"] = r.TrackBStatus,
            ["track_b_why"] = r.TrackBWhy,
            ["contract_ok"] = r.ContractOk,
            ["violations"] = r.Violations,
            ["position_fields"] = r.PositionFields,
            ["stale"] = stale,
        }));
    }

    /// <summary>A handle the game would not take (C-EXE), for the frame log.</summary>
    internal static void LogRefusal(long stateId, int cand, string why) =>
        Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "handle_refused", new Dictionary<string, object?>
        {
            ["state_id"] = stateId,
            ["cand"] = cand,
            ["why"] = why,
        }));

    /// <summary>Load and initialise the kit once. False = the lane stays off for this session.</summary>
    private static bool EnsureKit()
    {
        if (_initTried)
        {
            return _kit != null && !_dead;
        }
        _initTried = true;

        string running = SimGameVersion.Wire;
        if (!FrameLaneRules.BuildMayLoadKit(running))
        {
            Kill($"game {running} is not the kit's build ({FrameLaneRules.KitGameBuild}) or a hotfix of it");
            return false;
        }
        string? modDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
        string? kitDir = FrameLaneRules.KitDir(modDir, SimConfig.Instance.FrameKitDir);
        string? dll = kitDir != null ? Path.Combine(kitDir, FrameLaneRules.KitDllName) : null;
        if (dll == null || !File.Exists(dll))
        {
            Kill($"kit not found: {dll ?? "(no mod dir)"}");
            return false;
        }

        var sw = Stopwatch.StartNew();
        Kit kit;
        try
        {
            kit = Kit.Load(dll, kitDir!, running);
        }
        catch (Exception ex)
        {
            Kill($"kit load/init failed: {ex.GetBaseException().GetType().Name}: {ex.GetBaseException().Message}");
            return false;
        }
        var fields = new Dictionary<string, object?>
        {
            ["dll"] = dll,
            ["load_ms"] = Math.Round(sw.Elapsed.TotalMilliseconds, 1),
            ["load_context"] = kit.LoadContextName,
        };
        foreach (PropertyInfo p in kit.Info.GetType().GetProperties())
        {
            fields[p.Name] = p.GetValue(kit.Info);
        }
        Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "kit_info", fields));
        if (!Get<bool>(kit.Info, "Ok"))
        {
            Kill("kit refused: " + (Get<string?>(kit.Info, "Why") ?? "no reason"));
            return false;
        }
        Logger.Log($"[FrameLane] kit ready ({dll}, {sw.Elapsed.TotalMilliseconds:0} ms); frames go to {LogPath ?? "?"}");
        _kit = kit;
        return true;
    }

    /// <summary>The kit switches itself off on an I-PURE violation or a blown time budget.</summary>
    private static void CheckKitAlive()
    {
        if (_kit?.DisabledReason is string why)
        {
            Kill("kit disabled itself: " + why);
        }
    }

    private static void Kill(string why)
    {
        if (_dead)
        {
            return;
        }
        _dead = true;
        Logger.Log("[FrameLane] off for this session: " + why);
        Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "lane_off", new Dictionary<string, object?> { ["why"] = why }));
        try
        {
            _log?.Flush();
        }
        catch
        {
            // logging must never cost the game
        }
    }

    private static string? LogPath { get; set; }

    private static void Write(string line)
    {
        try
        {
            if (_log == null)
            {
                string dir = Path.Combine(SimAdvisorProcess.AppDataDir(), "logs", "frames");
                Directory.CreateDirectory(dir);
                LogPath = Path.Combine(dir, $"frames-{DateTime.Now:yyyyMMdd-HHmmss}.jsonl");
                _log = new StreamWriter(LogPath, append: true) { AutoFlush = true };
            }
            _log.WriteLine(line);
        }
        catch (Exception ex)
        {
            if (!_dead)
            {
                _dead = true;
                Logger.Log("[FrameLane] off for this session: cannot write the frame log: " + ex.Message);
            }
        }
    }

    private static readonly Dictionary<(Type, string), PropertyInfo?> Props = new();

    private static T Get<T>(object o, string name)
    {
        Type t = o.GetType();
        if (!Props.TryGetValue((t, name), out PropertyInfo? p))
        {
            p = t.GetProperty(name, BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static);
            Props[(t, name)] = p;
        }
        object? v = p?.GetValue(o);
        return v is T x ? x : default!;
    }

    /// <summary>Reflection handle on the loaded kit (Sts2LiveFrame.FrameKit).</summary>
    private sealed class Kit
    {
        private readonly MethodInfo _capture;
        private readonly object _combatContext;
        private readonly PropertyInfo? _disabled;
        private readonly PropertyInfo? _lastError;

        public object Info { get; }
        public string LoadContextName { get; }

        private Kit(Type frameKit, object info, object combatContext, string loadContext)
        {
            Info = info;
            _combatContext = combatContext;
            LoadContextName = loadContext;
            _capture = frameKit.GetMethod("Capture") ?? throw new MissingMethodException("Sts2LiveFrame.FrameKit", "Capture");
            _disabled = frameKit.GetProperty("DisabledReason");
            _lastError = frameKit.GetProperty("LastError");
        }

        public static Kit Load(string dll, string kitDir, string runningGame)
        {
            AssemblyLoadContext ctx = AssemblyLoadContext.GetLoadContext(typeof(FrameLane).Assembly) ?? AssemblyLoadContext.Default;
            Assembly asm = ctx.LoadFromAssemblyPath(Path.GetFullPath(dll));
            Type fk = asm.GetType("Sts2LiveFrame.FrameKit", throwOnError: true)!;
            Type optT = asm.GetType("Sts2LiveFrame.KitOptions", throwOnError: true)!;
            object opts = Activator.CreateInstance(optT)!;
            optT.GetProperty("RunningGameVersion")?.SetValue(opts, runningGame);
            optT.GetProperty("PurityCheck")?.SetValue(opts, true);
            optT.GetProperty("HarmonyId")?.SetValue(opts, "spirementor.liveframe");
            MethodInfo init = fk.GetMethod("Init") ?? throw new MissingMethodException("Sts2LiveFrame.FrameKit", "Init");
            object info = init.Invoke(null, new[] { kitDir, opts })!;
            object combat = asm.GetType("Sts2LiveFrame.LiveContext", throwOnError: true)!.GetField("Combat")!.GetValue(null)!;
            return new Kit(fk, info, combat, ctx.Name ?? ctx.ToString() ?? "?");
        }

        public object? Capture() => _capture.Invoke(null, new[] { _combatContext });

        public string? DisabledReason => _disabled?.GetValue(null) as string;

        public string? LastError => _lastError?.GetValue(null) as string;
    }
}
