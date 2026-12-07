// FrameLane.cs -- Direct Frame Bridge lane
// (research_notes/fable_simadvisor_direct_frame_design_20261207.md, 7 W0-2,
// W1-1, W2-3, W2-5).
//
// The kit (Sts2LiveFrame.dll, the AlphaDefect observation encoder compiled
// for one game build) encodes each settled decision IN PROCESS from the
// game's own objects: frame bytes plus one handle per candidate holding the
// live references (card / creature / potion in a fight; on a screen the
// reward, event option, rest option, map node, relic, merchant entry,
// crystal sphere cell ...). A fight turn needs no context; a screen
// decision hands the kit its LiveContext, filled by reflection from the
// screen describer's FrameScreen / FrameInputs (SimScreenAdvice). A step
// the learning host takes without a decision (LiveFrame.Auto: an empty
// select, the chest, gold and side-effect-free relics) is done locally.
// Every captured frame -- bytes, handles with card/target UIDs, potion slot
// and screen position, timings, the I-PURE result -- every automatic step,
// every v6 answer and every executed handle is appended to
// %LOCALAPPDATA%\SpireMentor\logs\frames\frames-*.jsonl (design 6.4: the
// log replays the session).
//
// frame_lane (SpireMentor.conf, FrameLaneRules.Route):
//   off    (the default) -- every entry point returns on its first line; the
//          kit is never loaded, no file is opened, no patch is installed.
//   shadow -- frames are captured and logged; advice is today's.
//   on     -- wire v6: the request also carries the frame and its handles
//          (FrameWire), the reply names a candidate (AdviceV6) and the mod
//          executes that candidate's handle (HandleExec). Shadow while the
//          advisor has not advertised `capabilities.frame`; and when the kit
//          cannot load (build, GameCompat, purity), today's path, untouched.
// frame_lane_kinds (FrameLaneRules.ParseKinds): the decision kinds the lane
// covers; a kind left out is today's path with nothing captured.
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
    private static readonly IReadOnlySet<string> Kinds = ResolveKinds();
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
    internal static FrameRoute Route(int advisorCapability) => Route("Combat", advisorCapability);

    /// <summary>What to do for a decision of kind <paramref name="screen"/> (a LiveScreen name).</summary>
    internal static FrameRoute Route(string screen, int advisorCapability) =>
        FrameLaneRules.Route(Mode, _dead || (_initTried && _kit == null), advisorCapability, _v6Suspended, Kinds.Contains(screen));

    /// <summary>A decision of kind <paramref name="screen"/> goes to the advisor as a v6 frame right now.</summary>
    internal static bool Covers(string screen) => Route(screen, SimAdvisor.AdvisorFrameCapability) == FrameRoute.V6;

    private static IReadOnlySet<string> ResolveKinds()
    {
        IReadOnlySet<string> kinds = FrameLaneRules.ParseKinds(SimConfig.Instance.FrameLaneKinds, out string? note);
        if (note != null)
        {
            Logger.Log("[FrameLane] " + note);
        }
        if (Mode != FrameLaneMode.Off && kinds.Count < FrameLaneRules.AllKinds.Length)
        {
            Logger.Log($"[FrameLane] frame_lane_kinds: {(kinds.Count == 0 ? "none" : string.Join(", ", kinds))}; every other kind goes today's path.");
        }
        return kinds;
    }

    private static FrameLaneMode ResolveMode()
    {
        FrameLaneMode mode = FrameLaneRules.Parse(SimConfig.Instance.FrameLane, out string? note);
        if (note != null)
        {
            Logger.Log("[FrameLane] " + note);
        }
        if (mode == FrameLaneMode.On)
        {
            Logger.Log("[FrameLane] frame_lane = on: decisions go to an advisor with capabilities.frame as wire v6 frames; today's path otherwise.");
        }
        else if (mode == FrameLaneMode.Shadow)
        {
            Logger.Log("[FrameLane] frame_lane = shadow: decision frames are encoded in process and logged; advice is unchanged.");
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
        object? frame = _kit.Capture(_kit.CombatContext);
        if (frame == null)
        {
            NoteCaptureError(stateId, "Combat");
            CheckKitAlive();
            return null;
        }
        KitRead read = FrameKitReader.Read(frame, _kit.Info, turn: turn);
        if (FrameKitReader.FrameRecord(read, DateTime.UtcNow, stateId, turn, "combat_action", sw.Elapsed.TotalMilliseconds) is string record)
        {
            Write(record);
        }
        CheckKitAlive();
        if (read.Error != null)
        {
            Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "capture_error", new Dictionary<string, object?>
            {
                ["state_id"] = stateId,
                ["error"] = read.Error,
            }));
        }
        return read.Frame;
    }

    /// <summary>
    /// Encode the screen decision <paramref name="d"/> (its FrameScreen and
    /// FrameInputs as the kit's LiveContext) and log it: a decision frame
    /// with each handle labelled for the HUD (HandleExec.ScreenLabel), an
    /// automatic step (read.Auto), or null when the lane is off, the kit
    /// cannot capture this decision or switched itself off. Main thread, on
    /// a screen that is open and waiting for a choice. Never throws.
    /// </summary>
    internal static KitRead? CaptureScreen(SimScreenDecision d, long stateId)
    {
        if (Mode == FrameLaneMode.Off || _dead || d.FrameScreen == null || d.FrameInputs.ContainsKey(SimScreenAdvice.FrameInputsBroken))
        {
            return null;
        }
        try
        {
            var sw = Stopwatch.StartNew();
            if (!EnsureKit() || _kit == null)
            {
                return null;
            }
            object ctx = _kit.NewContext(d.FrameScreen, d.FrameInputs);
            object? frame = _kit.Capture(ctx);
            if (frame == null)
            {
                NoteCaptureError(stateId, d.FrameScreen);
                CheckKitAlive();
                return null;
            }
            KitRead read = FrameKitReader.Read(frame, _kit.Info, h => HandleExec.ScreenLabel(h, d));
            if (read.Auto is KitAuto auto)
            {
                Write(FrameKitReader.AutoRecord(auto, DateTime.UtcNow, stateId, d.AdviceFor, DescribeTarget(auto.Target)));
            }
            else
            {
                if (FrameKitReader.FrameRecord(read, DateTime.UtcNow, stateId, read.Meta?.Turn ?? 0, d.AdviceFor, sw.Elapsed.TotalMilliseconds) is string record)
                {
                    Write(record);
                }
                if (read.Error != null)
                {
                    Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "capture_error", new Dictionary<string, object?>
                    {
                        ["state_id"] = stateId,
                        ["screen"] = d.FrameScreen,
                        ["error"] = read.Error,
                    }));
                }
            }
            CheckKitAlive();
            return _dead ? null : read;
        }
        catch (Exception ex)
        {
            _errors++;
            Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "lane_error", new Dictionary<string, object?>
            {
                ["screen"] = d.FrameScreen,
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

    private static string? DescribeTarget(object? target)
    {
        try
        {
            return target switch
            {
                null => null,
                MegaCrit.Sts2.Core.Models.RelicModel r => r.Id.Entry,
                MegaCrit.Sts2.Core.Rewards.Reward rw => rw.GetType().Name,
                _ => target.GetType().Name,
            };
        }
        catch (Exception)
        {
            return "?";
        }
    }

    private static void NoteCaptureError(long stateId, string screen)
    {
        string? err = _kit?.LastError;
        if (err != null && err != _lastKitError)
        {
            _lastKitError = err;
            Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "capture_error", new Dictionary<string, object?>
            {
                ["state_id"] = stateId,
                ["screen"] = screen,
                ["error"] = err,
            }));
        }
    }

    /// <summary>
    /// The handle the mod executed for a v6 answer (design 6.4 / appendix A:
    /// the action record's `cand`), or why it could not: what a replay of the
    /// session follows.
    /// </summary>
    internal static void LogExecuted(HandleTable table, int cand, string outcome, string? why) =>
        Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "handle_exec", new Dictionary<string, object?>
        {
            ["request_id"] = table.RequestId,
            ["state_id"] = table.StateId,
            ["kind"] = table.Kind,
            ["cand"] = cand,
            ["k"] = table.At(cand)?.Kind,
            ["label"] = table.At(cand)?.Label,
            ["outcome"] = outcome,
            ["why"] = string.IsNullOrEmpty(why) ? null : why,
        }));

    /// <summary>An automatic step the mod did (or could not do) locally.</summary>
    internal static void LogAutoDone(long stateId, string screen, string auto, bool ok) =>
        Write(FrameLaneRules.EventRecord(DateTime.UtcNow, "auto_done", new Dictionary<string, object?>
        {
            ["state_id"] = stateId,
            ["screen"] = screen,
            ["auto"] = auto,
            ["ok"] = ok,
        }));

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
    internal static void LogV6Reply(string? requestId, long stateId, AdviceV6Reply r, string? stale, int kind = FrameDecisionKind.Combat)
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
            ["kind"] = kind,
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
        private readonly Type _contextType;
        private readonly Type _screenType;
        private readonly PropertyInfo? _disabled;
        private readonly PropertyInfo? _lastError;

        public object Info { get; }
        public string LoadContextName { get; }

        private Kit(Type frameKit, object info, object combatContext, Type contextType, Type screenType, string loadContext)
        {
            Info = info;
            _combatContext = combatContext;
            _contextType = contextType;
            _screenType = screenType;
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
            Type contextType = asm.GetType("Sts2LiveFrame.LiveContext", throwOnError: true)!;
            Type screenType = asm.GetType("Sts2LiveFrame.LiveScreen", throwOnError: true)!;
            object combat = contextType.GetField("Combat")!.GetValue(null)!;
            return new Kit(fk, info, combat, contextType, screenType, ctx.Name ?? ctx.ToString() ?? "?");
        }

        /// <summary>The fight turn's shared context (LiveContext.Combat).</summary>
        public object CombatContext => _combatContext;

        /// <summary>
        /// A LiveContext for <paramref name="screen"/> (a LiveScreen name) with
        /// <paramref name="inputs"/> set by property name, as LiveContext.cs
        /// asks the mod to bind it. A value the property cannot take is a
        /// lane error (the caller logs it), never a guess.
        /// </summary>
        public object NewContext(string screen, IReadOnlyDictionary<string, object?> inputs)
        {
            object ctx = Activator.CreateInstance(_contextType)!;
            _contextType.GetProperty("Screen")!.SetValue(ctx, Enum.Parse(_screenType, screen));
            foreach (KeyValuePair<string, object?> kv in inputs)
            {
                PropertyInfo p = _contextType.GetProperty(kv.Key)
                    ?? throw new MissingMemberException("Sts2LiveFrame.LiveContext", kv.Key);
                p.SetValue(ctx, kv.Value);
            }
            return ctx;
        }

        public object? Capture(object context) => _capture.Invoke(null, new[] { context });

        public string? DisabledReason => _disabled?.GetValue(null) as string;

        public string? LastError => _lastError?.GetValue(null) as string;
    }
}
