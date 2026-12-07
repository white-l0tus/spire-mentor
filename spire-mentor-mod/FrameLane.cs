// FrameLane.cs -- Direct Frame Bridge lane, Wave 0 shadow scaffold
// (research_notes/fable_simadvisor_direct_frame_design_20261207.md, 7 W0-2).
//
// With frame_lane = shadow (SpireMentor.conf), every settled combat-turn
// advice request is also encoded IN PROCESS by the AlphaDefect observation
// encoder (Sts2LiveFrame.dll, the kit) and the frame -- bytes, per-candidate
// handles with card/creature UIDs, timings, the I-PURE result -- is appended
// to %LOCALAPPDATA%\SpireMentor\logs\frames\frames-*.jsonl. Nothing is sent
// to the advisor and nothing in the game is driven from it: advice still
// comes from today's path. This is the G0 spike's instrument (does the kit
// load into the game's runtime, how long does it take, is it pure).
//
// frame_lane = off (the default): ShadowCombat returns on its first line; the
// kit is never loaded, no file is opened, no patch is installed.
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

    /// <summary>The lane runs (shadow, or on before Wave 1).</summary>
    internal static bool Enabled => Mode != FrameLaneMode.Off;

    private static FrameLaneMode ResolveMode()
    {
        FrameLaneMode mode = FrameLaneRules.Parse(SimConfig.Instance.FrameLane, out string? note);
        if (note != null)
        {
            Logger.Log("[FrameLane] " + note);
        }
        if (mode == FrameLaneMode.On)
        {
            Logger.Log("[FrameLane] frame_lane = on is not available before Wave 1; running shadow (advice is unchanged).");
        }
        else if (mode == FrameLaneMode.Shadow)
        {
            Logger.Log("[FrameLane] frame_lane = shadow: combat frames are encoded in process and logged; advice is unchanged.");
        }
        return mode;
    }

    /// <summary>
    /// Shadow-encode the current combat turn. Call on the main thread at the
    /// settled point where the combat advice_request is built (SimAdvisor).
    /// Never throws; never changes what the caller does next.
    /// </summary>
    internal static void ShadowCombat(long stateId, int turn)
    {
        if (Mode == FrameLaneMode.Off || _dead)
        {
            return;
        }
        try
        {
            ShadowCombatCore(stateId, turn);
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
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ShadowCombatCore(long stateId, int turn)
    {
        var sw = Stopwatch.StartNew();
        if (!EnsureKit() || _kit == null)
        {
            return;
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
            return;
        }

        object meta = Get<object>(frame, "Meta");
        var handles = new List<FrameLaneRules.HandleRow>();
        foreach (object? h in Get<IEnumerable>(frame, "Handles"))
        {
            if (h != null)
            {
                handles.Add(new FrameLaneRules.HandleRow(
                    Get<int>(h, "Kind"), Get<uint?>(h, "CardUid"), Get<uint?>(h, "TargetUid"), Get<int?>(h, "PotionSlot")));
            }
        }
        var labels = new List<string>();
        foreach (object? l in Get<IEnumerable>(frame, "Labels"))
        {
            labels.Add(l as string ?? "");
        }
        var diffs = new List<string>();
        foreach (object? d in Get<IEnumerable>(meta, "PurityDiffs"))
        {
            diffs.Add(d as string ?? "");
        }
        double laneMs = sw.Elapsed.TotalMilliseconds;
        Write(FrameLaneRules.FrameRecord(
            DateTime.UtcNow, stateId, turn,
            Get<int>(frame, "Kind"), Get<int>(frame, "NumTokens"), Get<int>(frame, "NumCands"),
            Get<int>(meta, "Format"), Get<uint>(meta, "Crc32"), Get<byte[]>(frame, "Bytes"),
            handles, labels,
            Get<int?>(meta, "CombatUid"), Get<int>(meta, "Round"), Get<string>(meta, "DrawTop"),
            Get<double>(meta, "EncodeMs"), laneMs,
            Get<bool>(meta, "PurityChecked"), Get<bool>(meta, "PurityOk"), diffs,
            Get<int>(meta, "VocabMissing"), Get<int>(meta, "Step")));
        CheckKitAlive();
    }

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
        Logger.Log($"[FrameLane] kit ready ({dll}, {sw.Elapsed.TotalMilliseconds:0} ms); shadow frames go to {LogPath ?? "?"}");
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
