// FrameLaneRules.cs -- game-free pieces of the Direct Frame Bridge lane
// (FrameLane.cs): the frame_lane conf value, where the kit lives, whether the
// running game may load it, and the shadow-log record shape.
//
// Kept free of sts2.dll / Godot so tests/unit links and checks it
// (design: research_notes/fable_simadvisor_direct_frame_design_20261207.md,
// sections 4.2.1, 4.3.1 and 7 W0-2).

using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;

namespace SpireMentor;

/// <summary>frame_lane in SpireMentor.conf: off (default) / shadow / on.</summary>
internal enum FrameLaneMode
{
    /// <summary>Today's path only; the lane is never touched (one field read).</summary>
    Off,

    /// <summary>
    /// Encode each settled combat turn with the in-process kit and write the
    /// frame to a log file. Advice still comes from today's path.
    /// </summary>
    Shadow,

    /// <summary>
    /// Use the kit's frame for combat-turn advice (Wave 1, wire v6): the
    /// request carries the frame and its handles, the reply names a
    /// candidate, and the mod executes that candidate's handle by reference.
    /// Runs as <see cref="Shadow"/> while the advisor has not advertised
    /// `capabilities.frame`, and the whole lane falls back to today's path
    /// when the kit cannot load (GameCompat, build, purity).
    /// </summary>
    On,
}

/// <summary>What the lane does for one combat-turn request.</summary>
internal enum FrameRoute
{
    /// <summary>Today's request only; the kit is not touched.</summary>
    Legacy,

    /// <summary>Capture and log the frame; the request is today's.</summary>
    Shadow,

    /// <summary>Capture the frame and send it (v6); act on the reply's candidate.</summary>
    V6,
}

/// <summary>
/// The screens whose automatic step (LiveFrame.Auto) the game would not take.
/// The kit names the same step again on the next capture, so such a screen
/// goes today's path for the rest of that combat round (round 0 outside a
/// fight). Keyed by round too because the hand is one node for a whole fight.
/// </summary>
internal sealed class FailedAutoSteps
{
    private readonly HashSet<(ulong Screen, int Round)> _failed = new();

    public void Note(ulong screen, int round) => _failed.Add((screen, round));

    public bool Blocks(ulong screen, int round) => _failed.Contains((screen, round));
}

internal static class FrameLaneRules
{
    /// <summary>The game build the kit (Sts2LiveFrame.dll) is compiled for.</summary>
    public const string KitGameBuild = "v0.114.0";

    /// <summary>Kit folder inside the mod: next to the AlphaDefect model data.</summary>
    public static readonly string[] KitSubdir = { "SimAdvisor", "data", "alphadefect", "kit" };

    public const string KitDllName = "Sts2LiveFrame.dll";

    /// <summary>
    /// Parses the conf value. Unknown values fall back to Off with a note
    /// (never guessed into a lane that runs code in the game).
    /// </summary>
    public static FrameLaneMode Parse(string? raw, out string? note)
    {
        note = null;
        string v = (raw ?? "").Trim().ToLowerInvariant();
        switch (v)
        {
            case "":
            case "off":
            case "false":
                return FrameLaneMode.Off;
            case "shadow":
                return FrameLaneMode.Shadow;
            case "on":
            case "true":
                return FrameLaneMode.On;
            default:
                note = $"frame_lane \"{raw}\" is not off, shadow or on; using off.";
                return FrameLaneMode.Off;
        }
    }

    /// <summary>
    /// The kit folder: the conf's frame_kit_dir when set, else
    /// &lt;mod dir&gt;/SimAdvisor/data/alphadefect/kit. Null when neither is known.
    /// </summary>
    public static string? KitDir(string? modDir, string? confKitDir)
    {
        if (!string.IsNullOrWhiteSpace(confKitDir))
        {
            return confKitDir.Trim();
        }
        if (string.IsNullOrEmpty(modDir))
        {
            return null;
        }
        string dir = modDir;
        foreach (string part in KitSubdir)
        {
            dir = Path.Combine(dir, part);
        }
        return dir;
    }

    /// <summary>
    /// Whether the running build may load the kit: its own build, or a hotfix
    /// of it (same vX.Y; user decision 9.3-6 — the kit's GameCompat
    /// self-check then has the final say). Null/unknown builds do not load.
    /// </summary>
    public static bool BuildMayLoadKit(string? runningWire, string kitBuild = KitGameBuild)
    {
        if (string.IsNullOrEmpty(runningWire))
        {
            return false;
        }
        if (runningWire == kitBuild)
        {
            return true;
        }
        string[] a = runningWire.Split('.');
        string[] b = kitBuild.Split('.');
        return a.Length >= 2 && b.Length >= 2 && a[0] == b[0] && a[1] == b[1];
    }

    /// <summary>
    /// The route of one combat-turn request. <paramref name="laneOff"/>: the
    /// kit failed to load or switched itself off this session (today's path,
    /// nothing captured). <paramref name="advisorCapability"/>: the
    /// advisor's last `capabilities.frame`. <paramref name="v6Suspended"/>:
    /// too many v6 replies in a row could not be used this session.
    /// <paramref name="kindOn"/>: the decision's kind is in
    /// <c>frame_lane_kinds</c> (a kind taken out is today's path, nothing
    /// captured: the per-kind rollback of design 7 Wave 2).
    /// </summary>
    public static FrameRoute Route(FrameLaneMode mode, bool laneOff, int advisorCapability, bool v6Suspended, bool kindOn = true)
    {
        if (mode == FrameLaneMode.Off || laneOff || !kindOn)
        {
            return FrameRoute.Legacy;
        }
        if (mode == FrameLaneMode.Shadow || advisorCapability < FrameWire.ModCapability || v6Suspended)
        {
            return FrameRoute.Shadow;
        }
        return FrameRoute.V6;
    }

    /// <summary>
    /// The decision kinds the lane covers, by the kit's LiveScreen names
    /// (Sts2LiveFrame/LiveContext.cs), in its enum order.
    /// </summary>
    public static readonly string[] AllKinds =
    {
        "Combat", "CardSelect", "CardReward", "Bundle", "Rewards", "CrystalSphere",
        "Event", "Rest", "Shop", "Treasure", "Map",
    };

    /// <summary>
    /// <c>frame_lane_kinds</c> in SpireMentor.conf: which decision kinds go
    /// through the lane (design 7: the per-kind rollback). Absent or blank =
    /// every kind; "none" = no kind; otherwise names separated by commas,
    /// spaces or semicolons, as the kit spells them ("CardSelect") or in
    /// snake case ("card_select"), case-insensitive, with the wire's
    /// advice_for names accepted too ("card_bundle", "reward_screen",
    /// "crystal_sphere", "rest_site", "map_select", "combat_action").
    /// Unknown names are dropped with a note (never guessed).
    /// </summary>
    public static IReadOnlySet<string> ParseKinds(string? raw, out string? note)
    {
        note = null;
        var all = new HashSet<string>(AllKinds, StringComparer.Ordinal);
        if (string.IsNullOrWhiteSpace(raw))
        {
            return all;
        }
        var kinds = new HashSet<string>(StringComparer.Ordinal);
        var unknown = new List<string>();
        foreach (string part in raw.Split(new[] { ',', ' ', ';', '\t' }, StringSplitOptions.RemoveEmptyEntries))
        {
            string key = part.Trim().Replace("_", "").Replace("-", "").ToLowerInvariant();
            if (key is "none" or "off")
            {
                continue;
            }
            if (key is "all" or "on")
            {
                kinds.UnionWith(all);
                continue;
            }
            string? kind = key switch
            {
                "combataction" or "fight" => "Combat",
                "cardbundle" => "Bundle",
                "rewardscreen" or "reward" or "potionswap" => "Rewards",
                "minigame" => "CrystalSphere",
                "restsite" => "Rest",
                "mapselect" => "Map",
                "bossrelic" => "Treasure",
                _ => Array.Find(AllKinds, k => k.ToLowerInvariant() == key),
            };
            if (kind == null)
            {
                unknown.Add(part.Trim());
            }
            else
            {
                kinds.Add(kind);
            }
        }
        if (unknown.Count > 0)
        {
            note = $"frame_lane_kinds: unknown kind(s) {string.Join(", ", unknown)} ignored (kinds: {string.Join(", ", AllKinds)}).";
        }
        return kinds;
    }

    /// <summary>Unusable v6 replies in a row before the session drops to shadow.</summary>
    public const int MaxV6FailuresInARow = 3;

    /// <summary>One candidate's handle as the shadow log (and wire v6) carries it.</summary>
    /// <para>The wire carries <c>k</c>, <c>card</c>, <c>tgt</c> and the potion
    /// <c>slot</c>; the log also keeps the screen position (<c>at</c>), a card
    /// reward alternative's <c>key</c> and the F0-F2 floats (<c>f</c>), so a
    /// recorded screen decision can be replayed (design 6.4).</para>
    public readonly record struct HandleRow(
        int Kind, uint? Card, uint? Target, int? Slot, int? At = null, string? Key = null, float F0 = 0, float F1 = 0, float F2 = 0);

    /// <summary>
    /// One shadow-log line for a captured frame: the wire v6 `frame` object
    /// (design 4.3.1 / appendix A) plus the mod's request ids and timings.
    /// </summary>
    public static string FrameRecord(
        DateTime utc, long stateId, int turn, int kind, int nTok, int nCand, int format, uint crc32,
        byte[] bytes, IReadOnlyList<HandleRow> handles, IReadOnlyList<string> labels,
        int? combatUid, int round, string drawTop, double encodeMs, double laneMs,
        bool purityChecked, bool purityOk, IReadOnlyList<string> purityDiffs, int vocabMissing, int step,
        string screen = "Combat", string? adviceFor = null, bool expectRoute = false, string? budgetWarning = null,
        double rulesMs = 0)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("type", "frame");
            w.WriteString("ts", utc.ToString("O"));
            w.WriteNumber("state_id", stateId);
            w.WriteNumber("turn", turn);
            w.WriteString("screen", screen);
            if (adviceFor != null)
            {
                w.WriteString("advice_for", adviceFor);
            }
            w.WriteStartObject("frame");
            w.WriteNumber("v", 1);
            w.WriteNumber("kind", kind);
            w.WriteNumber("obs_format", format);
            w.WriteNumber("n_tok", nTok);
            w.WriteNumber("n_cand", nCand);
            w.WriteString("b64", Convert.ToBase64String(bytes));
            w.WriteNumber("crc32", crc32);
            w.WriteBoolean("expect_route", expectRoute);
            w.WriteStartArray("handles");
            foreach (HandleRow h in handles)
            {
                w.WriteStartObject();
                w.WriteNumber("k", h.Kind);
                if (h.Card is uint c)
                {
                    w.WriteNumber("card", c);
                }
                if (h.Target is uint t)
                {
                    w.WriteNumber("tgt", t);
                }
                if (h.Slot is int s)
                {
                    w.WriteNumber("slot", s);
                }
                if (h.At is int at)
                {
                    w.WriteNumber("at", at);
                }
                if (h.Key != null)
                {
                    w.WriteString("key", h.Key);
                }
                if (h.F0 != 0 || h.F1 != 0 || h.F2 != 0)
                {
                    w.WriteStartArray("f");
                    w.WriteNumberValue(h.F0);
                    w.WriteNumberValue(h.F1);
                    w.WriteNumberValue(h.F2);
                    w.WriteEndArray();
                }
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WriteStartArray("labels");
            foreach (string l in labels)
            {
                w.WriteStringValue(l);
            }
            w.WriteEndArray();
            w.WriteStartObject("combat");
            if (combatUid is int cu)
            {
                w.WriteNumber("combat_uid", cu);
            }
            else
            {
                w.WriteNull("combat_uid");
            }
            w.WriteNumber("round", round);
            w.WriteNumber("turn", turn);
            w.WriteEndObject();
            w.WriteEndObject();
            w.WriteStartObject("meta");
            w.WriteString("drawtop", drawTop);
            w.WriteNumber("encode_ms", Math.Round(encodeMs, 3));
            w.WriteNumber("lane_ms", Math.Round(laneMs, 3));
            w.WriteBoolean("purity_checked", purityChecked);
            w.WriteBoolean("purity_ok", purityOk);
            w.WriteStartArray("purity_diffs");
            foreach (string d in purityDiffs)
            {
                w.WriteStringValue(d);
            }
            w.WriteEndArray();
            w.WriteNumber("vocab_missing", vocabMissing);
            w.WriteNumber("step", step);
            w.WriteNumber("rules_ms", Math.Round(rulesMs, 3));
            if (budgetWarning != null)
            {
                w.WriteString("budget_warning", budgetWarning);
            }
            w.WriteEndObject();
            w.WriteEndObject();
        }
        return Encoding.UTF8.GetString(ms.ToArray());
    }

    /// <summary>A shadow-log line for a lane event (kit info, kit disabled, error).</summary>
    public static string EventRecord(DateTime utc, string type, IReadOnlyDictionary<string, object?> fields)
    {
        var doc = new Dictionary<string, object?> { ["type"] = type, ["ts"] = utc.ToString("O") };
        foreach (KeyValuePair<string, object?> kv in fields)
        {
            doc[kv.Key] = kv.Value;
        }
        return JsonSerializer.Serialize(doc);
    }
}
