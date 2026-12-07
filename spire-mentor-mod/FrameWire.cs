// FrameWire.cs -- the wire v6 `frame` lane on the request side (design
// research_notes/fable_simadvisor_direct_frame_design_20261207.md 4.3.1 and
// appendix A; PROTOCOL.md section 5, "Direct frame lane (v6)"). Game-free so
// tests/unit links it.
//
// Additive only: a v6 combat advice_request is today's request (every board
// field unchanged, so the advisor's current path and track B can still read
// it) plus `frame`, `capabilities.frame` and, on a re-ask, `exclude`. It is
// sent only to an advisor that advertised `capabilities.frame >= 1`.

using System;
using System.Collections.Generic;
using System.Text.Json;

namespace SpireMentor;

/// <summary>
/// `frame.kit`: what the kit encodes with (checked against the model manifest, C-IN-1).
/// The widths are sent only when the kit states them: the live kit fixes no
/// observation format at Init (the character's default applies per frame), so
/// its KitInfo has TokFeats = CandFeats = 0, which the advisor would read as a
/// stated, wrong width; left out, the advisor reads them off `obs_format`.
/// </summary>
internal sealed record KitWire(
    string Game,
    string EncoderRev,
    int ObsFormat,
    int VocabN,
    string VocabSha,
    bool RouteSummary,
    bool Privileged,
    string DrawTop,
    int? TokFeats = null,
    int? CandFeats = null,
    int? HeaderInts = null)
{
    /// <summary>A KitInfo width as the wire states it: null for the kit's "not fixed" (0 or less).</summary>
    public static int? Stated(int width) => width > 0 ? width : null;
}

/// <summary>One captured frame: the bytes and counts the wire carries and the handles the mod keeps.</summary>
internal sealed record FrameCapture(
    int Kind,
    int NumTokens,
    int NumCands,
    byte[] Bytes,
    uint Crc32,
    bool ExpectRoute,
    KitWire Kit,
    IReadOnlyList<FrameHandle> Handles,
    int? CombatUid,
    int Round,
    int Turn,
    string Screen = "Combat");

internal static class FrameWire
{
    /// <summary>`frame.v`: the lane's own version.</summary>
    public const int LaneVersion = 1;

    /// <summary>`advice.v` of a reply that speaks in candidate numbers.</summary>
    public const int AdviceVersion = 6;

    /// <summary>The key in `capabilities` both sides advertise.</summary>
    public const string CapabilityKey = "frame";

    /// <summary>What this mod build speaks: frame lane v1.</summary>
    public const int ModCapability = 1;

    /// <summary>
    /// The request's `frame` object (appendix A), in field order:
    /// v, kit, kind, n_tok, n_cand, b64, crc32, expect_route, handles, labels,
    /// and combat in a fight.
    /// A handle carries `k` and, when present, `card` / `tgt` (UIDs) and `slot`.
    /// </summary>
    public static Dictionary<string, object?> FrameObject(FrameCapture c)
    {
        var handles = new List<Dictionary<string, object?>>(c.Handles.Count);
        var labels = new List<string>(c.Handles.Count);
        foreach (FrameHandle h in c.Handles)
        {
            var row = new Dictionary<string, object?> { ["k"] = h.Kind };
            if (h.CardUid is uint card)
            {
                row["card"] = card;
            }
            if (h.TargetUid is uint tgt)
            {
                row["tgt"] = tgt;
            }
            if (h.PotionSlot is int slot)
            {
                row["slot"] = slot;
            }
            handles.Add(row);
            labels.Add(h.Label);
        }
        var frame = new Dictionary<string, object?>
        {
            ["v"] = LaneVersion,
            ["kit"] = KitObject(c.Kit),
            ["kind"] = c.Kind,
            ["n_tok"] = c.NumTokens,
            ["n_cand"] = c.NumCands,
            ["b64"] = Convert.ToBase64String(c.Bytes),
            ["crc32"] = c.Crc32,
            ["expect_route"] = c.ExpectRoute,
            ["handles"] = handles,
            ["labels"] = labels,
        };
        // `combat` names the fight a frame stands in: every fight turn, and a
        // card select opened in a fight. A screen out of a fight has none.
        if (c.CombatUid != null || c.Kind == FrameDecisionKind.Combat)
        {
            frame["combat"] = new Dictionary<string, object?>
            {
                ["combat_uid"] = c.CombatUid,
                ["round"] = c.Round,
                ["turn"] = c.Turn,
            };
        }
        return frame;
    }

    /// <summary>
    /// `frame.kit`: game, encoder_rev, obs_format, then tok_feats, cand_feats
    /// and header_ints when the kit states them, then vocab_n, vocab_sha,
    /// route_summary, privileged, drawtop.
    /// </summary>
    private static Dictionary<string, object?> KitObject(KitWire k)
    {
        var kit = new Dictionary<string, object?>
        {
            ["game"] = k.Game,
            ["encoder_rev"] = k.EncoderRev,
            ["obs_format"] = k.ObsFormat,
        };
        if (k.TokFeats is int tok)
        {
            kit["tok_feats"] = tok;
        }
        if (k.CandFeats is int cand)
        {
            kit["cand_feats"] = cand;
        }
        if (k.HeaderInts is int header)
        {
            kit["header_ints"] = header;
        }
        kit["vocab_n"] = k.VocabN;
        kit["vocab_sha"] = k.VocabSha;
        kit["route_summary"] = k.RouteSummary;
        kit["privileged"] = k.Privileged;
        kit["drawtop"] = k.DrawTop;
        return kit;
    }

    /// <summary>
    /// Adds the lane to a built advice_request (a fight turn or a screen): `frame`, and
    /// `exclude` when a re-ask must skip refused candidates. The caller has
    /// already put `capabilities` (with <see cref="CapabilityKey"/>) on it.
    /// </summary>
    public static void Attach(IDictionary<string, object> request, FrameCapture c, IReadOnlyList<int> exclude)
    {
        request["frame"] = FrameObject(c);
        if (exclude.Count > 0)
        {
            request["exclude"] = new List<int>(exclude);
        }
    }

    /// <summary>
    /// The advisor's `capabilities.frame` (top level of a reply, also
    /// accepted inside `advice`, like every other capability). 0 when absent.
    /// </summary>
    public static int Capability(JsonElement root)
    {
        if (root.ValueKind != JsonValueKind.Object)
        {
            return 0;
        }
        if (TryLevel(root, out int level))
        {
            return level;
        }
        return root.TryGetProperty("advice", out JsonElement advice) && TryLevel(advice, out level) ? level : 0;
    }

    private static bool TryLevel(JsonElement el, out int level)
    {
        level = 0;
        if (el.ValueKind == JsonValueKind.Object &&
            el.TryGetProperty("capabilities", out JsonElement caps) &&
            caps.ValueKind == JsonValueKind.Object &&
            caps.TryGetProperty(CapabilityKey, out JsonElement v) &&
            v.ValueKind == JsonValueKind.Number &&
            v.TryGetInt32(out int n))
        {
            level = Math.Max(0, n);
            return true;
        }
        return false;
    }
}
