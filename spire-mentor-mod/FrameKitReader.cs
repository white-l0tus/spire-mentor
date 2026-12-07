// FrameKitReader.cs -- reads the kit's LiveFrame (Sts2LiveFrame.FrameKit.
// Capture's result) by reflection into the mod's own FrameCapture and frame
// log record (design research_notes/fable_simadvisor_direct_frame_design_
// 20261207.md 4.2.1, 6.4, 7 W2-3 / W2-5). Game-free (no sts2.dll, no Godot)
// so the round-trip test's frame dumper (tests/v6_roundtrip) turns the same
// kit objects into the same records and requests the game does.
//
// The kit is never a compile-time reference of the mod (it is built for one
// game build, the mod for several), so its types are read by property name.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;

namespace SpireMentor;

/// <summary>A LiveFrame's FrameMeta as the mod reads it.</summary>
internal sealed record KitFrameMeta(
    int Format,
    bool ExpectRoute,
    string DrawTop,
    double EncodeMs,
    bool PurityChecked,
    bool PurityOk,
    IReadOnlyList<string> PurityDiffs,
    uint Crc32,
    int? CombatUid,
    int Round,
    int Turn,
    int VocabMissing,
    int Step,
    string Screen,
    double RulesMs,
    string? BudgetWarning);

/// <summary>
/// A LiveFrame that is an automatic step (LiveFrame.Auto, design 4.2.3): no
/// bytes, no candidates; the mod does it locally without asking the model.
/// Kind: "SubmitSelection" / "OpenChest" / "EmptyChest" / "TakeRelic" /
/// "TakeReward".
/// </summary>
internal sealed record KitAuto(string Kind, int Count, int? Slot, object? Target, string Screen, double RulesMs, int Step);

/// <summary>One read of a LiveFrame: a decision frame or an automatic step.</summary>
internal sealed class KitRead
{
    /// <summary>The decision frame (null for an automatic step, or a frame that broke the kit's own invariants).</summary>
    public FrameCapture? Frame;

    /// <summary>The automatic step (null for a decision frame).</summary>
    public KitAuto? Auto;

    public KitFrameMeta? Meta;

    /// <summary>The handles as the log records them (wire fields plus the screen position).</summary>
    public readonly List<FrameLaneRules.HandleRow> Rows = new();

    /// <summary>Why a decision frame was not turned into a FrameCapture (logged as capture_error).</summary>
    public string? Error;

    /// <summary>A decision frame that broke the kit's invariants (<see cref="Error"/>): logged, never sent or executed.</summary>
    public FrameCapture? Rejected;
}

internal static class FrameKitReader
{
    /// <summary>
    /// Reads a kit LiveFrame. <paramref name="kitInfo"/> is FrameKit.Info
    /// (KitInfo), for `frame.kit`. <paramref name="relabel"/> gives each
    /// handle its display label (the kit's own labels are the headless
    /// engine's, partly Chinese); null keeps the kit's. <paramref name="turn"/>
    /// overrides the meta's turn (a fight turn's request names its own).
    /// </summary>
    public static KitRead Read(object frame, object kitInfo, Func<FrameHandle, string?>? relabel = null, int? turn = null)
    {
        var read = new KitRead();
        object meta = Get<object>(frame, "Meta");
        var diffs = new List<string>();
        if (meta != null)
        {
            foreach (object? d in Get<IEnumerable>(meta, "PurityDiffs") ?? Array.Empty<object>())
            {
                diffs.Add(d as string ?? "");
            }
        }
        read.Meta = meta == null
            ? null
            : new KitFrameMeta(
                Get<int>(meta, "Format"), Get<bool>(meta, "ExpectRoute"), Get<string>(meta, "DrawTop") ?? "none",
                Get<double>(meta, "EncodeMs"), Get<bool>(meta, "PurityChecked"), Get<bool>(meta, "PurityOk"), diffs,
                Get<uint>(meta, "Crc32"), Get<int?>(meta, "CombatUid"), Get<int>(meta, "Round"), Get<int>(meta, "Turn"),
                Get<int>(meta, "VocabMissing"), Get<int>(meta, "Step"), Get<string>(meta, "Screen") ?? "",
                Get<double>(meta, "RulesMs"), Get<string?>(meta, "BudgetWarning"));

        if (Get<object?>(frame, "Auto") is object auto)
        {
            read.Auto = new KitAuto(
                Get<string>(auto, "Kind") ?? "", Get<int>(auto, "Count"), Get<int?>(auto, "Slot"), Get<object?>(auto, "Target"),
                read.Meta?.Screen ?? "", read.Meta?.RulesMs ?? 0, read.Meta?.Step ?? 0);
            return read;
        }

        var kitLabels = new List<string>();
        foreach (object? l in Get<IEnumerable>(frame, "Labels") ?? Array.Empty<object>())
        {
            kitLabels.Add(l as string ?? "");
        }
        var handles = new List<FrameHandle>();
        foreach (object? h in Get<IEnumerable>(frame, "Handles") ?? Array.Empty<object>())
        {
            if (h == null)
            {
                continue;
            }
            int index = handles.Count;
            var handle = new FrameHandle(
                index, Get<int>(h, "Kind"), Get<uint?>(h, "CardUid"), Get<uint?>(h, "TargetUid"), Get<int?>(h, "PotionSlot"),
                Get<object?>(h, "A"), Get<object?>(h, "B"), index < kitLabels.Count ? kitLabels[index] : "",
                Get<int?>(h, "Slot"), Get<object?>(h, "Ref"), Get<string?>(h, "Key"),
                Get<float>(h, "F0"), Get<float>(h, "F1"), Get<float>(h, "F2"));
            if (relabel != null)
            {
                string? label = null;
                try
                {
                    label = relabel(handle);
                }
                catch (Exception)
                {
                    // the kit's label stands
                }
                if (!string.IsNullOrEmpty(label))
                {
                    handle = handle with { Label = label };
                }
            }
            handles.Add(handle);
            read.Rows.Add(new FrameLaneRules.HandleRow(
                handle.Kind, handle.CardUid, handle.TargetUid, handle.PotionSlot, handle.At, handle.Key, handle.F0, handle.F1, handle.F2));
        }

        byte[] bytes = Get<byte[]>(frame, "Bytes") ?? Array.Empty<byte>();
        int kind = Get<int>(frame, "Kind");
        int nTok = Get<int>(frame, "NumTokens");
        int nCand = Get<int>(frame, "NumCands");
        if (handles.Count != nCand)
        {
            // The kit's own invariant (one handle per candidate, same order);
            // a frame that breaks it must never drive the game.
            read.Error = $"{handles.Count} handles for {nCand} candidates";
            read.Frame = null;
            read.Rejected = new FrameCapture(kind, nTok, nCand, bytes, read.Meta?.Crc32 ?? 0, read.Meta?.ExpectRoute ?? false,
                KitWireOf(kitInfo, read.Meta?.Format ?? 0, read.Meta?.DrawTop ?? "none"), handles,
                read.Meta?.CombatUid, read.Meta?.Round ?? 0, turn ?? read.Meta?.Turn ?? 0, read.Meta?.Screen ?? "Combat");
            return read;
        }
        read.Frame = new FrameCapture(
            kind, nTok, nCand, bytes, read.Meta?.Crc32 ?? 0, read.Meta?.ExpectRoute ?? false,
            KitWireOf(kitInfo, read.Meta?.Format ?? 0, read.Meta?.DrawTop ?? "none"), handles,
            read.Meta?.CombatUid, read.Meta?.Round ?? 0, turn ?? read.Meta?.Turn ?? 0, read.Meta?.Screen ?? "Combat");
        return read;
    }

    /// <summary>`frame.kit` from FrameKit.Info: only the widths the kit states (see KitWire).</summary>
    public static KitWire KitWireOf(object info, int format, string drawTop) =>
        new(
            Get<string>(info, "Game") ?? "", Get<string>(info, "EncoderRev") ?? "", format,
            Get<int>(info, "VocabN"), Get<string>(info, "VocabSha") ?? "",
            Get<bool>(info, "RouteSummary"), Get<bool>(info, "Privileged"), drawTop,
            KitWire.Stated(Get<int>(info, "TokFeats")), KitWire.Stated(Get<int>(info, "CandFeats")),
            KitWire.Stated(Get<int>(info, "HeaderInts")));

    /// <summary>
    /// The frame log line for a read decision frame (FrameLaneRules.FrameRecord
    /// with the screen, advice_for and every meta field), or null for an
    /// automatic step (see <see cref="AutoRecord"/>).
    /// </summary>
    public static string? FrameRecord(KitRead r, DateTime utc, long stateId, int turn, string? adviceFor, double laneMs)
    {
        FrameCapture? c = r.Frame ?? r.Rejected;
        KitFrameMeta? m = r.Meta;
        if (c == null || m == null)
        {
            return null;
        }
        var labels = new List<string>(c.Handles.Count);
        foreach (FrameHandle h in c.Handles)
        {
            labels.Add(h.Label);
        }
        return FrameLaneRules.FrameRecord(
            utc, stateId, turn, c.Kind, c.NumTokens, c.NumCands, m.Format, m.Crc32, c.Bytes,
            r.Rows, labels, m.CombatUid, m.Round, m.DrawTop, m.EncodeMs, laneMs,
            m.PurityChecked, m.PurityOk, m.PurityDiffs, m.VocabMissing, m.Step,
            string.IsNullOrEmpty(m.Screen) ? c.Screen : m.Screen, adviceFor, m.ExpectRoute, m.BudgetWarning, m.RulesMs);
    }

    /// <summary>The frame log line for an automatic step (`auto_step`, design 6.4: what the mod did without asking).</summary>
    public static string AutoRecord(KitAuto a, DateTime utc, long stateId, string? adviceFor, string? target) =>
        FrameLaneRules.EventRecord(utc, "auto_step", new Dictionary<string, object?>
        {
            ["state_id"] = stateId,
            ["screen"] = a.Screen,
            ["advice_for"] = adviceFor,
            ["auto"] = a.Kind,
            ["count"] = a.Count,
            ["slot"] = a.Slot,
            ["target"] = target,
            ["rules_ms"] = Math.Round(a.RulesMs, 3),
            ["step"] = a.Step,
        });

    private static readonly Dictionary<(Type, string), PropertyInfo?> Props = new();

    /// <summary>A public property by name (instance or static); default when absent or of another type.</summary>
    public static T Get<T>(object o, string name)
    {
        if (o == null)
        {
            return default!;
        }
        Type t = o.GetType();
        PropertyInfo? p;
        lock (Props)
        {
            if (!Props.TryGetValue((t, name), out p))
            {
                p = t.GetProperty(name, BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static);
                Props[(t, name)] = p;
            }
        }
        object? v = p?.GetValue(o);
        return v is T x ? x : default!;
    }
}
