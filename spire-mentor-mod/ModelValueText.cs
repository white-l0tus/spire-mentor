// ModelValueText.cs -- the value a model brain reads off the position
// (PROTOCOL.md s5, "AlphaDefect brain"): `advice.model`, `estimate.ev`,
// `estimate.p_fight` and the per-option `ev` / `dv` / `ev_at`.
//
// `ev` is the model's expected remaining run return, in its reward units:
// +0.02 a floor, the act-1 boss +0.1, act 2's +0.5, act 3's first +1.5 and
// second +2.0, the win +2.0 -- a whole run won from the start is worth about
// +7 (about 49 floors x 0.02 = ~1.0, the bosses 4.1, the win 2.0).
//
// A row's `dv` is the change of that value the model expects from the option.
// Its value head is not on one scale across decision types (it reads a
// fight's first turn higher than the map before it), so a row's dv is shown
// only beside rows whose value was read at the same kind of decision as the
// best row's (`ev_at`; fights send none, all of one kind).
//
// Game-free on purpose (tests/unit links it).

using System.Globalization;
using System.Text.Json;

namespace SpireMentor;

/// <summary>What a model brain says about the position.</summary>
public sealed record ModelValue(string Model, double? Ev, double? PFight, double? HpLossMean);

internal static class ModelValueText
{
    /// <summary>A full win from the start of the run, in the value's units (see the header).</summary>
    public const double FullWin = 7.1;

    /// <summary>`advice.model` with its estimate, or null when no model brain answered.</summary>
    public static ModelValue? Parse(JsonElement advice)
    {
        if (advice.ValueKind != JsonValueKind.Object ||
            !advice.TryGetProperty("model", out JsonElement m) || m.ValueKind != JsonValueKind.String)
        {
            return null;
        }
        double? ev = null, pFight = null, hp = null;
        if (advice.TryGetProperty("estimate", out JsonElement e) && e.ValueKind == JsonValueKind.Object)
        {
            ev = Num(e, "ev");
            pFight = Num(e, "p_fight");
            hp = Num(e, "hp_loss_mean");
        }
        return new ModelValue(m.GetString() ?? "", ev, pFight, hp);
    }

    private static double? Num(JsonElement o, string name) =>
        o.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;

    /// <summary>
    /// An AlphaDefect model file as a test install ships it beside the
    /// advisor (`data/alphadefect/fool_&lt;version&gt;.onnx`, any version, so a
    /// model swap needs no mod rebuild).
    /// </summary>
    public static bool IsModelFile(string fileName) =>
        fileName.StartsWith("fool_", System.StringComparison.OrdinalIgnoreCase) &&
        fileName.EndsWith(".onnx", System.StringComparison.OrdinalIgnoreCase) &&
        fileName.Length > "fool_.onnx".Length;

    /// <summary>"alphadefect-fool-v36500" -> "AlphaDefect v36500".</summary>
    public static string ModelName(string model)
    {
        string[] parts = model.Split('-');
        if (parts.Length >= 2 && parts[0] == "alphadefect")
        {
            return "AlphaDefect " + parts[^1];
        }
        return model;
    }

    /// <summary>"+2.31", "−0.40": a value, signed.</summary>
    public static string Signed(double v, string format = "0.00") =>
        (v >= 0 ? "+" : "−") + System.Math.Abs(v).ToString(format, CultureInfo.InvariantCulture);

    /// <summary>"Expected value +2.31", or null without one.</summary>
    public static string? EvLine(ModelValue v) =>
        v.Ev is double ev ? L10n.F("Expected value {0}", Signed(ev)) : null;

    /// <summary>What the expected value counts.</summary>
    public static string Caption =>
        L10n.F("expected run return from here · a full win from the start ≈ {0}", Signed(FullWin, "0"));

    /// <summary>"This fight: −9 HP expected", or null outside a fight.</summary>
    public static string? HpLine(ModelValue v) =>
        v.HpLossMean is double loss ? L10n.F("This fight: {0} expected", InstinctEstimateText.HpDelta(loss)) : null;

    /// <summary>"Δ +0.12": an option's expected change of value.</summary>
    public static string DvText(double dv) => "Δ " + Signed(dv);

    /// <summary>Whether a row's dv may be shown beside the best row's: read at the
    /// same kind of decision (`ev_at`), both absent in a fight.</summary>
    public static bool Comparable(string? rowEvAt, string? bestEvAt) => rowEvAt == bestEvAt;
}
