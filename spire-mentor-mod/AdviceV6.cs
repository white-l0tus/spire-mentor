// AdviceV6.cs -- reads a wire v6 combat reply (candidate numbers, design
// research_notes/fable_simadvisor_direct_frame_design_20261207.md 4.3.1,
// appendix A, 7 W1-4) and turns it into the SimAdvice the HUD already draws
// and the takeover executes. Game-free so tests/unit links it.
//
// The reply names candidates of the frame the mod sent, never a hand
// position: `best.cand`, `options[].cand`, `plan[0].cand`, later plan steps
// by card / creature UID. The positions the HUD's marks are keyed on
// (`card_index`, `target_index`, `slot`) are computed HERE, on the main
// thread, from the handles' live references through ICombatIndexView -- so
// they are right for the hand as it is when the advice is drawn, and a
// handle whose object is gone (card left the hand, enemy died) yields no
// executable best instead of an index that now names something else.
//
// Two phases: Parse runs on the socket thread and only reads JSON;
// ToSimAdvice runs on the main thread with the request's HandleTable.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace SpireMentor;

/// <summary>Where a handle's target is now.</summary>
/// <param name="Valid">False when the target is gone (dead, not hittable, left the fight).</param>
/// <param name="EnemyIndex">Its index in the board's `enemies` (combat.Enemies); null for no target or a non-enemy (self).</param>
internal readonly record struct TargetAt(bool Valid, int? EnemyIndex);

/// <summary>
/// The live board as the converter needs it. In game: LiveCombatIndexView
/// (HandleExec.cs) over the player's hand, the fight's enemies and the belt.
/// Every lookup tries the object reference first and the UID second.
/// </summary>
internal interface ICombatIndexView
{
    /// <summary>The card's position in the hand now; null when it is not in the hand.</summary>
    int? HandIndex(object? card, uint? cardUid);

    /// <summary>Where the target is now. No creature and no uid = no target (valid).</summary>
    TargetAt Target(object? creature, uint? combatId);

    /// <summary>The potion's belt slot now (bridge `potions[].slot`); null when it is not on the belt.</summary>
    int? PotionSlot(object? potion, int? slot);

    /// <summary>A display label for a later plan step (no handle of its own).</summary>
    string StepLabel(int kind, uint? cardUid, string? cardId, uint? targetUid, int? slot);
}

/// <summary>
/// The live screen as the screen converter needs it (HandleExec.ScreenView
/// in game): where each handle's object is on the screen the player looks
/// at now. Every lookup is by the handle's object reference.
/// </summary>
internal interface IScreenOptionView
{
    /// <summary>The screen's option index of the handle's object (the HUD's ring and option row); null when the handle has none (a potion, a way out).</summary>
    int? OptionIndex(FrameHandle h);

    /// <summary>A map move's node coordinate (the map marker); null for other handles.</summary>
    (int Col, int Row)? MapCoord(FrameHandle h);

    /// <summary>A potion handle's belt slot now; null when it is not on the belt.</summary>
    int? PotionSlot(FrameHandle h);

    /// <summary>Why the handle's object is no longer on the screen (null: it still is).</summary>
    string? Gone(FrameHandle h);
}

/// <summary>One `advice.options[]` row of a v6 reply.</summary>
internal sealed record V6Option(int Cand, double? Prob, double? Dv, double? Ev, double? DHp, string? EvAt, bool IsBest);

/// <summary>One `advice.plan[]` step: the first by `cand`, later ones by kind + UIDs (or a name-only `card_id`).</summary>
internal sealed record V6PlanStep(int? Cand, int? Kind, uint? CardUid, uint? TargetUid, int? Slot, string? CardId);

/// <summary>A parsed v6 `advice` object (immutable; safe to hand across threads).</summary>
internal sealed class AdviceV6Reply
{
    public int V;
    public string? Stage;
    public string? Brain;
    public string? Model;
    public string? Note;
    public string? HandBack;
    public string? InstinctUnavailable;
    public int? BestCand;
    public readonly List<V6Option> Options = new();
    public readonly List<V6PlanStep> Plan = new();
    public InstinctEstimate? Estimate;
    public ModelValue? Value;
    public string? TrackBStatus;
    public string? TrackBWhy;
    public bool? ContractOk;
    public readonly List<string> Violations = new();
    public bool? SearchRan;
    public bool? SearchChanged;

    /// <summary>`advice.path` (the annotation lane's map route preview, display only).</summary>
    public readonly List<SimPathNode> Path = new();

    /// <summary>
    /// Position fields the reply should not have carried (C-OUT-6:
    /// `best.card_index`, `options[3].target_index`, ...). They are ignored;
    /// the caller logs them.
    /// </summary>
    public readonly List<string> PositionFields = new();
}

internal static class AdviceV6
{
    /// <summary>Position fields a v6 `best` / `options[]` row must not carry (C-OUT-6).</summary>
    private static readonly string[] RowPositionFields = { "card_index", "target_index", "ally_index", "slot", "index", "stable_idx" };

    /// <summary>On plan steps `slot` is the potion's handle slot (appendix A), so it is allowed there.</summary>
    private static readonly string[] PlanPositionFields = { "card_index", "target_index", "ally_index", "index", "stable_idx" };

    /// <summary>`advice.v == 6`: the reply speaks in candidate numbers.</summary>
    public static bool IsV6(JsonElement advice) =>
        advice.ValueKind == JsonValueKind.Object &&
        advice.TryGetProperty("v", out JsonElement v) &&
        v.ValueKind == JsonValueKind.Number &&
        v.TryGetInt32(out int n) &&
        n == FrameWire.AdviceVersion;

    /// <summary>Reads a v6 `advice` object. JSON only; socket thread.</summary>
    public static AdviceV6Reply Parse(JsonElement el)
    {
        var r = new AdviceV6Reply();
        if (el.ValueKind != JsonValueKind.Object)
        {
            return r;
        }
        r.V = ReadInt(el, "v") ?? 0;
        r.Stage = ReadString(el, "stage");
        r.Brain = ReadString(el, "brain");
        r.Model = ReadString(el, "model");
        r.Note = ReadString(el, "note");
        r.HandBack = ReadString(el, "hand_back");
        r.InstinctUnavailable = ReadString(el, "instinct_unavailable");
        r.Estimate = InstinctEstimateText.Parse(el);
        r.Value = ModelValueText.Parse(el);

        if (el.TryGetProperty("best", out JsonElement best) && best.ValueKind == JsonValueKind.Object)
        {
            r.BestCand = ReadInt(best, "cand");
            NotePositions(best, "best", RowPositionFields, r.PositionFields);
        }
        if (el.TryGetProperty("options", out JsonElement options) && options.ValueKind == JsonValueKind.Array)
        {
            int i = 0;
            foreach (JsonElement o in options.EnumerateArray())
            {
                if (o.ValueKind == JsonValueKind.Object)
                {
                    NotePositions(o, $"options[{i}]", RowPositionFields, r.PositionFields);
                    if (ReadInt(o, "cand") is int cand)
                    {
                        r.Options.Add(new V6Option(
                            cand, ReadDouble(o, "prob"), ReadDouble(o, "dv"), ReadDouble(o, "ev"),
                            ReadDouble(o, "d_hp"), ReadString(o, "ev_at"), ReadBool(o, "is_best") ?? false));
                    }
                }
                i++;
            }
        }
        if (el.TryGetProperty("plan", out JsonElement plan) && plan.ValueKind == JsonValueKind.Array)
        {
            int i = 0;
            foreach (JsonElement p in plan.EnumerateArray())
            {
                if (p.ValueKind == JsonValueKind.Object)
                {
                    NotePositions(p, $"plan[{i}]", PlanPositionFields, r.PositionFields);
                    r.Plan.Add(new V6PlanStep(
                        ReadInt(p, "cand"), ReadInt(p, "k"), ReadUInt(p, "card"), ReadUInt(p, "tgt"),
                        ReadInt(p, "slot"), ReadString(p, "card_id")));
                }
                i++;
            }
        }
        if (el.TryGetProperty("track_b", out JsonElement tb) && tb.ValueKind == JsonValueKind.Object)
        {
            r.TrackBStatus = ReadString(tb, "status");
            r.TrackBWhy = ReadString(tb, "why");
        }
        if (el.TryGetProperty("contract", out JsonElement contract) && contract.ValueKind == JsonValueKind.Object)
        {
            r.ContractOk = ReadBool(contract, "ok");
            if (contract.TryGetProperty("violations", out JsonElement vs) && vs.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement v in vs.EnumerateArray())
                {
                    r.Violations.Add(v.ValueKind == JsonValueKind.String ? v.GetString() ?? "" : v.GetRawText());
                }
            }
        }
        if (el.TryGetProperty("search", out JsonElement search) && search.ValueKind == JsonValueKind.Object)
        {
            r.SearchRan = ReadBool(search, "ran");
            r.SearchChanged = ReadBool(search, "changed");
        }
        if (el.TryGetProperty("path", out JsonElement path) && path.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement p in path.EnumerateArray())
            {
                if (p.ValueKind == JsonValueKind.Object && ReadInt(p, "col") is int col && ReadInt(p, "row") is int row)
                {
                    r.Path.Add(new SimPathNode
                    {
                        Col = col,
                        Row = row,
                        Type = ReadString(p, "type") ?? "",
                        Hop = ReadInt(p, "hop") ?? r.Path.Count,
                        Hp = ReadInt(p, "hp"),
                    });
                }
            }
        }
        return r;
    }

    /// <summary>
    /// The SimAdvice for a v6 reply against the handles of the request it
    /// answers. Main thread (the view reads the live board).
    /// <para>Null, with <paramref name="why"/>, when the reply cannot be
    /// used at all (no `best.cand`, a `best.cand` outside the frame, a kind
    /// Wave 1 does not execute): the caller falls back to today's path.</para>
    /// <para>A usable reply whose best handle is gone now (the card left
    /// the hand, the target died) still renders, with no executable
    /// <see cref="SimAdvice.Best"/>, and <paramref name="stale"/> says
    /// why.</para>
    /// </summary>
    public static SimAdvice? ToSimAdvice(
        AdviceV6Reply r, HandleTable table, ICombatIndexView view, out string? why, out string? stale)
    {
        why = null;
        stale = null;
        if (r.BestCand is not int bestCand)
        {
            why = "v6 reply without best.cand";
            return null;
        }
        FrameHandle? bestHandle = table.At(bestCand);
        if (bestHandle == null)
        {
            why = $"best.cand {bestCand} outside the frame's {table.Count} candidates";
            return null;
        }
        if (FrameActionKind.Verb(bestHandle.Kind) == null)
        {
            why = $"best.cand {bestCand} is kind {bestHandle.Kind}, not a combat-turn move";
            return null;
        }

        var advice = new SimAdvice
        {
            Note = r.Note,
            HandBack = r.HandBack,
            Brain = r.Brain,
            InstinctUnavailable = r.InstinctUnavailable,
            Estimate = r.Estimate,
            Value = r.Value,
            V6 = r,
        };

        // Options: unique, in-range candidates only (C-OUT-3); ranked by the
        // policy with the best first, as the AlphaDefect brain ranks today.
        var seen = new HashSet<int>();
        var rows = new List<V6Option>();
        foreach (V6Option o in r.Options)
        {
            if (table.At(o.Cand) != null && seen.Add(o.Cand))
            {
                rows.Add(o);
            }
        }
        if (seen.Add(bestCand))
        {
            rows.Add(new V6Option(bestCand, null, null, null, null, null, true));
        }
        rows = rows
            .OrderByDescending(o => o.Cand == bestCand)
            .ThenByDescending(o => o.Prob ?? double.NegativeInfinity)
            .ThenBy(o => o.Cand)
            .ToList();
        for (int rank = 0; rank < rows.Count; rank++)
        {
            V6Option o = rows[rank];
            FrameHandle h = table.At(o.Cand)!;
            Resolved at = Resolve(h, view);
            advice.Options.Add(new SimAdviceOption
            {
                Label = h.Label,
                Action = FrameActionKind.Verb(h.Kind) ?? "unknown",
                CardIndex = at.CardIndex,
                TargetIndex = at.TargetIndex,
                Slot = at.Slot,
                VisitShare = o.Prob,
                Ev = o.Ev,
                Dv = o.Dv,
                EvAt = o.EvAt,
                IsBest = o.Cand == bestCand,
                PickRank = rank,
            });
        }

        Resolved best = Resolve(bestHandle, view);
        if (best.Gone != null)
        {
            stale = $"cand {bestCand} ({bestHandle.Label}): {best.Gone}";
            return advice;
        }
        advice.Best = new SimBestAction
        {
            Action = FrameActionKind.Verb(bestHandle.Kind)!,
            CardIndex = best.CardIndex ?? -1,
            TargetIndex = best.TargetIndex ?? -1,
            Slot = best.Slot ?? -1,
            Label = bestHandle.Label,
            Cand = bestCand,
            Frame = table,
        };
        BuildPlan(r, table, view, advice, best);
        return advice;
    }

    /// <summary>
    /// The SimAdvice for a v6 reply to a SCREEN frame (a card select in a
    /// fight, every decision out of one; design 7 W2-3) against the handles
    /// of the request it answers. Main thread (the view reads the live
    /// screen).
    /// <para>Every option row is a handle: its label is the mod's (HandleExec
    /// labels each handle when the frame is captured), its `index` the
    /// screen option the HUD rings, `col`/`row` a map move's node, `slot` a
    /// potion's belt slot. The best is executed by its handle
    /// (<see cref="SimBestAction.Frame"/>, HandleExec.ExecuteScreen), never
    /// by the index.</para>
    /// <para>Null, with <paramref name="why"/>, when the reply cannot be used
    /// (no `best.cand`, one outside the frame, a kind no screen frame
    /// carries); a usable reply whose best object is gone now renders with
    /// no executable best and <paramref name="stale"/> says why.</para>
    /// </summary>
    public static SimAdvice? ToScreenAdvice(
        AdviceV6Reply r, HandleTable table, IScreenOptionView view, out string? why, out string? stale)
    {
        why = null;
        stale = null;
        if (r.BestCand is not int bestCand)
        {
            why = "v6 reply without best.cand";
            return null;
        }
        FrameHandle? bestHandle = table.At(bestCand);
        if (bestHandle == null)
        {
            why = $"best.cand {bestCand} outside the frame's {table.Count} candidates";
            return null;
        }
        if (FrameActionKind.ScreenVerb(bestHandle.Kind) is not string bestVerb)
        {
            why = $"best.cand {bestCand} is kind {bestHandle.Kind}, not a screen move";
            return null;
        }
        var advice = new SimAdvice
        {
            Note = r.Note,
            HandBack = r.HandBack,
            Brain = r.Brain,
            InstinctUnavailable = r.InstinctUnavailable,
            Estimate = r.Estimate,
            Value = r.Value,
            V6 = r,
        };
        advice.Path.AddRange(r.Path);

        var seen = new HashSet<int>();
        var rows = new List<V6Option>();
        foreach (V6Option o in r.Options)
        {
            if (table.At(o.Cand) is FrameHandle h && FrameActionKind.ScreenVerb(h.Kind) != null && seen.Add(o.Cand))
            {
                rows.Add(o);
            }
        }
        if (seen.Add(bestCand))
        {
            rows.Add(new V6Option(bestCand, null, null, null, null, null, true));
        }
        rows = rows
            .OrderByDescending(o => o.Cand == bestCand)
            .ThenByDescending(o => o.Prob ?? double.NegativeInfinity)
            .ThenBy(o => o.Cand)
            .ToList();
        for (int rank = 0; rank < rows.Count; rank++)
        {
            V6Option o = rows[rank];
            FrameHandle h = table.At(o.Cand)!;
            (int Col, int Row)? at = view.MapCoord(h);
            advice.Options.Add(new SimAdviceOption
            {
                Label = h.Label,
                Action = FrameActionKind.ScreenVerb(h.Kind)!,
                Index = view.OptionIndex(h),
                Slot = FrameActionKind.ScreenVerb(h.Kind) == "potion" ? view.PotionSlot(h) : null,
                Col = at?.Col,
                Row = at?.Row,
                VisitShare = o.Prob,
                Ev = o.Ev,
                Dv = o.Dv,
                EvAt = o.EvAt,
                IsBest = o.Cand == bestCand,
                PickRank = rank,
            });
        }

        if (view.Gone(bestHandle) is string gone)
        {
            stale = $"cand {bestCand} ({bestHandle.Label}): {gone}";
            return advice;
        }
        advice.Best = new SimBestAction
        {
            Action = bestVerb,
            Index = view.OptionIndex(bestHandle) ?? -1,
            Slot = bestVerb == "potion" ? view.PotionSlot(bestHandle) ?? -1 : -1,
            Label = bestHandle.Label,
            Cand = bestCand,
            Frame = table,
        };
        return advice;
    }

    /// <summary>
    /// `plan[]` → SimPlanStep: step 1 is `best` (C-OUT-4: a plan that does
    /// not start there is cut to `best` alone); later steps are found by UID
    /// in the hand as it is now, and the plan stops before a step whose card
    /// or target the board no longer has. A name-only `card_id` step (a
    /// card generated during the plan) is shown without a hand mark.
    /// </summary>
    private static void BuildPlan(AdviceV6Reply r, HandleTable table, ICombatIndexView view, SimAdvice advice, Resolved best)
    {
        if (r.Plan.Count == 0)
        {
            return;
        }
        SimBestAction b = advice.Best!;
        advice.Plan.Add(new SimPlanStep
        {
            Action = b.Action,
            CardIndex = best.CardIndex,
            TargetIndex = best.TargetIndex,
            Slot = best.Slot,
            Label = b.Label,
        });
        if (r.Plan[0].Cand != b.Cand || b.Action == "end_turn")
        {
            return;
        }
        for (int i = 1; i < r.Plan.Count; i++)
        {
            V6PlanStep s = r.Plan[i];
            SimPlanStep? step = s.Cand is int cand ? StepFromHandle(table.At(cand), view) : StepFromUids(s, view);
            if (step == null)
            {
                return;
            }
            advice.Plan.Add(step);
            if (step.Action == "end_turn")
            {
                return;
            }
        }
    }

    private static SimPlanStep? StepFromHandle(FrameHandle? h, ICombatIndexView view)
    {
        if (h == null || FrameActionKind.Verb(h.Kind) is not string verb)
        {
            return null;
        }
        Resolved at = Resolve(h, view);
        return at.Gone != null
            ? null
            : new SimPlanStep { Action = verb, CardIndex = at.CardIndex, TargetIndex = at.TargetIndex, Slot = at.Slot, Label = h.Label };
    }

    private static SimPlanStep? StepFromUids(V6PlanStep s, ICombatIndexView view)
    {
        if (s.Kind is not int kind || FrameActionKind.Verb(kind) is not string verb)
        {
            return null;
        }
        var step = new SimPlanStep { Action = verb };
        switch (kind)
        {
            case FrameActionKind.PlayCard:
                if (s.CardUid is uint uid)
                {
                    step.CardIndex = view.HandIndex(null, uid);
                    if (step.CardIndex == null)
                    {
                        return null;
                    }
                }
                else if (string.IsNullOrEmpty(s.CardId))
                {
                    return null;
                }
                break;
            case FrameActionKind.UsePotion:
                step.Slot = view.PotionSlot(null, s.Slot);
                if (step.Slot == null)
                {
                    return null;
                }
                break;
        }
        if (s.TargetUid is uint tgt)
        {
            TargetAt t = view.Target(null, tgt);
            if (!t.Valid)
            {
                return null;
            }
            step.TargetIndex = t.EnemyIndex;
        }
        step.Label = view.StepLabel(kind, s.CardUid, s.CardId, s.TargetUid, s.Slot);
        return step;
    }

    /// <summary>A handle's HUD positions now, or why its object is gone.</summary>
    private readonly record struct Resolved(int? CardIndex, int? TargetIndex, int? Slot, string? Gone);

    private static Resolved Resolve(FrameHandle h, ICombatIndexView view)
    {
        int? card = null;
        int? slot = null;
        switch (h.Kind)
        {
            case FrameActionKind.PlayCard:
                card = view.HandIndex(h.A, h.CardUid);
                if (card == null)
                {
                    return new Resolved(null, null, null, "the card is no longer in the hand");
                }
                break;
            case FrameActionKind.UsePotion:
                slot = view.PotionSlot(h.A, h.PotionSlot);
                if (slot == null)
                {
                    return new Resolved(null, null, null, "the potion is no longer on the belt");
                }
                break;
        }
        int? target = null;
        if (h.B != null || h.TargetUid != null)
        {
            TargetAt t = view.Target(h.B, h.TargetUid);
            if (!t.Valid)
            {
                return new Resolved(card, null, slot, "the target is gone");
            }
            target = t.EnemyIndex;
        }
        return new Resolved(card, target, slot, null);
    }

    private static void NotePositions(JsonElement el, string where, string[] fields, List<string> found)
    {
        foreach (string f in fields)
        {
            if (el.TryGetProperty(f, out JsonElement v) && v.ValueKind != JsonValueKind.Null)
            {
                found.Add($"{where}.{f}");
            }
        }
    }

    private static string? ReadString(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static double? ReadDouble(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number && v.TryGetDouble(out double d) && double.IsFinite(d)
            ? d
            : null;

    private static int? ReadInt(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int r) ? r : null;

    private static uint? ReadUInt(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number && v.TryGetUInt32(out uint r) ? r : null;

    private static bool? ReadBool(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && (v.ValueKind == JsonValueKind.True || v.ValueKind == JsonValueKind.False)
            ? v.GetBoolean()
            : null;
}
