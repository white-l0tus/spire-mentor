// SimAdviceModel.cs -- the typed advice model the HUD renders and the
// takeover executes (SimAdvice / SimAdviceOption / SimPlanStep /
// SimBestAction / SimPathNode), moved out of SimHud.cs unchanged so the
// game-free unit tests can link it (no Godot, no sts2.dll): the v6 frame
// lane's AdviceV6 converter builds these from a candidate-number reply.

using System;
using System.Collections.Generic;
using System.Text.Json;

namespace SpireMentor;

// ---------------------------------------------------------------------------
// Typed advice model
// ---------------------------------------------------------------------------

/// <summary>One ranked option in an advice payload.</summary>
internal sealed class SimAdviceOption
{
    public string Label = "";
    public double? PWin;
    public double? Q;
    public long? Visits;
    public double? VisitShare;
    public long? Wins;
    public long? Losses;
    public long? Ties;
    public bool IsBest;
    public bool LowConfidence;

    /// <summary>`in_band`: the engine cannot tell this move from its pick
    /// (GH #1022). False on screen advice and older advisors.</summary>
    public bool InBand;

    /// <summary>`pick_rank`: the engine's preference order, 0 = its pick.</summary>
    public int? PickRank;

    /// <summary>Hand index for card options (drives the per-card label).</summary>
    public int? CardIndex;

    /// <summary>Map-graph coordinate for map options (drives the map marker).</summary>
    public int? Col;
    public int? Row;

    /// <summary>Legacy 0..1 score (old cards[] shape) when no p_win exists.</summary>
    public double? Score;

    /// <summary>`action` ("play" / "potion" / "end_turn" / "choose" / "skip");
    /// empty from an advisor that sends it only on `best`.</summary>
    public string Action = "";

    /// <summary>Enemy (`target_index`) or teammate (`ally_index`) the move
    /// aims at, in the request's own lists; null when it aims at nothing.</summary>
    public int? TargetIndex;
    public int? AllyIndex;

    /// <summary>Potion slot (bridge absolute), for a potion option.</summary>
    public int? Slot;

    /// <summary>Screen option index (`index`), for a screen decision.</summary>
    public int? Index;

    /// <summary>`hp_mean`: the HP the search expects this move to leave you
    /// with (PROTOCOL.md section 5); null when the advisor sends none.</summary>
    public double? HpMean;

    /// <summary>`ev` / `dv` / `ev_at` (a model brain, PROTOCOL.md section 5):
    /// the expected run return after this option, its change from here, and
    /// the decision it was read at (screens). Null from other brains.</summary>
    public double? Ev;
    public double? Dv;
    public string? EvAt;

    /// <summary>"How much the AI likes it", in [0,1]: the search's visit
    /// share, else the net's probability. Null for a legacy score.</summary>
    public double? Share => VisitShare ?? (Q == null ? PWin : null);

    /// <summary>The game-free view AdviceMarks works on.</summary>
    public MarkOption ToMark() => new(Label, Action, CardIndex, TargetIndex, AllyIndex, Slot, Index,
        IsBest, InBand, Share, Q, PickRank);
}

/// <summary>One step of the turn's plan (`advice.plan[]`, PROTOCOL.md section 5).</summary>
internal sealed class SimPlanStep
{
    public string Action = "";
    public int? CardIndex;
    public int? TargetIndex;
    public int? AllyIndex;
    public int? Slot;
    public string Label = "";

    public MarkPlanStep ToMark() => new(Action, CardIndex, TargetIndex, AllyIndex, Slot, Label);
}

/// <summary>
/// The executable recommendation (phase 7 takeover): what "AI takes this
/// decision" actually enqueues. Parsed from the advice `best` object.
/// </summary>
internal sealed class SimBestAction
{
    public string Action = ""; // "play" | "end_turn" | "potion" | "choose" | "skip"
    public int CardIndex = -1;
    public int TargetIndex = -1;
    /// <summary>Co-op: an AnyAlly card's teammate, an index into the
    /// request's <c>allies[]</c> (GH #1017); -1 when the advice names none.</summary>
    public int AllyIndex = -1;
    public int Slot = -1;

    /// <summary>Option index for screen decisions ("choose").</summary>
    public int Index = -1;

    public string Label = "";

    /// <summary>
    /// Direct Frame Bridge v6 (AdviceV6): the candidate number this best
    /// names in <see cref="Frame"/>, the request's handle table. With a
    /// table the takeover executes the handle by reference (HandleExec);
    /// the indices above are then display-only, computed for the HUD.
    /// -1 / null on every other reply.
    /// </summary>
    public int Cand = -1;
    public HandleTable? Frame;

    /// <summary>
    /// A frame-lane automatic step's own press (LiveFrame.Auto: an empty
    /// select's confirm, the chest, a gold or side-effect-free relic reward;
    /// design 4.2.3), done on the screen it was read on instead of an option
    /// index. Null on every other recommendation.
    /// </summary>
    public Func<bool>? Act;
}

/// <summary>One node of the projected route (advice `path[]`).</summary>
internal sealed class SimPathNode
{
    public int Col;
    public int Row;
    public string Type = "";

    /// <summary>0 = the node to click now, 1 = the one after it, ...</summary>
    public int Hop;

    /// <summary>HP the projection expects to ARRIVE here with, before this
    /// node's own room resolves. Null on an advisor too old to send it (the
    /// route then carries no HP story and the label is omitted).</summary>
    public int? Hp;
}

/// <summary>
/// Parsed advice payload. Handles both the legacy autopilot annotations
/// shape ({note, cards:[{index,score,label}]}) and the rich shape
/// ({note, p_win, best, options:[...], pv:[...]}); a payload may carry both.
/// </summary>
internal sealed class SimAdvice
{
    public string? Note;
    public double? PWin;
    public bool LowConfidence;
    public SimBestAction? Best;
    public readonly List<SimAdviceOption> Options = new();

    /// <summary>The v6 reply this advice was converted from (AdviceV6), for
    /// the log; null on every other reply.</summary>
    public AdviceV6Reply? V6;
    public readonly List<string> Pv = new();

    /// <summary>The turn's play order (`plan[]`): step 1 is `best`.</summary>
    public readonly List<SimPlanStep> Plan = new();

    /// <summary>
    /// `advice.hand_back`: the advisor's own word that this answer is not
    /// really a decision (unranked, a borrowed head, an error), as a short
    /// player-facing reason. F7 stops on it under `pause_on: "unsupported"`
    /// (GH #874). Null on a real recommendation and on older advisors.
    /// </summary>
    public string? HandBack;

    /// <summary>`advice.brain` (v5.2): "instinct" when the end-to-end net
    /// answered, "search" or null otherwise (AdvisorBrainRules).</summary>
    public string? Brain;

    /// <summary>`advice.instinct_unavailable` (v5.2): Instinct was asked for
    /// and the search answered instead, with the player-facing reason.</summary>
    public string? InstinctUnavailable;

    /// <summary>The source tag the HUD shows ("Instinct" / "Search
    /// (Instinct: ...)"), null for a plain search reply.</summary>
    public string? SourceTag => AdvisorBrainRules.SourceTag(Brain, InstinctUnavailable);

    /// <summary>`advice.estimate` (GH #1222): Instinct's win estimate for the
    /// position, null from the search and from older advisors.</summary>
    public InstinctEstimate? Estimate;

    /// <summary>`advice.model` and its value read (a model brain such as
    /// AlphaDefect, PROTOCOL.md section 5); null from Instinct's student and
    /// the search.</summary>
    public ModelValue? Value;

    /// <summary>
    /// `advice.wait_for_ally.max_ms` (co-op): a teammate who has not ended
    /// their turn holds a card that would change this move (Vulnerable before
    /// our attack, Weak or block before our block), so autoplay holds the
    /// move up to this long. 0 on a normal reply and on older advisors.
    /// </summary>
    public int WaitForAllyMs;

    /// <summary>Projected route through the act (map advice only).</summary>
    public readonly List<SimPathNode> Path = new();

    /// <summary>`advice.pick` (combat, GH #1022): why the engine took its
    /// pick over the other in-band options, and the HP gap to the
    /// runner-up. Null reason when the advice carries no engine pick
    /// (screens, a vetoed pick, older advisors).</summary>
    public string? PickReason;
    public double? PickGapHp;

    /// <summary>
    /// Q of the recommended option, in [-1,1]. This -- not p_win -- is what
    /// the eval bar and the per-option numbers show: win_prob saturates at
    /// ~1.0 for every legal action in a fight the search expects to win, so a
    /// p_win list reads "100%" on every row with identical bars (reported
    /// 2026-08-05). The workbench's Reasoning panel made the same call.
    /// </summary>
    public double? BestQ
    {
        get
        {
            SimAdviceOption? best = Options.Find(o => o.IsBest) ?? Options.Find(o => o.Q != null);
            return best?.Q;
        }
    }

    public static SimAdvice Parse(JsonElement el)
    {
        var advice = new SimAdvice();
        if (el.ValueKind != JsonValueKind.Object)
        {
            return advice;
        }

        advice.Note = ReadString(el, "note");
        advice.PWin = ReadDouble(el, "p_win");
        advice.LowConfidence = ReadBool(el, "low_confidence") ?? false;
        advice.HandBack = ReadString(el, "hand_back");
        advice.Brain = ReadString(el, "brain");
        advice.InstinctUnavailable = ReadString(el, "instinct_unavailable");
        advice.Estimate = InstinctEstimateText.Parse(el);
        advice.Value = ModelValueText.Parse(el);
        if (el.TryGetProperty("wait_for_ally", out JsonElement waitEl) && waitEl.ValueKind == JsonValueKind.Object)
        {
            advice.WaitForAllyMs = Math.Max(0, ReadInt(waitEl, "max_ms") ?? 0);
        }
        if (el.TryGetProperty("pick", out JsonElement pickEl) && pickEl.ValueKind == JsonValueKind.Object)
        {
            advice.PickReason = ReadString(pickEl, "reason");
            advice.PickGapHp = ReadDouble(pickEl, "gap_hp");
        }

        if (el.TryGetProperty("best", out JsonElement bestEl) && bestEl.ValueKind == JsonValueKind.Object)
        {
            advice.Best = new SimBestAction
            {
                Action = ReadString(bestEl, "action") ?? "play",
                CardIndex = ReadInt(bestEl, "card_index") ?? -1,
                TargetIndex = ReadInt(bestEl, "target_index") ?? -1,
                AllyIndex = ReadInt(bestEl, "ally_index") ?? -1,
                Slot = ReadInt(bestEl, "slot") ?? -1,
                Index = ReadInt(bestEl, "index") ?? -1,
                Label = ReadString(bestEl, "label") ?? "",
            };
        }

        if (el.TryGetProperty("options", out JsonElement optionsEl) && optionsEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement o in optionsEl.EnumerateArray())
            {
                if (o.ValueKind != JsonValueKind.Object)
                {
                    continue;
                }
                advice.Options.Add(new SimAdviceOption
                {
                    Label = ReadString(o, "label") ?? "?",
                    PWin = ReadDouble(o, "p_win"),
                    Q = ReadDouble(o, "q"),
                    Visits = ReadLong(o, "visits"),
                    VisitShare = ReadDouble(o, "visit_share"),
                    Wins = ReadLong(o, "wins"),
                    Losses = ReadLong(o, "losses"),
                    Ties = ReadLong(o, "ties"),
                    IsBest = ReadBool(o, "is_best") ?? false,
                    LowConfidence = ReadBool(o, "low_confidence") ?? false,
                    InBand = ReadBool(o, "in_band") ?? false,
                    PickRank = ReadInt(o, "pick_rank"),
                    CardIndex = ReadInt(o, "card_index"),
                    Col = ReadInt(o, "col"),
                    Row = ReadInt(o, "row"),
                    Action = ReadString(o, "action") ?? "",
                    TargetIndex = ReadInt(o, "target_index"),
                    AllyIndex = ReadInt(o, "ally_index"),
                    Slot = ReadInt(o, "slot"),
                    Index = ReadInt(o, "index"),
                    HpMean = ReadDouble(o, "hp_mean"),
                    Ev = ReadDouble(o, "ev"),
                    Dv = ReadDouble(o, "dv"),
                    EvAt = ReadString(o, "ev_at"),
                });
            }
        }

        // Legacy per-card scores; also the only card->hand-index mapping the
        // old shape has, so fold them into Options as card entries.
        if (el.TryGetProperty("cards", out JsonElement cardsEl) && cardsEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement c in cardsEl.EnumerateArray())
            {
                if (c.ValueKind != JsonValueKind.Object)
                {
                    continue;
                }
                int? index = ReadInt(c, "index");
                if (index == null)
                {
                    continue;
                }
                advice.Options.Add(new SimAdviceOption
                {
                    Label = ReadString(c, "label") ?? "",
                    Score = ReadDouble(c, "score"),
                    CardIndex = index,
                });
            }
        }

        if (el.TryGetProperty("path", out JsonElement pathEl) && pathEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement p in pathEl.EnumerateArray())
            {
                if (p.ValueKind != JsonValueKind.Object)
                {
                    continue;
                }
                int? col = ReadInt(p, "col");
                int? row = ReadInt(p, "row");
                if (col == null || row == null)
                {
                    continue;
                }
                advice.Path.Add(new SimPathNode
                {
                    Col = col.Value,
                    Row = row.Value,
                    Type = ReadString(p, "type") ?? "",
                    Hop = ReadInt(p, "hop") ?? advice.Path.Count,
                    Hp = ReadInt(p, "hp"),
                });
            }
        }

        if (el.TryGetProperty("plan", out JsonElement planEl) && planEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement p in planEl.EnumerateArray())
            {
                if (p.ValueKind != JsonValueKind.Object)
                {
                    continue;
                }
                advice.Plan.Add(new SimPlanStep
                {
                    Action = ReadString(p, "action") ?? "play",
                    CardIndex = ReadInt(p, "card_index"),
                    TargetIndex = ReadInt(p, "target_index"),
                    AllyIndex = ReadInt(p, "ally_index"),
                    Slot = ReadInt(p, "slot"),
                    Label = ReadString(p, "label") ?? "",
                });
            }
        }

        if (el.TryGetProperty("pv", out JsonElement pvEl) && pvEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement p in pvEl.EnumerateArray())
            {
                if (p.ValueKind == JsonValueKind.String)
                {
                    advice.Pv.Add(p.GetString() ?? "");
                }
            }
        }

        return advice;
    }

    private static string? ReadString(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static double? ReadDouble(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;

    private static long? ReadLong(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out long r) ? r : null;

    private static int? ReadInt(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int r) ? r : null;

    private static bool? ReadBool(JsonElement el, string name) =>
        el.TryGetProperty(name, out JsonElement v) && (v.ValueKind == JsonValueKind.True || v.ValueKind == JsonValueKind.False)
            ? v.GetBoolean()
            : null;
}
