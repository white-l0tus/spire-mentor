// FrameHandles.cs -- the Direct Frame Bridge handle table (design
// research_notes/fable_simadvisor_direct_frame_design_20261207.md 4.2.2,
// 4.8, 7 W1-4), game-free so tests/unit links it.
//
// A v6 combat request carries a frame whose candidates are numbered 0..n-1;
// the kit hands the mod, in that same order, one handle per candidate with
// the LIVE object references it was enumerated from (card, creature,
// potion). The advisor answers with a candidate number, and the mod acts on
// that number's handle by reference: no hand position or enemy index ever
// crosses the process boundary. Positions the HUD still wants are computed
// from the references at render time (AdviceV6).

using System;
using System.Collections.Generic;

namespace SpireMentor;

/// <summary>
/// The kit's ActionKind values (Sts2Headless Decision.cs, wire `handles[i].k`;
/// values are only ever appended there).
/// </summary>
internal static class FrameActionKind
{
    public const int EndTurn = 1;
    public const int PlayCard = 2;
    public const int UsePotion = 3;
    public const int DiscardPotion = 4;
    public const int SelectCard = 5;
    public const int ConfirmSelection = 6;
    public const int PickCardReward = 7;
    public const int CardRewardAlt = 8;
    public const int PickBundle = 9;
    public const int TakeReward = 10;
    public const int Leave = 11;
    public const int EventOption = 12;
    public const int RestOption = 13;
    public const int Buy = 14;
    public const int MapMove = 15;
    public const int PickRelic = 16;
    public const int SkipRelic = 17;
    public const int MinigameCell = 18;

    /// <summary>The verb the HUD and SimBestAction speak for a combat-turn handle kind; null for every other kind.</summary>
    public static string? Verb(int kind) => kind switch
    {
        EndTurn => "end_turn",
        PlayCard => "play",
        UsePotion => "potion",
        _ => null,
    };

    /// <summary>
    /// The verb for a handle of a SCREEN frame (a card select in a fight and
    /// every decision out of one): "choose" for a pick among the screen's
    /// options, "skip" for its way out (confirm as it stands, leave, cancel,
    /// skip the relic, a card reward's alternative), "potion" for a belt
    /// move. Null for a kind a screen frame never carries (a fight turn's).
    /// </summary>
    public static string? ScreenVerb(int kind) => kind switch
    {
        SelectCard or PickCardReward or PickBundle or TakeReward or EventOption or RestOption or Buy or MapMove
            or PickRelic or MinigameCell => "choose",
        ConfirmSelection or Leave or SkipRelic or CardRewardAlt => "skip",
        UsePotion or DiscardPotion => "potion",
        _ => null,
    };

    /// <summary>A display name for a kind (logs).</summary>
    public static string Name(int kind) => kind switch
    {
        EndTurn => "EndTurn",
        PlayCard => "PlayCard",
        UsePotion => "UsePotion",
        DiscardPotion => "DiscardPotion",
        SelectCard => "SelectCard",
        ConfirmSelection => "ConfirmSelection",
        PickCardReward => "PickCardReward",
        CardRewardAlt => "CardRewardAlt",
        PickBundle => "PickBundle",
        TakeReward => "TakeReward",
        Leave => "Leave",
        EventOption => "EventOption",
        RestOption => "RestOption",
        Buy => "Buy",
        MapMove => "MapMove",
        PickRelic => "PickRelic",
        SkipRelic => "SkipRelic",
        MinigameCell => "MinigameCell",
        _ => "k" + kind,
    };
}

/// <summary>The kit's DecisionKind values (frame header 1, wire `frame.kind`).</summary>
internal static class FrameDecisionKind
{
    public const int Combat = 1;
    public const int CardSelect = 2;
    public const int CardReward = 3;
    public const int Bundle = 4;
    public const int Rewards = 5;
    public const int Event = 6;
    public const int RestSite = 7;
    public const int Shop = 8;
    public const int Treasure = 9;
    public const int Minigame = 10;
    public const int Map = 11;
}

/// <summary>
/// One candidate of a captured frame. <see cref="A"/> / <see cref="B"/> /
/// <see cref="Ref"/> are the kit's object references (card or potion,
/// target creature; a reward, event option, rest option, map node, relic,
/// merchant entry, crystal sphere cell ...) and never leave the process; the
/// UIDs and the potion slot are what the wire carries.
/// <para><see cref="At"/> is the kit's screen position (LiveHandle.Slot: the
/// LiveContext list index of a select / reward / bundle / event / rest /
/// relic option, RewardCards.Count + i for a card reward alternative, the
/// belt slot of a discard); <see cref="Key"/> a card reward alternative's
/// vocabulary key; <see cref="F0"/>-<see cref="F2"/> a buy's price, a
/// bundle's index, a crystal sphere cell's x / y / tool. The frame log
/// records them (a replayable decision), the wire does not.</para>
/// </summary>
internal sealed record FrameHandle(
    int Index,
    int Kind,
    uint? CardUid,
    uint? TargetUid,
    int? PotionSlot,
    object? A,
    object? B,
    string Label,
    int? At = null,
    object? Ref = null,
    string? Key = null,
    float F0 = 0,
    float F1 = 0,
    float F2 = 0);

/// <summary>
/// The handles of one v6 request, with the generation they belong to
/// (C-EXE-1): the request and state ids, the fight (its live combat state
/// object and the kit's combat uid) and the round/turn of the capture.
/// </summary>
internal sealed class HandleTable
{
    public HandleTable(
        long stateId, object? combatRef, int? combatUid, int round, int turn, uint crc32,
        IReadOnlyList<FrameHandle> handles)
    {
        StateId = stateId;
        CombatRef = combatRef;
        CombatUid = combatUid;
        Round = round;
        Turn = turn;
        Crc32 = crc32;
        Handles = handles;
    }

    /// <summary>Set once the bridge has accepted the request.</summary>
    public string? RequestId { get; set; }

    public long StateId { get; }

    /// <summary>The live combat state object the frame was captured in.</summary>
    public object? CombatRef { get; }

    public int? CombatUid { get; }
    public int Round { get; }
    public int Turn { get; }

    /// <summary>The frame bytes' CRC-32: the same position captures the same bytes.</summary>
    public uint Crc32 { get; }

    public IReadOnlyList<FrameHandle> Handles { get; }

    public int Count => Handles.Count;

    /// <summary>The frame's DecisionKind (header 1): <see cref="FrameDecisionKind.Combat"/> for a fight turn.</summary>
    public int Kind { get; init; } = FrameDecisionKind.Combat;

    /// <summary>A screen frame (a card select in a fight, every decision out of one): executed on the screen (HandleExec.ExecuteScreen).</summary>
    public bool IsScreen => Kind != FrameDecisionKind.Combat;

    /// <summary>The screen node the frame was captured on (screen frames; C-EXE-1).</summary>
    public object? ScreenRef { get; init; }

    /// <summary>The screen decision's signature at capture (screen frames; C-EXE-1).</summary>
    public string ScreenSignature { get; init; } = "";

    /// <summary>The screen decision the frame was captured from (the mod's SimScreenDecision; the HUD's option indices are its).</summary>
    public object? Decision { get; init; }

    /// <summary>The screen frames' table (a card select in a fight keeps its fight as <see cref="CombatRef"/>).</summary>
    public static HandleTable ForScreen(
        long stateId, int kind, object? screenRef, string signature, object? combatRef, int? combatUid, int round, int turn,
        uint crc32, IReadOnlyList<FrameHandle> handles, object? decision = null) =>
        new(stateId, combatRef, combatUid, round, turn, crc32, handles)
        {
            Kind = kind,
            ScreenRef = screenRef,
            ScreenSignature = signature,
            Decision = decision,
        };

    /// <summary>
    /// Whether this screen table still speaks for the screen decision the
    /// caller sees NOW (C-EXE-1): the same request, the same screen node and
    /// the same decision signature on it.
    /// </summary>
    public bool SameScreen(string? requestId, object? screenRef, string signature, out string? why)
    {
        why = null;
        if (RequestId == null || requestId != RequestId)
        {
            why = $"handle table of request {RequestId ?? "?"} used for {requestId ?? "?"}";
        }
        else if (!ReferenceEquals(screenRef, ScreenRef))
        {
            why = "another screen";
        }
        else if (signature != ScreenSignature)
        {
            why = "the screen moved on (signature changed)";
        }
        return why == null;
    }

    /// <summary>The handle for candidate <paramref name="cand"/>, or null out of range.</summary>
    public FrameHandle? At(int cand) => cand >= 0 && cand < Handles.Count ? Handles[cand] : null;

    /// <summary>
    /// Whether this table still speaks for the position the caller is in
    /// (C-EXE-1). Every argument is what the caller reads NOW.
    /// </summary>
    public bool SameGeneration(string? requestId, object? combatRef, int round, int turn, out string? why)
    {
        why = null;
        if (RequestId == null || requestId != RequestId)
        {
            why = $"handle table of request {RequestId ?? "?"} used for {requestId ?? "?"}";
        }
        else if (!ReferenceEquals(combatRef, CombatRef))
        {
            why = "another fight";
        }
        else if (round != Round || turn != Turn)
        {
            why = $"round/turn {round}/{turn}, captured at {Round}/{Turn}";
        }
        return why == null;
    }

    /// <summary>
    /// The candidate a move the game just made corresponds to (the action
    /// record's `cand`, appendix A): same kind, the same object A and, when
    /// the handle names one, the same target B -- all by reference. Null when
    /// no handle matches (a move the frame did not enumerate).
    /// </summary>
    public int? FindCand(int kind, object? a, object? b)
    {
        int? onlyA = null;
        int sameA = 0;
        foreach (FrameHandle h in Handles)
        {
            if (h.Kind != kind || !ReferenceEquals(h.A, a))
            {
                continue;
            }
            if (ReferenceEquals(h.B, b))
            {
                return h.Index;
            }
            sameA++;
            onlyA = h.Index;
        }
        // The game's record can drop the target of an untargeted move; one
        // handle on that object is still unambiguous.
        return b == null && sameA == 1 ? onlyA : null;
    }
}

/// <summary>
/// Moves the game refused at one position (design 4.8 step 3): a refusal is
/// re-asked once as is; a move refused twice in the same turn goes into the
/// next request's `exclude`. Moves are kept by their handle's objects (kind,
/// A, B by reference), not by candidate number or frame CRC: a re-capture of
/// the same position numbers the same moves the same way, but its bytes
/// differ (header 13 counts captures). Another fight, round or turn starts
/// over.
/// </summary>
internal sealed class ExcludeTracker
{
    /// <summary>Refusals of one move before it is excluded.</summary>
    public const int RefusalsToExclude = 2;

    private object? _combat;
    private int _round = -1;
    private int _turn = -1;
    private readonly List<(int Kind, object? A, object? B)> _moves = new();
    private readonly List<int> _counts = new();

    /// <summary>All refusals recorded in the current turn.</summary>
    public int Total { get; private set; }

    /// <summary>Candidate <paramref name="cand"/> of <paramref name="table"/> was refused.</summary>
    public void Refused(HandleTable table, int cand)
    {
        Track(table);
        if (table.At(cand) is not FrameHandle h)
        {
            return;
        }
        Total++;
        for (int i = 0; i < _moves.Count; i++)
        {
            if (Same(_moves[i], h))
            {
                _counts[i]++;
                return;
            }
        }
        _moves.Add((h.Kind, h.A, h.B));
        _counts.Add(1);
    }

    /// <summary>The `exclude` list for a request with <paramref name="table"/>'s handles (ascending candidate numbers).</summary>
    public IReadOnlyList<int> For(HandleTable table)
    {
        Track(table);
        var list = new List<int>();
        foreach (FrameHandle h in table.Handles)
        {
            for (int i = 0; i < _moves.Count; i++)
            {
                if (_counts[i] >= RefusalsToExclude && Same(_moves[i], h))
                {
                    list.Add(h.Index);
                    break;
                }
            }
        }
        list.Sort();
        return list;
    }

    public void Reset()
    {
        _combat = null;
        _round = -1;
        _turn = -1;
        _moves.Clear();
        _counts.Clear();
        Total = 0;
    }

    private static bool Same((int Kind, object? A, object? B) m, FrameHandle h) =>
        m.Kind == h.Kind && ReferenceEquals(m.A, h.A) && ReferenceEquals(m.B, h.B);

    private void Track(HandleTable t)
    {
        if (!ReferenceEquals(_combat, t.CombatRef) || _round != t.Round || _turn != t.Turn)
        {
            Reset();
            _combat = t.CombatRef;
            _round = t.Round;
            _turn = t.Turn;
        }
    }
}
