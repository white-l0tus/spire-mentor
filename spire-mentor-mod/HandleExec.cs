// HandleExec.cs -- executes a v6 combat recommendation by HANDLE (design
// research_notes/fable_simadvisor_direct_frame_design_20261207.md 4.2.2,
// 4.8 C-EXE, 7 W1-4), and the live board view the AdviceV6 converter reads
// HUD positions from.
//
// A handle holds the very objects the kit enumerated the candidate from:
// the card in the hand, the creature it targets, the potion on the belt.
// Executing it never goes through a hand position or an enemy index, so a
// board that moved under a slow reply (a card drawn, enemy 0 dead and the
// list shifted) cannot redirect the move to something else: either the
// same objects are still there and the game still accepts the move, or the
// advice is dropped and asked again.
//
// Only API the mod already binds on every supported build is used for a
// fight turn (CanPlay, CanPlayTargeting, PotionSlots, IsAlive / IsHittable,
// the action queue).
//
// Wave 2 (W2-3): a SCREEN frame (a card select in a fight, every decision
// out of one) is executed on the screen the player looks at
// (ExecuteScreen): the handle's object (the card, reward, event option,
// rest option, map node, relic, merchant entry, crystal sphere cell) is
// found on the screen decision by reference and pressed through the
// describer's own click (SimScreenAdvice), a potion is drunk or dropped
// through the game's own belt actions (PotionModel.EnqueueManualUse, the
// popup's DiscardPotionGameAction). ScreenView gives the HUD the option
// index each handle's object sits at; ScreenLabel the label it reads.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace SpireMentor;

internal static class HandleExec
{
    internal enum Outcome
    {
        /// <summary>Enqueued (or the turn end requested).</summary>
        Executed,

        /// <summary>The objects are still there but the game will not take the move now (C-EXE-2): re-ask, then exclude.</summary>
        Refused,

        /// <summary>The handle no longer speaks for this board (C-EXE-1, or its card / potion / target is gone): re-ask.</summary>
        Stale,
    }

    /// <summary>The live combat state object a frame is captured in (the handle table's generation).</summary>
    internal static object? CombatRefOf(Player player) => player.Creature?.CombatState;

    /// <summary>The handle table for a captured frame, stamped with the board it was captured on.</summary>
    internal static HandleTable TableFor(long stateId, FrameCapture frame, Player player) =>
        new(stateId, CombatRefOf(player), frame.CombatUid, frame.Round, frame.Turn, frame.Crc32, frame.Handles);

    /// <summary>
    /// Run <paramref name="best"/>'s handle (best.Frame / best.Cand) for
    /// <paramref name="player"/>. <paramref name="requestId"/> is the request
    /// the advice was accepted for. Main thread, play phase (the caller's
    /// guards). <paramref name="playEnqueued"/> runs right before a card play
    /// is enqueued (the takeover's AI-action bookkeeping).
    /// </summary>
    internal static Outcome Execute(
        SimBestAction best, string? requestId, Player player, CombatManager cm, Action playEnqueued, out string why)
    {
        HandleTable? table = best.Frame;
        FrameHandle? h = table?.At(best.Cand);
        if (table == null || h == null)
        {
            why = $"no handle {best.Cand}";
            return Outcome.Stale;
        }
        ICombatState? combat = player.Creature?.CombatState;
        if (!table.SameGeneration(
                requestId, combat, combat?.RoundNumber ?? 0, player.PlayerCombatState?.TurnNumber ?? 0, out string? gen))
        {
            why = gen ?? "another position";
            return Outcome.Stale;
        }

        switch (h.Kind)
        {
            case FrameActionKind.PlayCard:
            {
                if (h.A is not CardModel card || !InHand(player, card))
                {
                    why = "the card is no longer in the hand";
                    return Outcome.Stale;
                }
                Creature? target = h.B as Creature;
                if (h.B != null && (target == null || !target.IsAlive))
                {
                    why = "the target is gone";
                    return Outcome.Stale;
                }
                if (!card.CanPlay(out UnplayableReason reason, out AbstractModel? preventer))
                {
                    why = $"the game refuses {card.Id.Entry} (reason={reason}, preventer={preventer?.Id.Entry ?? "none"}, " +
                          $"energy={player.PlayerCombatState?.Energy ?? -1})";
                    return Outcome.Refused;
                }
                if (!card.CanPlayTargeting(target))
                {
                    why = $"the game refuses {card.Id.Entry} at {target?.Name ?? "no target"}";
                    return Outcome.Refused;
                }
                playEnqueued();
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new PlayCardAction(card, target));
                why = "";
                return Outcome.Executed;
            }
            case FrameActionKind.UsePotion:
            {
                if (h.A is not PotionModel potion || h.PotionSlot is not int slot ||
                    !ReferenceEquals(SimCombatHandler.SafeGetPotionAtSlot(player, slot), potion))
                {
                    why = "the potion is no longer in its slot";
                    return Outcome.Stale;
                }
                Creature? target = h.B as Creature;
                if (h.B != null && (target == null || !target.IsAlive))
                {
                    why = "the target is gone";
                    return Outcome.Stale;
                }
                if (target == null && (potion.TargetType == TargetType.AnyEnemy || potion.TargetType == TargetType.AnyAlly))
                {
                    why = $"{potion.Id.Entry} needs a target";
                    return Outcome.Refused;
                }
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new UsePotionAction(potion, target, cm.IsInProgress));
                why = "";
                return Outcome.Executed;
            }
            case FrameActionKind.EndTurn:
                SimAdvisor.EndTurnAsAi(player);
                why = "";
                return Outcome.Executed;
            default:
                why = $"handle kind {h.Kind} is not a combat-turn move";
                return Outcome.Refused;
        }
    }

    /// <summary>
    /// Run a SCREEN frame's handle (best.Frame is a screen table) on
    /// <paramref name="current"/>, the screen decision described NOW
    /// (design 4.8 C-EXE): the table must still speak for this screen
    /// (request, node, signature), the handle's object must still be on it,
    /// and the screen's own press must take it. Main thread.
    /// </summary>
    internal static Outcome ExecuteScreen(SimBestAction best, SimScreenDecision current, string? requestId, out string why)
    {
        HandleTable? table = best.Frame;
        FrameHandle? h = table?.At(best.Cand);
        if (table == null || h == null)
        {
            why = $"no handle {best.Cand}";
            return Outcome.Stale;
        }
        if (!table.SameScreen(requestId, current.Screen, current.SignatureOrDefault, out string? gen))
        {
            why = gen ?? "another screen";
            return Outcome.Stale;
        }
        Player? me = LocalContext.GetMe(RunManager.Instance.DebugOnlyGetState());
        why = "";
        switch (h.Kind)
        {
            case FrameActionKind.UsePotion:
            {
                if (me == null || h.A is not PotionModel potion || h.PotionSlot is not int slot ||
                    !ReferenceEquals(SimCombatHandler.SafeGetPotionAtSlot(me, slot), potion))
                {
                    why = "the potion is no longer in its slot";
                    return Outcome.Stale;
                }
                if (!me.CanUseOrRemovePotions || potion.IsQueued || !potion.PassesCustomUsabilityCheck)
                {
                    why = $"the game will not use {potion.Id.Entry} now";
                    return Outcome.Refused;
                }
                // The belt popup's own call (NPotionHolder.UsePotion): a
                // self-targeted potion at its owner, every other one untargeted
                // (EnqueueManualUse aims it at the owner when it can be).
                potion.EnqueueManualUse(potion.TargetType == TargetType.Self ? me.Creature : null);
                return Outcome.Executed;
            }
            case FrameActionKind.DiscardPotion:
            {
                int? at = h.PotionSlot ?? h.At;
                if (me == null || h.A is not PotionModel potion || at is not int slot ||
                    !ReferenceEquals(SimCombatHandler.SafeGetPotionAtSlot(me, slot), potion))
                {
                    why = "the potion is no longer in its slot";
                    return Outcome.Stale;
                }
                if (!me.CanUseOrRemovePotions || potion.IsQueued)
                {
                    why = $"the game will not drop {potion.Id.Entry} now";
                    return Outcome.Refused;
                }
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(
                    new DiscardPotionGameAction(me, (uint)slot, CombatManager.Instance.IsInProgress));
                return Outcome.Executed;
            }
            case FrameActionKind.ConfirmSelection:
                return Pressed(current.Confirm != null ? current.Confirm() : current.Choose(current.OptionCount),
                    "the screen will not confirm the selection now", out why);
            case FrameActionKind.Leave:
            case FrameActionKind.SkipRelic:
                if (current.Leave == null)
                {
                    why = $"{current.ScreenName} has no way out to press";
                    return Outcome.Refused;
                }
                return Pressed(current.Leave(), "the way out is not enabled now", out why);
            case FrameActionKind.CardRewardAlt:
            {
                int cards = table.Handles.Count(x => x.Kind == FrameActionKind.PickCardReward);
                int j = (h.At ?? -1) - cards;
                if (current.Alternative == null || j < 0)
                {
                    why = $"no card reward alternative {j} here";
                    return Outcome.Stale;
                }
                return Pressed(current.Alternative(j), $"alternative {j} was not taken", out why);
            }
            case FrameActionKind.PickBundle:
            {
                int at = h.At ?? (int)h.F0;
                if (at < 0 || at >= current.OptionCount)
                {
                    why = $"bundle {at} is not on the screen";
                    return Outcome.Stale;
                }
                return Pressed(current.Choose(at), $"bundle {at} was not taken", out why);
            }
            case FrameActionKind.MinigameCell:
                if (current.Cell == null || h.Ref == null)
                {
                    why = "no crystal sphere cell to divine here";
                    return Outcome.Stale;
                }
                return Pressed(current.Cell(h.Ref, (int)h.F2), $"cell ({h.F0},{h.F1}) is no longer hidden", out why);
            case FrameActionKind.Buy:
                return PressRef(current, h.Ref, out why);
            case FrameActionKind.SelectCard:
            case FrameActionKind.PickCardReward:
            case FrameActionKind.TakeReward:
            case FrameActionKind.EventOption:
            case FrameActionKind.RestOption:
            case FrameActionKind.MapMove:
            case FrameActionKind.PickRelic:
                return PressRef(current, h.A, out why);
            default:
                why = $"handle kind {FrameActionKind.Name(h.Kind)} is not a screen move";
                return Outcome.Refused;
        }
    }

    /// <summary>The option holding <paramref name="o"/>, pressed through the decision's own click.</summary>
    private static Outcome PressRef(SimScreenDecision current, object? o, out string why)
    {
        if (o == null)
        {
            why = "the handle names no object";
            return Outcome.Stale;
        }
        if (current.ChooseRef != null)
        {
            return Pressed(current.ChooseRef(o), $"{current.ScreenName} does not offer it now", out why);
        }
        int index = current.IndexOfRef(o);
        if (index < 0)
        {
            why = $"{current.ScreenName} no longer offers it";
            return Outcome.Stale;
        }
        return Pressed(current.Choose(index), $"option {index} on {current.ScreenName} was not taken", out why);
    }

    private static Outcome Pressed(bool ok, string refusal, out string why)
    {
        why = ok ? "" : refusal;
        return ok ? Outcome.Executed : Outcome.Refused;
    }

    /// <summary>
    /// The HUD (and wire) label of a screen handle, in the mod's language:
    /// the game's own names (card, potion, relic, rest and event option
    /// titles, a reward's contents, a map node's room type and place), never
    /// the kit's engine labels. Null keeps the kit's (a fight turn's).
    /// </summary>
    internal static string? ScreenLabel(FrameHandle h, SimScreenDecision d)
    {
        switch (h.Kind)
        {
            case FrameActionKind.SelectCard:
            case FrameActionKind.PickCardReward:
                return (h.A as CardModel)?.Title;
            case FrameActionKind.PickBundle:
            {
                int at = h.At ?? (int)h.F0;
                return at >= 0 && at < d.OptionLabels.Count ? d.OptionLabels[at] : (h.A as CardModel)?.Title;
            }
            case FrameActionKind.TakeReward:
                return h.A switch
                {
                    GoldReward g => L10n.F("Gold {0}", g.Amount),
                    PotionReward { Potion: { } p } => Title(p),
                    RelicReward { Relic: { } r } => r.Title.GetFormattedText(),
                    CardReward => L10n.T("Card reward"),
                    Reward r => r.GetType().Name,
                    _ => null,
                };
            case FrameActionKind.EventOption:
                return (h.A as EventOption)?.Title.GetFormattedText();
            case FrameActionKind.RestOption:
                return (h.A as RestSiteOption)?.Title.GetFormattedText();
            case FrameActionKind.Buy:
            {
                string what = h.A switch
                {
                    CardModel c => c.Title,
                    RelicModel r => r.Title.GetFormattedText(),
                    PotionModel p => Title(p),
                    _ => L10n.T("Card removal"),
                };
                return L10n.F("Buy {0} ({1})", what, (int)h.F0);
            }
            case FrameActionKind.MapMove:
                return h.A is MapPoint m ? $"{m.PointType} ({m.coord.col}, {m.coord.row})" : null;
            case FrameActionKind.PickRelic:
                return (h.A as RelicModel)?.Title.GetFormattedText();
            case FrameActionKind.SkipRelic:
                return L10n.T("Skip relic");
            case FrameActionKind.Leave:
                return d.FrameScreen switch
                {
                    "CardSelect" => L10n.T("Cancel"),
                    "Shop" => L10n.T("Leave"),
                    _ => L10n.T("proceed"),
                };
            case FrameActionKind.ConfirmSelection:
                return d.FrameInputs.TryGetValue("SelectedIndices", out object? sel) && sel is System.Collections.ICollection { Count: > 0 }
                    ? L10n.T("Confirm")
                    : L10n.T("Skip");
            case FrameActionKind.CardRewardAlt:
            {
                int cards = d.OptionRefs.Count;
                int j = (h.At ?? -1) - cards;
                return d.FrameInputs.TryGetValue("RewardAlternatives", out object? alts) &&
                       alts is IReadOnlyList<CardRewardAlternative> list && j >= 0 && j < list.Count
                    ? list[j].Title.GetFormattedText()
                    : L10n.T("Skip");
            }
            case FrameActionKind.UsePotion:
                return h.A is PotionModel use ? L10n.F("Use {0}", Title(use)) : null;
            case FrameActionKind.DiscardPotion:
                return h.A is PotionModel drop ? L10n.F("Discard {0}", Title(drop)) : null;
            case FrameActionKind.MinigameCell:
                return L10n.F(h.F2 >= 1 ? "Reveal ({0},{1}) big" : "Reveal ({0},{1}) small", (int)h.F0, (int)h.F1);
            default:
                return null;
        }
    }

    private static string Title(PotionModel p)
    {
        try
        {
            string t = p.Title.GetFormattedText();
            return string.IsNullOrWhiteSpace(t) ? p.Id.Entry : t;
        }
        catch (Exception)
        {
            return p.Id.Entry;
        }
    }

    private static bool InHand(Player player, CardModel card)
    {
        foreach (CardModel c in PileType.Hand.GetPile(player).Cards)
        {
            if (ReferenceEquals(c, card))
            {
                return true;
            }
        }
        return false;
    }
}

/// <summary>
/// The live board for AdviceV6: hand positions as the request's `hand[]`
/// indexes them, enemy positions as its `enemies[]` (combat.Enemies, the
/// list ResolveTarget addresses), belt slots as `potions[].slot`. Built on
/// the main thread when the advice is drawn.
/// </summary>
internal sealed class LiveCombatIndexView : ICombatIndexView
{
    private readonly Player _player;
    private readonly IReadOnlyList<CardModel> _hand;
    private readonly IReadOnlyList<Creature> _enemies;

    public LiveCombatIndexView(Player player)
    {
        _player = player;
        _hand = new List<CardModel>(PileType.Hand.GetPile(player).Cards);
        _enemies = player.Creature?.CombatState?.Enemies ?? (IReadOnlyList<Creature>)Array.Empty<Creature>();
    }

    public int? HandIndex(object? card, uint? cardUid)
    {
        for (int i = 0; i < _hand.Count; i++)
        {
            if (ReferenceEquals(_hand[i], card))
            {
                return i;
            }
        }
        if (cardUid is uint uid)
        {
            for (int i = 0; i < _hand.Count; i++)
            {
                if (SimGameApi.CombatCardUid(_hand[i]) == uid)
                {
                    return i;
                }
            }
        }
        return null;
    }

    public TargetAt Target(object? creature, uint? combatId)
    {
        if (creature == null && combatId == null)
        {
            return new TargetAt(true, null);
        }
        Creature? c = creature as Creature ?? FindCreature(combatId);
        if (c == null || !c.IsAlive)
        {
            return new TargetAt(false, null);
        }
        for (int i = 0; i < _enemies.Count; i++)
        {
            if (ReferenceEquals(_enemies[i], c))
            {
                return new TargetAt(c.IsHittable, i);
            }
        }
        // Not an enemy: the player (a self-targeted move) or an ally.
        return new TargetAt(true, null);
    }

    public int? PotionSlot(object? potion, int? slot)
    {
        if (potion == null)
        {
            return slot is int s && SimCombatHandler.SafeGetPotionAtSlot(_player, s) != null ? s : null;
        }
        if (slot is int at && ReferenceEquals(SimCombatHandler.SafeGetPotionAtSlot(_player, at), potion))
        {
            return at;
        }
        int i = 0;
        foreach (PotionModel? p in _player.PotionSlots)
        {
            if (ReferenceEquals(p, potion))
            {
                return i;
            }
            i++;
        }
        return null;
    }

    public string StepLabel(int kind, uint? cardUid, string? cardId, uint? targetUid, int? slot)
    {
        string what = kind switch
        {
            FrameActionKind.EndTurn => L10n.T("End turn"),
            FrameActionKind.PlayCard => CardName(cardUid, cardId),
            FrameActionKind.UsePotion => PotionName(slot),
            _ => "?",
        };
        Creature? t = FindCreature(targetUid);
        return t == null ? what : ReferenceEquals(t, _player.Creature) ? what : $"{what} → {SafeName(t)}";
    }

    private string CardName(uint? cardUid, string? cardId)
    {
        if (HandIndex(null, cardUid) is int i)
        {
            try
            {
                return _hand[i].Title;
            }
            catch (Exception)
            {
                // fall through to the id
            }
        }
        return CombatEventText.Pretty(cardId ?? "?");
    }

    private string PotionName(int? slot)
    {
        try
        {
            return slot is int s && SimCombatHandler.SafeGetPotionAtSlot(_player, s) is PotionModel p
                ? p.Title.GetFormattedText()
                : "?";
        }
        catch (Exception)
        {
            return "?";
        }
    }

    private Creature? FindCreature(uint? combatId)
    {
        if (combatId is not uint id)
        {
            return null;
        }
        foreach (Creature e in _enemies)
        {
            if (e.CombatId == id)
            {
                return e;
            }
        }
        return _player.Creature?.CombatId == id ? _player.Creature : null;
    }

    private static string SafeName(Creature c)
    {
        try
        {
            return c.Name;
        }
        catch (Exception)
        {
            return "?";
        }
    }
}

/// <summary>
/// The screen as AdviceV6.ToScreenAdvice reads it: each handle's option
/// index on the screen decision it was captured for (by reference), a map
/// move's node, a potion's belt slot now.
/// </summary>
internal sealed class ScreenView : IScreenOptionView
{
    private readonly SimScreenDecision _d;
    private readonly Player? _me;

    public ScreenView(SimScreenDecision d, Player? me)
    {
        _d = d;
        _me = me;
    }

    public int? OptionIndex(FrameHandle h)
    {
        switch (h.Kind)
        {
            case FrameActionKind.PickBundle:
            {
                int at = h.At ?? (int)h.F0;
                return at >= 0 && at < _d.OptionCount ? at : null;
            }
            case FrameActionKind.Buy:
                return Some(_d.IndexOfRef(h.Ref));
            case FrameActionKind.SelectCard:
            case FrameActionKind.PickCardReward:
            case FrameActionKind.TakeReward:
            case FrameActionKind.EventOption:
            case FrameActionKind.RestOption:
            case FrameActionKind.MapMove:
            case FrameActionKind.PickRelic:
                return Some(_d.IndexOfRef(h.A));
            default:
                return null;
        }
    }

    public (int Col, int Row)? MapCoord(FrameHandle h) =>
        h.Kind == FrameActionKind.MapMove && h.A is MapPoint p ? (p.coord.col, p.coord.row) : null;

    public int? PotionSlot(FrameHandle h)
    {
        if (_me == null || h.A is not PotionModel potion)
        {
            return null;
        }
        int i = 0;
        foreach (PotionModel? p in _me.PotionSlots)
        {
            if (ReferenceEquals(p, potion))
            {
                return i;
            }
            i++;
        }
        return null;
    }

    public string? Gone(FrameHandle h)
    {
        switch (h.Kind)
        {
            case FrameActionKind.UsePotion:
            case FrameActionKind.DiscardPotion:
                return PotionSlot(h) == null ? "the potion is no longer on the belt" : null;
            case FrameActionKind.Buy:
                return h.Ref is MerchantEntry { IsStocked: false } ? "sold out" : null;
            default:
                return null;
        }
    }

    private static int? Some(int i) => i >= 0 ? i : null;
}

/// <summary>
/// Progress in the current room the kit cannot see from the game's objects
/// (LiveContext.ShopFailed, SelectCancelUsed; the learning host's rules,
/// design 4.2.3): what failed to buy this visit (a refused purchase, a
/// cancelled card removal; one success clears it), and whether the room's
/// one card-select cancel was used. A new room starts over. Main thread.
/// </summary>
internal static class ScreenProgress
{
    private static object? _room;
    private static readonly List<object> Failed = new();
    private static bool _cancelUsed;

    private static object? Sync()
    {
        object? room = RunManager.Instance.DebugOnlyGetState()?.CurrentRoom;
        if (!ReferenceEquals(room, _room))
        {
            _room = room;
            Failed.Clear();
            _cancelUsed = false;
        }
        return room;
    }

    /// <summary>The merchant entries that failed this visit (a copy, for LiveContext.ShopFailed).</summary>
    internal static List<object> ShopFailed()
    {
        Sync();
        return new List<object>(Failed);
    }

    /// <summary>The room's one card-select cancel was used.</summary>
    internal static bool CancelUsedHere()
    {
        Sync();
        return _cancelUsed;
    }

    internal static void NoteCancel()
    {
        Sync();
        _cancelUsed = true;
    }

    /// <summary>Follows a purchase: a failure (or a cancelled removal) marks the entry, a success clears the list.</summary>
    internal static void NoteBuy(object entry, Task<bool> purchase)
    {
        object? room = Sync();
        TaskHelperSafe(Watch(entry, purchase, room));
    }

    private static async Task Watch(object entry, Task<bool> purchase, object? room)
    {
        bool ok;
        try
        {
            ok = await purchase;
        }
        catch (Exception)
        {
            ok = false;
        }
        if (!ReferenceEquals(Sync(), room))
        {
            return;
        }
        if (ok)
        {
            Failed.Clear();
        }
        else if (!Failed.Contains(entry))
        {
            Failed.Add(entry);
        }
    }

    private static void TaskHelperSafe(Task t) => MegaCrit.Sts2.Core.Helpers.TaskHelper.RunSafely(t);
}
