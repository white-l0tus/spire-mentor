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
// Only API the mod already binds on every supported build is used here
// (CanPlay, CanPlayTargeting, PotionSlots, IsAlive / IsHittable, the
// action queue), so this file adds no new binding to RefCheck.

using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Combat;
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
