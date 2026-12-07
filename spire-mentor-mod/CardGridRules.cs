// CardGridRules.cs -- what a card grid screen (NCardGridSelectionScreen)
// offers once some cards are already selected.
//
// Game-free on purpose (no Godot, no sts2.dll) so tests/unit can link it.

using System;
using System.Collections.Generic;
using System.Linq;

namespace SpireMentor;

internal static class CardGridRules
{
    /// <summary>The combat pile picker (Neow's Fury, Headbutt, ...).</summary>
    public const string CombatPileScreen = "NCombatPileCardSelectScreen";

    /// <summary>
    /// Whether a grid with <paramref name="selected"/> cards picked keeps
    /// offering the remaining <paramref name="remaining"/> cards, instead of
    /// asking only to confirm.
    ///
    /// <para>Most grids only wait for a confirm once a card is selected.
    /// Offering their cards again let autoplay pick a 2nd, 3rd, ... card
    /// (NDeckEnchantSelectScreen, 2026-08-06). A combat pile pick of "up to
    /// N" is different: the player may still take more. Offering only
    /// confirm there cut every Neow's Fury (up to 2 from the discard) to one
    /// card (issue #1206). The advisor answers `skip` (confirm) itself once
    /// its picks are done (`selected_count` in the state).</para>
    ///
    /// <para>With no card left to pick, it is confirm-only again: offering
    /// nothing would leave the screen without a decision.</para>
    /// </summary>
    public static bool OffersMorePicks(string screen, int selected, int maxSelect, int remaining) =>
        selected <= 0 || (screen == CombatPileScreen && selected < maxSelect && remaining > 0);

    /// <summary>
    /// The options of a combat pile pick as the learning host offers them
    /// (CardSelectCmd.FromCombatPile, v0.114.0): the pile through the
    /// screen's filter, in pile order -- the draw pile by rarity, then card,
    /// so its real order never reaches the model.
    ///
    /// <para>The screen's own <c>_cards</c> cannot say this:
    /// NCombatPileCardSelectScreen.Create leaves it an empty array for good
    /// and fills the grid from the pile. Read as the options, it made the kit
    /// answer "submit 0 cards" to every such pick (Wah Ki, DFB G2).</para>
    /// </summary>
    public static List<T> PileOptions<T, TRarity>(
        IEnumerable<T> pile, Func<T, bool>? filter, bool drawPile, Func<T, TRarity> rarity)
    {
        IEnumerable<T> cards = filter == null ? pile : pile.Where(filter);
        return (drawPile ? cards.OrderBy(rarity).ThenBy(c => c) : cards).ToList();
    }

    /// <summary>
    /// Why <paramref name="options"/> cannot stand for a grid that offers
    /// <paramref name="shown"/>, or null when they can. A frame built from a
    /// list that misses what the player sees must not be sent.
    /// </summary>
    public static string? OptionsGap<T>(IReadOnlyList<T> options, IEnumerable<T> shown)
    {
        if (options.Count == 0)
        {
            return "the screen's card list is empty";
        }
        return shown.All(options.Contains) ? null : "a card on the grid is not in the screen's card list";
    }
}
