//! Where a [`crate::PendingChoice`] came from (refactoring plan §3.5.4,
//! pattern H).
//!
//! The C# host records one `SelectInfo` per card selection
//! (`Sts2Headless/AgentCardSelector.cs`, filled by `HeadlessFixes.SetCancelable`
//! from the `CardSelectCmd` call): the prompt of the command's
//! `CardSelectorPrefs` (`PromptTable`, `PromptKey`), the command's method name
//! (`Method`) and its `source` argument (`Source`). The observation reads them
//! in `Engine/Obs/Events.cs` `AddSelectPrompt`. [`ChoiceOrigin`] carries the
//! same three facts on every [`crate::PendingChoice`]; every site that opens a
//! choice states them, so the encoder no longer reconstructs them from the
//! play stack and the choice kind.
//!
//! The struct is deliberately not `Default`: a choice without a stated origin
//! does not compile. It is excluded from the state hashes (an origin is a
//! function of the path that opened the choice, and the transposition tables
//! and recorded hashes predate it) and from the wire dict.

use crate::cards::CardId;
use crate::potions::PotionKind;
use crate::{PowerKind, RelicKind};

/// The model a selection names: the C# `SelectInfo.Source`, or the owner of
/// the command's own `<entry>.selectionScreenPrompt` when the prompt is
/// [`PromptKey::Own`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OriginModel {
    /// The command takes no `source` argument and its prompt names no model
    /// (`FromChooseACardScreen`, a `FromCombatPile`/`FromDeck*` call with a
    /// generic prompt). The C# host then shows the potion being used, if any
    /// (`AgentCardSelector.UsingPotion`).
    Unsourced,
    /// A card (the instance's catalog id).
    Card(CardId),
    /// A power on the player.
    Power(PowerKind),
    /// A relic the player owns.
    Relic(RelicKind),
    /// A potion being used.
    Potion(PotionKind),
    /// A choice whose C# source could not be stated: built outside the engine
    /// without one (a mirror injection with no carried origin, a unit fixture),
    /// or opened by an engine path no decompiled C# version has (the pre-0.113
    /// Well-Laid Plans retain select). Encoded as no model.
    Legacy,
}

/// The `CardSelectCmd` method that opened the selection (C#
/// `SelectInfo.Method`): where the cards come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SelectMode {
    FromHand,
    FromHandForDiscard,
    /// Takes no `CardSelectorPrefs`, so the host records no `SelectInfo` at all.
    FromHandForUpgrade,
    FromCombatPile,
    FromSimpleGrid,
    FromSimpleGridForRewards,
    FromChooseACardScreen,
    FromChooseABundleScreen,
    FromDeckForUpgrade,
    FromDeckForTransformation,
    FromDeckForEnchantment,
    FromDeckForRemoval,
    FromDeckGeneric,
}

/// The prompt of the command's `CardSelectorPrefs` (C# `SelectInfo.PromptTable`
/// and `PromptKey`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PromptKey {
    /// No prompt (`FromChooseACardScreen`, `FromHandForUpgrade`).
    None,
    /// `card_selection.TO_TRANSFORM` (`CardSelectorPrefs.TransformSelectionPrompt`).
    ToTransform,
    /// `card_selection.TO_EXHAUST`.
    ToExhaust,
    /// `card_selection.TO_REMOVE`.
    ToRemove,
    /// `card_selection.TO_ENCHANT`.
    ToEnchant,
    /// `card_selection.TO_DISCARD`.
    ToDiscard,
    /// `card_selection.TO_UPGRADE`.
    ToUpgrade,
    /// The origin model's own `<entry>.selectionScreenPrompt`
    /// (`base.SelectionScreenPrompt`).
    Own,
    /// Any other prompt (an event page's `selectionScreenPrompt`).
    Other,
}

impl PromptKey {
    /// Index of a `card_selection` generic prompt in the C# observation's
    /// `GenericPrompts` (`TO_TRANSFORM`, `TO_EXHAUST`, `TO_REMOVE`,
    /// `TO_ENCHANT`, `TO_DISCARD`, `TO_UPGRADE`).
    #[must_use]
    pub const fn generic_index(self) -> Option<usize> {
        match self {
            Self::ToTransform => Some(0),
            Self::ToExhaust => Some(1),
            Self::ToRemove => Some(2),
            Self::ToEnchant => Some(3),
            Self::ToDiscard => Some(4),
            Self::ToUpgrade => Some(5),
            Self::None | Self::Own | Self::Other => None,
        }
    }
}

/// What opened a [`crate::PendingChoice`]: the C# host's `SelectInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChoiceOrigin {
    pub model: OriginModel,
    pub mode: SelectMode,
    pub prompt: PromptKey,
}

impl ChoiceOrigin {
    /// A choice built outside the engine with no stated origin (see
    /// [`OriginModel::Legacy`]).
    pub const LEGACY: Self = Self::new(
        OriginModel::Legacy,
        SelectMode::FromSimpleGrid,
        PromptKey::None,
    );

    #[must_use]
    pub const fn new(model: OriginModel, mode: SelectMode, prompt: PromptKey) -> Self {
        Self {
            model,
            mode,
            prompt,
        }
    }

    #[must_use]
    pub const fn card(id: CardId, mode: SelectMode, prompt: PromptKey) -> Self {
        Self::new(OriginModel::Card(id), mode, prompt)
    }

    #[must_use]
    pub const fn power(kind: PowerKind, mode: SelectMode, prompt: PromptKey) -> Self {
        Self::new(OriginModel::Power(kind), mode, prompt)
    }

    #[must_use]
    pub const fn relic(kind: RelicKind, mode: SelectMode, prompt: PromptKey) -> Self {
        Self::new(OriginModel::Relic(kind), mode, prompt)
    }

    #[must_use]
    pub const fn potion(kind: PotionKind, mode: SelectMode, prompt: PromptKey) -> Self {
        Self::new(OriginModel::Potion(kind), mode, prompt)
    }

    #[must_use]
    pub const fn unsourced(mode: SelectMode, prompt: PromptKey) -> Self {
        Self::new(OriginModel::Unsourced, mode, prompt)
    }

    /// `FromChooseACardScreen`: no source, no prompt (`GameShim.ChooseACardMinSelect`).
    pub const CHOOSE_A_CARD: Self =
        Self::unsourced(SelectMode::FromChooseACardScreen, PromptKey::None);

    /// Whether the C# host records a `SelectInfo` for this selection: only
    /// commands taking `CardSelectorPrefs` do (`HeadlessFixes.SetCancelable`),
    /// which leaves out `FromHandForUpgrade`.
    #[must_use]
    pub const fn records_select_info(self) -> bool {
        !matches!(self.mode, SelectMode::FromHandForUpgrade)
    }
}
