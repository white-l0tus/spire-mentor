//! Code points of the `uint32` columns that appendix B leaves unnamed.
//! 0 always means "unknown". The values are part of the format.

macro_rules! codes {
    ($(#[$meta:meta])* $name:ident { $($variant:ident = $value:literal),* $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u32)]
        pub enum $name {
            $($variant = $value),*
        }

        impl $name {
            pub fn from_code(code: u32) -> Option<Self> {
                match code {
                    $($value => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }

        impl From<$name> for u32 {
            fn from(v: $name) -> u32 {
                v as u32
            }
        }
    };
}

codes!(
    /// `RunCore::seed_class`.
    SeedClass { Unset = 0, Eval = 1, Train = 2, Scout = 3, Parity = 4, Label = 5, Live = 6 }
);

codes!(
    /// `RunCore::enc_room`.
    EncRoom { Unknown = 0, Monster = 1, Elite = 2, Boss = 3, Event = 4 }
);

codes!(
    /// `RunCore::enc_outcome`.
    EncOutcome { Unknown = 0, Win = 1, Death = 2, StallLoss = 3, Incomplete = 4 }
);

codes!(
    /// `RunCore::map_room`: the map marker of the chosen node. `Mystery` is
    /// the "?" marker.
    MapRoom {
        Unknown = 0,
        Monster = 1,
        Elite = 2,
        Rest = 3,
        Shop = 4,
        Treasure = 5,
        Mystery = 6,
        Boss = 7,
        Ancient = 8,
    }
);

/// Bits of `RunCore::flags`.
pub mod flags {
    pub const HARD_CASE: u32 = 1 << 0;
    pub const HC_FALLBACK: u32 = 1 << 1;
    pub const NO_TAPE: u32 = 1 << 2;
    pub const EVAL_SEED: u32 = 1 << 3;
    pub const TAINTED: u32 = 1 << 4;
}
