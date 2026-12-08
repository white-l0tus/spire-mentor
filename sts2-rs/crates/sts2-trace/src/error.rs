/// Errors of the S2T codec.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("i/o: {0}")]
    Io(#[from] std::io::Error),
    /// The file does not start with a valid S2T `FileHead`.
    #[error("not an S2T segment: {0}")]
    NotSegment(String),
    /// The bytes on disk are damaged or inconsistent. `offset` is the file
    /// offset of the frame in which the damage was found.
    #[error("corrupt segment at byte {offset}: {reason}")]
    Corrupt { offset: u64, reason: String },
    /// A record is malformed, or the caller asked to write something the
    /// format does not allow.
    #[error("invalid record: {0}")]
    Invalid(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    pub(crate) fn invalid(reason: impl Into<String>) -> Self {
        Self::Invalid(reason.into())
    }

    pub(crate) fn corrupt(offset: u64, reason: impl Into<String>) -> Self {
        Self::Corrupt {
            offset,
            reason: reason.into(),
        }
    }
}
