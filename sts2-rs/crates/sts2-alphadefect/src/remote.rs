//! The client of the batched GPU inference server (`gpu/infer_server.py`):
//! one frame per request over a Unix socket, answered with the same four
//! outputs the tract model gives ([`Output`]).
//!
//! The server batches the frames of many `run_eval` processes and runs them
//! through the v32260 PolicyValueNet on one GPU. The wire format is in the
//! server's docstring: the frame's header, tokens and candidates as
//! little-endian `i32` / `f32` (the privileged features are not sent: they
//! are zero, as for tract), and back the candidates' logits and future
//! readouts, the value and the combat head.
//!
//! The hello names the layout. `ADINFER1` is the frame alone; `ADINFER2` (a
//! checkpoint with `tactical_calc = 1`) takes the tactical extension block
//! after each frame, `f32[24]` then `f32[C x 16]`. The hosts that encode for
//! such a server must have the block on
//! ([`fool_alphadefect_adapter::obs::ObsState::set_tactical`],
//! [`Remote::tactical_calc`]); the replies are the same.
//!
//! [`Remote::connect_shared`] opens one connection for several worker threads
//! (`run_eval --concurrent N`): the requests they make at the same time go out
//! in one write, see [`mux`].
//!
//! There is no fallback: a lost server, a short read or a failed batch ends
//! the process (exit code 75) with the reason on stderr. Records written
//! before stay, and a restarted shard resumes past them.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use fool_alphadefect_adapter::obs::{self, Frame};

use crate::model::Output;

mod mux;

const MAGIC1: &[u8; 8] = b"ADINFER1";
const MAGIC2: &[u8; 8] = b"ADINFER2";
const ERR: u32 = u32::MAX;
/// The exit code of a process whose inference server failed (`EX_TEMPFAIL`).
pub const EXIT_SERVER_LOST: i32 = crate::model::EXIT_MODEL_LOST;

/// A connection to one inference server. Calls are serialized (one request
/// in flight per process, as the callers are), unless the connection is shared
/// ([`Self::connect_shared`]).
#[derive(Debug)]
pub struct Remote {
    socket: PathBuf,
    link: Link,
    /// The server said `ADINFER2`: requests carry the tactical block.
    tactical_calc: bool,
}

#[derive(Debug)]
enum Link {
    /// This client's own connection.
    Own(Mutex<UnixStream>),
    /// One worker's seat on a connection several threads share.
    Shared(mux::Seat),
}

impl Remote {
    /// Connect to the server at `socket` and check its frame layout.
    ///
    /// # Errors
    ///
    /// No server answers, or its hello names another layout.
    pub fn connect(socket: &Path) -> Result<Self, String> {
        let (s, tactical_calc) = Self::open(socket)?;
        Ok(Self {
            socket: socket.to_path_buf(),
            link: Link::Own(Mutex::new(s)),
            tactical_calc,
        })
    }

    /// One connection to the server at `socket` for `workers` threads: a client
    /// for each, whose concurrent requests are sent together ([`mux`]). A worker
    /// that has no more work drops its client, so that the others stop waiting
    /// for its requests.
    ///
    /// # Errors
    ///
    /// As [`Self::connect`].
    pub fn connect_shared(socket: &Path, workers: usize) -> Result<Vec<Self>, String> {
        let (s, tactical_calc) = Self::open(socket)?;
        Ok(mux::seats(s, workers)
            .into_iter()
            .map(|seat| Self {
                socket: socket.to_path_buf(),
                link: Link::Shared(seat),
                tactical_calc,
            })
            .collect())
    }

    /// The round trips of this connection and the frames they carried, when it
    /// is shared.
    #[must_use]
    pub fn shared_trips(&self) -> Option<(u64, u64)> {
        match &self.link {
            Link::Own(_) => None,
            Link::Shared(seat) => Some(seat.trips()),
        }
    }

    /// Connect and check the hello: the stream, and whether requests carry the
    /// tactical block.
    fn open(socket: &Path) -> Result<(UnixStream, bool), String> {
        let mut s = UnixStream::connect(socket)
            .map_err(|e| format!("inference server at {}: {e}", socket.display()))?;
        let mut magic = [0u8; 8];
        s.read_exact(&mut magic)
            .map_err(|e| format!("inference server at {}: no hello: {e}", socket.display()))?;
        let frame = [obs::HEADER_INTS, obs::TOK_FEATS, obs::CAND_FEATS];
        let (tactical_calc, want): (bool, Vec<usize>) = match &magic {
            MAGIC1 => (false, frame.to_vec()),
            MAGIC2 => (true, [&frame[..], &[obs::tac::GLOB, obs::tac::CAND]].concat()),
            _ => {
                return Err(format!(
                    "inference server at {} speaks another protocol: {:?}",
                    socket.display(),
                    String::from_utf8_lossy(&magic)
                ))
            }
        };
        let mut body = vec![0u8; 4 * want.len()];
        s.read_exact(&mut body)
            .map_err(|e| format!("inference server at {}: short hello: {e}", socket.display()))?;
        let dims: Vec<usize> = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b) as usize)
            .collect();
        if dims != want {
            return Err(format!(
                "inference server at {} speaks another layout: {:?} {dims:?}, want {want:?}",
                socket.display(),
                String::from_utf8_lossy(&magic)
            ));
        }
        Ok((s, tactical_calc))
    }

    /// The server takes the tactical extension block (`ADINFER2`): every
    /// frame it is given must carry it.
    #[must_use]
    pub fn tactical_calc(&self) -> bool {
        self.tactical_calc
    }

    /// The server's socket.
    #[must_use]
    pub fn socket(&self) -> &Path {
        &self.socket
    }

    /// One frame through the server. Any failure ends the process.
    #[must_use]
    pub fn eval(&self, f: &Frame) -> Output {
        match self.try_eval(f) {
            Ok(o) => o,
            Err(e) => {
                eprintln!(
                    "remote inference failed ({}): {e}; stopping (no fallback)",
                    self.socket.display()
                );
                std::process::exit(EXIT_SERVER_LOST)
            }
        }
    }

    /// The request bytes of `f`, and its candidate count. With
    /// `tactical_calc` the frame's block follows; a frame without one is
    /// refused (a zero block would be a different input, silently).
    fn encode(f: &Frame, tactical_calc: bool) -> Result<(Vec<u8>, usize), String> {
        let s = f.ti.len() / obs::TOK_INTS;
        let c = f.ci.len() / obs::CAND_INTS;
        if f.tf.len() != s * obs::TOK_FEATS || f.cf.len() != c * obs::CAND_FEATS {
            return Err(format!(
                "frame arrays: {} token ints, {} token features, {} candidate ints, {} candidate features",
                f.ti.len(),
                f.tf.len(),
                f.ci.len(),
                f.cf.len()
            ));
        }
        if tactical_calc && (f.xg.len() != obs::tac::GLOB || f.xc.len() != c * obs::tac::CAND) {
            return Err(format!(
                "tactical block: {} global values and {} candidate values for {c} candidates (the host's tactical switch is off?)",
                f.xg.len(),
                f.xc.len()
            ));
        }
        let ext = if tactical_calc { f.xg.len() + f.xc.len() } else { 0 };
        let mut req = Vec::with_capacity(
            4 * (2
                + obs::HEADER_INTS
                + s * (obs::TOK_INTS + obs::TOK_FEATS)
                + c * (obs::CAND_INTS + obs::CAND_FEATS)
                + ext),
        );
        let n = |x: usize| u32::try_from(x).map_err(|_| format!("frame size {x}"));
        req.extend_from_slice(&n(s)?.to_le_bytes());
        req.extend_from_slice(&n(c)?.to_le_bytes());
        for x in f.header.iter().chain(&f.ti) {
            req.extend_from_slice(&x.to_le_bytes());
        }
        for x in &f.tf {
            req.extend_from_slice(&x.to_le_bytes());
        }
        for x in &f.ci {
            req.extend_from_slice(&x.to_le_bytes());
        }
        for x in &f.cf {
            req.extend_from_slice(&x.to_le_bytes());
        }
        if tactical_calc {
            for x in f.xg.iter().chain(&f.xc) {
                req.extend_from_slice(&x.to_le_bytes());
            }
        }
        Ok((req, c))
    }

    fn try_eval(&self, f: &Frame) -> Result<Output, String> {
        Ok(self.try_eval_many(&[f])?.remove(0))
    }

    /// Several frames in one go: every request sent, then every answer read
    /// (the server answers one connection's requests in order, and batches
    /// them with the other clients').
    fn try_eval_many(&self, fs: &[&Frame]) -> Result<Vec<Output>, String> {
        let mut reqs = Vec::new();
        let mut cs = Vec::with_capacity(fs.len());
        for f in fs {
            let (r, c) = Self::encode(f, self.tactical_calc)?;
            reqs.extend_from_slice(&r);
            cs.push(c);
        }
        let stream = match &self.link {
            Link::Own(stream) => stream,
            Link::Shared(seat) => return seat.exchange(reqs, cs),
        };
        let mut st = stream
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.write_all(&reqs).map_err(|e| format!("send: {e}"))?;
        cs.into_iter().map(|c| Self::read_one(&mut *st, c)).collect()
    }

    /// [`Self::eval`] for several frames.
    #[must_use]
    pub fn eval_many(&self, fs: &[&Frame]) -> Vec<Output> {
        match self.try_eval_many(fs) {
            Ok(o) => o,
            Err(e) => {
                eprintln!(
                    "remote inference failed ({}): {e}; stopping (no fallback)",
                    self.socket.display()
                );
                std::process::exit(EXIT_SERVER_LOST)
            }
        }
    }
    /// One response, for a frame of `c` candidates.
    fn read_one(st: &mut impl Read, c: usize) -> Result<Output, String> {
        let mut head = [0u8; 16];
        st.read_exact(&mut head[..4])
            .map_err(|e| format!("receive: {e}"))?;
        let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let rc = word(&head[..4]);
        if rc == ERR {
            st.read_exact(&mut head[4..8])
                .map_err(|e| format!("receive: {e}"))?;
            let mut msg = vec![0u8; word(&head[4..8]) as usize];
            st.read_exact(&mut msg)
                .map_err(|e| format!("receive: {e}"))?;
            return Err(format!("server: {}", String::from_utf8_lossy(&msg)));
        }
        if rc as usize != c {
            return Err(format!("{rc} outputs for {c} candidates"));
        }
        st.read_exact(&mut head[4..])
            .map_err(|e| format!("receive: {e}"))?;
        let mut body = vec![0u8; 4 * 6 * c];
        st.read_exact(&mut body)
            .map_err(|e| format!("receive: {e}"))?;
        let fl = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let floats: Vec<f32> = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let (logits, fh) = floats.split_at(c);
        Ok(Output {
            logits: logits.to_vec(),
            value: fl(&head[4..8]),
            aux: [fl(&head[8..12]), fl(&head[12..16])],
            fh: fh.as_chunks::<5>().0.to_vec(),
            surv: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Model;
    use std::os::unix::net::UnixListener;

    /// A one-request server: checks the request's layout and answers with
    /// values derived from it.
    #[test]
    fn round_trip_through_a_stub_server() {
        let dir = std::env::temp_dir().join(format!("adinfer-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("s.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut hello = MAGIC1.to_vec();
            for d in [obs::HEADER_INTS, obs::TOK_FEATS, obs::CAND_FEATS] {
                hello.extend_from_slice(&(d as u32).to_le_bytes());
            }
            s.write_all(&hello).unwrap();
            let mut sc = [0u8; 8];
            s.read_exact(&mut sc).unwrap();
            let n = u32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]) as usize;
            let c = u32::from_le_bytes([sc[4], sc[5], sc[6], sc[7]]) as usize;
            let mut body = vec![0u8; 4 * (obs::HEADER_INTS + n * 27 + c * 19)];
            s.read_exact(&mut body).unwrap();
            // header[0], then the first token int.
            let h0 = i32::from_le_bytes([body[0], body[1], body[2], body[3]]);
            let o = 4 * obs::HEADER_INTS;
            let t0 = i32::from_le_bytes([body[o], body[o + 1], body[o + 2], body[o + 3]]);
            let mut out = Vec::new();
            out.extend_from_slice(&(c as u32).to_le_bytes());
            for x in [h0 as f32, t0 as f32, -1.0f32] {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for i in 0..c {
                out.extend_from_slice(&(i as f32 * 2.0).to_le_bytes());
            }
            for i in 0..c * 5 {
                out.extend_from_slice(&(i as f32).to_le_bytes());
            }
            s.write_all(&out).unwrap();
            (n, c)
        });
        let model =
            Model::open(&format!("remote:{}", sock.display()), Path::new("unused")).unwrap();
        let mut f = Frame::default();
        f.header[0] = 27;
        f.ti = vec![7; 2 * obs::TOK_INTS];
        f.tf = vec![0.5; 2 * obs::TOK_FEATS];
        f.ci = vec![1; 3 * obs::CAND_INTS];
        f.cf = vec![0.25; 3 * obs::CAND_FEATS];
        let out = model.eval(&f).unwrap();
        assert_eq!(server.join().unwrap(), (2, 3));
        assert_eq!(out.logits, vec![0.0, 2.0, 4.0]);
        assert_eq!(out.argmax(), 2);
        assert_eq!(out.value, 27.0);
        assert_eq!(out.aux, [7.0, -1.0]);
        assert_eq!(out.fh[2], [10.0, 11.0, 12.0, 13.0, 14.0]);
        assert_eq!(model.calls(), 1);
        assert!(model.backend().starts_with("remote:"));
        assert!(!model.tactical_calc());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A server that sends `hello` and then holds the connection open.
    fn hello_server(name: &str, hello: Vec<u8>) -> (PathBuf, std::thread::JoinHandle<UnixStream>) {
        let dir = std::env::temp_dir().join(format!("adinfer-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("s.sock");
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            s.write_all(&hello).unwrap();
            s
        });
        (sock, server)
    }

    fn hello_of(magic: &[u8], dims: &[u32]) -> Vec<u8> {
        let mut h = magic.to_vec();
        for d in dims {
            h.extend_from_slice(&d.to_le_bytes());
        }
        h
    }

    /// `ADINFER2`: the frame's block follows the `ADINFER1` bytes, which are
    /// the same as without it; a frame without a block is refused.
    #[test]
    fn adinfer2_appends_the_tactical_block() {
        let mut f = Frame::default();
        f.header[0] = 27;
        f.ti = vec![7; 2 * obs::TOK_INTS];
        f.tf = vec![0.5; 2 * obs::TOK_FEATS];
        f.ci = vec![1; 3 * obs::CAND_INTS];
        f.cf = vec![0.25; 3 * obs::CAND_FEATS];
        let (plain, _) = Remote::encode(&f, false).unwrap();
        assert!(Remote::encode(&f, true).is_err(), "no block");
        f.xg = (0..obs::tac::GLOB).map(|i| i as f32).collect();
        f.xc = (0..3 * obs::tac::CAND).map(|i| 100.0 + i as f32).collect();
        assert_eq!(Remote::encode(&f, false).unwrap().0, plain, "ADINFER1 ignores the block");
        let (req, c) = Remote::encode(&f, true).unwrap();
        assert_eq!(c, 3);
        assert_eq!(&req[..plain.len()], &plain[..]);
        let tail: Vec<f32> = req[plain.len()..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(tail, [f.xg.clone(), f.xc.clone()].concat());
        assert_eq!(req.len() - plain.len(), 96 + 64 * 3);
        f.xc.pop();
        assert!(Remote::encode(&f, true).is_err(), "a short candidate block");
    }

    /// The hello, from the literal bytes of `sts2eval/adinfer.py`.
    #[test]
    fn hellos_of_both_protocols_and_refused_ones() {
        let (sock, server) = hello_server("h2", hello_of(b"ADINFER2", &[34, 22, 14, 24, 16]));
        let r = Remote::connect(&sock).unwrap();
        assert!(r.tactical_calc());
        drop(server.join().unwrap());
        for (name, hello) in [
            ("w2", hello_of(b"ADINFER2", &[34, 22, 14, 24, 15])),
            ("w1", hello_of(b"ADINFER1", &[34, 22, 15])),
            ("m", hello_of(b"ADINFER3", &[34, 22, 14])),
        ] {
            let (sock, server) = hello_server(name, hello);
            assert!(Remote::connect(&sock).is_err(), "{name}");
            drop(server.join().unwrap());
        }
    }

    #[test]
    fn no_server_and_bad_specs_are_errors() {
        let missing = std::env::temp_dir().join("adinfer-test-no-such.sock");
        assert!(Model::open(&format!("remote:{}", missing.display()), Path::new("x")).is_err());
        assert!(Model::open("remote:", Path::new("x")).is_err());
        assert!(Model::open("cuda", Path::new("x")).is_err());
    }
}
