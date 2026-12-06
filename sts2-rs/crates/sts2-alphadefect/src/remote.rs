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
//! There is no fallback: a lost server, a short read or a failed batch ends
//! the process (exit code 75) with the reason on stderr. Records written
//! before stay, and a restarted shard resumes past them.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use fool_alphadefect_adapter::obs::{self, Frame};

use crate::model::Output;

const MAGIC: &[u8; 8] = b"ADINFER1";
const ERR: u32 = u32::MAX;
/// The exit code of a process whose inference server failed (`EX_TEMPFAIL`).
pub const EXIT_SERVER_LOST: i32 = 75;

/// A connection to one inference server. Calls are serialized (one request
/// in flight per process, as the callers are).
#[derive(Debug)]
pub struct Remote {
    socket: PathBuf,
    stream: Mutex<UnixStream>,
}

impl Remote {
    /// Connect to the server at `socket` and check its frame layout.
    ///
    /// # Errors
    ///
    /// No server answers, or its hello names another layout.
    pub fn connect(socket: &Path) -> Result<Self, String> {
        let mut s = UnixStream::connect(socket)
            .map_err(|e| format!("inference server at {}: {e}", socket.display()))?;
        let mut hello = [0u8; 20];
        s.read_exact(&mut hello)
            .map_err(|e| format!("inference server at {}: no hello: {e}", socket.display()))?;
        let dims: Vec<u32> = hello[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let want = [obs::HEADER_INTS, obs::TOK_FEATS, obs::CAND_FEATS].map(|x| x as u32);
        if &hello[..8] != MAGIC || dims != want {
            return Err(format!(
                "inference server at {} speaks another layout: {:?} {dims:?}, want {want:?}",
                socket.display(),
                String::from_utf8_lossy(&hello[..8])
            ));
        }
        Ok(Self {
            socket: socket.to_path_buf(),
            stream: Mutex::new(s),
        })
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

    /// The request bytes of `f`, and its candidate count.
    fn encode(f: &Frame) -> Result<(Vec<u8>, usize), String> {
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
        let mut req = Vec::with_capacity(
            4 * (2
                + obs::HEADER_INTS
                + s * (obs::TOK_INTS + obs::TOK_FEATS)
                + c * (obs::CAND_INTS + obs::CAND_FEATS)),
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
            let (r, c) = Self::encode(f)?;
            reqs.extend_from_slice(&r);
            cs.push(c);
        }
        let mut st = self
            .stream
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.write_all(&reqs).map_err(|e| format!("send: {e}"))?;
        cs.into_iter().map(|c| Self::read_one(&mut st, c)).collect()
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
    fn read_one(st: &mut UnixStream, c: usize) -> Result<Output, String> {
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
            let mut hello = MAGIC.to_vec();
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
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn no_server_and_bad_specs_are_errors() {
        let missing = std::env::temp_dir().join("adinfer-test-no-such.sock");
        assert!(Model::open(&format!("remote:{}", missing.display()), Path::new("x")).is_err());
        assert!(Model::open("remote:", Path::new("x")).is_err());
        assert!(Model::open("cuda", Path::new("x")).is_err());
    }
}
