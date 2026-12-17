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
//! checkpoint with `tactical_calc`) takes the tactical extension block
//! after each frame, `f32[24]` then `f32[C x 16]` (`f32[C x 19]` in version 3,
//! as the hello's last size says). The hosts that encode for
//! such a server must have the block on
//! ([`fool_alphadefect_adapter::obs::ObsState::set_tactical`],
//! [`Remote::tactical`]); the replies are the same.
//!
//! The block's schema version is not in the layout. A server of another
//! version than 1 adds `TACV` and the version (`u32`) to its hello, in the same
//! write; one that adds nothing is taken for version 1. Version 3 is followed by
//! the node cap of its turn search (`u32`), which the hosts encode with.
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

use crate::model::{Output, Tactical};

mod mux;

const MAGIC1: &[u8; 8] = b"ADINFER1";
const MAGIC2: &[u8; 8] = b"ADINFER2";
/// Ahead of the block's schema version, after an `ADINFER2` hello.
const MAGIC_VER: &[u8; 4] = b"TACV";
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
    tactical: Tactical,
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
        let (s, tactical) = Self::open(socket)?;
        Ok(Self {
            socket: socket.to_path_buf(),
            link: Link::Own(Mutex::new(s)),
            tactical,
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
        let (s, tactical) = Self::open(socket)?;
        Ok(mux::seats(s, workers)
            .into_iter()
            .map(|seat| Self {
                socket: socket.to_path_buf(),
                link: Link::Shared(seat),
                tactical,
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

    /// Connect and check the hello: the stream, and the tactical block that
    /// requests carry.
    fn open(socket: &Path) -> Result<(UnixStream, Tactical), String> {
        let mut s = UnixStream::connect(socket)
            .map_err(|e| format!("inference server at {}: {e}", socket.display()))?;
        let mut magic = [0u8; 8];
        s.read_exact(&mut magic)
            .map_err(|e| format!("inference server at {}: no hello: {e}", socket.display()))?;
        let frame = [obs::HEADER_INTS, obs::TOK_FEATS, obs::CAND_FEATS];
        // The tactical block's candidate width depends on the version named after it.
        let (tactical_calc, want): (bool, Vec<usize>) = match &magic {
            MAGIC1 => (false, frame.to_vec()),
            MAGIC2 => (true, [&frame[..], &[obs::tac::GLOB]].concat()),
            _ => {
                return Err(format!(
                    "inference server at {} speaks another protocol: {:?}",
                    socket.display(),
                    String::from_utf8_lossy(&magic)
                ))
            }
        };
        let mut body = vec![0u8; 4 * (want.len() + usize::from(tactical_calc))];
        s.read_exact(&mut body)
            .map_err(|e| format!("inference server at {}: short hello: {e}", socket.display()))?;
        let dims: Vec<usize> = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b) as usize)
            .collect();
        let layout = |want: &[usize]| {
            Err(format!(
                "inference server at {} speaks another layout: {:?} {dims:?}, want {want:?}",
                socket.display(),
                String::from_utf8_lossy(&magic)
            ))
        };
        if !dims.starts_with(&want) {
            return layout(&want);
        }
        let tactical = if tactical_calc {
            Self::stated_version(&mut s)
                .map_err(|e| format!("inference server at {}: {e}", socket.display()))?
        } else {
            Tactical::unstated(false)
        };
        let cand = obs::tac::cand_width(tactical.ver);
        if tactical_calc && dims.last() != Some(&cand) {
            return layout(&[&want[..], &[cand]].concat());
        }
        Ok((s, tactical))
    }

    /// The schema version after an `ADINFER2` hello, if the server names one.
    /// It writes its whole hello at once, and nothing more before a request:
    /// what is not there by now is not coming.
    fn stated_version(s: &mut UnixStream) -> Result<Tactical, String> {
        let mut ext = [0u8; 12];
        s.set_nonblocking(true).map_err(|e| e.to_string())?;
        let first = s.read(&mut ext);
        s.set_nonblocking(false).map_err(|e| e.to_string())?;
        let n = match first {
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                return Ok(Tactical::unstated(true))
            }
            Ok(0) => return Err("closed after its hello".into()),
            n => n.map_err(|e| format!("hello: {e}"))?,
        };
        let words = ext[..n].as_chunks::<4>();
        match *words.0 {
            [m, ver, ref cap @ ..] if m == *MAGIC_VER && words.1.is_empty() => {
                let t = Tactical::stated(u32::from_le_bytes(ver))?;
                match (t.ver >= obs::tac::TAC_VER_TURN, cap) {
                    (false, []) => Ok(t),
                    (true, [cap]) => t.capped(u32::from_le_bytes(*cap).into()),
                    _ => Err(format!("version {} and {} words after it", t.ver, cap.len())),
                }
            }
            _ => Err(format!("bytes after the hello: {:?}", &ext[..n])),
        }
    }

    /// The tactical extension block the server takes (`ADINFER2`): every
    /// frame it is given must carry it.
    #[must_use]
    pub fn tactical(&self) -> Tactical {
        self.tactical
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
    /// tactical block version `ver` (not 0) the frame's block follows; a frame
    /// without one of that version is refused (a zero block would be a
    /// different input, silently).
    fn encode(f: &Frame, ver: u32) -> Result<(Vec<u8>, usize), String> {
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
        if ver != 0 {
            let _checked = crate::model::tactical_rows(f, ver)?;
        }
        let ext = if ver != 0 { f.xg.len() + f.xc.len() } else { 0 };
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
        if ver != 0 {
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
            let (r, c) = Self::encode(f, self.tactical.ver)?;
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
        let (plain, _) = Remote::encode(&f, 0).unwrap();
        assert!(Remote::encode(&f, 1).is_err(), "no block");
        f.xg = (0..obs::tac::GLOB).map(|i| i as f32).collect();
        f.xc = (0..3 * obs::tac::CAND).map(|i| 100.0 + i as f32).collect();
        assert_eq!(Remote::encode(&f, 0).unwrap().0, plain, "ADINFER1 ignores the block");
        let (req, c) = Remote::encode(&f, 1).unwrap();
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
        assert!(Remote::encode(&f, 1).is_err(), "a short candidate block");
        f.xc = (0..3 * obs::tac::CAND_TURN).map(|i| 100.0 + i as f32).collect();
        assert!(Remote::encode(&f, 2).is_err(), "version 3's rows for version 2");
        let (req, _) = Remote::encode(&f, 3).unwrap();
        assert_eq!((&req[..plain.len()], req.len() - plain.len()), (&plain[..], 96 + 76 * 3));
        assert_eq!(&req[req.len() - 4..], &156f32.to_le_bytes());
    }

    /// The hello, from the literal bytes of `sts2eval/adinfer.py`.
    #[test]
    fn hellos_of_both_protocols_and_refused_ones() {
        let (sock, server) = hello_server("h2", hello_of(b"ADINFER2", &[34, 22, 14, 24, 16]));
        let r = Remote::connect(&sock).unwrap();
        assert_eq!(r.tactical(), Tactical::unstated(true));
        drop(server.join().unwrap());
        let tacv = |v: u32| {
            let mut h = hello_of(b"ADINFER2", &[34, 22, 14, 24, 16]);
            h.extend_from_slice(&hello_of(b"TACV", &[v]));
            h
        };
        for (name, hello) in [
            ("v3", tacv(3)),
            ("v4", tacv(4)),
            ("v3w", hello_of(b"ADINFER2", &[34, 22, 14, 24, 19])),
            ("v3c", [hello_of(b"ADINFER2", &[34, 22, 14, 24, 19]), hello_of(b"TACV", &[3])].concat()),
            ("v30", [hello_of(b"ADINFER2", &[34, 22, 14, 24, 19]), hello_of(b"TACV", &[3, 0])].concat()),
            ("v2c", [hello_of(b"ADINFER2", &[34, 22, 14, 24, 16]), hello_of(b"TACV", &[2, 256])].concat()),
            ("v2w", [hello_of(b"ADINFER2", &[34, 22, 14, 24, 19]), hello_of(b"TACV", &[2])].concat()),
            ("vx", tacv(1)[..34].to_vec()),
            ("vm", hello_of(b"ADINFER2", &[34, 22, 14, 24, 16, 0, 2])),
            ("w2", hello_of(b"ADINFER2", &[34, 22, 14, 24, 15])),
            ("w1", hello_of(b"ADINFER1", &[34, 22, 15])),
            ("m", hello_of(b"ADINFER3", &[34, 22, 14])),
        ] {
            let (sock, server) = hello_server(name, hello);
            assert!(Remote::connect(&sock).is_err(), "{name}");
            drop(server.join().unwrap());
        }
    }

    /// A server that names its block's version, and the connection after it:
    /// the replies start where the hello ends, on a blocking stream.
    #[test]
    fn a_server_names_its_tactical_version() {
        for (ver, width, cap) in [(1, 16, None), (2, 16, None), (3, 19, Some(256))] {
            let mut hello = hello_of(b"ADINFER2", &[34, 22, 14, 24, width]);
            hello.extend(hello_of(b"TACV", &[ver]));
            if let Some(cap) = cap {
                hello.extend(u32::to_le_bytes(cap));
            }
            let width = width as usize;
            let (sock, server) = hello_server(&format!("tacv{ver}"), hello);
            let mut model =
                Model::open(&format!("remote:{}", sock.display()), Path::new("x")).unwrap();
            let cap = cap.map(|c| c as usize);
            assert_eq!(model.tactical(), Tactical { ver, stated: true, cap });
            assert!(model.ask_tactical(ver % 3 + 1).is_err(), "it states another");
            model.ask_tactical(ver).unwrap();
            let mut s = server.join().unwrap();
            s.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            let answer = std::thread::spawn(move || {
                let mut req = vec![0u8; 4 * (2 + obs::HEADER_INTS + 19 + 24 + width)];
                s.read_exact(&mut req).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(50));
                let mut out = 1u32.to_le_bytes().to_vec();
                for x in [0.5f32, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                s.write_all(&out).unwrap();
            });
            let f = Frame {
                ci: vec![1; obs::CAND_INTS],
                cf: vec![0.0; obs::CAND_FEATS],
                xg: vec![0.0; obs::tac::GLOB],
                xc: vec![0.0; width],
                ..Frame::default()
            };
            let o = model.eval(&f).unwrap();
            assert_eq!((o.value, &o.logits[..]), (0.5, &[3.0][..]));
            answer.join().unwrap();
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
