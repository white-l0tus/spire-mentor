//! One server connection shared by several worker threads.
//!
//! Each worker holds a [`Seat`] and makes one synchronous call at a time. The
//! connection carries one batch of calls at a time: while it is at the server,
//! new calls wait, and the next batch goes out in one write when every worker
//! is waiting, when the calls hold [`MAX_FRAMES`] frames, or [`DEADLINE`] after
//! the first call could have gone. One of the waiting workers sends the batch
//! and reads the replies for the rest, so there is no extra thread.
//!
//! A second batch is not sent behind the first on purpose: the workers would
//! fall into groups that keep taking turns, each a small batch. Waiting for the
//! replies brings them back together.
//!
//! Dropping a seat takes its worker out of the count the batches wait for.

use std::collections::{HashMap, VecDeque};
use std::io::{BufReader, Write};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use super::Remote;
use crate::model::Output;

/// The longest a call waits for the other workers' calls once the connection
/// is free.
const DEADLINE: Duration = Duration::from_micros(500);
/// The frames of one write, unless a single call has more. No reply is read
/// until the write is done, so the replies of one batch must fit the socket's
/// buffer (about 1 KB each, of 212 KB).
const MAX_FRAMES: usize = 64;

/// One worker's call, encoded: its requests and each frame's candidate count.
#[derive(Debug)]
struct Call {
    id: u64,
    bytes: Vec<u8>,
    cands: Vec<usize>,
}

#[derive(Debug)]
struct State {
    /// The seats not dropped yet.
    workers: usize,
    /// The calls not sent yet.
    pending: VecDeque<Call>,
    /// The answers not picked up yet, by call.
    done: HashMap<u64, Vec<Output>>,
    next_id: u64,
    /// A batch is at the server; its sender has the connection.
    busy: bool,
    /// Since when a call could have gone: the first waiting call's start, or
    /// the last batch's end if that is later.
    since: Instant,
    /// Batches and frames sent.
    trips: u64,
    frames: u64,
}

impl State {
    /// Whether the waiting calls go out now (the connection is free).
    fn due(&self) -> bool {
        self.pending.len() >= self.workers
            || self.since.elapsed() >= DEADLINE
            || self.pending.iter().map(|c| c.cands.len()).sum::<usize>() >= MAX_FRAMES
    }

    /// The next batch: the oldest calls, whole, up to [`MAX_FRAMES`] frames.
    fn take_batch(&mut self) -> Vec<Call> {
        let mut batch: Vec<Call> = Vec::new();
        let mut frames = 0;
        while let Some(c) = self.pending.front() {
            if !batch.is_empty() && frames + c.cands.len() > MAX_FRAMES {
                break;
            }
            frames += c.cands.len();
            batch.extend(self.pending.pop_front());
        }
        self.trips += 1;
        self.frames += frames as u64;
        batch
    }
}

#[derive(Debug)]
struct Mux {
    state: Mutex<State>,
    wake: Condvar,
    /// Held by the worker that set [`State::busy`].
    stream: Mutex<BufReader<UnixStream>>,
}

/// A worker's place on a shared connection.
#[derive(Debug)]
pub(super) struct Seat(Arc<Mux>);

/// `workers` seats on the connection `stream`, whose hello has been read.
pub(super) fn seats(stream: UnixStream, workers: usize) -> Vec<Seat> {
    let mux = Arc::new(Mux {
        state: Mutex::new(State {
            workers,
            pending: VecDeque::new(),
            // Keyed by call id; holds at most one entry per worker.
            #[allow(clippy::disallowed_methods)]
            done: HashMap::new(),
            next_id: 0,
            busy: false,
            since: Instant::now(),
            trips: 0,
            frames: 0,
        }),
        wake: Condvar::new(),
        stream: Mutex::new(BufReader::new(stream)),
    });
    (0..workers).map(|_| Seat(Arc::clone(&mux))).collect()
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Mux {
    /// One round trip: every request of `batch` in one write, then the replies,
    /// which the server gives in the requests' order.
    fn round_trip(&self, batch: Vec<Call>) -> Result<Vec<(u64, Vec<Output>)>, String> {
        let mut stream = lock(&self.stream);
        let bytes: Vec<&[u8]> = batch.iter().map(|c| c.bytes.as_slice()).collect();
        stream
            .get_mut()
            .write_all(&bytes.concat())
            .map_err(|e| format!("send: {e}"))?;
        batch
            .into_iter()
            .map(|call| {
                let outs: Result<Vec<_>, _> = call
                    .cands
                    .into_iter()
                    .map(|c| Remote::read_one(&mut *stream, c))
                    .collect();
                Ok((call.id, outs?))
            })
            .collect()
    }
}

impl Seat {
    /// One call: `bytes` holds the requests of `cands.len()` frames, with
    /// `cands[i]` candidates in frame `i`. Blocks until they are answered.
    ///
    /// An error is the connection's: the other workers' calls stay
    /// unanswered, and the caller ends the process.
    pub(super) fn exchange(&self, bytes: Vec<u8>, cands: Vec<usize>) -> Result<Vec<Output>, String> {
        if cands.is_empty() {
            return Ok(Vec::new());
        }
        let mux = &*self.0;
        let mut st = lock(&mux.state);
        let id = st.next_id;
        st.next_id += 1;
        if st.pending.is_empty() {
            st.since = Instant::now();
        }
        st.pending.push_back(Call { id, bytes, cands });
        loop {
            if let Some(out) = st.done.remove(&id) {
                return Ok(out);
            }
            if st.busy {
                st = mux.wake.wait(st).unwrap_or_else(PoisonError::into_inner);
            } else if st.due() {
                let batch = st.take_batch();
                st.busy = true;
                drop(st);
                let answers = mux.round_trip(batch)?;
                st = lock(&mux.state);
                st.busy = false;
                st.since = Instant::now();
                st.done.extend(answers);
                mux.wake.notify_all();
            } else {
                let left = DEADLINE.saturating_sub(st.since.elapsed());
                st = mux
                    .wake
                    .wait_timeout(st, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
    }

    /// The batches sent over the connection so far, and their frames.
    pub(super) fn trips(&self) -> (u64, u64) {
        let st = lock(&self.0.state);
        (st.trips, st.frames)
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        lock(&self.0.state).workers -= 1;
        // The calls waiting may be all that is left to wait for.
        self.0.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    /// Answers every frame of the connection with values derived from its
    /// first header word, one frame at a time, in order; returns the count. A
    /// "frame" here is `[C, tag]`, as the mux does not read the requests.
    fn echo(mut s: UnixStream) -> std::thread::JoinHandle<usize> {
        std::thread::spawn(move || {
            let mut n = 0;
            let mut req = [0u8; 8];
            while s.read_exact(&mut req).is_ok() {
                let word = |i: usize| u32::from_le_bytes(req[i..i + 4].try_into().unwrap());
                let (c, tag) = (word(0), word(4));
                let mut out = c.to_le_bytes().to_vec();
                for _ in 0..3 + 6 * c {
                    out.extend_from_slice(&(tag as f32).to_le_bytes());
                }
                s.write_all(&out).unwrap();
                n += 1;
            }
            n
        })
    }

    fn call(seat: &Seat, tags: &[u32]) {
        let mut bytes = Vec::new();
        let mut cands = Vec::new();
        for &t in tags {
            let c = 1 + t % 5;
            bytes.extend_from_slice(&c.to_le_bytes());
            bytes.extend_from_slice(&t.to_le_bytes());
            cands.push(c as usize);
        }
        let outs = seat.exchange(bytes, cands).unwrap();
        assert_eq!(outs.len(), tags.len());
        for (o, &t) in outs.iter().zip(tags) {
            assert_eq!(o.value, t as f32, "another call's answer");
            assert_eq!(o.logits, vec![t as f32; 1 + t as usize % 5]);
        }
    }

    /// Every worker gets its own answers, whatever the calls' sizes and
    /// timing, with workers that stop early; none is left waiting.
    #[test]
    fn workers_get_their_own_answers_and_leave() {
        let (client, server) = UnixStream::pair().unwrap();
        let server = echo(server);
        let seats = seats(client, 8);
        let mut want = 0;
        let workers: Vec<_> = seats
            .into_iter()
            .enumerate()
            .map(|(w, seat)| {
                let calls = 50 * (w as u32 + 1);
                let sizes: Vec<u32> = (0..calls).map(|i| 1 + (i * 7 + w as u32) % 40).collect();
                want += sizes.iter().sum::<u32>() as usize;
                std::thread::spawn(move || {
                    for (i, &n) in sizes.iter().enumerate() {
                        if (i + w) % 9 == 0 {
                            std::thread::sleep(Duration::from_micros(800));
                        }
                        let base = (w as u32) << 18 | (i as u32) << 6;
                        call(&seat, &(0..n).map(|k| base + k).collect::<Vec<_>>());
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        assert_eq!(server.join().unwrap(), want);
    }

    /// Workers that always call together share their round trips, and a lone
    /// worker (the others gone) does not wait for the deadline.
    #[test]
    fn calls_made_together_are_sent_together() {
        let (client, server) = UnixStream::pair().unwrap();
        let server = echo(server);
        let mut all = seats(client, 4);
        let last = all.pop().unwrap();
        let workers: Vec<_> = all
            .into_iter()
            .enumerate()
            .map(|(w, seat)| {
                std::thread::spawn(move || (0..200).for_each(|i| call(&seat, &[w as u32 * 1000 + i])))
            })
            .collect();
        (0..200).for_each(|i| call(&last, &[9000 + i]));
        for w in workers {
            w.join().unwrap();
        }
        let (trips, frames) = last.trips();
        assert_eq!(frames, 800);
        assert!(trips < 400, "{trips} round trips for 800 frames of 4 workers");
        {
            let mut st = lock(&last.0.state);
            assert_eq!((st.workers, st.pending.len(), st.done.len()), (1, 0, 0));
            st.since = Instant::now() + Duration::from_secs(60);
            assert!(!st.due(), "its only worker is not in a call");
            st.pending.push_back(Call { id: u64::MAX, bytes: vec![], cands: vec![1] });
            assert!(st.due(), "every worker left is waiting");
            st.pending.clear();
        }
        drop(last);
        assert_eq!(server.join().unwrap(), 800);
    }
}
