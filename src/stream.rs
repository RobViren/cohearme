//! Streaming: audio pushed in blocks of any size at any rate, held from the last closed segment on. Every
//! `check_every` seconds of new audio the encoder's CTC head marks which 80 ms frames hold words. A segment closes
//! at the middle of a `pause` long gap once its words reach `min_seconds`, or, past `max_seconds`, at the longest gap
//! between words in its second half. Cutting where the model hears no word, rather than at the quietest moment,
//! keeps a mumbled aside whole: a quiet mumble is exactly where an energy rule cuts.
//! Nano also drops quiet words near the start of its input, so each segment is transcribed with about `context`
//! seconds of the audio before it, starting at a gap, and the words that repeat the end of the text so far are removed.

use crate::model::{MIN_SAMPLES, Model, silent};
use crate::resample::Resampler;

pub const RATE: usize = 16000;
/// Lowest input rate accepted; below it a stream ignores its audio.
pub const MIN_RATE: u32 = 1000;
const FRAME: usize = 1280;
/// A run of word frames shorter than this is noise, not speech.
const MIN_WORD_FRAMES: usize = 2;
/// Routine checks scan only this much of the end of the buffer; the length cap and `finish` scan all of it.
const WINDOW: usize = 8 * RATE;
/// Shortest check interval: one 80 ms frame, so tiny pushes cannot each run the encoder.
const MIN_CHECK: f32 = 0.08;
/// Words of committed text kept to find the repeated context in the next segment's text.
const TAIL: usize = 30;

#[derive(Clone, Copy, Debug)]
pub struct StreamOpts {
    /// Gap after the last word, in seconds, that closes the segment.
    pub pause: f32,
    /// A pause closes the segment only once it runs at least this long.
    pub min_seconds: f32,
    /// Longest segment; past it the segment is cut at its longest gap after max_seconds / 2. At most 35.
    pub max_seconds: f32,
    /// New audio, in seconds, between checks of the open segment.
    pub check_every: f32,
    /// Left context in seconds: the next segment starts at the gap nearest this far before the cut, within a third
    /// and five thirds of it. 0 for none.
    pub context: f32,
}

impl Default for StreamOpts {
    fn default() -> Self {
        StreamOpts { pause: 0.6, min_seconds: 20.0, max_seconds: 30.0, check_every: 0.5, context: 3.0 }
    }
}

/// A closed segment: its text and where it sits in the stream, in seconds. `speech_end` is where its last word ends;
/// `pause` is false where the length cap or `finish` closed it.
#[derive(Clone, Debug)]
pub struct Segment {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub speech_end: f64,
    pub pause: bool,
}

/// A stream detached from its model, so one model can serve several interleaved streams.
pub struct Parked {
    resampler: Option<Resampler>,
    opts: StreamOpts,
    pcm: Vec<f32>,
    /// pcm[..ctx] is context from the previous segment, already transcribed; pcm[ctx] is stream sample `origin`.
    ctx: usize,
    tail: Vec<String>,
    origin: usize,
    checked: usize,
    finals: usize,
}

pub struct Stream<'a> {
    model: &'a mut Model,
    s: Parked,
}

enum Cut {
    /// Transcribe pcm[..end]; words end at `speech`; the next segment keeps pcm[keep..end] as context.
    Close { end: usize, speech: usize, keep: usize, pause: bool },
    /// Silence: remove pcm[ctx..n], keeping the context.
    Drop(usize),
}

impl Model {
    pub fn stream(&mut self, rate: u32) -> Stream<'_> {
        self.stream_with(rate, StreamOpts::default())
    }

    /// Negative or NaN options take their defaults. max_seconds is held to 2..35, check_every to at least MIN_CHECK,
    /// context to at most 10 and max_seconds / 4, the rest to at most an hour.
    pub fn stream_with(&mut self, rate: u32, opts: StreamOpts) -> Stream<'_> {
        let d = StreamOpts::default();
        let pick = |v: f32, d: f32, max: f32| if v >= 0.0 { v.min(max) } else { d };
        let max_seconds = pick(opts.max_seconds, d.max_seconds, 35.0).max(2.0);
        let opts = StreamOpts {
            pause: pick(opts.pause, d.pause, 3600.0),
            min_seconds: pick(opts.min_seconds, d.min_seconds, 3600.0),
            max_seconds,
            check_every: pick(opts.check_every, d.check_every, 3600.0).max(MIN_CHECK),
            // Kept context reaches 5/3 of this; it must stay under the max_seconds / 2 where length cuts start, or a
            // cut can fall inside the context and the stream closes empty segments forever.
            context: pick(opts.context, d.context, 10.0).min(max_seconds / 4.0),
        };
        let resampler =
            (rate != RATE as u32).then(|| Resampler::new(if rate < MIN_RATE { 0 } else { rate }, RATE as u32));
        let s = Parked { resampler, opts, pcm: Vec::new(), ctx: 0, tail: Vec::new(), origin: 0, checked: 0, finals: 0 };
        Stream { model: self, s }
    }

    pub fn resume(&mut self, s: Parked) -> Stream<'_> {
        Stream { model: self, s }
    }
}

/// Non-finite samples become silence; finite ones are bounded so the log-mel power stays finite.
fn add(pcm: &mut Vec<f32>, resampler: &mut Option<Resampler>, chunk: &[f32], last: bool) {
    let had = pcm.len();
    match resampler {
        Some(r) if last => r.finish(pcm),
        Some(r) => r.push(chunk, pcm),
        None => pcm.extend_from_slice(chunk),
    }
    for v in &mut pcm[had..] {
        *v = if v.is_finite() { v.clamp(-1e6, 1e6) } else { 0.0 };
    }
}

/// Runs of word frames as (first, end) frame indices.
fn words(margin: &[f32]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = None;
    for i in 0..=margin.len() {
        match (i < margin.len() && margin[i] > 0.0, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                if i - s >= MIN_WORD_FRAMES {
                    out.push((s, i));
                }
                start = None;
            }
            _ => {}
        }
    }
    out
}

impl Stream<'_> {
    pub fn park(self) -> Parked {
        self.s
    }

    pub fn push(&mut self, chunk: &[f32]) -> Vec<Segment> {
        add(&mut self.s.pcm, &mut self.s.resampler, chunk, false);
        let step = (self.s.opts.check_every * RATE as f32) as usize;
        if self.s.pcm.len() < self.s.checked + step.max(1) {
            return Vec::new();
        }
        self.drain(false)
    }

    pub fn finish(mut self) -> Vec<Segment> {
        add(&mut self.s.pcm, &mut self.s.resampler, &[], true);
        self.drain(true)
    }

    fn drain(&mut self, last: bool) -> Vec<Segment> {
        let mut out = Vec::new();
        self.s.checked = self.s.pcm.len();
        loop {
            match self.cut(last) {
                Some(Cut::Close { end, speech, keep, pause }) => out.extend(self.close(end, speech, keep, pause)),
                Some(Cut::Drop(n)) => {
                    let ctx = self.s.ctx;
                    self.s.pcm.drain(ctx..n);
                    self.s.origin += n - ctx;
                    self.s.checked = self.s.checked.saturating_sub(n - ctx);
                }
                None => return out,
            }
        }
    }

    fn cut(&mut self, last: bool) -> Option<Cut> {
        let n = self.s.pcm.len();
        if n < MIN_SAMPLES {
            return None;
        }
        let o = self.s.opts;
        let secs = |f: usize| (f * FRAME) as f32 / RATE as f32;
        let at = |s: f32| ((s * RATE as f32) as usize).min(n);
        let ctx = self.s.ctx;
        let scan = |model: &mut Model, pcm: &[f32], from: usize| -> Vec<(usize, usize)> {
            let f = from / FRAME;
            words(&model.speech(&pcm[f * FRAME..])).into_iter().map(|(a, b)| (a + f, b + f)).collect()
        };
        let held = at(o.pause);
        let trim = || (n - ctx > 2 * held + MIN_SAMPLES).then(|| Cut::Drop(n - held));
        if !last && silent(&self.s.pcm[ctx..]) {
            return trim();
        }
        let full = last || n <= WINDOW || n as f32 > o.max_seconds * RATE as f32;
        let mut all = scan(self.model, &self.s.pcm, if full { 0 } else { n - WINDOW });
        if !full && !all.iter().any(|r| r.1 * FRAME > ctx) {
            all = scan(self.model, &self.s.pcm, 0);
        }
        let w: Vec<_> = all.iter().copied().filter(|r| r.1 * FRAME > ctx).collect();
        // Middle of the gap nearest `context` before `end`, or `end` itself without one.
        let keep = |end: usize| {
            if o.context <= 0.0 {
                return end;
            }
            let gaps =
                std::iter::once((0, all.first().map_or(0, |r| r.0))).chain(all.windows(2).map(|p| (p[0].1, p[1].0)));
            let c = o.context;
            let mids = gaps
                .map(|(a, b)| at(secs(a + b) / 2.0))
                .filter(|&m| m + at(c / 3.0) <= end && m + at(c * 5.0 / 3.0) >= end);
            mids.min_by_key(|&m| (end - m).abs_diff(at(c))).unwrap_or(end)
        };
        let Some(&(_, last_word)) = w.last() else {
            if last {
                return (self.s.finals == 0).then_some(Cut::Close { end: n, speech: n, keep: n, pause: false });
            }
            return trim();
        };
        let total = n as f32 / RATE as f32;
        if total > o.max_seconds {
            let gaps = w.windows(2).map(|p| (p[0].1, p[1].0)).filter(|g| secs(g.1) <= o.max_seconds);
            let half = gaps.filter(|g| secs(g.0) >= o.max_seconds / 2.0);
            let (end, speech) = match half.max_by_key(|g| (g.1 - g.0, g.0)) {
                Some((a, b)) => (at(secs(a + b) / 2.0), at(secs(a))),
                None => (at(o.max_seconds), at(o.max_seconds)),
            };
            return Some(Cut::Close { end, speech, keep: keep(end), pause: false });
        }
        if last {
            return Some(Cut::Close { end: n, speech: at(secs(last_word)), keep: n, pause: false });
        }
        if total - secs(last_word) >= o.pause && secs(last_word) - ctx as f32 / RATE as f32 >= o.min_seconds {
            let end = at(secs(last_word) + o.pause / 2.0);
            return Some(Cut::Close { end, speech: at(secs(last_word)), keep: keep(end), pause: true });
        }
        None
    }

    fn close(&mut self, end: usize, speech: usize, keep: usize, pause: bool) -> Option<Segment> {
        let text = self.model.chunks(&[&self.s.pcm[..end]]).remove(0);
        let text = if self.s.ctx > 0 { fresh(&self.s.tail, &text) } else { text };
        let s = &mut self.s;
        let t = |k: usize| (s.origin + k.max(s.ctx) - s.ctx) as f64 / RATE as f64;
        let seg = Segment { text, start: t(s.ctx), end: t(end), speech_end: t(speech), pause };
        s.tail.extend(seg.text.split_whitespace().map(String::from));
        s.tail.drain(..s.tail.len().saturating_sub(TAIL));
        s.origin += end - s.ctx;
        s.pcm.drain(..keep);
        s.ctx = end - keep;
        s.checked = s.checked.saturating_sub(keep);
        s.finals += 1;
        (!seg.text.is_empty()).then_some(seg)
    }
}

/// Lowercase alphanumeric pieces of the words, split at hyphens, each with the index of its word.
fn pieces<'a>(words: impl Iterator<Item = &'a str>) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    for (i, w) in words.enumerate() {
        for p in w.split('-') {
            let p: String =
                p.chars().filter(|c| c.is_alphanumeric() || *c == '\'').flat_map(char::to_lowercase).collect();
            if !p.is_empty() {
                out.push((p, i));
            }
        }
    }
    out
}

/// `text` without its leading words that repeat the end of `tail`: the prefix of `text` whose alignment against some
/// suffix of `tail` scores best, a match +1 and any edit -1, compared piece by piece so "self-host" matches "host".
/// Words the earlier text lacks score as edits, so a word dropped at the end of the last segment comes back.
fn fresh(tail: &[String], text: &str) -> String {
    let t = pieces(tail.iter().map(|w| w.as_str()));
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut h = pieces(words.iter().copied());
    h.truncate(t.len() + 10);
    let mut prev: Vec<i32> = (0..=h.len() as i32).map(|b| -b).collect();
    for a in 1..=t.len() {
        let mut row = vec![0i32; h.len() + 1];
        for b in 1..=h.len() {
            let m = prev[b - 1] + if t[a - 1].0 == h[b - 1].0 { 1 } else { -1 };
            row[b] = m.max(prev[b] - 1).max(row[b - 1] - 1);
        }
        prev = row;
    }
    let (mut best, mut cut) = (0, 0);
    for (b, &v) in prev.iter().enumerate() {
        if v > best {
            (best, cut) = (v, b);
        }
    }
    let first = if cut == 0 { 0 } else { h[cut - 1].1 + 1 };
    words[first..].join(" ")
}
