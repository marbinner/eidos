//! Many answers fit: which one a start finds. A regression with more weights than data
//! in which every weight is a product of two, y = Σᵢ w₁ᵢw₂ᵢxᵢ (β = w₁ ⊙ w₂): every run
//! fits the data exactly, and the size of the start decides which of the many exact
//! fits it ends at, from the shortest (a large start) to the one of least Σ|βᵢ| (a small
//! one). For one equation in two weights the whole story is a picture of the plane of
//! (β₁, β₂); for more weights, bars, one per input; with charts over the shared time of
//! gradient descent and gradient flow, and over every size of start. Where descent ends
//! is worked out as the flow's end is (`diagnet::Problem::descent_end`), so that the two
//! ends are compared as like with like.
//!
//! The arithmetic is `crate::math::diagnet`: the flow of the products (which keep each
//! input's w₁ᵢ² − w₂ᵢ²), where it ends exactly, the shortest fit and the fit of least sum,
//! a step of descent, the sharpness.

use super::*;
use crate::math::diagnet::{self, distance, in_use, length, size_sum, weights_of, Flowing, Problem, Weights};
use crate::math::product::Mat;
use crate::scenes::linalg::bench::{self, Control};
use crate::scenes::stats::plot::{self, Axis, Film, Label, Labels, Plot, Rect};

pub const DEF: SceneDef = SceneDef {
    id: "proddiag",
    title: "Many answers fit: which one a start finds",
    group: GROUP,
    blurb: "More weights than data, each weight a product of two: gradient flow fits the data exactly from every start, and the size of the start decides which fit it approaches: nearly the shortest from a large start, one with fewer weights in use from a small one.",
    make: |_| Box::new(ProdDiag::new()),
};

// ----- the problem ----------------------------------------------------------------------

/// The most inputs d and data points n.
const D_MOST: usize = diagnet::MOST;
/// The size of the start α, from ALPHA_LO to ALPHA_HI (logarithmically).
const ALPHA_LO: f64 = 1e-4;
const ALPHA_HI: f64 = 3.0;
/// The step η, from ETA_LO to ETA_HI (logarithmically).
const ETA_LO: f64 = 1e-3;
const ETA_HI: f64 = 2.0;
/// The noise on y: its standard deviation, from 0 to NOISE_MOST.
const NOISE_MOST: f64 = 1.0;
/// The seeds of the data: 1 to SEED_MOST.
const SEED_MOST: u64 = 999;
/// An equation set by hand: |x| and |y| at most this.
const HAND_MOST: f64 = 4.0;

/// The colours of the two exact fits every run lies between: the shortest (a circle about
/// 0 touches the line of fits there) and the one of least Σ|βᵢ| (a diamond does). The
/// others are the section's (`mod.rs`): descent, the flow, the target (the fits and the
/// truth), the sharpness's limit, what is kept.
const SHORTEST: Color = pal::LINK;
const LEAST: Color = pal::AXIS[0];

/// Everything that defines the problem and the runs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    /// d inputs (weights β), n data points, m weights in use in the truth.
    d: usize,
    n: usize,
    m: usize,
    seed: u64,
    /// The standard deviation of the noise on y.
    noise: f64,
    /// One equation x₁β₁ + x₂β₂ = y set by hand (with d = 2 and n = 1 only), in place of
    /// the data drawn: (x₁, x₂, y).
    hand: Option<[f64; 3]>,
    /// The size of the start: w₁ᵢ = α, w₂ᵢ = 0.
    alpha: f64,
    eta: f64,
}

impl Setting {
    /// The same, kept to the ranges the controls have (and a number for what is not one).
    fn kept(self) -> Setting {
        let keep = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        let d = self.d.clamp(2, D_MOST);
        let n = self.n.clamp(1, d);
        let hand = self.hand.filter(|_| d == 2 && n == 1).map(|h| {
            let mut h = [keep(h[0], -HAND_MOST, HAND_MOST, 1.0), keep(h[1], -HAND_MOST, HAND_MOST, 0.5), keep(h[2], -HAND_MOST, HAND_MOST, 1.0)];
            // (an equation needs a coefficient: x = 0 is no equation at all)
            if h[0].hypot(h[1]) < 0.05 {
                h[0] = 0.05;
            }
            h
        });
        Setting {
            d,
            n,
            m: self.m.min(d),
            seed: self.seed.clamp(1, SEED_MOST),
            noise: keep(self.noise, 0.0, NOISE_MOST, 0.0),
            hand,
            alpha: keep(self.alpha, ALPHA_LO, ALPHA_HI, 0.1),
            eta: keep(self.eta, ETA_LO, ETA_HI, 0.05),
        }
    }

    /// The part that decides the data.
    fn data_key(&self) -> DataKey {
        (self.d, self.n, self.m, self.seed, self.noise.to_bits(), self.hand.map(|h| h.map(f64::to_bits)))
    }

    /// The plane of (β₁, β₂) can be drawn whole.
    fn plane(&self) -> bool {
        self.d == 2
    }
}

/// What decides the data: d, n, m, the seed, the noise and an equation by hand (the
/// numbers as their bits).
type DataKey = (usize, usize, usize, u64, u64, Option<[u64; 3]>);

/// What decides the level curve drawn: the size of the start and where the flow ends
/// (as bits).
type LevelKey = (u64, Vec<u64>);

/// A chart of the lens "sizes": its range's place, its title, what it measures, its labels.
type SizeChart = (usize, &'static str, fn(&[f64]) -> f64, usize);

/// The data, and the exact fits every run is measured against.
#[derive(Clone, Debug)]
struct Data {
    p: Problem,
    /// The truth y was made from (none for an equation set by hand).
    truth: Option<Vec<f64>>,
    /// The shortest exact fit, and the fit of least Σ|βᵢ| (none if nothing fits exactly).
    shortest: Option<Vec<f64>>,
    least: Option<diagnet::LeastSum>,
    /// Half the mean of y², the loss at the start (β = 0).
    start_loss: f64,
}

impl Data {
    fn of(s: &Setting) -> Data {
        let (p, truth) = match s.hand {
            Some([x1, x2, y]) => (Problem::new(Mat::from_rows(&[&[x1, x2]]), vec![y]), None),
            None => {
                let (p, t) = diagnet::draw(s.d, s.n, s.m, s.seed, s.noise);
                (p, Some(t))
            }
        };
        let shortest = p.smallest();
        let least = p.least_sum();
        let start_loss = p.loss(&vec![0.0; p.inputs()]);
        Data { p, truth, shortest, least, start_loss }
    }

    fn d(&self) -> usize {
        self.p.inputs()
    }
}

// ----- the runs ----------------------------------------------------------------------------

/// The runs are over, as far as the charts' time goes, when the loss is below this share
/// of the start's.
const OVER: f64 = 1e-6;
/// "Fitted": the loss down to this share of the start's (the time it takes is the price
/// of a start).
const FITTED: f64 = 0.01;
/// A weight is "in use" when it is at least this share of the largest.
const IN_USE: f64 = 0.01;
/// Where descent ends is worked out to within about 10⁻⁷ (the tests run descent on to
/// see): its distances are written to this many figures.
const DESC_FIGURES: usize = 2;
/// The longest time a run is followed for, and the most steps of descent and of the
/// flow's method.
const LONGEST: f64 = 400.0;
const DESC_MOST: usize = 200_000;
const FLOW_MOST: usize = 400_000;
/// The flow is recorded at this many intervals of time; descent at every step, or every
/// so many steps once there are more than twice this many.
const RECORDS: usize = 600;
/// Descent's first steps are kept each of them (its dots in the plane).
const FIRST_STEPS: usize = 400;

/// How a run of descent ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ending {
    /// Its loss is below `OVER` of the start's (and goes on falling).
    Fits,
    /// It is still on its way when the time runs out.
    Moving,
    /// It goes back and forth between two places.
    Hops,
    /// Thrown off at this step: the weights grow without bound.
    Thrown(usize),
}

/// Where the working out of a run has got.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Following the flow (not recorded) to find when it is over.
    FlowOver,
    /// Following descent until it is over (recording it).
    Descent,
    /// Following the flow again from the start, recording it to the horizon.
    FlowRecord,
    /// Descent on to the horizon.
    DescentOn,
    Done,
}

/// One setting worked out: gradient flow and gradient descent from the start, recorded,
/// with what the charts and the words read off them. Worked out a slice at a time
/// (`work`).
#[derive(Clone, Debug)]
struct Run {
    set: Setting,
    data: Data,
    phase: Phase,
    /// The flow as it is being followed.
    flowing: Flowing,
    /// When the flow and descent are over (their loss under `OVER` of the start's), if they
    /// are by `LONGEST`.
    flow_over: Option<f64>,
    desc_over: Option<f64>,
    /// How long the charts' time runs.
    horizon: f64,
    /// The flow at RECORDS + 1 times, evenly from 0 to the horizon.
    flow: Vec<Vec<f64>>,
    /// Where the flow ends (a limit, never reached): exactly, by Newton's method.
    flow_end: Option<Vec<f64>>,
    /// When the flow's loss is down to `FITTED` of the start's.
    flow_fitted: Option<f64>,
    /// Descent: its weights now, its step, its record (every `every`-th step), its first
    /// steps one by one, the last two before now (to tell a hop), and how it ended.
    w: Weights,
    step: usize,
    every: usize,
    desc: Vec<(usize, Weights)>,
    first: Vec<Weights>,
    before: Vec<Weights>,
    ending: Ending,
    /// The first step at which descent's loss is down to `FITTED` of the start's.
    desc_fitted: Option<usize>,
    /// The flow method's steps (taken or tried) while finding when it is over.
    tries: usize,
    /// Where descent ends, once the run is worked out, if it fits: a limit, like the flow's,
    /// worked out from where descent is at the end of the charts' time
    /// (`diagnet::Problem::descent_end`).
    desc_lim: Option<Weights>,
    /// The sharpness where the flow ends, and where descent ends (or, with no end, where it
    /// is at the end of the charts' time), once the run is worked out.
    flow_sharp: Option<f64>,
    desc_sharp: f64,
    /// What the charts' ranges need of it, once it is worked out.
    summary: Option<Summary>,
}

impl Run {
    fn new(set: Setting) -> Run {
        let set = set.kept();
        let data = Data::of(&set);
        let d = data.d();
        let start = Weights::start(d, set.alpha);
        let flow_end = data.p.flow_end(&vec![set.alpha * set.alpha; d], &vec![0.0; d]);
        let flow_sharp = flow_end.as_ref().map(|e| data.p.fit_sharpness(&Self::flow_weights(e, set.alpha)));
        // (nothing to fit: the start fits already, and nothing moves)
        let still = data.start_loss <= 0.0;
        let mut run = Run {
            set,
            phase: if still { Phase::Done } else { Phase::FlowOver },
            flowing: Flowing::new(&vec![0.0; d]),
            flow_over: still.then_some(0.0),
            desc_over: still.then_some(0.0),
            horizon: if still { 1.0 } else { 0.0 },
            flow: if still { vec![vec![0.0; d]; RECORDS + 1] } else { Vec::new() },
            flow_end,
            flow_fitted: still.then_some(0.0),
            w: start.clone(),
            step: 0,
            every: 1,
            desc: vec![(0, start.clone())],
            first: vec![start],
            before: Vec::new(),
            ending: if still { Ending::Fits } else { Ending::Moving },
            desc_fitted: still.then_some(0),
            tries: 0,
            desc_lim: None,
            flow_sharp,
            desc_sharp: f64::NAN,
            summary: None,
            data,
        };
        if still {
            run.desc_lim = Some(run.w.clone());
            run.desc_sharp = run.data.p.sharpest(&run.w, None, 3000).0;
            run.summary = Some(run.summarise());
        }
        run
    }

    fn done(&self) -> bool {
        self.phase == Phase::Done
    }

    fn kept(&self) -> Vec<f64> {
        vec![self.set.alpha * self.set.alpha; self.data.d()]
    }

    /// Work on it until `budget` is spent (a piece of work at least).
    fn work(&mut self, budget: &crate::clock::Budget) {
        let mut first = true;
        while !self.done() && (first || !budget.spent()) {
            first = false;
            match self.phase {
                Phase::FlowOver => self.flow_over_slice(),
                Phase::Descent => self.descent_slice(None),
                Phase::FlowRecord => self.flow_record_slice(),
                Phase::DescentOn => {
                    let last = self.last_step();
                    self.descent_slice(Some(last));
                }
                Phase::Done => {}
            }
        }
    }

    /// Work on it to the end.
    fn finish(&mut self) {
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        while !self.done() {
            self.work(&unlimited);
        }
    }

    /// The flow onward, a little at a time, until its loss is below `OVER` of the start's
    /// (or the time or the method's steps run out); and when its loss is down to `FITTED`
    /// of it.
    fn flow_over_slice(&mut self) {
        let p = &self.data.p;
        let kept = self.kept();
        let (fitted, over) = (FITTED * self.data.start_loss, OVER * self.data.start_loss);
        for _ in 0..40 {
            let was = self.flowing.clone();
            let taken = p.flow_to(&kept, &mut self.flowing, LONGEST, 1);
            self.tries += taken;
            let lost = self.tries > FLOW_MOST;
            let loss = p.loss(&self.flowing.beta);
            if self.flow_fitted.is_none() && loss <= fitted {
                // (where in this step it crossed: the library halves the step for it)
                self.flow_fitted = p.flow_time_to(&kept, &was.beta, fitted, self.flowing.t - was.t + 1e-12, 10_000).map(|dt| was.t + dt);
            }
            if loss <= over || self.flowing.t >= LONGEST || lost || taken == 0 {
                self.flow_over = (loss <= over).then_some(self.flowing.t);
                self.phase = Phase::Descent;
                return;
            }
        }
    }

    /// Descent onward, a slice of steps at a time: until it is over (`to` None), or to
    /// step `to`.
    fn descent_slice(&mut self, to: Option<usize>) {
        let p = &self.data.p;
        let eta = self.set.eta;
        let (fitted, over) = (FITTED * self.data.start_loss, OVER * self.data.start_loss);
        let most = to.unwrap_or(DESC_MOST).min(DESC_MOST);
        for _ in 0..2000 {
            if matches!(self.ending, Ending::Thrown(_)) || self.step >= most || (to.is_none() && (self.desc_over.is_some() || self.step as f64 * eta >= LONGEST)) {
                break;
            }
            let next = p.step(&self.w, eta);
            let size = next.w1.iter().chain(&next.w2).fold(0.0f64, |m, v| m.max(v.abs()));
            if !(next.finite() && size < 1e6) {
                self.ending = Ending::Thrown(self.step + 1);
                break;
            }
            self.before.push(std::mem::replace(&mut self.w, next));
            if self.before.len() > 2 {
                self.before.remove(0);
            }
            self.step += 1;
            if self.step <= FIRST_STEPS {
                self.first.push(self.w.clone());
            }
            if self.step.is_multiple_of(self.every) {
                self.desc.push((self.step, self.w.clone()));
                if self.desc.len() > 2 * RECORDS {
                    // (keep every other: the record stays between RECORDS and twice that)
                    self.every *= 2;
                    let every = self.every;
                    self.desc.retain(|(k, _)| k % every == 0);
                }
            }
            let loss = p.loss(&self.w.beta());
            if self.desc_fitted.is_none() && loss <= fitted {
                self.desc_fitted = Some(self.step);
            }
            if self.desc_over.is_none() && loss <= over {
                self.desc_over = Some(self.step as f64 * eta);
            }
        }
        let thrown = matches!(self.ending, Ending::Thrown(_));
        let finished = match to {
            None => thrown || self.desc_over.is_some() || self.step >= most || self.step as f64 * eta >= LONGEST,
            Some(last) => thrown || self.step >= last,
        };
        if !finished {
            return;
        }
        match self.phase {
            Phase::Descent => {
                // the horizon: until both are over, with a little more
                let wanted = match (self.flow_over, self.desc_over, thrown) {
                    (Some(a), Some(b), _) => a.max(b),
                    (Some(a), None, true) => a.max(self.step as f64 * eta),
                    _ => LONGEST,
                };
                self.horizon = (1.15 * wanted).max(12.0 * eta).max(1e-3).min(LONGEST).min(DESC_MOST as f64 * eta);
                self.flowing = Flowing::new(&vec![0.0; self.data.d()]);
                self.flow = vec![self.flowing.beta.clone()];
                self.phase = Phase::FlowRecord;
            }
            _ => {
                self.ending = self.ending_now();
                // (where it ends, from where it is now: its loss is under `OVER` of the start's)
                self.desc_lim = if self.ending == Ending::Fits { self.data.p.descent_end(&self.w, eta) } else { None };
                self.desc_sharp = match self.desc_lim.as_ref() {
                    Some(w) => self.data.p.fit_sharpness(w),
                    None => self.data.p.sharpest(&self.desc_end(), None, 3000).0,
                };
                self.summary = Some(self.summarise());
                self.phase = Phase::Done;
            }
        }
    }

    /// The last step the charts' time holds.
    fn last_step(&self) -> usize {
        ((self.horizon / self.set.eta).round() as usize).clamp(1, DESC_MOST)
    }

    /// The flow from the start again, recorded at RECORDS + 1 even times to the horizon.
    fn flow_record_slice(&mut self) {
        let p = &self.data.p;
        let kept = self.kept();
        for _ in 0..20 {
            let j = self.flow.len();
            if j > RECORDS {
                self.phase = Phase::DescentOn;
                return;
            }
            let goal = self.horizon * j as f64 / RECORDS as f64;
            p.flow_to(&kept, &mut self.flowing, goal, FLOW_MOST);
            if self.flowing.t < goal || !self.flowing.beta.iter().all(|v| v.is_finite()) {
                // (the method gave up: what it has is held to the end)
                let last = self.flow.last().cloned().unwrap_or_else(|| vec![0.0; self.data.d()]);
                while self.flow.len() <= RECORDS {
                    self.flow.push(last.clone());
                }
                continue;
            }
            self.flow.push(self.flowing.beta.clone());
        }
    }

    /// How descent ends, from its last three places.
    fn ending_now(&self) -> Ending {
        if let Ending::Thrown(k) = self.ending {
            return Ending::Thrown(k);
        }
        if self.desc_over.is_some() {
            return Ending::Fits;
        }
        let apart = |a: &Weights, b: &Weights| distance(&a.w1, &b.w1).hypot(distance(&a.w2, &b.w2));
        let size = length(&self.w.w1).hypot(length(&self.w.w2));
        match self.before.as_slice() {
            [two, one] => {
                let (back, moved) = (apart(two, &self.w), apart(one, &self.w));
                if back <= 1e-3 * moved && moved > 1e-4 * (1.0 + size) {
                    Ending::Hops
                } else {
                    Ending::Moving
                }
            }
            _ => Ending::Moving,
        }
    }

    /// The number of steps the charts' time holds.
    fn steps(&self) -> usize {
        self.last_step()
    }

    /// The flow at time t (between records, on the straight line between them).
    fn flow_at(&self, t: f64) -> Vec<f64> {
        let d = self.data.d();
        if self.flow.is_empty() || self.horizon <= 0.0 {
            return vec![0.0; d];
        }
        let t = if t.is_finite() { t } else { 0.0 };
        let x = (t / self.horizon * RECORDS as f64).clamp(0.0, RECORDS as f64);
        let j = (x.floor() as usize).min(self.flow.len() - 1);
        let k = (j + 1).min(self.flow.len() - 1);
        let s = x - j as f64;
        (0..d).map(|i| self.flow[j][i] + (self.flow[k][i] - self.flow[j][i]) * s).collect()
    }

    /// Descent's weights after `k` steps, as recorded (between records, on the straight
    /// line between them; past the last, the last).
    fn desc_weights(&self, k: f64) -> Weights {
        let k = if k.is_finite() { k.max(0.0) } else { 0.0 };
        if k <= (self.first.len() - 1) as f64 {
            let j = k.floor() as usize;
            let (a, b) = (&self.first[j], &self.first[(j + 1).min(self.first.len() - 1)]);
            return mix(a, b, k - j as f64);
        }
        let i = self.desc.partition_point(|(s, _)| (*s as f64) <= k);
        if i == 0 {
            return self.desc[0].1.clone();
        }
        if i >= self.desc.len() {
            return self.desc[self.desc.len() - 1].1.clone();
        }
        let ((s0, a), (s1, b)) = (&self.desc[i - 1], &self.desc[i]);
        mix(a, b, (k - *s0 as f64) / (*s1 as f64 - *s0 as f64).max(1.0))
    }

    /// Descent's products at time t (`t/η` steps; a share of a step is that much of the
    /// way to the next).
    fn desc_at(&self, t: f64) -> Vec<f64> {
        self.desc_weights(t / self.set.eta).beta()
    }

    /// Where descent is at the end of the charts' time.
    fn desc_end(&self) -> Weights {
        self.desc_weights(self.steps() as f64)
    }

    /// The weights of the flow at time t: those with its products and the start's δ = α².
    fn flow_weights(beta: &[f64], alpha: f64) -> Weights {
        let (w1, w2) = beta.iter().map(|b| weights_of(*b, alpha * alpha)).unzip();
        Weights { w1, w2 }
    }

    /// The sharpness where the flow ends (at the exact fit it approaches).
    fn flow_end_sharpness(&self) -> Option<f64> {
        self.flow_sharp
    }

    /// The sharpness where descent ends (with no end, where it is at the end of the
    /// charts' time; NaN until the run is worked out).
    fn desc_end_sharpness(&self) -> f64 {
        self.desc_sharp
    }
}

/// What the charts' ranges need of a run, worked out once: the extent of its β, the least
/// loss it reaches, its largest Σ|βᵢ|, |β| and distance to the truth, and the least share
/// of α² descent keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Summary {
    most: f64,
    lo: f64,
    hi: f64,
    least_loss: f64,
    sum: f64,
    len: f64,
    far: f64,
    kept_low: f64,
}

impl Run {
    /// Its summary (worked out when the run is; a run still being worked out has none
    /// yet, and gets one from what it has).
    fn summary(&self) -> Summary {
        self.summary.unwrap_or_else(|| self.summarise())
    }

    fn summarise(&self) -> Summary {
        let data = &self.data;
        let d = data.d();
        let keep = |v: f64| v.is_finite() && v.abs() < 1e3;
        let truth = data.truth.clone().unwrap_or_else(|| vec![0.0; d]);
        let mut sm = Summary { least_loss: data.start_loss, ..Default::default() };
        let take = |b: &[f64], sm: &mut Summary| {
            for v in b.iter().copied().filter(|v| keep(*v)) {
                sm.most = sm.most.max(v.abs());
                sm.lo = sm.lo.min(v);
                sm.hi = sm.hi.max(v);
            }
            if b.iter().all(|v| keep(*v)) {
                sm.sum = sm.sum.max(size_sum(b));
                sm.len = sm.len.max(length(b));
                sm.far = sm.far.max(distance(b, &truth));
            }
        };
        for b in self.flow.iter() {
            take(b, &mut sm);
            sm.least_loss = sm.least_loss.min(data.p.loss(b));
        }
        let a2 = self.set.alpha * self.set.alpha;
        for (_, w) in self.desc.iter() {
            let b = w.beta();
            take(&b, &mut sm);
            sm.least_loss = sm.least_loss.min(data.p.loss(&b));
            sm.kept_low = w.kept().iter().map(|k| k / a2).filter(|v| v.is_finite()).fold(sm.kept_low, f64::min);
        }
        for b in [self.flow_end.as_ref(), data.truth.as_ref(), data.shortest.as_ref(), data.least.as_ref().map(|l| &l.beta)].into_iter().flatten() {
            take(b, &mut sm);
        }
        sm
    }
}

/// The weights a share `s` of the way from `a` to `b`.
fn mix(a: &Weights, b: &Weights, s: f64) -> Weights {
    let s = if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 };
    let m = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(p, q)| p + (q - p) * s).collect();
    Weights { w1: m(&a.w1, &b.w1), w2: m(&a.w2, &b.w2) }
}

// ----- a ladder of starts, in the plane ----------------------------------------------------------

/// The sizes of start whose flows are drawn faintly in the plane.
const LADDER: [f64; 7] = [1e-4, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0];

/// The flow's path from starts of every size in `LADDER` (for two weights): each followed
/// until it is over, a path a slice of work at a time, and kept until the data change.
#[derive(Clone, Debug, Default)]
struct Ladder {
    key: Option<DataKey>,
    paths: Vec<Vec<[f64; 2]>>,
}

impl Ladder {
    fn fits(&self, s: &Setting) -> bool {
        self.key == Some(s.data_key())
    }

    fn done(&self, s: &Setting) -> bool {
        !s.plane() || (self.fits(s) && self.paths.len() == LADDER.len())
    }

    fn work(&mut self, s: &Setting, data: &Data, budget: &crate::clock::Budget) {
        if !s.plane() {
            return;
        }
        if !self.fits(s) {
            *self = Ladder { key: Some(s.data_key()), paths: Vec::new() };
        }
        let p = &data.p;
        let over = OVER * data.start_loss;
        while self.paths.len() < LADDER.len() && !budget.spent() {
            let a = LADDER[self.paths.len()];
            let kept = vec![a * a; 2];
            let mut f = Flowing::new(&[0.0, 0.0]);
            let mut path = vec![[0.0, 0.0]];
            let mut tries = 0;
            while f.t < LONGEST && tries < FLOW_MOST && p.loss(&f.beta) > over && data.start_loss > 0.0 {
                let t = f.t;
                tries += p.flow_to(&kept, &mut f, LONGEST, 1);
                if f.t > t {
                    path.push([f.beta[0], f.beta[1]]);
                }
            }
            self.paths.push(path);
        }
    }
}

// ----- every size of start ---------------------------------------------------------------------

/// The sizes of start on the dial: 10^(−4 + j/10) for j = 0 to 44, and 3.
const DIAL_N: usize = 46;

fn dial_alpha(j: usize) -> f64 {
    if j + 1 >= DIAL_N {
        ALPHA_HI
    } else {
        10f64.powf(-4.0 + j as f64 / 10.0)
    }
}

/// The most steps descent takes for one start on the dial.
const DIAL_STEPS: usize = 60_000;

/// For every size of start on the dial: where the flow ends (exactly), how long it takes
/// to fit (its loss down to `FITTED` of the start's), and where descent with the step
/// chosen ends (worked out from where it is once its loss is under `OVER` of the
/// start's, as the run's is), and how many steps it took to fit. The flow's ends are
/// worked out at once (a Newton's method each); the times and descent's runs a slice at
/// a time. Kept until the data (or, for descent, the step) change.
#[derive(Clone, Debug, Default)]
struct Dial {
    key: Option<DataKey>,
    eta: f64,
    ends: Vec<Option<Vec<f64>>>,
    times: Vec<Option<f64>>,
    /// Descent's: where it ends (None: thrown off, not over in DIAL_STEPS, or no place to
    /// rest), and its steps to fit.
    desc: Vec<(Option<Vec<f64>>, Option<usize>)>,
}

impl Dial {
    fn fits(&self, s: &Setting) -> bool {
        self.key == Some(s.data_key())
    }

    fn done(&self, s: &Setting) -> bool {
        self.fits(s) && self.eta == s.eta && self.times.len() == DIAL_N && self.desc.len() == DIAL_N
    }

    fn work(&mut self, s: &Setting, data: &Data, budget: &crate::clock::Budget) {
        let d = data.d();
        if !self.fits(s) {
            let ends = (0..DIAL_N).map(|j| data.p.flow_end(&vec![dial_alpha(j).powi(2); d], &vec![0.0; d])).collect();
            *self = Dial { key: Some(s.data_key()), eta: s.eta, ends, times: Vec::new(), desc: Vec::new() };
        }
        if self.eta != s.eta {
            self.eta = s.eta;
            self.desc.clear();
        }
        let (fitted, over) = (FITTED * data.start_loss, OVER * data.start_loss);
        while !budget.spent() && self.times.len() < DIAL_N {
            let a = dial_alpha(self.times.len());
            self.times.push(data.p.flow_time_to(&vec![a * a; d], &vec![0.0; d], fitted, LONGEST, FLOW_MOST));
        }
        while !budget.spent() && self.desc.len() < DIAL_N {
            let a = dial_alpha(self.desc.len());
            let mut w = Weights::start(d, a);
            let (mut fit, mut end) = (None, None);
            if data.start_loss <= 0.0 {
                (fit, end) = (Some(0), Some(w.beta()));
            }
            for k in 1..=DIAL_STEPS {
                if end.is_some() {
                    break;
                }
                w = data.p.step(&w, s.eta);
                let size = w.w1.iter().chain(&w.w2).fold(0.0f64, |m, v| m.max(v.abs()));
                if !(w.finite() && size < 1e6) {
                    break;
                }
                let loss = data.p.loss(&w.beta());
                if fit.is_none() && loss <= fitted {
                    fit = Some(k);
                }
                if loss <= over {
                    end = data.p.descent_end(&w, s.eta).map(|e| e.beta());
                    break;
                }
            }
            self.desc.push((end, fit));
        }
    }
}

// ----- the sharpness along the runs ----------------------------------------------------------

/// The sharpness at every record of a run: the flow's and descent's, a slice at a time
/// (each search starting from the direction found at the record before), kept for the
/// run it was worked out for.
#[derive(Clone, Debug, Default)]
struct Sharp {
    key: Option<Setting>,
    flow: Vec<f64>,
    desc: Vec<f64>,
    dir: Option<Vec<f64>>,
}

impl Sharp {
    fn fits(&self, run: &Run) -> bool {
        self.key == Some(run.set) && run.done()
    }

    fn done(&self, run: &Run) -> bool {
        self.fits(run) && self.flow.len() == run.flow.len() && self.desc.len() == run.desc.len()
    }

    fn work(&mut self, run: &Run, budget: &crate::clock::Budget) {
        if !run.done() {
            return;
        }
        if self.key != Some(run.set) {
            *self = Sharp { key: Some(run.set), ..Default::default() };
        }
        let p = &run.data.p;
        while !budget.spent() && self.flow.len() < run.flow.len() {
            let w = Run::flow_weights(&run.flow[self.flow.len()], run.set.alpha);
            let (s, dir) = p.sharpest(&w, self.dir.as_deref(), 600);
            self.flow.push(s);
            self.dir = Some(dir);
        }
        if self.flow.len() == run.flow.len() && self.desc.is_empty() {
            self.dir = None;
        }
        while !budget.spent() && self.desc.len() < run.desc.len() {
            let (s, dir) = p.sharpest(&run.desc[self.desc.len()].1, self.dir.as_deref(), 600);
            self.desc.push(s);
            self.dir = Some(dir);
        }
    }
}

// ----- the lenses, what is drawn, and the experiments ------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// Every βᵢ over time.
    Weights,
    /// The loss over time.
    Loss,
    /// Σ|βᵢ| and |β| over time.
    Sizes,
    /// The distance to the truth over time.
    Truth,
    /// What each input keeps, δᵢ/α², over time.
    Kept,
    /// The sharpness over time, against 2/η.
    Sharp,
    /// Where the flow ends, how near the truth, and how long it takes, for every size of start.
    Dial,
}

impl Lens {
    const ALL: [Lens; 7] = [Lens::Weights, Lens::Loss, Lens::Sizes, Lens::Truth, Lens::Kept, Lens::Sharp, Lens::Dial];

    fn index(self) -> usize {
        self as usize
    }

    /// Its tab, and what it shows.
    fn control(self) -> Control {
        match self {
            Lens::Weights => ("weights", r"every weight $\beta_i$ against time, descent's and the flow's"),
            Lens::Loss => ("loss", "the loss against time, on a logarithmic scale"),
            Lens::Sizes => ("sizes", r"two sizes of $\beta$ against time: the sum of the sizes $\sum_i |\beta_i|$, and the length $|\beta|$"),
            Lens::Truth => ("to the truth", r"how far $\beta$ is from the truth $\beta^*$ the data were made from, against time"),
            Lens::Kept => ("kept", r"what each input keeps, $w_{1i}^2 - w_{2i}^2$, as a share of the start's $\alpha^2$: the flow keeps it, each step of descent multiplies it by $1 - \eta^2 g_i^2$"),
            Lens::Sharp => ("sharpness", r"the sharpness $S$ where each run is, against $2/\eta$"),
            Lens::Dial => ("every start", r"for every size of start $\alpha$: where the flow ends, how far that is from the truth, and how long it takes to fit"),
        }
    }

    fn word(self) -> &'static str {
        self.control().0
    }

    /// The name in a link.
    fn tag(self) -> &'static str {
        match self {
            Lens::Weights => "weights",
            Lens::Loss => "loss",
            Lens::Sizes => "sizes",
            Lens::Truth => "truth",
            Lens::Kept => "kept",
            Lens::Sharp => "sharp",
            Lens::Dial => "dial",
        }
    }
}

/// What is drawn: a switch for each kind of thing, and how strongly the faint families
/// are drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    /// The line (or lines) of exact fits.
    fits: bool,
    /// The truth.
    truth: bool,
    /// The shortest fit and the fit of least Σ|βᵢ|, with (in the plane) the circle and
    /// the diamond that touch the fits there, faded by `shapes`.
    answers: bool,
    shapes_on: bool,
    shapes: f32,
    /// The level curve of Σq through the flow's end (in the plane).
    level: bool,
    /// The flow's paths from a ladder of starts (in the plane), faded by `ladder`.
    ladder_on: bool,
    ladder: f32,
    /// Where the flow ends.
    flow_end: bool,
    /// Descent's path and its steps; the flow's path.
    descent: bool,
    flow: bool,
    /// The names on the picture; the numbers along the axes; the charts of the lens.
    names: bool,
    numbers: bool,
    charts: bool,
}

impl Look {
    const FULL: Look = Look { fits: true, truth: true, answers: true, shapes_on: true, shapes: 0.5, level: true, ladder_on: true, ladder: 0.45, flow_end: true, descent: true, flow: true, names: true, numbers: true, charts: true };
    /// The runs' paths and their points, and nothing else.
    const BARE: Look = Look { fits: false, truth: false, answers: false, shapes_on: false, shapes: 0.5, level: false, ladder_on: false, ladder: 0.45, flow_end: false, descent: true, flow: true, names: false, numbers: false, charts: false };

    fn shapes(&self) -> f32 {
        if self.answers && self.shapes_on {
            self.shapes
        } else {
            0.0
        }
    }

    fn ladder(&self) -> f32 {
        if self.ladder_on {
            self.ladder
        } else {
            0.0
        }
    }

    /// The switches as letters for a link (a capital: on), with the two strengths.
    fn code(&self) -> String {
        let bits = [self.fits, self.truth, self.answers, self.shapes_on, self.level, self.ladder_on, self.flow_end, self.descent, self.flow, self.names, self.numbers, self.charts];
        let letters: String = bits.iter().enumerate().map(|(i, on)| {
            let c = (b'a' + i as u8) as char;
            if *on {
                c.to_ascii_uppercase()
            } else {
                c
            }
        }).collect();
        format!("{letters},{},{}", (self.shapes * 100.0).round(), (self.ladder * 100.0).round())
    }

    fn from_code(code: &str) -> Option<Look> {
        let mut parts = code.split(',');
        let letters: Vec<char> = parts.next()?.chars().collect();
        if letters.len() != 12 {
            return None;
        }
        let on = |i: usize| letters[i].is_ascii_uppercase();
        let strength = |v: Option<&str>| v.and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).map(|v| (v / 100.0).clamp(0.15, 1.0));
        let (shapes, ladder) = (strength(parts.next()).unwrap_or(0.5), strength(parts.next()).unwrap_or(0.45));
        Some(Look { fits: on(0), truth: on(1), answers: on(2), shapes_on: on(3), shapes, level: on(4), ladder_on: on(5), ladder, flow_end: on(6), descent: on(7), flow: on(8), names: on(9), numbers: on(10), charts: on(11) })
    }
}

/// The switches of "On the picture": what each says and does.
const OPT_FITS: Control = ("the exact fits", r"the line of the $\beta$ that fit the data exactly (in the plane), green");
const OPT_TRUTH: Control = ("the truth", r"the $\beta^*$ the data were made from: a green ring in the plane, a green mark on each bar");
const OPT_ANSWERS: Control = ("the shortest fit and the least sum", r"the exact fit nearest 0 (blue) and the exact fit of least $\sum_i |\beta_i|$ (rose)");
const OPT_SHAPES: Control = ("the circle and the diamond", r"in the plane, the circle about 0 that touches the line of fits at the shortest fit, and the diamond $|\beta_1| + |\beta_2| = \text{const}$ that touches it at the least sum");
const OPT_LEVEL: Control = ("what the flow makes least", r"in the plane, the curve $\sum_i q(\beta_i) = \text{const}$ through the flow's end, which touches the line of fits there");
const OPT_LADDER: Control = ("other starts", r"in the plane, the flow's paths from starts of size $\alpha = 10^{-4}, 10^{-3}, 0.01, 0.1, 0.3, 1, 3$");
const OPT_FLOW_END: Control = ("where the flow ends", "a white ring where the flow ends, in the plane; a white mark on each bar");
const OPT_DESCENT: Control = ("descent", "gradient descent's path, a dot at each step, and its point now");
const OPT_FLOW: Control = ("the flow", "gradient flow's path, dashed, and its point now");
const OPT_NAMES: Control = ("names", "the names written on the picture");
const OPT_NUMBERS: Control = ("numbers on the axes", "the numbers along the axes of the plane and of the bars");
const OPT_CHARTS: Control = ("the charts", "the charts of the lens chosen, beside the picture");

struct Trial {
    button: &'static str,
    caption: &'static str,
    set: Setting,
    lens: Lens,
}

/// Data drawn: d inputs, n data points, m weights in use in the truth, a seed; a start
/// α and a step η.
const fn drawn(d: usize, n: usize, m: usize, seed: u64, alpha: f64, eta: f64) -> Setting {
    Setting { d, n, m, seed, noise: 0.0, hand: None, alpha, eta }
}

/// One equation x₁β₁ + x₂β₂ = y, set by hand.
const fn by_hand(x1: f64, x2: f64, y: f64, alpha: f64, eta: f64) -> Setting {
    Setting { d: 2, n: 1, m: 1, seed: 1, noise: 0.0, hand: Some([x1, x2, y]), alpha, eta }
}

/// The equation of the first experiments: β₁ + β₂/2 = 1.
const EQ: [f64; 3] = [1.0, 0.5, 1.0];

const TRIALS: [Trial; 9] = [
    Trial {
        button: "one equation, two weights: a large start",
        caption: r"One equation, $\beta_1 + 0.5\,\beta_2 = 1$: every point of the green line fits it exactly. From $\alpha = 3$ the flow runs straight to the line's point nearest 0, the shortest fit $(0.8, 0.4)$, where the blue circle touches the line: its path stays within 0.0014 of the straight line from 0 to there, and it ends 0.0014 from it, both weights in use. Every weight learns at about the same speed, within 2 % of $\alpha^2 = 9$: plain regression from 0 on a faster clock, fitted (its loss down to 1 % of the start's) at $t = 0.20$. Descent with $\eta = 0.05$ lands beside it, 0.0007 away. The place is sharp: $S = 11.4$ where the flow ends.",
        set: by_hand(EQ[0], EQ[1], EQ[2], 3.0, 0.05),
        lens: Lens::Weights,
    },
    Trial {
        button: "the same, a small start",
        caption: r"The same equation from $\alpha = 0.001$. $\beta$ starts at 0 all the same, but now each weight learns at a speed set by its own size (about $2|\beta_i|$ once it is well past $\alpha^2$): $\beta_1$, on the larger input, gets ahead and stays ahead, and the path runs along the $\beta_1$ axis (never more than 0.0005 from it). The flow ends at $(1.00, 0.0005)$, 0.00056 from $(1, 0)$, the fit of least $|\beta_1| + |\beta_2|$, where the rose diamond touches the line: one weight in use. The dashed white curve, along which $\sum_i q(\beta_i)$ is as at the flow's end, is now nearly that diamond: all round it, its $|\beta_1| + |\beta_2|$ is within 5 % of the diamond's. The faint lines are the flow from $\alpha = 10^{-4}$, 0.001, 0.01, 0.1, 0.3, 1 and 3: their ends are 0.0001, 0.0006, 0.0056, 0.055, 0.16, 0.38 and 0.45 from $(1, 0)$. A small start costs time: fitted by $t = 8.70$, against 0.20.",
        set: by_hand(EQ[0], EQ[1], EQ[2], 1e-3, 0.05),
        lens: Lens::Weights,
    },
    Trial {
        button: "the start as a dial",
        caption: r"Where the flow ends, against the size of the start (top chart): from the shortest fit on the right to the least sum on the left, sliding along the line of fits as $\alpha$ shrinks. For this equation, below $\alpha = 0.1$ its distance to $(1, 0)$ is in proportion to $\alpha$: 0.0551, 0.00558, 0.000559 and 0.0000559 at $\alpha = 0.1$, 0.01, 0.001 and $10^{-4}$. The price (bottom chart): over the same starts the time to fit grows by 2.30 for each tenfold smaller start, from 4.10 to 11.00, which is $\ln 10$: while it is small, $\beta_1$ grows about like $\alpha^2 e^{2|g_1| t}$, and $g_1 = -1$ at the start. Drag the line of this start (or the slider) to turn the dial.",
        set: by_hand(EQ[0], EQ[1], EQ[2], 0.1, 0.05),
        lens: Lens::Dial,
    },
    Trial {
        button: "twelve weights, five data points: a large start",
        caption: r"Twelve weights and five data points, made from a truth with 2 weights in use (the green lines across the bars; the flow's bars are white, descent's cyan). From $\alpha = 3$ every weight moves at once and the flow ends 0.0030 from the shortest fit, with 9 of the 12 weights in use: 0.674 from the truth, about as far as the shortest fit is (0.676). It is fitted by $t = 0.12$, and ends in a sharp place: $S = 37.4$.",
        set: drawn(12, 5, 2, 26, 3.0, 0.01),
        lens: Lens::Truth,
    },
    Trial {
        button: "twelve weights: a small start",
        caption: r"The same data from $\alpha = 0.001$. The weights wait near 0, then rise one at a time: $\beta_1$ is half-way to its end at $t = 3.2$, $\beta_{11}$ at $t = 8.9$, and the rest stay near 0. The flow ends with 2 of the 12 weights in use, 0.00038 from the truth: here the fit of least $\sum_i |\beta_i|$ is the truth itself, and the only one. Descent with $\eta = 0.1$ ends a little farther from the truth, 0.00048. It is fitted by $t = 9.6$, and the place is flatter: $S = 4.57$.",
        set: drawn(12, 5, 2, 26, 1e-3, 0.1),
        lens: Lens::Weights,
    },
    Trial {
        button: "the price of a small start",
        caption: r"The time to fit against the start's size (bottom chart): each tenfold smaller start costs about the same time more, 2.81, 2.78 and 2.78 from $\alpha = 0.1$ down to $10^{-4}$ (from 3.99 to 12.37; from $\alpha = 3$ it takes 0.12): on this data it grows like $\ln(1/\alpha)$ over that range. What it buys on this data (middle chart; with seed 1 the gap closes far more slowly): the gap to the truth shrinks about fifteenfold for each tenfold smaller start, 0.081, 0.0056, 0.00038 and 0.000026 at $\alpha = 0.1$, 0.01, 0.001 and $10^{-4}$, like a power of $\alpha$ ($\alpha^{1.17}$ over that range). Descent's ends with $\eta = 0.1$ (the dots) are a little farther from the truth: 0.000036 at $\alpha = 10^{-4}$, against the flow's 0.000026.",
        set: drawn(12, 5, 2, 26, 1e-3, 0.1),
        lens: Lens::Dial,
    },
    Trial {
        button: "a truth with every weight in use",
        caption: r"A truth with all 12 weights in use. The small start still ends with few weights in use (5, within 0.053 of the least sum), and that is now the worse guess: 3.60 from the truth, against 1.65 for the shortest fit, which the flow from $\alpha = 3$ ends 0.028 from (1.66 from the truth). On the middle chart the flow's end comes nearer the truth the larger the start, all the way. A small start is not better in itself: it prefers fits with few weights in use, which can help when the truth is one (the next experiment shows it need not).",
        set: drawn(12, 5, 12, 7, 1e-3, 0.1),
        lens: Lens::Dial,
    },
    Trial {
        button: "too few data for the truth",
        caption: r"Three data points for a truth with 2 weights in use: too few. The fit of least $\sum_i |\beta_i|$ is here not the truth: it uses 3 other weights, with a sum of 0.756 against the truth's 2.19, and is 1.65 from it. The small start finds it all the same (the flow ends 0.0057 from it), farther from the truth than the shortest fit is (1.47). The weights switch on one at a time: $\beta_8$ is half-way to its end at $t = 4.2$, and the loss then waits at about 1 % of the start's (1.18 %, 1.15 % and 1.11 % at $t = 10$, 20 and 30) until $\beta_3$ comes (half-way at $t = 54$), and $\beta_2$ last (at 100).",
        set: drawn(12, 3, 2, 6, 1e-3, 0.1),
        lens: Lens::Weights,
    },
    Trial {
        button: "a longer step",
        caption: r"Descent with $\eta = 0.4$ from $\alpha = 0.001$: where the flow ends $S = 4.57$, under $2/\eta = 5$, so descent can rest near there. Each step multiplies each input's $w_{1i}^2 - w_{2i}^2$ by $1 - \eta^2 g_i^2$, the most where the gradient is large: for $\beta_1$, learned first, it ends under $10^{-4}$ of $\alpha^2$, for $\beta_{11}$ at 0.049 of it. Descent's end is near the flow's but not at it: 0.00089 from the truth against the flow's 0.00038, $\sum_i |\beta_i| = 1.8835$ against 1.8830. On this data a longer step leaves descent's end a little farther from the truth, not nearer: with $\eta = 0.01$, 0.1, 0.2, 0.3 and 0.4 it ends 0.00039, 0.00048, 0.00060, 0.00074 and 0.00089 from it, each with 2 weights in use. When the charts' time runs out, at $t = 16.1$, both runs are still creeping on: descent, after its 40 steps, is 0.0037 from the truth, the flow 0.0021. With $\eta = 0.5$, $2/\eta = 4$ is under 4.57 and descent cannot rest there: in that run it is still moving at $t = 400$, 0.64 from the truth with 6 weights in use.",
        set: drawn(12, 5, 2, 26, 1e-3, 0.4),
        lens: Lens::Kept,
    },
];

/// The experiment the scene opens with.
const OPENING: usize = 1;

/// How long a hand must rest before what waits for it (the dial, the sharpness, the
/// charts' ranges) is done.
const HAND_REST: f64 = 0.25;
/// How fast the moving points follow where the film has them: each of two eases covers
/// two thirds of the way in this many seconds; and how fast they glide there after the
/// film has jumped.
const DOTS_FOLLOW: f64 = 0.035;
const CATCH_UP: f64 = 0.1;
/// A run is played in this many seconds of the scene's time.
const FILM_SECONDS: f64 = 8.0;

// ----- where things go ---------------------------------------------------------------------------

/// Where everything goes in a window, in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    /// A phone's: everything one under another, in smaller type.
    narrow: bool,
    /// Room for the main picture alone.
    compact: bool,
    /// Text sizes: headings, words, small print.
    big: f32,
    text: f32,
    small: f32,
    /// The heading's top-left corner, and how wide it may be.
    head: Vec2,
    head_width: f32,
    /// The main picture: the plane of (β₁, β₂), or the bars; and the room under it (for
    /// what each run comes to), where there is any.
    main: Rect,
    under: Rect,
    /// The film's buttons: play or pause, one step, from the start.
    film: [Rect; 3],
    /// The lenses' buttons, and the room the lens is drawn in.
    tabs: [Rect; 7],
    lens: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 720.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.5) };
        let side = if narrow { 8.0 } else { 18.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 12.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(-4000.0, -4000.0, -3999.0, -3999.0);
        let head_h = if narrow { 36.0 } else { 46.0 };
        // (room left of a chart for its numbers, and below it)
        let (left, below) = (if narrow { 34.0 } else { 40.0 }, if narrow { 20.0 } else { 24.0 });
        let mut lay = Layout { view, narrow, compact: false, big, text, small, head: Vec2::new(side, top), head_width: view.x - 2.0 * side, main: none, under: none, film: [none; 3], tabs: [none; 7], lens: none };
        let tall = view.y - top;
        let compact = if narrow { tall < 560.0 || view.x < 300.0 } else { tall < 440.0 };
        if compact {
            lay.compact = true;
            (lay.narrow, lay.big, lay.text, lay.small) = (true, 13.0, 11.5, 10.5);
            let y0 = top + 36.0;
            let s = (view.x - 2.0 * side - 34.0).min(view.y - y0 - 22.0).max(20.0);
            let x0 = side + 34.0 + ((view.x - 2.0 * side - 34.0 - s) * 0.5).max(0.0);
            lay.main = r(x0, y0, x0 + s, y0 + s);
            return lay;
        }
        let row = |x0: f32, x1: f32, y: f32, h: f32, k: usize, gap: f32| -> Vec<Rect> { plot::even_row(k, x0, x1, y, h, gap) };
        let get = |v: &[Rect], i: usize| v.get(i).copied().unwrap_or(none);
        if narrow {
            // the picture on top, then the film's buttons, the tabs in two rows, and the lens
            let x1 = view.x - side;
            let y0 = top + head_h;
            let rest = below + 8.0 + 26.0 + 2.0 * 26.0 + 8.0 + 190.0;
            let s = (x1 - side - left).min(0.46 * tall).min(view.y - y0 - rest).max(60.0);
            let x0 = side + left + ((x1 - side - left - s) * 0.5).max(0.0);
            lay.main = r(x0, y0, x0 + s, y0 + s);
            let by = lay.main.1.y + below + 8.0;
            let film = row(side, x1, by, 24.0, 3, 4.0);
            lay.film = [get(&film, 0), get(&film, 1), get(&film, 2)];
            let ty = by + 24.0 + 6.0;
            let first = row(side, x1, ty, 22.0, 4, 4.0);
            let second = row(side, x1, ty + 26.0, 22.0, 3, 4.0);
            lay.tabs = [get(&first, 0), get(&first, 1), get(&first, 2), get(&first, 3), get(&second, 0), get(&second, 1), get(&second, 2)];
            lay.lens = r(side, ty + 26.0 + 22.0 + 8.0, x1, view.y - 12.0);
            lay.head_width = x1 - side;
            return lay;
        }
        // the picture on the left; on the right, the film's buttons, the tabs and the lens
        let y0 = top + head_h + 8.0;
        let avail = view.y - y0 - below - 10.0;
        let s = avail.min(0.5 * view.x - side - left - 16.0).max(80.0);
        lay.main = r(side + left, y0, side + left + s, y0 + s);
        lay.head_width = s + left;
        let uy = lay.main.1.y + below + 14.0;
        if view.y - 10.0 - uy >= 60.0 {
            lay.under = r(side, uy, lay.main.1.x, view.y - 10.0);
        }
        let (rx0, rx1) = (lay.main.1.x + 30.0, view.x - side);
        let film = row(rx0, rx1, top, 26.0, 3, 6.0);
        lay.film = [get(&film, 0), get(&film, 1), get(&film, 2)];
        let ty = top + 26.0 + 10.0;
        // (the tabs in one row where they fit, else in two)
        if rx1 - rx0 >= 7.0 * 78.0 {
            let tabs = row(rx0, rx1, ty, 26.0, 7, 4.0);
            lay.tabs = std::array::from_fn(|i| get(&tabs, i));
            lay.lens = r(rx0, ty + 26.0 + 12.0, rx1, view.y - 10.0);
        } else {
            let first = row(rx0, rx1, ty, 24.0, 4, 4.0);
            let second = row(rx0, rx1, ty + 28.0, 24.0, 3, 4.0);
            lay.tabs = [get(&first, 0), get(&first, 1), get(&first, 2), get(&first, 3), get(&second, 0), get(&second, 1), get(&second, 2)];
            lay.lens = r(rx0, ty + 28.0 + 24.0 + 12.0, rx1, view.y - 10.0);
        }
        lay
    }
}

// ----- the scene ---------------------------------------------------------------------------------

pub struct ProdDiag {
    /// What is asked for; the run shown; and the run being worked out for what is asked
    /// for, if that is not the one shown (with whether a button asked: its film then plays
    /// from the start).
    set: Setting,
    run: Run,
    next: Option<(Run, bool)>,
    /// A button's setting is coming in: the old picture's runs are taken away, the new
    /// run is worked out, the moving points glide back to the start, and only then does
    /// its film play.
    waiting: bool,
    lens: Lens,
    look: Look,
    /// The film: the time shown, from 0 to the run's horizon.
    film: Film,
    ladder: Ladder,
    dial: Dial,
    sharp: Sharp,
    /// The scene's clock (seconds of real time), and when a hand last moved a setting.
    clock: f64,
    hand_at: f64,
    /// Descent's products and the flow's, as drawn, following where the film has them
    /// through two eases; and the film's time as drawn (the line of "now" on the charts).
    drawn: [Vec<f64>; 2],
    between: [Vec<f64>; 2],
    time_drawn: [f64; 2],
    /// The film has jumped: the points glide to where it has them more slowly.
    catching: bool,
    /// The marks of the truth, the shortest fit, the least sum and where the flow ends (d
    /// numbers each, one after the other), as drawn: gliding to where they are, since a hand
    /// can move them by steps (the least sum jumps from one axis to the other as the line
    /// of fits turns past a diagonal).
    marks: plot::Glide,
    marks_moving: bool,
    /// The charts' ranges, gliding to what the run asks for.
    ranges: plot::Glide,
    ranges_moving: bool,
    /// The ranges the run shown asks for, worked out once a frame (`goal`).
    goal_now: [f32; RANGES],
    last_goal: [f32; RANGES],
    /// The level curve of Σq through the flow's end, kept for the run it was drawn for (its
    /// size of start and its end).
    level_curve: Option<(LevelKey, Vec<[f64; 2]>)>,
    axes: [Axis; 16],
    labels: [Labels; 4],
    labels_moving: bool,
}

// (which `Labels` is for what)
const L_MAIN: usize = 0;
const L_TOP: usize = 1;
const L_MID: usize = 2;
const L_LOW: usize = 3;

// (the charts' ranges, by place in `ranges`)
const R_T: usize = 0;
const R_MAIN: usize = 1;
const R_W: usize = 2;
const R_LOSS: usize = 4;
const R_SUM: usize = 6;
const R_LEN: usize = 7;
const R_TRUTH: usize = 8;
const R_KEPT: usize = 9;
const R_SHARP: usize = 10;
const R_DW: usize = 11;
const R_DD: usize = 13;
const R_DT: usize = 14;
const RANGES: usize = 15;

/// The least round number of the ladder 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 (times a power of
/// ten) at or above `v`: the top of a range, which keeps still while what is in it moves
/// a little.
fn round_up(v: f64) -> f64 {
    if !(v.is_finite() && v > 0.0) {
        return 1.0;
    }
    let p = 10f64.powf(v.log10().floor());
    for m in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0] {
        if m * p >= v * (1.0 - 1e-12) {
            return m * p;
        }
    }
    10.0 * p
}

impl ProdDiag {
    fn new() -> ProdDiag {
        let t = &TRIALS[OPENING];
        let set = t.set.kept();
        let mut run = Run::new(set);
        run.finish();
        let mut film = Film::new(run.horizon, FILM_SECONDS);
        film.play();
        let d = run.data.d();
        let mut s = ProdDiag {
            set,
            run,
            next: None,
            waiting: false,
            lens: t.lens,
            look: Look::FULL,
            film,
            ladder: Ladder::default(),
            dial: Dial::default(),
            sharp: Sharp::default(),
            clock: 0.0,
            hand_at: f64::NEG_INFINITY,
            drawn: [vec![0.0; d], vec![0.0; d]],
            between: [vec![0.0; d], vec![0.0; d]],
            time_drawn: [0.0; 2],
            catching: false,
            marks: plot::Glide::default(),
            marks_moving: false,
            ranges: plot::Glide::default(),
            ranges_moving: false,
            goal_now: [0.0; RANGES],
            last_goal: [0.0; RANGES],
            level_curve: None,
            axes: [Axis::default(); 16],
            labels: Default::default(),
            labels_moving: false,
        };
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        s.ladder.work(&s.set, &s.run.data, &unlimited);
        let goal = s.goal();
        s.ranges.snap(&goal);
        s.goal_now = goal;
        let marks = s.mark_targets();
        s.marks.snap(&marks);
        s
    }

    /// Where the marks are (see `marks`): the truth, the shortest fit, the least sum, where
    /// the flow ends; 0 for one that is not there.
    fn mark_targets(&self) -> Vec<f32> {
        let data = &self.run.data;
        let d = data.d();
        let least = data.least.as_ref().map(|l| &l.beta);
        [data.truth.as_ref(), data.shortest.as_ref(), least, self.run.flow_end.as_ref()]
            .iter()
            .flat_map(|b| (0..d).map(move |i| b.and_then(|b| b.get(i)).copied().filter(|v| v.is_finite()).unwrap_or(0.0) as f32))
            .collect()
    }

    /// Mark `which` as drawn (0 the truth, 1 the shortest fit, 2 the least sum, 3 where the
    /// flow ends), if it is there.
    fn mark(&self, which: usize) -> Option<Vec<f64>> {
        let data = &self.run.data;
        let there = match which {
            0 => data.truth.is_some(),
            1 => data.shortest.is_some(),
            2 => data.least.is_some(),
            _ => self.run.flow_end.is_some(),
        };
        let d = data.d();
        there.then(|| (0..d).map(|i| self.marks.get(which * d + i) as f64).collect())
    }

    /// Set up experiment `k` of `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.lens = t.lens;
        self.ask(t.set, true);
    }

    /// A setting asked for: by a button (its film then plays from the start once it is
    /// worked out), or by a hand (the whole run is then shown at once).
    fn ask(&mut self, set: Setting, button: bool) {
        let set = set.kept();
        if button {
            self.waiting = true;
            self.catching = true;
            self.film = Film::new(self.run.horizon, FILM_SECONDS);
        } else {
            self.hand_at = self.clock;
            self.waiting = false;
        }
        if set == self.run.set {
            self.set = set;
            self.next = None;
            return;
        }
        if set == self.set && self.next.is_some() {
            if let Some(next) = self.next.as_mut() {
                next.1 |= button;
            }
            return;
        }
        self.set = set;
        self.next = Some((Run::new(set), button));
    }

    fn hand_moving(&self) -> bool {
        self.clock - self.hand_at < HAND_REST
    }

    /// The time the film shows.
    fn now(&self) -> f64 {
        self.film.at()
    }

    /// Where the film has descent's products and the flow's.
    fn targets(&self) -> [Vec<f64>; 2] {
        if self.waiting {
            // (both start at β = 0)
            let d = self.run.data.d();
            return [vec![0.0; d], vec![0.0; d]];
        }
        let t = self.now();
        [self.run.desc_at(t), self.run.flow_at(t)]
    }

    /// Play, pause, or (at the end) play again from the start.
    fn play(&mut self) {
        if !self.waiting {
            self.film.click();
        }
    }

    /// One step of descent on, paused.
    fn step_once(&mut self) {
        if self.waiting {
            return;
        }
        let eta = self.run.set.eta;
        let k = (self.film.at() / eta + 1e-9).floor() + 1.0;
        self.film.pause();
        self.film.seek((k * eta).min(self.run.horizon));
    }

    fn restart(&mut self) {
        if !self.waiting {
            self.film.restart();
            self.catching = true;
        }
    }

    /// The work the lens shown needs (and the ladder, in the plane), for the run shown.
    fn working(&self) -> bool {
        let s = &self.run.set;
        !self.ladder.done(s)
            || match self.lens {
                Lens::Dial => !self.dial.done(s),
                Lens::Sharp => !self.sharp.done(&self.run),
                _ => false,
            }
    }

    /// Move everything on: `dt` seconds of the scene's time (the film) and `real_dt` of
    /// the clock's (work and glides go by the clock, so that they are seen through even
    /// while the scene's time stands still).
    fn advance(&mut self, dt: f32, real_dt: f32) {
        self.clock += real_dt.max(0.0) as f64;
        // the run asked for, a slice at a time; shown once it is all there
        if let Some((mut next, button)) = self.next.take() {
            next.work(&crate::clock::frame_budget(real_dt, 0.006));
            if next.done() {
                self.run = next;
                self.film = Film::new(self.run.horizon, FILM_SECONDS);
                if !button {
                    self.film.seek(self.run.horizon);
                }
                self.catching = true;
                let d = self.run.data.d();
                if self.drawn[0].len() != d {
                    // (another number of weights: everything starts where the run does)
                    self.drawn = [vec![0.0; d], vec![0.0; d]];
                    self.between = self.drawn.clone();
                }
            } else {
                self.next = Some((next, button));
            }
        }
        let resting = !self.hand_moving();
        if resting && self.next.is_none() {
            let budget = crate::clock::frame_budget(real_dt, 0.004);
            self.ladder.work(&self.run.set, &self.run.data, &budget);
            match self.lens {
                Lens::Dial => self.dial.work(&self.run.set, &self.run.data, &budget),
                Lens::Sharp => self.sharp.work(&self.run, &budget),
                _ => {}
            }
        }
        // (the charts' ranges hold still while a hand moves a setting: a range that moved
        // under a chart drawn a column of pixels at a time would make its columns jump)
        let goal = self.goal();
        self.goal_now = goal;
        self.ranges_moving = resting && self.ranges.follow(&goal, real_dt, false);
        let marks = self.mark_targets();
        if self.waiting {
            self.marks.snap(&marks);
            self.marks_moving = false;
        } else {
            self.marks_moving = self.marks.follow(&marks, real_dt, false);
        }
        // (once the new run is there, the points are back at the start and the charts' ranges
        // are the new run's, its film plays)
        if self.waiting && self.next.is_none() && !self.dots_moving() && !self.ranges_moving && self.ranges.shown[..] == goal[..] {
            self.waiting = false;
            self.film = Film::new(self.run.horizon, FILM_SECONDS);
            self.film.play();
        }
        self.film.advance(dt);
        // the points, and the time, follow where the film has them
        let to = self.targets();
        let tau = if self.catching { CATCH_UP } else { DOTS_FOLLOW };
        let k = 1.0 - (-(real_dt.max(0.0) as f64) / tau).exp();
        let mut apart = 0.0f64;
        for i in 0..2 {
            for j in 0..to[i].len().min(self.drawn[i].len()) {
                self.between[i][j] += (to[i][j] - self.between[i][j]) * k;
                self.drawn[i][j] += (self.between[i][j] - self.drawn[i][j]) * k;
                apart = apart.max((to[i][j] - self.between[i][j]).abs()).max((to[i][j] - self.drawn[i][j]).abs());
            }
        }
        let t = self.now();
        self.time_drawn[0] += (t - self.time_drawn[0]) * k;
        self.time_drawn[1] += (self.time_drawn[0] - self.time_drawn[1]) * k;
        let late = (t - self.time_drawn[0]).abs().max((t - self.time_drawn[1]).abs()) / self.run.horizon.max(1e-9);
        let scale = 1e-4 * (1.0 + self.ranges.get(R_MAIN) as f64);
        // (exactly there in the end; and where a run went far, at once)
        if (apart < scale && late < 1e-4) || !apart.is_finite() || !late.is_finite() || apart > 1e3 {
            self.drawn = to.clone();
            self.between = to;
            self.time_drawn = [t; 2];
            if !self.hand_moving() {
                self.catching = false;
            }
        }
    }

    fn dots_moving(&self) -> bool {
        let to = self.targets();
        self.drawn != to || self.between != self.drawn || self.time_drawn != [self.now(); 2]
    }

    fn at_rest(&self) -> bool {
        self.next.is_none() && !self.waiting && !self.film.playing && !self.dots_moving() && !self.marks_moving && !self.ranges_moving && !self.labels_moving && !self.working() && !self.hand_moving()
    }

    /// The charts' ranges as the run shown asks for them.
    fn goal(&self) -> [f32; RANGES] {
        let run = &self.run;
        let data = &run.data;
        let mut out = [0.0f64; RANGES];
        out[R_T] = run.horizon.max(1e-6);
        let keep = |v: f64| v.is_finite() && v.abs() < 1e3;
        let sm = run.summary();
        out[R_MAIN] = round_up(1.2 * sm.most.max(0.1));
        let pad = 0.08 * (sm.hi - sm.lo).max(0.1);
        out[R_W] = sm.lo - pad;
        out[R_W + 1] = sm.hi + pad;
        // the loss, from the start's down to where the runs get (log₁₀)
        let l0 = data.start_loss;
        if l0 > 0.0 {
            out[R_LOSS] = (sm.least_loss.max(1e-14 * l0).log10().floor()).max(l0.log10() - 14.0);
            out[R_LOSS + 1] = l0.log10().ceil().max(out[R_LOSS] + 1.0);
        } else {
            (out[R_LOSS], out[R_LOSS + 1]) = (-2.0, 0.0);
        }
        out[R_SUM] = round_up(1.1 * sm.sum.max(0.1));
        out[R_LEN] = round_up(1.1 * sm.len.max(0.1));
        out[R_TRUTH] = round_up(1.1 * sm.far.max(0.1));
        out[R_KEPT] = sm.kept_low.max(-1.5);
        // the sharpness: the runs', where known, and 2/η where it is near them
        let mut sharp = run.flow_end_sharpness().unwrap_or(0.0);
        if self.sharp.done(run) {
            sharp = self.sharp.flow.iter().chain(&self.sharp.desc).copied().filter(|v| v.is_finite() && *v < 1e6).fold(sharp, f64::max);
        }
        let limit = 2.0 / run.set.eta;
        out[R_SHARP] = round_up(1.12 * sharp.max(if limit < 2.5 * sharp.max(0.1) { limit } else { 0.0 }).max(0.1));
        // the dial
        let (mut dlo, mut dhi, mut dfar, mut dtime) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        // (the dial measures distances from the truth, or with none, from the least sum)
        let reference = data.truth.clone().or_else(|| data.least.as_ref().map(|l| l.beta.clone()));
        if self.dial.fits(&run.set) {
            for e in self.dial.ends.iter().flatten() {
                for v in e.iter().copied().filter(|v| keep(*v)) {
                    dlo = dlo.min(v);
                    dhi = dhi.max(v);
                }
                if let Some(t) = reference.as_ref() {
                    dfar = dfar.max(distance(e, t));
                }
            }
            for t in self.dial.times.iter().flatten() {
                dtime = dtime.max(*t);
            }
            if self.dial.eta == run.set.eta {
                for (e, fit) in self.dial.desc.iter() {
                    if let (Some(e), Some(t)) = (e, reference.as_ref()) {
                        dfar = dfar.max(distance(e, t));
                    }
                    if let Some(k) = fit {
                        dtime = dtime.max(*k as f64 * run.set.eta);
                    }
                }
            }
        }
        for b in [data.shortest.as_ref(), data.least.as_ref().map(|l| &l.beta)].into_iter().flatten() {
            for v in b.iter().copied().filter(|v| keep(*v)) {
                dlo = dlo.min(v);
                dhi = dhi.max(v);
            }
            if let Some(t) = reference.as_ref() {
                dfar = dfar.max(distance(b, t));
            }
        }
        let pad = 0.08 * (dhi - dlo).max(0.1);
        out[R_DW] = dlo - pad;
        out[R_DW + 1] = dhi + pad;
        out[R_DD] = round_up(1.1 * dfar.max(0.1));
        out[R_DT] = round_up(1.1 * dtime.max(1.0));
        out.map(|v| if v.is_finite() { v as f32 } else { 0.0 })
    }

    /// The ranges the axes take their ticks from: those the charts are gliding to.
    /// (while a hand moves a setting, and the ranges hold still, the ranges as they are)
    fn axes_goal(&self) -> [f32; RANGES] {
        if self.hand_moving() {
            std::array::from_fn(|i| self.ranges.get(i))
        } else {
            self.goal_now
        }
    }

    /// A chart's range of values, as drawn and as it is gliding to.
    fn range(&self, lo: usize, hi: usize) -> ([f64; 2], [f64; 2]) {
        let goal = self.axes_goal();
        let now = |i: usize| self.ranges.get(i) as f64;
        ([now(lo), now(hi)], [goal[lo] as f64, goal[hi] as f64])
    }
}

// ----- kinds of line and dot, and drawing helpers -------------------------------------------------

use plot::{AXES, BUTTONS, CURVES, MARKS, OWN};

/// The kinds of line whose number of points changes, each on its own: the level curve of
/// Σq, the lines of fits, the circle and the diamond, the ladder of starts, the flow
/// (dashed: in the plane and on the charts), descent's path in the plane, descent's
/// curves on the charts (two kinds), guides across the charts, the labels' leaders, the
/// marks on the bars, the dial's curves, the rings round marks.
const LEVEL_K: u8 = OWN;
const FITS_K: u8 = OWN + 1;
const SHAPES_K: u8 = OWN + 2;
const LADDER_K: u8 = OWN + 3;
const FLOW_K: u8 = OWN + 4;
const DESC_K: u8 = OWN + 5;
const DESC_CHART: u8 = OWN + 6;
const DESC_CHART2: u8 = OWN + 7;
const GUIDES: u8 = OWN + 8;
const LEADERS: u8 = OWN + 9;
const BAR_MARKS: u8 = OWN + 10;
const DIAL_K: u8 = OWN + 11;
const RINGS: u8 = OWN + 12;
/// The kinds of dot: descent's steps in the plane, the moving points, single marks, the
/// dial's points.
const D_ITER: u8 = 0;
const D_MOVING: u8 = 1;
const D_MARK: u8 = 2;
const D_DIAL: u8 = 3;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, BUTTONS, LEVEL_K, FITS_K, SHAPES_K, LADDER_K, FLOW_K, DESC_K, DESC_CHART, DESC_CHART2, GUIDES, LEADERS, BAR_MARKS, DIAL_K, RINGS],
        &[CURVES],
        &[D_ITER, D_MOVING, D_MARK, D_DIAL],
    );
}

/// Somewhere off the picture: what is not drawn this frame waits here, unseen, keeping
/// its place in its batch.
const AWAY: Vec2 = Vec2::new(-4000.0, -4000.0);

/// A line through screen points, each with how much it is seen (0 to 1), in the batch of
/// `kind`: always as many points as given, so that the batch keeps its count. A point
/// that is not a number is a gap: it waits, unseen, where the line last was.
fn seen_line(f: &mut Frame, kind: u8, pts: &[(Vec2, f32)], width: f32, color: Color) {
    let mut last = pts.iter().map(|q| q.0).find(|p| p.is_finite()).unwrap_or(AWAY);
    let placed: Vec<(Vec3, Color, bool)> = pts
        .iter()
        .map(|(p, s)| {
            if p.is_finite() && s.is_finite() {
                last = *p;
                (f.hud(*p), color.a(color.0[3] as f32 / 255.0 * s.clamp(0.0, 1.0)), false)
            } else {
                (f.hud(last), Color::CLEAR, true)
            }
        })
        .collect();
    let batch = plot::apart(f, kind, false);
    batch.brk();
    for (p, c, gap) in placed {
        batch.push(p, width, c);
        if gap {
            batch.brk();
        }
    }
    batch.brk();
}

/// Points of a chart on the screen, those beyond its rectangle pressed against its edge
/// and unseen; `seen` says how much each of the rest is seen.
fn pressed(p: &Plot, pts: impl IntoIterator<Item = ([f64; 2], f32)>) -> Vec<(Vec2, f32)> {
    let (lo, hi) = (p.rect.0, p.rect.1);
    pts.into_iter()
        .map(|(w, seen)| {
            let at = p.at(w[0], w[1]);
            if !at.is_finite() {
                return (Vec2::NAN, 0.0);
            }
            let inside = plot::within(at, p.rect, 0.5);
            (at.max(lo).min(hi), if inside { seen } else { 0.0 })
        })
        .collect()
}

/// The dashes: so many pixels to a dash and its gap, and the dash's share.
const DASH: f32 = 9.0;
const DASH_ON: f32 = 5.5;

/// The same line as exactly `n` points spread evenly along its length on the screen, and
/// dashed: lit for DASH_ON of every DASH pixels along it. Always `n` points, so the batch
/// keeps its count however the line lies.
fn dashed_even(f: &mut Frame, kind: u8, pts: &[(Vec2, f32)], n: usize, width: f32, color: Color) {
    let n = n.max(2);
    let mut along = Vec::with_capacity(pts.len());
    let mut total = 0.0f32;
    for (k, (p, _)) in pts.iter().enumerate() {
        if k > 0 {
            let d = (*p - pts[k - 1].0).length();
            if d.is_finite() {
                total += d;
            }
        }
        along.push(total);
    }
    if total.is_nan() || total <= 1e-3 || pts.len() < 2 {
        seen_line(f, kind, &vec![(AWAY, 0.0); n], width, Color::CLEAR);
        return;
    }
    let mut out = Vec::with_capacity(n);
    let mut j = 0usize;
    for k in 0..n {
        let s = total * k as f32 / (n - 1) as f32;
        while j + 2 < pts.len() && along[j + 1] < s {
            j += 1;
        }
        let (a, b) = (pts[j], pts[j + 1]);
        let span = along[j + 1] - along[j];
        let t = if span > 0.0 { ((s - along[j]) / span).clamp(0.0, 1.0) } else { 0.0 };
        let at = a.0.lerp(b.0, t);
        let seen = if a.0.is_finite() && b.0.is_finite() { a.1 + (b.1 - a.1) * t } else { 0.0 };
        let lit = if s.rem_euclid(DASH) < DASH_ON { 1.0 } else { 0.0 };
        out.push((at, seen * lit));
    }
    seen_line(f, kind, &out, width, color);
}

/// A line of `n` points off the picture, in the batch of `kind`.
fn away_line(f: &mut Frame, kind: u8, n: usize) {
    seen_line(f, kind, &vec![(AWAY, 0.0); n.max(2)], 1.0, Color::CLEAR);
}

/// One dot in dot batch `k`, off the picture when it is not a number or lies beyond the
/// rectangle `within`.
fn dot_in(f: &mut Frame, k: u8, at: Vec2, within: Rect, size: f32, color: Color) {
    let (at, color) = if at.is_finite() && plot::within(at, within, 0.5) { (at, color) } else { (AWAY, Color::CLEAR) };
    let p = f.hud(at);
    plot::dot_batch(f, k).push(p, size, color);
}

/// A ring of 17 points round a screen point, in the batch of `kind`.
fn ring(f: &mut Frame, kind: u8, at: Vec2, radius: f32, within: Rect, width: f32, color: Color) {
    let seen = if at.is_finite() && plot::within(at, within, 0.5) { 1.0 } else { 0.0 };
    let at = if at.is_finite() { at } else { AWAY };
    let pts: Vec<(Vec2, f32)> = (0..=16).map(|k| (at + Vec2::from_angle(k as f32 * TAU / 16.0) * radius, seen)).collect();
    seen_line(f, kind, &pts, width, color);
}

/// A number to at most `decimals` places, without the zeros at its end: 8, 0.25, 6.67.
fn short(v: f64, decimals: usize) -> String {
    let s = num(v, decimals);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// A number for the words: three significant figures (a power of ten in a formula where
/// it is very small or large).
fn n3(v: f64) -> String {
    num_sig(v, 3)
}

/// A size of start, as it is written: 0.001, 3, 10⁻⁴.
fn alpha_words(a: f64) -> String {
    if a < 1e-3 * 0.99 {
        num_sig(a, 2)
    } else {
        short(a, 4)
    }
}

/// Descent's path in the plane is drawn through this many points, and dots at its first
/// ITER_DOTS steps.
const PATH_POINTS: usize = 1600;
const ITER_DOTS: usize = 400;

// ----- the scene's contract -----------------------------------------------------------------------

impl Scene for ProdDiag {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        !self.at_rest()
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("blue dot in the plane: drag the line of fits    yellow dot on the sharpness chart: drag the step    the line of the start on the chart of every start: drag the size    buttons over the picture: click")
    }

    fn link(&self) -> Option<String> {
        let opening = &TRIALS[OPENING];
        if self.set == opening.set.kept() && self.lens == opening.lens && self.look == Look::FULL {
            return None;
        }
        let s = &self.set;
        let mut out = format!("d={}&n={}&m={}&seed={}&noise={}&a={}&eta={}&lens={}", s.d, s.n, s.m, s.seed, s.noise, s.alpha, s.eta, self.lens.tag());
        if let Some([x1, x2, y]) = s.hand {
            out.push_str(&format!("&eq={x1},{x2},{y}"));
        }
        if self.look != Look::FULL {
            out.push_str(&format!("&look={}", self.look.code()));
        }
        Some(out)
    }

    fn open_link(&mut self, state: &str) {
        let mut s = self.set;
        let mut lens = self.lens;
        let mut look = self.look;
        let mut hand = None;
        for part in state.split('&') {
            let Some((key, value)) = part.split_once('=') else { continue };
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            let count = value.parse::<usize>().ok();
            match key {
                "d" => s.d = count.unwrap_or(s.d),
                "n" => s.n = count.unwrap_or(s.n),
                // (`k` in links made before the count was called m)
                "m" | "k" => s.m = count.unwrap_or(s.m),
                "seed" => s.seed = value.parse::<u64>().unwrap_or(s.seed),
                "noise" => s.noise = number.unwrap_or(s.noise),
                "a" => s.alpha = number.unwrap_or(s.alpha),
                "eta" => s.eta = number.unwrap_or(s.eta),
                "eq" => {
                    let v: Vec<f64> = value.split(',').filter_map(|x| x.parse::<f64>().ok()).filter(|x| x.is_finite()).collect();
                    if let [x1, x2, y] = v[..] {
                        hand = Some([x1, x2, y]);
                    }
                }
                "lens" => {
                    if let Some(l) = Lens::ALL.iter().find(|l| l.tag() == value) {
                        lens = *l;
                    }
                }
                "look" => look = Look::from_code(value).unwrap_or(look),
                _ => {}
            }
        }
        s.hand = hand;
        self.lens = lens;
        self.look = look;
        self.ask(s, false);
        // (a link is a fresh visit: nothing waits for a hand to rest)
        self.hand_at = f64::NEG_INFINITY;
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let covered = lay.view.x < 160.0 || lay.view.y < 140.0;
        if !covered {
            self.input(f, &lay);
        }
        self.advance(f.dt, f.real_dt);
        if covered {
            return;
        }
        self.labels_moving = false;
        // (the frame in which the axes' ticks are chosen afresh for new ranges has one more
        // point in the batch of axes, so that `eidos motion` does not take one for another)
        let goal = self.axes_goal();
        if goal != self.last_goal {
            self.last_goal = goal;
            plot::line_of(f, AXES, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
        }
        self.heading(f, &lay);
        if self.run.set.plane() {
            self.draw_plane(f, &lay);
        } else {
            self.draw_bars(f, &lay);
        }
        if !lay.compact {
            self.draw_under(f, &lay);
            self.draw_lens(f, &lay);
        }
    }
}

// ----- input ------------------------------------------------------------------------------------

impl ProdDiag {
    fn main_plot(&self, lay: &Layout) -> Plot {
        let r = self.ranges.get(R_MAIN) as f64;
        if self.run.set.plane() {
            Plot::new(lay.main, [-r, r], [-r, r])
        } else {
            let d = self.run.data.d() as f64;
            let (min, max) = lay.main;
            // (the bars over most of the square, room under them for the key)
            let key = if lay.narrow { 34.0 } else { 40.0 };
            let title = if lay.narrow { 16.0 } else { 20.0 };
            let top = (min.y + title).min(max.y - 1.0);
            Plot::new((Vec2::new(min.x, top), Vec2::new(max.x, (max.y - key).max(top + 20.0))), [0.5, d + 0.5], [-r, r])
        }
    }

    /// The buttons over the picture, and the handles: the line of fits (one equation, two
    /// weights), 2/η on the sharpness chart, α on the chart of every start.
    fn input(&mut self, f: &mut Frame, lay: &Layout) {
        // (the whole picture is the scene's: a drag on it never moves the view)
        if plot::pointer(f).is_some() {
            f.handles.capture();
            f.handles.claim_clicks();
        }
        if !lay.compact {
            if plot::button(f, lay.film[0], self.film.word(), lay.small, false) {
                self.play();
            }
            if plot::button(f, lay.film[1], "one step", lay.small, false) {
                self.step_once();
            }
            if plot::button(f, lay.film[2], "from the start", lay.small, false) {
                self.restart();
            }
            for (k, lens) in Lens::ALL.iter().enumerate() {
                if plot::button(f, lay.tabs[k], lens.word(), lay.small, self.lens == *lens) {
                    self.lens = *lens;
                }
            }
        }
        let data = &self.run.data;
        // the line of fits: drag its point nearest 0 (one equation in two weights)
        if self.run.set.plane() && self.run.set.n == 1 {
            let p = self.main_plot(lay);
            let x = [data.p.x.get(0, 0), data.p.x.get(0, 1)];
            let y = data.p.y.first().copied().unwrap_or(0.0);
            let size = x[0].hypot(x[1]).max(1e-9);
            let foot = [y * x[0] / (size * size), y * x[1] / (size * size)];
            let at = p.at(foot[0], foot[1]).max(p.rect.0).min(p.rect.1);
            if let Some(to) = plot::screen_handle(f, 1, at, SHORTEST) {
                let to = to.max(p.rect.0).min(p.rect.1);
                let o = p.at(0.0, 0.0);
                // (within a few pixels of an axis, on it: a coefficient of exactly 0)
                let snap = |v: f32, axis: f32| if (v - axis).abs() < 4.0 { axis } else { v };
                let to = Vec2::new(snap(to.x, o.x), snap(to.y, o.y));
                let q = [p.x_at(to.x), p.y_at(to.y)];
                let len = q[0].hypot(q[1]);
                // (the line through q at right angles to it; |x| kept; through 0, the
                // direction kept)
                let dir = if len > 1e-6 { [q[0] / len, q[1] / len] } else { [x[0] / size, x[1] / size] };
                let hand = [size * dir[0], size * dir[1], size * len];
                self.ask(Setting { hand: Some(hand), ..self.set }, false);
            }
        }
        if lay.compact || !self.look.charts {
            return;
        }
        match self.lens {
            Lens::Sharp => {
                let charts = Self::stacked(lay, 1);
                if let Some(&(_, rect)) = charts.first() {
                    let (t_hi, s_hi) = (self.ranges.get(R_T) as f64, self.ranges.get(R_SHARP) as f64);
                    let p = Plot::new(rect, [0.0, t_hi], [0.0, s_hi]);
                    let limit = 2.0 / self.set.eta;
                    if limit <= s_hi {
                        if let Some((_, y)) = p.handle(f, 4, 0.94 * t_hi, limit, LIMIT) {
                            if y > 0.0 {
                                self.ask(Setting { eta: 2.0 / y, ..self.set }, false);
                            }
                        }
                    }
                }
            }
            Lens::Dial => {
                let charts = Self::stacked(lay, 3);
                if let Some(&(_, rect)) = charts.first() {
                    let p = Plot::new(rect, [ALPHA_LO.log10(), ALPHA_HI.log10()], [0.0, 1.0]);
                    if let Some((x, _)) = p.handle(f, 5, self.set.alpha.log10(), 0.0, DESCENT) {
                        self.ask(Setting { alpha: 10f64.powf(x), ..self.set }, false);
                    }
                }
            }
            _ => {}
        }
    }

    /// The lens's charts, one under another in its room: each its title's place and its
    /// rectangle (as many as there is room for, at most `n`).
    fn stacked(lay: &Layout, n: usize) -> Vec<(Vec2, Rect)> {
        let (min, max) = lay.lens;
        let fit = ((max.y - min.y) / 190.0).floor().max(1.0) as usize;
        let n = n.min(fit).max(1);
        let (title, left, below, gap) = if lay.narrow { (16.0, 34.0, 20.0, 4.0) } else { (20.0, 40.0, 24.0, 8.0) };
        let each = ((max.y - min.y) - (n - 1) as f32 * gap) / n as f32;
        (0..n)
            .map(|k| {
                let y = min.y + k as f32 * (each + gap);
                let rect = (Vec2::new(min.x + left, y + title), Vec2::new(max.x - 4.0, (y + each - below).max(y + title + 4.0)));
                (Vec2::new(min.x, y), rect)
            })
            .collect()
    }
}

// ----- words --------------------------------------------------------------------------------------

impl ProdDiag {
    /// The equation set by hand, written out: $1\,\beta_1 + 0.5\,\beta_2 = 1$.
    fn equation(h: [f64; 3]) -> String {
        let term = |c: f64, i: usize, first: bool| {
            let sign = if c < 0.0 { "-" } else if first { "" } else { "+" };
            let size = short(c.abs(), 2);
            if size == "1" {
                format!(r"{sign} \beta_{i}")
            } else {
                format!(r"{sign} {size}\,\beta_{i}")
            }
        };
        format!(r"{} {} = {}", term(h[0], 1, true), term(h[1], 2, false), short(h[2], 2))
    }

    /// A point of the plane, written $(β₁, β₂)$.
    fn point(b: &[f64]) -> String {
        tuple(&[b.first().copied().unwrap_or(f64::NAN), b.get(1).copied().unwrap_or(f64::NAN)], 2)
    }

    /// How descent ends, in a few words.
    fn ending_words(run: &Run) -> String {
        match (run.ending, run.desc_lim.as_ref()) {
            (Ending::Thrown(k), _) => format!("descent is thrown off after {} steps", num_count(k)),
            (Ending::Hops, _) => "descent ends hopping between two places".to_string(),
            (Ending::Moving, _) => format!(r"descent is still moving at $t = {}$", short(run.horizon, 2)),
            (Ending::Fits, Some(w)) => {
                let b = w.beta();
                if run.set.plane() {
                    format!(r"descent approaches ${}$", Self::point(&b))
                } else {
                    format!(r"descent approaches {} of {} in use, $\sum_i |\beta_i| = {}$", in_use(&b, IN_USE), run.data.d(), num(size_sum(&b), 2))
                }
            }
            (Ending::Fits, None) => format!(r"descent at $t = {}$: no end found", short(run.horizon, 2)),
        }
    }

    /// Where the flow ends, in a few words.
    fn flow_words(run: &Run) -> String {
        match run.flow_end.as_ref() {
            Some(e) if run.set.plane() => format!(r"the flow approaches ${}$", Self::point(e)),
            Some(e) => format!(r"the flow approaches {} in use, $\sum_i |\beta_i| = {}$", in_use(e, IN_USE), num(size_sum(e), 2)),
            None => "the flow fits nothing exactly".to_string(),
        }
    }

    /// The heading's second line: where the film has got, or how the runs end.
    fn status(&self) -> String {
        if self.next.is_some() {
            return "working out the runs ...".to_string();
        }
        let run = &self.run;
        if run.data.start_loss <= 0.0 {
            return r"$y = 0$: the start fits already, and nothing moves".to_string();
        }
        let t = self.now();
        if self.film.ended() {
            return format!("{}; {}", Self::ending_words(run), Self::flow_words(run));
        }
        let k = (t / run.set.eta + 1e-9).floor() as usize;
        let (d, w) = (run.desc_at(k as f64 * run.set.eta), run.flow_at(t));
        format!(r"$t = {}$: descent after {} steps, loss ${}$; the flow, loss ${}$", num(t, 2), num_count(k), n3(run.data.p.loss(&d)), n3(run.data.p.loss(&w)))
    }

    fn heading(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.run.set;
        let problem = match s.hand {
            Some(h) => format!(r"one equation, ${}$", Self::equation(h)),
            None if s.plane() => format!("{} drawn at random (seed {})", if s.n == 1 { "one equation" } else { "two equations" }, s.seed),
            None => format!(r"$d = {}$ weights, $n = {}$ data points", s.d, s.n),
        };
        let long = format!(r"{problem}, start $\alpha = {}$, step $\eta = {}$", alpha_words(s.alpha), short(s.eta, 4));
        let mid = format!(r"$\alpha = {}$, $\eta = {}$", alpha_words(s.alpha), short(s.eta, 4));
        let line = if f.text_size(&long, lay.big).x <= lay.head_width { long } else { mid };
        f.text_px(lay.head, line, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let status = self.status();
        if !status.is_empty() {
            // (cut to the room there is: the panel says it all)
            let at = lay.head + Vec2::new(0.0, lay.big + 6.0);
            let size = if f.text_size(&status, lay.small).x <= lay.head_width { lay.small } else { lay.small - 1.0 };
            let text = if f.text_size(&status, size).x <= lay.head_width { status } else { status.split(';').next().unwrap_or("").to_string() };
            f.text_px(at, text, size, pal::DIM, Align2::LEFT_TOP);
        }
    }
}

// ----- the plane of (β₁, β₂) ----------------------------------------------------------------------

/// Points of the curve q(β₁) + q(β₂) = `level` (for δ = `kept` in both), `n` of them round
/// it: along each ray from 0 the one point where the sum reaches the level (the sum grows
/// along every ray). Round for a large start, nearly a diamond for a small one.
fn level_curve(kept: f64, level: f64, n: usize) -> Vec<[f64; 2]> {
    let q = |b: [f64; 2]| diagnet::potential(b[0], kept) + diagnet::potential(b[1], kept);
    (0..n)
        .map(|k| {
            let th = std::f64::consts::TAU * k as f64 / (n - 1).max(1) as f64;
            let dir = [th.cos(), th.sin()];
            let (mut lo, mut hi) = (0.0, 1.0);
            while q([hi * dir[0], hi * dir[1]]) < level && hi < 1e6 {
                hi *= 2.0;
            }
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if q([mid * dir[0], mid * dir[1]]) < level {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let r = 0.5 * (lo + hi);
            [r * dir[0], r * dir[1]]
        })
        .collect()
}

impl ProdDiag {
    /// The line of the β fitting equation k exactly (in the plane): its point nearest 0, and
    /// a unit direction along it.
    fn fit_line(data: &Data, k: usize) -> ([f64; 2], [f64; 2]) {
        let x = [data.p.x.get(k, 0), data.p.x.get(k, 1)];
        let y = data.p.y.get(k).copied().unwrap_or(0.0);
        let size2 = x[0] * x[0] + x[1] * x[1];
        if !(size2 > 0.0 && size2.is_finite() && y.is_finite()) {
            return ([f64::NAN; 2], [0.0; 2]);
        }
        ([y * x[0] / size2, y * x[1] / size2], [-x[1] / size2.sqrt(), x[0] / size2.sqrt()])
    }

    /// The stretch of the line foot + s·along inside the square from −r to r both ways: its
    /// two ends' s, if it crosses the square.
    fn inside(foot: [f64; 2], along: [f64; 2], r: f64) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        for c in 0..2 {
            if along[c].abs() > 1e-12 {
                let (a, b) = ((-r - foot[c]) / along[c], (r - foot[c]) / along[c]);
                lo = lo.max(a.min(b));
                hi = hi.min(a.max(b));
            } else if foot[c].abs() > r || !foot[c].is_finite() {
                return None;
            }
        }
        (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
    }

    fn draw_plane(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.main_plot(lay);
        let run = &self.run;
        let data = &run.data;
        let look = self.look;
        let small = lay.small;
        let r = p.x[1];
        // the axes: numbers round the square, and the lines through the origin
        if look.numbers {
            let goal = self.axes_goal()[R_MAIN] as f64;
            self.axes[0].x(f, &p, [-goal, goal], "", small);
            self.axes[1].y(f, &p, [-goal, goal], "", small);
        }
        let o = p.at(0.0, 0.0);
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, o.y), Vec2::new(p.rect.1.x, o.y), 1.0, pal::DIM.a(0.35));
        plot::line_of(f, AXES, Vec2::new(o.x, p.rect.0.y), Vec2::new(o.x, p.rect.1.y), 1.0, pal::DIM.a(0.35));
        // (what the runs and the data draw is taken away while a new setting comes in)
        if self.waiting {
            let [d, w] = &self.drawn;
            dot_in(f, D_MOVING, p.at(d[0], d[1]), p.rect, 11.0, if look.descent { DESCENT } else { Color::CLEAR });
            dot_in(f, D_MOVING, p.at(w[0], w[1]), p.rect, 8.0, if look.flow { FLOW } else { Color::CLEAR });
            return;
        }
        // the lines of fits, one for each equation, as far as they cross the square
        for k in 0..data.p.points() {
            let (foot, along) = Self::fit_line(data, k);
            let pts: Vec<(Vec2, f32)> = match Self::inside(foot, along, r) {
                Some((s0, s1)) => (0..=80).map(|i| s0 + (s1 - s0) * i as f64 / 80.0).map(|s| (p.at(foot[0] + s * along[0], foot[1] + s * along[1]), if look.fits { 1.0 } else { 0.0 })).collect(),
                None => vec![(AWAY, 0.0); 81],
            };
            seen_line(f, FITS_K, &pts, 2.0, TARGET.a(0.85));
        }
        // the circle about 0 through the shortest fit, and the diamond through the least sum
        let shapes = look.shapes();
        let circle = data.shortest.as_ref().map_or(f64::NAN, |b| length(b));
        let pts = pressed(&p, (0..=96).map(|i| (i as f64 * std::f64::consts::TAU / 96.0, shapes)).map(|(th, s)| ([circle * th.cos(), circle * th.sin()], s)));
        seen_line(f, SHAPES_K, &pts, 1.3, SHORTEST);
        let diamond = data.least.as_ref().map_or(f64::NAN, |l| size_sum(&l.beta));
        let corners = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]];
        let pts = pressed(&p, corners.windows(2).flat_map(|w| (0..12).map(move |i| (w[0], w[1], i as f64 / 12.0))).chain(std::iter::once(([1.0, 0.0], [1.0, 0.0], 0.0))).map(|(a, b, s)| ([diamond * (a[0] + (b[0] - a[0]) * s), diamond * (a[1] + (b[1] - a[1]) * s)], shapes)));
        seen_line(f, SHAPES_K, &pts, 1.3, LEAST);
        // what the flow makes least, through where it ends
        let a2 = run.set.alpha * run.set.alpha;
        let level = run.flow_end.as_ref().map_or(f64::NAN, |e| diagnet::potential(e[0], a2) + diagnet::potential(e[1], a2));
        // (240 searches along rays: worked out once for a run)
        let key = (a2.to_bits(), run.flow_end.as_ref().map_or(Vec::new(), |e| e.iter().map(|v| v.to_bits()).collect()));
        if self.level_curve.as_ref().is_none_or(|(k, _)| *k != key) {
            let curve = if level.is_finite() && level > 0.0 { level_curve(a2, level, 240) } else { Vec::new() };
            self.level_curve = Some((key, curve));
        }
        let curve = self.level_curve.as_ref().map(|(_, c)| c.clone()).unwrap_or_default();
        let pts = if curve.len() == 240 { pressed(&p, curve.iter().map(|b| (*b, if look.level { 1.0 } else { 0.0 }))) } else { vec![(AWAY, 0.0); 240] };
        dashed_even(f, LEVEL_K, &pts, 500, 1.2, FLOW.a(0.55));
        // the flow from a ladder of other starts
        let faint = look.ladder();
        let ladder_ready = self.ladder.done(&run.set);
        for i in 0..LADDER.len() {
            let path: Vec<(f64, f64)> = match self.ladder.paths.get(i).filter(|_| ladder_ready) {
                Some(path) if path.len() >= 2 => path.iter().map(|b| (b[0], b[1])).collect(),
                _ => vec![(0.0, 0.0), (0.0, 0.0)],
            };
            p.path_even(f, LADDER_K, path, 200, 1.0, FLOW.a(0.45 * faint));
        }
        // the two runs
        let t = self.now();
        let upto = t / run.horizon.max(1e-12) * RECORDS as f64;
        let flow = pressed(&p, run.flow.iter().enumerate().map(|(j, b)| ([b[0], b[1]], if look.flow { ((upto - j as f64) + 1.0).clamp(0.0, 1.0) as f32 } else { 0.0 })));
        dashed_even(f, FLOW_K, &flow, 900, 1.6, FLOW.a(0.9));
        let steps = run.steps();
        let mut path: Vec<(f64, f64)> = run.first.iter().take(steps + 1).map(|w| (w.w1[0] * w.w2[0], w.w1[1] * w.w2[1])).collect();
        let mut places: Vec<f64> = (0..path.len()).map(|k| k as f64).collect();
        for (k, w) in run.desc.iter().filter(|(k, _)| *k > FIRST_STEPS && *k <= steps) {
            path.push((w.w1[0] * w.w2[0], w.w1[1] * w.w2[1]));
            places.push(*k as f64);
        }
        // (the film's place in the list: steps one by one, then the records)
        let k_now = t / run.set.eta;
        let i = places.partition_point(|k| *k <= k_now);
        let place = if i == 0 {
            0.0
        } else if i >= places.len() {
            (places.len() - 1) as f64
        } else {
            (i - 1) as f64 + (k_now - places[i - 1]) / (places[i] - places[i - 1]).max(1.0)
        };
        p.reveal(f, DESC_K, &path, if look.descent { place } else { -1.0 }, true, PATH_POINTS, 2.0, DESCENT);
        for k in 0..=ITER_DOTS {
            let q = path.get(k).copied().unwrap_or((f64::NAN, f64::NAN));
            let seen = if look.descent && k < path.len() && places[k] == k as f64 { ((k_now - k as f64) + 1.0).clamp(0.0, 1.0) as f32 } else { 0.0 };
            dot_in(f, D_ITER, p.at(q.0, q.1), p.rect, 4.5, DESCENT.a(0.8 * seen));
        }
        // the marks: the shortest fit, the least sum, the truth, where the flow ends
        let at = |b: Option<&Vec<f64>>| b.map_or(Vec2::NAN, |b| p.at(b[0], b[1]));
        let (truth, shortest, least, flow_end) = (self.mark(0), self.mark(1), self.mark(2), self.mark(3));
        let least = least.as_ref();
        dot_in(f, D_MARK, at(least), p.rect, 8.0, if look.answers { LEAST } else { Color::CLEAR });
        if data.p.points() != 1 {
            dot_in(f, D_MARK, at(shortest.as_ref()), p.rect, 8.0, if look.answers { SHORTEST } else { Color::CLEAR });
        } else {
            dot_in(f, D_MARK, AWAY, p.rect, 1.0, Color::CLEAR);
        }
        ring(f, RINGS, at(truth.as_ref()), 7.0, p.rect, 2.0, TARGET.a(if look.truth { 1.0 } else { 0.0 }));
        let done = self.film.ended();
        ring(f, RINGS, at(flow_end.as_ref()), 6.0, p.rect, 1.6, FLOW.a(if look.flow_end && done { 0.9 } else { 0.0 }));
        // where they are now
        let [d, w] = &self.drawn;
        dot_in(f, D_MOVING, p.at(d[0], d[1]), p.rect, 11.0, if look.descent { DESCENT } else { Color::CLEAR });
        dot_in(f, D_MOVING, p.at(w[0], w[1]), p.rect, 8.0, if look.flow { FLOW } else { Color::CLEAR });
        // the names (where there is room for them)
        let mut labels: Vec<Label> = Vec::new();
        if look.names && p.width() >= 160.0 {
            if let (Some(b), true) = (shortest.as_ref(), look.answers) {
                let q = at(Some(b));
                labels.push(Label::new(q + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, "the shortest fit", SHORTEST).or(q + Vec2::new(-10.0, -8.0), Align2::RIGHT_BOTTOM).leader(q).key("shortest"));
            }
            if let (Some(b), true) = (least, look.answers) {
                let q = at(Some(b));
                let words = if data.least.as_ref().is_some_and(|l| l.unique == Some(false)) { r"least $|\beta_1| + |\beta_2|$ (a tie)" } else { r"least $|\beta_1| + |\beta_2|$" };
                labels.push(Label::new(q + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, words, LEAST).or(q + Vec2::new(-10.0, 8.0), Align2::RIGHT_TOP).leader(q).key("least"));
            }
            if let (Some(b), true) = (truth.as_ref(), look.truth) {
                let q = at(Some(b));
                labels.push(Label::new(q + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, "the truth", TARGET).or(q + Vec2::new(-10.0, 8.0), Align2::RIGHT_TOP).leader(q).key("truth"));
            }
            if let (Some(b), true) = (flow_end.as_ref(), look.flow_end && done) {
                let q = at(Some(b));
                labels.push(Label::new(q + Vec2::new(-12.0, -12.0), Align2::RIGHT_BOTTOM, "the flow ends", FLOW).or(q + Vec2::new(12.0, -12.0), Align2::LEFT_BOTTOM).leader(q).key("flow end"));
            }
            if look.fits && data.p.points() == 1 {
                // (the line's name where it leaves the square at its upper end, a little inside)
                let (foot, along) = Self::fit_line(data, 0);
                let inset = r * (1.0 - 14.0 / (0.5 * p.width().max(30.0)) as f64);
                let q = Self::inside(foot, along, inset).map(|(s0, s1)| {
                    let s = if along[1] * s1 >= along[1] * s0 { s1 } else { s0 };
                    p.at(foot[0] + s * along[0], foot[1] + s * along[1])
                });
                if let Some(q) = q {
                    labels.push(Label::new(q + Vec2::new(8.0, 0.0), Align2::LEFT_CENTER, "the exact fits", TARGET).or(q + Vec2::new(-8.0, 0.0), Align2::RIGHT_CENTER).key("fits"));
                }
            }
            if self.look.level && level.is_finite() && done {
                if let Some(b) = curve.get(153) {
                    let q = p.at(b[0], b[1]);
                    labels.push(Label::new(q + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, r"$\sum_i q(\beta_i)$ as at the flow's end", FLOW.a(0.8)).or(q + Vec2::new(6.0, 6.0), Align2::LEFT_TOP).key("level"));
                }
            }
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, o.y - 4.0), Align2::RIGHT_BOTTOM, r"$\beta_1$", pal::DIM).key("b1"));
            labels.push(Label::new(Vec2::new(o.x + 6.0, p.rect.0.y + 2.0), Align2::LEFT_TOP, r"$\beta_2$", pal::DIM).key("b2"));
        }
        let moving = self.labels[L_MAIN].place(f, p.rect, small + 0.5, LEADERS, labels);
        self.labels_moving |= moving;
    }
}

// ----- the bars -------------------------------------------------------------------------------------

impl ProdDiag {
    fn draw_bars(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.main_plot(lay);
        let run = &self.run;
        let data = &run.data;
        let look = self.look;
        let small = lay.small;
        let d = data.d();
        f.text_px(Vec2::new(p.rect.0.x - 36.0, p.rect.0.y - 6.0), r"the weights $\beta_i$, one pair of bars for each input $i$", lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        if look.numbers {
            let goal = self.axes_goal()[R_MAIN] as f64;
            self.axes[0].y(f, &p, [-goal, goal], "", small);
            // the inputs' numbers along the foot (every one where there is room)
            let every = (((d as f32) * 18.0 / p.width().max(1.0)).ceil() as usize).max(1);
            for i in (1..=d).filter(|i| (i - 1) % every == 0) {
                f.text_px(Vec2::new(p.px_x(i as f64), p.rect.1.y + 4.0), i.to_string(), small, pal::DIM, Align2::CENTER_TOP);
            }
        }
        let zero = p.px_y(0.0);
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, zero), Vec2::new(p.rect.1.x, zero), 1.0, pal::DIM.a(0.5));
        // the bars: the flow's (white) and descent's (cyan), side by side
        let [desc, flow] = &self.drawn;
        let half = 0.4;
        for i in 0..d {
            let x = (i + 1) as f64;
            if look.flow {
                p.bar(f, x - half, x - 0.02, 0.0, flow.get(i).copied().unwrap_or(0.0), 0.0, FLOW.a(0.42));
            }
            if look.descent {
                p.bar(f, x + 0.02, x + half, 0.0, desc.get(i).copied().unwrap_or(0.0), 0.0, DESCENT.a(0.8));
            }
        }
        // the marks across each input: the truth, the shortest fit, the least sum, where the
        // flow ends (each drawn always, unseen where it is not wanted; none while a new
        // setting comes in)
        let done = self.film.ended();
        let look = Look { truth: look.truth && !self.waiting, answers: look.answers && !self.waiting, ..look };
        let shown = [self.mark(0), self.mark(1), self.mark(2), self.mark(3)];
        let marks: [(Option<&Vec<f64>>, Color, f32, bool); 4] = [
            (shown[0].as_ref(), TARGET, 3.0, look.truth),
            (shown[1].as_ref(), SHORTEST, 2.0, look.answers),
            (shown[2].as_ref(), LEAST, 2.0, look.answers),
            (shown[3].as_ref(), FLOW, 1.6, look.flow_end && done),
        ];
        for (values, color, width, on) in marks {
            for i in 0..d {
                let x = (i + 1) as f64;
                let v = values.and_then(|b| b.get(i)).copied().unwrap_or(f64::NAN);
                let y = p.px_y(v);
                let seen = on && y.is_finite() && y >= p.rect.0.y - 0.5 && y <= p.rect.1.y + 0.5;
                let (a, b) = if seen { (Vec2::new(p.px_x(x - half - 0.04), y), Vec2::new(p.px_x(x + half + 0.04), y)) } else { (AWAY, AWAY + Vec2::X) };
                plot::line_of(f, BAR_MARKS, a, b, width, if seen { color } else { Color::CLEAR });
            }
        }
        // the key, under the bars
        let key_at = Vec2::new(lay.main.0.x - 36.0, p.rect.1.y + if lay.narrow { 16.0 } else { 20.0 });
        let mut key = String::new();
        if look.names {
            let parts = [
                (look.flow, FLOW, r"\text{bars: the flow}"),
                (look.descent, DESCENT, r"\text{descent}"),
                (look.truth, TARGET, r"\text{lines: the truth}"),
                (look.answers, SHORTEST, r"\text{the shortest fit}"),
                (look.answers, LEAST, r"\text{least } \sum_i |\beta_i|"),
                (look.flow_end, FLOW, r"\text{where the flow ends}"),
            ];
            key = parts.iter().filter(|p| p.0).map(|(_, c, w)| format!("${}$", tint(*c, w))).collect::<Vec<_>>().join(",  ");
        }
        wrapped_px(f, key_at, lay.main.1.x - key_at.x, &key, small, pal::DIM);
    }
}

// ----- what each run comes to, under the picture ------------------------------------------------------

impl ProdDiag {
    /// Under the picture, a line for each thing on it with what it comes to: where each run
    /// ends, the two named fits, the truth.
    fn draw_under(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.under;
        if max.y - min.y < 60.0 || !self.look.names || self.waiting {
            return;
        }
        let run = &self.run;
        let data = &run.data;
        let plane = run.set.plane();
        let d = data.d();
        let truth = data.truth.as_ref();
        let far_to = |b: &[f64], figures: usize| {
            truth.map_or(String::new(), |t| {
                let d = distance(b, t);
                if d <= 1e-9 * (1.0 + length(t)) {
                    ", the truth itself".to_string()
                } else {
                    format!(r", ${}$ from the truth", num_sig(d, figures))
                }
            })
        };
        let far = |b: &[f64]| far_to(b, 3);
        // (descent's end is worked out to about 10⁻⁷: two figures)
        let far_desc = |b: &[f64]| far_to(b, DESC_FIGURES);
        let what = |b: &[f64]| {
            if plane {
                format!(r"${}$, {} in use", Self::point(b), in_use(b, IN_USE))
            } else {
                format!(r"{} of {} in use, $\sum_i |\beta_i| = {}$", in_use(b, IN_USE), d, num(size_sum(b), 2))
            }
        };
        let mut lines: Vec<(String, Color)> = Vec::new();
        if self.next.is_none() && self.film.ended() {
            if let Some(e) = run.flow_end.as_ref() {
                lines.push((format!("the flow approaches {}{}", what(e), far(e)), FLOW));
            }
            let b = run.desc_end().beta();
            let ends = match (run.ending, run.desc_lim.as_ref()) {
                (Ending::Fits, Some(w)) => format!("descent approaches {}{}", what(&w.beta()), far_desc(&w.beta())),
                (Ending::Fits, None) => format!(r"descent at $t = {}$ (no end found): {}{}", short(run.horizon, 1), what(&b), far(&b)),
                (Ending::Moving, _) => format!(r"descent, still moving at $t = {}$: {}{}", short(run.horizon, 1), what(&b), far(&b)),
                (Ending::Hops, _) => "descent ends hopping between two places".to_string(),
                (Ending::Thrown(k), _) => format!("descent is thrown off after {} steps", num_count(k)),
            };
            lines.push((ends, DESCENT));
        } else {
            lines.push(("where the two runs end: when the film has got there".to_string(), pal::DIM));
        }
        if let Some(b) = data.shortest.as_ref() {
            lines.push((format!("the shortest fit: {}{}", what(b), far(b)), SHORTEST));
        }
        if let Some(l) = data.least.as_ref() {
            let only = match l.unique {
                Some(true) => "",
                Some(false) => ", tied with others",
                None => ", not proven the only one",
            };
            lines.push((format!(r"the least $\sum_i |\beta_i|$: {}{}{only}", what(&l.beta), far(&l.beta)), LEAST));
        }
        match truth {
            Some(t) => lines.push((format!("the truth: {}", what(t)), TARGET)),
            None => lines.push((format!(r"the exact fits: ${}$, set by hand (no truth)", Self::equation([data.p.x.get(0, 0), data.p.x.get(0, 1), data.p.y.first().copied().unwrap_or(0.0)])), TARGET)),
        }
        let mut y = min.y;
        for (text, color) in lines {
            if y > max.y - lay.small - 2.0 {
                break;
            }
            y += wrapped_px(f, Vec2::new(min.x, y), max.x - min.x, &text, lay.small, color) + 4.0;
        }
    }
}

// ----- the lenses ------------------------------------------------------------------------------------

impl ProdDiag {
    fn draw_lens(&mut self, f: &mut Frame, lay: &Layout) {
        if !self.look.charts || self.waiting {
            // (nothing of the lens: its kinds of line wait, empty, in their places)
            return;
        }
        match self.lens {
            Lens::Weights => self.lens_weights(f, lay),
            Lens::Loss => self.lens_loss(f, lay),
            Lens::Sizes => self.lens_sizes(f, lay),
            Lens::Truth => self.lens_truth(f, lay),
            Lens::Kept => self.lens_kept(f, lay),
            Lens::Sharp => self.lens_sharp(f, lay),
            Lens::Dial => self.lens_dial(f, lay),
        }
    }

    /// A chart over the runs' shared time, with its title, its axes, and the film's
    /// "now"; `y` its range of values (log₁₀ of them, with `log`).
    #[allow(clippy::too_many_arguments)]
    fn time_chart(&mut self, f: &mut Frame, lay: &Layout, title_at: Vec2, rect: Rect, title: &str, y: ([f64; 2], [f64; 2]), axis: usize, log: bool, foot: bool) -> Plot {
        let t_hi = self.ranges.get(R_T) as f64;
        let p = Plot::new(rect, [0.0, t_hi], y.0);
        f.text_px(title_at, title, lay.text, pal::TEXT, Align2::LEFT_TOP);
        if p.tiny() {
            return p;
        }
        let name = if foot { r"$t$ (step $k$ of descent is at $t = k\eta$)" } else { "" };
        let t_goal = self.axes_goal()[R_T] as f64;
        let numbers = self.look.numbers;
        if numbers {
            self.axes[axis].x(f, &p, [0.0, t_goal], name, lay.small);
            if log {
                self.axes[axis + 1].log_y(f, &p, y.1, "", lay.small);
            } else {
                self.axes[axis + 1].y(f, &p, y.1, "", lay.small);
            }
        } else {
            plot::line_of(f, AXES, Vec2::new(p.rect.0.x, p.rect.1.y), p.rect.1, 1.0, pal::DIM.a(0.8));
            plot::line_of(f, AXES, p.rect.0, Vec2::new(p.rect.0.x, p.rect.1.y), 1.0, pal::DIM.a(0.8));
        }
        // the film's now
        let t = self.time_drawn[1];
        let seen = if self.film.ended() { 0.0 } else { 0.3 };
        let x = p.px_x(t).max(p.rect.0.x).min(p.rect.1.x);
        plot::line_of(f, GUIDES, Vec2::new(x, p.rect.0.y), Vec2::new(x, p.rect.1.y), 1.0, pal::WHITE.a(seen));
        p
    }

    /// The flow's values (one at each of its records), dashed, as far as the film has got.
    fn flow_curve(&self, f: &mut Frame, p: &Plot, values: &[f64], width: f32, color: Color) {
        let run = &self.run;
        let upto = self.now() / run.horizon.max(1e-12) * RECORDS as f64;
        let pts = pressed(p, values.iter().enumerate().map(|(j, v)| ([run.horizon * j as f64 / RECORDS as f64, *v], ((upto - j as f64) + 1.0).clamp(0.0, 1.0) as f32)));
        dashed_even(f, FLOW_K, &pts, 300, width, color);
    }

    /// Descent's values (one at each of its records) as a staircase, each held until the
    /// next record, drawn as the least and the greatest of each column of pixels across the
    /// chart (so that a value that swings from step to step shows as the band it fills),
    /// as far as the film has got.
    fn desc_curve(&self, f: &mut Frame, p: &Plot, kind: u8, values: &[f64], width: f32, color: Color) {
        let run = &self.run;
        let eta = run.set.eta;
        let end = p.x[1].max(run.horizon);
        let mut series = Vec::with_capacity(2 * values.len());
        let mut xs = Vec::with_capacity(2 * values.len());
        for (j, v) in values.iter().enumerate() {
            let k0 = run.desc.get(j).map_or(0, |r| r.0) as f64 * eta;
            let k1 = run.desc.get(j + 1).map_or(end, |r| r.0 as f64 * eta);
            series.extend([*v, *v]);
            xs.extend([k0, k1]);
        }
        let now = self.now();
        let upto = xs.iter().position(|x| *x > now + 1e-9).map_or(xs.len() as f64, |i| i as f64 - 0.5);
        p.envelope(f, kind, &series, |i| xs.get(i).copied().unwrap_or(end), upto, width, color);
    }

    /// A level across a chart with its name at the right-hand end (dashed).
    fn level(p: &Plot, f: &mut Frame, y: f64, color: Color) {
        p.hline(f, CURVES, y, 1.2, color, true);
    }

    fn lens_weights(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let range = self.range(R_W, R_W + 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let p = self.time_chart(f, lay, title, rect, r"every weight $\beta_i$: descent's at each step, the flow's (dashed)", range, 2, false, true);
        p.hline(f, CURVES, 0.0, 1.0, pal::DIM.a(0.4), false);
        let run = &self.run;
        let d = run.data.d();
        let look = self.look;
        for i in 0..d {
            let values: Vec<f64> = run.desc.iter().map(|(_, w)| w.w1[i] * w.w2[i]).collect();
            self.desc_curve(f, &p, DESC_CHART, &values, 1.5, DESCENT.a(if look.descent { 1.0 } else { 0.0 }));
        }
        for i in 0..d {
            let values: Vec<f64> = run.flow.iter().map(|b| b[i]).collect();
            self.flow_curve(f, &p, &values, 1.3, FLOW.a(if look.flow { 0.85 } else { 0.0 }));
        }
        // the truth and where the flow ends, at the right-hand edge
        let x = p.rect.1.x;
        for (values, color, on) in [(run.data.truth.as_ref(), TARGET, look.truth), (run.flow_end.as_ref(), FLOW, look.flow_end)] {
            for i in 0..d {
                let y = values.and_then(|b| b.get(i)).map_or(f32::NAN, |v| p.px_y(*v));
                let seen = on && y.is_finite() && y >= p.rect.0.y && y <= p.rect.1.y;
                let (a, b) = if seen { (Vec2::new(x - 7.0, y), Vec2::new(x, y)) } else { (AWAY, AWAY + Vec2::X) };
                plot::line_of(f, MARKS, a, b, 2.4, if seen { color } else { Color::CLEAR });
            }
        }
        if look.names && d <= 4 {
            let mut labels = Vec::new();
            for i in 0..d {
                if let Some(v) = run.flow.last().and_then(|b| b.get(i)) {
                    let q = Vec2::new(p.rect.1.x - 10.0, p.px_y(*v));
                    labels.push(Label::new(q + Vec2::new(0.0, -4.0), Align2::RIGHT_BOTTOM, format!(r"$\beta_{}$", i + 1), pal::TEXT.a(0.85)).or(q + Vec2::new(0.0, 4.0), Align2::RIGHT_TOP).key(("beta", i as u32)));
                }
            }
            let moving = self.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
            self.labels_moving |= moving;
        }
    }

    fn lens_loss(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let range = self.range(R_LOSS, R_LOSS + 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let p = self.time_chart(f, lay, title, rect, r"the loss $L$ (logarithmic): descent's at each step, the flow's (dashed)", range, 2, true, true);
        let run = &self.run;
        let data = &run.data;
        let log = |v: f64| v.max(1e-300).log10();
        let values: Vec<f64> = run.desc.iter().map(|(_, w)| log(data.p.loss(&w.beta()))).collect();
        self.desc_curve(f, &p, DESC_CHART, &values, 1.8, DESCENT.a(if self.look.descent { 1.0 } else { 0.0 }));
        let values: Vec<f64> = run.flow.iter().map(|b| log(data.p.loss(b))).collect();
        self.flow_curve(f, &p, &values, 1.6, FLOW.a(if self.look.flow { 0.9 } else { 0.0 }));
        // fitted: 1 % of the start's loss, and when each gets there
        let fitted = log(FITTED * data.start_loss);
        Self::level(&p, f, fitted, pal::DIM.a(0.7));
        let mut labels = Vec::new();
        if self.look.names && data.start_loss > 0.0 {
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(fitted) - 3.0), Align2::RIGHT_BOTTOM, "1 % of the start's loss", pal::DIM).key("fitted"));
            let done = self.film.ended();
            if let (Some(t), true) = (run.flow_fitted, done) {
                let q = p.at(t, fitted);
                labels.push(Label::new(q + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, format!(r"the flow: $t = {}$", num(t, 2)), FLOW).leader(q).key("flow fitted"));
            }
            if let (Some(k), true) = (run.desc_fitted, done) {
                let t = k as f64 * run.set.eta;
                let q = p.at(t, fitted);
                labels.push(Label::new(q + Vec2::new(6.0, 6.0), Align2::LEFT_TOP, format!(r"descent: step {} ($t = {}$)", num_count(k), num(t, 2)), DESCENT).leader(q).key("desc fitted"));
            }
        }
        let moving = self.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
        self.labels_moving |= moving;
    }

    fn lens_sizes(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 2);
        let run = &self.run;
        let data = run.data.clone();
        let look = self.look;
        let rows: [SizeChart; 2] = [
            (R_SUM, r"the sum of the sizes $\sum_i |\beta_i|$", size_sum, L_TOP),
            (R_LEN, r"the length $|\beta|$", length, L_MID),
        ];
        let first = charts.len() == 1;
        for (c, (title, rect)) in charts.iter().enumerate() {
            let (r, name, g, labels_at) = rows[c];
            let top = self.range(r, r);
            let p = self.time_chart(f, lay, *title, *rect, name, ([0.0, top.0[1]], [0.0, top.1[1]]), 2 + 2 * c, false, c + 1 == charts.len());
            let run = &self.run;
            let values: Vec<f64> = run.desc.iter().map(|(_, w)| g(&w.beta())).collect();
            self.desc_curve(f, &p, if c == 0 { DESC_CHART } else { DESC_CHART2 }, &values, 1.8, DESCENT.a(if look.descent { 1.0 } else { 0.0 }));
            let values: Vec<f64> = run.flow.iter().map(|b| g(b)).collect();
            self.flow_curve(f, &p, &values, 1.6, FLOW.a(if look.flow { 0.9 } else { 0.0 }));
            // the shortest fit's and the least sum's, as levels
            let mut labels = Vec::new();
            for (b, color, words, key) in [(data.shortest.as_ref(), SHORTEST, "the shortest fit", "shortest"), (data.least.as_ref().map(|l| &l.beta), LEAST, "the least sum", "least")] {
                if let (Some(b), true) = (b, look.answers) {
                    let v = g(b);
                    Self::level(&p, f, v, color.a(0.8));
                    if look.names {
                        labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.px_y(v) - 3.0), Align2::LEFT_BOTTOM, format!("{words}: ${}$", num(v, 2)), color).or(Vec2::new(p.rect.0.x + 6.0, p.px_y(v) + 3.0), Align2::LEFT_TOP).key(key));
                    }
                }
            }
            let _ = first;
            let moving = self.labels[labels_at].place(f, p.rect, lay.small, LEADERS, labels);
            self.labels_moving |= moving;
        }
    }

    fn lens_truth(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let top = self.range(R_TRUTH, R_TRUTH);
        let p = self.time_chart(f, lay, title, rect, r"how far from the truth: $|\beta - \beta^*|$", ([0.0, top.0[1]], [0.0, top.1[1]]), 2, false, true);
        let run = &self.run;
        let data = run.data.clone();
        let look = self.look;
        let Some(truth) = data.truth.as_ref() else {
            away_line(f, DESC_CHART, 2 * p.width().max(1.0).ceil() as usize);
            away_line(f, FLOW_K, 300);
            wrapped_px(f, p.rect.0 + Vec2::new(10.0, 10.0), p.width() - 20.0, "no truth: this equation is set by hand, and nothing made it", lay.text, pal::DIM);
            return;
        };
        let values: Vec<f64> = run.desc.iter().map(|(_, w)| distance(&w.beta(), truth)).collect();
        self.desc_curve(f, &p, DESC_CHART, &values, 1.8, DESCENT.a(if look.descent { 1.0 } else { 0.0 }));
        let values: Vec<f64> = run.flow.iter().map(|b| distance(b, truth)).collect();
        self.flow_curve(f, &p, &values, 1.6, FLOW.a(if look.flow { 0.9 } else { 0.0 }));
        let mut labels = Vec::new();
        for (b, color, words, key) in [(data.shortest.as_ref(), SHORTEST, "the shortest fit", "shortest"), (data.least.as_ref().map(|l| &l.beta), LEAST, "the least sum", "least")] {
            if let (Some(b), true) = (b, look.answers) {
                let v = distance(b, truth);
                Self::level(&p, f, v, color.a(0.8));
                if look.names {
                    labels.push(Label::new(Vec2::new(p.rect.1.x - 6.0, p.px_y(v) - 3.0), Align2::RIGHT_BOTTOM, format!("{words}: ${}$", num(v, 3)), color).or(Vec2::new(p.rect.1.x - 6.0, p.px_y(v) + 3.0), Align2::RIGHT_TOP).key(key));
                }
            }
        }
        let moving = self.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
        self.labels_moving |= moving;
    }

    fn lens_kept(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let lo = self.range(R_KEPT, R_KEPT);
        let p = self.time_chart(f, lay, title, rect, r"what each input keeps, $(w_{1i}^2 - w_{2i}^2)/\alpha^2$: the flow 1, each step multiplies it by $1 - \eta^2 g_i^2$", ([lo.0[0], 1.08], [lo.1[0], 1.08]), 2, false, true);
        p.hline(f, CURVES, 0.0, 1.0, pal::DIM.a(0.4), false);
        let run = &self.run;
        let a2 = run.set.alpha * run.set.alpha;
        let look = self.look;
        for i in 0..run.data.d() {
            let values: Vec<f64> = run.desc.iter().map(|(_, w)| (w.w1[i] * w.w1[i] - w.w2[i] * w.w2[i]) / a2).collect();
            self.desc_curve(f, &p, DESC_CHART, &values, 1.5, DESCENT.a(if look.descent { 1.0 } else { 0.0 }));
        }
        let ones = vec![1.0; run.flow.len()];
        self.flow_curve(f, &p, &ones, 1.6, KEPT.a(if look.flow { 0.95 } else { 0.0 }));
    }

    fn lens_sharp(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let top = self.range(R_SHARP, R_SHARP);
        let p = self.time_chart(f, lay, title, rect, r"the sharpness $S$ where each run is, against $\textcolor{yellow}{2/\eta}$", ([0.0, top.0[1]], [0.0, top.1[1]]), 2, false, true);
        let run = &self.run;
        let look = self.look;
        let ready = self.sharp.done(run);
        let empty_desc = vec![f64::NAN; run.desc.len()];
        let empty_flow = vec![f64::NAN; run.flow.len()];
        let desc = if ready { self.sharp.desc.clone() } else { empty_desc };
        let flow = if ready { self.sharp.flow.clone() } else { empty_flow };
        self.desc_curve(f, &p, DESC_CHART, &desc, 1.8, DESCENT.a(if look.descent { 1.0 } else { 0.0 }));
        self.flow_curve(f, &p, &flow, 1.6, FLOW.a(if look.flow { 0.9 } else { 0.0 }));
        let limit = 2.0 / self.run.set.eta;
        p.hline(f, CURVES, limit, 1.8, LIMIT, false);
        let mut labels = Vec::new();
        if look.names {
            if limit <= top.0[1] {
                labels.push(Label::new(Vec2::new(p.px_x(0.86 * p.x[1]), p.px_y(limit) - 4.0), Align2::RIGHT_BOTTOM, format!(r"$2/\eta = {}$: descent can rest only where $S \le 2/\eta$", short(limit, 2)), LIMIT).key("limit"));
            } else {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, format!(r"$2/\eta = {}$, above", short(limit, 2)), LIMIT).key("limit"));
            }
            if !ready {
                labels.push(Label::new(p.rect.0 + Vec2::new(8.0, 8.0), Align2::LEFT_TOP, "working out the sharpness ...", pal::DIM).key("working"));
            }
            if let (Some(s), true) = (self.run.flow_end_sharpness(), self.film.ended()) {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(s) + 4.0), Align2::RIGHT_TOP, format!(r"where the flow ends: $S = {}$", num(s, 2)), FLOW).key("flow end"));
            }
        }
        let moving = self.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
        self.labels_moving |= moving;
    }

    /// The charts of every size of start: where the flow ends, how far from the truth, and
    /// how long it takes to fit.
    fn lens_dial(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 3);
        let run_set = self.run.set;
        let data = self.run.data.clone();
        let d = data.d();
        let look = self.look;
        let ready = self.dial.fits(&run_set);
        let desc_ready = ready && self.dial.eta == run_set.eta;
        let xr = [ALPHA_LO.log10(), ALPHA_HI.log10()];
        let x_of = |j: usize| dial_alpha(j).log10();
        let titles = [
            r"where the flow ends: every $\beta_i$, against the start's size $\alpha$",
            if data.truth.is_some() { r"how far from the truth: the flow's end, and descent's (dots)" } else { r"how far from the least sum: the flow's end, and descent's (dots)" },
            r"how long to fit (the loss down to 1 % of the start's)",
        ];
        let reference = data.truth.clone().or_else(|| data.least.as_ref().map(|l| l.beta.clone())).unwrap_or_else(|| vec![0.0; d]);
        for (c, (title_at, rect)) in charts.iter().enumerate() {
            let (y_now, y_goal) = match c {
                0 => self.range(R_DW, R_DW + 1),
                1 => {
                    let t = self.range(R_DD, R_DD);
                    ([0.0, t.0[1]], [0.0, t.1[1]])
                }
                _ => {
                    let t = self.range(R_DT, R_DT);
                    ([0.0, t.0[1]], [0.0, t.1[1]])
                }
            };
            let p = Plot::new(*rect, xr, y_now);
            f.text_px(*title_at, titles[c], lay.text, pal::TEXT, Align2::LEFT_TOP);
            if p.tiny() {
                continue;
            }
            if look.numbers {
                let name = if c + 1 == charts.len() { r"$\alpha$, the start's size" } else { "" };
                self.axes[8 + 2 * c].log_x(f, &p, xr, name, lay.small);
                self.axes[9 + 2 * c].y(f, &p, y_goal, "", lay.small);
            } else {
                plot::line_of(f, AXES, Vec2::new(p.rect.0.x, p.rect.1.y), p.rect.1, 1.0, pal::DIM.a(0.8));
                plot::line_of(f, AXES, p.rect.0, Vec2::new(p.rect.0.x, p.rect.1.y), 1.0, pal::DIM.a(0.8));
            }
            // the start shown, across
            let x = p.px_x(run_set.alpha.log10());
            plot::line_of(f, GUIDES, Vec2::new(x, p.rect.0.y), Vec2::new(x, p.rect.1.y), 1.2, DESCENT.a(0.5));
            let mut labels = Vec::new();
            match c {
                0 => {
                    for i in 0..d {
                        let pts: Vec<(f64, f64)> = (0..DIAL_N).map(|j| (x_of(j), self.dial.ends.get(j).cloned().flatten().filter(|_| ready).and_then(|e| e.get(i).copied()).unwrap_or(f64::NAN))).collect();
                        p.path_even(f, DIAL_K, pts, 160, 1.4, FLOW.a(if look.flow { 0.85 } else { 0.0 }));
                    }
                    // the shortest fit's values at the right, the least sum's at the left
                    for (b, color, right) in [(data.shortest.as_ref(), SHORTEST, true), (data.least.as_ref().map(|l| &l.beta), LEAST, false)] {
                        for i in 0..d {
                            let y = b.and_then(|b| b.get(i)).map_or(f32::NAN, |v| p.px_y(*v));
                            let seen = look.answers && y.is_finite() && y >= p.rect.0.y && y <= p.rect.1.y;
                            let x0 = if right { p.rect.1.x - 8.0 } else { p.rect.0.x };
                            let (a, b) = if seen { (Vec2::new(x0, y), Vec2::new(x0 + 8.0, y)) } else { (AWAY, AWAY + Vec2::X) };
                            plot::line_of(f, MARKS, a, b, 2.6, if seen { color } else { Color::CLEAR });
                        }
                    }
                    if look.names {
                        labels.push(Label::new(Vec2::new(p.rect.1.x - 12.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, "the shortest fit", SHORTEST).key("shortest"));
                        labels.push(Label::new(Vec2::new(p.rect.0.x + 12.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, "the least sum", LEAST).key("least"));
                    }
                }
                1 => {
                    let pts: Vec<(f64, f64)> = (0..DIAL_N).map(|j| (x_of(j), self.dial.ends.get(j).cloned().flatten().filter(|_| ready).map_or(f64::NAN, |e| distance(&e, &reference)))).collect();
                    p.path_even(f, DIAL_K, pts, 200, 1.6, FLOW.a(if look.flow { 0.9 } else { 0.0 }));
                    let dots: Vec<(f64, f64)> = (0..DIAL_N).map(|j| (x_of(j), self.dial.desc.get(j).filter(|_| desc_ready).and_then(|e| e.0.as_ref()).map_or(f64::NAN, |e| distance(e, &reference)))).collect();
                    p.dots(f, D_DIAL, &dots, 4.5, DESCENT.a(if look.descent { 0.9 } else { 0.0 }));
                    for (b, color, words, key) in [(data.shortest.as_ref(), SHORTEST, "the shortest fit", "shortest"), (data.least.as_ref().map(|l| &l.beta), LEAST, "the least sum", "least")] {
                        if let (Some(b), true) = (b, look.answers) {
                            let v = distance(b, &reference);
                            Self::level(&p, f, v, color.a(0.8));
                            if look.names {
                                labels.push(Label::new(Vec2::new(p.rect.1.x - 6.0, p.px_y(v) - 3.0), Align2::RIGHT_BOTTOM, format!("{words}: ${}$", num(v, 3)), color).or(Vec2::new(p.rect.1.x - 6.0, p.px_y(v) + 3.0), Align2::RIGHT_TOP).key(key));
                            }
                        }
                    }
                }
                _ => {
                    let pts: Vec<(f64, f64)> = (0..DIAL_N).map(|j| (x_of(j), self.dial.times.get(j).copied().flatten().unwrap_or(f64::NAN))).collect();
                    p.path_even(f, DIAL_K, pts, 200, 1.6, FLOW.a(if look.flow { 0.9 } else { 0.0 }));
                    let dots: Vec<(f64, f64)> = (0..DIAL_N).map(|j| (x_of(j), self.dial.desc.get(j).filter(|_| desc_ready).and_then(|e| e.1).map_or(f64::NAN, |k| k as f64 * run_set.eta))).collect();
                    p.dots(f, D_DIAL, &dots, 4.5, DESCENT.a(if look.descent { 0.9 } else { 0.0 }));
                }
            }
            if !self.dial.done(&run_set) && c == 0 && look.names {
                labels.push(Label::new(p.rect.0 + Vec2::new(8.0, 22.0), Align2::LEFT_TOP, "working out every start ...", pal::DIM).key("working"));
            }
            let at = [L_TOP, L_MID, L_LOW][c.min(2)];
            let moving = self.labels[at].place(f, p.rect, lay.small, LEADERS, labels);
            self.labels_moving |= moving;
        }
        // (where fewer charts fit, their dots wait unseen)
        for _ in charts.len().min(3)..2 {
            for _ in 0..DIAL_N {
                dot_in(f, D_DIAL, AWAY, lay.lens, 1.0, Color::CLEAR);
            }
        }
    }
}

// ----- the panel ---------------------------------------------------------------------------------

/// The controls, with what each does (hover text, and the notes at the foot).
const C_D: Control = (r"inputs $d$", r"how many inputs each data point has, and so how many weights $\beta_i$: from 2 (the plane can be drawn whole) to 24");
const C_N: Control = (r"data points $n$", r"how many data points, from 1 to $d$: with fewer data than weights a whole flat of $\beta$ fits them exactly");
const C_M: Control = (r"weights in use in the truth $m$", r"how many of the truth's $d$ weights are not 0 (each between 0.5 and 1.5 in size, of either sign)");
const C_NOISE: Control = (r"noise on $y$", r"the spread of an error added to each $y$: the fits then fit the error too");
const C_SEED: Control = ("seed", "which draw of the data: the inputs, the truth and the noise; \"new data\" takes the next");
const C_HAND: Control = ("the equation by hand", r"with one data point and two weights: set the equation $x_1 \beta_1 + x_2 \beta_2 = y$ yourself, or drag the blue dot in the plane (the line of fits passes through it at right angles to its direction from 0, keeping $|x|$)");
const C_ALPHA: Control = (r"size of the start $\alpha$", r"every weight starts with $w_{1i} = \alpha$ and $w_{2i} = 0$, so that $\beta$ starts at 0 whatever $\alpha$ is (logarithmic, $10^{-4}$ to 3); also by dragging the line of this start on the chart of every start");
const C_ETA: Control = (r"step $\eta$", r"the length of a step of gradient descent (logarithmic, 0.001 to 2); also by dragging the yellow dot of $2/\eta$ on the sharpness chart");
const C_FILM: Control = ("play, one step, from the start", "the film of the two runs over their shared time: pause it, take one step of descent at a time, or start again");

/// A control that says what it does while the pointer rests on it: `show` lays it out
/// (a slider, say) and says whether it changed.
fn hovered(ui: &mut egui::Ui, (_, does): Control, show: impl FnOnce(&mut egui::Ui) -> bool) -> bool {
    let r = ui.scope(show);
    ui::hover(r.response, does);
    r.inner
}

impl ProdDiag {
    fn panel(&mut self, ui: &mut egui::Ui) {
        // (The controls come first, then what to try and what the scene measures, and the
        // reading matter is at the foot: this is a bench to explore with.)
        ui::note(
            ui,
            r"Each weight is a product of two numbers, $\beta_i = w_{1i} w_{2i}$, and there are more weights than data, so that many $\beta$ fit the data exactly. Gradient flow fits them from every start, and so does descent with a short enough step; how large the start is decides which fit they find: nearly the shortest from a large start, and from a small one a fit with fewer weights in use, nearer the one of least $\sum_i |\beta_i|$.",
        );
        ui::section(ui, "The data");
        let mut s = self.set;
        let mut d = s.d;
        if hovered(ui, C_D, |ui| ui::slider_int(ui, C_D.0, &mut d, 2..=D_MOST)) {
            s.d = d;
        }
        let mut n = s.n;
        if hovered(ui, C_N, |ui| ui::slider_int(ui, C_N.0, &mut n, 1..=s.d.max(1))) {
            s.n = n;
        }
        let mut m = s.m;
        if hovered(ui, C_M, |ui| ui::slider_int(ui, C_M.0, &mut m, 0..=s.d)) {
            s.m = m;
        }
        let mut noise = s.noise as f32;
        if hovered(ui, C_NOISE, |ui| ui::slider(ui, C_NOISE.0, &mut noise, 0.0..=NOISE_MOST as f32)) {
            s.noise = noise as f64;
        }
        ui.horizontal(|ui| {
            ui.label(ui::label_text(ui, "seed", 12.5, Some(pal::DIM), false));
            let mut seed = s.seed;
            if ui::hover(ui.add(egui::DragValue::new(&mut seed).speed(0.2).range(1..=SEED_MOST)), C_SEED.1).changed() {
                s.seed = seed;
            }
            if ui::hover(ui.button(ui::label_text(ui, "new data", 12.5, None, false)), C_SEED.1).clicked() {
                s.seed = s.seed % SEED_MOST + 1;
                s.hand = None;
            }
        });
        if s.d == 2 && s.n == 1 {
            let mut by_hand = s.hand.is_some();
            if bench::option(ui, &mut by_hand, C_HAND).changed() {
                s.hand = if by_hand { Some([self.run.data.p.x.get(0, 0), self.run.data.p.x.get(0, 1), self.run.data.p.y.first().copied().unwrap_or(1.0)]) } else { None };
            }
            if let Some(h) = s.hand.as_mut() {
                ui.horizontal(|ui| {
                    for (i, name) in ["$x_1$", "$x_2$", "$y$"].into_iter().enumerate() {
                        ui.label(ui::label_text(ui, name, 12.5, Some(pal::DIM), false));
                        ui.add(egui::DragValue::new(&mut h[i]).speed(0.01).max_decimals(3).range(-HAND_MOST..=HAND_MOST));
                    }
                });
            }
        }
        ui::section(ui, "The start and the step");
        let mut a = s.alpha as f32;
        if hovered(ui, C_ALPHA, |ui| ui::slider_log(ui, C_ALPHA.0, &mut a, ALPHA_LO as f32..=ALPHA_HI as f32)) {
            s.alpha = a as f64;
        }
        let mut eta = s.eta as f32;
        if hovered(ui, C_ETA, |ui| ui::slider_log(ui, C_ETA.0, &mut eta, ETA_LO as f32..=ETA_HI as f32)) {
            s.eta = eta as f64;
        }
        if s != self.set {
            self.ask(s, false);
        }
        ui.horizontal(|ui| {
            if ui.button(ui::label_text(ui, self.film.word(), 12.5, None, false)).clicked() {
                self.play();
            }
            if ui.button(ui::label_text(ui, "one step", 12.5, None, false)).clicked() {
                self.step_once();
            }
            if ui.button(ui::label_text(ui, "from the start", 12.5, None, false)).clicked() {
                self.restart();
            }
        });

        ui::section(ui, "The lens");
        let mut lens = self.lens.index();
        let controls: Vec<Control> = Lens::ALL.iter().map(|l| l.control()).collect();
        if bench::choice(ui, &controls, &mut lens) {
            self.lens = Lens::ALL[lens];
        }

        let off = [(self.look.fits, "fits"), (self.look.ladder_on, "other starts"), (self.look.level, "level"), (self.look.names, "names")];
        let note = if self.look == Look::FULL { String::new() } else { format!("off: {}", off.iter().filter(|o| !o.0).map(|o| o.1).collect::<Vec<_>>().join(", ")) };
        if bench::fold(ui, "On the picture", false, &note) {
            let l = &mut self.look;
            bench::option(ui, &mut l.fits, OPT_FITS);
            bench::option(ui, &mut l.truth, OPT_TRUTH);
            bench::option(ui, &mut l.answers, OPT_ANSWERS);
            bench::fade(ui, &mut l.shapes_on, &mut l.shapes, OPT_SHAPES);
            bench::option(ui, &mut l.level, OPT_LEVEL);
            bench::fade(ui, &mut l.ladder_on, &mut l.ladder, OPT_LADDER);
            bench::option(ui, &mut l.flow_end, OPT_FLOW_END);
            bench::option(ui, &mut l.descent, OPT_DESCENT);
            bench::option(ui, &mut l.flow, OPT_FLOW);
            bench::option(ui, &mut l.names, OPT_NAMES);
            bench::option(ui, &mut l.numbers, OPT_NUMBERS);
            bench::option(ui, &mut l.charts, OPT_CHARTS);
            match ui::buttons(ui, &["everything", "a bare picture"]) {
                Some(0) => self.look = Look::FULL,
                Some(1) => self.look = Look::BARE,
                _ => {}
            }
        }

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "Numbers");
        self.numbers(ui);

        ui::section(ui, "What this is");
        ui::note(
            ui,
            r"$n$ data points with $d$ inputs each: $X$ is $n \times d$ (row $j$ the $j$-th data point) and $y$ has $n$ entries. Every input $x_i$ goes through two weights in a row, $w_{2i}$ first and then $w_{1i}$ (many texts number the layers the other way), so the model is",
        );
        ui::equation(ui, r"y = \sum_i w_{1i} w_{2i}\, x_i = \sum_i \beta_i x_i, \qquad L = \tfrac{1}{2n}|X\beta - y|^2");
        ui::note(
            ui,
            r"With fewer data than inputs ($n < d$) every $\beta$ on a whole flat fits exactly: the floor, here the exact fits. Two of them are named: the shortest (nearest 0) and the one of least $\sum_i |\beta_i|$, which uses at most $n$ weights when it is the only one. Every run starts at $w_{1i} = \alpha$, $w_{2i} = 0$: $\beta = 0$ whatever $\alpha$ is, and $\alpha$ alone is the size of the start. Gradient descent takes steps $w \to w - \eta \nabla L$; gradient flow is the path those steps trace as $\eta$ shrinks to nothing; step $k$ of descent is at time $t = k\eta$.",
        );
        ui::note(
            ui,
            r"The flow keeps each input's $w_{1i}^2 - w_{2i}^2 = \alpha^2$ (the imbalance of the scene on two weights, one for each input), so $w_{1i}^2 + w_{2i}^2 = \sqrt{\alpha^4 + 4\beta_i^2}$ and the weights obey a law of their own, with $g = X^\top (X\beta - y)/n$:",
        );
        ui::equation(ui, r"\dot\beta_i = -\sqrt{\alpha^4 + 4\beta_i^2}\; g_i");
        ui::note(
            ui,
            r"A weight learns at a speed set by its own size: about $\alpha^2$ while it is small, about $2|\beta_i|$ once it is large. From a large start every speed is about $\alpha^2$: plain regression on a faster clock, which ends at the shortest fit. From a small one the weights that are already larger grow fastest, and fewer of them end up in use. Exactly, the flow ends at $\beta_i = \tfrac{\alpha^2}{2}\sinh(2(X^\top\nu)_i)$ for the $\nu$ that makes $X\beta = y$: the exact fit of least $\sum_i q(\beta_i)$, with $q'(b) = \tfrac12 \operatorname{arcsinh}(2b/\alpha^2)$: about $b^2/(2\alpha^2)$ where $|b|$ is much smaller than $\alpha^2$, and about $|b| \ln(1/\alpha)$ as the start shrinks to nothing. Descent multiplies each $w_{1i}^2 - w_{2i}^2$ by $1 - \eta^2 g_i^2$ at every step, the most where the gradient is largest: its answer is in general not the flow's.",
        );

        ui::section(ui, "The controls");
        bench::about(ui, &[C_D, C_N, C_M, C_NOISE, C_SEED, C_HAND, C_ALPHA, C_ETA, C_FILM]);
        bench::about(ui, &controls);
        ui::term(ui, "On the picture:", "every kind of thing drawn has a switch of its own, and the circle and diamond and the other starts' paths a slider beside theirs that makes them fainter. \"a bare picture\" leaves the two runs' paths and their points; \"everything\" brings the rest back.");
        ui::term(ui, "The page's address:", "it holds every setting, the lens and what is switched on, a moment after any changes: copy it to come back to this very picture.");

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (DESCENT, "cyan: gradient descent; in the plane its path with a dot at each step, on the bars and charts its values"),
                (FLOW, "white, dashed: gradient flow from the same start; the white ring and marks: where it ends (a limit it approaches); faint white lines: the flow from other starts; the dashed white curve: what the flow makes least, through its end"),
                (TARGET, r"green: the exact fits (in the plane, the line $x_1 \beta_1 + x_2 \beta_2 = y$), and the truth $\beta^*$ (a ring, a mark on each bar)"),
                (SHORTEST, r"blue: the shortest exact fit, and the circle about 0 that touches the fits there"),
                (LEAST, r"rose: the exact fit of least $\sum_i |\beta_i|$, and the diamond that touches the fits there"),
                (KEPT, r"purple: what the flow keeps, $(w_{1i}^2 - w_{2i}^2)/\alpha^2 = 1$"),
                (LIMIT, r"yellow: $2/\eta$, the sharpest place descent can rest"),
            ],
        );

        ui::section(ui, "Words");
        ui::term(ui, "The exact fits (the floor):", r"every $\beta$ with $X\beta = y$: the minima of the loss, where it is 0. With $n < d$ (and $X$ of rank $n$) a flat of dimension $d - n$; a line in the plane for one equation in two weights.");
        ui::term(ui, "The shortest fit:", r"the exact fit nearest 0, $X^\top (X X^\top)^{-1} y$.");
        ui::term(ui, "The least sum:", r"the exact fit of least $\sum_i |\beta_i|$. When it is the only one it uses at most $n$ weights; it need not be the truth, and need not be the only one (a tie: then every mix of the tied ones is one too, and the scene says so). With one equation in which $|x_1| = |x_2|$, every fit between the two on the axes ties, and the flow ends in the middle of them, at the shortest fit.");
        ui::term(ui, "A column of zeros:", r"an input that is 0 in every data point ($x_1 = 0$ in an equation set by hand) has $g_i = 0$ for ever: under either rule its two weights never move, and its $\beta_i$ stays 0.");
        ui::term(ui, "In use:", r"a weight is in use if its size $|\beta_i|$ is at least a hundredth of the largest.");
        ui::term(ui, "The size of the start:", r"$\alpha$: every $w_{1i}$ starts at $\alpha$, every $w_{2i}$ at 0.");
        ui::term(ui, "The truth:", r"the $\beta^*$ the data were made from, $y = X\beta^* + \text{noise}$; an equation set by hand has none.");
        ui::term(ui, "Fitted:", "the loss down to 1 % of the start's: the time this takes is the price of a start.");
        ui::term(ui, "Sharpness $S$:", r"the largest second derivative of the loss in the $2d$ weights. At an exact fit it is the largest eigenvalue of $\tfrac1n X \operatorname{diag}(w_{1i}^2 + w_{2i}^2) X^\top$: the flow from a large start ends in a sharp place.");
        ui::term(ui, "Gradient flow:", "descent with steps of length 0, followed here by Dormand and Prince's method with a step chosen for an error under about a ten-billionth; where it ends is found exactly by Newton's method. It comes ever closer to its end without arriving.");
        ui::term(ui, "Descent's end:", r"where descent goes on to once its loss is under a millionth of the start's. Each step changes $\tfrac12 \operatorname{arcsinh}(2\beta_i / (w_{1i}^2 - w_{2i}^2))$ by $-\operatorname{artanh}(\eta g_i)$, nearly $-\eta g_i$ once the gradient is small, which is always $X^\top$ times something, as for the flow; and it changes $w_{1i}^2 - w_{2i}^2$ by a share of only $\eta^2 g_i^2$. So the end is found as the flow's is, from where descent is by then, with each $w_{1i}^2 - w_{2i}^2$ as it is there. In the experiments' runs descent, run on, comes within $10^{-7}$ of it; its distances are given to two figures.");

        ui::see_also(
            ui,
            &[
                ("prod1", "the two weights of one input, alone"),
                ("prodfill", "the same question for a matrix with gaps"),
                ("sensing", "the fit of least sum, and when it is the truth"),
                ("underdet", "too few equations, and the shortest answer"),
            ],
        );
    }

    /// What the scene measures, for the setting shown.
    fn numbers(&self, ui: &mut egui::Ui) {
        let run = &self.run;
        let data = &run.data;
        let truth = data.truth.as_ref();
        let far_to = |b: &[f64], figures: usize| {
            truth.map_or("no truth".to_string(), |t| {
                let d = distance(b, t);
                if d <= 1e-9 * (1.0 + length(t)) {
                    "0: the truth itself".to_string()
                } else {
                    format!("${}$", num_sig(d, figures))
                }
            })
        };
        let far = |b: &[f64]| far_to(b, 3);
        ui::readout(ui, "the start's loss", format!("${}$", n3(data.start_loss)));
        if let Some(b) = data.shortest.as_ref() {
            ui::readout_colored(ui, "the shortest fit: in use", format!("{} of {}", in_use(b, IN_USE), data.d()), SHORTEST);
            ui::readout_colored(ui, r"its $|\beta|$, $\sum_i |\beta_i|$", format!("${}$, ${}$", n3(length(b)), n3(size_sum(b))), SHORTEST);
            ui::readout_colored(ui, "its distance to the truth", far(b), SHORTEST);
        }
        if let Some(l) = data.least.as_ref() {
            let only = match l.unique {
                Some(true) => "the only one",
                Some(false) => "ties with others",
                None => "not proven the only one",
            };
            ui::readout_colored(ui, "the least sum: in use", format!("{} of {}, {only}", in_use(&l.beta, IN_USE), data.d()), LEAST);
            ui::readout_colored(ui, r"its $\sum_i |\beta_i|$", format!("${}$", n3(size_sum(&l.beta))), LEAST);
            ui::readout_colored(ui, "its distance to the truth", far(&l.beta), LEAST);
        }
        if self.next.is_some() {
            ui::readout(ui, "the runs", "being worked out");
            return;
        }
        if let Some(e) = run.flow_end.as_ref() {
            ui::readout_colored(ui, "the flow's end: in use", format!("{} of {}", in_use(e, IN_USE), data.d()), FLOW);
            ui::readout_colored(ui, r"its $\sum_i |\beta_i|$", format!("${}$", n3(size_sum(e))), FLOW);
            ui::readout_colored(ui, "to the truth", far(e), FLOW);
            if let Some(b) = data.shortest.as_ref() {
                ui::readout_colored(ui, "to the shortest fit", format!("${}$", n3(distance(e, b))), FLOW);
            }
            if let Some(l) = data.least.as_ref() {
                ui::readout_colored(ui, "to the least sum", format!("${}$", n3(distance(e, &l.beta))), FLOW);
            }
            if let Some(s) = run.flow_end_sharpness() {
                ui::readout_colored(ui, "$S$ there", format!("${}$", n3(s)), FLOW);
            }
        }
        ui::readout_colored(ui, "the flow fits (1 %) at", run.flow_fitted.map_or("not by the end".to_string(), |t| format!("$t = {}$", num(t, 2))), FLOW);
        ui::readout(ui, "the charts' time runs to", format!("$t = {}$", n3(run.horizon)));
        let how = match run.ending {
            Ending::Fits => "fits".to_string(),
            Ending::Moving => "still moving".to_string(),
            Ending::Hops => "hops".to_string(),
            Ending::Thrown(k) => format!("thrown off at step {}", num_count(k)),
        };
        ui::readout_colored(ui, "descent at that time", how, DESCENT);
        // (where descent ends, worked out as the flow's end is; with no end, where it is
        // at the end of the charts' time)
        // (the end keeps each w₁ᵢ² − w₂ᵢ² as descent has it by then)
        let (end, kept, label, figures) = match run.desc_lim.as_ref() {
            Some(w) => (w.clone(), run.w.kept(), "descent's end: in use", DESC_FIGURES),
            None => (run.desc_end(), run.desc_end().kept(), "descent then: in use", 3),
        };
        let b = end.beta();
        if !matches!(run.ending, Ending::Thrown(_)) {
            ui::readout_colored(ui, label, format!("{} of {}", in_use(&b, IN_USE), data.d()), DESCENT);
            ui::readout_colored(ui, r"its $\sum_i |\beta_i|$", format!("${}$", n3(size_sum(&b))), DESCENT);
            ui::readout_colored(ui, "to the truth", far_to(&b, figures), DESCENT);
            ui::readout_colored(ui, "$S$ there", format!("${}$", n3(run.desc_end_sharpness())), DESCENT);
            let a2 = run.set.alpha * run.set.alpha;
            let least = kept.iter().fold(f64::INFINITY, |m, k| m.min(*k / a2));
            ui::readout_colored(ui, r"least $(w_{1i}^2 - w_{2i}^2)/\alpha^2$", format!("${}$", n3(least)), KEPT);
        }
        ui::readout_colored(ui, "descent fits (1 %) at", run.desc_fitted.map_or("not by the end".to_string(), |k| format!(r"step {} ($t = {}$)", num_count(k), num(k as f64 * run.set.eta, 2))), DESCENT);
        ui::readout_colored(ui, r"$2/\eta$", short(2.0 / run.set.eta, 3), LIMIT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene as experiment `k`'s button leaves it, run at 60 frames a second until it
    /// has come to rest.
    fn run(k: usize) -> ProdDiag {
        let mut scene = ProdDiag::new();
        for _ in 0..30 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
        }
        scene.set_up(k);
        for _ in 0..60 * 600 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
            if scene.at_rest() {
                break;
            }
        }
        assert!(scene.at_rest(), "experiment {k} has not come to rest");
        let t = &TRIALS[k];
        assert!(scene.set == t.set.kept() && scene.run.set == scene.set && scene.lens == t.lens && scene.film.ended());
        scene
    }

    /// When the flow's weight i is first half-way to where the flow ends (between records,
    /// on the straight line between them).
    fn half_way(r: &Run, i: usize) -> Option<f64> {
        let end = r.flow_end.as_ref()?.get(i).copied()?;
        let half = 0.5 * end.abs();
        let j = r.flow.iter().position(|b| b[i].abs() >= half)?;
        if j == 0 {
            return Some(0.0);
        }
        let (a, b) = (r.flow[j - 1][i].abs(), r.flow[j][i].abs());
        let h = r.horizon / RECORDS as f64;
        Some(h * ((j - 1) as f64 + (half - a) / (b - a)))
    }

    /// Whether `v` rounds to the number written `shown` (to the places it is written to:
    /// "0.0014", "5.59e-5", "37.4").
    fn shows(v: f64, shown: &str) -> bool {
        let (mantissa, power) = match shown.split_once('e') {
            Some((m, e)) => (m, e.parse::<i32>().unwrap_or(0)),
            None => (shown, 0),
        };
        let places = mantissa.split_once('.').map_or(0, |(_, f)| f.len()) as i32;
        let target: f64 = shown.parse().unwrap_or(f64::NAN);
        (v - target).abs() <= 0.5 * 10f64.powi(power - places) * (1.0 + 1e-9)
    }

    /// Every number in `numbers` is written in the caption of experiment `k`.
    fn written(k: usize, numbers: &[&str]) {
        for n in numbers {
            assert!(TRIALS[k].caption.contains(n), "experiment {k} does not say {n}");
        }
    }

    fn truth_of(r: &Run) -> Vec<f64> {
        r.data.truth.clone().unwrap_or_default()
    }

    /// Where descent ends in a worked-out run (NaN where it has no end).
    fn desc_end_of(r: &Run) -> Vec<f64> {
        r.desc_lim.as_ref().map_or_else(|| vec![f64::NAN; r.data.d()], |w| w.beta())
    }

    fn least_of(r: &Run) -> Vec<f64> {
        r.data.least.as_ref().map(|l| l.beta.clone()).unwrap_or_default()
    }

    fn shortest_of(r: &Run) -> Vec<f64> {
        r.data.shortest.clone().unwrap_or_default()
    }

    /// A run worked out to its end, without the scene.
    fn worked(set: Setting) -> Run {
        let mut r = Run::new(set);
        r.finish();
        r
    }

    /// The place of α on the dial.
    fn on_dial(alpha: f64) -> usize {
        (0..DIAL_N).find(|j| (dial_alpha(*j) / alpha - 1.0).abs() < 1e-9).expect("on the dial")
    }

    #[test]
    fn a_large_start_does_what_its_caption_says() {
        let s = run(0);
        let r = &s.run;
        let (short, least) = (shortest_of(r), least_of(r));
        assert!(shows(short[0], "0.8") && shows(short[1], "0.4") && least == vec![1.0, 0.0]);
        let end = r.flow_end.clone().unwrap_or_default();
        let len = length(&short);
        let off = r.flow.iter().map(|b| (b[0] * short[1] - b[1] * short[0]).abs() / len).fold(0.0f64, f64::max);
        assert!(shows(off, "0.0014") && shows(distance(&end, &short), "0.0014") && in_use(&end, IN_USE) == 2);
        assert!(shows(r.flow_fitted.unwrap_or(0.0), "0.20") && shows(r.flow_end_sharpness().unwrap_or(0.0), "11.4"));
        // (descent's end, and the flow's: two ends)
        assert!(r.ending == Ending::Fits && shows(distance(&desc_end_of(r), &end), "0.0007"));
        // every weight's speed √(α⁴ + 4β²) stays within 1 % of α² = 9 along the way
        let fastest = r.flow.iter().flatten().map(|b| (81.0 + 4.0 * b * b).sqrt() / 9.0).fold(0.0f64, f64::max);
        assert!(fastest < 1.02, "{fastest}");
        // fitted at 0.20 (the crossing rounds to it; it is past 0.20)
        assert!(r.flow_fitted.unwrap_or(0.0) > 0.2);
        written(0, &["0.0014", "at $t = 0.20$", "0.0007", "$S = 11.4$", "$(0.8, 0.4)$"]);
    }

    #[test]
    fn a_small_start_on_one_equation_does_what_its_caption_says() {
        let s = run(1);
        let r = &s.run;
        let least = least_of(r);
        let end = r.flow_end.clone().unwrap_or_default();
        assert!(shows(end[0], "1.00") && shows(end[1], "0.0005") && shows(distance(&end, &least), "0.00056") && in_use(&end, IN_USE) == 1);
        // β₁ ahead all the way
        assert!(r.flow.iter().skip(1).all(|b| b[0] > b[1] && b[1] > 0.0));
        // along the β₁ axis, never more than 0.0005 from it: β₂ only grows (the residual
        // keeps its sign, and x₂ > 0), so it is never more than where it ends, under 0.0005
        assert!(r.flow.windows(2).all(|w| w[1][1] >= w[0][1]) && end[1] < 0.0005);
        assert!(r.flow.iter().all(|b| b[1] <= end[1]));
        // the faint lines: the ends of the flows from the ladder of starts
        let want = ["0.0001", "0.0006", "0.0056", "0.055", "0.16", "0.38", "0.45"];
        for (a, w) in LADDER.iter().zip(want) {
            let e = r.data.p.flow_end(&[a * a, a * a], &[0.0, 0.0]).unwrap_or_default();
            assert!(shows(distance(&e, &least), w), "{a}: {}", distance(&e, &least));
        }
        // (and the paths drawn end within 0.001 of those ends)
        assert!(s.ladder.done(&r.set));
        for (i, a) in LADDER.iter().enumerate() {
            let e = r.data.p.flow_end(&[a * a, a * a], &[0.0, 0.0]).unwrap_or_default();
            let last = s.ladder.paths[i].last().copied().unwrap_or([f64::NAN; 2]);
            assert!(distance(&last, &e) < 1e-3, "{a}");
        }
        // fitted by 8.70: no later
        assert!(shows(r.flow_fitted.unwrap_or(0.0), "8.70") && r.flow_fitted.unwrap_or(9.0) <= 8.70);
        // the curve of Σq through the end is nearly the diamond: within 3 % of the least sum's
        // |β₁| + |β₂| all the way round
        let a2 = 1e-6;
        let level = diagnet::potential(end[0], a2) + diagnet::potential(end[1], a2);
        let most = level_curve(a2, level, 240).iter().map(|b| (size_sum(b) / size_sum(&least) - 1.0).abs()).fold(0.0f64, f64::max);
        assert!(most < 0.05, "{most}");
        written(1, &["runs along the $\\beta_1$ axis (never more than 0.0005 from it)", "$(1.00, 0.0005)$", "within 5 %", "0.00056", "0.0001, 0.0006, 0.0056, 0.055, 0.16, 0.38 and 0.45", "$t = 8.70$", "0.20"]);
    }

    #[test]
    fn the_start_as_a_dial_does_what_its_caption_says() {
        let s = run(2);
        let r = &s.run;
        assert!(s.dial.done(&r.set));
        let least = least_of(r);
        let at = |a: f64| s.dial.ends[on_dial(a)].clone().unwrap_or_default();
        let gaps: Vec<f64> = [0.1, 0.01, 1e-3, 1e-4].iter().map(|a| distance(&at(*a), &least)).collect();
        assert!(shows(gaps[0], "0.0551") && shows(gaps[1], "0.00558") && shows(gaps[2], "0.000559") && shows(gaps[3], "0.0000559"), "{gaps:?}");
        // in proportion to α: tenfold, to within 2 %
        assert!(gaps.windows(2).all(|w| (w[0] / w[1] / 10.0 - 1.0).abs() < 0.02));
        // the ends slide from the shortest fit to the least sum: nearer the least sum, and
        // farther from the shortest fit, the smaller the start
        let short = shortest_of(r);
        for j in 1..DIAL_N {
            let (a, b) = (s.dial.ends[j - 1].clone().unwrap_or_default(), s.dial.ends[j].clone().unwrap_or_default());
            assert!(distance(&a, &least) < distance(&b, &least) && distance(&a, &short) > distance(&b, &short));
        }
        // the time: 2.30 more for each tenfold smaller start, ln 10 over |g₁| = 1
        let time = |a: f64| s.dial.times[on_dial(a)].unwrap_or(f64::NAN);
        let g = r.data.p.gradient(&[0.0, 0.0]);
        assert!(shows(g[0], "-1"));
        for w in [0.1, 0.01, 1e-3].windows(1) {
            let step = time(w[0] / 10.0) - time(w[0]);
            assert!(shows(step, "2.30") && (step - 10f64.ln() / g[0].abs()).abs() < 0.01, "{step}");
        }
        assert!(shows(time(0.1), "4.10") && shows(time(1e-4), "11.00"));
        written(2, &["For this equation, below", "0.0551, 0.00558, 0.000559 and 0.0000559", "2.30", "4.10 to 11.00", "$g_1 = -1$"]);
    }

    #[test]
    fn twelve_weights_from_a_large_start_do_what_the_caption_says() {
        let s = run(3);
        let r = &s.run;
        let (short, truth) = (shortest_of(r), truth_of(r));
        assert!(truth.iter().filter(|b| **b != 0.0).count() == 2 && r.data.d() == 12 && r.data.p.points() == 5);
        let end = r.flow_end.clone().unwrap_or_default();
        assert!(shows(distance(&end, &short), "0.0030") && in_use(&end, IN_USE) == 9);
        assert!(shows(distance(&end, &truth), "0.674") && shows(distance(&short, &truth), "0.676"));
        // (fitted by 0.12: no later)
        assert!(shows(r.flow_fitted.unwrap_or(0.0), "0.12") && r.flow_fitted.unwrap_or(1.0) <= 0.12 && shows(r.flow_end_sharpness().unwrap_or(0.0), "37.4"));
        written(3, &["0.0030", "9 of the 12", "0.674", "0.676", "$t = 0.12$", "$S = 37.4$"]);
    }

    #[test]
    fn twelve_weights_from_a_small_start_do_what_the_caption_says() {
        let s = run(4);
        let r = &s.run;
        let (least, truth) = (least_of(r), truth_of(r));
        // the two weights in use rise one at a time; the rest stay near 0
        assert!(shows(half_way(r, 0).unwrap_or(0.0), "3.2") && shows(half_way(r, 10).unwrap_or(0.0), "8.9"));
        let end = r.flow_end.clone().unwrap_or_default();
        assert!(in_use(&end, IN_USE) == 2 && end[0].abs() > 1.0 && end[10].abs() > 0.5);
        assert!(r.flow.iter().all(|b| (0..12).filter(|i| *i != 0 && *i != 10).all(|i| b[i].abs() < 0.05)));
        assert!(shows(distance(&end, &truth), "0.00038") && distance(&least, &truth) < 1e-9 && r.data.least.as_ref().is_some_and(|l| l.unique == Some(true)));
        // descent's end (held against a long run in `descent_ends_where_long_runs_of_descent_get`)
        assert!(r.ending == Ending::Fits && shows(distance(&desc_end_of(r), &truth), "0.00048"));
        assert!(shows(r.flow_fitted.unwrap_or(0.0), "9.6") && r.flow_fitted.unwrap_or(10.0) <= 9.6 && shows(r.flow_end_sharpness().unwrap_or(0.0), "4.57"));
        written(4, &["$t = 3.2$", "$t = 8.9$", "2 of the 12", "0.00038", "a little farther from the truth, 0.00048", "$t = 9.6$", "$S = 4.57$"]);
    }

    #[test]
    fn the_price_of_a_small_start_is_what_the_caption_says() {
        let s = run(5);
        let r = &s.run;
        assert!(s.dial.done(&r.set));
        let truth = truth_of(r);
        let time = |a: f64| s.dial.times[on_dial(a)].unwrap_or(f64::NAN);
        let steps: Vec<f64> = [0.1, 0.01, 1e-3].iter().map(|a| time(a / 10.0) - time(*a)).collect();
        assert!(shows(steps[0], "2.81") && shows(steps[1], "2.78") && shows(steps[2], "2.78"), "{steps:?}");
        assert!(shows(time(0.1), "3.99") && shows(time(1e-4), "12.37") && shows(time(3.0), "0.12"));
        let gap = |a: f64| distance(&s.dial.ends[on_dial(a)].clone().unwrap_or_default(), &truth);
        let gaps: Vec<f64> = [0.1, 0.01, 1e-3, 1e-4].iter().map(|a| gap(*a)).collect();
        assert!(shows(gaps[0], "0.081") && shows(gaps[1], "0.0056") && shows(gaps[2], "0.00038") && shows(gaps[3], "0.000026"), "{gaps:?}");
        // about fifteenfold each time (14 to 16), and the power over the three decades
        assert!(gaps.windows(2).all(|w| w[0] / w[1] > 14.0 && w[0] / w[1] < 16.0));
        assert!(shows((gaps[0] / gaps[3]).log10() / 3.0, "1.17"));
        // descent's ends, the dots: a little farther from the truth than the flow's, every
        // one from α = 10⁻⁴ to 0.1 (held against a long run in
        // `descent_ends_where_long_runs_of_descent_get`)
        let desc = |a: f64| distance(&s.dial.desc[on_dial(a)].0.clone().unwrap_or_default(), &truth);
        assert!(shows(desc(1e-4), "0.000036"), "{}", desc(1e-4));
        assert!((0..=30).all(|j| s.dial.desc[j].0.is_some() && desc(dial_alpha(j)) > gap(dial_alpha(j))));
        // with seed 1 (the same sizes) the gap closes far more slowly: less than fivefold
        // over the three tenfold steps, against more than three thousandfold here
        let (p, t1) = diagnet::draw(12, 5, 2, 1, 0.0);
        let gap1 = |a: f64| distance(&p.flow_end(&[a * a; 12], &[0.0; 12]).unwrap_or_default(), &t1);
        assert!(gap1(0.1) / gap1(1e-4) < 5.0 && gaps[0] / gaps[3] > 3000.0, "{} {}", gap1(0.1), gap1(1e-4));
        written(5, &["on this data it grows like", "What it buys on this data (middle chart; with seed 1 the gap closes far more slowly)", "2.81, 2.78 and 2.78", "3.99 to 12.37", "0.12", "0.081, 0.0056, 0.00038 and 0.000026", "1.17", "0.000036", "0.000026"]);
    }

    #[test]
    fn a_truth_with_every_weight_in_use_does_what_the_caption_says() {
        let s = run(6);
        let r = &s.run;
        assert!(s.dial.done(&r.set));
        let (short, least, truth) = (shortest_of(r), least_of(r), truth_of(r));
        assert!(truth.iter().all(|b| *b != 0.0));
        let end = r.flow_end.clone().unwrap_or_default();
        assert!(in_use(&end, IN_USE) == 5 && shows(distance(&end, &least), "0.053"));
        assert!(shows(distance(&end, &truth), "3.60") && shows(distance(&short, &truth), "1.65"));
        let big = s.dial.ends[on_dial(3.0)].clone().unwrap_or_default();
        assert!(shows(distance(&big, &short), "0.028") && shows(distance(&big, &truth), "1.66"), "{} {}", distance(&big, &short), distance(&big, &truth));
        // nearer the truth the larger the start, all the way along the dial
        for j in 1..DIAL_N {
            let (a, b) = (s.dial.ends[j - 1].clone().unwrap_or_default(), s.dial.ends[j].clone().unwrap_or_default());
            assert!(distance(&b, &truth) < distance(&a, &truth), "{j}");
        }
        // (the next experiment: a truth with 2 weights in use, and the small start farther
        // from it than the shortest fit is; `too_few_data_do_what_the_caption_says`)
        written(6, &["(5, within 0.053", "3.60", "1.65", "0.028", "1.66", "A small start is not better in itself", "which can help when the truth is one (the next experiment shows it need not)"]);
    }

    #[test]
    fn too_few_data_do_what_the_caption_says() {
        let s = run(7);
        let r = &s.run;
        let (short, least, truth) = (shortest_of(r), least_of(r), truth_of(r));
        // the least sum uses 3 weights, none of them the truth's
        assert!(in_use(&least, IN_USE) == 3 && (0..12).all(|i| least[i] == 0.0 || truth[i] == 0.0));
        assert!(shows(size_sum(&least), "0.756") && shows(size_sum(&truth), "2.19") && shows(distance(&least, &truth), "1.65"));
        let end = r.flow_end.clone().unwrap_or_default();
        assert!(shows(distance(&end, &least), "0.0057") && shows(distance(&short, &truth), "1.47"));
        // (a truth with few weights in use, and the small start's end farther from it than
        // the shortest fit: what the experiment before says this one shows)
        assert!(truth.iter().filter(|b| **b != 0.0).count() == 2 && distance(&end, &truth) > distance(&short, &truth));
        // one at a time, and the wait at about 1 %
        assert!(shows(half_way(r, 7).unwrap_or(0.0), "4.2") && shows(half_way(r, 2).unwrap_or(0.0), "54") && shows(half_way(r, 1).unwrap_or(0.0), "100"));
        let share = |t: f64| 100.0 * r.data.p.loss(&r.flow_at(t)) / r.data.start_loss;
        assert!(shows(share(10.0), "1.18") && shows(share(20.0), "1.15") && shows(share(30.0), "1.11"));
        written(7, &["is here not the truth", "0.756", "2.19", "1.65", "0.0057", "1.47", "$t = 4.2$", "1.18 %, 1.15 % and 1.11 %", "$t = 54$", "(at 100)"]);
    }

    #[test]
    fn a_longer_step_does_what_its_caption_says() {
        let s = run(8);
        let r = &s.run;
        let truth = truth_of(r);
        let (fs, limit) = (r.flow_end_sharpness().unwrap_or(0.0), 2.0 / r.set.eta);
        assert!(shows(fs, "4.57") && limit == 5.0);
        // what each input keeps where descent ends (the same as at the end of the charts'
        // time: the end keeps it; a long run holds it in
        // `descent_ends_where_long_runs_of_descent_get`)
        let w = r.desc_lim.clone().expect("an end");
        let kept: Vec<f64> = r.w.kept().iter().map(|k| k / (r.set.alpha * r.set.alpha)).collect();
        assert!(kept[0] < 1e-4 && shows(kept[10], "0.049"), "{kept:?}");
        assert!(w.kept().iter().zip(r.w.kept()).all(|(a, b)| (a - b).abs() < 1e-12));
        // descent's end and the flow's: near, not the same
        let (b, end) = (w.beta(), r.flow_end.clone().unwrap_or_default());
        assert!(r.ending == Ending::Fits && shows(distance(&b, &truth), "0.00089") && shows(distance(&end, &truth), "0.00038"));
        assert!(shows(size_sum(&b), "1.8835") && shows(size_sum(&end), "1.8830"));
        // the longer the step, the farther from the truth descent's end, each with 2 weights
        // in use
        let want = ["0.00039", "0.00048", "0.00060", "0.00074", "0.00089"];
        let mut was = distance(&end, &truth);
        for (eta, w) in [0.01, 0.1, 0.2, 0.3, 0.4].iter().zip(want) {
            let other = worked(Setting { eta: *eta, ..r.set });
            let e = desc_end_of(&other);
            assert!(other.ending == Ending::Fits && shows(distance(&e, &truth), w) && in_use(&e, IN_USE) == 2, "{eta}: {}", distance(&e, &truth));
            assert!(distance(&e, &truth) > was);
            was = distance(&e, &truth);
        }
        // at the end of the charts' time, both still on their way
        assert!(shows(r.horizon, "16.1") && r.steps() == 40 && r.desc_end() == r.w);
        assert!(shows(distance(&r.desc_end().beta(), &truth), "0.0037") && shows(distance(&r.flow_at(r.horizon), &truth), "0.0021"));
        // (and where descent ends does not hang on where the charts' time ends: from where
        // it is when its loss is first under a millionth of the start's, the same end)
        let mut first = Weights::start(12, r.set.alpha);
        while r.data.p.loss(&first.beta()) > OVER * r.data.start_loss {
            first = r.data.p.step(&first, r.set.eta);
        }
        let early = r.data.p.descent_end(&first, r.set.eta).expect("an end");
        assert!(distance(&early.beta(), &b) < 1e-9, "{}", distance(&early.beta(), &b));
        let over = worked(Setting { eta: 0.5, ..r.set });
        let b = over.desc_end().beta();
        assert!(over.ending == Ending::Moving && over.desc_lim.is_none() && over.horizon == 400.0 && shows(distance(&b, &truth), "0.64") && in_use(&b, IN_USE) == 6);
        written(8, &["$S = 4.57$", "0.049", "0.00089 from the truth against the flow's 0.00038", "1.8835", "1.8830", "On this data a longer step", "0.00039, 0.00048, 0.00060, 0.00074 and 0.00089", "each with 2 weights in use", "$t = 16.1$", "after its 40 steps, is 0.0037", "the flow 0.0021", "$t = 400$", "0.64", "6 weights"]);
    }

    /// Where descent ends, as the scene works it out (from where it is at the end of the
    /// charts' time, or for the dial once its loss is under a millionth of the start's), is
    /// within 10⁻⁷ of where descent run on for a long time gets, and so to the figures
    /// written: for every experiment's run, the steps of experiment 9, and the dial's dot
    /// at α = 10⁻⁴ in experiment 6. (Ignored: it takes tens of millions of steps, some
    /// seconds; run it with `-- --include-ignored`.)
    #[test]
    #[ignore = "tens of millions of steps of descent: some seconds"]
    fn descent_ends_where_long_runs_of_descent_get() {
        let mut runs: Vec<(Setting, Option<&str>)> = TRIALS.iter().map(|t| (t.set, None)).collect();
        // (the figures written of where descent gets: experiments 5 and 9)
        runs[4].1 = Some("0.00048");
        runs[8].1 = Some("0.00089");
        runs.extend([(0.01, "0.00039"), (0.1, "0.00048"), (0.2, "0.00060"), (0.3, "0.00074")].map(|(eta, w)| (Setting { eta, ..TRIALS[8].set }, Some(w))));
        for (set, written) in runs {
            let r = worked(set);
            // (experiments 1 to 9 all fit, and end)
            let end = r.desc_lim.clone().unwrap_or_else(|| panic!("{set:?}: no end"));
            let (w, still) = run_on(&r.data.p, r.w.clone(), set.eta);
            let gap = distance(&w.beta(), &end.beta());
            assert!(still && gap < 1e-7, "{set:?}: {gap}");
            // (and it keeps what it kept: each w₁ᵢ² − w₂ᵢ² within a thousandth of α² of it,
            // the rounding of a difference of two nearly equal squares included)
            let drift = w.kept().iter().zip(end.kept()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs())) / (set.alpha * set.alpha);
            assert!(drift < 1e-3, "{set:?}: {drift}");
            if let Some(shown) = written {
                assert!(shows(distance(&w.beta(), &truth_of(&r)), shown), "{set:?}");
            }
            // (experiment 1: beside the flow's end; experiment 9: its sum, and what β₁₁ keeps)
            if set == TRIALS[0].set {
                assert!(shows(distance(&w.beta(), r.flow_end.as_ref().expect("an end")), "0.0007"));
            }
            if set == TRIALS[8].set {
                assert!(shows(size_sum(&w.beta()), "1.8835") && shows(w.kept()[10] / 1e-6, "0.049") && w.kept()[0] < 1e-10);
            }
        }
        // the dot at α = 10⁻⁴ (η = 0.1), from where descent is once its loss is under a
        // millionth of the start's: it is slow to get there
        let (p, truth) = diagnet::draw(12, 5, 2, 26, 0.0);
        let over = OVER * p.loss(&[0.0; 12]);
        let mut w = Weights::start(12, 1e-4);
        while p.loss(&w.beta()) > over {
            w = p.step(&w, 0.1);
        }
        let end = p.descent_end(&w, 0.1).expect("an end").beta();
        let (w, still) = run_on(&p, w, 0.1);
        let gap = distance(&w.beta(), &end);
        assert!(still && gap < 1e-7 && shows(distance(&w.beta(), &truth), "0.000036"), "{gap}");
    }

    /// Descent run on from `w` until it no longer moves (by under 10⁻¹⁰ over a time of
    /// 10⁴), or for a time of 3·10⁶ at most: where it gets, and whether it got still.
    fn run_on(p: &Problem, mut w: Weights, eta: f64) -> (Weights, bool) {
        let chunk = (1e4 / eta).ceil() as usize;
        for _ in 0..300 {
            let was = w.beta();
            for _ in 0..chunk {
                w = p.step(&w, eta);
            }
            if distance(&w.beta(), &was) < 1e-10 {
                return (w, true);
            }
        }
        (w, false)
    }

    /// From a small start the flow ends with fewer weights in use than from a large one,
    /// and nearer the fit of least Σ|βᵢ|: over 40 draws of each of four sizes of data.
    #[test]
    fn a_small_start_ends_with_fewer_weights_in_use_over_many_draws() {
        for (d, n, m) in [(12, 5, 2), (12, 5, 12), (12, 3, 2), (20, 6, 3)] {
            for seed in 1..=40 {
                let (p, _) = diagnet::draw(d, n, m, seed, 0.0);
                let end = |a: f64| p.flow_end(&vec![a * a; d], &vec![0.0; d]).unwrap_or_default();
                let (small, large) = (end(1e-3), end(3.0));
                let least = p.least_sum().expect("a least sum").beta;
                assert!(in_use(&small, IN_USE) < in_use(&large, IN_USE), "{d} {n} {m} {seed}");
                assert!(distance(&small, &least) < distance(&large, &least), "{d} {n} {m} {seed}");
            }
        }
    }

    /// A link leads back to the state it was made in, and one that says nothing, or
    /// nonsense, leaves things as they were (kept to the controls' ranges).
    #[test]
    fn a_link_leads_back_to_its_state() {
        let mut scene = ProdDiag::new();
        assert_eq!(scene.link(), None);
        scene.lens = Lens::Sharp;
        scene.look.ladder_on = false;
        scene.look.shapes = 0.3;
        scene.ask(drawn(9, 4, 3, 17, 0.02, 0.3), false);
        let link = scene.link().expect("a link");
        let mut other = ProdDiag::new();
        other.open_link(&link);
        assert!(other.set == scene.set && other.lens == Lens::Sharp && other.look == scene.look, "{link}: {:?}", other.set);
        assert_eq!(other.link(), Some(link));
        // an equation by hand
        scene.ask(by_hand(-0.7, 2.0, 1.5, 0.2, 0.1), false);
        let link = scene.link().expect("a link");
        let mut other = ProdDiag::new();
        other.open_link(&link);
        assert!(other.set == scene.set, "{link}");
        for lens in Lens::ALL {
            scene.lens = lens;
            let mut again = ProdDiag::new();
            again.open_link(&scene.link().unwrap_or_default());
            assert_eq!(again.lens, lens);
        }
        let mut odd = ProdDiag::new();
        odd.open_link("d=99&n=0&k=50&seed=0&noise=-3&a=nan&eta=1e9&eq=1,x&lens=nothing&look=zzz&zzz");
        assert!(odd.set == Setting { d: D_MOST, n: 1, m: D_MOST, seed: 1, noise: 0.0, hand: None, alpha: TRIALS[OPENING].set.alpha, eta: ETA_HI }.kept() && odd.lens == TRIALS[OPENING].lens && odd.look == Look::FULL, "{:?}", odd.set);
    }

    /// Whatever is asked, by buttons, links or hands, every number stays finite, the words
    /// say nothing that is not a number, nothing panics, and the scene comes to rest.
    #[test]
    fn degenerate_input_leaves_everything_finite_and_comes_to_rest() {
        let sets = [
            drawn(2, 1, 0, 1, 0.1, 0.1),
            drawn(2, 2, 2, 3, 1e-4, 2.0),
            drawn(24, 24, 24, 5, 3.0, 0.05),
            drawn(24, 1, 1, 7, 1e-4, 0.5),
            drawn(5, 5, 0, 9, 0.3, 0.01),
            drawn(8, 3, 8, 11, 3.0, 2.0),
            Setting { noise: 1.0, ..drawn(10, 4, 2, 13, 0.01, 0.2) },
            by_hand(0.0, 1.0, 1.0, 1e-3, 0.1),
            by_hand(1.0, 0.0, -2.0, 3.0, 0.1),
            by_hand(1.0, 1.0, 1.0, 1e-3, 0.1),
            by_hand(1.0, 0.5, 0.0, 0.1, 0.1),
            by_hand(f64::NAN, f64::INFINITY, 1e9, f64::NAN, -1.0),
            Setting { d: 0, n: 99, m: 99, seed: 0, noise: f64::NAN, hand: None, alpha: 0.0, eta: 1e9 },
        ];
        for set in sets {
            let r = worked(set);
            let k = r.set;
            assert!(k.alpha > 0.0 && k.eta > 0.0 && k.d >= 2 && k.n >= 1 && k.n <= k.d && k.m <= k.d, "{k:?}");
            assert!(r.horizon.is_finite() && r.horizon > 0.0, "{k:?}");
            assert!(r.flow.len() == RECORDS + 1 && r.flow.iter().flatten().all(|v| v.is_finite()), "{k:?}");
            assert!(r.desc.iter().all(|(_, w)| w.finite()) && r.first.iter().all(|w| w.finite()), "{k:?}");
            for t in [0.0, 0.5 * r.horizon, r.horizon, 2.0 * r.horizon, f64::NAN] {
                assert!(r.flow_at(t).iter().chain(&r.desc_at(t)).all(|v| v.is_finite()), "{k:?} {t}");
            }
            let words = [ProdDiag::ending_words(&r), ProdDiag::flow_words(&r)].join(" ");
            assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
        }
        // a column of zeros: that weight never moves, under either rule
        let r = worked(by_hand(0.0, 1.0, 1.0, 1e-3, 0.1));
        assert!(r.flow.iter().all(|b| b[0] == 0.0) && r.desc.iter().all(|(_, w)| w.beta()[0] == 0.0));
        // y = 0: the start fits already, and nothing moves
        let r = worked(by_hand(1.0, 0.5, 0.0, 0.1, 0.1));
        assert!(r.flow.iter().flatten().all(|v| *v == 0.0) && r.desc.iter().all(|(_, w)| w.beta().iter().all(|v| *v == 0.0)));
        // a tie: |x₁| = |x₂|; the flow goes to the middle of the tied fits, the shortest
        for alpha in [1e-4, 1e-3, 0.1, 3.0] {
            let r = worked(by_hand(1.0, 1.0, 1.0, alpha, 0.1));
            assert!(r.data.least.as_ref().is_some_and(|l| l.unique == Some(false) && l.ties.len() == 2));
            let end = r.flow_end.clone().unwrap_or_default();
            assert!((end[0] - 0.5).abs() < 1e-9 && (end[1] - 0.5).abs() < 1e-9 && distance(&end, &shortest_of(&r)) < 1e-9);
        }
        let r = worked(by_hand(1.0, -1.0, 1.0, 1e-3, 0.1));
        let end = r.flow_end.clone().unwrap_or_default();
        assert!((end[0] - 0.5).abs() < 1e-9 && (end[1] + 0.5).abs() < 1e-9);
        // the scene, through buttons, hands and links, with every lens
        let mut scene = ProdDiag::new();
        for (i, set) in sets.iter().enumerate() {
            scene.lens = Lens::ALL[i % Lens::ALL.len()];
            scene.ask(*set, i % 2 == 0);
            for _ in 0..60 * 120 {
                scene.advance(1.0 / 60.0, 1.0 / 60.0);
                if scene.at_rest() {
                    break;
                }
            }
            assert!(scene.at_rest(), "{:?}", scene.set);
            assert!(scene.ranges.shown.iter().all(|v| v.is_finite()) && scene.drawn.iter().flatten().all(|v| v.is_finite()));
            let words = scene.status();
            assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
        }
    }

    /// Worked out a slice at a time, a run is what it is worked out all at once.
    #[test]
    fn work_in_slices_is_the_same_as_all_at_once() {
        for set in [TRIALS[1].set, TRIALS[4].set, drawn(6, 3, 2, 4, 0.05, 0.3)] {
            let whole = worked(set);
            let mut sliced = Run::new(set);
            let none = crate::clock::Budget::new(0.0);
            let mut slices = 0;
            while !sliced.done() {
                sliced.work(&none);
                slices += 1;
                assert!(slices < 1_000_000);
            }
            assert!(slices > 3);
            assert!(sliced.horizon == whole.horizon && sliced.flow == whole.flow && sliced.desc.len() == whole.desc.len() && sliced.ending == whole.ending);
            assert!(sliced.desc.iter().zip(&whole.desc).all(|(a, b)| a.0 == b.0 && a.1 == b.1));
        }
    }

    /// "A bare picture" leaves the two runs' paths and their points, and nothing else; and
    /// what is switched on survives a link.
    #[test]
    fn a_bare_picture_leaves_only_the_runs() {
        let b = Look::BARE;
        assert!(b.descent && b.flow);
        assert!(!b.fits && !b.truth && !b.answers && b.shapes() == 0.0 && !b.level && b.ladder() == 0.0 && !b.flow_end && !b.names && !b.numbers && !b.charts);
        for look in [Look::FULL, Look::BARE, Look { ladder: 0.2, shapes_on: false, ..Look::FULL }] {
            assert_eq!(Look::from_code(&look.code()), Some(look));
        }
    }

    /// A new setting from a button: the points never jump, and the film plays once the run
    /// is worked out; one step at a time.
    #[test]
    fn a_new_setting_glides_and_the_points_never_jump() {
        let mut scene = ProdDiag::new();
        for _ in 0..100 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
        }
        scene.set_up(0);
        let mut dots = scene.drawn.clone();
        let mut played = false;
        for _ in 0..900 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
            for i in 0..2 {
                let d = distance(&scene.drawn[i], &dots[i]);
                assert!(d < 0.3, "point {i} jumped {d}");
            }
            played |= scene.film.at() > 0.0;
            dots = scene.drawn.clone();
        }
        assert!(played && scene.at_rest());
        scene.restart();
        scene.step_once();
        assert!(!scene.film.playing && (scene.film.at() - scene.run.set.eta).abs() < 1e-9);
        scene.step_once();
        assert!((scene.film.at() - 2.0 * scene.run.set.eta).abs() < 1e-9);
    }

    /// Everything fits the canvas, from a phone to a desktop.
    #[test]
    fn the_layout_fits_every_canvas() {
        for (w, h) in [(1078.0, 1000.0), (1600.0, 1000.0), (1100.0, 700.0), (390.0, 800.0), (390.0, 560.0), (800.0, 600.0), (240.0, 180.0), (700.0, 1000.0), (1300.0, 500.0)] {
            for inset in [0.0, 46.0] {
                let view = Vec2::new(w, h);
                let lay = Layout::of(view, inset);
                let inside = |r: Rect| r.0.cmpge(Vec2::splat(-0.5)).all() && r.1.cmple(view + Vec2::splat(0.5)).all() && r.1.x > r.0.x && r.1.y > r.0.y;
                assert!(inside(lay.main) && (lay.main.1.x - lay.main.0.x - (lay.main.1.y - lay.main.0.y)).abs() < 0.5, "{w}x{h}: {lay:?}");
                assert!(lay.main.0.y >= inset, "{w}x{h}: under the buttons");
                if !lay.compact {
                    assert!(inside(lay.lens) && lay.film.iter().chain(&lay.tabs).all(|r| inside(*r)), "{w}x{h}: {lay:?}");
                    let overlap = |a: Rect, b: Rect| a.0.x < b.1.x && b.0.x < a.1.x && a.0.y < b.1.y && b.0.y < a.1.y;
                    assert!(!overlap(lay.main, lay.lens) && lay.tabs.iter().all(|t| !overlap(*t, lay.lens) && !overlap(*t, lay.main)), "{w}x{h}: {lay:?}");
                    assert!(lay.lens.1.y - lay.lens.0.y > 120.0, "{w}x{h}: {lay:?}");
                    if lay.under.0.x > -1000.0 {
                        assert!(inside(lay.under) && !overlap(lay.under, lay.main) && !overlap(lay.under, lay.lens), "{w}x{h}: {lay:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_experiment_comes_to_rest() {
        for k in 0..TRIALS.len() {
            let s = run(k);
            assert!(s.run.done() && s.run.horizon > 0.0);
        }
    }
}
