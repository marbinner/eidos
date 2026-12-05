//! Noisy steps on two weights in a row, y = w₁w₂x: the network of `prod1` with one
//! change. Beside gradient flow and plain gradient descent (which steps down the loss of
//! all the points) runs a third rule, noisy descent, whose every step sees only a few of
//! the points, drawn afresh (or the whole loss with a fresh error in its slope). The
//! flow and plain descent (with a short step) head for one point of the floor of minima
//! and stay by it; noisy descent never stops: its imbalance w₁² − w₂² shrinks at every
//! step, and it slides along the floor towards its flattest point. The plane of the
//! weights with the three rules and a cloud of noisy runs, the data with this step's
//! batch lit, charts over the shared time, and the slide's rate measured against the step
//! and the batch.
//!
//! One noisy step is one step of `crate::math::product::Pair` for the step's own problem:
//! a batch's half mean squared error is ½c_B(w₁w₂ − a_B)² plus what the weights cannot
//! change, with a_B the batch's own least-squares slope and c_B its mean of x². What the
//! library lacks for this (drawing the batches, the runs, the rate measured) is here,
//! with its tests at the foot.

use super::*;
use crate::math::product::{imbalance2, Fate, Pair};
use crate::scenes::linalg::bench::{self, Control};
use crate::scenes::stats::plot::{self, Axis, Film, Label, Labels, Plot, Rect};

pub const DEF: SceneDef = SceneDef {
    id: "prodnoise",
    title: "Noisy steps: the slide to the flattest answer",
    group: GROUP,
    blurb: "Two weights in a row, trained on a few points at a time. The flow and plain gradient descent (with a short step) head for one point of the floor of answers and stay by it; noisy steps keep sliding along the floor, towards the point where it is flattest.",
    make: |_| Box::new(ProdNoise::new()),
};

// ----- the problem ------------------------------------------------------------------------

/// The weight plane drawn: w₁ and w₂ from −W to W.
const W: f64 = 3.0;
/// The slope a, from −A_MAX to A_MAX.
const A_MAX: f64 = 2.0;
/// c, the mean of x², from C_LO to C_HI (logarithmically).
const C_LO: f64 = 0.25;
const C_HI: f64 = 4.0;
/// The step η, from ETA_LO to ETA_HI (logarithmically).
const ETA_LO: f64 = 0.005;
const ETA_HI: f64 = 2.0;
/// The largest fresh error σ, and the largest scatter of the points about the line.
const SIGMA_HI: f64 = 2.0;
const SCATTER_HI: f64 = 2.0;
/// How many points there may be (a batch is a set of bits: at most 256).
const N_LO: usize = 2;
const N_HI: usize = 200;
/// How many noisy runs may be shown at once.
const RUNS_HI: usize = 300;
/// The most steps a run is followed for: the charts' time ends here whatever the slide.
const MOST: usize = 40_000;
/// The fewest steps shown when there is noise (so that a run can be seen to be thrown
/// off, or not).
const FEWEST: usize = 400;
/// How many times the imbalance is to fall by e, at the rate the law gives, in the time
/// shown.
const SLIDE_FOLDS: f64 = 6.0;
/// The flow is drawn through this many intervals of time in the plane, and this many
/// across a chart.
const FLOW_N: usize = 600;
const CHART_FLOW_N: usize = 300;
/// A weight further out than this, or not a number, is a run thrown off.
const BIG: f64 = 1e6;
/// The longest time shown when there is no noise (times 1/c), as in `prod1`.
const LONGEST: f64 = 200.0;
/// How near its end a run's product must be (as a share of the way from its start) for
/// it to be over, as far as the charts' time goes.
const NEAR: f64 = 1e-3;

/// What noise a noisy step has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Noise {
    /// Its gradient is that of a batch of B of the N points, drawn afresh at every step
    /// without putting back (B different points, every set of B equally likely).
    Batches,
    /// Its gradient is that of the whole loss with the slope a + σξ, ξ standard normal,
    /// drawn afresh at every step.
    Fresh,
}

impl Noise {
    fn tag(self) -> &'static str {
        match self {
            Noise::Batches => "batches",
            Noise::Fresh => "fresh",
        }
    }
}

/// Everything that defines the problem and the runs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    a: f64,
    c: f64,
    eta: f64,
    start: [f64; 2],
    noise: Noise,
    /// The points N, the batch B, the scatter of the points about the line (the root
    /// mean square of ε).
    n: usize,
    b: usize,
    scatter: f64,
    /// The fresh error's spread σ.
    sigma: f64,
    /// The seed of the draws, and how many noisy runs (each with its own draws).
    seed: u32,
    runs: usize,
}

impl Setting {
    /// The same, kept to the ranges the controls have (and a number for what is not one).
    fn kept(self) -> Setting {
        let keep = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        let n = self.n.max(N_LO).min(N_HI);
        Setting {
            a: keep(self.a, -A_MAX, A_MAX, 1.0),
            c: keep(self.c, C_LO, C_HI, 1.0),
            eta: keep(self.eta, ETA_LO, ETA_HI, 0.1),
            start: [keep(self.start[0], -W, W, 0.1), keep(self.start[1], -W, W, 0.1)],
            noise: self.noise,
            n,
            b: self.b.max(1).min(n),
            scatter: keep(self.scatter, 0.0, SCATTER_HI, 1.0),
            sigma: keep(self.sigma, 0.0, SIGMA_HI, 0.5),
            seed: self.seed,
            runs: self.runs.max(1).min(RUNS_HI),
        }
    }

    fn pair(&self) -> Pair {
        Pair::new(self.a, self.c)
    }

    /// The numbers that glide when a setting is changed by a button: a, ln c, ln η and
    /// the start.
    fn numbers(&self) -> [f32; 5] {
        [self.a as f32, self.c.ln() as f32, self.eta.ln() as f32, self.start[0] as f32, self.start[1] as f32]
    }

    /// This setting with the gliding numbers as given.
    fn with_numbers(self, v: &[f32]) -> Setting {
        let at = |i: usize| v.get(i).copied().unwrap_or(0.0) as f64;
        Setting { a: at(0), c: at(1).exp(), eta: at(2).exp(), start: [at(3), at(4)], ..self }.kept()
    }
}

// ----- the data -----------------------------------------------------------------------------

/// The points: x = √c ξ and y = a x + ε, with ξ of mean square 1 and ε a scatter that has
/// nothing in common with ξ (Σ ξε = 0) and the root mean square asked for. So the
/// least-squares slope through the origin is a exactly, c is the mean of x², and half the
/// mean squared error of the line of slope w₁w₂ is ½c(w₁w₂ − a)² plus ½ mean ε². The first
/// N of a fixed pool of draws, so that more points add to those there are.
#[derive(Clone, Debug, PartialEq)]
struct Data {
    n: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    /// x² and xy of each point, and their sums.
    xx: Vec<f64>,
    xy: Vec<f64>,
    sum_xx: f64,
    sum_xy: f64,
    /// The mean of (xε)² over the points: what makes a batch's slope err.
    z2: f64,
}

impl Data {
    fn new(n: usize, a: f64, c: f64, scatter: f64) -> Data {
        let n = n.max(1).min(N_HI);
        let mut rng = Rng::new(41);
        let mut xi = Vec::with_capacity(N_HI);
        let mut eps = Vec::with_capacity(N_HI);
        for _ in 0..N_HI {
            xi.push(rng.normal() as f64);
            eps.push(rng.normal() as f64);
        }
        xi.truncate(n);
        eps.truncate(n);
        let count = n as f64;
        let ms = xi.iter().map(|x| x * x).sum::<f64>() / count;
        for x in &mut xi {
            *x /= ms.sqrt();
        }
        // (take out of ε its part along ξ, and scale what is left)
        let along = xi.iter().zip(&eps).map(|(x, e)| x * e).sum::<f64>() / count;
        for (e, x) in eps.iter_mut().zip(&xi) {
            *e -= along * x;
        }
        let rms = (eps.iter().map(|e| e * e).sum::<f64>() / count).sqrt();
        for e in &mut eps {
            *e = if rms > 1e-12 { *e * scatter / rms } else { 0.0 };
        }
        let x: Vec<f64> = xi.iter().map(|v| c.sqrt() * v).collect();
        let y: Vec<f64> = x.iter().zip(&eps).map(|(x, e)| a * x + e).collect();
        let xx: Vec<f64> = x.iter().map(|v| v * v).collect();
        let xy: Vec<f64> = x.iter().zip(&y).map(|(x, y)| x * y).collect();
        let z2 = x.iter().zip(&eps).map(|(x, e)| (x * e).powi(2)).sum::<f64>() / count;
        Data { n, sum_xx: xx.iter().sum(), sum_xy: xy.iter().sum(), x, y, xx, xy, z2 }
    }

    /// The mean, over every batch of `b` points drawn without putting back, of
    /// (c_B(a_B − a))², the batch's error in the slope weighted by its mean of x²: what
    /// c_B r_B is at a point of the floor of the whole loss (where w₁w₂ = a). Exactly
    /// (N − B)/(B(N − 1)) times the mean of (xε)² over the points: c_B(a_B − a) is the
    /// batch's mean of xε, whose mean over all points is 0, and this is the variance of a
    /// mean of B drawn without putting back from N.
    fn batch_noise(&self, b: usize) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let (n, b) = (self.n as f64, b.max(1).min(self.n) as f64);
        (n - b) / (b * (n - 1.0)) * self.z2
    }
}

impl Setting {
    /// The noise as one number σ, so that one law serves both kinds: at a point of the
    /// floor, the mean of the square of what a step's gradient is made of, c_B r_B, is
    /// c²σ². For fresh errors σ as set; for batches the σ_B with c²σ_B² = the batch noise.
    fn noise_sd(&self, data: &Data) -> f64 {
        match self.noise {
            Noise::Fresh => self.sigma,
            Noise::Batches => data.batch_noise(self.b).max(0.0).sqrt() / self.c,
        }
    }
}

// ----- one noisy step ---------------------------------------------------------------------

/// A set of the points, one bit each.
type Set = [u64; 4];

fn has(s: &Set, i: usize) -> bool {
    s.get(i >> 6).is_some_and(|w| (w >> (i & 63)) & 1 == 1)
}

fn put(s: &mut Set, i: usize) {
    if let Some(w) = s.get_mut(i >> 6) {
        *w |= 1 << (i & 63);
    }
}

/// `take` of the points 0 … n − 1, chosen at random, every set of that size equally
/// likely: one draw for each (Floyd's way: for j from n − take to n − 1, a point at
/// random among 0 … j, or j itself if that one is in already).
fn choose(n: usize, take: usize, rng: &mut Rng) -> Set {
    let n = n.min(256);
    let take = take.min(n);
    let mut s = [0u64; 4];
    for j in n - take..n {
        let t = rng.below(j + 1).min(j);
        let pick = if has(&s, t) { j } else { t };
        put(&mut s, pick);
    }
    s
}

/// The points of a set, in order.
fn members(s: &Set) -> impl Iterator<Item = usize> + '_ {
    s.iter().enumerate().flat_map(|(word, bits)| {
        let mut bits = *bits;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let i = word * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(i)
        })
    })
}

/// What a noisy step needs, worked out once for a setting.
#[derive(Clone, Debug)]
struct Stepper {
    noise: Noise,
    a: f64,
    c: f64,
    eta: f64,
    sigma: f64,
    n: usize,
    b: usize,
    seed: u32,
    xx: Vec<f64>,
    xy: Vec<f64>,
    sum_xx: f64,
    sum_xy: f64,
}

impl Stepper {
    fn new(set: &Setting, data: &Data) -> Stepper {
        Stepper {
            noise: set.noise,
            a: set.a,
            c: set.c,
            eta: set.eta,
            sigma: set.sigma,
            n: data.n,
            b: set.b.max(1).min(data.n),
            seed: set.seed,
            xx: data.xx.clone(),
            xy: data.xy.clone(),
            sum_xx: data.sum_xx,
            sum_xy: data.sum_xy,
        }
    }

    /// The draws of step k of run `run`, from a generator of their own: so that any step
    /// can be drawn again by itself (the data's lit batch is step k's of the first run).
    fn draws(&self, run: usize, k: usize) -> Rng {
        Rng::new((self.seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((run as u64) << 40) ^ k as u64)
    }

    /// The batch of step k of run `run`, and whether the set drawn is the batch itself
    /// (else it is the points the batch leaves out: whichever is smaller is drawn).
    fn drawn(&self, run: usize, k: usize) -> (Set, bool) {
        let mut rng = self.draws(run, k);
        let (b, n) = (self.b, self.n);
        if b <= n - b {
            (choose(n, b, &mut rng), true)
        } else {
            (choose(n, n - b, &mut rng), false)
        }
    }

    /// The batch of step k of run `run` (none for fresh errors).
    fn batch(&self, run: usize, k: usize) -> Option<Set> {
        if self.noise != Noise::Batches {
            return None;
        }
        let (s, is_batch) = self.drawn(run, k);
        if is_batch {
            return Some(s);
        }
        let mut all = [0u64; 4];
        for i in 0..self.n {
            if !has(&s, i) {
                put(&mut all, i);
            }
        }
        Some(all)
    }

    /// The problem step k of run `run` steps down: for a batch, its own slope a_B and its
    /// mean of x², c_B (no slope to fit and no curvature if every x in it is 0); for a
    /// fresh error, the slope a + σξ with the whole loss's c.
    fn problem(&self, run: usize, k: usize) -> Pair {
        match self.noise {
            Noise::Fresh => {
                let xi = self.draws(run, k).normal() as f64;
                Pair::new(self.a + self.sigma * xi, self.c)
            }
            Noise::Batches => {
                let (s, is_batch) = self.drawn(run, k);
                let (mut sxx, mut sxy) = (0.0, 0.0);
                for i in members(&s) {
                    sxx += self.xx.get(i).copied().unwrap_or(0.0);
                    sxy += self.xy.get(i).copied().unwrap_or(0.0);
                }
                if !is_batch {
                    (sxx, sxy) = (self.sum_xx - sxx, self.sum_xy - sxy);
                }
                let b = self.b as f64;
                let (cb, mb) = (sxx / b, sxy / b);
                if cb > 0.0 {
                    Pair::new(mb / cb, cb)
                } else {
                    Pair::new(0.0, 0.0)
                }
            }
        }
    }

    /// Step k of run `run` from `w`.
    fn step(&self, w: [f64; 2], run: usize, k: usize) -> [f64; 2] {
        self.problem(run, k).step(w, self.eta)
    }
}

/// Is this point in the picture of the plane (with a little room beyond its edge)?
fn in_plane(w: [f64; 2]) -> bool {
    w[0].abs() <= 1.2 * W && w[1].abs() <= 1.2 * W
}

/// The steepest slope the data's picture draws (a steeper one is drawn as this).
const SLOPE_SHOWN: f64 = 30.0;

/// Is this a run thrown off?
fn off(w: [f64; 2]) -> bool {
    !(w[0].is_finite() && w[1].is_finite()) || w[0].abs().max(w[1].abs()) > BIG
}

// ----- the runs ---------------------------------------------------------------------------

/// What the cloud of runs is at one recorded step.
#[derive(Clone, Copy, Debug, Default)]
struct Stat {
    /// The mean of ln|w₁² − w₂²| over the runs not thrown off, and its tenth and ninth
    /// tenths (NaN where every imbalance is 0).
    log_mean: f64,
    log_lo: f64,
    log_hi: f64,
    /// The mean product and its standard deviation; the mean imbalance and its standard
    /// deviation; the mean point.
    p_mean: f64,
    p_sd: f64,
    d_mean: f64,
    d_sd: f64,
    w_mean: [f64; 2],
    /// The mean sharpness and the mean loss at the runs' points.
    sharp: f64,
    loss: f64,
    /// The runs not thrown off.
    left: usize,
}

/// One setting worked out: the flow (closed form), plain descent (every step), the first
/// noisy run (every step) and the cloud of all the noisy runs (at chosen steps), with
/// what the charts read off them. The noisy runs are worked out in slices (`work`).
#[derive(Clone, Debug)]
struct Runs {
    /// Which runs these are: a new number for every setting worked out.
    id: u64,
    set: Setting,
    data: Data,
    stepper: Stepper,
    /// The noise as one number (see `Setting::noise_sd`).
    sd: f64,
    /// How many steps the charts' time holds, and that time.
    steps: usize,
    horizon: f64,
    /// Plain descent after each step 0 … steps (holding its last once it stood still or
    /// was thrown off), and where the library says it ends.
    plain: Vec<[f64; 2]>,
    fate: Fate,
    /// The flow at FLOW_N + 1 times evenly from 0 to the horizon, and where it ends.
    flow: Vec<[f64; 2]>,
    flow_end: [f64; 2],
    /// The first noisy run after each step, as far as worked out; the step it was thrown
    /// off at.
    noisy: Vec<[f64; 2]>,
    noisy_off: Option<usize>,
    /// The steps the cloud is recorded at, and the cloud there (`marks.len()` rows of
    /// `runs` points, as far as `done` rows), with each row's statistics.
    marks: Vec<usize>,
    cloud: Vec<[f64; 2]>,
    stats: Vec<Stat>,
    done: usize,
    /// The other runs as they are now, after `at` steps.
    state: Vec<[f64; 2]>,
    at: usize,
}

/// The steps the cloud is recorded at: every one of the first MARK_EVERY, then MARK_SPREAD
/// more, evenly in the logarithm, to MOST, as far as the run goes, and its last. The same
/// steps whatever the run's length (but the last), so that a setting moved by hand moves
/// what is drawn through them a little, and does not slide it onto other steps.
const MARK_EVERY: usize = 400;
const MARK_SPREAD: usize = 1200;

fn marks_for(steps: usize) -> Vec<usize> {
    let (lo, hi) = ((MARK_EVERY as f64).ln(), (MOST as f64).ln());
    let mut m: Vec<usize> = (0..MARK_EVERY).chain((0..=MARK_SPREAD).map(|j| (lo + (hi - lo) * j as f64 / MARK_SPREAD as f64).exp().round() as usize)).filter(|k| *k < steps).collect();
    m.push(steps);
    m.dedup();
    m
}

/// Is this recorded step one of the fixed ones (not only the run's last)?
fn fixed_mark(k: usize) -> bool {
    if k < MARK_EVERY {
        return true;
    }
    let (lo, hi) = ((MARK_EVERY as f64).ln(), (MOST as f64).ln());
    let j = ((k as f64).ln() - lo) / (hi - lo) * MARK_SPREAD as f64;
    [j.floor(), j.ceil()].iter().any(|j| (lo + (hi - lo) * j / MARK_SPREAD as f64).exp().round() as usize == k)
}

impl Runs {
    fn new(set: Setting) -> Runs {
        let set = set.kept();
        let data = Data::new(set.n, set.a, set.c, set.scatter);
        let stepper = Stepper::new(&set, &data);
        let sd = set.noise_sd(&data);
        let p = set.pair();
        let (w0, eta) = (set.start, set.eta);
        let fate = p.fate(w0, eta, MOST);
        let flow_end = p.flow_end(w0);
        // plain descent, until it stops moving, is thrown off, or the steps run out
        let mut z = vec![w0];
        let mut x = w0;
        for _ in 0..MOST {
            let next = p.step(x, eta);
            if off(next) {
                break;
            }
            let moved = (next[0] - x[0]).hypot(next[1] - x[1]);
            z.push(next);
            if moved <= 1e-13 * (1.0 + x[0].hypot(x[1])) {
                break;
            }
            x = next;
        }
        // when each is over: its product within NEAR of the way to its end (as `prod1`)
        let p0 = w0[0] * w0[1];
        let flow_over = {
            let p1 = flow_end[0] * flow_end[1];
            p.time_to(w0, p1 + NEAR * (p0 - p1)).unwrap_or(0.0)
        };
        let over = |z: &[[f64; 2]], end: f64| {
            let tol = NEAR * (p0 - end).abs().max(1e-12);
            z.iter().rposition(|w| (w[0] * w[1] - end).abs() > tol).map_or(0, |k| k + 1)
        };
        let desc_over = match fate {
            Fate::Settles { at, .. } => Some(over(&z, at[0] * at[1]) as f64 * eta),
            Fate::Saddle { .. } => Some(over(&z, 0.0) as f64 * eta),
            Fate::Escapes { steps } => Some(steps as f64 * eta),
            Fate::Hops { .. } | Fate::Wanders { .. } => None,
        };
        let wanted = match desc_over {
            Some(t) => flow_over.max(t),
            None => (1.5 * flow_over).max(60.0 * eta),
        };
        // and, with noise, long enough for the imbalance to fall SLIDE_FOLDS times by e
        // at the rate ηc²σ²
        let base = (1.15 * wanted).max(12.0 * eta).max(0.5 / set.c);
        let horizon = if sd > 0.0 {
            let slide = SLIDE_FOLDS / (eta * set.c * set.c * sd * sd);
            base.max(slide).max(FEWEST as f64 * eta).min(MOST as f64 * eta)
        } else {
            // (no noise: as long as `prod1` shows, but long enough to see that nothing
            // slides)
            base.min(LONGEST / set.c).max(FEWEST as f64 * eta).min(MOST as f64 * eta)
        };
        let steps = ((horizon / eta).round() as usize).max(1).min(MOST);
        let horizon = steps as f64 * eta;
        while z.len() <= steps {
            let last = z[z.len() - 1];
            let next = p.step(last, eta);
            z.push(if next == last || off(next) { last } else { next });
        }
        z.truncate(steps + 1);
        let flow = (0..=FLOW_N).map(|j| p.flow(w0, horizon * j as f64 / FLOW_N as f64)).collect();
        let marks = marks_for(steps);
        let runs = set.runs;
        static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Runs {
            id: IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            set,
            data,
            stepper,
            sd,
            steps,
            horizon,
            plain: z,
            fate,
            flow,
            flow_end,
            noisy: vec![w0],
            noisy_off: None,
            cloud: Vec::with_capacity(marks.len() * runs),
            stats: Vec::with_capacity(marks.len()),
            marks,
            done: 0,
            state: vec![w0; runs],
            at: 0,
        }
    }

    fn pair(&self) -> Pair {
        self.set.pair()
    }

    /// Everything worked out?
    fn finished(&self) -> bool {
        self.noisy.len() > self.steps && self.done >= self.marks.len()
    }

    /// Go on working until finished or the allowance is spent: the first noisy run to
    /// the end first, then the whole cloud a recorded step at a time.
    fn work(&mut self, budget: &crate::clock::Budget) {
        while self.noisy.len() <= self.steps {
            for _ in 0..256 {
                let k = self.noisy.len() - 1;
                if k >= self.steps {
                    break;
                }
                let w = self.noisy[k];
                let next = if self.noisy_off.is_some() { [f64::NAN; 2] } else { self.stepper.step(w, 0, k) };
                if self.noisy_off.is_none() && off(next) {
                    self.noisy_off = Some(k + 1);
                }
                self.noisy.push(if self.noisy_off.is_some() { [f64::NAN; 2] } else { next });
            }
            if budget.spent() {
                return;
            }
        }
        let runs = self.set.runs;
        while self.done < self.marks.len() {
            let to = self.marks[self.done];
            for r in 1..runs {
                let mut w = self.state[r];
                if !off(w) {
                    for k in self.at..to {
                        w = self.stepper.step(w, r, k);
                        if off(w) {
                            w = [f64::NAN; 2];
                            break;
                        }
                    }
                }
                self.state[r] = w;
            }
            self.at = to;
            let first = self.noisy.get(to).copied().unwrap_or([f64::NAN; 2]);
            self.cloud.push(first);
            for r in 1..runs {
                self.cloud.push(self.state[r]);
            }
            let row = &self.cloud[self.done * runs..(self.done + 1) * runs];
            let stat = stat_of(row, &self.set.pair());
            self.stats.push(stat);
            self.done += 1;
            if budget.spent() {
                return;
            }
        }
    }

    /// The furthest step to which everything drawn is worked out.
    fn ready(&self) -> usize {
        let first = self.noisy.len().saturating_sub(1);
        let cloud = if self.set.runs > 1 { self.done.checked_sub(1).and_then(|j| self.marks.get(j)).copied().unwrap_or(0) } else { self.steps };
        first.min(cloud)
    }

    /// A run known at every step, `s` steps in (a share of a step is that much of the
    /// straight line to the next point).
    fn along(path: &[[f64; 2]], s: f64) -> [f64; 2] {
        let s = if s.is_finite() { s.max(0.0) } else { 0.0 };
        let k = s.floor() as usize;
        let at = |k: usize| path.get(k).or(path.last()).copied().unwrap_or([f64::NAN; 2]);
        let (a, b) = (at(k), at(k + 1));
        let t = s - k as f64;
        if !(b[0].is_finite() && b[1].is_finite()) {
            return a;
        }
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    }

    fn flow_at(&self, t: f64) -> [f64; 2] {
        self.pair().flow(self.set.start, t)
    }

    /// Run r of the cloud `s` steps in, between its recorded steps on a straight line
    /// (as far as worked out: beyond, where it was last recorded).
    fn cloud_at(&self, r: usize, s: f64) -> [f64; 2] {
        let runs = self.set.runs;
        if self.done == 0 || r >= runs {
            return [f64::NAN; 2];
        }
        let get = |j: usize| self.cloud.get(j * runs + r).copied().unwrap_or([f64::NAN; 2]);
        let j = self.marks[..self.done].partition_point(|m| (*m as f64) <= s);
        if j == 0 {
            return get(0);
        }
        if j >= self.done {
            return get(self.done - 1);
        }
        let (k0, k1) = (self.marks[j - 1] as f64, self.marks[j] as f64);
        let (a, b) = (get(j - 1), get(j));
        let t = if k1 > k0 { ((s - k0) / (k1 - k0)).max(0.0).min(1.0) } else { 0.0 };
        if !(b[0].is_finite() && b[1].is_finite()) {
            return if t < 1.0 { a } else { b };
        }
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    }

    /// The cloud's statistics `s` steps in, between recorded steps on a straight line.
    fn stat_at(&self, s: f64) -> Option<Stat> {
        if self.done == 0 {
            return None;
        }
        let j = self.marks[..self.done].partition_point(|m| (*m as f64) <= s);
        if j == 0 {
            return self.stats.first().copied();
        }
        if j >= self.done {
            return self.stats.get(self.done - 1).copied();
        }
        let (k0, k1) = (self.marks[j - 1] as f64, self.marks[j] as f64);
        let (a, b) = (self.stats[j - 1], self.stats[j]);
        let t = if k1 > k0 { ((s - k0) / (k1 - k0)).max(0.0).min(1.0) } else { 0.0 };
        let mix = |x: f64, y: f64| x + (y - x) * t;
        Some(Stat {
            log_mean: mix(a.log_mean, b.log_mean),
            log_lo: mix(a.log_lo, b.log_lo),
            log_hi: mix(a.log_hi, b.log_hi),
            p_mean: mix(a.p_mean, b.p_mean),
            p_sd: mix(a.p_sd, b.p_sd),
            d_mean: mix(a.d_mean, b.d_mean),
            d_sd: mix(a.d_sd, b.d_sd),
            w_mean: [mix(a.w_mean[0], b.w_mean[0]), mix(a.w_mean[1], b.w_mean[1])],
            sharp: mix(a.sharp, b.sharp),
            loss: mix(a.loss, b.loss),
            left: if t < 0.5 { a.left } else { b.left },
        })
    }

    /// How many of the runs are thrown off by the last recorded step (of those worked out).
    fn thrown(&self) -> usize {
        self.stats.last().map_or(0, |s| self.set.runs - s.left)
    }

    /// The slide's rate as these runs show it: the slope of the cloud's mean of ln|δ|
    /// against time (least squares), from the time the flow is within NEAR of its end to
    /// the last recorded step. None where there are fewer than three such points.
    fn measured_rate(&self) -> Option<f64> {
        if !self.finished() {
            return None;
        }
        let from = self.arrival();
        let pts: Vec<(f64, f64)> = self.marks.iter().zip(&self.stats).map(|(k, s)| (*k as f64 * self.set.eta, s.log_mean)).filter(|(t, v)| *t >= from && v.is_finite()).collect();
        slope(&pts).map(|s| -s)
    }

    /// When the flow from the start is within NEAR of its end, in product.
    fn arrival(&self) -> f64 {
        let w0 = self.set.start;
        let (p0, p1) = (w0[0] * w0[1], self.flow_end[0] * self.flow_end[1]);
        self.pair().time_to(w0, p1 + NEAR * (p0 - p1)).unwrap_or(0.0)
    }
}

/// The least-squares slope of points (x, y): None with fewer than three or no spread.
fn slope(pts: &[(f64, f64)]) -> Option<f64> {
    if pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f64;
    let (mx, my) = (pts.iter().map(|p| p.0).sum::<f64>() / n, pts.iter().map(|p| p.1).sum::<f64>() / n);
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    (sxx > 0.0).then(|| sxy / sxx)
}

/// The statistics of one recorded row of the cloud.
fn stat_of(row: &[[f64; 2]], pair: &Pair) -> Stat {
    let alive: Vec<[f64; 2]> = row.iter().copied().filter(|w| !off(*w)).collect();
    let n = alive.len();
    if n == 0 {
        return Stat { log_mean: f64::NAN, log_lo: f64::NAN, log_hi: f64::NAN, p_mean: f64::NAN, p_sd: f64::NAN, d_mean: f64::NAN, d_sd: f64::NAN, w_mean: [f64::NAN; 2], sharp: f64::NAN, loss: f64::NAN, left: 0 };
    }
    let k = n as f64;
    let mean = |g: &dyn Fn(&[f64; 2]) -> f64| alive.iter().map(g).sum::<f64>() / k;
    let p_mean = mean(&|w| w[0] * w[1]);
    let p_sd = mean(&|w| (w[0] * w[1] - p_mean).powi(2)).sqrt();
    let d_mean = mean(&|w| imbalance2(*w));
    let d_sd = mean(&|w| (imbalance2(*w) - d_mean).powi(2)).sqrt();
    let mut logs: Vec<f64> = alive.iter().map(|w| imbalance2(*w).abs().ln()).filter(|v| v.is_finite()).collect();
    let (log_mean, log_lo, log_hi) = if logs.is_empty() {
        (f64::NAN, f64::NAN, f64::NAN)
    } else {
        logs.sort_by(|a, b| a.total_cmp(b));
        let q = |share: f64| logs[((share * (logs.len() - 1) as f64).round() as usize).min(logs.len() - 1)];
        (logs.iter().sum::<f64>() / logs.len() as f64, q(0.1), q(0.9))
    };
    Stat {
        log_mean,
        log_lo,
        log_hi,
        p_mean,
        p_sd,
        d_mean,
        d_sd,
        w_mean: [mean(&|w| w[0]), mean(&|w| w[1])],
        sharp: mean(&|w| pair.sharpness(*w)),
        loss: mean(&|w| pair.loss(*w)),
        left: n,
    }
}

// ----- the laws ---------------------------------------------------------------------------

/// The slide's rate per unit of time by the law: ηc²σ².
fn law_rate(set: &Setting, sd: f64) -> f64 {
    set.eta * set.c * set.c * sd * sd
}

/// The jitter's variance by the law, for fresh errors near a point of the floor of
/// sharpness `s`: the product's distance from a is multiplied by about 1 − ηS at each
/// step and gets ηSσξ added, so its variance settles at ηSσ²/(2 − ηS) (`noisefloor`'s
/// floor). Infinite where ηS ≥ 2.
fn law_jitter(eta: f64, s: f64, sigma: f64) -> f64 {
    let e = eta * s;
    if e < 2.0 {
        e * sigma * sigma / (2.0 - e)
    } else {
        f64::INFINITY
    }
}

/// How far short of the slope the mean product settles, by the law, for fresh errors at
/// the balanced point: about ηc(σ² + V)/2 nearer 0 than a, V the jitter's variance there.
/// (At the balanced point a step multiplies the product by (1 − ηg)², g = c(r − σξ); for
/// the mean of its logarithm to stay put, the mean of g must be about −η/2 times the mean
/// of g².)
fn law_short(set: &Setting) -> f64 {
    let s = 2.0 * set.c * set.a.abs();
    let v = law_jitter(set.eta, s, set.sigma);
    0.5 * set.eta * set.c * (set.sigma * set.sigma + v)
}

/// The balanced point of the floor on the branch where w₁ > 0: where the floor is
/// flattest (the origin, for a = 0).
fn balanced(a: f64) -> [f64; 2] {
    let r = a.abs().sqrt();
    [r, if a >= 0.0 { r } else { -r }]
}

// ----- the rate, measured against the step and the batch ---------------------------------

/// The steps the rate is measured at (from ETA_LO to a little past the longest step that
/// can rest at the flattest point of the floor, 1/(c|a|), and the step shown); the
/// batches (powers of two up to N, and N).
const RATE_ETAS: usize = 14;
const RATE_RUNS: usize = 8;
const RATE_STEPS: usize = 3000;

fn rate_etas(set: &Setting) -> Vec<f64> {
    let top = (1.2 / (set.c * set.a.abs().max(0.05))).min(ETA_HI).max(4.0 * ETA_LO);
    (0..RATE_ETAS).map(|i| ETA_LO * (top / ETA_LO).powf(i as f64 / (RATE_ETAS - 1) as f64)).collect()
}

fn rate_batches(n: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..8).map(|k| 1usize << k).filter(|b| *b < n).collect();
    out.push(n);
    out
}

/// The slide's rate near the flattest point of the floor, measured: RATE_RUNS noisy runs
/// from the balanced point (step `eta`, batch `b`), and for each step after the jitter
/// has settled, −ln|1 − η²c_B²r_B²|: the logarithm of what the step multiplies the
/// imbalance by, exactly. Their mean per unit of time (divided by η). The imbalance there
/// is 0 and stays 0, but its factor is what a small imbalance near there would be
/// multiplied by. None if a run is thrown off.
fn rate_at(set: &Setting, data: &Data, eta: f64, b: usize) -> Option<f64> {
    rate_sums(set, data, eta, b).and_then(|(sum, _, count)| (count > 0).then(|| sum / count as f64 / eta))
}

/// What `rate_at` adds up over its runs and steps: the logarithms −ln|1 − η²c_B²r_B²|; the
/// noise those steps drew, (c_B(a − a_B))², what c_B r_B would be at a point of the floor
/// (its mean over all draws is c²σ², or c²σ_B²); and how many steps. None if a run is
/// thrown off.
fn rate_sums(set: &Setting, data: &Data, eta: f64, b: usize) -> Option<(f64, f64, usize)> {
    let s = Setting { eta, b, ..*set };
    let stepper = Stepper::new(&s, data);
    let flattest = 2.0 * set.c * set.a.abs();
    let settle = ((5.0 / (eta * flattest.max(0.05))).ceil() as usize).min(4000).max(50);
    let (mut sum, mut noise) = (0.0, 0.0);
    let mut count = 0usize;
    for r in 0..RATE_RUNS {
        let mut w = balanced(set.a);
        for k in 0..settle + RATE_STEPS {
            let q = stepper.problem(r, k);
            if k >= settle {
                let e = eta * q.scale * q.residual(w);
                let f = (1.0 - e * e).abs();
                if f > 0.0 && f.is_finite() {
                    sum -= f.ln();
                    noise += (q.scale * (set.a - q.target)).powi(2);
                    count += 1;
                }
            }
            w = q.step(w, eta);
            if off(w) {
                return None;
            }
        }
    }
    Some((sum, noise, count))
}

/// The rates against the step and against the batch, worked out a few at a time and kept
/// until what they depend on changes.
#[derive(Clone, Debug)]
struct Rates {
    key: Setting,
    /// The step the rates against the batch are measured at (0 for fresh errors).
    eta_b: f64,
    etas: Vec<f64>,
    batches: Vec<usize>,
    by_eta: Vec<Option<f64>>,
    by_b: Vec<Option<f64>>,
}

impl Rates {
    /// What the rates depend on: everything but the start, the step, the seed shown and
    /// the runs.
    fn key_of(set: &Setting) -> Setting {
        Setting { start: [0.0; 2], eta: 0.0, runs: 1, seed: 0, ..*set }
    }

    fn new(set: &Setting) -> Rates {
        let key = Rates::key_of(set);
        let batches = if set.noise == Noise::Batches { rate_batches(set.n) } else { Vec::new() };
        let eta_b = if set.noise == Noise::Batches { set.eta } else { 0.0 };
        Rates { key, eta_b, etas: rate_etas(set), batches, by_eta: Vec::new(), by_b: Vec::new() }
    }

    /// For the batches, the rate is measured at the step shown: a new step is new work.
    fn fits(&self, set: &Setting) -> bool {
        self.key == Rates::key_of(set) && (set.noise != Noise::Batches || self.eta_b == set.eta)
    }

    fn done(&self) -> bool {
        self.by_eta.len() >= self.etas.len() && self.by_b.len() >= self.batches.len()
    }

    fn work(&mut self, set: &Setting, budget: &crate::clock::Budget) {
        let data = Data::new(set.n, set.a, set.c, set.scatter);
        while !self.done() {
            if self.by_eta.len() < self.etas.len() {
                let eta = self.etas[self.by_eta.len()];
                self.by_eta.push(rate_at(set, &data, eta, set.b));
            } else {
                let b = self.batches[self.by_b.len()];
                self.by_b.push(rate_at(set, &data, set.eta, b));
            }
            if budget.spent() {
                return;
            }
        }
    }
}

// ----- the lenses and the experiments ---------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// The imbalance over time, on a logarithmic axis.
    Imbalance,
    /// The sharpness at each run's point, against 2/η.
    Sharp,
    /// The product over time: the jitter about a.
    Product,
    /// The whole loss over time.
    Loss,
    /// The slide's rate against the step and the batch.
    Rate,
}

impl Lens {
    const ALL: [Lens; 5] = [Lens::Imbalance, Lens::Sharp, Lens::Product, Lens::Loss, Lens::Rate];

    fn index(self) -> usize {
        self as usize
    }

    fn word(self) -> &'static str {
        match self {
            Lens::Imbalance => "imbalance",
            Lens::Sharp => "sharpness",
            Lens::Product => "product",
            Lens::Loss => "loss",
            Lens::Rate => "rate",
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Lens::Imbalance => "imb",
            Lens::Sharp => "sharp",
            Lens::Product => "prod",
            Lens::Loss => "loss",
            Lens::Rate => "rate",
        }
    }
}

/// The charts' time axis, and the film's clock with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clock {
    /// Evenly in time.
    Linear,
    /// Evenly in the logarithm of time, from the first step: each tenfold as long.
    Log,
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    set: Setting,
    lens: Lens,
    clock: Clock,
}

/// A setting with batches of `b` of `n` points scattered by `scatter`.
#[allow(clippy::too_many_arguments)]
const fn batches(a: f64, eta: f64, w1: f64, w2: f64, n: usize, b: usize, scatter: f64, runs: usize) -> Setting {
    Setting { a, c: 1.0, eta, start: [w1, w2], noise: Noise::Batches, n, b, scatter, sigma: 0.5, seed: 1, runs }
}

/// A setting with fresh errors of spread `sigma`.
const fn fresh(a: f64, eta: f64, w1: f64, w2: f64, sigma: f64, runs: usize) -> Setting {
    Setting { a, c: 1.0, eta, start: [w1, w2], noise: Noise::Fresh, n: 26, b: 4, scatter: 1.0, sigma, seed: 1, runs }
}

/// `prod1`'s lopsided start: product 0.01, imbalance 6.25.
const LOPSIDED: [f64; 2] = [2.5, 0.004];

const TRIALS: [Trial; 9] = [
    Trial {
        button: "three rules, one lopsided start",
        caption: r"From $(2.5, 0.004)$, imbalance $w_1^2 - w_2^2 = 6.25$, all three reach the floor far out on its arm by about $t = 1$. The flow keeps 6.25 all the way, approaching $(2.53, 0.40)$, where $S = 6.56$; plain descent settles after 24 steps at imbalance 6.18 ($S = 6.49$), and its imbalance changes no more. The noisy run, each step a batch of 4 of the 26 points drawn afresh, never stops: its imbalance shrinks at every one of its 2 574 steps, to 0.0044 at $t = 257$, as it slides along the floor towards its flattest point (the floor at that imbalance has $S = 2.00$, the least there is). Two clocks: near the floor the flow's product closes on $a$ by a factor $e$ every $1/S = 0.15$ units of time, but the noisy run's imbalance falls by a factor $e$ only every 36 units of time, at the rate measured here, 0.0278: 1.19 times the law's $\eta c^2 \sigma_B^2 = 0.0233$.",
        set: batches(1.0, 0.1, LOPSIDED[0], LOPSIDED[1], 26, 4, 1.0, 1),
        lens: Lens::Imbalance,
        clock: Clock::Log,
    },
    Trial {
        button: "the slide is a straight line",
        caption: r"A fresh error on the slope instead, $\sigma = 0.5$, and 50 noisy runs on an even time axis. On the logarithmic axis the imbalance falls along a straight line: an exponential. The mean of its logarithm over the runs, fitted from the flow's arrival ($t = 1.06$) to $t = 240$, falls at 0.0281 per unit of time, 1.12 times the law's $\eta c^2 \sigma^2 = 0.025$ (dashed). Each step multiplies the imbalance by $1 - \eta^2 c^2 r_B^2$, $r_B = w_1 w_2 - a - \sigma\xi$ the product's own jitter less the step's error, so per unit of time its logarithm falls by about $\eta c^2$ times the mean of $r_B^2$; and the jitter is wider where the floor is sharper. Up to $t = 20$, on sharper floor, the fall is 0.0335, 1.34 times the law; near the flattest point (8 runs from $(1, 1)$, 3 000 steps each) it is 0.0275, against $\eta c^2 \sigma^2 \cdot 2/(2 - \eta S) = 0.0278$ at $S = 2$.",
        set: fresh(1.0, 0.1, LOPSIDED[0], LOPSIDED[1], 0.5, 50),
        lens: Lens::Imbalance,
        clock: Clock::Linear,
    },
    Trial {
        button: "half the step",
        caption: r"The same with $\eta = 0.05$. The law's rate halves, to 0.0125; measured, 0.0133 (with $\eta = 0.1$, 0.0281). The runs' typical imbalance (the exponential of the mean of its logarithm) falls to 0.1 at $t = 308$, step 6 155, against $t = 143$, step 1 431, with $\eta = 0.1$: 2.15 times the time, 4.30 times the steps. The flow, the limit of ever shorter steps, keeps its 6.25 for ever (white): no step, no noise, no slide.",
        set: fresh(1.0, 0.05, LOPSIDED[0], LOPSIDED[1], 0.5, 50),
        lens: Lens::Imbalance,
        clock: Clock::Linear,
    },
    Trial {
        button: "points exactly on a line",
        caption: r"Batches again, but no scatter: every point lies on the line, so every batch's own slope $a_B$ is $a$, and on the floor $r_B = 0$ for every batch. There the factor $1 - \eta^2 c_B^2 r_B^2$ is 1, as for plain descent, and nothing makes the noisy runs slide. All 20 come down to the floor and stop: from step 46 on, not one changes its imbalance. They stop at different places, imbalance 6.00 to 6.20 ($S = 6.33$ to 6.52), since their batches, and so their factors, differed on the way down; plain descent stops at 6.18.",
        set: batches(1.0, 0.1, LOPSIDED[0], LOPSIDED[1], 26, 4, 0.0, 20),
        lens: Lens::Imbalance,
        clock: Clock::Log,
    },
    Trial {
        button: "larger batches",
        caption: r"64 points, scatter 1, batches of 16 drawn without putting back: $\sigma_B = 0.215$, and the law's rate is $\eta c^2 \sigma_B^2 = 0.00463$; the 20 runs slide at 0.00531, and the time shown is 12 965 steps. Against the batch (lower chart, near the flattest point, $\eta = 0.1$) the measured rate is 0.141, 0.0267 and 0.00512 for $B = 1$, 4 and 16: 1.45, 1.16 and 1.11 times the law, $\eta\,(N - B)/(B(N - 1))$ times the mean of $(x\varepsilon)^2$ (a batch's own mean of $x^2$ varies too and adds to the jitter, most for single points); and 0 for $B = 64$, which is plain descent. While $B$ is small beside $N$ the law is about $\eta/B$ times the mean of $(x\varepsilon)^2$: it depends on the step and the batch only through $\eta/B$.",
        set: batches(1.0, 0.1, LOPSIDED[0], LOPSIDED[1], 64, 16, 1.0, 20),
        lens: Lens::Rate,
        clock: Clock::Linear,
    },
    Trial {
        button: "a cloud of 200 runs",
        caption: r"200 noisy runs from the lopsided start, each with errors of its own ($\sigma = 0.5$, $\eta = 0.1$). They slide together: at $t = 24$ the middle 160 of their imbalances lie between 2.56 and 3.07, a short stretch of the arm, and at $t = 240$ between 0.00495 and 0.00875. Across the floor their product's standard deviation is 0.226 at $t = 24$ and 0.165 at $t = 240$, against the law $\sqrt{\eta S \sigma^2/(2 - \eta S)}$ at the floor's sharpness where they are, 0.228 ($S = 3.44$) and 0.167 ($S = 2.00$): the slide to flatter ground also quiets the jitter. On the plane, the cross is their mean with one standard deviation along the floor and across it.",
        set: fresh(1.0, 0.1, LOPSIDED[0], LOPSIDED[1], 0.5, 200),
        lens: Lens::Product,
        clock: Clock::Linear,
    },
    Trial {
        button: "short of the slope",
        caption: r"A start already at the flattest point, $(1, 1)$, with $\sigma = 1$ and $\eta = 0.05$: an imbalance of 0 stays 0, so there is nothing to slide, and the 200 runs jitter across the floor. Over the second half of the time (the runs at the steps recorded) the product's variance is 0.0515, against $V = \eta S \sigma^2/(2 - \eta S) = 0.0526$ at $S = 2$ (the noise floor of SGD on a bowl), and its mean is 0.974, short of $a = 1$ by 0.0263: the law $\eta c(\sigma^2 + V)/2$ gives 0.0263 too ($\eta c \sigma^2/2 = 0.025$ to first order). Why short: at the balanced point a step multiplies the product by $(1 - \eta g)^2$, $g = c(r - \sigma\xi)$, and for the mean of its logarithm to stay put, the mean of $g$ must be about $-\eta/2$ times the mean of $g^2$.",
        set: fresh(1.0, 0.05, 1.0, 1.0, 1.0, 200),
        lens: Lens::Product,
        clock: Clock::Linear,
    },
    Trial {
        button: "imbalance 0: balanced, or into the saddle",
        caption: r"From $(0.8, -0.8)$, on the line $w_1 = -w_2$: imbalance 0. Every rule keeps an imbalance of 0 exactly (a factor times 0 is 0), noise or none, so no run leaves the line; on it the product is below 0 and cannot reach the floor. The flow and plain descent (in 239 steps) go into the saddle, and so do all 50 noisy runs, every weight below $10^{-100}$ after 2 400 steps: noise in the slope does not shake a run off this line. On the other line, $w_1 = w_2$, the same exactness keeps every rule on it, at the flattest points: nothing to slide. With $a = 0$ the floor is the two axes, flattest at the origin, and the noisy runs slide in towards it.",
        set: fresh(1.0, 0.1, 0.8, -0.8, 0.5, 50),
        lens: Lens::Product,
        clock: Clock::Log,
    },
    Trial {
        button: "a long noisy step",
        caption: r"From $(0.12, 0.08)$ near the saddle, $\eta = 0.6$, $\sigma = 0.5$, 200 runs. Plain descent settles at $(1.00, 1.00)$, where $S = 2 < 2/\eta = 3.33$. The noisy runs jitter far wider there ($V = \eta S \sigma^2/(2 - \eta S) = 0.375$), and a step with $|\eta c r_B| > \sqrt 2$ multiplies the imbalance by less than $-1$: it grows. Within the 400 steps shown, 131 of the 200 runs take such a step, and 13 are thrown off. On a ladder of steps from 0.01 to 1.20, 0.01 apart, none of the 200 is thrown off within 400 steps at each step up to 0.53, and some are at each longer one; plain descent from this start settles at each step up to 0.99 and at none longer (the flattest point holds steps under $2/S = 1$).",
        set: fresh(1.0, 0.6, 0.12, 0.08, 0.5, 200),
        lens: Lens::Sharp,
        clock: Clock::Log,
    },
];

/// The experiment the scene opens with.
const OPENING: usize = 0;
/// The film's length (seconds of the scene's time), as it opens, and its range.
const FILM_SECONDS: f64 = 12.0;
const FILM_LO: f64 = 3.0;
const FILM_HI: f64 = 120.0;

/// How long a hand must rest before what waits for it (the rates, the charts' ranges)
/// is done.
const HAND_REST: f64 = 0.25;
/// How fast the moving points follow where the film has them (each of two eases), and
/// how fast they glide there after the film has jumped.
const DOTS_FOLLOW: f64 = 0.035;
const CATCH_UP: f64 = 0.1;

// ----- what is drawn --------------------------------------------------------------------------

/// What of the picture is drawn, and how strongly: for a visitor who wants a barer
/// picture.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    /// The loss's level lines, and how strongly (faint to 1).
    levels_on: bool,
    levels: f32,
    /// The floor with its flattest points, and the saddle's arrows.
    floor: bool,
    /// The stretch of floor where plain descent can rest, ηS ≤ 2, and its ends.
    limit: bool,
    /// The curve the flow keeps to, w₁² − w₂² as at the start (and the noisy run's now).
    kept: bool,
    /// Each rule's path and its point now.
    flow: bool,
    plain: bool,
    noisy: bool,
    /// The other noisy runs' points, and how strongly.
    cloud_on: bool,
    cloud: f32,
    /// The cloud's mean and its spread along and across the floor.
    spread: bool,
    /// The names and tags on the picture; the numbers along the axes, and the axes.
    labels: bool,
    numbers: bool,
    /// The picture of the data, and the charts.
    data: bool,
    charts: bool,
}

impl Look {
    const FULL: Look = Look {
        levels_on: true,
        levels: 1.0,
        floor: true,
        limit: true,
        kept: true,
        flow: true,
        plain: true,
        noisy: true,
        cloud_on: true,
        cloud: 1.0,
        spread: true,
        labels: true,
        numbers: true,
        data: true,
        charts: true,
    };
    /// The paths and their points, and nothing else.
    const BARE: Look = Look {
        levels_on: false,
        levels: 1.0,
        floor: false,
        limit: false,
        kept: false,
        flow: true,
        plain: true,
        noisy: true,
        cloud_on: true,
        cloud: 1.0,
        spread: false,
        labels: false,
        numbers: false,
        data: false,
        charts: false,
    };

    fn levels(&self) -> f32 {
        if self.levels_on {
            self.levels
        } else {
            0.0
        }
    }

    fn cloud(&self) -> f32 {
        if self.cloud_on {
            self.cloud
        } else {
            0.0
        }
    }

    /// The switches, in the order of a link: each as a letter, on or off.
    fn flags(&self) -> [bool; 14] {
        [
            self.levels_on,
            self.floor,
            self.limit,
            self.kept,
            self.flow,
            self.plain,
            self.noisy,
            self.cloud_on,
            self.spread,
            self.labels,
            self.numbers,
            self.data,
            self.charts,
            true,
        ]
    }

    fn set_flags(&mut self, f: &[bool]) {
        let get = |i: usize, or: bool| f.get(i).copied().unwrap_or(or);
        *self = Look {
            levels_on: get(0, self.levels_on),
            floor: get(1, self.floor),
            limit: get(2, self.limit),
            kept: get(3, self.kept),
            flow: get(4, self.flow),
            plain: get(5, self.plain),
            noisy: get(6, self.noisy),
            cloud_on: get(7, self.cloud_on),
            spread: get(8, self.spread),
            labels: get(9, self.labels),
            numbers: get(10, self.numbers),
            data: get(11, self.data),
            charts: get(12, self.charts),
            ..*self
        };
    }
}

// The switches of "On the picture": what each says and does.
const OPT_LEVELS: Control = ("level lines", r"The loss's level lines in the plane of the weights: where the product is $a \pm 0.25$, $0.5$, $1$, $2$, $4$, $8$. The slider beside makes them fainter.");
const OPT_FLOOR: Control = ("the floor", r"The floor of minima, $w_1 w_2 = a$, brighter where it is sharper, with its flattest points ringed; and the arrows at the saddle.");
const OPT_LIMIT: Control = ("where plain descent can rest", r"In yellow, the stretch of floor where $\eta S \le 2$, with a tick at each end.");
const OPT_KEPT: Control = ("what the flow keeps", r"The curve $w_1^2 - w_2^2 = \text{its value at the start}$, which the flow never leaves (dashed), and the one through the noisy run where it is now (faint).");
const OPT_FLOW: Control = ("the flow", "Gradient flow's path and its point now.");
const OPT_PLAIN: Control = ("plain descent", "Plain gradient descent's path, a dot at each step, and its point now.");
const OPT_NOISY: Control = ("the noisy run", "The first noisy run's path and its point now.");
const OPT_CLOUD: Control = ("the other noisy runs", "A dot for each of the other noisy runs, where it is now. The slider beside makes them fainter.");
const OPT_SPREAD: Control = ("the cloud's spread", "A cross at the mean of the noisy runs: along the floor, their imbalance's spread; across it, their product's (one standard deviation each way).");
const OPT_LABELS: Control = ("words", "The words and numbers written on the picture and the charts, and the heading over the plane.");
const OPT_NUMBERS: Control = ("axes", "The axes and the numbers along them.");
const OPT_DATA: Control = ("the data", "The picture of the points, the batch of this step and the lines through the origin.");
const OPT_CHARTS: Control = ("the charts", "The charts of the lens chosen by the tabs.");

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Ink {
    /// The charts' ranges (see `ProdNoise::goal`).
    ranges: plot::Glide,
    ranges_moving: bool,
    axes: [Axis; 8],
    labels: [Labels; 4],
    labels_moving: bool,
    last_goal: [f32; RANGES],
    /// The curve the flow keeps to, as drawn: it glides to the start's (where the start
    /// crosses w₁ = w₂ its far half turns to another quarter of the plane).
    kept: plot::Glide,
    kept_moving: bool,
}

// (which `Labels` is for what)
const L_PLANE: usize = 0;
const L_DATA: usize = 1;
const L_TOP: usize = 2;
const L_LOW: usize = 3;

// (the charts' ranges, by place in `Ink::ranges`: the time axis's two ends in its own
// units, then each chart's range of values)
const R_T: usize = 0;
const R_IMB: usize = 2;
const R_SHARP: usize = 4;
const R_PROD: usize = 5;
const R_LOSS: usize = 7;
const RANGES: usize = 9;

// ----- where things go ---------------------------------------------------------------------------

/// Where everything goes in a window, in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    /// A phone's: everything one under another, in smaller type.
    narrow: bool,
    /// Room for the plane alone (the heading and the plane).
    compact: bool,
    big: f32,
    text: f32,
    small: f32,
    head: Vec2,
    head_width: f32,
    plane: Rect,
    data: Rect,
    /// The film's buttons: play or pause, one step, from the start, the time axis.
    film: [Rect; 4],
    tabs: [Rect; 5],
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
        let (left, below) = (if narrow { 30.0 } else { 36.0 }, if narrow { 18.0 } else { 22.0 });
        let mut lay = Layout { view, narrow, compact: false, big, text, small, head: Vec2::new(side, top), head_width: view.x - 2.0 * side, plane: none, data: none, film: [none; 4], tabs: [none; 5], lens: none };
        let tall = view.y - top;
        let compact = if narrow { tall < 600.0 || view.x < 300.0 } else { tall < 440.0 };
        if compact {
            lay.compact = true;
            (lay.narrow, lay.big, lay.text, lay.small) = (true, 13.0, 11.5, 10.5);
            let y0 = top + 36.0;
            let s = (view.x - 2.0 * side - 30.0).min(view.y - y0 - 20.0).max(20.0);
            let x0 = side + 30.0 + ((view.x - 2.0 * side - 30.0 - s) * 0.5).max(0.0);
            lay.plane = r(x0, y0, x0 + s, y0 + s);
            return lay;
        }
        let row = |x0: f32, x1: f32, y: f32, h: f32, k: usize, gap: f32| -> Vec<Rect> { plot::even_row(k, x0, x1, y, h, gap) };
        let get = |v: &[Rect], i: usize| v.get(i).copied().unwrap_or(none);
        if narrow {
            // the plane on top, the data under it, then the film's buttons, the tabs in
            // two rows, and the lens
            let x1 = view.x - side;
            let y0 = top + head_h;
            let dh = (0.1 * tall).max(56.0).min(100.0);
            let rest = below + 20.0 + dh + below + 6.0 + 30.0 + 56.0 + 170.0;
            let s = (x1 - side - left).min(0.4 * tall).min(view.y - y0 - rest).max(60.0);
            let x0 = side + left + ((x1 - side - left - s) * 0.5).max(0.0);
            lay.plane = r(x0, y0, x0 + s, y0 + s);
            let dy = lay.plane.1.y + below + 4.0;
            lay.data = r(side + left, dy + 16.0, x1, dy + 16.0 + dh);
            let by = lay.data.1.y + below + 6.0;
            let film = row(side, x1, by, 24.0, 4, 4.0);
            lay.film = std::array::from_fn(|i| get(&film, i));
            let ty = by + 24.0 + 6.0;
            let first = row(side, x1, ty, 22.0, 3, 4.0);
            let second = row(side, x1, ty + 26.0, 22.0, 3, 4.0);
            lay.tabs = [get(&first, 0), get(&first, 1), get(&first, 2), get(&second, 0), get(&second, 1)];
            lay.lens = r(side, ty + 26.0 + 22.0 + 8.0, x1, view.y - 6.0);
            lay.head_width = x1 - side;
            return lay;
        }
        // the plane on the left, the data under it where there is room (else at the top
        // on the right); on the right, the film's buttons, the tabs and the lens
        let y0 = top + head_h + 8.0;
        let avail = view.y - y0 - below - 10.0;
        let s = avail.min(0.52 * view.x - side - left - 16.0).max(80.0);
        lay.plane = r(side + left, y0, side + left + s, y0 + s);
        lay.head_width = s + left;
        let (rx0, rx1) = (lay.plane.1.x + 34.0, view.x - side);
        let film = row(rx0, rx1, top, 26.0, 4, 6.0);
        lay.film = std::array::from_fn(|i| get(&film, i));
        let under = avail - s - 22.0 - 16.0;
        let ty = if under >= 110.0 {
            let dy = lay.plane.1.y + below + 26.0;
            lay.data = r(side + left, dy, side + left + s, dy + under.min(0.6 * s));
            top + 26.0 + 12.0
        } else {
            let dh = (0.24 * view.y).max(110.0).min(240.0);
            let dy = top + 26.0 + 30.0;
            lay.data = r(rx0 + left, dy, rx1, dy + dh);
            lay.data.1.y + below + 14.0
        };
        let tabs = row(rx0, rx1, ty, 26.0, 5, 4.0);
        lay.tabs = std::array::from_fn(|i| get(&tabs, i));
        lay.lens = r(rx0, ty + 26.0 + 12.0, rx1, view.y - 10.0);
        lay
    }
}

// ----- the scene ---------------------------------------------------------------------------------

pub struct ProdNoise {
    /// What is asked for, and the runs it makes.
    set: Setting,
    runs: Runs,
    lens: Lens,
    clock: Clock,
    /// The film: steps from 0 to the runs' last, played in `film_seconds`.
    film: Film,
    film_seconds: f64,
    /// The setting as drawn: it glides to a new one asked for by a button.
    shown: plot::Glide,
    /// A button's setting is gliding in: the runs are shown, and played, once it is there.
    waiting: bool,
    rates: Rates,
    /// The scene's clock (seconds of real time), and when a hand last moved a setting.
    time: f64,
    hand_at: f64,
    /// Plain descent's point, the flow's and the noisy run's, as drawn, following where
    /// the film has them through two eases; and the film's time as drawn.
    drawn: [[f64; 2]; 3],
    between: [[f64; 2]; 3],
    time_drawn: [f64; 2],
    catching: bool,
    /// What is noisy, as drawn: the first noisy run's point, this step's slope in the
    /// data, every other run's point and the cloud's mean and spread, following where the
    /// film has them through a glide (two short eases), as `noisefloor` draws its runs: so
    /// that the steps, several to a frame, turn the points round in curves and not in
    /// corners. (See `drift_goal` for the order.)
    drift: Drift,
    drift_moving: bool,
    /// Where the faint curve of the noisy run's imbalance was last drawn through: it
    /// stays there, fading, when the imbalance changes sign (a long step) or is too
    /// small for the curve to be told from the two diagonals.
    kept_at: [f64; 2],
    look: Look,
    ink: Ink,
    /// The charts' ranges as last worked out, and for what (see `goal`); the columns of
    /// the runs' curves on the charts, and for what (see `step_curve`).
    goal_kept: std::cell::RefCell<Option<([u64; 4], [f32; RANGES])>>,
    columns: std::cell::RefCell<Vec<KeptColumns>>,
}

/// A curve's columns on a chart (see `ProdNoise::step_curve`): for each column of pixels,
/// its first step and the first, least, greatest and last value of its steps; with what
/// they were worked out for.
type Columns = Vec<(usize, [f64; 4])>;
type KeptColumns = ([u64; 6], Columns);

/// Numbers that follow where they are going through two eases one after the other, as
/// `plot::Glide` does, but slower: what is noisy moves several random steps in a frame,
/// and a slower follow turns those into curves a visitor can watch (and comes exactly
/// to rest in the end). The same as `Glide` with its time as a setting.
#[derive(Clone, Debug, Default)]
struct Drift {
    between: Vec<f32>,
    shown: Vec<f32>,
}

/// How long each of the two eases takes (seconds).
const DRIFT_EASE: f32 = 0.15;

impl Drift {
    fn follow(&mut self, to: &[f32], dt: f32) -> bool {
        if self.shown.len() != to.len() {
            self.snap(to);
            return false;
        }
        if self.shown == to {
            return false;
        }
        let k = 1.0 - (-dt.max(0.0) / DRIFT_EASE).exp();
        let (mut far, mut moved) = (false, false);
        for ((b, s), t) in self.between.iter_mut().zip(self.shown.iter_mut()).zip(to) {
            let (b0, s0) = (*b, *s);
            *b += (t - *b) * k;
            *s += (*b - *s) * k;
            moved |= *b != b0 || *s != s0;
            let near = 1e-4 * t.abs().max(1.0);
            far |= !((t - *s).abs() <= near && (t - *b).abs() <= near);
        }
        if !far || !moved {
            self.snap(to);
            return false;
        }
        true
    }

    fn snap(&mut self, to: &[f32]) {
        self.shown = to.to_vec();
        self.between = to.to_vec();
    }

    fn get(&self, i: usize) -> f32 {
        self.shown.get(i).copied().unwrap_or(0.0)
    }
}

// (the places in `ProdNoise::drift`)
const DR_NOISY: usize = 0;
const DR_SLOPE: usize = 2;
const DR_CLOUD: usize = 3;
const DR_MEAN: usize = DR_CLOUD + 2 * RUNS_HI;
const DRIFT: usize = DR_MEAN + 4;

impl ProdNoise {
    fn new() -> ProdNoise {
        let t = &TRIALS[OPENING];
        let set = t.set.kept();
        let mut runs = Runs::new(set);
        // (the opening's runs are few: worked out at once, so that the first frame shows them)
        runs.work(&crate::clock::Budget::new(0.05));
        let mut film = Film::log(runs.steps as f64, FILM_SECONDS);
        film.play();
        let mut s = ProdNoise {
            set,
            lens: t.lens,
            clock: t.clock,
            film,
            film_seconds: FILM_SECONDS,
            shown: plot::Glide::default(),
            waiting: false,
            rates: Rates::new(&set),
            time: 0.0,
            hand_at: f64::NEG_INFINITY,
            drawn: [set.start; 3],
            between: [set.start; 3],
            time_drawn: [0.0; 2],
            catching: false,
            drift: Drift::default(),
            drift_moving: false,
            kept_at: set.start,
            look: Look::FULL,
            ink: Ink::default(),
            goal_kept: std::cell::RefCell::new(None),
            columns: std::cell::RefCell::new(Vec::new()),
            runs,
        };
        s.shown.snap(&set.numbers());
        let goal = s.goal();
        s.ink.ranges.snap(&goal);
        let drift = s.drift_goal();
        s.drift.snap(&drift);
        s
    }

    /// The step the film shows being taken (at the end, the last one taken), and its
    /// problem: the first noisy run's batch slope a_B (or a + σξ). None while a setting
    /// glides in, or where the run is not worked out that far.
    fn step_shown(&self) -> Option<(usize, Pair)> {
        let run = &self.runs;
        let k = ((self.place() + 1e-9).floor() as usize).min(run.steps.saturating_sub(1));
        (!self.waiting && run.noisy.len() > k + 1 && run.noisy_off.is_none_or(|j| k + 1 < j)).then(|| (k, run.stepper.problem(0, k)))
    }

    /// Where the film has what is noisy: the first noisy run's point, this step's slope,
    /// each other run's point (all RUNS_HI places, those not shown at the start), and the
    /// cloud's mean point with its two spreads. What is not a number keeps its place.
    fn drift_goal(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; DRIFT];
        let prev = |i: usize| self.drift.shown.get(i).copied().unwrap_or(0.0);
        let mut put = |i: usize, v: f64| out[i] = if v.is_finite() && v.abs() < 1e6 { v as f32 } else { prev(i) };
        // (a point beyond the plane, a run on its way to being thrown off, stays where it
        // left it, and is not drawn: it does not race off the picture)
        let point = |out_i: usize, w: [f64; 2], put: &mut dyn FnMut(usize, f64)| {
            let w = if in_plane(w) { w } else { [f64::NAN; 2] };
            put(out_i, w[0]);
            put(out_i + 1, w[1]);
        };
        let start = self.shown().start;
        point(DR_NOISY, self.targets()[2], &mut put);
        // (a slope steeper than the picture shows is a line up its side)
        put(DR_SLOPE, self.step_shown().map_or(f64::NAN, |(_, q)| q.target.max(-SLOPE_SHOWN).min(SLOPE_SHOWN)));
        let place = self.place();
        let run = &self.runs;
        for r in 0..RUNS_HI {
            let w = if self.waiting || r >= run.set.runs { start } else { run.cloud_at(r, place) };
            point(DR_CLOUD + 2 * r, w, &mut put);
        }
        let stat = if run.set.runs > 1 && !self.waiting { run.stat_at(place) } else { None };
        // (with no cloud to measure, its mean waits at the start, unseen, with no spread)
        let q = stat.filter(|q| q.w_mean.iter().all(|v| v.is_finite())).map_or([start[0], start[1], 0.0, 0.0], |q| [q.w_mean[0], q.w_mean[1], q.p_sd, q.d_sd]);
        for (k, v) in q.into_iter().enumerate() {
            put(DR_MEAN + k, v);
        }
        out
    }

    fn new_film(&self) -> Film {
        match self.clock {
            Clock::Linear => Film::new(self.runs.steps as f64, self.film_seconds),
            Clock::Log => Film::log(self.runs.steps as f64, self.film_seconds),
        }
    }

    /// Set up experiment `k`: everything it depends on.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.clock = t.clock;
        self.film_seconds = FILM_SECONDS;
        self.look = Look::FULL;
        self.ask(t.set, t.lens);
    }

    /// A setting asked for by a button: it glides in, and then its film plays.
    fn ask(&mut self, set: Setting, lens: Lens) {
        self.set = set.kept();
        self.runs = Runs::new(self.set);
        self.lens = lens;
        self.film = self.new_film();
        self.waiting = true;
        self.hand_at = f64::NEG_INFINITY;
    }

    /// A setting moved by hand: at once, and the whole run shown (as far as worked out).
    fn hand(&mut self, set: Setting) {
        let set = set.kept();
        if set == self.set {
            return;
        }
        self.set = set;
        self.runs = Runs::new(set);
        self.shown.snap(&set.numbers());
        self.film = self.new_film();
        self.film.seek(self.runs.steps as f64);
        self.waiting = false;
        self.hand_at = self.time;
        self.catching = true;
    }

    /// The time axis (and the film's clock) changed: the film keeps its place.
    fn set_clock(&mut self, clock: Clock) {
        if clock == self.clock {
            return;
        }
        self.clock = clock;
        let (at, playing) = (self.film.at(), self.film.playing);
        self.film = self.new_film();
        self.film.seek(at);
        if playing {
            self.film.play();
        }
    }

    /// The film's length changed: it keeps its place.
    fn set_film_seconds(&mut self, seconds: f64) {
        let seconds = if seconds.is_finite() { seconds.max(FILM_LO).min(FILM_HI) } else { FILM_SECONDS };
        if seconds == self.film_seconds {
            return;
        }
        self.film_seconds = seconds;
        let (at, playing) = (self.film.at(), self.film.playing);
        self.film = self.new_film();
        self.film.seek(at);
        if playing {
            self.film.play();
        }
    }

    fn hand_moving(&self) -> bool {
        self.time - self.hand_at < HAND_REST
    }

    /// The setting as drawn.
    fn shown(&self) -> Setting {
        self.set.with_numbers(&self.shown.shown)
    }

    /// The place the film shows, in steps (as far as the runs are worked out).
    fn place(&self) -> f64 {
        if self.waiting {
            0.0
        } else {
            self.film.at().min(self.runs.ready() as f64)
        }
    }

    /// The time the film shows.
    fn now(&self) -> f64 {
        self.place() * self.set.eta
    }

    /// Where the film has plain descent's point, the flow's and the noisy run's.
    fn targets(&self) -> [[f64; 2]; 3] {
        if self.waiting {
            let s = self.shown().start;
            return [s; 3];
        }
        let s = self.place();
        let noisy = Runs::along(&self.runs.noisy, s);
        [Runs::along(&self.runs.plain, s), self.runs.flow_at(s * self.set.eta), noisy]
    }

    fn play(&mut self) {
        if !self.waiting {
            self.film.click();
        }
    }

    /// One step on, paused.
    fn step_once(&mut self) {
        if self.waiting {
            return;
        }
        let k = (self.film.at() + 1e-9).floor() + 1.0;
        self.film.pause();
        self.film.seek(k.min(self.runs.steps as f64));
    }

    fn restart(&mut self) {
        if !self.waiting {
            self.film.restart();
            self.catching = true;
        }
    }

    /// Move everything on: `dt` seconds of the scene's time (the film), `real_dt` of the
    /// clock's (a new setting glides in by the clock), and the work in slices.
    fn advance(&mut self, dt: f32, real_dt: f32, budget: &crate::clock::Budget) {
        self.time += real_dt.max(0.0) as f64;
        self.runs.work(budget);
        let gliding = self.shown.follow(&self.set.numbers(), real_dt, false);
        if self.waiting && !gliding {
            self.waiting = false;
            self.film = self.new_film();
            self.film.play();
        }
        if !self.waiting {
            self.film.advance(dt);
            // (the film waits for the work: it never shows what is not worked out yet)
            let ready = self.runs.ready() as f64;
            if self.film.playing && self.film.at() > ready {
                self.film.seek(ready);
            }
        }
        let resting = !self.hand_moving();
        let goal = self.goal();
        self.ink.ranges_moving = resting && self.ink.ranges.follow(&goal, real_dt, false);
        if resting && self.lens == Lens::Rate {
            if !self.rates.fits(&self.set) {
                self.rates = Rates::new(&self.set);
            }
            self.rates.work(&self.set, budget);
        }
        // what is noisy glides; plain descent's point and the flow's, and the time, follow
        // where the film has them through two eases
        let drift = self.drift_goal();
        self.drift_moving = self.drift.follow(&drift, real_dt);
        let to = self.targets();
        let tau = if self.catching { CATCH_UP } else { DOTS_FOLLOW };
        let k = 1.0 - (-(real_dt.max(0.0) as f64) / tau).exp();
        let mut apart = 0.0f64;
        for i in 0..2 {
            for d in 0..2 {
                if !to[i][d].is_finite() {
                    continue;
                }
                if !self.between[i][d].is_finite() || !self.drawn[i][d].is_finite() {
                    (self.between[i][d], self.drawn[i][d]) = (to[i][d], to[i][d]);
                }
                self.between[i][d] += (to[i][d] - self.between[i][d]) * k;
                self.drawn[i][d] += (self.between[i][d] - self.drawn[i][d]) * k;
                apart = apart.max((to[i][d] - self.between[i][d]).abs()).max((to[i][d] - self.drawn[i][d]).abs());
            }
        }
        let t = self.now();
        self.time_drawn[0] += (t - self.time_drawn[0]) * k;
        self.time_drawn[1] += (self.time_drawn[0] - self.time_drawn[1]) * k;
        let late = (t - self.time_drawn[0]).abs().max((t - self.time_drawn[1]).abs()) / self.runs.horizon.max(1e-9);
        if (apart < 1e-4 && late < 1e-4) || !apart.is_finite() || !late.is_finite() || self.drawn.iter().take(2).flatten().any(|v| v.abs() > 1e3) {
            (self.drawn[0], self.drawn[1], self.between[0], self.between[1], self.time_drawn) = (to[0], to[1], to[0], to[1], [t; 2]);
            if !self.hand_moving() {
                self.catching = false;
            }
        }
        let n = [self.drift.get(DR_NOISY) as f64, self.drift.get(DR_NOISY + 1) as f64];
        (self.drawn[2], self.between[2]) = (n, n);
    }

    fn dots_moving(&self) -> bool {
        let to = self.targets();
        let same = |a: &[[f64; 2]; 3], b: &[[f64; 2]; 3]| a.iter().take(2).flatten().zip(b.iter().take(2).flatten()).all(|(x, y)| x == y || (x.is_nan() && y.is_nan()));
        self.drift_moving || !same(&self.drawn, &to) || !same(&self.between, &self.drawn) || self.time_drawn != [self.now(); 2]
    }

    /// Is something the picture needs still being worked out?
    fn working(&self) -> bool {
        !self.runs.finished() || (self.lens == Lens::Rate && !(self.rates.fits(&self.set) && self.rates.done()))
    }

    fn at_rest(&self) -> bool {
        !self.waiting && !self.film.playing && !self.dots_moving() && !self.ink.ranges_moving && !self.ink.labels_moving && !self.ink.kept_moving && !self.working() && !self.hand_moving()
    }

    /// Time in a chart's own units along its axis.
    fn tx(&self, t: f64) -> f64 {
        match self.clock {
            Clock::Linear => t,
            Clock::Log => t.max(1e-300).log10(),
        }
    }

    /// The charts' ranges as they should be for the runs as worked out: kept while the
    /// runs, how far they are worked out and the time axis stay the same (they are asked
    /// for several times a frame, and cost a pass over every point of the three runs).
    fn goal(&self) -> [f32; RANGES] {
        let key = [self.runs.id, self.runs.noisy.len() as u64, self.runs.done as u64, self.clock as u64];
        if let Some((k, g)) = *self.goal_kept.borrow() {
            if k == key {
                return g;
            }
        }
        let g = self.goal_of();
        *self.goal_kept.borrow_mut() = Some((key, g));
        g
    }

    fn goal_of(&self) -> [f32; RANGES] {
        let r = &self.runs;
        let s = &r.set;
        let p = s.pair();
        let mut out = [0.0f32; RANGES];
        let (t_lo, t_hi) = match self.clock {
            Clock::Linear => (0.0, r.horizon),
            Clock::Log => (s.eta.log10(), r.horizon.max(2.0 * s.eta).log10()),
        };
        out[R_T] = t_lo as f32;
        out[R_T + 1] = t_hi as f32;
        // every point of the three runs (the noisy run as far as worked out), and the
        // cloud's statistics
        let keep = |v: f64| v.is_finite() && v.abs() < 50.0;
        let pts: Vec<[f64; 2]> = r.plain.iter().chain(&r.flow).chain(&r.noisy).copied().filter(|w| !off(*w) && keep(w[0]) && keep(w[1])).collect();
        let span = |vals: &mut dyn Iterator<Item = f64>, with: &[f64], pad: f64| {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in vals.filter(|v| v.is_finite()).chain(with.iter().copied()) {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            if lo > hi {
                (lo, hi) = (0.0, 1.0);
            }
            let pad = pad * (hi - lo).max(0.1);
            [lo - pad, hi + pad]
        };
        // the imbalance, in log₁₀, to whole decades, at most twelve below its top
        let logs = pts.iter().map(|w| imbalance2(*w).abs().log10()).chain(r.stats.iter().flat_map(|q| [q.log_lo, q.log_hi]).map(|v| v / std::f64::consts::LN_10));
        let [i_lo, i_hi] = span(&mut logs.filter(|v| v.is_finite() && *v > -300.0), &[], 0.0);
        let i_hi = i_hi.min(2.0).ceil();
        let i_lo = i_lo.max(i_hi - 12.0).floor().min(i_hi - 1.0);
        out[R_IMB] = i_lo as f32;
        out[R_IMB + 1] = i_hi as f32;
        // the sharpness, from 0 to the most seen (and 2/η where it is near)
        let sharp = pts.iter().map(|w| p.sharpness(*w)).filter(|v| keep(*v)).fold(0.0f64, f64::max);
        let limit = 2.0 / s.eta;
        let top = sharp.max(2.0 * s.c * s.a.abs()).max(if limit < 2.0 * sharp.max(1.0) { limit } else { 0.0 });
        out[R_SHARP] = (top * 1.12).max(0.5) as f32;
        // the product, round a: with a cloud, its mean and twice its spread each side
        // (one run's widest swings may go beyond); with the noisy run alone, all of it
        let products: Vec<f64> = if s.runs > 1 {
            r.plain.iter().chain(&r.flow).map(|w| w[0] * w[1]).chain(r.stats.iter().flat_map(|q| [q.p_mean - 2.0 * q.p_sd, q.p_mean + 2.0 * q.p_sd])).collect()
        } else {
            pts.iter().map(|w| w[0] * w[1]).collect()
        };
        let [p_lo, p_hi] = span(&mut products.into_iter().filter(|v| keep(*v)), &[0.0, s.a], 0.08);
        out[R_PROD] = p_lo as f32;
        out[R_PROD + 1] = p_hi as f32;
        // the loss, in log₁₀, to whole decades
        let losses = pts.iter().map(|w| p.loss(*w)).filter(|v| *v > 0.0).map(|v| v.log10());
        let [l_lo, l_hi] = span(&mut losses.filter(|v| v.is_finite()), &[], 0.0);
        let l_hi = l_hi.min(4.0).ceil();
        let l_lo = l_lo.max(l_hi - 12.0).max(-12.0).floor().min(l_hi - 1.0);
        out[R_LOSS] = l_lo as f32;
        out[R_LOSS + 1] = l_hi as f32;
        out
    }

    /// The ranges the axes take their ticks from: those the charts glide to, or while a
    /// hand moves a setting, the ranges as they are.
    fn axes_goal(&self) -> [f32; RANGES] {
        if self.hand_moving() {
            std::array::from_fn(|i| self.ink.ranges.get(i))
        } else {
            self.goal()
        }
    }

    /// A chart's range of values, as drawn and as gliding to: entries `lo` and `hi`.
    fn range(&self, lo: usize, hi: usize) -> ([f64; 2], [f64; 2]) {
        let goal = self.axes_goal();
        let now = |i: usize| self.ink.ranges.get(i) as f64;
        ([now(lo), now(hi)], [goal[lo] as f64, goal[hi] as f64])
    }
}

// ----- kinds of line and dot, and drawing helpers -------------------------------------------------

use plot::{AXES, BUTTONS, CURVES, MARKS, OWN};

/// The kinds of line whose number of points changes, each on its own.
const LEVELS: u8 = OWN;
const FLOOR: u8 = OWN + 1;
const KEPT_K: u8 = OWN + 2;
const KEPT_NOW: u8 = OWN + 3;
const FLOW_K: u8 = OWN + 4;
const PLAIN_K: u8 = OWN + 5;
const NOISY_K: u8 = OWN + 6;
const CHART_A: u8 = OWN + 7;
const CHART_B: u8 = OWN + 8;
const CHART_C: u8 = OWN + 9;
const GUIDES: u8 = OWN + 10;
const LEADERS: u8 = OWN + 11;
const DATA_K: u8 = OWN + 12;
const ARROWS: u8 = OWN + 13;
const CLOUD_K: u8 = OWN + 14;
const LAWS: u8 = OWN + 15;
/// The kinds of dot: plain descent's steps, the moving points, the data, single marks,
/// the cloud, the rate chart's points.
const D_ITER: u8 = 0;
const D_MOVING: u8 = 1;
const D_DATA: u8 = 2;
const D_MARK: u8 = 3;
const D_CLOUD: u8 = 4;
const D_RATE: u8 = 5;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, BUTTONS, LEVELS, FLOOR, KEPT_K, KEPT_NOW, FLOW_K, PLAIN_K, NOISY_K, CHART_A, CHART_B, CHART_C, GUIDES, LEADERS, DATA_K, ARROWS, CLOUD_K, LAWS],
        &[CURVES],
        &[D_ITER, D_MOVING, D_DATA, D_MARK, D_CLOUD, D_RATE],
    );
}

/// The noisy runs' colour: one of their own, from the palette, not one of the section's
/// meanings.
const NOISY: Color = pal::LINK;

/// Somewhere off the picture: what is not drawn this frame waits here, unseen.
const AWAY: Vec2 = Vec2::new(-4000.0, -4000.0);

/// A line through screen points, each with how much it is seen (0 to 1), in the batch of
/// `kind`: always as many points as given. A point that is not a number is a gap: it
/// waits off the picture, cut from the line on both sides (so that it never moves with
/// what is drawn, as a point kept where the line last was would).
fn seen_line(f: &mut Frame, kind: u8, dashed: bool, pts: &[(Vec2, f32)], width: f32, color: Color) {
    let away = f.hud(AWAY);
    let placed: Vec<(Vec3, Color, bool)> = pts
        .iter()
        .map(|(p, s)| {
            if p.is_finite() && s.is_finite() {
                (f.hud(*p), color.a(color.0[3] as f32 / 255.0 * s.max(0.0).min(1.0)), false)
            } else {
                (away, Color::CLEAR, true)
            }
        })
        .collect();
    let batch = plot::apart(f, kind, dashed);
    batch.brk();
    for (p, c, gap) in placed {
        if gap {
            batch.brk();
            batch.push(p, width, c);
            batch.brk();
        } else {
            batch.push(p, width, c);
        }
    }
    batch.brk();
}

/// Points of a chart (or the plane) on the screen, those beyond its rectangle pressed
/// against its edge and unseen.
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

/// The same line as exactly `n` points spread evenly along its length on the screen, and
/// dashed. Always `n` points, so the batch keeps its count however the line lies.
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
        seen_line(f, kind, false, &vec![(AWAY, 0.0); n], width, Color::CLEAR);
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
        let t = if span > 0.0 { ((s - along[j]) / span).max(0.0).min(1.0) } else { 0.0 };
        let at = a.0.lerp(b.0, t);
        let seen = if a.0.is_finite() && b.0.is_finite() { a.1 + (b.1 - a.1) * t } else { 0.0 };
        let lit = if s.rem_euclid(DASH) < DASH_ON { 1.0 } else { 0.0 };
        out.push((at, seen * lit));
    }
    seen_line(f, kind, false, &out, width, color);
}

const DASH: f32 = 9.0;
const DASH_ON: f32 = 5.5;

/// A line of `n` points off the picture, in the batch of `kind`.
fn away_line(f: &mut Frame, kind: u8, n: usize) {
    seen_line(f, kind, false, &vec![(AWAY, 0.0); n.max(2)], 1.0, Color::CLEAR);
}

/// One dot in dot batch `k`, off the picture when it is not a number or lies beyond
/// the rectangle `within`.
fn dot_in(f: &mut Frame, k: u8, at: Vec2, within: Rect, size: f32, color: Color) {
    let (at, color) = if at.is_finite() && plot::within(at, within, 0.5) { (at, color) } else { (AWAY, Color::CLEAR) };
    let p = f.hud(at);
    plot::dot_batch(f, k).push(p, size, color);
}

/// An arrow from a to b (screen pixels) in the batch of `kind`: always three segments.
fn arrow_of(f: &mut Frame, kind: u8, a: Vec2, b: Vec2, width: f32, color: Color) {
    let d = b - a;
    let len = d.length();
    if !(a.is_finite() && b.is_finite()) || len < 0.5 {
        for _ in 0..3 {
            plot::line_of(f, kind, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
        }
        return;
    }
    let d = d / len;
    let n = Vec2::new(-d.y, d.x);
    let head = (4.0 + 2.0 * width).min(0.45 * len);
    plot::line_of(f, kind, a, b, width, color);
    plot::line_of(f, kind, b, b - d * head + n * head * 0.55, width, color);
    plot::line_of(f, kind, b, b - d * head - n * head * 0.55, width, color);
}

/// The colour of a place on the floor of sharpness `s`, on the scale from the flattest
/// the floor gets to the sharpest seen in the plane: dark where flat, bright where sharp.
fn sharp_color(s: f64, lo: f64, hi: f64) -> Color {
    let share = if s.is_finite() && hi > lo { (((s - lo) / (hi - lo)).max(0.0).min(1.0).sqrt()) as f32 } else { 0.0 };
    Color::hex(0x6B3A12).mix(CURVATURE, share).mix(Color::hex(0xFFE2C0), (share - 0.7).max(0.0) * 2.0)
}

/// The scale of sharpness: from the flattest point of the floor, 2c|a|, to the sharpest
/// the floor is in the plane (where it leaves the square).
fn sharp_scale(a: f64, c: f64) -> (f64, f64) {
    let p = Pair::new(a, c);
    let far = W * W - (a / W) * (a / W);
    (p.floor_sharpness(0.0), p.floor_sharpness(far.abs()).max(p.floor_sharpness(0.0) + 1e-6))
}

/// A number for the words: three significant figures.
fn n3(v: f64) -> String {
    num_sig(v, 3)
}

/// A point of the plane, written (w₁, w₂).
fn point(w: [f64; 2]) -> String {
    tuple(&[w[0], w[1]], 2)
}

/// A number to at most `decimals` places, without the zeros at its end.
fn short(v: f64, decimals: usize) -> String {
    let s = num(v, decimals);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// Plain descent's path in the plane is drawn through this many points, and dots at its
/// first ITER_DOTS steps.
const PATH_POINTS: usize = 1600;
const ITER_DOTS: usize = 200;

/// The steps the noisy run's path is drawn through: every one of the first EVERY_STEP,
/// then SPREAD more, evenly in the logarithm, to MOST.
const EVERY_STEP: usize = 1500;
const SPREAD: usize = 1000;

fn path_steps() -> &'static [usize] {
    static STEPS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    STEPS.get_or_init(|| {
        let mut out: Vec<usize> = (0..EVERY_STEP).collect();
        let (lo, hi) = ((EVERY_STEP as f64).ln(), (MOST as f64).ln());
        out.extend((0..=SPREAD).map(|j| (lo + (hi - lo) * j as f64 / SPREAD as f64).exp().round() as usize));
        out.dedup();
        out
    })
}

/// The picture of the data spans x from −DATA_X to DATA_X, and y at least from −DATA_Y
/// to DATA_Y.
const DATA_X: f64 = 4.4;
const DATA_Y: f64 = 3.0;

/// Points of a quarter of the curve w₁w₂ = q (as `prod1` draws them): from its point
/// nearest the origin out along the axis `dir` to beyond the plane's edge.
fn quarter(q: f64, dir: usize, n: usize) -> Vec<[f64; 2]> {
    let n = n.max(2);
    let reach = 1.3 * W;
    let r = q.abs().sqrt();
    (0..n)
        .map(|i| {
            let s = i as f64 / (n - 1) as f64;
            let x = r + (reach - r).max(0.0) * s * s;
            let y = if x > 0.0 { q / x } else { 0.0 };
            match dir {
                0 => [x, y],
                1 => [y, x],
                2 => [-x, -y],
                _ => [-y, -x],
            }
        })
        .collect()
}

/// Points of the curve w₁² − w₂² = δ through the point `w` (the branch it is on), out to
/// beyond the plane's edge: what the flow from `w` never leaves. In u = w₁ + w₂ and
/// v = w₁ − w₂ the curve is uv = δ, and the branch through `w` is v = δ/u for u of `w`'s
/// sign: so drawn, each point moves smoothly as δ passes through 0 (where `prod1`'s way
/// of drawing it turns from one branch to the other at once), and the curve turns over
/// only where u changes sign, on the line w₁ = −w₂.
fn kept_curve(w: [f64; 2], n: usize) -> Vec<[f64; 2]> {
    let n = n.max(2);
    let d = imbalance2(w);
    if !d.is_finite() {
        return vec![[f64::NAN; 2]; n];
    }
    let hi = 1.5 * W * std::f64::consts::SQRT_2;
    let u0 = w[0] + w[1];
    if u0 == 0.0 {
        // (on the line w₁ = −w₂, imbalance 0: the half of that line the point is on)
        let s = if w[0] < 0.0 { -1.0 } else { 1.0 };
        return (0..n).map(|i| s * hi * i as f64 / (n - 1) as f64).map(|v| [0.5 * v, -0.5 * v]).collect();
    }
    let s = u0.signum();
    // (u from where v = δ/u leaves the plane to beyond it, closer together where u is small)
    let lo = (d.abs() / hi).max(1e-4 * hi).min(0.5 * hi);
    (0..n)
        .map(|i| {
            let u = s * lo * (hi / lo).powf(i as f64 / (n - 1) as f64);
            let v = d / u;
            [0.5 * (u + v), 0.5 * (u - v)]
        })
        .collect()
}

/// The ends of the stretch of floor where plain descent can rest, S ≤ 2/η: the points of
/// the floor whose sharpness is 2/η, up to four (none where no point is that flat).
fn stretch_ends(a: f64, c: f64, eta: f64) -> Vec<[f64; 2]> {
    let r = 2.0 / (eta * c);
    let disc = r * r - 4.0 * a * a;
    if !(disc >= 0.0 && r.is_finite()) {
        return Vec::new();
    }
    let big = (0.5 * (r + disc.sqrt())).sqrt();
    let other = |x: f64| if a == 0.0 { 0.0 } else { a / x };
    let mut out = Vec::new();
    for s in [1.0, -1.0] {
        let x = s * big;
        out.push([x, other(x)]);
        out.push([other(x), x]);
    }
    out
}

impl Scene for ProdNoise {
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
        Some("cyan dot: drag the start    green dot: drag the slope    grey dot under the data: drag the spread    buttons over the picture: click")
    }

    fn link(&self) -> Option<String> {
        let t = &TRIALS[OPENING];
        if self.set == t.set.kept() && self.lens == t.lens && self.clock == t.clock && self.look == Look::FULL && self.film_seconds == FILM_SECONDS {
            return None;
        }
        let s = &self.set;
        let num = |x: f64| bench::link_number(x as f32);
        let flags: String = self.look.flags().iter().take(13).map(|on| if *on { '1' } else { '0' }).collect();
        Some(format!(
            "a={}&c={}&eta={}&w={},{}&noise={}&n={}&b={}&s={}&sigma={}&seed={}&runs={}&lens={}&t={}&film={}&on={}&fade={},{}",
            num(s.a),
            num(s.c),
            num(s.eta),
            num(s.start[0]),
            num(s.start[1]),
            s.noise.tag(),
            s.n,
            s.b,
            num(s.scatter),
            num(s.sigma),
            s.seed,
            s.runs,
            self.lens.tag(),
            if self.clock == Clock::Log { "log" } else { "lin" },
            num(self.film_seconds),
            flags,
            num(self.look.levels as f64),
            num(self.look.cloud as f64),
        ))
    }

    fn open_link(&mut self, state: &str) {
        let mut s = self.set;
        let (mut lens, mut clock, mut seconds, mut look) = (self.lens, self.clock, self.film_seconds, self.look);
        for (key, value) in bench::link_parts(state) {
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            let count = value.parse::<usize>().ok();
            match key {
                "a" => s.a = number.unwrap_or(s.a),
                "c" => s.c = number.unwrap_or(s.c),
                "eta" => s.eta = number.unwrap_or(s.eta),
                "w" => {
                    if let Some(v) = bench::linked_numbers(value, 2, 1e3) {
                        s.start = [v[0] as f64, v[1] as f64];
                    }
                }
                "noise" => {
                    if let Some(n) = [Noise::Batches, Noise::Fresh].into_iter().find(|n| n.tag() == value) {
                        s.noise = n;
                    }
                }
                "n" => s.n = count.unwrap_or(s.n),
                "b" => s.b = count.unwrap_or(s.b),
                "s" => s.scatter = number.unwrap_or(s.scatter),
                "sigma" => s.sigma = number.unwrap_or(s.sigma),
                "seed" => s.seed = value.parse::<u32>().unwrap_or(s.seed),
                "runs" => s.runs = count.unwrap_or(s.runs),
                "lens" => {
                    if let Some(l) = Lens::ALL.iter().find(|l| l.tag() == value) {
                        lens = *l;
                    }
                }
                "t" => {
                    clock = match value {
                        "log" => Clock::Log,
                        "lin" => Clock::Linear,
                        _ => clock,
                    }
                }
                "film" => seconds = number.unwrap_or(seconds),
                "on" if value.len() == 13 && value.chars().all(|c| c == '0' || c == '1') => {
                    let flags: Vec<bool> = value.chars().map(|c| c == '1').collect();
                    look.set_flags(&flags);
                }
                "fade" => {
                    if let Some(v) = bench::linked_numbers(value, 2, 1.0) {
                        look.levels = v[0].max(0.15).min(1.0);
                        look.cloud = v[1].max(0.15).min(1.0);
                    }
                }
                _ => {}
            }
        }
        self.lens = lens;
        self.look = look;
        self.clock = clock;
        self.film_seconds = if seconds.is_finite() { seconds.max(FILM_LO).min(FILM_HI) } else { FILM_SECONDS };
        let before = self.set;
        self.hand(s);
        if self.set == before {
            // (the same runs: the film still takes the clock and the length asked for)
            self.film = self.new_film();
            self.film.seek(self.runs.steps as f64);
        }
        // (a link is a fresh visit: nothing waits for a hand to rest)
        self.hand_at = f64::NEG_INFINITY;
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        let covered = lay.view.x < 160.0 || lay.view.y < 140.0;
        if !covered {
            self.input(f, &lay);
        }
        let budget = crate::clock::frame_budget(f.real_dt, 0.004);
        self.advance(f.dt, f.real_dt, &budget);
        if covered {
            return;
        }
        self.ink.labels_moving = false;
        let goal = self.axes_goal();
        if goal != self.ink.last_goal {
            self.ink.last_goal = goal;
            plot::line_of(f, AXES, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
        }
        self.heading(f, &lay);
        self.draw_plane(f, &lay);
        if !lay.compact {
            if self.look.data {
                self.draw_data(f, &lay);
            }
            if self.look.charts {
                self.draw_lens(f, &lay);
            }
        }
    }
}

impl ProdNoise {
    fn plane_plot(lay: &Layout) -> Plot {
        Plot::new(lay.plane, [-W, W], [-W, W])
    }

    fn data_plot(lay: &Layout) -> Plot {
        let (min, max) = lay.data;
        let h = (DATA_X * ((max.y - min.y) / (max.x - min.x).max(1.0)) as f64).max(DATA_Y);
        Plot::new(lay.data, [-DATA_X, DATA_X], [-h, h])
    }

    /// The buttons over the picture, and the handles: the start, the slope, the spread
    /// of the inputs, and 2/η on the sharpness chart.
    fn input(&mut self, f: &mut Frame, lay: &Layout) {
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
            let word = if self.clock == Clock::Log { "time: logarithmic" } else { "time: even" };
            if plot::button(f, lay.film[3], word, lay.small, false) {
                self.set_clock(if self.clock == Clock::Log { Clock::Linear } else { Clock::Log });
            }
            for (k, lens) in Lens::ALL.iter().enumerate() {
                if plot::button(f, lay.tabs[k], lens.word(), lay.small, self.lens == *lens) {
                    self.lens = *lens;
                }
            }
        }
        let shown = self.shown();
        let plane = Self::plane_plot(lay);
        if let Some(to) = plot::screen_handle(f, 1, plane.at(shown.start[0], shown.start[1]).max(plane.rect.0).min(plane.rect.1), DESCENT) {
            let to = to.max(plane.rect.0).min(plane.rect.1);
            self.hand(Setting { start: [plane.x_at(to.x), plane.y_at(to.y)], ..self.set });
        }
        if lay.compact {
            return;
        }
        if self.look.data {
            let data = Self::data_plot(lay);
            let x = (0.85 * DATA_X).min(0.85 * data.y[1] / shown.a.abs().max(1e-9));
            if let Some(to) = plot::screen_handle(f, 2, data.at(x, shown.a * x), TARGET) {
                let (tx, ty) = (data.x_at(to.x), data.y_at(to.y));
                if tx > 0.2 {
                    self.hand(Setting { a: ty / tx, ..self.set });
                }
            }
            if let Some(to) = plot::screen_handle(f, 3, data.at(shown.c.sqrt(), 0.0), pal::DIM) {
                let x = data.x_at(to.x).max(C_LO.sqrt()).min(C_HI.sqrt());
                self.hand(Setting { c: x * x, ..self.set });
            }
        }
        if self.lens == Lens::Sharp && self.look.charts {
            let charts = Self::stacked(lay, 1);
            if let Some(&(_, rect)) = charts.first() {
                let x = [self.ink.ranges.get(R_T) as f64, self.ink.ranges.get(R_T + 1) as f64];
                let s_hi = self.ink.ranges.get(R_SHARP) as f64;
                let p = Plot::new(rect, x, [0.0, s_hi]);
                let limit = 2.0 / shown.eta;
                if limit <= s_hi {
                    if let Some((_, y)) = p.handle(f, 4, x[0] + 0.94 * (x[1] - x[0]), limit, LIMIT) {
                        if y > 0.0 {
                            self.hand(Setting { eta: 2.0 / y, ..self.set });
                        }
                    }
                }
            }
        }
    }

    /// The lens's charts, one under another in its room: each its title's place and its
    /// rectangle.
    fn stacked(lay: &Layout, n: usize) -> Vec<(Vec2, Rect)> {
        let (min, max) = lay.lens;
        let n = if max.y - min.y < 250.0 { 1 } else { n.max(1) };
        let (title, left, below, gap) = if lay.narrow { (16.0, 30.0, 18.0, 4.0) } else { (20.0, 38.0, 22.0, 8.0) };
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

impl ProdNoise {
    /// Where plain descent ends, in words.
    fn fate_words(run: &Runs) -> String {
        let p = run.pair();
        match run.fate {
            Fate::Settles { at, steps } => format!(r"plain descent settles after {} steps at ${}$, $S = {}$", num_count(steps), point(at), num(p.floor_sharpness(imbalance2(at)), 2)),
            Fate::Saddle { steps } => format!("plain descent comes to rest at the saddle after {} steps", num_count(steps)),
            Fate::Hops { a, b } => format!(r"plain descent hops between ${}$ and ${}$", point(a), point(b)),
            Fate::Wanders { .. } => format!("plain descent is still moving after {} steps", num_count(MOST)),
            Fate::Escapes { steps } => format!("plain descent is thrown off after {} steps", num_count(steps)),
        }
    }

    /// Where the noisy run is at the end of the time shown, in words.
    fn noisy_words(run: &Runs) -> String {
        if let Some(k) = run.noisy_off {
            return format!("the noisy run is thrown off at step {}", num_count(k));
        }
        let w = run.noisy.get(run.steps).copied().unwrap_or([f64::NAN; 2]);
        if off(w) {
            return String::new();
        }
        format!(r"after {} steps the noisy run is at ${}$, imbalance ${}$", num_count(run.steps), point(w), n3(imbalance2(w)))
    }

    /// The heading's second line: where the film has got, or how the runs end.
    fn status(&self) -> String {
        if self.waiting {
            return String::new();
        }
        let run = &self.runs;
        if self.film.ended() && run.finished() {
            let noisy = Self::noisy_words(run);
            return if noisy.is_empty() { Self::fate_words(run) } else { format!("{}; {}", noisy, Self::fate_words(run)) };
        }
        let s = self.place();
        let k = (s + 1e-9).floor() as usize;
        let n = Runs::along(&run.noisy, s);
        format!(r"$t = {}$, step {}: the noisy run's product ${}$, imbalance ${}$", num(s * self.set.eta, 2), num_count(k), num(n[0] * n[1], 3), n3(imbalance2(n)))
    }

    fn heading(&mut self, f: &mut Frame, lay: &Layout) {
        if !self.look.labels {
            return;
        }
        let s = self.shown();
        let noise = match s.noise {
            Noise::Batches => format!(r"batches of {} of {}", s.b, s.n),
            Noise::Fresh => format!(r"fresh errors $\sigma = {}$", short(s.sigma, 2)),
        };
        let long = format!(r"slope $a = {}$,  $c = {}$,  step $\eta = {}$,  {}", short(s.a, 2), short(s.c, 2), short(s.eta, 3), noise);
        let mid = format!(r"$a = {}$,  $c = {}$,  $\eta = {}$,  {}", short(s.a, 2), short(s.c, 2), short(s.eta, 3), noise);
        let line = if f.text_size(&long, lay.big).x <= lay.head_width { long } else { mid };
        f.text_px(lay.head, line, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let status = self.status();
        if !status.is_empty() {
            let at = lay.head + Vec2::new(0.0, lay.big + 6.0);
            let size = if f.text_size(&status, lay.small).x <= lay.head_width { lay.small } else { lay.small - 1.0 };
            let text = if f.text_size(&status, size).x <= lay.head_width { status } else { status.split(';').next().unwrap_or("").to_string() };
            f.text_px(at, text, size, pal::DIM, Align2::LEFT_TOP);
        }
    }
}

// ----- the plane of weights ------------------------------------------------------------------------

impl ProdNoise {
    fn draw_plane(&mut self, f: &mut Frame, lay: &Layout) {
        let p = Self::plane_plot(lay);
        let s = self.shown();
        let (a, c, eta) = (s.a, s.c, s.eta);
        let pair = Pair::new(a, c);
        let small = lay.small;
        let look = self.look;
        // the axes: numbers round the square, and the lines through the origin
        let o = p.at(0.0, 0.0);
        if look.numbers {
            self.ink.axes[0].x(f, &p, p.x, "", small);
            self.ink.axes[1].y(f, &p, p.y, "", small);
        }
        let axis = pal::DIM.a(if look.numbers { 0.3 } else { 0.0 });
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, o.y), Vec2::new(p.rect.1.x, o.y), 1.0, axis);
        plot::line_of(f, AXES, Vec2::new(o.x, p.rect.0.y), Vec2::new(o.x, p.rect.1.y), 1.0, axis);
        // the loss's level lines: the products a ± d
        let levels = look.levels();
        for (k, d) in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0].iter().enumerate() {
            for q in [a - d, a + d] {
                for dir in 0..4 {
                    let pts = pressed(&p, quarter(q, dir, 40).into_iter().map(|w| (w, 1.0)));
                    seen_line(f, LEVELS, false, &pts, 1.0, pal::DIM.a((0.30 - 0.03 * k as f32) * levels));
                }
            }
        }
        // the floor, brighter where it is sharper; under it, the stretch where plain
        // descent can rest, S ≤ 2/η
        let (lo, hi) = sharp_scale(a, c);
        let limit = 2.0 / eta;
        let (floor_seen, limit_seen) = (if look.floor { 1.0 } else { 0.0 }, if look.limit { 1.0 } else { 0.0 });
        for dir in 0..4 {
            let floor = quarter(a, dir, 90);
            let band: Vec<(Vec2, f32)> = pressed(
                &p,
                floor.iter().map(|w| {
                    let s = pair.sharpness(*w);
                    (*w, ((limit - s) / (0.03 * limit) + 0.5).max(0.0).min(1.0) as f32 * limit_seen)
                }),
            );
            seen_line(f, FLOOR, false, &band, 11.0, LIMIT.a(0.22));
            let placed = pressed(&p, floor.iter().map(|w| (*w, floor_seen)));
            let colors: Vec<Color> = floor.iter().map(|w| sharp_color(pair.sharpness(*w), lo, hi)).collect();
            let pts: Vec<(Vec3, Color)> = placed.iter().zip(&colors).map(|((q, seen), col)| (f.hud(if q.is_finite() { *q } else { AWAY }), col.a(*seen))).collect();
            let batch = plot::apart(f, FLOOR, false);
            batch.brk();
            for (q, col) in pts {
                batch.push(q, 2.8, col);
            }
            batch.brk();
        }
        let ends = stretch_ends(a, c, eta);
        for k in 0..4 {
            match ends.get(k) {
                Some(w) if plot::within(p.at(w[0], w[1]), p.rect, 0.0) && look.limit => {
                    let at = p.at(w[0], w[1]);
                    let n = Vec2::new(w[1] as f32, -(w[0] as f32)).normalize_or(Vec2::X) * 9.0;
                    plot::line_of(f, FLOOR, at - n, at + n, 2.4, LIMIT);
                }
                _ => plot::line_of(f, FLOOR, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR),
            }
        }
        // the flattest points of the floor, ringed
        let flat = balanced(a);
        for sgn in [1.0, -1.0] {
            let at = p.at(sgn * flat[0], sgn * flat[1]);
            let ring: Vec<(Vec2, f32)> = (0..=20).map(|k| (at + Vec2::from_angle(k as f32 * TAU / 20.0) * 7.0, if plot::within(at, p.rect, 0.0) && a != 0.0 { floor_seen } else { 0.0 })).collect();
            seen_line(f, GUIDES, false, &ring, 1.6, CURVATURE.mix(pal::WHITE, 0.3));
        }
        // the curve the flow keeps to, and the noisy run's now
        let kept_seen = if look.kept { 1.0 } else { 0.0 };
        let goal: Vec<f32> = kept_curve(s.start, 150).iter().flat_map(|w| [w[0] as f32, w[1] as f32]).collect();
        self.ink.kept_moving = self.ink.kept.follow(&goal, f.real_dt, false);
        let curve: Vec<[f64; 2]> = (0..150).map(|i| [self.ink.kept.get(2 * i) as f64, self.ink.kept.get(2 * i + 1) as f64]).collect();
        let kept = pressed(&p, curve.into_iter().map(|w| (w, kept_seen)));
        dashed_even(f, KEPT_K, &kept, 700, 1.5, KEPT.a(0.85));
        let now = self.drawn[2];
        let (d0, d) = (imbalance2(s.start), imbalance2(now));
        let u_side = (now[0] + now[1]) * (s.start[0] + s.start[1]) > 0.0;
        let same_side = d * d0 > 0.0 && d.abs() > 0.01 && u_side;
        if same_side && in_plane(now) {
            self.kept_at = now;
        }
        let differs = !self.waiting && look.noisy && same_side && (d - d0).abs() > 0.02 * (0.05 + d0.abs());
        let kept_now = pressed(&p, kept_curve(self.kept_at, 150).into_iter().map(|w| (w, if differs { kept_seen } else { 0.0 })));
        seen_line(f, KEPT_NOW, false, &kept_now, 1.2, KEPT.a(0.45));
        // the saddle: the direction that leads away from it, and the one that leads in
        let px = p.width() / (2.0 * W) as f32;
        let (away, into) = if a >= 0.0 { (Vec2::new(1.0, -1.0), Vec2::new(1.0, 1.0)) } else { (Vec2::new(1.0, 1.0), Vec2::new(1.0, -1.0)) };
        let (away, into) = (away.normalize(), into.normalize());
        let len = (0.16 * px).max(26.0).min(46.0);
        let seen = if a != 0.0 && look.floor { 1.0 } else { 0.0 };
        for sgn in [1.0, -1.0] {
            arrow_of(f, ARROWS, o + away * sgn * 6.0, o + away * sgn * len, 1.4, pal::DIM.mix(pal::TEXT, 0.4).a(seen));
            arrow_of(f, ARROWS, o + into * sgn * len, o + into * sgn * 6.0, 1.4, pal::DIM.mix(pal::TEXT, 0.4).a(seen));
        }

        // the runs
        let run = &self.runs;
        let place = self.place();
        let t = place * run.set.eta;
        if self.waiting {
            away_line(f, FLOW_K, 700);
            away_line(f, PLAIN_K, PATH_POINTS);
            away_line(f, NOISY_K, path_steps().len());
            for _ in 0..=ITER_DOTS {
                dot_in(f, D_ITER, AWAY, p.rect, 1.0, Color::CLEAR);
            }
        } else {
            let upto = t / run.horizon * FLOW_N as f64;
            let flow_seen = if look.flow { 1.0 } else { 0.0 };
            let flow = pressed(&p, run.flow.iter().enumerate().map(|(j, w)| (*w, ((upto - j as f64) + 1.0).max(0.0).min(1.0) as f32 * flow_seen)));
            dashed_even(f, FLOW_K, &flow, 900, 1.6, FLOW.a(0.9));
            let pts: Vec<(f64, f64)> = run.plain.iter().map(|w| (w[0], w[1])).collect();
            p.reveal(f, PLAIN_K, &pts, place, true, PATH_POINTS, 2.0, DESCENT.a(if look.plain { 1.0 } else { 0.0 }));
            for k in 0..=ITER_DOTS {
                let q = pts[k.min(pts.len() - 1)];
                let seen = if k < pts.len() && look.plain { ((place - k as f64) + 1.0).max(0.0).min(1.0) as f32 } else { 0.0 };
                dot_in(f, D_ITER, p.at(q.0, q.1), p.rect, 4.0, DESCENT.a(0.7 * seen));
            }
            // (through the same steps whatever the run's length: a setting moved by hand
            // moves each of them a little, where spreading them along the path's length
            // would slide them all along a scribble)
            let strength = if run.set.runs > 1 { 0.4 } else { 0.75 };
            let pts: Vec<(Vec2, f32)> = path_steps()
                .iter()
                .map(|&k| match run.noisy.get(k) {
                    Some(w) if k <= run.steps && !off(*w) => {
                        let at = p.at(w[0], w[1]);
                        let inside = plot::within(at, p.rect, 0.5);
                        (at.max(p.rect.0).min(p.rect.1), if inside && (k as f64) <= place + 1e-9 { 1.0 } else { 0.0 })
                    }
                    // (a gap: drawn unseen where the path last was, and not joined to it)
                    _ => (Vec2::NAN, 0.0),
                })
                .collect();
            seen_line(f, NOISY_K, false, &pts, 1.1, NOISY.a(if look.noisy { strength } else { 0.0 }));
        }
        // the cloud, and its mean with its spread
        let cloud = look.cloud();
        let dr = |i: usize| self.drift.get(i) as f64;
        for r in 0..RUNS_HI {
            let shown = r >= 1 && r < run.set.runs && !self.waiting && in_plane(run.cloud_at(r, place));
            let at = if shown { p.at(dr(DR_CLOUD + 2 * r), dr(DR_CLOUD + 2 * r + 1)) } else { Vec2::NAN };
            dot_in(f, D_CLOUD, at, p.rect, 4.0, NOISY.mix(pal::WHITE, 0.45).a(0.8 * cloud));
        }
        let stat = if run.set.runs > 1 && !self.waiting { run.stat_at(place) } else { None };
        let spread_seen = if look.spread { 1.0 } else { 0.0 };
        match stat.filter(|q| q.left > 1 && q.w_mean.iter().all(|v| v.is_finite())) {
            Some(_) => {
                let m = [dr(DR_MEAN), dr(DR_MEAN + 1)];
                let at = p.at(m[0], m[1]);
                let r = (m[0] * m[0] + m[1] * m[1]).sqrt().max(1e-9);
                // across the floor: along (w₂, w₁), the gradient of w₁w₂; along it: (w₁, −w₂)
                let across = [m[1] / r, m[0] / r];
                let along = [m[0] / r, -m[1] / r];
                let (da, dl) = (dr(DR_MEAN + 2) / r, dr(DR_MEAN + 3) / (2.0 * r));
                let end = |d: [f64; 2], k: f64| p.at(m[0] + k * d[0], m[1] + k * d[1]);
                let color = NOISY.mix(pal::WHITE, 0.4).a(spread_seen);
                plot::line_of(f, MARKS, end(across, -da), end(across, da), 2.0, color);
                plot::line_of(f, MARKS, end(along, -dl), end(along, dl), 2.0, color);
                dot_in(f, D_MARK, at, p.rect, 6.0, color);
            }
            None => {
                plot::line_of(f, MARKS, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
                plot::line_of(f, MARKS, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
                dot_in(f, D_MARK, AWAY, p.rect, 1.0, Color::CLEAR);
            }
        }
        // where they are now
        let [d, w, n] = self.drawn;
        dot_in(f, D_MOVING, p.at(d[0], d[1]), p.rect, 10.0, DESCENT.a(if look.plain { 1.0 } else { 0.0 }));
        dot_in(f, D_MOVING, p.at(w[0], w[1]), p.rect, 8.0, FLOW.a(if look.flow { 1.0 } else { 0.0 }));
        let n_at = if off(n) || !in_plane(self.targets()[2]) { Vec2::NAN } else { p.at(n[0], n[1]) };
        dot_in(f, D_MOVING, n_at, p.rect, 9.0, NOISY.a(if look.noisy { 1.0 } else { 0.0 }));
        // the start's handle sits on top of the start (drawn by `screen_handle`)

        // the names
        if !look.labels {
            let moving = self.ink.labels[L_PLANE].place(f, p.rect, small + 0.5, LEADERS, Vec::new());
            self.ink.labels_moving |= moving;
            return;
        }
        let done = !self.waiting && self.film.ended() && run.finished();
        let mut labels: Vec<Label> = Vec::new();
        let start_at = p.at(s.start[0], s.start[1]);
        labels.push(Label::new(start_at + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, "start", DESCENT).or(start_at + Vec2::new(10.0, 8.0), Align2::LEFT_TOP).key("start"));
        if a != 0.0 && look.floor {
            labels.push(Label::new(o + Vec2::new(-10.0, 12.0), Align2::RIGHT_TOP, "saddle", pal::TEXT.a(0.8)).or(o + Vec2::new(10.0, 12.0), Align2::LEFT_TOP).key("saddle"));
        }
        if look.floor {
            let arm = quarter(a, 0, 90).into_iter().map(|w| p.at(w[0], w[1])).rfind(|q| plot::within(*q, p.rect, -20.0));
            if let Some(q) = arm {
                labels.push(Label::new(q + Vec2::new(-4.0, -10.0), Align2::RIGHT_BOTTOM, r"the floor, $w_1 w_2 = a$", CURVATURE).or(q + Vec2::new(-4.0, 10.0), Align2::RIGHT_TOP).key("floor"));
            }
            let q = p.at(flat[0], flat[1]);
            if a != 0.0 && plot::within(q, p.rect, 0.0) {
                labels.push(
                    Label::new(q + Vec2::new(10.0, 10.0), Align2::LEFT_TOP, format!(r"flattest: $S = 2c|a| = {}$", short(2.0 * c * a.abs(), 2)), CURVATURE.mix(pal::WHITE, 0.3))
                        .or(q + Vec2::new(-10.0, -10.0), Align2::RIGHT_BOTTOM)
                        .leader(q)
                        .key("flattest"),
                );
            }
        }
        if look.limit {
            if let Some(e) = ends.first().filter(|e| plot::within(p.at(e[0], e[1]), p.rect, 0.0)) {
                let q = p.at(e[0], e[1]);
                labels.push(Label::new(q + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM, format!(r"$S = 2/\eta = {}$", short(limit, 2)), LIMIT).or(q + Vec2::new(10.0, 10.0), Align2::LEFT_TOP).leader(q).key("limit"));
            }
            if ends.is_empty() && a != 0.0 {
                let q = p.at(flat[0], flat[1]);
                labels.push(Label::new(q + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM, format!(r"no point flat enough: $S \ge {} > 2/\eta$", short(2.0 * c * a.abs(), 2)), LIMIT).or(q + Vec2::new(10.0, 10.0), Align2::LEFT_TOP).leader(q).key("limit"));
            }
        }
        if done {
            let fe = run.flow_end;
            if look.flow && (fe != [0.0, 0.0] || a == 0.0) {
                let q = p.at(fe[0], fe[1]);
                labels.push(Label::new(q + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, format!(r"the flow: $S = {}$", num(pair.floor_sharpness(imbalance2(s.start)), 2)), FLOW).or(q + Vec2::new(-10.0, 8.0), Align2::RIGHT_TOP).leader(q).key("flow end"));
            }
            if let (true, Fate::Settles { at, .. }) = (look.plain, run.fate) {
                let q = p.at(at[0], at[1]);
                labels.push(Label::new(q + Vec2::new(-10.0, -8.0), Align2::RIGHT_BOTTOM, format!(r"plain: $S = {}$", num(pair.floor_sharpness(imbalance2(at)), 2)), DESCENT).or(q + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM).leader(q).key("plain end"));
            }
            let truly = self.targets()[2];
            if look.noisy && !off(n) && !off(truly) {
                let q = p.at(n[0], n[1]);
                labels.push(Label::new(q + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM, format!(r"noisy, now: imbalance ${}$", n3(imbalance2(truly))), NOISY).or(q + Vec2::new(-10.0, -10.0), Align2::RIGHT_BOTTOM).leader(q).key("noisy now"));
            }
        }
        if look.numbers {
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, o.y - 4.0), Align2::RIGHT_BOTTOM, "$w_1$", pal::DIM).key("w1"));
            labels.push(Label::new(Vec2::new(o.x + 6.0, p.rect.0.y + 2.0), Align2::LEFT_TOP, "$w_2$", pal::DIM).key("w2"));
        }
        let moving = self.ink.labels[L_PLANE].place(f, p.rect, small + 0.5, LEADERS, labels);
        self.ink.labels_moving |= moving;
    }
}

// ----- the data ------------------------------------------------------------------------------------

impl ProdNoise {
    fn draw_data(&mut self, f: &mut Frame, lay: &Layout) {
        let p = Self::data_plot(lay);
        let s = self.shown();
        let small = lay.small;
        let look = self.look;
        let title = match s.noise {
            Noise::Batches => r"the data, this step's batch, and the lines $y = w_1 w_2\, x$",
            Noise::Fresh => r"the data, this step's slope, and the lines $y = w_1 w_2\, x$",
        };
        f.text_px(Vec2::new(p.rect.0.x - if lay.narrow { 30.0 } else { 36.0 }, p.rect.0.y - 6.0), title, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        if look.numbers {
            self.ink.axes[2].x(f, &p, p.x, "", small);
            self.ink.axes[3].y(f, &p, p.y, "", small);
        }
        let o = p.at(0.0, 0.0);
        let axis = pal::DIM.a(if look.numbers { 0.3 } else { 0.0 });
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, o.y), Vec2::new(p.rect.1.x, o.y), 1.0, axis);
        plot::line_of(f, AXES, Vec2::new(o.x, p.rect.0.y), Vec2::new(o.x, p.rect.1.y), 1.0, axis);
        // this step's batch (of the first noisy run), and its own slope
        let run = &self.runs;
        let data = &run.data;
        // (the points as the setting shown has them, while a new slope or c glides in:
        // x scaled by √(c shown / c), and y = a x + ε with the same scatter ε)
        let (scale, a0) = ((s.c / run.set.c).sqrt(), run.set.a);
        let point_at = |i: usize| {
            let (x, y) = (data.x[i], data.y[i]);
            let x1 = x * scale;
            (x1, s.a * x1 + (y - a0 * x))
        };
        let shown_step = self.step_shown();
        let batch = shown_step.and_then(|(k, _)| run.stepper.batch(0, k));
        let step_slope = shown_step.map(|(_, q)| q);
        for i in 0..N_HI {
            let at = if i < data.n {
                let (x, y) = point_at(i);
                p.at(x, y)
            } else {
                Vec2::NAN
            };
            let lit = batch.as_ref().is_some_and(|b| has(b, i));
            let (size, color) = if lit && look.noisy { (7.5, NOISY) } else { (4.5, pal::TEXT.a(0.6)) };
            dot_in(f, D_DATA, at, p.rect, size, color);
        }
        let line = |m: f64| pressed(&p, (0..=48).map(|i| -DATA_X + 2.0 * DATA_X * i as f64 / 48.0).map(|x| ([x, m * x], if m.is_finite() { 1.0 } else { 0.0 })));
        seen_line(f, DATA_K, false, &line(s.a), 2.2, TARGET);
        let [d, w, n] = self.drawn;
        seen_line(f, DATA_K, false, &line(d[0] * d[1]), 1.6, DESCENT.a(if look.plain { 1.0 } else { 0.0 }));
        seen_line(f, DATA_K, false, &line(n[0] * n[1]), 1.8, NOISY.a(if look.noisy && !off(n) { 1.0 } else { 0.0 }));
        let slope = if step_slope.is_some() { self.drift.get(DR_SLOPE) as f64 } else { f64::NAN };
        seen_line(f, DATA_K, false, &line(slope), 1.2, NOISY.a(if look.noisy && slope.is_finite() { 0.5 } else { 0.0 }));
        dashed_even(f, DATA_K, &line(w[0] * w[1]), 300, 1.6, FLOW.a(if look.flow { 1.0 } else { 0.0 }));
        // the spread: √c, the inputs' root mean square, on the x axis
        let rc = s.c.sqrt();
        let q = p.at(rc, 0.0);
        plot::line_of(f, MARKS, q - Vec2::new(0.0, 5.0), q + Vec2::new(0.0, 5.0), 1.5, pal::DIM);
        let mut labels = Vec::new();
        if look.labels {
            labels.push(Label::new(q + Vec2::new(6.0, 6.0), Align2::LEFT_TOP, format!(r"$\sqrt{{c}} = {}$", short(rc, 2)), pal::DIM).key("spread"));
            labels.push(Label::new(p.at(0.85 * DATA_X, 0.0) + Vec2::new(0.0, -8.0), Align2::RIGHT_BOTTOM, format!("slope $a = {}$", short(s.a, 2)), TARGET).key("slope"));
            if let (Some(q), true) = (step_slope, look.noisy) {
                let words = match s.noise {
                    Noise::Batches => format!(r"this batch's slope $a_B = {}$", num(q.target, 2)),
                    Noise::Fresh => format!(r"this step's slope $a + \sigma\xi = {}$", num(q.target, 2)),
                };
                labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, words, NOISY).key("batch"));
            }
        }
        let moving = self.ink.labels[L_DATA].place(f, p.rect, small, LEADERS, labels);
        self.ink.labels_moving |= moving;
    }
}

// ----- the lenses ------------------------------------------------------------------------------------

impl ProdNoise {
    fn draw_lens(&mut self, f: &mut Frame, lay: &Layout) {
        match self.lens {
            Lens::Imbalance => self.lens_imbalance(f, lay),
            Lens::Sharp => self.lens_sharp(f, lay),
            Lens::Product => self.lens_product(f, lay),
            Lens::Loss => self.lens_loss(f, lay),
            Lens::Rate => self.lens_rate(f, lay),
        }
    }

    /// A chart over the runs' shared time, with its title, its axes and the film's now;
    /// `y` its range of values (log₁₀ of them, with `log`).
    #[allow(clippy::too_many_arguments)]
    fn time_chart(&mut self, f: &mut Frame, lay: &Layout, title_at: Vec2, rect: Rect, title: &str, y: ([f64; 2], [f64; 2]), axis: usize, log: bool) -> Plot {
        let x = [self.ink.ranges.get(R_T) as f64, self.ink.ranges.get(R_T + 1) as f64];
        let p = Plot::new(rect, x, y.0);
        f.text_px(title_at, title, lay.text, pal::TEXT, Align2::LEFT_TOP);
        if p.tiny() {
            return p;
        }
        let goal = self.axes_goal();
        let x_goal = [goal[R_T] as f64, goal[R_T + 1] as f64];
        if self.look.numbers {
            match self.clock {
                Clock::Linear => self.ink.axes[axis].x(f, &p, x_goal, "$t$", lay.small),
                Clock::Log => self.ink.axes[axis].log_x(f, &p, x_goal, "$t$", lay.small),
            }
            if log {
                self.ink.axes[axis + 1].log_y(f, &p, y.1, "", lay.small);
            } else {
                self.ink.axes[axis + 1].y(f, &p, y.1, "", lay.small);
            }
        }
        let t = self.time_drawn[1];
        let seen = if self.waiting || self.film.ended() { 0.0 } else { 0.3 };
        let xs = p.px_x(self.tx(t)).max(p.rect.0.x).min(p.rect.1.x);
        plot::line_of(f, GUIDES, Vec2::new(xs, p.rect.0.y), Vec2::new(xs, p.rect.1.y), 1.0, pal::WHITE.a(seen));
        p
    }

    /// A run's values at every step (`values[k]` after k steps) on a time chart, as far
    /// as the film has got: four points for each column of pixels, the first, least,
    /// greatest and last of the steps that fall in it (so where the steps crowd, the
    /// column shows how far they swing). Always as many points, so nothing hops. The
    /// columns are those of the time range the axis is gliding to, slid on the screen with
    /// the glide: a column's steps do not change on the way, which for a noisy run would
    /// make its swing jump.
    #[allow(clippy::too_many_arguments)]
    fn step_curve(&self, f: &mut Frame, p: &Plot, kind: u8, path: &[[f64; 2]], g: impl Fn([f64; 2]) -> f64, width: f32, color: Color) {
        let cols = p.width().max(1.0).ceil() as usize;
        if self.waiting || p.tiny() || path.is_empty() {
            away_line(f, kind, 4 * cols);
            return;
        }
        let (left, top, bottom) = (p.rect.0.x, p.rect.0.y, p.rect.1.y);
        let now = self.place();
        let goal = self.axes_goal();
        let q = Plot::new(p.rect, [goal[R_T] as f64, goal[R_T + 1] as f64], p.y);
        // (each column's steps and values, kept while the runs, the lens and the time
        // range the axis goes to stay the same: a pass over every step is not made in
        // every frame)
        let key = [self.runs.id, kind as u64 | (self.lens.index() as u64) << 8 | (self.clock as u64) << 16, q.x[0].to_bits(), q.x[1].to_bits(), (p.width() as f64).to_bits(), path.len() as u64];
        let columns = {
            let kept = self.columns.borrow();
            kept.iter().find(|(k, _)| *k == key).map(|(_, c)| c.clone())
        };
        let columns = columns.unwrap_or_else(|| {
            let c = self.columns_of(&q, cols, &self.values(path, g));
            let mut kept = self.columns.borrow_mut();
            kept.retain(|(k, _)| k[1] != key[1]);
            kept.push((key, c.clone()));
            c
        });
        let mut out: Vec<(Vec2, f32)> = Vec::with_capacity(4 * cols);
        for (c, (k0, values)) in columns.iter().enumerate() {
            let seen = if (*k0 as f64) <= now + 1e-9 { 1.0 } else { 0.0 };
            let x = p.px_x(q.x_at(left + c as f32 + 0.5));
            let x_inside = x.is_finite() && x >= left - 0.5 && x <= p.rect.1.x + 0.5;
            let x = if x.is_finite() { x.max(left).min(p.rect.1.x) } else { left };
            for v in *values {
                let y = p.px_y(v);
                let inside = x_inside && y.is_finite() && y >= top - 0.5 && y <= bottom + 0.5;
                let y = if y.is_finite() { y.max(top).min(bottom) } else { bottom };
                out.push((Vec2::new(x, y), if inside { seen } else { 0.0 }));
            }
        }
        seen_line(f, kind, false, &out, width, color);
    }

    /// For each of `cols` columns of pixels of the chart `q`, its first step and the
    /// first, least, greatest and last of the values of the steps in it.
    fn columns_of(&self, q: &Plot, cols: usize, values: &[f64]) -> Columns {
        let eta = self.set.eta;
        let left = q.rect.0.x;
        let last = values.len().saturating_sub(1);
        let time = |x: f64| match self.clock {
            Clock::Linear => x,
            Clock::Log => 10f64.powf(x),
        };
        (0..cols)
            .map(|c| {
                let (t0, t1) = (time(q.x_at(left + c as f32)), time(q.x_at(left + c as f32 + 1.0)));
                let k0 = ((t0 / eta + 1e-9).floor().max(0.0) as usize).min(last);
                let k1 = (((t1 / eta - 1e-9).ceil() as usize).saturating_sub(1)).max(k0).min(last);
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for v in values.get(k0..=k1).unwrap_or(&[]).iter().filter(|v| v.is_finite()) {
                    lo = lo.min(*v);
                    hi = hi.max(*v);
                }
                let at = |k: usize| values.get(k).copied().unwrap_or(f64::NAN);
                (k0, [at(k0), lo, hi, at(k1)])
            })
            .collect()
    }

    /// The flow's values of `g`, dashed, across the whole chart, as far as the film has got.
    fn flow_curve(&self, f: &mut Frame, p: &Plot, g: impl Fn([f64; 2]) -> f64, width: f32, color: Color) {
        if self.waiting {
            away_line(f, FLOW_K, 700);
            return;
        }
        let n = CHART_FLOW_N;
        let now = self.now();
        let time = |x: f64| match self.clock {
            Clock::Linear => x,
            Clock::Log => 10f64.powf(x),
        };
        let pts = pressed(
            p,
            (0..=n).map(|j| {
                let x = p.x[0] + (p.x[1] - p.x[0]) * j as f64 / n as f64;
                let t = time(x);
                ([x, g(self.runs.flow_at(t))], if t <= now + 1e-9 { 1.0 } else { 0.0 })
            }),
        );
        dashed_even(f, FLOW_K, &pts, 700, width, color);
    }

    /// One of the cloud's statistics at its recorded steps, as far as the film has got
    /// (unseen with a single run, which is the noisy run itself).
    fn stat_curve(&self, f: &mut Frame, p: &Plot, kind: u8, g: impl Fn(&Stat) -> f64, width: f32, color: Color) {
        let r = &self.runs;
        let many = r.set.runs > 1 && !self.waiting;
        let now = self.place();
        // (through the fixed recorded steps only; what is not seen waits off the picture)
        let pts: Vec<(Vec2, f32)> = r
            .marks
            .iter()
            .enumerate()
            .filter(|(_, k)| fixed_mark(**k))
            .map(|(j, k)| {
                let v = r.stats.get(j).map_or(f64::NAN, &g);
                if !(many && j < r.done && v.is_finite()) {
                    // (a gap; with none of it shown, all of it waits off the picture)
                    return (Vec2::NAN, 0.0);
                }
                let at = p.at(self.tx(*k as f64 * r.set.eta), v);
                let inside = at.is_finite() && plot::within(at, p.rect, 0.5);
                let at = if at.is_finite() { at.max(p.rect.0).min(p.rect.1) } else { AWAY };
                (at, if inside && (*k as f64) <= now + 1e-9 { 1.0 } else { 0.0 })
            })
            .collect();
        seen_line(f, kind, false, &pts, width, color);
    }

    fn values(&self, path: &[[f64; 2]], g: impl Fn([f64; 2]) -> f64) -> Vec<f64> {
        path.iter().map(|w| if off(*w) { f64::NAN } else { g(*w) }).collect()
    }

    fn lens_imbalance(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let range = self.range(R_IMB, R_IMB + 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let p = self.time_chart(f, lay, title, rect, r"the imbalance $|w_1^2 - w_2^2|$ (logarithmic)", range, 4, true);
        let lg = |w: [f64; 2]| imbalance2(w).abs().log10();
        self.step_curve(f, &p, CHART_A, &self.runs.plain, lg, 1.8, DESCENT.a(if self.look.plain { 1.0 } else { 0.0 }));
        self.step_curve(f, &p, CHART_B, &self.runs.noisy, lg, 1.2, NOISY.a(if self.look.noisy { 0.9 } else { 0.0 }));
        self.flow_curve(f, &p, lg, 1.6, FLOW.a(if self.look.flow { 1.0 } else { 0.0 }));
        let cloud = self.look.cloud();
        let ln10 = std::f64::consts::LN_10;
        self.stat_curve(f, &p, CHART_C, |q| q.log_mean / ln10, 2.2, NOISY.mix(pal::WHITE, 0.35).a(cloud));
        // the law: from where the cloud (or the run) is at the flow's arrival, falling at
        // the rate ηc²σ²
        let r = &self.runs;
        let rho = law_rate(&r.set, r.sd);
        // (anchored at the flow's arrival itself, between steps: it moves smoothly with a
        // setting moved by hand)
        let t_start = r.arrival().min(r.horizon);
        let s0 = t_start / r.set.eta;
        let anchor = if r.set.runs > 1 { r.stat_at(s0).map(|q| q.log_mean / ln10) } else { Some(lg(Runs::along(&r.noisy, s0))) };
        let ok = !self.waiting && rho > 0.0 && r.finished() && anchor.is_some_and(|v| v.is_finite());
        let a0 = anchor.unwrap_or(0.0);
        let law: Vec<([f64; 2], f32)> = (0..=60)
            .map(|i| {
                let t = t_start + (r.horizon - t_start) * i as f64 / 60.0;
                let seen = if ok && self.look.labels && t <= self.now() + 1e-9 { 1.0 } else { 0.0 };
                ([self.tx(t), a0 - rho * (t - t_start) / ln10], seen)
            })
            .collect();
        let law = pressed(&p, law);
        dashed_even(f, LAWS, &law, 300, 1.2, TARGET.a(0.7));
        let mut labels = Vec::new();
        if self.look.labels && !self.waiting {
            if ok {
                let measured = r.measured_rate().filter(|_| self.film.ended());
                let law = if r.set.noise == Noise::Batches { r"\eta c^2\sigma_B^2" } else { r"\eta c^2\sigma^2" };
                let words = match measured {
                    Some(m) => format!(r"dashed: the law's rate ${law} = {}$; measured: ${}$", n3(rho), n3(m)),
                    None => format!(r"dashed: the law's rate ${law} = {}$", n3(rho)),
                };
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, words, TARGET).key("law"));
            } else if r.sd == 0.0 {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, r"$\sigma = 0$: no noise on the floor, and nothing makes the noisy runs slide", TARGET).key("law"));
            }
            if imbalance2(r.set.start) == 0.0 {
                labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.1.y - 6.0), Align2::LEFT_BOTTOM, "imbalance 0 at the start: every rule keeps it 0, and the chart is empty", KEPT).key("zero"));
            }
            if r.set.runs > 1 {
                labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.1.y - 24.0), Align2::LEFT_BOTTOM, format!("pale: the mean over {} runs (of the logarithm)", r.set.runs), NOISY.mix(pal::WHITE, 0.35)).key("cloud"));
            }
        }
        let moving = self.ink.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
        self.ink.labels_moving |= moving;
    }

    fn lens_sharp(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let top = self.range(R_SHARP, R_SHARP);
        let Some(&(title, rect)) = charts.first() else { return };
        let p = self.time_chart(f, lay, title, rect, r"the sharpness $S$ where each run is, against $\textcolor{yellow}{2/\eta}$", ([0.0, top.0[1]], [0.0, top.1[1]]), 4, false);
        let pair = self.runs.pair();
        let sh = |w: [f64; 2]| pair.sharpness(w);
        self.step_curve(f, &p, CHART_A, &self.runs.plain, sh, 1.8, DESCENT.a(if self.look.plain { 1.0 } else { 0.0 }));
        self.step_curve(f, &p, CHART_B, &self.runs.noisy, sh, 1.2, NOISY.a(if self.look.noisy { 0.9 } else { 0.0 }));
        self.flow_curve(f, &p, sh, 1.6, FLOW.a(if self.look.flow { 1.0 } else { 0.0 }));
        let cloud = self.look.cloud();
        self.stat_curve(f, &p, CHART_C, |q| q.sharp, 2.2, NOISY.mix(pal::WHITE, 0.35).a(cloud));
        let s = self.shown();
        let limit = 2.0 / s.eta;
        let flattest = 2.0 * s.c * s.a.abs();
        p.hline(f, CURVES, limit, 1.8, LIMIT, false);
        p.hline(f, CURVES, flattest, 1.2, CURVATURE.a(0.8), true);
        let mut labels = Vec::new();
        if self.look.labels {
            if limit <= top.0[1] {
                labels.push(Label::new(Vec2::new(p.px_x(p.x[0] + 0.86 * (p.x[1] - p.x[0])), p.px_y(limit) - 4.0), Align2::RIGHT_BOTTOM, format!(r"$2/\eta = {}$: plain descent rests only below", short(limit, 2)), LIMIT).key("limit"));
            } else {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, format!(r"$2/\eta = {}$, above", short(limit, 2)), LIMIT).key("limit"));
            }
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(flattest) + 4.0), Align2::RIGHT_TOP, format!(r"the flattest floor, $2c|a| = {}$", short(flattest, 2)), CURVATURE).key("flattest"));
            if self.runs.set.runs > 1 {
                labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, format!("pale: the mean over {} runs", self.runs.set.runs), NOISY.mix(pal::WHITE, 0.35)).key("cloud"));
            }
        }
        let moving = self.ink.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
        self.ink.labels_moving |= moving;
    }

    fn lens_product(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let range = self.range(R_PROD, R_PROD + 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let p = self.time_chart(f, lay, title, rect, r"the product $w_1 w_2$: the jitter about the slope $a$", range, 4, false);
        let pr = |w: [f64; 2]| w[0] * w[1];
        let a = self.shown().a;
        let many = self.runs.set.runs > 1;
        p.hline(f, CURVES, a, 1.6, TARGET.a(0.8), false);
        self.step_curve(f, &p, CHART_A, &self.runs.plain, pr, 1.8, DESCENT.a(if self.look.plain { 1.0 } else { 0.0 }));
        // (one run's swings, faint under the cloud's mean where there is a cloud)
        self.step_curve(f, &p, CHART_B, &self.runs.noisy, pr, 1.0, NOISY.a(if self.look.noisy { if many { 0.3 } else { 0.8 } } else { 0.0 }));
        self.flow_curve(f, &p, pr, 1.6, FLOW.a(if self.look.flow { 1.0 } else { 0.0 }));
        let cloud = self.look.cloud();
        let pale = NOISY.mix(pal::WHITE, 0.45);
        self.stat_curve(f, &p, CHART_C, |q| q.p_mean, 2.4, pale.a(cloud));
        self.stat_curve(f, &p, KEPT_NOW, |q| q.p_mean + q.p_sd, 1.4, pale.a(0.8 * cloud));
        self.stat_curve(f, &p, GUIDES, |q| q.p_mean - q.p_sd, 1.4, pale.a(0.8 * cloud));
        // the laws for fresh errors at the flattest point: the mean short of a, and one
        // standard deviation of the jitter each side of it
        let s = self.runs.set;
        let laws = s.noise == Noise::Fresh && s.a != 0.0 && !self.waiting;
        let v = law_jitter(s.eta, 2.0 * s.c * s.a.abs(), s.sigma);
        let mean = s.a - s.a.signum() * law_short(&s);
        let shown = laws && v.is_finite() && self.look.labels;
        for (k, y) in [mean, mean + v.sqrt(), mean - v.sqrt()].into_iter().enumerate() {
            let pts = pressed(&p, [([p.x[0], y], 1.0f32), ([p.x[1], y], 1.0)]);
            let line: Vec<(Vec2, f32)> = pts.into_iter().map(|(q, seen)| (q, if shown && y.is_finite() { seen } else { 0.0 })).collect();
            dashed_even(f, LAWS, &line, 160, if k == 0 { 1.4 } else { 1.0 }, TARGET.a(if k == 0 { 0.9 } else { 0.6 }));
        }
        let mut labels = vec![];
        if self.look.labels {
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(a) - 3.0), Align2::RIGHT_BOTTOM, format!("the slope $a = {}$", short(a, 2)), TARGET).key("a"));
            let r = &self.runs;
            if many && r.finished() && !self.waiting {
                if let Some(q) = r.stats.last() {
                    labels.push(
                        Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.1.y - 4.0), Align2::LEFT_BOTTOM, format!(r"pale: the mean of {} runs, at the end ${}$, and one standard deviation each side, ${}$", r.set.runs, num(q.p_mean, 3), n3(q.p_sd)), pale)
                            .key("cloud"),
                    );
                }
            }
            if shown {
                labels.push(
                    Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, format!(r"dashed, the laws at the flattest point: mean ${}$, standard deviation $\sqrt{{V}} = {}$", num(mean, 3), n3(v.sqrt())), TARGET)
                        .key("laws"),
                );
            }
        }
        let moving = self.ink.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
        self.ink.labels_moving |= moving;
    }

    fn lens_loss(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let range = self.range(R_LOSS, R_LOSS + 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let p = self.time_chart(f, lay, title, rect, r"the loss of all the points, $\tfrac12 c\,(w_1 w_2 - a)^2$ (logarithmic)", range, 4, true);
        let pair = self.runs.pair();
        let lg = |w: [f64; 2]| pair.loss(w).max(1e-300).log10();
        self.step_curve(f, &p, CHART_A, &self.runs.plain, lg, 1.8, DESCENT.a(if self.look.plain { 1.0 } else { 0.0 }));
        self.step_curve(f, &p, CHART_B, &self.runs.noisy, lg, 1.0, NOISY.a(if self.look.noisy { 0.8 } else { 0.0 }));
        self.flow_curve(f, &p, lg, 1.6, FLOW.a(if self.look.flow { 1.0 } else { 0.0 }));
        let cloud = self.look.cloud();
        let pale = NOISY.mix(pal::WHITE, 0.35);
        self.stat_curve(f, &p, CHART_C, |q| q.loss.max(1e-300).log10(), 2.2, pale.a(cloud));
        // the jitter's floor by the law, for fresh errors, at the flattest point
        let s = self.runs.set;
        let floor = if s.noise == Noise::Fresh { 0.5 * s.c * law_jitter(s.eta, 2.0 * s.c * s.a.abs(), s.sigma) } else { f64::NAN };
        let seen = floor.is_finite() && floor > 0.0 && !self.waiting;
        if seen {
            p.hline(f, CURVES, floor.log10(), 1.2, TARGET.a(0.7), true);
        } else {
            p.hline(f, CURVES, p.y[0], 1.0, Color::CLEAR, true);
        }
        let mut labels = Vec::new();
        if self.look.labels && seen {
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(floor.log10()) - 3.0), Align2::RIGHT_BOTTOM, format!(r"$\tfrac12 c\,\eta S\sigma^2/(2 - \eta S) = {}$ at $S = 2c|a|$", n3(floor)), TARGET).key("floor"));
        }
        if self.look.labels && self.runs.set.runs > 1 {
            labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.1.y - 4.0), Align2::LEFT_BOTTOM, format!("pale: the mean over {} runs", self.runs.set.runs), pale).key("cloud"));
        }
        let moving = self.ink.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
        self.ink.labels_moving |= moving;
    }

    fn lens_rate(&mut self, f: &mut Frame, lay: &Layout) {
        let batches = self.set.noise == Noise::Batches;
        let charts = Self::stacked(lay, if batches { 2 } else { 1 });
        let s = self.set;
        let data = Data::new(s.n, s.a, s.c, s.scatter);
        let sd = s.noise_sd(&data);
        let ready = self.rates.fits(&s);
        let law = |eta: f64, b: usize| match s.noise {
            Noise::Fresh => eta * s.c * s.c * s.sigma * s.sigma,
            Noise::Batches => eta * data.batch_noise(b),
        };
        // against the step
        let etas = rate_etas(&s);
        let (e_lo, e_hi) = (etas.first().copied().unwrap_or(ETA_LO), etas.last().copied().unwrap_or(1.0));
        let measured: Vec<(f64, Option<f64>)> = etas.iter().enumerate().map(|(i, e)| (*e, if ready { self.rates.by_eta.get(i).copied().flatten() } else { None })).collect();
        let y_of = |v: f64| v.max(1e-300).log10();
        let mut lo = y_of(law(e_lo, s.b));
        let mut hi = y_of(law(e_hi, s.b));
        for (_, m) in &measured {
            if let Some(m) = m.filter(|m| *m > 0.0) {
                lo = lo.min(y_of(m));
                hi = hi.max(y_of(m));
            }
        }
        if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
            (lo, hi) = (-4.0, 0.0);
        }
        let (lo, hi) = ((lo - 0.3).floor(), (hi + 0.3).ceil());
        if let Some(&(title, rect)) = charts.first() {
            let p = Plot::new(rect, [e_lo.log10(), e_hi.log10()], [lo, hi]);
            let what = if batches { format!("batches of {}", s.b) } else { format!(r"$\sigma = {}$", short(s.sigma, 2)) };
            f.text_px(title, format!(r"the slide's rate near the flattest point, against the step $\eta$ ({what})"), lay.text, pal::TEXT, Align2::LEFT_TOP);
            if !p.tiny() {
                if self.look.numbers {
                    self.ink.axes[4].log_x(f, &p, p.x, r"$\eta$", lay.small);
                    self.ink.axes[5].log_y(f, &p, p.y, "", lay.small);
                }
                let line: Vec<([f64; 2], f32)> = (0..=60)
                    .map(|i| {
                        let e = e_lo * (e_hi / e_lo).powf(i as f64 / 60.0);
                        ([e.log10(), y_of(law(e, s.b))], if sd > 0.0 { 1.0 } else { 0.0 })
                    })
                    .collect();
                dashed_even(f, LAWS, &pressed(&p, line), 300, 1.3, TARGET.a(0.8));
                for (e, m) in &measured {
                    let at = m.filter(|m| *m > 0.0).map_or(Vec2::NAN, |m| p.at(e.log10(), y_of(m)));
                    dot_in(f, D_RATE, at, p.rect, 7.0, NOISY);
                }
                // the step shown, and the longest that can rest at the flattest point
                let x = p.px_x(s.eta.log10());
                let inside = x >= p.rect.0.x && x <= p.rect.1.x;
                plot::line_of(f, MARKS, Vec2::new(x.max(p.rect.0.x).min(p.rect.1.x), p.rect.0.y), Vec2::new(x.max(p.rect.0.x).min(p.rect.1.x), p.rect.1.y), 1.0, DESCENT.a(if inside { 0.6 } else { 0.0 }));
                let rest = 1.0 / (s.c * s.a.abs().max(1e-9));
                let xr = p.px_x(rest.log10());
                let inside_r = xr >= p.rect.0.x && xr <= p.rect.1.x;
                plot::line_of(f, MARKS, Vec2::new(xr.max(p.rect.0.x).min(p.rect.1.x), p.rect.0.y), Vec2::new(xr.max(p.rect.0.x).min(p.rect.1.x), p.rect.1.y), 1.4, LIMIT.a(if inside_r { 0.8 } else { 0.0 }));
                let mut labels = Vec::new();
                if self.look.labels {
                    let law_words = match s.noise {
                        Noise::Fresh => r"dashed: $\eta c^2 \sigma^2$; dots: measured",
                        Noise::Batches => r"dashed: $\eta c^2 \sigma_B^2$; dots: measured",
                    };
                    labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, law_words, TARGET).key("law"));
                    if inside_r {
                        labels.push(Label::new(Vec2::new(xr - 4.0, p.rect.1.y - 4.0), Align2::RIGHT_BOTTOM, r"$\eta = 1/(c|a|)$", LIMIT).key("rest"));
                    }
                    if inside {
                        labels.push(Label::new(Vec2::new(x + 4.0, p.rect.1.y - 4.0), Align2::LEFT_BOTTOM, "this step", DESCENT).key("this"));
                    }
                    if !(ready && self.rates.done()) {
                        labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 24.0), Align2::LEFT_TOP, "measuring ...", pal::DIM).key("busy"));
                    }
                    if sd == 0.0 {
                        labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 24.0), Align2::LEFT_TOP, "no noise on the floor: no slide", pal::DIM).key("none"));
                    }
                }
                let moving = self.ink.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
                self.ink.labels_moving |= moving;
            }
        }
        // against the batch
        if let (true, Some(&(title, rect))) = (batches, charts.get(1)) {
            let bs = rate_batches(s.n);
            let b_hi = s.n.max(2) as f64;
            let mut lo = y_of(law(s.eta, s.n.saturating_sub(1).max(1)));
            let mut hi = y_of(law(s.eta, 1));
            for (i, _) in bs.iter().enumerate() {
                if let Some(m) = (if ready { self.rates.by_b.get(i).copied().flatten() } else { None }).filter(|m| *m > 0.0) {
                    lo = lo.min(y_of(m));
                    hi = hi.max(y_of(m));
                }
            }
            if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
                (lo, hi) = (-4.0, 0.0);
            }
            let p = Plot::new(rect, [0.0, b_hi.log10()], [(lo - 0.3).floor(), (hi + 0.3).ceil()]);
            f.text_px(title, format!(r"against the batch $B$ (of $N = {}$), at $\eta = {}$", s.n, short(s.eta, 3)), lay.text, pal::TEXT, Align2::LEFT_TOP);
            if !p.tiny() {
                if self.look.numbers {
                    self.ink.axes[6].log_x(f, &p, p.x, "$B$", lay.small);
                    self.ink.axes[7].log_y(f, &p, p.y, "", lay.small);
                }
                let line: Vec<([f64; 2], f32)> = (0..=80)
                    .map(|i| {
                        let b = (b_hi.powf(i as f64 / 80.0)).round().max(1.0) as usize;
                        ([(b as f64).log10(), y_of(law(s.eta, b))], if b < s.n { 1.0 } else { 0.0 })
                    })
                    .collect();
                dashed_even(f, CHART_A, &pressed(&p, line), 300, 1.3, TARGET.a(0.8));
                for i in 0..8 {
                    let at = bs.get(i).and_then(|b| (if ready { self.rates.by_b.get(i).copied().flatten() } else { None }).filter(|m| *m > 0.0).map(|m| p.at((*b as f64).log10(), y_of(m)))).unwrap_or(Vec2::NAN);
                    dot_in(f, D_RATE, at, p.rect, 7.0, NOISY);
                }
                let x = p.px_x((s.b as f64).log10());
                plot::line_of(f, MARKS, Vec2::new(x, p.rect.0.y), Vec2::new(x, p.rect.1.y), 1.0, DESCENT.a(0.6));
                let mut labels = Vec::new();
                if self.look.labels {
                    labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, r"dashed: $\eta\,(N - B)/(B(N - 1))$ times the mean of $(x\varepsilon)^2$; at $B = N$, 0", TARGET).key("law"));
                    labels.push(Label::new(Vec2::new(x + 4.0, p.rect.1.y - 4.0), Align2::LEFT_BOTTOM, "this batch", DESCENT).key("this"));
                }
                let moving = self.ink.labels[L_LOW].place(f, p.rect, lay.small, LEADERS, labels);
                self.ink.labels_moving |= moving;
            }
        } else {
            for _ in 0..8 {
                dot_in(f, D_RATE, AWAY, lay.lens, 1.0, Color::CLEAR);
            }
        }
    }
}

// ----- the panel ---------------------------------------------------------------------------------

const CTL_BATCHES: Control = ("a few points at a time", r"Each step of noisy descent takes the gradient of $B$ of the $N$ points, drawn afresh at every step without putting back.");
const CTL_FRESH: Control = ("a fresh error on the slope", r"Each step of noisy descent takes the gradient of the whole loss with the slope $a + \sigma\xi$, $\xi$ drawn afresh from the standard normal at every step: the cleanest case for the laws.");
const CTL_LIN: Control = ("even", "The charts' time axis, and the film's clock, even in time.");
const CTL_LOG: Control = ("logarithmic", "The charts' time axis, and the film's clock, even in the logarithm of time from the first step: each tenfold stretch takes the same room and the same time.");

impl ProdNoise {
    fn panel(&mut self, ui: &mut egui::Ui) {
        // (the controls first, then what to try, then what the scene measures; the reading
        // matter at the foot)
        ui::note(
            ui,
            r"The network of the scene on two weights, $y = w_1 w_2 x$, with one change: each step of noisy descent sees only a few of the points. Gradient flow and plain gradient descent with a short step head for one point of the floor of answers and stay by it; the noisy steps never stop, and slide along the floor towards where it is flattest.",
        );
        let mut s = self.set;
        ui::section(ui, "The noise");
        let mut kind = if s.noise == Noise::Batches { 0 } else { 1 };
        if bench::choice(ui, &[CTL_BATCHES, CTL_FRESH], &mut kind) {
            s.noise = if kind == 0 { Noise::Batches } else { Noise::Fresh };
        }
        if s.noise == Noise::Batches {
            ui::slider_int_log(ui, r"points $N$", &mut s.n, N_LO..=N_HI);
            let mut b = s.b.min(s.n);
            ui::slider_int(ui, r"batch $B$", &mut b, 1..=s.n.max(1));
            s.b = b;
            let mut scatter = s.scatter as f32;
            if ui::slider(ui, r"scatter about the line", &mut scatter, 0.0..=SCATTER_HI as f32) {
                s.scatter = scatter as f64;
            }
        } else {
            let mut sigma = s.sigma as f32;
            if ui::slider(ui, r"error $\sigma$", &mut sigma, 0.0..=SIGMA_HI as f32) {
                s.sigma = sigma as f64;
            }
        }
        ui::slider_int_log(ui, "noisy runs", &mut s.runs, 1..=RUNS_HI);
        ui.horizontal(|ui| {
            if ui.button(ui::label_text(ui, "new draws", 12.5, None, false)).clicked() {
                s.seed = s.seed.wrapping_add(1);
            }
            ui.label(ui::label_text(ui, &format!("draws number {}", s.seed), 12.0, Some(pal::DIM), false));
        });
        ui::section(ui, "The problem");
        let mut a = s.a as f32;
        if ui::slider(ui, "the slope $a$", &mut a, -A_MAX as f32..=A_MAX as f32) {
            s.a = a as f64;
        }
        let mut c = s.c as f32;
        if ui::slider_log(ui, "$c$, the mean of $x^2$", &mut c, C_LO as f32..=C_HI as f32) {
            s.c = c as f64;
        }
        ui::section(ui, "The start and the step");
        ui.horizontal(|ui| {
            for (k, name) in [r"start $w_1$", "$w_2$"].into_iter().enumerate() {
                ui.label(ui::label_text(ui, name, 12.5, Some(pal::DIM), false));
                ui.add(egui::DragValue::new(&mut s.start[k]).speed(0.01).max_decimals(4).range(-W..=W));
            }
        });
        let mut eta = s.eta as f32;
        if ui::slider_log(ui, r"step $\eta$", &mut eta, ETA_LO as f32..=ETA_HI as f32) {
            s.eta = eta as f64;
        }
        if s != self.set {
            self.hand(s);
        }
        ui::section(ui, "The film");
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
        let mut seconds = self.film_seconds as f32;
        if ui::slider_log(ui, "its length, seconds", &mut seconds, FILM_LO as f32..=FILM_HI as f32) {
            self.set_film_seconds(seconds as f64);
        }
        let mut clock = if self.clock == Clock::Linear { 0 } else { 1 };
        ui.horizontal(|ui| {
            ui.label(ui::label_text(ui, "time", 12.5, Some(pal::DIM), false));
            if bench::choice(ui, &[CTL_LIN, CTL_LOG], &mut clock) {
                self.set_clock(if clock == 0 { Clock::Linear } else { Clock::Log });
            }
        });
        ui::section(ui, "The lens");
        let mut lens = self.lens.index();
        let names: Vec<&str> = Lens::ALL.iter().map(|l| l.word()).collect();
        if ui::choice(ui, &names, &mut lens) {
            self.lens = Lens::ALL[lens];
        }
        if bench::fold(ui, "On the picture", false, if self.look == Look::FULL { "" } else { "some taken off" }) {
            bench::fade(ui, &mut self.look.levels_on, &mut self.look.levels, OPT_LEVELS);
            bench::option(ui, &mut self.look.floor, OPT_FLOOR);
            bench::option(ui, &mut self.look.limit, OPT_LIMIT);
            bench::option(ui, &mut self.look.kept, OPT_KEPT);
            bench::option(ui, &mut self.look.flow, OPT_FLOW);
            bench::option(ui, &mut self.look.plain, OPT_PLAIN);
            bench::option(ui, &mut self.look.noisy, OPT_NOISY);
            bench::fade(ui, &mut self.look.cloud_on, &mut self.look.cloud, OPT_CLOUD);
            bench::option(ui, &mut self.look.spread, OPT_SPREAD);
            bench::option(ui, &mut self.look.labels, OPT_LABELS);
            bench::option(ui, &mut self.look.numbers, OPT_NUMBERS);
            bench::option(ui, &mut self.look.data, OPT_DATA);
            bench::option(ui, &mut self.look.charts, OPT_CHARTS);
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
        self.readouts(ui);

        ui::section(ui, "What this is");
        ui::note(
            ui,
            r"Two weights in a row, $y = w_1 w_2 x$ ($w_2$ acts first: many texts number the layers the other way), fitted to points by least squares: the scene on two weights explains the floor of answers $w_1 w_2 = a$, the saddle, the flow and plain descent. Their loss is $\tfrac12 c\,(w_1 w_2 - a)^2$ plus what the weights cannot change. The flow keeps the imbalance $w_1^2 - w_2^2$; a step of plain descent multiplies it by $1 - \eta^2 c^2 r^2$, $r = w_1 w_2 - a$, which is 1 on the floor, where $r = 0$: once there, nothing changes.",
        );
        ui::note(
            ui,
            r"A noisy step is a step of plain descent on its own problem: a batch's points have their own least-squares slope $a_B$ and mean of $x^2$, $c_B$, and their loss is $\tfrac12 c_B (w_1 w_2 - a_B)^2$ plus a constant (for a fresh error, $a_B = a + \sigma\xi$ and $c_B = c$). So, exactly, every noisy step multiplies the imbalance by $1 - \eta^2 c_B^2 r_B^2$ with $r_B = w_1 w_2 - a_B$. On the floor of the whole loss $r = 0$, but $r_B = a - a_B$ is 0 for every batch only if every point lies on the line or $B = N$ (for a fresh error, only if $\sigma = 0$): at every step with $0 < |\eta c_B r_B| < \sqrt 2$ the factor is between $-1$ and 1, and the imbalance shrinks, for ever. On the floor a smaller imbalance is a flatter place, $S = c\sqrt{(w_1^2 - w_2^2)^2 + 4a^2}$: with short steps and some noise, a noisy run's imbalance approaches 0 without reaching it, and the run comes to jitter about a balanced point $|w_1| = |w_2|$, where $S = 2c|a|$ is least (for $a = 0$, it closes in on the origin).",
        );
        ui::note(
            ui,
            r"Over a short step the factor is about $e^{-\eta^2 c_B^2 r_B^2}$, so per unit of time ($1/\eta$ steps) the logarithm of the imbalance falls by about $\eta$ times the mean of $c_B^2 r_B^2$. Near the floor that is the noise, $c^2\sigma^2$ (for batches $c^2\sigma_B^2$, below), and the product's own jitter on top: the slide's rate is about $\eta c^2 \sigma^2$, and more. For fresh errors with $\eta S \le 0.2$ and $\eta c\sigma \le 0.1$ the rate measured near the flattest point is within 2 % of $\eta c^2\sigma^2 \cdot 2/(2 - \eta S)$; for larger $\eta c\sigma$ it runs above this, by 5 to 8 % at $\eta c\sigma = 0.2$ (the rate lens shows the rate against the step). So for short steps, half the step makes the slide take about twice the time and four times the steps, and the flow, the limit of ever shorter steps, does not slide at all. Near the floor the flow's product closes on $a$ by a factor $e$ in a time about $1/S$; the noisy runs' imbalance falls by $e$ in about $1/(\eta c^2\sigma^2)$.",
        );

        ui::section(ui, "The controls");
        bench::about(ui, &[CTL_BATCHES, CTL_FRESH]);
        ui::term(ui, "Points, batch, scatter:", r"$N$ points about the line of slope $a$ (the first $N$ of a fixed sample; more points add to those there are), scattered by the root mean square asked for, at right angles to the inputs, so that the least-squares slope stays exactly $a$. $B = N$ is plain descent; scatter 0 puts every point on the line.");
        ui::term(ui, "Noisy runs, new draws:", r"how many noisy runs are shown at once, each with batches (or errors) of its own; the first is drawn as a path, the others as a cloud of dots. New draws draws every batch and error afresh.");
        ui::term(ui, "The slope, $c$, the start, the step:", r"as in the scene on two weights: drag the green dot on the slope, the grey one at $\sqrt c$, the cyan start in the plane, or the yellow mark of $2/\eta$ on the sharpness chart.");
        bench::about(ui, &[CTL_LIN, CTL_LOG]);
        ui::term(ui, "The film:", r"plays every rule on one clock, step $k$ of both descents at time $t = k\eta$; its length sets how fast. It waits where the runs are not worked out yet.");
        bench::about(ui, &[OPT_LEVELS, OPT_FLOOR, OPT_LIMIT, OPT_KEPT, OPT_FLOW, OPT_PLAIN, OPT_NOISY, OPT_CLOUD, OPT_SPREAD, OPT_LABELS, OPT_NUMBERS, OPT_DATA, OPT_CHARTS]);
        ui::term(ui, "A bare picture:", "leaves the paths of the three rules and the noisy runs' points; \"everything\" brings the rest back.");
        ui::term(ui, "The page's address:", "holds every setting, the lens, the time axis, the film's length and what is switched on, a moment after any of them changes: copy it to come back to this very picture, or to send it to someone.");

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (NOISY, r"pale blue: noisy descent: the first run's path and point, the batch of this step and its slope, the other runs as dots; paler, their mean"),
                (DESCENT, "cyan: plain gradient descent, a dot at each step (drag the start)"),
                (FLOW, "white, dashed: gradient flow from the same start"),
                (TARGET, r"green: the slope $a$; dashed, what a law says"),
                (CURVATURE, r"orange: the floor $w_1 w_2 = a$, brighter where it is sharper, ringed where it is flattest"),
                (LIMIT, r"yellow: the stretch of floor where plain descent can rest, $S \le 2/\eta$, and the level $2/\eta$"),
                (KEPT, r"purple, dashed: the curve $w_1^2 - w_2^2 = \text{its value at the start}$, which the flow never leaves; faint, the noisy run's where it is now"),
                (pal::DIM, "grey: level lines of the loss; the arrows at the saddle point along the way out and the way in"),
            ],
        );

        ui::section(ui, "Words");
        ui::term(ui, "Plain descent, noisy descent:", r"steps $w \to w - \eta\nabla L$ down the loss of all the points; or down a batch's loss (or the loss with this step's error in the slope), drawn afresh at every step.");
        ui::term(ui, "Batch:", r"the $B$ points a noisy step sees, all different, every set of $B$ equally likely; $a_B$ their least-squares slope, $c_B$ their mean of $x^2$.");
        ui::term(ui, r"Noise $\sigma$:", r"for fresh errors, the spread of the slope's error. For batches the scene writes $\sigma_B$ for the like: at a point of the floor the mean over all batches of $c_B^2 r_B^2$ is $c^2\sigma_B^2 = (N - B)/(B(N - 1))$ times the mean of $(x\varepsilon)^2$, $\varepsilon$ a point's distance above the line; 0 for $B = N$.");
        ui::term(ui, "The floor, the saddle, sharpness $S$:", r"the minima $w_1 w_2 = a$; the origin; the largest second derivative of the loss of all the points.");
        ui::term(ui, "Imbalance:", r"$w_1^2 - w_2^2$: what the flow keeps, and on the floor what says how sharp it is there.");
        ui::term(ui, "Balanced:", r"$|w_1| = |w_2|$, imbalance 0: on the floor, its flattest points.");
        ui::term(ui, "The slide, its rate:", r"the noisy runs' way along the floor; the rate at which the logarithm of $|w_1^2 - w_2^2|$ falls per unit of time (measured by fitting a line to the mean of the logarithm over the runs).");
        ui::term(ui, "Jitter:", r"the noisy runs' wandering across the floor. For fresh errors near a point of the floor of sharpness $S$, the product's distance from $a$ is multiplied by about $1 - \eta S$ at each step and gets about $\eta S \sigma \xi$ added, so while that distance stays small beside $a$ its variance settles near $V = \eta S \sigma^2/(2 - \eta S)$ (the noise floor of SGD on a bowl), and at the flattest point its mean settles short of the slope by about $\eta c(\sigma^2 + V)/2$. Measured at the flattest point for $\eta S \le 0.2$ and $V \le a^2/10$: the variance 0 to 6 % below $V$, the shortfall within 2 % of its law.");
        ui::term(ui, "Thrown off:", r"a run whose weights pass $10^6$: a step too long for where it is.");

        ui::see_also(
            ui,
            &[
                ("prod1", r"two weights in a row, $y = w_1 w_2 x$: the flow and plain descent"),
                ("noisefloor", "the jitter of noisy steps on a bowl, and its floor"),
                ("noisescale", r"the step over the batch, $\eta/B$, and the noise scale"),
                ("eostoy", "a step too long for where it is, on the same kind of floor"),
            ],
        );
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let r = &self.runs;
        let s = &self.set;
        let pair = s.pair();
        ui::readout_colored(ui, r"$2/\eta$", short(2.0 / s.eta, 3), LIMIT);
        ui::readout_colored(ui, r"the flattest floor, $2c|a|$", short(2.0 * s.c * s.a.abs(), 3), CURVATURE);
        let sigma = match s.noise {
            Noise::Fresh => r"the noise $\sigma$",
            Noise::Batches => r"the noise $\sigma_B$",
        };
        ui::readout_colored(ui, sigma, format!("${}$", n3(r.sd)), NOISY);
        let law = if s.noise == Noise::Batches { r"the law's rate, $\eta c^2\sigma_B^2$" } else { r"the law's rate, $\eta c^2\sigma^2$" };
        ui::readout_colored(ui, law, format!("${}$", n3(law_rate(s, r.sd))), TARGET);
        if let Some(m) = r.measured_rate() {
            ui::readout_colored(ui, "the slide's rate, measured", format!("${}$", n3(m)), NOISY);
        }
        ui::readout(ui, "start", format!("${}$", tuple(&[s.start[0], s.start[1]], 3)));
        ui::readout_colored(ui, "its imbalance", format!("${}$", n3(imbalance2(s.start))), KEPT);
        if r.flow_end != [0.0, 0.0] || s.a == 0.0 {
            ui::readout_colored(ui, "the flow approaches", format!("${}$, $S = {}$", point(r.flow_end), num(pair.floor_sharpness(imbalance2(s.start)), 2)), FLOW);
        } else {
            ui::readout_colored(ui, "the flow approaches", "the saddle", FLOW);
        }
        match r.fate {
            Fate::Settles { at, steps } => ui::readout_colored(ui, &format!("plain descent, after {} steps", num_count(steps)), format!("${}$, $S = {}$", point(at), num(pair.floor_sharpness(imbalance2(at)), 2)), DESCENT),
            Fate::Saddle { .. } => ui::readout_colored(ui, "plain descent", "at the saddle", DESCENT),
            Fate::Hops { .. } => ui::readout_colored(ui, "plain descent", "hops for ever", DESCENT),
            Fate::Wanders { .. } => ui::readout_colored(ui, "plain descent", "still moving", DESCENT),
            Fate::Escapes { steps } => ui::readout_colored(ui, "plain descent", format!("thrown off at step {}", num_count(steps)), DESCENT),
        }
        if r.finished() {
            let w = r.noisy.get(r.steps).copied().unwrap_or([f64::NAN; 2]);
            match r.noisy_off {
                Some(k) => ui::readout_colored(ui, "the noisy run", format!("thrown off at step {}", num_count(k)), NOISY),
                None => {
                    ui::readout_colored(ui, &format!("the noisy run, after {} steps", num_count(r.steps)), format!("${}$", point(w)), NOISY);
                    ui::readout_colored(ui, "its imbalance then", format!("${}$", n3(imbalance2(w))), KEPT);
                    ui::readout_colored(ui, "the floor's sharpness at that imbalance", num(pair.floor_sharpness(imbalance2(w)), 2), CURVATURE);
                }
            }
            if s.runs > 1 {
                if let Some(q) = r.stats.last() {
                    ui::readout_colored(ui, "runs thrown off", format!("{} of {}", r.thrown(), s.runs), ALARM);
                    if q.left > 0 {
                        ui::readout_colored(ui, "their mean product then", format!("${}$ (sd ${}$)", num(q.p_mean, 3), n3(q.p_sd)), NOISY);
                        ui::readout_colored(ui, "their mean sharpness then", format!("${}$", num(q.sharp, 2)), NOISY);
                    }
                }
            }
        } else {
            ui::readout(ui, "the noisy runs", "being worked out");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget() -> crate::clock::Budget {
        crate::clock::Budget::new(1e9)
    }

    /// The runs of a setting, worked out to the end.
    fn worked(set: Setting) -> Runs {
        let mut r = Runs::new(set);
        r.work(&budget());
        assert!(r.finished());
        r
    }

    /// The scene as experiment `k`'s button leaves it, run at 60 frames a second until it
    /// has come to rest.
    fn run(k: usize) -> ProdNoise {
        let mut scene = ProdNoise::new();
        for _ in 0..30 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0, &budget());
        }
        scene.set_up(k);
        for _ in 0..60 * 60 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0, &budget());
            if scene.at_rest() {
                break;
            }
        }
        assert!(scene.at_rest(), "experiment {k} has not come to rest");
        let t = &TRIALS[k];
        assert!(scene.set == t.set.kept() && scene.lens == t.lens && scene.clock == t.clock && scene.film.ended() && scene.runs.finished());
        scene
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The half mean squared error of the line of slope w₁w₂ over some of the points.
    fn mse(data: &Data, set: &[usize], w: [f64; 2]) -> f64 {
        set.iter().map(|&i| (w[0] * w[1] * data.x[i] - data.y[i]).powi(2)).sum::<f64>() / (2.0 * set.len() as f64)
    }

    /// The step at which the runs' mean of ln|δ| first falls to ln(level), between two
    /// recorded steps on a straight line.
    fn crossing(r: &Runs, level: f64) -> Option<f64> {
        let goal = level.ln();
        (1..r.done).find_map(|j| {
            let (a, b) = (r.stats[j - 1].log_mean, r.stats[j].log_mean);
            (a > goal && b <= goal).then(|| {
                let (k0, k1) = (r.marks[j - 1] as f64, r.marks[j] as f64);
                k0 + (k1 - k0) * (a - goal) / (a - b)
            })
        })
    }

    /// `v` to three significant figures, rounded down or up (for the ends of a range).
    fn sig3(v: f64, up: bool) -> String {
        let scale = 10f64.powi(2 - v.abs().log10().floor() as i32);
        let r = if up { (v * scale).ceil() } else { (v * scale).floor() };
        num_sig(r / scale, 3)
    }

    // ----- the mathematics ------------------------------------------------------------------

    /// The data: the mean of x² is c and the least-squares slope through the origin is a;
    /// half the mean squared error is ½c(w₁w₂ − a)² plus a part the weights cannot change.
    /// And a batch's is ½c_B(w₁w₂ − a_B)² plus a part of its own: a noisy step is one step
    /// of `Pair::new(a_B, c_B)`, against the gradient of the batch's error by differences.
    #[test]
    fn a_noisy_step_is_a_step_down_the_batchs_own_loss() {
        for (n, a, c, scatter) in [(26, 1.0, 1.0, 1.0), (7, -1.3, 0.4, 0.5), (200, 0.0, 3.0, 2.0), (2, 0.7, 1.0, 1.0)] {
            let data = Data::new(n, a, c, scatter);
            let all: Vec<usize> = (0..n).collect();
            let mean_xx = data.xx.iter().sum::<f64>() / n as f64;
            let slope = data.xy.iter().sum::<f64>() / data.xx.iter().sum::<f64>();
            assert!(close(mean_xx, c, 1e-12) && close(slope, a, 1e-12), "{n}");
            let rest = mse(&data, &all, [0.0, 0.0]) - Pair::new(a, c).loss([0.0, 0.0]);
            for w in [[0.3, 0.2], [1.5, -0.4], [0.0, 2.0]] {
                assert!(close(mse(&data, &all, w), Pair::new(a, c).loss(w) + rest, 1e-12));
            }
            let b = (n / 3).max(1);
            let set = Setting { a, c, n, b, scatter, ..fresh(a, 0.1, 1.0, 1.0, 0.5, 1) };
            let set = Setting { noise: Noise::Batches, ..set };
            let stepper = Stepper::new(&set, &data);
            for k in 0..20 {
                let batch: Vec<usize> = members(&stepper.batch(0, k).unwrap_or([0; 4])).collect();
                assert_eq!(batch.len(), b);
                let q = stepper.problem(0, k);
                let base = mse(&data, &batch, [0.0, 0.0]) - q.loss([0.0, 0.0]);
                for w in [[0.3, 0.2], [1.5, -0.4], [-0.7, 2.0]] {
                    assert!(close(mse(&data, &batch, w), q.loss(w) + base, 1e-10), "{n} {k}");
                    let h = 1e-6;
                    let g = [
                        (mse(&data, &batch, [w[0] + h, w[1]]) - mse(&data, &batch, [w[0] - h, w[1]])) / (2.0 * h),
                        (mse(&data, &batch, [w[0], w[1] + h]) - mse(&data, &batch, [w[0], w[1] - h])) / (2.0 * h),
                    ];
                    let next = stepper.step(w, 0, k);
                    assert!(close(next[0], w[0] - 0.1 * g[0], 1e-8) && close(next[1], w[1] - 0.1 * g[1], 1e-8), "{n} {k} {w:?}");
                }
            }
        }
    }

    /// Every noisy step multiplies the imbalance by 1 − η²c_B²r_B², exactly (to rounding),
    /// for both kinds of noise; and at a step with |ηc_B r_B| < √2 it never grows.
    #[test]
    fn every_noisy_step_multiplies_the_imbalance_by_its_factor() {
        for set in [TRIALS[0].set, TRIALS[1].set, batches(-0.8, 0.3, 0.4, 2.1, 9, 2, 1.5, 1), fresh(0.0, 0.5, -1.0, 0.3, 1.5, 1)] {
            let data = Data::new(set.n, set.a, set.c, set.scatter);
            let stepper = Stepper::new(&set, &data);
            let mut w = set.start;
            let mut shrank = 0;
            for k in 0..3000 {
                let q = stepper.problem(0, k);
                let e = set.eta * q.scale * q.residual(w);
                let next = q.step(w, set.eta);
                let (before, after) = (imbalance2(w), imbalance2(next));
                assert!(close(after, (1.0 - e * e) * before, 1e-12 * (1.0 + w[0] * w[0] + w[1] * w[1])), "{k}: {before} {after}");
                if e.abs() < 2f64.sqrt() {
                    assert!(after.abs() <= before.abs() + 1e-13 * (1.0 + w[0] * w[0] + w[1] * w[1]));
                    shrank += (after.abs() < before.abs()) as usize;
                }
                w = next;
                if off(w) {
                    break;
                }
            }
            assert!(shrank > 100, "{shrank}");
        }
    }

    /// A batch is B different points, every set of B equally likely (drawn as itself, or
    /// as the points it leaves out when B > N/2): a chi-squared test over the 15 sets of
    /// 2 of 6 and the 15 of 4 of 6, 30 000 draws each. (Its 14 degrees of freedom exceed
    /// 36.1 one time in a thousand for fair draws.)
    #[test]
    fn a_batch_is_drawn_without_putting_back_every_set_equally_likely() {
        for b in [2usize, 4] {
            let set = Setting { noise: Noise::Batches, n: 6, b, ..TRIALS[0].set };
            let stepper = Stepper::new(&set, &Data::new(6, 1.0, 1.0, 1.0));
            let mut counts = std::collections::HashMap::new();
            for k in 0..30_000 {
                let batch = stepper.batch(3, k).unwrap_or([0; 4]);
                let points: Vec<usize> = members(&batch).collect();
                assert!(points.len() == b && points.iter().all(|i| *i < 6));
                *counts.entry(batch[0]).or_insert(0usize) += 1;
            }
            assert_eq!(counts.len(), 15);
            let chi2: f64 = counts.values().map(|c| (*c as f64 - 2000.0).powi(2) / 2000.0).sum();
            assert!(chi2 < 36.1, "{b}: {chi2}");
        }
        for (n, take) in [(1usize, 1usize), (200, 0), (200, 100), (256, 256), (300, 5)] {
            let s = choose(n, take, &mut Rng::new(3));
            assert_eq!(members(&s).count(), take.min(n.min(256)));
        }
    }

    /// The mean over every batch of B of (c_B r_B)² at a point of the floor is exactly
    /// (N − B)/(B(N − 1)) times the mean of (xε)²: every batch of 7 points enumerated.
    #[test]
    fn the_batch_noise_is_that_of_a_mean_drawn_without_putting_back() {
        let data = Data::new(7, 1.2, 0.8, 0.9);
        let w = [2.0, 0.6];
        assert!(close(w[0] * w[1], 1.2, 1e-15));
        for b in 1..=7usize {
            let (mut sum, mut count) = (0.0, 0usize);
            for mask in 0u32..128 {
                if mask.count_ones() as usize != b {
                    continue;
                }
                let pts: Vec<usize> = (0..7).filter(|i| mask >> i & 1 == 1).collect();
                let cb = pts.iter().map(|&i| data.xx[i]).sum::<f64>() / b as f64;
                let ab = pts.iter().map(|&i| data.xy[i]).sum::<f64>() / pts.iter().map(|&i| data.xx[i]).sum::<f64>();
                sum += (cb * (w[0] * w[1] - ab)).powi(2);
                count += 1;
            }
            assert!(close(sum / count as f64, data.batch_noise(b), 1e-12), "{b}");
            // with any scatter, some batch errs, unless it is all the points
            assert!(b == 7 || sum > 0.0, "{b}");
        }
        assert_eq!(data.batch_noise(7), 0.0);
        // the noise as one number: c σ_B = the root of it
        let set = Setting { noise: Noise::Batches, n: 7, b: 2, a: 1.2, c: 0.8, scatter: 0.9, ..TRIALS[0].set };
        assert!(close((set.c * set.noise_sd(&data)).powi(2), data.batch_noise(2), 1e-12));
    }

    /// An imbalance of 0 stays 0 exactly under every rule (and from w₁ = −w₂ too), with
    /// either noise; the flow keeps it to rounding.
    #[test]
    fn imbalance_zero_stays_zero_under_every_rule() {
        for start in [[0.3, 0.3], [1.7, 1.7], [0.8, -0.8], [-0.2, 0.2]] {
            for set in [fresh(1.0, 0.1, start[0], start[1], 0.8, 3), batches(-0.6, 0.2, start[0], start[1], 26, 3, 1.0, 3)] {
                let r = worked(set);
                let on = |w: &[f64; 2]| off(*w) || w[0] == w[1] || w[0] == -w[1];
                assert!(r.noisy.iter().all(on) && r.plain.iter().all(on) && r.cloud.iter().all(on), "{start:?}");
                assert!(r.noisy.iter().chain(&r.plain).chain(&r.cloud).all(|w| off(*w) || imbalance2(*w) == 0.0));
                assert!(r.flow.iter().all(|w| imbalance2(*w).abs() < 1e-12));
            }
        }
    }

    /// The slide's rate near the flattest point as the rate lens measures it (`rate_at`),
    /// over `seeds` sets of draws, as a share of η times the noise those very draws hold
    /// (the mean of (c_B(a − a_B))², whose mean over all draws is c²σ²): an estimate of the
    /// rate over ηc²σ² that is not moved by how large this sample of errors happens to be.
    /// None if a run is thrown off.
    fn rate_share(set: &Setting, seeds: u32) -> Option<f64> {
        let data = Data::new(set.n, set.a, set.c, set.scatter);
        let (mut sum, mut noise) = (0.0, 0.0);
        for seed in 0..seeds {
            let (s, z, _) = rate_sums(&Setting { seed, ..*set }, &data, set.eta, set.b)?;
            (sum, noise) = (sum + s, noise + z);
        }
        Some(sum / (set.eta * set.eta * noise))
    }

    /// Fresh-error settings at the flattest point with ηS and ηcσ as listed, for slopes and
    /// c across the controls' ranges, wherever the step and σ that makes are in theirs (an
    /// ηS of 0 stands for the shortest step there is).
    fn spread(etas: &[f64], ecs: &[f64]) -> Vec<Setting> {
        let mut out = Vec::new();
        for &(a, c) in &[(1.0, 1.0), (-1.0, 1.0), (2.0, 1.0), (0.5, 4.0), (2.0, 4.0), (-2.0, 0.25), (0.25, 1.0), (0.05, 1.0), (-0.05, 4.0), (0.05, 0.25), (0.0, 1.0)] {
            let s = 2.0 * c * f64::abs(a);
            for &es in etas {
                let eta = if es > 0.0 { es / s } else { ETA_LO };
                if !(ETA_LO..=ETA_HI).contains(&eta) {
                    continue;
                }
                for &e in ecs {
                    let sigma = e / (eta * c);
                    if sigma <= SIGMA_HI * (1.0 + 1e-12) {
                        out.push(Setting { c, ..fresh(a, eta, 1.0, 1.0, sigma, 1) });
                    }
                }
            }
        }
        out
    }

    /// For fresh errors with ηS ≤ 0.2 and ηcσ ≤ 0.1 at the flattest point, the slide's rate
    /// measured there is within 2 % of ηc²σ²·2/(2 − ηS) (the noise's σ² and the jitter's
    /// variance ηSσ²/(2 − ηS) added), so 1.00 to 1.13 times ηc²σ²; at ηcσ = 0.2 it is 5 to
    /// 8 % above the former. 16 sets of the lens's draws (128 runs of 3 000 steps) at each
    /// of the settings `spread` makes: slopes from −2 to 2 (0 too), c from 0.25 to 4, ηS
    /// from the shortest step to 0.2, ηcσ from 0.003 to 0.1.
    #[test]
    #[ignore = "about two seconds: 16 sets of draws at each of about 100 settings"]
    fn the_slides_rate_for_short_steps_is_eta_c2_sigma2_and_the_jitters_share() {
        let (mut lo, mut hi, mut off_most) = (f64::INFINITY, 0.0f64, 0.0f64);
        let inside = spread(&[0.2, 0.05, 0.01, 0.002, 0.0], &[0.1, 0.03, 0.003]);
        for set in &inside {
            let es = 2.0 * set.c * set.a.abs() * set.eta;
            let share = rate_share(set, 16).unwrap_or(f64::NAN);
            let to_law = share / (2.0 / (2.0 - es));
            assert!((0.98..=1.02).contains(&to_law), "{set:?}: {to_law}");
            assert!((1.0..=1.13).contains(&share), "{set:?}: {share}");
            (lo, hi, off_most) = (lo.min(share), hi.max(share), off_most.max((to_law - 1.0).abs()));
        }
        assert!(inside.len() >= 80 && lo < 1.002 && hi > 1.12 && off_most > 0.01, "{} {lo} {hi} {off_most}", inside.len());
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for set in &spread(&[0.2, 0.05, 0.01, 0.002], &[0.2]) {
            let es = 2.0 * set.c * set.a.abs() * set.eta;
            let to_law = rate_share(set, 16).unwrap_or(f64::NAN) / (2.0 / (2.0 - es));
            assert!((1.05..=1.08).contains(&to_law), "{set:?}: {to_law}");
            (lo, hi) = (lo.min(to_law), hi.max(to_law));
        }
        assert!(lo < 1.06 && hi > 1.07, "{lo} {hi}");
    }

    /// The step's own measure of the slide is what a run's imbalance does: the factors'
    /// logarithms add up.
    #[test]
    fn a_runs_imbalance_is_its_starts_times_its_factors() {
        let set = fresh(1.0, 0.1, 1.2, 0.9, 0.5, 1);
        let r = worked(set);
        let stepper = Stepper::new(&set, &Data::new(26, 1.0, 1.0, 1.0));
        let mut log = imbalance2(set.start).abs().ln();
        for k in 0..r.steps {
            let q = stepper.problem(0, k);
            log += (1.0 - (set.eta * q.scale * q.residual(r.noisy[k])).powi(2)).abs().ln();
        }
        assert!(close(log, imbalance2(r.noisy[r.steps]).abs().ln(), 1e-6));
    }

    /// At the flattest point, for fresh errors with ηS ≤ 0.2 and V ≤ a²/10, the product's
    /// variance is 0 to 6 % below V = ηSσ²/(2 − ηS), and its mean short of a by within 2 % of
    /// ηc(σ² + V)/2. 200 runs from the balanced point, each given 10 times the time the
    /// jitter takes to settle (1/(ηS) steps) and then measured over 40 such times (at least
    /// 4 000 steps); slopes of both signs, c from 0.25 to 4, ηS from 0.0005 to 0.2 and V/a²
    /// from 0.001 to 0.1 (the setting of "short of the slope" among them). The shortfall is
    /// a few thousandths and the jitter's spread far more, so each run's distance from a is
    /// measured less that of the linear recursion u → (1 − ηS)u + ηSσξ driven by the same
    /// draws, whose mean is 0 and whose variance after k steps is V(1 − (1 − ηS)^{2k}), both
    /// exactly: what is left is what the laws are about, and is measured to a few tenths of
    /// a per cent. (Beyond V ≤ a²/10 the variance falls further below V: under a fifth of
    /// it at V = 2a².)
    #[test]
    #[ignore = "about a second: 200 runs of up to 100 000 steps at each of 14 settings"]
    fn the_jitter_and_the_shortfall_follow_their_laws() {
        let measure = |a: f64, c: f64, es: f64, va: f64| {
            let s = 2.0 * c * f64::abs(a);
            let eta = es / s;
            let v = va * a * a;
            let sigma = (v * (2.0 - es) / es).sqrt();
            assert!((ETA_LO..=ETA_HI).contains(&eta) && sigma <= SIGMA_HI && close(law_jitter(eta, s, sigma), v, 1e-12));
            let set = Setting { c, ..fresh(a, eta, 1.0, 1.0, sigma, 1) };
            let stepper = Stepper::new(&set, &Data::new(set.n, a, c, set.scatter));
            let phi = 1.0 - es;
            let relax = (1.0 / es).ceil() as usize;
            let (from, steps) = (10 * relax, 10 * relax + (40 * relax).max(4000));
            let (mut gap, mut sq, mut known, mut n) = (0.0, 0.0, 0.0, 0.0);
            for run in 0..200 {
                let (mut w, mut u, mut uu) = (balanced(a), 0.0, 0.0);
                for k in 0..steps {
                    let q = stepper.problem(run, k);
                    let xi = (q.target - a) / sigma;
                    w = q.step(w, eta);
                    u = phi * u + es * sigma * xi;
                    uu = phi * phi * uu + (es * sigma).powi(2);
                    if k >= from {
                        let x = w[0] * w[1] - a;
                        (gap, sq, known, n) = (gap + x - u, sq + x * x - u * u, known + uu, n + 1.0);
                    }
                }
            }
            let mean = gap / n;
            let var = sq / n + known / n - mean * mean;
            (var / v, -mean * a.signum() / law_short(&set))
        };
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for (a, c, es, va) in [(0.05, 1.0, 0.0005, 0.1), (0.05, 1.0, 0.002, 0.1), (0.25, 1.0, 0.01, 0.1), (-0.5, 1.0, 0.05, 0.1), (1.0, 1.0, 0.2, 0.1), (-2.0, 0.25, 0.2, 0.1), (1.0, 1.0, 0.1, 0.05 / 0.95), (2.0, 4.0, 0.08, 0.03), (1.0, 2.0, 0.1, 0.003), (0.5, 0.25, 0.01, 0.01), (2.0, 1.0, 0.2, 0.001), (-1.0, 4.0, 0.04, 0.03)] {
            let (var, short) = measure(a, c, es, va);
            assert!((0.94..=1.001).contains(&var), "{a} {c} {es} {va}: {var}");
            assert!((0.98..=1.02).contains(&short), "{a} {c} {es} {va}: {short}");
            (lo, hi) = (lo.min(var), hi.max(var));
        }
        assert!(lo < 0.955 && hi > 0.995, "{lo} {hi}");
        // beyond, the law is not kept
        assert!(measure(0.05, 1.0, 0.01, 0.5).0 < 0.8 && measure(0.05, 1.0, 0.01, 2.0).0 < 0.2);
        assert_eq!(law_jitter(1.0, 2.0, 1.0), f64::INFINITY);
    }

    /// With a = 0 the floor is the two axes and its flattest point the origin: a noisy run
    /// comes down onto an axis and slides in towards the origin.
    #[test]
    fn with_no_slope_the_noisy_runs_slide_into_the_origin() {
        let set = fresh(0.0, 0.1, 2.0, 0.5, 0.5, 1);
        let stepper = Stepper::new(&set, &Data::new(26, 0.0, 1.0, 1.0));
        let mut w = set.start;
        let mut sizes = vec![w[0].hypot(w[1])];
        for k in 0..10_000 {
            w = stepper.step(w, 0, k);
            if k % 2000 == 1999 {
                sizes.push(w[0].hypot(w[1]));
            }
            // (first down onto the w₁ axis, and along it)
            if k == 300 {
                assert!(w[1].abs() < 0.1 * w[0].abs(), "{w:?}");
            }
        }
        assert!(sizes.windows(2).all(|s| s[1] < s[0]) && w[0].hypot(w[1]) < 1e-3, "{sizes:?}");
        assert!(balanced(0.0) == [0.0, 0.0] && Pair::new(0.0, 1.0).floor_sharpness(0.0) == 0.0);
    }

    /// Near the floor the flow's product closes on a by a factor e in a time 1/S, S the
    /// sharpness of the floor where the flow ends: under the flow d(w₁w₂)/dt =
    /// −c(w₁w₂ − a)(w₁² + w₂²), and c(w₁² + w₂²) is S there. Measured from the closed form
    /// over a time 1/S, once the product is within 10⁻³ of a (as a share of a), from large
    /// starts and small, for slopes of both signs.
    #[test]
    fn near_the_floor_the_flows_product_closes_on_a_in_a_time_one_over_s() {
        for (a, c, start) in [(1.0, 1.0, LOPSIDED), (1.0, 1.0, [0.3, 0.2]), (-0.7, 2.5, [1.2, -0.1]), (2.0, 0.25, [0.01, 0.005]), (0.5, 4.0, [-1.0, -2.0]), (1.0, 1.0, [1e-4, 5e-5])] {
            let p = Pair::new(a, c);
            let s = p.floor_sharpness(imbalance2(start));
            let gap = |t: f64| {
                let w = p.flow(start, t);
                (w[0] * w[1] - a).abs().ln()
            };
            let t0 = (0..100_000).map(|i| 0.01 * i as f64).find(|t| gap(*t) < (1e-3 * a.abs()).ln()).expect("near the floor");
            let folds = gap(t0) - gap(t0 + 1.0 / s);
            assert!(close(folds, 1.0, 2e-3), "{a} {c} {start:?}: {folds}");
        }
    }

    /// The curves drawn are what they are said to be: the floor and the level lines have
    /// their products; the curve through a point keeps its imbalance, passes through it,
    /// and moves smoothly as its imbalance passes through 0; the ends of the stretch have
    /// sharpness 2/η.
    #[test]
    fn the_curves_are_where_they_are_said_to_be() {
        for q in [1.0, -0.7, 2.0, 1e-3, 0.0] {
            for dir in 0..4 {
                let pts = quarter(q, dir, 50);
                assert!(pts.len() == 50 && pts.iter().all(|w| close(w[0] * w[1], q, 1e-12)));
            }
        }
        for w in [[0.3, 0.2], [2.5, 0.004], [-1.0, 0.5], [0.4, -0.4], [0.0, 1.0], [1.0, 1.0], [-0.3, -0.9]] {
            let d = imbalance2(w);
            let pts = kept_curve(w, 150);
            assert!(pts.iter().all(|p| close(imbalance2(*p), d, 1e-9 * (1.0 + p[0] * p[0] + p[1] * p[1]))), "{w:?}");
            let near = pts.windows(2).map(|s| {
                let (a, b) = (s[0], s[1]);
                let t = (((w[0] - a[0]) * (b[0] - a[0]) + (w[1] - a[1]) * (b[1] - a[1])) / ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).max(1e-300)).max(0.0).min(1.0);
                (a[0] + t * (b[0] - a[0]) - w[0]).hypot(a[1] + t * (b[1] - a[1]) - w[1])
            });
            assert!(near.fold(f64::INFINITY, f64::min) < 0.02, "{w:?}");
            assert!(pts.iter().any(|p| p[0].abs() > W || p[1].abs() > W));
        }
        // across w₁ = w₂, where the imbalance changes sign, the half through the point moves
        // a little (the far half changes quadrant: the picture glides it there)
        let (a, b) = (kept_curve([1.0, 0.999], 150), kept_curve([0.999, 1.0], 150));
        assert!(a.iter().zip(&b).filter(|(p, _)| p[0] > 0.0 && p[1] > 0.0 && p[0].hypot(p[1]) > 0.05).all(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]) < 0.1));
        for (a, c, eta) in [(1.0, 1.0, 0.3), (-0.5, 2.0, 0.1), (0.0, 1.0, 0.5), (1.0, 1.0, 1.2)] {
            let ends = stretch_ends(a, c, eta);
            let p = Pair::new(a, c);
            assert_eq!(ends.len(), if 2.0 / eta >= p.floor_sharpness(0.0) { 4 } else { 0 });
            for w in ends {
                assert!(close(w[0] * w[1], a, 1e-12) && close(p.sharpness(w), 2.0 / eta, 1e-9), "{a} {eta} {w:?}");
            }
        }
        assert!(fixed_mark(0) && fixed_mark(399) && marks_for(2400).iter().filter(|k| fixed_mark(**k)).count() + 1 >= marks_for(2400).len());
    }

    // ----- the experiments --------------------------------------------------------------------

    #[test]
    fn three_rules_one_lopsided_start_does_what_its_caption_says() {
        let s = run(0);
        let r = &s.runs;
        let p = r.pair();
        assert!(close(imbalance2(r.set.start), 6.25, 1e-4) && r.set.noise == Noise::Batches && (r.set.n, r.set.b) == (26, 4));
        assert_eq!(num(r.arrival(), 2), "1.06");
        assert!((0..=10).any(|k| (r.plain[k][0] * r.plain[k][1] - 1.0).abs() < 0.01));
        assert_eq!((point(r.flow_end), num(p.floor_sharpness(imbalance2(r.set.start)), 2)), (point([2.53, 0.40]), "6.56".to_string()));
        let Fate::Settles { at, steps } = r.fate else { panic!("{:?}", r.fate) };
        assert_eq!((steps, num(imbalance2(at), 2), num(p.floor_sharpness(imbalance2(at)), 2)), (24, "6.18".to_string(), "6.49".to_string()));
        assert!(r.plain[steps..].iter().all(|w| (imbalance2(*w) - imbalance2(at)).abs() < 1e-9));
        // the noisy run shrinks its imbalance at every step
        assert!(r.noisy.windows(2).all(|w| imbalance2(w[1]).abs() < imbalance2(w[0]).abs()));
        let end = r.noisy[r.steps];
        assert_eq!((r.steps, num(r.steps as f64 * r.set.eta, 0), num_sig(imbalance2(end), 2), num(p.floor_sharpness(imbalance2(end)), 2)), (2574, "257".to_string(), "0.0044".to_string(), "2.00".to_string()));
        let m = r.measured_rate().unwrap_or(0.0);
        let law = law_rate(&r.set, r.sd);
        assert_eq!([num(1.0 / m, 0), num_sig(m, 3), num(m / law, 2), num_sig(law, 3)], ["36", "0.0278", "1.19", "0.0233"]);
        assert!(TRIALS[0].caption.contains("2 574 steps") && TRIALS[0].caption.contains("0.0278: 1.19 times"));
        // near the floor the flow's product closes on a by e every 1/S
        let s_end = p.floor_sharpness(imbalance2(r.set.start));
        let gap = |t: f64| {
            let w = p.flow(r.set.start, t);
            (w[0] * w[1] - 1.0).abs().ln()
        };
        assert!(close(gap(1.5) - gap(1.5 + 1.0 / s_end), 1.0, 1e-3) && num(1.0 / s_end, 2) == "0.15");
        assert!(TRIALS[0].caption.contains("every $1/S = 0.15$ units"));
    }

    #[test]
    fn the_slide_is_a_straight_line_does_what_its_caption_says() {
        let s = run(1);
        let r = &s.runs;
        assert_eq!((r.set.runs, num(r.arrival(), 2), num(r.horizon, 0)), (50, "1.06".to_string(), "240".to_string()));
        let m = r.measured_rate().unwrap_or(0.0);
        assert_eq!([num_sig(m, 3), num(m / 0.025, 2)], ["0.0281", "1.12"]);
        // straight: the fitted line misses the mean of the logarithm by little
        let pts: Vec<(f64, f64)> = r.marks.iter().zip(&r.stats).map(|(k, q)| (*k as f64 * r.set.eta, q.log_mean)).filter(|(t, _)| *t >= r.arrival()).collect();
        let worst = pts.iter().map(|(t, v)| (v - (pts[0].1 - m * (t - pts[0].0))).abs()).fold(0.0, f64::max);
        assert!(worst < 0.5, "{worst}");
        let early: Vec<(f64, f64)> = pts.iter().copied().filter(|(t, _)| *t <= 20.0).collect();
        let e = -slope(&early).unwrap_or(0.0);
        assert_eq!([num_sig(e, 3), num(e / 0.025, 2)], ["0.0335", "1.34"]);
        let near = rate_at(&r.set, &r.data, 0.1, 4).unwrap_or(0.0);
        assert_eq!([num_sig(near, 3), num_sig(0.025 * 2.0 / (2.0 - 0.1 * 2.0), 3)], ["0.0275", "0.0278"]);
    }

    #[test]
    fn half_the_step_does_what_its_caption_says() {
        let s = run(2);
        let r = &s.runs;
        let other = worked(TRIALS[1].set);
        let m = r.measured_rate().unwrap_or(0.0);
        assert_eq!([num_sig(law_rate(&r.set, r.sd), 3), num_sig(m, 3), num_sig(other.measured_rate().unwrap_or(0.0), 3)], ["0.0125", "0.0133", "0.0281"]);
        let (half, full) = (crossing(r, 0.1).unwrap_or(0.0), crossing(&other, 0.1).unwrap_or(0.0));
        assert_eq!([num(half * 0.05, 0), num(half, 0), num(full * 0.1, 0), num(full, 0)], ["308", "6155", "143", "1431"]);
        assert_eq!([num((half * 0.05) / (full * 0.1), 2), num(half / full, 2)], ["2.15", "4.30"]);
        // the flow keeps its imbalance
        assert!(r.flow.iter().all(|w| close(imbalance2(*w), 6.25, 1e-3)));
    }

    #[test]
    fn points_exactly_on_a_line_does_what_its_caption_says() {
        let s = run(3);
        let r = &s.runs;
        assert_eq!((r.set.scatter, r.sd, r.set.runs, r.steps), (0.0, 0.0, 20, 400));
        // every batch's slope is a, to rounding
        for k in 0..200 {
            assert!(close(r.stepper.problem(5, k).target, 1.0, 1e-12));
        }
        let p = r.pair();
        let (mut lo, mut hi, mut last) = (f64::INFINITY, 0.0f64, 0);
        for run in 0..r.set.runs {
            let mut w = r.set.start;
            for k in 0..r.steps {
                let next = r.stepper.step(w, run, k);
                if imbalance2(next) != imbalance2(w) {
                    last = last.max(k + 1);
                }
                w = next;
            }
            lo = lo.min(imbalance2(w));
            hi = hi.max(imbalance2(w));
        }
        assert_eq!(last, 46);
        assert_eq!([num(lo, 2), num(hi, 2), num(p.floor_sharpness(lo), 2), num(p.floor_sharpness(hi), 2)], ["6.00", "6.20", "6.33", "6.52"]);
        assert!(matches!(r.fate, Fate::Settles { at, .. } if num(imbalance2(at), 2) == "6.18"));
    }

    #[test]
    fn larger_batches_does_what_its_caption_says() {
        let s = run(4);
        let r = &s.runs;
        assert_eq!((r.set.n, r.set.b, r.set.runs, r.steps), (64, 16, 20, 12965));
        assert_eq!([num_sig(r.sd, 3), num_sig(law_rate(&r.set, r.sd), 3), num_sig(r.measured_rate().unwrap_or(0.0), 3)], ["0.215", "0.00463", "0.00531"]);
        // the lens's own measurements, against the batch
        assert!(s.rates.fits(&s.set) && s.rates.done());
        let at = |b: usize| s.rates.batches.iter().position(|x| *x == b).and_then(|i| s.rates.by_b[i]).unwrap_or(f64::NAN);
        let ratio = |b: usize| at(b) / (0.1 * r.data.batch_noise(b));
        assert_eq!([num_sig(at(1), 3), num_sig(at(4), 3), num_sig(at(16), 3)], ["0.141", "0.0267", "0.00512"]);
        assert_eq!([num(ratio(1), 2), num(ratio(4), 2), num(ratio(16), 2)], ["1.45", "1.16", "1.11"]);
        assert_eq!(at(64), 0.0);
        // the law against η/B, for B small beside N
        assert!(close(r.data.batch_noise(1) * 1.0 / r.data.z2, 1.0, 1e-12) && r.data.batch_noise(4) / (r.data.z2 / 4.0) > 0.95);
    }

    #[test]
    fn a_cloud_of_200_runs_does_what_its_caption_says() {
        let s = run(5);
        let r = &s.runs;
        let p = r.pair();
        assert_eq!((r.set.runs, r.thrown()), (200, 0));
        let mut words = Vec::new();
        for step in [240usize, 2400] {
            let j = r.marks.iter().position(|k| *k == step).expect("a recorded step");
            let q = r.stats[j];
            let mut d: Vec<f64> = r.cloud[j * 200..(j + 1) * 200].iter().map(|w| imbalance2(*w)).collect();
            d.sort_by(|a, b| a.total_cmp(b));
            let sharp = p.floor_sharpness(q.log_mean.exp());
            // the middle 160, between the 21st and the 180th; their ends rounded outwards
            words.push(vec![sig3(d[20], false), sig3(d[179], true), n3(q.p_sd), n3(law_jitter(0.1, sharp, 0.5).sqrt()), num(sharp, 2)]);
        }
        assert_eq!(words[0], ["2.56", "3.07", "0.226", "0.228", "3.44"]);
        assert_eq!(words[1], ["0.00495", "0.00875", "0.165", "0.167", "2.00"]);
        assert!(TRIALS[5].caption.contains("between 2.56 and 3.07") && TRIALS[5].caption.contains("between 0.00495 and 0.00875"));
    }

    #[test]
    fn short_of_the_slope_does_what_its_caption_says() {
        let s = run(6);
        let r = &s.runs;
        assert!(r.noisy.iter().chain(&r.cloud).all(|w| w[0] == w[1]));
        let half: Vec<&Stat> = r.marks.iter().zip(&r.stats).filter(|(k, _)| **k >= r.steps / 2).map(|(_, q)| q).collect();
        let n = half.len() as f64;
        let mean = half.iter().map(|q| q.p_mean).sum::<f64>() / n;
        let var = half.iter().map(|q| q.p_sd * q.p_sd).sum::<f64>() / n;
        assert_eq!([n3(var), n3(law_jitter(0.05, 2.0, 1.0)), num(mean, 3), n3(1.0 - mean), n3(law_short(&r.set)), n3(0.05 * 0.5)], ["0.0515", "0.0526", "0.974", "0.0263", "0.0263", "0.0250"]);
    }

    #[test]
    fn imbalance_zero_does_what_its_caption_says() {
        let s = run(7);
        let r = &s.runs;
        assert_eq!(r.fate, Fate::Saddle { steps: 239 });
        assert_eq!(r.flow_end, [0.0, 0.0]);
        assert!(r.noisy.iter().chain(&r.cloud).all(|w| w[0] == -w[1]));
        let last = &r.cloud[(r.done - 1) * r.set.runs..r.done * r.set.runs];
        assert!(r.steps == 2400 && last.len() == 50 && last.iter().all(|w| w[0].abs() < 1e-100));
    }

    #[test]
    fn a_long_noisy_step_does_what_its_caption_says() {
        let s = run(8);
        let r = &s.runs;
        let Fate::Settles { at, .. } = r.fate else { panic!("{:?}", r.fate) };
        assert_eq!((point(at), short(2.0 / 0.6, 2), n3(law_jitter(0.6, 2.0, 0.5))), (point([1.0, 1.0]), "3.33".to_string(), "0.375".to_string()));
        assert_eq!((r.steps, r.thrown()), (400, 13));
        // how many take a step that makes the imbalance grow; and the ladder of steps
        let count = |eta: f64| {
            let set = Setting { eta, ..r.set };
            let stepper = Stepper::new(&set, &r.data);
            let (mut thrown, mut grew) = (0, 0);
            for run in 0..200 {
                let mut w = set.start;
                let mut g = false;
                for k in 0..400 {
                    let q = stepper.problem(run, k);
                    g |= (eta * q.scale * q.residual(w)).abs() > 2f64.sqrt();
                    w = q.step(w, eta);
                    if off(w) {
                        thrown += 1;
                        break;
                    }
                }
                grew += g as usize;
            }
            (thrown, grew)
        };
        assert_eq!(count(0.6), (13, 131));
        // the ladder: 0.01 to 1.20; none thrown off at each step up to 0.53, some at each
        // longer one; plain descent settles at each step up to 0.99 and at none longer
        let ladder: Vec<f64> = (1..=120).map(|i| 0.01 * i as f64).collect();
        let thrown: Vec<usize> = ladder.iter().map(|e| count(*e).0).collect();
        assert!(num(ladder[52], 2) == "0.53" && thrown[..53].iter().all(|t| *t == 0) && thrown[53..].iter().all(|t| *t > 0), "{thrown:?}");
        let p = r.pair();
        let settles: Vec<bool> = ladder.iter().map(|e| matches!(p.fate(r.set.start, *e, MOST), Fate::Settles { .. })).collect();
        assert!(num(ladder[98], 2) == "0.99" && settles[..99].iter().all(|s| *s) && settles[99..].iter().all(|s| !*s), "{settles:?}");
        assert!(TRIALS[8].caption.contains("from 0.01 to 1.20, 0.01 apart") && TRIALS[8].caption.contains("up to 0.53"));
    }

    // ----- the scene --------------------------------------------------------------------------

    /// The opening is the first experiment; each experiment sets every setting it depends
    /// on, whatever was done before.
    #[test]
    fn the_scene_opens_on_the_first_experiment_and_each_sets_everything() {
        let scene = ProdNoise::new();
        let t = &TRIALS[OPENING];
        assert!(scene.set == t.set.kept() && scene.lens == t.lens && scene.clock == t.clock && scene.link().is_none());
        for k in 0..TRIALS.len() {
            let mut a = ProdNoise::new();
            let mut b = ProdNoise::new();
            b.hand(fresh(-1.5, 1.3, -2.0, 0.1, 1.9, 7));
            (b.lens, b.look, b.film_seconds) = (Lens::Loss, Look::BARE, 100.0);
            b.set_clock(if TRIALS[k].clock == Clock::Log { Clock::Linear } else { Clock::Log });
            a.set_up(k);
            b.set_up(k);
            assert!(a.set == b.set && a.lens == b.lens && a.clock == b.clock && a.look == b.look && a.film_seconds == b.film_seconds, "{k}");
        }
    }

    /// A link leads back to the state it was made in, and one that says nonsense leaves
    /// things as they were (kept to the controls' ranges).
    #[test]
    fn a_link_leads_back_to_its_state() {
        let mut scene = ProdNoise::new();
        scene.hand(Setting { a: -0.7, c: 2.5, eta: 0.037, start: [1.25, -0.125], noise: Noise::Batches, n: 61, b: 7, scatter: 0.35, sigma: 1.25, seed: 9, runs: 33 });
        scene.lens = Lens::Rate;
        scene.set_clock(Clock::Linear);
        scene.set_film_seconds(40.0);
        scene.look.kept = false;
        scene.look.levels = 0.5;
        let link = scene.link().expect("a link");
        let mut other = ProdNoise::new();
        other.open_link(&link);
        assert!(other.set == scene.set && other.lens == scene.lens && other.clock == scene.clock && other.film_seconds == 40.0 && other.look == scene.look, "{link}: {:?}", other.set);
        assert_eq!(other.link(), Some(link));
        let mut odd = ProdNoise::new();
        odd.open_link("a=nan&c=-3&eta=1e9&w=7,x&noise=loud&n=100000&b=0&runs=99999&lens=nothing&on=10&zzz");
        let want = Setting { c: C_LO, eta: ETA_HI, n: N_HI, b: 1, runs: RUNS_HI, ..TRIALS[OPENING].set }.kept();
        assert!(odd.set == want && odd.lens == TRIALS[OPENING].lens && odd.look == Look::FULL, "{:?}", odd.set);
    }

    /// "A bare picture" leaves the three rules' paths and the noisy runs' points, and
    /// nothing else; "everything" brings all back.
    #[test]
    fn a_bare_picture_leaves_only_the_paths_and_their_points() {
        let bare = Look::BARE;
        assert!(bare.flow && bare.plain && bare.noisy && bare.cloud() > 0.0);
        assert!(!bare.floor && !bare.limit && !bare.kept && !bare.spread && !bare.labels && !bare.numbers && !bare.data && !bare.charts && bare.levels() == 0.0);
        let full = Look::FULL;
        assert!(full.flags().iter().all(|on| *on) && full.levels() == 1.0 && full.cloud() == 1.0);
    }

    /// Whatever is asked, every number stays finite, the words say nothing that is not a
    /// number, nothing panics, and the scene comes to rest.
    #[test]
    fn degenerate_input_leaves_everything_finite_and_comes_to_rest() {
        let starts = [[0.0, 0.0], [0.0, 1.5], [1.0, 1.0], [0.8, -0.8], [3.0, 3.0], [-3.0, 0.01], [f64::NAN, 1.0], [1e30, -1e30]];
        let mut scene = ProdNoise::new();
        for (i, start) in starts.iter().enumerate() {
            for noise in [Noise::Batches, Noise::Fresh] {
                let set = Setting {
                    a: [0.0, 1.0, -2.0, f64::NAN][i % 4],
                    c: [C_LO, 1.0, C_HI][i % 3],
                    eta: [ETA_LO * 40.0, 0.9, ETA_HI, f64::NAN][i % 4],
                    start: *start,
                    noise,
                    n: [2, 26, 200, 0][i % 4],
                    b: [1, 26, 200, 0][(i + 1) % 4],
                    scatter: [0.0, 1.0, SCATTER_HI, f64::NAN][i % 4],
                    sigma: [0.0, 0.5, SIGMA_HI, f64::NAN][(i + 2) % 4],
                    seed: i as u32,
                    runs: [1, 5, 0, 40][i % 4],
                };
                let r = worked(set);
                let k = r.set;
                assert!(k.a.is_finite() && k.c > 0.0 && k.eta > 0.0 && k.b >= 1 && k.b <= k.n && k.start.iter().all(|v| v.is_finite()));
                assert!(r.horizon.is_finite() && r.horizon > 0.0 && r.steps <= MOST && r.plain.len() == r.steps + 1 && r.noisy.len() == r.steps + 1);
                assert!(r.flow.iter().all(|w| w[0].is_finite() && w[1].is_finite()), "{set:?}");
                assert!(r.stats.iter().all(|q| q.left <= k.runs) && r.sd.is_finite());
                let words = [ProdNoise::fate_words(&r), ProdNoise::noisy_words(&r)].join(" ");
                assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
                scene.lens = Lens::ALL[i % 5];
                scene.hand(set);
                scene.hand_at = f64::NEG_INFINITY;
                for _ in 0..60 * 40 {
                    scene.advance(1.0 / 60.0, 1.0 / 60.0, &budget());
                    if scene.at_rest() {
                        break;
                    }
                }
                assert!(scene.at_rest(), "{:?}", scene.set);
                assert!(scene.ink.ranges.shown.iter().all(|v| v.is_finite()));
                let goal = scene.goal();
                assert!(goal.iter().all(|v| v.is_finite()) && goal[R_T] < goal[R_T + 1] && goal[R_IMB] < goal[R_IMB + 1] && goal[R_PROD] < goal[R_PROD + 1] && goal[R_LOSS] < goal[R_LOSS + 1]);
                let words = scene.status();
                assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
            }
        }
    }

    /// The film never shows what is not worked out; a new setting from a button glides in
    /// and the points never jump; one step at a time.
    #[test]
    fn the_film_waits_for_the_work_and_the_points_never_jump() {
        let mut scene = ProdNoise::new();
        scene.set_up(5);
        let none = crate::clock::Budget::new(-1.0);
        for _ in 0..200 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0, &none);
            assert!(scene.place() <= scene.runs.ready() as f64 + 1e-9);
        }
        let mut last = scene.shown().start;
        let mut dots = scene.drawn;
        for _ in 0..1200 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0, &budget());
            let now = scene.shown().start;
            assert!((now[0] - last[0]).hypot(now[1] - last[1]) < 0.4);
            for i in 0..3 {
                let d = (scene.drawn[i][0] - dots[i][0]).hypot(scene.drawn[i][1] - dots[i][1]);
                assert!(d.is_nan() || d <= 0.6, "point {i} jumped {d}");
            }
            (last, dots) = (now, scene.drawn);
        }
        assert!(scene.at_rest());
        scene.restart();
        scene.step_once();
        assert!(!scene.film.playing && close(scene.film.at(), 1.0, 1e-9));
        scene.step_once();
        assert!(close(scene.film.at(), 2.0, 1e-9));
    }

    /// Everything fits the canvas, from a phone to a desktop.
    #[test]
    fn the_layout_fits_every_canvas() {
        for (w, h) in [(1078.0, 1000.0), (1600.0, 1000.0), (1100.0, 700.0), (390.0, 800.0), (390.0, 560.0), (800.0, 600.0), (240.0, 180.0), (700.0, 1000.0), (1300.0, 500.0)] {
            for inset in [0.0, 46.0] {
                let view = Vec2::new(w, h);
                let lay = Layout::of(view, inset);
                let inside = |r: Rect| r.0.cmpge(Vec2::splat(-0.5)).all() && r.1.cmple(view + Vec2::splat(0.5)).all() && r.1.x > r.0.x && r.1.y > r.0.y;
                assert!(inside(lay.plane) && (lay.plane.1.x - lay.plane.0.x - (lay.plane.1.y - lay.plane.0.y)).abs() < 0.5, "{w}x{h}: {lay:?}");
                if !lay.compact {
                    assert!(inside(lay.data) && inside(lay.lens) && lay.film.iter().chain(&lay.tabs).all(|r| inside(*r)), "{w}x{h}: {lay:?}");
                    let overlap = |a: Rect, b: Rect| a.0.x < b.1.x && b.0.x < a.1.x && a.0.y < b.1.y && b.0.y < a.1.y;
                    assert!(!overlap(lay.plane, lay.data) && !overlap(lay.plane, lay.lens) && !overlap(lay.data, lay.lens), "{w}x{h}: {lay:?}");
                    assert!(lay.lens.1.y - lay.lens.0.y > 120.0, "{w}x{h}: {lay:?}");
                }
            }
        }
    }
}
