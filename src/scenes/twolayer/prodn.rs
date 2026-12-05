//! Two layers of any size, y = W₁W₂x: n inputs, a hidden width h and m outputs (each 1 to
//! 8), W₂ (h × n) acting first and W₁ (m × h) second, fitted to a target map A (inputs of
//! unit covariance: the loss is ½‖W₁W₂ − A‖²) or to noisy pairs from a teacher of low
//! rank, by gradient descent (step η) and gradient flow from the same start, on one time
//! axis t = kη.
//!
//! The map cannot be drawn, so it is watched through its singular values. Left: the
//! product's singular values (or its strengths uₖᵀPvₖ in the target's modes) against
//! time, the target's as green levels set by bars beside the chart, and for each mode the
//! pair of numbers of `prod1` it is compared with. Right, a lens chosen by tabs: the loss
//! with the levels where learning can pause and the distances to the best maps of each
//! rank; the maps as grids of cells; the sharpness against 2/η; the change in the
//! imbalance W₁ᵀW₁ − W₂W₂ᵀ (and its size over a whole run for several steps); from data,
//! the loss on fresh samples. The runs are worked out a slice at a time and played as a
//! film. The arithmetic is `crate::math::product`'s; the flow is taken in longer
//! Runge–Kutta steps than `Task::flow` takes, by a tighter bound on the curvature
//! (`curvature_bound` here).
//!
//! Conventions, which the panel states: "size" is the spread of each entry of the start
//! (W₁'s multiplied and W₂'s divided by the ratio); a mode is half learned when its
//! strength reaches half its value; the loss on fresh samples is ½‖P − A₀‖² + ½mσ², the
//! expected loss of a new pair with inputs of unit covariance.

use super::*;
use crate::math::product::{self, imbalance, plateaus, strengths, Mat, Pair, Svd, Task};
use crate::scenes::linalg::bench;
use crate::scenes::stats::plot::{self, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};

pub const DEF: SceneDef = SceneDef {
    id: "prodn",
    title: "Two layers of any size: $y = W_1 W_2 x$",
    group: GROUP,
    blurb: "A hidden layer between any number of inputs and outputs: singular values that switch on in turn, pauses at saddles, a taste for low rank, and what a long step changes.",
    make: |_| Box::new(ProdN::create()),
};

// ----- the problem ---------------------------------------------------------------------

/// The largest number of inputs, outputs or hidden units.
const MOST: usize = 8;

/// What the two layers are fitted to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Inputs of unit covariance and a target map A: the loss is ½‖W₁W₂ − A‖².
    Target,
    /// N noisy pairs (x, A₀x + noise) from a teacher A₀: half the mean squared error.
    Data,
}

/// How the start is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Begin {
    /// Independent normal entries.
    Random,
    /// Lined up with the target's modes (`product::aligned`).
    Lined,
}

/// Every setting that defines a run.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    kind: Kind,
    /// Inputs n, outputs m, hidden width h.
    n: usize,
    m: usize,
    h: usize,
    /// The target's singular values (the teacher's, from data), largest first: the first
    /// min(m, n) are used.
    s: [f64; MOST],
    /// The seed of the target's directions (and of the data).
    dirs: u64,
    /// From data: how many pairs, and the size of the noise.
    count: usize,
    noise: f64,
    begin: Begin,
    /// The start's size: the spread of each entry (or each lined-up weight).
    size: f64,
    /// How much larger W₁ starts than W₂: its entries are multiplied by this, W₂'s divided.
    ratio: f64,
    seed: u64,
    /// The length of a step.
    eta: f64,
}

/// The singular values a preset gives, for `r` modes.
fn preset(k: usize, r: usize) -> [f64; MOST] {
    std::array::from_fn(|j| {
        if j >= r {
            return 0.0;
        }
        match k {
            // falling off steadily: each 0.6 of the one before
            0 => [3.0, 1.8, 1.08, 0.648, 0.3888, 0.23328, 0.139_968, 0.083_980_8][j],
            // a few large and the rest small
            1 => [3.0, 2.4, 0.3, 0.25, 0.2, 0.15, 0.12, 0.1][j],
            // all equal
            2 => 1.5,
            // one alone
            _ => {
                if j == 0 {
                    2.0
                } else {
                    0.0
                }
            }
        }
    })
}

const PRESETS: [&str; 4] = ["falling off steadily", "a few large", "all equal", "one alone"];

/// The largest singular value a bar can be dragged to, and the least step and size.
const S_MAX: f64 = 4.0;
const ETA_RANGE: [f64; 2] = [1e-3, 1.0];
const SIZE_RANGE: [f64; 2] = [1e-4, 2.0];
const RATIO_RANGE: [f64; 2] = [0.125, 8.0];
const COUNT_RANGE: [usize; 2] = [4, 400];
const NOISE_RANGE: [f64; 2] = [0.0, 1.5];

impl Setup {
    fn base() -> Setup {
        BASE.kept()
    }

    /// The number of modes the target has: the smaller of m and n.
    fn rank(&self) -> usize {
        self.m.min(self.n)
    }

    /// The same, every number brought inside its range (a link or a drag can bring
    /// anything): sizes from 1 to 8, the singular values largest first.
    fn kept(mut self) -> Setup {
        let size = |v: usize| v.clamp(1, MOST);
        (self.n, self.m, self.h) = (size(self.n), size(self.m), size(self.h));
        let finite = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        let r = self.rank();
        for j in 0..MOST {
            self.s[j] = if j < r { finite(self.s[j], 0.0, S_MAX, 0.0) } else { 0.0 };
        }
        self.s[..r].sort_by(|a, b| b.total_cmp(a));
        self.count = self.count.clamp(COUNT_RANGE[0], COUNT_RANGE[1]);
        self.noise = finite(self.noise, NOISE_RANGE[0], NOISE_RANGE[1], 0.5);
        self.size = finite(self.size, SIZE_RANGE[0], SIZE_RANGE[1], 1e-3);
        self.ratio = finite(self.ratio, RATIO_RANGE[0], RATIO_RANGE[1], 1.0);
        self.eta = finite(self.eta, ETA_RANGE[0], ETA_RANGE[1], 0.1);
        self
    }
}

/// The problem a setup makes: the loss, the map it is least at and that map's modes, the
/// start, and how long the runs go on.
#[derive(Clone, Debug)]
struct Problem {
    setup: Setup,
    task: Task,
    /// The map of least loss among all maps (the target; from data, the least-squares
    /// fit), and its modes, largest first (for a target, the directions it was made with).
    goal: Mat,
    modes: Svd,
    /// From data: the teacher.
    teacher: Option<Mat>,
    /// For a target: the losses where learning can pause (`product::plateaus`).
    levels: Vec<f64>,
    /// The best map of each rank k from 0 to the number of modes (`Svd::truncated`).
    best: Vec<Mat>,
    /// The start, and its imbalance.
    w1: Mat,
    w2: Mat,
    d0: Mat,
    /// For each mode the pair of numbers of `prod1` it is compared with: (aₖ, bₖ) itself
    /// for a lined-up start, otherwise the balanced pair whose product is what the start
    /// leaves mode k to grow from (`left_to_grow`).
    pairs: Vec<[f64; 2]>,
    /// How long the runs go on (t), and the earliest time a logarithmic axis shows.
    end: f64,
    early: f64,
    /// Every number of the start and the goal is a finite number.
    sound: bool,
}

/// Σ^{−1/2} for a symmetric matrix Σ that is never negative (0 in the directions where
/// Σ is 0, as the pseudo-inverse has it).
fn inverse_root(cov: &Mat) -> Mat {
    let n = cov.rows;
    if n == 0 || !cov.finite() {
        return Mat::zeros(n, n);
    }
    let (values, vectors) = crate::math::linalg::eig_sym(&cov.at, n);
    let top = values.first().copied().unwrap_or(0.0).abs();
    let mut out = Mat::zeros(n, n);
    for (k, lambda) in values.iter().enumerate() {
        if *lambda > 1e-12 * top.max(1e-300) {
            let w = 1.0 / lambda.sqrt();
            for i in 0..n {
                for j in 0..n {
                    out.at[i * n + j] += vectors[k * n + i] * vectors[k * n + j] * w;
                }
            }
        }
    }
    out
}

/// The directions of a target with `m` outputs and `n` inputs, drawn from a seed: the
/// singular directions of a matrix of independent normal entries.
fn directions(m: usize, n: usize, seed: u64) -> (Mat, Mat) {
    let mut rng = Rng::new(seed.wrapping_mul(7919).wrapping_add(17));
    let g = Mat::random(m, n, 1.0, &mut rng).svd();
    (g.u, g.v)
}

/// The longest a run may go on (t), and the shortest.
const END_MOST: f64 = 120.0;
const END_LEAST: f64 = 2.0;
/// The most steps the estimate of a run's length takes.
const ESTIMATE_STEPS: usize = 20_000;

impl Problem {
    fn of(setup: Setup) -> Problem {
        let s = setup.kept();
        let (m, n, h, r) = (s.m, s.n, s.h, s.rank());
        let (u, v) = directions(m, n, s.dirs);
        let made = Svd { u, s: s.s[..r].to_vec(), v };
        let map = made.truncated(r);
        let (task, teacher, goal, modes) = match s.kind {
            Kind::Target => (Task::whitened(&map), None, map.clone(), made),
            Kind::Data => {
                let mut rng = Rng::new(s.dirs.wrapping_mul(104_729).wrapping_add(5));
                let xs = Mat::random(s.count, n, 1.0, &mut rng);
                let ys = xs.times(&map.t()).plus(&Mat::random(s.count, m, 1.0, &mut rng), s.noise);
                let task = Task::from_samples(&xs, &ys);
                let fit = task.best();
                let modes = fit.svd();
                (task, Some(map), fit, modes)
            }
        };
        let levels = if s.kind == Kind::Target { plateaus(&modes.s, h) } else { Vec::new() };
        let best = (0..=r).map(|k| modes.truncated(k)).collect();
        // the start
        let mut rng = Rng::new(s.seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407));
        let (out, inn) = (s.size * s.ratio, s.size / s.ratio);
        let (w1, w2) = match s.begin {
            Begin::Random => (Mat::random(m, h, out, &mut rng), Mat::random(h, n, inn, &mut rng)),
            Begin::Lined => product::aligned(&modes, &vec![out; r], &vec![inn; r], h),
        };
        let d0 = imbalance(&w1, &w2);
        let left = left_to_grow(&w1, &w2, &modes, r);
        let pairs: Vec<[f64; 2]> = (0..r)
            .map(|k| match s.begin {
                Begin::Lined if k < h => [out, inn],
                Begin::Lined => [0.0, 0.0],
                Begin::Random => [left[k], left[k]],
            })
            .collect();
        let sound = w1.finite() && w2.finite() && goal.finite() && modes.s.iter().all(|x| x.is_finite());
        let mut p = Problem { setup: s, task, goal, modes, teacher, levels, best, w1, w2, d0, pairs, end: END_LEAST, early: 0.01, sound };
        p.end = p.end_time();
        p.early = (s.eta).max(p.end / 300.0).min(p.end / 10.0);
        p
    }

    /// The number of modes the target (or the fit) has.
    fn rank(&self) -> usize {
        self.modes.s.len()
    }

    /// The modes the product can hold: those of the first min(h, rank) that are not 0.
    fn learnable(&self) -> usize {
        let top = self.modes.s.first().copied().unwrap_or(0.0);
        self.modes.s.iter().take(self.setup.h).filter(|x| **x > 1e-3 * top.max(1e-9)).count()
    }

    /// How long the runs go on: until a quick run of descent, in steps short enough to
    /// follow the flow closely (half over the bound on the curvature, chosen afresh every
    /// few steps), has come within a millionth of the way from the start's loss down to
    /// the least the width allows, and a tenth longer. (A saddle can hold a run for a
    /// long time with a tiny gradient, so nothing short of the least loss will do as a
    /// sign of the end.)
    fn end_time(&self) -> f64 {
        let least = self.least();
        let l0 = self.start_loss();
        if !(least.is_finite() && l0.is_finite()) {
            return END_LEAST;
        }
        let close = least + 1e-6 * (l0 - least).max(1e-12);
        let (mut a, mut b) = (self.w1.clone(), self.w2.clone());
        let mut t = 0.0f64;
        for _ in 0..ESTIMATE_STEPS / 8 {
            if self.task.loss(&a, &b) <= close {
                return (1.1 * t).max(END_LEAST).min(END_MOST);
            }
            let h = 0.5 / curvature_bound(&self.task, &a, &b).max(1e-9);
            for _ in 0..8 {
                (a, b) = self.task.step(&a, &b, h);
            }
            t += 8.0 * h;
            if !(a.finite() && b.finite()) || t > END_MOST {
                break;
            }
        }
        END_MOST
    }

    /// The loss on fresh samples, for a problem from data: half the expected squared
    /// error of a new pair, ½‖P − A₀‖² + ½mσ² for inputs of unit covariance.
    fn fresh(&self, p: &Mat) -> f64 {
        match &self.teacher {
            Some(a) => 0.5 * p.plus(a, -1.0).square() + 0.5 * self.setup.m as f64 * self.setup.noise * self.setup.noise,
            None => f64::NAN,
        }
    }
}

// ----- the flow, in longer steps --------------------------------------------------------

/// The largest absolute row sum: a bound on the largest eigenvalue of a symmetric matrix.
fn row_sum_bound(a: &Mat) -> f64 {
    (0..a.rows).map(|i| (0..a.cols).map(|j| a.get(i, j).abs()).sum::<f64>()).fold(0.0, f64::max)
}

/// A bound on the size of every curvature of the loss at these weights, tighter than
/// `Task::curvature_bound` by about the number of modes held: along a direction (V₁, V₂)
/// of length 1 the second derivative is tr(dP Σ dPᵀ) + 2⟨V₁V₂, G⟩ with dP = V₁W₂ + W₁V₂,
/// the first at most ‖Σ‖(‖W₁‖² + ‖W₂‖²) and the second at most ‖G‖ in size (operator
/// norms), and an operator norm squared, the largest eigenvalue of WᵀW, is at most its
/// largest absolute row sum.
fn curvature_bound(task: &Task, w1: &Mat, w2: &Mat) -> f64 {
    let g = task.slope(&w1.times(w2));
    row_sum_bound(&task.cov) * (row_sum_bound(&w1.t().times(w1)) + row_sum_bound(&w2.times(&w2.t()))) + g.square().sqrt()
}

/// Gradient flow for a time t ≥ 0 in at most `most` Runge–Kutta steps (`Task::flow_step`),
/// each of 0.02 over the bound on the curvature where it starts, as `Task::flow_for`
/// chooses them, but with the tighter bound above: the same accuracy for each step, in
/// several times fewer of them. The weights reached, the time covered and the steps taken.
fn flow_for(task: &Task, w1: &Mat, w2: &Mat, t: f64, most: usize) -> (Mat, Mat, f64, usize) {
    let (mut a, mut b) = (w1.clone(), w2.clone());
    let t = if t.is_finite() { t.max(0.0) } else { 0.0 };
    let (mut done, mut steps) = (0.0, 0);
    while done < t && steps < most && a.finite() && b.finite() {
        let dt = (0.02 / curvature_bound(task, &a, &b).max(1e-12)).min(t - done);
        let next = task.flow_step(&a, &b, dt);
        a = next.0;
        b = next.1;
        done = if dt >= t - done { t } else { done + dt };
        steps += 1;
    }
    (a, b, done, steps)
}

// ----- the runs -----------------------------------------------------------------------

/// What is recorded of a run at one time.
#[derive(Clone, Debug)]
struct Sample {
    t: f64,
    w1: Mat,
    w2: Mat,
    /// The product's singular values (largest first), and its strengths in the goal's modes.
    sv: Vec<f64>,
    st: Vec<f64>,
    loss: f64,
    /// From data: the loss on fresh samples.
    fresh: f64,
    /// ½‖P − (best map of rank k)‖² for k from 0 to the number of modes.
    near: Vec<f64>,
    sharp: f64,
    /// ‖D − D₀‖, the change in the imbalance since the start.
    kept: f64,
    /// How many of the product's singular values are above half the goal's.
    held: usize,
}

/// The most samples a run keeps (besides its first steps, kept one by one).
const SAMPLES: usize = 520;
/// The most steps of descent a run takes.
const STEPS_MOST: usize = 200_000;
/// The most products with the Hessian a sharpness takes.
const SHARP_PRODUCTS: usize = 160;
/// The most Runge–Kutta steps the flow of a run takes (about a second of work): a start
/// large enough makes the flow so stiff that following it further would take minutes.
const FLOW_STEPS_MOST: usize = 150_000;

/// A run of gradient descent or of gradient flow from the problem's start, recorded at
/// its sample times and worked out a slice at a time.
#[derive(Clone, Debug)]
struct Run {
    flow: bool,
    /// The times at which it is recorded (for descent, whole steps: `steps`).
    times: Vec<f64>,
    steps: Vec<usize>,
    samples: Vec<Sample>,
    /// Where it is: its weights, its time and (for descent) its step.
    w1: Mat,
    w2: Mat,
    at: f64,
    step: usize,
    /// The last two steps' weights before this one (descent), to tell a hop.
    before: Vec<(Mat, Mat)>,
    /// The sharpest direction found last (the next search starts from it).
    dir: Option<(Mat, Mat)>,
    /// It has gone beyond finite numbers (or grown without bound): it stops there.
    thrown: Option<usize>,
    /// The flow's Runge–Kutta steps so far, and the time it stopped at when they ran out.
    effort: usize,
    stopped: Option<f64>,
}

impl Run {
    fn new(p: &Problem, flow: bool) -> Run {
        let (end, eta) = (p.end, p.setup.eta);
        let (times, steps) = if flow {
            // evenly in time, and evenly in its logarithm from the earliest time shown
            let mut t: Vec<f64> = (0..=SAMPLES * 3 / 4).map(|i| end * i as f64 / (SAMPLES * 3 / 4) as f64).collect();
            let lo = (p.early * 0.5).ln();
            let k = SAMPLES / 4;
            t.extend((0..=k).map(|i| (lo + (end.ln() - lo) * i as f64 / k as f64).exp()));
            t.retain(|x| x.is_finite() && *x >= 0.0 && *x <= end);
            t.sort_by(f64::total_cmp);
            t.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * end);
            (t, Vec::new())
        } else {
            let last = ((end / eta).ceil() as usize).clamp(1, STEPS_MOST);
            let every = (last / (SAMPLES * 3 / 4)).max(1);
            let mut k: Vec<usize> = (0..=last.min(120)).collect();
            k.extend((0..=last).step_by(every));
            k.push(last);
            // and evenly in the logarithm of time
            let lo = (p.early / eta).max(1.0).ln();
            let n = SAMPLES / 4;
            k.extend((0..=n).map(|i| ((lo + ((last as f64).ln() - lo) * i as f64 / n as f64).exp().round() as usize).min(last)));
            k.sort_unstable();
            k.dedup();
            (k.iter().map(|&j| j as f64 * eta).collect(), k)
        };
        Run {
            flow,
            times,
            steps,
            samples: Vec::new(),
            w1: p.w1.clone(),
            w2: p.w2.clone(),
            at: 0.0,
            step: 0,
            before: Vec::new(),
            dir: None,
            thrown: if p.sound { None } else { Some(0) },
            effort: 0,
            stopped: None,
        }
    }

    fn done(&self) -> bool {
        self.thrown.is_some() || self.stopped.is_some() || self.samples.len() >= self.times.len()
    }

    /// The time up to which it has been recorded.
    fn ready(&self) -> f64 {
        if self.thrown.is_some() || self.stopped.is_some() {
            return f64::INFINITY;
        }
        self.samples.last().map_or(0.0, |s| s.t)
    }

    /// Work on it until `budget` is spent (at least one piece of work).
    fn work(&mut self, p: &Problem, budget: &crate::clock::Budget) {
        let mut first = true;
        while !self.done() && (first || !budget.spent()) {
            first = false;
            let i = self.samples.len();
            if self.flow {
                let goal = self.times[i];
                if self.at < goal {
                    let remaining = goal - self.at;
                    let (a, b, done, steps) = flow_for(&p.task, &self.w1, &self.w2, remaining, 400);
                    if !(a.finite() && b.finite()) || done <= 0.0 {
                        self.thrown = Some(i);
                        break;
                    }
                    self.effort += steps;
                    if self.effort > FLOW_STEPS_MOST {
                        self.stopped = Some(self.at);
                        break;
                    }
                    self.w1 = a;
                    self.w2 = b;
                    // (the flow lands on the time asked for exactly when it gets there)
                    self.at = if done >= remaining { goal } else { self.at + done };
                    if self.at < goal {
                        continue;
                    }
                }
                self.record(p);
            } else {
                let goal = self.steps[i];
                // (a slice of steps at a time, so that the budget is looked at now and then)
                let mut n = 0;
                while self.step < goal && n < 2000 {
                    let next = p.task.step(&self.w1, &self.w2, p.setup.eta);
                    self.before.push((std::mem::replace(&mut self.w1, next.0), std::mem::replace(&mut self.w2, next.1)));
                    if self.before.len() > 2 {
                        self.before.remove(0);
                    }
                    self.step += 1;
                    n += 1;
                    let size = self.w1.square() + self.w2.square();
                    if !(size.is_finite() && size < 1e12) {
                        self.thrown = Some(self.step);
                        break;
                    }
                }
                if self.thrown.is_some() {
                    break;
                }
                if self.step >= goal {
                    self.record(p);
                }
            }
        }
    }

    /// Work on it to the end.
    #[cfg(test)]
    fn finish(&mut self, p: &Problem) {
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        while !self.done() {
            self.work(p, &unlimited);
        }
    }

    /// Record where it is now.
    fn record(&mut self, p: &Problem) {
        let i = self.samples.len();
        let t = self.times[i];
        let pm = self.w1.times(&self.w2);
        let sv = pm.singular_values();
        let st = strengths(&pm, &p.modes);
        let loss = p.task.loss_of(&pm);
        let near = p.best.iter().map(|b| 0.5 * pm.plus(b, -1.0).square()).collect();
        let start = self.dir.as_ref().map(|(a, b)| (a, b));
        let c = p.task.sharpness(&self.w1, &self.w2, start, SHARP_PRODUCTS);
        self.dir = c.value.is_finite().then_some((c.d1, c.d2));
        let kept = imbalance(&self.w1, &self.w2).plus(&p.d0, -1.0).square().sqrt();
        let held = (0..p.rank().min(sv.len())).filter(|&k| p.modes.s[k] > 0.0 && sv[k] >= 0.5 * p.modes.s[k]).count();
        let fresh = p.fresh(&pm);
        self.samples.push(Sample { t, w1: self.w1.clone(), w2: self.w2.clone(), sv, st, loss, fresh, near, sharp: c.value, kept, held });
    }

    /// The place of time `t` among the samples: i + share for a time between sample i and
    /// the next (what `Plot::reveal` takes); −1 before any.
    fn place(&self, t: f64) -> f64 {
        let n = self.samples.len();
        if n == 0 || t.is_nan() {
            return -1.0;
        }
        let i = self.samples.partition_point(|s| s.t <= t);
        if i == 0 {
            return 0.0;
        }
        if i >= n {
            return (n - 1) as f64;
        }
        let (a, b) = (self.samples[i - 1].t, self.samples[i].t);
        (i - 1) as f64 + if b > a { ((t - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 }
    }

    /// The last sample at or before time `t`.
    fn at_time(&self, t: f64) -> Option<&Sample> {
        let i = self.samples.partition_point(|s| s.t <= t + 1e-12);
        self.samples.get(i.saturating_sub(1))
    }

    /// When mode k's strength first reaches `share` of the goal's value (between samples,
    /// on the straight line between them).
    fn reaches(&self, k: usize, level: f64) -> Option<f64> {
        let v = |s: &Sample| s.st.get(k).copied().unwrap_or(f64::NAN);
        let first = self.samples.first()?;
        if v(first) >= level {
            return Some(first.t);
        }
        self.samples.windows(2).find(|w| v(&w[1]) >= level).map(|w| {
            let (a, b) = (v(&w[0]), v(&w[1]));
            w[0].t + (w[1].t - w[0].t) * if b > a { ((level - a) / (b - a)).clamp(0.0, 1.0) } else { 1.0 }
        })
    }
}

/// How a run of descent ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ending {
    /// Its steps shrink away: each shorter than the last, and the last under a thousandth
    /// of its size.
    Settles,
    /// Two steps on, it is back within a thousandth of how far one step takes it: it
    /// hops between two points.
    Hops,
    /// Still on its way at the end.
    Moving,
    /// Thrown off at this step.
    Thrown(usize),
}

impl Run {
    fn ending(&self) -> Ending {
        if let Some(k) = self.thrown {
            return Ending::Thrown(k);
        }
        let size = (self.w1.square() + self.w2.square()).sqrt();
        let apart = |a: &(Mat, Mat), b: (&Mat, &Mat)| (a.0.plus(b.0, -1.0).square() + a.1.plus(b.1, -1.0).square()).sqrt();
        match self.before.as_slice() {
            [two, one] => {
                let (back, moved, before) = (apart(two, (&self.w1, &self.w2)), apart(one, (&self.w1, &self.w2)), apart(two, (&one.0, &one.1)));
                if back <= 1e-3 * moved && moved > 1e-4 * (1.0 + size) {
                    Ending::Hops
                } else if moved <= 1e-3 * (1.0 + size) && moved <= before {
                    Ending::Settles
                } else {
                    Ending::Moving
                }
            }
            _ => Ending::Moving,
        }
    }
}

// ----- the change in the imbalance, for several steps ------------------------------------

/// The steps tried, as shares of the one chosen.
const SWEEP: [f64; 6] = [1.0 / 16.0, 1.0 / 8.0, 0.25, 0.5, 1.0, 2.0];
/// The most steps a run of the sweep may take.
const SWEEP_STEPS: usize = 60_000;

/// How much a run of descent as long as the film changes the imbalance, ‖D(end) − D₀‖,
/// for each step of `SWEEP`: worked out a slice at a time while its lens is shown, and
/// kept until the setup changes.
#[derive(Clone, Debug, Default)]
struct Sweep {
    key: Option<Setup>,
    /// For each step: the change (NaN if the run was thrown off; None not yet measured, or
    /// too many steps to measure).
    change: Vec<Option<f64>>,
    /// The run under way: which step, its weights, how many steps it has taken.
    current: Option<(usize, Mat, Mat, usize)>,
}

impl Sweep {
    fn etas(p: &Problem) -> Vec<f64> {
        SWEEP.iter().map(|k| k * p.setup.eta).collect()
    }

    /// The steps each run takes (or none, if too many).
    fn steps_for(p: &Problem, eta: f64) -> Option<usize> {
        let k = (p.end / eta).round();
        (k.is_finite() && k >= 1.0 && k <= SWEEP_STEPS as f64).then_some(k as usize)
    }

    fn done(&self, p: &Problem) -> bool {
        self.key == Some(p.setup) && self.current.is_none() && self.change.len() == SWEEP.len() && (0..SWEEP.len()).all(|i| self.change[i].is_some() || Sweep::steps_for(p, SWEEP[i] * p.setup.eta).is_none())
    }

    fn work(&mut self, p: &Problem, budget: &crate::clock::Budget) {
        if self.key != Some(p.setup) {
            *self = Sweep { key: Some(p.setup), change: vec![None; SWEEP.len()], current: None };
        }
        let etas = Sweep::etas(p);
        let mut first = true;
        while first || !budget.spent() {
            first = false;
            if self.current.is_none() {
                let Some(i) = (0..SWEEP.len()).find(|&i| self.change[i].is_none() && Sweep::steps_for(p, etas[i]).is_some()) else { return };
                self.current = Some((i, p.w1.clone(), p.w2.clone(), 0));
            }
            let Some((i, mut a, mut b, mut k)) = self.current.take() else { return };
            let total = Sweep::steps_for(p, etas[i]).unwrap_or(0);
            let mut n = 0;
            let mut thrown = false;
            while k < total && n < 2000 {
                (a, b) = p.task.step(&a, &b, etas[i]);
                k += 1;
                n += 1;
                let size = a.square() + b.square();
                if !(size.is_finite() && size < 1e12) {
                    thrown = true;
                    break;
                }
            }
            if thrown {
                self.change[i] = Some(f64::NAN);
            } else if k >= total {
                self.change[i] = Some(imbalance(&a, &b).plus(&p.d0, -1.0).square().sqrt());
            } else {
                self.current = Some((i, a, b, k));
            }
        }
    }

    /// The power of η the change grows like between the two shortest steps measured.
    fn growth(&self, p: &Problem) -> Option<f64> {
        let etas = Sweep::etas(p);
        let pts: Vec<(f64, f64)> = (0..SWEEP.len()).filter_map(|i| self.change.get(i).copied().flatten().filter(|c| c.is_finite() && *c > 0.0).map(|c| (etas[i], c))).collect();
        match pts.as_slice() {
            [a, b, ..] => Some((b.1 / a.1).ln() / (b.0 / a.0).ln()),
            _ => None,
        }
    }
}

// ----- what the scene measures ----------------------------------------------------------

/// For a start that is not lined up: the weight of the balanced pair each of the first `r`
/// modes is compared with. cₖ = ½(W₁ᵀuₖ + W₂vₖ) is the part of the start's hidden pattern
/// for mode k that grows while the weights are small (the other part, ½(W₁ᵀuₖ − W₂vₖ),
/// dies away). Once the modes before it are learned they hold hidden directions of their
/// own, and what is left to mode k is cₖ's part at right angles to c₁ … cₖ₋₁: its length
/// is the pair's weight, its square the product the pair starts from (nothing for a mode
/// beyond the hidden width). Close for a small start and singular values well apart;
/// with equal values the order, and so the split, is one choice of many.
fn left_to_grow(w1: &Mat, w2: &Mat, modes: &Svd, r: usize) -> Vec<f64> {
    let (m, n) = (w1.rows, w2.cols);
    let mut held: Vec<Vec<f64>> = Vec::new();
    let mut out = Vec::with_capacity(r);
    for k in 0..r {
        let (a, b) = (w1.t().times(&Mat { rows: m, cols: 1, at: modes.u.column(k) }), w2.times(&Mat { rows: n, cols: 1, at: modes.v.column(k) }));
        let mut c: Vec<f64> = a.at.iter().zip(&b.at).map(|(x, y)| 0.5 * (x + y)).collect();
        let whole = c.iter().map(|x| x * x).sum::<f64>().sqrt();
        for e in &held {
            let along: f64 = c.iter().zip(e).map(|(x, y)| x * y).sum();
            for (x, y) in c.iter_mut().zip(e) {
                *x -= along * y;
            }
        }
        let left = c.iter().map(|x| x * x).sum::<f64>().sqrt();
        // (a part that is nothing but rounding is nothing)
        if left > 1e-9 * whole && left.is_finite() {
            held.push(c.iter().map(|x| x / left).collect());
            out.push(left);
        } else {
            out.push(0.0);
        }
    }
    out
}

/// The share of a mode's value at which it is "half learned".
const HALF: f64 = 0.5;

impl Problem {
    /// When the pair of numbers that mode k is compared with is half way: its product at
    /// half the mode's value (`Pair::time_to`).
    fn pair_half(&self, k: usize) -> Option<f64> {
        let sk = *self.modes.s.get(k)?;
        let w = *self.pairs.get(k)?;
        Pair::new(sk, 1.0).time_to(w, HALF * sk)
    }

    /// The product of mode k's pair of numbers at time t (`Pair::flow`).
    fn pair_at(&self, k: usize, t: f64) -> f64 {
        let (Some(&sk), Some(&w)) = (self.modes.s.get(k), self.pairs.get(k)) else { return f64::NAN };
        let x = Pair::new(sk, 1.0).flow(w, t);
        x[0] * x[1]
    }

    /// The loss at the start.
    fn start_loss(&self) -> f64 {
        self.task.loss(&self.w1, &self.w2)
    }

    /// The least loss a map of rank at most h reaches: for a target, the last plateau;
    /// from data, the floor and half the squares of what is left out of CΣ^{−1/2} beyond
    /// its first h singular values (the map ½‖PΣ^{1/2} − CΣ^{−1/2}‖² + floor is the loss).
    fn least(&self) -> f64 {
        match self.setup.kind {
            Kind::Target => self.levels.last().copied().unwrap_or(0.0),
            Kind::Data => {
                let whitened = self.task.cross.times(&inverse_root(&self.task.cov));
                let left: f64 = whitened.singular_values().iter().skip(self.setup.h).map(|x| x * x).sum();
                self.task.floor() + 0.5 * left
            }
        }
    }

    /// 2s₁: for a target, the sharpness of the flattest point of zero loss. (At zero loss
    /// the sharpness is σ₁(W₁)² + σ₁(W₂)² (`Task::sharpness`), and σ₁(W₁)σ₁(W₂) ≥
    /// σ₁(W₁W₂) = s₁, so it is at least 2s₁; a balanced lined-up point has exactly 2s₁.)
    fn flattest(&self) -> f64 {
        2.0 * self.modes.s.first().copied().unwrap_or(0.0)
    }

    /// Whether the loss can reach 0: a target the hidden layer can hold all of.
    fn exact(&self) -> bool {
        self.setup.kind == Kind::Target && self.learnable() == count_nonzero(&self.modes.s)
    }
}

impl Run {
    /// The least of ½‖P − (best map of rank k)‖² along the run, and when.
    fn nearest(&self, k: usize) -> Option<(f64, f64)> {
        self.samples.iter().filter_map(|s| s.near.get(k).map(|d| (*d, s.t))).filter(|d| d.0.is_finite()).min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// For how long the loss stays within a tenth of `level`: from when it first comes
    /// that near to when it last is, each on the straight line between the samples
    /// either side of the crossing.
    #[cfg(test)]
    fn dwell(&self, level: f64) -> Option<(f64, f64)> {
        let off = |s: &Sample| (s.loss - level).abs() - 0.1 * level;
        let n = self.samples.len();
        let first = (0..n).find(|&i| off(&self.samples[i]) <= 0.0)?;
        let last = (0..n).rev().find(|&i| off(&self.samples[i]) <= 0.0)?;
        let cross = |out: usize, inside: usize| {
            let (a, b) = (&self.samples[out], &self.samples[inside]);
            let (fa, fb) = (off(a), off(b));
            a.t + (b.t - a.t) * fa / (fa - fb)
        };
        let from = if first > 0 { cross(first - 1, first) } else { self.samples[0].t };
        let to = if last + 1 < n { cross(last + 1, last) } else { self.samples[n - 1].t };
        Some((from, to))
    }

    /// The least loss on fresh samples along the run, and when.
    fn least_fresh(&self) -> Option<(f64, f64)> {
        self.samples.iter().map(|s| (s.fresh, s.t)).filter(|d| d.0.is_finite()).min_by(|a, b| a.0.total_cmp(&b.0))
    }

    fn last(&self) -> Option<&Sample> {
        self.samples.last()
    }

    /// σ₁(W₁)² + σ₁(W₂)² where the run is now: the sharpness, at a point of zero loss.
    fn layer_sum(&self) -> f64 {
        let top = |m: &Mat| m.singular_values().first().copied().unwrap_or(0.0);
        top(&self.w1).powi(2) + top(&self.w2).powi(2)
    }

    /// How far each mode's strength swings over the last two steps (descent).
    fn swings(&self, p: &Problem) -> Vec<f64> {
        let now = strengths(&self.w1.times(&self.w2), &p.modes);
        match self.before.last() {
            Some((a, b)) => strengths(&a.times(b), &p.modes).iter().zip(&now).map(|(x, y)| (x - y).abs()).collect(),
            None => vec![0.0; now.len()],
        }
    }
}

// ----- the experiments ---------------------------------------------------------------------

/// What the picture's right-hand side shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    Loss,
    Matrices,
    Sharpness,
    Kept,
    Data,
}

impl Lens {
    const ALL: [Lens; 5] = [Lens::Loss, Lens::Matrices, Lens::Sharpness, Lens::Kept, Lens::Data];

    fn index(self) -> usize {
        Lens::ALL.iter().position(|l| *l == self).unwrap_or(0)
    }

    fn word(self) -> &'static str {
        match self {
            Lens::Loss => "loss",
            Lens::Matrices => "matrices",
            Lens::Sharpness => "sharpness",
            Lens::Kept => "kept",
            Lens::Data => "from data",
        }
    }

    fn short(self) -> &'static str {
        match self {
            Lens::Loss => "loss",
            Lens::Matrices => "maps",
            Lens::Sharpness => "sharp",
            Lens::Kept => "kept",
            Lens::Data => "data",
        }
    }
}

/// What the main chart's lines are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lines {
    /// The product's singular values σₖ(P), largest first.
    Values,
    /// Its strengths uₖᵀPvₖ in the goal's own modes.
    Strengths,
}

/// How the picture is looked at: none of it changes a run.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Looking {
    lens: Lens,
    lines: Lines,
    log: bool,
}

// ----- what is drawn ---------------------------------------------------------------------

/// A kind of thing on the picture that has a switch of its own (see [`Parts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Descent,
    Flow,
    Pairs,
    Target,
    Levels,
    Near,
    Limit,
    Floor,
    Guides,
    Names,
    Numbers,
    Words,
    Lens,
}

/// As faint as a slider makes a part (`bench::fade`'s least).
const FAINTEST: f32 = 0.15;

const OPT_DESCENT: bench::Control = ("descent: the solid lines", "Gradient descent's line in each chart, solid (cyan, or the colour of what a lens measures), and its dots at the time shown.");
const OPT_FLOW: bench::Control = ("the flow: the dashed lines", "Gradient flow's line in each chart, dashed, and its dots at the time shown.");
const OPT_PAIRS: bench::Control = (
    "pairs of numbers (grey)",
    "The grey curves of the main chart: each mode's pair of numbers, from the scene on two weights, that it is compared with. The slider beside it makes them fainter.",
);
const OPT_TARGET: bench::Control = (
    "the target's levels",
    r"The green dashed levels across the main chart at the target's $s_k$ (from data, the fit's), and the green levels in the lenses that follow from them: $2s_1$ in “sharpness”, the number of modes the product can hold in “matrices”. The slider beside it makes them fainter.",
);
const OPT_LEVELS: bench::Control =
    ("where learning can pause", r"In the lens “loss”: the dashed green levels $\tfrac12\sum_{j>k} s_j^2$, the losses where learning can pause, and their names. The slider beside it makes them fainter.");
const OPT_NEAR: bench::Control =
    ("distances to the best maps", r"In the lens “loss”: the pale green curves $\tfrac12\|P - A_k\|^2$, how far the product is from the best map of each rank, and their names. The slider beside it makes them fainter.");
const OPT_LIMIT: bench::Control = (r"the limit $2/\eta$ (yellow)", r"In the lens “sharpness”: the yellow level $2/\eta$, the sharpest place descent can rest, and its name.");
const OPT_FLOOR: bench::Control = (
    "the floor, from data",
    r"In the lens “from data”: the floor (the least loss on the training pairs) and $\tfrac12 m\sigma^2$ as levels, and the least that the loss on fresh samples comes to, marked where it is, each with its name.",
);
const OPT_GUIDES: bench::Control = (
    r"$\|D(0)\|$ and a change in proportion to $\eta$",
    r"In the lens “kept”: the start's own imbalance $\|D(0)\|$ as a level, with its name, and the grey line of a change in proportion to $\eta$ under it.",
);
const OPT_NAMES: bench::Control = ("names on the charts", "The names of the target's bars, of the levels and of the lines in the lens, each with its thin leader.");
const OPT_NUMBERS: bench::Control = ("numbers along the axes", "Each axis's ticks and their numbers, the time axes' names, and the numbers of the scale of colour. The axes' lines stay.");
const OPT_WORDS: bench::Control = ("titles, the key and the notes", "The title over each chart and the line under it, the key under the main chart, and the notes under the lens's charts.");
const OPT_LENS: bench::Control = ("the lens", "The chart beside the main one (under it on a narrow screen), which the tabs over it choose. A click on a tab brings it back.");

impl Part {
    /// In the order the panel lists them: the runs, the main chart's other lines, the
    /// lenses' lines, the words, and the lens itself.
    const ALL: [Part; 13] = [
        Part::Descent,
        Part::Flow,
        Part::Pairs,
        Part::Target,
        Part::Levels,
        Part::Near,
        Part::Limit,
        Part::Floor,
        Part::Guides,
        Part::Names,
        Part::Numbers,
        Part::Words,
        Part::Lens,
    ];

    /// The letter a link knows it by.
    fn letter(self) -> char {
        match self {
            Part::Descent => 'd',
            Part::Flow => 'f',
            Part::Pairs => 'p',
            Part::Target => 't',
            Part::Levels => 'l',
            Part::Near => 'n',
            Part::Limit => 'e',
            Part::Floor => 'o',
            Part::Guides => 'g',
            Part::Names => 'a',
            Part::Numbers => 'x',
            Part::Words => 'w',
            Part::Lens => 's',
        }
    }

    fn by_letter(c: char) -> Option<Part> {
        Part::ALL.into_iter().find(|p| p.letter() == c)
    }

    /// Its switch in the panel: what it says, and what it does.
    fn control(self) -> bench::Control {
        match self {
            Part::Descent => OPT_DESCENT,
            Part::Flow => OPT_FLOW,
            Part::Pairs => OPT_PAIRS,
            Part::Target => OPT_TARGET,
            Part::Levels => OPT_LEVELS,
            Part::Near => OPT_NEAR,
            Part::Limit => OPT_LIMIT,
            Part::Floor => OPT_FLOOR,
            Part::Guides => OPT_GUIDES,
            Part::Names => OPT_NAMES,
            Part::Numbers => OPT_NUMBERS,
            Part::Words => OPT_WORDS,
            Part::Lens => OPT_LENS,
        }
    }
}

/// Which parts of the picture are drawn, and how strongly: for a visitor who wants a
/// barer picture. None of it changes a run.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Parts {
    /// Each run's line in every chart, and its dots at the time shown: descent's solid,
    /// the flow's dashed.
    descent: bool,
    flow: bool,
    /// Each mode's pair of numbers (grey), the target's levels (green), the losses where
    /// learning can pause, the distances to the best maps of each rank: whether each is
    /// drawn, and how strongly, from faint to 1.
    pairs_on: bool,
    pairs: f32,
    target_on: bool,
    target: f32,
    levels_on: bool,
    levels: f32,
    near_on: bool,
    near: f32,
    /// The limit 2/η; from data, the floor, ½mσ² and the least on fresh samples; in the
    /// lens "kept", ‖D(0)‖ and a change in proportion to η.
    limit: bool,
    floor: bool,
    guides: bool,
    /// The names on the charts; the numbers along their axes; their titles, the key
    /// under the main chart and the notes under the lens's charts.
    names: bool,
    numbers: bool,
    words: bool,
    /// The lens: the chart beside the main one (under it on a narrow screen).
    lens: bool,
}

impl Parts {
    const FULL: Parts = Parts {
        descent: true,
        flow: true,
        pairs_on: true,
        pairs: 1.0,
        target_on: true,
        target: 1.0,
        levels_on: true,
        levels: 1.0,
        near_on: true,
        near: 1.0,
        limit: true,
        floor: true,
        guides: true,
        names: true,
        numbers: true,
        words: true,
        lens: true,
    };
    /// The runs' lines and their dots, in the main chart and the lens, and the handles
    /// (the time shown, the target's bars); nothing else.
    const BARE: Parts = Parts {
        pairs_on: false,
        target_on: false,
        levels_on: false,
        near_on: false,
        limit: false,
        floor: false,
        guides: false,
        names: false,
        numbers: false,
        words: false,
        ..Parts::FULL
    };

    /// A part's switch, and its slider's strength if it has one.
    fn knobs(&mut self, part: Part) -> (&mut bool, Option<&mut f32>) {
        match part {
            Part::Descent => (&mut self.descent, None),
            Part::Flow => (&mut self.flow, None),
            Part::Pairs => (&mut self.pairs_on, Some(&mut self.pairs)),
            Part::Target => (&mut self.target_on, Some(&mut self.target)),
            Part::Levels => (&mut self.levels_on, Some(&mut self.levels)),
            Part::Near => (&mut self.near_on, Some(&mut self.near)),
            Part::Limit => (&mut self.limit, None),
            Part::Floor => (&mut self.floor, None),
            Part::Guides => (&mut self.guides, None),
            Part::Names => (&mut self.names, None),
            Part::Numbers => (&mut self.numbers, None),
            Part::Words => (&mut self.words, None),
            Part::Lens => (&mut self.lens, None),
        }
    }

    /// How strongly a part is drawn: 0 while it is switched off; else its slider's
    /// strength, or 1 for a part without one.
    fn ink(&self, part: Part) -> f32 {
        let mut p = *self;
        match p.knobs(part) {
            (false, _) => 0.0,
            (true, k) => k.map_or(1.0, |k| *k),
        }
    }

    /// How strongly a part's name is written: in full while the part and the names are
    /// both drawn, else not at all.
    fn name_ink(&self, part: Part) -> f32 {
        if self.names && self.ink(part) > 0.0 {
            1.0
        } else {
            0.0
        }
    }

    /// What the folded part of the panel says beside its heading.
    fn note(&self) -> String {
        let off = Part::ALL.iter().filter(|p| self.ink(**p) == 0.0).count();
        if *self == Parts::FULL {
            String::new()
        } else if *self == Parts::BARE {
            "bare".to_string()
        } else if off == 0 {
            "fainter".to_string()
        } else {
            format!("{off} off")
        }
    }

    /// What a link adds for them: the letters of the parts switched off, and each slider
    /// short of full strength by its letter (nothing while everything is drawn in full,
    /// as the scene opens).
    fn link(&self) -> String {
        let mut p = *self;
        let mut off = String::new();
        let mut dim = Vec::new();
        for part in Part::ALL {
            let (on, k) = p.knobs(part);
            if !*on {
                off.push(part.letter());
            }
            if let Some(k) = k.filter(|k| **k < 1.0) {
                dim.push(format!("{}{k}", part.letter()));
            }
        }
        let mut out = String::new();
        if !off.is_empty() {
            out.push_str(&format!("&off={off}"));
        }
        if !dim.is_empty() {
            out.push_str(&format!("&dim={}", dim.join(",")));
        }
        out
    }

    /// Take up a part of a link that [`Parts::link`] writes; a letter it does not know,
    /// or a strength that is not a number, is passed over.
    fn take(&mut self, key: &str, value: &str) {
        match key {
            "off" => {
                for part in value.chars().filter_map(Part::by_letter) {
                    *self.knobs(part).0 = false;
                }
            }
            "dim" => {
                for item in value.split(',') {
                    let mut chars = item.chars();
                    let part = chars.next().and_then(Part::by_letter);
                    let k = chars.as_str().parse::<f32>().ok().filter(|k| k.is_finite());
                    if let (Some(part), Some(k)) = (part, k) {
                        if let (_, Some(strength)) = self.knobs(part) {
                            *strength = k.clamp(FAINTEST, 1.0);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// `color` drawn `k` times as strongly as it is (its opacity times k): itself at 1,
/// unseen in its place at 0.
fn dimmed(color: Color, k: f32) -> Color {
    if k >= 1.0 {
        color
    } else {
        color.a(color.0[3] as f32 / 255.0 * k.max(0.0))
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    setup: Setup,
    looking: Looking,
    /// Where the film stops (t), if it does not play from the start.
    stop: Option<f64>,
    /// The parts of the picture the caption points at: the experiment switches them on
    /// (and leaves every other switch as the visitor left it).
    needs: &'static [Part],
}

const fn values(v: [f64; 8]) -> [f64; MOST] {
    v
}

const BASE: Setup = Setup {
    kind: Kind::Target,
    n: 5,
    m: 5,
    h: 5,
    s: values([3.0, 1.8, 1.08, 0.648, 0.3888, 0.0, 0.0, 0.0]),
    dirs: 1,
    count: 20,
    noise: 0.5,
    begin: Begin::Random,
    size: 1e-3,
    ratio: 1.0,
    seed: 1,
    eta: 0.1,
};

const LOOK: Looking = Looking { lens: Lens::Loss, lines: Lines::Values, log: false };

const TRIALS: [Trial; 8] = [
    Trial { button: "one singular value after another", caption: r"From a start of size 0.001, the product's five singular values rise one after another, largest first, each slowly, then fast, then slowly again to its green level $s_k$. The flow (white) is half way at $t = 2.23$, 3.66, 6.66, 12.6 and 21.0; descent with $\eta = 0.1$ (cyan) 0.27 to 0.36 later. Those times are 6.5 to 8.2 times $1/s_k$. Grey: each mode's own pair of numbers from the scene on two weights, started from what the start leaves that mode to grow from once the modes before it are learned (Words): all five keep to theirs, half way within 0.003 of it. On a logarithmic time axis (“log $t$” over the chart) the rises come 0.21 to 0.28 decades apart.", setup: BASE, looking: LOOK, stop: None, needs: &[Part::Descent, Part::Flow, Part::Target, Part::Pairs] },
    Trial {
        button: "stairs in the loss",
        caption: r"Three modes far apart, $s = 3, 1, 0.3$, on a logarithmic time axis. The loss comes down in stairs and rests on each dashed level: within a tenth of $\tfrac12(s_2^2 + s_3^2) = 0.545$ from $t = 2.9$ to 7.2, and of $\tfrac12 s_3^2 = 0.045$ from 9.8 to 26.5 (the flow). On each step the product holds the first modes and none of the rest, and the weights almost nothing of the rest: near a point where the gradient is 0 and the loss still falls away in some direction, a saddle. The pale green curves show how close the run comes to those maps: $\tfrac12\|P - A_1\|^2$ dips under $10^{-7}$, $\tfrac12\|P - A_2\|^2$ under $3 \times 10^{-9}$.",
        setup: Setup { n: 3, m: 3, h: 3, s: values([3.0, 1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]), dirs: 2, seed: 2, ..BASE },
        looking: Looking { log: true, ..LOOK },
        stop: None,
        needs: &[Part::Descent, Part::Flow, Part::Levels, Part::Near, Part::Lens],
    },
    Trial { button: "a start ten times smaller", caption: r"The first experiment with every entry of the start ten times smaller, so its product a hundred times smaller. Each mode is half learned later, by 0.77, 1.28, 2.13, 3.55 and 5.92 for the flow: $\ln(10)/s_k$, to within 0.003. Each time the entries shrink tenfold the wait grows by another $\ln(10)/s_k$, not tenfold. The modes keep their order, and the gaps between them widen, the more the smaller the mode.", setup: Setup { size: 1e-4, ..BASE }, looking: LOOK, stop: None, needs: &[Part::Descent, Part::Flow] },
    Trial { button: "a large start", caption: r"A start of size 0.5 (step 0.02): three singular values are above half their target's from the start. No stairs: the loss is within a tenth of the first two dashed levels for at most 0.11 (from the first experiment's small start, 0.57 and 1.5), and the product comes near none of the best maps of lower rank ($\tfrac12\|P - A_k\|^2$ stays above 1.47, 0.33, 0.074 and 0.012 for $k = 1$ to 4; from the small start, under 0.008). In this lens: the imbalance is large, $\|D(0)\| = 2.39$; the flow keeps it (it moves by under $10^{-10}$, the error of the numerical method), descent moves it by 0.040, and over the steps tried that change grows in proportion to $\eta$. The run ends sharper than $2s_1 = 6$, at $S = 6.65$.", setup: Setup { size: 0.5, eta: 0.02, ..BASE }, looking: Looking { lens: Lens::Kept, ..LOOK }, stop: None, needs: &[Part::Descent, Part::Flow, Part::Target, Part::Levels, Part::Near, Part::Guides, Part::Lens] },
    Trial { button: "a narrow middle", caption: r"A hidden width of 2 for the five modes of the first experiment: the product can hold two. It learns the two largest as before and stops there: the loss ends on the last dashed level, $\tfrac12(s_3^2 + s_4^2 + s_5^2) = 0.869$, and the product at the best map of rank 2, with $\tfrac12\|P - A_2\|^2$ under $5 \times 10^{-6}$ at the end. In the grids, $P$ is $A$ without its finer detail. Any other map holding two of the modes exactly (the first and the third, say) has zero gradient too, but is a saddle.", setup: Setup { h: 2, ..BASE }, looking: Looking { lens: Lens::Matrices, ..LOOK }, stop: None, needs: &[Part::Descent, Part::Flow, Part::Levels, Part::Near, Part::Lens] },
    Trial { button: "stop early", caption: r"Six modes, two large ($s = 3, 2$) and four small, a hidden layer wide enough for all six, and the film stopped at $t = 6.2$. Descent's product is then within $\tfrac12\|P - A_2\|^2 = 4.4 \times 10^{-7}$ of the best map of rank 2, its other four singular values under 0.001, though nothing in the loss asks for a low rank: play on and it learns all six. Between two rises this run comes near the best map of each rank in turn: $\tfrac12\|P - A_k\|^2$ dips under 0.008 for every $k$.", setup: Setup { n: 6, m: 6, h: 6, s: values([3.0, 2.0, 0.6, 0.4, 0.3, 0.2, 0.0, 0.0]), ..BASE }, looking: Looking { lens: Lens::Matrices, ..LOOK }, stop: Some(6.2), needs: &[Part::Descent, Part::Near, Part::Lens] },
    Trial { button: "a step at the edge", caption: r"A step of $\eta = 0.35$, just over $1/s_1 = 1/3$. Every point of zero loss has $S \ge 2s_1 = 6$, more than $2/\eta = 5.71$, so descent can rest at none. It learns the four smaller modes as the flow does, but mode 1 ends hopping for ever between strengths 2.29 and 3.57 (around $s_1 = 3$), and the loss between 0.163 and 0.255 instead of falling to 0. Just under, with $\eta = 0.32$, descent settles where the flow does, at $S = 6.00 < 2/\eta = 6.25$.", setup: Setup { eta: 0.35, ..BASE }, looking: Looking { lens: Lens::Sharpness, ..LOOK }, stop: None, needs: &[Part::Descent, Part::Flow, Part::Target, Part::Limit, Part::Lens] },
    Trial {
        button: "from data: signal first, noise later",
        caption: r"Twenty noisy pairs ($\sigma = 0.5$) from a teacher of rank 2 ($s = 2, 1$; six inputs and outputs), on a logarithmic time axis. The training loss falls to its floor, 0.576. The loss on fresh samples (red) falls while the teacher's two modes are learned, is least, 0.937, near $t = 11$, then rises to 1.14 as the fit's smaller singular values (0.46, 0.38, 0.14: noise) switch on. Stopping there beats the end by 0.20; by 0.06 from a start of size 0.5, by 0.003 with 200 pairs, and by 0.005 with noise 0.1.",
        setup: Setup { kind: Kind::Data, n: 6, m: 6, h: 6, s: values([2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), count: 20, noise: 0.5, eta: 0.05, ..BASE },
        looking: Looking { lens: Lens::Data, log: true, ..LOOK },
        stop: None,
        needs: &[Part::Descent, Part::Flow, Part::Target, Part::Floor, Part::Lens],
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

/// The start the panel quotes for one layer larger than the other.
const LOPSIDED: Setup = Setup { ratio: 4.0, size: 0.25, eta: 0.02, ..BASE };

// ----- the film ------------------------------------------------------------------------

/// A run plays in this many seconds of the scene's time.
const FILM_SECONDS: f64 = 14.0;

/// The film of the two runs on their shared time axis: `Film` counts places in units of
/// `unit` (the earliest time a logarithmic axis shows), so that on its logarithmic clock
/// each decade of time takes as long as the next.
#[derive(Clone, Copy, Debug)]
struct Clock {
    film: Film,
    unit: f64,
}

impl Clock {
    fn new(end: f64, unit: f64, log: bool) -> Clock {
        let unit = if unit.is_finite() && unit > 0.0 { unit } else { 1.0 };
        let places = end / unit;
        Clock { film: if log { Film::log(places, FILM_SECONDS) } else { Film::new(places, FILM_SECONDS) }, unit }
    }

    /// The time shown.
    fn now(&self) -> f64 {
        self.film.at() * self.unit
    }

    fn seek(&mut self, t: f64) {
        self.film.seek(t / self.unit);
    }

    /// The same film for a run of another length or on another kind of clock, the time
    /// shown and whether it plays kept.
    fn remade(&self, end: f64, unit: f64, log: bool) -> Clock {
        let mut c = Clock::new(end, unit, log);
        c.seek(self.now());
        c.film.playing = self.film.playing && !c.film.ended();
        c
    }
}

// ----- the scene ---------------------------------------------------------------------

pub struct ProdN {
    setup: Setup,
    looking: Looking,
    /// What is drawn of the picture (none of it changes a run either).
    parts: Parts,
    problem: Problem,
    descent: Run,
    flow: Run,
    sweep: Sweep,
    clock: Clock,
    look: Look,
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
    /// A handle is held.
    dragging: bool,
    /// The handle each bar of the target is held by (a bar dragged past another takes
    /// its handle with it).
    ids: [u32; MOST],
    /// Where the film is to stop as it plays (an experiment's).
    stop: Option<f64>,
    /// A bar of the target is held: the runs are worked out afresh when it is let go.
    holding: bool,
    /// Each mode's pair of numbers, its product at the flow's times (worked out once for
    /// each problem: they are drawn in every frame).
    pairs: Vec<Vec<f64>>,
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Look {
    ranges: Glide,
    labels: [Labels; 6],
    axes: [Axis; 14],
    moving: bool,
}

// (the charts' ranges, as places in the list `Look::ranges` glides)
const X0: usize = 0;
const X1: usize = 1;
const MAIN: usize = 2;
const LOSS: usize = 4;
const SHARP: usize = 6;
const R_KEPT: usize = 8;
const DATA: usize = 10;
const COUNT: usize = 12;
const SWEPT: usize = 13;
const RANGES: usize = 17;

// (which `Labels` and `Axis` each chart has)
const L_BARS: usize = 0;
const L_LENS: usize = 2;
const L_LENS2: usize = 3;
const A_MAIN: usize = 0;
const A_LOSS: usize = 2;
const A_SHARP: usize = 4;
const A_KEPT: usize = 6;
const A_DATA: usize = 8;
const A_COUNT: usize = 10;
const A_SWEEP: usize = 12;

impl ProdN {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> ProdN {
        let setup = Setup::base();
        let problem = Problem::of(setup);
        let (descent, flow) = (Run::new(&problem, false), Run::new(&problem, true));
        let clock = Clock::new(problem.end, problem.early, false);
        let mut s = ProdN { setup, looking: LOOK, parts: Parts::FULL, problem, descent, flow, sweep: Sweep::default(), clock, look: Look::default(), canvas: None, dragging: false, ids: std::array::from_fn(|k| k as u32), stop: None, holding: false, pairs: Vec::new() };
        s.pairs = s.pair_curves();
        s.set_up(OPENING);
        s
    }

    /// Set up experiment k: every setting it depends on, and the film from the start.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.setup = t.setup.kept();
        self.looking = t.looking;
        // (what is drawn stays as the visitor left it, but for what the caption points at)
        for part in t.needs {
            *self.parts.knobs(*part).0 = true;
        }
        self.refresh();
        // (a new experiment is drawn on its own axes at once: its runs start again anyway)
        self.canvas = None;
        self.clock = Clock::new(self.problem.end, self.problem.early, self.looking.log);
        self.clock.film.play();
        self.stop = t.stop;
    }

    /// Bring the problem and the runs up to date with the settings: a changed setting
    /// starts the runs again (the film keeps its time).
    fn refresh(&mut self) {
        self.setup = self.setup.kept();
        if self.problem.setup != self.setup {
            self.problem = Problem::of(self.setup);
            self.descent = Run::new(&self.problem, false);
            self.flow = Run::new(&self.problem, true);
            self.pairs = self.pair_curves();
        }
        self.clock = self.clock.remade(self.problem.end, self.problem.early, self.looking.log);
    }

    /// Each mode's pair of numbers, its product at the flow's times (`Pair::flow`).
    fn pair_curves(&self) -> Vec<Vec<f64>> {
        (0..self.problem.rank().min(self.setup.h)).map(|k| self.flow.times.iter().map(|&t| self.problem.pair_at(k, t)).collect()).collect()
    }

    /// The time up to which both runs have been worked out.
    fn ready(&self) -> f64 {
        self.descent.ready().min(self.flow.ready()).min(self.problem.end)
    }

    fn computing(&self) -> bool {
        !(self.descent.done() && self.flow.done()) || (self.looking.lens == Lens::Kept && !self.sweep.done(&self.problem))
    }

    /// The work of a frame: the runs as far as the budget allows, and the film on.
    fn advance(&mut self, dt: f32, real_dt: f32) {
        let budget = crate::clock::frame_budget(real_dt, 0.006);
        self.descent.work(&self.problem, &budget);
        if !budget.spent() || self.flow.samples.is_empty() {
            self.flow.work(&self.problem, &budget);
        }
        if self.looking.lens == Lens::Kept && self.descent.done() && self.flow.done() && !budget.spent() {
            self.sweep.work(&self.problem, &budget);
        }
        let was = self.clock.now();
        self.clock.film.advance(dt);
        // (an experiment's film stops where it is to, the first time it gets there)
        if let Some(stop) = self.stop {
            if was <= stop && self.clock.now() >= stop {
                self.clock.seek(stop);
                self.clock.film.pause();
                self.stop = None;
            } else if !self.clock.film.playing {
                self.stop = None;
            }
        }
        // (the film waits for the work: it goes no further than the runs have been worked
        // out, but is not pulled back when they start again)
        let ready = self.ready();
        if self.clock.now() > ready && self.clock.now() > was {
            self.clock.seek(ready.max(was));
        }
    }

    /// Finish all the work at once (the tests).
    #[cfg(test)]
    fn finish(&mut self) {
        self.descent.finish(&self.problem);
        self.flow.finish(&self.problem);
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        while !self.sweep.done(&self.problem) {
            self.sweep.work(&self.problem, &unlimited);
        }
    }

    /// A time axis value: t, or log₁₀ t.
    fn tx(&self, t: f64) -> f64 {
        if self.looking.log {
            t.max(1e-12).log10()
        } else {
            t
        }
    }

    /// The value the main chart draws of a sample for mode k.
    fn value(&self, s: &Sample, k: usize) -> f64 {
        match self.looking.lines {
            Lines::Values => s.sv.get(k).copied().unwrap_or(f64::NAN),
            Lines::Strengths => s.st.get(k).copied().unwrap_or(f64::NAN),
        }
    }

    /// The ranges the charts glide to.
    fn goals(&self) -> [f32; RANGES] {
        let p = &self.problem;
        let mut g = [0.0f32; RANGES];
        // (the time axis reaches to a round time at or after the run's end, so that it
        // changes seldom while a setting is dragged)
        let (x0, x1) = if self.looking.log { (ladder_down(p.early).log10(), ladder(p.end).log10()) } else { (0.0, ladder(p.end)) };
        g[X0] = x0 as f32;
        g[X1] = x1 as f32;
        // the main chart: up to the largest of the goal's values and the product's
        let top = |r: &Run| r.samples.iter().map(|s| s.sv.first().copied().unwrap_or(0.0)).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let teacher = if p.setup.kind == Kind::Data { p.setup.s[0] } else { 0.0 };
        let most = p.modes.s.first().copied().unwrap_or(0.0).max(teacher).max(top(&self.descent).min(3.0 * S_MAX)).max(top(&self.flow).min(3.0 * S_MAX));
        let low = match self.looking.lines {
            Lines::Values => 0.0,
            Lines::Strengths => {
                let least = |r: &Run| r.samples.iter().flat_map(|s| s.st.iter().copied()).filter(|v| v.is_finite()).fold(0.0, f64::min);
                -ladder(-least(&self.descent).min(least(&self.flow)).max(-3.0 * S_MAX) * 1.08)
            }
        };
        g[MAIN] = low as f32;
        g[MAIN + 1] = ladder(most.max(0.5) * 1.1) as f32;
        // the loss: seven decades down from the start (from data, down to the floor)
        let l0 = p.start_loss().max(p.levels.first().copied().unwrap_or(0.0)).max(1e-9);
        let hi = (l0.log10() + 0.15).ceil();
        let lo = match p.setup.kind {
            Kind::Target => hi - 7.0,
            Kind::Data => (p.least().max(1e-9).log10() - 0.3).floor(),
        };
        g[LOSS] = lo as f32;
        g[LOSS + 1] = hi as f32;
        // the sharpness: from half the least met to above both 2/η and the most met
        let sharp = |r: &Run| r.samples.iter().map(|s| s.sharp).filter(|v| v.is_finite() && *v > 0.0).fold((f64::INFINITY, 0.0f64), |a, v| (a.0.min(v), a.1.max(v)));
        let (a, b) = (sharp(&self.descent), sharp(&self.flow));
        let least = a.0.min(b.0).min(p.flattest() / 2.0).max(1e-6);
        let limit = 2.0 / p.setup.eta;
        let most = a.1.max(b.1).min(1e6).max(limit).max(p.flattest());
        g[SHARP] = (least.log10() - 0.15).floor() as f32;
        g[SHARP + 1] = (most.log10() + 0.15).ceil() as f32;
        // the change in the imbalance: from rounding up to the most of either run or of
        // the start's own imbalance
        let kept = |r: &Run| r.samples.iter().map(|s| s.kept).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let d0 = p.d0.square().sqrt();
        let most = kept(&self.descent).max(kept(&self.flow)).max(d0).max(1e-12);
        g[R_KEPT + 1] = (most.log10() + 0.3).ceil() as f32;
        g[R_KEPT] = g[R_KEPT + 1] - 14.0;
        // from data: the two losses
        let fresh = |r: &Run| r.samples.iter().map(|s| s.fresh.max(s.loss)).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let floor = p.least().max(1e-6);
        g[DATA] = ((floor * 0.85).log10() * 10.0).floor() as f32 / 10.0;
        g[DATA + 1] = ((fresh(&self.descent).max(fresh(&self.flow)).min(1e6).max(floor * 2.0) * 1.1).log10() * 10.0).ceil() as f32 / 10.0;
        g[COUNT] = p.rank().max(1) as f32;
        // the sweep: the steps tried, and the changes measured
        let etas = Sweep::etas(p);
        g[SWEPT] = (etas[0].log10() - 0.2) as f32;
        g[SWEPT + 1] = (etas[SWEEP.len() - 1].log10() + 0.2) as f32;
        let changes: Vec<f64> = self.sweep.change.iter().flatten().copied().filter(|c| c.is_finite() && *c > 0.0).collect();
        let (clo, chi) = changes.iter().fold((f64::INFINITY, 0.0f64), |a, c| (a.0.min(*c), a.1.max(*c)));
        let (clo, chi) = if changes.is_empty() { (1e-6, 1.0) } else { (clo, chi) };
        g[SWEPT + 2] = (clo.log10() - 0.3).floor() as f32;
        g[SWEPT + 3] = (chi.log10() + 0.3).ceil() as f32;
        g
    }
}

/// The round value at or below `x` from the same ladder as [`ladder`].
fn ladder_down(x: f64) -> f64 {
    if !(x.is_finite() && x > 0.0) {
        return 1.0;
    }
    let power = 10f64.powf(x.log10().floor());
    let lead = x / power;
    let step = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0].into_iter().rev().find(|v| *v <= lead + 1e-9).unwrap_or(1.0);
    step * power
}

/// The round value at or above `x` from a ladder (1, 1.2, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6,
/// 7, 8 times a power of ten), so that a chart's top changes seldom while its data move.
fn ladder(x: f64) -> f64 {
    if !(x.is_finite() && x > 0.0) {
        return 1.0;
    }
    let power = 10f64.powf(x.log10().floor());
    let lead = x / power;
    let step = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0].into_iter().find(|v| *v >= lead - 1e-9).unwrap_or(10.0);
    step * power
}

// ----- the layout ------------------------------------------------------------------------

/// Where everything goes in a window (logical pixels from its top-left corner).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the main chart: the window is too small for the rest.
    compact: bool,
    text: f32,
    small: f32,
    /// The film's buttons: play or pause, one step, from the start, the kind of time axis.
    film: [Rect; 4],
    /// The line that says when the film is.
    status: Vec2,
    tabs: [Rect; 5],
    /// The main chart's plot, the strip of the target's bars beside it, and its key.
    main: Rect,
    bars: Rect,
    key: (Vec2, f32),
    /// The lens's whole area.
    lens: Rect,
}

/// Room round a chart's plot: for the numbers at its left, its title and the axis's name
/// above, and the time's numbers and name below.
const LEFT: f32 = 44.0;
const ABOVE: f32 = 44.0;
const BELOW: f32 = 34.0;

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 820.0;
        let (text, small) = if narrow { (12.0, 10.5) } else { (13.0, 11.5) };
        let side = if narrow { 10.0 } else { 18.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 10.0 };
        let bh = if narrow { 24.0 } else { 26.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(-20.0, -20.0, -19.0, -19.0);
        let four = |v: Vec<Rect>| -> [Rect; 4] { std::array::from_fn(|i| v.get(i).copied().unwrap_or(none)) };
        let five = |v: Vec<Rect>| -> [Rect; 5] { std::array::from_fn(|i| v.get(i).copied().unwrap_or(none)) };
        let mut lay = Layout {
            view,
            narrow,
            compact: false,
            text,
            small,
            film: [none; 4],
            status: Vec2::new(side, top + bh + 8.0),
            tabs: [none; 5],
            main: none,
            bars: none,
            key: (Vec2::new(side, view.y), 1.0),
            lens: none,
        };
        let key_lines = 2.0;
        if view.y - top < 420.0 || view.x < 300.0 {
            // the main chart alone, with the film's buttons if there is room
            lay.compact = true;
            let mut y = top;
            if view.y - top >= 200.0 && view.x >= 240.0 {
                lay.film = four(plot::even_row(4, side, view.x - side, top, bh, 4.0));
                y += bh + 8.0;
            }
            lay.status = Vec2::new(side, y);
            lay.main = r(side + LEFT - 6.0, y + text + 6.0 + ABOVE, view.x - side - 52.0, view.y - BELOW);
            lay.bars = r(lay.main.1.x + 6.0, lay.main.0.y, lay.main.1.x + 32.0, lay.main.1.y);
            return lay;
        }
        if !narrow {
            let split = side + (view.x - 2.0 * side) * 0.54;
            lay.film = four(plot::even_row(4, side, side + (split - side - 10.0).min(460.0), top, bh, 6.0));
            lay.tabs = five(plot::even_row(5, split + 24.0, view.x - side, top, bh, 6.0));
            lay.status = Vec2::new(side, top + bh + 10.0);
            let y0 = lay.status.y + text + 8.0 + ABOVE;
            let key_h = key_lines * (small + 6.0) + 4.0;
            let y1 = view.y - BELOW - key_h - 8.0;
            lay.main = r(side + LEFT, y0, split - 96.0, y1);
            lay.bars = r(lay.main.1.x + 12.0, y0, lay.main.1.x + 40.0, y1);
            lay.key = (Vec2::new(side, y1 + BELOW + 2.0), split - side);
            lay.lens = r(split + 24.0, top + bh + 10.0, view.x - side, view.y - 6.0);
        } else {
            lay.film = four(plot::even_row(4, side, view.x - side, top, bh, 5.0));
            lay.status = Vec2::new(side, top + bh + 8.0);
            let y0 = lay.status.y + text + 6.0 + ABOVE;
            let h = ((view.y - y0) * 0.36).max(80.0);
            lay.main = r(side + LEFT - 6.0, y0, view.x - side - 66.0, y0 + h);
            lay.bars = r(lay.main.1.x + 8.0, y0, lay.main.1.x + 34.0, y0 + h);
            lay.key = (Vec2::new(side, lay.main.1.y + BELOW - 4.0), view.x - 2.0 * side);
            let tabs_y = lay.key.0.y + key_lines * (small + 6.0) + 6.0;
            lay.tabs = five(plot::even_row(5, side, view.x - side, tabs_y, bh, 4.0));
            lay.lens = r(side, tabs_y + bh + 8.0, view.x - side, view.y - 6.0);
        }
        lay
    }
}

// ----- colours and kinds of line -----------------------------------------------------------

/// The pairs of numbers of `prod1` each mode is compared with.
const PAIR: Color = pal::MUTED;
/// The distances to the best maps of each rank, in the loss's lens.
const NEAR: Color = Color::hex(0x8FD9C4);

/// The lines whose number changes or which come and go, each kind on its own: the main
/// chart's descent, flow (dashed), pairs and levels (dashed); the marks of the time shown
/// and the bars; the lens's lines (solid, dashed, its extra solid ones, its levels
/// dashed); the labels' leaders; the line of the lens's second chart.
const K_DESC: u8 = OWN;
const K_FLOW: u8 = OWN + 1;
const K_PAIR: u8 = OWN + 2;
const K_LEVEL: u8 = OWN + 3;
const K_NOW: u8 = OWN + 4;
const K_BARS: u8 = OWN + 5;
const K_L1: u8 = OWN + 6;
const K_L2: u8 = OWN + 7;
const K_L3: u8 = OWN + 8;
const K_L4: u8 = OWN + 9;
const K_LEAD: u8 = OWN + 10;
const K_SECOND: u8 = OWN + 11;
/// The kinds of dot: the main chart's values now (descent's, then the flow's), the lens's.
const D_MAIN: u8 = 0;
const D_FLOW: u8 = 1;
const D_LENS: u8 = 2;
const D_LENS2: u8 = 3;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, K_DESC, K_FLOW, K_PAIR, K_LEVEL, K_NOW, K_BARS, K_L1, K_L2, K_L3, K_L4, K_LEAD, K_SECOND],
        &[MARKS, K_FLOW, K_LEVEL, K_L2, K_L4],
        &[D_MAIN, D_FLOW, D_LENS, D_LENS2],
    );
}

/// A run's line shown as far as place `upto` in its list, dashed: every point of the list
/// in every frame and none of them moving as the reveal goes on (the stretch being
/// crossed fades in, as `Plot::reveal` with `fade` shows one), those not yet reached and
/// those beyond the chart unseen (pressed against its edge), so that the batch keeps its
/// count and `eidos motion` can follow it.
#[allow(clippy::too_many_arguments)]
fn dashed_reveal(f: &mut Frame, p: &Plot, kind: u8, pts: &[(f64, f64)], upto: f64, width: f32, color: Color) {
    if pts.is_empty() || p.tiny() {
        return;
    }
    let (lo, hi) = p.rect;
    let reached = if upto.is_nan() { -1.0 } else { upto };
    let placed: Vec<(Vec3, Color)> = pts
        .iter()
        .enumerate()
        .map(|(j, &(x, y))| {
            let at = p.at(x, y);
            let inside = at.is_finite() && plot::within(at, p.rect, 0.5);
            let seen = if !inside {
                0.0
            } else if j as f64 <= reached {
                1.0
            } else {
                (reached + 1.0 - j as f64).clamp(0.0, 1.0) as f32
            };
            let at = if at.is_finite() { at.max(lo).min(hi) } else { lo };
            (f.hud(at), color.a(color.0[3] as f32 / 255.0 * seen))
        })
        .collect();
    let batch = plot::apart(f, kind, true);
    batch.brk();
    for (q, c) in placed {
        batch.push(q, width, c);
    }
    batch.brk();
}

/// A line straight across a chart at y, always drawn (unseen beyond the chart), so that
/// its batch keeps its count.
fn level_line(f: &mut Frame, p: &Plot, kind: u8, y: f64, dashed: bool, width: f32, color: Color) {
    let at = p.px_y(y);
    let seen = at.is_finite() && at >= p.rect.0.y - 0.5 && at <= p.rect.1.y + 0.5;
    let y = if at.is_finite() { at.max(p.rect.0.y).min(p.rect.1.y) } else { p.rect.1.y };
    let (a, b) = (f.hud(Vec2::new(p.rect.0.x, y)), f.hud(Vec2::new(p.rect.1.x, y)));
    let c = if seen { color } else { color.a(0.0) };
    plot::apart(f, kind, dashed).segment(a, b, width, c);
}

/// The same up the chart at x.
fn upright_line(f: &mut Frame, p: &Plot, kind: u8, x: f64, width: f32, color: Color) {
    let at = p.px_x(x);
    let seen = at.is_finite() && at >= p.rect.0.x - 0.5 && at <= p.rect.1.x + 0.5;
    let x = if at.is_finite() { at.max(p.rect.0.x).min(p.rect.1.x) } else { p.rect.0.x };
    let (a, b) = (f.hud(Vec2::new(x, p.rect.0.y)), f.hud(Vec2::new(x, p.rect.1.y)));
    let c = if seen { color } else { color.a(0.0) };
    plot::apart(f, kind, false).segment(a, b, width, c);
}

/// A number for a label or a sentence, to three figures (markup, to go between dollars).
fn n3(v: f64) -> String {
    num_sig(v, 3)
}

/// The same without the zeros at its end: a setting.
fn short(v: f64) -> String {
    num_short(v, 3)
}

// ----- the frame ---------------------------------------------------------------------------

impl Scene for ProdN {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.clock.film.playing || self.computing() || self.look.moving || self.dragging
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("the green bars beside the chart: drag up or down    the time shown: drag its dot along the top of the chart    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
    }

    fn link(&self) -> Option<String> {
        self.state_link()
    }

    fn open_link(&mut self, state: &str) {
        self.take_link(state);
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        self.dragging = false;
        if !tiny {
            self.buttons(f, &lay);
        }
        self.advance(f.dt, f.real_dt);
        let goal = self.goals();
        let snap = self.canvas != Some(lay.view) || self.look.ranges.shown.len() != RANGES;
        let mut moving = if snap {
            self.look.ranges.snap(&goal);
            false
        } else {
            self.look.ranges.follow(&goal, f.real_dt, false)
        };
        if tiny {
            self.look.moving = moving;
            return;
        }
        self.canvas = Some(lay.view);
        self.status(f, &lay);
        moving |= self.draw_main(f, &lay, &goal);
        if !lay.compact && self.parts.lens {
            moving |= match self.looking.lens {
                Lens::Loss => self.draw_loss(f, &lay, &goal),
                Lens::Matrices => self.draw_matrices(f, &lay, &goal),
                Lens::Sharpness => self.draw_sharpness(f, &lay, &goal),
                Lens::Kept => self.draw_kept(f, &lay, &goal),
                Lens::Data => self.draw_data(f, &lay, &goal),
            };
        }
        self.look.moving = moving;
    }
}

impl ProdN {
    /// The buttons over the picture: the film's, and the lenses.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        if plot::button(f, lay.film[0], self.clock.film.word(), size, false) {
            self.clock.film.click();
        }
        if plot::button(f, lay.film[1], if lay.narrow { "step" } else { "one step" }, size, false) {
            self.clock.film.pause();
            let t = self.clock.now() + self.setup.eta;
            self.clock.seek(t.min(self.ready()));
        }
        if plot::button(f, lay.film[2], if lay.narrow { "restart" } else { "from the start" }, size, false) {
            self.clock.film.restart();
        }
        if plot::button(f, lay.film[3], if lay.narrow { r"log $t$" } else { r"time: log $t$" }, size, self.looking.log) {
            self.looking.log = !self.looking.log;
            self.refresh();
        }
        // (a tab is lit while its lens is shown; a click on one shows it, the lens brought
        // back if it was switched off)
        for (k, lens) in Lens::ALL.into_iter().enumerate() {
            if plot::button(f, lay.tabs[k], if lay.narrow { lens.short() } else { lens.word() }, size, self.parts.lens && self.looking.lens == lens) {
                self.looking.lens = lens;
                self.parts.lens = true;
            }
        }
    }

    /// The line that says when the film is.
    fn status(&mut self, f: &mut Frame, lay: &Layout) {
        let t = self.clock.now();
        let step = (t / self.setup.eta + 1e-9).floor().max(0.0) as usize;
        let mut words = format!(r"$t = {}$: step {} of descent ($\eta = {}$)", num(t, 2), num_count(step), short(self.setup.eta));
        if self.computing() && self.ready() < self.problem.end {
            words.push_str(" · working it out");
        }
        if let Some(k) = self.descent.thrown.filter(|_| self.problem.sound) {
            words.push_str(&format!(" · descent is thrown off after {} steps", num_count(k)));
        }
        if let Some(at) = self.flow.stopped {
            words.push_str(&format!(r" · the flow is too stiff here to follow past $t = {}$", num(at, 2)));
        }
        f.text_px(lay.status, words, lay.text, pal::TEXT.a(0.9), Align2::LEFT_TOP);
    }

    /// The value drawn for mode k at place `place` of a run (between samples, on the
    /// straight line between them).
    fn value_at(&self, run: &Run, k: usize, place: f64) -> f64 {
        let n = run.samples.len();
        if n == 0 || place.is_nan() || place < 0.0 {
            return f64::NAN;
        }
        let i = (place.floor() as usize).min(n - 1);
        let share = place - i as f64;
        let a = self.value(&run.samples[i], k);
        match run.samples.get(i + 1) {
            Some(next) if share > 0.0 => a + (self.value(next, k) - a) * share,
            _ => a,
        }
    }

    /// The time axis along the bottom of a chart.
    fn time_axis(&mut self, f: &mut Frame, p: &Plot, axis: usize, goal: &[f32; RANGES], name: &str, size: f32) {
        let g = [goal[X0] as f64, goal[X1] as f64];
        if self.looking.log {
            self.look.axes[axis].log_x(f, p, g, name, size);
        } else {
            self.look.axes[axis].x(f, p, g, name, size);
        }
    }

    /// A chart's two axes: as `axes` draws them, with their ticks, numbers and names, or
    /// with the numbers switched off, their lines alone (where the axes draw theirs).
    fn axes(&mut self, f: &mut Frame, p: &Plot, axes: impl FnOnce(&mut ProdN, &mut Frame)) {
        if self.parts.numbers {
            axes(self, f);
        } else if !p.tiny() {
            let (min, max) = p.rect;
            plot::line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
            plot::line_of(f, AXES, min, Vec2::new(min.x, max.y), 1.0, pal::DIM.a(0.8));
        }
    }

    /// Descent's line for one quantity, as far as the time shown: the least and the
    /// greatest of its values in each column of pixels (`Plot::envelope`), so that a run
    /// that hops from step to step shows as the band it fills.
    #[allow(clippy::too_many_arguments)]
    fn descent_line(&self, f: &mut Frame, p: &Plot, kind: u8, value: impl Fn(&Sample) -> f64, width: f32, color: Color) {
        let xs: Vec<f64> = self.descent.samples.iter().map(|s| self.tx(s.t)).collect();
        let values: Vec<f64> = self.descent.samples.iter().map(value).collect();
        let upto = self.descent.place(self.clock.now());
        p.envelope(f, kind, &values, |i| xs.get(i).copied().unwrap_or(f64::NAN), upto, width, color);
    }

    /// A run's points for one quantity, in the charts' units of time.
    fn series(&self, run: &Run, value: impl Fn(&Sample) -> f64) -> Vec<(f64, f64)> {
        run.samples.iter().map(|s| (self.tx(s.t), value(s))).collect()
    }

    /// The main chart: the product's singular values (or strengths) against time, with the
    /// target's as levels, the pairs of numbers each mode is compared with, the time shown
    /// (a handle), and the target's bars beside it. Says whether a label still glides.
    fn draw_main(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let p = Plot::new(lay.main, [g(X0), g(X1)], [g(MAIN), g(MAIN + 1)]);
        if p.tiny() {
            return false;
        }
        let (size, text) = (lay.small, lay.text);
        let r = self.problem.rank();
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, (lay.bars.1.x - p.rect.1.x) + 54.0);
        let title = match self.looking.lines {
            Lines::Values => r"the product's singular values $\sigma_k(W_1 W_2)$",
            Lines::Strengths => r"the product's strengths $u_k^\top W_1 W_2\, v_k$ in the target's modes",
        };
        let can = self.setup.h.min(r);
        if self.parts.words {
            p.title(f, title, text);
            let held = match self.setup.kind {
                Kind::Target => format!("the target has {} modes; the product can hold {can} ($h = {}$)", count_nonzero(&self.problem.modes.s), self.setup.h),
                Kind::Data => format!("levels: the least-squares fit's $s_k$; the product can hold {can} ($h = {}$)", self.setup.h),
            };
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), held, size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        let time_name = if lay.narrow { r"time $t$" } else { r"time $t$ (step $k$ of descent is at $t = k\eta$)" };
        self.axes(f, &p, |s, f| {
            s.time_axis(f, &p, A_MAIN, goal, time_name, size);
            s.look.axes[A_MAIN + 1].y(f, &p, [goal[MAIN] as f64, goal[MAIN + 1] as f64], "", size);
        });
        // the goal's values, across (for a target, where its bars are: they move with a
        // bar that is held)
        for k in 0..r {
            let level = if self.setup.kind == Kind::Target { self.setup.s.get(k).copied().unwrap_or(0.0) } else { self.problem.modes.s[k] };
            level_line(f, &p, K_LEVEL, level, true, 1.2, dimmed(TARGET.a(0.6), self.parts.ink(Part::Target)));
        }
        let now = self.clock.now();
        let (pd, pf) = (self.descent.place(now), self.flow.place(now));
        let (descent, flow) = (self.parts.ink(Part::Descent), self.parts.ink(Part::Flow));
        // the pairs of numbers, each mode's own (for the modes the product can hold)
        for k in 0..r.min(self.setup.h) {
            let curve = self.pairs.get(k).map_or(&[][..], Vec::as_slice);
            let pts: Vec<(f64, f64)> = self.flow.times.iter().zip(curve).map(|(&t, &v)| (self.tx(t), v)).collect();
            let upto = self.flow.place(now.min(self.flow.ready()));
            let upto = if self.flow.samples.is_empty() { -1.0 } else { upto };
            p.reveal(f, K_PAIR, &pts, upto, false, 220, 1.3, dimmed(PAIR.a(0.9), self.parts.ink(Part::Pairs)));
        }
        // the flow, dashed, and descent
        for k in 0..r {
            let pts = self.series(&self.flow, |s| self.value(s, k));
            dashed_reveal(f, &p, K_FLOW, &pts, pf, 1.6, dimmed(FLOW.a(0.9), flow));
        }
        for k in 0..r {
            self.descent_line(f, &p, K_DESC, |s| self.value(s, k), 2.2, dimmed(DESCENT, descent));
        }
        // the time shown, and the values there
        let x = self.tx(now);
        upright_line(f, &p, K_NOW, x, 1.0, pal::TEXT.a(0.35));
        let dots: Vec<(f64, f64)> = (0..r).map(|k| (x, self.value_at(&self.descent, k, pd))).collect();
        p.dots(f, D_MAIN, &dots, 7.0, dimmed(DESCENT, descent));
        let dots: Vec<(f64, f64)> = (0..r).map(|k| (x, self.value_at(&self.flow, k, pf))).collect();
        p.dots(f, D_FLOW, &dots, 4.0, dimmed(FLOW, flow));
        if let Some((to, _)) = p.handle(f, 1, x.max(p.x[0]).min(p.x[1]), p.y[1], pal::TEXT) {
            let t = if self.looking.log { 10f64.powf(to) } else { to };
            self.clock.film.pause();
            self.clock.seek(t.min(self.ready()));
            self.dragging = true;
        }
        self.draw_key(f, lay);
        self.draw_bars(f, lay, &p)
    }

    /// The key under the main chart. (Switched off with the words, its lines are drawn
    /// unseen in their places, so that the batch they share keeps its count.)
    fn draw_key(&mut self, f: &mut Frame, lay: &Layout) {
        let ink = self.parts.ink(Part::Words);
        let ((at, width), size) = (lay.key, lay.small);
        let entries: [(Color, bool, String); 4] = [
            (DESCENT, false, format!(r"descent, $\eta = {}$", short(self.setup.eta))),
            (FLOW, true, "flow".to_string()),
            (PAIR, false, if lay.narrow { "its pair of numbers".to_string() } else { "each mode's pair of numbers (as in the scene on two weights)".to_string() }),
            (TARGET, true, match self.setup.kind {
                Kind::Target => r"the target's $s_k$".to_string(),
                Kind::Data => r"the fit's $s_k$".to_string(),
            }),
        ];
        let mut x = at.x;
        let mut y = at.y + size * 0.5 + 2.0;
        for (color, dashed, words) in entries.iter() {
            let w = f.text_size(words, size).x + 34.0;
            if x + w > at.x + width && x > at.x {
                x = at.x;
                y += size + 6.0;
            }
            let (a, b) = (Vec2::new(x, y), Vec2::new(x + 20.0, y));
            if *dashed {
                plot::dashed_of(f, MARKS, a, b, 1.6, dimmed(*color, ink));
            } else {
                plot::line_of(f, MARKS, a, b, 2.0, dimmed(*color, ink));
            }
            if ink > 0.0 {
                f.text_px(Vec2::new(x + 26.0, y), words.as_str(), size, pal::DIM, Align2::LEFT_CENTER);
            }
            x += w;
        }
    }

    /// The target's singular values (the teacher's, from data) as bars beside the main
    /// chart, at the levels they set: drag one up or down.
    fn draw_bars(&mut self, f: &mut Frame, lay: &Layout, main: &Plot) -> bool {
        let strip = Plot::new(lay.bars, [0.0, 1.0], main.y);
        if strip.tiny() && lay.bars.1.x - lay.bars.0.x < 6.0 {
            return false;
        }
        let r = self.setup.rank();
        let mut labels = Vec::new();
        if self.setup.kind == Kind::Data && self.parts.names {
            f.text_px(Vec2::new(lay.bars.0.x - 4.0, lay.bars.0.y - 6.0), "teacher", lay.small, TARGET, Align2::LEFT_BOTTOM);
        }
        // (names switched off are drawn unseen, keeping their places)
        let ink = dimmed(TARGET, self.parts.name_ink(Part::Names));
        plot::line_of(f, K_BARS, Vec2::new((lay.bars.0.x + lay.bars.1.x) * 0.5, lay.bars.0.y), Vec2::new((lay.bars.0.x + lay.bars.1.x) * 0.5, lay.bars.1.y), 1.0, TARGET.a(0.25));
        let mut grabbed = None;
        for k in 0..r {
            let v = self.setup.s[k];
            let y = strip.px_y(v);
            if !(y.is_finite() && y >= lay.bars.0.y - 0.5 && y <= lay.bars.1.y + 0.5) {
                continue;
            }
            plot::line_of(f, K_BARS, Vec2::new(lay.bars.0.x, y), Vec2::new(lay.bars.1.x, y), 3.0, TARGET);
            if let Some((_, to)) = strip.handle(f, 10 + self.ids[k], 0.5, v, TARGET) {
                grabbed = Some((k, to));
            }
            // (the bars at 0 share one label)
            let zero = v <= 0.0;
            if zero && k > 0 && self.setup.s[k - 1] <= 0.0 {
                continue;
            }
            let last = (k..r).take_while(|&j| self.setup.s[j] <= 0.0).last().unwrap_or(k);
            let name = match (self.setup.kind, zero && last > k) {
                (Kind::Target, false) => format!("$s_{{{}}}$", k + 1),
                (Kind::Target, true) => format!("$s_{{{}}}$ to $s_{{{}}}$: 0", k + 1, last + 1),
                (Kind::Data, _) => format!("${}$", short(v)),
            };
            labels.push(Label::new(Vec2::new(lay.bars.1.x + 5.0, y), Align2::LEFT_CENTER, name, ink).key(Tag("bar", k as u32)).leader(Vec2::new(lay.bars.1.x + 1.0, y)));
        }
        // (while a bar is held only it and its level move; the runs are worked out
        // afresh when it is let go, rather than started again in every frame)
        if let Some((k, to)) = grabbed {
            self.move_bar(k, to);
            self.dragging = true;
            self.holding = true;
        } else if self.holding {
            self.holding = false;
            self.refresh();
        }
        let within = (Vec2::new(lay.bars.1.x + 2.0, lay.bars.0.y - 8.0), Vec2::new(lay.bars.1.x + 86.0, lay.bars.1.y + 8.0));
        self.look.labels[L_BARS].place(f, within, lay.small, K_LEAD, labels)
    }

    /// Bar k dragged to `to`, and the runs started again.
    fn drag_bar(&mut self, k: usize, to: f64) {
        self.move_bar(k, to);
        self.refresh();
    }

    /// Bar k moved to `to`: it passes the others as it is dragged past them (and its
    /// handle goes with it).
    fn move_bar(&mut self, k: usize, to: f64) {
        let r = self.setup.rank();
        if k >= r || !to.is_finite() {
            return;
        }
        let mut k = k;
        self.setup.s[k] = to.max(0.0).min(S_MAX);
        while k > 0 && self.setup.s[k] > self.setup.s[k - 1] {
            self.setup.s.swap(k, k - 1);
            self.ids.swap(k, k - 1);
            k -= 1;
        }
        while k + 1 < r && self.setup.s[k] < self.setup.s[k + 1] {
            self.setup.s.swap(k, k + 1);
            self.ids.swap(k, k + 1);
            k += 1;
        }
    }
}

/// A sentence with its first letter made small, to follow a colon.
fn lower_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(first) => first.to_lowercase().chain(c).collect(),
        None => String::new(),
    }
}

/// How many of these values are not 0.
fn count_nonzero(s: &[f64]) -> usize {
    let top = s.first().copied().unwrap_or(0.0);
    s.iter().filter(|x| **x > 1e-9 * top.max(1e-300)).count()
}

// ----- the lenses ----------------------------------------------------------------------------

impl ProdN {
    /// The rectangle of a chart in the lens: from `from` to `to` of its height (shares),
    /// with room round it, and `note` pixels kept free under it.
    fn lens_rect(lay: &Layout, from: f32, to: f32, note: f32) -> Rect {
        let (a, b) = lay.lens;
        let h = b.y - a.y - note;
        let right = if lay.narrow { 70.0 } else { 112.0 };
        (Vec2::new(a.x + LEFT, a.y + h * from + ABOVE), Vec2::new((b.x - right).max(a.x + LEFT + 2.0), (a.y + h * to - BELOW).max(a.y + h * from + ABOVE + 2.0)))
    }

    /// The room a note under a lens's charts takes: the height of the longer of the words
    /// and a stand-in for the longest they may come to (so that the charts do not move
    /// when a run's words arrive).
    fn note_room(f: &Frame, lay: &Layout, words: &str, longest: &str) -> f32 {
        let width = lay.lens.1.x - lay.lens.0.x - 12.0;
        let h = |w: &str| if w.is_empty() { 0.0 } else { wrapped_px_height(f, width, w, lay.small) };
        let most = h(words).max(h(longest));
        if most > 0.0 {
            most + 8.0
        } else {
            0.0
        }
    }

    /// The time shown as a line up a lens's chart.
    fn now_line(&self, f: &mut Frame, p: &Plot) {
        upright_line(f, p, K_NOW, self.tx(self.clock.now()), 1.0, pal::TEXT.a(0.35));
    }

    /// A run's quantity at the time shown (between samples, on the straight line).
    fn now_of(&self, run: &Run, value: impl Fn(&Sample) -> f64) -> f64 {
        let place = run.place(self.clock.now());
        let n = run.samples.len();
        if n == 0 || place < 0.0 {
            return f64::NAN;
        }
        let i = (place.floor() as usize).min(n - 1);
        let a = value(&run.samples[i]);
        match run.samples.get(i + 1) {
            Some(next) => a + (value(next) - a) * (place - i as f64),
            None => a,
        }
    }

    /// The loss against time, on a logarithmic scale, with the losses where learning can
    /// pause, and how far the product is from the best map of each rank.
    fn draw_loss(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let words = if self.setup.kind == Kind::Target {
            r"Dashed green: $\tfrac12\sum_{j>k} s_j^2$, the loss of the map that holds the first $k$ modes and none of the rest. Pale green: $\tfrac12\|P - A_k\|^2$, from the product to the best map $A_k$ of rank $k$."
        } else {
            ""
        };
        let note = ProdN::note_room(f, lay, words, "");
        let p = Plot::new(ProdN::lens_rect(lay, 0.0, 1.0, note), [g(X0), g(X1)], [g(LOSS), g(LOSS + 1)]);
        if p.tiny() {
            return false;
        }
        let (size, text) = (lay.small, lay.text);
        let parts = self.parts;
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 66.0 } else { 108.0 });
        if parts.words {
            p.title(f, r"the loss $L$ against time", text);
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), "on a logarithmic scale", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        self.axes(f, &p, |s, f| {
            s.time_axis(f, &p, A_LOSS, goal, r"time $t$", size);
            s.look.axes[A_LOSS + 1].log_y(f, &p, [goal[LOSS] as f64, goal[LOSS + 1] as f64], "", size);
        });
        let lg = |v: f64| v.max(1e-300).log10();
        let mut labels = Vec::new();
        let right = p.rect.1.x + 6.0;
        // where learning can pause: the map holding the first k modes and none of the rest
        let r = self.problem.rank();
        for (k, level) in self.problem.levels.iter().enumerate() {
            level_line(f, &p, K_L4, lg(*level), true, 1.2, dimmed(TARGET.a(0.55), parts.ink(Part::Levels)));
            // (on a narrow screen the levels are too close to name each: the note under
            // the chart says what they are)
            if *level > 0.0 && !lay.narrow {
                let words = match (k, lay.narrow) {
                    (0, _) => "none held".to_string(),
                    (1, false) => "mode 1 held".to_string(),
                    (1, true) => "1 held".to_string(),
                    (_, false) => format!("modes 1–{k} held"),
                    (_, true) => format!("1–{k} held"),
                };
                let at = Vec2::new(right, p.px_y(lg(*level)));
                labels.push(Label::new(at, Align2::LEFT_CENTER, words, dimmed(TARGET, parts.name_ink(Part::Levels))).key(Tag("level", k as u32)).leader(at - Vec2::new(6.0, 0.0)));
            }
        }
        // the distances to the best maps of each rank in between
        let top = self.setup.h.min(r);
        for k in 1..=top {
            if k == r {
                continue;
            }
            self.descent_line(f, &p, K_L3, |s| lg(s.near.get(k).copied().unwrap_or(f64::NAN)), 1.3, dimmed(NEAR.a(0.85), parts.ink(Part::Near)));
            if let Some((d, t)) = self.descent.nearest(k).filter(|(_, t)| *t <= self.clock.now()) {
                let at = p.at(self.tx(t), lg(d).max(p.y[0]));
                labels.push(Label::new(at + Vec2::new(0.0, -6.0), Align2::CENTER_BOTTOM, format!("to rank {k}"), dimmed(NEAR, parts.name_ink(Part::Near))).key(Tag("near", k as u32)).leader(at));
            }
        }
        let now = self.clock.now();
        let pts = self.series(&self.flow, |s| lg(s.loss));
        dashed_reveal(f, &p, K_L2, &pts, self.flow.place(now), 1.6, dimmed(FLOW.a(0.9), parts.ink(Part::Flow)));
        self.descent_line(f, &p, K_L1, |s| lg(s.loss), 2.2, dimmed(DESCENT, parts.ink(Part::Descent)));
        self.now_line(f, &p);
        let x = self.tx(now);
        p.dots(f, D_LENS, &[(x, lg(self.now_of(&self.descent, |s| s.loss)))], 7.0, dimmed(DESCENT, parts.ink(Part::Descent)));
        if !words.is_empty() && parts.words {
            wrapped_px(f, Vec2::new(lay.lens.0.x + 6.0, p.rect.1.y + BELOW), lay.lens.1.x - lay.lens.0.x - 12.0, words, size, pal::DIM);
        }
        let within = (Vec2::new(p.rect.0.x, p.rect.0.y), Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y));
        self.look.labels[L_LENS].place(f, within, size, K_LEAD, labels)
    }

    /// The maps at the time shown, as grids of coloured cells on one scale, and how many
    /// modes the product holds against time.
    fn draw_matrices(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let (size, text) = (lay.small, lay.text);
        let (a, b) = lay.lens;
        let now = self.clock.now();
        let p0 = self.problem.w1.times(&self.problem.w2);
        let Some(d) = self.descent.at_time(now).cloned() else {
            f.text_px(a + Vec2::new(4.0, 4.0), "working it out", text, pal::DIM, Align2::LEFT_TOP);
            return false;
        };
        let pd = d.w1.times(&d.w2);
        let target = &self.problem.goal;
        let residual = pd.plus(target, -1.0);
        // one scale of colour for every grid: the largest entry of the goal, the start
        // and the layers of a balanced map holding it
        let biggest = |x: &Mat| x.at.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = biggest(target).max(biggest(&p0)).max(biggest(&self.problem.w1)).max(biggest(&self.problem.w2)).max(self.problem.modes.s.first().copied().unwrap_or(0.0).sqrt()).max(1e-9);
        let goal_name = match (self.setup.kind, lay.narrow) {
            (Kind::Target, false) => "$A$, the target",
            (Kind::Target, true) => "$A$",
            (Kind::Data, _) => "the fit",
        };
        // the best map of the rank descent's product holds now
        let held = d.held.min(self.problem.rank());
        let best_k = &self.problem.best[held];
        let best_name = if lay.narrow { format!("$A_{{{held}}}$") } else { format!("$A_{{{held}}}$, the best of rank {held}") };
        // what the map is near now
        let k = d.held.min(self.problem.rank());
        let words = format!(
            r"At $t = {}$ descent's product holds {} of the {} modes it can: it is $\tfrac12\|P - A_{{{k}}}\|^2 = {}$ from the best map of rank {k}, and $\tfrac12\|P - A\|^2 = {}$ from the {}.",
            num(now, 2),
            k,
            self.problem.learnable(),
            n3(d.near.get(k).copied().unwrap_or(f64::NAN)),
            n3(d.near.last().copied().unwrap_or(f64::NAN)),
            if self.setup.kind == Kind::Target { "target" } else { "fit" },
        );

        let grids: [(&str, &Mat, Color); 6] = [
            ("$W_1$", &d.w1, OUTER),
            ("$W_2$", &d.w2, INNER),
            (if lay.narrow { "$P$" } else { "$P = W_1W_2$" }, &pd, DESCENT),
            (best_name.as_str(), best_k, NEAR),
            (goal_name, target, TARGET),
            ("$P - A$", &residual, pal::DIM),
        ];
        let parts = self.parts;
        if parts.words {
            f.text_px(Vec2::new(a.x + 4.0, a.y + 4.0), format!(r"descent's maps at $t = {}$, entry by entry, on one scale of colour", num(now, 2)), text, pal::TEXT, Align2::LEFT_TOP);
        }
        // from the foot up: the words, the chart of modes held, the scale of colour; the
        // grids have what is left
        let longest = r"At $t = 00.00$ descent's product holds 0 of the 0 modes it can: it is $\tfrac12\|P - A_{0}\|^2 = 0.00 \times 10^{-00}$ from the best map of rank 0, and $\tfrac12\|P - A\|^2 = 0.00 \times 10^{-00}$ from the target.";
        let note = ProdN::note_room(f, lay, &words, longest);
        let chart_total = ((b.y - a.y - note) * if lay.narrow { 0.28 } else { 0.32 }).max(ABOVE + BELOW + 36.0);
        let key_h = 2.0 * size + 22.0;
        let top = a.y + text + 30.0;
        let box_h = (b.y - note - chart_total - key_h - top).max(20.0);
        let gap = 18.0;
        let widths: Vec<usize> = grids.iter().map(|(_, x, _)| x.cols.max(1)).collect();
        let names: Vec<f32> = grids.iter().map(|(name, _, _)| f.text_size(name, size).x - 6.0).collect();
        let most_rows = grids.iter().map(|(_, x, _)| x.rows.max(1)).max().unwrap_or(1) as f32;
        // (each grid takes the wider of its cells and its name)
        let row_width = |rows: usize, cell: f32| {
            let per = 6 / rows;
            (0..rows).map(|r| (0..per).map(|i| (widths[r * per + i] as f32 * cell).max(names[r * per + i])).sum::<f32>() + gap * (per - 1) as f32).fold(0.0, f32::max)
        };
        let fit = |rows: usize| {
            let down = (box_h - rows as f32 * 26.0) / (rows as f32 * most_rows);
            let mut cell = down.min(34.0);
            while cell > 3.0 && row_width(rows, cell) > b.x - a.x - 8.0 {
                cell *= 0.95;
            }
            if row_width(rows, cell) > b.x - a.x - 8.0 {
                0.0
            } else {
                cell
            }
        };
        let rows_of = [1, 2, 3].into_iter().fold(1, |best, k| if fit(k) > fit(best) + 0.5 { k } else { best });
        let per_row = 6 / rows_of;
        let cell = fit(rows_of).max(3.0);
        let table = Cmap::IceFire.table();
        let colour = |v: f64| if v.is_finite() { table[table_index((0.5 + 0.5 * v / scale) as f32)] } else { pal::FAINT };
        let mut y = top;
        for row in 0..rows_of {
            let mut x = a.x + 4.0;
            for i in 0..per_row {
                let (name, mat, color) = grids[row * per_row + i];
                let size2 = Vec2::new(mat.cols as f32 * cell, mat.rows as f32 * cell);
                f.text_px(Vec2::new(x, y - 4.0), name, size, color, Align2::LEFT_BOTTOM);
                hud_heat(f, Vec2::new(x, y), size2, mat.rows, mat.cols, |i, j| colour(mat.get(i, j)));
                let c = [Vec2::new(x, y), Vec2::new(x + size2.x, y), Vec2::new(x, y + size2.y), Vec2::new(x + size2.x, y + size2.y)];
                plot::line_of(f, MARKS, c[0] - Vec2::ONE, c[1] + Vec2::new(1.0, -1.0), 1.0, color.a(0.5));
                plot::line_of(f, MARKS, c[2] + Vec2::new(-1.0, 1.0), c[3] + Vec2::ONE, 1.0, color.a(0.5));
                x += size2.x.max(f.text_size(name, size).x - 6.0) + gap;
            }
            y += most_rows * cell + 26.0;
        }
        // the scale of colour
        let key_y = y - 10.0;
        let key_w = (b.x - a.x - 8.0).min(220.0);
        for i in 0..32 {
            let (u, v) = (i as f32 / 32.0, (i + 1) as f32 / 32.0);
            hud_rect(f, Vec2::new(a.x + 4.0 + key_w * u, key_y), Vec2::new(a.x + 4.0 + key_w * v, key_y + 8.0), table[table_index((u + v) * 0.5)]);
        }
        if parts.numbers {
            f.text_px(Vec2::new(a.x + 4.0, key_y + 10.0), format!("${}$", n3(-scale)), size, pal::DIM, Align2::LEFT_TOP);
            f.text_px(Vec2::new(a.x + 4.0 + key_w * 0.5, key_y + 10.0), "0", size, pal::DIM, Align2::CENTER_TOP);
            f.text_px(Vec2::new(a.x + 4.0 + key_w, key_y + 10.0), format!("${}$", n3(scale)), size, pal::DIM, Align2::RIGHT_TOP);
        }
        // how many modes are held, against time
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        if parts.words {
            wrapped_px(f, Vec2::new(a.x + 6.0, b.y - note + 4.0), b.x - a.x - 12.0, &words, size, pal::DIM);
        }
        let rect = (Vec2::new(a.x + LEFT, b.y - note - chart_total + ABOVE), Vec2::new((b.x - 12.0).max(a.x + LEFT + 2.0), b.y - note - BELOW));
        let p = Plot::new(rect, [g(X0), g(X1)], [0.0, g(COUNT) + 0.3]);
        if p.tiny() {
            return false;
        }
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, 8.0);
        if parts.words {
            p.title(f, "modes held: singular values above half the target's", text);
        }
        self.axes(f, &p, |s, f| {
            s.time_axis(f, &p, A_COUNT, goal, r"time $t$", size);
            s.look.axes[A_COUNT + 1].y(f, &p, [0.0, goal[COUNT] as f64 + 0.3], "", size);
        });
        level_line(f, &p, K_L4, self.problem.learnable() as f64, true, 1.2, dimmed(TARGET.a(0.55), parts.ink(Part::Target)));
        let pts = self.series(&self.flow, |s| s.held as f64);
        dashed_reveal(f, &p, K_L2, &stairs(&pts), on_stairs(self.flow.place(now)), 1.6, dimmed(FLOW.a(0.9), parts.ink(Part::Flow)));
        let pts = self.series(&self.descent, |s| s.held as f64);
        p.reveal(f, K_L1, &stairs(&pts), on_stairs(self.descent.place(now)), false, 300, 2.2, dimmed(DESCENT, parts.ink(Part::Descent)));
        self.now_line(f, &p);
        false
    }

    /// The sharpness along both runs against 2/η.
    fn draw_sharpness(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let (limit, flattest) = (2.0 / self.setup.eta, self.problem.flattest());
        let exact = self.problem.exact();
        let words = |ending: &str| {
            let green = if exact { format!(r" Green: $2s_1 = {}$, the flattest a point of zero loss can be.", n3(flattest)) } else { String::new() };
            format!(r"Solid: descent; dashed: the flow. Yellow: $2/\eta = {}$, the sharpest place descent can rest.{green} {ending}", n3(limit))
        };
        let longest = r"At the end of the run, $t = 000.0$: descent never settles: it ends hopping between two points, mode 1 swinging most (its strength between $0.000$ and $0.000$ against $0.000$). The flow ends at $S = 0.000$, near zero loss, where $S = \sigma_1(W_1)^2 + \sigma_1(W_2)^2$: here $0.000$.";
        let words = words(&self.ending_words());
        let note = ProdN::note_room(f, lay, &words, &format!("{words} {longest}"));
        let p = Plot::new(ProdN::lens_rect(lay, 0.0, 1.0, note), [g(X0), g(X1)], [g(SHARP), g(SHARP + 1)]);
        if p.tiny() {
            return false;
        }
        let parts = self.parts;
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 66.0 } else { 108.0 });
        if parts.words {
            p.title(f, r"the sharpness $S$, the loss's largest curvature", text);
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), "on a logarithmic scale", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        self.axes(f, &p, |s, f| {
            s.time_axis(f, &p, A_SHARP, goal, r"time $t$", size);
            s.look.axes[A_SHARP + 1].log_y(f, &p, [goal[SHARP] as f64, goal[SHARP + 1] as f64], "", size);
        });
        let lg = |v: f64| v.max(1e-300).log10();
        level_line(f, &p, K_L4, lg(limit), true, 1.4, dimmed(LIMIT, parts.ink(Part::Limit)));
        level_line(f, &p, K_L4, lg(flattest), true, 1.2, dimmed(TARGET.a(if exact { 0.6 } else { 0.0 }), parts.ink(Part::Target)));
        let right = p.rect.1.x + 6.0;
        let mut labels = vec![Label::new(Vec2::new(right, p.px_y(lg(limit))), Align2::LEFT_CENTER, r"$2/\eta$", dimmed(LIMIT, parts.name_ink(Part::Limit))).key("limit")];
        if exact {
            labels.push(Label::new(Vec2::new(right, p.px_y(lg(flattest))), Align2::LEFT_CENTER, r"$2s_1$", dimmed(TARGET, parts.name_ink(Part::Target))).key("flattest"));
        }
        let now = self.clock.now();
        let pts = self.series(&self.flow, |s| lg(s.sharp));
        dashed_reveal(f, &p, K_L2, &pts, self.flow.place(now), 1.6, dimmed(CURVATURE.a(0.9), parts.ink(Part::Flow)));
        self.descent_line(f, &p, K_L1, |s| lg(s.sharp), 2.2, dimmed(CURVATURE, parts.ink(Part::Descent)));
        self.now_line(f, &p);
        p.dots(f, D_LENS, &[(self.tx(now), lg(self.now_of(&self.descent, |s| s.sharp)))], 7.0, dimmed(CURVATURE, parts.ink(Part::Descent)));
        if parts.words {
            wrapped_px(f, Vec2::new(lay.lens.0.x + 6.0, p.rect.1.y + BELOW), lay.lens.1.x - lay.lens.0.x - 12.0, &words, size, pal::DIM);
        }
        let within = (Vec2::new(p.rect.0.x, p.rect.0.y), Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y));
        self.look.labels[L_LENS].place(f, within, size, K_LEAD, labels)
    }

    /// The change in the imbalance along both runs, and over a whole run for several steps.
    fn draw_kept(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let words = match self.sweep.growth(&self.problem) {
            Some(power) => format!(r"Grey: a change in proportion to $\eta$. Between the two shortest steps the change grows like $\eta^{{{}}}$.", num(power, 2)),
            None if self.sweep.done(&self.problem) => "Too few runs could be measured here.".to_string(),
            None => "Measuring…".to_string(),
        };
        let note = ProdN::note_room(f, lay, &words, r"Grey: a change in proportion to $\eta$. Between the two shortest steps the change grows like $\eta^{0.00}$.");
        let p = Plot::new(ProdN::lens_rect(lay, 0.0, 0.56, note), [g(X0), g(X1)], [g(R_KEPT), g(R_KEPT + 1)]);
        if p.tiny() {
            return false;
        }
        let parts = self.parts;
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 66.0 } else { 108.0 });
        if parts.words {
            p.title(f, r"how far the imbalance has moved: $\|D(t) - D(0)\|$", text);
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), r"$D = W_1^\top W_1 - W_2 W_2^\top$, on a logarithmic scale", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        self.axes(f, &p, |s, f| {
            s.time_axis(f, &p, A_KEPT, goal, r"time $t$", size);
            s.look.axes[A_KEPT + 1].log_y(f, &p, [goal[R_KEPT] as f64, goal[R_KEPT + 1] as f64], "", size);
        });
        let lg = |v: f64| v.max(1e-300).log10();
        let d0 = self.problem.d0.square().sqrt();
        level_line(f, &p, K_L4, lg(d0), true, 1.2, dimmed(KEPT.a(0.5), parts.ink(Part::Guides)));
        let mut labels = vec![Label::new(Vec2::new(p.rect.1.x + 6.0, p.px_y(lg(d0))), Align2::LEFT_CENTER, r"$\|D(0)\|$", dimmed(KEPT, parts.name_ink(Part::Guides))).key("d0")];
        let now = self.clock.now();
        let pts = self.series(&self.flow, |s| lg(s.kept));
        dashed_reveal(f, &p, K_L2, &pts, self.flow.place(now), 1.6, dimmed(FLOW.a(0.9), parts.ink(Part::Flow)));
        self.descent_line(f, &p, K_L1, |s| lg(s.kept), 2.2, dimmed(KEPT, parts.ink(Part::Descent)));
        self.now_line(f, &p);
        if let Some(last) = self.flow.last() {
            let at = p.at(self.tx(last.t), lg(last.kept).max(p.y[0]));
            labels.push(Label::new(at + Vec2::new(-4.0, -6.0), Align2::RIGHT_BOTTOM, "flow: numerical error only", dimmed(FLOW, parts.name_ink(Part::Flow))).key("flow"));
        }
        let moving = self.look.labels[L_LENS].place(f, (p.rect.0, Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y)), size, K_LEAD, labels);
        // the whole run's change against the step
        let q = Plot::new(ProdN::lens_rect(lay, 0.56, 1.0, note), [g(SWEPT), g(SWEPT + 1)], [g(SWEPT + 2), g(SWEPT + 3)]);
        if q.tiny() {
            return moving;
        }
        q.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 66.0 } else { 108.0 });
        if parts.words {
            q.title(f, r"descent's change over the whole run, for several steps $\eta$", text);
        }
        self.axes(f, &q, |s, f| {
            s.look.axes[A_SWEEP].log_x(f, &q, [goal[SWEPT] as f64, goal[SWEPT + 1] as f64], r"step $\eta$", size);
            s.look.axes[A_SWEEP + 1].log_y(f, &q, [goal[SWEPT + 2] as f64, goal[SWEPT + 3] as f64], "", size);
        });
        let etas = Sweep::etas(&self.problem);
        let pts: Vec<(f64, f64)> = (0..SWEEP.len()).map(|i| (lg(etas[i]), self.sweep.change.get(i).copied().flatten().map_or(f64::NAN, lg))).collect();
        q.dots(f, D_LENS2, &pts, 6.0, KEPT);
        let mine = SWEEP.iter().position(|k| *k == 1.0).unwrap_or(0);
        q.dots(f, D_LENS, &[pts[mine]], 11.0, KEPT.a(0.45));
        // a line in proportion to η through the shortest measured, for comparison
        let first = pts.iter().find(|p| p.1.is_finite());
        let line: Vec<(f64, f64)> = match first {
            Some(&(x, y)) => vec![(q.x[0], y + q.x[0] - x), (q.x[1], y + q.x[1] - x)],
            None => vec![(q.x[0], f64::NAN), (q.x[1], f64::NAN)],
        };
        q.path_even(f, K_SECOND, line, 60, 1.0, dimmed(pal::DIM.a(0.7), parts.ink(Part::Guides)));
        if parts.words {
            wrapped_px(f, Vec2::new(lay.lens.0.x + 6.0, q.rect.1.y + BELOW), lay.lens.1.x - lay.lens.0.x - 12.0, &words, size, pal::DIM);
        }
        moving
    }

    /// From data: the loss on the training pairs and the loss on fresh samples.
    fn draw_data(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let (size, text) = (lay.small, lay.text);
        if self.setup.kind != Kind::Data {
            let words = "This lens is for a problem from data: choose “from data” under “The problem”, or try “from data: signal first, noise later”.";
            wrapped_px(f, lay.lens.0 + Vec2::new(6.0, 10.0), lay.lens.1.x - lay.lens.0.x - 12.0, words, text, pal::DIM);
            return false;
        }
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let words = |rest: &str| {
            format!(
                r"Cyan and white: the loss on the {} training pairs (descent, flow). Red: on fresh samples, $\tfrac12\|P - A_0\|^2 + \tfrac12 m\sigma^2$ for the teacher $A_0$. {rest}",
                self.setup.count
            )
        };
        let longest = words(r"Along descent it is least, $0.000$, at $t = 000.0$; at the end, $0.000$.");
        let words = words(&self.data_words());
        let note = ProdN::note_room(f, lay, &words, &longest);
        let p = Plot::new(ProdN::lens_rect(lay, 0.0, 1.0, note), [g(X0), g(X1)], [g(DATA), g(DATA + 1)]);
        if p.tiny() {
            return false;
        }
        let parts = self.parts;
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 66.0 } else { 108.0 });
        if parts.words {
            p.title(f, "the loss on the training pairs, and on fresh samples", text);
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), "on a logarithmic scale", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        self.axes(f, &p, |s, f| {
            s.time_axis(f, &p, A_DATA, goal, r"time $t$", size);
            s.look.axes[A_DATA + 1].log_y(f, &p, [goal[DATA] as f64, goal[DATA + 1] as f64], "", size);
        });
        let lg = |v: f64| v.max(1e-300).log10();
        let floor = self.problem.least();
        let noise = 0.5 * self.setup.m as f64 * self.setup.noise * self.setup.noise;
        let (marks, named) = (parts.ink(Part::Floor), parts.name_ink(Part::Floor));
        level_line(f, &p, K_L4, lg(floor), true, 1.2, dimmed(TARGET.a(0.6), marks));
        level_line(f, &p, K_L4, lg(noise), true, 1.2, dimmed(ALARM.a(0.45), marks));
        let right = p.rect.1.x + 6.0;
        let mut labels = vec![
            Label::new(Vec2::new(right, p.px_y(lg(floor))), Align2::LEFT_CENTER, "floor", dimmed(TARGET, named)).key("floor"),
            Label::new(Vec2::new(right, p.px_y(lg(noise))), Align2::LEFT_CENTER, r"$\tfrac12 m\sigma^2$", dimmed(ALARM, named)).key("noise"),
        ];
        let now = self.clock.now();
        let pf = self.flow.place(now);
        let (descent, flow) = (parts.ink(Part::Descent), parts.ink(Part::Flow));
        let pts = self.series(&self.flow, |s| lg(s.fresh));
        dashed_reveal(f, &p, K_L4, &pts, pf, 1.6, dimmed(ALARM.a(0.9), flow));
        self.descent_line(f, &p, K_L3, |s| lg(s.fresh), 2.2, dimmed(ALARM, descent));
        let pts = self.series(&self.flow, |s| lg(s.loss));
        dashed_reveal(f, &p, K_L2, &pts, pf, 1.6, dimmed(FLOW.a(0.9), flow));
        self.descent_line(f, &p, K_L1, |s| lg(s.loss), 2.2, dimmed(DESCENT, descent));
        self.now_line(f, &p);
        let best = self.descent.least_fresh().filter(|(_, t)| *t <= now);
        let mark = best.map_or((f64::NAN, f64::NAN), |(v, t)| (self.tx(t), lg(v)));
        p.dots(f, D_LENS, &[mark], 8.0, dimmed(ALARM, marks));
        if let Some((v, t)) = best {
            let at = p.at(mark.0, mark.1);
            labels.push(Label::new(at + Vec2::new(0.0, 8.0), Align2::CENTER_TOP, format!("least: ${}$ at $t = {}$", n3(v), num(t, 1)), dimmed(ALARM, named)).key("least").leader(at));
        }
        if parts.words {
            wrapped_px(f, Vec2::new(lay.lens.0.x + 6.0, p.rect.1.y + BELOW), lay.lens.1.x - lay.lens.0.x - 12.0, &words, size, pal::DIM);
        }
        let within = (Vec2::new(p.rect.0.x, p.rect.0.y), Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y));
        self.look.labels[L_LENS2].place(f, within, size, K_LEAD, labels)
    }
}

/// A count against time as a staircase: each value held until the next time. Twice as
/// many points as given: the flat from point i to the next is places 2i to 2i + 1 here
/// (see [`on_stairs`]).
/// Place `p` of a list (i + share) as a place on its staircase: along the flat that spans
/// the same time, so that the tip moves on steadily and does not wait on the risers.
fn on_stairs(p: f64) -> f64 {
    if p.is_nan() || p < 0.0 {
        return p;
    }
    2.0 * p.floor() + p.fract()
}

fn stairs(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(2 * pts.len());
    for (i, &(x, y)) in pts.iter().enumerate() {
        out.push((x, y));
        let next = pts.get(i + 1).map_or(x, |q| q.0);
        out.push((next, y));
    }
    out
}

// ----- words for what the runs show --------------------------------------------------------

impl ProdN {
    /// How descent ends, and how sharp the place is where each run ends.
    fn ending_words(&self) -> String {
        if !(self.descent.done() && self.flow.done()) {
            return String::new();
        }
        let zero = self.problem.exact() && self.flow.last().is_some_and(|s| s.loss <= 1e-6 * self.problem.start_loss());
        let flow = match self.flow.last() {
            Some(s) if s.sharp.is_finite() && zero => {
                format!(r"The flow ends at $S = {}$, near zero loss, where $S = \sigma_1(W_1)^2 + \sigma_1(W_2)^2$: here ${}$.", n3(s.sharp), n3(self.flow.layer_sum()))
            }
            Some(s) if s.sharp.is_finite() => format!(r"The flow ends at $S = {}$.", n3(s.sharp)),
            _ => String::new(),
        };
        let descent = match self.descent.ending() {
            Ending::Settles => match self.descent.last() {
                Some(s) => format!(r"Descent settles, at $S = {}$.", n3(s.sharp)),
                None => String::new(),
            },
            Ending::Hops => {
                let swings = self.descent.swings(&self.problem);
                let (k, _) = swings.iter().enumerate().fold((0, 0.0), |a, (k, v)| if *v > a.1 { (k, *v) } else { a });
                let now = strengths(&self.descent.w1.times(&self.descent.w2), &self.problem.modes);
                let before = self.descent.before.last().map(|(a, b)| strengths(&a.times(b), &self.problem.modes)).unwrap_or_default();
                let (x, y) = (now.get(k).copied().unwrap_or(f64::NAN), before.get(k).copied().unwrap_or(f64::NAN));
                format!(
                    "Descent never settles: it ends hopping between two points, mode {} swinging most (its strength between ${}$ and ${}$ against ${}$).",
                    k + 1,
                    n3(x.min(y)),
                    n3(x.max(y)),
                    n3(self.problem.modes.s.get(k).copied().unwrap_or(f64::NAN))
                )
            }
            Ending::Moving => "Descent is still moving at the end of the run.".to_string(),
            Ending::Thrown(k) => format!("Descent is thrown off: after {} steps its weights have grown without bound.", num_count(k)),
        };
        format!("At the end of the run, $t = {}$: {} {flow}", num(self.problem.end, 1), lower_first(&descent))
    }

    /// When the loss on fresh samples is least, and what it is at the end.
    fn data_words(&self) -> String {
        if !self.descent.done() {
            return String::new();
        }
        match (self.descent.least_fresh(), self.descent.last()) {
            (Some((v, t)), Some(last)) => format!(r"Along descent it is least, ${}$, at $t = {}$; at the end, ${}$.", n3(v), num(t, 1), n3(last.fresh)),
            _ => String::new(),
        }
    }
}

// ----- the panel ---------------------------------------------------------------------------

impl ProdN {
    fn panel(&mut self, ui: &mut egui::Ui) {
        // (The controls come first, then what to try, then what the scene measures, and the
        // reading matter is at the foot: this is a bench to explore with, and its controls
        // should be at hand without scrolling past paragraphs.)
        let before = self.setup;
        ui::section(ui, "The problem");
        let mut kind = if self.setup.kind == Kind::Target { 0 } else { 1 };
        if ui::choice(ui, &["a target map", "from data"], &mut kind) {
            self.setup.kind = if kind == 0 { Kind::Target } else { Kind::Data };
        }
        ui::slider_int(ui, r"inputs $n$", &mut self.setup.n, 1..=MOST);
        ui::slider_int(ui, r"outputs $m$", &mut self.setup.m, 1..=MOST);
        ui::slider_int(ui, r"hidden width $h$", &mut self.setup.h, 1..=MOST);
        let r = self.setup.rank();
        let whose = if self.setup.kind == Kind::Target { "the target's" } else { "the teacher's" };
        ui::note(ui, &format!("Singular values, {whose} (or drag its green bars):"));
        if let Some(k) = ui::buttons(ui, &PRESETS) {
            self.setup.s = preset(k, r);
        }
        for k in 0..r {
            let mut v = self.setup.s[k] as f32;
            if ui::slider(ui, &format!("$s_{{{}}}$", k + 1), &mut v, 0.0..=S_MAX as f32) {
                self.drag_bar(k, v as f64);
            }
        }
        if ui::buttons(ui, &["new directions"]).is_some() {
            self.setup.dirs = self.setup.dirs.wrapping_add(1);
        }
        if self.setup.kind == Kind::Data {
            ui::slider_int_log(ui, r"pairs $N$", &mut self.setup.count, COUNT_RANGE[0]..=COUNT_RANGE[1]);
            let mut noise = self.setup.noise as f32;
            if ui::slider(ui, r"noise $\sigma$", &mut noise, NOISE_RANGE[0] as f32..=NOISE_RANGE[1] as f32) {
                self.setup.noise = noise as f64;
            }
        }

        ui::section(ui, "The start");
        let mut begin = if self.setup.begin == Begin::Random { 0 } else { 1 };
        if ui::choice(ui, &["random entries", "lined up with the modes"], &mut begin) {
            self.setup.begin = if begin == 0 { Begin::Random } else { Begin::Lined };
        }
        let mut size = self.setup.size as f32;
        if ui::slider_log(ui, "size", &mut size, SIZE_RANGE[0] as f32..=SIZE_RANGE[1] as f32) {
            self.setup.size = size as f64;
        }
        let mut ratio = self.setup.ratio as f32;
        if ui::slider_log(ui, r"$W_1$ larger by", &mut ratio, RATIO_RANGE[0] as f32..=RATIO_RANGE[1] as f32) {
            self.setup.ratio = ratio as f64;
        }
        if ui::buttons(ui, &["new start"]).is_some() {
            self.setup.seed = self.setup.seed.wrapping_add(1);
        }

        ui::section(ui, "The step");
        let mut eta = self.setup.eta as f32;
        if ui::slider_log(ui, r"step $\eta$", &mut eta, ETA_RANGE[0] as f32..=ETA_RANGE[1] as f32) {
            self.setup.eta = eta as f64;
        }
        if self.setup != before {
            self.refresh();
        }

        ui::section(ui, "The picture");
        let mut lines = if self.looking.lines == Lines::Values { 0 } else { 1 };
        if ui::choice(ui, &[r"singular values $\sigma_k(P)$", r"strengths $u_k^\top P v_k$"], &mut lines) {
            self.looking.lines = if lines == 0 { Lines::Values } else { Lines::Strengths };
        }
        let mut log = usize::from(self.looking.log);
        if ui::choice(ui, &[r"time $t$", r"$\log t$"], &mut log) {
            self.looking.log = log == 1;
            self.refresh();
        }
        let mut lens = self.looking.lens.index();
        let names: Vec<&str> = Lens::ALL.iter().map(|l| l.word()).collect();
        if ui::choice(ui, &names, &mut lens) {
            self.looking.lens = Lens::ALL[lens];
        }

        // every kind of thing on the picture, each with a switch of its own (folded away
        // until it is wanted, but open at once on a link that has switched some off)
        if bench::fold(ui, "On the picture", self.parts != Parts::FULL, &self.parts.note()) {
            for part in Part::ALL {
                let control = part.control();
                match self.parts.knobs(part) {
                    (on, Some(strength)) => bench::fade(ui, on, strength, control),
                    (on, None) => {
                        bench::option(ui, on, control);
                    }
                }
            }
            match ui::buttons(ui, &["everything", "a bare picture"]) {
                Some(0) => self.parts = Parts::FULL,
                Some(1) => self.parts = Parts::BARE,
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
            r"Two layers of weights in a row, $y = W_1W_2x$, with $n$ inputs, a hidden layer of width $h$ and $m$ outputs: $W_2$ ($h \times n$) acts first, then $W_1$ ($m \times h$). (Many texts number the layers the other way.) Their product $P = W_1W_2$ is fitted to a target map $A$ with the loss $\tfrac12\|P - A\|^2$, which is half the mean squared error $|Px - Ax|^2$ when the inputs $x$ have unit covariance (assumed here).",
        );
        ui::note(
            ui,
            r"From the same start, gradient descent takes steps of length $\eta$ and gradient flow follows the path of ever shorter steps, on one time axis: step $k$ is at $t = k\eta$. The map cannot be drawn, so it is watched through its singular values.",
        );

        ui::section(ui, "The controls");
        ui::term(ui, "The sizes:", r"A target has $\min(m, n)$ modes; the product holds at most $h$ of them. A new size draws the target's directions afresh from their seed.");
        ui::term(ui, "From data:", r"$N$ pairs $(x, A_0x + \sigma\varepsilon)$, $x$ and $\varepsilon$ of independent normal entries, from a teacher $A_0$ with the singular values above. The loss is half the mean squared error on them; its least is reached at the least-squares fit, whose singular values are the levels drawn.");
        ui::term(ui, "The start:", r"Random: each entry normal, its spread the size times the ratio in $W_1$ and the size over the ratio in $W_2$. Lined up: mode $k$ passes through hidden unit $k$ alone, with those two numbers as its weights in and out.");
        ui::note(
            ui,
            &format!(
                r"The flow keeps a start's lopsidedness: with $W_1$ larger by {} and size {} (the first experiment otherwise, $\eta = {}$) both runs end at $S = 14.9$, against $2s_1 = 6$ for a balanced end.",
                short(LOPSIDED.ratio),
                short(LOPSIDED.size),
                short(LOPSIDED.eta)
            ),
        );
        let s1 = self.problem.modes.s.first().copied().unwrap_or(0.0);
        if s1 > 0.0 && self.problem.exact() {
            ui::note(
                ui,
                &format!(
                    r"Every point of zero loss has $S = \sigma_1(W_1)^2 + \sigma_1(W_2)^2 \ge 2\sigma_1(W_1)\sigma_1(W_2) \ge 2s_1 = {}$, so for $\eta > 1/s_1 \approx {}$ descent can rest at none of them.",
                    n3(2.0 * s1),
                    n3(1.0 / s1)
                ),
            );
        }
        ui::term(ui, "The picture:", r"Singular values are sorted, so two that cross swap places; a strength is one mode's own, in the target's directions $u_k$, $v_k$ (with equal $s_k$ those directions are one choice of many: the ones the target was made with).");
        ui::term(
            ui,
            "On the picture:",
            "every kind of thing drawn has a switch of its own, and the grey pairs of numbers, the target's levels, the losses where learning can pause and the distances to the best maps a slider beside theirs that makes them fainter. The button “a bare picture” leaves the runs' lines and their dots, in the main chart and the lens, and the handles (the time shown, the target's bars); “everything” brings the rest back. The things to try leave the switches as they are, but switch on what their captions point at; a click on a tab over the lens brings the lens back.",
        );

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (DESCENT, r"cyan: gradient descent, step $\eta$"),
                (FLOW, "white, dashed: gradient flow"),
                (TARGET, r"green: the target's singular values $s_k$ (from data, the fit's), and the losses where learning can pause; the bars beside the chart set them"),
                (PAIR, "grey: for each mode, the pair of numbers it is compared with"),
                (NEAR, "pale green: how far the product is from the best map of each rank"),
                (CURVATURE, "orange: the sharpness"),
                (LIMIT, r"yellow: $2/\eta$"),
                (KEPT, "purple: the imbalance"),
                (OUTER, r"blue: $W_1$"),
                (INNER, r"pink: $W_2$"),
                (ALARM, "red: from data, the loss on fresh samples"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Singular values:", r"$P = \sum_k \sigma_k u_k v_k^\top$ with $u_k$ and $v_k$ unit vectors at right angles to the others: the map stretches direction $v_k$ by $\sigma_k$ onto $u_k$.");
        ui::term(ui, "Mode:", r"one term $s_k u_k v_k^\top$ of the target. Its strength in the product is $u_k^\top P v_k$, $s_k$ once it is learned.");
        ui::term(
            ui,
            "Pair of numbers:",
            r"the scene on two weights: $w_1w_2$ fitted to a slope. For a target map, from a start lined up with its modes, mode $k$ moves exactly as such a pair with slope $s_k$ (grey, under it); from data the inputs' covariance mixes the modes. From another start, the grey curve is the balanced pair started from what is left for mode $k$ to grow from: with $c_k = \tfrac12(W_1^\top u_k + W_2 v_k)$, the part of the start that grows in mode $k$ while the weights are small, the squared length of $c_k$'s part at right angles to $c_1, \ldots, c_{k-1}$, whose hidden directions the modes before it have taken. Close for a small start and singular values well apart.",
        );
        ui::term(ui, "Half learned:", r"a mode, when its strength first reaches $s_k/2$ (the times the numbers give).");
        ui::term(ui, "Saddle:", "a point where the gradient is 0 and the loss falls in some direction: learning slows down near one.");
        ui::term(ui, r"Best map of rank $k$, $A_k$:", r"the target's first $k$ modes and none of the rest: no map of rank $k$ is nearer to $A$.");
        ui::term(ui, "Sharpness:", r"the loss's largest second derivative (the largest eigenvalue of its Hessian). Descent can rest only where $\eta S \le 2$.");
        ui::term(ui, "Imbalance:", r"$W_1^\top W_1 - W_2W_2^\top$: the flow keeps it, and a step changes it by $\eta^2(\ldots)$.");
        ui::term(ui, "Gradient flow:", r"the path $\dot W = -\nabla L$ that steps of descent trace as $\eta$ shrinks to nothing.");

        ui::see_also(
            ui,
            &[
                ("prod2", r"two layers of $2 \times 2$ matrices: the map drawn"),
                ("prod1", r"two weights in a row, $y = w_1 w_2 x$: one mode alone"),
                ("lowrank", "the best map of a given rank"),
                ("eos", r"the sharpness against $2/\eta$ while a network trains"),
            ],
        );
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let p = &self.problem;
        let now = self.clock.now();
        ui::readout(ui, "time shown", format!("${}$", num(now, 2)));
        if let Some(s) = self.descent.at_time(now) {
            ui::readout_colored(ui, "descent: loss", format!("${}$", n3(s.loss)), DESCENT);
            ui::readout_colored(ui, "descent: modes held", format!("{} of {}", s.held, p.learnable()), DESCENT);
            ui::readout_colored(ui, "descent: sharpness", format!("${}$", n3(s.sharp)), CURVATURE);
        }
        if let Some(s) = self.flow.at_time(now) {
            ui::readout_colored(ui, "flow: loss", format!("${}$", n3(s.loss)), FLOW);
            ui::readout_colored(ui, "flow: modes held", format!("{} of {}", s.held, p.learnable()), FLOW);
        }
        ui::readout(ui, "least loss for this width", format!("${}$", n3(p.least())));
        ui::readout(ui, r"$2/\eta$", format!("${}$", n3(2.0 / self.setup.eta)));
        // when each mode is half learned
        if self.flow.done() && self.descent.done() {
            for k in 0..p.learnable().min(MOST) {
                let half = |r: &Run| r.reaches(k, HALF * p.modes.s[k]).map_or("not yet".to_string(), |t| num(t, 2));
                ui::readout(
                    ui,
                    &format!("mode {} half learned: flow, descent, pair", k + 1),
                    format!("{}, {}, {}", half(&self.flow), half(&self.descent), p.pair_half(k).map_or("—".to_string(), |t| num(t, 2))),
                );
            }
            if let (Some(d), Some(f)) = (self.descent.last(), self.flow.last()) {
                ui::readout_colored(ui, "imbalance moved: descent", format!("${}$", n3(d.kept)), KEPT);
                ui::readout_colored(ui, "imbalance moved: flow", format!("${}$", n3(f.kept)), KEPT);
            }
            ui::note(ui, &self.ending_words());
        }
    }
}

// ----- the page's address ------------------------------------------------------------------

impl ProdN {
    /// The state as the page's address carries it (nothing when it is as it opens).
    fn state_link(&self) -> Option<String> {
        let opening = &TRIALS[OPENING];
        let paused = !self.clock.film.playing && !self.clock.film.ended();
        if self.setup == opening.setup.kept() && self.looking == opening.looking && !paused && self.parts == Parts::FULL {
            return None;
        }
        let s = &self.setup;
        let values: Vec<String> = s.s[..s.rank()].iter().map(|v| format!("{v}")).collect();
        let mut out = format!(
            "k={}&n={}&m={}&h={}&s={}&d={}&b={}&z={}&q={}&r={}&e={}&y={}&x={}&l={}",
            if s.kind == Kind::Target { "target" } else { "data" },
            s.n,
            s.m,
            s.h,
            values.join(","),
            s.dirs,
            if s.begin == Begin::Random { "random" } else { "lined" },
            s.size,
            s.ratio,
            s.seed,
            s.eta,
            if self.looking.lines == Lines::Values { "values" } else { "strengths" },
            if self.looking.log { "log" } else { "t" },
            self.looking.lens.short(),
        );
        if s.kind == Kind::Data {
            out.push_str(&format!("&N={}&noise={}", s.count, s.noise));
        }
        if paused {
            out.push_str(&format!("&at={}", num(self.clock.now(), 3)));
        }
        // (what is not drawn: nothing while everything is, so that a link from before
        // the switches reads as it always did)
        out.push_str(&self.parts.link());
        Some(out)
    }

    /// Take up the state a link carries; what cannot be read is left as it is, but for
    /// what is drawn: everything, unless the link says otherwise.
    fn take_link(&mut self, state: &str) {
        let mut s = self.setup;
        let mut at = None;
        let mut parts = Parts::FULL;
        for part in state.split('&') {
            let Some((key, value)) = part.split_once('=') else { continue };
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            let whole = value.parse::<u64>().ok();
            match key {
                "k" => s.kind = if value == "data" { Kind::Data } else { Kind::Target },
                "n" => s.n = whole.map_or(s.n, |v| v.min(MOST as u64) as usize),
                "m" => s.m = whole.map_or(s.m, |v| v.min(MOST as u64) as usize),
                "h" => s.h = whole.map_or(s.h, |v| v.min(MOST as u64) as usize),
                "s" => {
                    let read: Vec<f64> = value.split(',').filter_map(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite()).collect();
                    if !read.is_empty() {
                        s.s = std::array::from_fn(|j| read.get(j).copied().unwrap_or(0.0));
                    }
                }
                "d" => s.dirs = whole.unwrap_or(s.dirs),
                "b" => s.begin = if value == "lined" { Begin::Lined } else { Begin::Random },
                "z" => s.size = number.unwrap_or(s.size),
                "q" => s.ratio = number.unwrap_or(s.ratio),
                "r" => s.seed = whole.unwrap_or(s.seed),
                "e" => s.eta = number.unwrap_or(s.eta),
                "N" => s.count = whole.map_or(s.count, |v| v.min(COUNT_RANGE[1] as u64) as usize),
                "noise" => s.noise = number.unwrap_or(s.noise),
                "y" => self.looking.lines = if value == "strengths" { Lines::Strengths } else { Lines::Values },
                "x" => self.looking.log = value == "log",
                "l" => {
                    if let Some(l) = Lens::ALL.iter().find(|l| l.short() == value) {
                        self.looking.lens = *l;
                    }
                }
                "at" => at = number,
                "off" | "dim" => parts.take(key, value),
                _ => {}
            }
        }
        self.setup = s;
        self.parts = parts;
        self.refresh();
        self.clock = Clock::new(self.problem.end, self.problem.early, self.looking.log);
        self.stop = None;
        match at {
            Some(t) => self.clock.seek(t),
            None => self.clock.film.play(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene set up by experiment k, every run worked out.
    fn run(k: usize) -> ProdN {
        let mut s = ProdN::create();
        s.set_up(k);
        s.finish();
        s
    }

    /// The scene with this setup, every run worked out.
    fn worked(setup: Setup) -> ProdN {
        let mut s = ProdN::create();
        s.setup = setup;
        s.refresh();
        s.finish();
        s
    }

    /// Only descent, worked out, for this setup (the flow of a long run costs a second).
    fn descent_of(setup: Setup) -> (Problem, Run) {
        let p = Problem::of(setup);
        let mut d = Run::new(&p, false);
        d.finish(&p);
        (p, d)
    }

    fn halves(s: &ProdN, r: &Run) -> Vec<f64> {
        (0..s.problem.learnable()).map(|k| r.reaches(k, HALF * s.problem.modes.s[k]).unwrap_or(f64::NAN)).collect()
    }

    /// `v` written to `d` decimals is `text`.
    fn reads(v: f64, d: usize, text: &str) -> bool {
        num(v, d) == text
    }

    #[test]
    fn the_tighter_bound_holds_every_curvature_and_the_flow_is_the_librarys() {
        let mut rng = Rng::new(5);
        for (m, h, n, spread) in [(2, 2, 2, 0.5), (3, 4, 5, 1.2), (5, 1, 4, 0.3), (1, 1, 1, 2.0), (4, 6, 3, 0.05)] {
            let target = Mat::random(m, n, 1.0, &mut rng);
            let xs = Mat::random(12, n, 1.0, &mut rng);
            let ys = xs.times(&target.t()).plus(&Mat::random(12, m, 0.4, &mut rng), 1.0);
            for task in [Task::whitened(&target), Task::from_samples(&xs, &ys)] {
                let (w1, w2) = (Mat::random(m, h, spread, &mut rng), Mat::random(h, n, spread, &mut rng));
                let all = task.curvatures(&w1, &w2);
                let most = all.iter().fold(0.0f64, |a, c| a.max(c.abs()));
                let bound = curvature_bound(&task, &w1, &w2);
                assert!(most <= bound * (1.0 + 1e-12) && bound <= task.curvature_bound(&w1, &w2) * (1.0 + 1e-12), "{m} {h} {n}: {most} {bound}");
                let (a, b) = task.flow(&w1, &w2, 0.7);
                let (c, d, done, _) = flow_for(&task, &w1, &w2, 0.7, 1_000_000);
                let gap = a.plus(&c, -1.0).square().sqrt() + b.plus(&d, -1.0).square().sqrt();
                assert!(done == 0.7 && gap < 1e-8 * (1.0 + a.square().sqrt()), "{m} {h} {n}: {gap}");
            }
        }
    }

    #[test]
    fn the_scene_opens_on_the_first_experiment_and_each_experiment_sets_everything() {
        let s = ProdN::create();
        assert_eq!((s.setup, s.looking), (TRIALS[0].setup.kept(), TRIALS[0].looking));
        assert!(s.clock.film.playing);
        for k in 0..TRIALS.len() {
            let mut a = ProdN::create();
            a.setup = Setup { kind: Kind::Data, n: 2, m: 7, h: 1, size: 1.3, ratio: 5.0, eta: 0.9, count: 300, noise: 1.2, seed: 9, dirs: 9, begin: Begin::Lined, s: [0.5; MOST] };
            a.looking = Looking { lens: Lens::Kept, lines: Lines::Strengths, log: !TRIALS[k].looking.log };
            a.refresh();
            a.set_up(k);
            let mut b = ProdN::create();
            b.set_up(k);
            assert_eq!((a.setup, a.looking, a.problem.end), (b.setup, b.looking, b.problem.end), "{k}");
            assert!((a.clock.now() - b.clock.now()).abs() < 1e-12 && a.clock.film.playing == b.clock.film.playing, "{k}");
        }
    }

    #[test]
    fn one_singular_value_after_another() {
        let s = run(0);
        let p = &s.problem;
        let (flow, descent) = (halves(&s, &s.flow), halves(&s, &s.descent));
        // largest first, each half way at the times the caption gives
        assert!(flow.windows(2).all(|w| w[0] < w[1]) && descent.windows(2).all(|w| w[0] < w[1]));
        for (t, text) in flow.iter().zip(["2.23", "3.66", "6.66"]) {
            assert!(reads(*t, 2, text), "{t}");
        }
        assert!(reads(flow[3], 1, "12.6") && reads(flow[4], 1, "21.0"), "{flow:?}");
        for k in 0..5 {
            let lag = descent[k] - flow[k];
            assert!((0.27..=0.36).contains(&lag), "{k}: {lag}");
            let times = flow[k] * p.modes.s[k];
            assert!((6.5..=8.2).contains(&times), "{k}: {times}");
        }
        // against each mode's pair of numbers
        let pair: Vec<f64> = (0..5).map(|k| p.pair_half(k).unwrap()).collect();
        // (each started from what the start leaves its mode to grow from: `left_to_grow`)
        let off: Vec<f64> = (0..5).map(|k| flow[k] - pair[k]).collect();
        assert!(off.iter().all(|d| d.abs() < 0.003), "{off:?}");
        // where the whole of cₖ would put the last three 0.5, 2.2 and 3.3 too early
        let whole: Vec<f64> = (0..5)
            .map(|k| {
                let (a, b) = (p.w1.t().times(&Mat { rows: 5, cols: 1, at: p.modes.u.column(k) }), p.w2.times(&Mat { rows: 5, cols: 1, at: p.modes.v.column(k) }));
                let c = a.plus(&b, 1.0).square().sqrt() / 2.0;
                Pair::new(p.modes.s[k], 1.0).time_to([c, c], HALF * p.modes.s[k]).unwrap()
            })
            .collect();
        assert!(flow[2] - whole[2] > 0.5 && flow[3] - whole[3] > 2.0 && flow[4] - whole[4] > 3.0, "{flow:?} {whole:?}");
        // on a logarithmic axis, nearly evenly spaced
        let gaps: Vec<f64> = flow.windows(2).map(|w| (w[1] / w[0]).log10()).collect();
        assert!(gaps.iter().all(|g| (0.21..=0.28).contains(g)), "{gaps:?}");
        // and both runs end on the target
        assert_eq!((s.descent.last().unwrap().held, s.flow.last().unwrap().held), (5, 5));
        assert_eq!(s.descent.ending(), Ending::Settles);
    }

    #[test]
    fn stairs_in_the_loss() {
        let s = run(1);
        let p = &s.problem;
        assert_eq!(p.levels.len(), 4);
        assert!(reads(p.levels[1], 3, "0.545") && reads(p.levels[2], 3, "0.045"));
        let (a, b) = s.flow.dwell(p.levels[1]).unwrap();
        // (a stretch is rounded inward)
        assert!((2.85..=2.9).contains(&a) && (7.2..7.25).contains(&b), "{a} {b}");
        let (a, b) = s.flow.dwell(p.levels[2]).unwrap();
        assert!((9.75..=9.8).contains(&a) && (26.5..26.55).contains(&b), "{a} {b}");
        for r in [&s.flow, &s.descent] {
            assert!(r.nearest(1).unwrap().0 < 1e-7 && r.nearest(2).unwrap().0 < 3e-9);
        }
        // the maps holding the first k modes and none of the rest: zero gradient, and a
        // negative curvature (a saddle)
        for k in 1..3 {
            let a: Vec<f64> = (0..k).map(|j| p.modes.s[j].sqrt()).collect();
            let (w1, w2) = product::aligned(&p.modes, &a, &a, 3);
            let (g1, g2) = p.task.gradients(&w1, &w2);
            assert!(g1.square() + g2.square() < 1e-20 && *p.task.curvatures(&w1, &w2).last().unwrap() < -0.1);
            assert!((p.task.loss(&w1, &w2) - p.levels[k]).abs() < 1e-12);
        }
    }

    #[test]
    fn a_start_ten_times_smaller() {
        let (small, smaller) = (run(0), run(2));
        let (a, b) = (halves(&small, &small.flow), halves(&smaller, &smaller.flow));
        for (k, text) in ["0.77", "1.28", "2.13", "3.55", "5.92"].iter().enumerate() {
            let later = b[k] - a[k];
            assert!(reads(later, 2, text), "{k}: {later}");
            assert!((later - 10f64.ln() / small.problem.modes.s[k]).abs() < 0.003, "{k}: {later}");
        }
        assert!(b.windows(2).all(|w| w[0] < w[1]));
        let gaps = |h: &[f64]| h.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>();
        assert!(gaps(&b).iter().zip(gaps(&a)).all(|(x, y)| *x > y));
    }

    #[test]
    fn a_large_start() {
        let s = run(3);
        let small = run(0);
        let p = &s.problem;
        assert_eq!(s.descent.samples[0].held, 3);
        for (k, least) in [(1, 1.47), (2, 0.33), (3, 0.074), (4, 0.012)] {
            assert!(s.flow.nearest(k).unwrap().0 > least && s.descent.nearest(k).unwrap().0 > least, "{k}");
        }
        for k in 1..5 {
            assert!(small.flow.nearest(k).unwrap().0 < 0.008 && small.descent.nearest(k).unwrap().0 < 0.008, "{k}");
        }
        assert!(reads(p.d0.square().sqrt(), 2, "2.39"));
        let (d, f) = (s.descent.last().unwrap(), s.flow.last().unwrap());
        assert!(f.kept < 1e-10 && reads(d.kept, 3, "0.040"), "{} {}", f.kept, d.kept);
        let growth = s.sweep.growth(p).unwrap();
        assert!((growth - 1.0).abs() < 0.01, "{growth}");
        let all: Vec<f64> = s.sweep.change.iter().map(|c| c.unwrap()).collect();
        assert!(all.windows(2).all(|w| (w[1] / w[0] - 2.0).abs() < 0.06), "{all:?}");
        assert!(reads(d.sharp, 2, "6.65") && reads(f.sharp, 2, "6.66") && p.flattest() == 6.0);
        // no stairs: the loss passes the first two levels quickly; the small start rests there
        for k in 1..3 {
            for r in [&s.flow, &s.descent] {
                let (a, b) = r.dwell(p.levels[k]).unwrap();
                assert!(b - a < 0.11, "{k}: {a} {b}");
            }
        }
        let (a, b) = small.flow.dwell(small.problem.levels[1]).unwrap();
        let (c, d) = small.flow.dwell(small.problem.levels[2]).unwrap();
        assert!(reads(b - a, 2, "0.57") && reads(d - c, 1, "1.5"), "{} {}", b - a, d - c);
    }

    #[test]
    fn a_narrow_middle() {
        let s = run(4);
        let p = &s.problem;
        assert_eq!((p.learnable(), p.levels.len()), (2, 3));
        assert!(reads(p.least(), 3, "0.869") && (p.least() - 0.5 * (1.08f64.powi(2) + 0.648f64.powi(2) + 0.3888f64.powi(2))).abs() < 1e-12);
        for r in [&s.flow, &s.descent] {
            let end = r.last().unwrap();
            assert!(end.near[2] < 5e-6 && (end.loss - p.least()).abs() < 5e-6 && end.held == 2);
        }
        // the map holding the first and the third mode: zero gradient, a saddle
        let a = [p.modes.s[0].sqrt(), 0.0, p.modes.s[2].sqrt()];
        let (w1, w2) = product::aligned(&p.modes, &a, &a, 3);
        let task = &p.task;
        let (u1, u2) = (Mat::from_fn(5, 2, |i, j| w1.get(i, if j == 0 { 0 } else { 2 })), Mat::from_fn(2, 5, |i, j| w2.get(if i == 0 { 0 } else { 2 }, j)));
        let (g1, g2) = task.gradients(&u1, &u2);
        assert!(g1.square() + g2.square() < 1e-20 && *task.curvatures(&u1, &u2).last().unwrap() < -0.1);
    }

    #[test]
    fn stop_early() {
        let mut s = run(5);
        // the film plays from the start and stops there
        assert!(s.clock.film.playing && s.clock.now() == 0.0);
        let mut frames = 0;
        while s.clock.film.playing && frames < 10_000 {
            s.advance(1.0 / 60.0, 1.0 / 60.0);
            frames += 1;
        }
        assert!(!s.clock.film.playing && (s.clock.now() - 6.2).abs() < 1e-9 && frames > 60);
        let d = s.descent.at_time(6.2).unwrap();
        assert!((d.t - 6.2).abs() < 1e-9 && d.held == 2 && reads(d.near[2] * 1e7, 1, "4.4"), "{:?}", d.near);
        assert!(d.sv[2..].iter().all(|v| *v < 0.001) && s.problem.setup.h == 6);
        assert_eq!(s.descent.last().unwrap().held, 6);
        assert!((1..=5).all(|k| s.descent.nearest(k).unwrap().0 < 0.008));
    }

    #[test]
    fn every_point_of_zero_loss_is_at_least_twice_s1_sharp() {
        let p = Problem::of(BASE);
        let mut rng = Rng::new(17);
        for _ in 0..20 {
            // the target split between the layers unevenly, mixed by an invertible matrix
            let split: Vec<f64> = (0..5).map(|_| (rng.range(-1.5, 1.5) as f64).exp()).collect();
            let a: Vec<f64> = (0..5).map(|k| p.modes.s[k].sqrt() * split[k]).collect();
            let b: Vec<f64> = (0..5).map(|k| p.modes.s[k].sqrt() / split[k]).collect();
            let (w1, w2) = product::aligned(&p.modes, &a, &b, 5);
            let mix = Mat::random(5, 5, 0.3, &mut rng).plus(&Mat::identity(5), 1.0);
            let inverse = {
                let mut cols = Vec::new();
                for j in 0..5 {
                    let mut e = vec![0.0; 5];
                    e[j] = 1.0;
                    let mut m = mix.at.clone();
                    cols.push(crate::math::linalg::solve(&mut m, &mut e, 5).unwrap());
                }
                Mat::from_fn(5, 5, |i, j| cols[j][i])
            };
            let (m1, m2) = (w1.times(&mix), inverse.times(&w2));
            assert!(m1.times(&m2).plus(&p.goal, -1.0).square() < 1e-20);
            let sharp = p.task.curvatures(&m1, &m2)[0];
            let top = |m: &Mat| m.singular_values()[0];
            assert!((sharp - (top(&m1).powi(2) + top(&m2).powi(2))).abs() < 1e-8 * sharp && sharp >= p.flattest() * (1.0 - 1e-12), "{sharp}");
        }
        // and a balanced lined-up point is exactly that flat
        let even: Vec<f64> = p.modes.s.iter().map(|x| x.sqrt()).collect();
        let (e1, e2) = product::aligned(&p.modes, &even, &even, 5);
        assert!((p.task.curvatures(&e1, &e2)[0] - p.flattest()).abs() < 1e-9);
    }

    #[test]
    fn a_step_at_the_edge() {
        let s = run(6);
        let p = &s.problem;
        assert!(p.modes.s[0] == 3.0 && reads(2.0 / p.setup.eta, 2, "5.71"));
        assert_eq!(s.descent.ending(), Ending::Hops);
        let now = strengths(&s.descent.w1.times(&s.descent.w2), &p.modes);
        let (a, b) = s.descent.before.last().unwrap();
        let before = strengths(&a.times(b), &p.modes);
        let (lo, hi) = (now[0].min(before[0]), now[0].max(before[0]));
        assert!(reads(lo, 2, "2.29") && reads(hi, 2, "3.57"), "{lo} {hi}");
        let swings = s.descent.swings(p);
        assert!(swings.iter().skip(1).all(|w| *w < 1e-3 * swings[0]));
        for k in 1..5 {
            assert!((now[k] - p.modes.s[k]).abs() < 1e-3, "{k}");
        }
        let losses = [p.task.loss(&s.descent.w1, &s.descent.w2), p.task.loss(a, b)];
        assert!(reads(losses[0].min(losses[1]), 3, "0.163") && reads(losses[0].max(losses[1]), 3, "0.255"), "{losses:?}");
        // just under: it settles where the flow does
        let under = worked(Setup { eta: 0.32, ..TRIALS[6].setup });
        assert_eq!(under.descent.ending(), Ending::Settles);
        assert!(reads(under.descent.last().unwrap().sharp, 2, "6.00") && reads(2.0 / 0.32, 2, "6.25"));
    }

    #[test]
    fn from_data_signal_first_noise_later() {
        let (p, d) = descent_of(TRIALS[7].setup);
        assert!(reads(p.least(), 3, "0.576") && (d.last().unwrap().loss - p.least()).abs() < 1e-3);
        let (least, at) = d.least_fresh().unwrap();
        let end = d.last().unwrap().fresh;
        assert!(reads(least, 3, "0.937") && (at - 11.0).abs() < 0.5 && reads(end, 2, "1.14") && reads(end - least, 2, "0.20"), "{least} {at} {end}");
        assert!(reads(p.modes.s[2], 2, "0.46") && reads(p.modes.s[3], 2, "0.38") && reads(p.modes.s[4], 2, "0.14"));
        // it is least after the teacher's two modes are learned, and before the next
        let rises = d.reaches(2, HALF * p.modes.s[2]).unwrap();
        assert!(d.reaches(1, HALF * p.modes.s[1]).unwrap() < at && at < rises);
        for (setup, gap) in [(Setup { size: 0.5, ..TRIALS[7].setup }, "0.06"), (Setup { count: 200, ..TRIALS[7].setup }, "0.003"), (Setup { noise: 0.1, ..TRIALS[7].setup }, "0.005")] {
            let (_, d) = descent_of(setup);
            let (least, _) = d.least_fresh().unwrap();
            let decimals = gap.len() - 2;
            assert!(reads(d.last().unwrap().fresh - least, decimals, gap), "{gap}: {}", d.last().unwrap().fresh - least);
        }
    }

    #[test]
    fn a_lopsided_start_ends_sharper() {
        let s = worked(LOPSIDED);
        assert!(reads(s.descent.last().unwrap().sharp, 1, "14.9") && reads(s.flow.last().unwrap().sharp, 1, "14.9") && s.problem.flattest() == 6.0);
        // the flow keeps the imbalance it starts with
        assert!(s.flow.last().unwrap().kept < 1e-9 * s.problem.d0.square().sqrt());
    }

    #[test]
    fn the_flow_keeps_the_imbalance_and_lined_up_modes_are_pairs() {
        for k in [0, 1, 4, 6] {
            let s = run(k);
            let d0 = s.problem.d0.square().sqrt();
            assert!(s.flow.samples.iter().all(|x| x.kept < 1e-9 * (1.0 + d0)), "{k}");
        }
        // lined up and lopsided: each mode is its own pair of numbers, under the flow and
        // under descent
        let setup = Setup { begin: Begin::Lined, ratio: 2.0, size: 0.05, eta: 0.1, ..BASE };
        let s = worked(setup);
        let p = &s.problem;
        for x in &s.flow.samples {
            for k in 0..5 {
                assert!((x.st[k] - p.pair_at(k, x.t)).abs() < 1e-6, "{k} at {}", x.t);
            }
        }
        for x in &s.descent.samples {
            let steps = (x.t / setup.eta).round() as usize;
            for k in 0..5 {
                let mut w = p.pairs[k];
                for _ in 0..steps {
                    w = Pair::new(p.modes.s[k], 1.0).step(w, setup.eta);
                }
                assert!((x.st[k] - w[0] * w[1]).abs() < 1e-9, "{k} at step {steps}");
            }
        }
    }

    #[test]
    fn a_link_leads_back_to_its_state() {
        for k in 0..TRIALS.len() {
            let mut a = ProdN::create();
            a.set_up(k);
            a.looking.lines = Lines::Strengths;
            a.setup.ratio = 1.5;
            a.refresh();
            a.clock.film.pause();
            a.clock.seek(1.25);
            let link = a.link().unwrap();
            assert!(link.chars().all(|c| c.is_ascii_alphanumeric() || "-._,=&".contains(c)), "{link}");
            let mut b = ProdN::create();
            b.open_link(&link);
            assert_eq!((a.setup, a.looking), (b.setup, b.looking), "{k}: {link}");
            assert!((b.clock.now() - 1.25).abs() < 1e-9 && !b.clock.film.playing, "{k}");
        }
        // as it opens, no link; nonsense changes nothing it cannot read
        assert!(ProdN::create().link().is_none());
        let mut c = ProdN::create();
        c.open_link("n=99&m=x&s=a,b&e=-3&z=NaN&l=nothing&at=-5");
        assert!(c.setup.n == MOST && c.setup.m == 5 && c.setup.eta == ETA_RANGE[0] && c.setup.size == 1e-3);
    }

    #[test]
    fn degenerate_settings_are_finite_and_end() {
        let one = Setup { n: 1, m: 1, h: 1, ..BASE };
        let cases = [
            one,
            Setup { s: [0.0; MOST], ..BASE },
            Setup { s: preset(2, 5), ..BASE },
            Setup { s: preset(3, 5), size: 2.0, ..BASE },
            Setup { size: 2.0, eta: 1.0, n: 3, m: 3, h: 3, ..BASE },
            Setup { eta: 1e-3, size: 1e-4, ..one },
            Setup { kind: Kind::Data, count: 4, n: 3, m: 3, h: 3, noise: 0.0, ..BASE },
            Setup { kind: Kind::Data, noise: 1.5, h: 1, ..BASE },
            Setup { begin: Begin::Lined, h: 8, ratio: 8.0, ..BASE },
            Setup { begin: Begin::Lined, h: 1, ratio: 0.125, ..BASE },
        ];
        for (i, c) in cases.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let mut s = ProdN::create();
            s.setup = *c;
            s.refresh();
            // a few slices, as frames would take them
            for _ in 0..3 {
                s.advance(0.1, 0.016);
            }
            s.finish();
            let p = &s.problem;
            assert!(p.end.is_finite() && p.end >= END_LEAST && p.end <= END_MOST && p.early > 0.0, "{i}");
            assert!(s.goals().iter().all(|g| g.is_finite()), "{i}: {:?}", s.goals());
            for r in [&s.descent, &s.flow] {
                assert!(r.done(), "{i}");
                for x in &r.samples {
                    assert!(x.t.is_finite() && x.loss.is_finite() && x.sv.iter().all(|v| v.is_finite()), "{i}");
                }
            }
            let _ = (s.ending_words(), s.data_words(), s.state_link());
            assert!(t0.elapsed().as_secs_f64() < 2.0, "{i}");
        }
    }

    /// No experiment's flow runs out of steps.
    #[test]
    #[ignore]
    fn every_experiments_flow_is_worked_out_to_its_end() {
        for k in 0..TRIALS.len() {
            let s = run(k);
            assert!(s.flow.stopped.is_none() && s.flow.samples.len() == s.flow.times.len(), "{k}: {}", s.flow.effort);
            eprintln!("{k}: {} steps", s.flow.effort);
        }
    }

    /// The stiffest settings: the flow stops after its most steps, and says where.
    #[test]
    #[ignore]
    fn the_stiffest_settings_stop_the_flow_in_time() {
        for c in [Setup { size: 2.0, eta: 1.0, n: 8, m: 8, h: 8, ..BASE }, Setup { kind: Kind::Data, count: 4, n: 8, m: 8, h: 8, noise: 0.0, ..BASE }] {
            let t0 = std::time::Instant::now();
            let s = worked(c);
            assert!(s.flow.done() && s.descent.done() && t0.elapsed().as_secs_f64() < 5.0);
            assert!(s.flow.effort <= FLOW_STEPS_MOST + 400 && s.flow.samples.iter().all(|x| x.loss.is_finite()));
        }
    }

    #[test]
    fn work_in_slices_is_the_same_as_all_at_once() {
        let mut a = ProdN::create();
        a.set_up(1);
        let mut frames = 0;
        while a.computing() && frames < 100_000 {
            let tiny = crate::clock::Budget::new(0.0);
            a.descent.work(&a.problem, &tiny);
            a.flow.work(&a.problem, &tiny);
            frames += 1;
        }
        let b = run(1);
        assert!(frames > 10);
        for (x, y) in [(&a.descent, &b.descent), (&a.flow, &b.flow)] {
            assert_eq!(x.samples.len(), y.samples.len());
            let (p, q) = (x.last().unwrap(), y.last().unwrap());
            assert!(p.t == q.t && p.w1 == q.w1 && p.w2 == q.w2);
        }
    }

    #[test]
    fn the_film_waits_for_the_work_and_comes_to_rest() {
        let mut s = ProdN::create();
        s.set_up(0);
        let mut t = 0.0;
        for _ in 0..2000 {
            s.advance(1.0 / 60.0, 1.0 / 60.0);
            assert!(s.clock.now() <= s.ready() + 1e-9);
            t += 1.0 / 60.0;
            if !s.clock.film.playing && !s.computing() {
                break;
            }
        }
        assert!(!s.clock.film.playing && (s.clock.now() - s.problem.end).abs() < 1e-6 && t >= FILM_SECONDS - 0.1, "{t}");
    }

    #[test]
    fn the_layout_fits_every_canvas() {
        for (w, h, inset) in [(1080.0, 1000.0, 0.0), (1600.0, 1000.0, 0.0), (390.0, 760.0, 40.0), (700.0, 500.0, 0.0), (300.0, 420.0, 0.0), (240.0, 180.0, 0.0), (150.0, 120.0, 0.0)] {
            let lay = Layout::of(Vec2::new(w, h), inset);
            let rects = [lay.main, lay.bars, lay.lens];
            for r in rects.iter().chain(&lay.film).chain(&lay.tabs) {
                assert!(r.0.is_finite() && r.1.is_finite() && r.1.x >= r.0.x && r.1.y >= r.0.y, "{w}x{h}");
            }
            if !lay.compact {
                for r in [lay.main, lay.lens] {
                    assert!(r.0.x >= 0.0 && r.1.x <= w + 0.5 && r.0.y >= inset && r.1.y <= h + 0.5, "{w}x{h}: {r:?}");
                }
                // the lens is beside the main chart or under it
                assert!(lay.lens.0.x >= lay.bars.1.x || lay.lens.0.y >= lay.main.1.y, "{w}x{h}");
            }
            // the strip of bars is wide enough for its handles (a chart narrower than 24
            // pixels has none)
            if lay.view.y >= 200.0 && lay.view.x >= 240.0 {
                assert!(!Plot::new(lay.bars, [0.0, 1.0], [0.0, 1.0]).tiny(), "{w}x{h}");
            }
        }
    }

    #[test]
    fn a_bare_picture_keeps_the_runs_and_everything_brings_the_rest_back() {
        // the scene opens with everything drawn, in full, and a part drawn in full is
        // drawn in the very colour it always was
        assert_eq!(ProdN::create().parts, Parts::FULL);
        for part in Part::ALL {
            assert_eq!((Parts::FULL.ink(part), Parts::FULL.name_ink(part)), (1.0, 1.0), "{part:?}");
        }
        for c in [DESCENT, FLOW, FLOW.a(0.9), PAIR.a(0.9), TARGET, TARGET.a(0.6), TARGET.a(0.55), NEAR, NEAR.a(0.85), LIMIT, CURVATURE.a(0.9), KEPT.a(0.5), ALARM.a(0.45), pal::DIM.a(0.7)] {
            assert_eq!(dimmed(c, 1.0), c);
            assert_eq!(dimmed(c, 0.0).0, [c.0[0], c.0[1], c.0[2], 0]);
            assert!((dimmed(c, 0.5).0[3] as f32 - 0.5 * c.0[3] as f32).abs() <= 0.5);
        }
        // bare: the runs' lines and their dots, in the main chart and the lens; no other
        // line, level, curve or mark, and no name, number or words
        for part in Part::ALL {
            let kept = matches!(part, Part::Descent | Part::Flow | Part::Lens);
            assert_eq!(Parts::BARE.ink(part) > 0.0, kept, "{part:?}");
            assert_eq!(Parts::BARE.name_ink(part), 0.0, "{part:?}");
        }
        // a name goes with its part, and with the names
        let some = Parts { limit: false, ..Parts::FULL };
        assert!(some.name_ink(Part::Limit) == 0.0 && some.name_ink(Part::Floor) == 1.0);
        let faint = Parts { levels: 0.3, ..Parts::FULL };
        assert!(faint.ink(Part::Levels) == 0.3 && faint.name_ink(Part::Levels) == 1.0);
        assert_eq!(Parts { names: false, ..Parts::FULL }.name_ink(Part::Limit), 0.0);
        // what the folded part says beside its heading
        assert_eq!([Parts::FULL.note(), Parts::BARE.note(), some.note(), faint.note()], ["", "bare", "1 off", "fainter"]);
        // "everything" from any state: all of it, in full, and the link as the scene opens
        let mut s = ProdN::create();
        s.parts = Parts { pairs: 0.2, near: 0.5, lens: true, ..Parts::BARE };
        assert!(s.link().is_some());
        s.parts = Parts::FULL;
        assert!(Part::ALL.iter().all(|p| s.parts.ink(*p) == 1.0) && s.link().is_none());
    }

    #[test]
    fn a_link_carries_what_is_drawn_and_an_old_link_draws_everything() {
        let there_and_back = |parts: Parts| {
            let mut a = ProdN::create();
            a.set_up(3);
            a.parts = parts;
            let link = a.link().unwrap();
            assert!(link.chars().all(|c| c.is_ascii_alphanumeric() || "-._,=&".contains(c)), "{link}");
            let mut b = ProdN::create();
            b.open_link(&link);
            assert_eq!((b.setup, b.looking, b.parts), (a.setup, a.looking, a.parts), "{link}");
            link
        };
        let link = there_and_back(Parts { descent: false, near_on: false, near: 0.4, pairs: 0.25, words: false, lens: false, ..Parts::FULL });
        assert!(link.ends_with("&off=dnws&dim=p0.25,n0.4"), "{link}");
        assert!(there_and_back(Parts::BARE).ends_with("&off=ptlneogaxw"));
        for part in Part::ALL {
            let mut parts = Parts::FULL;
            *parts.knobs(part).0 = false;
            assert!(there_and_back(parts).ends_with(&format!("&off={}", part.letter())), "{part:?}");
        }
        // with everything drawn, nothing is added: as the scene opens, no link at all
        let link = there_and_back(Parts::FULL);
        assert!(!link.contains("off=") && !link.contains("dim="), "{link}");
        assert!(ProdN::create().link().is_none());
        let mut c = ProdN::create();
        c.parts.pairs = 0.5;
        assert_eq!(c.link().as_deref(), Some("k=target&n=5&m=5&h=5&s=3,1.8,1.08,0.648,0.3888&d=1&b=random&z=0.001&q=1&r=1&e=0.1&y=values&x=t&l=loss&dim=p0.5"));
        // a link from before the switches opens as it did, everything drawn (even over a
        // bare picture), and is given back as it was
        let old = "k=target&n=3&m=3&h=3&s=3,1,0.3&d=2&b=random&z=0.001&q=1&r=2&e=0.1&y=values&x=log&l=loss";
        let mut d = ProdN::create();
        d.parts = Parts::BARE;
        d.open_link(old);
        assert_eq!((d.setup, d.looking, d.parts), (TRIALS[1].setup.kept(), TRIALS[1].looking, Parts::FULL));
        assert_eq!(d.link().as_deref(), Some(old));
        // nonsense: letters it does not know, and strengths that are no number or out of
        // range (kept between the faintest and full), or for a part without a slider
        let mut e = ProdN::create();
        e.open_link("off=zq!d&dim=p7,n-1,tx,l0.5,q0.3,d0.5,");
        assert_eq!(e.parts, Parts { descent: false, near: FAINTEST, levels: 0.5, ..Parts::FULL });
    }

    #[test]
    fn an_experiment_switches_on_what_its_caption_points_at_and_nothing_else() {
        for (k, trial) in TRIALS.iter().enumerate() {
            // over a picture barer than bare, one slider down: what the caption points at
            // comes on (at the strength it had), and the rest is left as it was
            let mut s = ProdN::create();
            let before = Parts { descent: false, flow: false, lens: false, near: 0.3, ..Parts::BARE };
            s.parts = before;
            s.set_up(k);
            for part in Part::ALL {
                assert_eq!(s.parts.ink(part) > 0.0, trial.needs.contains(&part), "{k}: {part:?}");
            }
            assert!(s.parts.near == 0.3 && (s.parts.ink(Part::Near) == 0.3) == trial.needs.contains(&Part::Near));
            // over everything: everything
            let mut t = ProdN::create();
            t.set_up(k);
            assert_eq!(t.parts, Parts::FULL, "{k}");
            // what each caption points at, by its words
            for (words, part) in [
                ("descent", Part::Descent),
                ("Descent", Part::Descent),
                ("flow", Part::Flow),
                ("Grey", Part::Pairs),
                ("green level", Part::Target),
                ("their target's", Part::Target),
                ("2s_1", Part::Target),
                ("dashed level", Part::Levels),
                ("pale green", Part::Near),
                (r"\|P - A_", Part::Near),
                (r"2/\eta", Part::Limit),
                ("floor", Part::Floor),
                (r"\|D(0)\|", Part::Guides),
                (r"in proportion to $\eta$", Part::Guides),
                ("this lens", Part::Lens),
                ("In the grids", Part::Lens),
                ("(red)", Part::Lens),
            ] {
                assert!(!trial.caption.contains(words) || trial.needs.contains(&part), "{k}: “{words}” wants {part:?}");
            }
        }
    }
}
