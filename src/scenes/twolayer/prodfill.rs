//! Filling in a matrix: two layers, y = W₁W₂x, fitted to some of the entries of an m × n
//! matrix (each from 2 to 6) and left free on the rest, by gradient descent (step η) and
//! gradient flow from the same start, on one time axis t = kη. The loss is half the sum
//! of the squared misses on the seen entries, so whatever the gaps become is the
//! training rule's own doing. The matrix comes from a truth of rank r (or entries set by
//! hand), so the right answer in each gap is known.
//!
//! The picture: the matrix as a grid of cells (seen ones with their number and a frame,
//! a gap split into the flow's value, descent's and the truth's; a click hides or shows
//! a cell) over a chart of the gaps' values against time (for one gap, faintly, the flows
//! from a ladder of starting sizes, and the other fills as levels). Beside it a lens
//! chosen by tabs: the map in the plane (a 2 × 2), the singular values, the loss and the
//! error in the gaps, the three other fills with their sums of singular values, the
//! sharpness against 2/η, the imbalance, the start as a dial (where the flow ends, and
//! how long it takes, against the start's size), and how many seen entries are enough.
//! The arithmetic is `crate::math::matfill`'s (on `product::Mat`).
//!
//! Conventions, which the panel states: the start's size α is the spread of each entry
//! (random) or the length of each of W₁'s orthonormal columns or rows (with W₂ = 0); the
//! error in the gaps is the root of the mean squared difference from the truth there;
//! "rank" of a computed matrix counts the singular values above a hundredth of the
//! largest; the fit is reached when the loss is down to 1 % of its start.

use super::*;
use crate::math::matfill::{self, LeastSum, Masked};
use crate::math::product::Mat;
use crate::scenes::linalg::bench;
use crate::scenes::stats::plot::{self, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};

pub const DEF: SceneDef = SceneDef {
    id: "prodfill",
    title: "Filling in a matrix: what the gaps become",
    group: GROUP,
    blurb: "Two layers fitted to some entries of a matrix and left free on the rest: in the cases tried here a large start with product 0 leaves the gaps near 0, and a small start can fill them as the matrix of lowest rank that fits, the more often the more entries are seen and the smaller the start.",
    make: |_| Box::new(ProdFill::create()),
};

// ----- the problem ---------------------------------------------------------------------

/// The largest number of rows or columns, and of cells.
const MOST: usize = 6;
const CELLS: usize = MOST * MOST;
/// The widest hidden layer, and the highest rank of a truth.
const H_MOST: usize = 8;
const RANK_MOST: usize = 3;
const ALPHA_RANGE: [f64; 2] = [1e-8, 3.0];
const ETA_RANGE: [f64; 2] = [1e-3, 1.0];
/// The largest an entry set by hand may be.
const ENTRY_MOST: f64 = 9.0;

/// How the start is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Begin {
    /// Independent normal entries of spread α in both layers.
    Random,
    /// W₂ = 0 and W₁ = α·(orthonormal columns or rows): a product of 0.
    Zero,
}

/// Every setting that defines a run.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    /// Rows m and columns n of the matrix.
    m: usize,
    n: usize,
    /// The truth: of rank `rank`, made from `truth_seed`, unless its entries were set by
    /// hand (row by row, `MOST` to a row).
    rank: usize,
    truth_seed: u64,
    entries: Option<[f64; CELLS]>,
    /// Which cells are seen: bit i·MOST + j.
    seen: u64,
    /// The hidden width h.
    h: usize,
    begin: Begin,
    /// The start's size α, and the seed of its directions.
    alpha: f64,
    seed: u64,
    /// The length of a step.
    eta: f64,
}

fn bit(i: usize, j: usize) -> u64 {
    1u64 << (i * MOST + j)
}

/// Every cell of an m × n matrix seen.
fn all_seen(m: usize, n: usize) -> u64 {
    (0..m).flat_map(|i| (0..n).map(move |j| bit(i, j))).fold(0, |a, b| a | b)
}

/// A pattern with `hidden` of the m × n cells hidden, chosen at random from `seed`.
fn pattern(m: usize, n: usize, hidden: usize, seed: u64) -> u64 {
    let mut cells: Vec<(usize, usize)> = (0..m).flat_map(|i| (0..n).map(move |j| (i, j))).collect();
    let mut rng = Rng::new(seed.wrapping_mul(2_654_435_761).wrapping_add(97));
    rng.shuffle(&mut cells);
    let mut seen = all_seen(m, n);
    for &(i, j) in cells.iter().take(hidden) {
        seen &= !bit(i, j);
    }
    seen
}

impl Setup {
    /// The same, every number brought inside its range (a link or a control can bring
    /// anything).
    fn kept(mut self) -> Setup {
        self.m = self.m.clamp(2, MOST);
        self.n = self.n.clamp(2, MOST);
        self.rank = self.rank.clamp(1, RANK_MOST.min(self.m).min(self.n));
        self.h = self.h.clamp(1, H_MOST);
        let finite = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        self.alpha = finite(self.alpha, ALPHA_RANGE[0], ALPHA_RANGE[1], 1e-3);
        self.eta = finite(self.eta, ETA_RANGE[0], ETA_RANGE[1], 0.1);
        self.seen &= all_seen(self.m, self.n);
        if let Some(e) = self.entries.as_mut() {
            for (k, v) in e.iter_mut().enumerate() {
                let inside = k / MOST < self.m && k % MOST < self.n;
                *v = if inside { finite(*v, -ENTRY_MOST, ENTRY_MOST, 0.0) } else { 0.0 };
            }
        }
        self
    }

    fn is_seen(&self, i: usize, j: usize) -> bool {
        i < self.m && j < self.n && self.seen & bit(i, j) != 0
    }

    /// The pattern of seen cells, row by row.
    fn mask(&self) -> Vec<bool> {
        (0..self.m).flat_map(|i| (0..self.n).map(move |j| (i, j))).map(|(i, j)| self.is_seen(i, j)).collect()
    }

    fn hidden(&self) -> usize {
        self.m * self.n - self.mask().iter().filter(|s| **s).count()
    }

    /// The truth: the entries set by hand, or a matrix of rank r from its seed.
    fn truth(&self) -> Mat {
        match self.entries {
            Some(e) => Mat::from_fn(self.m, self.n, |i, j| e[i * MOST + j]),
            None => {
                let mut rng = Rng::new(self.truth_seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407 ^ (self.m * 16 + self.n) as u64));
                matfill::low_rank(self.m, self.n, self.rank, &mut rng)
            }
        }
    }

    /// The truth's entries, to be set by hand from here on.
    fn entries_now(&self) -> [f64; CELLS] {
        let t = self.truth();
        std::array::from_fn(|k| if k / MOST < self.m && k % MOST < self.n { t.get(k / MOST, k % MOST) } else { 0.0 })
    }

    /// The start for a size α: the same directions for every α (so that α alone changes
    /// between two starts of a ladder or the dial).
    fn start(&self, alpha: f64) -> (Mat, Mat) {
        let mut rng = Rng::new(self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(31));
        match self.begin {
            Begin::Random => (Mat::random(self.m, self.h, 1.0, &mut rng).scaled(alpha), Mat::random(self.h, self.n, 1.0, &mut rng).scaled(alpha)),
            Begin::Zero => matfill::product_zero_start(self.m, self.h, self.n, alpha, &mut rng),
        }
    }

    /// What decides where the flow goes, whatever α and η are: what the dial and the
    /// count of entries are kept for.
    fn without_size(&self) -> Setup {
        Setup { alpha: 1.0, eta: 1.0, ..*self }
    }
}

/// A 2 × 2 with one gap, in closed form: the entry opposite the gap (a), the two beside it
/// (b and c), and the fills of lowest rank (bc/a) and of least sum of singular values.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Two {
    a: f64,
    b: f64,
    c: f64,
    lowest: Option<f64>,
    least: f64,
}

/// The problem a setup makes: the loss, the truth and the other fills, the start, and
/// how long the runs go on.
#[derive(Clone, Debug)]
struct Problem {
    setup: Setup,
    task: Masked,
    truth: Mat,
    /// The truth's singular values, and its rank (singular values above a billionth of
    /// the largest).
    truth_s: Vec<f64>,
    truth_rank: usize,
    /// Zeros in the gaps; the only fill of rank 1, when the seen entries single one out.
    zeros: Mat,
    lowest: Option<Mat>,
    two: Option<Two>,
    /// The gaps, row by row.
    gaps: Vec<(usize, usize)>,
    w1: Mat,
    w2: Mat,
    d0: Mat,
    /// How long the runs go on (t), and the earliest time a logarithmic axis shows.
    end: f64,
    early: f64,
    /// The size of the largest entry worth colouring: what the cells' colours are scaled by.
    scale: f64,
    sound: bool,
}

/// The longest a run may go on (t), and the shortest.
const END_MOST: f64 = 150.0;
const END_LEAST: f64 = 2.0;
/// The loss counted as fitted, as a share of the start's: when the runs may stop.
const FITTED: f64 = 1e-10;
/// The share of the start's loss at which the fit is said to be reached ("the time to fit").
const FIT_SHARE: f64 = 0.01;
/// "Rank" of a computed matrix: its singular values above this share of the largest.
const RANK_SHARE: f64 = 0.01;

impl Problem {
    fn of(setup: Setup) -> Problem {
        let s = setup.kept();
        let truth = s.truth();
        let task = Masked::new(truth.clone(), &s.mask());
        let truth_s = truth.singular_values();
        let truth_rank = matfill::numerical_rank(&truth_s, 1e-9);
        let zeros = matfill::zeros_fill(&task);
        let lowest = matfill::rank_one_fill(&task);
        let gaps: Vec<(usize, usize)> = (0..s.m).flat_map(|i| (0..s.n).map(move |j| (i, j))).filter(|&(i, j)| !s.is_seen(i, j)).collect();
        let two = match gaps.as_slice() {
            [(i, j)] if s.m == 2 && s.n == 2 => {
                // (a opposite the gap, b above or below it, c beside it: [[a, b], [c, ?]])
                let (a, b, c) = (truth.get(1 - i, 1 - j), truth.get(1 - i, *j), truth.get(*i, 1 - j));
                Some(Two { a, b, c, lowest: matfill::lowest_rank_2x2(a, b, c), least: matfill::least_sum_2x2(a, b, c) })
            }
            _ => None,
        };
        let (w1, w2) = s.start(s.alpha);
        let d0 = matfill::imbalance(&w1, &w2);
        let biggest = |x: &Mat| x.at.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = biggest(&truth).max(biggest(&w1.times(&w2))).max(1e-9);
        let sound = w1.finite() && w2.finite() && truth.finite();
        let mut p = Problem { setup: s, task, truth, truth_s, truth_rank, zeros, lowest, two, gaps, w1, w2, d0, end: END_LEAST, early: 0.01, scale, sound };
        p.end = p.end_time();
        p.early = s.eta.max(p.end / 300.0).min(p.end / 10.0);
        p
    }

    /// How long the runs go on: until a quick run of descent from the start, in steps
    /// short enough to follow the flow closely (half over the bound on the curvature,
    /// chosen afresh every few steps), has its loss down to `FITTED` of the start's, and a
    /// tenth longer; with one gap, long enough for the ladder's smallest start too. (A
    /// narrow middle that cannot fit goes on to the longest.)
    fn end_time(&self) -> f64 {
        let fit = |w1: &Mat, w2: &Mat| -> f64 {
            let l0 = self.task.loss(w1, w2);
            if !(l0.is_finite() && l0 > 0.0) {
                return END_LEAST;
            }
            let (mut a, mut b) = (w1.clone(), w2.clone());
            let mut t = 0.0f64;
            for _ in 0..ESTIMATE_STEPS / 8 {
                if self.task.loss(&a, &b) <= FITTED * l0 {
                    return (1.1 * t).max(END_LEAST).min(END_MOST);
                }
                let h = 0.5 / self.task.curvature_bound(&a, &b).max(1e-9);
                for _ in 0..8 {
                    (a, b) = self.task.step(&a, &b, h);
                }
                t += 8.0 * h;
                if !(a.finite() && b.finite()) || t > END_MOST {
                    break;
                }
            }
            END_MOST
        };
        let mut end = fit(&self.w1, &self.w2);
        if self.gaps.len() == 1 {
            let least = LADDER.iter().copied().fold(f64::INFINITY, f64::min);
            let (a, b) = self.setup.start(least);
            end = end.max(fit(&a, &b));
        }
        end
    }

    fn start_loss(&self) -> f64 {
        self.task.loss(&self.w1, &self.w2)
    }

    /// The seen entries pin the truth down near it among matrices of its rank.
    fn determined(&self) -> bool {
        matfill::determined_near(&self.task, self.truth_rank)
    }

    /// The fewest seen entries that could pin down a matrix of the truth's rank.
    fn free(&self) -> usize {
        matfill::free_numbers(self.setup.m, self.setup.n, self.truth_rank)
    }

    /// 2/η.
    fn limit(&self) -> f64 {
        2.0 / self.setup.eta
    }
}

/// The most steps the estimate of a run's length takes.
const ESTIMATE_STEPS: usize = 40_000;

// ----- the runs -----------------------------------------------------------------------

/// What is recorded of a run at one time.
#[derive(Clone, Debug)]
struct Sample {
    t: f64,
    /// The product P = W₁W₂ and its singular values (largest first).
    p: Mat,
    sv: Vec<f64>,
    /// The loss on the seen entries, and the error in the gaps.
    loss: f64,
    gap: f64,
    /// The sum of the singular values.
    sum: f64,
    sharp: f64,
    /// ‖D − D₀‖, the change in the imbalance since the start.
    kept: f64,
}

/// The most samples a run keeps (besides its first steps, kept one by one).
const SAMPLES: usize = 480;
/// The most steps of descent a run takes.
const STEPS_MOST: usize = 200_000;
/// The most products with the Hessian a sharpness takes.
const SHARP_PRODUCTS: usize = 120;
/// The most Runge–Kutta steps the flow of a run takes: a start large enough makes the
/// flow so stiff that following it further would take minutes.
const FLOW_STEPS_MOST: usize = 400_000;

/// A run of gradient descent or of gradient flow from a start, recorded at its sample
/// times and worked out a slice at a time. A light run (the ladder's) records the product
/// and the loss only.
#[derive(Clone, Debug)]
struct Run {
    flow: bool,
    light: bool,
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
    d0: Mat,
    /// It has gone beyond finite numbers (or grown without bound): it stops there.
    thrown: Option<usize>,
    /// The flow's Runge–Kutta steps so far, and the time it stopped at when they ran out.
    effort: usize,
    stopped: Option<f64>,
}

/// The sample times of a flow: evenly in time, and evenly in its logarithm from the
/// earliest time shown.
fn flow_times(end: f64, early: f64) -> Vec<f64> {
    let mut t: Vec<f64> = (0..=SAMPLES * 3 / 4).map(|i| end * i as f64 / (SAMPLES * 3 / 4) as f64).collect();
    let lo = (early * 0.5).ln();
    let k = SAMPLES / 4;
    t.extend((0..=k).map(|i| (lo + (end.ln() - lo) * i as f64 / k as f64).exp()));
    t.retain(|x| x.is_finite() && *x >= 0.0 && *x <= end);
    t.sort_by(f64::total_cmp);
    t.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * end);
    t
}

impl Run {
    fn new(p: &Problem, flow: bool) -> Run {
        Run::from(p, flow, false, p.w1.clone(), p.w2.clone())
    }

    fn from(p: &Problem, flow: bool, light: bool, w1: Mat, w2: Mat) -> Run {
        let (end, eta) = (p.end, p.setup.eta);
        let (times, steps) = if flow {
            (flow_times(end, p.early), Vec::new())
        } else {
            let last = ((end / eta).ceil() as usize).clamp(1, STEPS_MOST);
            let every = (last / (SAMPLES * 3 / 4)).max(1);
            let mut k: Vec<usize> = (0..=last.min(120)).collect();
            k.extend((0..=last).step_by(every));
            k.push(last);
            let lo = (p.early / eta).max(1.0).ln();
            let n = SAMPLES / 4;
            k.extend((0..=n).map(|i| ((lo + ((last as f64).ln() - lo) * i as f64 / n as f64).exp().round() as usize).min(last)));
            k.sort_unstable();
            k.dedup();
            (k.iter().map(|&j| j as f64 * eta).collect(), k)
        };
        let sound = p.sound && w1.finite() && w2.finite();
        let d0 = matfill::imbalance(&w1, &w2);
        Run { flow, light, times, steps, samples: Vec::new(), w1, w2, at: 0.0, step: 0, before: Vec::new(), dir: None, d0, thrown: if sound { None } else { Some(0) }, effort: 0, stopped: None }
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
        self.work_upto(p, budget, usize::MAX);
    }

    /// The same, `most` pieces of work at most.
    fn work_upto(&mut self, p: &Problem, budget: &crate::clock::Budget, most: usize) {
        let mut pieces = 0;
        while !self.done() && (pieces == 0 || !budget.spent()) && pieces < most {
            pieces += 1;
            let i = self.samples.len();
            if self.flow {
                let goal = self.times[i];
                if self.at < goal {
                    let remaining = goal - self.at;
                    let (a, b, done, steps) = p.task.flow_for(&self.w1, &self.w2, remaining, 400);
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
        let loss = p.task.loss_of(&pm);
        let (gap, _) = p.task.gap_error(&pm, &p.truth);
        if self.light {
            self.samples.push(Sample { t, p: pm, sv: Vec::new(), loss, gap, sum: f64::NAN, sharp: f64::NAN, kept: f64::NAN });
            return;
        }
        let sv = pm.singular_values();
        let sum = sv.iter().sum();
        let start = self.dir.as_ref().map(|(a, b)| (a, b));
        let c = p.task.sharpness(&self.w1, &self.w2, start, SHARP_PRODUCTS);
        self.dir = c.value.is_finite().then_some((c.d1, c.d2));
        let kept = matfill::imbalance(&self.w1, &self.w2).plus(&self.d0, -1.0).square().sqrt();
        self.samples.push(Sample { t, p: pm, sv, loss, gap, sum, sharp: c.value, kept });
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

    /// The product at place `place` (between samples, entry by entry on the straight line
    /// between them).
    fn product_at(&self, place: f64) -> Option<Mat> {
        let n = self.samples.len();
        if n == 0 || place.is_nan() || place < 0.0 {
            return None;
        }
        let i = (place.floor() as usize).min(n - 1);
        let a = &self.samples[i].p;
        match self.samples.get(i + 1) {
            Some(next) if place > i as f64 => Some(a.plus(&next.p.plus(a, -1.0), place - i as f64)),
            _ => Some(a.clone()),
        }
    }

    fn last(&self) -> Option<&Sample> {
        self.samples.last()
    }

    /// When the loss first falls to `level` (between samples, on the straight line between
    /// the logarithms of the two either side).
    fn time_to_loss(&self, level: f64) -> Option<f64> {
        let first = self.samples.first()?;
        if first.loss <= level {
            return Some(first.t);
        }
        let lg = |v: f64| v.max(1e-300).ln();
        self.samples.windows(2).find(|w| w[1].loss <= level).map(|w| {
            let (a, b) = (lg(w[0].loss), lg(w[1].loss));
            w[0].t + (w[1].t - w[0].t) * if b < a { ((a - lg(level)) / (a - b)).clamp(0.0, 1.0) } else { 1.0 }
        })
    }

    /// The time to fit: when the loss is first down to `FIT_SHARE` of its start.
    fn fit_time(&self) -> Option<f64> {
        let l0 = self.samples.first()?.loss;
        self.time_to_loss(FIT_SHARE * l0)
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

// ----- the other fills, the ladder, the dial and the count of entries ----------------------

/// The fill of least sum of singular values, worked out a slice at a time (Douglas–Rachford,
/// `matfill::LeastSum`), kept until the truth or what is seen changes.
#[derive(Clone, Debug, Default)]
struct Least {
    key: Option<(Mat, Vec<bool>)>,
    work: Option<LeastSum>,
}

/// The most rounds the iteration may take before it is taken as it is.
const LEAST_ROUNDS: usize = 60_000;

impl Least {
    fn current(&self, p: &Problem) -> bool {
        self.key.as_ref().is_some_and(|(t, s)| *t == p.truth && *s == p.task.seen)
    }

    fn done(&self, p: &Problem) -> bool {
        self.current(p) && self.work.as_ref().is_some_and(|w| w.done() || w.rounds >= LEAST_ROUNDS || !w.z.finite())
    }

    fn work(&mut self, p: &Problem, budget: &crate::clock::Budget) {
        if !self.current(p) {
            self.key = Some((p.truth.clone(), p.task.seen.clone()));
            self.work = Some(LeastSum::new(&p.task));
        }
        let mut pieces = 0;
        while !self.done(p) && (pieces == 0 || !budget.spent()) && pieces < SLICE {
            pieces += 1;
            if let Some(w) = self.work.as_mut() {
                w.iterate(64);
            }
        }
    }

    /// The fill, once worked out.
    fn fill(&self, p: &Problem) -> Option<&Mat> {
        if self.done(p) {
            self.work.as_ref().map(|w| &w.fill)
        } else {
            None
        }
    }

    #[cfg(test)]
    fn finish(&mut self, p: &Problem) {
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        while !self.done(p) {
            self.work(p, &unlimited);
        }
    }
}

/// The starting sizes of the ladder of flows drawn faintly with one gap.
const LADDER: [f64; 7] = [3.0, 1.0, 0.3, 0.1, 1e-2, 1e-3, 1e-6];

/// With one gap: the flows from the ladder's starting sizes (the visitor's start
/// otherwise), recorded at the flow's times, worked out after the two runs.
#[derive(Clone, Debug, Default)]
struct Ladder {
    key: Option<Setup>,
    runs: Vec<Run>,
}

impl Ladder {
    fn wanted(p: &Problem) -> bool {
        p.gaps.len() == 1
    }

    fn done(&self, p: &Problem) -> bool {
        !Ladder::wanted(p) || (self.key == Some(p.setup) && self.runs.iter().all(Run::done))
    }

    fn work(&mut self, p: &Problem, budget: &crate::clock::Budget) {
        if !Ladder::wanted(p) {
            return;
        }
        if self.key != Some(p.setup) {
            self.key = Some(p.setup);
            self.runs = LADDER
                .iter()
                .map(|&alpha| {
                    let (a, b) = p.setup.start(alpha);
                    Run::from(p, true, true, a, b)
                })
                .collect();
        }
        // (one run at a time, a slice of it)
        if let Some(r) = self.runs.iter_mut().find(|r| !r.done()) {
            r.work_upto(p, budget, SLICE);
        }
    }

    #[cfg(test)]
    fn finish(&mut self, p: &Problem) {
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        while !self.done(p) {
            self.work(p, &unlimited);
        }
    }
}

/// Where a flow ends, for the dial and the count of entries: the product once its loss is
/// down to a share of the start's (or at a time it is not followed past), and when the
/// loss was down to `FIT_SHARE` of the start's (the time to fit; between steps, on the
/// straight line between the logarithms of the loss either side).
#[derive(Clone, Debug)]
struct End {
    p: Mat,
    fit: Option<f64>,
    /// It never got down to the share asked for: the product is where it was at the end.
    unfinished: bool,
}

/// A flow followed to its end a slice at a time, in Runge–Kutta steps of `share` over the
/// bound on the curvature (as `Masked::flow_for` takes them with 0.02): until its loss is
/// down to `fitted` of the start's, or the time `cap`.
#[derive(Clone, Debug)]
struct Toward {
    w1: Mat,
    w2: Mat,
    t: f64,
    l0: f64,
    last: f64,
    fit: Option<f64>,
    steps: usize,
    cap: f64,
    fitted: f64,
    share: f64,
}

impl Toward {
    fn new(task: &Masked, w1: Mat, w2: Mat, cap: f64, fitted: f64, share: f64) -> Toward {
        let l0 = task.loss(&w1, &w2);
        Toward { w1, w2, t: 0.0, l0, last: l0, fit: None, steps: 0, cap, fitted, share }
    }

    /// At most `steps` more steps, and the end if it has come.
    fn advance(&mut self, task: &Masked, steps: usize) -> Option<End> {
        for _ in 0..steps {
            let finished = self.l0.is_nan() || self.l0 <= 0.0 || self.last <= self.fitted * self.l0;
            if finished || self.t >= self.cap || self.steps >= FLOW_STEPS_MOST || !(self.w1.finite() && self.w2.finite()) {
                return Some(End { p: self.w1.times(&self.w2), fit: if self.l0 > 0.0 { self.fit } else { Some(0.0) }, unfinished: !finished });
            }
            let dt = (self.share / task.curvature_bound(&self.w1, &self.w2).max(1e-12)).min(self.cap - self.t);
            (self.w1, self.w2) = task.flow_step(&self.w1, &self.w2, dt);
            let now = task.loss(&self.w1, &self.w2);
            if self.fit.is_none() && now <= FIT_SHARE * self.l0 {
                let lg = |v: f64| v.max(1e-300).ln();
                let part = if self.last > now { ((lg(self.last) - lg(FIT_SHARE * self.l0)) / (lg(self.last) - lg(now))).clamp(0.0, 1.0) } else { 1.0 };
                self.fit = Some(self.t + part * dt);
            }
            self.t += dt;
            self.last = now;
            self.steps += 1;
        }
        None
    }
}

/// The starting sizes of the dial, from the largest down.
const DIAL: [f64; 21] = [3.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 5e-3, 3e-3, 2e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8];
/// The share of the curvature bound the dial's and the count's flows step by: coarser
/// than the runs' 0.02 (a test holds that it moves no end shown by more than 10⁻⁴).
const COARSE: f64 = 0.05;

/// The start as a dial: where the flow ends from each of the dial's starting sizes (the
/// visitor's start otherwise), and how long it takes to fit. Worked out a slice at a time
/// while its lens is shown, kept until something other than the size and the step changes.
#[derive(Clone, Debug, Default)]
struct Dial {
    key: Option<Setup>,
    ends: Vec<Option<End>>,
    current: Option<(usize, Toward)>,
}

impl Dial {
    fn done(&self, p: &Problem) -> bool {
        self.key == Some(p.setup.without_size()) && self.ends.len() == DIAL.len() && self.ends.iter().all(Option::is_some)
    }

    fn work(&mut self, p: &Problem, budget: &crate::clock::Budget) {
        if self.key != Some(p.setup.without_size()) {
            *self = Dial { key: Some(p.setup.without_size()), ends: vec![None; DIAL.len()], current: None };
        }
        let mut pieces = 0;
        while (pieces == 0 || !budget.spent()) && pieces < SLICE {
            pieces += 1;
            if self.current.is_none() {
                let Some(i) = self.ends.iter().position(Option::is_none) else { return };
                let (a, b) = p.setup.start(DIAL[i]);
                self.current = Some((i, Toward::new(&p.task, a, b, END_MOST, FITTED, COARSE)));
            }
            let Some((i, mut e)) = self.current.take() else { return };
            match e.advance(&p.task, 200) {
                Some(end) => self.ends[i] = Some(end),
                None => self.current = Some((i, e)),
            }
        }
    }

    /// How many of the dial's flows are worked out.
    fn count(&self) -> usize {
        self.ends.iter().flatten().count()
    }

    #[cfg(test)]
    fn finish(&mut self, p: &Problem) {
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        while !self.done(p) {
            self.work(p, &unlimited);
        }
    }
}

/// How many random patterns each count of seen entries is tried with, and how far each
/// try's flow is followed: to a loss of `ENOUGH_FITTED` of its start, or the time
/// `ENOUGH_END`.
const TRIES: usize = 3;
const ENOUGH_END: f64 = 60.0;
const ENOUGH_FITTED: f64 = 1e-8;

/// How many entries are enough: for each count k of seen entries, `TRIES` random patterns
/// of the truth with k seen, and the error in the gaps of the flow from the visitor's
/// start, of zeros and of the least sum of singular values. Worked out a slice at a time
/// while its lens is shown, kept until the truth, the start or the width changes.
#[derive(Clone, Debug, Default)]
struct Enough {
    key: Option<Setup>,
    /// For each k from 1 to m·n − 1 and each try: the three errors (flow, zeros, least
    /// sum), once worked out.
    errors: Vec<Vec<Option<[f64; 3]>>>,
    /// The try under way: k − 1, the try, its problem, its flow and its least sum.
    current: Option<(usize, usize, Masked, Toward, LeastSum)>,
}

impl Enough {
    /// The counts tried: 1 to m·n − 1.
    fn counts(p: &Problem) -> usize {
        p.setup.m * p.setup.n - 1
    }

    fn key(p: &Problem) -> Setup {
        Setup { seen: 0, eta: 1.0, ..p.setup }
    }

    /// The pattern of try `j` with `k` entries seen.
    fn pattern_of(p: &Problem, k: usize, j: usize) -> Vec<bool> {
        let (m, n) = (p.setup.m, p.setup.n);
        let seen = pattern(m, n, m * n - k, 7919 * (k as u64) + 104_729 * (j as u64) + 13);
        (0..m).flat_map(|i| (0..n).map(move |c| (i, c))).map(|(i, c)| seen & bit(i, c) != 0).collect()
    }

    fn done(&self, p: &Problem) -> bool {
        self.key == Some(Enough::key(p)) && self.errors.len() == Enough::counts(p) && self.errors.iter().all(|e| e.iter().all(Option::is_some))
    }

    fn work(&mut self, p: &Problem, budget: &crate::clock::Budget) {
        if self.key != Some(Enough::key(p)) {
            *self = Enough { key: Some(Enough::key(p)), errors: vec![vec![None; TRIES]; Enough::counts(p)], current: None };
        }
        let mut pieces = 0;
        while (pieces == 0 || !budget.spent()) && pieces < SLICE {
            pieces += 1;
            if self.current.is_none() {
                let Some((k, j)) = (0..self.errors.len()).flat_map(|k| (0..TRIES).map(move |j| (k, j))).find(|&(k, j)| self.errors[k][j].is_none()) else { return };
                let task = Masked::new(p.truth.clone(), &Enough::pattern_of(p, k + 1, j));
                let e = Toward::new(&task, p.w1.clone(), p.w2.clone(), ENOUGH_END, ENOUGH_FITTED, COARSE);
                let least = LeastSum::new(&task);
                self.current = Some((k, j, task, e, least));
            }
            let Some((k, j, task, mut e, mut least)) = self.current.take() else { return };
            if !(least.done() || least.rounds >= LEAST_ROUNDS || !least.z.finite()) {
                least.iterate(64);
                self.current = Some((k, j, task, e, least));
                continue;
            }
            match e.advance(&task, 200) {
                Some(end) => {
                    let err = |x: &Mat| task.gap_error(x, &p.truth).0;
                    self.errors[k][j] = Some([err(&end.p), err(&matfill::zeros_fill(&task)), err(&least.fill)]);
                }
                None => self.current = Some((k, j, task, e, least)),
            }
        }
    }

    /// The mean of each error over the tries at count k + 1 (once all are worked out).
    fn mean(&self, k: usize) -> Option<[f64; 3]> {
        let row = self.errors.get(k)?;
        let all: Vec<[f64; 3]> = row.iter().copied().collect::<Option<Vec<_>>>()?;
        Some(std::array::from_fn(|q| all.iter().map(|e| e[q]).sum::<f64>() / all.len() as f64))
    }

    /// How many tries are worked out.
    fn count(&self) -> usize {
        self.errors.iter().flatten().flatten().count()
    }

    #[cfg(test)]
    fn finish(&mut self, p: &Problem) {
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        while !self.done(p) {
            self.work(p, &unlimited);
        }
    }
}
// ----- what the picture shows ------------------------------------------------------------

/// What the picture's right-hand side shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    Plane,
    Values,
    Loss,
    Fills,
    Sharp,
    Kept,
    Dial,
    Enough,
}

impl Lens {
    const ALL: [Lens; 8] = [Lens::Plane, Lens::Values, Lens::Loss, Lens::Fills, Lens::Sharp, Lens::Kept, Lens::Dial, Lens::Enough];

    fn index(self) -> usize {
        Lens::ALL.iter().position(|l| *l == self).unwrap_or(0)
    }

    fn word(self) -> &'static str {
        match self {
            Lens::Plane => "the map",
            Lens::Values => "singular values",
            Lens::Loss => "loss and gaps",
            Lens::Fills => "other fills",
            Lens::Sharp => "sharpness",
            Lens::Kept => "kept",
            Lens::Dial => "start as a dial",
            Lens::Enough => "how many?",
        }
    }

    fn short(self) -> &'static str {
        match self {
            Lens::Plane => "map",
            Lens::Values => "values",
            Lens::Loss => "loss",
            Lens::Fills => "fills",
            Lens::Sharp => "sharp",
            Lens::Kept => "kept",
            Lens::Dial => "dial",
            Lens::Enough => "enough",
        }
    }
}

/// How much of the picture is drawn, and how strongly: for a visitor who wants a barer
/// picture. None of it changes a run.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Show {
    /// The cells' colours (and how strong), the numbers in them, the truth's strip in
    /// each gap.
    colour_on: bool,
    colour: f32,
    numbers: bool,
    truth: bool,
    /// Each rule's lines and marks.
    flow: bool,
    descent: bool,
    /// With one gap, the faint flows from the ladder of starting sizes (and how strong).
    ladder_on: bool,
    ladder: f32,
    /// The other fills and the truth as levels on the charts.
    levels: bool,
    /// Names on the charts, and the words under them.
    labels: bool,
    /// The numbers along the axes.
    scale: bool,
    /// The key under the matrix.
    key: bool,
}

impl Show {
    const FULL: Show = Show { colour_on: true, colour: 1.0, numbers: true, truth: true, flow: true, descent: true, ladder_on: true, ladder: 1.0, levels: true, labels: true, scale: true, key: true };
    /// The runs' own lines and points, and the cells coloured by what the runs put there.
    const BARE: Show = Show { colour_on: true, colour: 1.0, numbers: false, truth: false, flow: true, descent: true, ladder_on: false, ladder: 1.0, levels: false, labels: false, scale: false, key: false };

    fn colour(&self) -> f32 {
        if self.colour_on {
            self.colour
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
}

/// How the picture is looked at.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Looking {
    lens: Lens,
    log: bool,
    show: Show,
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    setup: Setup,
    lens: Lens,
    log: bool,
}

/// A 2 × 2 truth's entries, row by row.
const fn two_by_two(a: f64, b: f64, c: f64, d: f64) -> [f64; CELLS] {
    let mut e = [0.0; CELLS];
    e[0] = a;
    e[1] = b;
    e[MOST] = c;
    e[MOST + 1] = d;
    e
}

/// The cells seen, given row by row as bits (bit j of row i: column j).
const fn rows(r: [u8; MOST]) -> u64 {
    let mut s = 0u64;
    let mut i = 0;
    while i < MOST {
        s |= (r[i] as u64) << (i * MOST);
        i += 1;
    }
    s
}

/// The opening matrix: [[1, 2], [−1, ?]], of rank 1 with −2 in its gap.
const ONE_GAP: Setup = Setup {
    m: 2,
    n: 2,
    rank: 1,
    truth_seed: 1,
    entries: Some(two_by_two(1.0, 2.0, -1.0, -2.0)),
    seen: rows([0b11, 0b01, 0, 0, 0, 0]),
    h: 2,
    begin: Begin::Zero,
    alpha: 1e-3,
    seed: 1,
    eta: 0.1,
};

/// A 5 × 5 of rank 1 with 12 of its 25 entries hidden.
const HALF: Setup = Setup {
    m: 5,
    n: 5,
    rank: 1,
    truth_seed: 1,
    entries: None,
    seen: rows([0b11000, 0b00011, 0b11010, 0b10111, 0b10100, 0]),
    h: 5,
    begin: Begin::Random,
    alpha: 1e-3,
    seed: 1,
    eta: 0.1,
};
/// The same truth with another 13 seen: one where the least sum of singular values misses.
const OTHER_HALF: Setup = Setup { seen: rows([0b11110, 0b01110, 0b11000, 0b01001, 0b01100, 0]), ..HALF };
/// A 5 × 5 of rank 2 with 7 of its entries hidden.
const RANK_TWO: Setup = Setup { rank: 2, truth_seed: 3, seen: rows([0b11010, 0b11111, 0b11110, 0b10111, 0b10100, 0]), ..HALF };
/// A 4 × 4 of rank 1 with its third row hidden.
const ROW_HIDDEN: Setup = Setup { m: 4, n: 4, h: 4, seen: rows([0b1111, 0b1111, 0, 0b1111, 0, 0]), ..HALF };
/// A hidden width of 1, from a large random start, on the second pattern.
const NARROW: Setup = Setup { h: 1, alpha: 1.0, eta: 0.05, ..OTHER_HALF };

const TRIALS: [Trial; 9] = [
    Trial { button: "one gap: a small start", caption: r"Seen: 1 and 2 in the top row, $-1$ under the 1; the gap is opposite $a = 1$, beside $b = 2$ and $c = -1$. From a small start with product 0 ($\alpha = 0.001$) the flow puts $-1.9955$ in the gap and descent $-1.9938$: within 0.007 of $bc/a = -2$, the only fill of rank 1 (green), past zeros (grey) and past $-1$, the fill of least sum of singular values (sand). In the map's lens the ellipse goes flat: the flow ends at $\sigma_2 = 0.0014$ against $\sigma_1 = 3.16$. Faint: the flows from the same start scaled to other sizes.", setup: ONE_GAP, lens: Lens::Plane, log: false },
    Trial { button: "the same from a large start with product 0", caption: r"The same matrix from a start of size $\alpha = 3$ with product 0: $W_1W_1^\top = 9I$, so the product first moves as $-9G$, which is 0 in the gap. The gap ends at $-0.015$ (flow) and $-0.002$ (descent): near zeros, though $-2$ fits as well, and the ellipse ends almost on the grey one of zeros in the gaps ($\sigma = 2.29$ and $0.87$ for both). With so large a start the step parts the two rules: descent ends $0.013$ from the flow, at sharpness $9.67$ ($\eta S = 0.97$, under 2).", setup: Setup { alpha: 3.0, ..ONE_GAP }, lens: Lens::Plane, log: false },
    Trial { button: "the start as a dial", caption: r"Where the flow from the start with product 0 ends against its size $\alpha$ (top), and how long it takes to fit (bottom). From $\alpha = 3$ the gap ends at $-0.015$; it passes the least sum's $-1$ between $\alpha = 0.3$ ($-0.96$) and $0.2$ ($-1.16$); at $\alpha = 10^{-4}$ it ends at $-1.9997$, and smaller starts end nearer still. The price of a small start: from $10^{-4}$ down, each tenfold smaller start takes $1.006$ longer to fit, which is $\ln(10)/\sigma_1$ (green line) with $\sigma_1 = 2.29$ the largest singular value of the seen entries with zeros in the gaps, as for a product that grows like $\alpha^2 e^{2\sigma_1 t}$ while it is small.", setup: ONE_GAP, lens: Lens::Dial, log: false },
    Trial { button: "rank 1, half of it hidden", caption: r"A $5 \times 5$ of rank 1 with 13 of its 25 entries seen; a matrix of rank 1 has $r(m + n - r) = 9$ free numbers. From a small random start ($\alpha = 0.001$) the error in the gaps falls with the loss on the seen entries: at $t = 150$ it is $0.0005$ for the flow and $0.0008$ for descent, where zeros would be $0.92$ off and the fill of least sum of singular values $0.031$. The product ends with $\sigma_2 = 0.0009$ against $\sigma_1 = 5.31$: of rank 1 at a hundredth.", setup: HALF, lens: Lens::Loss, log: true },
    Trial { button: "rank 2: one singular value at a time", caption: r"A $5 \times 5$ of rank 2, singular values $2.93$ and $1.08$ (green), 18 of 25 seen ($r(m + n - r) = 16$). The product's first singular value comes first: at $t = 4$ it is within 1 % of where it ends, and the error in the gaps has fallen only from $0.38$ to $0.24$ (the flow). The second comes later, half way near $t = 7.5$, and only then are the gaps right: the error is under 0.01 from $t = 12.1$ on and $0.0011$ at the end. Here the fill of least sum of singular values is the truth itself (to $10^{-6}$); zeros miss by $0.38$.", setup: RANK_TWO, lens: Lens::Values, log: true },
    Trial { button: "lowest rank is not least sum", caption: r"The same truth as two experiments back, with another 13 seen. The three fills (top): zeros, $0.99$ off in the gaps (largest $2.55$); the fill of least sum of singular values, $5.160$, below which the iteration proves no fill goes, $0.36$ off (largest $0.97$); and the truth, of sum $5.307$, the only fill of rank 1. The flow from a small start ends $0.0010$ from the truth (largest $0.0028$), and so $0.36$ from the least sum: it went for the lowest rank, not the least sum. On this pattern; the lens “how many?” shows patterns where it does not.", setup: OTHER_HALF, lens: Lens::Fills, log: true },
    Trial { button: "a whole row unseen", caption: r"Row 3 is never seen, so its row of $G$ is 0 and row 3 of $W_1$ never moves, under the flow and under descent alike: row 3 of $P$ is that row of the start times $W_2$. From this small start it ends within $0.0012$ of 0, where the truth has $2.85$, $-0.31$, $1.14$ and $-1.40$. Zeros and the least sum put 0 there too. Nothing seen ties row 3 to the rest: any multiple of the other rows' pattern there gives a fill of rank 1 as well (Numbers: not pinned down).", setup: ROW_HIDDEN, lens: Lens::Fills, log: true },
    Trial { button: "a narrow middle from a large start", caption: r"A hidden width of 1 forces rank 1, and the seen entries of “lowest rank is not least sum” single out one fill of rank 1, the truth: from a large random start ($\alpha = 1$) both runs end at it (error in the gaps $0.00002$). The same start with $h = 5$ ends $3.55$ from it (the flow); a small start with $h = 5$ ends $0.0010$ from it. The narrow middle needs the rank to be known; the small start found it. From other directions of the same size the narrow middle need not fit at all: from the third (“new start” twice) the loss stays above 2 to the end.", setup: NARROW, lens: Lens::Values, log: true },
    Trial { button: "how many entries are enough", caption: r"Random patterns of $k$ seen entries of the truth of “rank 1, half of it hidden”, three for each $k$, the flow from this start followed to $t = 60$. From $k = 15$ on the flow's mean error in the gaps is under 0.1; the least sum's is under $10^{-5}$ from $k = 18$ on; zeros' stays between 0.84 and 1.24 up to $k = 23$. From $k = 9$ to 17 the flow's mean is the smaller of the two, though not on every pattern: at $k = 13$ one of the flow's tries ends $0.87$ off. Below $r(m + n - r) = 9$ seen entries nothing can pin the truth down. Counting instead how often the flow ends within 0.01 of the truth in the gaps (40 random patterns, followed to $t = 150$): with 13 entries seen, 7 times from this start and 20 times from one a thousand times smaller; with 19 seen, 34 and 37 times.", setup: HALF, lens: Lens::Enough, log: true },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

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

pub struct ProdFill {
    setup: Setup,
    looking: Looking,
    problem: Problem,
    descent: Run,
    flow: Run,
    least: Least,
    ladder: Ladder,
    dial: Dial,
    enough: Enough,
    clock: Clock,
    look: Look,
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
    /// A handle is held.
    dragging: bool,
    /// The seed of the next random pattern of hidden cells.
    pattern_seed: u64,
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Look {
    ranges: Glide,
    labels: [Labels; 6],
    axes: [Axis; 16],
    moving: bool,
}

// (the charts' ranges, as places in the list `Look::ranges` glides)
const X0: usize = 0;
const X1: usize = 1;
const GAPS: usize = 2;
const VALUES: usize = 4;
const LOSS: usize = 6;
const ERR: usize = 8;
const SUM: usize = 10;
const SHARP: usize = 12;
const R_KEPT: usize = 14;
const DIAL_Y: usize = 16;
const DIAL_T: usize = 18;
const ENOUGH_Y: usize = 20;
const PLANE: usize = 22;
const LAW: usize = 23;
const RANGES: usize = 24;

// (which `Labels` and `Axis` each chart has)
const L_GAPS: usize = 0;
const L_LENS: usize = 1;
const L_LENS2: usize = 2;
const L_LADDER: usize = 3;
const A_GAPS: usize = 0;
const A_LENS: usize = 2;
const A_LENS2: usize = 4;

/// The calls on the other fills, the ladder and the slower lenses in a frame at most, and
/// the pieces of work (a slice of steps or of rounds) each call takes at most, whatever
/// the time allowance: so that a frame stays short where the allowance never runs out
/// (in headless renders).
const PIECES: usize = 24;
const SLICE: usize = 8;

impl ProdFill {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> ProdFill {
        let setup = TRIALS[OPENING].setup.kept();
        let problem = Problem::of(setup);
        let (descent, flow) = (Run::new(&problem, false), Run::new(&problem, true));
        let clock = Clock::new(problem.end, problem.early, false);
        let looking = Looking { lens: TRIALS[OPENING].lens, log: TRIALS[OPENING].log, show: Show::FULL };
        let mut s = ProdFill {
            setup,
            looking,
            problem,
            descent,
            flow,
            least: Least::default(),
            ladder: Ladder::default(),
            dial: Dial::default(),
            enough: Enough::default(),
            clock,
            look: Look::default(),
            canvas: None,
            dragging: false,
            pattern_seed: 1,
        };
        s.set_up(OPENING);
        s
    }

    /// Set up experiment k: every setting it depends on, and the film from the start.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.setup = t.setup.kept();
        self.looking.lens = t.lens;
        self.looking.log = t.log;
        self.refresh();
        // (a new experiment is drawn on its own axes at once: its runs start again anyway)
        self.canvas = None;
        self.clock = Clock::new(self.problem.end, self.problem.early, self.looking.log);
        self.clock.film.play();
    }

    /// Bring the problem and the runs up to date with the settings: a changed setting
    /// starts the runs again (the film keeps its time).
    fn refresh(&mut self) {
        self.setup = self.setup.kept();
        if self.problem.setup != self.setup {
            self.problem = Problem::of(self.setup);
            self.descent = Run::new(&self.problem, false);
            self.flow = Run::new(&self.problem, true);
        }
        self.clock = self.clock.remade(self.problem.end, self.problem.early, self.looking.log);
    }

    /// The time up to which both runs have been worked out.
    fn ready(&self) -> f64 {
        self.descent.ready().min(self.flow.ready()).min(self.problem.end)
    }

    fn computing(&self) -> bool {
        let p = &self.problem;
        !(self.descent.done() && self.flow.done() && self.least.done(p) && self.ladder.done(p))
            || (self.looking.lens == Lens::Dial && !self.dial.done(p))
            || (self.looking.lens == Lens::Enough && !self.enough.done(p))
    }

    /// The work of a frame: the runs as far as the budget allows, then the other fills,
    /// the ladder and the lens's own work, and the film on.
    fn advance(&mut self, dt: f32, real_dt: f32) {
        let budget = crate::clock::frame_budget(real_dt, 0.006);
        let p = &self.problem;
        self.descent.work(p, &budget);
        if !budget.spent() || self.flow.samples.is_empty() {
            self.flow.work(p, &budget);
        }
        let mut pieces = 0;
        while pieces < PIECES && !budget.spent() {
            pieces += 1;
            if !self.least.done(p) {
                self.least.work(p, &budget);
            } else if !self.ladder.done(p) && self.descent.done() && self.flow.done() {
                self.ladder.work(p, &budget);
            } else if self.looking.lens == Lens::Dial && !self.dial.done(p) && self.descent.done() && self.flow.done() {
                self.dial.work(p, &budget);
            } else if self.looking.lens == Lens::Enough && !self.enough.done(p) && self.descent.done() && self.flow.done() {
                self.enough.work(p, &budget);
            } else {
                break;
            }
        }
        let was = self.clock.now();
        self.clock.film.advance(dt);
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
        let p = &self.problem;
        self.descent.finish(p);
        self.flow.finish(p);
        self.least.finish(p);
        self.ladder.finish(p);
    }

    /// A time axis value: t, or log₁₀ t.
    fn tx(&self, t: f64) -> f64 {
        if self.looking.log {
            t.max(1e-12).log10()
        } else {
            t
        }
    }

    /// The fill of least sum, if worked out.
    fn least_fill(&self) -> Option<&Mat> {
        self.least.fill(&self.problem)
    }

    /// The products of the two runs at the time shown (between samples, entry by entry).
    fn products_now(&self) -> (Option<Mat>, Option<Mat>) {
        let now = self.clock.now();
        (self.flow.product_at(self.flow.place(now)), self.descent.product_at(self.descent.place(now)))
    }

    /// The ranges the charts glide to.
    fn goals(&self) -> [f32; RANGES] {
        let p = &self.problem;
        let mut g = [0.0f32; RANGES];
        let (x0, x1) = if self.looking.log { (ladder_down(p.early).log10(), ladder_up(p.end).log10()) } else { (0.0, ladder_up(p.end)) };
        g[X0] = x0 as f32;
        g[X1] = x1 as f32;
        let finite = |v: f64| v.is_finite();
        let scale = p.scale;
        let keep = |v: f64| v.max(-3.0 * scale).min(3.0 * scale);
        // the gaps: their truths, 0, the least sum's values and the runs' values
        let mut lo = 0.0f64;
        let mut hi = 0.0f64;
        for &(i, j) in &p.gaps {
            let mut take = |v: f64| {
                if finite(v) {
                    lo = lo.min(keep(v));
                    hi = hi.max(keep(v));
                }
            };
            take(p.truth.get(i, j));
            if let Some(l) = self.least_fill() {
                take(l.get(i, j));
            }
            for r in [&self.descent, &self.flow] {
                for s in &r.samples {
                    take(s.p.get(i, j));
                }
            }
        }
        let pad = 0.08 * (hi - lo).max(0.5);
        g[GAPS] = (round_down(lo - pad, hi - lo)) as f32;
        g[GAPS + 1] = (round_up(hi + pad, hi - lo)) as f32;
        // the singular values
        let top = |r: &Run| r.samples.iter().map(|s| s.sv.first().copied().unwrap_or(0.0)).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let most = p.truth_s.first().copied().unwrap_or(0.0).max(top(&self.descent).min(3.0 * scale * MOST as f64)).max(top(&self.flow).min(3.0 * scale * MOST as f64));
        g[VALUES] = 0.0;
        g[VALUES + 1] = ladder_up(most.max(0.5) * 1.1) as f32;
        // the loss: eleven decades down from the start
        let l0 = p.start_loss().max(1e-9);
        let hi = (l0.log10() + 0.15).ceil();
        g[LOSS] = (hi - 11.0) as f32;
        g[LOSS + 1] = hi as f32;
        // the error in the gaps: from a hundred-thousandth of the largest met to above it
        let err = |r: &Run| r.samples.iter().map(|s| s.gap).filter(|v| v.is_finite()).fold(0.0f64, f64::max);
        let zeros_err = p.task.gap_error(&p.zeros, &p.truth).0;
        let most = err(&self.descent).min(1e6).max(err(&self.flow).min(1e6)).max(zeros_err).max(1e-9);
        g[ERR + 1] = (most.log10() + 0.2).ceil() as f32;
        g[ERR] = g[ERR + 1] - 6.0;
        // the sum of singular values
        let sum = |r: &Run| r.samples.iter().map(|s| s.sum).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let most = matfill::singular_sum(&p.truth).max(matfill::singular_sum(&p.zeros)).max(sum(&self.descent).min(1e4)).max(sum(&self.flow).min(1e4));
        g[SUM] = 0.0;
        g[SUM + 1] = ladder_up(most.max(0.5) * 1.1) as f32;
        // the sharpness: from half the least met to above both 2/η and the most met
        let sharp = |r: &Run| r.samples.iter().map(|s| s.sharp).filter(|v| v.is_finite() && *v > 0.0).fold((f64::INFINITY, 0.0f64), |a, v| (a.0.min(v), a.1.max(v)));
        let (a, b) = (sharp(&self.descent), sharp(&self.flow));
        let least = a.0.min(b.0).min(p.limit() / 10.0).max(1e-6);
        let most = a.1.max(b.1).min(1e6).max(p.limit());
        g[SHARP] = (least.log10() - 0.15).floor() as f32;
        g[SHARP + 1] = (most.log10() + 0.15).ceil() as f32;
        // the change in the imbalance: from rounding up to the most of either run or of
        // the start's own imbalance
        let kept = |r: &Run| r.samples.iter().map(|s| s.kept).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let most = kept(&self.descent).max(kept(&self.flow)).max(p.d0.square().sqrt()).max(1e-12);
        g[R_KEPT + 1] = (most.log10() + 0.3).ceil() as f32;
        g[R_KEPT] = g[R_KEPT + 1] - 14.0;
        // the dial: the gap's ends (one gap) or the errors (several), and the times
        let ends: Vec<&End> = self.dial.ends.iter().flatten().collect();
        if p.gaps.len() == 1 {
            let (i, j) = p.gaps[0];
            let mut lo = p.truth.get(i, j).min(0.0);
            let mut hi = p.truth.get(i, j).max(0.0);
            for e in &ends {
                let v = keep(e.p.get(i, j));
                if v.is_finite() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            let pad = 0.08 * (hi - lo).max(0.5);
            g[DIAL_Y] = round_down(lo - pad, hi - lo) as f32;
            g[DIAL_Y + 1] = round_up(hi + pad, hi - lo) as f32;
        } else {
            let most = ends.iter().map(|e| p.task.gap_error(&e.p, &p.truth).0).filter(|v| v.is_finite()).fold(zeros_err, f64::max).max(1e-9).min(1e6);
            g[DIAL_Y + 1] = (most.log10() + 0.2).ceil() as f32;
            g[DIAL_Y] = g[DIAL_Y + 1] - 5.0;
        }
        let longest = ends.iter().filter_map(|e| e.fit).fold(1.0f64, f64::max).min(END_MOST);
        g[DIAL_T] = 0.0;
        g[DIAL_T + 1] = ladder_up(longest * 1.1) as f32;
        // the law's line, where it meets the dial's left edge: through the smallest start
        let rate = self.seen_rate();
        let x_left = DIAL[DIAL.len() - 1].log10() - 0.3;
        let smallest = self.dial.ends.last().cloned().flatten().and_then(|e| e.fit).filter(|t| t.is_finite() && rate > 0.0 && self.dial.done(p));
        g[LAW] = smallest.map_or(0.0, |t0| t0 + (DIAL[DIAL.len() - 1].log10() - x_left) * 10f64.ln() / rate) as f32;
        // how many entries: the errors met
        let most = self.enough.errors.iter().flatten().flatten().flat_map(|e| e.iter().copied()).filter(|v| v.is_finite()).fold(zeros_err.max(0.1), f64::max).min(1e6);
        g[ENOUGH_Y + 1] = (most.log10() + 0.2).ceil() as f32;
        g[ENOUGH_Y] = g[ENOUGH_Y + 1] - 6.0;
        // the plane: as far as the truth's, the runs' and the other fills' ellipses reach
        let reach = |x: &Mat| x.singular_values().first().copied().unwrap_or(0.0);
        let mut most = reach(&p.truth).max(reach(&p.zeros));
        if let Some(l) = self.least_fill() {
            most = most.max(reach(l));
        }
        for r in [&self.descent, &self.flow] {
            most = most.max(top(r).min(3.0 * scale * 2.0));
        }
        g[PLANE] = ladder_up(most.max(0.5) * 1.08) as f32;
        g
    }
}

/// The round value at or below `x` from the same ladder as [`ladder_up`].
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
fn ladder_up(x: f64) -> f64 {
    if !(x.is_finite() && x > 0.0) {
        return 1.0;
    }
    let power = 10f64.powf(x.log10().floor());
    let lead = x / power;
    let step = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0].into_iter().find(|v| *v >= lead - 1e-9).unwrap_or(10.0);
    step * power
}

/// `x` rounded up to a step of a twentieth of the span's round size (so that a range
/// changes in steps, not in every frame).
fn round_up(x: f64, span: f64) -> f64 {
    let step = plot::round_step(span.abs().max(0.25) / 10.0);
    if x.is_finite() {
        (x / step).ceil() * step
    } else {
        1.0
    }
}

fn round_down(x: f64, span: f64) -> f64 {
    let step = plot::round_step(span.abs().max(0.25) / 10.0);
    if x.is_finite() {
        (x / step).floor() * step
    } else {
        -1.0
    }
}

// ----- the layout ------------------------------------------------------------------------

/// Where everything goes in a window (logical pixels from its top-left corner).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the matrix: the window is too small for the rest.
    compact: bool,
    text: f32,
    small: f32,
    /// The film's buttons: play or pause, one step, from the start, the kind of time axis.
    film: [Rect; 4],
    /// The line that says when the film is.
    status: Vec2,
    /// The matrix's area (its title and its cells), and the key under it.
    grid: Rect,
    key: (Vec2, f32),
    /// The chart of the gaps against time (its plot).
    gaps: Rect,
    tabs: [Rect; 8],
    /// The lens's whole area.
    lens: Rect,
}

/// Room round a chart's plot: for the numbers at its left, its title and the axis's name
/// above, and the time's numbers and name below.
const LEFT: f32 = 44.0;
const ABOVE: f32 = 44.0;
const BELOW: f32 = 34.0;
/// The largest a cell of the matrix is drawn.
const CELL_MOST: f32 = 96.0;

impl Layout {
    /// The layout for a matrix of `rows` rows (the matrix takes no more room than its
    /// cells need, at most `CELL_MOST` each).
    fn of(view: Vec2, inset: f32, rows: usize) -> Layout {
        let need = |title: f32| title + rows.max(1) as f32 * CELL_MOST + 4.0;
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 820.0;
        let (text, small) = if narrow { (12.0, 10.5) } else { (13.0, 11.5) };
        let side = if narrow { 10.0 } else { 18.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 10.0 };
        let bh = if narrow { 24.0 } else { 26.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(-20.0, -20.0, -19.0, -19.0);
        let four = |v: Vec<Rect>| -> [Rect; 4] { std::array::from_fn(|i| v.get(i).copied().unwrap_or(none)) };
        let key_h = 2.0 * (small + 6.0) + 2.0;
        let mut lay = Layout {
            view,
            narrow,
            compact: false,
            text,
            small,
            film: [none; 4],
            status: Vec2::new(side, top + bh + 8.0),
            grid: none,
            key: (Vec2::new(side, view.y), 1.0),
            gaps: none,
            tabs: [none; 8],
            lens: none,
        };
        if view.y - top < 420.0 || view.x < 300.0 {
            // the matrix alone, with the film's buttons if there is room
            lay.compact = true;
            let mut y = top;
            if view.y - top >= 200.0 && view.x >= 240.0 {
                lay.film = four(plot::even_row(4, side, view.x - side, top, bh, 4.0));
                y += bh + 8.0;
            }
            lay.status = Vec2::new(side, y);
            lay.grid = r(side, y + text + 6.0, view.x - side, view.y - 6.0);
            return lay;
        }
        let tabs = |x0: f32, x1: f32, y: f32, gap: f32| -> [Rect; 8] {
            let a = plot::even_row(4, x0, x1, y, bh, gap);
            let b = plot::even_row(4, x0, x1, y + bh + gap, bh, gap);
            std::array::from_fn(|i| if i < 4 { a[i] } else { b[i - 4] })
        };
        if !narrow {
            let split = side + (view.x - 2.0 * side) * 0.5;
            lay.film = four(plot::even_row(4, side, side + (split - side - 10.0).min(440.0), top, bh, 6.0));
            lay.status = Vec2::new(side, top + bh + 10.0);
            let y0 = lay.status.y + text + 10.0;
            let grid_h = ((view.y - y0) * 0.46).max(140.0).min(need(small + 10.0));
            lay.grid = r(side, y0, split - 10.0, y0 + grid_h);
            lay.key = (Vec2::new(side, lay.grid.1.y + 4.0), split - side - 10.0);
            let g0 = lay.key.0.y + key_h + ABOVE + 4.0;
            lay.gaps = r(side + LEFT, g0, split - 86.0, view.y - BELOW);
            lay.tabs = tabs(split + 24.0, view.x - side, top, 6.0);
            lay.lens = r(split + 24.0, top + 2.0 * bh + 16.0, view.x - side, view.y - 6.0);
        } else {
            lay.film = four(plot::even_row(4, side, view.x - side, top, bh, 5.0));
            lay.status = Vec2::new(side, top + bh + 8.0);
            let y0 = lay.status.y + text + 6.0;
            // (smaller cells on a phone, to leave the lens its room)
            let need = small + 10.0 + rows.max(1) as f32 * 60.0 + 4.0;
            let grid_h = ((view.y - y0) * 0.25).clamp(80.0, view.x - 2.0 * side).min(need.max(80.0));
            lay.grid = r(side, y0, view.x - side, y0 + grid_h);
            lay.key = (Vec2::new(side, lay.grid.1.y + 2.0), view.x - 2.0 * side);
            let g0 = lay.key.0.y + key_h + ABOVE - 6.0;
            let g1 = g0 + ((view.y - y0) * 0.13).max(56.0);
            lay.gaps = r(side + LEFT - 6.0, g0, view.x - side - 62.0, g1);
            let tabs_y = g1 + BELOW + 2.0;
            lay.tabs = tabs(side, view.x - side, tabs_y, 4.0);
            lay.lens = r(side, tabs_y + 2.0 * bh + 12.0, view.x - side, view.y - 6.0);
        }
        lay
    }
}

// ----- colours and kinds of line -----------------------------------------------------------

/// Zeros in the gaps, and the fill of least sum of singular values, wherever they are drawn.
const ZEROS: Color = pal::MUTED;
const LEAST: Color = Color::hex(0xD9B38C);

/// The lines whose number changes or which come and go, each kind on its own: the gaps
/// chart's descent, flow (dashed), ladder and levels (dashed); the marks of the time shown
/// and the cells' frames; the lens's lines (solid, dashed, its extra solid ones, its levels
/// dashed); the labels' leaders; the line of the lens's second chart.
const K_DESC: u8 = OWN;
const K_FLOW: u8 = OWN + 1;
const K_LADDER: u8 = OWN + 2;
const K_LEVEL: u8 = OWN + 3;
const K_NOW: u8 = OWN + 4;
const K_CELLS: u8 = OWN + 5;
const K_L1: u8 = OWN + 6;
const K_L2: u8 = OWN + 7;
const K_L3: u8 = OWN + 8;
const K_L4: u8 = OWN + 9;
const K_LEAD: u8 = OWN + 10;
const K_SECOND: u8 = OWN + 11;
const K_SECOND2: u8 = OWN + 12;
/// The kinds of dot: the gaps chart's values now (descent's, then the flow's), the lens's.
const D_MAIN: u8 = 0;
const D_FLOW: u8 = 1;
const D_LENS: u8 = 2;
const D_LENS2: u8 = 3;
const D_LENS3: u8 = 4;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, K_DESC, K_FLOW, K_LADDER, K_LEVEL, K_NOW, K_CELLS, K_L1, K_L2, K_L3, K_L4, K_LEAD, K_SECOND, K_SECOND2],
        &[MARKS, K_FLOW, K_LEVEL, K_L2, K_L4],
        &[D_MAIN, D_FLOW, D_LENS, D_LENS2, D_LENS3],
    );
}

/// A run's line shown as far as place `upto` in its list (dashed or not): every point of the list
/// in every frame and none of them moving as the reveal goes on (the stretch being
/// crossed fades in), those not yet reached and those beyond the chart unseen (pressed
/// against its edge), so that the batch keeps its count and `eidos motion` can follow it.
#[allow(clippy::too_many_arguments)]
fn reveal_in_place(f: &mut Frame, p: &Plot, kind: u8, pts: &[(f64, f64)], upto: f64, width: f32, color: Color, dashed: bool) {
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
    let batch = plot::apart(f, kind, dashed);
    batch.brk();
    for (q, c) in placed {
        batch.push(q, width, c);
    }
    batch.brk();
}

/// The same, dashed: the flow's line.
fn dashed_reveal(f: &mut Frame, p: &Plot, kind: u8, pts: &[(f64, f64)], upto: f64, width: f32, color: Color) {
    reveal_in_place(f, p, kind, pts, upto, width, color, true);
}

/// A line straight across a chart at y (or the part of it from x share `from` to `to`),
/// always drawn (unseen beyond the chart), so that its batch keeps its count.
#[allow(clippy::too_many_arguments)]
fn level_line(f: &mut Frame, p: &Plot, kind: u8, y: f64, dashed: bool, width: f32, color: Color, (from, to): (f32, f32)) {
    let at = p.px_y(y);
    let seen = at.is_finite() && at >= p.rect.0.y - 0.5 && at <= p.rect.1.y + 0.5;
    let y = if at.is_finite() { at.max(p.rect.0.y).min(p.rect.1.y) } else { p.rect.1.y };
    let w = p.rect.1.x - p.rect.0.x;
    let (a, b) = (f.hud(Vec2::new(p.rect.0.x + from * w, y)), f.hud(Vec2::new(p.rect.0.x + to * w, y)));
    let c = if seen { color } else { color.a(0.0) };
    plot::apart(f, kind, dashed).segment(a, b, width, c);
}

const ACROSS: (f32, f32) = (0.0, 1.0);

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

/// A colour with its alpha scaled.
fn faded(c: Color, by: f32) -> Color {
    c.a(c.0[3] as f32 / 255.0 * by.clamp(0.0, 1.0))
}

/// The colour of a value in a cell: a diverging scale, 0 dark, ± `scale` bright.
fn cell_colour(v: f64, scale: f64, strength: f32) -> Color {
    let table = Cmap::IceFire.table();
    if !v.is_finite() {
        return faded(pal::FAINT, strength);
    }
    let share = (0.5 + 0.34 * (v / scale.max(1e-12)).clamp(-1.0, 1.0)) as f32;
    faded(table[table_index(share)].a(0.62), strength)
}

// ----- the frame ---------------------------------------------------------------------------

impl Scene for ProdFill {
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
        Some("a cell of the matrix: click to hide or show it    the time shown: drag its dot along the top of the gaps' chart    buttons over the picture: click")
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
        let lay = Layout::of(f.view_size(), f.top_inset, self.setup.m);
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
        self.draw_grid(f, &lay);
        if !lay.compact {
            self.draw_key(f, &lay);
            moving |= self.draw_gaps(f, &lay, &goal);
            moving |= match self.looking.lens {
                Lens::Plane => self.draw_plane(f, &lay),
                Lens::Values => self.draw_values(f, &lay, &goal),
                Lens::Loss => self.draw_loss(f, &lay, &goal),
                Lens::Fills => self.draw_fills(f, &lay, &goal),
                Lens::Sharp => self.draw_sharpness(f, &lay, &goal),
                Lens::Kept => self.draw_kept(f, &lay, &goal),
                Lens::Dial => self.draw_dial(f, &lay, &goal),
                Lens::Enough => self.draw_enough(f, &lay, &goal),
            };
        }
        self.look.moving = moving;
    }
}

impl ProdFill {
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
        for (k, lens) in Lens::ALL.into_iter().enumerate() {
            if plot::button(f, lay.tabs[k], if lay.narrow { lens.short() } else { lens.word() }, size, self.looking.lens == lens) {
                self.looking.lens = lens;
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

    /// The cells' places: the top-left corner of the matrix and the side of a cell.
    fn cells(&self, lay: &Layout) -> (Vec2, f32) {
        let (a, b) = lay.grid;
        let (m, n) = (self.setup.m as f32, self.setup.n as f32);
        let title = lay.small + 10.0;
        let cell = ((b.x - a.x) / n).min((b.y - a.y - title) / m).min(CELL_MOST).max(4.0);
        let width = cell * n;
        (Vec2::new(a.x + ((b.x - a.x - width) * 0.5).max(0.0), a.y + title), cell)
    }

    /// The matrix as a grid of cells: a seen one with its number in a frame, a gap in
    /// strips (what the flow and descent have put there at the time shown, and the
    /// truth). A click on a cell hides it or shows it.
    fn draw_grid(&mut self, f: &mut Frame, lay: &Layout) {
        let (corner, cell) = self.cells(lay);
        let (m, n) = (self.setup.m, self.setup.n);
        let show = self.looking.show;
        let strength = show.colour();
        let p = &self.problem;
        let scale = p.scale;
        let (pf, pd) = self.products_now();
        let title = if lay.narrow { format!(r"the matrix at $t = {}$: click a cell to hide or show it", num(self.clock.now(), 2)) } else { format!(r"the matrix at $t = {}$ ({} of {} entries seen): click a cell to hide or show it", num(self.clock.now(), 2), m * n - p.gaps.len(), m * n) };
        if show.labels {
            f.text_px(Vec2::new(lay.grid.0.x, lay.grid.0.y), title, lay.small, pal::DIM, Align2::LEFT_TOP);
        }
        let hover = plot::pointer(f).and_then(|q| {
            let at = (q - corner) / cell;
            (at.x >= 0.0 && at.y >= 0.0 && at.x < n as f32 && at.y < m as f32).then_some((at.y as usize, at.x as usize))
        });
        let mut numbers: Vec<(Vec2, String, f32, Color)> = Vec::new();
        for i in 0..m {
            for j in 0..n {
                let at = corner + Vec2::new(j as f32 * cell, i as f32 * cell);
                let inner = (at + Vec2::splat(1.0), at + Vec2::splat(cell - 1.0));
                let truth = p.truth.get(i, j);
                if self.setup.is_seen(i, j) {
                    hud_rect(f, inner.0, inner.1, cell_colour(truth, scale, strength));
                    if show.numbers {
                        numbers.push(((inner.0 + inner.1) * 0.5, num(truth, 2), cell, pal::TEXT));
                    }
                    continue;
                }
                // a gap: the flow's value, descent's and the truth's, one strip each
                let mut strips: Vec<(f64, Color, f32)> = Vec::new();
                if show.flow {
                    strips.push((pf.as_ref().map_or(f64::NAN, |x| x.get(i, j)), FLOW, 2.0));
                }
                if show.descent {
                    strips.push((pd.as_ref().map_or(f64::NAN, |x| x.get(i, j)), DESCENT, 2.0));
                }
                if show.truth {
                    strips.push((truth, TARGET, 1.0));
                }
                let total: f32 = strips.iter().map(|s| s.2).sum::<f32>().max(1.0);
                let mut y = inner.0.y;
                let h = inner.1.y - inner.0.y;
                for (v, color, share) in strips {
                    let tall = h * share / total;
                    hud_rect(f, Vec2::new(inner.0.x, y), Vec2::new(inner.1.x, y + tall), cell_colour(v, scale, strength));
                    if show.numbers && tall >= lay.small + 1.0 {
                        numbers.push((Vec2::new((inner.0.x + inner.1.x) * 0.5, y + tall * 0.5), num(v, 2), tall.min(cell), color));
                    }
                    y += tall;
                }
            }
        }
        // every cell's frame, bright for a seen one (and for the one under the pointer)
        for i in 0..m {
            for j in 0..n {
                let at = corner + Vec2::new(j as f32 * cell, i as f32 * cell);
                let (a, b) = (at + Vec2::splat(1.0), at + Vec2::splat(cell - 1.0));
                let lit = hover == Some((i, j));
                let color = if lit {
                    pal::LINK
                } else if self.setup.is_seen(i, j) {
                    pal::TEXT.a(0.75)
                } else {
                    pal::FAINT.a(0.8)
                };
                let width = if lit || self.setup.is_seen(i, j) { 1.5 } else { 1.0 };
                let c = [a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y)];
                for k in 0..4 {
                    plot::line_of(f, K_CELLS, c[k], c[(k + 1) % 4], width, color);
                }
            }
        }
        for (at, words, room, color) in numbers {
            let size = lay.small.min(room - 2.0).max(6.0);
            let words = format!("${words}$");
            // (made smaller to fit a narrow cell, down to a size still read)
            let wide = f.text_size(&words, size).x + 4.0;
            let size = if wide > cell { size * cell / wide } else { size };
            if size >= 7.5 {
                f.text_px(at, words, size, color, Align2::CENTER_CENTER);
            }
        }
        if let Some((i, j)) = hover {
            f.handles.claim_clicks();
            if f.clicked_canvas() {
                self.setup.seen ^= bit(i, j);
                self.refresh();
            }
        }
    }

    /// The key under the matrix: what a seen cell and a gap show.
    fn draw_key(&mut self, f: &mut Frame, lay: &Layout) {
        if !self.looking.show.key {
            return;
        }
        let ((at, width), size) = (lay.key, lay.small);
        let entries: [(Color, String); 4] = [
            (pal::TEXT, if lay.narrow { "framed: seen".to_string() } else { "framed: a seen entry, with its number".to_string() }),
            (FLOW, if lay.narrow { "in a gap: the flow,".to_string() } else { "in a gap, from the top: the flow (dashed in the charts),".to_string() }),
            (DESCENT, format!(r"descent ($\eta = {}$),", short(self.setup.eta))),
            (TARGET, "the truth".to_string()),
        ];
        let mut x = at.x;
        let mut y = at.y + size * 0.5 + 2.0;
        for (color, words) in entries.iter() {
            let w = f.text_size(words, size).x + 20.0;
            if x + w > at.x + width && x > at.x {
                x = at.x;
                y += size + 6.0;
            }
            hud_rect(f, Vec2::new(x, y - 4.0), Vec2::new(x + 8.0, y + 4.0), color.a(0.85));
            f.text_px(Vec2::new(x + 13.0, y), words.as_str(), size, pal::DIM, Align2::LEFT_CENTER);
            x += w;
        }
    }

    /// The time axis along the bottom of a chart.
    fn time_axis(&mut self, f: &mut Frame, p: &Plot, axis: usize, goal: &[f32; RANGES], name: &str, size: f32) {
        if !self.looking.show.scale {
            return;
        }
        let g = [goal[X0] as f64, goal[X1] as f64];
        if self.looking.log {
            self.look.axes[axis].log_x(f, p, g, name, size);
        } else {
            self.look.axes[axis].x(f, p, g, name, size);
        }
    }

    /// An axis up the left of a chart (linear or logarithmic), if the numbers are shown.
    fn up_axis(&mut self, f: &mut Frame, p: &Plot, axis: usize, range: [f64; 2], log: bool, size: f32) {
        if !self.looking.show.scale {
            return;
        }
        if log {
            self.look.axes[axis].log_y(f, p, range, "", size);
        } else {
            self.look.axes[axis].y(f, p, range, "", size);
        }
    }

    /// Descent's line for one quantity, as far as the time shown: the least and the
    /// greatest of its values in each column of pixels (`Plot::envelope`), so that a run
    /// that hops from step to step shows as the band it fills.
    fn descent_line(&self, f: &mut Frame, p: &Plot, kind: u8, value: impl Fn(&Sample) -> f64, width: f32, color: Color) {
        let color = if self.looking.show.descent { color } else { Color::CLEAR };
        let xs: Vec<f64> = self.descent.samples.iter().map(|s| self.tx(s.t)).collect();
        let values: Vec<f64> = self.descent.samples.iter().map(value).collect();
        let upto = self.descent.place(self.clock.now());
        p.envelope(f, kind, &values, |i| xs.get(i).copied().unwrap_or(f64::NAN), upto, width, color);
    }

    /// The flow's line for one quantity, dashed, as far as the time shown.
    fn flow_line(&self, f: &mut Frame, p: &Plot, kind: u8, value: impl Fn(&Sample) -> f64, width: f32, color: Color) {
        let color = if self.looking.show.flow { color } else { Color::CLEAR };
        let pts: Vec<(f64, f64)> = self.flow.samples.iter().map(|s| (self.tx(s.t), value(s))).collect();
        dashed_reveal(f, p, kind, &pts, self.flow.place(self.clock.now()), width, color);
    }

    /// The time shown as a line up a chart.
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

    /// The gaps against time: each gap's value along the flow (dashed) and descent, the
    /// truth's value, and with one gap the other fills as levels and the flows from the
    /// ladder of starting sizes, faintly; the time shown as a handle. Says whether a
    /// label still glides.
    fn draw_gaps(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let p = Plot::new(lay.gaps, [g(X0), g(X1)], [g(GAPS), g(GAPS + 1)]);
        if p.tiny() {
            return false;
        }
        let (size, text) = (lay.small, lay.text);
        let show = self.looking.show;
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 82.0 });
        let one = self.problem.gaps.len() == 1;
        let title = match self.problem.gaps.len() {
            0 => "every entry is seen: there is no gap to fill".to_string(),
            1 => "the gap against time".to_string(),
            k => format!("the {k} gaps against time"),
        };
        if self.looking.show.labels {
            p.title(f, &title, text);
        }
        if show.labels && !lay.narrow {
            let sub = if one { "faint: the flows from other starting sizes α (the ladder)" } else { "green ticks at the right: the truth in each gap" };
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), sub, size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        let time_name = if lay.narrow { r"time $t$" } else { r"time $t$ (step $k$ of descent is at $t = k\eta$)" };
        self.time_axis(f, &p, A_GAPS, goal, time_name, size);
        self.up_axis(f, &p, A_GAPS + 1, [goal[GAPS] as f64, goal[GAPS + 1] as f64], false, size);
        let now = self.clock.now();
        let mut labels = Vec::new();
        let right = p.rect.1.x + 6.0;
        let pr = &self.problem;
        // the truth in each gap (a whole line with one gap, a tick at the right with more)
        for &(i, j) in &pr.gaps {
            let t = pr.truth.get(i, j);
            let span = if one { ACROSS } else { (0.96, 1.0) };
            level_line(f, &p, K_LEVEL, t, one, if one { 1.3 } else { 2.0 }, if show.levels { TARGET.a(0.7) } else { Color::CLEAR }, span);
        }
        // with one gap: zeros and the least sum as levels, and the ladder
        let mut ladder_moving = false;
        if one {
            let (i, j) = pr.gaps[0];
            let least = self.least_fill().map_or(f64::NAN, |l| l.get(i, j));
            let levels = if show.levels { 1.0 } else { 0.0 };
            level_line(f, &p, K_LEVEL, 0.0, true, 1.2, faded(ZEROS, 0.8 * levels), ACROSS);
            level_line(f, &p, K_LEVEL, least, true, 1.2, faded(LEAST, 0.9 * levels), ACROSS);
            if show.levels && show.labels {
                let name = match pr.two.and_then(|t| t.lowest) {
                    Some(_) => r"rank 1: $bc/a$".to_string(),
                    None => "the truth".to_string(),
                };
                labels.push(Label::new(Vec2::new(right, p.px_y(pr.truth.get(i, j))), Align2::LEFT_CENTER, name, TARGET).key("truth"));
                labels.push(Label::new(Vec2::new(right, p.px_y(0.0)), Align2::LEFT_CENTER, "zeros", ZEROS).key("zeros"));
                if least.is_finite() {
                    labels.push(Label::new(Vec2::new(right, p.px_y(least)), Align2::LEFT_CENTER, "least sum", LEAST).key("least"));
                }
            }
            let strength = show.ladder();
            let mut ladder_labels = Vec::new();
            for (k, run) in self.ladder.runs.iter().enumerate() {
                let pts: Vec<(f64, f64)> = run.samples.iter().map(|s| (self.tx(s.t), s.p.get(i, j))).collect();
                let upto = if run.samples.is_empty() { -1.0 } else { run.place(now) };
                reveal_in_place(f, &p, K_LADDER, &pts, upto, 1.1, faded(FLOW.a(0.28), strength), false);
                // (each named at the chart's right edge, by where it ends)
                if strength > 0.0 && show.labels && !lay.narrow && run.done() {
                    if let Some(last) = run.last() {
                        let y = last.p.get(i, j);
                        if y.is_finite() && y >= p.y[0] && y <= p.y[1] {
                            let at = Vec2::new(p.rect.1.x - 4.0, p.px_y(y));
                            ladder_labels.push(Label::new(at, Align2::RIGHT_CENTER, format!(r"$\alpha = {}$", alpha_name(LADDER[k])), faded(pal::DIM, strength)).key(Tag("ladder", k as u32)).leader(at + Vec2::new(3.0, 0.0)));
                        }
                    }
                }
            }
            ladder_moving = self.look.labels[L_LADDER].place(f, p.rect, size, K_LEAD, ladder_labels);
        }
        // the runs
        for &(i, j) in &pr.gaps {
            self.flow_line(f, &p, K_FLOW, |s| s.p.get(i, j), 1.6, FLOW.a(0.9));
        }
        for &(i, j) in &pr.gaps {
            self.descent_line(f, &p, K_DESC, |s| s.p.get(i, j), 2.0, DESCENT);
        }
        // the time shown, and the values there
        let x = self.tx(now);
        upright_line(f, &p, K_NOW, x, 1.0, pal::TEXT.a(0.35));
        let (pf, pd) = self.products_now();
        let dots: Vec<(f64, f64)> = pr.gaps.iter().map(|&(i, j)| (x, pd.as_ref().map_or(f64::NAN, |m| m.get(i, j)))).collect();
        p.dots(f, D_MAIN, &dots, 6.0, if show.descent { DESCENT } else { Color::CLEAR });
        let dots: Vec<(f64, f64)> = pr.gaps.iter().map(|&(i, j)| (x, pf.as_ref().map_or(f64::NAN, |m| m.get(i, j)))).collect();
        p.dots(f, D_FLOW, &dots, 4.0, if show.flow { FLOW } else { Color::CLEAR });
        if let Some((to, _)) = p.handle(f, 1, x.max(p.x[0]).min(p.x[1]), p.y[1], pal::TEXT) {
            let t = if self.looking.log { 10f64.powf(to) } else { to };
            self.clock.film.pause();
            self.clock.seek(t.min(self.ready()));
            self.dragging = true;
        }
        let within = (Vec2::new(p.rect.0.x, p.rect.0.y), Vec2::new(p.rect.1.x + if lay.narrow { 56.0 } else { 80.0 }, p.rect.1.y));
        self.look.labels[L_GAPS].place(f, within, size, K_LEAD, labels) | ladder_moving
    }
}

/// A starting size as a formula's markup: 3, 0.3, 10^{-3}.
fn alpha_name(a: f64) -> String {
    let d = a.log10();
    if a < 0.05 && (d - d.round()).abs() < 1e-9 {
        format!("10^{{{}}}", d.round() as i64)
    } else {
        short(a)
    }
}

// ----- the lenses ----------------------------------------------------------------------------

impl ProdFill {
    /// The rectangle of a chart in the lens: from `from` to `to` of its height (shares),
    /// with room round it, and `note` pixels kept free under it.
    fn lens_rect(lay: &Layout, from: f32, to: f32, note: f32) -> Rect {
        let (a, b) = lay.lens;
        let h = b.y - a.y - note;
        let right = if lay.narrow { 62.0 } else { 96.0 };
        // (closer together on a phone, where the lens is short)
        let (above, below) = if lay.narrow { (36.0, 30.0) } else { (ABOVE, BELOW) };
        (Vec2::new(a.x + LEFT, a.y + h * from + above), Vec2::new((b.x - right).max(a.x + LEFT + 2.0), (a.y + h * to - below).max(a.y + h * from + above + 2.0)))
    }

    /// The room a note under a lens's charts takes: the height of the longer of the words
    /// and a stand-in for the longest they may come to (so that the charts do not move
    /// when a run's words arrive). None when the words are not shown.
    fn note_room(&self, f: &Frame, lay: &Layout, words: &str, longest: &str) -> f32 {
        if !self.notes_fit(lay) {
            return 0.0;
        }
        let width = lay.lens.1.x - lay.lens.0.x - 12.0;
        let h = |w: &str| if w.is_empty() { 0.0 } else { wrapped_px_height(f, width, w, lay.small) };
        let most = h(words).max(h(longest));
        if most > 0.0 {
            most + 8.0
        } else {
            0.0
        }
    }

    /// Whether the words under a lens are drawn: when names and words are on, and the lens
    /// is tall enough to give them room (on a phone it often is not: the panel's
    /// numbers say the same).
    fn notes_fit(&self, lay: &Layout) -> bool {
        self.looking.show.labels && !(lay.narrow && lay.lens.1.y - lay.lens.0.y < 380.0)
    }

    /// The note under a lens's charts.
    fn note(&self, f: &mut Frame, lay: &Layout, y: f32, words: &str) {
        if self.notes_fit(lay) && !words.is_empty() {
            wrapped_px(f, Vec2::new(lay.lens.0.x + 6.0, y), lay.lens.1.x - lay.lens.0.x - 12.0, words, lay.small, pal::DIM);
        }
    }

    /// A word over the lens instead of a chart.
    fn lens_words(&self, f: &mut Frame, lay: &Layout, words: &str) {
        wrapped_px(f, lay.lens.0 + Vec2::new(6.0, 10.0), lay.lens.1.x - lay.lens.0.x - 12.0, words, lay.text, pal::DIM);
    }

    /// The map in the plane, for a 2 × 2: where it sends the circle of unit inputs (an
    /// ellipse, flat when the map's rank is 1), for the two runs at the time shown, the
    /// truth and the other fills.
    fn draw_plane(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let (size, text) = (lay.small, lay.text);
        if !(self.setup.m == 2 && self.setup.n == 2) {
            self.lens_words(f, lay, "The map is drawn in the plane for a 2 × 2 matrix: two inputs, two outputs. Set both sizes to 2, or try “one gap: a small start”.");
            return false;
        }
        let show = self.looking.show;
        let (pf, pd) = self.products_now();
        let words = match &pd {
            Some(d) => {
                let s = d.singular_values();
                format!(
                    r"Each map sends the circle of inputs $|x| = 1$ (faint) to an ellipse with half-axes $\sigma_1, \sigma_2$, its singular values; of rank 1 it is flat, a segment. Descent's now: $\sigma_1 = {}$, $\sigma_2 = {}$.",
                    n3(s.first().copied().unwrap_or(f64::NAN)),
                    n3(s.get(1).copied().unwrap_or(f64::NAN))
                )
            }
            None => String::new(),
        };
        let longest = r"Each map sends the circle of inputs $|x| = 1$ (faint) to an ellipse with half-axes $\sigma_1, \sigma_2$, its singular values; of rank 1 it is flat, a segment. Descent's now: $\sigma_1 = 0.000$, $\sigma_2 = 0.000$.";
        let note = self.note_room(f, lay, &words, longest);
        let (a, b) = lay.lens;
        let rect = (Vec2::new(a.x + 28.0, a.y + text + 30.0), Vec2::new(b.x - 28.0, (b.y - note - 24.0).max(a.y + text + 60.0)));
        let (w, h) = (rect.1.x - rect.0.x, rect.1.y - rect.0.y);
        if w < 30.0 || h < 30.0 {
            return false;
        }
        let half = self.look.ranges.get(PLANE) as f64;
        let (hx, hy) = if w >= h { (half * (w / h) as f64, half) } else { (half, half * (h / w) as f64) };
        let p = Plot::new(rect, [-hx, hx], [-hy, hy]);
        hud_panel(f, rect.0 - Vec2::new(16.0, text + 26.0), rect.1 + Vec2::new(16.0, 16.0));
        if show.labels {
            f.text_px(Vec2::new(rect.0.x - 8.0, rect.0.y - text - 18.0), r"what each map $P$ does to the circle of inputs", text, pal::TEXT, Align2::LEFT_TOP);
        }
        // the axes and the circle
        let axes = if show.scale { pal::FAINT } else { Color::CLEAR };
        plot::line_of(f, AXES, p.at(-hx, 0.0), p.at(hx, 0.0), 1.0, axes);
        plot::line_of(f, AXES, p.at(0.0, -hy), p.at(0.0, hy), 1.0, axes);
        let ring = |r: f64| -> Vec<(f64, f64)> { (0..=96).map(|k| (k as f64 * std::f64::consts::TAU / 96.0).sin_cos()).map(|(s, c)| (r * c, r * s)).collect() };
        p.path_even(f, K_SECOND, ring(1.0), 120, 1.0, pal::TEXT.a(if show.levels { 0.25 } else { 0.0 }));
        let image = |m: Option<&Mat>| -> Vec<(f64, f64)> {
            match m {
                Some(m) => (0..=96).map(|k| (k as f64 * std::f64::consts::TAU / 96.0).sin_cos()).map(|(s, c)| (m.get(0, 0) * c + m.get(0, 1) * s, m.get(1, 0) * c + m.get(1, 1) * s)).collect(),
                None => vec![(f64::NAN, f64::NAN); 97],
            }
        };
        let levels = if show.levels { 1.0 } else { 0.0 };
        let pr = &self.problem;
        p.path_even(f, K_L3, image(Some(&pr.truth)), 160, 2.0, faded(TARGET, 0.85 * levels));
        p.path_even(f, K_SECOND2, image(Some(&pr.zeros)), 160, 1.2, faded(ZEROS, 0.8 * levels));
        let least = self.least_fill().cloned();
        p.path_even(f, K_L4, image(least.as_ref()), 160, 1.2, faded(LEAST, 0.9 * levels));
        let flow: Vec<(f64, f64)> = image(pf.as_ref());
        let pts: Vec<(f64, f64)> = flow.clone();
        dashed_reveal(f, &p, K_L2, &pts, f64::INFINITY, 1.6, if show.flow { FLOW.a(0.9) } else { Color::CLEAR });
        p.path_even(f, K_L1, image(pd.as_ref()), 160, 2.2, if show.descent { DESCENT } else { Color::CLEAR });
        // names at the far ends of the ellipses
        let mut labels = Vec::new();
        if show.labels && show.levels {
            let tip = |m: &Mat| {
                let s = m.svd();
                Vec2::new((s.u.get(0, 0) * s.s[0]) as f32, (s.u.get(1, 0) * s.s[0]) as f32)
            };
            for (m, name, color, key) in [(Some(&pr.truth), "the truth", TARGET, "truth"), (Some(&pr.zeros), "zeros", ZEROS, "zeros"), (least.as_ref(), "least sum", LEAST, "least")] {
                if let Some(m) = m {
                    let t = tip(m);
                    let t = if t.x < 0.0 { -t } else { t };
                    let at = p.at(t.x as f64, t.y as f64);
                    labels.push(Label::new(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, name, color).or(at + Vec2::new(-6.0, 4.0), Align2::RIGHT_TOP).key(key).leader(at));
                }
            }
        }
        if show.labels {
            let at = p.at(0.0, 1.0);
            labels.push(Label::new(at + Vec2::new(4.0, -2.0), Align2::LEFT_BOTTOM, r"$|x| = 1$", pal::DIM).key("circle"));
        }
        self.note(f, lay, b.y - note + 4.0, &words);
        self.look.labels[L_LENS].place(f, rect, size, K_LEAD, labels)
    }

    /// The product's singular values against time, the truth's as levels.
    fn draw_values(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let pr = &self.problem;
        let r = pr.setup.m.min(pr.setup.n);
        let rank_now = self.descent.at_time(self.clock.now()).map(|s| matfill::numerical_rank(&s.sv, RANK_SHARE));
        let words = match rank_now {
            Some(k) => format!(
                r"Green: the truth's singular values (its rank is {}). Descent's product has {} singular values above a hundredth of its largest at $t = {}$; the hidden width $h = {}$ allows {}.",
                pr.truth_rank,
                k,
                num(self.clock.now(), 2),
                self.setup.h,
                self.setup.h.min(r)
            ),
            None => String::new(),
        };
        let longest = r"Green: the truth's singular values (its rank is 0). Descent's product has 0 singular values above a hundredth of its largest at $t = 000.00$; the hidden width $h = 0$ allows 0.";
        let note = self.note_room(f, lay, &words, longest);
        let p = Plot::new(ProdFill::lens_rect(lay, 0.0, 1.0, note), [g(X0), g(X1)], [g(VALUES), g(VALUES + 1)]);
        if p.tiny() {
            return false;
        }
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            p.title(f, r"the product's singular values $\sigma_k(W_1W_2)$", text);
        }
        self.time_axis(f, &p, A_LENS, goal, r"time $t$", size);
        self.up_axis(f, &p, A_LENS + 1, [goal[VALUES] as f64, goal[VALUES + 1] as f64], false, size);
        let pr = &self.problem;
        let show = self.looking.show;
        let mut labels = Vec::new();
        for k in 0..r {
            let v = pr.truth_s.get(k).copied().unwrap_or(0.0);
            level_line(f, &p, K_L4, v, true, 1.2, if show.levels { TARGET.a(0.6) } else { Color::CLEAR }, ACROSS);
            if show.levels && show.labels && v > 1e-9 * pr.truth_s[0].max(1e-300) {
                labels.push(Label::new(Vec2::new(p.rect.1.x + 6.0, p.px_y(v)), Align2::LEFT_CENTER, format!("$s_{{{}}}$", k + 1), TARGET).key(Tag("s", k as u32)));
            }
        }
        for k in 0..r {
            self.flow_line(f, &p, K_L2, |s| s.sv.get(k).copied().unwrap_or(f64::NAN), 1.6, FLOW.a(0.9));
        }
        for k in 0..r {
            self.descent_line(f, &p, K_L1, |s| s.sv.get(k).copied().unwrap_or(f64::NAN), 2.2, DESCENT);
        }
        self.now_line(f, &p);
        self.note(f, lay, p.rect.1.y + BELOW, &words);
        let within = (p.rect.0, Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y));
        self.look.labels[L_LENS].place(f, within, size, K_LEAD, labels)
    }

    /// The loss on the seen entries, and the error in the gaps, against time.
    fn draw_loss(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let pr = &self.problem;
        let zeros_err = pr.task.gap_error(&pr.zeros, &pr.truth).0;
        let least_err = self.least_fill().map(|l| pr.task.gap_error(l, &pr.truth).0);
        let words = self.loss_words();
        let longest = r"The error in the gaps is the root of the mean squared difference from the truth there. At the end, $t = 000.0$: the flow's is $0.00 \times 10^{-00}$, descent's $0.00 \times 10^{-00}$; zeros $0.000$, the least sum $0.00 \times 10^{-00}$.";
        let note = self.note_room(f, lay, &words, longest);
        let lg = |v: f64| v.max(1e-300).log10();
        let show = self.looking.show;
        // the loss
        let p = Plot::new(ProdFill::lens_rect(lay, 0.0, 0.5, note), [g(X0), g(X1)], [g(LOSS), g(LOSS + 1)]);
        if p.tiny() {
            return false;
        }
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            p.title(f, "the loss on the seen entries", text);
        }
        if show.labels {
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), "on a logarithmic scale", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        self.time_axis(f, &p, A_LENS, goal, r"time $t$", size);
        self.up_axis(f, &p, A_LENS + 1, [goal[LOSS] as f64, goal[LOSS + 1] as f64], true, size);
        self.flow_line(f, &p, K_L2, |s| lg(s.loss), 1.6, FLOW.a(0.9));
        self.descent_line(f, &p, K_L1, |s| lg(s.loss), 2.2, DESCENT);
        self.now_line(f, &p);
        // the error in the gaps
        let q = Plot::new(ProdFill::lens_rect(lay, 0.5, 1.0, note), [g(X0), g(X1)], [g(ERR), g(ERR + 1)]);
        if q.tiny() {
            return false;
        }
        q.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            q.title(f, "the error in the gaps, against the truth", text);
        }
        if show.labels {
            f.text_px(Vec2::new(q.rect.0.x - 30.0, q.rect.0.y - 6.0), "on a logarithmic scale", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        self.time_axis(f, &q, A_LENS2, goal, r"time $t$", size);
        self.up_axis(f, &q, A_LENS2 + 1, [goal[ERR] as f64, goal[ERR + 1] as f64], true, size);
        let levels = if show.levels { 1.0 } else { 0.0 };
        level_line(f, &q, K_L4, lg(zeros_err), true, 1.2, faded(ZEROS, levels), ACROSS);
        level_line(f, &q, K_L4, least_err.map_or(f64::NAN, lg), true, 1.2, faded(LEAST, levels), ACROSS);
        let mut labels = Vec::new();
        if show.levels && show.labels {
            labels.push(Label::new(Vec2::new(q.rect.1.x + 6.0, q.px_y(lg(zeros_err))), Align2::LEFT_CENTER, "zeros", ZEROS).key("zeros"));
            if let Some(e) = least_err.filter(|e| *e > 0.0) {
                labels.push(Label::new(Vec2::new(q.rect.1.x + 6.0, q.px_y(lg(e))), Align2::LEFT_CENTER, "least sum", LEAST).key("least"));
            }
        }
        self.flow_line(f, &q, K_L3, |s| lg(s.gap), 1.6, FLOW.a(0.9));
        self.descent_line(f, &q, K_SECOND, |s| lg(s.gap), 2.2, DESCENT);
        self.now_line(f, &q);
        let x = self.tx(self.clock.now());
        q.dots(f, D_LENS, &[(x, lg(self.now_of(&self.descent, |s| s.gap)))], 7.0, if show.descent { DESCENT } else { Color::CLEAR });
        self.note(f, lay, q.rect.1.y + BELOW, &words);
        let within = (q.rect.0, Vec2::new(lay.lens.1.x - 2.0, q.rect.1.y));
        self.look.labels[L_LENS].place(f, within, size, K_LEAD, labels)
    }

    /// A small grid of a fill's values, the gaps outlined: for the lens of other fills.
    #[allow(clippy::too_many_arguments)]
    fn small_grid(&self, f: &mut Frame, corner: Vec2, cell: f32, m: Option<&Mat>, name: &str, color: Color, size: f32) {
        let show = self.looking.show;
        f.text_px(corner - Vec2::new(0.0, 4.0), name, size, color, Align2::LEFT_BOTTOM);
        let (rows, cols) = (self.setup.m, self.setup.n);
        for i in 0..rows {
            for j in 0..cols {
                let at = corner + Vec2::new(j as f32 * cell, i as f32 * cell);
                let v = m.map_or(f64::NAN, |x| x.get(i, j));
                hud_rect(f, at + Vec2::splat(1.0), at + Vec2::splat(cell - 1.0), cell_colour(v, self.problem.scale, show.colour()));
                let gap = !self.setup.is_seen(i, j);
                let frame = if gap { color.a(0.9) } else { pal::FAINT.a(0.6) };
                let (a, b) = (at + Vec2::splat(1.0), at + Vec2::splat(cell - 1.0));
                let c = [a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y)];
                for k in 0..4 {
                    plot::line_of(f, K_CELLS, c[k], c[(k + 1) % 4], if gap { 1.4 } else { 1.0 }, frame);
                }
                if show.numbers && v.is_finite() {
                    let words = format!("${}$", num(v, 2));
                    let s = (size - 1.0).min(cell * 0.4).max(6.0);
                    if f.text_size(&words, s).x + 3.0 <= cell {
                        f.text_px((a + b) * 0.5, words, s, if gap { pal::TEXT } else { pal::DIM }, Align2::CENTER_CENTER);
                    }
                }
            }
        }
    }

    /// The other fills, side by side, and the sum of the product's singular values against
    /// time beside theirs.
    fn draw_fills(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let (a, b) = lay.lens;
        let pr = &self.problem;
        let least = self.least_fill().cloned();
        let words = self.fills_words();
        let longest = r"Sums of singular values: zeros $00.00$, the truth $00.00$, the least sum $00.00$ (no fill has less than $00.00$: the bound the iteration proves). The flow ends at $00.00$, descent at $00.00$; at the end the flow is $0.00 \times 10^{-00}$ from the truth in the gaps, $0.000$ from the least sum and $0.000$ from zeros.";
        let note = self.note_room(f, lay, &words, longest);
        // the three grids
        let (m, n) = (self.setup.m as f32, self.setup.n as f32);
        let gap = 14.0;
        let grids_h = ((b.y - a.y - note) * 0.42).max(40.0);
        let cell = ((b.x - a.x - 8.0 - 2.0 * gap) / (3.0 * n)).min((grids_h - size - 10.0) / m).min(40.0).max(3.0);
        let top = a.y + size + 10.0;
        let names: [(&str, &str, Option<&Mat>, Color); 3] = [
            ("zeros in the gaps", "zeros", Some(&pr.zeros), ZEROS),
            ("least sum of singular values", "least sum", least.as_ref(), LEAST),
            (if pr.lowest.is_some() { "the truth: the only fill of rank 1" } else { "the truth" }, "the truth", Some(&pr.truth), TARGET),
        ];
        let width = 3.0 * n * cell + 2.0 * gap;
        let mut x = a.x + ((b.x - a.x - width) * 0.5).max(4.0);
        // (the long names where every one fits over its grid, else the short ones)
        let long = !lay.narrow && names.iter().all(|(name, ..)| f.text_size(name, size).x <= n * cell + gap - 4.0);
        for (name, brief, mat, color) in names {
            self.small_grid(f, Vec2::new(x, top), cell, mat, if long { name } else { brief }, color, size);
            x += n * cell + gap;
        }
        // the sums of singular values
        let rect = ProdFill::lens_rect(lay, 0.0, 1.0, note);
        let rect = (Vec2::new(rect.0.x, (top + m * cell + 10.0 + ABOVE).min(rect.1.y - 20.0)), rect.1);
        let p = Plot::new(rect, [g(X0), g(X1)], [g(SUM), g(SUM + 1)]);
        if p.tiny() {
            return false;
        }
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            p.title(f, r"the sum of the product's singular values, $\sum_k \sigma_k(P)$", text);
        }
        self.time_axis(f, &p, A_LENS, goal, r"time $t$", size);
        self.up_axis(f, &p, A_LENS + 1, [goal[SUM] as f64, goal[SUM + 1] as f64], false, size);
        let pr = &self.problem;
        let show = self.looking.show;
        let levels = if show.levels { 1.0 } else { 0.0 };
        let sums = [(matfill::singular_sum(&pr.zeros), ZEROS, "zeros"), (least.as_ref().map_or(f64::NAN, matfill::singular_sum), LEAST, "least"), (matfill::singular_sum(&pr.truth), TARGET, "truth")];
        let mut labels = Vec::new();
        for (v, color, key) in sums {
            level_line(f, &p, K_L4, v, true, 1.2, faded(color, 0.85 * levels), ACROSS);
            if show.levels && show.labels && v.is_finite() {
                let name = match key {
                    "zeros" => "zeros",
                    "least" => "least",
                    _ => "truth",
                };
                labels.push(Label::new(Vec2::new(p.rect.1.x + 6.0, p.px_y(v)), Align2::LEFT_CENTER, name, color).key(key));
            }
        }
        self.flow_line(f, &p, K_L2, |s| s.sum, 1.6, FLOW.a(0.9));
        self.descent_line(f, &p, K_L1, |s| s.sum, 2.2, DESCENT);
        self.now_line(f, &p);
        self.note(f, lay, p.rect.1.y + BELOW, &words);
        let within = (p.rect.0, Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y));
        self.look.labels[L_LENS].place(f, within, size, K_LEAD, labels)
    }

    /// The sharpness along both runs against 2/η.
    fn draw_sharpness(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let limit = self.problem.limit();
        let words = format!(r"Solid: descent; dashed: the flow. Yellow: $2/\eta = {}$, the sharpest place descent can rest. {}", n3(limit), self.ending_words());
        let longest = format!(r"Solid: descent; dashed: the flow. Yellow: $2/\eta = 000$, the sharpest place descent can rest. {}", LONGEST_ENDING);
        let note = self.note_room(f, lay, &words, &longest);
        let p = Plot::new(ProdFill::lens_rect(lay, 0.0, 1.0, note), [g(X0), g(X1)], [g(SHARP), g(SHARP + 1)]);
        if p.tiny() {
            return false;
        }
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            p.title(f, r"the sharpness $S$, the loss's largest curvature", text);
        }
        if self.looking.show.labels {
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), "on a logarithmic scale", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        self.time_axis(f, &p, A_LENS, goal, r"time $t$", size);
        self.up_axis(f, &p, A_LENS + 1, [goal[SHARP] as f64, goal[SHARP + 1] as f64], true, size);
        let lg = |v: f64| v.max(1e-300).log10();
        let show = self.looking.show;
        level_line(f, &p, K_L4, lg(limit), true, 1.4, if show.levels { LIMIT } else { Color::CLEAR }, ACROSS);
        let mut labels = Vec::new();
        if show.levels && show.labels {
            labels.push(Label::new(Vec2::new(p.rect.1.x + 6.0, p.px_y(lg(limit))), Align2::LEFT_CENTER, r"$2/\eta$", LIMIT).key("limit"));
        }
        self.flow_line(f, &p, K_L2, |s| lg(s.sharp), 1.6, CURVATURE.a(0.9));
        self.descent_line(f, &p, K_L1, |s| lg(s.sharp), 2.2, CURVATURE);
        self.now_line(f, &p);
        let now = self.clock.now();
        p.dots(f, D_LENS, &[(self.tx(now), lg(self.now_of(&self.descent, |s| s.sharp)))], 7.0, if show.descent { CURVATURE } else { Color::CLEAR });
        self.note(f, lay, p.rect.1.y + BELOW, &words);
        let within = (p.rect.0, Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y));
        self.look.labels[L_LENS].place(f, within, size, K_LEAD, labels)
    }

    /// The change in the imbalance along both runs.
    fn draw_kept(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let words = self.kept_words();
        let longest = r"$D = W_1^\top W_1 - W_2W_2^\top$. Here $\|D(0)\| = 0.00 \times 10^{-00}$. At the end the flow has moved it by $0.00 \times 10^{-00}$ (the error of the numerical method), descent by $0.00 \times 10^{-00}$.";
        let note = self.note_room(f, lay, &words, longest);
        let p = Plot::new(ProdFill::lens_rect(lay, 0.0, 1.0, note), [g(X0), g(X1)], [g(R_KEPT), g(R_KEPT + 1)]);
        if p.tiny() {
            return false;
        }
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            p.title(f, r"how far the imbalance has moved: $\|D(t) - D(0)\|$", text);
        }
        if self.looking.show.labels {
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), "on a logarithmic scale", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        self.time_axis(f, &p, A_LENS, goal, r"time $t$", size);
        self.up_axis(f, &p, A_LENS + 1, [goal[R_KEPT] as f64, goal[R_KEPT + 1] as f64], true, size);
        let lg = |v: f64| v.max(1e-300).log10();
        let show = self.looking.show;
        let d0 = self.problem.d0.square().sqrt();
        level_line(f, &p, K_L4, lg(d0), true, 1.2, if show.levels { KEPT.a(0.5) } else { Color::CLEAR }, ACROSS);
        let mut labels = Vec::new();
        if show.levels && show.labels && d0 > 0.0 {
            labels.push(Label::new(Vec2::new(p.rect.1.x + 6.0, p.px_y(lg(d0))), Align2::LEFT_CENTER, r"$\|D(0)\|$", KEPT).key("d0"));
        }
        self.flow_line(f, &p, K_L2, |s| lg(s.kept), 1.6, FLOW.a(0.9));
        self.descent_line(f, &p, K_L1, |s| lg(s.kept), 2.2, KEPT);
        self.now_line(f, &p);
        self.note(f, lay, p.rect.1.y + BELOW, &words);
        let within = (p.rect.0, Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y));
        self.look.labels[L_LENS].place(f, within, size, K_LEAD, labels)
    }

    /// The start as a dial: where the flow ends against the starting size α (the gap's
    /// value, or with more gaps the error in them), and the time to fit.
    fn draw_dial(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let pr = &self.problem;
        let one = pr.gaps.len() == 1;
        let words = self.dial_words();
        let longest = r"Working it out: 00 of 21 starts. Each dot is a flow followed until its loss is $10^{-10}$ of its start (faint: 00 that had not got there by $t = 150$, where they stand then). Between $\alpha = 10^{-6}$ and $10^{-8}$ the time to fit grows by $0.000$ for each tenfold smaller start; $\ln(10)/\sigma_1 = 0.000$, with $\sigma_1 = 0.000$ the largest singular value of the seen entries with zeros in the gaps.";
        let note = self.note_room(f, lay, &words, longest);
        let show = self.looking.show;
        let lg = |v: f64| v.max(1e-300).log10();
        let xr = [DIAL[DIAL.len() - 1].log10() - 0.3, DIAL[0].log10() + 0.3];
        let p = Plot::new(ProdFill::lens_rect(lay, 0.0, 0.56, note), xr, [g(DIAL_Y), g(DIAL_Y + 1)]);
        if p.tiny() {
            return false;
        }
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            p.title(f, if one { "where the gap ends, against the starting size" } else { "the error in the gaps at the end, against the starting size" }, text);
        }
        if show.scale {
            self.look.axes[A_LENS].log_x(f, &p, xr, r"starting size $\alpha$", size);
        }
        self.up_axis(f, &p, A_LENS + 1, [goal[DIAL_Y] as f64, goal[DIAL_Y + 1] as f64], !one, size);
        let pr = &self.problem;
        let levels = if show.levels { 1.0 } else { 0.0 };
        let mut labels = Vec::new();
        let least = self.least_fill().cloned();
        let value = |m: &Mat| -> f64 {
            if one {
                let (i, j) = pr.gaps[0];
                m.get(i, j)
            } else {
                lg(pr.task.gap_error(m, &pr.truth).0)
            }
        };
        let fills = [(Some(&pr.zeros), ZEROS, "zeros"), (least.as_ref(), LEAST, "least sum"), (Some(&pr.truth), TARGET, "the truth")];
        for (m, color, name) in fills {
            let y = m.map_or(f64::NAN, value);
            // (the truth's error is 0, off a logarithmic axis)
            let y = if !one && name == "the truth" { f64::NAN } else { y };
            level_line(f, &p, K_L4, y, true, 1.2, faded(color, 0.85 * levels), ACROSS);
            if show.levels && show.labels && y.is_finite() {
                labels.push(Label::new(Vec2::new(p.rect.1.x + 6.0, p.px_y(y)), Align2::LEFT_CENTER, name, color).key(name));
            }
        }
        upright_line(f, &p, K_NOW, self.setup.alpha.log10(), 1.0, pal::TEXT.a(0.35));
        // (a flow that never got down to the loss asked for, faint)
        // (only those worked out, which come in order: a list that grows, and whose points
        // stay where they are)
        let worked: Vec<(f64, &End)> = DIAL.iter().zip(&self.dial.ends).map_while(|(a, e)| e.as_ref().map(|e| (a.log10(), e))).collect();
        let dot = |done: bool| -> Vec<(f64, f64)> { worked.iter().filter(|(_, e)| e.unfinished != done).map(|(x, e)| (*x, value(&e.p))).collect() };
        p.dots(f, D_LENS, &dot(true), 6.0, if show.flow { FLOW } else { Color::CLEAR });
        p.dots(f, D_LENS3, &dot(false), 6.0, if show.flow { FLOW.a(0.35) } else { Color::CLEAR });
        let line: Vec<(f64, f64)> = worked.iter().map(|(x, e)| (*x, value(&e.p))).collect();
        reveal_in_place(f, &p, K_L2, &line, f64::INFINITY, 1.0, if show.flow { FLOW.a(0.5) } else { Color::CLEAR }, false);
        let moving = self.look.labels[L_LENS].place(f, (p.rect.0, Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y)), size, K_LEAD, labels);
        // the time to fit
        let q = Plot::new(ProdFill::lens_rect(lay, 0.56, 1.0, note), xr, [g(DIAL_T), g(DIAL_T + 1)]);
        if q.tiny() {
            return moving;
        }
        q.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            q.title(f, "the time to fit: the loss down to 1 % of its start", text);
        }
        if show.scale {
            self.look.axes[A_LENS2].log_x(f, &q, xr, r"starting size $\alpha$", size);
        }
        self.up_axis(f, &q, A_LENS2 + 1, [goal[DIAL_T] as f64, goal[DIAL_T + 1] as f64], false, size);
        upright_line(f, &q, K_NOW, self.setup.alpha.log10(), 1.0, pal::TEXT.a(0.35));
        let times: Vec<(f64, f64)> = DIAL.iter().zip(&self.dial.ends).map_while(|(a, e)| e.as_ref().map(|e| (a.log10(), e.fit.unwrap_or(f64::NAN)))).collect();
        q.dots(f, D_LENS2, &times, 6.0, if show.flow { FLOW } else { Color::CLEAR });
        // the law for small starts: ln(10)/σ₁ more for each decade, through the smallest
        let rate = self.seen_rate();
        // (it glides in from the foot of the chart once the smallest start is worked out)
        let left = g(LAW);
        let law = if rate > 0.0 { vec![(xr[0], left), (xr[1], left - (xr[1] - xr[0]) * 10f64.ln() / rate)] } else { vec![(xr[0], f64::NAN), (xr[1], f64::NAN)] };
        let known = self.dial.done(&self.problem) && show.levels;
        q.path_even(f, K_SECOND, law, 120, 1.0, if known { TARGET.a(0.5) } else { Color::CLEAR });
        self.note(f, lay, q.rect.1.y + BELOW, &words);
        moving
    }

    /// σ₁ of the seen entries with zeros in the gaps: the rate at which a small start's
    /// product first grows.
    fn seen_rate(&self) -> f64 {
        self.problem.zeros.singular_values().first().copied().unwrap_or(0.0)
    }

    /// How many entries are enough: the error in the gaps against the number seen.
    fn draw_enough(&mut self, f: &mut Frame, lay: &Layout, goal: &[f32; RANGES]) -> bool {
        let shown = self.look.ranges.shown.clone();
        let g = |i: usize| shown.get(i).copied().unwrap_or(0.0) as f64;
        let (size, text) = (lay.small, lay.text);
        let pr = &self.problem;
        let words = self.enough_words();
        let longest = r"Working it out: 000 of 000 tries. For each number $k$ of entries seen, 3 patterns chosen at random; lines: the mean error over them, dots: each try's flow (followed to $t = 60$, or until its loss is $10^{-8}$ of its start). Green: $r(m + n - r) = 00$, the free numbers of a matrix of rank $r = 0$. With $k = 00$ seen: the flow's mean error $0.00 \times 10^{-00}$, the least sum's $0.00 \times 10^{-00}$, zeros' $0.000$.";
        let note = self.note_room(f, lay, &words, longest);
        let total = (pr.setup.m * pr.setup.n) as f64;
        let xr = [0.5, total - 0.5];
        let p = Plot::new(ProdFill::lens_rect(lay, 0.0, 1.0, note), xr, [g(ENOUGH_Y), g(ENOUGH_Y + 1)]);
        if p.tiny() {
            return false;
        }
        p.backing(f, LEFT - 4.0, BELOW - 2.0, ABOVE - 2.0, if lay.narrow { 58.0 } else { 92.0 });
        if self.looking.show.labels {
            p.title(f, "the error in the gaps against the number of entries seen", text);
        }
        let show = self.looking.show;
        if show.labels {
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 6.0), r"random patterns of the truth; the flow from this start", size, pal::DIM, Align2::LEFT_BOTTOM);
        }
        if show.scale {
            self.look.axes[A_LENS].x(f, &p, xr, r"entries seen, $k$", size);
        }
        self.up_axis(f, &p, A_LENS + 1, [goal[ENOUGH_Y] as f64, goal[ENOUGH_Y + 1] as f64], true, size);
        let pr = &self.problem;
        let lg = |v: f64| if v > 0.0 { v.log10() } else { f64::NAN };
        let free = pr.free() as f64;
        upright_line(f, &p, K_NOW, free, 1.4, if show.levels { TARGET.a(0.6) } else { Color::CLEAR });
        upright_line(f, &p, K_SECOND2, (pr.task.count()) as f64, 1.0, pal::TEXT.a(0.35));
        let counts = Enough::counts(pr);
        // (only the counts worked out, which come in order: lists that grow, and whose
        // points stay where they are)
        let mean = |q: usize| -> Vec<(f64, f64)> { (0..counts).map_while(|k| self.enough.mean(k).map(|e| ((k + 1) as f64, lg(e[q])))).collect() };
        reveal_in_place(f, &p, K_L3, &mean(1), f64::INFINITY, 1.4, if show.levels { ZEROS } else { Color::CLEAR }, false);
        reveal_in_place(f, &p, K_L4, &mean(2), f64::INFINITY, 1.6, if show.levels { LEAST } else { Color::CLEAR }, false);
        reveal_in_place(f, &p, K_L1, &mean(0), f64::INFINITY, 2.0, if show.flow { FLOW } else { Color::CLEAR }, false);
        let dots: Vec<(f64, f64)> = (0..counts).flat_map(|k| (0..TRIES).map(move |j| (k, j))).map_while(|(k, j)| self.enough.errors.get(k).and_then(|e| e.get(j)).copied().flatten().map(|e| ((k + 1) as f64, lg(e[0])))).collect();
        p.dots(f, D_LENS3, &dots, 4.0, if show.flow { FLOW.a(0.45) } else { Color::CLEAR });
        let mut labels = Vec::new();
        if show.labels {
            let at = Vec2::new(p.px_x(free), p.rect.0.y + 4.0);
            labels.push(Label::new(at + Vec2::new(4.0, 0.0), Align2::LEFT_TOP, format!("$r(m + n - r) = {}$", pr.free()), TARGET).key("free"));
            // (the lines named at their ends once they are whole: a name that followed a
            // growing line's end would jump with it)
            let last = |q: usize| (1..=counts).rev().find_map(|k| self.enough.mean(k - 1).map(|e| (k as f64, lg(e[q])))).filter(|_| self.enough.done(pr));
            for (q, name, color) in [(0, "flow", FLOW), (1, "zeros", ZEROS), (2, "least sum", LEAST)] {
                if let Some((x, y)) = last(q).filter(|d| d.1.is_finite() && d.1 >= p.y[0] && d.1 <= p.y[1]) {
                    let at = p.at(x, y);
                    labels.push(Label::new(at + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER, name, color).key(name));
                }
            }
        }
        self.note(f, lay, p.rect.1.y + BELOW, &words);
        let within = (p.rect.0, Vec2::new(lay.lens.1.x - 2.0, p.rect.1.y));
        self.look.labels[L_LENS2].place(f, within, size, K_LEAD, labels)
    }
}

/// The longest the words about how the runs end may be (to keep room for them).
const LONGEST_ENDING: &str = r"At the end of the run, $t = 000.0$: descent never settles: it ends hopping between two points, the gaps' error swinging between $0.000$ and $0.000$. The flow ends at $S = 0.000$; descent at $S = 0.000$.";

// ----- words for what the runs show --------------------------------------------------------

impl ProdFill {
    /// How descent ends, and how sharp the place is where each run ends.
    fn ending_words(&self) -> String {
        if !(self.descent.done() && self.flow.done()) {
            return String::new();
        }
        let flow = match self.flow.last() {
            Some(s) if s.sharp.is_finite() => format!(r"The flow ends at $S = {}$.", n3(s.sharp)),
            _ => String::new(),
        };
        let descent = match self.descent.ending() {
            Ending::Settles => match self.descent.last() {
                Some(s) => format!(r"Descent settles, at $S = {}$.", n3(s.sharp)),
                None => String::new(),
            },
            Ending::Hops => {
                let err = |m: &Mat| self.problem.task.gap_error(m, &self.problem.truth).0;
                let now = err(&self.descent.w1.times(&self.descent.w2));
                let before = self.descent.before.last().map_or(f64::NAN, |(a, b)| err(&a.times(b)));
                format!("Descent never settles: it ends hopping between two points, the gaps' error swinging between ${}$ and ${}$.", n3(now.min(before)), n3(now.max(before)))
            }
            Ending::Moving => "Descent is still moving at the end of the run.".to_string(),
            Ending::Thrown(k) => format!("Descent is thrown off: after {} steps its weights have grown without bound.", num_count(k)),
        };
        format!("At the end of the run, $t = {}$: {} {flow}", num(self.problem.end, 1), lower_first(&descent))
    }

    /// The error in the gaps at the end, for the runs and the other fills.
    fn loss_words(&self) -> String {
        let p = &self.problem;
        let head = "The error in the gaps is the root of the mean squared difference from the truth there.";
        if p.gaps.is_empty() {
            return "Every entry is seen: there are no gaps to be wrong in.".to_string();
        }
        if !(self.descent.done() && self.flow.done()) {
            return head.to_string();
        }
        let (Some(fe), Some(de)) = (self.flow.last(), self.descent.last()) else { return head.to_string() };
        let zeros = p.task.gap_error(&p.zeros, &p.truth).0;
        let least = self.least_fill().map_or("…".to_string(), |l| format!("${}$", n3(p.task.gap_error(l, &p.truth).0)));
        format!("{head} At the end, $t = {}$: the flow's is ${}$, descent's ${}$; zeros ${}$, the least sum {least}.", num(p.end, 1), n3(fe.gap), n3(de.gap), n3(zeros))
    }

    /// The other fills' sums of singular values, and how far the flow ends from each.
    fn fills_words(&self) -> String {
        let p = &self.problem;
        let Some(least) = self.least.work.as_ref().filter(|_| self.least.done(p)) else { return "Working out the fill of least sum of singular values…".to_string() };
        let mut out = format!(
            r"Sums of singular values: zeros ${}$, the truth ${}$, the least sum ${}$ (no fill has less than ${}$: the bound the iteration proves).",
            n3(matfill::singular_sum(&p.zeros)),
            n3(matfill::singular_sum(&p.truth)),
            n3(least.sum),
            n3(least.bound)
        );
        if let (Some(fe), Some(de), true) = (self.flow.last(), self.descent.last(), self.flow.done() && self.descent.done()) {
            let d = |a: &Mat, b: &Mat| p.task.gap_error(a, b).0;
            out.push_str(&format!(
                r" The flow ends at ${}$, descent at ${}$; at the end the flow is ${}$ from the truth in the gaps, ${}$ from the least sum and ${}$ from zeros.",
                n3(fe.sum),
                n3(de.sum),
                n3(d(&fe.p, &p.truth)),
                n3(d(&fe.p, &least.fill)),
                n3(d(&fe.p, &p.zeros))
            ));
        }
        out
    }

    /// What the flow keeps.
    fn kept_words(&self) -> String {
        let d0 = self.problem.d0.square().sqrt();
        let mut out = format!(r"$D = W_1^\top W_1 - W_2W_2^\top$. Here $\|D(0)\| = {}$.", n3(d0));
        if let (Some(fe), Some(de), true) = (self.flow.last(), self.descent.last(), self.flow.done() && self.descent.done()) {
            out.push_str(&format!(r" At the end the flow has moved it by ${}$ (the error of the numerical method), descent by ${}$.", n3(fe.kept), n3(de.kept)));
        }
        out
    }

    /// What the dial shows.
    fn dial_words(&self) -> String {
        let mut out = String::new();
        if !self.dial.done(&self.problem) {
            out.push_str(&format!("Working it out: {} of {} starts. ", self.dial.count(), DIAL.len()));
        }
        out.push_str(r"Each dot is a flow followed until its loss is $10^{-10}$ of its start");
        let short_of = self.dial.ends.iter().flatten().filter(|e| e.unfinished).count();
        if short_of > 0 {
            out.push_str(&format!(r" (faint: {short_of} that had not got there by $t = {}$, where they stand then).", num(END_MOST, 0)));
        } else {
            out.push('.');
        }
        let rate = self.seen_rate();
        let fits: Vec<Option<f64>> = self.dial.ends.iter().map(|e| e.as_ref().and_then(|e| e.fit)).collect();
        let at = |a: f64| DIAL.iter().position(|x| *x == a).and_then(|i| fits.get(i).copied().flatten());
        if let (Some(t6), Some(t8)) = (at(1e-6), at(1e-8)) {
            out.push_str(&format!(
                r" Between $\alpha = 10^{{-6}}$ and $10^{{-8}}$ the time to fit grows by ${}$ for each tenfold smaller start; $\ln(10)/\sigma_1 = {}$, with $\sigma_1 = {}$ the largest singular value of the seen entries with zeros in the gaps.",
                n3((t8 - t6) / 2.0),
                n3(10f64.ln() / rate),
                n3(rate)
            ));
        }
        out
    }

    /// What the count of entries shows.
    fn enough_words(&self) -> String {
        let p = &self.problem;
        let mut out = String::new();
        if !self.enough.done(p) {
            out.push_str(&format!("Working it out: {} of {} tries. ", self.enough.count(), Enough::counts(p) * TRIES));
        }
        out.push_str(&format!(
            r"For each number $k$ of entries seen, {TRIES} patterns chosen at random; lines: the mean error over them, dots: each try's flow (followed to $t = 60$, or until its loss is $10^{{-8}}$ of its start). Green: $r(m + n - r) = {}$, the free numbers of a matrix of rank $r = {}$.",
            p.free(),
            p.truth_rank
        ));
        let k = p.task.count();
        if let Some(e) = k.checked_sub(1).and_then(|i| self.enough.mean(i)) {
            out.push_str(&format!(r" With $k = {k}$ seen: the flow's mean error ${}$, the least sum's ${}$, zeros' ${}$.", n3(e[0]), n3(e[2]), n3(e[1])));
        }
        out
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

// ----- the panel ---------------------------------------------------------------------------

const C_SIZES: bench::Control = ("the sizes", r"$m$ rows and $n$ columns, each 2 to 6. A new size makes a new truth from its seed; the cells added are seen.");
const C_RANK: bench::Control = ("the rank", r"the rank $r$ of the truth that is made: $XY^\top/\sqrt r$ with $X$ ($m \times r$) and $Y$ ($n \times r$) of independent standard normal entries, from a seed (“new truth”).");
const C_ENTRIES: bench::Control = ("the truth's entries", "drag a number or type it, to set the truth by hand (between −9 and 9); its rank is then whatever it is, and the panel says it.");
const C_HIDDEN: bench::Control = ("entries hidden", "how many entries are not seen, chosen at random (“new pattern” chooses again); a click on a cell of the matrix hides or shows that one.");
const C_START: bench::Control = (
    "the start",
    r"random entries: every entry of $W_1$ and $W_2$ independent and normal with spread $\alpha$. Product 0: $W_2 = 0$ and $W_1 = \alpha Q$ with $Q$ of orthonormal columns (if $h \le m$) or rows (if $h \ge m$); with $h \ge m$, $W_1W_1^\top = \alpha^2 I$. “New start” draws other directions of the same size.",
);
const C_ALPHA: bench::Control = (r"the size $\alpha$", r"the size of the start, $10^{-8}$ to 3, the same directions scaled (so the dial and the ladder change $\alpha$ alone).");
const C_WIDTH: bench::Control = (r"the hidden width $h$", r"the number of hidden units, 1 to 8: $P = W_1W_2$ has rank at most $h$.");
const C_STEP: bench::Control = (r"the step $\eta$", r"descent's step length; the flow does not depend on it. Step $k$ of descent is drawn at time $t = k\eta$.");
const OPT_COLOUR: bench::Control = ("colours", "the cells' colours, by value (dark near 0); the slider beside it makes them fainter");
const OPT_NUMBERS: bench::Control = ("numbers in the cells", "the numbers written in the cells of the matrix and of the other fills");
const OPT_TRUTH: bench::Control = ("the truth in each gap", "the green strip at the foot of each gap, with the truth's number");
const OPT_FLOW: bench::Control = ("the flow", "gradient flow's lines, dots and strips");
const OPT_DESCENT: bench::Control = ("descent", "gradient descent's lines, dots and strips");
const OPT_LADDER: bench::Control = ("the ladder", "with one gap, the faint flows from other starting sizes; the slider makes them fainter");
const OPT_LEVELS: bench::Control = ("levels", "the truth and the other fills as levels on the charts, and the other marks drawn for comparison");
const OPT_LABELS: bench::Control = ("names and words", "the names on the charts and the words under them");
const OPT_SCALE: bench::Control = ("numbers on the axes", "the axes' ticks and their numbers");
const OPT_KEY: bench::Control = ("the key", "the key under the matrix");

impl ProdFill {
    fn panel(&mut self, ui: &mut egui::Ui) {
        // (The controls come first, then what to try, then what the scene measures, and the
        // reading matter is at the foot: this is a bench to explore with.)
        let before = self.setup;
        ui::note(
            ui,
            r"Two layers, $P = W_1W_2$, fitted to some entries of a matrix and to nothing else: the loss counts only the seen entries, so whatever goes into the gaps is the training rule's own doing. In the cases tried here a large start with product 0 leaves the gaps near 0, and a small start can fill them as the matrix of lowest rank that fits, though often it does not: in random trials it did so the more often the more entries were seen and the smaller the start (the last of the things to try). Click a cell to hide it or show it.",
        );

        ui::section(ui, "The matrix");
        let (mut m, mut n) = (self.setup.m, self.setup.n);
        let sized = ui::slider_int(ui, r"rows $m$", &mut m, 2..=MOST) | ui::slider_int(ui, r"columns $n$", &mut n, 2..=MOST);
        if sized {
            // (the cells added are seen)
            let added = all_seen(m, n) & !all_seen(self.setup.m, self.setup.n);
            self.setup.seen |= added;
            (self.setup.m, self.setup.n) = (m, n);
            self.setup.entries = None;
        }
        let mut rank = self.setup.rank;
        if ui::slider_int(ui, r"rank $r$ of the truth", &mut rank, 1..=RANK_MOST.min(self.setup.m).min(self.setup.n)) {
            self.setup.rank = rank;
            self.setup.entries = None;
        }
        if ui::buttons(ui, &["new truth"]).is_some() {
            self.setup.truth_seed = self.setup.truth_seed.wrapping_add(1);
            self.setup.entries = None;
        }
        let made = if self.setup.entries.is_some() { "set by hand" } else { "" };
        if bench::fold(ui, "The truth's entries", false, made) {
            let mut e = self.setup.entries_now();
            let mut changed = false;
            egui::Grid::new("prodfill: the truth's entries").spacing([4.0, 4.0]).show(ui, |ui| {
                for i in 0..self.setup.m {
                    for j in 0..self.setup.n {
                        let v = &mut e[i * MOST + j];
                        changed |= ui.add(egui::DragValue::new(v).speed(0.01).range(-ENTRY_MOST..=ENTRY_MOST).max_decimals(3)).changed();
                    }
                    ui.end_row();
                }
            });
            if changed {
                self.setup.entries = Some(e);
            }
        }

        ui::section(ui, "What is seen");
        let mut hidden = self.setup.hidden();
        let most = self.setup.m * self.setup.n - 1;
        if ui::slider_int(ui, "entries hidden", &mut hidden, 0..=most) {
            self.setup.seen = pattern(self.setup.m, self.setup.n, hidden.min(most), self.pattern_seed);
        }
        match ui::buttons(ui, &["new pattern", "every entry seen"]) {
            Some(0) => {
                self.pattern_seed = self.pattern_seed.wrapping_add(1);
                self.setup.seen = pattern(self.setup.m, self.setup.n, self.setup.hidden(), self.pattern_seed);
            }
            Some(1) => self.setup.seen = all_seen(self.setup.m, self.setup.n),
            _ => {}
        }

        ui::section(ui, "The start");
        let mut begin = if self.setup.begin == Begin::Random { 0 } else { 1 };
        if ui::choice(ui, &["random entries", r"product 0 ($W_2 = 0$)"], &mut begin) {
            self.setup.begin = if begin == 0 { Begin::Random } else { Begin::Zero };
        }
        let mut alpha = self.setup.alpha as f32;
        if ui::slider_log(ui, r"size $\alpha$", &mut alpha, ALPHA_RANGE[0] as f32..=ALPHA_RANGE[1] as f32) {
            self.setup.alpha = alpha as f64;
        }
        ui::slider_int(ui, r"hidden width $h$", &mut self.setup.h, 1..=H_MOST);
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
        let mut lens = self.looking.lens.index();
        let names: Vec<&str> = Lens::ALL.iter().map(|l| l.word()).collect();
        if ui::choice(ui, &names, &mut lens) {
            self.looking.lens = Lens::ALL[lens];
        }
        let mut log = usize::from(self.looking.log);
        if ui::choice(ui, &[r"time $t$", r"$\log t$"], &mut log) {
            self.looking.log = log == 1;
            self.refresh();
        }
        let off = [(self.looking.show.flow, "flow"), (self.looking.show.descent, "descent"), (self.looking.show.labels, "words"), (self.looking.show.levels, "levels")].iter().filter(|o| !o.0).map(|o| o.1).collect::<Vec<_>>();
        let note = if off.is_empty() { String::new() } else { format!("off: {}", off.join(", ")) };
        if bench::fold(ui, "On the picture", false, &note) {
            let s = &mut self.looking.show;
            bench::fade(ui, &mut s.colour_on, &mut s.colour, OPT_COLOUR);
            bench::option(ui, &mut s.numbers, OPT_NUMBERS);
            bench::option(ui, &mut s.truth, OPT_TRUTH);
            bench::option(ui, &mut s.flow, OPT_FLOW);
            bench::option(ui, &mut s.descent, OPT_DESCENT);
            bench::fade(ui, &mut s.ladder_on, &mut s.ladder, OPT_LADDER);
            bench::option(ui, &mut s.levels, OPT_LEVELS);
            bench::option(ui, &mut s.labels, OPT_LABELS);
            bench::option(ui, &mut s.scale, OPT_SCALE);
            bench::option(ui, &mut s.key, OPT_KEY);
            match ui::buttons(ui, &["everything", "a bare picture"]) {
                Some(0) => *s = Show::FULL,
                Some(1) => *s = Show::BARE,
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
            r"An $m \times n$ matrix $A$ of which only some entries are seen, and two layers of weights, $y = W_1W_2x$: $W_2$ ($h \times n$) acts first, then $W_1$ ($m \times h$). (Many texts number the layers the other way.) The product $P = W_1W_2$ is fitted with the loss $L = \tfrac12 \sum (P_{ij} - A_{ij})^2$ over the seen entries alone. The matrix comes from a truth of known rank, so what belongs in each gap is known and the error there can be measured.",
        );
        ui::note(
            ui,
            r"From the same start, gradient descent takes steps of length $\eta$ and gradient flow follows the path of ever shorter steps, on one time axis: step $k$ is at $t = k\eta$. With $G$ the misses on the seen entries and 0 in the gaps, the gradients are $GW_2^\top$ and $W_1^\top G$, and the flow keeps the imbalance $W_1^\top W_1 - W_2W_2^\top$, as in the scenes on two layers. What is new is the gaps: no gradient asks anything of them.",
        );

        ui::section(ui, "The controls");
        bench::about(ui, &[C_SIZES, C_RANK, C_ENTRIES, C_HIDDEN, C_START, C_ALPHA, C_WIDTH, C_STEP]);
        ui::term(ui, "Over the picture:", r"play or pause the film of both runs; one step of descent at a time; from the start; a logarithmic time axis; and the tabs choose the lens on the right. Drag the dot over the gaps' chart to show any time.");
        ui::term(ui, "On the picture:", "every thing drawn has a switch of its own, the colours and the ladder a slider that makes them fainter. The button “a bare picture” leaves the runs' own lines and points and the cells coloured by them; “everything” brings the rest back. What is chosen goes in the page's address with the rest.");
        bench::about(ui, &[OPT_COLOUR, OPT_NUMBERS, OPT_TRUTH, OPT_FLOW, OPT_DESCENT, OPT_LADDER, OPT_LEVELS, OPT_LABELS, OPT_SCALE, OPT_KEY]);

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (DESCENT, r"cyan: gradient descent, step $\eta$"),
                (FLOW, "white, dashed: gradient flow (faint: from other starting sizes)"),
                (TARGET, "green: the truth, its value in each gap and its singular values"),
                (ZEROS, "grey: zeros in the gaps"),
                (LEAST, "sand: the fill of least sum of singular values"),
                (CURVATURE, "orange: the sharpness"),
                (LIMIT, r"yellow: $2/\eta$"),
                (KEPT, "purple: the imbalance"),
            ],
        );
        ui::term(ui, "A cell:", "framed bright: seen, with its number. A gap: in strips from the top, what the flow has put there at the time shown, what descent has, and the truth (green number). Colour: dark near 0, blue below, orange above, on one scale for the whole matrix.");

        ui::section(ui, "Words");
        ui::term(ui, "Gap:", "an entry not seen: the loss does not count it.");
        ui::term(ui, "Fill:", "a matrix that agrees with every seen entry; it differs from another only in the gaps.");
        ui::term(ui, "Zeros in the gaps:", "the fill whose entries have the least sum of squares.");
        ui::term(ui, "Least sum of singular values:", r"the fill $F$ with the least $\sum_k \sigma_k(F)$, worked out by Douglas–Rachford splitting, which also proves how near it is (Numbers). Where it is not the only one, the one that iteration reaches from zeros in the gaps.");
        ui::term(ui, "Rank:", r"of a matrix computed here, the number of its singular values above a hundredth of the largest. The truth's rank is counted at a billionth.");
        ui::term(ui, "Lowest rank:", r"for a truth of rank 1, the only fill of rank 1 when the seen entries, none of them 0, tie every row and column together; for a $2 \times 2$ with one gap opposite $a$, $bc/a$.");
        ui::term(ui, r"Free numbers, $r(m + n - r)$:", r"how many numbers a matrix of rank $r$ has: fewer seen entries cannot pin one down, nor can a row or a column with nothing seen in it.");
        ui::term(ui, "Error in the gaps:", "the root of the mean squared difference from the truth over the gaps.");
        ui::term(ui, r"Size of the start, $\alpha$:", "see the start under The controls.");
        ui::term(ui, "Time to fit:", "when the loss on the seen entries first falls to 1 % of its start.");
        ui::term(ui, "Sharpness:", r"the loss's largest second derivative (the largest eigenvalue of its Hessian). Descent can rest only where $\eta S \le 2$.");
        ui::term(ui, "Imbalance:", r"$W_1^\top W_1 - W_2W_2^\top$: the flow keeps it, and a step changes it by $\eta^2(\ldots)$.");
        ui::term(ui, "Gradient flow:", r"the path $\dot W = -\nabla L$ that steps of descent trace as $\eta$ shrinks to nothing.");

        ui::see_also(
            ui,
            &[
                ("prodn", "two layers of any size, every entry seen"),
                ("proddiag", "many answers fit: which one a start finds"),
                ("lowrank", "the best map of a given rank"),
                ("prod2", r"two layers of $2 \times 2$ matrices: the map drawn"),
            ],
        );
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let p = &self.problem;
        let now = self.clock.now();
        ui::readout(ui, "time shown", format!("${}$", num(now, 2)));
        if let Some(s) = self.descent.at_time(now) {
            ui::readout_colored(ui, "descent: loss", format!("${}$", n3(s.loss)), DESCENT);
            ui::readout_colored(ui, "descent: error in the gaps", format!("${}$", n3(s.gap)), DESCENT);
            ui::readout_colored(ui, "descent: rank", format!("{}", matfill::numerical_rank(&s.sv, RANK_SHARE)), DESCENT);
            ui::readout_colored(ui, "descent: sharpness", format!("${}$", n3(s.sharp)), CURVATURE);
        }
        if let Some(s) = self.flow.at_time(now) {
            ui::readout_colored(ui, "flow: loss", format!("${}$", n3(s.loss)), FLOW);
            ui::readout_colored(ui, "flow: error in the gaps", format!("${}$", n3(s.gap)), FLOW);
        }
        ui::readout_colored(ui, "the truth: rank", format!("{}", p.truth_rank), TARGET);
        ui::readout(ui, r"seen, against $r(m + n - r)$", format!("{} against {}", p.task.count(), p.free()));
        ui::readout(ui, "pinned down near the truth", if p.determined() { "yes" } else { "no" });
        ui::readout_colored(ui, "zeros: error in the gaps", format!("${}$", n3(p.task.gap_error(&p.zeros, &p.truth).0)), ZEROS);
        if let (Some(l), Some(w)) = (self.least_fill(), self.least.work.as_ref()) {
            ui::readout_colored(ui, "least sum: error in the gaps", format!("${}$", n3(p.task.gap_error(l, &p.truth).0)), LEAST);
            ui::readout_colored(ui, "least sum, and the bound under it", format!("${}$, ${}$", n3(w.sum), n3(w.bound)), LEAST);
        }
        if let Some(two) = p.two {
            ui::readout_colored(ui, r"$bc/a$ (rank 1)", two.lowest.map_or("none: a = 0".to_string(), |v| format!("${}$", n3(v))), TARGET);
            ui::readout_colored(ui, r"least sum: $bc/a$ kept to $[-|a|, |a|]$", format!("${}$", n3(two.least)), LEAST);
        }
        ui::readout(ui, r"$2/\eta$", format!("${}$", n3(p.limit())));
        if self.flow.done() && self.descent.done() {
            let fit = |r: &Run| r.fit_time().map_or("not reached".to_string(), |t| format!("${}$", num(t, 2)));
            ui::readout(ui, "time to fit: flow, descent", format!("{}, {}", fit(&self.flow), fit(&self.descent)));
            ui::note(ui, &self.ending_words());
        }
    }
}

// ----- the page's address ------------------------------------------------------------------

impl Show {
    fn bits(&self) -> u32 {
        [self.numbers, self.truth, self.flow, self.descent, self.levels, self.labels, self.scale, self.key, self.colour_on, self.ladder_on].iter().enumerate().map(|(k, on)| u32::from(*on) << k).sum()
    }

    fn with_bits(mut self, b: u32) -> Show {
        let on = |k: u32| b & (1 << k) != 0;
        (self.numbers, self.truth, self.flow, self.descent, self.levels, self.labels, self.scale, self.key, self.colour_on, self.ladder_on) = (on(0), on(1), on(2), on(3), on(4), on(5), on(6), on(7), on(8), on(9));
        self
    }
}

impl ProdFill {
    /// The state as the page's address carries it (nothing when it is as it opens).
    fn state_link(&self) -> Option<String> {
        let opening = &TRIALS[OPENING];
        let paused = !self.clock.film.playing && !self.clock.film.ended();
        if self.setup == opening.setup.kept() && self.looking == (Looking { lens: opening.lens, log: opening.log, show: Show::FULL }) && !paused {
            return None;
        }
        let s = &self.setup;
        let mut out = format!(
            "m={}&n={}&r={}&T={}&S={}&h={}&b={}&a={}&z={}&e={}&l={}&x={}",
            s.m,
            s.n,
            s.rank,
            s.truth_seed,
            s.seen,
            s.h,
            if s.begin == Begin::Random { "random" } else { "zero" },
            s.alpha,
            s.seed,
            s.eta,
            self.looking.lens.short(),
            if self.looking.log { "log" } else { "t" },
        );
        if let Some(e) = s.entries {
            let values: Vec<String> = (0..s.m).flat_map(|i| (0..s.n).map(move |j| (i, j))).map(|(i, j)| format!("{}", e[i * MOST + j])).collect();
            out.push_str(&format!("&E={}", values.join(",")));
        }
        let show = self.looking.show;
        if show != Show::FULL {
            out.push_str(&format!("&v={}&c={}&d={}", show.bits(), show.colour, show.ladder));
        }
        if paused {
            out.push_str(&format!("&at={}", num(self.clock.now(), 3)));
        }
        Some(out)
    }

    /// Take up the state a link carries; what cannot be read is left as it is.
    fn take_link(&mut self, state: &str) {
        let mut s = self.setup;
        let mut at = None;
        let mut entries: Option<Vec<f64>> = None;
        for part in state.split('&') {
            let Some((key, value)) = part.split_once('=') else { continue };
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            let whole = value.parse::<u64>().ok();
            match key {
                "m" => s.m = whole.map_or(s.m, |v| v.min(MOST as u64) as usize),
                "n" => s.n = whole.map_or(s.n, |v| v.min(MOST as u64) as usize),
                "r" => s.rank = whole.map_or(s.rank, |v| v.min(RANK_MOST as u64) as usize),
                "T" => s.truth_seed = whole.unwrap_or(s.truth_seed),
                "S" => s.seen = whole.unwrap_or(s.seen),
                "h" => s.h = whole.map_or(s.h, |v| v.min(H_MOST as u64) as usize),
                "b" => s.begin = if value == "zero" { Begin::Zero } else { Begin::Random },
                "a" => s.alpha = number.unwrap_or(s.alpha),
                "z" => s.seed = whole.unwrap_or(s.seed),
                "e" => s.eta = number.unwrap_or(s.eta),
                "E" => entries = Some(value.split(',').map(|v| v.parse::<f64>().ok().filter(|v| v.is_finite()).unwrap_or(0.0)).collect()),
                "l" => {
                    if let Some(l) = Lens::ALL.iter().find(|l| l.short() == value) {
                        self.looking.lens = *l;
                    }
                }
                "x" => self.looking.log = value == "log",
                "v" => self.looking.show = self.looking.show.with_bits(whole.unwrap_or(u64::from(Show::FULL.bits())) as u32),
                "c" => self.looking.show.colour = number.map_or(self.looking.show.colour, |v| v.clamp(0.15, 1.0) as f32),
                "d" => self.looking.show.ladder = number.map_or(self.looking.show.ladder, |v| v.clamp(0.15, 1.0) as f32),
                "at" => at = number,
                _ => {}
            }
        }
        s.entries = None;
        let s = s.kept();
        let s = match entries {
            Some(v) => {
                let mut e = [0.0; CELLS];
                for i in 0..s.m {
                    for j in 0..s.n {
                        e[i * MOST + j] = v.get(i * s.n + j).copied().unwrap_or(0.0);
                    }
                }
                Setup { entries: Some(e), ..s }
            }
            None => s,
        };
        self.setup = s;
        self.refresh();
        self.clock = Clock::new(self.problem.end, self.problem.early, self.looking.log);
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
    fn run(k: usize) -> ProdFill {
        let mut s = ProdFill::create();
        s.set_up(k);
        s.finish();
        s
    }

    /// The scene with this setup, every run worked out.
    fn worked(setup: Setup) -> ProdFill {
        let mut s = ProdFill::create();
        s.setup = setup;
        s.refresh();
        s.finish();
        s
    }

    /// `v` written to `d` decimals is `text`.
    fn reads(v: f64, d: usize, text: &str) -> bool {
        num(v, d) == text
    }

    /// The gap value of the run's product at its end (one gap).
    fn gap_end(r: &Run, p: &Problem) -> f64 {
        let (i, j) = p.gaps[0];
        r.last().unwrap().p.get(i, j)
    }

    #[test]
    fn the_scene_opens_on_the_first_experiment_and_each_experiment_sets_everything() {
        let s = ProdFill::create();
        assert_eq!((s.setup, s.looking.lens, s.looking.log), (TRIALS[0].setup.kept(), TRIALS[0].lens, TRIALS[0].log));
        assert!(s.clock.film.playing);
        for k in 0..TRIALS.len() {
            let mut a = ProdFill::create();
            a.setup = Setup { m: 3, n: 6, rank: 3, truth_seed: 9, entries: None, seen: 77, h: 8, begin: Begin::Zero, alpha: 2.0, seed: 9, eta: 0.9 };
            a.looking.lens = Lens::Kept;
            a.looking.log = !TRIALS[k].log;
            a.refresh();
            a.set_up(k);
            let mut b = ProdFill::create();
            b.set_up(k);
            assert_eq!((a.setup, a.looking.lens, a.looking.log, a.problem.end), (b.setup, b.looking.lens, b.looking.log, b.problem.end), "{k}");
            assert!((a.clock.now() - b.clock.now()).abs() < 1e-12 && a.clock.film.playing == b.clock.film.playing, "{k}");
        }
    }

    #[test]
    fn one_gap_a_small_start() {
        let s = run(0);
        let p = &s.problem;
        let two = p.two.unwrap();
        assert!((two.a, two.b, two.c) == (1.0, 2.0, -1.0) && two.lowest == Some(-2.0) && two.least == -1.0);
        // the truth is the fill of rank 1, the least sum is −1 (also by the iteration)
        assert!(p.truth.get(1, 1) == -2.0 && p.lowest.as_ref().is_some_and(|l| l.get(1, 1) == -2.0));
        assert!((s.least_fill().unwrap().get(1, 1) + 1.0).abs() < 1e-6);
        let (f, d) = (gap_end(&s.flow, p), gap_end(&s.descent, p));
        assert!(reads(f, 4, "−1.9955") && reads(d, 4, "−1.9938"), "{f} {d}");
        assert!((f + 2.0).abs() < 0.007 && (d + 2.0).abs() < 0.007);
        let sv = &s.flow.last().unwrap().sv;
        assert!(reads(sv[1], 4, "0.0014") && reads(sv[0], 2, "3.16"), "{sv:?}");
        assert_eq!(s.descent.ending(), Ending::Settles);
        // the ladder is the same start at other sizes, worked out to the same end
        assert!(s.ladder.done(p) && s.ladder.runs.len() == LADDER.len());
    }

    #[test]
    fn the_same_from_a_large_start_with_product_zero() {
        let s = run(1);
        let p = &s.problem;
        // W₁W₁ᵀ = 9I, and the product's first motion is −9G: 0 in the gap
        assert!(p.w1.times(&p.w1.t()).plus(&Mat::identity(2), -9.0).square() < 1e-20);
        let (g1, g2) = p.task.gradients(&p.w1, &p.w2);
        let velocity = g1.times(&p.w2).plus(&p.w1.times(&g2), 1.0).scaled(-1.0);
        assert!(velocity.plus(&p.task.residual(&p.w1.times(&p.w2)), 9.0).square() < 1e-20 && velocity.get(1, 1).abs() < 1e-12);
        let (f, d) = (gap_end(&s.flow, p), gap_end(&s.descent, p));
        assert!(reads(f, 3, "−0.015") && reads(d, 3, "−0.002") && reads(d - f, 3, "0.013"), "{f} {d}");
        let (sv, zeros) = (&s.flow.last().unwrap().sv, p.zeros.singular_values());
        assert!(reads(sv[0], 2, "2.29") && reads(sv[1], 2, "0.87") && reads(zeros[0], 2, "2.29") && reads(zeros[1], 2, "0.87"), "{sv:?} {zeros:?}");
        let sharp = s.descent.last().unwrap().sharp;
        assert!(reads(sharp, 2, "9.67") && reads(sharp * p.setup.eta, 2, "0.97") && s.descent.ending() == Ending::Settles, "{sharp}");
    }

    #[test]
    fn the_start_as_a_dial() {
        let mut s = run(2);
        let p = s.problem.clone();
        s.dial.finish(&p);
        let end = |a: f64| s.dial.ends[DIAL.iter().position(|x| *x == a).unwrap()].clone().unwrap();
        let gap = |a: f64| end(a).p.get(1, 1);
        assert!(s.dial.ends.iter().all(|e| !e.as_ref().unwrap().unfinished));
        assert!(reads(gap(3.0), 3, "−0.015") && reads(gap(0.3), 2, "−0.96") && reads(gap(0.2), 2, "−1.16") && reads(gap(1e-4), 4, "−1.9997"));
        // the ends fall steadily as the start shrinks
        let ends: Vec<f64> = DIAL.iter().map(|&a| gap(a)).collect();
        assert!(ends.windows(2).all(|w| w[1] < w[0] + 1e-9) && ends.iter().all(|e| *e > -2.0), "{ends:?}");
        // the price: ln(10)/σ₁ more for each decade, from 10⁻⁴ down
        let rate = s.seen_rate();
        assert!(reads(rate, 2, "2.29") && reads(10f64.ln() / rate, 3, "1.006"));
        for (a, b) in [(1e-4, 1e-5), (1e-5, 1e-6), (1e-6, 1e-7), (1e-7, 1e-8)] {
            let more = end(b).fit.unwrap() - end(a).fit.unwrap();
            assert!((more - 10f64.ln() / rate).abs() < 1e-3, "{a}: {more}");
        }
        // what the lens says, from the same numbers
        assert!(s.dial_words().contains(r"$\ln(10)/\sigma_1 = 1.01$"), "{}", s.dial_words());
    }

    #[test]
    fn rank_one_half_hidden() {
        let s = run(3);
        let p = &s.problem;
        assert!(p.task.count() == 13 && p.free() == 9 && p.truth_rank == 1 && p.determined() && p.lowest.is_some());
        let (f, d) = (s.flow.last().unwrap(), s.descent.last().unwrap());
        assert!(reads(f.t, 0, "150") && reads(f.gap, 4, "0.0005") && reads(d.gap, 4, "0.0008"), "{} {}", f.gap, d.gap);
        assert!(reads(p.task.gap_error(&p.zeros, &p.truth).0, 2, "0.92") && reads(p.task.gap_error(s.least_fill().unwrap(), &p.truth).0, 3, "0.031"));
        assert!(reads(f.sv[1], 4, "0.0009") && reads(f.sv[0], 2, "5.31") && matfill::numerical_rank(&f.sv, RANK_SHARE) == 1, "{:?}", f.sv);
        // the error falls with the loss: lower at every tenth of the run than at the start
        let e0 = s.flow.samples[0].gap;
        assert!(s.flow.samples.iter().filter(|x| x.loss < 1e-3 * s.flow.samples[0].loss).all(|x| x.gap < 0.1 * e0));
    }

    #[test]
    fn rank_two_one_value_at_a_time() {
        let s = run(4);
        let p = &s.problem;
        assert!(reads(p.truth_s[0], 2, "2.93") && reads(p.truth_s[1], 2, "1.08") && p.truth_rank == 2 && p.task.count() == 18 && p.free() == 16);
        let f = &s.flow;
        let (start, end) = (&f.samples[0], f.last().unwrap());
        // at t = 4: the first value within 1 % of its end, the gaps still far off
        let (a, b, done, _) = p.task.flow_for(&p.w1, &p.w2, 4.0, 1_000_000);
        let four = a.times(&b);
        let (sv, gap) = (four.singular_values(), p.task.gap_error(&four, &p.truth).0);
        assert!(done == 4.0 && (sv[0] - end.sv[0]).abs() <= 0.01 * end.sv[0]);
        assert!(reads(start.gap, 2, "0.38") && reads(gap, 2, "0.24") && sv[1] < 0.01, "{} {gap}", start.gap);
        // the second half way near 7.5 (between the samples either side)
        let half = 0.5 * p.truth_s[1];
        let w = f.samples.windows(2).find(|w| w[1].sv[1] >= half).unwrap();
        let at = w[0].t + (w[1].t - w[0].t) * (half - w[0].sv[1]) / (w[1].sv[1] - w[0].sv[1]);
        assert!(reads(at, 1, "7.5"), "{at}");
        // the gaps under 0.01 from t = 12.0 on (the crossing, between samples)
        let k = f.samples.iter().position(|x| x.gap < 0.01).unwrap();
        assert!(f.samples[k..].iter().all(|x| x.gap < 0.01));
        let (a, b) = (&f.samples[k - 1], &f.samples[k]);
        let cross = a.t + (b.t - a.t) * (a.gap - 0.01) / (a.gap - b.gap);
        assert!(cross > 12.0 && cross < 12.1 && reads(end.gap, 4, "0.0011"), "{cross} {}", end.gap);
        assert!(p.task.gap_error(s.least_fill().unwrap(), &p.truth).0 < 1e-6 && reads(p.task.gap_error(&p.zeros, &p.truth).0, 2, "0.38"));
    }

    #[test]
    fn lowest_rank_is_not_least_sum() {
        let s = run(5);
        let p = &s.problem;
        assert!(p.setup.truth_seed == HALF.truth_seed && p.setup.entries.is_none() && p.task.count() == 13 && p.truth == Problem::of(HALF).truth);
        let (zr, zm) = p.task.gap_error(&p.zeros, &p.truth);
        assert!(reads(zr, 2, "0.99") && reads(zm, 2, "2.55"));
        let w = s.least.work.as_ref().unwrap();
        let (lr, lm) = p.task.gap_error(&w.fill, &p.truth);
        assert!(reads(w.sum, 3, "5.160") && reads(w.bound, 3, "5.160") && reads(lr, 2, "0.36") && reads(lm, 2, "0.97"), "{} {} {lr} {lm}", w.sum, w.bound);
        // the truth's sum is above what the iteration proves to be the least: it is not
        // the fill of least sum; and it is the only fill of rank 1
        let ts = matfill::singular_sum(&p.truth);
        assert!(reads(ts, 3, "5.307") && ts > w.sum + 0.1);
        assert!(p.lowest.as_ref().unwrap().plus(&p.truth, -1.0).square() < 1e-20);
        let f = s.flow.last().unwrap();
        let (fr, fm) = p.task.gap_error(&f.p, &p.truth);
        assert!(reads(fr, 4, "0.0010") && reads(fm, 4, "0.0028") && reads(p.task.gap_error(&f.p, &w.fill).0, 2, "0.36"), "{fr} {fm}");
    }

    #[test]
    fn a_whole_row_unseen() {
        let s = run(6);
        let p = &s.problem;
        assert!(!p.determined() && p.lowest.is_none() && (0..4).all(|j| !p.setup.is_seen(2, j)));
        // row 3 of W₁ never moves, under either rule, at any step
        let row = |w: &Mat| (0..w.cols).map(|j| w.get(2, j)).collect::<Vec<_>>();
        for r in [&s.flow, &s.descent] {
            assert_eq!(row(&r.w1), row(&p.w1));
        }
        let (mut a, mut b) = (p.w1.clone(), p.w2.clone());
        for _ in 0..50 {
            (a, b) = p.task.step(&a, &b, 0.1);
            assert_eq!(row(&a), row(&p.w1));
        }
        let end = s.flow.last().unwrap().p.clone();
        let most = (0..4).map(|j| end.get(2, j).abs()).fold(0.0, f64::max);
        assert!(most > 0.0011 && most < 0.0012, "{most}");
        let truth: Vec<String> = (0..4).map(|j| num(p.truth.get(2, j), 2)).collect();
        assert_eq!(truth, ["2.85", "−0.31", "1.14", "−1.40"]);
        let least = s.least_fill().unwrap();
        assert!((0..4).all(|j| least.get(2, j).abs() < 1e-6 && p.zeros.get(2, j) == 0.0));
        // any multiple of the other rows' pattern there is a fill of rank 1
        let mut other = p.truth.clone();
        for j in 0..4 {
            other.set(2, j, 0.37 * p.truth.get(0, j));
        }
        assert!(p.task.loss_of(&other) == 0.0 && other.singular_values()[1] < 1e-12);
    }

    #[test]
    fn a_narrow_middle() {
        let s = run(7);
        let p = &s.problem;
        assert!(p.setup.h == 1 && p.setup.alpha == 1.0 && p.lowest.is_some());
        let (f, d) = (s.flow.last().unwrap(), s.descent.last().unwrap());
        assert!(reads(f.gap, 5, "0.00002") && reads(d.gap, 5, "0.00002"), "{} {}", f.gap, d.gap);
        // the same start with a hidden width of 5, and a small start with that width
        let wide = worked(Setup { h: 5, ..NARROW });
        assert!(reads(wide.flow.last().unwrap().gap, 2, "3.55"));
        let small = worked(OTHER_HALF);
        assert!(reads(small.flow.last().unwrap().gap, 4, "0.0010"));
        // from the third directions of the same size the narrow middle does not fit
        let third = worked(Setup { seed: 3, ..NARROW });
        assert!(third.descent.samples.iter().all(|x| x.loss > 2.0) && third.flow.samples.iter().all(|x| x.loss > 2.0));
    }

    /// The count of entries for “how many entries are enough” (about four seconds).
    #[test]
    #[ignore]
    fn how_many_entries_are_enough() {
        let mut s = run(8);
        let p = s.problem.clone();
        s.enough.finish(&p);
        let mean = |k: usize| s.enough.mean(k - 1).unwrap();
        assert!(p.free() == 9 && Enough::counts(&p) == 24);
        assert!((15..=24).all(|k| mean(k)[0] < 0.1) && mean(14)[0] >= 0.1, "{:?}", (10..=24).map(|k| mean(k)[0]).collect::<Vec<_>>());
        assert!((18..=24).all(|k| mean(k)[2] < 1e-5) && mean(17)[2] >= 1e-5);
        assert!((1..=23).all(|k| (0.84..1.24).contains(&mean(k)[1])) && mean(24)[1] < 0.84, "{:?}", (1..=24).map(|k| mean(k)[1]).collect::<Vec<_>>());
        assert!((9..=17).all(|k| mean(k)[0] < mean(k)[2]) && mean(8)[0] >= mean(8)[2]);
        let worst = s.enough.errors[12].iter().map(|e| e.unwrap()[0]).fold(0.0, f64::max);
        assert!(reads(worst, 2, "0.87"), "{worst}");
    }

    /// Of `TRIALS_COUNTED` random patterns with `k` entries of the truth seen, in how many
    /// the flow from the start (every entry of it multiplied by `scale`) ends with an
    /// error in the gaps under 0.01, followed to t = 150 or a loss 10⁻¹⁰ of its start.
    fn found(p: &Problem, k: usize, scale: f64) -> usize {
        (0..TRIALS_COUNTED)
            .filter(|&j| {
                let task = Masked::new(p.truth.clone(), &Enough::pattern_of(p, k, j));
                let mut e = Toward::new(&task, p.w1.scaled(scale), p.w2.scaled(scale), 150.0, 1e-10, COARSE);
                let end = loop {
                    if let Some(end) = e.advance(&task, 10_000) {
                        break end;
                    }
                };
                task.gap_error(&end.p, &p.truth).0 < 0.01
            })
            .count()
    }
    const TRIALS_COUNTED: usize = 40;

    #[test]
    #[ignore = "a few seconds: 160 flows"]
    fn a_small_start_finds_the_lowest_rank_more_often_with_more_seen_and_a_smaller_start() {
        let s = run(8);
        let p = &s.problem;
        assert!(p.setup.begin == Begin::Random && p.setup.alpha == 1e-3 && (p.setup.m, p.setup.n) == (5, 5));
        let counts = [found(p, 13, 1.0), found(p, 13, 1e-3), found(p, 19, 1.0), found(p, 19, 1e-3)];
        assert_eq!(counts, [7, 20, 34, 37]);
        assert!(TRIALS[8].caption.contains("with 13 entries seen, 7 times from this start and 20 times from one a thousand times smaller; with 19 seen, 34 and 37 times") && TRIALS[8].caption.contains("(40 random patterns, followed to $t = 150$)"));
    }

    #[test]
    fn a_large_start_with_product_zero_leaves_the_gaps_near_zero_in_the_cases_here() {
        // (what the opening words say of the cases tried: the experiments' matrices)
        for setup in [ONE_GAP, HALF, OTHER_HALF, RANK_TWO] {
            let s = worked(Setup { begin: Begin::Zero, alpha: 3.0, ..setup });
            let p = &s.problem;
            let end = &s.flow.last().unwrap().p;
            let most = p.gaps.iter().map(|&(i, j)| end.get(i, j).abs()).fold(0.0, f64::max);
            let truth = p.gaps.iter().map(|&(i, j)| p.truth.get(i, j).abs()).fold(0.0, f64::max);
            assert!(most < 0.08 && truth > 0.6 && s.flow.last().unwrap().loss < 1e-6 * p.start_loss(), "{most} {truth}");
        }
    }

    #[test]
    fn the_start_with_product_zero_is_the_same_for_every_seed_when_h_is_at_least_m() {
        // two such starts differ by a turn of the hidden layer, which the product does not see
        for setup in [ONE_GAP, Setup { h: 4, ..ONE_GAP }, Setup { m: 3, n: 4, h: 5, begin: Begin::Zero, seen: pattern(3, 4, 5, 2), ..HALF }] {
            let (a, b) = (Problem::of(setup), Problem::of(Setup { seed: 7, ..setup }));
            assert!(a.w1 != b.w1);
            for t in [0.5, 3.0, 12.0] {
                let (x1, x2, _, _) = a.task.flow_for(&a.w1, &a.w2, t, 1_000_000);
                let (y1, y2, _, _) = b.task.flow_for(&b.w1, &b.w2, t, 1_000_000);
                let (x, y) = (x1.times(&x2), y1.times(&y2));
                assert!(x.plus(&y, -1.0).square().sqrt() < 1e-7 * (1.0 + x.square().sqrt()), "{t}");
            }
        }
    }

    #[test]
    fn the_flow_keeps_the_imbalance_and_descent_does_not() {
        for k in [0, 1, 3] {
            let s = run(k);
            let d0 = s.problem.d0.square().sqrt();
            assert!(s.flow.samples.iter().all(|x| x.kept < 1e-8 * (1.0 + d0)), "{k}");
            assert!(s.descent.last().unwrap().kept > 1e-6, "{k}");
        }
    }

    #[test]
    fn the_least_sum_worker_is_the_closed_form_and_proves_itself() {
        for (a, b, c) in [(1.0, 2.0, -1.0), (2.0, 1.0, 1.5), (1.0, 2.0, 2.0), (0.0, 1.0, 1.0)] {
            let s = worked(Setup { entries: Some(two_by_two(a, b, c, 0.5)), ..ONE_GAP });
            let w = s.least.work.as_ref().unwrap();
            assert!(w.done() && (w.fill.get(1, 1) - matfill::least_sum_2x2(a, b, c)).abs() < 1e-4, "{a} {b} {c}");
            assert!(s.problem.two.unwrap().least == matfill::least_sum_2x2(a, b, c));
        }
    }

    #[test]
    fn the_dials_coarser_steps_move_no_end_shown() {
        let p = Problem::of(ONE_GAP);
        let (a, b) = ONE_GAP.start(1e-3);
        let end = |share: f64| {
            let mut t = Toward::new(&p.task, a.clone(), b.clone(), END_MOST, FITTED, share);
            loop {
                if let Some(e) = t.advance(&p.task, 1000) {
                    return e;
                }
            }
        };
        let (coarse, fine) = (end(COARSE), end(0.02));
        assert!((coarse.p.get(1, 1) - fine.p.get(1, 1)).abs() < 1e-4 && (coarse.fit.unwrap() - fine.fit.unwrap()).abs() < 1e-3);
        // and the run's own flow ends where the dial's does
        let s = run(0);
        assert!((gap_end(&s.flow, &s.problem) - fine.p.get(1, 1)).abs() < 1e-4);
    }

    #[test]
    fn a_link_leads_back_to_its_state() {
        for k in 0..TRIALS.len() {
            let mut a = ProdFill::create();
            a.set_up(k);
            a.setup.eta = 0.07;
            a.looking.show = Show { numbers: false, colour: 0.4, ladder_on: false, ..Show::FULL };
            if k == 2 {
                a.setup.entries = Some(two_by_two(0.5, -1.25, 3.0, 0.0));
            }
            a.refresh();
            a.clock.film.pause();
            a.clock.seek(1.25);
            let link = a.link().unwrap();
            assert!(link.chars().all(|c| c.is_ascii_alphanumeric() || "-._,=&".contains(c)), "{link}");
            let mut b = ProdFill::create();
            b.open_link(&link);
            assert_eq!((a.setup, a.looking), (b.setup, b.looking), "{k}: {link}");
            assert!((b.clock.now() - 1.25).abs() < 1e-9 && !b.clock.film.playing, "{k}");
        }
        // as it opens, no link; nonsense changes nothing it cannot read
        assert!(ProdFill::create().link().is_none());
        let mut c = ProdFill::create();
        c.open_link("m=99&n=x&E=a,b&e=-3&a=NaN&l=nothing&at=-5&S=zz&v=abc");
        assert!(c.setup.m == MOST && c.setup.n == 2 && c.setup.eta == ETA_RANGE[0] && c.setup.alpha == 1e-3);
    }

    #[test]
    fn degenerate_settings_are_finite_and_end() {
        let cases = [
            Setup { seen: 0, ..ONE_GAP },
            Setup { seen: all_seen(2, 2), ..ONE_GAP },
            Setup { entries: Some(two_by_two(0.0, 1.0, 2.0, 5.0)), ..ONE_GAP },
            Setup { entries: Some([0.0; CELLS]), ..ONE_GAP },
            Setup { alpha: ALPHA_RANGE[1], eta: 1.0, begin: Begin::Random, ..ONE_GAP },
            Setup { alpha: ALPHA_RANGE[0], eta: ETA_RANGE[0], ..ONE_GAP },
            Setup { m: 6, n: 6, rank: 3, h: 8, seen: pattern(6, 6, 30, 3), ..HALF },
            Setup { m: 6, n: 2, h: 1, begin: Begin::Zero, alpha: 3.0, seen: pattern(6, 2, 3, 1), ..HALF },
            Setup { m: 3, n: 5, h: 2, begin: Begin::Zero, seen: pattern(3, 5, 14, 1), ..HALF },
        ];
        for (i, c) in cases.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let mut s = ProdFill::create();
            s.setup = *c;
            s.refresh();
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
                    assert!(x.t.is_finite() && x.loss.is_finite() && x.p.finite(), "{i}");
                }
            }
            let _ = (s.ending_words(), s.loss_words(), s.fills_words(), s.kept_words(), s.dial_words(), s.enough_words(), s.state_link());
            assert!(t0.elapsed().as_secs_f64() < 3.0, "{i}: {}", t0.elapsed().as_secs_f64());
        }
    }

    #[test]
    fn a_bare_picture_leaves_the_runs_and_their_points() {
        let b = Show::BARE;
        // the runs' lines, dots and strips, and the cells coloured by them
        assert!(b.flow && b.descent && b.colour() > 0.0);
        // and nothing else: no numbers, truth, ladder, levels, names, scales or key
        assert!(!b.numbers && !b.truth && b.ladder() == 0.0 && !b.levels && !b.labels && !b.scale && !b.key);
        let f = Show::FULL;
        assert!(f.numbers && f.truth && f.ladder() > 0.0 && f.levels && f.labels && f.scale && f.key);
        assert_eq!(Show::FULL.with_bits(b.bits()), Show { colour: 1.0, ladder: 1.0, ..b });
    }

    #[test]
    fn the_layout_fits_every_canvas() {
        for rows in [2, 6] {
            for (w, h, inset) in [(1080.0, 1000.0, 0.0), (1600.0, 1000.0, 0.0), (390.0, 760.0, 40.0), (700.0, 500.0, 0.0), (300.0, 420.0, 0.0), (240.0, 180.0, 0.0), (150.0, 120.0, 0.0)] {
                let lay = Layout::of(Vec2::new(w, h), inset, rows);
                for r in [lay.grid, lay.gaps, lay.lens].iter().chain(&lay.film).chain(&lay.tabs) {
                    assert!(r.0.is_finite() && r.1.is_finite() && r.1.x >= r.0.x && r.1.y >= r.0.y, "{w}x{h}");
                }
                if !lay.compact {
                    for r in [lay.grid, lay.gaps, lay.lens] {
                        assert!(r.0.x >= 0.0 && r.1.x <= w + 0.5 && r.0.y >= inset && r.1.y <= h + 0.5, "{w}x{h}: {r:?}");
                    }
                    // the lens beside the left column or under it, and the gaps' chart under the matrix
                    assert!(lay.lens.0.x >= lay.gaps.1.x || lay.lens.0.y >= lay.gaps.1.y, "{w}x{h}");
                    assert!(lay.gaps.0.y >= lay.grid.1.y, "{w}x{h}");
                }
            }
        }
    }

    #[test]
    fn work_in_slices_is_the_same_as_all_at_once() {
        let mut a = ProdFill::create();
        a.set_up(0);
        let mut frames = 0;
        while !(a.descent.done() && a.flow.done()) && frames < 100_000 {
            let tiny = crate::clock::Budget::new(0.0);
            a.descent.work(&a.problem, &tiny);
            a.flow.work(&a.problem, &tiny);
            frames += 1;
        }
        let b = run(0);
        assert!(frames > 10);
        for (x, y) in [(&a.descent, &b.descent), (&a.flow, &b.flow)] {
            assert_eq!(x.samples.len(), y.samples.len());
            let (p, q) = (x.last().unwrap(), y.last().unwrap());
            assert!(p.t == q.t && p.p == q.p);
        }
    }

    #[test]
    fn the_film_waits_for_the_work_and_comes_to_rest() {
        let mut s = ProdFill::create();
        s.set_up(0);
        let mut t = 0.0;
        for _ in 0..4000 {
            s.advance(1.0 / 60.0, 1.0 / 60.0);
            assert!(s.clock.now() <= s.ready() + 1e-9);
            t += 1.0 / 60.0;
            if !s.clock.film.playing && !s.computing() {
                break;
            }
        }
        assert!(!s.clock.film.playing && !s.computing() && (s.clock.now() - s.problem.end).abs() < 1e-6 && t >= FILM_SECONDS - 0.1, "{t}");
    }
}
