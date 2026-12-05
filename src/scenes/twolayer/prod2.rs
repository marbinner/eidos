//! Two layers in the plane: y = W₁W₂x with x and y points of the plane, W₂ (h × 2)
//! acting first and W₁ (2 × h) second, fitted to a target map A of the plane. With
//! inputs of unit covariance the loss is ½‖W₁W₂ − A‖², the squared distance between the
//! map learned, P = W₁W₂, and the target, entry by entry (`product::Task::whitened`).
//!
//! Left, the plane: the circle of inputs, and what A and P do to it (ellipses), with
//! where A's input directions v₁ and v₂ are sent; the target's half-axes and v₁ are
//! handles. Right, one lens at a time over the shared time axis t = kη: the strengths
//! uₖᵀPvₖ of the target's two modes and the product's singular values; the two layers'
//! singular values and how far their directions are from each other's and the target's;
//! each mode as a pair of numbers; the loss with the levels where learning can pause;
//! the sharpness against 2/η; the imbalance W₁ᵀW₁ − W₂W₂ᵀ. Gradient descent (a step of
//! length η) and gradient flow (its limit as η shrinks) run side by side from the same
//! start, the flow dashed; a film plays both.
//!
//! The arithmetic is `crate::math::product`'s. What this file adds: the reference run
//! of a start's growing part (`growing_part`, `grown`), exact for a balanced start lined
//! up with the target's input and output directions and measured against the others.

use super::*;
use crate::math::product::{aligned, imbalance, plateaus, strengths, Mat, Pair, Svd, Task};
use crate::scenes::linalg::bench;
use crate::scenes::stats::plot::{self, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use glam::DVec2;

pub const DEF: SceneDef = SceneDef {
    id: "prod2",
    title: "Two layers in the plane: $2 \\times 2$ matrices",
    group: GROUP,
    blurb: "Two matrices multiplied and fitted to a map of the plane: its directions are learned one after the other, the larger first, while the two layers pull each other into line.",
    make: |_| Box::new(Prod2::create()),
};

// ----- the problem: the target, the start, the step --------------------------------------

/// The target's singular values: the first from `S1_LEAST` to `S_MOST`, the second from 0
/// to the first.
const S_MOST: f64 = 3.0;
const S1_LEAST: f64 = 0.2;
/// The step's range.
const ETA_LEAST: f64 = 0.01;
const ETA_MOST: f64 = 1.2;
/// The start's size (the spread of its entries) and the balance of its two layers (W₁'s
/// entries are this many times the size, W₂'s the size over it).
const SIZE_LEAST: f64 = 1e-3;
const SIZE_MOST: f64 = 2.0;
const RATIO_MOST: f64 = 4.0;

/// The target map A = U diag(s₁, s₂) Vᵀ, given by its modes: v₁ at the angle `turn_in`
/// (degrees) and v₂ a quarter turn on from it; u₁ at `turn_out` and u₂ a quarter turn on
/// from it, or a quarter turn back with `flip` (A then turns the plane over: det A < 0).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Target {
    s: [f64; 2],
    turn_in: f64,
    turn_out: f64,
    flip: bool,
}

/// An angle in degrees, in (−180, 180].
fn wrap(a: f64) -> f64 {
    if !a.is_finite() {
        return 0.0;
    }
    let t = a.rem_euclid(360.0);
    if t > 180.0 {
        t - 360.0
    } else {
        t
    }
}

fn at_angle(degrees: f64) -> DVec2 {
    let a = degrees.to_radians();
    DVec2::new(a.cos(), a.sin())
}

fn angle_of(p: DVec2) -> f64 {
    p.y.atan2(p.x).to_degrees()
}

impl Target {
    /// Within its ranges, and numbers where it was given none.
    fn tidy(self) -> Target {
        let s1 = if self.s[0].is_finite() { self.s[0].max(S1_LEAST).min(S_MOST) } else { 2.0 };
        let s2 = if self.s[1].is_finite() { self.s[1].max(0.0).min(s1) } else { 0.0 };
        Target { s: [s1, s2], turn_in: wrap(self.turn_in), turn_out: wrap(self.turn_out), flip: self.flip }
    }

    fn v(&self) -> [DVec2; 2] {
        let v1 = at_angle(self.turn_in);
        [v1, v1.perp()]
    }

    fn u(&self) -> [DVec2; 2] {
        let u1 = at_angle(self.turn_out);
        [u1, if self.flip { -u1.perp() } else { u1.perp() }]
    }

    /// Its modes, as the library takes them (the columns of U and V, the values).
    fn modes(&self) -> Svd {
        let (u, v) = (self.u(), self.v());
        Svd { u: Mat::from_fn(2, 2, |i, j| u[j][i]), s: self.s.to_vec(), v: Mat::from_fn(2, 2, |i, j| v[j][i]) }
    }

    fn matrix(&self) -> Mat {
        self.modes().truncated(2)
    }

}

/// What the start is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Independent normal entries, from a seed: out of line with the target.
    OutOfLine,
    /// Lined up with the target (`product::aligned`): each mode through a hidden unit of
    /// its own, with W₁'s part the size times the balance and W₂'s the size over it.
    LinedUp,
    /// Lined up, but with the second mode's part in W₂ turned round, and a little out of
    /// line (a tenth of the size, from the seed): a map that turns the plane over where
    /// the target does not (or the other way round).
    WrongSide,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::OutOfLine, Kind::LinedUp, Kind::WrongSide];
    const NAMES: [&'static str; 3] = ["out", "lined", "wrong"];

    fn index(self) -> usize {
        Kind::ALL.iter().position(|k| *k == self).unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Start {
    kind: Kind,
    size: f64,
    ratio: f64,
    seed: u64,
}

/// Everything that defines a run: the target, the start, the hidden width and the step.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    target: Target,
    start: Start,
    hidden: usize,
    eta: f64,
}

impl Setting {
    fn tidy(self) -> Setting {
        let keep = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        let start = Start {
            kind: self.start.kind,
            size: keep(self.start.size, SIZE_LEAST, SIZE_MOST, 0.01),
            ratio: keep(self.start.ratio, 1.0 / RATIO_MOST, RATIO_MOST, 1.0),
            seed: self.start.seed % 1000,
        };
        Setting { target: self.target.tidy(), start, hidden: self.hidden.clamp(1, 3), eta: keep(self.eta, ETA_LEAST, ETA_MOST, 0.1) }
    }

    fn task(&self) -> Task {
        Task::whitened(&self.target.matrix())
    }

    /// The start: W₁ (2 × h) and W₂ (h × 2).
    fn weights(&self) -> (Mat, Mat) {
        let (h, st) = (self.hidden, self.start);
        let modes = self.target.modes();
        let (outer, inner) = (st.size * st.ratio, st.size / st.ratio);
        let mut rng = Rng::new(st.seed);
        match st.kind {
            Kind::OutOfLine => {
                let w1 = Mat::random(2, h, outer, &mut rng);
                (w1, Mat::random(h, 2, inner, &mut rng))
            }
            Kind::LinedUp => aligned(&modes, &[outer, outer], &[inner, inner], h),
            Kind::WrongSide => {
                let (a, b) = aligned(&modes, &[outer, outer], &[inner, -inner], h);
                let (da, db) = (Mat::random(2, h, 0.1 * outer, &mut rng), Mat::random(h, 2, 0.1 * inner, &mut rng));
                (a.plus(&da, 1.0), b.plus(&db, 1.0))
            }
        }
    }

    /// For a start lined up with the target, each mode's pair of numbers (its part in W₁,
    /// its part in W₂): the two weights of the scene with two numbers, with the slope sₖ.
    fn pairs(&self) -> Option<[[f64; 2]; 2]> {
        let st = self.start;
        let (outer, inner) = (st.size * st.ratio, st.size / st.ratio);
        // (a mode that no hidden unit carries has nothing in either layer)
        let second = if self.hidden >= 2 { [outer, inner] } else { [0.0, 0.0] };
        (st.kind == Kind::LinedUp).then_some([[outer, inner], second])
    }
}

// ----- the start's growing part -----------------------------------------------------------

/// The part of a start that grows from near zero. Near the origin the flow is nearly
/// linear, Ẇ₁ ≈ AW₂ᵀ and Ẇ₂ ≈ W₁ᵀA, and what grows along mode k (at the rate sₖ) is the
/// hidden pattern gₖ = ½(W₁ᵀuₖ + W₂vₖ), carried by W₁ as uₖgₖᵀ and by W₂ as gₖvₖᵀ; the rest
/// dies away. That part, W₁ = UGᵀ and W₂ = GVᵀ (G the h × 2 matrix of the gₖ), is a
/// balanced start lined up with the target's directions in and out, and from it the run
/// stays of that form: its product is UMVᵀ with M = GᵀG, which the flow moves by
/// Ṁ = SM + MS − 2M² (S = diag(s₁, s₂)) and a step of descent by
/// M ← (I + η(S − M)) M (I + η(S − M)). Returns G.
fn growing_part(w1: &Mat, w2: &Mat, modes: &Svd) -> Mat {
    Mat::from_fn(w2.rows, 2, |j, k| {
        let out: f64 = (0..2).map(|i| w1.get(i, j) * modes.u.get(i, k)).sum();
        let into: f64 = (0..2).map(|i| w2.get(j, i) * modes.v.get(i, k)).sum();
        0.5 * (out + into)
    })
}

type M2 = [[f64; 2]; 2];

fn m2_times(a: &M2, b: &M2) -> M2 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j]))
}

/// The flow's M at time t from M₀, in closed form: M⁻¹ moves linearly,
/// d(M⁻¹)/dt = 2I − SM⁻¹ − M⁻¹S, so M(t) = X(I + DX)⁻¹ with X = e^{St}M₀e^{St} and
/// D = diag((1 − e^{−2sₖt})/sₖ) (2t where sₖ = 0); this form needs no inverse of M₀, which
/// a width of 1 leaves singular.
fn grown(m0: &M2, s: [f64; 2], t: f64) -> M2 {
    let e = [(s[0] * t).exp(), (s[1] * t).exp()];
    let x: M2 = std::array::from_fn(|i| std::array::from_fn(|j| e[i] * m0[i][j] * e[j]));
    let d = s.map(|sk| if sk.abs() > 1e-12 { -(-2.0 * sk * t).exp_m1() / sk } else { 2.0 * t });
    let b: M2 = [[1.0 + d[0] * x[0][0], d[0] * x[0][1]], [d[1] * x[1][0], 1.0 + d[1] * x[1][1]]];
    let det = b[0][0] * b[1][1] - b[0][1] * b[1][0];
    if !(det.is_finite() && det.abs() > 1e-300) {
        return [[f64::NAN; 2]; 2];
    }
    let inv = [[b[1][1] / det, -b[0][1] / det], [-b[1][0] / det, b[0][0] / det]];
    m2_times(&x, &inv)
}

/// One step of descent on M (see `growing_part`).
fn grown_step(m: &M2, s: [f64; 2], eta: f64) -> M2 {
    let q: M2 = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 + eta * (s[i] - m[i][j]) } else { -eta * m[i][j] }));
    m2_times(&m2_times(&q, m), &q)
}

/// The lengths the horizon is rounded up to.
const HORIZONS: [f64; 13] = [4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0];

/// How long a run is followed: until each mode a hidden unit can carry is within 1 % of
/// its value along a pair of numbers that stands for it (the mode's own pair for a
/// lined-up start, else a balanced pair holding what the growing part holds of it,
/// |g₁|² for the first and |g₂|² less its part along g₁ for the second), and a quarter
/// as long again; at least until what is left of the slowest dies away to 1 %; rounded
/// up to a round number, from 4 to 60.
fn horizon(setting: &Setting, refs: &[[f64; 2]; 2]) -> f64 {
    let mut longest: f64 = 0.0;
    for (k, start) in refs.iter().enumerate().take(setting.hidden.min(2)) {
        let s = setting.target.s[k];
        if s <= 1e-9 {
            continue;
        }
        let pair = Pair::new(s, 1.0);
        let p0 = start[0] * start[1];
        let goal = if p0 < s { 0.99 * s } else { 1.01 * s };
        // (a start that never gets there, on the line into the saddle: the longest)
        let t = pair.time_to(*start, goal).unwrap_or(if (p0 - s).abs() <= 0.01 * s { 0.0 } else { f64::INFINITY });
        longest = longest.max(t).max(100f64.ln() / (2.0 * s));
    }
    let t = 1.25 * longest;
    HORIZONS.iter().copied().find(|h| *h >= t).unwrap_or(HORIZONS[HORIZONS.len() - 1])
}

// ----- what is measured along a run ----------------------------------------------------

/// The facts of one moment of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Facts {
    loss: f64,
    /// uₖᵀPvₖ: how much of each of the target's modes the product holds.
    strength: [f64; 2],
    /// The product's singular values, and the two layers' (W₁'s, W₂'s; a second that a
    /// width of 1 does not have is 0).
    sv: [f64; 2],
    outer: [f64; 2],
    inner: [f64; 2],
    /// In degrees, from 0 to 90 (NaN where the directions are not settled, two singular
    /// values being equal): between the input direction W₂ reads most (its first right
    /// singular direction) and v₁; between the hidden direction W₂ writes along most and
    /// the one W₁ reads most; between the output direction W₁ writes along most and u₁.
    angle: [f64; 3],
    /// The imbalance W₁ᵀW₁ − W₂W₂ᵀ, entry by entry along and above its diagonal (h(h + 1)/2
    /// of them: D₁₁, D₁₂, D₂₂ for a width of 2).
    kept: [f64; 6],
    /// The sharpness: the largest curvature of the loss.
    sharp: f64,
    /// Each mode as a pair of numbers: (|W₁ᵀuₖ|, ±|W₂vₖ|), the sign the strength's.
    pair: [[f64; 2]; 2],
    /// The product, row by row; its determinant; where it sends v₁ and v₂.
    map: [f64; 4],
    det: f64,
    sends: [DVec2; 2],
}

/// The angle between two lines (the directions of two vectors, either way along them),
/// in degrees from 0 to 90.
fn angle_between(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let (na, nb) = (a.iter().map(|x| x * x).sum::<f64>().sqrt(), b.iter().map(|x| x * x).sum::<f64>().sqrt());
    if !(na > 0.0 && nb > 0.0) {
        return f64::NAN;
    }
    (dot.abs() / (na * nb)).min(1.0).acos().to_degrees()
}

/// Whether a layer's first singular direction is settled: its two largest singular
/// values not equal (to a thousandth). With one singular value, it is.
fn settled(s: &[f64]) -> bool {
    match s {
        [a] => *a > 0.0,
        [a, b, ..] => *a > 0.0 && a - b > 1e-3 * a,
        [] => false,
    }
}

fn facts_of(task: &Task, modes: &Svd, w1: &Mat, w2: &Mat, warm: &mut Option<(Mat, Mat)>) -> Facts {
    let p = w1.times(w2);
    let strength = strengths(&p, modes);
    let sv = p.singular_values();
    let (d1, d2) = (w1.svd(), w2.svd());
    let two = |s: &[f64]| [s.first().copied().unwrap_or(0.0), s.get(1).copied().unwrap_or(0.0)];
    let angle = [
        if settled(&d2.s) { angle_between(&d2.v.column(0), &modes.v.column(0)) } else { f64::NAN },
        if settled(&d2.s) && settled(&d1.s) { angle_between(&d2.u.column(0), &d1.v.column(0)) } else { f64::NAN },
        if settled(&d1.s) { angle_between(&d1.u.column(0), &modes.u.column(0)) } else { f64::NAN },
    ];
    let d = imbalance(w1, w2);
    let mut kept = [0.0; 6];
    let mut n = 0;
    for i in 0..d.rows {
        for j in i..d.cols {
            if n < 6 {
                kept[n] = d.get(i, j);
                n += 1;
            }
        }
    }
    let c = task.sharpness(w1, w2, warm.as_ref().map(|(a, b)| (a, b)), 400);
    *warm = Some((c.d1, c.d2));
    let pair = std::array::from_fn(|k| {
        let out = (0..w1.cols).map(|j| (0..2).map(|i| w1.get(i, j) * modes.u.get(i, k)).sum::<f64>().powi(2)).sum::<f64>().sqrt();
        let into = (0..w2.rows).map(|j| (0..2).map(|i| w2.get(j, i) * modes.v.get(i, k)).sum::<f64>().powi(2)).sum::<f64>().sqrt();
        [out, if strength[k] < 0.0 { -into } else { into }]
    });
    let map = [p.get(0, 0), p.get(0, 1), p.get(1, 0), p.get(1, 1)];
    let sends = std::array::from_fn(|k| {
        let (x, y) = (modes.v.get(0, k), modes.v.get(1, k));
        DVec2::new(map[0] * x + map[1] * y, map[2] * x + map[3] * y)
    });
    Facts {
        loss: task.loss_of(&p),
        strength: [strength[0], strength[1]],
        sv: two(&sv),
        outer: two(&d1.s),
        inner: two(&d2.s),
        angle,
        kept,
        sharp: c.value,
        pair,
        map,
        det: map[0] * map[3] - map[1] * map[2],
        sends,
    }
}

// ----- the two runs ----------------------------------------------------------------------

/// A run of gradient descent or of gradient flow from the start to the horizon: the
/// weights at each record (descent's at every step, the flow's every so many steps'
/// time), and the facts of as many of them as have been worked out.
#[derive(Clone, Debug)]
struct Run {
    /// The time between records.
    every: f64,
    weights: Vec<(Mat, Mat)>,
    facts: Vec<Facts>,
    /// How many records the run is to have, the last at the horizon.
    goal: usize,
    /// The record at which the weights stopped being numbers, or grew past all bounds.
    thrown: Option<usize>,
    /// The direction of the sharpness at the last record worked out.
    warm: Option<(Mat, Mat)>,
}

/// Weights larger than this have been thrown off.
const FAR: f64 = 1e6;

/// The flow's records are at most this far apart in time.
const FLOW_APART: f64 = 0.05;

impl Run {
    fn new(start: (Mat, Mat), every: f64, goal: usize) -> Run {
        Run { every, weights: vec![start], facts: Vec::new(), goal: goal.max(1), thrown: None, warm: None }
    }

    /// All its weights are there.
    fn made(&self) -> bool {
        self.weights.len() >= self.goal || self.thrown.is_some()
    }

    /// And all their facts.
    fn complete(&self) -> bool {
        self.made() && self.facts.len() >= self.weights.len()
    }

    /// The time up to which its facts are known (the horizon once it is complete).
    fn reached(&self, horizon: f64) -> f64 {
        if self.complete() {
            horizon
        } else {
            self.facts.len().saturating_sub(1) as f64 * self.every
        }
    }

    /// One more record: kept if its weights are numbers within bounds.
    fn push(&mut self, next: (Mat, Mat)) {
        let fine = next.0.finite() && next.1.finite() && next.0.at.iter().chain(&next.1.at).all(|v| v.abs() < FAR);
        if fine {
            self.weights.push(next);
        } else {
            self.thrown = Some(self.weights.len());
        }
    }

    /// The facts of the records not yet worked out, until the allowance is spent.
    fn work_facts(&mut self, task: &Task, modes: &Svd, budget: &crate::clock::Budget) {
        while self.facts.len() < self.weights.len() {
            let (w1, w2) = &self.weights[self.facts.len()];
            let f = facts_of(task, modes, w1, w2, &mut self.warm);
            self.facts.push(f);
            if budget.spent() {
                break;
            }
        }
    }

    fn last(&self) -> Facts {
        self.facts.last().copied().unwrap_or_default()
    }

    /// A series of its facts.
    fn series(&self, of: impl Fn(&Facts) -> f64) -> Vec<f64> {
        self.facts.iter().map(of).collect()
    }

    /// The facts at a place `x` (in records, a fraction of the way to the next), every
    /// number on the straight line between the two records: for drawing, so that what
    /// is drawn moves smoothly between records. Nothing before the first is known.
    fn at(&self, x: f64) -> Option<Facts> {
        let n = self.facts.len();
        if n == 0 {
            return None;
        }
        let x = if x.is_finite() { x.max(0.0).min((n - 1) as f64) } else { 0.0 };
        let i = (x.floor() as usize).min(n - 1);
        Some(self.facts[i].towards(&self.facts[(i + 1).min(n - 1)], x - i as f64))
    }

    /// The record at or before place `x`: for the numbers a visitor reads.
    fn record(&self, x: f64) -> Option<Facts> {
        let n = self.facts.len();
        let x = if x.is_finite() { x.max(0.0) } else { 0.0 };
        (n > 0).then(|| self.facts[((x + 1e-9).floor() as usize).min(n - 1)])
    }
}

impl Facts {
    /// The facts a share `t` of the way from these to `b`, each number on the straight
    /// line between.
    fn towards(&self, b: &Facts, t: f64) -> Facts {
        let m = |p: f64, q: f64| p + (q - p) * t;
        let each = |p: &[f64], q: &[f64], out: &mut [f64]| {
            for ((o, x), y) in out.iter_mut().zip(p).zip(q) {
                *o = m(*x, *y);
            }
        };
        let mut out = *self;
        out.loss = m(self.loss, b.loss);
        each(&self.strength, &b.strength, &mut out.strength);
        each(&self.sv, &b.sv, &mut out.sv);
        each(&self.outer, &b.outer, &mut out.outer);
        each(&self.inner, &b.inner, &mut out.inner);
        each(&self.angle, &b.angle, &mut out.angle);
        each(&self.kept, &b.kept, &mut out.kept);
        out.sharp = m(self.sharp, b.sharp);
        for k in 0..2 {
            each(&self.pair[k], &b.pair[k], &mut out.pair[k]);
            out.sends[k] = self.sends[k].lerp(b.sends[k], t);
        }
        each(&self.map, &b.map, &mut out.map);
        out.det = m(self.det, b.det);
        out
    }
}

/// The steps tried for the total change of the imbalance under descent, spaced evenly on
/// a logarithmic scale from 0.01 to 1.
const SWEEP: [f64; 9] = [0.01, 0.0178, 0.0316, 0.0562, 0.1, 0.178, 0.316, 0.562, 1.0];

/// Both runs from one setting, and what goes with them, worked out a slice at a time.
struct Work {
    /// Which work this is (each is a new one).
    id: u64,
    setting: Setting,
    task: Task,
    modes: Svd,
    /// The start, and how long the runs are followed.
    start: (Mat, Mat),
    horizon: f64,
    descent: Run,
    flow: Run,
    /// What each mode is compared with: for a lined-up start its own pair of numbers
    /// (exactly what it does), otherwise the run of the start's growing part
    /// (`growing_part`): M₀ = GᵀG, and its diagonal along each run.
    lined: bool,
    /// Whether that reference says anything: for a lined-up start, or a small one (its
    /// map under a twentieth of the target's first singular value), whose growing part
    /// is what matters.
    reference: bool,
    m0: M2,
    ref_descent: [Vec<f64>; 2],
    ref_flow: [Vec<f64>; 2],
    /// For each step of `SWEEP`: the size of the total change of the imbalance over a
    /// run of descent to the horizon (NaN where it is thrown off).
    sweep: Vec<f64>,
    /// Where on the way the flow's sharpness is least, and how low (see `flow_dip`):
    /// worked out once, when the flow is complete.
    dip: Option<Option<(f64, f64)>>,
    /// The curvatures at the saddle that holds the first mode exactly and none of the
    /// second (for a width of 2 or more), largest first.
    saddle: Vec<f64>,
}

impl Work {
    fn new(setting: Setting) -> Work {
        let setting = setting.tidy();
        let task = setting.task();
        let modes = setting.target.modes();
        let start = setting.weights();
        let g = growing_part(&start.0, &start.1, &modes);
        let gtg = g.t().times(&g);
        let m0: M2 = [[gtg.get(0, 0), gtg.get(0, 1)], [gtg.get(1, 0), gtg.get(1, 1)]];
        let pairs = setting.pairs();
        // (the balanced pairs that stand for an out-of-line start, for the horizon: what
        // the growing part holds of the first mode, and of the second the part at right
        // angles to the first's, or the least it holds of any direction where the two
        // values are near each other)
        let second = if m0[0][0] > 0.0 { (m0[0][0] * m0[1][1] - m0[0][1] * m0[1][0]) / m0[0][0] } else { m0[1][1] };
        let least = 0.5 * (m0[0][0] + m0[1][1]) - (0.25 * (m0[0][0] - m0[1][1]).powi(2) + m0[0][1].powi(2)).sqrt();
        let p2 = if (setting.target.s[0] - setting.target.s[1]).abs() < 0.1 * setting.target.s[0] { second.min(least) } else { second };
        let stand = [m0[0][0].max(0.0).sqrt(), p2.max(0.0).sqrt()];
        let refs = pairs.unwrap_or([[stand[0], stand[0]], [stand[1], stand[1]]]);
        let horizon = horizon(&setting, &refs);
        let eta = setting.eta;
        let steps = (horizon / eta).ceil().max(1.0) as usize;
        let horizon = steps as f64 * eta;
        let every = steps.div_ceil(1500).max(1);
        // (the flow's records: as often as descent's steps where those are short, and never
        // more than `FLOW_APART` apart: a long step must not thin out a curve that does not
        // depend on it)
        let flow_n = (steps / every).max((horizon / FLOW_APART).ceil() as usize).max(1);
        let apart = horizon / flow_n as f64;
        let flow_records = flow_n + 1;
        let s = setting.target.s;
        let mut ref_descent = [Vec::with_capacity(steps + 1), Vec::with_capacity(steps + 1)];
        let mut ref_flow = [Vec::with_capacity(flow_records), Vec::with_capacity(flow_records)];
        if let Some(pairs) = pairs {
            for k in 0..2 {
                let pair = Pair::new(s[k], 1.0);
                let mut w = pairs[k];
                for _ in 0..=steps {
                    ref_descent[k].push(w[0] * w[1]);
                    w = pair.step(w, eta);
                }
                for j in 0..flow_records {
                    let x = pair.flow(pairs[k], j as f64 * apart);
                    ref_flow[k].push(x[0] * x[1]);
                }
            }
        } else {
            let mut m = m0;
            for _ in 0..=steps {
                ref_descent[0].push(m[0][0]);
                ref_descent[1].push(m[1][1]);
                m = grown_step(&m, s, eta);
            }
            for j in 0..flow_records {
                let m = grown(&m0, s, j as f64 * apart);
                ref_flow[0].push(m[0][0]);
                ref_flow[1].push(m[1][1]);
            }
        }
        let reference = pairs.is_some() || start.0.times(&start.1).singular_values()[0] < 0.05 * s[0];
        let saddle = if setting.hidden >= 2 {
            let root = s[0].sqrt();
            let (w1, w2) = aligned(&modes, &[root], &[root], setting.hidden);
            task.curvatures(&w1, &w2)
        } else {
            Vec::new()
        };
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Work {
            id: MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            setting,
            descent: Run::new(start.clone(), eta, steps + 1),
            flow: Run::new(start.clone(), apart, flow_records),
            task,
            modes,
            start,
            horizon,
            lined: pairs.is_some(),
            reference,
            m0,
            ref_descent,
            ref_flow,
            sweep: Vec::new(),
            saddle,
            dip: None,
        }
    }

    fn done(&self) -> bool {
        self.descent.complete() && self.flow.complete() && self.sweep.len() >= SWEEP.len()
    }

    /// The time up to which both runs and their facts are known.
    fn reached(&self) -> f64 {
        self.descent.reached(self.horizon).min(self.flow.reached(self.horizon))
    }

    /// Go on with the work until it is done or the allowance is spent: the runs first,
    /// a stretch of each in turn, with their facts; then the sweep.
    fn advance(&mut self, budget: &crate::clock::Budget) {
        while !(self.descent.complete() && self.flow.complete()) {
            // descent, a hundred steps at a time
            for _ in 0..100 {
                if self.descent.made() {
                    break;
                }
                let Some((w1, w2)) = self.descent.weights.last() else { break };
                let next = self.task.step(w1, w2, self.setting.eta);
                self.descent.push(next);
            }
            // the flow, a few records at a time (each worth `every` steps of descent)
            for _ in 0..4 {
                if self.flow.made() {
                    break;
                }
                let Some((w1, w2)) = self.flow.weights.last() else { break };
                let (a, b, _) = self.task.flow_for(w1, w2, self.flow.every, 1_000_000);
                self.flow.push((a, b));
            }
            self.descent.work_facts(&self.task, &self.modes, budget);
            self.flow.work_facts(&self.task, &self.modes, budget);
            if budget.spent() {
                return;
            }
        }
        if self.dip.is_none() {
            self.dip = Some(self.flow_dip());
        }
        while self.sweep.len() < SWEEP.len() {
            let eta = SWEEP[self.sweep.len()];
            self.sweep.push(self.change_of_imbalance(eta));
            if budget.spent() {
                return;
            }
        }
    }

    /// The time at which the flow's sharpness is least, and how low it is there: the least
    /// of its records, then a search on the flow itself between the records either side
    /// (they are up to `FLOW_APART` apart, and the least is often at a corner, where two
    /// curvatures cross), with the sharpness from the whole Hessian. At the first or the
    /// last record it is that record's. None if no record's sharpness is a number.
    fn flow_dip(&self) -> Option<(f64, f64)> {
        let sharp = self.flow.series(|q| q.sharp);
        let (i, least) = sharp.iter().copied().enumerate().filter(|(_, v)| v.is_finite()).min_by(|a, b| a.1.total_cmp(&b.1))?;
        let every = self.flow.every;
        if i == 0 || i + 1 >= self.flow.weights.len() {
            return Some((i as f64 * every, least));
        }
        let (w1, w2) = &self.flow.weights[i - 1];
        let value = |x: f64| {
            let (a, b, _) = self.task.flow_for(w1, w2, x, 1_000_000);
            self.task.curvatures(&a, &b).first().copied().unwrap_or(f64::NAN)
        };
        // (a golden-section search over the two intervals round record i)
        let g = 0.5 * (5f64.sqrt() - 1.0);
        let (mut lo, mut hi) = (0.0, 2.0 * every);
        let (mut a, mut b) = (hi - g * (hi - lo), lo + g * (hi - lo));
        let (mut fa, mut fb) = (value(a), value(b));
        for _ in 0..40 {
            if fa < fb {
                (hi, b, fb) = (b, a, fa);
                a = hi - g * (hi - lo);
                fa = value(a);
            } else {
                (lo, a, fa) = (a, b, fb);
                b = lo + g * (hi - lo);
                fb = value(b);
            }
        }
        let x = 0.5 * (lo + hi);
        let found = value(x);
        Some(if found.is_finite() { ((i - 1) as f64 * every + x, found) } else { (i as f64 * every, least) })
    }

    /// The size of the total change of the imbalance over a run of descent with step
    /// `eta` to the horizon (NaN where it is thrown off).
    fn change_of_imbalance(&self, eta: f64) -> f64 {
        let (mut w1, mut w2) = self.start.clone();
        let before = imbalance(&w1, &w2);
        let n = (self.horizon / eta).round().max(1.0) as usize;
        for _ in 0..n {
            (w1, w2) = self.task.step(&w1, &w2, eta);
            if !(w1.finite() && w2.finite()) || w1.at.iter().chain(&w2.at).any(|v| v.abs() > FAR) {
                return f64::NAN;
            }
        }
        imbalance(&w1, &w2).plus(&before, -1.0).square().sqrt()
    }

    /// Everything, at once.
    #[cfg(test)]
    fn finish(&mut self) {
        while !self.done() {
            self.advance(&crate::clock::Budget::new(f64::INFINITY));
        }
    }

    /// Descent's facts at time t (on the line between the steps either side), and the
    /// flow's.
    fn descent_at(&self, t: f64) -> Option<Facts> {
        self.descent.at(t / self.setting.eta)
    }

    fn flow_at(&self, t: f64) -> Option<Facts> {
        self.flow.at(t / self.flow.every)
    }

    /// Descent's record (the step at or before t), and the flow's: for numbers.
    fn descent_record(&self, t: f64) -> Option<Facts> {
        self.descent.record(t / self.setting.eta)
    }

    fn flow_record(&self, t: f64) -> Option<Facts> {
        self.flow.record(t / self.flow.every)
    }

    /// The size of the change of the imbalance over the whole run of descent.
    fn descent_change(&self) -> f64 {
        let (a, b) = (self.descent.facts.first(), self.descent.facts.last());
        match (a, b) {
            (Some(a), Some(b)) => a.kept.iter().zip(&b.kept).enumerate().map(|(i, (x, y))| (y - x).powi(2) * if off_diagonal(self.setting.hidden, i) { 2.0 } else { 1.0 }).sum::<f64>().sqrt(),
            _ => f64::NAN,
        }
    }
}

/// Whether entry `i` of `Facts::kept` (along and above the diagonal of an h × h matrix,
/// row by row) is off the diagonal.
fn off_diagonal(h: usize, i: usize) -> bool {
    let mut n = 0;
    for r in 0..h {
        for c in r..h {
            if n == i {
                return r != c;
            }
            n += 1;
        }
    }
    false
}

/// The names of the entries of `Facts::kept` for a width h.
fn kept_names(h: usize) -> Vec<String> {
    let mut out = Vec::new();
    for r in 0..h {
        for c in r..h {
            out.push(format!("$D_{{{}{}}}$", r + 1, c + 1));
        }
    }
    out
}

/// When a series first reaches `level` (rising or falling to it), by the straight line
/// between the records either side: the time, records `every` apart.
fn first_reaching(values: &[f64], every: f64, level: f64) -> Option<f64> {
    let above = values.first().is_some_and(|v| *v >= level);
    for (i, w) in values.windows(2).enumerate() {
        let crossed = if above { w[1] <= level } else { w[1] >= level };
        if crossed {
            let share = if w[1] != w[0] { ((level - w[0]) / (w[1] - w[0])).clamp(0.0, 1.0) } else { 1.0 };
            return Some((i as f64 + share) * every);
        }
    }
    None
}

/// The stretch of time over which a series stays within 10 % of `level`, the longest
/// such stretch: its start and end.
fn dwell(values: &[f64], every: f64, level: f64) -> Option<(f64, f64)> {
    let mut best: Option<(usize, usize)> = None;
    let mut from: Option<usize> = None;
    for (i, v) in values.iter().enumerate() {
        let near = (v - level).abs() <= 0.1 * level.abs();
        match (near, from) {
            (true, None) => from = Some(i),
            (false, Some(a)) => {
                if best.is_none_or(|(p, q)| q - p < i - 1 - a) {
                    best = Some((a, i - 1));
                }
                from = None;
            }
            _ => {}
        }
    }
    if let Some(a) = from {
        let i = values.len();
        if best.is_none_or(|(p, q)| q - p < i - 1 - a) {
            best = Some((a, i - 1));
        }
    }
    best.filter(|(a, b)| b > a).map(|(a, b)| (a as f64 * every, b as f64 * every))
}

// ----- the lenses and the experiments ----------------------------------------------------

/// What the picture's right-hand side shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    Strengths,
    Layers,
    Pairs,
    Loss,
    Sharpness,
    Kept,
}

impl Lens {
    const ALL: [Lens; 6] = [Lens::Strengths, Lens::Layers, Lens::Pairs, Lens::Loss, Lens::Sharpness, Lens::Kept];
    const NAMES: [&'static str; 6] = ["strengths", "layers", "pairs", "loss", "sharpness", "kept"];

    fn index(self) -> usize {
        Lens::ALL.iter().position(|l| *l == self).unwrap_or(0)
    }

    fn word(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Lens::Strengths, false) => "strengths",
            (Lens::Strengths, true) => "strength",
            (Lens::Layers, false) => "the two layers",
            (Lens::Layers, true) => "layers",
            (Lens::Pairs, _) => "pairs",
            (Lens::Loss, _) => "loss",
            (Lens::Sharpness, false) => "sharpness",
            (Lens::Sharpness, true) => "sharp",
            (Lens::Kept, _) => "kept",
        }
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    setting: Setting,
    lens: Lens,
    /// What its words point at on the picture: switched on with it (the rest of the
    /// picture is left as the visitor has it).
    points_at: &'static [Mark],
}

/// The target most experiments use: s = (2, 0.6), the inputs' directions turned 15° and
/// the outputs' 60°.
const STRETCH: Target = Target { s: [2.0, 0.6], turn_in: 15.0, turn_out: 60.0, flip: false };

const fn out_of_line(size: f64, seed: u64) -> Start {
    Start { kind: Kind::OutOfLine, size, ratio: 1.0, seed }
}

const TRIALS: [Trial; 8] = [
    Trial {
        button: "one direction, then the other",
        caption: r"A small start, out of line (entries of spread 0.01), and a target that stretches by $s_1 = 2$ and $s_2 = 0.6$. The map is a speck at the origin that grows into a needle along $u_1$ and only then fattens along $u_2$: under the flow the first mode is half learned at $t = 2.24$, the second at $t = 7.26$ (descent with $\eta = 0.1$: 2.41 and 7.42). In between, the loss rests near $\tfrac12 s_2^2 = 0.18$ (the loss lens), at a saddle that holds the first mode and none of the second. To the hundredth, each mode waits as a pair of numbers would, $\ln(s_k/p_k - 1)/(2s_k)$, with $p_1 = |c_1|^2$ and $p_2 = |c_2|^2 - (c_1 \cdot c_2)^2/|c_1|^2$ from the start's growing part (Words): 2.24 and 7.26. The strengths stay within 0.0001 of that part's run (wide, faint).",
        setting: Setting { target: STRETCH, start: out_of_line(0.01, 3), hidden: 2, eta: 0.1 },
        lens: Lens::Strengths,
        // (both rules' times, the level ½s₂² of the loss lens, the part's run, wide and faint)
        points_at: &[Mark::Descent, Mark::Flow, Mark::Target, Mark::Reference],
    },
    Trial {
        button: "equal sizes: both at once",
        caption: r"The target is a turn by 45° that stretches every direction by 1.2: $s_1 = s_2 = 1.2$, so every direction is a mode and none comes first. From the same small start both of the map's singular values rise at the same rate, each from what the start's growing part holds of it (the eigenvalues of $M_0$, $3.2 \times 10^{-4}$ and $7.9 \times 10^{-5}$): half-way at $t = 3.42$ and $4.01$ under the flow, as $\ln(s/\lambda - 1)/(2s)$ says, 0.59 apart where the stretch of the first experiment put 5.02 between its two. The map's directions do not wait: from $t = 2$ on, its first input direction stays within 0.2° of 46°.",
        setting: Setting { target: Target { s: [1.2, 1.2], ..STRETCH }, start: out_of_line(0.01, 3), hidden: 2, eta: 0.1 },
        lens: Lens::Strengths,
        // (the target's turn and its levels, the flow's times)
        points_at: &[Mark::Flow, Mark::Target],
    },
    Trial {
        button: "lined up: two pairs of numbers",
        caption: r"Lined up with the target, each mode passes through a hidden unit of its own and is exactly a pair of numbers of the scene with two numbers, with the slope $s_k$. Both start at $(0.4, 0.1)$, $W_1$ four times $W_2$. In the pairs lens each moves along the hyperbola $x^2 - y^2 = 0.15$ that the flow keeps, mode 1 to its floor $xy = 2$ at $(1.44, 1.39)$, mode 2 to $xy = 0.6$ at $(0.82, 0.73)$. The strengths lie on the pairs' own curves (wide, faint) to $10^{-9}$ under the flow, and under descent step for step, to rounding.",
        setting: Setting { target: STRETCH, start: Start { kind: Kind::LinedUp, size: 0.2, ratio: 2.0, seed: 1 }, hidden: 2, eta: 0.1 },
        lens: Lens::Pairs,
        // (both rules' pairs, the hyperbola the flow keeps, the floors, the pairs' own curves)
        points_at: &[Mark::Descent, Mark::Flow, Mark::Kept, Mark::Target, Mark::Reference],
    },
    Trial {
        button: "out of line: the turn before the growth",
        caption: r"A start of entries of spread 0.001, out of line: in the lens of the two layers, $W_2$ reads 48° away from $v_1$, $W_1$ writes 70° away from $u_1$, and the two layers' hidden directions are 39° apart. All three angles are under 5° from $t = 2.00$ on, while the first strength is still 0.0018; it is half learned only at $t = 3.75$. The directions are found while the weights are small, and only then do they grow. The two layers grow together: their largest singular values are never more than 0.002 apart.",
        setting: Setting { target: STRETCH, start: out_of_line(0.001, 5), hidden: 2, eta: 0.05 },
        lens: Lens::Layers,
        // (its angles and times are the flow's)
        points_at: &[Mark::Flow],
    },
    Trial {
        button: "a large start: everything at once",
        caption: r"Entries of spread 0.7: the start already holds much of both modes (strengths 0.96 and 0.32). There is no pause: the loss falls from 1.58 to below 0.01 by $t = 1.12$ under the flow. It ends at zero loss, but not at the flattest place, for its two layers end unequal, $\sigma_1(W_1) = 1.81$ and $\sigma_1(W_2) = 1.11$: $S = \sigma_1(W_1)^2 + \sigma_1(W_2)^2 = 4.50$ (4.51 under descent), where a small start ends at $2s_1 = 4$. At zero loss $S \ge 2s_1$, with equality only when the two layers share the first mode evenly.",
        setting: Setting { target: STRETCH, start: out_of_line(0.7, 3), hidden: 2, eta: 0.05 },
        lens: Lens::Sharpness,
        // (both rules' ends, and the level 2s₁, the flattest place)
        points_at: &[Mark::Descent, Mark::Flow, Mark::Target],
    },
    Trial {
        button: "a narrow middle",
        caption: r"One hidden unit: the map has rank 1, its ellipse is a segment, and it can hold one mode at most. From a small start it learns the first (half at $t = 3.43$ under the flow) and stops there: the loss stays at $\tfrac12 s_2^2 = 0.18$, now the least it can reach, and the map goes to the best map of rank 1, $s_1 u_1 v_1^\top$. With $s_1 = s_2$ (try it) no direction is better than another: from this start the run ends with the input direction of the start's growing part, 92°, where $v_1$ is at 15° (it starts at 136°).",
        setting: Setting { target: STRETCH, start: out_of_line(0.01, 3), hidden: 1, eta: 0.1 },
        lens: Lens::Loss,
        // (the flow's time, and the level ½s₂² the loss stays at)
        points_at: &[Mark::Flow, Mark::Target],
    },
    Trial {
        button: "a longer step",
        caption: r"$\eta = 0.55$, longer than $1/s_1 = 0.5$: every point of zero loss has $S \ge 2s_1 = 4 > 2/\eta = 3.64$, so none can hold descent. The flow, from the same start, learns both modes and ends at $S = 4.00$. Descent learns the second mode as the flow does, but the first, the sharper, has nowhere to rest: it ends hopping for ever between strengths 1.33 and 2.49, the loss 0.12 and 0.23 by turns, just as the first mode's own pair of numbers does with this step (more on such bounces in the scene “Too sharp to stay”). With $\eta$ between $1/s_1$ and $1/s_2 = 1.67$ the first mode's pair has no point of its floor flat enough, and the second's has.",
        setting: Setting { target: STRETCH, start: out_of_line(0.01, 3), hidden: 2, eta: 0.55 },
        lens: Lens::Sharpness,
        // (both rules' ends, the level 2s₁ and the line 2/η)
        points_at: &[Mark::Descent, Mark::Flow, Mark::Target, Mark::Limit],
    },
    Trial {
        button: "a flip, from the wrong side",
        caption: r"The target turns the plane over ($\det A = -1.2$) and the start does not ($\det P = 0.039$): its second strength is $-0.20$. Since $\det P = \det W_1 \det W_2$ moves continuously along the flow, it has to pass through 0 on the way: at $t = 1.04$ under the flow the map flattens onto a line, its ellipse a segment, and then opens out the other way round (its second strength passes 0 a moment before, at 1.03). Descent's steps jump that moment (its second strength changes sign between $t = 1.0$ and $1.1$). Then the second mode is learned as from a small start: half at $t = 3.01$.",
        setting: Setting { target: Target { flip: true, ..STRETCH }, start: Start { kind: Kind::WrongSide, size: 0.5, ratio: 1.2, seed: 1 }, hidden: 2, eta: 0.1 },
        lens: Lens::Strengths,
        // (the target that turns the plane over, both rules' moments)
        points_at: &[Mark::Descent, Mark::Flow, Mark::Target],
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

/// The presets of the target: a stretch, a turn, a squash onto a line, a flip.
const PRESETS: [(&str, Target); 4] = [
    ("a stretch", STRETCH),
    ("a turn", Target { s: [1.2, 1.2], turn_in: 0.0, turn_out: 45.0, flip: false }),
    ("a squash onto a line", Target { s: [1.6, 0.0], ..STRETCH }),
    ("a flip", Target { flip: true, ..STRETCH }),
];

// ----- what the picture shows ------------------------------------------------------------

/// The kinds of thing on the picture that a switch can take away, as the drawing asks
/// after them (`Shown::seen`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    /// Each rule's own marks: its product's ellipse on the plane and where it sends v₁
    /// and v₂, its lines on the charts and its points on the pairs' chart (and
    /// descent's, the dot and the line of this run's step on the chart of steps).
    Descent,
    Flow,
    /// The paths on the plane of where each rule has sent v₁ and v₂ so far.
    DescentPaths,
    FlowPaths,
    /// The wide, faint reference curves under the strengths, and the grey line in
    /// proportion to η on the chart of steps.
    Reference,
    /// The hyperbolas the flow keeps, on the pairs' chart.
    Kept,
    /// The target's ellipse and half-axes on the plane, its levels on the charts (sₖ,
    /// √sₖ, 2s₁, where the loss can pause) and the floors xy = sₖ.
    Target,
    /// The circle of inputs, and v₁ and v₂ on it.
    Inputs,
    /// The line 2/η on the sharpness chart.
    Limit,
    /// The axes with their numbers (on the plane, and along every chart); the faint
    /// lines across the charts over time at the ticks.
    Axes,
    Grid,
    /// The sentences on the picture: the key under the plane, the line under each
    /// lens's heading and the words at its foot.
    Words,
    /// The matrices under the plane.
    Matrices,
}

impl Mark {
    #[cfg(test)]
    const ALL: [Mark; 13] = [
        Mark::Descent,
        Mark::Flow,
        Mark::DescentPaths,
        Mark::FlowPaths,
        Mark::Reference,
        Mark::Kept,
        Mark::Target,
        Mark::Inputs,
        Mark::Limit,
        Mark::Axes,
        Mark::Grid,
        Mark::Words,
        Mark::Matrices,
    ];
}

/// Which kinds of thing the picture draws, and how strongly the faint ones are drawn
/// (from faint to 1): the part of the panel "On the picture", for a visitor who wants a
/// barer picture. The headings and the line under the plane's, the charts' backings and
/// titles, the film's moment on them, the dots of the chart of steps and the handles are
/// drawn whatever it says.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shown {
    descent: bool,
    flow: bool,
    paths: bool,
    paths_strength: f32,
    target: bool,
    inputs: bool,
    reference: bool,
    reference_strength: f32,
    kept: bool,
    limit: bool,
    axes: bool,
    grid: bool,
    grid_strength: f32,
    /// The names on the picture: of the half-axes, of v₁ and v₂, of the levels and the
    /// floors, at the tips of the lines; each only while what it names is drawn.
    names: bool,
    words: bool,
    matrices: bool,
}

/// All of a thing (1), or none of it (0).
fn lit(on: bool) -> f32 {
    if on {
        1.0
    } else {
        0.0
    }
}

/// How strongly a thing with a slider beside its switch is drawn.
fn strength(on: bool, strength: f32) -> f32 {
    if on {
        strength
    } else {
        0.0
    }
}

/// `color` with its alpha scaled by `k`: as it is at 1, unseen in its place at 0 (for a
/// mark whose batch must keep its count, or a name that must keep its room).
fn dimmed(color: Color, k: f32) -> Color {
    if k >= 1.0 {
        color
    } else {
        color.a(color.0[3] as f32 / 255.0 * k.max(0.0))
    }
}

/// The faint end of a slider beside a switch (`bench::fade`'s).
const FAINTEST: f32 = 0.15;

impl Shown {
    const FULL: Shown = Shown {
        descent: true,
        flow: true,
        paths: true,
        paths_strength: 1.0,
        target: true,
        inputs: true,
        reference: true,
        reference_strength: 1.0,
        kept: true,
        limit: true,
        axes: true,
        grid: true,
        grid_strength: 1.0,
        names: true,
        words: true,
        matrices: true,
    };
    /// The two rules' paths and their moving points (and the handles, which are always
    /// there), and nothing else.
    const BARE: Shown = Shown { target: false, inputs: false, reference: false, kept: false, limit: false, axes: false, grid: false, names: false, words: false, matrices: false, ..Shown::FULL };

    /// How much of a kind of thing is seen: 1 as it always was, less where its slider
    /// has made it fainter, 0 where it is switched off.
    fn seen(&self, mark: Mark) -> f32 {
        let paths = strength(self.paths, self.paths_strength);
        match mark {
            Mark::Descent => lit(self.descent),
            Mark::Flow => lit(self.flow),
            Mark::DescentPaths => lit(self.descent) * paths,
            Mark::FlowPaths => lit(self.flow) * paths,
            Mark::Reference => strength(self.reference, self.reference_strength),
            Mark::Kept => lit(self.kept),
            Mark::Target => lit(self.target),
            Mark::Inputs => lit(self.inputs),
            Mark::Limit => lit(self.limit),
            Mark::Axes => lit(self.axes),
            Mark::Grid => strength(self.grid, self.grid_strength),
            Mark::Words => lit(self.words),
            Mark::Matrices => lit(self.matrices),
        }
    }

    fn shows(&self, mark: Mark) -> bool {
        self.seen(mark) > 0.0
    }

    /// How much of the name of a thing is seen: all of it while the names are on and
    /// the thing is drawn at all, and none otherwise.
    fn name(&self, of: Mark) -> f32 {
        lit(self.names && self.shows(of))
    }

    /// Switch a kind of thing on (an experiment whose words point at it).
    fn turn_on(&mut self, mark: Mark) {
        match mark {
            Mark::Descent => self.descent = true,
            Mark::Flow => self.flow = true,
            Mark::DescentPaths => (self.descent, self.paths) = (true, true),
            Mark::FlowPaths => (self.flow, self.paths) = (true, true),
            Mark::Reference => self.reference = true,
            Mark::Kept => self.kept = true,
            Mark::Target => self.target = true,
            Mark::Inputs => self.inputs = true,
            Mark::Limit => self.limit = true,
            Mark::Axes => self.axes = true,
            Mark::Grid => self.grid = true,
            Mark::Words => self.words = true,
            Mark::Matrices => self.matrices = true,
        }
    }

    /// The switches, each by a letter, for a link.
    fn switches(&mut self) -> [(char, &mut bool); 13] {
        [
            ('d', &mut self.descent),
            ('f', &mut self.flow),
            ('p', &mut self.paths),
            ('t', &mut self.target),
            ('i', &mut self.inputs),
            ('r', &mut self.reference),
            ('k', &mut self.kept),
            ('l', &mut self.limit),
            ('a', &mut self.axes),
            ('g', &mut self.grid),
            ('n', &mut self.names),
            ('w', &mut self.words),
            ('m', &mut self.matrices),
        ]
    }

    /// The sliders, each by the letter of its switch.
    fn sliders(&mut self) -> [(char, &mut f32); 3] {
        [('p', &mut self.paths_strength), ('r', &mut self.reference_strength), ('g', &mut self.grid_strength)]
    }

    /// What a link adds for them: the letters of the switches that are off, and the
    /// strengths of the sliders below full. Nothing while everything is on at full
    /// strength, so that a link made before there were switches means just that.
    fn link(mut self) -> String {
        let off: String = self.switches().into_iter().filter(|(_, on)| !**on).map(|(letter, _)| letter).collect();
        let faint: Vec<String> = self.sliders().into_iter().filter(|(_, s)| **s < 1.0).map(|(letter, s)| format!("{letter}{}", bench::link_number(*s))).collect();
        let mut out = String::new();
        if !off.is_empty() {
            out += &format!("&off={off}");
        }
        if !faint.is_empty() {
            out += &format!("&faint={}", faint.join(","));
        }
        out
    }

    /// Take up a part of a link that is theirs (`off`, `faint`); what cannot be read is
    /// left as it is.
    fn open(&mut self, key: &str, value: &str) {
        match key {
            "off" => {
                for (letter, on) in self.switches() {
                    *on = !value.contains(letter);
                }
            }
            "faint" => {
                for part in value.split(',') {
                    let (Some(letter), Some(number)) = (part.chars().next(), part.get(1..)) else { continue };
                    let Some(v) = number.parse::<f32>().ok().filter(|v| v.is_finite()) else { continue };
                    for (l, at) in self.sliders() {
                        if l == letter {
                            *at = v.clamp(FAINTEST, 1.0);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// What the heading of their part of the panel says of them while it is folded:
    /// how many switches are off, or that something is fainter; nothing while
    /// everything is on at full strength.
    fn note(mut self) -> String {
        let off = self.switches().into_iter().filter(|(_, on)| !**on).count();
        let faint = self.sliders().into_iter().any(|(_, s)| *s < 1.0);
        match (off, faint) {
            (0, false) => String::new(),
            (0, true) => "fainter".to_string(),
            (n, _) => format!("{n} off"),
        }
    }
}

const OPT_DESCENT: bench::Control = (
    "gradient descent",
    r"Its marks, in cyan: its product's ellipse on the plane and where it sends $v_1$ and $v_2$, its lines on the charts, its points on the pairs' chart, and the dot and the line of this run's step on the chart of steps.",
);
const OPT_FLOW: bench::Control = ("gradient flow", r"Its marks, white and dashed: its product's ellipse on the plane and where it sends $v_1$ and $v_2$, and its lines on the charts.");
const OPT_PATHS: bench::Control = ("the paths of $v_1$ and $v_2$", r"On the plane, faint: where each rule has sent $v_1$ and $v_2$ so far. The slider beside it makes them fainter.");
const OPT_TARGET: bench::Control = (
    "the target's marks",
    r"In green: the target's ellipse and its half-axes $Av_1$ and $Av_2$ on the plane (their tips stay, to be dragged), its levels on the charts ($s_k$, $\sqrt{s_k}$, $2s_1$, where the loss can pause) and the floors $xy = s_k$.",
);
const OPT_INPUTS: bench::Control = ("the circle of inputs, $v_1$ and $v_2$", r"On the plane: the circle the maps are drawn on, and the target's input directions $v_1$ and $v_2$ on it ($v_1$'s tip stays, to be dragged).");
const OPT_REFERENCE: bench::Control = (
    "the reference curves",
    r"Wide and faint, under the strengths: what each mode's pair of numbers does, or the start's growing part alone; and the grey line in proportion to $\eta$ on the chart of steps. The slider beside it makes them fainter.",
);
const OPT_KEPT: bench::Control = ("the hyperbolas the flow keeps", r"In purple, on the pairs' chart of a lined-up start: the hyperbola along which each mode's $x^2 - y^2$ stays as it starts.");
const OPT_LIMIT: bench::Control = (r"the line $2/\eta$", r"In yellow, on the sharpness chart: the sharpest place descent can rest at with this step. Its handle stays, to be dragged.");
const OPT_AXES: bench::Control = ("the axes and their numbers", "The axes through the plane's origin, with a tick at each whole number, and every chart's axes with their numbers and names.");
const OPT_GRID: bench::Control = ("the grid across the charts", "Faint lines across each chart over time, at the numbers of its axis. The slider beside it makes them fainter.");
const OPT_NAMES: bench::Control = ("names on the picture", r"The names of the half-axes and of $v_1$ and $v_2$, of the levels and the floors, and at the tips of the lines.");
const OPT_WORDS: bench::Control = ("the sentences", "The key under the plane, the line under each lens's heading and the words at its foot.");
const OPT_MATRICES: bench::Control = ("the matrices under the plane", r"$W_1$, $W_2$ and their product for each rule at the film's moment, and the target $A$, where there is room for them.");

// ----- the scene -------------------------------------------------------------------------

/// The film plays the horizon in this many seconds of the scene's time.
const FILM_SECONDS: f64 = 12.0;
/// How long a hand must rest before the runs are worked out again (seconds).
const HAND_REST: f64 = 0.25;

pub struct Prod2 {
    /// The setting as asked for; the work is for it, or, while a hand is still moving a
    /// control, for the one before.
    setting: Setting,
    work: Work,
    lens: Lens,
    film: Film,
    /// The scene's own clock (seconds of real time) and when a hand last changed the
    /// setting.
    clock: f64,
    hand_at: f64,
    look: Look,
    /// Which kinds of thing are drawn (the visitor's switches).
    shown: Shown,
    canvas: Option<Vec2>,
    dragging: bool,
}

/// What is drawn, gliding to what it shows.
#[derive(Default)]
struct Look {
    /// The two products as drawn (descent's then the flow's, four entries each),
    /// following the film; the target (four entries, and the angle of v₁).
    maps: Glide,
    target: Glide,
    /// The ranges as drawn: the plane's reach, the time axis, and each chart's.
    ranges: Glide,
    /// The ranges they glide to, and what they were worked out for (the work, and how
    /// far it had got).
    goal: Vec<f32>,
    goal_key: Option<(u64, usize, usize, usize)>,
    labels: [Labels; 10],
    axes: [Axis; 16],
    moving: bool,
}

// (which chart each `Labels` and `Axis` is for)
const L_PLANE: usize = 0;
const L_TOP: usize = 1;
const L_LOW: usize = 2;

/// The places of the ranges in `Look::ranges`: the plane's reach, the horizon, then
/// for each chart its least and greatest y.
const R_PLANE: usize = 0;
const R_TIME: usize = 1;
const R_STRENGTH: usize = 2;
const R_SV: usize = 4;
const R_LAYERS: usize = 6;
const R_PAIRS: usize = 8;
const R_LOSS: usize = 10;
const R_SHARP: usize = 12;
const R_KEPT: usize = 14;
const R_SWEEP: usize = 16;
const R_COUNT: usize = 18;

impl Prod2 {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Prod2 {
        let t = &TRIALS[OPENING];
        let work = Work::new(t.setting);
        let mut film = Film::new(work.horizon, FILM_SECONDS);
        film.play();
        let mut s = Prod2 { setting: work.setting, work, lens: t.lens, film, clock: 0.0, hand_at: f64::NEG_INFINITY, look: Look::default(), shown: Shown::FULL, canvas: None, dragging: false };
        s.snap_look();
        s
    }

    /// Set up experiment `k`: everything it depends on, and the film from the start.
    /// What its words point at on the picture is switched on; the rest of the picture is
    /// left as the visitor has it (a picture made bare stays bare).
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.lens = t.lens;
        for mark in t.points_at {
            self.shown.turn_on(*mark);
        }
        self.ask(t.setting);
        self.film.play();
    }

    /// A new setting asked for at once (an experiment, a choice, a link): the runs are
    /// worked out from the start again, and the film waits at its start.
    fn ask(&mut self, setting: Setting) {
        self.setting = setting.tidy();
        self.work = Work::new(self.setting);
        self.film = Film::new(self.work.horizon, FILM_SECONDS);
        self.hand_at = f64::NEG_INFINITY;
    }

    /// A setting changed by a hand (a slider, a handle): the runs are worked out again
    /// once the hand rests, and then shown whole.
    fn hand(&mut self, setting: Setting) {
        let setting = setting.tidy();
        if setting != self.setting {
            self.setting = setting;
            self.hand_at = self.clock;
        }
    }

    fn hand_moving(&self) -> bool {
        self.clock - self.hand_at < HAND_REST
    }

    /// The runs shown are not those of the setting asked for (a hand is still moving).
    fn stale(&self) -> bool {
        self.work.setting != self.setting
    }

    /// The moment shown: the film's, as far as the runs have been worked out.
    fn now(&self) -> f64 {
        self.film.at().min(self.work.reached()).max(0.0)
    }

    fn eta(&self) -> f64 {
        self.work.setting.eta
    }

    /// One step of descent on, the film paused.
    fn step_once(&mut self) {
        let t = (self.now() / self.eta()).floor() + 1.0;
        self.film.pause();
        self.film.seek((t * self.eta()).min(self.work.horizon));
    }

    fn play(&mut self) {
        self.film.click();
    }

    fn restart(&mut self) {
        self.film.restart();
    }

    /// The work of this frame: the hand rested, the runs a slice further, the film on.
    fn advance(&mut self, dt: f32, real_dt: f32) {
        self.clock += real_dt.max(0.0) as f64;
        if self.stale() && !self.hand_moving() {
            self.work = Work::new(self.setting);
            self.film = Film::new(self.work.horizon, FILM_SECONDS);
            self.film.seek(self.work.horizon);
        }
        if !self.work.done() {
            self.work.advance(&crate::clock::frame_budget(real_dt.max(1.0 / 240.0), 0.004));
        }
        // (the film waits for the work where it has caught up with it)
        if !(self.film.playing && self.film.at() > self.work.reached() + 1e-9) {
            self.film.advance(dt);
        }
    }

    fn working(&self) -> bool {
        !self.work.done() || self.stale()
    }
}

// ----- what glides ------------------------------------------------------------------------

/// The y range of a chart of these series (each finite value counted), widened to take
/// in `also`, with a twentieth of room above and below; [0, 1] for none.
fn range_of<'a>(series: impl IntoIterator<Item = &'a [f64]>, also: &[f64]) -> [f64; 2] {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for s in series {
        for v in s.iter().filter(|v| v.is_finite()) {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
    }
    for v in also.iter().filter(|v| v.is_finite()) {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    if lo > hi || lo.is_nan() || hi.is_nan() {
        return [0.0, 1.0];
    }
    let pad = 0.06 * (hi - lo).max(1e-6);
    [lo - pad, hi + pad]
}

impl Prod2 {
    /// The ranges as they should be (see `R_PLANE` and the rest).
    fn ranges_goal(&self) -> Vec<f32> {
        let w = &self.work;
        let (d, fl) = (&w.descent, &w.flow);
        let s = w.setting.target.s;
        let mut out = vec![0.0f32; R_COUNT];
        // the plane: the target, the circle, and the products along the runs (within reason)
        let reach = d.facts.iter().chain(&fl.facts).map(|f| f.sv[0]).filter(|v| v.is_finite()).fold(s[0].max(1.0), f64::max).min(3.0 * S_MOST);
        out[R_PLANE] = (1.12 * reach) as f32;
        out[R_TIME] = w.horizon as f32;
        let both = |of: &dyn Fn(&Facts) -> f64| [d.series(of), fl.series(of)];
        let put = |out: &mut Vec<f32>, at: usize, r: [f64; 2]| {
            out[at] = r[0] as f32;
            out[at + 1] = r[1] as f32;
        };
        let st = [both(&|f| f.strength[0]), both(&|f| f.strength[1])];
        let r = range_of(st.iter().flatten().map(|v| v.as_slice()), &[0.0, s[0] * 1.08]);
        put(&mut out, R_STRENGTH, [r[0].min(0.0), r[1].min(3.0 * S_MOST)]);
        let sv = [both(&|f| f.sv[0]), both(&|f| f.sv[1])];
        let r = range_of(sv.iter().flatten().map(|v| v.as_slice()), &[0.0, s[0] * 1.08]);
        put(&mut out, R_SV, [0.0, r[1].min(3.0 * S_MOST)]);
        let layers = [both(&|f| f.outer[0]), both(&|f| f.inner[0])];
        let r = range_of(layers.iter().flatten().map(|v| v.as_slice()), &[0.0, s[0].sqrt() * 1.08]);
        put(&mut out, R_LAYERS, [0.0, r[1].min(3.0 * S_MOST)]);
        // the pairs: across from 0, up from below 0 where a mode's strength is negative
        let pairs: Vec<Vec<f64>> = (0..2).flat_map(|k| [d.series(move |f| f.pair[k][0]), d.series(move |f| f.pair[k][1]), fl.series(move |f| f.pair[k][0]), fl.series(move |f| f.pair[k][1])]).collect();
        let r = range_of(pairs.iter().map(|v| v.as_slice()), &[0.0, s[0].sqrt() * 1.15]);
        let top = r[1].min(3.0 * S_MOST);
        put(&mut out, R_PAIRS, [if r[0] < -0.02 * top { r[0].max(-top) } else { 0.0 }, top]);
        // the loss, in powers of ten
        let losses = both(&|f| f.loss.max(1e-300).log10());
        let r = range_of(losses.iter().map(|v| v.as_slice()), &[]);
        // (down to three powers of ten below the lowest level where learning can pause, at most)
        let lowest = plateaus(&s, w.setting.hidden).into_iter().filter(|l| *l > 0.0).fold(f64::INFINITY, f64::min);
        let bottom = r[0].max(-12.0).max(if lowest.is_finite() { lowest.log10() - 3.0 } else { -12.0 }).floor();
        put(&mut out, R_LOSS, [bottom, r[1].min(6.0).ceil().max(bottom + 1.0)]);
        let sharp = both(&|f| f.sharp);
        let limit = 2.0 / w.setting.eta;
        let most = range_of(sharp.iter().map(|v| v.as_slice()), &[2.0 * s[0]])[1];
        let top = most.max(if limit <= 2.5 * most { limit } else { 0.0 }) * 1.08;
        put(&mut out, R_SHARP, [0.0, top.min(60.0)]);
        let h = w.setting.hidden;
        let kept: Vec<Vec<f64>> = (0..h * (h + 1) / 2).flat_map(|i| [d.series(move |f| f.kept[i]), fl.series(move |f| f.kept[i])]).collect();
        let r = range_of(kept.iter().map(|v| v.as_slice()), &[0.0]);
        put(&mut out, R_KEPT, [r[0].max(-50.0), r[1].min(50.0)]);
        let changes: Vec<f64> = w.sweep.iter().chain(std::iter::once(&w.descent_change())).filter(|v| v.is_finite() && **v > 0.0).map(|v| v.log10()).collect();
        let r = range_of([changes.as_slice()], &[]);
        put(&mut out, R_SWEEP, [r[0].floor().max(-16.0), r[1].ceil().max(r[0].floor().max(-16.0) + 1.0)]);
        out
    }

    /// The film's state as the maps should be drawn: descent's product then the flow's.
    fn maps_goal(&self) -> Vec<f32> {
        let now = self.now();
        let d = self.work.descent_at(now).map_or([0.0; 4], |f| f.map);
        let fl = self.work.flow_at(now).map_or([0.0; 4], |f| f.map);
        d.iter().chain(&fl).map(|v| if v.is_finite() { v.max(-1e4).min(1e4) as f32 } else { 0.0 }).collect()
    }

    /// The target as it should be drawn: its four entries, and v₁'s angle.
    fn target_goal(&self, shown: f32) -> Vec<f32> {
        let a = self.setting.target.matrix();
        // (the angle the shorter way round from where it is drawn)
        let to = self.setting.target.turn_in as f32;
        let turn = shown + (((to - shown) + 180.0).rem_euclid(360.0) - 180.0);
        vec![a.get(0, 0) as f32, a.get(0, 1) as f32, a.get(1, 0) as f32, a.get(1, 1) as f32, turn]
    }

    fn snap_look(&mut self) {
        let goal = self.ranges_goal();
        self.look.ranges.snap(&goal);
        self.look.goal = goal;
        self.look.goal_key = None;
        let maps = self.maps_goal();
        self.look.maps.snap(&maps);
        let target = self.target_goal(self.setting.target.turn_in as f32);
        self.look.target.snap(&target);
    }

    /// Bring what is drawn towards what it shows. (The ranges hold still while a handle
    /// is held: a handle whose chart moved under it would run away from the pointer.)
    fn follow(&mut self, dt: f32, held: bool) {
        let mut moving = false;
        if !held {
            // (worked out again only when the work has moved on)
            let w = &self.work;
            let key = (w.id, w.descent.facts.len(), w.flow.facts.len(), w.sweep.len());
            if self.look.goal_key != Some(key) {
                self.look.goal = self.ranges_goal();
                self.look.goal_key = Some(key);
            }
            moving |= self.look.ranges.follow(&self.look.goal, dt, false);
        }
        let maps = self.maps_goal();
        moving |= self.look.maps.follow(&maps, dt, false);
        let target = self.target_goal(self.look.target.get(4));
        if held {
            self.look.target.snap(&target);
        } else {
            moving |= self.look.target.follow(&target, dt, false);
        }
        self.look.moving |= moving;
    }

    fn range(&self, at: usize) -> [f64; 2] {
        [self.look.ranges.get(at) as f64, self.look.ranges.get(at + 1) as f64]
    }

    fn range_goal(&self, at: usize) -> [f64; 2] {
        [self.look.goal.get(at).copied().unwrap_or(0.0) as f64, self.look.goal.get(at + 1).copied().unwrap_or(1.0) as f64]
    }
}

// ----- the layout ----------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the plane: the window is too small for the rest.
    compact: bool,
    big: f32,
    text: f32,
    small: f32,
    /// The heading over the plane: its top-left corner and width.
    head: Vec2,
    head_width: f32,
    /// The film's buttons: play or pause, one step, from the start.
    film: [Rect; 3],
    /// The plane's square; the key under it; the matrices under that (with the room
    /// across there is), if there is room.
    plane: Rect,
    key: Vec2,
    key_width: f32,
    mats: Option<(Vec2, f32)>,
    tabs: [Rect; 6],
    lens: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let two = view.x >= 760.0;
        let narrow = view.x < 1000.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.5) };
        let side = if narrow { 10.0 } else { 20.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 12.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(-10.0, -10.0, -9.0, -9.0);
        let three = |v: Vec<Rect>| -> [Rect; 3] { std::array::from_fn(|i| v.get(i).copied().unwrap_or(none)) };
        let six = |v: Vec<Rect>| -> [Rect; 6] { std::array::from_fn(|i| v.get(i).copied().unwrap_or(none)) };
        let compact = view.y - top < if two { 420.0 } else { 560.0 } || view.x < 300.0;
        let mut lay = Layout {
            view,
            narrow,
            compact,
            big,
            text,
            small,
            head: Vec2::new(side, top),
            head_width: (view.x - 2.0 * side).max(40.0),
            film: [none; 3],
            plane: none,
            key: Vec2::new(side, view.y),
            key_width: 0.0,
            mats: None,
            tabs: [none; 6],
            lens: none,
        };
        if compact {
            (lay.narrow, lay.big, lay.text, lay.small) = (true, 13.0, 11.5, 10.5);
            let y0 = top + 36.0;
            let size = (view.x - 2.0 * side).min(view.y - y0 - 8.0).max(10.0);
            lay.plane = r(0.5 * (view.x - size), y0, 0.5 * (view.x + size), y0 + size);
            return lay;
        }
        if two {
            let width = (view.x - 2.0 * side) * 0.52;
            let (lx0, lx1) = (side, side + width);
            let (rx0, rx1) = (lx1 + 30.0, view.x - side);
            lay.head_width = width;
            let h = if narrow { 24.0 } else { 26.0 };
            let film_y = top + big + small + 18.0;
            lay.film = three(plot::even_row(3, lx0, lx0 + (width.min(330.0)), film_y, h, 6.0));
            let y0 = film_y + h + 12.0;
            let below = if narrow { 40.0 } else { 46.0 };
            let mats_h = 2.0 * (2.0 * small + 36.0) + 6.0;
            let room = view.y - y0 - below - 8.0;
            let with_mats = room - mats_h >= 0.8 * width.min(room);
            let size = (if with_mats { room - mats_h } else { room }).min(width).max(40.0);
            lay.plane = r(lx0, y0, lx0 + size, y0 + size);
            lay.key = Vec2::new(lx0, y0 + size + 8.0);
            lay.key_width = lx1 - lx0;
            if with_mats {
                lay.mats = Some((Vec2::new(lx0, y0 + size + below), lx1 - lx0));
            }
            lay.tabs = six(plot::even_row(6, rx0, rx1, top, h, 5.0));
            lay.lens = r(rx0, top + h + 14.0, rx1, view.y - 10.0);
        } else {
            let x1 = view.x - side;
            let y0 = top + big + small + 14.0;
            let size = (x1 - side).min(view.y * 0.37);
            lay.plane = r(0.5 * (view.x - size), y0, 0.5 * (view.x + size), y0 + size);
            let film_y = y0 + size + 8.0;
            lay.film = three(plot::even_row(3, side, x1, film_y, 24.0, 6.0));
            let tabs_y = film_y + 32.0;
            let mut tabs = plot::even_row(3, side, x1, tabs_y, 22.0, 4.0);
            tabs.extend(plot::even_row(3, side, x1, tabs_y + 26.0, 22.0, 4.0));
            lay.tabs = six(tabs);
            lay.lens = r(side, tabs_y + 26.0 + 22.0 + 10.0, x1, view.y - 6.0);
        }
        lay
    }
}

// ----- colours and kinds of line -------------------------------------------------------------

/// The kinds of line, each on its own (see `plot::apart`): the plane's curves (the circle
/// and the ellipses), the flow's ellipse (dashed), the paths of where v₁ and v₂ go
/// (descent's, the flow's dashed), the levels (dashed), descent's series, the flow's
/// (dashed), the reference curves, the labels' leaders, the pairs' hyperbolas, and the
/// marks of the film's moment.
const K_PLANE: u8 = OWN;
const K_PLANE_DASH: u8 = OWN + 1;
const K_TRAIL: u8 = OWN + 2;
const K_TRAIL_DASH: u8 = OWN + 3;
const K_LEVELS: u8 = OWN + 4;
const K_DESCENT: u8 = OWN + 5;
const K_FLOW: u8 = OWN + 6;
const K_REF: u8 = OWN + 7;
const K_LEADERS: u8 = OWN + 8;
const K_FLOORS: u8 = OWN + 9;
const K_NOW: u8 = OWN + 10;
/// The kinds of dot: the plane's, the pairs', the sweep's.
const D_PLANE: u8 = 0;
const D_PAIRS: u8 = 1;
const D_SWEEP: u8 = 2;

/// The colour of the middle angle (between the two layers' hidden directions).
const MIDDLE: Color = pal::TEXT;
/// The reference curves: faint and wide, under the measured lines.
const REF: Color = Color::hex(0x9AA5BC);

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, K_PLANE, K_PLANE_DASH, K_TRAIL, K_TRAIL_DASH, K_DESCENT, K_FLOW, K_REF, K_LEADERS, K_FLOORS, K_NOW],
        &[MARKS, K_LEVELS],
        &[D_PLANE, D_PAIRS, D_SWEEP],
    );
}

/// The period of a dashed line's pattern (pixels), and the share of it that is lit.
const DASH: f32 = 9.0;
const DASH_ON: f32 = 0.55;

/// A line through `points` (pixels of the screen, each with its place in the list it
/// came from), dashed, and shown only as far as place `upto` in that list: drawn with
/// exactly `n` points spread evenly along its whole length on the screen, each lit or
/// not by where it falls in the dash pattern (measured along the line from its start)
/// and by whether the film has reached it. So the points never move as the line is
/// revealed (only how much of each is seen changes), the batch keeps its count, and
/// `eidos motion` can follow it. What lies beyond `rect` is pressed against its edge
/// and unseen; a point that is not a number leaves a gap. (What `Plot::reveal` does
/// for a solid line, with the dashes of `Frame::dashed_path`: the plot kit has no
/// dashed reveal, and the batches' own dashes start afresh at every short segment.)
#[allow(clippy::too_many_arguments)]
fn dashed_line(f: &mut Frame, kind: u8, points: &[Vec2], rect: Rect, upto: f64, n: usize, width: f32, color: Color) {
    let n = n.max(2);
    let (lo, hi) = (rect.0 - Vec2::splat(0.5), rect.1 + Vec2::splat(0.5));
    // each point pressed into the rectangle, whether it is inside, and the length to it
    let mut track: Vec<(Vec2, bool, f32)> = Vec::with_capacity(points.len());
    let mut last: Option<Vec2> = None;
    for q in points {
        if q.is_finite() {
            let pressed = q.max(lo).min(hi);
            let inside = q.cmpge(lo).all() && q.cmple(hi).all();
            let along = track.last().map_or(0.0, |t| t.2) + last.map_or(0.0, |l: Vec2| (pressed - l).length());
            track.push((pressed, inside, along));
            last = Some(pressed);
        } else {
            // (a gap: unseen, and of no length)
            let at = last.unwrap_or(rect.0);
            track.push((at, false, track.last().map_or(0.0, |t| t.2)));
        }
    }
    let total = track.last().map_or(0.0, |t| t.2);
    let mut out: Vec<(Vec2, f32)> = Vec::with_capacity(n);
    if track.len() < 2 || total.is_nan() || total <= 1e-3 {
        let at = track.first().map_or(rect.0, |t| t.0);
        out.extend((0..n).map(|_| (at, 0.0)));
    } else {
        let mut j = 0usize;
        for k in 0..n {
            let s = total * k as f32 / (n - 1) as f32;
            while j + 2 < track.len() && track[j + 1].2 < s {
                j += 1;
            }
            let (a, b) = (track[j], track[j + 1]);
            let span = b.2 - a.2;
            let t = if span > 0.0 { ((s - a.2) / span).clamp(0.0, 1.0) } else { 1.0 };
            let place = j as f64 + t as f64;
            let lit = (s / DASH).fract() < DASH_ON;
            let seen = a.1 && b.1 && lit && place <= upto + 1e-9;
            out.push((a.0.lerp(b.0, t), if seen { 1.0 } else { 0.0 }));
        }
    }
    let base = color.0[3] as f32 / 255.0;
    let placed: Vec<(Vec3, Color)> = out.iter().map(|(q, seen)| (f.hud(*q), color.a(base * seen))).collect();
    let batch = plot::apart(f, kind, false);
    batch.brk();
    for (q, c) in placed {
        batch.push(q, width, c);
    }
    batch.brk();
}

/// The line through `points` (the chart's units) as `dashed_line` draws it: shown as
/// far as place `upto` in the list, with `n` points.
#[allow(clippy::too_many_arguments)]
fn reveal_dashed(f: &mut Frame, p: &Plot, kind: u8, points: &[(f64, f64)], upto: f64, n: usize, width: f32, color: Color) {
    let keep = |v: f64| if v.is_finite() { v.clamp(-1e6, 1e6) as f32 } else { f32::NAN };
    let screen: Vec<Vec2> = points
        .iter()
        .map(|&(x, y)| {
            let sx = p.rect.0.x as f64 + p.width() as f64 * (x - p.x[0]) / (p.x[1] - p.x[0]);
            let sy = p.rect.1.y as f64 - p.height() as f64 * (y - p.y[0]) / (p.y[1] - p.y[0]);
            Vec2::new(keep(sx), keep(sy))
        })
        .collect();
    dashed_line(f, kind, &screen, p.rect, upto, n, width, color);
}

/// Faint lines across a chart at the ticks of its y axis, as `Plot::y_grid` draws them,
/// `strength` times as strong (1: just as it does).
fn y_grid(f: &mut Frame, p: &Plot, strength: f32) {
    let (min, max) = p.rect;
    for v in plot::Ticks::of(p.y[0], p.y[1], p.height() * 1.6).values() {
        let y = p.px_y(v);
        plot::line_of(f, AXES, Vec2::new(min.x, y), Vec2::new(max.x, y), 1.0, pal::DIM.a(0.14 * strength));
    }
}

/// A number for a page's address: as Rust writes it, to nine significant figures (more than
/// for a slider's position), with nothing but digits, a point and a minus sign.
fn plain(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let figures = format!("{:.8e}", v);
    figures.parse::<f64>().map_or("0".to_string(), |r| format!("{r}"))
}

/// A number for a label or a sentence: three figures, no zeros at the end.
fn short(v: f64) -> String {
    num_short(v, 3)
}

// ----- the scene: drawing --------------------------------------------------------------------

impl Scene for Prod2 {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.film.playing || self.working() || self.look.moving || self.dragging
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some(r"the target's half-axes and $v_1$: drag them    the line $2/\eta$ on the sharpness chart: drag it    a chart over time: press on it to see that moment")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
    }

    fn link(&self) -> Option<String> {
        let opening = &TRIALS[OPENING];
        // (what is switched off or made fainter on the picture, at the end: nothing while
        // everything is on, as it was before there were switches)
        let shown = self.shown.link();
        if self.setting == opening.setting.tidy() && self.lens == opening.lens && shown.is_empty() {
            return None;
        }
        let s = &self.setting;
        let t = &s.target;
        let st = &s.start;
        Some(format!(
            "s={},{}&i={}&o={}&f={}&k={}&z={}&r={}&n={}&h={}&e={}&l={}{}",
            plain(t.s[0]),
            plain(t.s[1]),
            plain(t.turn_in),
            plain(t.turn_out),
            t.flip as u8,
            Kind::NAMES[st.kind.index()],
            plain(st.size),
            plain(st.ratio),
            st.seed,
            s.hidden,
            plain(s.eta),
            Lens::NAMES[self.lens.index()],
            shown
        ))
    }

    fn open_link(&mut self, state: &str) {
        let mut s = self.setting;
        // (a link that says nothing of the picture is one with everything on it)
        self.shown = Shown::FULL;
        for part in state.split('&') {
            let Some((key, value)) = part.split_once('=') else { continue };
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            match key {
                "s" => {
                    let v: Vec<f64> = value.split(',').filter_map(|x| x.parse::<f64>().ok()).collect();
                    if let [a, b] = v[..] {
                        s.target.s = [a, b];
                    }
                }
                "i" => s.target.turn_in = number.unwrap_or(s.target.turn_in),
                "o" => s.target.turn_out = number.unwrap_or(s.target.turn_out),
                "f" => s.target.flip = value == "1",
                "k" => {
                    if let Some(i) = Kind::NAMES.iter().position(|k| *k == value) {
                        s.start.kind = Kind::ALL[i];
                    }
                }
                "z" => s.start.size = number.unwrap_or(s.start.size),
                "r" => s.start.ratio = number.unwrap_or(s.start.ratio),
                "n" => s.start.seed = value.parse::<u64>().unwrap_or(s.start.seed),
                "h" => s.hidden = value.parse::<usize>().unwrap_or(s.hidden),
                "e" => s.eta = number.unwrap_or(s.eta),
                "l" => {
                    if let Some(i) = Lens::NAMES.iter().position(|l| *l == value) {
                        self.lens = Lens::ALL[i];
                    }
                }
                "off" | "faint" => self.shown.open(key, value),
                _ => {}
            }
        }
        self.ask(s);
        self.film.seek(self.work.horizon);
        self.snap_look();
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        self.look.moving = false;
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        self.dragging = false;
        if !tiny && !lay.compact {
            self.buttons(f, &lay);
        }
        self.advance(f.dt, f.real_dt);
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
            self.snap_look();
        }
        if tiny {
            return;
        }
        self.draw_plane(f, &lay);
        if !lay.compact {
            match self.lens {
                Lens::Strengths => self.draw_strengths(f, &lay),
                Lens::Layers => self.draw_layers(f, &lay),
                Lens::Pairs => self.draw_pairs(f, &lay),
                Lens::Loss => self.draw_loss(f, &lay),
                Lens::Sharpness => self.draw_sharpness(f, &lay),
                Lens::Kept => self.draw_kept(f, &lay),
            }
        }
        let held = self.dragging;
        self.follow(f.real_dt, held);
    }
}

impl Prod2 {
    /// The buttons over the picture: the film's, and the lenses'.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        let play = self.film.word();
        if plot::button(f, lay.film[0], play, size, false) {
            self.play();
        }
        if plot::button(f, lay.film[1], "one step", size, false) {
            self.step_once();
        }
        if plot::button(f, lay.film[2], "from the start", size, false) {
            self.restart();
        }
        let fits = Lens::ALL.iter().enumerate().all(|(k, l)| f.text_size(l.word(false), size).x + 10.0 <= lay.tabs[k].1.x - lay.tabs[k].0.x);
        for (k, lens) in Lens::ALL.into_iter().enumerate() {
            if plot::button(f, lay.tabs[k], lens.word(lay.narrow || !fits), size, self.lens == lens) {
                self.lens = lens;
            }
        }
    }

    /// The runs' lines are faint while they belong to the setting before (a hand still
    /// moving): this much of their colour is seen.
    fn seen(&self) -> f32 {
        if self.stale() {
            0.3
        } else {
            1.0
        }
    }

    /// The plane: the circle of inputs, the target's ellipse with its half-axes, the two
    /// products' ellipses and where they send v₁ and v₂; the heading over it, the key
    /// and the matrices under it.
    fn draw_plane(&mut self, f: &mut Frame, lay: &Layout) {
        let now = self.now();
        let work = &self.work;
        let shown = self.shown;
        // the heading
        let title = if lay.narrow { r"The map $P = W_1W_2$ on the circle of inputs" } else { r"What the map $P = W_1W_2$ does to the circle of inputs" };
        f.text_px(lay.head, title, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let k = (now / work.setting.eta + 1e-9).floor() as usize;
        let (d, fl) = (work.descent_record(now).unwrap_or_default(), work.flow_record(now).unwrap_or_default());
        let status = if self.stale() {
            "worked out again when the hand rests".to_string()
        } else {
            format!(r"$t = {}$, step {} of descent:  loss {} (descent), {} (flow)", num(now, 2), num_count(k), loss_text(d.loss), loss_text(fl.loss))
        };
        f.text_px(lay.head + Vec2::new(0.0, lay.big + 6.0), status, lay.small, pal::DIM, Align2::LEFT_TOP);

        let reach = self.look.ranges.get(R_PLANE).max(0.5) as f64;
        let p = Plot::new(lay.plane, [-reach, reach], [-reach, reach]);
        if p.tiny() {
            return;
        }
        p.backing(f, 4.0, 4.0, 4.0, 4.0);
        // the axes through the origin, with a tick at each whole number
        if shown.shows(Mark::Axes) {
            p.hline(f, AXES, 0.0, 1.0, pal::DIM.a(0.3), false);
            p.vline(f, AXES, 0.0, 1.0, pal::DIM.a(0.3), false);
            let whole = reach.floor() as i64;
            for i in -whole..=whole {
                if i == 0 {
                    continue;
                }
                let x = i as f64;
                plot::line_of(f, AXES, p.at(x, 0.0) - Vec2::new(0.0, 3.0), p.at(x, 0.0) + Vec2::new(0.0, 3.0), 1.0, pal::DIM.a(0.5));
                plot::line_of(f, AXES, p.at(0.0, x) - Vec2::new(3.0, 0.0), p.at(0.0, x) + Vec2::new(3.0, 0.0), 1.0, pal::DIM.a(0.5));
                if i > 0 {
                    f.text_px(p.at(x, 0.0) + Vec2::new(0.0, 5.0), format!("{i}"), lay.small - 1.0, pal::DIM.a(0.7), Align2::CENTER_TOP);
                }
            }
        }
        // the circle of inputs, and v₁ and v₂ on it (each mark taken away is drawn
        // unseen in its place: its batch keeps its count)
        let ring = |m: [f64; 4]| -> Vec<(f64, f64)> {
            (0..=120)
                .map(|i| {
                    let a = i as f64 / 120.0 * std::f64::consts::TAU;
                    let (x, y) = (a.cos(), a.sin());
                    (m[0] * x + m[1] * y, m[2] * x + m[3] * y)
                })
                .collect()
        };
        let inputs = shown.seen(Mark::Inputs);
        p.path_even(f, K_PLANE, ring([1.0, 0.0, 0.0, 1.0]), 160, 1.2, pal::DIM.a(0.7 * inputs));
        let tg: Vec<f64> = (0..5).map(|i| self.look.target.get(i) as f64).collect();
        let a_drawn = [tg[0], tg[1], tg[2], tg[3]];
        let v1 = at_angle(tg[4]);
        let v = [v1, v1.perp()];
        let send = |m: [f64; 4], q: DVec2| DVec2::new(m[0] * q.x + m[1] * q.y, m[2] * q.x + m[3] * q.y);
        let tips = [send(a_drawn, v[0]), send(a_drawn, v[1])];
        // the target: its ellipse and half-axes
        let aim = shown.seen(Mark::Target);
        p.path_even(f, K_PLANE, ring(a_drawn), 200, 2.2, TARGET.a(0.95 * aim));
        for tip in tips {
            plot::line_of(f, CURVES, p.at(0.0, 0.0), p.at(tip.x, tip.y), 1.2, TARGET.a(0.55 * aim));
        }
        for q in v {
            plot::line_of(f, CURVES, p.at(0.0, 0.0), p.at(q.x, q.y), 1.0, pal::DIM.a(0.6 * inputs));
        }
        // where v₁ and v₂ have been sent along each run, up to now
        let seen = self.seen();
        let reach_d = now / work.setting.eta;
        let reach_f = now / work.flow.every;
        let flipped = work.setting.target.flip;
        for (kk, width) in [(0usize, 1.3), (1, 1.0)] {
            let path: Vec<(f64, f64)> = work.descent.facts.iter().map(|q| (q.sends[kk].x, q.sends[kk].y)).collect();
            p.reveal(f, K_TRAIL, &path, reach_d, false, 300, width, DESCENT.a(0.4 * seen * shown.seen(Mark::DescentPaths)));
            let path: Vec<(f64, f64)> = work.flow.facts.iter().map(|q| (q.sends[kk].x, q.sends[kk].y)).collect();
            reveal_dashed(f, &p, K_TRAIL_DASH, &path, reach_f, 500, width, FLOW.a(0.35 * seen * shown.seen(Mark::FlowPaths)));
        }
        // the two products, as drawn
        let (descent, flow) = (shown.seen(Mark::Descent), shown.seen(Mark::Flow));
        let m: Vec<f64> = (0..8).map(|i| self.look.maps.get(i) as f64).collect();
        let (md, mf) = ([m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]]);
        p.path_even(f, K_PLANE, ring(md), 200, 2.2, DESCENT.a(seen * descent));
        let flow_ring: Vec<Vec2> = ring(mf).into_iter().map(|q| p.at(q.0, q.1)).collect();
        dashed_line(f, K_PLANE_DASH, &flow_ring, p.rect, f64::INFINITY, 900, 1.8, FLOW.a(0.9 * seen * flow));
        let dots: Vec<(f64, f64)> = [send(md, v[0]), send(md, v[1])].iter().map(|q| (q.x, q.y)).collect();
        p.dots(f, D_PLANE, &dots, 8.0, DESCENT.a(seen * descent));
        let dots: Vec<(f64, f64)> = [send(mf, v[0]), send(mf, v[1])].iter().map(|q| (q.x, q.y)).collect();
        p.dots(f, D_PLANE, &dots, 5.0, FLOW.a(seen * flow));
        p.dots(f, D_PLANE, &[(v[1].x, v[1].y)], 6.0, dimmed(pal::TEXT, inputs));

        // the handles: the target's half-axes, and v₁
        let mut target = self.setting.target;
        let mut changed = false;
        if let Some((x, y)) = p.handle(f, 1, tips[0].x, tips[0].y, TARGET) {
            let q = DVec2::new(x, y);
            target.s[0] = q.length().max(target.s[1]).max(S1_LEAST);
            target.turn_out = angle_of(q);
            changed = true;
        }
        if let Some((x, y)) = p.handle(f, 2, tips[1].x, tips[1].y, TARGET) {
            let q = DVec2::new(x, y);
            target.s[1] = q.length().min(target.s[0]);
            if q.length() > 1e-6 {
                target.turn_out = angle_of(q) + if target.flip { 90.0 } else { -90.0 };
            }
            changed = true;
        }
        if let Some((x, y)) = p.handle(f, 3, v[0].x, v[0].y, pal::TEXT) {
            target.turn_in = angle_of(DVec2::new(x, y));
            changed = true;
        }
        if changed {
            self.dragging = true;
            let s = Setting { target, ..self.setting };
            self.hand(s);
        }

        // the names
        let out = |q: DVec2, gap: f32| {
            let d = Vec2::new(q.x as f32, -(q.y as f32)).normalize_or(Vec2::X);
            d * gap
        };
        let named = |at: DVec2| p.at(at.x, at.y);
        // (a name taken away is drawn unseen in its place, and the others stay where they are)
        let (axes_named, vs_named) = (shown.name(Mark::Target), shown.name(Mark::Inputs));
        let mut labels = vec![
            Label::new(named(tips[0]) + out(tips[0], 12.0), Align2::CENTER_CENTER, r"$Av_1$", dimmed(TARGET, axes_named)).key("Av1").leader(named(tips[0])),
            Label::new(named(tips[1]) + out(tips[1], 12.0), Align2::CENTER_CENTER, r"$Av_2$", dimmed(TARGET, axes_named)).key("Av2").leader(named(tips[1])),
            Label::new(named(v[0]) + out(v[0], 12.0), Align2::CENTER_CENTER, r"$v_1$", dimmed(pal::TEXT, vs_named)).key("v1").leader(named(v[0])),
            Label::new(named(v[1]) + out(v[1], 12.0), Align2::CENTER_CENTER, r"$v_2$", dimmed(pal::TEXT, vs_named)).key("v2").leader(named(v[1])),
        ];
        if !lay.narrow {
            let corner = Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 6.0);
            let said = if flipped { r"the target $A$ turns the plane over: $\det A < 0$" } else { r"the target $A$: $\det A \ge 0$" };
            labels.push(Label::new(corner, Align2::LEFT_TOP, said, dimmed(TARGET.a(0.85), axes_named)).key("det"));
        }
        self.look.moving |= self.look.labels[L_PLANE].place(f, p.rect, lay.small, K_LEADERS, labels);

        // the key, and the matrices
        if lay.key_width > 0.0 && shown.shows(Mark::Words) {
            let key = r"green: the target $A$    cyan: gradient descent's $P$    dashed: gradient flow's    dots: where $v_1$ and $v_2$ go, and their paths";
            wrapped_px(f, lay.key, lay.key_width, key, lay.small, pal::DIM);
        }
        if let Some((at, width)) = lay.mats.filter(|_| shown.shows(Mark::Matrices)) {
            self.draw_matrices(f, at, width, lay.small);
        }
    }

    /// W₁, W₂ and their product as numbers (descent's, at the film's moment), and the target.
    fn draw_matrices(&self, f: &mut Frame, at: Vec2, width: f32, size: f32) {
        let now = self.now();
        let work = &self.work;
        let pick = |run: &Run, x: f64| -> (Mat, Mat) {
            let i = (x.floor().max(0.0) as usize).min(run.weights.len().saturating_sub(1));
            run.weights.get(i).cloned().unwrap_or_else(|| work.start.clone())
        };
        let rows = |m: &Mat, c: Color| -> Vec<Vec<(String, Color)>> { (0..m.rows).map(|i| (0..m.cols).map(|j| (num(m.get(i, j), 2), c)).collect()).collect() };
        let widest = 5;
        let name_w = f.text_size("descent", size).x.max(f.text_size("flow", size).x) + 12.0;
        let row_h = size + 6.0 + matrix_size(2, 2, widest, size).y + 10.0;
        let shade = if self.stale() { 0.4 } else { 1.0 };
        for (r, (word, (w1, w2), color)) in [("descent", pick(&work.descent, now / work.setting.eta), DESCENT), ("flow", pick(&work.flow, now / work.flow.every), FLOW)].into_iter().enumerate() {
            let y = at.y + r as f32 * row_h;
            f.text_px(Vec2::new(at.x, y + size + 6.0 + 0.5 * matrix_size(2, 2, widest, size).y), word, size, color.a(shade), Align2::LEFT_CENTER);
            let p = w1.times(&w2);
            let parts: [(&str, Mat, Color); 3] = [(r"$W_1$", w1, OUTER), (r"$W_2$", w2, INNER), (r"$= P$", p, color)];
            let mut x = at.x + name_w;
            for (k, (name, m, c)) in parts.iter().enumerate() {
                let sz = matrix_size(m.rows, m.cols, widest, size);
                if x + sz.x > at.x + width {
                    break;
                }
                f.text_px(Vec2::new(x, y), *name, size, *c, Align2::LEFT_TOP);
                hud_matrix(f, Vec2::new(x, y + size + 6.0), &rows(m, c.a(shade)), widest, size, c.a(0.8 * shade));
                x += sz.x + if k == 1 { 22.0 } else { 10.0 };
            }
            if r == 0 {
                // the target, at the end of the first row where there is room
                let a = self.setting.target.matrix();
                let sz = matrix_size(2, 2, widest, size);
                let ax = (at.x + width - sz.x).max(x + 16.0);
                if ax + sz.x <= at.x + width {
                    f.text_px(Vec2::new(ax, y), r"target $A$", size, TARGET, Align2::LEFT_TOP);
                    hud_matrix(f, Vec2::new(ax, y + size + 6.0), &rows(&a, TARGET), widest, size, TARGET.a(0.8));
                }
            }
        }
    }
}

/// A loss for a sentence or a label: to three figures, as a power of ten where small.
fn loss_text(v: f64) -> String {
    if !v.is_finite() {
        "?".into()
    } else if v == 0.0 || v >= 1e-3 {
        num_sig(v, 3)
    } else {
        format!("${}$", num_sig(v, 2))
    }
}

// ----- the lenses ------------------------------------------------------------------------------

/// A chart of the lens: its title's place and its rectangle.
struct Slot {
    title: Vec2,
    rect: Rect,
}

impl Prod2 {
    /// The lens's heading and the line under it; then `shares` of the rest for charts,
    /// one under another, each with its title above it and its axis below.
    /// (`foot`: words written at the lens's foot, under its charts.)
    #[allow(clippy::too_many_arguments)]
    fn lens_slots(&self, f: &mut Frame, lay: &Layout, title: &str, sub: &str, shares: &[f32], foot: &str) -> Vec<Slot> {
        let r = lay.lens;
        let width = r.1.x - r.0.x;
        f.text_px(r.0, title, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let at = r.0 + Vec2::new(0.0, lay.big + 6.0);
        // (the sentences keep their room when they are taken away: the charts stay put)
        let words = self.shown.shows(Mark::Words);
        let used = if words { wrapped_px(f, at, width, sub, lay.small, pal::DIM) } else { wrapped_px_height(f, width, sub, lay.small) };
        let mut y = at.y + used + 8.0;
        let below = if foot.is_empty() { 0.0 } else { wrapped_px_height(f, width, foot, lay.small) + 6.0 };
        if below > 0.0 && words {
            wrapped_px(f, Vec2::new(r.0.x, r.1.y - below + 6.0), width, foot, lay.small, pal::DIM);
        }
        let (left, right) = (r.0.x + 40.0, r.1.x - 10.0);
        let (title_h, axis_h) = (lay.text + 12.0, if lay.narrow { 30.0 } else { 34.0 });
        let room = (r.1.y - below - y - shares.len() as f32 * (title_h + axis_h)).max(20.0);
        let total: f32 = shares.iter().sum();
        let mut out = Vec::new();
        for share in shares {
            let h = room * share / total.max(1e-6);
            out.push(Slot { title: Vec2::new(r.0.x + 2.0, y), rect: (Vec2::new(left, y + title_h), Vec2::new(right, y + title_h + h)) });
            y += title_h + h + axis_h;
        }
        out
    }

    /// A time chart: its backing, title, axes, the film's moment, and the chart.
    /// (`log`: y is in powers of ten, and the axis is named so.)
    #[allow(clippy::too_many_arguments)]
    fn time_chart(&mut self, f: &mut Frame, lay: &Layout, slot: &Slot, y: [f64; 2], y_goal: [f64; 2], title: &str, axis: usize, log: bool) -> Plot {
        let horizon = self.look.ranges.get(R_TIME) as f64;
        let p = Plot::new(slot.rect, [0.0, horizon.max(1e-3)], y);
        if p.tiny() {
            return p;
        }
        p.backing(f, 38.0, 30.0, 4.0, 6.0);
        f.text_px(slot.title, title, lay.text, pal::TEXT, Align2::LEFT_TOP);
        let grid = self.shown.seen(Mark::Grid);
        if grid > 0.0 {
            y_grid(f, &p, grid);
        }
        if self.shown.shows(Mark::Axes) {
            self.look.axes[axis].x(f, &p, [0.0, self.work.horizon], "time $t$", lay.small);
            if log {
                self.look.axes[axis + 1].log_y(f, &p, y_goal, "", lay.small);
            } else {
                self.look.axes[axis + 1].y(f, &p, y_goal, "", lay.small);
            }
        }
        // the film's moment
        let now = self.now();
        let x = p.px_x(now).max(p.rect.0.x).min(p.rect.1.x);
        plot::line_of(f, K_NOW, Vec2::new(x, p.rect.0.y), Vec2::new(x, p.rect.1.y), 1.0, pal::WHITE.a(0.22));
        self.scrub(f, &p);
        p
    }

    /// Pressing on a time chart shows that moment (and pauses the film).
    fn scrub(&mut self, f: &mut Frame, p: &Plot) {
        let Some(at) = plot::pointer(f) else { return };
        if plot::within(at, p.rect, 0.0) {
            f.handles.capture();
            if f.ptr.down && !f.handles.dragging() && !f.handles.on_handle() && !self.dragging {
                let t = p.x_at(at.x).max(0.0).min(self.work.horizon);
                self.film.pause();
                self.film.seek(t);
            }
        }
    }

    /// A series of descent's (one value a step) up to the film's moment: every step's
    /// value joined to the next (a value that swings from step to step shows as a zigzag;
    /// a run that swings is one of a long step, and so of few steps), as many points as
    /// two to a pixel across, which hold still as the film reveals them.
    fn descent_line(&self, f: &mut Frame, p: &Plot, values: &[f64], width: f32, color: Color) {
        let eta = self.work.setting.eta;
        let pts: Vec<(f64, f64)> = values.iter().enumerate().map(|(i, v)| (i as f64 * eta, *v)).collect();
        let n = ((2.0 * p.width()) as usize).clamp(120, 1600);
        p.reveal(f, K_DESCENT, &pts, self.now() / eta, false, n, width, color.a(color.0[3] as f32 / 255.0 * self.seen() * self.shown.seen(Mark::Descent)));
    }

    /// A series of the flow's, dashed, up to the film's moment.
    fn flow_line(&self, f: &mut Frame, p: &Plot, values: &[f64], width: f32, color: Color) {
        let every = self.work.flow.every;
        let pts: Vec<(f64, f64)> = values.iter().enumerate().map(|(i, v)| (i as f64 * every, *v)).collect();
        let n = ((3.0 * p.width()) as usize).clamp(200, 2400);
        reveal_dashed(f, p, K_FLOW, &pts, self.now() / every, n, width, color.a(color.0[3] as f32 / 255.0 * self.seen() * self.shown.seen(Mark::Flow)));
    }

    /// A level across a chart, dashed, named at its right end: one of the target's marks.
    /// (The levels have their batch to themselves, and go all together.)
    fn level(&self, f: &mut Frame, p: &Plot, y: f64, color: Color) {
        if self.shown.shows(Mark::Target) {
            p.hline(f, K_LEVELS, y, 1.2, color, true);
        }
    }

    fn place(&mut self, f: &mut Frame, which: usize, within: Rect, size: f32, labels: Vec<Label>) {
        self.look.moving |= self.look.labels[which].place(f, within, size, K_LEADERS, labels);
    }

    /// A label at the end of a line drawn up to the film's moment: at its tip.
    fn tip_label(p: &Plot, t: f64, v: f64, text: String, color: Color, key: (&'static str, usize)) -> Label {
        let at = p.at(t, v);
        Label::new(at + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, text, color).key(key).or(at + Vec2::new(6.0, 4.0), Align2::LEFT_TOP).leader(at)
    }

    /// When each mode's strength first reaches half its sₖ, along descent and along the
    /// flow (None where it does not within the horizon).
    fn halves(&self) -> [[Option<f64>; 2]; 2] {
        let w = &self.work;
        let s = w.setting.target.s;
        std::array::from_fn(|k| {
            if s[k] <= 0.0 {
                return [None, None];
            }
            [first_reaching(&w.descent.series(|q| q.strength[k]), w.descent.every, 0.5 * s[k]), first_reaching(&w.flow.series(|q| q.strength[k]), w.flow.every, 0.5 * s[k])]
        })
    }

    fn draw_strengths(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.work.setting.target.s;
        let sub = match (lay.narrow, self.work.lined, self.work.reference) {
            (true, _, _) => r"Strength of mode $k$: $u_k^\top P v_k$. Wide and faint: the reference (see Words).",
            (false, _, false) => r"The strength of mode $k$ is $u_k^\top P v_k$: how much of the target's $k$-th direction the map holds. (No reference curves: this start is neither small nor lined up with the target.)",
            (false, true, _) => r"The strength of mode $k$ is $u_k^\top P v_k$: how much of the target's $k$-th direction the map holds. Wide and faint: each mode's own pair of numbers (the scene with two numbers), which is exactly what it does.",
            (false, false, true) => r"The strength of mode $k$ is $u_k^\top P v_k$: how much of the target's $k$-th direction the map holds. Wide and faint: the run of the start's growing part alone (Words, in the panel).",
        };
        let foot = if self.work.done() {
            let h = self.halves();
            let when = |v: Option<f64>| v.map_or("not within the horizon".to_string(), |t| format!("$t = {}$", num(t, 2)));
            format!("Half learned, along the flow and along descent: mode 1 at {} and {}; mode 2 at {} and {}.", when(h[0][1]), when(h[0][0]), when(h[1][1]), when(h[1][0]))
        } else {
            String::new()
        };
        let slots = self.lens_slots(f, lay, "One direction after the other", sub, &[0.6, 0.4], &foot);
        let (y, goal) = (self.range(R_STRENGTH), self.range_goal(R_STRENGTH));
        let p = self.time_chart(f, lay, &slots[0], y, goal, r"strengths $u_1^\top P v_1$ and $u_2^\top P v_2$", 0, false);
        if !p.tiny() {
            for k in 0..2 {
                self.level(f, &p, s[k], TARGET.a(0.8));
            }
            let now = self.now();
            let w = &self.work;
            let shown = self.shown;
            let every = w.flow.every;
            for k in 0..2 {
                let pts: Vec<(f64, f64)> = w.ref_flow[k].iter().enumerate().map(|(i, v)| (i as f64 * every, *v)).collect();
                let shade = if w.reference { 0.3 * self.seen() * shown.seen(Mark::Reference) } else { 0.0 };
                p.reveal(f, K_REF, &pts, now / every, false, 320, 7.0, REF.a(shade));
            }
            let mut labels = Vec::new();
            for k in 0..2 {
                let d = w.descent.series(|q| q.strength[k]);
                let fl = w.flow.series(|q| q.strength[k]);
                self.descent_line(f, &p, &d, 1.8, DESCENT);
                self.flow_line(f, &p, &fl, 1.6, FLOW);
                let v = w.descent_at(now).map_or(0.0, |q| q.strength[k]);
                labels.push(Self::tip_label(&p, now, v, format!("mode {}", k + 1), dimmed(DESCENT, shown.name(Mark::Descent)), ("mode", k)));
            }
            for k in 0..2 {
                let at = p.at(p.x[1], s[k]);
                let color = dimmed(TARGET, shown.name(Mark::Target));
                labels.push(Label::new(at + Vec2::new(-4.0, -3.0), Align2::RIGHT_BOTTOM, format!("$s_{} = {}$", k + 1, short(s[k])), color).key(("s", k)).or(at + Vec2::new(-4.0, 3.0), Align2::RIGHT_TOP));
            }
            self.place(f, L_TOP, p.rect, lay.small, labels);
        }
        let (y, goal) = (self.range(R_SV), self.range_goal(R_SV));
        let q = self.time_chart(f, lay, &slots[1], y, goal, r"the map's own singular values $\sigma_1(P) \ge \sigma_2(P)$", 2, false);
        if !q.tiny() {
            for k in 0..2 {
                self.level(f, &q, s[k], TARGET.a(0.8));
            }
            let w = &self.work;
            for k in 0..2 {
                let d = w.descent.series(|r| r.sv[k]);
                let fl = w.flow.series(|r| r.sv[k]);
                self.descent_line(f, &q, &d, 1.6, DESCENT);
                self.flow_line(f, &q, &fl, 1.4, FLOW);
            }
        }
    }

    /// When all three angles are under 5° for good, along the flow.
    fn lined_from(&self) -> Option<f64> {
        let w = &self.work;
        let n = w.flow.facts.len();
        if n == 0 || !w.flow.complete() {
            return None;
        }
        let fine = |q: &Facts| q.angle.iter().all(|a| a.is_finite() && *a < 5.0);
        if !fine(&w.flow.facts[n - 1]) {
            return None;
        }
        let last_bad = w.flow.facts.iter().rposition(|q| !fine(q));
        Some(last_bad.map_or(0.0, |i| (i + 1) as f64 * w.flow.every))
    }

    fn draw_layers(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.work.setting.target.s;
        let sub = if lay.narrow {
            r"The layers' singular values; the angles between the directions they read and write along."
        } else {
            r"Above, each layer's singular values. Below, three angles: between the input direction $W_2$ reads most and $v_1$ (pink); the hidden direction $W_2$ writes along most and the one $W_1$ reads most (white); the output direction $W_1$ writes along most and $u_1$ (blue)."
        };
        let foot = match self.lined_from() {
            Some(t) => {
                let at = self.work.flow_record(t).map_or(f64::NAN, |q| q.strength[0]);
                format!(r"Along the flow all three angles are under 5° from $t = {}$ on, when the first strength is ${}$ of its {}.", num(t, 2), num_sig(at, 2), short(s[0]))
            }
            None if self.work.flow.complete() => "Along the flow the angles do not all settle under 5° within the horizon (where two of a layer's singular values are equal, its directions are not settled at all, and no angle is drawn).".to_string(),
            None => String::new(),
        };
        let slots = self.lens_slots(f, lay, "The two layers pull each other into line", sub, &[0.5, 0.5], &foot);
        let (y, goal) = (self.range(R_LAYERS), self.range_goal(R_LAYERS));
        let p = self.time_chart(f, lay, &slots[0], y, goal, r"singular values of $W_1$ (blue, wide) and $W_2$ (pink)", 4, false);
        if !p.tiny() {
            for k in 0..2 {
                self.level(f, &p, s[k].sqrt(), TARGET.a(0.6));
            }
            let w = &self.work;
            for k in 0..w.setting.hidden.min(2) {
                for (outer, color, width) in [(true, OUTER, 3.4), (false, INNER, 1.5)] {
                    let d = w.descent.series(|r| if outer { r.outer[k] } else { r.inner[k] });
                    let fl = w.flow.series(|r| if outer { r.outer[k] } else { r.inner[k] });
                    self.descent_line(f, &p, &d, width, color);
                    self.flow_line(f, &p, &fl, 1.4, color);
                }
            }
            let mut labels = Vec::new();
            for k in 0..2 {
                let at = p.at(p.x[1], s[k].sqrt());
                let color = dimmed(TARGET, self.shown.name(Mark::Target));
                labels.push(Label::new(at + Vec2::new(-4.0, -3.0), Align2::RIGHT_BOTTOM, format!(r"$\sqrt{{s_{}}}$", k + 1), color).key(("root", k)).or(at + Vec2::new(-4.0, 3.0), Align2::RIGHT_TOP));
            }
            self.place(f, L_TOP, p.rect, lay.small, labels);
        }
        let q = self.time_chart(f, lay, &slots[1], [0.0, 92.0], [0.0, 90.0], "angles (degrees)", 6, false);
        if !q.tiny() {
            let w = &self.work;
            for (i, color) in [(0usize, INNER), (1, MIDDLE), (2, OUTER)] {
                let d = w.descent.series(|r| r.angle[i]);
                let fl = w.flow.series(|r| r.angle[i]);
                self.descent_line(f, &q, &d, 1.6, color);
                self.flow_line(f, &q, &fl, 1.4, color);
            }
        }
    }

    fn draw_pairs(&mut self, f: &mut Frame, lay: &Layout) {
        let w = &self.work;
        let s = w.setting.target.s;
        let sub = match (lay.narrow, w.lined) {
            (true, _) => r"Each mode as the pair $(|W_1^\top u_k|, \pm|W_2 v_k|)$; green: its floor $xy = s_k$.",
            (false, true) => r"Lined up with the target, each mode passes through a hidden unit of its own: $|W_1^\top u_k|$ and $|W_2 v_k|$ are then exactly the two weights of the scene with two numbers, with the slope $s_k$, moving on the hyperbola the flow keeps (purple) to their floor $xy = s_k$ (green).",
            (false, false) => r"Each mode as the pair $(|W_1^\top u_k|, \pm|W_2 v_k|)$, the sign the strength's. From a start out of line this is a shadow of a path in all the weights' dimensions: since $xy \ge |u_k^\top P v_k|$, with equality only when the mode's two hidden patterns are in line, the point can come to rest on its floor $xy = s_k$ (green) only once they are.",
        };
        let foot = if w.lined {
            r"Under gradient flow $x^2 - y^2$ stays as it starts, for a lined-up start: the purple hyperbola. A step of descent multiplies it by $1 - \eta^2 r^2$, $r$ the mode's residual: while $0 < |\eta r| < \sqrt2$ it shrinks in size, so a mode that settles on its floor with no step of $|\eta r| \ge \sqrt2$ on the way ends on a flatter part of it than the flow, or, from a balanced start, on the same point."
        } else {
            ""
        };
        let slots = self.lens_slots(f, lay, "Each mode as a pair of numbers", sub, &[1.0], "");
        let slot = &slots[0];
        let [y0, y1] = self.range(R_PAIRS);
        let goal = self.range_goal(R_PAIRS);
        let shown = self.shown;
        // (square: as many units across as up; the words under it)
        let (min, max) = slot.rect;
        let width = lay.lens.1.x - lay.lens.0.x;
        let below = if foot.is_empty() { 0.0 } else { wrapped_px_height(f, width, foot, lay.small) + 4.0 };
        let side = (max.x - min.x).min(max.y - min.y - below).max(10.0);
        let rect = (min, min + Vec2::splat(side));
        if !foot.is_empty() && shown.shows(Mark::Words) {
            wrapped_px(f, Vec2::new(lay.lens.0.x, rect.1.y + 34.0), width, foot, lay.small, pal::DIM);
        }
        let p = Plot::new(rect, [0.0, y1 - y0], [y0, y1]);
        if p.tiny() {
            return;
        }
        p.backing(f, 38.0, 30.0, 4.0, 6.0);
        f.text_px(slot.title, r"across: in $W_1$, $|W_1^\top u_k|$;  up: in $W_2$, $\pm|W_2 v_k|$", lay.text, pal::TEXT, Align2::LEFT_TOP);
        if shown.shows(Mark::Axes) {
            p.hline(f, AXES, 0.0, 1.0, pal::DIM.a(0.4), false);
            self.look.axes[8].x(f, &p, [0.0, goal[1] - goal[0]], "", lay.small);
            self.look.axes[9].y(f, &p, goal, "", lay.small);
        }
        // the floors, xy = sₖ (the floors and the hyperbolas share a batch: one taken
        // away is drawn unseen in its place)
        let span = p.x[1];
        for k in 0..2 {
            let pts: Vec<(f64, f64)> = (1..=200).map(|i| span * i as f64 / 200.0).map(|x| (x, s[k] / x)).collect();
            p.path_even(f, K_FLOORS, pts, 200, 1.6, TARGET.a(if s[k] > 0.0 { 0.8 * shown.seen(Mark::Target) } else { 0.0 }));
        }
        // the hyperbolas the flow keeps, for a lined-up start
        let w = &self.work;
        for k in 0..2 {
            let st = w.descent.facts.first().map_or([0.0, 0.0], |q| q.pair[k]);
            let delta = st[0] * st[0] - st[1] * st[1];
            let pts: Vec<(f64, f64)> = (0..=200)
                .map(|i| {
                    let y = y0 + (y1 - y0) * i as f64 / 200.0;
                    ((delta + y * y).max(0.0).sqrt(), y)
                })
                .collect();
            p.path_even(f, K_FLOORS, pts, 200, 1.2, KEPT.a(if w.lined { 0.6 * shown.seen(Mark::Kept) } else { 0.0 }));
        }
        let now = self.now();
        let (descent, flow) = (self.seen() * shown.seen(Mark::Descent), self.seen() * shown.seen(Mark::Flow));
        let mut dots = Vec::new();
        let mut labels = Vec::new();
        for k in 0..2 {
            let d: Vec<(f64, f64)> = w.descent.facts.iter().map(|q| (q.pair[k][0], q.pair[k][1])).collect();
            let fl: Vec<(f64, f64)> = w.flow.facts.iter().map(|q| (q.pair[k][0], q.pair[k][1])).collect();
            p.reveal(f, K_DESCENT, &d, now / w.setting.eta, false, 320, 1.8, DESCENT.a(descent));
            reveal_dashed(f, &p, K_FLOW, &fl, now / w.flow.every, 900, 1.5, FLOW.a(flow));
            let q = w.descent_at(now).unwrap_or_default().pair[k];
            dots.push((q[0], q[1]));
            let at = p.at(q[0], q[1]);
            let color = dimmed(DESCENT, shown.name(Mark::Descent));
            labels.push(Label::new(at + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, format!("mode {}", k + 1), color).key(("mode", k)).or(at + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM).leader(at));
        }
        p.dots(f, D_PAIRS, &dots, 9.0, DESCENT.a(descent));
        for k in 0..2 {
            if s[k] > 0.0 {
                let x = (s[k] / (0.8 * y1)).min(0.92 * span);
                let at = p.at(x, s[k] / x);
                let color = dimmed(TARGET, shown.name(Mark::Target));
                labels.push(Label::new(at + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER, format!("$xy = s_{} = {}$", k + 1, short(s[k])), color).key(("floor", k)));
            }
        }
        self.place(f, L_TOP, p.rect, lay.small, labels);
    }

    fn draw_loss(&mut self, f: &mut Frame, lay: &Layout) {
        let w = &self.work;
        let s = w.setting.target.s;
        let h = w.setting.hidden;
        let levels = plateaus(&s, h);
        let sub = if lay.narrow {
            r"The loss (logarithmic), and the levels where learning can pause."
        } else if h >= 2 {
            r"The loss $\tfrac12\|P - A\|^2$ on a logarithmic scale, with the levels where learning can pause: nothing learned, $\tfrac12(s_1^2 + s_2^2)$; the first mode alone, $\tfrac12 s_2^2$; everything, 0."
        } else {
            // (one hidden unit holds one mode at most: zero loss is out of reach, and not drawn)
            r"The loss $\tfrac12\|P - A\|^2$ on a logarithmic scale, with the levels where learning can pause: nothing learned, $\tfrac12(s_1^2 + s_2^2)$; the first mode alone, $\tfrac12 s_2^2$."
        };
        let foot = self.loss_words();
        let slots = self.lens_slots(f, lay, "Stairs in the loss", sub, &[1.0], &foot);
        let (y, goal) = (self.range(R_LOSS), self.range_goal(R_LOSS));
        let p = self.time_chart(f, lay, &slots[0], y, goal, "loss", 10, true);
        if p.tiny() {
            return;
        }
        let mut labels = Vec::new();
        for (i, l) in levels.iter().enumerate() {
            if *l > 0.0 {
                self.level(f, &p, l.log10(), TARGET.a(0.8));
                let at = p.at(p.x[1], l.log10());
                let said = match i {
                    0 => format!(r"nothing learned: ${}$", short(*l)),
                    1 => format!(r"the first mode alone: $\tfrac12 s_2^2 = {}$", short(*l)),
                    _ => format!("${}$", short(*l)),
                };
                let color = dimmed(TARGET, self.shown.name(Mark::Target));
                labels.push(Label::new(at + Vec2::new(-4.0, -3.0), Align2::RIGHT_BOTTOM, said, color).key(("level", i)).or(at + Vec2::new(-4.0, 3.0), Align2::RIGHT_TOP));
            }
        }
        let w = &self.work;
        let d = w.descent.series(|q| q.loss.max(1e-300).log10());
        let fl = w.flow.series(|q| q.loss.max(1e-300).log10());
        self.descent_line(f, &p, &d, 1.8, DESCENT);
        self.flow_line(f, &p, &fl, 1.6, FLOW);
        self.place(f, L_TOP, p.rect, lay.small, labels);
    }

    /// The sentences under the loss chart: the saddle's curvatures, and the dwell.
    fn loss_words(&self) -> String {
        let w = &self.work;
        let s = w.setting.target.s;
        let mut out = String::new();
        if !w.saddle.is_empty() {
            let shown: Vec<String> = w.saddle.iter().map(|c| num(if c.abs() < 1e-9 { 0.0 } else { *c }, 2)).collect();
            out += &format!(r"At the balanced saddle that holds the first mode alone the curvatures are {}: ", shown.join(", "));
            let negative = w.saddle.iter().filter(|c| **c < -1e-9).count();
            out += &match negative {
                0 => "none negative. ".to_string(),
                1 => format!(r"one is negative, $-s_2 = {}$, and along it a small push grows like $e^{{s_2 t}}$ under the flow. ", num(-s[1], 2)),
                n => format!(r"{n} are negative, each $-s_2 = {}$. ", num(-s[1], 2)),
            };
        } else {
            out += r"With one hidden unit the map holds one mode at most: the least loss it can reach is $\tfrac12 s_2^2$, a minimum, not a saddle. ";
        }
        if w.flow.complete() && s[1] > 0.0 {
            if let Some((a, b)) = dwell(&w.flow.series(|q| q.loss), w.flow.every, 0.5 * s[1] * s[1]) {
                out += &format!(r"This run's flow stays within 10 % of $\tfrac12 s_2^2$ from $t = {}$ to ${}$.", num(a, 2), num(b, 2));
            }
        }
        out
    }

    fn draw_sharpness(&mut self, f: &mut Frame, lay: &Layout) {
        let w = &self.work;
        let s = w.setting.target.s;
        let eta = w.setting.eta;
        let sub = if lay.narrow {
            r"The sharpness $S$ (solid: descent; dashed: flow) against $2/\eta$ (yellow: drag it)."
        } else {
            r"The sharpness $S$, the largest curvature of the loss (solid: descent; dashed: flow), against $2/\eta$ (yellow: drag it). At zero loss $S = \sigma_1(W_1)^2 + \sigma_1(W_2)^2 \ge 2s_1$, so with a step over $1/s_1$ no point of zero loss is flat enough for descent to settle at."
        };
        let foot = self.sharp_words();
        let slots = self.lens_slots(f, lay, "How sharp the end is, and the step", sub, &[1.0], &foot);
        let (y, goal) = (self.range(R_SHARP), self.range_goal(R_SHARP));
        let p = self.time_chart(f, lay, &slots[0], y, goal, r"sharpness $S$", 12, false);
        if p.tiny() {
            return;
        }
        self.level(f, &p, 2.0 * s[0], TARGET.a(0.7));
        let limit = 2.0 / eta;
        let shown = self.shown;
        if shown.shows(Mark::Limit) {
            p.hline(f, MARKS, limit, 1.6, LIMIT, false);
        }
        let w = &self.work;
        let d = w.descent.series(|q| q.sharp);
        let fl = w.flow.series(|q| q.sharp);
        self.descent_line(f, &p, &d, 1.8, CURVATURE);
        self.flow_line(f, &p, &fl, 1.6, CURVATURE);
        // 2/η: a handle at the chart's right end
        let mut eta_new = None;
        if limit <= p.y[1] {
            if let Some((_, y)) = p.handle(f, 4, p.x[1], limit, LIMIT) {
                eta_new = Some(2.0 / y.max(2.0 / ETA_MOST));
            }
        }
        let mut labels = Vec::new();
        let (at, said) = if limit <= p.y[1] {
            (p.at(p.x[1], limit), format!(r"$2/\eta = {}$", short(limit)))
        } else {
            (Vec2::new(p.rect.1.x, p.rect.0.y), format!(r"$2/\eta = {}$, above the chart", short(limit)))
        };
        labels.push(Label::new(at + Vec2::new(-14.0, -4.0), Align2::RIGHT_BOTTOM, said, dimmed(LIMIT, shown.name(Mark::Limit))).key("limit").or(at + Vec2::new(-14.0, 4.0), Align2::RIGHT_TOP));
        let at = p.at(0.0, 2.0 * s[0]);
        let color = dimmed(TARGET, shown.name(Mark::Target));
        labels.push(Label::new(at + Vec2::new(4.0, -3.0), Align2::LEFT_BOTTOM, format!(r"$2s_1 = {}$: the flattest zero-loss map", short(2.0 * s[0])), color).key("flattest").or(at + Vec2::new(4.0, 3.0), Align2::LEFT_TOP));
        let now = self.now();
        let v = w.descent_at(now).map_or(0.0, |q| q.sharp);
        let said = w.descent_record(now).map_or(0.0, |q| q.sharp);
        labels.push(Self::tip_label(&p, now, v, format!("$S = {}$", num(said, 2)), dimmed(CURVATURE, shown.name(Mark::Descent)), ("tip", 0)));
        self.place(f, L_TOP, p.rect, lay.small, labels);
        if let Some(e) = eta_new {
            self.dragging = true;
            let s = Setting { eta: e, ..self.setting };
            self.hand(s);
        }
    }

    /// The sentences under the sharpness chart: where each run ends.
    fn sharp_words(&self) -> String {
        let w = &self.work;
        if !w.done() {
            return String::new();
        }
        let (d, fl) = (w.descent.last(), w.flow.last());
        let ends = |q: &Facts| format!(r"$S = {}$, the loss {}", num(q.sharp, 2), loss_text(q.loss));
        let mut out = format!("At the horizon: the flow at {}; ", ends(&fl));
        out += &match w.descent.thrown {
            Some(k) => format!("descent thrown off after {} steps.", num_count(k)),
            None => format!("descent at {}.", ends(&d)),
        };
        // (and where the flow's is least on the way, if it dips below where it starts)
        if let (Some((t, least)), Some(first)) = (w.dip.flatten(), w.flow.facts.first()) {
            if least < 0.95 * first.sharp {
                out += &format!(r" On the way the flow's is least, ${}$, at $t = {}$.", num(least, 2), num(t, 2));
            }
        }
        out
    }

    /// The power of ten the imbalance's entries are written in (1 where they are not small).
    fn kept_unit(&self) -> f64 {
        let [lo, hi] = self.range_goal(R_KEPT);
        let most = lo.abs().max(hi.abs());
        if most > 0.0 && most < 0.05 {
            10f64.powf(most.log10().floor())
        } else {
            1.0
        }
    }

    fn draw_kept(&mut self, f: &mut Frame, lay: &Layout) {
        let h = self.work.setting.hidden;
        let sub = if lay.narrow {
            r"The imbalance $D = W_1^\top W_1 - W_2 W_2^\top$: kept by the flow, changed by each step."
        } else {
            r"The imbalance $D = W_1^\top W_1 - W_2 W_2^\top$ ($h \times h$), entry by entry: the flow keeps it (dashed, flat); each step of descent changes it by $\eta^2(W_2 G^\top G W_2^\top - W_1^\top G G^\top W_1)$, $G = P - A$."
        };
        let foot = self.kept_words();
        let slots = self.lens_slots(f, lay, "What the flow keeps", sub, &[0.55, 0.45], &foot);
        let unit = self.kept_unit();
        let (y, goal) = (self.range(R_KEPT), self.range_goal(R_KEPT));
        let title = if unit == 1.0 { "entries of the imbalance".to_string() } else { format!(r"entries of the imbalance, in units of ${}$", num_short(unit, 1)) };
        let p = self.time_chart(f, lay, &slots[0], [y[0] / unit, y[1] / unit], [goal[0] / unit, goal[1] / unit], &title, 14, false);
        if !p.tiny() {
            let w = &self.work;
            let names = kept_names(h);
            let now = self.now();
            let mut labels = Vec::new();
            let color = dimmed(KEPT, self.shown.name(Mark::Descent));
            for (i, name) in names.iter().enumerate() {
                let d = w.descent.series(|q| q.kept[i] / unit);
                let fl = w.flow.series(|q| q.kept[i] / unit);
                self.descent_line(f, &p, &d, 1.6, KEPT);
                self.flow_line(f, &p, &fl, 1.4, KEPT);
                let v = w.descent_at(now).map_or(0.0, |q| q.kept[i] / unit);
                labels.push(Self::tip_label(&p, now, v, name.clone(), color, ("entry", i)));
            }
            self.place(f, L_TOP, p.rect, lay.small, labels);
        }
        // the total change over the run against the step
        let slot = &slots[1];
        let [y0, y1] = self.range(R_SWEEP);
        let p = Plot::new(slot.rect, [-2.05, 0.05], [y0, y1]);
        if p.tiny() {
            return;
        }
        let shown = self.shown;
        p.backing(f, 38.0, 30.0, 4.0, 6.0);
        f.text_px(slot.title, r"its total change over the run, $\|D_{\mathrm{end}} - D_0\|$, for each step", lay.text, pal::TEXT, Align2::LEFT_TOP);
        if shown.shows(Mark::Axes) {
            self.look.axes[15].log_x(f, &p, [-2.05, 0.05], r"the step $\eta$", lay.small);
            self.look.axes[13].log_y(f, &p, self.range_goal(R_SWEEP), "", lay.small);
        }
        let w = &self.work;
        let pts: Vec<(f64, f64)> = SWEEP.iter().zip(&w.sweep).filter(|(_, c)| c.is_finite() && **c > 0.0).map(|(e, c)| (e.log10(), c.log10())).collect();
        let mut all = pts.clone();
        all.resize(SWEEP.len(), (f64::NAN, f64::NAN));
        p.dots(f, D_SWEEP, &all, 7.0, KEPT);
        // a line in proportion to η through the shortest step's
        let guide = pts.first().map_or([(-2.05, y0), (0.05, y0)], |&(x, y)| [(-2.05, y + (-2.05 - x)), (0.05, y + (0.05 - x))]);
        p.path_even(f, K_FLOORS, guide, 60, 1.0, pal::DIM.a(if pts.is_empty() { 0.0 } else { 0.7 * shown.seen(Mark::Reference) }));
        let eta = w.setting.eta;
        let c = w.descent_change();
        let mine = if c.is_finite() && c > 0.0 && w.descent.complete() { (eta.log10(), c.log10()) } else { (f64::NAN, f64::NAN) };
        // (this run's dot shares its batch with the others: taken away, it is drawn unseen)
        p.dots(f, D_SWEEP, &[mine], 11.0, dimmed(DESCENT, shown.seen(Mark::Descent)));
        if shown.shows(Mark::Descent) {
            p.vline(f, MARKS, eta.log10(), 1.0, DESCENT.a(0.5), false);
        }
        if let Some(&(x, y)) = pts.first() {
            let at = p.at(x, y);
            let labels = vec![Label::new(at + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM, r"grey: in proportion to $\eta$", dimmed(pal::DIM, shown.name(Mark::Reference))).key("guide")];
            self.place(f, L_LOW, p.rect, lay.small, labels);
        }
    }

    /// The sentences under the imbalance's charts.
    fn kept_words(&self) -> String {
        let w = &self.work;
        if !w.done() {
            return String::new();
        }
        let (a, b) = (w.flow.facts.first(), w.flow.facts.last());
        let flow = match (a, b) {
            (Some(a), Some(b)) => a.kept.iter().zip(&b.kept).map(|(x, y)| (y - x).abs()).fold(0.0, f64::max),
            _ => f64::NAN,
        };
        let d = w.descent_change();
        let said = if d.is_finite() { format!("${}$", num_sig(d, 2)) } else { "beyond measure (thrown off)".to_string() };
        format!(r"Over this run descent changes it by {said} in all; the flow's entries move by at most ${}$, rounding. Below: from the same start, one run of descent for each step. Each step changes $D$ by $\eta^2$ times something, and a run to the same time takes $t/\eta$ steps: for short steps the total grows in proportion to $\eta$, unless it is 0, as from a balanced start lined up with the target (the dots are then rounding).", num_sig(flow, 1))
    }
}

// ----- the panel ------------------------------------------------------------------------------

impl Prod2 {
    fn panel(&mut self, ui: &mut egui::Ui) {
        // (The controls come first, then what to try, then what the scene measures, and the
        // reading matter is at the foot: this is a bench to explore with, and its controls
        // should be at hand without scrolling past paragraphs.)
        let mut s = self.setting;
        ui::section(ui, "The target map");
        let t = &mut s.target;
        let mut v = t.s[0] as f32;
        let mut changed = false;
        if ui::slider(ui, "$s_1$", &mut v, S1_LEAST as f32..=S_MOST as f32) {
            t.s[0] = v as f64;
            t.s[1] = t.s[1].min(t.s[0]);
            changed = true;
        }
        let mut v = t.s[1] as f32;
        if ui::slider(ui, "$s_2$", &mut v, 0.0..=S_MOST as f32) {
            t.s[1] = (v as f64).min(t.s[0]);
            changed = true;
        }
        let mut v = t.turn_in as f32;
        if ui::slider(ui, r"$v_1$, degrees", &mut v, -180.0..=180.0) {
            t.turn_in = v as f64;
            changed = true;
        }
        let mut v = t.turn_out as f32;
        if ui::slider(ui, r"$u_1$, degrees", &mut v, -180.0..=180.0) {
            t.turn_out = v as f64;
            changed = true;
        }
        let mut flip = t.flip;
        if ui::checkbox(ui, &mut flip, r"a flip: $u_2$ the other way, $\det A < 0$").changed() {
            t.flip = flip;
            changed = true;
        }
        if let Some(k) = ui::buttons(ui, &PRESETS.map(|p| p.0)) {
            s.target = PRESETS[k].1;
            changed = true;
        }
        if changed {
            self.hand(s);
        }

        let mut s = self.setting;
        ui::section(ui, "The start");
        let mut kind = s.start.kind.index();
        if ui::choice(ui, &["out of line", "lined up", "the wrong side"], &mut kind) {
            s.start.kind = Kind::ALL[kind];
            self.ask(s);
            self.film.seek(self.work.horizon);
        }
        let mut s = self.setting;
        let mut v = s.start.size as f32;
        let mut changed = false;
        if ui::slider_log(ui, "size", &mut v, SIZE_LEAST as f32..=SIZE_MOST as f32) {
            s.start.size = v as f64;
            changed = true;
        }
        let mut v = s.start.ratio as f32;
        if ui::slider_log(ui, r"$W_1$ against $W_2$", &mut v, (1.0 / RATIO_MOST) as f32..=RATIO_MOST as f32) {
            s.start.ratio = v as f64;
            changed = true;
        }
        if changed {
            self.hand(s);
        }
        if ui.button(ui::label_text(ui, "another start (out of line)", 12.5, None, false)).clicked() {
            let mut s = self.setting;
            s.start.seed = (s.start.seed + 1) % 1000;
            self.ask(s);
            self.film.seek(self.work.horizon);
        }

        let mut s = self.setting;
        ui::section(ui, "The hidden width and the step");
        let mut h = s.hidden - 1;
        if ui::choice(ui, &[r"$h = 1$", r"$h = 2$", r"$h = 3$"], &mut h) {
            s.hidden = h + 1;
            self.ask(s);
            self.film.seek(self.work.horizon);
        }
        let mut s = self.setting;
        let mut v = s.eta as f32;
        if ui::slider_log(ui, r"step $\eta$", &mut v, ETA_LEAST as f32..=ETA_MOST as f32) {
            s.eta = v as f64;
            self.hand(s);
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

        // every kind of thing on the picture, each with a switch of its own (folded away
        // at first: the picture opens with everything on it)
        if bench::fold(ui, "On the picture", false, &self.shown.note()) {
            let sh = &mut self.shown;
            bench::option(ui, &mut sh.descent, OPT_DESCENT);
            bench::option(ui, &mut sh.flow, OPT_FLOW);
            bench::fade(ui, &mut sh.paths, &mut sh.paths_strength, OPT_PATHS);
            bench::option(ui, &mut sh.target, OPT_TARGET);
            bench::option(ui, &mut sh.inputs, OPT_INPUTS);
            bench::fade(ui, &mut sh.reference, &mut sh.reference_strength, OPT_REFERENCE);
            bench::option(ui, &mut sh.kept, OPT_KEPT);
            bench::option(ui, &mut sh.limit, OPT_LIMIT);
            bench::option(ui, &mut sh.axes, OPT_AXES);
            bench::fade(ui, &mut sh.grid, &mut sh.grid_strength, OPT_GRID);
            bench::option(ui, &mut sh.names, OPT_NAMES);
            bench::option(ui, &mut sh.words, OPT_WORDS);
            bench::option(ui, &mut sh.matrices, OPT_MATRICES);
            match ui::buttons(ui, &["everything", "a bare picture"]) {
                Some(0) => self.shown = Shown::FULL,
                Some(1) => self.shown = Shown::BARE,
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
        ui::note(ui, r"Two layers in a row, $y = W_1 W_2 x$, with $x$ and $y$ points of the plane: $W_2$ acts first, $W_1$ second (many texts number the layers the other way). Their product $P = W_1W_2$ is a map of the plane, fitted to a target map $A$. With inputs of unit covariance (an assumption) the loss is the squared distance between the two maps, entry by entry:");
        ui::equation(ui, r"L = \tfrac12 \|W_1 W_2 - A\|^2");
        ui::note(ui, r"Gradient descent takes steps of length $\eta$; gradient flow is the path those steps trace as $\eta$ shrinks to nothing (dashed). Both start from the same weights, and share one time axis: step $k$ is at $t = k\eta$.");

        ui::section(ui, "The controls");
        ui::term(ui, "The target map:", r"$A = s_1 u_1 v_1^\top + s_2 u_2 v_2^\top$: it sends the input direction $v_k$ to $s_k u_k$. Set it with the sliders, or drag the tips of the green ellipse's half-axes, and $v_1$ on the circle.");
        ui::term(ui, "The start:", r"out of line: independent normal entries of spread the size (times the balance in $W_1$, over it in $W_2$). Lined up: each mode through a hidden unit of its own. The wrong side: lined up but with the second mode turned round, so that the start turns the plane over where $A$ does not, or the other way round, and a little out of line.");
        ui::term(ui, "The hidden width $h$:", r"$W_2$ is $h \times 2$ and $W_1$ is $2 \times h$. A width of 1 is a narrow middle: the map has rank 1.");
        ui::term(ui, r"The step $\eta$:", r"the length of gradient descent's steps; the flow does not depend on it. It can also be set by dragging the yellow line $2/\eta$ on the sharpness chart.");
        ui::term(
            ui,
            "On the picture:",
            r#"a part of the panel, folded away until its heading is clicked, with a switch for each kind of thing drawn: each rule's marks, the paths of $v_1$ and $v_2$, the target's marks, the circle of inputs, the reference curves, the hyperbolas the flow keeps, the line $2/\eta$, the axes, the grid, the names, the sentences and the matrices. The paths, the reference curves and the grid have a slider beside theirs that makes them fainter. The button "a bare picture" leaves the two rules' paths, their moving points and the handles; "everything" brings the rest back. An experiment leaves the switches as they are, but turns on what its words point at."#,
        );

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TARGET, r"green: the target $A$, its ellipse and half-axes $Av_k = s_k u_k$; the levels $s_k$; the floors"),
                (DESCENT, r"cyan: gradient descent; its product $P$ on the circle, and where it sends $v_1$ and $v_2$"),
                (FLOW, "white, dashed: gradient flow, from the same start"),
                (REF, "wide and faint: what each mode's pair of numbers does (exact for a lined-up start), or the start's growing part alone"),
                (OUTER, r"blue: $W_1$, the layer that acts second"),
                (INNER, r"pink: $W_2$, the layer that acts first"),
                (CURVATURE, "orange: the sharpness"),
                (LIMIT, r"yellow: $2/\eta$"),
                (KEPT, r"purple: the imbalance, what the flow keeps"),
            ],
        );

        ui::section(ui, "Words");
        ui::term(ui, "Mode:", r"one of the target's directions: $A$ sends $v_k$ to $s_k u_k$, with $v_1 \perp v_2$, $u_1 \perp u_2$ and $s_1 \ge s_2 \ge 0$ its singular values.");
        ui::term(ui, "Strength:", r"$u_k^\top P v_k$, how much of mode $k$ the map holds, measured in the target's own directions: $s_k$ when it is learned, negative on the wrong side.");
        ui::term(ui, "Singular values of $P$:", r"$\sigma_1 \ge \sigma_2 \ge 0$, the half-axes of $P$'s ellipse, in $P$'s own directions: not the strengths, until $P$'s directions are the target's.");
        ui::term(ui, "The floor:", "the weights where the loss is least; with a hidden width of 2 or more, every factoring of $A$ as $W_1W_2$.");
        ui::term(ui, "Saddle:", "a point where the gradient is 0 that is not a minimum: some direction leads down.");
        ui::term(ui, "Sharpness $S$:", "the largest second derivative of the loss along any direction: the largest eigenvalue of its Hessian, the matrix of its second derivatives.");
        ui::term(ui, "The imbalance:", r"$D = W_1^\top W_1 - W_2 W_2^\top$; the flow keeps it, entry by entry.");
        ui::term(ui, "Lined up:", r"a start whose layers carry each mode through a hidden unit of its own; each mode is then a pair of numbers, $(w_1, w_2)$ of the scene with two weights, with the slope $s_k$.");
        ui::term(ui, "Growing part:", r"from a start near 0, the part that grows: $W_1 = UC^\top$, $W_2 = CV^\top$, with $C$'s columns $c_k = \tfrac12(W_1^\top u_k + W_2 v_k)$; its product is $UMV^\top$, $M = C^\top C$, and $\dot M = \Sigma M + M\Sigma - 2M^2$, $\Sigma = \operatorname{diag}(s_1, s_2)$. It starts with $p_1 = |c_1|^2$ of the first mode; once the first is learned, the second moves as a balanced pair that started from $p_2 = |c_2|^2 - (c_1 \cdot c_2)^2/|c_1|^2$, the squared length of the part of $c_2$ at right angles to $c_1$ (for $s_1 > s_2$ and a small start).");
        ui::see_also(
            ui,
            &[
                ("prod1", "two numbers, $y = w_1 w_2 x$: the pair each mode is"),
                ("prodn", "matrices of any size"),
                ("linmap2", "a map of the plane, its ellipse and its singular values"),
                ("eostoy", "a step too long for the place: the bounce and the slide"),
            ],
        );
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let w = &self.work;
        let now = self.now();
        ui::readout(ui, "moment shown", format!("$t = {}$ of ${}$", num(now, 2), num(w.horizon, 2)));
        if let (Some(d), Some(fl)) = (w.descent_record(now), w.flow_record(now)) {
            ui::readout_colored(ui, "strengths, descent", format!("${}$, ${}$", num(d.strength[0], 3), num(d.strength[1], 3)), DESCENT);
            ui::readout_colored(ui, "strengths, flow", format!("${}$, ${}$", num(fl.strength[0], 3), num(fl.strength[1], 3)), FLOW);
            ui::readout_colored(ui, "loss, descent", loss_text(d.loss), DESCENT);
            ui::readout_colored(ui, "loss, flow", loss_text(fl.loss), FLOW);
            ui::readout_colored(ui, "sharpness, descent", num(d.sharp, 3), CURVATURE);
        }
        ui::readout_colored(ui, r"$2/\eta$", num(2.0 / w.setting.eta, 3), LIMIT);
        ui::readout_colored(ui, r"$2s_1$", num(2.0 * w.setting.target.s[0], 3), TARGET);
        if w.done() && w.reference {
            let gap = |run: &Run, refs: &[Vec<f64>; 2]| (0..2).map(|k| run.facts.iter().zip(&refs[k]).map(|(q, r)| (q.strength[k] - r).abs()).fold(0.0, f64::max)).fold(0.0, f64::max);
            ui::readout(ui, "largest gap from the reference, descent", format!("${}$", num_sig(gap(&w.descent, &w.ref_descent), 2)));
            ui::readout(ui, "largest gap from the reference, flow", format!("${}$", num_sig(gap(&w.flow, &w.ref_flow), 2)));
        }
        if !w.lined && w.reference {
            ui::readout(ui, r"$M_0 = C^\top C$ at the start", format!("${}$", bmatrix(&[[w.m0[0][0], w.m0[0][1]], [w.m0[1][0], w.m0[1][1]]], 6)));
        }
    }
}

// ----- tests ----------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene as an experiment sets it up, its runs finished.
    fn run(k: usize) -> Prod2 {
        let mut s = Prod2::create();
        s.set_up(k);
        s.work.finish();
        s
    }

    /// The waits of the balanced pairs that stand for each mode: ln(sₖ/pₖ − 1)/(2sₖ), with
    /// p₁ = |g₁|² and p₂ = |g₂|² less its part along g₁.
    fn waits(w: &Work) -> [f64; 2] {
        let m = w.m0;
        let s = w.setting.target.s;
        let p = [m[0][0], (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / m[0][0]];
        [0, 1].map(|k| (s[k] / p[k] - 1.0).ln() / (2.0 * s[k]))
    }

    fn halves(w: &Work) -> [[Option<f64>; 2]; 2] {
        let s = w.setting.target.s;
        std::array::from_fn(|k| [first_reaching(&w.descent.series(|q| q.strength[k]), w.descent.every, 0.5 * s[k]), first_reaching(&w.flow.series(|q| q.strength[k]), w.flow.every, 0.5 * s[k])])
    }

    fn gap(run: &Run, refs: &[Vec<f64>; 2]) -> f64 {
        (0..2).map(|k| run.facts.iter().zip(&refs[k]).map(|(q, r)| (q.strength[k] - r).abs()).fold(0.0, f64::max)).fold(0.0, f64::max)
    }

    /// The experiment's caption says this.
    fn says(k: usize, text: &str) {
        assert!(TRIALS[k].caption.contains(text), "experiment {k} does not say {text:?}: {}", TRIALS[k].caption);
    }

    /// Where a series changes sign first, by the straight line between the records.
    fn sign_change(values: &[f64], every: f64) -> Option<f64> {
        values.windows(2).position(|q| q[0].signum() != q[1].signum()).map(|i| (i as f64 + values[i] / (values[i] - values[i + 1])) * every)
    }

    fn matrix(q: &Facts) -> Mat {
        Mat::from_rows(&[&[q.map[0], q.map[1]], &[q.map[2], q.map[3]]])
    }

    #[test]
    fn one_direction_then_the_other() {
        let s = run(0);
        let w = &s.work;
        assert_eq!((s.lens, w.setting.hidden, w.setting.eta, w.setting.start.size), (Lens::Strengths, 2, 0.1, 0.01));
        let h = halves(w);
        let said = [h[0][1], h[1][1], h[0][0], h[1][0]].map(|v| num(v.unwrap(), 2));
        assert_eq!(said, ["2.24", "7.26", "2.41", "7.42"]);
        assert_eq!(waits(w).map(|v| num(v, 2)), ["2.24", "7.26"]);
        says(0, "half learned at $t = 2.24$, the second at $t = 7.26$");
        says(0, "2.41 and 7.42");
        says(0, ": 2.24 and 7.26");
        // a needle first: when the first mode is half learned, the map's second singular
        // value is under a hundredth of its first, and its long axis is within 2° of u₁
        let q = w.flow_at(h[0][1].unwrap()).unwrap();
        assert!(q.sv[1] < 0.01 * q.sv[0], "{:?}", q.sv);
        let d = matrix(&q).svd();
        let u1 = w.setting.target.u()[0];
        assert!(angle_between(&d.u.column(0), &[u1.x, u1.y]) < 2.0);
        // the loss rests near ½s₂² between the two (within 10 % for two time units)
        let (a, b) = dwell(&w.flow.series(|q| q.loss), w.flow.every, 0.18).unwrap();
        assert!(a > h[0][1].unwrap() && b < h[1][1].unwrap() && b - a >= 2.0, "{a} {b}");
        // there, a saddle: one curvature negative, −s₂
        let negative: Vec<f64> = w.saddle.iter().copied().filter(|c| *c < -1e-9).collect();
        assert!(negative.len() == 1 && (negative[0] + 0.6).abs() < 1e-9, "{:?}", w.saddle);
        // within a ten-thousandth of the growing part's run, along both
        assert!(gap(&w.flow, &w.ref_flow) < 1e-4 && gap(&w.descent, &w.ref_descent) < 1e-4);
        says(0, "within 0.0001");
        // and both learn everything
        assert!(w.flow.last().loss < 1e-8 && w.descent.last().loss < 1e-8);
    }

    #[test]
    fn equal_sizes_both_at_once() {
        let s = run(1);
        let w = &s.work;
        assert_eq!((s.lens, w.setting.target.s, w.setting.start), (Lens::Strengths, [1.2, 1.2], TRIALS[0].setting.start));
        // a turn by 45°, stretched by 1.2
        let a = w.setting.target.matrix();
        let c = 1.2 * std::f64::consts::FRAC_1_SQRT_2;
        assert!((a.get(0, 0) - c).abs() < 1e-12 && (a.get(0, 1) + c).abs() < 1e-12 && (a.get(1, 0) - c).abs() < 1e-12 && (a.get(1, 1) - c).abs() < 1e-12);
        // the eigenvalues of M₀, and the waits they give against the singular values' own
        let m = w.m0;
        let (mid, half) = (0.5 * (m[0][0] + m[1][1]), (0.25 * (m[0][0] - m[1][1]).powi(2) + m[0][1].powi(2)).sqrt());
        let lambda = [mid + half, mid - half];
        assert_eq!(lambda.map(|l| num_sig(l, 2)), [r"3.2 \times 10^{-4}", r"7.9 \times 10^{-5}"]);
        let predicted = lambda.map(|l| (1.2 / l - 1.0).ln() / 2.4);
        let measured: Vec<f64> = (0..2).map(|k| first_reaching(&w.flow.series(|q| q.sv[k]), w.flow.every, 0.6).unwrap()).collect();
        for k in 0..2 {
            assert!((measured[k] - predicted[k]).abs() < 0.002, "{measured:?} {predicted:?}");
        }
        assert_eq!([num(measured[0], 2), num(measured[1], 2), num(measured[1] - measured[0], 2)], ["3.42", "4.01", "0.59"]);
        says(1, "$t = 3.42$ and $4.01$");
        says(1, "0.59 apart");
        // the first experiment's two, for comparison
        let first = run(0);
        let h = halves(&first.work);
        let apart = h[1][1].unwrap() - h[0][1].unwrap();
        assert_eq!(num(apart, 2), "5.02");
        says(1, "put 5.02 between");
        // the map's first input direction from t = 2 on
        let dir = |q: &Facts| matrix(q).svd().v.column(0);
        let end = dir(&w.flow.last());
        let end_angle = angle_of(DVec2::new(end[0], end[1])).rem_euclid(180.0);
        assert_eq!(num(end_angle, 0), "46");
        for (i, q) in w.flow.facts.iter().enumerate() {
            if i as f64 * w.flow.every >= 2.0 - 1e-9 {
                assert!(angle_between(&dir(q), &end) < 0.2, "at {}", i as f64 * w.flow.every);
            }
        }
        says(1, "within 0.2° of 46°");
    }

    #[test]
    fn lined_up_two_pairs_of_numbers() {
        let s = run(2);
        let w = &s.work;
        assert!(w.lined && s.lens == Lens::Pairs);
        let start = w.flow.facts[0].pair;
        for k in 0..2 {
            assert!((start[k][0] - 0.4).abs() < 1e-12 && (start[k][1] - 0.1).abs() < 1e-12);
        }
        says(2, "$(0.4, 0.1)$");
        let delta = 0.4f64 * 0.4 - 0.1 * 0.1;
        assert_eq!(num(delta, 2), "0.15");
        // the flow keeps x² − y² on each mode's pair
        for q in &w.flow.facts {
            for k in 0..2 {
                assert!((q.pair[k][0].powi(2) - q.pair[k][1].powi(2) - delta).abs() < 1e-8);
            }
        }
        // where each ends: the pair's own end, and the run's
        let said: Vec<String> = (0..2)
            .map(|k| {
                let end = Pair::new(w.setting.target.s[k], 1.0).flow_end([0.4, 0.1]);
                let last = w.flow.last().pair[k];
                assert_eq!((num(end[0], 2), num(end[1], 2)), (num(last[0], 2), num(last[1], 2)));
                format!("$({}, {})$", num(end[0], 2), num(end[1], 2))
            })
            .collect();
        assert_eq!(said, ["$(1.44, 1.39)$", "$(0.82, 0.73)$"]);
        says(2, "$xy = 2$ at $(1.44, 1.39)$");
        says(2, "$xy = 0.6$ at $(0.82, 0.73)$");
        // on the pairs' own curves
        assert!(gap(&w.flow, &w.ref_flow) < 1e-9 && gap(&w.descent, &w.ref_descent) < 1e-12, "{} {}", gap(&w.flow, &w.ref_flow), gap(&w.descent, &w.ref_descent));
    }

    #[test]
    fn the_turn_before_the_growth() {
        let s = run(3);
        let w = &s.work;
        assert_eq!((s.lens, w.setting.start.size), (Lens::Layers, 0.001));
        let a = w.flow.facts[0].angle;
        assert_eq!(a.map(|v| num(v, 0)), ["48", "39", "70"]);
        says(3, "reads 48° away");
        says(3, "70° away");
        says(3, "39° apart");
        let t = s.lined_from().unwrap();
        let then = w.flow_at(t).unwrap().strength[0];
        assert_eq!((num(t, 2), num_sig(then, 2)), ("2.00".to_string(), "0.0018".to_string()));
        says(3, "from $t = 2.00$ on, while the first strength is still 0.0018");
        let half = halves(w)[0][1].unwrap();
        assert_eq!(num(half, 2), "3.75");
        says(3, "only at $t = 3.75$");
        let apart = w.flow.facts.iter().map(|q| (q.outer[0] - q.inner[0]).abs()).fold(0.0, f64::max);
        assert!(apart < 0.002, "{apart}");
        says(3, "never more than 0.002 apart");
    }

    #[test]
    fn a_large_start() {
        let s = run(4);
        let w = &s.work;
        assert_eq!((s.lens, w.setting.start.size), (Lens::Sharpness, 0.7));
        let first = w.flow.facts[0];
        assert_eq!((num(first.strength[0], 2), num(first.strength[1], 2), num(first.loss, 2)), ("0.96".to_string(), "0.32".to_string(), "1.58".to_string()));
        let below = first_reaching(&w.flow.series(|q| q.loss), w.flow.every, 0.01).unwrap();
        assert_eq!(num(below, 2), "1.12");
        says(4, "strengths 0.96 and 0.32");
        says(4, "from 1.58 to below 0.01 by $t = 1.12$");
        // no pause near ½s₂²
        assert!(dwell(&w.flow.series(|q| q.loss), w.flow.every, 0.18).is_none_or(|(a, b)| b - a < 0.1));
        let (fl, d) = (w.flow.last(), w.descent.last());
        assert!(fl.loss < 1e-7 && d.loss < 1e-7);
        assert!((fl.sharp - (fl.outer[0].powi(2) + fl.inner[0].powi(2))).abs() < 1e-5);
        assert_eq!([num(fl.sharp, 2), num(fl.outer[0], 2), num(fl.inner[0], 2), num(d.sharp, 2)], ["4.50", "1.81", "1.11", "4.51"]);
        says(4, r"$\sigma_1(W_1) = 1.81$ and $\sigma_1(W_2) = 1.11$: $S = \sigma_1(W_1)^2 + \sigma_1(W_2)^2 = 4.50$ (4.51 under descent)");
        // and a small start ends at 2s₁
        assert_eq!(num(run(0).work.flow.last().sharp, 2), "4.00");
    }

    #[test]
    fn a_narrow_middle() {
        let mut s = run(5);
        let w = &s.work;
        assert_eq!((s.lens, w.setting.hidden), (Lens::Loss, 1));
        assert!(w.flow.facts.iter().all(|q| q.sv[1].abs() < 1e-12), "rank 1");
        assert_eq!(num(halves(w)[0][1].unwrap(), 2), "3.43");
        says(5, "half at $t = 3.43$");
        let end = w.flow.last();
        assert!((end.loss - 0.18).abs() < 1e-4, "{}", end.loss);
        // towards the best map of rank 1: nearer at the horizon than half way, and there
        // in the end (the library's flow, much further on)
        let best = w.modes.truncated(1);
        let far = |q: &Facts| matrix(q).plus(&best, -1.0).square().sqrt();
        assert!(far(&end) < 0.01 && far(&end) < far(w.flow_at(0.5 * w.horizon).as_ref().unwrap()));
        let (w1, w2) = w.flow.weights.last().unwrap().clone();
        let (f1, f2) = w.task.flow(&w1, &w2, 60.0);
        assert!(f1.times(&f2).plus(&best, -1.0).square().sqrt() < 1e-6);
        // with equal sizes, as a hand would set them: the input direction of the growing part
        let mut st = s.setting;
        st.target.s = [1.2, 1.2];
        s.hand(st);
        s.advance(0.0, 0.3);
        s.work.finish();
        let w = &s.work;
        assert_eq!(w.setting.target.s, [1.2, 1.2]);
        let q = w.flow.last();
        assert!((q.loss - 0.72).abs() < 1e-6, "{}", q.loss);
        let d = matrix(&q).svd();
        let end = angle_of(DVec2::new(d.v.get(0, 0), d.v.get(1, 0))).rem_euclid(180.0);
        let g = growing_part(&w.start.0, &w.start.1, &w.modes);
        let v = w.setting.target.v();
        let lean = v[0] * g.get(0, 0) + v[1] * g.get(0, 1);
        assert!((end - angle_of(lean).rem_euclid(180.0)).abs() < 0.1, "{end} {}", angle_of(lean));
        assert_eq!(num(end, 0), "92");
        // (and it does not keep that direction all the way: the start's own is another)
        let p0 = w.start.0.times(&w.start.1).svd();
        let begin = angle_of(DVec2::new(p0.v.get(0, 0), p0.v.get(1, 0))).rem_euclid(180.0);
        assert_eq!(num(begin, 0), "136");
        says(5, "92°, where $v_1$ is at 15° (it starts at 136°)");
    }

    /// The flow's curve and its least sharpness do not depend on descent's step: its
    /// records are never more than `FLOW_APART` apart, and the least is searched for
    /// between them.
    #[test]
    fn the_flows_dip_does_not_depend_on_the_step() {
        let (short, long, large) = (run(0), run(6), run(4));
        for s in [&short, &long, &large] {
            assert!(s.work.flow.every <= FLOW_APART + 1e-12, "{}", s.work.flow.every);
        }
        let dip = |s: &Prod2| s.work.dip.flatten().unwrap();
        // the same start and target, with steps of 0.1 and 0.55
        assert_eq!((short.work.setting.start, short.work.setting.target), (long.work.setting.start, long.work.setting.target));
        let (a, b) = (dip(&short), dip(&long));
        assert!((a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6, "{a:?} {b:?}");
        assert_eq!((num(b.1, 2), num(b.0, 2)), ("1.34".to_string(), "2.08".to_string()));
        assert!(long.sharp_words().contains("least, $1.34$, at $t = 2.08$"), "{}", long.sharp_words());
        let c = dip(&large);
        assert_eq!((num(c.1, 2), num(c.0, 2)), ("4.01".to_string(), "0.32".to_string()));
    }

    #[test]
    fn a_step_no_minimum_can_hold() {
        let s = run(6);
        let w = &s.work;
        assert_eq!((s.lens, w.setting.eta), (Lens::Sharpness, 0.55));
        assert_eq!((num(2.0 / 0.55, 2), num(1.0 / 0.6, 2)), ("3.64".to_string(), "1.67".to_string()));
        says(6, r"2/\eta = 3.64$");
        says(6, "$1/s_2 = 1.67$");
        // (the floor of a pair with slope s is no flatter than 2s anywhere: with η = 0.55
        // the first's is too sharp everywhere, and the second's is flat enough near its middle)
        let (first, second) = (Pair::new(2.0, 1.0), Pair::new(0.6, 1.0));
        assert!(0.55 * first.floor_sharpness(0.0) > 2.0 && 0.55 * second.floor_sharpness(0.0) < 2.0);
        let fl = w.flow.last();
        assert!(fl.loss < 1e-8);
        assert_eq!(num(fl.sharp, 2), "4.00");
        says(6, "ends at $S = 4.00$");
        // descent: the second mode learned, the first hopping between two values
        let n = w.descent.facts.len();
        let (a, b, c) = (w.descent.facts[n - 3], w.descent.facts[n - 2], w.descent.facts[n - 1]);
        assert!((c.strength[1] - 0.6).abs() < 1e-5 && (b.strength[1] - 0.6).abs() < 1e-4);
        assert!(a.map.iter().zip(&c.map).all(|(x, y)| (x - y).abs() < 1e-4), "not a hop between two");
        let mut two = [b.strength[0], c.strength[0]];
        two.sort_by(f64::total_cmp);
        let mut losses = [b.loss, c.loss];
        losses.sort_by(f64::total_cmp);
        assert_eq!([num(two[0], 2), num(two[1], 2), num(losses[0], 2), num(losses[1], 2)], ["1.33", "2.49", "0.12", "0.23"]);
        says(6, "between strengths 1.33 and 2.49, the loss 0.12 and 0.23");
        // as the first mode's own pair of numbers does with this step
        match Pair::new(2.0, 1.0).fate([0.01, 0.01], 0.55, 100_000) {
            crate::math::product::Fate::Hops { a, b } => {
                let mut p = [a[0] * a[1], b[0] * b[1]];
                p.sort_by(f64::total_cmp);
                assert_eq!([num(p[0], 2), num(p[1], 2)], ["1.33", "2.49"]);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_flip_from_the_wrong_side() {
        let s = run(7);
        let w = &s.work;
        let a = w.setting.target.matrix();
        let det_a = a.get(0, 0) * a.get(1, 1) - a.get(0, 1) * a.get(1, 0);
        let first = w.flow.facts[0];
        assert_eq!([num(det_a, 1), num_sig(first.det, 2), num(first.strength[1], 2)], ["−1.2", "0.039", "−0.20"]);
        says(7, r"$\det A = -1.2$");
        says(7, r"$\det P = 0.039$");
        says(7, "$-0.20$");
        let dets = w.flow.series(|q| q.det);
        assert_eq!(dets.windows(2).filter(|q| q[0].signum() != q[1].signum()).count(), 1);
        // the moment det P = 0, to a millionth: halving the record's stretch, by the library's flow
        let i = dets.windows(2).position(|q| q[0].signum() != q[1].signum()).unwrap();
        let (w1, w2) = &w.flow.weights[i];
        let det_at = |t: f64| {
            let (a, b) = w.task.flow(w1, w2, t);
            let p = a.times(&b);
            p.get(0, 0) * p.get(1, 1) - p.get(0, 1) * p.get(1, 0)
        };
        let (mut lo, mut hi) = (0.0, w.flow.every);
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            if det_at(mid).signum() == dets[i].signum() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t = i as f64 * w.flow.every + 0.5 * (lo + hi);
        println!("det P = 0 at {t}");
        let z = sign_change(&w.flow.series(|q| q.strength[1]), w.flow.every).unwrap();
        assert!((t - z).abs() < 0.01 && z < t && num(z, 2) == "1.03", "{z}");
        says(7, "a moment before, at 1.03");
        assert_eq!(num(t, 2), "1.04");
        says(7, "at $t = 1.04$ under the flow");
        let d = w.descent.series(|q| q.strength[1]);
        let k = d.windows(2).position(|q| q[0].signum() != q[1].signum()).unwrap();
        assert_eq!((num(k as f64 * 0.1, 1), num((k + 1) as f64 * 0.1, 1)), ("1.0".to_string(), "1.1".to_string()));
        says(7, "between $t = 1.0$ and $1.1$");
        assert_eq!(num(halves(w)[1][1].unwrap(), 2), "3.01");
        says(7, "half at $t = 3.01$");
        let end = w.flow.last();
        assert!(end.det < 0.0 && (end.strength[0] - 2.0).abs() < 1e-6 && (end.strength[1] - 0.6).abs() < 1e-3);
    }

    /// At any point of zero loss the sharpness is σ₁(W₁)² + σ₁(W₂)² (the library's fact),
    /// and that is at least 2s₁: s₁ = ‖W₁W₂‖ ≤ σ₁(W₁)σ₁(W₂) ≤ ½(σ₁(W₁)² + σ₁(W₂)²), with
    /// equality only when the two are equal and their product is s₁.
    #[test]
    fn at_zero_loss_the_sharpness_is_at_least_2s1() {
        let mut rng = Rng::new(9);
        for target in [STRETCH, Target { s: [1.2, 1.2], ..STRETCH }, Target { s: [2.5, 0.0], flip: true, ..STRETCH }] {
            let modes = target.modes();
            let task = Task::whitened(&target.matrix());
            for h in [2usize, 3] {
                for trial in 0..6 {
                    // a factoring of A: lined up, then mixed by an invertible matrix in the middle
                    let root: Vec<f64> = target.s.iter().map(|v| v.sqrt()).collect();
                    let split = [1.0, 1.7, 0.5][trial % 3];
                    let a: Vec<f64> = root.iter().map(|r| r * split).collect();
                    let b: Vec<f64> = root.iter().map(|r| r / split).collect();
                    let (w1, w2) = aligned(&modes, &a, &b, h);
                    let mix = if trial < 3 { Mat::identity(h) } else { Mat::random(h, h, 0.3, &mut rng).plus(&Mat::identity(h), 1.5) };
                    let inv = Mat::from_fn(h, h, |i, j| {
                        // (the inverse by solving for each column)
                        let mut m = mix.at.clone();
                        let mut e = vec![0.0; h];
                        e[j] = 1.0;
                        crate::math::linalg::solve(&mut m, &mut e, h).map_or(f64::NAN, |x| x[i])
                    });
                    let (m1, m2) = (w1.times(&mix), inv.times(&w2));
                    assert!(m1.times(&m2).plus(&target.matrix(), -1.0).square().sqrt() < 1e-12);
                    let sharp = task.curvatures(&m1, &m2)[0];
                    let bound = m1.singular_values()[0].powi(2) + m2.singular_values()[0].powi(2);
                    assert!((sharp - bound).abs() < 1e-8 * bound, "{sharp} {bound}");
                    assert!(sharp >= 2.0 * target.s[0] - 1e-9, "{sharp}");
                    if trial == 0 {
                        assert!((sharp - 2.0 * target.s[0]).abs() < 1e-9, "the even split: {sharp}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_flow_keeps_the_imbalance_and_descent_changes_it_in_proportion_to_the_step() {
        let s = run(4);
        let w = &s.work;
        let (a, b) = (w.flow.facts[0].kept, w.flow.last().kept);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-8));
        // over a run to the same time, the total change divided by η settles as η shrinks
        let ratio: Vec<f64> = [0.0025, 0.005, 0.01].iter().map(|e| w.change_of_imbalance(*e) / e).collect();
        assert!((ratio[0] / ratio[2] - 1.0).abs() < 0.05 && (ratio[0] / ratio[1] - 1.0).abs() < 0.025, "{ratio:?}");
        // a balanced start lined up with the target keeps it under descent too
        let mut lined = Prod2::create();
        let st = Setting { start: Start { kind: Kind::LinedUp, size: 0.1, ratio: 1.0, seed: 1 }, ..TRIALS[0].setting };
        lined.ask(st);
        lined.work.finish();
        assert!(lined.work.descent_change() < 1e-12);
    }

    #[test]
    fn a_link_leads_back_to_its_state() {
        let mut s = Prod2::create();
        assert_eq!(s.link(), None);
        let st = Setting {
            target: Target { s: [1.7, 0.45], turn_in: -30.0, turn_out: 125.0, flip: true },
            start: Start { kind: Kind::WrongSide, size: 0.03, ratio: 2.5, seed: 17 },
            hidden: 3,
            eta: 0.3,
        };
        s.ask(st);
        s.lens = Lens::Kept;
        let link = s.link().unwrap();
        assert!(link.chars().all(|c| c.is_ascii_alphanumeric() || "-._,=&".contains(c)), "{link}");
        let mut t = Prod2::create();
        t.open_link(&link);
        assert_eq!((t.setting, t.lens), (s.setting, s.lens));
        // what cannot be read is left as it was
        let mut u = Prod2::create();
        u.open_link("s=x&h=9&e=nan&k=none&l=nothing&zz");
        assert_eq!(u.setting.hidden, 3);
        assert_eq!(u.setting.target, TRIALS[0].setting.target);
    }

    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let s = Prod2::create();
        assert_eq!((s.setting, s.lens), (TRIALS[OPENING].setting.tidy(), TRIALS[OPENING].lens));
        assert!(s.film.playing);
    }

    /// A setting worked out to the end: every number drawn or read is finite (an angle
    /// may be NaN, which is not drawn), and nothing panics.
    fn finite_throughout(st: Setting) {
        let mut s = Prod2::create();
        s.ask(st);
        s.work.finish();
        let w = &s.work;
        assert!(w.horizon.is_finite() && w.horizon > 0.0);
        for q in w.descent.facts.iter().chain(&w.flow.facts) {
            assert!(q.loss.is_finite() && q.map.iter().all(|v| v.is_finite()) && q.strength.iter().all(|v| v.is_finite()), "{st:?}");
            assert!(q.angle.iter().all(|a| a.is_nan() || (0.0..=90.0 + 1e-9).contains(a)), "{st:?}: {:?}", q.angle);
        }
        assert!(s.ranges_goal().iter().all(|v| v.is_finite()), "{st:?}: {:?}", s.ranges_goal());
        assert!(s.maps_goal().iter().all(|v| v.is_finite()));
        s.follow(0.016, false);
        let _ = (s.loss_words(), s.sharp_words(), s.kept_words(), s.halves(), s.lined_from(), s.link());
        s.step_once();
        assert!(s.now().is_finite());
    }

    /// The ends of the sliders and the cases that are no case: a target that squashes,
    /// two equal singular values, the largest start and the smallest, one layer four
    /// times the other, the longest step, the widths, and numbers that are not numbers.
    #[test]
    fn degenerate_settings_are_finite() {
        let base = TRIALS[0].setting;
        let targets = [[S1_LEAST, 0.0], [S_MOST, S_MOST], [f64::NAN, -1.0]];
        let starts = [(Kind::OutOfLine, SIZE_MOST, RATIO_MOST), (Kind::LinedUp, SIZE_LEAST, 1.0 / RATIO_MOST), (Kind::WrongSide, 0.3, 1.0), (Kind::OutOfLine, f64::NAN, f64::INFINITY)];
        for (i, s) in targets.into_iter().enumerate() {
            let (kind, size, ratio) = starts[i];
            finite_throughout(Setting { target: Target { s, ..base.target }, start: Start { kind, size, ratio, seed: 2 }, ..base });
        }
        finite_throughout(Setting { start: Start { kind: Kind::OutOfLine, size: f64::NAN, ratio: f64::INFINITY, seed: 2 }, ..base });
        for (h, eta) in [(1, ETA_MOST), (3, 0.5), (0, f64::NAN), (9, 0.2)] {
            finite_throughout(Setting { hidden: h, eta, ..base });
        }
    }

    /// The same for every combination of those: slow (about ten seconds).
    #[test]
    #[ignore]
    fn every_degenerate_setting_is_finite() {
        let base = TRIALS[0].setting;
        for s in [[S1_LEAST, 0.0], [2.0, 0.0], [1.0, 1.0], [S_MOST, S_MOST], [f64::NAN, -1.0]] {
            for kind in Kind::ALL {
                for (size, ratio) in [(SIZE_LEAST, 1.0), (SIZE_MOST, RATIO_MOST), (0.05, 1.0 / RATIO_MOST), (f64::NAN, f64::INFINITY)] {
                    finite_throughout(Setting { target: Target { s, ..base.target }, start: Start { kind, size, ratio, seed: 2 }, ..base });
                }
            }
        }
        for h in [1, 2, 3, 0, 9] {
            for eta in [ETA_LEAST, ETA_MOST, f64::NAN] {
                finite_throughout(Setting { hidden: h, eta, ..base });
            }
        }
    }

    #[test]
    fn a_run_is_the_same_however_it_is_sliced() {
        let st = TRIALS[3].setting;
        let mut whole = Work::new(st);
        whole.finish();
        let mut sliced = Work::new(st);
        let mut slices = 0;
        while !sliced.done() {
            sliced.advance(&crate::clock::Budget::new(0.0));
            slices += 1;
            assert!(slices < 1_000_000);
        }
        assert!(slices > 10);
        assert_eq!(whole.descent.facts, sliced.descent.facts);
        assert_eq!(whole.flow.facts, sliced.flow.facts);
        assert_eq!(whole.sweep.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), sliced.sweep.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }

    /// The closed form of the growing part's run against the library's flow and descent
    /// from that start: the product's strengths are M's diagonal, at every moment.
    #[test]
    fn the_growing_part_runs_in_closed_form() {
        for (target, seed, h) in [(STRETCH, 3u64, 2usize), (Target { s: [1.2, 1.2], ..STRETCH }, 4, 2), (Target { s: [1.5, 0.0], flip: true, ..STRETCH }, 5, 3), (STRETCH, 6, 1)] {
            let setting = Setting { target, start: out_of_line(0.05, seed), hidden: h, eta: 0.05 }.tidy();
            let modes = target.modes();
            let (w1, w2) = setting.weights();
            let g = growing_part(&w1, &w2, &modes);
            let (u, v) = (modes.u.clone(), modes.v.clone());
            let (a1, a2) = (u.times(&g.t()), g.times(&v.t()));
            let gtg = g.t().times(&g);
            let m0: M2 = [[gtg.get(0, 0), gtg.get(0, 1)], [gtg.get(1, 0), gtg.get(1, 1)]];
            let task = setting.task();
            let mut m = m0;
            let (mut d1, mut d2) = (a1.clone(), a2.clone());
            for step in 1..=200 {
                (d1, d2) = task.step(&d1, &d2, 0.05);
                m = grown_step(&m, target.s, 0.05);
                if step % 20 == 0 {
                    let st = strengths(&d1.times(&d2), &modes);
                    let t = step as f64 * 0.05;
                    let (f1, f2) = task.flow(&a1, &a2, t);
                    let fs = strengths(&f1.times(&f2), &modes);
                    let mt = grown(&m0, target.s, t);
                    for k in 0..2 {
                        assert!((st[k] - m[k][k]).abs() < 1e-12 * (1.0 + m[k][k].abs()), "{seed} descent {k} at {step}: {} for {}", st[k], m[k][k]);
                        assert!((fs[k] - mt[k][k]).abs() < 1e-7 * (1.0 + mt[k][k].abs()), "{seed} flow {k} at {t}: {} for {}", fs[k], mt[k][k]);
                    }
                }
            }
        }
    }

    /// Every switch off, and every slider at 0.3.
    fn nothing_shown() -> Shown {
        let mut shown = Shown::FULL;
        for (_, on) in shown.switches() {
            *on = false;
        }
        for (_, strength) in shown.sliders() {
            *strength = 0.3;
        }
        shown
    }

    /// "A bare picture" leaves the two rules' paths and their moving points (each rule's
    /// marks, and the paths of v₁ and v₂) and takes every other kind away, names and all
    /// (the handles are drawn whatever the switches say). "Everything" brings back every
    /// kind at full strength, and with it each mark's colour to the bit: the picture
    /// the scene always drew.
    #[test]
    fn a_bare_picture_and_everything() {
        let stays = [Mark::Descent, Mark::Flow, Mark::DescentPaths, Mark::FlowPaths];
        for mark in Mark::ALL {
            assert_eq!(Shown::BARE.seen(mark), lit(stays.contains(&mark)), "{mark:?}");
            assert_eq!(Shown::BARE.name(mark), 0.0, "the name of {mark:?}");
            assert_eq!((Shown::FULL.seen(mark), Shown::FULL.name(mark)), (1.0, 1.0), "{mark:?}");
        }
        assert_eq!(Prod2::create().shown, Shown::FULL);
        assert_eq!((Shown::FULL.link(), Shown::FULL.note(), Shown::BARE.note()), (String::new(), String::new(), "10 off".to_string()));
        // a colour at full strength is the colour itself; taken away, unseen in its place
        for c in [TARGET, TARGET.a(0.85), pal::DIM, pal::TEXT, DESCENT, LIMIT] {
            assert_eq!(dimmed(c, 1.0), c);
            assert_eq!(dimmed(c, 0.0).0[3], 0);
            assert_eq!(dimmed(c, 0.5).0[..3], c.0[..3]);
        }
    }

    /// Each switch takes away its own kind and nothing else (the names go with what
    /// they name, and all of them with their own switch), and each slider makes its own
    /// kind fainter while the rest stays as it was.
    #[test]
    fn each_switch_takes_away_its_own_kind() {
        let takes: [(char, &[Mark]); 13] = [
            ('d', &[Mark::Descent, Mark::DescentPaths]),
            ('f', &[Mark::Flow, Mark::FlowPaths]),
            ('p', &[Mark::DescentPaths, Mark::FlowPaths]),
            ('t', &[Mark::Target]),
            ('i', &[Mark::Inputs]),
            ('r', &[Mark::Reference]),
            ('k', &[Mark::Kept]),
            ('l', &[Mark::Limit]),
            ('a', &[Mark::Axes]),
            ('g', &[Mark::Grid]),
            ('n', &[]),
            ('w', &[Mark::Words]),
            ('m', &[Mark::Matrices]),
        ];
        for (letter, gone) in takes {
            let mut shown = Shown::FULL;
            for (l, on) in shown.switches() {
                if l == letter {
                    *on = false;
                }
            }
            assert_eq!(shown.note(), "1 off");
            for mark in Mark::ALL {
                assert_eq!(shown.seen(mark), lit(!gone.contains(&mark)), "{letter}: {mark:?}");
                assert_eq!(shown.name(mark), lit(!gone.contains(&mark) && letter != 'n'), "{letter}: the name of {mark:?}");
            }
            // and what an experiment turns on comes back
            for mark in gone {
                shown.turn_on(*mark);
            }
            assert_eq!(shown == Shown::FULL, letter != 'n', "{letter}");
        }
        for (letter, fainter) in [('p', &[Mark::DescentPaths, Mark::FlowPaths][..]), ('r', &[Mark::Reference]), ('g', &[Mark::Grid])] {
            let mut shown = Shown::FULL;
            for (l, strength) in shown.sliders() {
                if l == letter {
                    *strength = 0.4;
                }
            }
            assert_eq!(shown.note(), "fainter");
            for mark in Mark::ALL {
                assert_eq!((shown.seen(mark), shown.name(mark)), (if fainter.contains(&mark) { 0.4 } else { 1.0 }, 1.0), "{letter}: {mark:?}");
            }
        }
        // (a slider says nothing while its switch is off)
        assert_eq!(nothing_shown().seen(Mark::Grid), 0.0);
        // and what each switch says it is and does reads (what it does is seen only on
        // hovering over it, so no tool that collects the panel's texts reads it)
        for (label, does) in [OPT_DESCENT, OPT_FLOW, OPT_PATHS, OPT_TARGET, OPT_INPUTS, OPT_REFERENCE, OPT_KEPT, OPT_LIMIT, OPT_AXES, OPT_GRID, OPT_NAMES, OPT_WORDS, OPT_MATRICES] {
            for text in [label, does] {
                assert!(!does.is_empty() && crate::typeset::inspect(text).error.is_none(), "{text}");
            }
        }
    }

    /// A link carries what is switched off and what is fainter, even on the opening's
    /// own setting, and leads back to it; what it says of them that cannot be read is
    /// left as it is (everything on), and a strength is kept within the slider's reach.
    #[test]
    fn a_link_with_switches_leads_back_to_them() {
        let mut s = Prod2::create();
        (s.shown.grid, s.shown.names, s.shown.paths_strength, s.shown.reference_strength) = (false, false, 0.4, 0.25);
        let link = s.link().unwrap();
        assert!(link.ends_with("&l=strengths&off=gn&faint=p0.4,r0.25"), "{link}");
        assert!(link.chars().all(|c| c.is_ascii_alphanumeric() || "-._,=&".contains(c)), "{link}");
        let mut t = Prod2::create();
        t.open_link(&link);
        assert_eq!((t.shown, t.setting, t.lens), (s.shown, s.setting, s.lens));
        // a bare picture, and one with nothing on it, of another setting and lens
        for shown in [Shown::BARE, nothing_shown()] {
            s.ask(TRIALS[6].setting);
            (s.lens, s.shown) = (Lens::Kept, shown);
            let mut t = Prod2::create();
            t.open_link(&s.link().unwrap());
            assert_eq!((t.shown, t.setting, t.lens), (s.shown, s.setting, s.lens));
        }
        let mut u = Prod2::create();
        u.open_link("off=xyz&faint=q0.5,g,x,gnan,p7,r0.01");
        assert_eq!(u.shown, Shown { reference_strength: FAINTEST, ..Shown::FULL });
    }

    /// A link made before there were switches opens with everything on, whatever was on
    /// the picture before; and with everything on, a link is just what it was then (and
    /// the opening has none).
    #[test]
    fn an_old_link_opens_with_everything_on() {
        let old = "s=2,0.6&i=15&o=60&f=1&k=wrong&z=0.5&r=1.2&n=1&h=2&e=0.1&l=strengths";
        let mut s = Prod2::create();
        assert_eq!(s.link(), None);
        s.set_up(7);
        assert_eq!(s.link().as_deref(), Some(old));
        for before in [Shown::FULL, Shown::BARE, nothing_shown()] {
            let mut t = Prod2::create();
            t.shown = before;
            t.open_link(old);
            assert_eq!((t.shown, t.setting, t.lens), (Shown::FULL, s.setting, s.lens));
        }
    }

    /// An experiment leaves the switches as the visitor has them (a picture made bare
    /// stays bare), except that it turns on what its words point at: from a picture with
    /// nothing on it, exactly what it says it points at, and that takes in each thing
    /// its caption names: a rule, the reference curves (wide, faint), the hyperbola the
    /// flow keeps, the target's marks (the target, its sₖ, the floor), the line 2/η.
    #[test]
    fn an_experiment_turns_on_what_its_words_point_at() {
        let named: [(Mark, &[&str]); 6] = [
            (Mark::Descent, &["descent"]),
            (Mark::Flow, &["flow"]),
            (Mark::Reference, &["wide, faint"]),
            (Mark::Kept, &["hyperbola"]),
            (Mark::Target, &["target", "s_", "floor"]),
            (Mark::Limit, &[r"2/\eta"]),
        ];
        for (k, trial) in TRIALS.iter().enumerate() {
            let mut s = Prod2::create();
            s.shown = nothing_shown();
            s.set_up(k);
            for mark in Mark::ALL {
                assert_eq!(s.shown.shows(mark), trial.points_at.contains(&mark), "experiment {k}: {mark:?}");
            }
            assert_eq!([s.shown.paths_strength, s.shown.reference_strength, s.shown.grid_strength], [0.3; 3]);
            let caption = trial.caption.to_lowercase();
            for (mark, words) in named {
                if words.iter().any(|w| caption.contains(w)) {
                    assert!(trial.points_at.contains(&mark), "experiment {k} speaks of {mark:?} and leaves it off");
                }
            }
            let mut s = Prod2::create();
            s.shown = Shown::BARE;
            s.set_up(k);
            let mut bare = Shown::BARE;
            for mark in trial.points_at {
                bare.turn_on(*mark);
            }
            assert_eq!(s.shown, bare, "experiment {k}");
        }
    }
}
