//! Maximum entropy: of all the distributions that agree with what is known, the one that
//! commits to nothing more.
//!
//! Three panes. A die whose bars can be dragged, with its entropy, and the facts known
//! (nothing, or its average roll) as numbers that turn pink when broken; a climb that
//! raises the entropy while it holds the facts, ending where the bars rise by a constant
//! factor from face to face, a straight line on a logarithmic chart. Named laws: what is
//! known about a number (a range; a mean; a mean and a variance; ...) and the law it
//! leads to (uniform, exponential, normal, gamma, beta, Laplace, geometric), each reached
//! by the same climb from a rival with the same facts, with the rivals' entropies beside
//! it; and a base other than the even one (1/k! for counts: the Poisson; 1/x for a range:
//! the log-uniform). Counting: throws of n balls into six boxes, only those whose average
//! box comes out at exactly 4.5, piled up against the maximum-entropy bars.
//!
//! The climb is the steepest climb of the entropy (relative to the base) in the geometry
//! natural for probabilities, holding the facts: ln p moves at the rate of its own
//! departure from the nearest c + λ · T(x). Its path is known in closed form: from a start
//! p₀, p_s ∝ p₀^{1−s} h^s e^{λ_s · T(x)}, the multipliers λ_s fixed at each s by the facts,
//! s from 0 to 1. It is played at an even rate of entropy gained. A start that breaks a
//! fact is first tilted, p ∝ p₀ e^{λ · T(x)}, until the facts hold.
//!
//! Conventions: entropy in nats (natural logarithms). A density's entropy is worked out on
//! a fine grid of cells, −Σ pᵢ ln(pᵢ / (Δ h(xᵢ))), with Δ the cell's width and h the base,
//! and every curve is cut off at the grid's ends (far out in its tails). The geometric
//! here counts the failures before the first success, 0, 1, 2, … (the library's
//! `Geometric` counts the tries, one more).

use super::plot::{self, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, AnyLaw, Law, Laplace, Logistic, NegativeBinomial, Weibull};
use crate::math::stats::{self as st, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "maxent",
    title: "Maximum entropy",
    group: TOGETHER,
    blurb: "Of all distributions that agree with what is known, the one that assumes least: why knowing only the mean of a positive number gives the exponential, the mean and variance of any number the bell, and only a range the uniform.",
    make: |_| Box::new(MaxEnt::create()),
};

// ----- the climb ---------------------------------------------------------------------------

/// What the climb works on: points xᵢ (cells of a grid, or whole numbers), the log of
/// the base's weight of each, ln(Δ h(xᵢ)), the statistics Tⱼ(xᵢ) whose averages are
/// known, and those averages, the facts.
#[derive(Clone, Debug, Default)]
struct Space {
    x: Vec<f64>,
    w: Vec<f64>,
    stats: Vec<Vec<f64>>,
    facts: Vec<f64>,
}

impl Space {
    fn len(&self) -> usize {
        self.x.len()
    }

    /// The averages of the statistics under p.
    fn averages(&self, p: &[f64]) -> Vec<f64> {
        self.stats.iter().map(|t| t.iter().zip(p).map(|(t, p)| if *p > 0.0 { t * p } else { 0.0 }).sum()).collect()
    }

    /// The entropy of p relative to the base, −Σ pᵢ (ln pᵢ − wᵢ): for a density on cells
    /// of width Δ with the even base, the grid's value of −∫ f ln f.
    fn entropy(&self, p: &[f64]) -> f64 {
        p.iter().zip(&self.w).map(|(p, w)| if *p > 0.0 { -p * (p.ln() - w) } else { 0.0 }).sum()
    }

    /// How far p is from keeping each fact: the largest gap, in each fact's own scale.
    fn broken(&self, p: &[f64]) -> f64 {
        self.averages(p).iter().zip(&self.facts).map(|(a, f)| (a - f).abs() / f.abs().max(1.0)).fold(0.0, f64::max)
    }
}

/// The probabilities pᵢ ∝ exp(aᵢ + λ · T(xᵢ)) whose statistics average to `target`, with
/// the multipliers λ that do it, found from `warm`. (A cell with aᵢ = −∞ gets nothing.)
/// λ minimises ln Z(λ) − λ · target, which is convex (its curvature is the covariance of
/// T): Newton's method, each step halved until that falls. For a single statistic and a
/// target at or beyond the least or greatest value it takes, everything goes to the
/// cells where it takes that value (the limit as λ runs off to infinity). Never panics;
/// for targets no tilt can reach, the nearest it came.
fn tilted(a: &[f64], stats: &[Vec<f64>], target: &[f64], warm: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = a.len();
    let d = stats.len().min(target.len());
    let normal = |z: &[f64]| -> (Vec<f64>, f64) {
        let m = z.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max);
        if !m.is_finite() {
            return (vec![1.0 / n.max(1) as f64; n], 0.0);
        }
        let mut p: Vec<f64> = z.iter().map(|v| if v.is_finite() { (v - m).exp() } else { 0.0 }).collect();
        let sum: f64 = p.iter().sum();
        p.iter_mut().for_each(|v| *v /= sum);
        (p, m + sum.ln())
    };
    if d == 0 {
        return (Vec::new(), normal(a).0);
    }
    // a single statistic asked to average its least or greatest value
    if d == 1 {
        let t = &stats[0];
        let live = (0..n).filter(|&i| a[i].is_finite());
        let (lo, hi) = live.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), i| (lo.min(t[i]), hi.max(t[i])));
        let edge = if target[0].is_nan() || target[0] <= lo + 1e-12 * lo.abs().max(1.0) {
            Some(lo)
        } else if target[0] >= hi - 1e-12 * hi.abs().max(1.0) {
            Some(hi)
        } else {
            None
        };
        if let Some(e) = edge {
            let z: Vec<f64> = (0..n).map(|i| if a[i].is_finite() && t[i] == e { a[i] } else { f64::NEG_INFINITY }).collect();
            let infinite = if e == lo { f64::NEG_INFINITY } else { f64::INFINITY };
            return (vec![infinite], normal(&z).0);
        }
    }
    let mut lambda: Vec<f64> = (0..d).map(|j| warm.get(j).copied().filter(|v| v.is_finite()).unwrap_or(0.0)).collect();
    let z_of = |lambda: &[f64]| -> Vec<f64> { (0..n).map(|i| a[i] + (0..d).map(|j| if a[i].is_finite() { lambda[j] * stats[j][i] } else { 0.0 }).sum::<f64>()).collect() };
    let objective = |lambda: &[f64]| -> f64 {
        let (_, ln_z) = normal(&z_of(lambda));
        ln_z - (0..d).map(|j| lambda[j] * target[j]).sum::<f64>()
    };
    let (mut p, mut ln_z) = normal(&z_of(&lambda));
    for _ in 0..200 {
        // the averages and the covariance of the statistics under p
        let mut mean = [0.0f64; 2];
        let mut cov = [[0.0f64; 2]; 2];
        for i in 0..n {
            if p[i] > 0.0 {
                for j in 0..d {
                    mean[j] += p[i] * stats[j][i];
                }
            }
        }
        for i in 0..n {
            if p[i] > 0.0 {
                for j in 0..d {
                    for k in 0..d {
                        cov[j][k] += p[i] * (stats[j][i] - mean[j]) * (stats[k][i] - mean[k]);
                    }
                }
            }
        }
        let g: Vec<f64> = (0..d).map(|j| mean[j] - target[j]).collect();
        if g.iter().zip(target).all(|(g, t)| g.abs() <= 1e-13 * t.abs().max(1.0)) {
            break;
        }
        // the Newton step: solve cov · step = g (one or two unknowns), with a ridge
        let ridge = 1e-13 * (cov[0][0] + if d > 1 { cov[1][1] } else { 0.0 }) + 1e-300;
        let step: Vec<f64> = if d == 1 {
            vec![g[0] / (cov[0][0] + ridge)]
        } else {
            let (a11, a12, a22) = (cov[0][0] + ridge, cov[0][1], cov[1][1] + ridge);
            let det = a11 * a22 - a12 * a12;
            if !(det.is_finite() && det > 0.0) {
                break;
            }
            vec![(a22 * g[0] - a12 * g[1]) / det, (a11 * g[1] - a12 * g[0]) / det]
        };
        if step.iter().any(|s| !s.is_finite()) {
            break;
        }
        let before = ln_z - (0..d).map(|j| lambda[j] * target[j]).sum::<f64>();
        let mut scale = 1.0;
        let mut moved = false;
        for _ in 0..40 {
            let trial: Vec<f64> = (0..d).map(|j| lambda[j] - scale * step[j]).collect();
            let after = objective(&trial);
            if after.is_finite() && after <= before + 1e-15 * before.abs().max(1.0) {
                lambda = trial;
                moved = true;
                break;
            }
            scale *= 0.5;
        }
        if !moved {
            break;
        }
        (p, ln_z) = normal(&z_of(&lambda));
    }
    (lambda, p)
}

/// The smooth step 3t² − 2t³ from 0 to 1: still at both ends.
fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How far below the largest of ln p₀ the climb takes a cell that has nothing (ln 0 is
/// not a number to climb from): e⁻²⁰, two billionths of the largest.
const FLOOR: f64 = 20.0;
/// How long the tilt that makes a start keep the facts takes, and the climb itself
/// (seconds of the scene's time).
const TILT_SECONDS: f64 = 1.4;
const CLIMB_SECONDS: f64 = 4.5;
/// The places along the climb whose entropy is worked out beforehand, so that it can
/// be played at an even rate of entropy gained.
const TABLE: usize = 48;

/// A climb from a start to the answer, played as a film: first (if the start breaks a
/// fact) the tilt that makes it keep them, then the climb proper, at an even rate of
/// entropy gained, eased in and out.
#[derive(Clone, Debug, Default)]
struct Climb {
    /// ln p₀, with cells that have nothing raised to `FLOOR` below the largest.
    ln0: Vec<f64>,
    /// The statistics' averages under the start.
    from: Vec<f64>,
    /// Whether the start breaks a fact, so that the climb begins with the tilt.
    tilts: bool,
    /// (s, entropy at s) along the climb proper, s from 0 to 1.
    table: Vec<(f64, f64)>,
    /// Seconds of the film played.
    clock: f64,
    playing: bool,
    /// The multipliers last found (the next solve starts from them).
    lambda: Vec<f64>,
    /// The probabilities now, and the place: (s, or −1 + u during the tilt).
    p: Vec<f64>,
    place: f64,
}

impl Climb {
    /// A climb from `start` in `space`, at its beginning, not playing.
    fn new(space: &Space, start: &[f64]) -> Climb {
        let n = space.len();
        let mut p0: Vec<f64> = start.iter().take(n).map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 }).collect();
        p0.resize(n, 0.0);
        let sum: f64 = p0.iter().sum();
        if sum > 0.0 {
            p0.iter_mut().for_each(|v| *v /= sum);
        } else {
            p0 = vec![1.0 / n.max(1) as f64; n];
        }
        let top = p0.iter().copied().filter(|v| *v > 0.0).map(f64::ln).fold(f64::NEG_INFINITY, f64::max);
        let ln0: Vec<f64> = p0.iter().map(|v| if *v > 0.0 { v.ln().max(top - FLOOR) } else { top - FLOOR }).collect();
        let from = space.averages(&p0);
        let tilts = space.broken(&p0) > 1e-9;
        let mut c = Climb { ln0, from, tilts, table: Vec::new(), clock: 0.0, playing: false, lambda: vec![0.0; space.stats.len()], p: p0, place: 0.0 };
        c.table = c.make_table(space);
        c.place = if c.tilts { -1.0 } else { 0.0 };
        c
    }

    /// The exponents of the climb proper at s: (1 − s) ln p₀ + s w.
    fn exponents(&self, space: &Space, s: f64) -> Vec<f64> {
        self.ln0.iter().zip(&space.w).map(|(l, w)| (1.0 - s) * l + s * w).collect()
    }

    /// The probabilities at s along the climb proper.
    fn at(&self, space: &Space, s: f64, warm: &[f64]) -> (Vec<f64>, Vec<f64>) {
        if s >= 1.0 {
            return tilted(&space.w, &space.stats, &space.facts, warm);
        }
        tilted(&self.exponents(space, s), &space.stats, &space.facts, warm)
    }

    fn make_table(&self, space: &Space) -> Vec<(f64, f64)> {
        let mut warm = self.lambda.clone();
        let mut out = Vec::with_capacity(TABLE);
        let mut best = f64::NEG_INFINITY;
        for j in 0..TABLE {
            // (closer together near the end, where a start with empty cells changes most)
            let u = j as f64 / (TABLE - 1) as f64;
            let s = 1.0 - (1.0 - u).powi(3);
            let (lambda, p) = self.at(space, s, &warm);
            warm = lambda;
            let h = space.entropy(&p);
            // (the entropy rises along the climb; a last digit's wobble is not let through)
            best = best.max(if h.is_finite() { h } else { best });
            out.push((s, best));
        }
        out
    }

    /// The film's length in seconds.
    fn seconds(&self) -> f64 {
        CLIMB_SECONDS + if self.tilts { TILT_SECONDS } else { 0.0 }
    }

    fn ended(&self) -> bool {
        self.clock >= self.seconds()
    }

    /// The s of the climb proper at which the entropy is `h` (by the table).
    fn s_for(&self, h: f64) -> f64 {
        let t = &self.table;
        let (Some(first), Some(last)) = (t.first(), t.last()) else { return 1.0 };
        let rise = last.1 - first.1;
        if rise.is_nan() || rise <= 1e-12 {
            return 1.0;
        }
        if h <= first.1 {
            return 0.0;
        }
        for w in t.windows(2) {
            if h <= w[1].1 {
                let span = w[1].1 - w[0].1;
                let k = if span > 0.0 { (h - w[0].1) / span } else { 1.0 };
                return w[0].0 + (w[1].0 - w[0].0) * k;
            }
        }
        1.0
    }

    /// Bring the probabilities to where the film's clock says.
    fn settle(&mut self, space: &Space) {
        let tilt = if self.tilts { TILT_SECONDS } else { 0.0 };
        if self.tilts && self.clock < tilt {
            // the tilt: the averages move evenly from the start's to the facts
            let u = smooth(self.clock / tilt);
            let target: Vec<f64> = self.from.iter().zip(&space.facts).map(|(a, b)| a + (b - a) * u).collect();
            let (lambda, p) = tilted(&self.ln0, &space.stats, &target, &self.lambda);
            self.lambda = lambda;
            self.p = p;
            self.place = u - 1.0;
            return;
        }
        let share = smooth((self.clock - tilt) / CLIMB_SECONDS);
        let s = if share >= 1.0 {
            1.0
        } else {
            let (h0, h1) = (self.table.first().map_or(0.0, |t| t.1), self.table.last().map_or(0.0, |t| t.1));
            if h1 - h0 > 1e-12 {
                self.s_for(h0 + (h1 - h0) * share)
            } else {
                share
            }
        };
        let (lambda, p) = self.at(space, s, &self.lambda.clone());
        self.lambda = lambda;
        self.p = p;
        self.place = s;
    }

    /// The clock `dt` seconds on while it plays. Says whether it still plays.
    fn advance(&mut self, space: &Space, dt: f32) -> bool {
        if self.playing && dt.is_finite() && dt > 0.0 {
            self.clock = (self.clock + dt as f64).min(self.seconds());
            self.settle(space);
            if self.ended() {
                self.playing = false;
            }
        }
        self.playing
    }

    /// Play from where it is (from the start once it has ended).
    fn play(&mut self, space: &Space) {
        if self.ended() {
            self.clock = 0.0;
            self.settle(space);
        }
        self.playing = true;
    }

    /// The whole climb at once.
    fn finish(&mut self, space: &Space) {
        self.clock = self.seconds();
        self.settle(space);
        self.playing = false;
    }

    /// What its button says.
    fn word(&self) -> &'static str {
        if self.playing {
            "❚❚ pause"
        } else if self.ended() {
            "▶ again"
        } else if self.clock > 0.0 {
            "▶ go on"
        } else {
            "▶ climb"
        }
    }
}

// ----- the die -------------------------------------------------------------------------------

const FACES: usize = 6;
/// The average roll the second experiment fixes.
const DIE_AVERAGE: f64 = 4.5;
/// The lumpy die "nothing known" climbs from (average 3.7).
const LUMPY: [f64; FACES] = [0.05, 0.30, 0.10, 0.25, 0.05, 0.25];
/// A lumpy die that averages 4.5 exactly, which "an average of 4.5" climbs from.
const LUMPY_45: [f64; FACES] = [0.10, 0.05, 0.20, 0.05, 0.10, 0.50];

/// The faces as numbers, 1 to 6.
fn faces() -> Vec<f64> {
    (1..=FACES).map(|k| k as f64).collect()
}

/// The die as the climb sees it: six faces, the even base, and the average roll as the
/// one fact if it is known.
fn die_space(average: Option<f64>) -> Space {
    let x = faces();
    match average {
        Some(m) => Space { w: vec![0.0; FACES], stats: vec![x.clone()], facts: vec![m.max(1.0).min(6.0)], x },
        None => Space { w: vec![0.0; FACES], stats: Vec::new(), facts: Vec::new(), x },
    }
}

/// The die of greatest entropy with this average (or with none: the even die), and its
/// multiplier λ (the log of the factor from face to face; 0 for the even die; infinite
/// for an average of 1 or 6, when only one die has it).
fn best_die(average: Option<f64>) -> (Vec<f64>, f64) {
    let space = die_space(average);
    let (lambda, p) = tilted(&space.w, &space.stats, &space.facts, &[]);
    (p, lambda.first().copied().unwrap_or(0.0))
}

/// The softmax of the faces at temperature τ: P(k) ∝ e^{k/τ}.
fn softmax_die(tau: f64) -> Vec<f64> {
    let z: Vec<f64> = faces().iter().map(|k| k / tau).collect();
    tilted(&z, &[], &[], &[]).1
}

/// The average roll of a die.
fn average_roll(p: &[f64]) -> f64 {
    p.iter().zip(faces()).map(|(p, k)| p * k).sum()
}

/// Dice with this average (or none) to compare with the answer: (name, die). Those that
/// cannot have the average are left out.
fn die_rivals(average: Option<f64>) -> Vec<(String, Vec<f64>)> {
    let mut out = Vec::new();
    let one = |k: usize| -> Vec<f64> { (1..=FACES).map(|j| if j == k { 1.0 } else { 0.0 }).collect() };
    match average {
        None => {
            out.push(("a lumpy die".to_string(), LUMPY.to_vec()));
            out.push(("half the rolls a 6".to_string(), vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.5]));
            out.push(("always a 6".to_string(), one(6)));
        }
        Some(m) => {
            let m = m.max(1.0).min(6.0);
            // the lumpy die tilted to this average
            let space = die_space(Some(m));
            let ln: Vec<f64> = LUMPY_45.iter().map(|v| v.ln()).collect();
            let lumpy = tilted(&ln, &space.stats, &space.facts, &[]).1;
            let name = if (m - DIE_AVERAGE).abs() < 1e-9 { "a lumpy die" } else { "a lumpy die, tilted" };
            out.push((name.to_string(), lumpy));
            // a straight slope, while it has no negative bar: 1/6 + b(k − 3.5)
            let b = (m - 3.5) / 17.5;
            let slope: Vec<f64> = faces().iter().map(|k| 1.0 / 6.0 + b * (k - 3.5)).collect();
            if slope.iter().all(|v| *v >= 0.0) {
                out.push(("a straight slope".to_string(), slope));
            }
            // the two faces either side of the average (one, if it is whole)
            let lo = (m.floor() as usize).clamp(1, FACES);
            let hi = (m.ceil() as usize).clamp(1, FACES);
            if lo == hi {
                out.push((format!("always a {lo}"), one(lo)));
            } else {
                let share = m - lo as f64;
                let die: Vec<f64> = (1..=FACES).map(|j| if j == lo { 1.0 - share } else if j == hi { share } else { 0.0 }).collect();
                out.push((format!("only {lo} and {hi}"), die));
            }
            // the two ends
            let share = (m - 1.0) / 5.0;
            let die: Vec<f64> = (1..=FACES).map(|j| if j == 1 { 1.0 - share } else if j == FACES { share } else { 0.0 }).collect();
            out.push(("only 1 and 6".to_string(), die));
        }
    }
    out
}

/// The entropy of a die (or any list of probabilities), in nats.
fn entropy_of(p: &[f64]) -> f64 {
    p.iter().map(|p| if *p > 0.0 { -p * p.ln() } else { 0.0 }).sum()
}

// ----- what is known, and what follows ---------------------------------------------------------

/// What is known about a number, in each of the named cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    /// A range, 1 to 10, and nothing else: the uniform (or with the base 1/x, the
    /// log-uniform).
    Range,
    /// A positive number with mean 1: the exponential.
    Mean,
    /// Any number with mean 0 and variance 1: the normal.
    MeanVar,
    /// A positive number with mean 1 and mean of its logarithm ψ(2) − ln 2: the gamma of
    /// shape 2 and rate 2.
    LogMean,
    /// A number between 0 and 1 with the means of ln x and ln(1 − x) of the beta(2, 4).
    Logs,
    /// Any number whose mean distance from 0 is 1: the Laplace.
    Abs,
    /// A count 0, 1, 2, … with mean 3: the geometric (or with the base 1/k!, the Poisson).
    Count,
}

impl Case {
    const ALL: [Case; 7] = [Case::Range, Case::Mean, Case::MeanVar, Case::LogMean, Case::Logs, Case::Abs, Case::Count];

    /// What is known, short, for a button.
    fn button(self) -> &'static str {
        match self {
            Case::Range => r"$1 \le x \le 10$",
            Case::Mean => r"$x \ge 0$, $E[x]$",
            Case::MeanVar => r"$E[x]$, $E[x^2]$",
            Case::LogMean => r"$E[x]$, $E[\ln x]$",
            Case::Logs => r"$E[\ln x]$, $E[\ln(1-x)]$",
            Case::Abs => r"$E[|x|]$",
            Case::Count => r"counts, $E[k]$",
        }
    }

    /// What is known, in full.
    fn known(self) -> &'static str {
        match self {
            Case::Range => r"$x$ lies between 1 and 10; nothing else is known",
            Case::Mean => r"$x \ge 0$ and its mean $E[x] = 1$",
            Case::MeanVar => r"$x$ any number, $E[x] = 0$ and $E[x^2] = 1$: mean 0, variance 1",
            Case::LogMean => r"$x > 0$, $E[x] = 1$ and $E[\ln x] = \psi(2) - \ln 2 = −0.270$",
            Case::Logs => r"$0 < x < 1$, $E[\ln x] = −1.283$ and $E[\ln(1 - x)] = −0.450$",
            Case::Abs => r"$x$ any number, its mean distance from 0 $E[|x|] = 1$",
            Case::Count => r"a count $k = 0, 1, 2, \ldots$ with mean $E[k] = 3$",
        }
    }

    /// Whether a second base is offered (and what it is).
    fn other_base(self) -> Option<&'static str> {
        match self {
            Case::Range => Some(r"$1/x$"),
            Case::Count => Some(r"$1/k!$"),
            _ => None,
        }
    }

    fn discrete(self) -> bool {
        self == Case::Count
    }
}

/// The base measure: every value alike, or the case's other one (1/x for the range,
/// 1/k! for counts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    Even,
    Other,
}

/// The mean of a count in `Case::Count`, and the gamma and beta of the cases they answer.
const COUNT_MEAN: f64 = 3.0;
const GAMMA_SHAPE: f64 = 2.0;
const BETA_A: f64 = 2.0;
const BETA_B: f64 = 4.0;
/// The range of `Case::Range`.
const RANGE: [f64; 2] = [1.0, 10.0];

/// A curve to start a climb from, before it is tilted onto the facts.
#[derive(Clone, Copy, Debug)]
enum Shape {
    Law(AnyLaw),
    /// A triangle from `lo` up to `peak` and down to `hi`.
    Tent(f64, f64, f64),
    /// 6(x − a)(b − x)/(b − a)³ on a to b.
    Hump(f64, f64),
    /// 2(x − a)/(b − a)² on a to b.
    Slope(f64, f64),
    /// 1/(x ln(b/a)) on a to b.
    LogUniform(f64, f64),
    /// The normal of this sd folded onto x ≥ 0.
    HalfNormal(f64),
    /// Half and half two normals at ±c, each of sd s.
    TwoBells(f64, f64),
    /// Half and half the beta(3, 12) and the beta(12, 4).
    TwoHumps,
    /// 1.6 on 0 to ½ and 0.4 on ½ to 1.
    Step,
}

impl Shape {
    fn density(&self, x: f64) -> f64 {
        let v = match *self {
            Shape::Law(law) => Law::density(&law, x),
            Shape::Tent(lo, peak, hi) => {
                if x <= lo || x >= hi {
                    0.0
                } else if x <= peak {
                    2.0 * (x - lo) / ((hi - lo) * (peak - lo))
                } else {
                    2.0 * (hi - x) / ((hi - lo) * (hi - peak))
                }
            }
            Shape::Hump(a, b) => {
                if x <= a || x >= b {
                    0.0
                } else {
                    6.0 * (x - a) * (b - x) / (b - a).powi(3)
                }
            }
            Shape::Slope(a, b) => {
                if x <= a || x >= b {
                    0.0
                } else {
                    2.0 * (x - a) / ((b - a) * (b - a))
                }
            }
            Shape::LogUniform(a, b) => {
                if x < a || x > b {
                    0.0
                } else {
                    1.0 / (x * (b / a).ln())
                }
            }
            Shape::HalfNormal(sd) => {
                if x < 0.0 {
                    0.0
                } else {
                    2.0 * st::normal_pdf(x / sd) / sd
                }
            }
            Shape::TwoBells(c, s) => 0.5 * (st::normal_pdf((x - c) / s) + st::normal_pdf((x + c) / s)) / s,
            Shape::TwoHumps => 0.5 * (Law::density(&Dist::Beta { a: 3.0, b: 12.0 }, x) + Law::density(&Dist::Beta { a: 12.0, b: 4.0 }, x)),
            Shape::Step => {
                if !(0.0..=1.0).contains(&x) {
                    0.0
                } else if x < 0.5 {
                    1.6
                } else {
                    0.4
                }
            }
        };
        if v.is_finite() {
            v.max(0.0)
        } else {
            0.0
        }
    }
}

/// A rival: its name, its probabilities on the grid (tilted onto the facts), and their
/// entropy relative to the base.
#[derive(Clone, Debug)]
struct Rival {
    name: String,
    p: Vec<f64>,
    entropy: f64,
}

/// Everything about one case with one base: the grid, the facts, the answer, the rivals.
#[derive(Clone, Debug)]
struct Setup {
    case: Case,
    base: Base,
    space: Space,
    /// The width of a cell (1 for counts), and how many cells make one bar as drawn.
    cell: f64,
    group: usize,
    /// The x range the charts show.
    shown: [f64; 2],
    /// The answer on the grid, its multipliers, and its entropy relative to the base (and
    /// the exact law's).
    answer: Vec<f64>,
    lambda: Vec<f64>,
    best: f64,
    exact: f64,
    rivals: Vec<Rival>,
}

/// ψ(2) − ln 2 and 1: the facts of `Case::LogMean`, E[ln x] and E[x] of the gamma(2, 2).
fn log_mean_facts() -> [f64; 2] {
    [laws::digamma(GAMMA_SHAPE) - GAMMA_SHAPE.ln(), 1.0]
}

/// E[ln x] and E[ln(1 − x)] of the beta(2, 4): the facts of `Case::Logs`.
fn logs_facts() -> [f64; 2] {
    let s = laws::digamma(BETA_A + BETA_B);
    [laws::digamma(BETA_A) - s, laws::digamma(BETA_B) - s]
}

/// The Weibull with mean 1 whose mean of ln x is that of the gamma(2, 2): its shape k
/// solves ln Γ(1 + 1/k) + γ/k = ln E[x] − E[ln x].
fn log_mean_weibull() -> Weibull {
    let gap = -log_mean_facts()[0];
    let k = laws::find_root(|k| st::ln_gamma(1.0 + 1.0 / k) + laws::EULER_GAMMA / k - gap, 0.3, 50.0).unwrap_or(1.5);
    Weibull { scale: 1.0 / st::ln_gamma(1.0 + 1.0 / k).exp(), shape: k }
}

/// The log-normal with mean 1 and the same mean of ln x: σ² = 2(ln E[x] − E[ln x]).
fn log_mean_lognormal() -> Dist {
    let m = log_mean_facts()[0];
    Dist::LogNormal { mu: m, sigma: (-2.0 * m).sqrt() }
}

/// The named law the case leads to, as the library has it (None for the log-uniform).
fn answer_law(case: Case, base: Base) -> Option<AnyLaw> {
    Some(match (case, base) {
        (Case::Range, Base::Even) => Dist::Uniform { lo: RANGE[0], hi: RANGE[1] }.into(),
        (Case::Range, Base::Other) => return None,
        (Case::Mean, _) => Dist::Exponential { rate: 1.0 }.into(),
        (Case::MeanVar, _) => Dist::Normal { mean: 0.0, sd: 1.0 }.into(),
        (Case::LogMean, _) => Dist::Gamma { shape: GAMMA_SHAPE, rate: GAMMA_SHAPE }.into(),
        (Case::Logs, _) => Dist::Beta { a: BETA_A, b: BETA_B }.into(),
        (Case::Abs, _) => Laplace { location: 0.0, scale: 1.0 }.into(),
        (Case::Count, Base::Even) => NegativeBinomial { r: 1.0, p: 1.0 / (1.0 + COUNT_MEAN) }.into(),
        (Case::Count, Base::Other) => Dist::Poisson { mean: COUNT_MEAN }.into(),
    })
}

/// The answer's exact density (or chance, for a count) at x.
fn answer_density(case: Case, base: Base, x: f64) -> f64 {
    match answer_law(case, base) {
        Some(law) => Law::density(&law, x),
        None => Shape::LogUniform(RANGE[0], RANGE[1]).density(x),
    }
}

/// The answer's exact entropy relative to the base: its entropy, less E[ln(1/h)] for the
/// base h (E[ln x] for 1/x, E[ln k!] for 1/k!).
fn answer_entropy(case: Case, base: Base) -> f64 {
    match (answer_law(case, base), base, case) {
        // the log-uniform on a to b, relative to 1/x: ln ln(b/a)
        (None, _, _) => (RANGE[1] / RANGE[0]).ln().ln(),
        (Some(law), Base::Even, _) => law.entropy().unwrap_or(f64::NAN),
        (Some(law), Base::Other, Case::Count) => law.entropy().unwrap_or(f64::NAN) - laws::expect(&law, |k| st::ln_gamma(k + 1.0)),
        (Some(law), Base::Other, _) => law.entropy().unwrap_or(f64::NAN) - laws::expect(&law, f64::ln),
    }
}

/// The name of the answer.
fn answer_name(case: Case, base: Base) -> &'static str {
    match (case, base) {
        (Case::Range, Base::Even) => "uniform",
        (Case::Range, Base::Other) => "log-uniform",
        (Case::Mean, _) => "exponential",
        (Case::MeanVar, _) => "normal",
        (Case::LogMean, _) => "gamma",
        (Case::Logs, _) => "beta",
        (Case::Abs, _) => "Laplace",
        (Case::Count, Base::Even) => "geometric",
        (Case::Count, Base::Other) => "Poisson",
    }
}

/// The rivals of a case, as shapes, with their names.
fn rival_shapes(case: Case, base: Base) -> Vec<(String, Shape)> {
    let named = |name: &str, s: Shape| (name.to_string(), s);
    let s3 = 3f64.sqrt();
    match case {
        Case::Range => {
            let (a, b) = (RANGE[0], RANGE[1]);
            let mut v = vec![named("a tent", Shape::Tent(a, 0.5 * (a + b), b)), named("a hump", Shape::Hump(a, b)), named("a slope", Shape::Slope(a, b))];
            v.push(match base {
                Base::Even => named("log-uniform", Shape::LogUniform(a, b)),
                Base::Other => named("uniform", Shape::Law(Dist::Uniform { lo: a, hi: b }.into())),
            });
            v
        }
        Case::Mean => vec![
            named("uniform on 0 to 2", Shape::Law(Dist::Uniform { lo: 0.0, hi: 2.0 }.into())),
            named("Weibull, shape 2", Shape::Law(Weibull { scale: 1.0 / st::ln_gamma(1.5).exp(), shape: 2.0 }.into())),
            named("gamma, shape 2", Shape::Law(Dist::Gamma { shape: 2.0, rate: 2.0 }.into())),
            named("half-normal", Shape::HalfNormal((std::f64::consts::PI / 2.0).sqrt())),
        ],
        Case::MeanVar => vec![
            named("two bells", Shape::TwoBells(0.8, 0.6)),
            named("uniform", Shape::Law(Dist::Uniform { lo: -s3, hi: s3 }.into())),
            named("Laplace", Shape::Law(Laplace { location: 0.0, scale: 0.5f64.sqrt() }.into())),
            named("logistic", Shape::Law(Logistic { location: 0.0, scale: s3 / std::f64::consts::PI }.into())),
        ],
        Case::LogMean => {
            let w = log_mean_weibull();
            vec![named("log-normal", Shape::Law(log_mean_lognormal().into())), (format!("Weibull, shape ${}$", num_short(w.shape, 3)), Shape::Law(w.into()))]
        }
        Case::Logs => vec![named("two humps, tilted", Shape::TwoHumps), named("a step, tilted", Shape::Step)],
        Case::Abs => vec![
            named("normal", Shape::Law(Dist::Normal { mean: 0.0, sd: (std::f64::consts::PI / 2.0).sqrt() }.into())),
            named("uniform on −2 to 2", Shape::Law(Dist::Uniform { lo: -2.0, hi: 2.0 }.into())),
            named("logistic", Shape::Law(Logistic { location: 0.0, scale: 0.5 / std::f64::consts::LN_2 }.into())),
        ],
        Case::Count => {
            let mut v = Vec::new();
            match base {
                Base::Even => v.push(named("Poisson", Shape::Law(Dist::Poisson { mean: COUNT_MEAN }.into()))),
                Base::Other => v.push(named("geometric", Shape::Law(NegativeBinomial { r: 1.0, p: 1.0 / (1.0 + COUNT_MEAN) }.into()))),
            }
            v.push(named("binomial, $n = 6$", Shape::Law(Dist::Binomial { n: 6, p: 0.5 }.into())));
            v.push(named("uniform on 0 to 6", Shape::Law(laws::DiscreteUniform { lo: 0, hi: 6 }.into())));
            v.push(named("negative binomial, $r = 2$", Shape::Law(NegativeBinomial { r: 2.0, p: 0.4 }.into())));
            v
        }
    }
}

impl Setup {
    fn new(case: Case, base: Base) -> Setup {
        // the grid: (lo, hi, cells, cells to a bar, the x range shown)
        // (the bell's cells are √3/139 wide, so that the uniform rival's ends, ±√3, fall
        // on their edges: a jump inside a cell would put its entropy out by 0.003)
        let bell = 3f64.sqrt() / 139.0;
        let (lo, hi, n, group, shown) = match case {
            Case::Range => (RANGE[0], RANGE[1], 180, 5, [0.0, 11.0]),
            Case::Mean => (0.0, 12.0, 960, 8, [0.0, 5.0]),
            Case::MeanVar => (-642.0 * bell, 642.0 * bell, 1284, 6, [-4.0, 4.0]),
            Case::LogMean => (0.0, 16.0, 1600, 8, [0.0, 4.0]),
            Case::Logs => (0.0, 1.0, 400, 8, [0.0, 1.0]),
            Case::Abs => (-12.0, 12.0, 1200, 5, [-5.0, 5.0]),
            Case::Count => (0.0, 60.0, 61, 1, [-0.5, 14.5]),
        };
        let (x, cell): (Vec<f64>, f64) = if case.discrete() {
            ((0..n).map(|k| k as f64).collect(), 1.0)
        } else {
            let d = (hi - lo) / n as f64;
            ((0..n).map(|i| lo + (i as f64 + 0.5) * d).collect(), d)
        };
        let w: Vec<f64> = x
            .iter()
            .map(|&x| match (case.discrete(), base) {
                (true, Base::Even) => 0.0,
                (true, Base::Other) => -st::ln_gamma(x + 1.0),
                (false, Base::Even) => cell.ln(),
                (false, Base::Other) => cell.ln() - x.ln(),
            })
            .collect();
        let (stats, facts): (Vec<Vec<f64>>, Vec<f64>) = match case {
            Case::Range => (Vec::new(), Vec::new()),
            Case::Mean => (vec![x.clone()], vec![1.0]),
            Case::MeanVar => (vec![x.clone(), x.iter().map(|v| v * v).collect()], vec![0.0, 1.0]),
            Case::LogMean => (vec![x.iter().map(|v| v.ln()).collect(), x.clone()], log_mean_facts().to_vec()),
            Case::Logs => (vec![x.iter().map(|v| v.ln()).collect(), x.iter().map(|v| (-v).ln_1p()).collect()], logs_facts().to_vec()),
            Case::Abs => (vec![x.iter().map(|v| v.abs()).collect()], vec![1.0]),
            Case::Count => (vec![x.clone()], vec![COUNT_MEAN]),
        };
        let space = Space { x, w, stats, facts };
        let (lambda, answer) = tilted(&space.w, &space.stats, &space.facts, &[]);
        let best = space.entropy(&answer);
        let rivals = rival_shapes(case, base)
            .into_iter()
            .map(|(name, shape)| {
                let ln: Vec<f64> = space.x.iter().map(|&x| shape.density(x).ln()).collect();
                let p = tilted(&ln, &space.stats, &space.facts, &[]).1;
                let entropy = space.entropy(&p);
                Rival { name, p, entropy }
            })
            .collect();
        Setup { case, base, space, cell, group, shown, answer, lambda, best, exact: answer_entropy(case, base), rivals }
    }

    /// The density (chance, for a count) of cell i under p, divided by the base: what the
    /// log chart takes the log of.
    fn over_base(&self, p: &[f64], i: usize) -> f64 {
        p.get(i).copied().unwrap_or(0.0) / self.space.w.get(i).map_or(1.0, |w| w.exp())
    }

    /// The density (chance, for a count) of cell i under p.
    fn height(&self, p: &[f64], i: usize) -> f64 {
        p.get(i).copied().unwrap_or(0.0) / self.cell
    }
}

// ----- counting throws ---------------------------------------------------------------------------

/// The numbers of balls a throw can have, and the average box number kept.
const THROW_SIZES: [usize; 3] = [20, 100, 500];
const MOST_BALLS: usize = 500;
/// Throws kept in one run, and how long the run takes (the first come one at a time).
const THROWS: usize = 400;
const THROW_SECONDS: f64 = 14.0;
/// The tops of the bars of so many of the latest throws are drawn.
const CLOUD: usize = 40;

/// P(S_m = s) for the sum S_m of m fair dice, for m = 0 to `MOST_BALLS` (row m holds s =
/// m to 6m), worked out once by adding one die at a time.
fn sums() -> &'static Vec<Vec<f64>> {
    static TABLE: std::sync::OnceLock<Vec<Vec<f64>>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut rows: Vec<Vec<f64>> = Vec::with_capacity(MOST_BALLS + 1);
        rows.push(vec![1.0]);
        for m in 1..=MOST_BALLS {
            let prev = &rows[m - 1];
            let mut row = vec![0.0; 5 * m + 1];
            for (j, &v) in prev.iter().enumerate() {
                // (prev[j] is s = (m − 1) + j; adding face f gives s = m + j + f − 1)
                for f in 0..FACES {
                    row[j + f] += v / FACES as f64;
                }
            }
            rows.push(row);
        }
        rows
    })
}

/// P(S_m = s), 0 off the table.
fn sum_chance(m: usize, s: i64) -> f64 {
    let rows = sums();
    let Some(row) = rows.get(m) else { return 0.0 };
    let j = s - m as i64;
    if j < 0 {
        return 0.0;
    }
    row.get(j as usize).copied().unwrap_or(0.0)
}

/// The sum that n balls must come to for their average box to be 4.5 (n even).
fn kept_sum(n: usize) -> i64 {
    (9 * n / 2) as i64
}

/// What is known exactly about throws of n balls kept for averaging 4.5: the chance a
/// throw at random is kept; the average of their histograms (the share in each box);
/// and how far one kept throw's histogram typically is from the maximum-entropy bars,
/// the root of the expected sum of squared gaps over the boxes.
#[derive(Clone, Debug)]
struct Exact {
    chance: f64,
    mean: [f64; FACES],
    typical: f64,
}

fn exact_throws(n: usize) -> Exact {
    let n = n.clamp(2, MOST_BALLS);
    let s = kept_sum(n);
    let all = sum_chance(n, s);
    let (best, _) = best_die(Some(DIE_AVERAGE));
    let mut mean = [0.0; FACES];
    let mut typical = 0.0;
    for k in 0..FACES {
        let face = (k + 1) as i64;
        // by symmetry the share in box k averages P(ball 1 in k | the sum)
        let q = sum_chance(n - 1, s - face) / (FACES as f64 * all);
        let both = sum_chance(n - 2, s - 2 * face) / ((FACES * FACES) as f64 * all);
        let nf = n as f64;
        let second = (nf * q + nf * (nf - 1.0) * both) / (nf * nf);
        let var = (second - q * q).max(0.0);
        mean[k] = q;
        typical += var + (q - best[k]) * (q - best[k]);
    }
    Exact { chance: all, mean, typical: typical.sqrt() }
}

/// One throw of n balls among those whose boxes add up to `kept_sum(n)`, drawn ball by
/// ball from the chance of each box given what the rest must still add up to: exactly
/// as likely as each such throw is among all throws. The count in each box.
fn kept_throw(n: usize, rng: &mut Rng) -> [u32; FACES] {
    let n = n.clamp(2, MOST_BALLS);
    let mut left = kept_sum(n);
    let mut counts = [0u32; FACES];
    for j in 0..n {
        let after = n - 1 - j;
        let w: Vec<f64> = (1..=FACES as i64).map(|f| sum_chance(after, left - f)).collect();
        let total: f64 = w.iter().sum();
        let mut u = rng.f32() as f64 * total;
        let mut face = FACES;
        for (k, wk) in w.iter().enumerate() {
            if u < *wk {
                face = k + 1;
                break;
            }
            u -= wk;
        }
        // (rounding can leave u just past the last; take the last box with a chance)
        if face == FACES && w[FACES - 1] == 0.0 {
            face = w.iter().rposition(|v| *v > 0.0).map_or(FACES, |k| k + 1);
        }
        counts[face - 1] += 1;
        left -= face as i64;
    }
    counts
}

// ----- the experiments ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pane {
    Die,
    Named,
    Count,
}

impl Pane {
    const ALL: [Pane; 3] = [Pane::Die, Pane::Named, Pane::Count];

    fn word(self) -> &'static str {
        match self {
            Pane::Die => "a die",
            Pane::Named => "named laws",
            Pane::Count => "counting throws",
        }
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
}

const TRIALS: [Trial; 6] = [
    Trial {
        button: "nothing known",
        caption: r"Six faces, and nothing known but that their chances add up to 1. The climb starts from a lumpy die (entropy 1.584 nats) and every step of it raises the entropy, up to $\ln 6 = 1.792$, which only the even die reaches: on the log chart its bars lie on a level line. Drag a bar and climb again: it always ends there.",
    },
    Trial {
        button: "an average of 4.5",
        caption: r"Now the average roll is known to be 4.5 (pink when the bars break it). From a lumpy die with that average (entropy 1.429) the climb finds the one of largest entropy, 1.614 nats: $p = (0.054, 0.079, 0.114, 0.165, 0.240, 0.347)$, each face 1.449 times as likely as the one below it. On the log chart its bars lie on a straight line of slope $\lambda = 0.371$, the multiplier. Other dice with the same average have less: a straight slope (1.595) comes close; only 4 and 5 (0.693), only 1 and 6 (0.611).",
    },
    Trial {
        button: "a mean on the positive numbers",
        caption: r"A number known only to be at least 0, with mean 1. From the uniform on 0 to 2 (entropy 0.693) the climb reaches the exponential, $f(x) = e^{-x}$, entropy 1, above the half-normal (0.952), the gamma of shape 2 (0.884) and the Weibull of shape 2 (0.716) with the same mean. Its log is a straight line of slope $\lambda = -1$. Click a rival's name to climb from it.",
    },
    Trial {
        button: "a mean and a variance",
        caption: r"Any number, with mean 0 and variance 1: two facts, $E[x]$ and $E[x^2]$, and two multipliers. Two bells merge into one, the standard normal, entropy $\tfrac12 \ln(2\pi e) = 1.419$, above the logistic (1.405), the Laplace (1.347), the two bells (1.381) and the uniform (1.242). Its log is the parabola $c - x^2/2$.",
    },
    Trial {
        button: "throws that happen to average 4.5",
        caption: r"Throw 100 balls at random into six boxes and keep only the throws whose average box number comes out at exactly 4.5: about one throw in 2.1 billion. Those kept pile up round the bars of largest entropy, not round the even sixth. Over all such throws their average histogram is within 0.0014 of the green bars, and one throw's histogram is typically 0.078 from them (the root of its squared gaps added up; 0.076 in these 400 throws). With 20 balls, 0.17; with 500, 0.035. A histogram that $n$ balls can make in about $e^{nH}$ ways crowds out every other.",
    },
    Trial {
        button: "a different base: the Poisson",
        caption: r"Counts with mean 3. With every count weighed alike the answer is the geometric, $P(k) = \tfrac14 (\tfrac34)^k$ (it counts the failures before a success: 0, 1, 2, …), entropy 2.249. Weigh count $k$ by $1/k!$ instead, the base, and climb the entropy relative to it, $-\sum P(k) \ln(k!\,P(k))$: from the geometric ($-0.948$) the climb reaches the Poisson, $e^{-3} 3^k / k!$ ($-0.296$), whose $\ln(k!\,P(k))$ is a straight line of slope $\ln 3$. The choice of base is an assumption, like the facts.",
    },
];

/// The scene opens on the second experiment.
const OPENING: usize = 1;

// ----- the scene ---------------------------------------------------------------------------------

/// The die: what is known, the bars as the visitor left them, and their climb.
struct DieState {
    known: bool,
    average: f64,
    start: Vec<f64>,
    space: Space,
    climb: Climb,
    /// The temperature τ of the softmax slider (the last it was set to).
    tau: f32,
    /// The rival the bars were set to, if they still are.
    from: Option<usize>,
}

impl DieState {
    fn new(known: bool, average: f64, start: &[f64]) -> DieState {
        let space = die_space(known.then_some(average));
        let climb = Climb::new(&space, start);
        DieState { known, average, start: start.to_vec(), space, climb, tau: 2.7, from: Some(0) }
    }

    /// The facts or the bars have changed: a climb from the bars as they are.
    fn renew(&mut self) {
        self.from = None;
        self.space = die_space(self.known.then_some(self.average));
        self.climb = Climb::new(&self.space, &self.start);
    }
}

/// The run of kept throws.
struct Throws {
    n: usize,
    seed: u64,
    rng: Rng,
    kept: Vec<[u32; FACES]>,
    film: Film,
    exact: Exact,
}

impl Throws {
    fn new(n: usize, seed: u64) -> Throws {
        let mut film = Film::log(THROWS as f64, THROW_SECONDS);
        film.play();
        Throws { n, seed, rng: Rng::new(seed), kept: Vec::new(), film, exact: exact_throws(n) }
    }

    /// How many throws are shown by now (the film's place, rounded up: the newest is on
    /// its way in).
    fn due(&self) -> usize {
        (self.film.at().ceil() as usize).min(THROWS)
    }

    /// Make the throws due.
    fn catch_up(&mut self) {
        let due = self.due();
        while self.kept.len() < due {
            let t = kept_throw(self.n, &mut self.rng);
            self.kept.push(t);
        }
    }

    fn finish(&mut self) {
        self.film.seek(self.film.end());
        self.film.pause();
        self.catch_up();
    }

    /// How many throws have landed, the newest counted in part (from 0 to those made).
    fn landing(&self) -> f64 {
        self.film.at().max(0.0).min(self.kept.len() as f64)
    }

    /// The histogram shown as the newest: on its way from the one before to the one
    /// landing now (from nothing, for the first).
    fn newest(&self) -> [f64; FACES] {
        let at = self.landing();
        let j = at.floor() as usize;
        let k = at - j as f64;
        if j >= self.kept.len() {
            return self.shares(self.kept.len().saturating_sub(1));
        }
        let before = if j == 0 { [0.0; FACES] } else { self.shares(j - 1) };
        let next = self.shares(j);
        let mut out = [0.0; FACES];
        for b in 0..FACES {
            out[b] = before[b] + (next[b] - before[b]) * k;
        }
        out
    }

    /// The shares in each box of throw i.
    fn shares(&self, i: usize) -> [f64; FACES] {
        let mut s = [0.0; FACES];
        if let Some(t) = self.kept.get(i) {
            for k in 0..FACES {
                s[k] = t[k] as f64 / self.n as f64;
            }
        }
        s
    }

    /// Each landed throw with its weight: 1, and the one landing now its share.
    fn weights(&self) -> Vec<(usize, f64)> {
        let at = self.landing();
        let whole = at.floor() as usize;
        let mut w: Vec<(usize, f64)> = (0..whole.min(self.kept.len())).map(|i| (i, 1.0)).collect();
        if whole < self.kept.len() && at > whole as f64 {
            w.push((whole, at - whole as f64));
        }
        w
    }

    /// The average of the landed throws' histograms (the one landing counted in part).
    fn mean(&self) -> Option<[f64; FACES]> {
        let w = self.weights();
        let total: f64 = w.iter().map(|x| x.1).sum();
        if total.is_nan() || total <= 0.0 {
            return None;
        }
        let mut m = [0.0; FACES];
        for (i, wi) in w {
            let s = self.shares(i);
            for k in 0..FACES {
                m[k] += wi * s[k] / total;
            }
        }
        Some(m)
    }

    /// The root of the mean over the landed throws of the summed squared gaps between a
    /// throw's histogram and the bars of largest entropy.
    fn typical(&self) -> Option<f64> {
        let w = self.weights();
        let total: f64 = w.iter().map(|x| x.1).sum();
        if total.is_nan() || total <= 0.0 {
            return None;
        }
        let (best, _) = best_die(Some(DIE_AVERAGE));
        let sum: f64 = w.iter().map(|&(i, wi)| wi * self.shares(i).iter().zip(&best).map(|(s, b)| (s - b) * (s - b)).sum::<f64>()).sum();
        Some((sum / total).sqrt())
    }
}

/// The seed every experiment's throws start from.
const SEED: u64 = 7;

pub struct MaxEnt {
    pane: Pane,
    die: DieState,
    case: Case,
    base: Base,
    /// The rival the named laws' climb starts from.
    from: usize,
    /// Entropies with x measured in units ten times smaller.
    tenths: bool,
    setups: Vec<(Case, Base, Setup)>,
    climb: Climb,
    throws: Throws,
    look: Look,
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
    /// A bar of the die is held.
    holding: bool,
}

/// What glides on the picture, kept apart from the true numbers.
#[derive(Default)]
struct Look {
    /// The die's six bars, the answer's, and the chart's top.
    die: Glide,
    die_best: Glide,
    die_top: Glide,
    /// The rivals chart's entropy range.
    side: Glide,
    /// The named law's bars, and its chart's top.
    bars: Glide,
    top: Glide,
    /// The counting chart's top.
    count_top: Glide,
    /// What the glides were last set for: a new one is put in place at once.
    key: Option<(Pane, Case, Base, bool)>,
    labels: [Labels; 4],
    axes: [Axis; 8],
    moving: bool,
}

impl MaxEnt {
    fn create() -> MaxEnt {
        let die = DieState::new(true, DIE_AVERAGE, &LUMPY_45);
        let setup = Setup::new(Case::Mean, Base::Even);
        let climb = Climb::new(&setup.space, &setup.rivals[0].p);
        let mut m = MaxEnt {
            pane: Pane::Die,
            die,
            case: Case::Mean,
            base: Base::Even,
            from: 0,
            tenths: false,
            setups: vec![(Case::Mean, Base::Even, setup)],
            climb,
            throws: Throws::new(THROW_SIZES[1], SEED),
            look: Look::default(),
            canvas: None,
            holding: false,
        };
        m.set_up(OPENING);
        m
    }

    /// The setup of a case with a base, made the first time it is asked for.
    fn setup_of(&mut self, case: Case, base: Base) -> &Setup {
        let base = if case.other_base().is_some() { base } else { Base::Even };
        let at = match self.setups.iter().position(|(c, b, _)| *c == case && *b == base) {
            Some(i) => i,
            None => {
                self.setups.push((case, base, Setup::new(case, base)));
                self.setups.len() - 1
            }
        };
        &self.setups[at].2
    }

    /// The setup shown.
    fn setup(&self) -> &Setup {
        let base = if self.case.other_base().is_some() { self.base } else { Base::Even };
        self.setups.iter().find(|(c, b, _)| *c == self.case && *b == base).map(|t| &t.2).unwrap_or(&self.setups[0].2)
    }

    /// The named laws: case, base and start chosen, a climb from the start (playing if
    /// `play`).
    fn choose(&mut self, case: Case, base: Base, from: usize, play: bool) {
        let base = if case.other_base().is_some() { base } else { Base::Even };
        let setup = self.setup_of(case, base);
        let from = from.min(setup.rivals.len().saturating_sub(1));
        let start = setup.rivals.get(from).map(|r| r.p.clone()).unwrap_or_default();
        let mut climb = Climb::new(&setup.space, &start);
        if play {
            climb.play(&setup.space);
        }
        (self.case, self.base, self.from, self.climb) = (case, base, from, climb);
    }

    /// Set up one of the experiments in `TRIALS`: every setting its lesson depends on.
    fn set_up(&mut self, k: usize) {
        self.tenths = false;
        self.holding = false;
        match k.min(TRIALS.len() - 1) {
            0 => {
                self.pane = Pane::Die;
                self.die = DieState::new(false, DIE_AVERAGE, &LUMPY);
                self.die.climb.play(&self.die.space);
            }
            1 => {
                self.pane = Pane::Die;
                self.die = DieState::new(true, DIE_AVERAGE, &LUMPY_45);
                self.die.climb.play(&self.die.space);
            }
            2 => {
                self.pane = Pane::Named;
                self.choose(Case::Mean, Base::Even, 0, true);
            }
            3 => {
                self.pane = Pane::Named;
                self.choose(Case::MeanVar, Base::Even, 0, true);
            }
            4 => {
                self.pane = Pane::Count;
                self.throws = Throws::new(THROW_SIZES[1], SEED);
            }
            _ => {
                self.pane = Pane::Named;
                self.choose(Case::Count, Base::Other, 0, true);
            }
        }
    }

    /// The die's climb or the named laws', whichever is shown.
    fn climbing(&self) -> bool {
        match self.pane {
            Pane::Die => self.die.climb.playing,
            Pane::Named => self.climb.playing,
            Pane::Count => false,
        }
    }

    /// Play or pause the climb shown.
    fn climb_button(&mut self) {
        match self.pane {
            Pane::Die => {
                let d = &mut self.die;
                if d.climb.playing {
                    d.climb.playing = false;
                } else {
                    d.climb.play(&d.space);
                }
            }
            Pane::Named => {
                if self.climb.playing {
                    self.climb.playing = false;
                } else {
                    let space = self.setup().space.clone();
                    self.climb.play(&space);
                }
            }
            Pane::Count => {
                let t = &mut self.throws;
                if t.film.playing {
                    t.film.pause();
                } else {
                    if t.film.ended() {
                        *t = Throws::new(t.n, t.seed);
                    }
                    t.film.play();
                }
            }
        }
    }

    /// Back to the climb's start (or new throws).
    fn back_button(&mut self) {
        match self.pane {
            Pane::Die => {
                let from = self.die.from;
                self.die.renew();
                self.die.from = from;
            }
            Pane::Named => self.choose(self.case, self.base, self.from, false),
            Pane::Count => {
                let (n, seed) = (self.throws.n, self.throws.seed.wrapping_add(1));
                self.throws = Throws::new(n, seed);
            }
        }
    }

    /// The probabilities of the die as they are now.
    fn die_now(&self) -> &[f64] {
        &self.die.climb.p
    }

    /// Run whatever is shown to its end at once.
    fn all_at_once(&mut self) {
        match self.pane {
            Pane::Die => {
                let d = &mut self.die;
                d.climb.finish(&d.space);
            }
            Pane::Named => {
                let space = self.setup().space.clone();
                self.climb.finish(&space);
            }
            Pane::Count => self.throws.finish(),
        }
    }
}

// ----- the panel ---------------------------------------------------------------------------------

/// ln 10: what measuring x in units ten times smaller adds to a density's entropy.
fn ln10() -> f64 {
    std::f64::consts::LN_10
}

impl MaxEnt {
    /// What measuring in tenths adds to the entropies shown (only a density's, against the
    /// even base: against 1/x a change of units changes nothing).
    fn shift(&self) -> f64 {
        if self.pane == Pane::Named && self.tenths && !self.case.discrete() && self.base_now() == Base::Even {
            ln10()
        } else {
            0.0
        }
    }

    /// The base in use (the even one for a case that has no other).
    fn base_now(&self) -> Base {
        if self.case.other_base().is_some() {
            self.base
        } else {
            Base::Even
        }
    }

    fn key(&self) -> Vec<(Color, &'static str)> {
        match self.pane {
            Pane::Die => vec![
                (ESTIMATE, r"yellow: the die as it is now (drag the tops of its bars), its entropy, its $\ln p$"),
                (TRUTH, r"green: the die of largest entropy with the facts known: the climb's end"),
                (ASSUMED, "purple: what is known (pink when the bars break it)"),
                (OTHER, "orange: other dice with the same facts, and their entropies"),
            ],
            Pane::Named => vec![
                (ESTIMATE, r"yellow: the curve being climbed (bars of a fine grid), its entropy, its log"),
                (TRUTH, r"green: the named law of largest entropy with these facts, exactly"),
                (ASSUMED, "purple: what is known (pink when the curve breaks it)"),
                (OTHER, "orange: rivals with the same facts (the climb's start, faint), and their entropies"),
            ],
            Pane::Count => vec![
                (DATA, r"cyan: the newest kept throw's histogram, the shares of its balls in each box, and the tops of the forty before it; at the right, how far one kept throw's histogram typically is from the green bars, for each $n$ (the dot: in these throws)"),
                (ESTIMATE, "yellow: the average histogram of the throws kept so far; at the right, how far the average over all such throws is from the green bars"),
                (TRUTH, "green: the die of largest entropy with average 4.5"),
                (pal::DIM, r"grey, dashed: $\tfrac16$, what each box gets on average over all throws"),
                (pal::WHITE, "white: the chance that a throw at random is kept, for each number of balls"),
                (OTHER, r"orange: $e^{-nD}$, whose exponential rate the chance shares (the chance itself is about $\sqrt{14n}$ times smaller)"),
            ],
        }
    }

    fn numbers(&self, ui: &mut egui::Ui) {
        match self.pane {
            Pane::Die => {
                let p = self.die_now().to_vec();
                let (best, lambda) = best_die(self.die.known.then_some(self.die.average));
                ui::readout(ui, "entropy now", format!("{} nats", num(entropy_of(&p), 4)));
                ui::readout(ui, "the most it can be", format!("{} nats", num(entropy_of(&best), 4)));
                ui::readout(ui, "average roll now", num(average_roll(&p), 3));
                if self.die.known {
                    ui::readout(ui, "average known", num(self.die.average, 3));
                    if lambda.is_finite() {
                        ui::readout(ui, r"multiplier $\lambda$", format!("${}$", num_sig(lambda, 4)));
                        ui::readout(ui, r"factor a face $e^\lambda$", num_sig(lambda.exp(), 4));
                        if lambda.abs() > 1e-9 {
                            ui::readout(ui, r"temperature $\tau = 1/\lambda$", format!("${}$", num_sig(1.0 / lambda, 4)));
                        }
                    } else {
                        ui::readout(ui, r"multiplier $\lambda$", "none: only one die has this average");
                    }
                }
                ui::readout(ui, "the most for six faces, ln 6", num(6f64.ln(), 4));
            }
            Pane::Named => {
                let shift = self.shift();
                let s = self.setup();
                let h_word = if s.base == Base::Even { "entropy" } else { "entropy relative to the base" };
                ui::readout(ui, &format!("{h_word} now"), format!("${}$", num_sig(s.space.entropy(&self.climb.p) + shift, 4)));
                ui::readout(ui, &format!("{} (the most)", answer_name(s.case, s.base)), format!("${}$", num_sig(s.best + shift, 4)));
                ui::readout(ui, "  exactly", format!("${}$", num_sig(s.exact + shift, 4)));
                for r in &s.rivals {
                    ui::readout(ui, &r.name, format!("${}$", num_sig(r.entropy + shift, 4)));
                }
                for (j, l) in s.lambda.iter().enumerate() {
                    // (a multiplier that is 0 comes out of the solver within rounding of it)
                    let l = if l.abs() < 1e-9 { 0.0 } else { *l };
                    ui::readout(ui, &format!(r"multiplier $\lambda_{}$", j + 1), format!("${}$", num_sig(l, 4)));
                }
            }
            Pane::Count => {
                let t = &self.throws;
                let e = &t.exact;
                ui::readout(ui, "balls in a throw", num_count(t.n));
                ui::readout(ui, "throws kept so far", num_count(t.kept.len()));
                ui::readout(ui, "a random throw is kept once in", format!("${}$", num_sig(1.0 / e.chance, 3)));
                ui::readout(ui, "average histogram's largest gap (all throws)", num_sig(e.mean.iter().zip(best_die(Some(DIE_AVERAGE)).0).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max), 2));
                ui::readout(ui, "one throw typically (all throws)", num_sig(e.typical, 3));
                if let Some(v) = t.typical() {
                    ui::readout(ui, "  in these throws", num_sig(v, 3));
                }
            }
        }
    }
}

impl Scene for MaxEnt {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.climbing() || (self.pane == Pane::Count && self.throws.film.playing) || self.look.moving || self.holding
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("tops of the die's bars: drag    a rival's name: click to climb from it    buttons on the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"Suppose only a few facts are known about a random quantity: its range, perhaps its average. Many distributions agree with them. The principle of maximum entropy picks the one with the largest entropy $H = -\sum p \ln p$: the one that commits to nothing beyond what is known. Its answer, where there is one that gives every value some chance, has one form, one multiplier $\lambda_j$ for each average $E[T_j(x)]$ known:",
        );
        ui::equation(ui, r"p(x) \propto h(x)\, e^{\lambda_1 T_1(x) + \lambda_2 T_2(x) + \cdots}");
        ui::note(ui, r"where $h$ is the base, every value alike unless said otherwise. Many distributions with names turn out to be its answers. It is a rule for choosing, with an argument for it (counting throws, below), not a law that nature obeys.");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The picture");
        let mut pane = Pane::ALL.iter().position(|p| *p == self.pane).unwrap_or(0);
        let words: Vec<&str> = Pane::ALL.iter().map(|p| p.word()).collect();
        if ui::choice(ui, &words, &mut pane) {
            self.pane = Pane::ALL[pane.min(Pane::ALL.len() - 1)];
        }
        match self.pane {
            Pane::Die => {
                let mut known = self.die.known as usize;
                if ui::choice(ui, &["nothing known", "the average is known"], &mut known) {
                    self.die.known = known == 1;
                    self.die.renew();
                }
                if self.die.known {
                    let mut m = self.die.average as f32;
                    if ui::slider(ui, "average roll", &mut m, 1.0..=6.0) {
                        self.die.average = m as f64;
                        self.die.renew();
                    }
                }
                ui::note(ui, "Drag the tops of the bars: the others give way so that all add up to 1. The climb starts from the bars as they are; if they break the average, it first tilts them until they keep it.");
                ui::note(ui, r"In physics the same rule, with a known average energy $E$, gives the Boltzmann distribution $p \propto e^{-\beta E}$: the multiplier is $-\beta$, where $\beta$ is one over the temperature (in units of energy). The softmax with a temperature $\tau$, $p_k \propto e^{z_k/\tau}$, is the same formula; here the scores $z_k$ are the faces:");
                let mut tau = self.die.tau;
                if ui::slider_log(ui, r"temperature $\tau$", &mut tau, 0.15..=60.0) {
                    self.die.tau = tau;
                    let p = softmax_die(tau as f64);
                    self.die.known = true;
                    self.die.average = average_roll(&p);
                    self.die.start = p;
                    self.die.renew();
                }
            }
            Pane::Named => {
                let mut c = Case::ALL.iter().position(|c| *c == self.case).unwrap_or(0);
                let words: Vec<&str> = Case::ALL.iter().map(|c| c.button()).collect();
                if ui::choice(ui, &words, &mut c) {
                    self.choose(Case::ALL[c.min(Case::ALL.len() - 1)], self.base, 0, false);
                }
                ui::note(ui, &format!("Known: {}.", self.case.known()));
                if let Some(other) = self.case.other_base() {
                    let mut b = (self.base == Base::Other) as usize;
                    let even = if self.case.discrete() { "base 1: every count alike" } else { r"base 1: every length alike" };
                    let other_word = if self.case.discrete() { format!("base {other}: count $k$ weighed by $1/k!$") } else { format!(r"base {other}: every ratio alike (lengths in $\ln x$)") };
                    if ui::choice(ui, &[even, &other_word], &mut b) {
                        self.choose(self.case, if b == 1 { Base::Other } else { Base::Even }, 0, false);
                    }
                    ui::note(ui, r"With a base $h$, what is climbed is the entropy relative to it, $-\sum p \ln(p/h)$ ($-\int f \ln(f/h)$ for a density): the answer is then $h$ times the same exponential. Which base is right is an assumption, like the facts.");
                }
                let names: Vec<String> = self.setup().rivals.iter().map(|r| r.name.clone()).collect();
                let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                let mut from = self.from;
                if ui::choice(ui, &refs, &mut from) {
                    self.choose(self.case, self.base, from, false);
                }
                ui::note(ui, r"The climb's start: a rival with the same facts. A curve that does not keep them is first tilted (multiplied by $e^{\lambda \cdot T(x)}$ and scaled) until it does; the rivals called tilted are made that way.");
                if !self.case.discrete() {
                    ui::checkbox(ui, &mut self.tenths, r"measure $x$ in units ten times smaller");
                    ui::note(ui, r"A density's entropy depends on the units of $x$: in units ten times smaller every density is a tenth as tall and ten times as wide, and every entropy is $\ln 10 = 2.303$ more. The order of the rivals is the same in any units. A change of scale that is not a stretch (to $\ln x$, say) can change the winner: that is what the base is for.");
                }
            }
            Pane::Count => {
                let mut i = THROW_SIZES.iter().position(|n| *n == self.throws.n).unwrap_or(1);
                let words: Vec<String> = THROW_SIZES.iter().map(|n| format!("{n} balls")).collect();
                let refs: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
                if ui::choice(ui, &refs, &mut i) {
                    self.throws = Throws::new(THROW_SIZES[i.min(THROW_SIZES.len() - 1)], SEED);
                }
                ui::note(ui, r"Each ball lands in one of six boxes, numbered 1 to 6, each box as likely as the others. Of all the ways to throw $n$ balls, only a few have an average box number of exactly 4.5; the scene draws those directly, ball by ball, each exactly as often as it is among such throws (a sieve that threw at random and kept only these would give the same, but it would need about 605 throws for each one kept with 20 balls, and two billion with 100).");
            }
        }
        ui.horizontal(|ui| {
            let word = match self.pane {
                Pane::Count => self.throws.film.word(),
                Pane::Die => self.die.climb.word(),
                Pane::Named => self.climb.word(),
            };
            if ui.button(ui::label_text(ui, word, 12.5, None, false)).clicked() {
                self.climb_button();
            }
            let back = if self.pane == Pane::Count { "new throws" } else { "back to the start" };
            if ui.button(ui::label_text(ui, back, 12.5, None, false)).clicked() {
                self.back_button();
            }
            if ui.button(ui::label_text(ui, "to the end", 12.5, None, false)).clicked() {
                self.all_at_once();
            }
        });

        ui::section(ui, "Reading the picture");
        ui::key(ui, &self.key());

        ui::section(ui, "Words");
        ui::term(ui, "Entropy:", r"$H = -\sum p \ln p$, in nats (natural logarithms; 1 nat is 1.44 bits): how uncertain a distribution leaves the outcome. For a density, $-\int f \ln f\,dx$.");
        ui::term(ui, "Fact:", r"what is known: the range, or the average $E[T(x)]$ of some function $T$ of the outcome (its statistic).");
        ui::term(ui, r"Multiplier $\lambda$:", r"a Lagrange multiplier, one for each fact: the answer is $p \propto h\,e^{\lambda \cdot T}$.");
        ui::term(ui, "Climb:", r"from a start that keeps the facts (or has first been tilted until it does), a path to the answer along which every fact holds and the entropy rises all the way: at each moment $\ln(p/h)$ moves towards the nearest $c + \lambda \cdot T(x)$ (nearest with each $x$ weighed by its chance), at the rate it differs from it. Its path is $p \propto p_0^{1-s}\, h^s\, e^{\lambda_s \cdot T(x)}$, $s$ from 0 to 1.");
        ui::term(ui, "Base:", r"the weighing $h$ that counts as knowing nothing: the answer when no average is known. Every value alike, unless said otherwise.");
        ui::term(ui, "Relative entropy:", r"$-\sum p \ln(p/h)$. When $h$ is itself a distribution it is minus the Kullback–Leibler divergence $D(p \,\|\, h)$, so the largest is the closest to $h$.");
        ui::term(ui, "Exponential family:", r"the distributions $h(x)\,e^{\lambda \cdot T(x) - A(\lambda)}$: exactly the answers of maximum entropy.");
        ui::term(ui, "Softmax:", r"$p_k = e^{z_k/\tau}/\sum_j e^{z_j/\tau}$, scores turned into chances at a temperature $\tau$.");

        ui::section(ui, "Numbers");
        self.numbers(ui);
        ui::see_also(
            ui,
            &[
                ("entropy", "entropy and the Kullback–Leibler divergence"),
                ("lagrange", "multipliers: the highest point under a constraint"),
                ("expfamily", "the family the answers make up"),
                ("exponential", "the exponential, the answer for a known mean"),
                ("normal", "the bell, the answer for a known mean and variance"),
                ("lossgrad", "the softmax with a temperature"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        self.draw(f);
    }
}

// ----- the layout ----------------------------------------------------------------------------------

struct Layout {
    size: Vec2,
    narrow: bool,
    text: f32,
    small: f32,
    tabs: Vec<Rect>,
    run: Vec<Rect>,
    /// The pane's own buttons (the die's two, the seven cases, the three sizes).
    row: Vec<Rect>,
    /// The two bases, where the case has two.
    base: Vec<Rect>,
    /// The charts' rectangles (the data's; names and numbers go round them).
    main: Rect,
    log: Rect,
    side: Rect,
}

/// The words of the pane's own buttons.
fn row_words(pane: Pane) -> Vec<&'static str> {
    match pane {
        Pane::Die => vec!["nothing known", "average known"],
        Pane::Named => Case::ALL.iter().map(|c| c.button()).collect(),
        Pane::Count => vec!["20 balls", "100 balls", "500 balls"],
    }
}

/// The words of the two bases' buttons.
fn base_words(case: Case) -> Vec<String> {
    match case.other_base() {
        Some(other) => vec!["base 1".to_string(), format!("base {other}")],
        None => Vec::new(),
    }
}

impl Layout {
    fn of(f: &Frame, pane: Pane, case: Case) -> Layout {
        let size = f.view_size().max(Vec2::splat(1.0));
        let narrow = size.x < 760.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (12.5, 11.5) };
        let margin = if narrow { 8.0 } else { 20.0 };
        let top = f.top_inset.max(0.0) + if narrow { 8.0 } else { 12.0 };
        let (x0, x1) = (margin, (size.x - margin).max(margin + 1.0));
        let h = if narrow { 24.0 } else { 26.0 };
        let gap = if narrow { 5.0 } else { 6.0 };
        let tab_words: Vec<&str> = Pane::ALL.iter().map(|p| p.word()).collect();
        let run_w = [f.text_size("❚❚ pause", text).x + 18.0, f.text_size("back to the start", text).x + 18.0];
        let words = row_words(pane);
        let bases = if pane == Pane::Named { base_words(case) } else { Vec::new() };
        let base_refs: Vec<&str> = bases.iter().map(|s| s.as_str()).collect();
        let (tabs, run, mut row, base, mut y);
        if !narrow {
            tabs = plot::button_row(f, &tab_words, x0, top, h, text, gap);
            let r1 = (Vec2::new(x1 - run_w[1], top), Vec2::new(x1, top + h));
            let r0 = (Vec2::new(r1.0.x - gap - run_w[0], top), Vec2::new(r1.0.x - gap, top + h));
            run = vec![r0, r1];
            y = top + h + 8.0;
            let base_row = plot::button_row(f, &base_refs, x0, y, h, text, gap);
            let base_w = base_row.last().map_or(0.0, |r| r.1.x - x0);
            let one = plot::button_row(f, &words, x0, y, h, text, gap);
            let end = one.last().map_or(x0, |r| r.1.x);
            if end + if base_w > 0.0 { 16.0 + base_w } else { 0.0 } <= x1 {
                row = one;
                base = base_row.iter().map(|r| (r.0 + Vec2::new(x1 - base_w - x0, 0.0), r.1 + Vec2::new(x1 - base_w - x0, 0.0))).collect();
                y += h;
            } else {
                // two rows of the case buttons, and the bases after the second
                let k = words.len().div_ceil(2);
                row = plot::even_row(k, x0, x1, y, h, gap);
                let room = if base_w > 0.0 { x1 - base_w - 16.0 } else { x1 };
                let rest = words.len() - k;
                row.extend(plot::even_row(rest, x0, x0 + (room - x0) * rest as f32 / k as f32, y + h + gap, h, gap));
                base = base_row.iter().map(|r| (r.0 + Vec2::new(x1 - base_w - x0, h + gap), r.1 + Vec2::new(x1 - base_w - x0, h + gap))).collect();
                y += 2.0 * h + gap;
            }
        } else {
            tabs = plot::even_row(3, x0, x1, top, h, gap);
            y = top + h + gap;
            // the run's two buttons, and the bases beside them
            let (w0, w1) = (f.text_size("❚❚ pause", text).x + 16.0, f.text_size("new throws", text).x + 16.0);
            run = vec![(Vec2::new(x0, y), Vec2::new(x0 + w0, y + h)), (Vec2::new(x0 + w0 + gap, y), Vec2::new(x0 + w0 + gap + w1.max(f.text_size("to the start", text).x + 16.0), y + h))];
            let after = run[1].1.x + 10.0;
            base = if bases.is_empty() { Vec::new() } else { plot::even_row(2, after, x1, y, h, gap) };
            y += h + gap;
            let k = if words.len() > 3 { words.len().div_ceil(2) } else { words.len() };
            row = plot::even_row(k, x0, x1, y, h, gap);
            if words.len() > k {
                row.extend(plot::even_row(words.len() - k, x0, x1, y + h + gap, h, gap));
                y += h + gap;
            }
            y += h;
        }
        // the charts, in what is left
        let bottom = size.y - if narrow { 6.0 } else { 10.0 };
        let y = y + if narrow { 4.0 } else { 8.0 };
        let (main, log, side);
        if !narrow {
            let split = x0 + (x1 - x0) * 0.56;
            main = (Vec2::new(x0 + 46.0, y + 48.0), Vec2::new(split - 18.0, (bottom - 36.0).max(y + 49.0)));
            let mid = y + (bottom - y) * 0.46;
            log = (Vec2::new(split + 46.0, y + 48.0), Vec2::new(x1 - 12.0, (mid - 34.0).max(y + 49.0)));
            side = (Vec2::new(split + 14.0, mid + 40.0), Vec2::new(x1 - 12.0, (bottom - 34.0).max(mid + 41.0)));
        } else {
            let span = (bottom - y).max(30.0);
            let (a, b) = (y + span * 0.40, y + span * 0.66);
            main = (Vec2::new(x0 + 38.0, y + 40.0), Vec2::new(x1 - 8.0, (a - 30.0).max(y + 41.0)));
            log = (Vec2::new(x0 + 38.0, a + 36.0), Vec2::new(x1 - 8.0, (b - 28.0).max(a + 37.0)));
            side = (Vec2::new(x0 + 4.0, b + 34.0), Vec2::new(x1 - 8.0, (bottom - 28.0).max(b + 35.0)));
        }
        Layout { size, narrow, text, small, tabs, run, row, base, main, log, side }
    }
}

// ----- drawing helpers ---------------------------------------------------------------------------

// The kinds of line drawn (see `plot::hold`), each with a count of its own.
/// The answer's lines on the main chart.
const K_MAIN: u8 = OWN;
/// The start's line.
const K_START: u8 = OWN + 1;
/// The climber's lines.
const K_CLIMB: u8 = OWN + 2;
/// The log chart's lines.
const K_LOG: u8 = OWN + 3;
/// The side chart's lines.
const K_SIDE: u8 = OWN + 4;
/// Leaders of labels.
const K_LEAD: u8 = OWN + 5;
/// The tops of the latest throws (more as throws come).
const K_CLOUD: u8 = OWN + 6;
/// The average of the kept throws (there from the first throw on).
const K_MEAN: u8 = OWN + 7;
/// The dots: the die's on the log chart; the rivals'; the climber's mark; the counts'.
const D_LOG: u8 = 0;
const D_SIDE: u8 = 1;
const D_NOW: u8 = 2;
const D_COUNT: u8 = 3;

fn hold(f: &mut Frame) {
    plot::hold(f, &[AXES, CURVES, MARKS, plot::BUTTONS, K_MAIN, K_START, K_CLIMB, K_LOG, K_SIDE, K_LEAD, K_CLOUD, K_MEAN], &[MARKS, K_SIDE], &[D_LOG, D_SIDE, D_NOW, D_COUNT]);
}

// The axes kept from frame to frame, by place.
const A_MAIN_X: usize = 0;
const A_MAIN_Y: usize = 1;
const A_LOG_X: usize = 2;
const A_LOG_Y: usize = 3;
const A_SIDE_X: usize = 4;
const A_SIDE_Y: usize = 5;

// The label sets, by chart.
const L_LOG: usize = 0;
const L_SIDE: usize = 1;

/// The chart's dark backing, as the course's charts have it, and its title.
fn chart(f: &mut Frame, p: &Plot, title: &str, size: f32) {
    if p.tiny() {
        return;
    }
    p.backing(f, 40.0, 32.0, 36.0, 8.0);
    p.title(f, title, size);
}

/// The outline of a bar from x0 to x1 up to y: its two sides and its top, as one line
/// of four points.
fn outline(x0: f64, x1: f64, y: f64) -> [(f64, f64); 4] {
    [(x0, 0.0), (x0, y), (x1, y), (x1, 0.0)]
}

/// A few lines of words on plates, one under another, from the top-left corner `at`.
fn plates(f: &mut Frame, at: Vec2, lines: &[(String, Color)], size: f32) {
    let mut y = at.y;
    for (text, color) in lines {
        f.caption_px(Vec2::new(at.x + 6.0, y + 3.0), text.as_str(), size, *color, Align2::LEFT_TOP);
        y += f.text_size(text, size).y + 8.0;
    }
}

/// The range of the named laws' log chart: the answer's log over the x shown, and some
/// way below it, where the starts' logs fall away.
fn log_range(case: Case, base: Base) -> [f64; 2] {
    match (case, base) {
        (Case::Range, Base::Even) => [-8.0, -1.0],
        (Case::Range, Base::Other) => [-6.0, 1.0],
        (Case::Mean, _) => [-7.0, 1.2],
        (Case::MeanVar, _) => [-8.5, 0.5],
        (Case::LogMean, _) => [-7.0, 1.0],
        (Case::Logs, _) => [-6.5, 1.5],
        (Case::Abs, _) => [-6.5, 0.5],
        (Case::Count, Base::Even) => [-7.0, 0.0],
        (Case::Count, Base::Other) => [-5.0, 14.0],
    }
}

/// The formula a log chart's answer follows: c + λ · T(x), with its statistics named.
fn law_formula(case: Case, base: Base, lambda: &[f64]) -> String {
    let left = match (case, base) {
        (Case::Count, Base::Even) => r"\ln P(k)",
        (Case::Count, Base::Other) => r"\ln(k!\,P(k))",
        (Case::Range, Base::Other) => r"\ln(x f(x))",
        _ => r"\ln f(x)",
    };
    let names: &[&str] = match case {
        Case::Range => &[],
        Case::Mean => &["x"],
        Case::MeanVar => &["x", "x^2"],
        Case::LogMean => &[r"\ln x", "x"],
        Case::Logs => &[r"\ln x", r"\ln(1 - x)"],
        Case::Abs => &["|x|"],
        Case::Count => &["k"],
    };
    let mut out = format!("{left} = c");
    for (l, name) in lambda.iter().zip(names) {
        if !l.is_finite() || l.abs() < 5e-4 {
            continue;
        }
        let sign = if *l < 0.0 { "-" } else { "+" };
        let coef = match num_short(l.abs(), 3) {
            one if one == "1" => String::new(),
            other => format!(r"{other}\,"),
        };
        out.push_str(&format!(" {sign} {coef}{name}"));
    }
    out
}

/// The facts as they are kept now: "E[x] = 1.000" for each, in purple, or in pink with
/// what they should be where they are broken.
fn fact_lines(case: Case, space: &Space, p: &[f64]) -> Vec<(String, Color)> {
    let names: &[&str] = match case {
        Case::Range => &[],
        Case::Mean => &["E[x]"],
        Case::MeanVar => &["E[x]", "E[x^2]"],
        Case::LogMean => &[r"E[\ln x]", "E[x]"],
        Case::Logs => &[r"E[\ln x]", r"E[\ln(1 - x)]"],
        Case::Abs => &["E[|x|]"],
        Case::Count => &["E[k]"],
    };
    let now = space.averages(p);
    names
        .iter()
        .zip(now.iter().zip(&space.facts))
        .map(|(name, (a, want))| {
            if (a - want).abs() <= 1e-3 * want.abs().max(1.0) {
                (format!("${name} = {}$", num(*want, 3)), ASSUMED)
            } else {
                (format!(r"${name} = {}$, not ${}$", num(*a, 3), num(*want, 3)), ALARM)
            }
        })
        .collect()
}

// ----- the frame ---------------------------------------------------------------------------------

impl MaxEnt {
    fn draw(&mut self, f: &mut Frame) {
        hold(f);
        let lay = Layout::of(f, self.pane, self.case);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.size.x < 160.0 || lay.size.y < 160.0;
        let key = (self.pane, self.case, self.base_now(), self.die.known);
        let snap = self.canvas != Some(lay.size) || self.look.key != Some(key);
        self.look.key = Some(key);
        self.look.moving = false;
        if !tiny {
            self.canvas = Some(lay.size);
            self.buttons(f, &lay);
        }
        self.advance(f);
        if tiny {
            return;
        }
        match self.pane {
            Pane::Die => self.draw_die(f, &lay, snap),
            Pane::Named => self.draw_named(f, &lay, snap),
            Pane::Count => self.draw_count(f, &lay, snap),
        }
    }

    /// The clocks of what is shown: the climb, the throws.
    fn advance(&mut self, f: &Frame) {
        match self.pane {
            Pane::Die => {
                let d = &mut self.die;
                d.climb.advance(&d.space, f.dt);
            }
            Pane::Named => {
                let base = self.base_now();
                if let Some(at) = self.setups.iter().position(|(c, b, _)| *c == self.case && *b == base) {
                    let space = &self.setups[at].2.space;
                    self.climb.advance(space, f.dt);
                }
            }
            Pane::Count => {
                self.throws.film.advance(f.dt);
                self.throws.catch_up();
            }
        }
    }

    /// The buttons over the picture.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.text;
        for (k, pane) in Pane::ALL.into_iter().enumerate() {
            if let Some(r) = lay.tabs.get(k) {
                if plot::button(f, *r, pane.word(), size, self.pane == pane) {
                    self.pane = pane;
                }
            }
        }
        let word = match self.pane {
            Pane::Count => self.throws.film.word(),
            Pane::Die => self.die.climb.word(),
            Pane::Named => self.climb.word(),
        };
        if plot::button(f, lay.run[0], word, size, false) {
            self.climb_button();
        }
        let back = match (self.pane, lay.narrow) {
            (Pane::Count, _) => "new throws",
            (_, true) => "to the start",
            _ => "back to the start",
        };
        if plot::button(f, lay.run[1], back, size, false) {
            self.back_button();
        }
        let words = row_words(self.pane);
        for (k, w) in words.iter().enumerate() {
            let Some(r) = lay.row.get(k) else { continue };
            let on = match self.pane {
                Pane::Die => self.die.known == (k == 1),
                Pane::Named => self.case == Case::ALL[k.min(Case::ALL.len() - 1)],
                Pane::Count => self.throws.n == THROW_SIZES[k.min(THROW_SIZES.len() - 1)],
            };
            if plot::button(f, *r, w, size, on) && !on {
                match self.pane {
                    Pane::Die => {
                        self.die.known = k == 1;
                        self.die.renew();
                    }
                    Pane::Named => self.choose(Case::ALL[k.min(Case::ALL.len() - 1)], self.base, 0, false),
                    Pane::Count => self.throws = Throws::new(THROW_SIZES[k.min(THROW_SIZES.len() - 1)], SEED),
                }
            }
        }
        if self.pane == Pane::Named {
            let bases = base_words(self.case);
            for (k, w) in bases.iter().enumerate() {
                let Some(r) = lay.base.get(k) else { continue };
                let b = if k == 0 { Base::Even } else { Base::Other };
                if plot::button(f, *r, w, size, self.base_now() == b) && self.base_now() != b {
                    self.choose(self.case, b, 0, false);
                }
            }
        }
    }
}

/// Set entry `i` of the distribution `p` to `v` (kept from 0 to 1); the others keep their
/// proportions to each other and give way, so that all still add up to 1 (if they are all
/// 0, they share what is left equally).
fn give_way(p: &mut [f64], i: usize, v: f64) {
    let n = p.len();
    if i >= n || n < 2 {
        return;
    }
    let v = if v.is_finite() { v.max(0.0).min(1.0) } else { p[i] };
    let rest: f64 = p.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, x)| x.max(0.0)).sum();
    for (j, x) in p.iter_mut().enumerate() {
        if j != i {
            *x = if rest > 1e-12 { x.max(0.0) * (1.0 - v) / rest } else { (1.0 - v) / (n - 1) as f64 };
        }
    }
    p[i] = v;
}

/// The exact curves of the counting pane, for every even n from 4 to `MOST_BALLS`.
fn exact_curves() -> &'static Vec<(usize, Exact)> {
    static CURVES_OF: std::sync::OnceLock<Vec<(usize, Exact)>> = std::sync::OnceLock::new();
    CURVES_OF.get_or_init(|| (2..=MOST_BALLS / 2).map(|h| 2 * h).map(|n| (n, exact_throws(n))).collect())
}

/// The largest gap between the average kept histogram and the bars of largest entropy.
fn mean_gap(e: &Exact) -> f64 {
    let (best, _) = best_die(Some(DIE_AVERAGE));
    e.mean.iter().zip(best).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// D = ln 6 − H(p*): the Kullback–Leibler divergence of the bars of largest entropy from
/// the even die, the rate at which kept throws grow rare.
fn rarity() -> f64 {
    6f64.ln() - entropy_of(&best_die(Some(DIE_AVERAGE)).0)
}

impl MaxEnt {
    // ----- the die ------------------------------------------------------------------------------

    fn draw_die(&mut self, f: &mut Frame, lay: &Layout, snap: bool) {
        let known = self.die.known.then_some(self.die.average);
        let (best, lambda) = best_die(known);
        let p = Plot::new(lay.main, [0.5, 6.5], [0.0, self.look.die_top.get(0).max(0.05) as f64]);
        // the handles first: the bars follow the hand
        let mut held = false;
        if !p.tiny() {
            for k in 0..FACES {
                let y = self.look.die.get(k) as f64;
                if let Some((_, to)) = p.handle(f, 100 + k as u32, (k + 1) as f64, y, pal::WHITE) {
                    let mut start = self.die.climb.p.clone();
                    give_way(&mut start, k, to);
                    self.die.start = start;
                    self.die.renew();
                    held = true;
                }
            }
        }
        self.holding = held;
        let now: Vec<f32> = self.die.climb.p.iter().map(|v| *v as f32).collect();
        let goal: Vec<f32> = best.iter().map(|v| *v as f32).collect();
        if snap || held {
            self.look.die.snap(&now);
        } else {
            self.look.moving |= self.look.die.follow(&now, f.real_dt, false);
        }
        if snap {
            self.look.die_best.snap(&goal);
        } else {
            self.look.moving |= self.look.die_best.follow(&goal, f.real_dt, false);
        }
        let most = now.iter().chain(&goal).fold(0.0f32, |a, b| a.max(*b));
        let top = [(most / 0.7).clamp(0.3, 1.45)];
        if snap || self.look.die_top.shown.is_empty() {
            self.look.die_top.snap(&top);
        } else if !held {
            self.look.moving |= self.look.die_top.follow(&top, f.real_dt, false);
        }
        let shown: Vec<f64> = (0..FACES).map(|k| self.look.die.get(k) as f64).collect();
        let shown_best: Vec<f64> = (0..FACES).map(|k| self.look.die_best.get(k) as f64).collect();

        // the main chart: the bars, the answer's outlines, what is known
        if !p.tiny() {
            let title = if lay.narrow { "a die: drag the tops of its bars" } else { "a die: drag the tops of its bars, then climb" };
            chart(f, &p, title, lay.text);
            self.look.axes[A_MAIN_X].x(f, &p, [0.5, 6.5], "face $k$", lay.small);
            self.look.axes[A_MAIN_Y].y(f, &p, [0.0, top[0] as f64], "chance $p_k$", lay.small);
            for k in 0..FACES {
                let x = (k + 1) as f64;
                p.bar(f, x - 0.36, x + 0.36, 0.0, shown[k], 0.0, ESTIMATE.a(0.55));
                p.path(f, K_MAIN, outline(x - 0.42, x + 0.42, shown_best[k]), 1.6, TRUTH);
            }
            let h_now = entropy_of(&self.die.climb.p);
            let h_best = entropy_of(&best);
            let mut lines = vec![(
                format!(r"entropy $H = {}${}, the most: $\textcolor{{green}}{{{}}}$", num(h_now, 3), if lay.narrow { "" } else { " nats" }, num(h_best, 3)),
                ESTIMATE,
            )];
            let avg = average_roll(&self.die.climb.p);
            match known {
                Some(m) if (avg - m).abs() <= 1e-3 => lines.push((format!(r"known: the average roll $E[k] = {}$", num(m, 2)), ASSUMED)),
                Some(m) => lines.push((format!(r"the average roll $E[k] = {}$, not ${}$", num(avg, 2), num(m, 2)), ALARM)),
                None => lines.push((r"known: nothing, but that the chances add up to 1".to_string(), ASSUMED)),
            }
            plates(f, p.rect.0 + Vec2::new(0.0, 2.0), &lines, lay.small);
        }

        // the log chart: ln p against the face
        let q = Plot::new(lay.log, [0.5, 6.5], [-6.0, 0.4]);
        if !q.tiny() {
            chart(f, &q, if lay.narrow { r"$\ln p_k$: the answer is a straight line" } else { r"$\ln p_k$ against the face $k$: the answer is a straight line" }, lay.text);
            self.look.axes[A_LOG_X].x(f, &q, [0.5, 6.5], "face $k$", lay.small);
            self.look.axes[A_LOG_Y].y(f, &q, [-6.0, 0.4], r"$\ln p_k$", lay.small);
            let c = shown_best[0].max(1e-300).ln() - lambda;
            let line: Vec<(f64, f64)> = if lambda.is_finite() { [0.75, 6.25].iter().map(|&x| (x, c + lambda * x)).collect() } else { vec![(0.75, f64::NAN), (6.25, f64::NAN)] };
            q.path_even(f, K_LOG, line, 60, 1.8, TRUTH);
            let pts: Vec<(f64, f64)> = (0..FACES).map(|k| ((k + 1) as f64, shown[k].max(1e-300).ln())).collect();
            q.path_even(f, K_CLIMB, pts.clone(), 80, 1.2, ESTIMATE.a(0.6));
            q.dots(f, D_LOG, &pts, 8.0, ESTIMATE);
            // (in the corner the line leaves free: it rises to the right for λ > 0)
            let corner = if lambda >= 0.0 { q.rect.0 + Vec2::new(6.0, 4.0) } else { Vec2::new(q.rect.1.x - 6.0, q.rect.0.y + 4.0) };
            let align = if lambda >= 0.0 { Align2::LEFT_TOP } else { Align2::RIGHT_TOP };
            let text = if !lambda.is_finite() {
                "one face only: no line, no multiplier".to_string()
            } else if lambda.abs() < 5e-4 {
                r"level: $\lambda = 0$, every face alike".to_string()
            } else {
                format!(r"slope $\lambda = {}$: each face $\times {}$", num(lambda, 3), num(lambda.exp(), 3))
            };
            let labels = vec![Label::new(corner, align, text, TRUTH).key("line")];
            self.look.moving |= self.look.labels[L_LOG].place(f, q.rect, lay.small, K_LEAD, labels);
        }

        // the rivals
        let rivals: Vec<(String, f64)> = die_rivals(known).into_iter().map(|(name, d)| (name, entropy_of(&d))).collect();
        let best_name = match known {
            None => "the even die".to_string(),
            Some(_) if lambda.is_finite() => format!(r"$p_k \propto {}^k$", num(lambda.exp(), 3)),
            Some(m) => format!("always a {}", m.round() as i64),
        };
        let now = entropy_of(&self.die.climb.p);
        if let Some(k) = self.draw_rivals(f, lay, &rivals, (best_name, entropy_of(&best)), now, self.die.from, "entropy (nats)", snap) {
            if let Some((_, d)) = die_rivals(known).into_iter().nth(k) {
                self.die.start = d;
                self.die.renew();
                self.die.from = Some(k);
                self.die.climb.play(&self.die.space);
            }
        }
    }

    // ----- the rivals ---------------------------------------------------------------------------

    /// The side chart of entropies: the answer's (green) and each rival's (orange), each
    /// rival's name a button that starts the climb from it, and the climber's entropy now
    /// (yellow). Returns the rival clicked.
    #[allow(clippy::too_many_arguments)]
    fn draw_rivals(&mut self, f: &mut Frame, lay: &Layout, rivals: &[(String, f64)], best: (String, f64), now: f64, start: Option<usize>, axis_name: &str, snap: bool) -> Option<usize> {
        let (min, max) = lay.side;
        let names_w = ((max.x - min.x) * if lay.narrow { 0.42 } else { 0.38 }).clamp(80.0, 230.0);
        // (a column for the numbers between the names and the chart)
        let numbers_w = f.text_size("−0.000", lay.small).x + 12.0;
        let rect = (Vec2::new(min.x + names_w + numbers_w + 10.0, min.y), max);
        let rows = rivals.len() + 1;
        // the entropies' range, gliding
        let values = rivals.iter().map(|r| r.1).chain([best.1, now]).filter(|v| v.is_finite());
        let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let (lo, hi) = if lo.is_finite() { (lo, hi) } else { (0.0, 1.0) };
        let pad = ((hi - lo) * 0.12).max(0.05);
        let goal = [(lo - pad) as f32, (hi + pad) as f32];
        if snap || self.look.side.shown.len() != 2 {
            self.look.side.snap(&goal);
        } else {
            self.look.moving |= self.look.side.follow(&goal, f.real_dt, false);
        }
        let p = Plot::new(rect, [self.look.side.get(0) as f64, self.look.side.get(1) as f64], [0.0, rows as f64]);
        if p.tiny() || max.x - min.x < 120.0 {
            return None;
        }
        hud_panel(f, min - Vec2::new(6.0, 34.0), max + Vec2::new(8.0, 30.0));
        f.text_px(Vec2::new(min.x, min.y - 10.0), if lay.narrow { "entropy, with the same facts" } else { "the entropy of each, with the same facts (click a name to climb from it)" }, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        self.look.axes[A_SIDE_X].x(f, &p, [goal[0] as f64, goal[1] as f64], axis_name, lay.small);
        let row_h = p.height() / rows as f32;
        let button_h = (row_h - 4.0).clamp(8.0, 24.0);
        let y_of = |i: usize| rows as f64 - i as f64 - 0.5;
        let mut clicked = None;
        // the answer's row, then the rivals' in their order
        let size = lay.small;
        let best_y = p.px_y(y_of(0));
        if row_h >= 10.0 {
            f.text_px(Vec2::new(min.x + names_w, best_y), &best.0, size, TRUTH, Align2::RIGHT_CENTER);
        }
        for (i, (name, _)) in rivals.iter().enumerate() {
            let y = p.px_y(y_of(i + 1));
            let r = (Vec2::new(min.x, y - 0.5 * button_h), Vec2::new(min.x + names_w, y + 0.5 * button_h));
            if row_h >= 10.0 && plot::button(f, r, name, size, start == Some(i)) {
                clicked = Some(i);
            }
        }
        // the guides, the dots and their numbers
        let mut guides = Vec::with_capacity(2 * rows);
        let mut pts = Vec::with_capacity(rows);
        for (i, (_, h)) in std::iter::once(&(String::new(), best.1)).chain(rivals.iter()).enumerate() {
            guides.push((p.x[0], y_of(i)));
            guides.push((*h, y_of(i)));
            pts.push((*h, y_of(i)));
        }
        for pair in guides.chunks(2) {
            p.path_even(f, K_SIDE, pair.iter().copied(), 12, 1.0, pal::DIM.a(0.35));
        }
        p.vline(f, K_SIDE, best.1, 1.2, TRUTH.a(0.6), true);
        p.dots(f, D_SIDE, &pts[..1], 9.0, TRUTH);
        p.dots(f, D_SIDE, &pts[1..], 8.0, OTHER);
        if row_h >= 10.0 {
            for (i, (x, y)) in pts.iter().enumerate() {
                let color = if i == 0 { TRUTH } else { OTHER };
                f.text_px(Vec2::new(p.rect.0.x - 8.0, p.px_y(*y)), num(*x, 3), size, color, Align2::RIGHT_CENTER);
            }
        }
        let mut labels = Vec::with_capacity(1);
        // the climber now: a mark across the rows
        let x_now = now.max(p.x[0]).min(p.x[1]);
        let line = [(x_now, 0.0), (x_now, rows as f64)];
        p.path_even(f, K_CLIMB, line, 24, 2.0, ESTIMATE.a(0.85));
        p.dots(f, D_NOW, &[(x_now, 0.0)], 8.0, ESTIMATE);
        let foot = p.at(x_now, 0.0);
        labels.push(Label::new(foot + Vec2::new(5.0, -3.0), Align2::LEFT_BOTTOM, format!("now ${}$", num(now, 3)), ESTIMATE).or(foot + Vec2::new(-5.0, -3.0), Align2::RIGHT_BOTTOM).key("now"));
        self.look.moving |= self.look.labels[L_SIDE].place(f, p.rect, size, K_LEAD, labels);
        clicked
    }
}

/// At most so many points of a grid's cells go into a line (the line is resampled to a
/// fixed count anyway).
const LINE_POINTS: usize = 400;

/// The cells of a setup inside its shown range, every so many so that at most
/// `LINE_POINTS` are taken.
fn cells_shown(s: &Setup) -> Vec<usize> {
    let inside: Vec<usize> = (0..s.space.len()).filter(|&i| s.space.x[i] >= s.shown[0] && s.space.x[i] <= s.shown[1]).collect();
    let every = inside.len().div_ceil(LINE_POINTS).max(1);
    inside.into_iter().step_by(every).collect()
}

/// The bars of p as drawn: each group of cells' density (a count's chance), from the
/// first cell.
fn bar_heights(s: &Setup, p: &[f64]) -> Vec<f32> {
    let g = s.group.max(1);
    p.chunks(g).map(|c| (c.iter().sum::<f64>() / (s.cell * c.len() as f64)) as f32).collect()
}

impl MaxEnt {
    fn setup_index(&self) -> usize {
        let base = self.base_now();
        self.setups.iter().position(|(c, b, _)| *c == self.case && *b == base).unwrap_or(0)
    }

    // ----- the named laws -----------------------------------------------------------------------

    fn draw_named(&mut self, f: &mut Frame, lay: &Layout, snap: bool) {
        let at = self.setup_index();
        let shift = self.shift();
        let from = self.from;
        let s = &self.setups[at].2;
        let (case, base) = (s.case, s.base);
        let now = &self.climb.p;
        let start = s.rivals.get(from).map(|r| r.p.as_slice()).unwrap_or(&[]);
        let look = &mut self.look;
        // the bars follow the climb
        let heights = bar_heights(s, now);
        if snap || look.bars.shown.len() != heights.len() {
            look.bars.snap(&heights);
        } else {
            look.moving |= look.bars.follow(&heights, f.real_dt, false);
        }
        // the chart's top: the tallest of the answer, the start and the bars now, within view
        let g = s.group.max(1);
        let peak = |hs: &[f32]| hs.iter().enumerate().filter(|(i, _)| s.space.x.get(i * g).is_some_and(|x| *x <= s.shown[1])).map(|(_, h)| *h as f64).fold(0.0, f64::max);
        let answer_peak = peak(&bar_heights(s, &s.answer));
        let start_peak = peak(&bar_heights(s, start));
        let top = [((answer_peak.max(start_peak).max(peak(&heights))) / 0.78).max(1e-3) as f32];
        if snap || look.top.shown.is_empty() {
            look.top.snap(&top);
        } else {
            look.moving |= look.top.follow(&top, f.real_dt, false);
        }
        let p = Plot::new(lay.main, s.shown, [0.0, look.top.get(0) as f64]);
        let discrete = case.discrete();
        if !p.tiny() {
            let title = if lay.narrow { format!("known: {}", case.button()) } else { format!("known: {}", case.known()) };
            chart(f, &p, &title, lay.text);
            look.axes[A_MAIN_X].x(f, &p, s.shown, if discrete { "count $k$" } else { "$x$" }, lay.small);
            look.axes[A_MAIN_Y].y(f, &p, [0.0, top[0] as f64], if discrete { "chance" } else { "density" }, lay.small);
            // the bars now
            let shown = look.bars.shown.clone();
            for (j, h) in shown.iter().enumerate() {
                let (a, b) = if discrete {
                    let k = s.space.x.get(j).copied().unwrap_or(0.0);
                    (k - 0.4, k + 0.4)
                } else {
                    let lo = s.space.x.first().copied().unwrap_or(0.0) - 0.5 * s.cell;
                    (lo + (j * g) as f64 * s.cell, lo + ((j + 1) * g) as f64 * s.cell)
                };
                if b >= s.shown[0] && a <= s.shown[1] {
                    p.bar(f, a, b, 0.0, *h as f64, if discrete { 0.0 } else { 0.5 }, ESTIMATE.a(0.5));
                }
            }
            // the start, faint, and the answer
            if discrete {
                // an outline over each count's bar: the start's, and the answer's
                for k in 0..=(s.shown[1].floor().max(0.0) as usize) {
                    let x = k as f64;
                    p.path(f, K_START, outline(x - 0.42, x + 0.42, start.get(k).copied().unwrap_or(0.0)), 1.2, OTHER.a(0.7));
                    p.path(f, K_MAIN, outline(x - 0.46, x + 0.46, answer_density(case, base, x)), 1.6, TRUTH);
                }
            } else {
                let cells = cells_shown(s);
                p.path_even(f, K_START, cells.iter().map(|&i| (s.space.x[i], s.height(start, i))), 300, 1.4, OTHER.a(0.6));
                p.density(f, K_MAIN, |x| answer_density(case, base, x), None, 2.0, TRUTH, TRUTH.a(0.0));
            }
            let h_now = s.space.entropy(now) + shift;
            let word = if base == Base::Even { "entropy" } else { "relative entropy" };
            let mut lines = vec![(format!(r"{word} ${}$; the most: $\textcolor{{green}}{{{}}}$, the {}", num(h_now, 3), num(s.best + shift, 3), answer_name(case, base)), ESTIMATE)];
            lines.extend(fact_lines(case, &s.space, now));
            if self.climb.tilts && self.climb.place < 0.0 && self.climb.clock > 0.0 {
                lines.push(("tilting the start until it keeps the facts".to_string(), ASSUMED));
            }
            // (in the corner the curves leave free: the right one where they lean left)
            let lean = matches!(case, Case::Mean | Case::LogMean | Case::Logs | Case::Count);
            let wide = lines.iter().map(|l| f.text_size(&l.0, lay.small).x + 14.0).fold(0.0, f32::max);
            let corner = if lean { Vec2::new((p.rect.1.x - wide).max(p.rect.0.x), p.rect.0.y + 2.0) } else { p.rect.0 + Vec2::new(0.0, 2.0) };
            plates(f, corner, &lines, lay.small);
        }

        // the log chart: ln of the density over the base, against x
        let over = |i: usize, p: &[f64]| s.over_base(p, i);
        let exact_over = |x: f64| {
            let d = answer_density(case, base, x);
            match (discrete, base) {
                (true, Base::Other) => d * st::ln_gamma(x + 1.0).exp(),
                (false, Base::Other) => d * x,
                _ => d,
            }
        };
        let cells = if discrete { (0..=(s.shown[1].floor().max(0.0) as usize)).collect::<Vec<_>>() } else { cells_shown(s) };
        let range = log_range(case, base);
        let q = Plot::new(lay.log, s.shown, range);
        if !q.tiny() {
            let left = match (discrete, base) {
                (true, Base::Even) => r"$\ln P(k)$",
                (true, Base::Other) => r"$\ln(k!\,P(k))$, relative to the base",
                (false, Base::Other) => r"$\ln(x f(x))$, relative to the base",
                _ => r"$\ln f(x)$",
            };
            let title = if lay.narrow { left.to_string() } else { format!("{left}: the answer is $c + \\lambda \\cdot T(x)$") };
            chart(f, &q, &title, lay.text);
            look.axes[A_LOG_X].x(f, &q, s.shown, if discrete { "count $k$" } else { "$x$" }, lay.small);
            look.axes[A_LOG_Y].y(f, &q, range, "", lay.small);
            let line: Vec<(f64, f64)> = if discrete {
                cells.iter().map(|&k| (k as f64, exact_over(k as f64).ln())).collect()
            } else {
                (0..=300).map(|j| s.shown[0] + (s.shown[1] - s.shown[0]) * j as f64 / 300.0).map(|x| (x, exact_over(x).ln())).collect()
            };
            q.path_even(f, K_LOG, line, 300, 2.0, TRUTH);
            q.path_even(f, K_START, cells.iter().map(|&i| (s.space.x[i], over(i, start).ln())), 300, 1.2, OTHER.a(0.5));
            q.path_even(f, K_CLIMB, cells.iter().map(|&i| (s.space.x[i], over(i, now).ln())), 300, 1.8, ESTIMATE);
            let formula = format!("${}$", law_formula(case, base, &s.lambda));
            // (in the top corner the answer leaves free: the left one where it rises)
            let rises = (case, base) == (Case::Count, Base::Other);
            let (corner, align) = if rises { (q.rect.0 + Vec2::new(4.0, 4.0), Align2::LEFT_TOP) } else { (Vec2::new(q.rect.1.x - 4.0, q.rect.0.y + 4.0), Align2::RIGHT_TOP) };
            let labels = vec![Label::new(corner, align, formula, TRUTH).key("formula")];
            look.moving |= look.labels[L_LOG].place(f, q.rect, lay.small, K_LEAD, labels);
        }

        // the rivals
        let rivals: Vec<(String, f64)> = s.rivals.iter().map(|r| (r.name.clone(), r.entropy + shift)).collect();
        let best = (format!("{}: the most", answer_name(case, base)), s.best + shift);
        let h_now = s.space.entropy(now) + shift;
        let axis = match (base, shift > 0.0) {
            (Base::Other, _) => "entropy relative to the base",
            (_, true) => "entropy, $x$ in tenths",
            _ => "entropy (nats)",
        };
        if let Some(k) = self.draw_rivals(f, lay, &rivals, best, h_now, Some(from), axis, snap) {
            self.choose(case, base, k, true);
        }
    }

    // ----- counting throws ----------------------------------------------------------------------

    fn draw_count(&mut self, f: &mut Frame, lay: &Layout, snap: bool) {
        let (best, _) = best_die(Some(DIE_AVERAGE));
        let t = &self.throws;
        let newest = t.newest();
        // the chart's top: the tallest share of the throws shown, gliding
        let landed = t.landing().floor() as usize;
        let tallest = (landed.saturating_sub(CLOUD)..landed).flat_map(|i| t.shares(i)).chain(newest).chain(best.iter().copied()).fold(0.0, f64::max);
        let top = [(tallest / 0.8).clamp(0.3, 1.05) as f32];
        if snap || self.look.count_top.shown.is_empty() {
            self.look.count_top.snap(&top);
        } else {
            self.look.moving |= self.look.count_top.follow(&top, f.real_dt, false);
        }
        let p = Plot::new(lay.main, [0.5, 6.5], [0.0, self.look.count_top.get(0) as f64]);
        if !p.tiny() {
            let title = format!("throws of {} balls into six boxes whose average box number is 4.5", num_count(t.n));
            chart(f, &p, if lay.narrow { "throws whose average box number is 4.5" } else { &title }, lay.text);
            self.look.axes[A_MAIN_X].x(f, &p, [0.5, 6.5], "box", lay.small);
            self.look.axes[A_MAIN_Y].y(f, &p, [0.0, top[0] as f64], "share of the balls", lay.small);
            for k in 0..FACES {
                let x = (k + 1) as f64;
                p.bar(f, x - 0.36, x + 0.36, 0.0, newest[k], 0.0, DATA.a(0.5));
                p.path(f, K_MAIN, outline(x - 0.42, x + 0.42, best[k]), 1.6, TRUTH);
            }
            p.hline(f, MARKS, 1.0 / 6.0, 1.2, pal::DIM.a(0.8), true);
            // the tops of the throws before the newest
            let landed = t.landing().floor() as usize;
            let first = landed.saturating_sub(CLOUD);
            for i in first..landed {
                let sh = t.shares(i);
                let fade = 0.15 + 0.35 * (i - first) as f32 / CLOUD as f32;
                for (k, v) in sh.iter().enumerate() {
                    let x = (k + 1) as f64;
                    plot::line_of(f, K_CLOUD, p.at(x - 0.3, *v), p.at(x + 0.3, *v), 1.0, DATA.a(fade));
                }
            }
            if let Some(m) = t.mean() {
                for (k, v) in m.iter().enumerate() {
                    let x = (k + 1) as f64;
                    plot::line_of(f, K_MEAN, p.at(x - 0.42, *v), p.at(x + 0.42, *v), 3.0, ESTIMATE);
                }
            }
            let lines = vec![
                (format!("throws kept: {} of {}", num_count(t.landing().floor() as usize), num_count(THROWS)), DATA),
                (format!(r"a throw at random is kept once in ${}$", num_sig(1.0 / t.exact.chance, 3)), pal::DIM),
            ];
            plates(f, p.rect.0 + Vec2::new(0.0, 2.0), &lines, lay.small);
        }

        // how close a kept throw comes, against n
        let curves = exact_curves();
        let q = Plot::new(lay.log, [4f64.log10(), (MOST_BALLS as f64).log10()], [-4.2, 0.0]);
        if !q.tiny() {
            chart(f, &q, if lay.narrow { "distance from the green bars" } else { "how far kept throws' histograms are from the green bars" }, lay.text);
            self.look.axes[A_LOG_X].log_x(f, &q, q.x, "balls $n$", lay.small);
            self.look.axes[A_LOG_Y].log_y(f, &q, q.y, "", lay.small);
            let one: Vec<(f64, f64)> = curves.iter().map(|(n, e)| ((*n as f64).log10(), e.typical.log10())).collect();
            let avg: Vec<(f64, f64)> = curves.iter().map(|(n, e)| ((*n as f64).log10(), mean_gap(e).max(1e-12).log10())).collect();
            q.path_even(f, K_LOG, one, 200, 1.8, DATA.a(0.8));
            q.path_even(f, K_SIDE, avg, 200, 1.8, ESTIMATE.a(0.8));
            let nx = (t.n as f64).log10();
            let marks: Vec<(f64, f64)> = vec![(nx, t.exact.typical.log10()), (nx, mean_gap(&t.exact).max(1e-12).log10())];
            q.dots(f, D_LOG, &marks, 7.0, pal::WHITE);
            let measured = t.typical().map_or((nx, f64::NAN), |v| (nx, v.log10()));
            q.dots(f, D_COUNT, &[measured], 9.0, DATA);
            let a = q.at(marks[0].0, marks[0].1);
            let b = q.at(marks[1].0, marks[1].1);
            let labels = vec![
                Label::new(a + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM, format!("one throw, typically: ${}$", num_sig(t.exact.typical, 2)), DATA).or(a + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM).key("one"),
                Label::new(b + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP, format!("their average: ${}$", num_sig(mean_gap(&t.exact), 2)), ESTIMATE).or(b + Vec2::new(8.0, 6.0), Align2::LEFT_TOP).key("avg"),
            ];
            self.look.moving |= self.look.labels[L_LOG].place(f, q.rect, lay.small, K_LEAD, labels);
        }

        // how rare such throws are, against n
        let d = rarity();
        let (min, max) = lay.side;
        let r = (Vec2::new(min.x + 40.0, min.y), max);
        let lo = -(MOST_BALLS as f64 * d / std::f64::consts::LN_10).ceil() - 2.0;
        let c = Plot::new(r, [0.0, MOST_BALLS as f64], [lo, 0.0]);
        if !c.tiny() {
            chart(f, &c, if lay.narrow { "the chance a throw is kept" } else { "the chance that a throw at random is kept" }, lay.text);
            self.look.axes[A_SIDE_X].x(f, &c, c.x, "balls $n$", lay.small);
            self.look.axes[A_SIDE_Y].log_y(f, &c, c.y, "", lay.small);
            let exact: Vec<(f64, f64)> = curves.iter().map(|(n, e)| (*n as f64, e.chance.log10())).collect();
            c.path_even(f, K_START, exact, 200, 1.8, pal::TEXT.a(0.85));
            let rate: Vec<(f64, f64)> = [0.0, MOST_BALLS as f64].iter().map(|n| (*n, -n * d / std::f64::consts::LN_10)).collect();
            plot::dashed_of(f, K_SIDE, c.at(rate[0].0, rate[0].1), c.at(rate[1].0, rate[1].1), 1.4, OTHER);
            let at = c.at(t.n as f64, t.exact.chance.log10());
            plot::disc(f, at, 7.0, pal::WHITE);
            let mid = c.at(300.0, -300.0 * d / std::f64::consts::LN_10);
            let labels = vec![
                Label::new(mid + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, format!(r"$e^{{-nD}}$, $D = \ln 6 - H = {}$", num(d, 3)), OTHER).key("rate"),
                Label::new(at + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, format!(r"${}$ balls: ${}$", num_count(t.n), num_sig(t.exact.chance, 2)), pal::TEXT).or(at + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM).key("here"),
            ];
            self.look.moving |= self.look.labels[L_SIDE].place(f, c.rect, lay.small, K_LEAD, labels);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn says(k: usize, what: &str) {
        assert!(TRIALS[k].caption.contains(what), "experiment {k} should say \"{what}\": {}", TRIALS[k].caption);
    }

    /// The scene as an experiment's button sets it up, its climb or run made to the end.
    fn ended(k: usize) -> MaxEnt {
        let mut m = MaxEnt::create();
        m.set_up(k);
        m.all_at_once();
        m
    }

    /// Every place of a climb, played in steps of `dt`: (entropy, the largest broken fact).
    fn played(space: &Space, start: &[f64], dt: f32) -> Vec<(f64, f64, f64)> {
        let mut c = Climb::new(space, start);
        c.play(space);
        let mut out = vec![(space.entropy(&c.p), space.broken(&c.p), c.place)];
        let mut guard = 0;
        while c.advance(space, dt) || guard == 0 {
            out.push((space.entropy(&c.p), space.broken(&c.p), c.place));
            guard += 1;
            assert!(guard < 10_000);
        }
        out.push((space.entropy(&c.p), space.broken(&c.p), c.place));
        out
    }

    #[test]
    fn the_solver_finds_the_named_dice() {
        // nothing known: the even die; an average of 4.5: p_k ∝ e^{λk}
        let (even, l0) = best_die(None);
        assert!(even.iter().all(|p| (p - 1.0 / 6.0).abs() < 1e-15) && l0 == 0.0);
        let (p, lambda) = best_die(Some(4.5));
        let want = [0.054353, 0.078772, 0.114160, 0.165447, 0.239774, 0.347494];
        for (a, b) in p.iter().zip(want) {
            assert!((a - b).abs() < 2e-6, "{p:?}");
        }
        assert!((average_roll(&p) - 4.5).abs() < 1e-12);
        assert!((lambda - 0.371049).abs() < 1e-6 && (lambda.exp() - 1.449254).abs() < 1e-6, "{lambda}");
        // a constant factor from face to face: ln p is a straight line
        for k in 1..FACES {
            assert!(((p[k] / p[k - 1]).ln() - lambda).abs() < 1e-12);
        }
        assert!((entropy_of(&p) - 1.613581).abs() < 1e-6);
        // the ends: one die only, and every number finite
        for m in [1.0, 6.0, 0.5, 7.0, f64::NAN] {
            let (p, l) = best_die(Some(m));
            assert!(p.iter().all(|v| v.is_finite()) && (p.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{m}: {p:?}");
            if m == 6.0 || m == 7.0 {
                assert!(p[5] == 1.0 && l == f64::INFINITY);
            }
            if m == 1.0 || m == 0.5 {
                assert!(p[0] == 1.0 && l == f64::NEG_INFINITY);
            }
        }
        // near the ends the multiplier is large but the answer is still the formula
        let (p, l) = best_die(Some(5.99));
        assert!((average_roll(&p) - 5.99).abs() < 1e-9 && l > 4.0 && l.is_finite());
    }

    /// Every die with average 4.5 has less entropy than the answer: the rivals shown, and
    /// a thousand random ones tilted to that average.
    #[test]
    fn no_die_with_the_same_average_beats_the_answer() {
        let (best, _) = best_die(Some(4.5));
        let h = entropy_of(&best);
        for (name, d) in die_rivals(Some(4.5)) {
            assert!((average_roll(&d) - 4.5).abs() < 1e-9, "{name}");
            assert!(entropy_of(&d) < h - 0.01, "{name}");
        }
        let space = die_space(Some(4.5));
        let mut rng = Rng::new(3);
        for _ in 0..1000 {
            let ln: Vec<f64> = (0..FACES).map(|_| (rng.f32() as f64 + 1e-3).ln() * 3.0).collect();
            let d = tilted(&ln, &space.stats, &space.facts, &[]).1;
            assert!((average_roll(&d) - 4.5).abs() < 1e-9);
            assert!(entropy_of(&d) <= h + 1e-12);
        }
        // and with nothing known, nothing beats ln 6
        for (name, d) in die_rivals(None) {
            assert!(entropy_of(&d) < 6f64.ln() - 0.1, "{name}");
        }
        // the rivals at any average keep it and stay below
        for m in [1.0, 1.7, 2.0, 3.5, 4.0, 5.2, 6.0] {
            let (best, _) = best_die(Some(m));
            for (name, d) in die_rivals(Some(m)) {
                assert!((average_roll(&d) - m).abs() < 1e-9 && d.iter().all(|v| *v >= 0.0), "{m} {name}");
                assert!(entropy_of(&d) <= entropy_of(&best) + 1e-9, "{m} {name}");
            }
        }
    }

    /// The climb keeps the facts at every step of the climb proper, raises the entropy at
    /// every step, and ends on the answer; a start that breaks a fact is tilted first.
    #[test]
    fn the_climb_keeps_the_facts_and_only_goes_up() {
        let cases: Vec<(Space, Vec<f64>)> = vec![
            (die_space(None), LUMPY.to_vec()),
            (die_space(Some(4.5)), LUMPY_45.to_vec()),
            (die_space(Some(4.5)), vec![0.0, 0.0, 0.5, 0.0, 0.0, 0.5]),
            (die_space(Some(4.5)), vec![0.5, 0.5, 0.0, 0.0, 0.0, 0.0]),
            (die_space(Some(6.0)), LUMPY.to_vec()),
        ];
        for (space, start) in &cases {
            for dt in [1.0 / 60.0, 1.0 / 144.0, 0.25] {
                let run = played(space, start, dt);
                let (_, best) = tilted(&space.w, &space.stats, &space.facts, &[]);
                let h_best = space.entropy(&best);
                let mut last = f64::NEG_INFINITY;
                for &(h, broken, place) in &run {
                    assert!(h.is_finite());
                    if place >= 0.0 {
                        assert!(broken < 1e-9, "{start:?}: a fact broken by {broken} at {place}");
                        assert!(h >= last - 1e-9, "{start:?}: the entropy fell from {last} to {h} at {place}");
                        last = h;
                    }
                }
                assert!((run.last().unwrap().0 - h_best).abs() < 1e-9, "{start:?} {dt}: ends at {:?}, not {h_best}", run.last());
            }
        }
        // the first experiments: the climb ends on the answer
        let m = ended(0);
        assert!(m.die.climb.p.iter().all(|p| (p - 1.0 / 6.0).abs() < 1e-9));
        let m = ended(1);
        let (best, _) = best_die(Some(4.5));
        assert!(m.die.climb.p.iter().zip(&best).all(|(a, b)| (a - b).abs() < 1e-9));
    }

    /// The path of the climb is the steepest ascent of the entropy in the geometry of the
    /// chances: d ln p/dt = −(ln p − w − g) with g the weighted fit of ln p − w by
    /// c + λ · T, with p_s ∝ p₀^{1−s} h^s e^{λ_s · T} and s = 1 − e^{−t}. Checked by
    /// following the flow in small steps from the start and comparing.
    #[test]
    fn the_closed_form_is_the_flow() {
        let space = die_space(Some(4.5));
        let start = LUMPY_45.to_vec();
        let c = Climb::new(&space, &start);
        let mut p = start.clone();
        let dt = 1e-4;
        let mut t = 0.0;
        for _ in 0..10 {
            for _ in 0..1000 {
                // the weighted fit of u = ln p by a + b k
                let u: Vec<f64> = p.iter().map(|v| v.ln()).collect();
                let (sw, sk, skk, su, sku) = (0..FACES).fold((0.0, 0.0, 0.0, 0.0, 0.0), |acc, i| {
                    let k = (i + 1) as f64;
                    (acc.0 + p[i], acc.1 + p[i] * k, acc.2 + p[i] * k * k, acc.3 + p[i] * u[i], acc.4 + p[i] * k * u[i])
                });
                let b = (sku * sw - sk * su) / (skk * sw - sk * sk);
                let a = (su - b * sk) / sw;
                for i in 0..FACES {
                    let k = (i + 1) as f64;
                    p[i] *= (-(u[i] - (a + b * k)) * dt).exp();
                }
                let sum: f64 = p.iter().sum();
                p.iter_mut().for_each(|v| *v /= sum);
                t += dt;
            }
            let s = 1.0 - f64::exp(-t);
            let (_, q) = c.at(&space, s, &[]);
            for (a, b) in p.iter().zip(&q) {
                assert!((a - b).abs() < 2e-4, "t = {t}: {p:?} against {q:?}");
            }
        }
    }

    #[test]
    fn the_experiments_say_what_the_numbers_are() {
        // nothing known
        says(0, &format!("entropy {} nats", num(entropy_of(&LUMPY), 3)));
        says(0, &format!("$\\ln 6 = {}$", num(6f64.ln(), 3)));
        // an average of 4.5
        let (best, lambda) = best_die(Some(4.5));
        let list: Vec<String> = best.iter().map(|v| num(*v, 3)).collect();
        says(1, &format!("$p = ({})$", list.join(", ")));
        says(1, &format!("{} times as likely", num(lambda.exp(), 3)));
        says(1, &format!(r"$\lambda = {}$", num(lambda, 3)));
        says(1, &format!("largest entropy, {}", num(entropy_of(&best), 3)));
        assert!((average_roll(&LUMPY_45) - 4.5).abs() < 1e-12);
        says(1, &format!("(entropy {})", num(entropy_of(&LUMPY_45), 3)));
        for (name, d) in die_rivals(Some(4.5)).into_iter().skip(1) {
            says(1, &format!("{name} ({})", num(entropy_of(&d), 3)));
        }
    }

    /// The named laws: on the grid the answer is the named law (its density within a
    /// thousandth of its peak, its entropy within a thousandth), every rival keeps the
    /// facts and has less entropy, and the named rivals' grid entropies are their exact
    /// ones.
    #[test]
    fn each_case_leads_to_its_named_law() {
        for case in Case::ALL {
            for base in [Base::Even, Base::Other] {
                if base == Base::Other && case.other_base().is_none() {
                    continue;
                }
                let s = Setup::new(case, base);
                assert!(s.space.broken(&s.answer) < 1e-10, "{case:?} {base:?}");
                let peak = (0..s.space.len()).map(|i| answer_density(case, base, s.space.x[i])).fold(0.0, f64::max);
                let gap = (0..s.space.len()).map(|i| (s.height(&s.answer, i) - answer_density(case, base, s.space.x[i])).abs()).fold(0.0, f64::max);
                assert!(gap < 1e-3 * peak, "{case:?} {base:?}: the grid's answer is {gap} from the law (peak {peak})");
                let exact = answer_entropy(case, base);
                assert!((s.best - exact).abs() < 1e-3, "{case:?} {base:?}: {} against {exact}", s.best);
                for r in &s.rivals {
                    assert!(s.space.broken(&r.p) < 1e-9, "{case:?} {base:?} {}", r.name);
                    assert!(r.entropy < s.best - 0.005, "{case:?} {base:?} {}: {} against {}", r.name, r.entropy, s.best);
                }
            }
        }
    }

    /// The grid's entropies of the named rivals are their exact ones, to the three
    /// decimals the captions give.
    #[test]
    fn the_rivals_entropies_are_the_exact_ones() {
        let pi = std::f64::consts::PI;
        let checks: Vec<(Case, &str, f64)> = vec![
            (Case::Mean, "uniform on 0 to 2", 2f64.ln()),
            (Case::Mean, "Weibull, shape 2", Law::entropy(&Weibull { scale: 1.0 / st::ln_gamma(1.5).exp(), shape: 2.0 }).unwrap()),
            (Case::Mean, "gamma, shape 2", Law::entropy(&Dist::Gamma { shape: 2.0, rate: 2.0 }).unwrap()),
            (Case::Mean, "half-normal", 0.5 * (pi * std::f64::consts::E * (pi / 2.0) / 2.0).ln()),
            (Case::MeanVar, "uniform", (2.0 * 3f64.sqrt()).ln()),
            (Case::MeanVar, "Laplace", Law::entropy(&Laplace { location: 0.0, scale: 0.5f64.sqrt() }).unwrap()),
            (Case::MeanVar, "logistic", Law::entropy(&Logistic { location: 0.0, scale: 3f64.sqrt() / pi }).unwrap()),
            (Case::MeanVar, "two bells", {
                let sh = Shape::TwoBells(0.8, 0.6);
                -laws::integrate(|x| {
                    let d = sh.density(x);
                    if d > 0.0 {
                        d * d.ln()
                    } else {
                        0.0
                    }
                }, -12.0, 12.0)
            }),
            (Case::Abs, "normal", Law::entropy(&Dist::Normal { mean: 0.0, sd: (pi / 2.0).sqrt() }).unwrap()),
            (Case::Abs, "uniform on −2 to 2", 4f64.ln()),
            (Case::Abs, "logistic", Law::entropy(&Logistic { location: 0.0, scale: 0.5 / std::f64::consts::LN_2 }).unwrap()),
            (Case::LogMean, "log-normal", Law::entropy(&log_mean_lognormal()).unwrap()),
            (Case::Count, "Poisson", Law::entropy(&Dist::Poisson { mean: 3.0 }).unwrap()),
            (Case::Count, "binomial, $n = 6$", Law::entropy(&Dist::Binomial { n: 6, p: 0.5 }).unwrap()),
            (Case::Count, "uniform on 0 to 6", 7f64.ln()),
        ];
        for (case, name, exact) in checks {
            let s = Setup::new(case, Base::Even);
            let r = s.rivals.iter().find(|r| r.name == name).unwrap_or_else(|| panic!("{name}"));
            assert!((r.entropy - exact).abs() < 5e-4, "{case:?} {name}: {} against {exact}", r.entropy);
        }
        // the Weibull and the log-normal of the gamma's case have its two facts exactly
        let w = log_mean_weibull();
        let [ln_mean, mean] = log_mean_facts();
        assert!((Law::mean(&w).unwrap() - mean).abs() < 1e-10);
        assert!((laws::expect(&w, f64::ln) - ln_mean).abs() < 1e-9);
        let l = log_mean_lognormal();
        assert!((Law::mean(&l).unwrap() - mean).abs() < 1e-12 && (laws::expect(&l, f64::ln) - ln_mean).abs() < 1e-9);
    }

    /// The named laws' climbs keep the facts and only go up, and end on the answer; the
    /// experiments' captions say the numbers the setups have.
    #[test]
    fn the_named_climbs_and_their_captions() {
        for case in Case::ALL {
            for base in [Base::Even, Base::Other] {
                if base == Base::Other && case.other_base().is_none() {
                    continue;
                }
                let s = Setup::new(case, base);
                for r in &s.rivals {
                    // (in tenths of a second: some sixty places along each)
                    let run = played(&s.space, &r.p, 0.1);
                    let mut last = f64::NEG_INFINITY;
                    for &(h, broken, place) in &run {
                        assert!(h.is_finite() && broken < 1e-8, "{case:?} {base:?} {}: {broken} at {place}", r.name);
                        assert!(h >= last - 1e-9, "{case:?} {base:?} {}: the entropy fell from {last} to {h} at {place}", r.name);
                        last = h;
                    }
                    assert!((last - s.best).abs() < 1e-9, "{case:?} {base:?} {}", r.name);
                }
            }
        }
        let rival = |case: Case, base: Base, name: &str| Setup::new(case, base).rivals.into_iter().find(|r| r.name == name).map(|r| r.entropy).unwrap_or(f64::NAN);
        // a mean on the positive numbers
        let s = Setup::new(Case::Mean, Base::Even);
        says(2, &format!("entropy {}", num(rival(Case::Mean, Base::Even, "uniform on 0 to 2"), 3)));
        assert!((answer_entropy(Case::Mean, Base::Even) - 1.0).abs() < 1e-12 && (s.best - 1.0).abs() < 5e-4);
        for (name, word) in [("half-normal", "half-normal"), ("gamma, shape 2", "gamma of shape 2"), ("Weibull, shape 2", "Weibull of shape 2")] {
            says(2, &format!("the {word} ({})", num(rival(Case::Mean, Base::Even, name), 3)));
        }
        assert!((s.lambda[0] + 1.0).abs() < 1e-3);
        says(2, r"$\lambda = -1$");
        // a mean and a variance
        let s = Setup::new(Case::MeanVar, Base::Even);
        says(3, &format!(r"$\tfrac12 \ln(2\pi e) = {}$", num(0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E).ln(), 3)));
        assert!((s.best - answer_entropy(Case::MeanVar, Base::Even)).abs() < 1e-6);
        for (name, word) in [("logistic", "the logistic"), ("Laplace", "the Laplace"), ("two bells", "the two bells"), ("uniform", "the uniform")] {
            says(3, &format!("{word} ({})", num(rival(Case::MeanVar, Base::Even, name), 3)));
        }
        assert!(s.lambda[0].abs() < 1e-9 && (s.lambda[1] + 0.5).abs() < 1e-9);
        // a different base
        let even = Setup::new(Case::Count, Base::Even);
        let other = Setup::new(Case::Count, Base::Other);
        says(5, &format!("entropy {}", num(even.best, 3)));
        let minus = |v: f64| num(v, 3).replace('−', "-");
        says(5, &format!("from the geometric (${}$)", minus(rival(Case::Count, Base::Other, "geometric"))));
        says(5, &format!("the Poisson, $e^{{-3}} 3^k / k!$ (${}$)", minus(other.best)));
        // (the geometric is cut off at 60, where its tail is 2 × 10⁻⁸)
        assert!((other.lambda[0] - 3f64.ln()).abs() < 1e-9 && (even.lambda[0] - 0.75f64.ln()).abs() < 1e-6);
        // the answers are the laws: the geometric's and the Poisson's chances
        for k in 0..20 {
            assert!((even.answer[k] / (0.25 * 0.75f64.powi(k as i32)) - 1.0).abs() < 1e-5);
            assert!((other.answer[k] - Law::density(&Dist::Poisson { mean: 3.0 }, k as f64)).abs() < 1e-12);
        }
        // the sixth experiment's climb ends on the Poisson
        let m = ended(5);
        assert!(m.climb.p.iter().zip(&other.answer).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    /// The exact numbers of kept throws: against every throw of 6 balls counted one by
    /// one, and against a sieve that throws 20 at random and keeps those that average
    /// 4.5.
    #[test]
    fn kept_throws_are_counted_right() {
        // all 6⁶ throws of 6 balls: those whose boxes add up to 27
        let n = 6;
        let (mut kept, mut shares, mut second) = (0u64, [0.0f64; FACES], [0.0f64; FACES]);
        for code in 0..6u32.pow(n as u32) {
            let mut c = code;
            let mut counts = [0u32; FACES];
            let mut sum = 0;
            for _ in 0..n {
                let f = (c % 6) as usize;
                c /= 6;
                counts[f] += 1;
                sum += f + 1;
            }
            if sum as i64 == kept_sum(n) {
                kept += 1;
                for k in 0..FACES {
                    let s = counts[k] as f64 / n as f64;
                    shares[k] += s;
                    second[k] += s * s;
                }
            }
        }
        let e = exact_throws(n);
        assert!((e.chance - kept as f64 / 6f64.powi(n as i32)).abs() < 1e-15);
        let (best, _) = best_die(Some(4.5));
        let mut typical = 0.0;
        for k in 0..FACES {
            let (m, m2) = (shares[k] / kept as f64, second[k] / kept as f64);
            assert!((e.mean[k] - m).abs() < 1e-12);
            typical += m2 - 2.0 * m * best[k] + best[k] * best[k];
        }
        assert!((e.typical - typical.sqrt()).abs() < 1e-12);
        // a sieve, for 20 balls: the share kept, and the histogram of those kept
        let mut rng = Rng::new(11);
        let (mut tried, mut kept, mut sum) = (0u64, 0u64, [0.0f64; FACES]);
        while kept < 1500 {
            tried += 1;
            let mut counts = [0u32; FACES];
            let mut total = 0;
            for _ in 0..20 {
                let f = rng.below(FACES);
                counts[f] += 1;
                total += f + 1;
            }
            if total == 90 {
                kept += 1;
                for k in 0..FACES {
                    sum[k] += counts[k] as f64 / 20.0;
                }
            }
        }
        let e = exact_throws(20);
        let share = kept as f64 / tried as f64;
        assert!((share / e.chance - 1.0).abs() < 0.08, "{share} against {}", e.chance);
        // the drawn throws match the sieve's: each box's mean share within its noise
        let mut drawn = [0.0f64; FACES];
        let mut rng = Rng::new(12);
        for _ in 0..1500 {
            let t = kept_throw(20, &mut rng);
            assert_eq!(t.iter().enumerate().map(|(k, c)| (k + 1) as u32 * c).sum::<u32>(), 90);
            for k in 0..FACES {
                drawn[k] += t[k] as f64 / 20.0 / 1500.0;
            }
        }
        for k in 0..FACES {
            let sieve = sum[k] / kept as f64;
            // (a share's sd over 1 500 throws is under 0.0025)
            assert!((sieve - e.mean[k]).abs() < 0.008 && (drawn[k] - e.mean[k]).abs() < 0.008, "box {k}: sieve {sieve}, drawn {}, exact {}", drawn[k], e.mean[k]);
        }
    }

    #[test]
    fn the_throws_caption_says_what_was_counted_and_measured() {
        let e20 = exact_throws(20);
        let e100 = exact_throws(100);
        let e500 = exact_throws(500);
        assert!((1.0 / e20.chance - 605.3).abs() < 0.1);
        assert!((1.0 / e100.chance / 1e9 - 2.083).abs() < 0.001);
        says(4, "about one throw in 2.1 billion");
        // (an upper bound: rounded up, never down)
        assert!(mean_gap(&e100) > 0.0013 && mean_gap(&e100) <= 0.0014, "{}", mean_gap(&e100));
        says(4, "within 0.0014");
        says(4, &format!("typically {} from them", num(e100.typical, 3)));
        says(4, &format!("With 20 balls, {}; with 500, {}.", num_sig(e20.typical, 2), num_sig(e500.typical, 2)));
        // the run of the experiment, to its end
        let m = ended(4);
        assert_eq!(m.throws.kept.len(), THROWS);
        let measured = m.throws.typical().unwrap();
        says(4, &format!("{} in these 400 throws", num(measured, 3)));
        // the average of the kept throws is the green bars', not the even sixth
        let mean = m.throws.mean().unwrap();
        let (best, _) = best_die(Some(4.5));
        for k in 0..FACES {
            assert!((mean[k] - best[k]).abs() < 0.01, "{mean:?}");
        }
        // the gap and the spread shrink like 1/n and 1/√n
        assert!(mean_gap(&e20) > 4.0 * mean_gap(&e100) && mean_gap(&e100) > 4.0 * mean_gap(&e500));
        assert!((e20.typical / e100.typical - 5f64.sqrt()).abs() < 0.05 && (e100.typical / e500.typical - 5f64.sqrt()).abs() < 0.05);
        // and such throws grow rare at the rate D = ln 6 − H
        let d = rarity();
        assert!((d - 0.178).abs() < 5e-4);
        let slope = (e500.chance.ln() - e100.chance.ln()) / 400.0;
        assert!((slope + d).abs() < 0.005, "{slope}");
    }

    #[test]
    fn units_temperature_and_the_ends() {
        // measuring in tenths adds ln 10 to every density's entropy, against the even base
        let mut m = MaxEnt::create();
        m.set_up(2);
        assert_eq!(m.shift(), 0.0);
        m.tenths = true;
        assert!((m.shift() - 10f64.ln()).abs() < 1e-15);
        // the exponential with rate 1 measured in tenths is the exponential with rate 1/10
        let tenth = Law::entropy(&Dist::Exponential { rate: 0.1 }).unwrap();
        assert!((tenth - (1.0 + 10f64.ln())).abs() < 1e-12);
        // counts and the base 1/x have no units to change
        m.choose(Case::Count, Base::Even, 0, false);
        assert_eq!(m.shift(), 0.0);
        m.choose(Case::Range, Base::Other, 0, false);
        assert_eq!(m.shift(), 0.0);
        // the softmax of the faces at temperature τ is the die of largest entropy with
        // its average, and the average 4.5 comes at τ = 1/λ = 2.695
        for tau in [0.15, 0.5, 2.695, 10.0, 60.0] {
            let p = softmax_die(tau);
            let (best, lambda) = best_die(Some(average_roll(&p)));
            assert!(p.iter().zip(&best).all(|(a, b)| (a - b).abs() < 1e-9) && (lambda * tau - 1.0).abs() < 1e-6, "{tau}");
        }
        let (_, lambda) = best_die(Some(4.5));
        assert!((1.0 / lambda - 2.695).abs() < 5e-4);
        // a bar dragged to its ends, and climbs from there: every number finite
        let mut p = LUMPY.to_vec();
        for (i, v) in [(5, 1.0), (0, 1.0), (2, 0.0), (3, f64::NAN), (1, -4.0)] {
            give_way(&mut p, i, v);
            assert!(p.iter().all(|x| x.is_finite() && *x >= 0.0) && (p.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{p:?}");
        }
        for m in [1.0, 3.5, 6.0] {
            let space = die_space(Some(m));
            for start in [vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![0.0; 6], vec![f64::NAN; 6]] {
                let run = played(&space, &start, 0.1);
                assert!(run.iter().all(|r| r.0.is_finite() && r.1.is_finite()), "{m} {start:?}");
            }
        }
    }
}
