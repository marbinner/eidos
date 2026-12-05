//! Two weights in a row, y = w₁w₂x: the smallest network there is, fitted to points by
//! least squares, trained by gradient descent and by gradient flow from the same start.
//! The whole space of weights is a plane: the loss's level lines, its floor of minima
//! (the curve w₁w₂ = a), the saddle at the origin, and the two runs, with charts over
//! their shared time, a map of where every start ends, and how long a start of each
//! size takes.
//!
//! Every number comes from `crate::math::product::Pair`: the flow in closed form, one
//! step of descent, where a run ends (`fate`), how long the flow takes (`time_to`).

use super::*;
use crate::math::product::{imbalance2, Fate, Pair};
use crate::scenes::linalg::bench;
use crate::scenes::stats::plot::{self, Axis, Film, Label, Labels, Plot, Rect};

pub const DEF: SceneDef = SceneDef {
    id: "prod1",
    title: "Two weights in a row: $y = w_1 w_2 x$",
    group: GROUP,
    blurb: "The smallest network there is, trained by gradient flow and by gradient descent: a slow start at a saddle, a whole valley of answers, and how the length of the step decides which of them is found.",
    make: |_| Box::new(Prod1::new()),
};

// ----- the problem ----------------------------------------------------------------------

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
/// The most steps of descent a run is followed for, here and in the map.
const MOST: usize = 20_000;
/// The flow is drawn through this many intervals of time in the plane, and this many
/// across a chart.
const FLOW_N: usize = 600;
const CHART_FLOW_N: usize = 300;
/// A run is played in this many seconds of the scene's time.
const FILM_SECONDS: f64 = 7.0;
/// The longest time a run is shown for (times 1/c).
const LONGEST: f64 = 200.0;

/// Everything that defines the problem and the runs: the slope a, the mean square of
/// the inputs c, the step η, and the start.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    a: f64,
    c: f64,
    eta: f64,
    start: [f64; 2],
}

impl Setting {
    /// The same, kept to the ranges the controls have (and a number for what is not one).
    fn kept(self) -> Setting {
        let keep = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        Setting {
            a: keep(self.a, -A_MAX, A_MAX, 1.0),
            c: keep(self.c, C_LO, C_HI, 1.0),
            eta: keep(self.eta, ETA_LO, ETA_HI, 0.1),
            start: [keep(self.start[0], -W, W, 0.1), keep(self.start[1], -W, W, 0.1)],
        }
    }

    fn pair(&self) -> Pair {
        Pair::new(self.a, self.c)
    }

    /// The numbers that glide when a setting is changed by a button: a, ln c, ln η and
    /// the start (logarithms, so that c and η glide evenly on their sliders' scales).
    fn numbers(&self) -> [f32; 5] {
        [self.a as f32, self.c.ln() as f32, self.eta.ln() as f32, self.start[0] as f32, self.start[1] as f32]
    }

    fn from_numbers(v: &[f32]) -> Setting {
        let at = |i: usize| v.get(i).copied().unwrap_or(0.0) as f64;
        Setting { a: at(0), c: at(1).exp(), eta: at(2).exp(), start: [at(3), at(4)] }.kept()
    }
}

/// The points: x = √c ξ and y = a x + ε, with ξ of mean square 1 and ε a fixed scatter
/// that has nothing in common with ξ (Σ ξε = 0): so the least-squares slope through the
/// origin is a exactly, and half the mean squared error of the line of slope w₁w₂ is
/// ½c(w₁w₂ − a)² plus ½ mean ε², which the weights cannot change.
const POINTS: usize = 26;

fn scatter() -> ([f64; POINTS], [f64; POINTS]) {
    let mut rng = Rng::new(41);
    let mut xi = [0.0; POINTS];
    let mut eps = [0.0; POINTS];
    for k in 0..POINTS {
        xi[k] = rng.normal() as f64;
        eps[k] = rng.normal() as f64;
    }
    let ms = xi.iter().map(|x| x * x).sum::<f64>() / POINTS as f64;
    for x in &mut xi {
        *x /= ms.sqrt();
    }
    // (take out of ε its part along ξ, and scale what is left)
    let along = xi.iter().zip(&eps).map(|(x, e)| x * e).sum::<f64>() / POINTS as f64;
    for (e, x) in eps.iter_mut().zip(&xi) {
        *e -= along * x;
    }
    let rms = (eps.iter().map(|e| e * e).sum::<f64>() / POINTS as f64).sqrt();
    for e in &mut eps {
        *e *= SCATTER / rms;
    }
    (xi, eps)
}

/// The root mean square of ε.
const SCATTER: f64 = 0.3;

// ----- the runs -------------------------------------------------------------------------

/// How near its end a run's product must be (as a share of the way from its start) for
/// the run to be over, as far as the charts' time goes.
const NEAR: f64 = 1e-3;

/// One setting worked out: gradient descent from the start, step by step; gradient
/// flow from it, in closed form; and what the charts and the words read off them.
#[derive(Clone, Debug)]
struct Run {
    set: Setting,
    /// Descent's iterates: z[k] after k steps (fewer than the horizon asks for if it
    /// stopped moving or was thrown off: the charts hold its last value).
    z: Vec<[f64; 2]>,
    /// How long the charts' time runs: until both runs are over, with a little more.
    horizon: f64,
    /// The flow at FLOW_N + 1 times, evenly from 0 to the horizon.
    flow: Vec<[f64; 2]>,
    flow_end: [f64; 2],
    /// Where descent ends, as the library says (up to MOST steps).
    fate: Fate,
    /// When the product is half-way, at a/2: the flow's time, and descent's first step
    /// past it.
    half_flow: Option<f64>,
    half_desc: Option<usize>,
    /// The charts' ranges for it: its time; the product's, the loss's (log₁₀), the
    /// weights', the imbalance's ranges; the lowest factor; the top of the sharpness.
    ranges: [f64; RANGES - 1],
}

impl Run {
    fn new(set: Setting) -> Run {
        let set = set.kept();
        let p = set.pair();
        let (w0, eta) = (set.start, set.eta);
        let fate = p.fate(w0, eta, MOST);
        let flow_end = p.flow_end(w0);
        // descent, until it stops moving, is thrown off, or the steps run out
        let mut z = vec![w0];
        let mut x = w0;
        for _ in 0..MOST {
            let next = p.step(x, eta);
            if !(next[0].is_finite() && next[1].is_finite()) || next[0].abs().max(next[1].abs()) > 1e6 {
                break;
            }
            let moved = (next[0] - x[0]).hypot(next[1] - x[1]);
            z.push(next);
            if moved <= 1e-13 * (1.0 + x[0].hypot(x[1])) {
                break;
            }
            x = next;
        }
        // when each is over: its product within NEAR of the way to its end
        let p0 = w0[0] * w0[1];
        let flow_over = {
            let p1 = flow_end[0] * flow_end[1];
            p.time_to(w0, p1 + NEAR * (p0 - p1)).unwrap_or(0.0)
        };
        let desc_over = match fate {
            Fate::Settles { at, .. } => Some(Self::over(&z, at[0] * at[1]) as f64 * eta),
            Fate::Saddle { .. } => Some(Self::over(&z, 0.0) as f64 * eta),
            Fate::Escapes { steps } => Some(steps as f64 * eta),
            Fate::Hops { .. } | Fate::Wanders { .. } => None,
        };
        let wanted = match desc_over {
            Some(t) => flow_over.max(t),
            None => (1.5 * flow_over).max(60.0 * eta),
        };
        let horizon = (1.15 * wanted).max(12.0 * eta).max(0.5 / set.c).min(MOST as f64 * eta).min(LONGEST / set.c);
        // (on to the horizon, past where it came to rest: there it goes on closing in, and
        // its loss on falling, unless it stands exactly still)
        let want = ((horizon / eta).round() as usize).max(1);
        while z.len() <= want {
            let x = z[z.len() - 1];
            let next = p.step(x, eta);
            if next == x || !(next[0].is_finite() && next[1].is_finite()) || next[0].abs().max(next[1].abs()) > 1e6 {
                break;
            }
            z.push(next);
        }
        let flow = (0..=FLOW_N).map(|j| p.flow(w0, horizon * j as f64 / FLOW_N as f64)).collect();
        let half_flow = p.time_to(w0, 0.5 * set.a).filter(|_| set.a != 0.0);
        // (a start already past half-way has no half-way time, as for the flow)
        let past = |w: &[f64; 2]| if set.a > 0.0 { w[0] * w[1] >= 0.5 * set.a } else { w[0] * w[1] <= 0.5 * set.a };
        let half_desc = if set.a != 0.0 && !past(&w0) { z.iter().position(past) } else { None };
        let mut run = Run { set, z, horizon, flow, flow_end, fate, half_flow, half_desc, ranges: [0.0; RANGES - 1] };
        run.ranges = run.ranges_of();
        run
    }

    fn ranges_of(&self) -> [f64; RANGES - 1] {
        let s = self.set;
        // (what is thrown off goes out of every range: the charts hold what came before)
        let keep = |v: f64| v.is_finite() && v.abs() < 50.0;
        let span = |vals: &mut dyn Iterator<Item = f64>, with: &[f64]| {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in vals.filter(|v| keep(*v)).chain(with.iter().copied()) {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            if lo > hi {
                (lo, hi) = (0.0, 1.0);
            }
            let pad = 0.08 * (hi - lo).max(0.1);
            [lo - pad, hi + pad]
        };
        let prod = |w: [f64; 2]| w[0] * w[1];
        let both: Vec<[f64; 2]> = (0..=self.steps().min(self.z.len())).map(|k| self.at(k)).chain(self.flow.iter().copied()).collect();
        let [p_lo, p_hi] = span(&mut both.iter().map(|w| prod(*w)), &[0.0, s.a]);
        let [w_lo, w_hi] = span(&mut both.iter().flat_map(|w| [w[0], w[1]]), &[0.0]);
        let [i_lo, i_hi] = span(&mut both.iter().map(|w| imbalance2(*w)), &[0.0]);
        let p = self.pair();
        let losses: Vec<f64> = both.iter().map(|w| p.loss(*w)).filter(|v| *v > 0.0 && v.is_finite()).map(|v| v.log10()).collect();
        let l_hi = losses.iter().copied().fold(f64::NEG_INFINITY, f64::max).min(4.0);
        let l_lo = losses.iter().copied().fold(f64::INFINITY, f64::min).max(-12.0);
        let (l_lo, l_hi) = if l_lo <= l_hi { (l_lo.floor(), l_hi.ceil().max(l_lo.floor() + 1.0)) } else { (-2.0, 0.0) };
        let f_lo = (0..self.steps().min(self.z.len())).map(|k| self.factor(k)).filter(|v| v.is_finite()).fold(0.0f64, f64::min).max(-3.0);
        let sharp = both.iter().map(|w| p.sharpness(*w)).filter(|v| keep(*v)).fold(0.0f64, f64::max);
        let limit = 2.0 / s.eta;
        let s_hi = sharp.max(self.flow_end_sharpness().unwrap_or(0.0)).max(if limit < 2.0 * sharp.max(1.0) { limit } else { 0.0 }) * 1.12;
        [self.horizon, p_lo, p_hi, l_lo, l_hi, w_lo, w_hi, i_lo, i_hi, f_lo - 0.05, s_hi.max(0.5)]
    }

    /// The first step from which the product stays within NEAR of the way to `end`.
    fn over(z: &[[f64; 2]], end: f64) -> usize {
        let p0 = z[0][0] * z[0][1];
        let tol = NEAR * (p0 - end).abs().max(1e-12);
        z.iter().rposition(|w| (w[0] * w[1] - end).abs() > tol).map_or(0, |k| k + 1)
    }

    fn pair(&self) -> Pair {
        self.set.pair()
    }

    /// The number of steps the charts' time holds.
    fn steps(&self) -> usize {
        ((self.horizon / self.set.eta).round() as usize).max(1)
    }

    /// Descent after k steps (its last iterate past where it stopped).
    fn at(&self, k: usize) -> [f64; 2] {
        self.z.get(k).or(self.z.last()).copied().unwrap_or(self.set.start)
    }

    /// Descent `s` steps in (a share of a step is that much of the straight line to the
    /// next iterate): where its point is drawn.
    fn along(&self, s: f64) -> [f64; 2] {
        let s = if s.is_finite() { s.max(0.0) } else { 0.0 };
        let k = s.floor() as usize;
        let (a, b) = (self.at(k), self.at(k + 1));
        let t = s - k as f64;
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    }

    /// The flow at time t.
    fn flow_at(&self, t: f64) -> [f64; 2] {
        self.pair().flow(self.set.start, t)
    }

    /// Descent's points after 0, 1, ... `upto` steps: those kept, and on from the last of
    /// them, step by step, as far as asked (a run thrown off, or standing exactly still,
    /// holds its last).
    fn desc_points(&self, upto: usize) -> Vec<[f64; 2]> {
        let mut out: Vec<[f64; 2]> = self.z.iter().take(upto + 1).copied().collect();
        let p = self.pair();
        let mut x = out.last().copied().unwrap_or(self.set.start);
        let mut still = false;
        while out.len() <= upto {
            if !still {
                let next = p.step(x, self.set.eta);
                if next == x || !(next[0].is_finite() && next[1].is_finite()) || next[0].abs().max(next[1].abs()) > 1e6 {
                    still = true;
                } else {
                    x = next;
                }
            }
            out.push(x);
        }
        out
    }

    /// What step k multiplies the imbalance by: 1 − η²c²r².
    fn factor(&self, k: usize) -> f64 {
        let r = self.pair().residual(self.at(k));
        let e = self.set.eta * self.set.c * r;
        1.0 - e * e
    }

    /// How far apart the two are at the flow's half-way time, taken at the nearest whole
    /// step k: |descent after k steps − the flow at kη|.
    fn gap(&self) -> Option<(usize, f64)> {
        let t = self.half_flow?;
        let k = (t / self.set.eta).round() as usize;
        let (d, f) = (self.at(k), self.flow_at(k as f64 * self.set.eta));
        (k > 0).then(|| (k, (d[0] - f[0]).hypot(d[1] - f[1])))
    }

    /// The sharpness of the floor where a run ends, if on the floor.
    fn end_sharpness(&self) -> Option<f64> {
        match self.fate {
            Fate::Settles { at, .. } => Some(self.pair().floor_sharpness(imbalance2(at))),
            _ => None,
        }
    }

    fn flow_end_sharpness(&self) -> Option<f64> {
        (self.flow_end != [0.0, 0.0] || self.set.a == 0.0).then(|| self.pair().floor_sharpness(imbalance2(self.set.start)))
    }
}

/// Which branch of the floor a point is on: for a > 0 the floor w₁w₂ = a has a branch
/// where both weights are positive (1) and one where both are negative (−1); for a < 0,
/// where w₁ > 0 > w₂ (1) and where w₁ < 0 < w₂ (−1). For a = 0 the floor is the two
/// axes, crossing at the origin, and the branch is the sign of the larger weight.
fn branch(a: f64, w: [f64; 2]) -> i8 {
    let s = if a > 0.0 {
        w[0] + w[1]
    } else if a < 0.0 {
        w[0] - w[1]
    } else if w[0].abs() >= w[1].abs() {
        w[0]
    } else {
        w[1]
    };
    if s >= 0.0 {
        1
    } else {
        -1
    }
}

// ----- where every start ends ----------------------------------------------------------------

/// The map's cells across and up.
const MAP_N: usize = 64;

/// Where a run from one start ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    /// On the floor: on which branch, and how sharp the floor is there.
    Floor { branch: i8, sharpness: f64 },
    Saddle,
    Hops,
    Wanders,
    Escapes,
}

fn end_of(p: &Pair, fate: Fate) -> End {
    match fate {
        Fate::Settles { at, .. } => End::Floor { branch: branch(p.target, at), sharpness: p.floor_sharpness(imbalance2(at)) },
        Fate::Saddle { .. } => End::Saddle,
        Fate::Hops { .. } => End::Hops,
        Fate::Wanders { .. } => End::Wanders,
        Fate::Escapes { .. } => End::Escapes,
    }
}

/// The start in the middle of cell (i, j): i up from the bottom, j across. (Cells the
/// same distance either side of the middle are at exactly opposite places, so that the
/// cells on a diagonal are exactly on the line into the saddle.)
fn cell_start(i: usize, j: usize) -> [f64; 2] {
    let side = 2.0 * W / MAP_N as f64;
    let at = |k: usize| (k as f64 + 0.5 - 0.5 * MAP_N as f64) * side;
    [at(j), at(i)]
}

/// Where descent ends from every cell of the plane, for one slope, scale and step:
/// worked out a few rows at a time (`work`) and kept until one of those changes.
#[derive(Clone, Debug)]
struct Map {
    key: [f64; 3],
    cells: Vec<End>,
}

impl Map {
    fn new(a: f64, c: f64, eta: f64) -> Map {
        Map { key: [a, c, eta], cells: Vec::with_capacity(MAP_N * MAP_N) }
    }

    fn done(&self) -> bool {
        self.cells.len() >= MAP_N * MAP_N
    }

    /// Go on until done or the allowance is spent (a row at least each time).
    fn work(&mut self, budget: &crate::clock::Budget) {
        let p = Pair::new(self.key[0], self.key[1]);
        while !self.done() {
            for _ in 0..MAP_N {
                let k = self.cells.len();
                let w = cell_start(k / MAP_N, k % MAP_N);
                self.cells.push(end_of(&p, p.fate(w, self.key[2], MOST)));
            }
            if budget.spent() {
                break;
            }
        }
    }

    fn get(&self, i: usize, j: usize) -> Option<End> {
        self.cells.get(i * MAP_N + j).copied()
    }
}

/// Where the flow ends from every cell: on the floor at its own imbalance on its own side
/// (or, from the line into the saddle, at the saddle: no cell's middle is on it).
fn flow_map(a: f64, c: f64) -> Vec<End> {
    let p = Pair::new(a, c);
    (0..MAP_N * MAP_N)
        .map(|k| {
            let w = cell_start(k / MAP_N, k % MAP_N);
            let end = p.flow_end(w);
            if end == [0.0, 0.0] && a != 0.0 {
                End::Saddle
            } else {
                End::Floor { branch: branch(a, end), sharpness: p.floor_sharpness(imbalance2(w)) }
            }
        })
        .collect()
}

// ----- how long it takes, for starts of every size ------------------------------------------

/// The sizes of start tried: |w| from 10^SIZE_LO to 10^SIZE_HI, evenly on a logarithmic
/// scale, all in the direction of the start.
const SIZES: usize = 49;
const SIZE_LO: f64 = -4.0;
const SIZE_HI: f64 = 0.5;

fn size_at(i: usize) -> f64 {
    10f64.powf(SIZE_LO + (SIZE_HI - SIZE_LO) * i as f64 / (SIZES - 1) as f64)
}

/// The direction of a start (a start at the origin is taken along w₁ = w₂).
fn direction(w: [f64; 2]) -> [f64; 2] {
    let r = w[0].hypot(w[1]);
    if r > 1e-12 && r.is_finite() {
        [w[0] / r, w[1] / r]
    } else {
        [std::f64::consts::FRAC_1_SQRT_2; 2]
    }
}

/// The half-way times of starts of every size in one direction: the flow's, and
/// descent's (its first step past a/2, times η). Worked out a few at a time.
#[derive(Clone, Debug)]
struct Sizes {
    key: [f64; 5],
    flow: Vec<Option<f64>>,
    desc: Vec<Option<f64>>,
}

impl Sizes {
    fn new(set: &Setting) -> Sizes {
        let d = direction(set.start);
        Sizes { key: [set.a, set.c, set.eta, d[0], d[1]], flow: Vec::with_capacity(SIZES), desc: Vec::with_capacity(SIZES) }
    }

    fn fits(&self, set: &Setting) -> bool {
        let d = direction(set.start);
        self.key == [set.a, set.c, set.eta, d[0], d[1]]
    }

    fn done(&self) -> bool {
        self.flow.len() >= SIZES
    }

    fn work(&mut self, budget: &crate::clock::Budget) {
        let [a, c, eta, d0, d1] = self.key;
        let p = Pair::new(a, c);
        while !self.done() {
            let rho = size_at(self.flow.len());
            let w = [rho * d0, rho * d1];
            let (flow, desc) = half_way(&p, w, eta);
            self.flow.push(flow);
            self.desc.push(desc);
            if budget.spent() {
                break;
            }
        }
    }
}

/// When a start's product reaches a/2: under the flow (its time), and under descent
/// with step η (its first step at or past it, times η; followed for at most MOST
/// steps). None where it never does.
fn half_way(p: &Pair, w: [f64; 2], eta: f64) -> (Option<f64>, Option<f64>) {
    let a = p.target;
    if a == 0.0 {
        return (None, None);
    }
    let past = |x: [f64; 2]| if a > 0.0 { x[0] * x[1] >= 0.5 * a } else { x[0] * x[1] <= 0.5 * a };
    if past(w) {
        return (None, None);
    }
    let flow = p.time_to(w, 0.5 * a);
    let mut x = w;
    let mut desc = None;
    for k in 1..=MOST {
        x = p.step(x, eta);
        if !(x[0].is_finite() && x[1].is_finite()) || x[0].abs().max(x[1].abs()) > 1e6 {
            break;
        }
        if past(x) {
            desc = Some(k as f64 * eta);
            break;
        }
    }
    (flow, desc)
}

// ----- the lenses and the experiments ----------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// The product and the loss over time.
    Product,
    /// The two weights over time.
    Weights,
    /// The imbalance over time, and what each step multiplies it by.
    Kept,
    /// The sharpness at each run's point, against 2/η.
    Sharp,
    /// Where every start ends.
    Ends,
    /// How long starts of every size take to get half-way.
    Time,
}

impl Lens {
    const ALL: [Lens; 6] = [Lens::Product, Lens::Weights, Lens::Kept, Lens::Sharp, Lens::Ends, Lens::Time];

    fn index(self) -> usize {
        self as usize
    }

    fn word(self) -> &'static str {
        match self {
            Lens::Product => "product",
            Lens::Weights => "weights",
            Lens::Kept => "imbalance",
            Lens::Sharp => "sharpness",
            Lens::Ends => "where runs end",
            Lens::Time => "how long",
        }
    }

    /// The name in a link.
    fn tag(self) -> &'static str {
        match self {
            Lens::Product => "product",
            Lens::Weights => "weights",
            Lens::Kept => "kept",
            Lens::Sharp => "sharp",
            Lens::Ends => "ends",
            Lens::Time => "time",
        }
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    set: Setting,
    lens: Lens,
    /// What on the picture its caption points at (the purple dot, the yellow stretch,
    /// the chart), by the letters a link knows the switches by: the experiment turns
    /// those on, and leaves every other switch as it is.
    shows: &'static str,
}

const fn setting(a: f64, c: f64, eta: f64, w1: f64, w2: f64) -> Setting {
    Setting { a, c, eta, start: [w1, w2] }
}

/// A small balanced start, and the same start a thousand times smaller in its product.
const SMALL: [f64; 2] = [0.1, 0.1];
const TINY: [f64; 2] = [0.1 / 31.622_776_601_683_793, 0.1 / 31.622_776_601_683_793];
/// A lopsided start with the same product as `SMALL`, 0.01.
const LOPSIDED: [f64; 2] = [2.5, 0.004];

const TRIALS: [Trial; 8] = [
    Trial {
        button: "a small balanced start",
        caption: r"The start $w_1 = w_2 = 0.1$, product 0.01, is near the saddle, where the slope of the loss is nearly 0: for a long time little happens (the loss stays above 0.4 until $t = 1.23$), then the product shoots up and levels off at $a = 1$. For a start on $w_1 = w_2$ its curve is the logistic $a/(1 + (a/p_0 - 1)e^{-2cat})$, half-way (for $p_0 < a/2$) at $t = \ln(a/p_0 - 1)/(2ca) = 2.30$. Descent with $\eta = 0.1$ is half-way at step 24 ($t = 2.40$): near the saddle each step multiplies $w_1 + w_2$ by about $1 + \eta ca = 1.1$, a little less than the flow's $e^{\eta ca} = 1.105$ over the same time. At the flow's half-way time the two are 0.033 apart; with $\eta = 0.05$, 0.016; with 0.025, 0.0080: in proportion to $\eta$. Both stay on the line $w_1 = w_2$ (an imbalance of 0, multiplied by anything, stays 0) and end at $(1, 1)$, the flattest point of the floor, $S = 2$.",
        set: setting(1.0, 1.0, 0.1, SMALL[0], SMALL[1]),
        lens: Lens::Product,
        shows: "",
    },
    Trial {
        button: "a thousand times smaller",
        caption: r"The same direction, the product a thousand times smaller ($10^{-5}$). The flow is half-way at $t = 5.76$ instead of 2.30: 3.46 later, close to $\ln(1000)/(2ca) = 3.45$, not a thousand times later. Descent is half-way at step 60 instead of 24. The chart has the half-way time of starts of every size in this direction: the flow's (white) lies on $\ln(a/p_0 - 1)/(2ca)$ (green, exact here since $w_1 = w_2$), 2.30 later for each tenfold smaller size $|w|$ (a hundredfold smaller product), from $|w| = 10^{-4}$ to 0.1; descent's (cyan) 2.4 later, as near the saddle its steps grow $w_1 + w_2$ at the rate $\ln(1 + \eta ca)/\eta = 0.95$ against the flow's $ca = 1$.",
        set: setting(1.0, 1.0, 0.1, TINY[0], TINY[1]),
        lens: Lens::Time,
        // (the chart, with the flow's half-way times (white) and descent's (cyan))
        shows: "cdg",
    },
    Trial {
        button: "a lopsided start",
        caption: r"The same product, 0.01, but $w_1 = 2.5$ and $w_2 = 0.004$. No slow start: $w_2$ moves nearly alone, and the product closes on $a$ at nearly the constant rate $c w_1^2 = 6.25$ (half-way at $t = 0.109$, where that rate alone gives $\ln(1.98)/6.25 = 0.109$), while $w_1$ only goes from 2.5 to 2.53. It lands far out along the arm, at $(2.53, 0.40)$, where the floor is sharp: $S = 6.56$, against 2 at its flattest. Starts of product 0.01 and imbalance 0, 0.1, 1 and 6.25 are half-way at times 2.30, 1.72, 0.59 and 0.109, and land where the floor's sharpness is 2.00, 2.00, 2.24 and 6.56: the more lopsided, the sooner it learns and the sharper the place it lands. Descent with $\eta = 0.05$ lands beside the flow, at $S = 6.53$.",
        set: setting(1.0, 1.0, 0.05, LOPSIDED[0], LOPSIDED[1]),
        lens: Lens::Weights,
        shows: "",
    },
    Trial {
        button: "the line into the saddle",
        caption: r"A start on the line $w_1 = -w_2$ never leaves it and heads straight for the saddle (under descent, if the step is short enough): from $(0.8, -0.8)$ descent comes to rest there after 239 steps, and the flow ends there too, the loss falling to $\tfrac12 ca^2 = 0.5$ and no further. This start is a hair off the line, at $(0.8, -0.79)$. It slides in along the line, waits near the saddle (its product passes 0 at $t = 2.29$, as close as it comes, $\sqrt{|w_1^2 - w_2^2|} = 0.13$ away) and leaves along $w_1 = w_2$, the direction that leads away; half-way at $t = 5.05$ (descent 5.30), it lands at $(1.00, 1.00)$. From $(0.79, -0.8)$, a hair off on the other side, it lands at $(-1.00, -1.00)$: under the flow, the line divides the starts that end on one branch of the floor from those that end on the other.",
        set: setting(1.0, 1.0, 0.1, 0.8, -0.79),
        lens: Lens::Product,
        // (the line into the saddle, and the direction that leads away: its arrows)
        shows: "s",
    },
    Trial {
        button: "a longer step",
        caption: r"The lopsided start with $\eta = 0.3$: $2/\eta = 6.67$ is above $S = 6.56$ where the flow lands, so that place could hold descent. Yet descent lands lower on the arm, at $(2.25, 0.45)$, where $S = 5.25$. Each step multiplies the imbalance by $1 - \eta^2 c^2 r^2$: by 0.91 at the first ($r = -0.99$), then 0.93, 0.95, 0.98, ... as the product swings across $a$ and $r$ shrinks, taking it from 6.25 to 4.85; the flow keeps it at 6.25. On the floor a smaller imbalance is a flatter place. With steps of 0.05, 0.1, 0.2 and 0.3 descent lands where the sharpness is 6.53, 6.49, 6.31 and 5.25. If $|\eta c r| \le \sqrt 2$ at every step, every factor is between −1 and 1: the imbalance never grows, and a run that settles on the floor lands no sharper than the flow. One longer step on the way can make it grow: with $\eta = 0.4$, 112 of the map's starts settle sharper than their flow.",
        set: setting(1.0, 1.0, 0.3, LOPSIDED[0], LOPSIDED[1]),
        lens: Lens::Kept,
        shows: "",
    },
    Trial {
        button: "too long for where the flow lands",
        caption: r"$\eta = 0.4$: $2/\eta = 5$, and where the flow lands $S = 6.56$: descent cannot rest there. Its first step overshoots the floor (the product jumps from 0.01 to 2.49), the next goes past 0 (to −0.94), and in three such bounces the imbalance falls from 6.25 to 1.35: descent is thrown down the arm, and settles after 13 steps at $(1.35, 0.74)$, where $S = 2.38$, well inside the yellow stretch. With $\eta = 0.5$ it lands on the other branch, at $(-1.04, -0.96)$; with 0.6 and more it is thrown off. What such a step does near the floor is the subject of the scene on two weights too sharp to stay.",
        set: setting(1.0, 1.0, 0.4, LOPSIDED[0], LOPSIDED[1]),
        lens: Lens::Sharp,
        // (the yellow stretch)
        shows: "y",
    },
    Trial {
        button: "where every start ends",
        caption: r"Every start in the square, coloured by where descent with $\eta = 0.4$ ends (left) and where the flow ends (right); press a cell to start there. The flow's map: each start lands at the point of the floor with its own imbalance, on its own side of the line $w_1 = -w_2$ (the white cells on it end at the saddle), brighter where that is sharper, out along the arms. Descent's: nothing brighter than $S = 2/\eta = 5$. Of its 4 096 starts, 3 368 settle on the floor: 3 204 of them flatter than the flow from the same start, 52 (on $w_1 = w_2$) as flat and 112 sharper; 522 of them on the other branch from the flow's (the white lines part the two). 686 are thrown off (red), and 42 come to rest at the saddle. With $\eta = 0.05$ every one of the map's starts off the lines $w_1 = \pm w_2$ settles on the floor flatter than its flow, on the same branch, by at most 0.74 in $S$.",
        set: setting(1.0, 1.0, 0.4, LOPSIDED[0], LOPSIDED[1]),
        lens: Lens::Ends,
        // (the two maps, left and right, their white cells and lines and red)
        shows: "c",
    },
    Trial {
        button: "a start on the wrong side",
        caption: r"Its product, −0.3, has the wrong sign: to reach $a = 1$ it must pass 0, which it can only do on an axis. The flow keeps $w_1^2 - w_2^2 = 0.11$, so it crosses where $w_2 = 0$ and $w_1 = \sqrt{0.11} = 0.33$ (the purple dot), that close to the saddle, where the ground is nearly flat, at $t = 1.09$; half-way at $t = 2.86$, it lands at $(1.03, 0.97)$. Starts of the same product with imbalance 2, 0.5, 0.11 and 0.01 cross 1.41, 0.71, 0.33 and 0.10 from the saddle, at times 0.13, 0.45, 1.09 and 2.27: the nearer, the later. Each tenfold smaller imbalance adds $\ln(10)/(2ca) = 1.15$ (measured from 0.01 down to $10^{-6}$).",
        set: setting(1.0, 1.0, 0.1, 0.6, -0.5),
        lens: Lens::Product,
        // (the purple dot)
        shows: "k",
    },
];

/// The experiment the scene opens with.
const OPENING: usize = 0;

/// How long a hand must rest before what waits for it (the map, the sizes, the charts'
/// ranges) is done.
const HAND_REST: f64 = 0.25;
/// How fast the two moving points follow where the film has them: each of two eases
/// covers two thirds of the way in this many seconds; and how fast they glide to where
/// it has them after it has jumped.
const DOTS_FOLLOW: f64 = 0.035;
const CATCH_UP: f64 = 0.1;

// ----- what is drawn -----------------------------------------------------------------------------

/// Which kinds of thing the picture draws, for a visitor who wants a barer picture: a
/// switch for each, and how strongly the level lines are drawn. The two moving points,
/// the start's handle and the buttons over the picture are always drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Parts {
    /// The loss's level lines: whether they are drawn, and how strongly, from faint to 1.
    levels_on: bool,
    levels: f32,
    /// The floor and its name; the stretch of it where descent can rest, with every
    /// other mark of 2/η; the curves of what is kept, with the dot where the flow's
    /// product is 0; the saddle's arrows, its name and its loss on the chart.
    floor: bool,
    limit: bool,
    kept: bool,
    saddle: bool,
    /// Each rule's path in the plane and where it ends, its curves on the charts and its
    /// line in the data (its point now stays).
    descent: bool,
    flow: bool,
    /// The slope a: its line in the data, and a and a/2 on the product chart.
    target: bool,
    /// The axes with their numbers, the lines through the origin and 0 on the charts;
    /// every word on the picture (the heading, the titles, the labels, the maps' key).
    axes: bool,
    words: bool,
    /// The pictures beside the plane: the data, and the lens's charts or maps (each
    /// with its handles).
    data: bool,
    charts: bool,
}

/// As faint as the level lines go (where the slider beside their switch ends).
const FAINTEST: f32 = 0.15;

impl Parts {
    const FULL: Parts = Parts { levels_on: true, levels: 1.0, floor: true, limit: true, kept: true, saddle: true, descent: true, flow: true, target: true, axes: true, words: true, data: true, charts: true };
    /// The two runs' paths, and nothing else.
    const BARE: Parts = Parts { levels_on: false, levels: 1.0, floor: false, limit: false, kept: false, saddle: false, descent: true, flow: true, target: false, axes: false, words: false, data: false, charts: false };

    /// The switches, each with the letter a link knows it by.
    fn switches(&mut self) -> [(char, &mut bool); 12] {
        [
            ('l', &mut self.levels_on),
            ('f', &mut self.floor),
            ('y', &mut self.limit),
            ('k', &mut self.kept),
            ('s', &mut self.saddle),
            ('d', &mut self.descent),
            ('g', &mut self.flow),
            ('a', &mut self.target),
            ('x', &mut self.axes),
            ('t', &mut self.words),
            ('p', &mut self.data),
            ('c', &mut self.charts),
        ]
    }

    /// The letters of the switches that are off.
    fn off(mut self) -> String {
        self.switches().into_iter().filter(|(_, on)| !**on).map(|(letter, _)| letter).collect()
    }

    /// What a link adds for them: the switches that are off, and how strongly the level
    /// lines are drawn where that is not in full. Nothing while everything is on.
    fn link(self) -> String {
        let mut out = String::new();
        let off = self.off();
        if !off.is_empty() {
            out += &format!("&off={off}");
        }
        if self.levels != 1.0 {
            out += &format!("&levels={}", bench::link_number(self.levels));
        }
        out
    }

    /// Turn on the switches with these letters, and leave the rest as they are.
    fn turn_on(&mut self, letters: &str) {
        for (letter, on) in self.switches() {
            if letters.contains(letter) {
                *on = true;
            }
        }
    }

    /// What the folded part of the panel says beside its heading.
    fn note(self) -> String {
        let off = self.off();
        if off.is_empty() {
            if self.levels == 1.0 {
                String::new()
            } else {
                "fainter".to_string()
            }
        } else if off == Parts::BARE.off() {
            "bare".to_string()
        } else {
            format!("{} hidden", off.len())
        }
    }
}

/// `color` for a thing whose switch is on; for one whose switch is off, nothing, drawn
/// in its place all the same (so that its batch keeps its count).
fn ink(on: bool, color: Color) -> Color {
    if on {
        color
    } else {
        Color::CLEAR
    }
}

// The switches, each with what it does (said on hovering over it).
const OPT_LEVELS: bench::Control = (
    "level lines of the loss",
    r"The grey curves along which the loss is the same: where the product $w_1 w_2$ is $a \pm \tfrac14$, $a \pm \tfrac12$, $a \pm 1$, $a \pm 2$, $a \pm 4$ and $a \pm 8$. The slider beside it makes them fainter.",
);
const OPT_FLOOR: bench::Control = (r"the floor, $w_1 w_2 = a$", "The curve of minima, brighter where it is sharper, and its name.");
const OPT_LIMIT: bench::Control = (
    r"where descent can rest, $S \le 2/\eta$",
    r"The yellow stretch of floor where descent can rest, a mark at each of its ends, and its label; the level $2/\eta$ on the sharpness chart and on the maps' scale. The yellow dot on the sharpness chart can still be dragged.",
);
const OPT_KEPT: bench::Control = (
    "the curves of what is kept",
    r"Purple: the curve $w_1^2 - w_2^2 = \text{its value at the start}$, which the flow never leaves, and, faint, descent's where it is now; from a start on the wrong side, the purple dot where the flow's product is 0.",
);
const OPT_SADDLE: bench::Control = ("the saddle's arrows", "At the origin, the direction that leads away from the saddle and the one that leads in, and its name; on the chart of the loss, the saddle's loss.");
const OPT_DESCENT: bench::Control = ("descent's path", "Gradient descent's path, with a dot at each step, and where it ends; its curves on the charts, and its line in the data. Its point now stays.");
const OPT_FLOW: bench::Control = ("the flow's path", "Gradient flow's dashed path, and where it ends; its curves on the charts, and its line in the data. Its point now stays.");
const OPT_TARGET: bench::Control = (r"the slope $a$", r"The green line of slope $a$ through the data, and the levels $a$ and $a/2$ on the chart of the product. The green dot in the data can still be dragged.");
const OPT_AXES: bench::Control = ("the axes and their numbers", "Round the plane, the data and the charts, with their names, the lines through the origin, and the level 0 on the charts.");
const OPT_WORDS: bench::Control = ("the words on the picture", "The heading, the titles, the labels, and the key under the maps.");
const OPT_DATA: bench::Control = ("the picture of the data", "The points and the lines through them, with the dots that drag the slope and the spread.");
const OPT_CHARTS: bench::Control = (
    "the charts",
    r"The charts of the lens chosen, or its maps, with the yellow dot of $2/\eta$ on the sharpness chart. A click on a lens's tab over the picture brings them back.",
);

// ----- where things go ---------------------------------------------------------------------------

/// Where everything goes in a window, in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    /// A phone's: everything one under another, in smaller type.
    narrow: bool,
    /// Room for the plane alone (the heading and the plane).
    compact: bool,
    /// Text sizes: headings, words, small print.
    big: f32,
    text: f32,
    small: f32,
    /// The heading's top-left corner, and how wide it may be.
    head: Vec2,
    head_width: f32,
    /// The plane of weights (its square), and the picture of the data.
    plane: Rect,
    data: Rect,
    /// The film's buttons: play or pause, one step, from the start.
    film: [Rect; 3],
    /// The lenses' buttons, and the room the lens is drawn in.
    tabs: [Rect; 6],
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
        let (left, below) = (if narrow { 30.0 } else { 36.0 }, if narrow { 18.0 } else { 22.0 });
        let mut lay = Layout {
            view,
            narrow,
            compact: false,
            big,
            text,
            small,
            head: Vec2::new(side, top),
            head_width: view.x - 2.0 * side,
            plane: none,
            data: none,
            film: [none; 3],
            tabs: [none; 6],
            lens: none,
        };
        let tall = view.y - top;
        let compact = if narrow { tall < 600.0 || view.x < 300.0 } else { tall < 440.0 };
        if compact {
            lay.compact = true;
            (lay.narrow, lay.big, lay.text, lay.small) = (true, 13.0, 11.5, 10.5);
            let y0 = top + 36.0;
            let s = (view.x - 2.0 * side - 30.0).min(view.y - y0 - 20.0).max(20.0);
            let x0 = side + 30.0 + ((view.x - 2.0 * side - 30.0 - s) * 0.5).max(0.0);
            lay.plane = r(x0, y0, x0 + s, y0 + s);
            lay.head_width = view.x - 2.0 * side;
            return lay;
        }
        let row = |x0: f32, x1: f32, y: f32, h: f32, k: usize, gap: f32| -> Vec<Rect> { plot::even_row(k, x0, x1, y, h, gap) };
        let get = |v: &[Rect], i: usize| v.get(i).copied().unwrap_or(none);
        if narrow {
            // the plane on top, the data under it, then the film's buttons, the tabs in
            // two rows, and the lens
            let x1 = view.x - side;
            let y0 = top + head_h;
            let dh = (0.1 * tall).clamp(56.0, 100.0);
            // (what goes under the plane: the data with its title and numbers, the
            // buttons, and a lens at least 170 high)
            let rest = below + 20.0 + dh + below + 6.0 + 30.0 + 56.0 + 170.0;
            let s = (x1 - side - left).min(0.4 * tall).min(view.y - y0 - rest).max(60.0);
            let x0 = side + left + ((x1 - side - left - s) * 0.5).max(0.0);
            lay.plane = r(x0, y0, x0 + s, y0 + s);
            let dy = lay.plane.1.y + below + 4.0;
            lay.data = r(side + left, dy + 16.0, x1, dy + 16.0 + dh);
            let by = lay.data.1.y + below + 6.0;
            let film = row(side, x1, by, 24.0, 3, 4.0);
            lay.film = [get(&film, 0), get(&film, 1), get(&film, 2)];
            let ty = by + 24.0 + 6.0;
            let first = row(side, x1, ty, 22.0, 3, 4.0);
            let second = row(side, x1, ty + 26.0, 22.0, 3, 4.0);
            lay.tabs = [get(&first, 0), get(&first, 1), get(&first, 2), get(&second, 0), get(&second, 1), get(&second, 2)];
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
        let film = row(rx0, rx1, top, 26.0, 3, 6.0);
        lay.film = [get(&film, 0), get(&film, 1), get(&film, 2)];
        let under = avail - s - 22.0 - 16.0;
        let ty = if under >= 110.0 {
            let dy = lay.plane.1.y + below + 26.0;
            lay.data = r(side + left, dy, side + left + s, dy + under.min(0.6 * s));
            top + 26.0 + 12.0
        } else {
            let dh = (0.24 * view.y).clamp(110.0, 240.0);
            let dy = top + 26.0 + 30.0;
            lay.data = r(rx0 + left, dy, rx1, dy + dh);
            lay.data.1.y + below + 14.0
        };
        let tabs = row(rx0, rx1, ty, 26.0, 6, 4.0);
        lay.tabs = std::array::from_fn(|i| get(&tabs, i));
        lay.lens = r(rx0, ty + 26.0 + 12.0, rx1, view.y - 10.0);
        lay
    }
}

// ----- the scene ---------------------------------------------------------------------------------

pub struct Prod1 {
    /// What is asked for, and the runs it makes.
    set: Setting,
    run: Run,
    lens: Lens,
    /// The film: the time shown, from 0 to the run's horizon.
    film: Film,
    /// The setting as drawn: it glides to a new one asked for by a button.
    shown: plot::Glide,
    /// A button's setting is gliding in: the runs are shown, and played, once it is there.
    waiting: bool,
    /// Where every start ends: descent's, worked out a few rows at a time, and the
    /// flow's, with the slope and scale it is for.
    map: Map,
    flows: ([f64; 2], Vec<End>),
    sizes: Sizes,
    /// The scene's clock (seconds of real time), and when a hand last moved a setting.
    clock: f64,
    hand_at: f64,
    /// Descent's point and the flow's, as drawn, following where the film has them
    /// through two eases.
    drawn: [[f64; 2]; 2],
    between: [[f64; 2]; 2],
    /// The film's time as drawn (the line of "now" on the charts), following it the same way.
    time_drawn: [f64; 2],
    /// The film has jumped (a hand moved a setting, it started again): the points glide
    /// to where it has them more slowly than they follow it as it plays.
    catching: bool,
    look: Look,
    /// What the picture draws.
    parts: Parts,
    /// The start under the pointer on a map, and which map.
    hover: Option<(usize, [f64; 2])>,
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Look {
    /// The charts' ranges (see `Prod1::goal`).
    ranges: plot::Glide,
    ranges_moving: bool,
    axes: [Axis; 8],
    labels: [Labels; 3],
    labels_moving: bool,
    /// The ranges the charts were gliding to last frame: when they change, the axes'
    /// ticks are chosen afresh.
    last_goal: [f32; RANGES],
    /// The half-way times as drawn (descent's moves a whole step at a time as a hand
    /// changes the run: its mark glides there).
    halves: plot::Glide,
    halves_moving: bool,
}

// (which `Labels` is for what)
const L_PLANE: usize = 0;
const L_DATA: usize = 1;
const L_TOP: usize = 2;

// (the charts' ranges, by place in `Look::ranges`)
const R_T: usize = 0;
const R_PROD: usize = 1;
const R_LOSS: usize = 3;
const R_W: usize = 5;
const R_IMB: usize = 7;
const R_FACTOR: usize = 9;
const R_SHARP: usize = 10;
const R_HALF: usize = 11;
const RANGES: usize = 12;

impl Prod1 {
    fn new() -> Prod1 {
        let t = &TRIALS[OPENING];
        let set = t.set.kept();
        let run = Run::new(set);
        let mut film = Film::new(run.horizon, FILM_SECONDS);
        film.play();
        let mut s = Prod1 {
            set,
            lens: t.lens,
            film,
            shown: plot::Glide::default(),
            waiting: false,
            map: Map::new(set.a, set.c, set.eta),
            flows: ([f64::NAN; 2], Vec::new()),
            sizes: Sizes::new(&set),
            clock: 0.0,
            hand_at: f64::NEG_INFINITY,
            drawn: [set.start; 2],
            between: [set.start; 2],
            time_drawn: [0.0; 2],
            catching: false,
            look: Look::default(),
            parts: Parts::FULL,
            hover: None,
            run,
        };
        s.shown.snap(&set.numbers());
        let goal = s.goal();
        s.look.ranges.snap(&goal);
        s
    }

    /// Set up experiment `k` of `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.ask(t.set, t.lens);
        self.parts.turn_on(t.shows);
    }

    /// A setting asked for by a button: it glides in, and then its film plays.
    fn ask(&mut self, set: Setting, lens: Lens) {
        self.set = set.kept();
        self.run = Run::new(self.set);
        self.lens = lens;
        self.film = Film::new(self.run.horizon, FILM_SECONDS);
        self.waiting = true;
        self.hand_at = f64::NEG_INFINITY;
    }

    /// A setting moved by hand: at once, and the whole run shown (play shows it again
    /// from the start).
    fn hand(&mut self, set: Setting) {
        let set = set.kept();
        if set == self.set {
            return;
        }
        self.set = set;
        self.run = Run::new(set);
        self.shown.snap(&set.numbers());
        self.film = Film::new(self.run.horizon, FILM_SECONDS);
        self.film.seek(self.run.horizon);
        self.waiting = false;
        self.hand_at = self.clock;
        self.catching = true;
    }

    fn hand_moving(&self) -> bool {
        self.clock - self.hand_at < HAND_REST
    }

    /// The setting as drawn.
    fn shown(&self) -> Setting {
        Setting::from_numbers(&self.shown.shown)
    }

    /// The time the film shows.
    fn now(&self) -> f64 {
        if self.waiting {
            0.0
        } else {
            self.film.at()
        }
    }

    /// Where the film has descent's point and the flow's.
    fn targets(&self) -> [[f64; 2]; 2] {
        if self.waiting {
            let s = self.shown().start;
            return [s, s];
        }
        let t = self.now();
        [self.run.along(t / self.set.eta), self.run.flow_at(t)]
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
        let eta = self.set.eta;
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

    /// Move everything on: `dt` seconds of the scene's time (the film) and `real_dt` of
    /// the clock's (a new setting glides in by the clock, so that it is seen through
    /// even while the scene's time stands still).
    fn advance(&mut self, dt: f32, real_dt: f32) {
        self.clock += real_dt.max(0.0) as f64;
        let gliding = self.shown.follow(&self.set.numbers(), real_dt, false);
        if self.waiting && !gliding {
            self.waiting = false;
            self.film = Film::new(self.run.horizon, FILM_SECONDS);
            self.film.play();
        }
        if !self.waiting {
            self.film.advance(dt);
        }
        let halves = [self.run.half_flow, self.run.half_desc.map(|k| k as f64 * self.set.eta)];
        if let [Some(a), Some(b)] = halves {
            self.look.halves_moving = self.look.halves.follow(&[a as f32, b as f32], real_dt, false);
        } else {
            self.look.halves.snap(&halves.map(|h| h.unwrap_or(0.0) as f32));
            self.look.halves_moving = false;
        }
        let resting = !self.hand_moving();
        let goal = self.goal();
        self.look.ranges_moving = resting && self.look.ranges.follow(&goal, real_dt, false);
        // (what the lens shown needs is worked out for the setting asked for, while a new
        // one glides in too: its ranges then glide in with it)
        if resting {
            let s = self.set;
            if self.lens == Lens::Ends {
                if self.map.key != [s.a, s.c, s.eta] {
                    self.map = Map::new(s.a, s.c, s.eta);
                }
                self.map.work(&crate::clock::Budget::new(0.003));
                if self.flows.0 != [s.a, s.c] {
                    self.flows = ([s.a, s.c], flow_map(s.a, s.c));
                }
            }
            if self.lens == Lens::Time {
                if !self.sizes.fits(&s) {
                    self.sizes = Sizes::new(&s);
                }
                self.sizes.work(&crate::clock::Budget::new(0.003));
            }
        }
        // the two points, and the time, follow where the film has them
        let to = self.targets();
        let tau = if self.catching { CATCH_UP } else { DOTS_FOLLOW };
        let k = 1.0 - (-(real_dt.max(0.0) as f64) / tau).exp();
        let mut apart = 0.0f64;
        for i in 0..2 {
            for d in 0..2 {
                self.between[i][d] += (to[i][d] - self.between[i][d]) * k;
                self.drawn[i][d] += (self.between[i][d] - self.drawn[i][d]) * k;
                apart = apart.max((to[i][d] - self.between[i][d]).abs()).max((to[i][d] - self.drawn[i][d]).abs());
            }
        }
        let t = self.now();
        self.time_drawn[0] += (t - self.time_drawn[0]) * k;
        self.time_drawn[1] += (self.time_drawn[0] - self.time_drawn[1]) * k;
        let late = (t - self.time_drawn[0]).abs().max((t - self.time_drawn[1]).abs()) / self.run.horizon.max(1e-9);
        // (exactly there in the end; and where a run went far, at once)
        if (apart < 1e-4 && late < 1e-4) || !apart.is_finite() || !late.is_finite() || self.drawn.iter().flatten().any(|v| v.abs() > 1e3) {
            (self.drawn, self.between, self.time_drawn) = (to, to, [t; 2]);
            if !self.hand_moving() {
                self.catching = false;
            }
        }
    }

    fn dots_moving(&self) -> bool {
        self.drawn != self.targets() || self.between != self.drawn || self.time_drawn != [self.now(); 2]
    }

    /// Is the map, or are the sizes, of the lens shown still being worked out (or waiting
    /// for the hand to rest)?
    fn working(&self) -> bool {
        let s = self.set;
        match self.lens {
            Lens::Ends => !(self.map.key == [s.a, s.c, s.eta] && self.map.done() && self.flows.0 == [s.a, s.c]),
            Lens::Time => !(self.sizes.fits(&s) && self.sizes.done()),
            _ => false,
        }
    }

    fn at_rest(&self) -> bool {
        !self.waiting && !self.film.playing && !self.dots_moving() && !self.look.ranges_moving && !self.look.labels_moving && !self.look.halves_moving && !self.working() && !self.hand_moving()
    }

    /// The charts' ranges as they should be for the run asked for (see `Run::ranges`),
    /// with the top of the half-way chart.
    fn goal(&self) -> [f32; RANGES] {
        let r = &self.run.ranges;
        let mut out = [0.0f32; RANGES];
        for (o, v) in out.iter_mut().zip(r.iter().chain(std::iter::once(&self.half_top()))) {
            *o = *v as f32;
        }
        out
    }

    /// The ranges the axes take their ticks from: those the charts are gliding to, or
    /// while a hand moves a setting (and the ranges hold still), the ranges as they are.
    fn axes_goal(&self) -> [f32; RANGES] {
        if self.hand_moving() {
            let mut out = [0.0f32; RANGES];
            for (i, o) in out.iter_mut().enumerate() {
                *o = self.look.ranges.get(i);
            }
            out
        } else {
            self.goal()
        }
    }

    /// A chart's range of values, as drawn and as it is gliding to: from the ranges'
    /// entry `lo` to entry `hi` (an entry past the end is the number `hi` stands for).
    fn range(&self, lo: usize, hi: usize) -> ([f64; 2], [f64; 2]) {
        let goal = self.axes_goal();
        let now = |i: usize| self.look.ranges.get(i) as f64;
        ([now(lo), now(hi)], [goal[lo] as f64, goal[hi] as f64])
    }

    /// The top of the half-way chart: the longest half-way time of the sizes so far (or
    /// of the start itself), with room.
    fn half_top(&self) -> f64 {
        let mut most = self.run.half_flow.unwrap_or(0.0).max(self.run.half_desc.map_or(0.0, |k| k as f64 * self.set.eta));
        if self.sizes.fits(&self.set) {
            for v in self.sizes.flow.iter().chain(&self.sizes.desc).flatten() {
                most = most.max(*v);
            }
        }
        let a = self.set.a.abs().max(0.05);
        (most.max(1.0 / (self.set.c * a)) * 1.12).min(LONGEST / self.set.c)
    }
}

// ----- kinds of line and dot, and drawing helpers -------------------------------------------------

use plot::{AXES, BUTTONS, CURVES, MARKS, OWN};

/// The kinds of line whose number of points changes, each on its own: the loss's level
/// lines, the floor, the hyperbola the flow keeps (dashed) and descent's now, the flow
/// (dashed) and descent in the plane, descent's curves on the charts, guides across
/// the charts, the labels' leaders, the data's lines (the flow's dashed), the arrows at
/// the saddle, the maps' marks.
const LEVELS: u8 = OWN;
const FLOOR: u8 = OWN + 1;
const KEPT_K: u8 = OWN + 2;
const KEPT_NOW: u8 = OWN + 3;
const FLOW_K: u8 = OWN + 4;
const DESC_K: u8 = OWN + 5;
const DESC_CHART: u8 = OWN + 6;
const GUIDES: u8 = OWN + 7;
const LEADERS: u8 = OWN + 8;
const DATA_K: u8 = OWN + 9;
const ARROWS: u8 = OWN + 10;
const MAP_K: u8 = OWN + 11;
const DESC_CHART2: u8 = OWN + 12;
/// The kinds of dot: descent's iterates in the plane, the two moving points, the data,
/// single marks, the half-way chart's points.
const D_ITER: u8 = 0;
const D_MOVING: u8 = 1;
const D_DATA: u8 = 2;
const D_MARK: u8 = 3;
const D_SIZES: u8 = 4;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, BUTTONS, LEVELS, FLOOR, KEPT_K, KEPT_NOW, FLOW_K, DESC_K, DESC_CHART, DESC_CHART2, GUIDES, LEADERS, DATA_K, ARROWS, MAP_K],
        &[CURVES],
        &[D_ITER, D_MOVING, D_DATA, D_MARK, D_SIZES],
    );
}

/// Somewhere off the picture: what is not drawn this frame waits here, unseen, keeping
/// its place in its batch.
const AWAY: Vec2 = Vec2::new(-4000.0, -4000.0);

/// A line through screen points, each with how much it is seen (0 to 1), in the batch of
/// `kind`, dashed or not: always as many points as given, so that the batch keeps its
/// count. A point that is not a number is a gap: it waits, unseen, where the line last
/// was, and the line is broken there.
fn seen_line(f: &mut Frame, kind: u8, dashed: bool, pts: &[(Vec2, f32)], width: f32, color: Color) {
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
    let batch = plot::apart(f, kind, dashed);
    batch.brk();
    for (p, c, gap) in placed {
        batch.push(p, width, c);
        if gap {
            batch.brk();
        }
    }
    batch.brk();
}

/// Points of the plane (or of a chart) on the screen, those beyond its rectangle pressed
/// against its edge and unseen; `seen` says how much each of the rest is seen.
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
/// dashed: lit for DASH_ON of every DASH pixels along it (a gap in it, a point that is
/// not a number, stays a gap). Always `n` points, so the batch keeps its count however
/// the line lies; the dashes slide along with it as it changes.
fn dashed_even(f: &mut Frame, kind: u8, pts: &[(Vec2, f32)], n: usize, width: f32, color: Color) {
    let n = n.max(2);
    // the length up to each point (a gap counts for nothing)
    let mut along = Vec::with_capacity(pts.len());
    let mut total = 0.0f32;
    for (k, (p, _)) in pts.iter().enumerate() {
        if k > 0 {
            let q = pts[k - 1].0;
            let d = (*p - q).length();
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
        let t = if span > 0.0 { ((s - along[j]) / span).clamp(0.0, 1.0) } else { 0.0 };
        let at = a.0.lerp(b.0, t);
        let seen = if a.0.is_finite() && b.0.is_finite() { a.1 + (b.1 - a.1) * t } else { 0.0 };
        let lit = if s.rem_euclid(DASH) < DASH_ON { 1.0 } else { 0.0 };
        out.push((at, seen * lit));
    }
    seen_line(f, kind, false, &out, width, color);
}

/// The dashes: so many pixels to a dash and its gap, and the dash's share.
const DASH: f32 = 9.0;
const DASH_ON: f32 = 5.5;

/// A line of `n` points off the picture, in the batch of `kind`.
fn away_line(f: &mut Frame, kind: u8, dashed: bool, n: usize) {
    seen_line(f, kind, dashed, &vec![(AWAY, 0.0); n.max(2)], 1.0, Color::CLEAR);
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

/// The colour of a place on the floor where the sharpness is `s`, on the scale from the
/// flattest the floor gets to the sharpest seen in the plane (`lo` to `hi`): dark where
/// flat, bright where sharp.
fn sharp_color(s: f64, lo: f64, hi: f64) -> Color {
    Color::hex(0x6B3A12).mix(CURVATURE, sharp_share(s, lo, hi)).mix(Color::hex(0xFFE2C0), (sharp_share(s, lo, hi) - 0.7).max(0.0) * 2.0)
}

/// Where `s` lies on that scale, from 0 to 1 (by its square root: the floor's sharpness
/// grows about as its imbalance does, and most of the plane is near the flat end).
fn sharp_share(s: f64, lo: f64, hi: f64) -> f32 {
    if !(s.is_finite() && hi > lo) {
        return 0.0;
    }
    (((s - lo) / (hi - lo)).clamp(0.0, 1.0).sqrt()) as f32
}

/// The scale of sharpness for a slope and scale: from the flattest point of the floor,
/// 2c|a|, to the sharpest the floor is in the plane (at its corners).
fn sharp_scale(a: f64, c: f64) -> (f64, f64) {
    let p = Pair::new(a, c);
    // (the floor leaves the square where one weight is W and the other a/W)
    let far = W * W - (a / W) * (a / W);
    (p.floor_sharpness(0.0), p.floor_sharpness(far.abs()).max(p.floor_sharpness(0.0) + 1e-6))
}

/// A number for the words: three significant figures (a power of ten in a formula
/// where it is very small or large).
fn n3(v: f64) -> String {
    num_sig(v, 3)
}

/// A point of the plane, written $(w_1, w_2)$.
fn point(w: [f64; 2]) -> String {
    tuple(&[w[0], w[1]], 2)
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

/// Descent's path in the plane is drawn through this many points (spread evenly along
/// it), and dots at its first ITER_DOTS steps.
const PATH_POINTS: usize = 1600;
const ITER_DOTS: usize = 400;

/// Steps at least this many pixels wide on a chart are drawn each as itself; narrower,
/// a column of pixels at a time.
const STEP_PX: f64 = 3.0;

/// The picture of the data spans x from −DATA_X to DATA_X, and y at least from −DATA_Y
/// to DATA_Y.
const DATA_X: f64 = 4.4;
const DATA_Y: f64 = 3.0;

/// Points of a quarter of the curve w₁w₂ = q, `n` of them: from its point nearest the
/// origin, where |w₁| = |w₂| = √|q|, out along the axis `dir` (0: towards w₁ = +∞,
/// 1: w₂ = +∞, 2: w₁ = −∞, 3: w₂ = −∞) to beyond the plane's edge. Two quarters make a
/// branch (0 and 1 the branch in the first quarter of the plane, for q > 0); for q = 0
/// each is a half-axis. As q passes through 0 each quarter moves smoothly, and the
/// branches they make change partners: so the level lines and the floor glide through
/// a = 0 as the loss does.
fn quarter(q: f64, dir: usize, n: usize) -> Vec<[f64; 2]> {
    let n = n.max(2);
    let reach = 1.3 * W;
    let r = q.abs().sqrt();
    (0..n)
        .map(|i| {
            let s = i as f64 / (n - 1) as f64;
            // (closer together near the bend)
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

/// Points of the curve w₁² − w₂² = δ through the point `w` (the branch it is on), `n`
/// of them, out to beyond the plane's edge: what the flow from `w` never leaves. Where
/// δ ≥ 0 and w₁ ≠ 0 it is w₁ = ±√(δ + w₂²), taken along w₂; else w₂ = ±√(−δ + w₁²),
/// taken along w₁. (So that as δ shrinks to 0 the curve closes in on the two half-lines
/// from the origin it becomes there, and moves smoothly, while the start stays on one
/// side of the diagonals.)
fn kept_curve(w: [f64; 2], n: usize) -> Vec<[f64; 2]> {
    let n = n.max(2);
    let d = imbalance2(w);
    let reach = 1.5 * W;
    if !d.is_finite() {
        return vec![[f64::NAN; 2]; n];
    }
    // (closer together near the axis, where the curve bends most)
    let along = |i: usize| {
        let s = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
        reach * s * s.abs()
    };
    if d > 0.0 || (d == 0.0 && w[0] != 0.0) {
        let s = if w[0] < 0.0 { -1.0 } else { 1.0 };
        (0..n).map(|i| [s * (d + along(i).powi(2)).sqrt(), along(i)]).collect()
    } else {
        let s = if w[1] < 0.0 { -1.0 } else { 1.0 };
        (0..n).map(|i| [along(i), s * (along(i).powi(2) - d).sqrt()]).collect()
    }
}

impl Scene for Prod1 {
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
        let opening = &TRIALS[OPENING];
        // (what is switched off goes on the end: with everything on, nothing)
        let parts = self.parts.link();
        if self.set == opening.set.kept() && self.lens == opening.lens && parts.is_empty() {
            return None;
        }
        let s = &self.set;
        Some(format!("a={}&c={}&eta={}&w={},{}&lens={}{parts}", s.a, s.c, s.eta, s.start[0], s.start[1], self.lens.tag()))
    }

    fn open_link(&mut self, state: &str) {
        let mut s = self.set;
        let mut lens = self.lens;
        // (a link that says nothing of the switches is one made with everything on)
        let mut parts = Parts::FULL;
        for part in state.split('&') {
            let Some((key, value)) = part.split_once('=') else { continue };
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            match key {
                "a" => s.a = number.unwrap_or(s.a),
                "c" => s.c = number.unwrap_or(s.c),
                "eta" => s.eta = number.unwrap_or(s.eta),
                "w" => {
                    if let Some((x, y)) = value.split_once(',') {
                        if let (Ok(x), Ok(y)) = (x.parse::<f64>(), y.parse::<f64>()) {
                            s.start = [x, y];
                        }
                    }
                }
                "lens" => {
                    if let Some(l) = Lens::ALL.iter().find(|l| l.tag() == value) {
                        lens = *l;
                    }
                }
                "off" => {
                    for (letter, on) in parts.switches() {
                        *on = !value.contains(letter);
                    }
                }
                "levels" => {
                    if let Some(v) = value.parse::<f32>().ok().filter(|v| v.is_finite()) {
                        parts.levels = v.clamp(FAINTEST, 1.0);
                    }
                }
                _ => {}
            }
        }
        self.lens = lens;
        self.parts = parts;
        self.hand(s);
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
        self.look.labels_moving = false;
        // (the frame in which the axes' ticks are chosen afresh for new ranges, where a
        // tick may take another's place in the batch of axes, has one more point in that
        // batch, so that `eidos motion` does not take the one for the other)
        let goal = self.axes_goal();
        if goal != self.look.last_goal {
            self.look.last_goal = goal;
            plot::line_of(f, AXES, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
        }
        self.heading(f, &lay);
        self.draw_plane(f, &lay);
        if !lay.compact {
            self.draw_data(f, &lay);
            self.draw_lens(f, &lay);
        }
    }
}

impl Prod1 {
    fn plane_plot(lay: &Layout) -> Plot {
        Plot::new(lay.plane, [-W, W], [-W, W])
    }

    fn data_plot(lay: &Layout) -> Plot {
        // (the same units both ways where the picture is tall enough; else at least
        // from −3 to 3, where the points of the opening's data lie)
        let (min, max) = lay.data;
        let h = (DATA_X * ((max.y - min.y) / (max.x - min.x).max(1.0)) as f64).max(DATA_Y);
        Plot::new(lay.data, [-DATA_X, DATA_X], [-h, h])
    }

    /// The buttons over the picture, and the handles: the start, the slope, the spread
    /// of the inputs, 2/η on the sharpness chart, and a press on a map.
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
                    // (a lens asked for is a lens to be seen: the charts come back)
                    self.lens = *lens;
                    self.parts.charts = true;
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
        // (the handles of a picture beside the plane go with it when it is switched off)
        if self.parts.data {
            let data = Self::data_plot(lay);
            // the slope: a dot on the green line, near the right-hand edge (or the top)
            let x = (0.85 * DATA_X).min(0.85 * data.y[1] / shown.a.abs().max(1e-9));
            if let Some(to) = plot::screen_handle(f, 2, data.at(x, shown.a * x), TARGET) {
                let (tx, ty) = (data.x_at(to.x), data.y_at(to.y));
                if tx > 0.2 {
                    self.hand(Setting { a: ty / tx, ..self.set });
                }
            }
            // the spread: a dot on the x axis at √c, the inputs' root mean square
            if let Some(to) = plot::screen_handle(f, 3, data.at(shown.c.sqrt(), 0.0), pal::DIM) {
                let x = data.x_at(to.x).max(C_LO.sqrt()).min(C_HI.sqrt());
                self.hand(Setting { c: x * x, ..self.set });
            }
        }
        if !self.parts.charts {
            self.hover = None;
            return;
        }
        match self.lens {
            Lens::Sharp => {
                let charts = Self::stacked(lay, 1);
                if let Some(&(_, rect)) = charts.first() {
                    let [t_hi, s_hi] = [self.look.ranges.get(R_T) as f64, self.look.ranges.get(R_SHARP) as f64];
                    let p = Plot::new(rect, [0.0, t_hi], [0.0, s_hi]);
                    let limit = 2.0 / shown.eta;
                    if limit <= s_hi {
                        if let Some((_, y)) = p.handle(f, 4, 0.94 * t_hi, limit, LIMIT) {
                            if y > 0.0 {
                                self.hand(Setting { eta: 2.0 / y, ..self.set });
                            }
                        }
                    }
                }
            }
            Lens::Ends => {
                self.hover = None;
                if let Some(pos) = plot::pointer(f) {
                    for (m, (_, rect)) in Self::maps(lay).into_iter().enumerate() {
                        if plot::within(pos, rect, 0.0) {
                            let p = Plot::new(rect, [-W, W], [-W, W]);
                            let side = 2.0 * W / MAP_N as f64;
                            let cell = |v: f64| ((v + W) / side).floor().max(0.0).min(MAP_N as f64 - 1.0) as usize;
                            let (j, i) = (cell(p.x_at(pos.x)), cell(p.y_at(pos.y)));
                            let w = cell_start(i, j);
                            self.hover = Some((m, w));
                            if f.ptr.down && !f.handles.dragging() {
                                self.hand(Setting { start: w, ..self.set });
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// The lens's charts, one under another in its room: each its title's place and its
    /// rectangle.
    fn stacked(lay: &Layout, n: usize) -> Vec<(Vec2, Rect)> {
        let (min, max) = lay.lens;
        // (two charts where there is room for two, else the first alone)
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

    /// The two maps, side by side: each its title's place and its square.
    /// The two maps, side by side or one above the other (whichever makes them larger),
    /// with the key under both: each its title's place and its square.
    fn maps(lay: &Layout) -> [(Vec2, Rect); 2] {
        let (min, max) = lay.lens;
        let (w, h) = (max.x - min.x, max.y - min.y);
        let title = if lay.narrow { 16.0 } else { 20.0 };
        let key = if lay.narrow { 70.0 } else { 92.0 };
        let gap = if lay.narrow { 10.0 } else { 18.0 };
        let beside = ((w - gap) * 0.5).min(h - title - key).max(10.0);
        let above = w.min((h - 2.0 * title - gap - key) * 0.5).max(10.0);
        let sq = |x: f32, y: f32, side: f32| (Vec2::new(x, y), (Vec2::new(x, y + title), Vec2::new(x + side, y + title + side)));
        if above > 1.15 * beside {
            let x0 = min.x + ((w - above) * 0.5).max(0.0);
            [sq(x0, min.y, above), sq(x0, min.y + title + above + gap, above)]
        } else {
            let x0 = min.x + ((w - 2.0 * beside - gap) * 0.5).max(0.0);
            [sq(x0, min.y, beside), sq(x0 + beside + gap, min.y, beside)]
        }
    }
}

// ----- words --------------------------------------------------------------------------------------

impl Prod1 {
    /// Where descent ends, in words, from the library's verdict.
    fn fate_words(run: &Run) -> String {
        let p = run.pair();
        match run.fate {
            Fate::Settles { at, steps } => {
                format!(r"descent settles after {} steps at ${}$, where $S = {}$", num_count(steps), point(at), num(p.floor_sharpness(imbalance2(at)), 2))
            }
            Fate::Saddle { steps } => format!("descent comes to rest at the saddle after {} steps", num_count(steps)),
            Fate::Hops { a, b } => format!(r"descent hops between ${}$ and ${}$ for ever", point(a), point(b)),
            Fate::Wanders { .. } => format!("descent is still moving after {} steps", num_count(MOST)),
            Fate::Escapes { steps } => format!("descent is thrown off after {} steps", num_count(steps)),
        }
    }

    /// Where the flow ends, in words.
    fn flow_words(run: &Run) -> String {
        match run.flow_end_sharpness() {
            Some(s) => format!(r"the flow ends at ${}$, where $S = {}$", point(run.flow_end), num(s, 2)),
            None => "the flow ends at the saddle".to_string(),
        }
    }

    /// The heading's second line: where the film has got, or how the runs end.
    fn status(&self) -> String {
        if self.waiting {
            return String::new();
        }
        let run = &self.run;
        let t = self.now();
        if self.film.ended() {
            return format!("{}; {}", Self::fate_words(run), Self::flow_words(run));
        }
        let k = (t / self.set.eta + 1e-9).floor() as usize;
        let (d, w) = (run.at(k), run.flow_at(t));
        format!(r"$t = {}$: descent after {} steps, product ${}$; the flow, product ${}$", num(t, 2), num_count(k), num(d[0] * d[1], 3), num(w[0] * w[1], 3))
    }

    fn heading(&mut self, f: &mut Frame, lay: &Layout) {
        if !self.parts.words {
            return;
        }
        let s = self.shown();
        let long = format!(r"$L = \tfrac12 c\,(w_1 w_2 - a)^2$,  slope $a = {}$,  $c = {}$,  step $\eta = {}$", short(s.a, 2), short(s.c, 2), short(s.eta, 3));
        let mid = format!(r"$a = {}$,  $c = {}$,  step $\eta = {}$", short(s.a, 2), short(s.c, 2), short(s.eta, 3));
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

// ----- the plane of weights ------------------------------------------------------------------------

impl Prod1 {
    fn draw_plane(&mut self, f: &mut Frame, lay: &Layout) {
        let p = Self::plane_plot(lay);
        let s = self.shown();
        let (a, c, eta) = (s.a, s.c, s.eta);
        let pair = Pair::new(a, c);
        let small = lay.small;
        let parts = self.parts;
        // the axes: numbers round the square, and the lines through the origin
        let o = p.at(0.0, 0.0);
        if parts.axes {
            self.look.axes[0].x(f, &p, p.x, "", small);
            self.look.axes[1].y(f, &p, p.y, "", small);
            plot::line_of(f, AXES, Vec2::new(p.rect.0.x, o.y), Vec2::new(p.rect.1.x, o.y), 1.0, pal::DIM.a(0.3));
            plot::line_of(f, AXES, Vec2::new(o.x, p.rect.0.y), Vec2::new(o.x, p.rect.1.y), 1.0, pal::DIM.a(0.3));
        }
        // the loss's level lines: the products a ± d (as strongly as asked for)
        if parts.levels_on {
            for (k, d) in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0].iter().enumerate() {
                for q in [a - d, a + d] {
                    for dir in 0..4 {
                        let pts = pressed(&p, quarter(q, dir, 40).into_iter().map(|w| (w, 1.0)));
                        seen_line(f, LEVELS, false, &pts, 1.0, pal::DIM.a((0.30 - 0.03 * k as f32) * parts.levels));
                    }
                }
            }
        }
        // the floor, brighter where it is sharper; under it, the stretch where descent can
        // rest, S < 2/η
        let (lo, hi) = sharp_scale(a, c);
        let limit = 2.0 / eta;
        for dir in 0..4 {
            let floor = quarter(a, dir, 90);
            let band: Vec<(Vec2, f32)> = pressed(
                &p,
                floor.iter().map(|w| {
                    let s = pair.sharpness(*w);
                    (*w, ((limit - s) / (0.03 * limit) + 0.5).clamp(0.0, 1.0) as f32)
                }),
            );
            seen_line(f, FLOOR, false, &band, 11.0, ink(parts.limit, LIMIT.a(0.22)));
            let placed = pressed(&p, floor.iter().map(|w| (*w, 1.0)));
            let colors: Vec<Color> = floor.iter().map(|w| sharp_color(pair.sharpness(*w), lo, hi)).collect();
            let pts: Vec<(Vec3, Color)> = placed.iter().zip(&colors).map(|((q, seen), col)| (f.hud(if q.is_finite() { *q } else { AWAY }), ink(parts.floor, col.a(*seen)))).collect();
            let batch = plot::apart(f, FLOOR, false);
            batch.brk();
            for (q, col) in pts {
                batch.push(q, 2.8, col);
            }
            batch.brk();
        }
        // a tick across the floor at each end of the stretch
        let ends = stretch_ends(a, c, eta);
        for k in 0..4 {
            match ends.get(k) {
                Some(w) if plot::within(p.at(w[0], w[1]), p.rect, 0.0) => {
                    let at = p.at(w[0], w[1]);
                    // (across the floor: along the gradient of w₁w₂, (w₂, w₁))
                    let n = Vec2::new(w[1] as f32, -(w[0] as f32)).normalize_or(Vec2::X) * 9.0;
                    plot::line_of(f, FLOOR, at - n, at + n, 2.4, ink(parts.limit, LIMIT));
                }
                _ => plot::line_of(f, FLOOR, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR),
            }
        }
        if parts.kept {
            // the curve the flow keeps to, w₁² − w₂² as at the start
            let kept = pressed(&p, kept_curve(s.start, 150).into_iter().map(|w| (w, 1.0)));
            dashed_even(f, KEPT_K, &kept, 700, 1.5, KEPT.a(0.85));
            // and descent's, where it is now (where a step has changed it)
            let now = self.drawn[0];
            let differs = !self.waiting && (imbalance2(now) - imbalance2(s.start)).abs() > 0.02 * (0.05 + imbalance2(s.start).abs());
            let kept_now = pressed(&p, kept_curve(now, 150).into_iter().map(|w| (w, if differs { 1.0 } else { 0.0 })));
            seen_line(f, KEPT_NOW, false, &kept_now, 1.2, KEPT.a(0.45));
        }
        if parts.saddle {
            // the saddle: the direction that leads away from it, and the one that leads in
            let px = p.width() / (2.0 * W) as f32;
            let (away, into) = if a >= 0.0 { (Vec2::new(1.0, -1.0), Vec2::new(1.0, 1.0)) } else { (Vec2::new(1.0, 1.0), Vec2::new(1.0, -1.0)) };
            let (away, into) = (away.normalize(), into.normalize());
            let len = (0.16 * px).clamp(26.0, 46.0);
            let seen = if a != 0.0 { 1.0 } else { 0.0 };
            for sgn in [1.0, -1.0] {
                arrow_of(f, ARROWS, o + away * sgn * 6.0, o + away * sgn * len, 1.4, pal::DIM.mix(pal::TEXT, 0.4).a(seen));
                arrow_of(f, ARROWS, o + into * sgn * len, o + into * sgn * 6.0, 1.4, pal::DIM.mix(pal::TEXT, 0.4).a(seen));
            }
        }

        // the two runs
        let run = &self.run;
        let t = self.now();
        if self.waiting {
            if parts.flow {
                away_line(f, FLOW_K, false, 700);
            }
            if parts.descent {
                away_line(f, DESC_K, false, PATH_POINTS);
                for _ in 0..=ITER_DOTS {
                    dot_in(f, D_ITER, AWAY, p.rect, 1.0, Color::CLEAR);
                }
            }
        } else {
            if parts.flow {
                let upto = t / run.horizon * FLOW_N as f64;
                let flow = pressed(&p, run.flow.iter().enumerate().map(|(j, w)| (*w, ((upto - j as f64) + 1.0).clamp(0.0, 1.0) as f32)));
                dashed_even(f, FLOW_K, &flow, 900, 1.6, FLOW.a(0.9));
            }
            if parts.descent {
                let steps = run.steps().min(run.z.len() - 1);
                let pts: Vec<(f64, f64)> = run.z[..=steps].iter().map(|w| (w[0], w[1])).collect();
                p.reveal(f, DESC_K, &pts, t / run.set.eta, true, PATH_POINTS, 2.0, DESCENT);
                // a dot at each of its first steps (a fixed number of dots, those past the
                // run's last unseen on it)
                let shown = t / run.set.eta;
                for k in 0..=ITER_DOTS {
                    let q = pts[k.min(pts.len() - 1)];
                    let seen = if k < pts.len() { ((shown - k as f64) + 1.0).clamp(0.0, 1.0) as f32 } else { 0.0 };
                    dot_in(f, D_ITER, p.at(q.0, q.1), p.rect, 4.5, DESCENT.a(0.8 * seen));
                }
            }
        }
        // where they are now
        let [d, w] = self.drawn;
        dot_in(f, D_MOVING, p.at(d[0], d[1]), p.rect, 11.0, DESCENT);
        dot_in(f, D_MOVING, p.at(w[0], w[1]), p.rect, 8.0, FLOW);
        // where they end (once the film has got there)
        let done = !self.waiting && self.film.ended();
        let fe = run.flow_end;
        dot_in(f, D_MARK, p.at(fe[0], fe[1]), p.rect, 7.0, if done && parts.flow { FLOW.a(0.9) } else { Color::CLEAR });
        // from the wrong side, where the flow's product is 0: on an axis, √|δ| from the saddle
        let cross = crossing(a, s.start);
        let cross_at = cross.map_or(Vec2::NAN, |w| p.at(w[0], w[1]));
        dot_in(f, D_MARK, cross_at, p.rect, 7.0, ink(parts.kept, KEPT));

        // the names
        let labels = self.plane_labels(&p);
        let moving = self.look.labels[L_PLANE].place(f, p.rect, small + 0.5, LEADERS, labels);
        self.look.labels_moving |= moving;
    }

    /// The names on the plane: of each thing drawn whose name is wanted (the words on,
    /// and the thing itself), and the axes' names with the axes.
    fn plane_labels(&self, p: &Plot) -> Vec<Label> {
        let s = self.shown();
        let (a, c) = (s.a, s.c);
        let limit = 2.0 / s.eta;
        let ends = stretch_ends(a, c, s.eta);
        let o = p.at(0.0, 0.0);
        let run = &self.run;
        let done = !self.waiting && self.film.ended();
        let fe = run.flow_end;
        let cross = crossing(a, s.start);
        let cross_at = cross.map_or(Vec2::NAN, |w| p.at(w[0], w[1]));
        let parts = self.parts;
        let named = |on: bool| parts.words && on;
        let mut labels: Vec<Label> = Vec::new();
        let start_at = p.at(s.start[0], s.start[1]);
        if parts.words {
            labels.push(Label::new(start_at + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, "start", DESCENT).or(start_at + Vec2::new(10.0, 8.0), Align2::LEFT_TOP).key("start"));
        }
        if a != 0.0 && named(parts.saddle) {
            labels.push(Label::new(o + Vec2::new(-10.0, 12.0), Align2::RIGHT_TOP, "saddle", pal::TEXT.a(0.8)).or(o + Vec2::new(10.0, 12.0), Align2::LEFT_TOP).key("saddle"));
        }
        // the floor's name, out along its arm on the right
        if named(parts.floor) {
            let arm = quarter(a, 0, 90).into_iter().map(|w| p.at(w[0], w[1])).rfind(|q| plot::within(*q, p.rect, -20.0));
            if let Some(q) = arm {
                labels.push(Label::new(q + Vec2::new(-4.0, -10.0), Align2::RIGHT_BOTTOM, r"the floor, $w_1 w_2 = a$", CURVATURE).or(q + Vec2::new(-4.0, 10.0), Align2::RIGHT_TOP).key("floor"));
            }
        }
        if named(parts.limit) {
            if let Some(e) = ends.first().filter(|e| plot::within(p.at(e[0], e[1]), p.rect, 0.0)) {
                let q = p.at(e[0], e[1]);
                labels.push(Label::new(q + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM, format!(r"$S = 2/\eta = {}$", short(limit, 2)), LIMIT).or(q + Vec2::new(10.0, 10.0), Align2::LEFT_TOP).leader(q).key("limit"));
            }
            if ends.is_empty() && a != 0.0 {
                let q = p.at(a.abs().sqrt(), a.signum() * a.abs().sqrt());
                labels.push(
                    Label::new(q + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM, format!(r"no point flat enough: $S \ge {} > 2/\eta$", short(2.0 * c * a.abs(), 2)), LIMIT)
                        .or(q + Vec2::new(10.0, 10.0), Align2::LEFT_TOP)
                        .leader(q)
                        .key("limit"),
                );
            }
        }
        if let (Some(w), true, true) = (cross, cross_at.is_finite(), named(parts.kept)) {
            let r = (w[0] * w[0] + w[1] * w[1]).sqrt();
            labels.push(
                Label::new(cross_at + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, format!(r"product 0, ${}$ from the saddle", num(r, 2)), KEPT)
                    .or(cross_at + Vec2::new(-10.0, 8.0), Align2::RIGHT_TOP)
                    .leader(cross_at)
                    .key("crossing"),
            );
        }
        if done {
            if let (Some(se), true) = (run.flow_end_sharpness(), named(parts.flow)) {
                let q = p.at(fe[0], fe[1]);
                labels.push(Label::new(q + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, format!(r"the flow ends: $S = {}$", num(se, 2)), FLOW).or(q + Vec2::new(-10.0, 8.0), Align2::RIGHT_TOP).leader(q).key("flow end"));
            }
            let end_words = match run.fate {
                Fate::Settles { at, .. } => Some((at, format!(r"descent ends: $S = {}$", num(run.end_sharpness().unwrap_or(f64::NAN), 2)))),
                Fate::Saddle { .. } => Some(([0.0, 0.0], "descent ends at the saddle".to_string())),
                Fate::Hops { b, .. } => Some((b, "descent hops for ever".to_string())),
                Fate::Wanders { at } => Some((at, "descent is still moving".to_string())),
                Fate::Escapes { .. } => None,
            };
            if let (Some((at, text)), true) = (end_words, named(parts.descent)) {
                let q = p.at(at[0], at[1]);
                labels.push(Label::new(q + Vec2::new(-10.0, -8.0), Align2::RIGHT_BOTTOM, text, DESCENT).or(q + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM).leader(q).key("descent end"));
            }
        }
        if parts.axes {
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, o.y - 4.0), Align2::RIGHT_BOTTOM, "$w_1$", pal::DIM).key("w1"));
            labels.push(Label::new(Vec2::new(o.x + 6.0, p.rect.0.y + 2.0), Align2::LEFT_TOP, "$w_2$", pal::DIM).key("w2"));
        }
        labels
    }
}

/// Where the flow from a start on the wrong side (its product of the other sign than a)
/// has product 0: on its curve w₁² − w₂² = δ, at the axis it crosses, √|δ| from the
/// saddle; none for a start on the right side, or on the line into the saddle.
fn crossing(a: f64, w: [f64; 2]) -> Option<[f64; 2]> {
    let d = imbalance2(w);
    let product = a * w[0] * w[1];
    if product.is_nan() || product >= 0.0 || d == 0.0 || !d.is_finite() {
        return None;
    }
    let r = d.abs().sqrt();
    Some(if d > 0.0 { [w[0].signum() * r, 0.0] } else { [0.0, w[1].signum() * r] })
}

/// The ends of the stretch of floor where descent can rest, S < 2/η: the points of the
/// floor whose sharpness is 2/η, up to four (none where no point is that flat).
fn stretch_ends(a: f64, c: f64, eta: f64) -> Vec<[f64; 2]> {
    // on the floor S = c(w₁² + w₂²): w₁² + w₂² = R and w₁w₂ = a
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

// ----- the data ------------------------------------------------------------------------------------

impl Prod1 {
    fn draw_data(&mut self, f: &mut Frame, lay: &Layout) {
        let parts = self.parts;
        if !parts.data {
            return;
        }
        let p = Self::data_plot(lay);
        let s = self.shown();
        let small = lay.small;
        if parts.words {
            f.text_px(Vec2::new(p.rect.0.x - if lay.narrow { 30.0 } else { 36.0 }, p.rect.0.y - 6.0), r"the data, and the lines $y = w_1 w_2\, x$", lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        }
        if parts.axes {
            self.look.axes[2].x(f, &p, p.x, "", small);
            self.look.axes[3].y(f, &p, p.y, "", small);
            let o = p.at(0.0, 0.0);
            plot::line_of(f, AXES, Vec2::new(p.rect.0.x, o.y), Vec2::new(p.rect.1.x, o.y), 1.0, pal::DIM.a(0.3));
            plot::line_of(f, AXES, Vec2::new(o.x, p.rect.0.y), Vec2::new(o.x, p.rect.1.y), 1.0, pal::DIM.a(0.3));
        }
        // the points
        let (xi, eps) = scatter();
        let rc = s.c.sqrt();
        for k in 0..POINTS {
            let x = rc * xi[k];
            dot_in(f, D_DATA, p.at(x, s.a * x + eps[k]), p.rect, 5.0, pal::TEXT.a(0.7));
        }
        // the three lines through the origin: the slope a, and descent's and the flow's
        // products where the film has them
        let [d, w] = self.drawn;
        let line = |m: f64| pressed(&p, (0..=48).map(|i| -DATA_X + 2.0 * DATA_X * i as f64 / 48.0).map(|x| ([x, m * x], 1.0)));
        seen_line(f, DATA_K, false, &line(s.a), 2.2, ink(parts.target, TARGET));
        seen_line(f, DATA_K, false, &line(d[0] * d[1]), 1.8, ink(parts.descent, DESCENT));
        dashed_even(f, DATA_K, &line(w[0] * w[1]), 300, 1.6, ink(parts.flow, FLOW));
        // the spread: √c, the inputs' root mean square, on the x axis
        let q = p.at(rc, 0.0);
        plot::line_of(f, MARKS, q - Vec2::new(0.0, 5.0), q + Vec2::new(0.0, 5.0), 1.5, pal::DIM);
        let mut labels = Vec::new();
        if parts.words {
            labels.push(Label::new(q + Vec2::new(6.0, 6.0), Align2::LEFT_TOP, format!(r"$\sqrt{{c}} = {}$", short(rc, 2)), pal::DIM).key("spread"));
        }
        if parts.words && parts.target {
            labels.push(Label::new(p.at(0.85 * DATA_X, 0.0) + Vec2::new(0.0, -8.0), Align2::RIGHT_BOTTOM, format!("slope $a = {}$", short(s.a, 2)), TARGET).key("slope"));
        }
        let moving = self.look.labels[L_DATA].place(f, p.rect, small, LEADERS, labels);
        self.look.labels_moving |= moving;
    }
}

// ----- the lenses ------------------------------------------------------------------------------------

impl Prod1 {
    fn draw_lens(&mut self, f: &mut Frame, lay: &Layout) {
        if !self.parts.charts {
            return;
        }
        match self.lens {
            Lens::Product => self.lens_product(f, lay),
            Lens::Weights => self.lens_weights(f, lay),
            Lens::Kept => self.lens_kept(f, lay),
            Lens::Sharp => self.lens_sharp(f, lay),
            Lens::Ends => self.lens_ends(f, lay),
            Lens::Time => self.lens_time(f, lay),
        }
    }

    /// A chart over the runs' shared time, with its title, its axes, and the film's
    /// "now"; `y` its range of values (log₁₀ of them, with `log`).
    #[allow(clippy::too_many_arguments)]
    fn time_chart(&mut self, f: &mut Frame, lay: &Layout, title_at: Vec2, rect: Rect, title: &str, y: ([f64; 2], [f64; 2]), axis: usize, log: bool, foot: bool) -> Plot {
        let t_hi = self.look.ranges.get(R_T) as f64;
        let p = Plot::new(rect, [0.0, t_hi], y.0);
        if self.parts.words {
            f.text_px(title_at, title, lay.text, pal::TEXT, Align2::LEFT_TOP);
        }
        if p.tiny() {
            return p;
        }
        if self.parts.axes {
            // (the ticks of the ranges the chart is gliding to, which move with it)
            let name = if foot { "$t$" } else { "" };
            let t_goal = self.axes_goal()[R_T] as f64;
            self.look.axes[axis].x(f, &p, [0.0, t_goal], name, lay.small);
            if log {
                self.look.axes[axis + 1].log_y(f, &p, y.1, "", lay.small);
            } else {
                self.look.axes[axis + 1].y(f, &p, y.1, "", lay.small);
            }
        }
        // the film's now
        let t = self.time_drawn[1];
        let seen = if self.waiting || self.film.ended() { 0.0 } else { 0.3 };
        let x = p.px_x(t).max(p.rect.0.x).min(p.rect.1.x);
        plot::line_of(f, GUIDES, Vec2::new(x, p.rect.0.y), Vec2::new(x, p.rect.1.y), 1.0, pal::WHITE.a(seen));
        p
    }

    /// Descent's values of `g` at each step as a staircase (each held for the length of
    /// its step), shown as far as the film has got: four points for each column of pixels
    /// across the chart, the first, lowest, highest and last value of the steps that fall
    /// in it (so a riser is drawn within its column, and where steps crowd the column
    /// shows how far they swing). Always as many points, each in its place by what it is,
    /// so nothing hops as a hand changes the run; worked out across the whole chart, past
    /// the run's horizon where the chart reaches further.
    fn desc_curve(&self, f: &mut Frame, p: &Plot, kind: u8, g: impl Fn([f64; 2]) -> f64, width: f32, color: Color) {
        let cols = p.width().max(1.0).ceil() as usize;
        if self.waiting || p.tiny() {
            away_line(f, kind, false, 4 * cols);
            return;
        }
        let eta = self.set.eta;
        // (as far as the chart reaches, whatever the run's own horizon: so the count of
        // points holds while a hand changes the run)
        let upto = ((p.x[1] / eta).ceil() as usize + 1).min(2 * MOST);
        let values: Vec<f64> = self.run.desc_points(upto).into_iter().map(g).collect();
        let (left, top, bottom) = (p.rect.0.x, p.rect.0.y, p.rect.1.y);
        let now = self.now();
        let last = values.len() - 1;
        // where the steps are wide on the screen, two points for each step, at its two
        // ends: a riser moves with the chart's scale instead of from column to column
        if p.width() as f64 * eta / (p.x[1] - p.x[0]) >= STEP_PX {
            let pts = pressed(
                p,
                values.iter().enumerate().flat_map(|(k, v)| {
                    let seen = if k as f64 * eta <= now + 1e-9 { 1.0 } else { 0.0 };
                    [([k as f64 * eta, *v], seen), ([(k + 1) as f64 * eta, *v], seen)]
                }),
            );
            seen_line(f, kind, false, &pts, width, color);
            return;
        }
        let mut out: Vec<(Vec2, f32)> = Vec::with_capacity(4 * cols);
        for c in 0..cols {
            let (t0, t1) = (p.x_at(left + c as f32), p.x_at(left + c as f32 + 1.0));
            let k0 = ((t0 / eta).floor().max(0.0) as usize).min(last);
            let k1 = (((t1 / eta).ceil() as usize).saturating_sub(1)).max(k0).min(last);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in &values[k0..=k1] {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
            let seen = if t0 <= now { 1.0 } else { 0.0 };
            let x = left + c as f32 + 0.5;
            for v in [values[k0], lo, hi, values[k1]] {
                let y = p.px_y(v);
                let inside = y.is_finite() && y >= top - 0.5 && y <= bottom + 0.5;
                let y = if y.is_finite() { y.max(top).min(bottom) } else { bottom };
                out.push((Vec2::new(x, y), if inside { seen } else { 0.0 }));
            }
        }
        seen_line(f, kind, false, &out, width, color);
    }

    /// The flow's values of `g`, dashed, across the whole chart, as far as the film has
    /// got.
    fn flow_curve(&self, f: &mut Frame, p: &Plot, g: impl Fn([f64; 2]) -> f64, width: f32, color: Color) {
        if self.waiting {
            away_line(f, FLOW_K, false, 700);
            return;
        }
        let run = &self.run;
        let t_hi = p.x[1];
        let n = CHART_FLOW_N;
        let upto = self.now() / t_hi * n as f64;
        let pts = pressed(
            p,
            (0..=n).map(|j| {
                let t = t_hi * j as f64 / n as f64;
                ([t, g(run.flow_at(t))], ((upto - j as f64) + 1.0).clamp(0.0, 1.0) as f32)
            }),
        );
        dashed_even(f, FLOW_K, &pts, 700, width, color);
    }

    fn lens_product(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 2);
        let (prod, loss) = (self.range(R_PROD, R_PROD + 1), self.range(R_LOSS, R_LOSS + 1));
        let a = self.shown().a;
        // (what is wanted of the run, taken out before the charts borrow the scene)
        let (half_flow, half_desc, eta, pair) = (self.run.half_flow, self.run.half_desc, self.run.set.eta, self.run.pair());
        let parts = self.parts;
        if let Some(&(title, rect)) = charts.first() {
            let p = self.time_chart(f, lay, title, rect, r"the product $w_1 w_2$: descent's at each step, the flow's (dashed)", prod, 4, false, false);
            p.hline(f, CURVES, a, 1.6, ink(parts.target, TARGET.a(0.8)), false);
            p.hline(f, CURVES, 0.5 * a, 1.0, ink(parts.target, TARGET.a(0.5)), true);
            if parts.descent {
                self.desc_curve(f, &p, DESC_CHART, |w| w[0] * w[1], 1.8, DESCENT);
            }
            if parts.flow {
                self.flow_curve(f, &p, |w| w[0] * w[1], 1.6, FLOW);
            }
            // when each is half-way
            let done = !self.waiting;
            let t = self.now();
            let mut labels = Vec::new();
            if parts.words && parts.target {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(a) - 3.0), Align2::RIGHT_BOTTOM, format!("the slope $a = {}$", short(a, 2)), TARGET).key("a"));
            }
            let half = |when: Option<f64>| when.filter(|h| done && *h <= t + 1e-9);
            let hf = half(half_flow);
            let hd = half(half_desc.map(|k| k as f64 * eta));
            for (k, (when, color)) in [(hf, FLOW), (hd, DESCENT)].into_iter().enumerate() {
                let x = when.map_or(AWAY.x, |_| p.px_x(self.look.halves.get(k) as f64));
                let y = p.px_y(0.5 * a);
                let on = if k == 0 { parts.flow } else { parts.descent };
                plot::line_of(f, GUIDES, Vec2::new(x, y - 7.0), Vec2::new(x, y + 7.0), 2.0, ink(on, color.a(if when.is_some() { 1.0 } else { 0.0 })));
                if let (Some(h), true) = (when, parts.words && on) {
                    let text = if k == 0 { format!(r"half-way: $t = {}$", num(h, 2)) } else { format!(r"descent: $t = {}$", num(h, 2)) };
                    let at = Vec2::new(x, y);
                    labels.push(if k == 0 {
                        Label::new(at + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, text, color).or(at + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP).key("half flow")
                    } else {
                        Label::new(at + Vec2::new(6.0, 6.0), Align2::LEFT_TOP, text, color).or(at + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM).key("half descent")
                    });
                }
            }
            let moving = self.look.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
            self.look.labels_moving |= moving;
        }
        if let Some(&(title, rect)) = charts.get(1) {
            let p = self.time_chart(f, lay, title, rect, r"the loss $L$ (logarithmic)", loss, 6, true, true);
            let log = |w: [f64; 2]| pair.loss(w).max(1e-300).log10();
            if parts.descent {
                self.desc_curve(f, &p, DESC_CHART2, log, 1.8, DESCENT);
            }
            // (the flow's on the same kind as the chart above's: one batch of dashes)
            if parts.flow {
                self.flow_curve(f, &p, log, 1.6, FLOW);
            }
            // the saddle's loss, where learning waits
            let saddle = 0.5 * pair.scale * pair.target * pair.target;
            if saddle > 0.0 {
                p.hline(f, CURVES, saddle.log10(), 1.0, ink(parts.saddle, pal::DIM.a(0.6)), true);
            }
        }
    }

    fn lens_weights(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let range = self.range(R_W, R_W + 1);
        if let Some(&(title, rect)) = charts.first() {
            let p = self.time_chart(f, lay, title, rect, r"the weights: $\textcolor{blue}{w_1}$ and $\textcolor{pink}{w_2}$ (descent's solid, the flow's dashed)", range, 4, false, true);
            let parts = self.parts;
            p.hline(f, CURVES, 0.0, 1.0, ink(parts.axes, pal::DIM.a(0.4)), false);
            if parts.descent {
                self.desc_curve(f, &p, DESC_CHART, |w| w[0], 1.8, OUTER);
                self.desc_curve(f, &p, DESC_CHART2, |w| w[1], 1.8, INNER);
            }
            // (both of the flow's in the one dashed batch)
            if parts.flow {
                if self.waiting {
                    away_line(f, FLOW_K, false, 1400);
                } else {
                    for (i, color) in [(0usize, OUTER), (1, INNER)] {
                        self.flow_curve(f, &p, |w| w[i], 1.5, color.mix(pal::WHITE, 0.35));
                    }
                }
            }
        }
    }

    fn lens_kept(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 2);
        let imb = self.range(R_IMB, R_IMB + 1);
        let f_lo = self.range(R_FACTOR, R_FACTOR);
        let fac = ([f_lo.0[0], 1.08], [f_lo.1[0], 1.08]);
        let (pair, eta) = (self.run.pair(), self.run.set.eta);
        let parts = self.parts;
        if let Some(&(title, rect)) = charts.first() {
            let p = self.time_chart(f, lay, title, rect, r"the imbalance $w_1^2 - w_2^2$: the flow keeps it, each step multiplies it", imb, 4, false, false);
            p.hline(f, CURVES, 0.0, 1.0, ink(parts.axes, pal::DIM.a(0.4)), false);
            if parts.descent {
                self.desc_curve(f, &p, DESC_CHART, imbalance2, 1.8, DESCENT);
            }
            if parts.flow {
                self.flow_curve(f, &p, imbalance2, 1.6, FLOW);
            }
        }
        if let Some(&(title, rect)) = charts.get(1) {
            let p = self.time_chart(f, lay, title, rect, r"what each step multiplies it by, $1 - \eta^2 c^2 r^2$ (the flow: 1)", fac, 6, false, true);
            p.hline(f, CURVES, 1.0, 1.4, ink(parts.flow, FLOW.a(0.7)), true);
            p.hline(f, CURVES, 0.0, 1.0, ink(parts.axes, pal::DIM.a(0.4)), false);
            if parts.descent {
                self.desc_curve(f, &p, DESC_CHART2, |w| 1.0 - (eta * pair.scale * pair.residual(w)).powi(2), 1.8, DESCENT);
            }
        }
    }

    fn lens_sharp(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let top = self.range(R_SHARP, R_SHARP);
        let (pair, flow_end) = (self.run.pair(), self.run.flow_end_sharpness());
        let eta = self.shown().eta;
        let parts = self.parts;
        if let Some(&(title, rect)) = charts.first() {
            let p = self.time_chart(f, lay, title, rect, r"the sharpness $S$ where each run is, against $\textcolor{yellow}{2/\eta}$", ([0.0, top.0[1]], [0.0, top.1[1]]), 4, false, true);
            if parts.descent {
                self.desc_curve(f, &p, DESC_CHART, |w| pair.sharpness(w), 1.8, DESCENT);
            }
            if parts.flow {
                self.flow_curve(f, &p, |w| pair.sharpness(w), 1.6, FLOW);
            }
            let limit = 2.0 / eta;
            p.hline(f, CURVES, limit, 1.8, ink(parts.limit, LIMIT), false);
            let mut labels = Vec::new();
            if parts.words && parts.limit {
                if limit <= top.0[1] {
                    labels.push(Label::new(Vec2::new(p.px_x(0.86 * p.x[1]), p.px_y(limit) - 4.0), Align2::RIGHT_BOTTOM, format!(r"$2/\eta = {}$: descent rests only below", short(limit, 2)), LIMIT).key("limit"));
                } else {
                    labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, format!(r"$2/\eta = {}$, above", short(limit, 2)), LIMIT).key("limit"));
                }
            }
            if let Some(s) = flow_end.filter(|_| !self.waiting && self.film.ended() && parts.words && parts.flow) {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(s) + 4.0), Align2::RIGHT_TOP, format!(r"where the flow ends: $S = {}$", num(s, 2)), FLOW).key("flow end"));
            }
            let moving = self.look.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
            self.look.labels_moving |= moving;
        }
    }
}

/// The colour of a map's cell, by where a run from it ends (the floor's by its
/// sharpness there, in `levels` bands).
fn end_color(e: End, lo: f64, hi: f64) -> Color {
    match e {
        End::Floor { sharpness, .. } => {
            let band = (sharp_share(sharpness, lo, hi) * 15.0).round() / 15.0;
            sharp_color(lo + (hi - lo) * (band as f64).powi(2), lo, hi)
        }
        End::Saddle => pal::WHITE,
        End::Hops => LIMIT.mix(Color::BLACK, 0.35),
        End::Wanders => pal::MUTED.mix(Color::BLACK, 0.3),
        End::Escapes => ALARM.mix(Color::BLACK, 0.55),
    }
}

/// Where `who` (descent, the flow) ends from one start, in a sentence; or, `short`, in a
/// few words.
fn end_words(who: &str, e: Option<End>, short: bool) -> String {
    match (e, short) {
        (Some(End::Floor { sharpness, .. }), true) => format!("{who} $S = {}$", num(sharpness, 2)),
        (Some(End::Floor { sharpness, branch }), false) => {
            format!(r"{who} ends on the floor, $S = {}$, on the branch where {}", num(sharpness, 2), if branch > 0 { "$w_1 > 0$" } else { "$w_1 < 0$" })
        }
        (Some(End::Saddle), _) => format!("{who} ends at the saddle"),
        (Some(End::Hops), _) => format!("{who} hops for ever"),
        (Some(End::Wanders), _) => format!("{who} is still moving after {} steps", num_count(MOST)),
        (Some(End::Escapes), _) => format!("{who} is thrown off"),
        (None, _) => format!("{who}: not worked out yet"),
    }
}

impl Prod1 {
    /// A map's cells as rectangles, each row's run of cells of one colour as one.
    fn paint_map(f: &mut Frame, rect: Rect, get: impl Fn(usize, usize) -> Option<End>, lo: f64, hi: f64) {
        let (min, max) = rect;
        let cell = (max - min) / MAP_N as f32;
        for i in 0..MAP_N {
            // (row i from the bottom)
            let (y1, y0) = (max.y - i as f32 * cell.y, max.y - (i + 1) as f32 * cell.y);
            let mut j = 0;
            while j < MAP_N {
                let Some(e) = get(i, j) else {
                    j += 1;
                    continue;
                };
                let color = end_color(e, lo, hi);
                let mut k = j + 1;
                while k < MAP_N && get(i, k).map(|e| end_color(e, lo, hi)) == Some(color) {
                    k += 1;
                }
                plot::fill(f, (Vec2::new(min.x + j as f32 * cell.x, y0), Vec2::new(min.x + k as f32 * cell.x, y1)), color);
                j = k;
            }
        }
        // where neighbouring starts end on different branches of the floor
        let branch = |i: usize, j: usize| match get(i, j) {
            Some(End::Floor { branch, .. }) => Some(branch),
            _ => None,
        };
        for i in 0..MAP_N {
            for j in 0..MAP_N {
                let Some(b) = branch(i, j) else { continue };
                let (x, y) = (min.x + (j + 1) as f32 * cell.x, max.y - i as f32 * cell.y);
                if j + 1 < MAP_N && branch(i, j + 1).is_some_and(|o| o != b) {
                    plot::line_of(f, MAP_K, Vec2::new(x, y), Vec2::new(x, y - cell.y), 1.3, pal::WHITE.a(0.75));
                }
                if i + 1 < MAP_N && branch(i + 1, j).is_some_and(|o| o != b) {
                    plot::line_of(f, MAP_K, Vec2::new(x - cell.x, y - cell.y), Vec2::new(x, y - cell.y), 1.3, pal::WHITE.a(0.75));
                }
            }
        }
    }

    fn lens_ends(&mut self, f: &mut Frame, lay: &Layout) {
        let maps = Self::maps(lay);
        let s = self.set;
        let (lo, hi) = sharp_scale(s.a, s.c);
        let ready = !self.waiting && self.map.key == [s.a, s.c, s.eta];
        let flows_ready = !self.waiting && self.flows.0 == [s.a, s.c];
        let titles = if lay.narrow {
            [format!(r"descent, $\eta = {}$", short(s.eta, 3)), "flow".to_string()]
        } else {
            [format!(r"gradient descent, $\eta = {}$", short(s.eta, 3)), "gradient flow".to_string()]
        };
        let parts = self.parts;
        for (m, (title, rect)) in maps.iter().enumerate() {
            if parts.words {
                f.text_px(*title, &titles[m], lay.text, pal::TEXT, Align2::LEFT_TOP);
            }
            hud_rect(f, rect.0, rect.1, Color::hex(0x0B0F1A));
            if m == 0 && ready {
                let map = &self.map;
                Self::paint_map(f, *rect, |i, j| map.get(i, j), lo, hi);
            } else if m == 1 && flows_ready {
                let cells = &self.flows.1;
                Self::paint_map(f, *rect, |i, j| cells.get(i * MAP_N + j).copied(), lo, hi);
            }
            // the start, ringed
            let p = Plot::new(*rect, [-W, W], [-W, W]);
            let at = p.at(s.start[0], s.start[1]);
            let ring: Vec<(Vec2, f32)> = (0..=16).map(|k| (at + Vec2::from_angle(k as f32 * TAU / 16.0) * 6.0, if plot::within(at, *rect, 0.0) { 1.0 } else { 0.0 })).collect();
            seen_line(f, GUIDES, false, &ring, 1.8, DESCENT);
            plot::line_of(f, AXES, rect.0, Vec2::new(rect.1.x, rect.0.y), 1.0, pal::DIM.a(0.5));
            plot::line_of(f, AXES, Vec2::new(rect.0.x, rect.1.y), rect.1, 1.0, pal::DIM.a(0.5));
            plot::line_of(f, AXES, rect.0, Vec2::new(rect.0.x, rect.1.y), 1.0, pal::DIM.a(0.5));
            plot::line_of(f, AXES, Vec2::new(rect.1.x, rect.0.y), rect.1, 1.0, pal::DIM.a(0.5));
        }
        // the key and the words under the maps
        // (across the lens, under the lower map)
        let (min, right) = (lay.lens.0, lay.lens.1.x);
        let mut y = maps[1].1 .1.y + 8.0;
        let width = right - min.x;
        // the scale of sharpness, with 2/η on it
        let bar = (Vec2::new(min.x, y), Vec2::new(min.x + (0.4 * width).min(220.0), y + 8.0));
        let n = 24;
        for k in 0..n {
            let t0 = k as f32 / n as f32;
            let x0 = bar.0.x + (bar.1.x - bar.0.x) * t0;
            let x1 = bar.0.x + (bar.1.x - bar.0.x) * (k + 1) as f32 / n as f32;
            let sv = lo + (hi - lo) * (t0 as f64 + 0.5 / n as f64).powi(2);
            plot::fill(f, (Vec2::new(x0, bar.0.y), Vec2::new(x1, bar.1.y)), sharp_color(sv, lo, hi));
        }
        let limit = 2.0 / s.eta;
        let at_limit = bar.0.x + (bar.1.x - bar.0.x) * sharp_share(limit, lo, hi);
        let seen = if limit > lo && limit < hi { 1.0 } else { 0.0 };
        plot::line_of(f, MARKS, Vec2::new(at_limit, bar.0.y - 3.0), Vec2::new(at_limit, bar.1.y + 3.0), 2.0, ink(parts.limit, LIMIT.a(seen)));
        if !parts.words {
            return;
        }
        let small = lay.small;
        let scale = if lay.narrow {
            format!(r"$S$ where it lands: ${}$ to ${}$", short(lo, 2), short(hi, 1))
        } else {
            format!(r"$S$ where it lands: ${}$ (dark) to ${}$; yellow: $2/\eta$", short(lo, 2), short(hi, 1))
        };
        f.text_px(Vec2::new(bar.1.x + 8.0, bar.0.y - 3.0), scale, small, pal::DIM, Align2::LEFT_TOP);
        y += 16.0;
        let key = if lay.narrow {
            "white: saddle   yellow: hops   grey: moving   red: thrown off"
        } else {
            "white: the saddle    yellow: hops for ever    grey: still moving    red: thrown off    white lines: neighbours end on different branches"
        };
        y += wrapped_px(f, Vec2::new(min.x, y), width, key, small, pal::DIM) + 4.0;
        let narrow = lay.narrow;
        let flow_end = Some(match self.run.flow_end_sharpness() {
            Some(sharpness) => End::Floor { branch: branch(s.a, self.run.flow_end), sharpness },
            None => End::Saddle,
        });
        let own = if ready || flows_ready {
            let p = s.pair();
            let (desc, flow) = (end_words("descent", Some(end_of(&p, self.run.fate)), narrow), end_words("the flow", flow_end, narrow));
            if narrow {
                format!("the ringed start: {desc}, {flow}")
            } else {
                format!("from the start (ringed): {desc}; {flow}")
            }
        } else {
            "working out where every start ends ...".to_string()
        };
        let own = match self.hover {
            Some((m, w)) => {
                let (who, e) = if m == 0 {
                    ("descent", (self.map.key == [s.a, s.c, s.eta]).then(|| self.cell_end(w)).flatten())
                } else {
                    ("the flow", self.flows.1.get(Self::cell_index(w)).copied())
                };
                format!(r"from ${}$: {}", point(w), end_words(who, e, narrow))
            }
            None => own,
        };
        wrapped_px(f, Vec2::new(min.x, y), width, &own, small, pal::TEXT.a(0.85));
    }

    fn cell_index(w: [f64; 2]) -> usize {
        let side = 2.0 * W / MAP_N as f64;
        let cell = |v: f64| ((v + W) / side).floor().max(0.0).min(MAP_N as f64 - 1.0) as usize;
        cell(w[1]) * MAP_N + cell(w[0])
    }

    fn cell_end(&self, w: [f64; 2]) -> Option<End> {
        self.map.cells.get(Self::cell_index(w)).copied()
    }

    fn lens_time(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let Some(&(title, rect)) = charts.first() else { return };
        let top = self.look.ranges.get(R_HALF) as f64;
        let p = Plot::new(rect, [SIZE_LO, SIZE_HI], [0.0, top]);
        let parts = self.parts;
        if parts.words {
            f.text_px(title, r"when the product is half-way, at $a/2$, against the size of the start $|w|$", lay.text, pal::TEXT, Align2::LEFT_TOP);
        }
        if p.tiny() {
            return;
        }
        if parts.axes {
            self.look.axes[4].log_x(f, &p, p.x, r"$|w|$, the start's size, in its direction", lay.small);
            let top_goal = self.axes_goal()[R_HALF] as f64;
            self.look.axes[5].y(f, &p, [0.0, top_goal], "", lay.small);
        }
        let s = self.set;
        let ready = !self.waiting && self.sizes.fits(&s);
        let n = if ready { self.sizes.flow.len() } else { 0 };
        // the flow's, a line where it is defined
        let flow: Vec<(Vec2, f32)> = (0..SIZES)
            .map(|i| match self.sizes.flow.get(i).copied().flatten().filter(|_| i < n) {
                Some(t) => (p.at(size_at(i).log10(), t), 1.0),
                None => (Vec2::NAN, 0.0),
            })
            .collect();
        let flow: Vec<(Vec2, f32)> = flow
            .into_iter()
            .map(|(q, seen)| match (q.is_finite(), plot::within(q, p.rect, 0.5)) {
                (true, true) => (q, seen),
                (true, false) => (q.max(p.rect.0).min(p.rect.1), 0.0),
                // (a gap: no half-way time there)
                _ => (Vec2::NAN, 0.0),
            })
            .collect();
        if parts.flow {
            dashed_even(f, FLOW_K, &flow, 500, 1.6, FLOW);
        }
        // descent's, dots
        let mut line = Vec::with_capacity(SIZES);
        for i in 0..SIZES {
            let at = self.sizes.desc.get(i).copied().flatten().filter(|_| i < n).map_or(Vec2::NAN, |t| p.at(size_at(i).log10(), t));
            dot_in(f, D_SIZES, at, p.rect, 5.0, ink(parts.descent, DESCENT));
            line.push((if at.is_finite() { at.max(p.rect.0).min(p.rect.1) } else { at }, if at.is_finite() && plot::within(at, p.rect, 0.5) { 0.6 } else { 0.0 }));
        }
        if parts.descent {
            seen_line(f, DESC_CHART, false, &line, 1.2, DESCENT);
        }
        // this start's own, on both
        let r = s.start[0].hypot(s.start[1]);
        let own = |t: Option<f64>| t.filter(|_| !self.waiting).map_or(Vec2::NAN, |t| p.at(r.max(1e-300).log10(), t));
        dot_in(f, D_SIZES, own(self.run.half_flow), p.rect, 8.0, ink(parts.flow, FLOW));
        dot_in(f, D_SIZES, own(self.run.half_desc.map(|k| k as f64 * s.eta)), p.rect, 8.0, ink(parts.descent, DESCENT));
        // the law for a balanced start, ln(a/p₀ − 1)/(2ca), where p₀ = |w|² w₁w₂/|w|²
        let d = direction(s.start);
        let law: Vec<([f64; 2], f32)> = (0..=120)
            .map(|i| {
                let x = SIZE_LO + (SIZE_HI - SIZE_LO) * i as f64 / 120.0;
                let p0 = 10f64.powf(2.0 * x) * d[0] * d[1];
                let t = (s.a / p0 - 1.0).ln() / (2.0 * s.c * s.a);
                ([x, t], 1.0)
            })
            .collect();
        let law = pressed(&p, law.into_iter().map(|(w, seen)| (w, if w[1].is_finite() { seen } else { 0.0 })));
        dashed_even(f, GUIDES, &law, 400, 1.0, TARGET.a(if self.waiting { 0.0 } else { 0.55 }));
        // the start itself
        let x = p.px_x(r.max(1e-300).log10());
        let seen = if !self.waiting && x >= p.rect.0.x && x <= p.rect.1.x { 0.5 } else { 0.0 };
        plot::line_of(f, MARKS, Vec2::new(x.max(p.rect.0.x).min(p.rect.1.x), p.rect.0.y), Vec2::new(x.max(p.rect.0.x).min(p.rect.1.x), p.rect.1.y), 1.0, DESCENT.a(seen));
        let mut labels = Vec::new();
        if parts.words {
            labels.push(Label::new(Vec2::new(x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, "this start", DESCENT).or(Vec2::new(x - 6.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP).key("this"));
            labels.push(Label::new(p.at(SIZE_LO + 0.3, 0.0) + Vec2::new(0.0, -6.0), Align2::LEFT_BOTTOM, r"$\ln(a/p_0 - 1)/(2ca)$, exact where $w_1 = w_2$", TARGET.a(0.8)).key("law"));
        }
        let moving = self.look.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
        self.look.labels_moving |= moving;
    }
}

// ----- the panel ---------------------------------------------------------------------------------

impl Prod1 {
    fn panel(&mut self, ui: &mut egui::Ui) {
        // (The controls come first, then what to try, then what the scene measures, and the
        // reading matter is at the foot: this is a bench to explore with, and its controls
        // should be at hand without scrolling past paragraphs.)
        ui::section(ui, "The problem");
        let mut s = self.set;
        let mut a = s.a as f32;
        if ui::slider(ui, "the slope $a$", &mut a, -A_MAX as f32..=A_MAX as f32) {
            s.a = a as f64;
        }
        let mut c = s.c as f32;
        if ui::slider_log(ui, "$c$, the mean of $x^2$", &mut c, C_LO as f32..=C_HI as f32) {
            s.c = c as f64;
        }
        ui::section(ui, "The start and the step");
        let mut moved = false;
        ui.horizontal(|ui| {
            for (k, name) in [r"start $w_1$", "$w_2$"].into_iter().enumerate() {
                ui.label(ui::label_text(ui, name, 12.5, Some(pal::DIM), false));
                moved |= ui.add(egui::DragValue::new(&mut s.start[k]).speed(0.01).max_decimals(4).range(-W..=W)).changed();
            }
        });
        let mut eta = s.eta as f32;
        if ui::slider_log(ui, r"step $\eta$", &mut eta, ETA_LO as f32..=ETA_HI as f32) {
            s.eta = eta as f64;
        }
        let _ = moved;
        if s != self.set {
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

        ui::section(ui, "The lens");
        let mut lens = self.lens.index();
        let names: Vec<&str> = Lens::ALL.iter().map(|l| l.word()).collect();
        if ui::choice(ui, &names, &mut lens) {
            self.lens = Lens::ALL[lens];
            self.parts.charts = true;
        }

        // what the picture draws, a switch for each kind of thing on it
        if bench::fold(ui, "On the picture", false, &self.parts.note()) {
            let mut p = self.parts;
            bench::fade(ui, &mut p.levels_on, &mut p.levels, OPT_LEVELS);
            bench::option(ui, &mut p.floor, OPT_FLOOR);
            bench::option(ui, &mut p.limit, OPT_LIMIT);
            bench::option(ui, &mut p.kept, OPT_KEPT);
            bench::option(ui, &mut p.saddle, OPT_SADDLE);
            bench::option(ui, &mut p.descent, OPT_DESCENT);
            bench::option(ui, &mut p.flow, OPT_FLOW);
            bench::option(ui, &mut p.target, OPT_TARGET);
            bench::option(ui, &mut p.axes, OPT_AXES);
            bench::option(ui, &mut p.words, OPT_WORDS);
            bench::option(ui, &mut p.data, OPT_DATA);
            bench::option(ui, &mut p.charts, OPT_CHARTS);
            match ui::buttons(ui, &["everything", "a bare picture"]) {
                Some(0) => p = Parts::FULL,
                Some(1) => p = Parts::BARE,
                _ => {}
            }
            self.parts = p;
        }

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "Numbers");
        let run = &self.run;
        let s = &self.set;
        ui::readout_colored(ui, r"$2/\eta$", short(2.0 / s.eta, 3), LIMIT);
        ui::readout_colored(ui, r"the flattest floor, $2c|a|$", short(2.0 * s.c * s.a.abs(), 3), CURVATURE);
        ui::readout(ui, "start", format!("${}$", tuple(&[s.start[0], s.start[1]], 3)));
        ui::readout(ui, "its product", format!("${}$", n3(s.start[0] * s.start[1])));
        ui::readout_colored(ui, "its imbalance", format!("${}$", n3(imbalance2(s.start))), KEPT);
        match run.flow_end_sharpness() {
            Some(sh) => {
                ui::readout_colored(ui, "the flow ends at", format!("${}$", point(run.flow_end)), FLOW);
                ui::readout_colored(ui, "$S$ there", num(sh, 2), FLOW);
            }
            None => ui::readout_colored(ui, "the flow ends at", "the saddle", FLOW),
        }
        let steps = |k: usize| format!("{} steps", num_count(k));
        let (label, what, at) = match run.fate {
            Fate::Settles { at, steps: k } => ("descent settles after", steps(k), Some(at)),
            Fate::Saddle { steps: k } => ("descent rests at the saddle after", steps(k), None),
            Fate::Hops { .. } => ("descent", "hops for ever".to_string(), None),
            Fate::Wanders { .. } => ("descent is still moving after", steps(MOST), None),
            Fate::Escapes { steps: k } => ("descent is thrown off after", steps(k), None),
        };
        ui::readout_colored(ui, label, what, DESCENT);
        if let Some(at) = at {
            ui::readout_colored(ui, "at", format!("${}$", point(at)), DESCENT);
            ui::readout_colored(ui, "$S$ there", num(run.pair().floor_sharpness(imbalance2(at)), 2), DESCENT);
            ui::readout_colored(ui, "its imbalance there", format!("${}$", n3(imbalance2(at))), KEPT);
        }
        let half = |t: Option<f64>| t.map_or("never".to_string(), |t| format!("$t = {}$", num(t, 2)));
        ui::readout_colored(ui, "half-way, the flow", half(run.half_flow), FLOW);
        ui::readout_colored(ui, "half-way, descent", half(run.half_desc.map(|k| k as f64 * s.eta)), DESCENT);
        if let Some((k, gap)) = run.gap() {
            ui::readout(ui, "apart then", format!("${}$ (at step {})", n3(gap), num_count(k)));
        }

        ui::section(ui, "What this is");
        ui::note(
            ui,
            r"The smallest network there is: an input $x$ multiplied by a weight $w_2$ and then by a weight $w_1$, so that $y = w_1 w_2 x$ ($w_2$ acts first: many texts number the layers the other way). Fitted by least squares to points scattered about a line through the origin, half the mean squared error depends on the weights only through their product:",
        );
        ui::equation(ui, r"L(w_1, w_2) = \tfrac12 c\,(w_1 w_2 - a)^2 + \text{what the weights cannot change}");
        ui::note(
            ui,
            r"$a$ is the slope of the line that fits best and $c$ the mean of $x^2$. Every point of the curve $w_1 w_2 = a$ (the floor) fits best; the origin is a saddle (for $a \ne 0$). Gradient descent takes steps $w \to w - \eta \nabla L$; gradient flow is the path those steps trace as $\eta$ shrinks to nothing. Both start from the same point, and step $k$ of descent is at time $t = k\eta$. The flow keeps the imbalance $w_1^2 - w_2^2$ fixed; a step multiplies it by $1 - \eta^2 c^2 r^2$, where $r = w_1 w_2 - a$.",
        );

        ui::section(ui, "The controls");
        ui::term(ui, "The slope $a$ and $c$:", r"set them with the sliders, or drag the green dot on the slope and the grey one on the $x$ axis, at $\sqrt c$. $c$ multiplies every rate and every curvature: doubling it does to descent what doubling $\eta$ does, and makes the flow do everything in half the time.");
        ui::term(ui, "The start and the step:", r"type the start's two weights, drag the cyan dot in the plane, or press a start on a map. The step $\eta$ can also be set by dragging the yellow dot of $2/\eta$ on the sharpness chart.");
        ui::term(
            ui,
            "On the picture:",
            "a switch for each kind of thing drawn, and beside the level lines a slider that makes them fainter. The button \"a bare picture\" leaves the two runs' paths, their points now and the cyan dot of the start, and puts away the picture of the data and the charts, with their dots; \"everything\" brings the rest back. A thing to try leaves the switches as they are, but for turning on what its words point at (the chart, the yellow stretch, the purple dot); a click on a lens's tab over the picture brings the charts back.",
        );

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (DESCENT, "cyan: gradient descent, its path with a dot at each step, and its point now (drag the start)"),
                (FLOW, "white, dashed: gradient flow from the same start, and its point now"),
                (TARGET, r"green: the slope $a$, in the data and on the charts"),
                (CURVATURE, r"orange: the floor $w_1 w_2 = a$, brighter where it is sharper; on the maps, how sharp the floor is where a run ends"),
                (LIMIT, r"yellow: the stretch of floor where descent can rest, $S \le 2/\eta$, and the level $2/\eta$"),
                (KEPT, r"purple, dashed: the curve $w_1^2 - w_2^2 = \text{its value at the start}$, which the flow never leaves; faint: descent's, where it is now"),
                (OUTER, r"blue: $w_1$"),
                (INNER, r"pink: $w_2$"),
                (pal::DIM, r"grey: level lines of the loss; the arrows at the saddle point along the direction that leads away from it and the one that leads in"),
            ],
        );

        ui::section(ui, "Words");
        ui::term(ui, "Gradient descent:", r"steps $w \to w - \eta \nabla L$, with $\nabla L = c\,r\,(w_2, w_1)$ and $r = w_1 w_2 - a$.");
        ui::term(ui, "Gradient flow:", r"the path of $\dot w = -\nabla L$: descent with steps of length 0, worked out here in closed form. It comes ever closer to where it ends without arriving: its end is a limit.");
        ui::term(ui, "The floor:", r"the minima, the curve $w_1 w_2 = a$, two branches (for $a = 0$, the two axes).");
        ui::term(ui, "Saddle:", r"the origin, when $a \ne 0$: the gradient is 0 there, and the loss curves up one way and down the other, with curvatures $\pm c|a|$.");
        ui::term(ui, "Imbalance:", r"$w_1^2 - w_2^2$. The flow keeps it; a step multiplies it by $1 - \eta^2 c^2 r^2$, which is below 0 where $|\eta c r| > 1$: the imbalance then changes sign, and descent jumps across one of the lines $w_1 = \pm w_2$ (across $w_1 = -w_2$ where $\eta c r > 1$, across $w_1 = w_2$ where $\eta c r < -1$; the factor chart dips below 0, the imbalance chart crosses it).");
        ui::term(ui, "Sharpness $S$:", r"the largest second derivative of the loss. On the floor $S = c(w_1^2 + w_2^2) = c\sqrt{(w_1^2 - w_2^2)^2 + 4a^2}$: least, $2c|a|$, where $|w_1| = |w_2|$.");
        ui::term(ui, "Half-way:", r"the moment the product $w_1 w_2$ reaches $a/2$.");
        ui::term(ui, "Settles:", r"comes to rest: its steps shrink below $10^{-12}(1 + |w|)$. Near a point of the floor of sharpness $S$, each step multiplies the distance across the floor by about $1 - \eta S$, so descent can rest only where $\eta S \le 2$.");
        ui::term(ui, "Hops, thrown off:", "ends going back and forth between two points for ever; or its weights grow without bound.");

        ui::see_also(
            ui,
            &[
                ("eostoy", "what a step too long for the floor does there"),
                ("stepsize", r"on a bowl, why $\eta S$ must stay under 2"),
                ("prod2", "the same story for two maps of the plane"),
                ("landscape", "loss landscapes"),
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene as experiment `k`'s button leaves it, run at 60 frames a second until it
    /// has come to rest.
    fn run(k: usize) -> Prod1 {
        let mut scene = Prod1::new();
        for _ in 0..30 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
        }
        scene.set_up(k);
        for _ in 0..60 * 60 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
            if scene.at_rest() {
                break;
            }
        }
        assert!(scene.at_rest(), "experiment {k} has not come to rest");
        let t = &TRIALS[k];
        assert!(scene.set == t.set.kept() && scene.lens == t.lens && scene.film.ended());
        scene
    }

    fn settles(f: Fate) -> Option<([f64; 2], usize)> {
        match f {
            Fate::Settles { at, steps } => Some((at, steps)),
            _ => None,
        }
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn a_small_balanced_start_does_what_its_caption_says() {
        let s = run(0);
        let r = &s.run;
        let p = r.pair();
        // the loss stays above 0.4 until t = 1.23
        let t = p.time_to(SMALL, 1.0 - 0.8f64.sqrt()).unwrap_or(0.0);
        assert_eq!(num(t, 2), "1.23");
        assert!(r.flow.iter().enumerate().all(|(j, w)| (j as f64 * r.horizon / FLOW_N as f64) > t || p.loss(*w) >= 0.4 - 1e-12));
        // the logistic curve, half-way at ln(a/p₀ − 1)/(2ca) = 2.30
        for (j, w) in r.flow.iter().enumerate() {
            let t = j as f64 * r.horizon / FLOW_N as f64;
            assert!(close(w[0] * w[1], 1.0 / (1.0 + 99.0 * (-2.0 * t).exp()), 1e-9));
        }
        let half = r.half_flow.unwrap_or(0.0);
        assert!(close(half, 99f64.ln() / 2.0, 1e-9) && num(half, 2) == "2.30");
        // descent at step 24; near the saddle each step multiplies w₁ + w₂ by about 1.1
        assert_eq!(r.half_desc, Some(24));
        let u = |w: [f64; 2]| w[0] + w[1];
        assert!(close(u(r.at(1)) / u(r.at(0)), 1.099, 1e-9) && num(0.1f64.exp(), 3) == "1.105");
        // apart in proportion to η
        let gaps: Vec<f64> = [0.1, 0.05, 0.025].iter().map(|e| Run::new(setting(1.0, 1.0, *e, SMALL[0], SMALL[1])).gap().map_or(0.0, |g| g.1)).collect();
        assert_eq!([num(gaps[0], 3), num(gaps[1], 3), num(gaps[2], 4)], ["0.033", "0.016", "0.0080"]);
        assert!(gaps.windows(2).all(|g| close(g[0] / g[1], 2.0, 0.1)), "{gaps:?}");
        // both on the line w₁ = w₂, ending at (1, 1), S = 2
        assert!(r.z.iter().all(|w| w[0] == w[1]) && r.flow.iter().all(|w| close(w[0], w[1], 1e-12)));
        let (at, _) = settles(r.fate).expect("settles");
        assert!(close(at[0], 1.0, 1e-9) && close(at[1], 1.0, 1e-9) && r.flow_end == [1.0, 1.0]);
        assert_eq!((num(r.end_sharpness().unwrap_or(0.0), 2), num(r.flow_end_sharpness().unwrap_or(0.0), 2)), ("2.00".into(), "2.00".into()));
    }

    #[test]
    fn a_thousand_times_smaller_does_what_its_caption_says() {
        let s = run(1);
        let r = &s.run;
        assert!(close(TINY[0] * TINY[1], 1e-5, 1e-18) && close(SMALL[0] * SMALL[1], 1e-2, 1e-15));
        let small = Run::new(TRIALS[0].set);
        let (t0, t1) = (small.half_flow.unwrap_or(0.0), r.half_flow.unwrap_or(0.0));
        assert_eq!([num(t1, 2), num(t1 - t0, 2), num(1000f64.ln() / 2.0, 2)], ["5.76", "3.46", "3.45"]);
        assert_eq!((r.half_desc, small.half_desc), (Some(60), Some(24)));
        // the chart: 2.30 later for each tenfold smaller start from 10⁻⁴ to 0.1 (index 32
        // is 0.1), on the law; descent's 2.4 later
        assert!(s.sizes.fits(&s.set) && s.sizes.done());
        assert!(close(size_at(32), 0.1, 1e-12));
        let (f0, f32_) = (s.sizes.flow[0].unwrap_or(0.0), s.sizes.flow[32].unwrap_or(0.0));
        let (d0, d32) = (s.sizes.desc[0].unwrap_or(0.0), s.sizes.desc[32].unwrap_or(0.0));
        assert_eq!([num((f0 - f32_) / 3.0, 2), num((d0 - d32) / 3.0, 1), num(100f64.ln() / 2.0, 2)], ["2.30", "2.4", "2.30"]);
        for i in 0..=32 {
            let p0 = size_at(i).powi(2) * 0.5;
            let law = (1.0 / p0 - 1.0).ln() / 2.0;
            assert!(close(s.sizes.flow[i].unwrap_or(0.0), law, 1e-6), "{i}");
            assert!(s.sizes.desc[i].unwrap_or(0.0) > s.sizes.flow[i].unwrap_or(0.0));
        }
        assert_eq!(num(1.1f64.ln() / 0.1, 2), "0.95");
    }

    #[test]
    fn a_lopsided_start_does_what_its_caption_says() {
        let s = run(2);
        let r = &s.run;
        let p = r.pair();
        assert!(close(LOPSIDED[0] * LOPSIDED[1], 0.01, 1e-15));
        let half = r.half_flow.unwrap_or(0.0);
        assert_eq!([num(half, 3), num(1.98f64.ln() / 6.25, 3)], ["0.109", "0.109"]);
        // w₁ hardly moves; the end, far out along the arm
        assert!(r.flow.iter().all(|w| w[0] >= 2.5 && w[0] <= r.flow_end[0] + 1e-12));
        assert_eq!(point(r.flow_end), point([2.53, 0.40]));
        assert_eq!(num(r.flow_end_sharpness().unwrap_or(0.0), 2), "6.56");
        // the table: the more lopsided, the sooner and the sharper
        let mut table = Vec::new();
        for d in [0.0, 0.1, 1.0, imbalance2(LOPSIDED)] {
            let w1 = ((d + (d * d + 4e-4f64).sqrt()) / 2.0).sqrt();
            let w = [w1, 0.01 / w1];
            assert!(close(w[0] * w[1], 0.01, 1e-15) && close(imbalance2(w), d, 1e-12));
            table.push((num(p.time_to(w, 0.5).unwrap_or(0.0), if d > 2.0 { 3 } else { 2 }), num(p.floor_sharpness(d), 2)));
        }
        let want = [("2.30", "2.00"), ("1.72", "2.00"), ("0.59", "2.24"), ("0.109", "6.56")];
        assert!(table.iter().zip(want).all(|(t, w)| t.0 == w.0 && t.1 == w.1), "{table:?}");
        assert_eq!(num(r.end_sharpness().unwrap_or(0.0), 2), "6.53");
    }

    #[test]
    fn the_line_into_the_saddle_does_what_its_caption_says() {
        let s = run(3);
        let r = &s.run;
        let p = r.pair();
        // on the line: into the saddle, both
        assert_eq!(p.fate([0.8, -0.8], 0.1, MOST), Fate::Saddle { steps: 239 });
        assert_eq!(p.flow_end([0.8, -0.8]), [0.0, 0.0]);
        assert!(close(p.loss(p.flow([0.8, -0.8], 50.0)), 0.5, 1e-9) && p.loss([0.8, -0.8]) > 0.5);
        // a hair off: product 0 at t = 2.29, √|δ| = 0.13 from the saddle, the nearest
        let start = s.set.start;
        let d = imbalance2(start);
        assert_eq!([num(p.time_to(start, 0.0).unwrap_or(0.0), 2), num(d.abs().sqrt(), 2)], ["2.29", "0.13"]);
        let nearest = r.flow.iter().map(|w| w[0].hypot(w[1])).fold(f64::INFINITY, f64::min);
        assert!(nearest >= d.abs().sqrt() - 1e-12 && nearest < d.abs().sqrt() * 1.01, "{nearest}");
        assert_eq!([num(r.half_flow.unwrap_or(0.0), 2), num(r.half_desc.unwrap_or(0) as f64 * 0.1, 2)], ["5.05", "5.30"]);
        assert_eq!(point(r.flow_end), point([1.0, 1.0]));
        assert_eq!(point(p.flow_end([0.79, -0.8])), point([-1.0, -1.0]));
    }

    #[test]
    fn a_longer_step_does_what_its_caption_says() {
        let s = run(4);
        let r = &s.run;
        let p = r.pair();
        assert_eq!([short(2.0 / s.set.eta, 2), num(r.flow_end_sharpness().unwrap_or(0.0), 2)], ["6.67", "6.56"]);
        let (at, _) = settles(r.fate).expect("settles");
        assert_eq!((point(at), num(r.end_sharpness().unwrap_or(0.0), 2)), (point([2.25, 0.45]), "5.25".to_string()));
        assert_eq!(num(p.residual(r.at(0)), 2), "−0.99");
        let factors: Vec<String> = (0..4).map(|k| num(r.factor(k), 2)).collect();
        assert_eq!(factors, ["0.91", "0.93", "0.95", "0.98"]);
        assert!((0..r.steps()).all(|k| r.factor(k) > 0.0 && r.factor(k) <= 1.0));
        assert_eq!([num(imbalance2(r.at(0)), 2), num(imbalance2(at), 2)], ["6.25", "4.85"]);
        // the residual swings across 0 as it shrinks
        assert!((0..6).all(|k| p.residual(r.at(k)) * p.residual(r.at(k + 1)) < 0.0 && p.residual(r.at(k + 1)).abs() < p.residual(r.at(k)).abs()));
        let ends: Vec<String> = [0.05, 0.1, 0.2, 0.3].iter().map(|e| num(Run::new(setting(1.0, 1.0, *e, LOPSIDED[0], LOPSIDED[1])).end_sharpness().unwrap_or(0.0), 2)).collect();
        assert_eq!(ends, ["6.53", "6.49", "6.31", "5.25"]);
    }

    #[test]
    fn too_long_for_where_the_flow_lands_does_what_its_caption_says() {
        let s = run(5);
        let r = &s.run;
        let prod = |k: usize| r.at(k)[0] * r.at(k)[1];
        assert!(2.0 / s.set.eta == 5.0 && num(r.flow_end_sharpness().unwrap_or(0.0), 2) == "6.56");
        assert_eq!([num(prod(0), 2), num(prod(1), 2), num(prod(2), 2)], ["0.01", "2.49", "−0.94"]);
        // three bounces across the floor, the imbalance falling to 1.35
        assert!(prod(1) > 1.0 && prod(2) < 0.0 && prod(3) > 1.0 && prod(4) < 1.0);
        assert_eq!([num(imbalance2(r.at(0)), 2), num(imbalance2(r.at(3)), 2)], ["6.25", "1.35"]);
        let (at, steps) = settles(r.fate).expect("settles");
        assert_eq!((point(at), steps, num(r.end_sharpness().unwrap_or(0.0), 2)), (point([1.35, 0.74]), 13, "2.38".to_string()));
        let p = r.pair();
        match p.fate(LOPSIDED, 0.5, MOST) {
            Fate::Settles { at, .. } => assert_eq!(point(at), point([-1.04, -0.96])),
            other => panic!("{other:?}"),
        }
        for k in 0..30 {
            let eta = 0.6 + 0.05 * k as f64;
            assert!(matches!(p.fate(LOPSIDED, eta, MOST), Fate::Escapes { .. }), "{eta}");
        }
    }

    #[test]
    fn where_every_start_ends_does_what_its_caption_says() {
        let s = run(6);
        assert!(s.map.done() && s.map.key == [1.0, 1.0, 0.4] && s.flows.0 == [1.0, 1.0]);
        let count = |map: &Map, flows: &[End]| {
            let (mut floor, mut flatter, mut other, mut escapes, mut saddle, mut brightest, mut most_off) = (0, 0, 0, 0, 0, 0.0f64, 0.0f64);
            let (mut sharper, mut level) = (0, 0);
            for (k, (c, fl)) in map.cells.iter().zip(flows).enumerate() {
                match (*c, *fl) {
                    (End::Floor { branch, sharpness }, End::Floor { branch: b, sharpness: sf }) => {
                        floor += 1;
                        flatter += (sharpness < sf) as usize;
                        sharper += (sharpness > sf) as usize;
                        if sharpness == sf {
                            // (as flat as the flow only on w₁ = w₂, where both keep an imbalance of 0)
                            let w = cell_start(k / MAP_N, k % MAP_N);
                            assert_eq!(w[0], w[1]);
                            level += 1;
                        }
                        other += (branch != b) as usize;
                        brightest = brightest.max(sharpness);
                        most_off = most_off.max(sf - sharpness);
                    }
                    (End::Floor { sharpness, .. }, _) => {
                        floor += 1;
                        brightest = brightest.max(sharpness);
                    }
                    (End::Escapes, _) => escapes += 1,
                    (End::Saddle, _) => saddle += 1,
                    _ => {}
                }
            }
            (floor, flatter, other, escapes, saddle, brightest, most_off, sharper, level)
        };
        let (floor, flatter, other, escapes, saddle, brightest, _, sharper, level) = count(&s.map, &s.flows.1);
        assert_eq!((MAP_N * MAP_N, floor, flatter, other, escapes, saddle), (4096, 3368, 3204, 522, 686, 42));
        // (a step with |ηcr| > √2 on the way can make the imbalance grow: some land sharper)
        assert_eq!((level, sharper, flatter + level + sharper), (52, 112, floor));
        assert!(TRIALS[4].caption.contains("112 of the map's starts settle sharper") && TRIALS[6].caption.contains("52 (on $w_1 = w_2$) as flat and 112 sharper"));
        assert!(brightest < 5.0);
        // the flow's map: the white cells on w₁ = −w₂ end at the saddle, the rest on their side
        for (k, e) in s.flows.1.iter().enumerate() {
            let w = cell_start(k / MAP_N, k % MAP_N);
            match e {
                End::Saddle => assert_eq!(w[0], -w[1]),
                End::Floor { branch, .. } => assert!(w[0] + w[1] != 0.0 && *branch == if w[0] + w[1] > 0.0 { 1 } else { -1 }),
                _ => panic!("{k}"),
            }
        }
        // a short step: every start off w₁ = ±w₂ flatter, the same branch, within 0.74
        let mut short = Map::new(1.0, 1.0, 0.05);
        short.work(&crate::clock::Budget::new(1e9));
        let (floor, flatter, other, escapes, saddle, _, most_off, sharper, _) = count(&short, &s.flows.1);
        assert_eq!(sharper, 0);
        assert_eq!((floor, flatter, other, escapes, saddle), (4032, 3968, 0, 0, 64));
        assert_eq!(num(most_off, 2), "0.74");
        for (k, c) in short.cells.iter().enumerate() {
            let w = cell_start(k / MAP_N, k % MAP_N);
            if let (End::Floor { sharpness, .. }, End::Floor { sharpness: sf, .. }) = (c, s.flows.1[k]) {
                assert!(w[0].abs() == w[1].abs() || *sharpness < sf, "{w:?}");
            }
        }
    }

    #[test]
    fn a_start_on_the_wrong_side_does_what_its_caption_says() {
        let s = run(7);
        let r = &s.run;
        let p = r.pair();
        let start = s.set.start;
        assert!(close(start[0] * start[1], -0.3, 1e-15) && close(imbalance2(start), 0.11, 1e-15));
        assert_eq!(crossing(1.0, start).map(point), Some(point([0.33, 0.0])));
        assert_eq!([num(p.time_to(start, 0.0).unwrap_or(0.0), 2), num(r.half_flow.unwrap_or(0.0), 2)], ["1.09", "2.86"]);
        assert_eq!(point(r.flow_end), point([1.03, 0.97]));
        let mut rows = Vec::new();
        for d in [2.0, 0.5, 0.11, 0.01] {
            let w1 = ((d + (d * d + 0.36f64).sqrt()) / 2.0).sqrt();
            let w = [w1, -0.3 / w1];
            let c = crossing(1.0, w).unwrap_or([0.0; 2]);
            rows.push((num(c[0].hypot(c[1]), 2), num(p.time_to(w, 0.0).unwrap_or(0.0), 2)));
        }
        let want = [("1.41", "0.13"), ("0.71", "0.45"), ("0.33", "1.09"), ("0.10", "2.27")];
        assert!(rows.iter().zip(want).all(|(r, w)| r.0 == w.0 && r.1 == w.1), "{rows:?}");
        // each tenfold smaller imbalance adds ln(10)/2 = 1.15
        let mut last = None;
        for k in 2..=6 {
            let d = 10f64.powi(-k);
            let w1 = ((d + (d * d + 0.36f64).sqrt()) / 2.0).sqrt();
            let t = p.time_to([w1, -0.3 / w1], 0.0).unwrap_or(0.0);
            if let Some(before) = last {
                assert!(num(t - before, 2) == "1.15" && close(t - before, 10f64.ln() / 2.0, 0.005), "{k}: {}", t - before);
            }
            last = Some(t);
        }
    }

    /// A link leads back to the state it was made in, and one that says nothing, or
    /// nonsense, leaves things as they were (kept to the controls' ranges).
    #[test]
    fn a_link_leads_back_to_its_state() {
        let mut scene = Prod1::new();
        assert_eq!(scene.link(), None);
        scene.hand(setting(-0.7, 2.5, 0.37, 1.25, -0.125));
        scene.lens = Lens::Ends;
        let link = scene.link().expect("a link");
        let mut other = Prod1::new();
        other.open_link(&link);
        assert!(other.set == scene.set && other.lens == Lens::Ends, "{link}: {:?}", other.set);
        assert_eq!(other.link(), Some(link));
        for lens in Lens::ALL {
            scene.lens = lens;
            let mut again = Prod1::new();
            again.open_link(&scene.link().unwrap_or_default());
            assert_eq!(again.lens, lens);
        }
        let mut odd = Prod1::new();
        odd.open_link("a=nan&c=-3&eta=1e9&w=7,x&lens=nothing&zzz");
        assert!(odd.set == Setting { c: C_LO, eta: ETA_HI, ..TRIALS[OPENING].set }.kept() && odd.lens == TRIALS[OPENING].lens, "{:?}", odd.set);
    }

    /// c multiplies every rate and every curvature: descent with 2c is descent with 2η,
    /// step for step, and the flow with 2c gets in time t where the flow with c gets in 2t.
    #[test]
    fn doubling_c_is_doubling_the_step_and_halving_the_time() {
        for (a, w, eta) in [(1.0, [0.1, 0.1], 0.1), (1.0, LOPSIDED, 0.15), (-0.6, [0.4, 0.9], 0.2), (1.5, [0.6, -0.5], 0.05)] {
            let (one, two) = (Pair::new(a, 1.0), Pair::new(a, 2.0));
            let (mut x, mut y) = (w, w);
            for _ in 0..200 {
                x = two.step(x, eta);
                y = one.step(y, 2.0 * eta);
                assert!(close(x[0], y[0], 1e-12 * (1.0 + y[0].abs())) && close(x[1], y[1], 1e-12 * (1.0 + y[1].abs())), "{a} {w:?}");
            }
            for t in [0.1, 0.7, 2.0, 5.0] {
                let (f2, f1) = (two.flow(w, t), one.flow(w, 2.0 * t));
                assert!(close(f2[0], f1[0], 1e-9) && close(f2[1], f1[1], 1e-9));
            }
            assert!(close(two.sharpness(w), 2.0 * one.sharpness(w), 1e-12));
            if let (Some(h2), Some(h1)) = (two.time_to(w, 0.5 * a), one.time_to(w, 0.5 * a)) {
                assert!(close(h2, 0.5 * h1, 1e-9));
            }
        }
    }

    /// While |ηcr| < √2 at every step, every step's factor 1 − η²c²r² is in (−1, 1]: the
    /// imbalance never grows, and a run that settles on the floor lands no sharper than
    /// the flow from its start (flatter, unless the imbalance or every residual is 0).
    #[test]
    fn short_enough_steps_land_no_sharper_than_the_flow() {
        let mut rng = Rng::new(5);
        let mut seen = 0;
        for _ in 0..400 {
            let a = [1.0, 0.5, -1.2, 2.0][seen % 4];
            let c = [1.0, 0.4, 2.0][seen % 3];
            let w = [2.5 * rng.normal() as f64, 2.5 * rng.normal() as f64];
            let eta = 10f64.powf(-2.0 + 1.5 * (rng.normal() as f64).abs().min(1.0));
            let p = Pair::new(a, c);
            let mut x = w;
            let mut ok = true;
            for _ in 0..MOST {
                let r = p.residual(x);
                if (eta * c * r).abs() >= 2f64.sqrt() {
                    ok = false;
                    break;
                }
                let next = p.step(x, eta);
                assert!(imbalance2(next).abs() <= imbalance2(x).abs() + 1e-13 * (x[0] * x[0] + x[1] * x[1]));
                if (next[0] - x[0]).hypot(next[1] - x[1]) < 1e-13 {
                    break;
                }
                x = next;
            }
            if let (true, Fate::Settles { at, .. }) = (ok, p.fate(w, eta, MOST)) {
                seen += 1;
                assert!(p.floor_sharpness(imbalance2(at)) <= p.floor_sharpness(imbalance2(w)) * (1.0 + 1e-12), "{a} {c} {w:?} {eta}");
            }
        }
        assert!(seen > 200, "{seen}");
    }

    /// The data: the mean of x² is c, and the least-squares slope through the origin is
    /// a; half the mean squared error of the line of slope w₁w₂ is ½c(w₁w₂ − a)² and a
    /// part that does not depend on the weights.
    #[test]
    fn the_data_have_slope_a_and_mean_square_c() {
        let (xi, eps) = scatter();
        for (a, c) in [(1.0f64, 1.0f64), (-1.7, 0.3), (0.0, 3.5)] {
            let xs: Vec<f64> = xi.iter().map(|x| c.sqrt() * x).collect();
            let ys: Vec<f64> = xs.iter().zip(&eps).map(|(x, e)| a * x + e).collect();
            let n = POINTS as f64;
            let mean_sq = xs.iter().map(|x| x * x).sum::<f64>() / n;
            let slope = xs.iter().zip(&ys).map(|(x, y)| x * y).sum::<f64>() / xs.iter().map(|x| x * x).sum::<f64>();
            assert!(close(mean_sq, c, 1e-12) && close(slope, a, 1e-12));
            let rest = eps.iter().map(|e| e * e).sum::<f64>() / (2.0 * n);
            assert!(close(rest, 0.5 * SCATTER * SCATTER, 1e-12));
            for w in [[0.3, 0.2], [1.5, -0.4], [0.0, 2.0]] {
                let mse = xs.iter().zip(&ys).map(|(x, y)| (w[0] * w[1] * x - y).powi(2)).sum::<f64>() / (2.0 * n);
                assert!(close(mse, Pair::new(a, c).loss(w) + rest, 1e-12));
            }
        }
    }

    /// The curves drawn are what they are said to be: the floor and the level lines have
    /// their products, the curve through a start its imbalance, the ends of the stretch
    /// sharpness 2/η, and from the wrong side the product is 0 at the crossing, the
    /// nearest the flow comes to the saddle.
    #[test]
    fn the_curves_are_where_they_are_said_to_be() {
        for q in [1.0, -0.7, 2.0, 1e-3, 0.0] {
            for dir in 0..4 {
                let pts = quarter(q, dir, 50);
                assert!(pts.len() == 50 && pts.iter().all(|w| close(w[0] * w[1], q, 1e-12)));
                assert!(close(pts[0][0].abs(), q.abs().sqrt(), 1e-12) && close(pts[0][1].abs(), q.abs().sqrt(), 1e-12));
                assert!(pts.iter().any(|w| w[0].abs() > W || w[1].abs() > W));
            }
            // a quarter moves little as q passes through 0
            let (above, below) = (quarter(1e-6, 1, 50), quarter(-1e-6, 1, 50));
            assert!(above.iter().zip(&below).all(|(x, y)| (x[0] - y[0]).hypot(x[1] - y[1]) < 3e-3));
        }
        for w in [[0.3, 0.2], [2.5, 0.004], [-1.0, 0.5], [0.4, -0.4], [0.0, 0.0], [0.0, 1.0]] {
            let d = imbalance2(w);
            let pts = kept_curve(w, 60);
            assert!(pts.iter().all(|p| close(imbalance2(*p), d, 1e-9 * (1.0 + p[0] * p[0]))));
            // (through the start: some point of it is near)
            assert!(pts.windows(2).any(|s| {
                let (a, b) = (s[0], s[1]);
                let t = (((w[0] - a[0]) * (b[0] - a[0]) + (w[1] - a[1]) * (b[1] - a[1])) / ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).max(1e-300)).clamp(0.0, 1.0);
                (a[0] + t * (b[0] - a[0]) - w[0]).hypot(a[1] + t * (b[1] - a[1]) - w[1]) < 0.05
            }), "{w:?}");
        }
        for (a, c, eta) in [(1.0, 1.0, 0.3), (-0.5, 2.0, 0.1), (0.0, 1.0, 0.5), (1.0, 1.0, 1.2)] {
            let ends = stretch_ends(a, c, eta);
            let p = Pair::new(a, c);
            assert_eq!(ends.len(), if 2.0 / eta >= p.floor_sharpness(0.0) { 4 } else { 0 });
            for w in ends {
                assert!(close(w[0] * w[1], a, 1e-12) && close(p.sharpness(w), 2.0 / eta, 1e-9), "{a} {eta} {w:?}");
            }
        }
        let p = Pair::new(1.0, 1.0);
        for w in [[0.6, -0.5], [-0.2, 1.3], [1.5, -0.1], [-0.9, 0.3]] {
            let x = crossing(1.0, w).expect("wrong side");
            assert!(x[0] * x[1] == 0.0 && close(imbalance2(x), imbalance2(w), 1e-12));
            let t = p.time_to(w, 0.0).unwrap_or(f64::NAN);
            let at = p.flow(w, t);
            assert!(close(at[0], x[0], 1e-6) && close(at[1], x[1], 1e-6), "{w:?}: {at:?} {x:?}");
            let nearest = (0..2000).map(|k| p.flow(w, k as f64 * 0.005)).map(|q| q[0].hypot(q[1])).fold(f64::INFINITY, f64::min);
            assert!(nearest >= x[0].hypot(x[1]) - 1e-9);
        }
        assert!(crossing(1.0, [0.5, 0.5]).is_none() && crossing(1.0, [0.5, -0.5]).is_none() && crossing(-1.0, [0.5, -0.4]).is_none());
    }

    /// Whatever is asked, by buttons, links or hands, every number stays finite, the words
    /// say nothing that is not a number, nothing panics, and the scene comes to rest.
    #[test]
    fn degenerate_input_leaves_everything_finite_and_comes_to_rest() {
        let starts = [[0.0, 0.0], [0.0, 1.5], [1.5, 0.0], [1.0, 1.0], [0.8, -0.8], [3.0, 3.0], [-3.0, 0.01], [f64::NAN, 1.0], [1e30, -1e30]];
        for a in [0.0, 1.0, -2.0, f64::NAN] {
            for c in [C_LO, 1.0, C_HI] {
                for eta in [ETA_LO, 0.3, ETA_HI, f64::NAN, 1e9] {
                    for start in starts {
                        let set = Setting { a, c, eta, start };
                        let r = Run::new(set);
                        let k = r.set;
                        assert!(k.a.is_finite() && k.c > 0.0 && k.eta > 0.0 && k.start.iter().all(|v| v.is_finite() && v.abs() <= W));
                        assert!(r.horizon.is_finite() && r.horizon > 0.0 && r.z.iter().all(|w| w[0].is_finite() && w[1].is_finite()));
                        assert!(r.flow.iter().all(|w| w[0].is_finite() && w[1].is_finite()), "{set:?}");
                        assert!(r.ranges.iter().all(|v| v.is_finite()) && r.ranges[1] < r.ranges[2]);
                        for t in [0.0, 0.5 * r.horizon, r.horizon] {
                            let d = r.along(t / k.eta);
                            assert!(d[0].is_finite() && d[1].is_finite());
                        }
                        let words = [Prod1::fate_words(&r), Prod1::flow_words(&r)].join(" ");
                        assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
                    }
                }
            }
        }
        // the scene, through buttons and hands, with every lens
        let mut scene = Prod1::new();
        for (i, start) in starts.iter().enumerate() {
            scene.lens = Lens::ALL[i % 6];
            scene.hand(Setting { a: [0.0, 1.0, -2.0][i % 3], c: 1.0, eta: [0.05, 0.9, 2.0][i % 3], start: *start });
            for _ in 0..60 * 20 {
                scene.advance(1.0 / 60.0, 1.0 / 60.0);
                if scene.at_rest() {
                    break;
                }
            }
            assert!(scene.at_rest(), "{:?}", scene.set);
            assert!(scene.look.ranges.shown.iter().all(|v| v.is_finite()));
            assert!(scene.drawn.iter().flatten().all(|v| v.is_finite()));
            let words = scene.status();
            assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
            scene.set_up(i % TRIALS.len());
        }
        // a = 0: the floor is the two axes, and the flow from (2, 1) ends on the w₁ axis
        let r = Run::new(setting(0.0, 1.0, 0.1, 2.0, 1.0));
        assert!(close(r.flow_end[0], 3f64.sqrt(), 1e-12) && close(r.flow_end[1], 0.0, 1e-12) && r.half_flow.is_none());
        assert!((0..4).all(|dir| quarter(0.0, dir, 20).iter().all(|w| w[0] * w[1] == 0.0)));
    }

    /// A new setting from a button glides in: the start never jumps, and the film plays
    /// only once it has arrived; the two moving points never jump either.
    #[test]
    fn a_new_setting_glides_and_the_points_never_jump() {
        let mut scene = Prod1::new();
        for _ in 0..100 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
        }
        scene.set_up(2);
        let mut last = scene.shown().start;
        let mut dots = scene.drawn;
        let mut played = false;
        for _ in 0..600 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
            let now = scene.shown().start;
            assert!((now[0] - last[0]).hypot(now[1] - last[1]) < 0.4, "{now:?} after {last:?}");
            for i in 0..2 {
                let d = (scene.drawn[i][0] - dots[i][0]).hypot(scene.drawn[i][1] - dots[i][1]);
                assert!(d < 0.6, "point {i} jumped {d}");
            }
            if scene.film.at() > 0.0 && !played {
                assert!(!scene.waiting && close(scene.shown().start[0], scene.set.start[0], 1e-5) && close(scene.shown().start[1], scene.set.start[1], 1e-5));
                played = true;
            }
            (last, dots) = (now, scene.drawn);
        }
        assert!(played && scene.at_rest());
        // one step at a time
        scene.restart();
        scene.step_once();
        assert!(!scene.film.playing && close(scene.film.at(), scene.set.eta, 1e-9));
        scene.step_once();
        assert!(close(scene.film.at(), 2.0 * scene.set.eta, 1e-9));
    }

    /// The keys of the names on the plane, as the scene stands (in a desktop's window).
    fn plane_keys(scene: &Prod1) -> Vec<String> {
        let p = Prod1::plane_plot(&Layout::of(Vec2::new(1600.0, 1000.0), 0.0));
        scene.plane_labels(&p).iter().map(|l| format!("{l:?}").split("Tag(\"").nth(1).and_then(|k| k.split('"').next()).unwrap_or("").to_string()).collect()
    }

    /// "A bare picture" leaves the two runs' paths and switches off everything else that
    /// has a switch, "everything" brings it all back, and the names on the plane are
    /// drawn only with the words and with the thing each names (the axes' with the axes).
    #[test]
    fn a_bare_picture_leaves_the_paths_and_everything_brings_the_rest_back() {
        let mut bare = Parts::BARE;
        let on: String = bare.switches().into_iter().filter(|(_, on)| **on).map(|(letter, _)| letter).collect();
        assert_eq!((on.as_str(), Parts::BARE.off().as_str()), ("dg", "lfyksaxtpc"));
        let mut full = Parts::FULL;
        assert!(full.switches().into_iter().all(|(_, on)| *on) && full.levels == 1.0 && Parts::FULL.off().is_empty());
        let mut letters: Vec<char> = full.switches().into_iter().map(|(letter, _)| letter).collect();
        letters.sort();
        letters.dedup();
        assert_eq!(letters.len(), 12, "a letter for each switch");
        assert!(Prod1::new().parts == Parts::FULL);
        // the end of "too long for where the flow lands": every name but the crossing's
        let mut scene = run(5);
        let all = ["start", "saddle", "floor", "limit", "flow end", "descent end", "w1", "w2"];
        assert_eq!(plane_keys(&scene), all);
        scene.parts = Parts::BARE;
        assert!(plane_keys(&scene).is_empty());
        scene.parts = Parts::FULL;
        assert_eq!(plane_keys(&scene), all);
        // each switch takes its own names with it, and only those
        for (letter, gone) in [('f', vec!["floor"]), ('y', vec!["limit"]), ('s', vec!["saddle"]), ('g', vec!["flow end"]), ('d', vec!["descent end"]), ('x', vec!["w1", "w2"]), ('t', all[..6].to_vec())] {
            let mut parts = Parts::FULL;
            for (l, on) in parts.switches() {
                *on = l != letter;
            }
            scene.parts = parts;
            let keys = plane_keys(&scene);
            assert!(all.iter().all(|k| keys.contains(&k.to_string()) != gone.contains(k)), "{letter}: {keys:?}");
        }
        // from the wrong side, the crossing's name goes with the curves of what is kept
        let mut scene = run(7);
        assert!(plane_keys(&scene).contains(&"crossing".to_string()));
        scene.parts.kept = false;
        assert!(!plane_keys(&scene).contains(&"crossing".to_string()));
        // what the folded part of the panel says
        let mut one = Parts::FULL;
        one.floor = false;
        let faint = Parts { levels: 0.4, ..Parts::FULL };
        assert_eq!([Parts::FULL.note(), Parts::BARE.note(), one.note(), faint.note()], ["", "bare", "1 hidden", "fainter"]);
    }

    /// A link carries what is switched off (and how faint the level lines are), and leads
    /// back to it; with everything on it carries nothing more than it did, and a link
    /// that says nothing of the switches, as every older one, opens with everything on.
    #[test]
    fn a_link_carries_the_switches_and_an_old_one_opens_with_everything_on() {
        assert_eq!(Prod1::new().link(), None);
        let mut scene = Prod1::new();
        scene.parts.limit = false;
        scene.parts.words = false;
        let link = scene.link().expect("a link");
        assert_eq!(link, "a=1&c=1&eta=0.1&w=0.1,0.1&lens=product&off=yt");
        let mut other = Prod1::new();
        other.open_link(&link);
        assert!(other.parts == scene.parts && other.link() == Some(link));
        for parts in [Parts::BARE, Parts { levels: 0.4, ..Parts::FULL }, Parts { levels_on: false, levels: 0.25, charts: false, ..Parts::FULL }] {
            scene.hand(setting(-0.7, 2.5, 0.37, 1.25, -0.125));
            scene.parts = parts;
            let link = scene.link().expect("a link");
            let mut other = Prod1::new();
            other.open_link(&link);
            assert!(other.parts == parts && other.set == scene.set && other.link() == Some(link.clone()), "{link}");
        }
        // everything on: the link as it always was
        scene.parts = Parts::FULL;
        assert_eq!(scene.link().as_deref(), Some("a=-0.7&c=2.5&eta=0.37&w=1.25,-0.125&lens=product"));
        // an old link opens with everything on, whatever was switched off before
        let mut old = Prod1::new();
        old.parts = Parts::BARE;
        old.open_link("a=-0.7&c=2.5&eta=0.37&w=1.25,-0.125&lens=ends");
        assert!(old.parts == Parts::FULL && old.lens == Lens::Ends);
        // what cannot be read: as faint as the slider goes at most, and no switch it knows
        for (state, levels) in [("off=zz&levels=7", 1.0), ("levels=0.01", FAINTEST), ("levels=nan", 1.0), ("levels=x", 1.0)] {
            let mut odd = Prod1::new();
            odd.open_link(state);
            assert!(odd.parts == Parts { levels, ..Parts::FULL }, "{state}: {:?}", odd.parts);
        }
    }

    /// A thing to try leaves the switches as they are, but for turning on what its
    /// caption points at on the picture.
    #[test]
    fn the_things_to_try_turn_on_only_what_their_words_point_at() {
        let pointers = [(1, "The chart has"), (1, "(white)"), (1, "(cyan)"), (3, "the direction that leads away"), (5, "the yellow stretch"), (6, "(left)"), (6, "(red)"), (7, "(the purple dot)")];
        for (k, words) in pointers {
            assert!(TRIALS[k].caption.contains(words), "{k}: {words}");
        }
        let letters = Parts::BARE.off() + "dg";
        for (k, t) in TRIALS.iter().enumerate() {
            assert!(t.shows.chars().all(|letter| letters.contains(letter)), "{k}");
            let mut scene = Prod1::new();
            scene.parts = Parts { levels: 0.5, ..Parts::BARE };
            scene.set_up(k);
            let mut want = Parts { levels: 0.5, ..Parts::BARE };
            want.turn_on(t.shows);
            assert!(scene.parts == want, "{k}: {:?}", scene.parts);
            let mut scene = Prod1::new();
            scene.set_up(k);
            assert!(scene.parts == Parts::FULL, "{k}");
        }
        assert_eq!(TRIALS.iter().map(|t| t.shows).collect::<Vec<_>>(), ["", "cdg", "", "s", "", "y", "c", "k"]);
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
                assert!(lay.plane.0.y >= inset, "{w}x{h}: under the buttons");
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
