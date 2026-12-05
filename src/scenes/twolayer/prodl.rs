//! More layers in a row, y = w₁w₂⋯w_L x: the scene on two weights (`prod1`) with L
//! numbers in a row instead of two, trained by gradient descent and by gradient flow
//! from the same start. The L weights cannot be drawn as a point, so the scene has a
//! slice of the space of weights that can be (w₁ across, the other L − 1 weights, all
//! equal, up), the weights themselves as bars, charts over the runs' shared time, every
//! depth from 1 to 8 side by side, the steps that settle at every depth, and rows of
//! matrices learning several modes.
//!
//! Every number comes from `crate::math::deepchain`: the row's arithmetic, the flow by
//! Runge–Kutta, where it ends, how long it takes, and, for balanced starts, the
//! product's own law integrated by quadrature.

use super::*;
use crate::math::deepchain::{self, balanced_fate, balanced_start, balanced_time, differences, product, row3_product, slice_start, Chain, Fate, Row3, Verdict, M3};
use crate::math::product::Mat;
use crate::scenes::linalg::bench::{self, Control};
use crate::scenes::stats::plot::{self, Axis, Film, Label, Labels, Plot, Rect};

pub const DEF: SceneDef = SceneDef {
    id: "prodl",
    title: "More layers: $y = w_1 w_2 \\cdots w_L x$",
    group: GROUP,
    blurb: "The same product with more factors, trained by gradient flow and by gradient descent: the wait at the start grows from a logarithm to a power of the start's size, and the floor of answers becomes a surface, flattest where every weight has the same size.",
    make: |_| Box::new(ProdL::new()),
};

// ----- the problem ----------------------------------------------------------------------

/// The most layers.
const MAX_L: usize = 8;
/// The slice drawn: w₁ across and √(L − 1)·v up, each from −W to W.
const W: f64 = 3.0;
/// The slope a, from −A_MAX to A_MAX.
const A_MAX: f64 = 2.0;
/// c, the mean of x², from C_LO to C_HI (logarithmically).
const C_LO: f64 = 0.25;
const C_HI: f64 = 4.0;
/// The step η, from ETA_LO to ETA_HI (logarithmically).
const ETA_LO: f64 = 0.002;
const ETA_HI: f64 = 2.0;
/// The size of the start w₀, from SIZE_LO to SIZE_HI (logarithmically).
const SIZE_LO: f64 = 0.02;
const SIZE_HI: f64 = 2.0;
/// The spread of a start of every weight its own: up to SPREAD_HI.
const SPREAD_HI: f64 = 1.5;
/// The seeds a visitor can choose.
const SEED_HI: u64 = 999;
/// The slopes of the modes of the target map, from SLOPE_LO to SLOPE_HI.
const SLOPE_LO: f64 = 0.1;
const SLOPE_HI: f64 = 4.0;
/// The most steps of descent a run is followed for.
const MOST: usize = 50_000;
/// The flow is recorded at this many intervals of time across the run (its own spacing,
/// whatever the step), and drawn on a chart through this many.
const FLOW_N: usize = 600;
const CHART_FLOW_N: usize = 300;
/// A run is played in this many seconds of the scene's time.
const FILM_SECONDS: f64 = 7.0;
/// The longest time a run is followed for (times 1/c).
const LONGEST: f64 = 2000.0;

/// Where a start comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Every |wᵢ| = w₀, w₁ negative where a < 0 (so that the product is on the slope's side).
    Balanced,
    /// A point of the slice: w₁ = u, every other weight v.
    Slice,
    /// Every weight its own: wᵢ = w₀·e^{σξᵢ}, with ξᵢ standard normal from a seed.
    Own,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::Balanced, Kind::Slice, Kind::Own];

    fn tag(self) -> &'static str {
        match self {
            Kind::Balanced => "b",
            Kind::Slice => "s",
            Kind::Own => "o",
        }
    }
}

/// Everything that defines the problem and the runs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    /// L, the number of weights in the row.
    layers: usize,
    a: f64,
    c: f64,
    eta: f64,
    kind: Kind,
    /// w₀: the size of a balanced start, and the middle of a start of every weight its own.
    size: f64,
    /// (u, v): a start in the slice.
    uv: [f64; 2],
    /// σ and the seed of a start of every weight its own (the seed also draws the
    /// random start of matrices).
    spread: f64,
    seed: u64,
    /// The depths are compared from balanced starts with the same product as this one's
    /// (else with the same size of each weight).
    by_product: bool,
    /// s₁, s₂, s₃: the target map's modes, for the lens on several modes.
    slopes: [f64; 3],
}

impl Setting {
    /// The same, kept to the ranges the controls have (and a number for what is not one).
    fn kept(self) -> Setting {
        let keep = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        Setting {
            layers: self.layers.clamp(1, MAX_L),
            a: keep(self.a, -A_MAX, A_MAX, 1.0),
            c: keep(self.c, C_LO, C_HI, 1.0),
            eta: keep(self.eta, ETA_LO, ETA_HI, 0.05),
            kind: self.kind,
            size: keep(self.size, SIZE_LO, SIZE_HI, 0.3),
            uv: [keep(self.uv[0], -W, W, 0.3), keep(self.uv[1], -W, W, 0.3)],
            spread: keep(self.spread, 0.0, SPREAD_HI, 0.5),
            seed: self.seed.min(SEED_HI),
            by_product: self.by_product,
            slopes: self.slopes.map(|s| keep(s, SLOPE_LO, SLOPE_HI, 1.0)),
        }
    }

    fn chain(&self) -> Chain {
        Chain::new(self.a, self.c)
    }

    /// The weights at the start.
    fn start(&self) -> Vec<f64> {
        match self.kind {
            Kind::Balanced => balanced_start(self.layers, self.a, self.size),
            Kind::Slice => slice_start(self.layers, self.uv[0], self.uv[1]),
            Kind::Own => own_start(self.layers, self.a, self.size, self.spread, self.seed),
        }
    }

    /// Where the start is in the slice, if it is in it: (w₁, v).
    fn in_slice(&self) -> Option<[f64; 2]> {
        match self.kind {
            Kind::Balanced => Some([if self.a < 0.0 { -self.size } else { self.size }, self.size]),
            Kind::Slice => Some(if self.layers == 1 { [self.uv[0], 0.0] } else { self.uv }),
            Kind::Own => (self.layers == 1).then(|| [own_start(1, self.a, self.size, self.spread, self.seed)[0], 0.0]),
        }
    }

    /// The numbers that glide when a setting is changed by a button: a, ln c, ln η, ln w₀,
    /// u, v, σ and the three slopes.
    fn numbers(&self) -> [f32; 10] {
        [self.a as f32, self.c.ln() as f32, self.eta.ln() as f32, self.size.ln() as f32, self.uv[0] as f32, self.uv[1] as f32, self.spread as f32, self.slopes[0] as f32, self.slopes[1] as f32, self.slopes[2] as f32]
    }

    /// The setting `self` with the gliding numbers as drawn.
    fn with_numbers(&self, v: &[f32]) -> Setting {
        let at = |i: usize| v.get(i).copied().unwrap_or(0.0) as f64;
        Setting { a: at(0), c: at(1).exp(), eta: at(2).exp(), size: at(3).exp(), uv: [at(4), at(5)], spread: at(6), slopes: [at(7), at(8), at(9)], ..*self }.kept()
    }

    /// The size of each weight of the balanced starts the depths are compared from, at
    /// depth `layers`: this start's w₀ (for a balanced start; otherwise the geometric mean
    /// of its sizes, |p₀|^{1/L}), or with `by_product` the size that gives depth `layers`
    /// this start's product p₀. `None` where the start's product is 0 or not on the
    /// slope's side (there is no balanced start like it), or a = 0.
    fn compared_size(&self, layers: usize) -> Option<f64> {
        let p0 = product(&self.start());
        if self.a == 0.0 || p0 * self.a <= 0.0 || (p0 * self.a).is_nan() {
            return None;
        }
        let mean = p0.abs().powf(1.0 / self.layers as f64);
        let size = if self.by_product { p0.abs().powf(1.0 / layers as f64) } else { mean };
        (size.is_finite() && size > 0.0).then_some(size)
    }
}

/// A start of every weight its own: wᵢ = w₀·e^{σξᵢ}, ξᵢ standard normal from the seed,
/// w₁ negative where a < 0.
fn own_start(layers: usize, a: f64, size: f64, spread: f64, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..layers)
        .map(|i| {
            let x = size * (spread * rng.normal() as f64).exp();
            if i == 0 && a < 0.0 {
                -x
            } else {
                x
            }
        })
        .collect()
}

/// √(L − 1): the picture's height of the slice is √(L − 1)·v, so that a move dv of the
/// L − 1 equal weights, a move of length √(L − 1)·dv in the space of all the weights, is
/// that long in the picture too (and the flow crosses the level lines at right angles).
fn lift(layers: usize) -> f64 {
    (layers.max(2) as f64 - 1.0).sqrt()
}

/// The colour of weight i of L: from w₁'s (blue, the layer that acts last) to w_L's
/// (pink, the layer that acts first), as `prod1` colours w₁ and w₂.
fn layer_color(i: usize, layers: usize) -> Color {
    if layers <= 1 {
        return OUTER;
    }
    OUTER.mix(INNER, i as f32 / (layers - 1) as f32)
}

// ----- the runs -------------------------------------------------------------------------

/// How near its end a run's product must be (as a share of the way from its start) for
/// the run to be over, as far as the charts' time goes.
const NEAR: f64 = 1e-3;

/// One setting worked out: gradient descent from the start, step by step; gradient
/// flow from it, recorded at FLOW_N + 1 even times; and what the charts and the words
/// read off them.
#[derive(Clone, Debug)]
struct Run {
    set: Setting,
    /// L, and the start.
    n: usize,
    w0: Vec<f64>,
    /// Descent's iterates, L numbers each: after k steps at `z[k·L..(k + 1)·L]` (fewer
    /// than the horizon asks for if it stopped moving or was thrown off: the charts hold
    /// its last).
    z: Vec<f64>,
    /// How long the charts' time runs: until both runs are over, with a little more (at
    /// most LONGEST/c).
    horizon: f64,
    /// The flow at FLOW_N + 1 times, evenly from 0 to the horizon, L numbers each.
    flow: Vec<f64>,
    /// Where the flow ends (a limit), and whether that is on the floor.
    flow_end: Vec<f64>,
    on_floor: bool,
    /// Where descent ends, as the library says (up to MOST steps).
    fate: Fate,
    /// When the product is half-way, at a/2: the flow's time, and descent's first step
    /// at or past it.
    half_flow: Option<f64>,
    half_desc: Option<usize>,
    /// The flow's rise, from a/10 to 9a/10 (for a start below a/10).
    rise: Option<f64>,
    /// The charts' ranges for it (see `R_…`).
    ranges: [f64; RUN_RANGES],
}

impl Run {
    fn new(set: Setting) -> Run {
        let set = set.kept();
        let ch = set.chain();
        let (n, eta, a) = (set.layers, set.eta, set.a);
        let w0 = set.start();
        let longest = LONGEST / set.c;
        let fate = ch.fate(&w0, eta, MOST);
        let flow_end = ch.flow_end(&w0);
        let on_floor = ch.residual(&flow_end).abs() <= 1e-9 * (1.0 + a.abs());
        // descent, until it stops moving, is thrown off, or the steps run out
        let mut z = w0.clone();
        let mut next = vec![0.0; n];
        let mut x = w0.clone();
        let too_far = |w: &[f64]| !w.iter().all(|v| v.is_finite()) || w.iter().any(|v| v.abs() > 1e6);
        for _ in 0..MOST {
            ch.step_into(&x, eta, &mut next);
            if too_far(&next) {
                break;
            }
            let moved: f64 = next.iter().zip(&x).map(|(p, q)| (p - q) * (p - q)).sum::<f64>().sqrt();
            z.extend_from_slice(&next);
            if moved <= 1e-13 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt()) {
                break;
            }
            std::mem::swap(&mut x, &mut next);
        }
        // when each is over: its product within NEAR of the way to its end
        let p0 = product(&w0);
        let p1 = product(&flow_end);
        let flow_over = ch.time_to(&w0, p1 + NEAR * (p0 - p1), longest);
        let count = z.len() / n.max(1);
        let over_at = |end: f64| -> f64 {
            let tol = NEAR * (p0 - end).abs().max(1e-12);
            (0..count).rev().find(|&k| (product(&z[k * n..(k + 1) * n]) - end).abs() > tol).map_or(0, |k| k + 1) as f64 * eta
        };
        let desc_over = match &fate {
            Fate::Settles { at, .. } => Some(over_at(product(at))),
            Fate::Stuck { at, .. } => Some(over_at(product(at))),
            Fate::Escapes { steps } => Some(*steps as f64 * eta),
            Fate::Hops { .. } | Fate::Wanders { .. } => None,
        };
        let wanted = match (flow_over, desc_over) {
            (Some(f), Some(d)) => f.max(d),
            (Some(f), None) => (1.5 * f).max(60.0 * eta),
            (None, _) => longest,
        };
        let horizon = (1.15 * wanted).max(12.0 * eta).max(0.5 / set.c).min(MOST as f64 * eta).min(longest);
        // (on to the horizon, past where it came to rest)
        let want = ((horizon / eta).round() as usize).max(1);
        let mut x = z[z.len() - n..].to_vec();
        while z.len() / n <= want {
            ch.step_into(&x, eta, &mut next);
            if next == x || too_far(&next) {
                break;
            }
            z.extend_from_slice(&next);
            std::mem::swap(&mut x, &mut next);
        }
        // the flow, interval by interval
        let mut flow = Vec::with_capacity((FLOW_N + 1) * n);
        let mut w = w0.clone();
        flow.extend_from_slice(&w);
        let dt = horizon / FLOW_N as f64;
        for _ in 0..FLOW_N {
            w = ch.flow_for(&w, dt, 200_000).0;
            flow.extend_from_slice(&w);
        }
        let below = |p: f64, q: f64| if a > 0.0 { p < q } else { p > q };
        let half_flow = (a != 0.0).then(|| ch.time_to(&w0, 0.5 * a, longest)).flatten();
        let past = |w: &[f64]| if a > 0.0 { product(w) >= 0.5 * a } else { product(w) <= 0.5 * a };
        let half_desc = if a != 0.0 && !past(&w0) { (0..z.len() / n).find(|&k| past(&z[k * n..(k + 1) * n])) } else { None };
        let rise = if a != 0.0 && below(p0, 0.1 * a) && p0 * a >= 0.0 {
            match (ch.time_to(&w0, 0.1 * a, longest), ch.time_to(&w0, 0.9 * a, longest)) {
                (Some(t1), Some(t9)) => Some(t9 - t1),
                _ => None,
            }
        } else {
            None
        };
        let mut run = Run { set, n, w0, z, horizon, flow, flow_end, on_floor, fate, half_flow, half_desc, rise, ranges: [0.0; RUN_RANGES] };
        run.ranges = run.ranges_of();
        run
    }

    fn chain(&self) -> Chain {
        self.set.chain()
    }

    /// The number of descent's iterates kept.
    fn count(&self) -> usize {
        self.z.len() / self.n.max(1)
    }

    /// The number of steps the charts' time holds.
    fn steps(&self) -> usize {
        ((self.horizon / self.set.eta).round() as usize).max(1)
    }

    /// Descent after k steps (its last iterate past where it stopped).
    fn at(&self, k: usize) -> &[f64] {
        let k = k.min(self.count().saturating_sub(1));
        &self.z[k * self.n..(k + 1) * self.n]
    }

    /// The flow's j-th record (at time j·horizon/FLOW_N).
    fn flow_record(&self, j: usize) -> &[f64] {
        let j = j.min(FLOW_N);
        &self.flow[j * self.n..(j + 1) * self.n]
    }

    /// Descent `s` steps in (a share of a step is that much of the straight line to the
    /// next iterate): where its point is drawn.
    fn along(&self, s: f64) -> Vec<f64> {
        let s = if s.is_finite() { s.max(0.0) } else { 0.0 };
        let k = s.floor() as usize;
        let (a, b) = (self.at(k), self.at(k + 1));
        let t = s - k as f64;
        a.iter().zip(b).map(|(x, y)| x + (y - x) * t).collect()
    }

    /// The flow at time t: from the record before it, on by the flow's own steps.
    fn flow_at(&self, t: f64) -> Vec<f64> {
        let t = if t.is_finite() { t.max(0.0).min(self.horizon) } else { 0.0 };
        let dt = self.horizon / FLOW_N as f64;
        let j = ((t / dt).floor() as usize).min(FLOW_N);
        let rest = t - j as f64 * dt;
        if rest <= 0.0 {
            return self.flow_record(j).to_vec();
        }
        self.chain().flow_for(self.flow_record(j), rest, 20_000).0
    }

    /// The charts' ranges: the time; the product's, the loss's (log₁₀), the weights', the
    /// differences' ranges; the top of the sharpness; the bars' reach; the range of the
    /// differences' changes since the start.
    fn ranges_of(&self) -> [f64; RUN_RANGES] {
        let s = self.set;
        let n = self.n;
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
        let upto = self.steps().min(self.count().saturating_sub(1));
        let rows: Vec<&[f64]> = (0..=upto).map(|k| self.at(k)).chain((0..=FLOW_N).map(|j| self.flow_record(j))).collect();
        let [p_lo, p_hi] = span(&mut rows.iter().map(|w| product(w)), &[0.0, s.a]);
        let [w_lo, w_hi] = span(&mut rows.iter().flat_map(|w| w.iter().copied()), &[0.0]);
        let [d_lo, d_hi] = span(&mut rows.iter().flat_map(|w| differences(w)), &[0.0]);
        let d0 = differences(&self.w0);
        let [g_lo, g_hi] = {
            let changes: Vec<f64> = rows.iter().flat_map(|w| differences(w).into_iter().zip(&d0).map(|(x, y)| x - y).collect::<Vec<f64>>()).filter(|v| keep(*v)).collect();
            let (lo, hi) = changes.iter().fold((0.0f64, 0.0f64), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
            // (at least a hair of room: the flow's change is the method's error)
            let pad = 0.08 * (hi - lo).max(1e-6);
            [lo - pad, hi + pad]
        };
        let ch = self.chain();
        let losses: Vec<f64> = rows.iter().map(|w| ch.loss(w)).filter(|v| *v > 0.0 && v.is_finite()).map(|v| v.log10()).collect();
        let l_hi = losses.iter().copied().fold(f64::NEG_INFINITY, f64::max).min(4.0);
        let l_lo = losses.iter().copied().fold(f64::INFINITY, f64::min).max(-12.0);
        let (l_lo, l_hi) = if l_lo <= l_hi { (l_lo.floor(), l_hi.ceil().max(l_lo.floor() + 1.0)) } else { (-2.0, 0.0) };
        // the sharpness: at the start, where the flow ends, the flattest point of the
        // floor, and 2/η where it is near those
        let start_s = ch.sharpness(&self.w0);
        let end_s = if self.on_floor { ch.floor_sharpness(&self.flow_end) } else { ch.sharpness(&self.flow_end) };
        let desc_end = match &self.fate {
            Fate::Settles { at, .. } => ch.floor_sharpness(at),
            _ => 0.0,
        };
        let sharp = [start_s, end_s, desc_end, ch.flattest(n)].into_iter().filter(|v| keep(*v)).fold(0.0f64, f64::max);
        let limit = 2.0 / s.eta;
        let s_hi = (sharp.max(if limit < 2.0 * sharp.max(1.0) { limit } else { 0.0 }) * 1.12).max(0.5);
        let reach = rows.iter().flat_map(|w| w.iter().copied()).filter(|v| keep(*v)).fold(s.a.abs().powf(1.0 / n as f64), |m, v| m.max(v.abs()));
        [self.horizon, p_lo, p_hi, l_lo, l_hi, w_lo, w_hi, d_lo, d_hi, s_hi, (1.12 * reach).max(0.5), g_lo, g_hi]
    }
}

// (the charts' ranges, by place in `Run::ranges` and in the ranges drawn)
const R_T: usize = 0;
const R_PROD: usize = 1;
const R_LOSS: usize = 3;
const R_W: usize = 5;
const R_DIFF: usize = 7;
const R_SHARP: usize = 9;
const R_BARS: usize = 10;
const R_CHANGE: usize = 11;
const RUN_RANGES: usize = 13;
/// Then the depth lens's: its time (log₁₀, two) and its half-way times (log₁₀, two); and
/// the modes lens's: its time (log₁₀, two) and the top of its strengths.
const R_DEPTH_T: usize = 13;
const R_DEPTH_H: usize = 15;
const R_MODES: usize = 17;
const RANGES: usize = 20;

/// The sharpness at every step of descent and at every record of the flow, worked out a
/// slice at a time (only while the chart that shows it is open) and kept with the run.
#[derive(Clone, Debug, Default)]
struct Sharps {
    /// Which run it is for.
    run: u64,
    desc: Vec<f64>,
    flow: Vec<f64>,
    /// The direction found last, to start the next search from.
    last: Option<Vec<f64>>,
}

impl Sharps {
    fn done(&self, run: &Run) -> bool {
        self.desc.len() >= run.count().min(run.steps() + 1) && self.flow.len() > FLOW_N
    }

    fn work(&mut self, run: &Run, budget: &crate::clock::Budget) {
        let ch = run.chain();
        let want = run.count().min(run.steps() + 1);
        while self.desc.len() < want {
            for _ in 0..64 {
                let k = self.desc.len();
                if k >= want {
                    break;
                }
                let (s, dir) = ch.sharpness_near(run.at(k), self.last.as_deref(), 400);
                self.desc.push(s);
                self.last = Some(dir);
            }
            if budget.spent() {
                return;
            }
        }
        self.last = None;
        while self.flow.len() <= FLOW_N {
            let j = self.flow.len();
            let (s, dir) = ch.sharpness_near(run.flow_record(j), self.last.as_deref(), 400);
            self.flow.push(s);
            self.last = Some(dir);
            if j % 64 == 63 && budget.spent() {
                return;
            }
        }
    }
}

// ----- every depth side by side ----------------------------------------------------------

/// The product against time of the balanced flow at each depth (parametric: the time to
/// each of DEPTH_N products from the start to 0.999a, by quadrature), and the half-way
/// time against the start's size at each depth: from the balanced starts the setting
/// compares the depths by.
#[derive(Clone, Debug)]
struct Depths {
    key: [f64; 6],
    /// For each depth L = 1 … 8: its start's size, and (time, product) along its flow.
    sizes: [Option<f64>; MAX_L],
    curves: Vec<Vec<(f64, f64)>>,
    /// Each depth's half-way time.
    halves: [Option<f64>; MAX_L],
    /// The half-way times at each of SIZES_N sizes (w₀, or with `by_product` |p₀|) for
    /// each depth.
    by_size: Vec<Vec<Option<f64>>>,
}

/// The products along each depth's curve.
const DEPTH_N: usize = 160;
/// The start sizes of the half-way chart, evenly on a logarithmic scale.
const SIZES_N: usize = 60;

/// The start sizes of the half-way chart: w₀ from 10^-2 to 10^0.25, or |p₀| from 10^-8
/// to 10^0.25, as log₁₀.
fn size_axis(by_product: bool) -> [f64; 2] {
    if by_product {
        [-8.0, 0.25]
    } else {
        [-2.0, 0.25]
    }
}

fn size_at(i: usize, by_product: bool) -> f64 {
    let [lo, hi] = size_axis(by_product);
    10f64.powf(lo + (hi - lo) * i as f64 / (SIZES_N - 1) as f64)
}

impl Depths {
    fn key_of(set: &Setting) -> [f64; 6] {
        let p0 = product(&set.start());
        [set.a, set.c, set.by_product as u8 as f64, if set.by_product { p0 } else { set.compared_size(set.layers).unwrap_or(0.0) }, set.compared_size(set.layers).is_some() as u8 as f64, 0.0]
    }

    fn new(set: &Setting) -> Depths {
        let (a, c) = (set.a, set.c);
        let mut sizes = [None; MAX_L];
        let mut curves = Vec::with_capacity(MAX_L);
        let mut halves = [None; MAX_L];
        for l in 1..=MAX_L {
            let size = set.compared_size(l);
            sizes[l - 1] = size;
            let mut curve = Vec::new();
            if let Some(w0) = size {
                let p0 = a.signum() * w0.powi(l as i32);
                halves[l - 1] = deepchain::balanced_half(l, a, c, w0);
                // products evenly in ln(p/(a − p)) from the start to 0.999a (from above, to 1.001a)
                let logit = |p: f64| (p / (a - p)).abs().ln();
                let (g0, g1) = (logit(p0), logit(if p0.abs() < a.abs() { 0.999 * a } else { 1.001 * a }));
                if p0.abs() != a.abs() && g0.is_finite() && g1.is_finite() {
                    for i in 0..DEPTH_N {
                        let g = g0 + (g1 - g0) * i as f64 / (DEPTH_N - 1) as f64;
                        let e = g.exp();
                        // p/(a − p) = ±e: p = a·e/(1 + e) below a, a·e/(e − 1) above
                        let p = if p0.abs() < a.abs() { a * e / (1.0 + e) } else { a * e / (e - 1.0) };
                        let p = if i == 0 { p0 } else { p };
                        if let Some(t) = balanced_time(l, a, c, p0, p) {
                            curve.push((t, p));
                        }
                    }
                }
            }
            curves.push(curve);
        }
        let by_size = (1..=MAX_L)
            .map(|l| {
                (0..SIZES_N)
                    .map(|i| {
                        let x = size_at(i, set.by_product);
                        let w0 = if set.by_product { x.powf(1.0 / l as f64) } else { x };
                        deepchain::balanced_half(l, a, c, w0)
                    })
                    .collect()
            })
            .collect();
        Depths { key: Self::key_of(set), sizes, curves, halves, by_size }
    }

    /// The range of time its chart shows (log₁₀): from a hundredth of the shortest
    /// half-way time to a little past the longest's end.
    fn time_range(&self, c: f64) -> [f64; 2] {
        let first = self.halves.iter().flatten().copied().fold(f64::INFINITY, f64::min);
        let last = self.curves.iter().filter_map(|cv| cv.last().map(|p| p.0)).fold(0.0f64, f64::max);
        if !(first.is_finite() && last > 0.0) {
            return [(0.01 / c).log10(), (100.0 / c).log10()];
        }
        let lo = (0.03 * first).max(1e-4).log10().floor();
        let hi = (1.5 * last).max(10f64.powf(lo + 1.0)).log10().min(8.0);
        [lo, hi.max(lo + 1.0)]
    }

    /// The range of half-way times its second chart shows (log₁₀).
    fn half_range(&self) -> [f64; 2] {
        let all = self.by_size.iter().flatten().flatten().copied().filter(|t| t.is_finite() && *t > 0.0);
        let (lo, hi) = all.fold((f64::INFINITY, 0.0f64), |(lo, hi), t| (lo.min(t), hi.max(t)));
        if !(lo.is_finite() && hi > 0.0) {
            return [-1.0, 2.0];
        }
        [lo.log10().floor().max(-3.0), hi.log10().ceil().min(6.0).max(lo.log10().floor() + 1.0)]
    }
}

// ----- the steps that settle at every depth ------------------------------------------------

/// The steps tried at each depth, evenly on a logarithmic scale.
const STEP_N: usize = 72;
/// The most steps a run of the scan is followed for.
const SCAN_MOST: usize = 40_000;

/// Where descent ends from each depth's balanced start for each of STEP_N steps: worked
/// out a few at a time (`work`) and kept until the setting it is for changes.
#[derive(Clone, Debug)]
struct Scan {
    key: [f64; 4],
    /// The steps tried (log₁₀ of the lowest and the highest).
    range: [f64; 2],
    /// Depth by depth (L = 1 first), step by step from the shortest.
    cells: Vec<Option<Verdict>>,
}

impl Scan {
    fn key_of(set: &Setting) -> [f64; 4] {
        Depths::key_of(set)[..4].try_into().unwrap_or([0.0; 4])
    }

    fn new(set: &Setting) -> Scan {
        // from a tenth of the smallest 2/S of the depths to one and a half times the largest
        let ch = set.chain();
        let bounds: Vec<f64> = (1..=MAX_L).map(|l| 2.0 / ch.flattest(l)).filter(|b| b.is_finite() && *b > 0.0).collect();
        let lo = bounds.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = bounds.iter().copied().fold(0.0f64, f64::max);
        let range = if lo.is_finite() && hi > 0.0 { [(0.1 * lo).max(1e-3).log10(), (1.5 * hi).min(50.0).log10()] } else { [-2.0, 0.5] };
        Scan { key: Self::key_of(set), range, cells: Vec::with_capacity(MAX_L * STEP_N) }
    }

    fn eta_at(&self, i: usize) -> f64 {
        10f64.powf(self.range[0] + (self.range[1] - self.range[0]) * (i as f64 + 0.5) / STEP_N as f64)
    }

    fn done(&self) -> bool {
        self.cells.len() >= MAX_L * STEP_N
    }

    fn work(&mut self, set: &Setting, budget: &crate::clock::Budget) {
        while !self.done() {
            let k = self.cells.len();
            let (l, i) = (k / STEP_N + 1, k % STEP_N);
            let verdict = set.compared_size(l).map(|w0| balanced_fate(l, set.a, set.c, w0, self.eta_at(i), SCAN_MOST));
            self.cells.push(verdict);
            if k % 8 == 7 && budget.spent() {
                break;
            }
        }
    }

    fn get(&self, layers: usize, i: usize) -> Option<Verdict> {
        self.cells.get((layers - 1) * STEP_N + i).copied().flatten()
    }

    /// The longest step of the scan up to which every step tried settles, at a depth.
    fn longest(&self, layers: usize) -> Option<f64> {
        let mut best = None;
        for i in 0..STEP_N {
            match self.get(layers, i) {
                Some(Verdict::Settles) => best = Some(self.eta_at(i)),
                _ => break,
            }
        }
        best
    }
}

// ----- several modes ---------------------------------------------------------------------------

/// The random start's flow is recorded this many times across the lined-up start's
/// time, and followed until it has learned all three modes, for at most MODE_LONGER times
/// that time and MODE_STEPS Runge–Kutta steps, each MODE_H over the bound on the
/// curvature (where a learned mode's curvature makes the steps short while the weakest
/// waits, that is a great many).
const MODE_N: usize = 150;
const MODE_LONGER: usize = 8;
const MODE_STEPS: usize = 150_000;
const MODE_H: f64 = 0.05;

/// Three modes of a 3 × 3 target map A = diag(s₁, s₂, s₃) (largest first) learned by L
/// layers of 3 × 3 matrices: from a start lined up with them and balanced (each mode a
/// balanced row of L numbers of size w₀: its product by the law, its descent as one
/// number), the same with two layers, and the flow from a random start of the same
/// overall size (worked out a slice at a time, until it has learned every mode).
#[derive(Clone, Debug)]
struct Modes {
    key: [f64; 7],
    slopes: [f64; 3],
    /// How far the lined-up starts take to be over, and the spacing of the random
    /// start's records.
    lined_end: f64,
    spacing: f64,
    /// (time, strength) along the flow from the lined-up start, mode by mode: at depth L,
    /// and at depth 2.
    lined: [Vec<Vec<(f64, f64)>>; 2],
    /// Descent's strengths from the lined-up start, step by step, mode by mode (until it
    /// stops moving).
    desc: Vec<Vec<f64>>,
    /// The random start's flow: where it has got, its strengths at each record, and
    /// whether it is over (its loss under a ten-thousandth of where it began from the
    /// origin, or the records ran out).
    weights: Vec<M3>,
    random: Vec<[f64; 3]>,
    over: bool,
    /// The Runge–Kutta steps taken so far, and whether it stopped before learning every mode.
    steps: usize,
    cut_short: bool,
    /// When each mode's strength along the random start's flow first reached half its
    /// slope: found between the records that passed it by halving the time from the
    /// first of them.
    random_half: [Option<f64>; 3],
}

impl Modes {
    fn key_of(set: &Setting) -> [f64; 7] {
        let mut s = set.slopes;
        s.sort_by(|x, y| y.total_cmp(x));
        [set.layers as f64, s[0], s[1], s[2], set.size, set.seed as f64, set.eta]
    }

    fn new(set: &Setting) -> Modes {
        let key = Self::key_of(set);
        let slopes = [key[1], key[2], key[3]];
        let (l, w0, eta) = (set.layers, set.size, set.eta);
        let curve = |layers: usize, s: f64| -> Vec<(f64, f64)> {
            let p0 = w0.powi(layers as i32);
            if p0 >= s {
                return Vec::new();
            }
            let logit = |p: f64| (p / (s - p)).ln();
            let (g0, g1) = (logit(p0), logit(0.999 * s));
            (0..DEPTH_N)
                .filter_map(|i| {
                    let g = g0 + (g1 - g0) * i as f64 / (DEPTH_N - 1) as f64;
                    let p = if i == 0 { p0 } else { s * g.exp() / (1.0 + g.exp()) };
                    balanced_time(layers, s, 1.0, p0, p).map(|t| (t, p))
                })
                .collect()
        };
        let lined = [slopes.iter().map(|s| curve(l, *s)).collect::<Vec<_>>(), slopes.iter().map(|s| curve(2, *s)).collect::<Vec<_>>()];
        let end = lined.iter().flatten().filter_map(|cv| cv.last().map(|p| p.0)).fold(0.0f64, f64::max);
        let lined_end = (1.15 * end).max(1.0).min(LONGEST);
        // descent from the lined-up start: each mode one number (as `balanced_fate`)
        let desc = slopes
            .iter()
            .map(|&s| {
                let li = l as i32;
                let mut x = w0;
                let mut out = vec![x.powi(li)];
                for _ in 0..MOST {
                    let next = if l == 1 { x - eta * (x - s) } else { x * (1.0 - eta * (x.powi(li) - s) * x.powi(li - 2)) };
                    if !next.is_finite() || next.abs() > 1e6 || next == x {
                        break;
                    }
                    x = next;
                    out.push(x.powi(li));
                }
                out
            })
            .collect();
        // the random start: entries of standard deviation w₀/√3, so that each matrix is on
        // average as large over its entries as w₀ times the identity
        let mut rng = Rng::new(set.seed.wrapping_add(1000));
        let weights: Vec<M3> = (0..l).map(|_| deepchain::to_m3(&Mat::random(3, 3, w0 / 3f64.sqrt(), &mut rng))).collect();
        let mut m = Modes { key, slopes, lined_end, spacing: lined_end / MODE_N as f64, lined, desc, weights, random: Vec::with_capacity(MODE_N + 1), over: false, steps: 0, cut_short: false, random_half: [None; 3] };
        let first = m.strengths_now();
        m.random.push(first);
        m
    }

    fn strengths_now(&self) -> [f64; 3] {
        let p = row3_product(&self.weights);
        [p[0][0], p[1][1], p[2][2]]
    }

    fn target(&self) -> M3 {
        let s = self.slopes;
        [[s[0], 0.0, 0.0], [0.0, s[1], 0.0], [0.0, 0.0, s[2]]]
    }

    /// How far the random start's flow has been followed.
    fn followed(&self) -> f64 {
        self.random.len().saturating_sub(1) as f64 * self.spacing
    }

    fn done(&self) -> bool {
        self.over
    }

    /// The chart's time (log₁₀): from a twentieth of the earliest half-way time of the
    /// lined-up starts to as long as the random start may be followed (known before it
    /// is, so that the axis holds still while it is worked out).
    fn time_range(&self) -> [f64; 2] {
        let first = self
            .lined
            .iter()
            .flatten()
            .filter_map(|cv| cv.iter().find(|q| q.1 >= 0.5 * cv.last().map_or(f64::INFINITY, |l| l.1)).map(|q| q.0))
            .fold(f64::INFINITY, f64::min);
        let lo = if first.is_finite() && first > 0.0 { (0.05 * first).log10().floor() } else { -2.0 };
        [lo, (MODE_LONGER as f64 * self.lined_end).max(10f64.powf(lo + 1.0)).log10()]
    }

    /// The random start's flow, a record at a time, until it is over or the allowance is
    /// spent.
    fn work(&mut self, budget: &crate::clock::Budget) {
        let row = Row3 { target: self.target() };
        while !self.over {
            let before = self.strengths_now();
            let from = self.weights.clone();
            let (covered, steps) = row.flow_for(&mut self.weights, self.spacing, MODE_STEPS.saturating_sub(self.steps), MODE_H);
            self.steps += steps;
            let fine = covered >= self.spacing && self.weights.iter().flatten().flatten().all(|v| v.is_finite());
            let now = if fine { self.strengths_now() } else { [f64::NAN; 3] };
            // (a mode that passed half its slope since the last record: when, exactly)
            let t0 = (self.random.len() - 1) as f64 * self.spacing;
            for k in 0..3 {
                let half = 0.5 * self.slopes[k];
                if self.random_half[k].is_none() && before[k] < half && now[k] >= half {
                    let (mut lo, mut hi) = (0.0, self.spacing);
                    for _ in 0..40 {
                        let mid = 0.5 * (lo + hi);
                        let mut at = from.clone();
                        row.flow_for(&mut at, mid, MODE_STEPS, MODE_H);
                        if row3_product(&at)[k][k] >= half {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    self.random_half[k] = Some(t0 + 0.5 * (lo + hi));
                }
            }
            self.random.push(now);
            let learned = row.loss(&self.weights) <= 1e-4 * 0.5 * self.slopes.iter().map(|s| s * s).sum::<f64>();
            if learned && self.random.len() > MODE_N {
                self.over = true;
            } else if !fine || self.random.len() > MODE_LONGER * MODE_N {
                (self.over, self.cut_short) = (true, true);
                if !fine {
                    // (the record it could not finish is not drawn)
                    self.random.pop();
                }
            }
            if budget.spent() {
                break;
            }
        }
    }
}

// ----- the lenses, what is drawn, and the experiments -------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// The product and the loss over time.
    Product,
    /// The L weights over time.
    Weights,
    /// The differences wᵢ² − wᵢ₊₁² over time.
    Kept,
    /// The sharpness at each run's point, against 2/η.
    Sharp,
    /// Every depth from 1 to 8: the product over time, and the half-way time against the
    /// start's size.
    Depth,
    /// The steps with which descent settles at every depth.
    Steps,
    /// Three modes of a target map, learned by rows of matrices.
    Modes,
}

impl Lens {
    const ALL: [Lens; 7] = [Lens::Product, Lens::Weights, Lens::Kept, Lens::Sharp, Lens::Depth, Lens::Steps, Lens::Modes];

    fn index(self) -> usize {
        self as usize
    }

    fn word(self) -> &'static str {
        match self {
            Lens::Product => "product",
            Lens::Weights => "weights",
            Lens::Kept => "kept",
            Lens::Sharp => "sharpness",
            Lens::Depth => "every depth",
            Lens::Steps => "steps that settle",
            Lens::Modes => "several modes",
        }
    }

    /// The name in a link.
    fn tag(self) -> &'static str {
        match self {
            Lens::Product => "product",
            Lens::Weights => "weights",
            Lens::Kept => "kept",
            Lens::Sharp => "sharp",
            Lens::Depth => "depth",
            Lens::Steps => "steps",
            Lens::Modes => "modes",
        }
    }

    /// What its tab does, on being hovered over.
    fn does(self) -> &'static str {
        match self {
            Lens::Product => "The product of the weights over time, and the loss (logarithmic), for both rules.",
            Lens::Weights => "Each weight over time, descent's solid and the flow's dashed.",
            Lens::Kept => r"The differences $w_i^2 - w_{i+1}^2$ over time: the flow keeps them, each step of descent changes them.",
            Lens::Sharp => r"The sharpness where each run is, against $2/\eta$.",
            Lens::Depth => "Every depth from 1 to 8 from comparable balanced starts: the product over time, and how long each waits for every size of start.",
            Lens::Steps => "For every depth and many steps, whether descent from the balanced start settles, against the step the flattest point of the floor allows.",
            Lens::Modes => "Three modes of a target map learned by rows of matrices: lined up and balanced, beside two layers, and from a random start.",
        }
    }
}

/// What is drawn on the picture: a switch for each kind of thing, and a strength for
/// what is drawn densely.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    /// The loss's level lines in the slice, and how strongly (faint to 1).
    levels: bool,
    level: f32,
    /// The floor, coloured by its sharpness.
    floor: bool,
    /// 2/η: the stretch of floor where descent can rest, and its level on the charts.
    limit: bool,
    /// The curve of the slice the flow keeps to.
    kept: bool,
    /// Descent's path, dots and curves; the flow's.
    descent: bool,
    flow: bool,
    /// The names and labels over the picture; the numbers along the axes.
    names: bool,
    numbers: bool,
    /// The bars of the weights under the slice.
    bars: bool,
    /// What the charts are compared with (the other depths, two layers, the laws, the
    /// levels), and how strongly.
    guides: bool,
    guide: f32,
}

impl Look {
    const FULL: Look = Look { levels: true, level: 1.0, floor: true, limit: true, kept: true, descent: true, flow: true, names: true, numbers: true, bars: true, guides: true, guide: 1.0 };
    /// The paths and their points, and nothing else.
    const BARE: Look = Look { levels: false, level: 1.0, floor: false, limit: false, kept: false, descent: true, flow: true, names: false, numbers: false, bars: false, guides: false, guide: 1.0 };

    fn level_strength(&self) -> f32 {
        if self.levels {
            self.level
        } else {
            0.0
        }
    }

    fn guide_strength(&self) -> f32 {
        if self.guides {
            self.guide
        } else {
            0.0
        }
    }

    fn on(on: bool) -> f32 {
        if on {
            1.0
        } else {
            0.0
        }
    }

    /// The switches in a link: a letter for each that is off, and the two strengths
    /// where they are not 1. Empty when everything is on at full strength.
    fn tag(&self) -> String {
        let mut out = String::new();
        for (on, letter) in [(self.levels, 'l'), (self.floor, 'f'), (self.limit, 'y'), (self.kept, 'k'), (self.descent, 'd'), (self.flow, 'w'), (self.names, 'n'), (self.numbers, 'x'), (self.bars, 'b'), (self.guides, 'g')] {
            if !on {
                out.push(letter);
            }
        }
        if self.level != 1.0 {
            out.push_str(&format!("L{}", bench::link_number(self.level)));
        }
        if self.guide != 1.0 {
            out.push_str(&format!("G{}", bench::link_number(self.guide)));
        }
        out
    }

    fn from_tag(tag: &str) -> Look {
        let mut look = Look::FULL;
        let mut chars = tag.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                'l' => look.levels = false,
                'f' => look.floor = false,
                'y' => look.limit = false,
                'k' => look.kept = false,
                'd' => look.descent = false,
                'w' => look.flow = false,
                'n' => look.names = false,
                'x' => look.numbers = false,
                'b' => look.bars = false,
                'g' => look.guides = false,
                'L' | 'G' => {
                    let mut number = String::new();
                    while let Some(d) = chars.peek().filter(|d| d.is_ascii_digit() || **d == '.') {
                        number.push(*d);
                        chars.next();
                    }
                    if let Ok(v) = number.parse::<f32>() {
                        let v = v.clamp(0.15, 1.0);
                        if ch == 'L' {
                            look.level = v;
                        } else {
                            look.guide = v;
                        }
                    }
                }
                _ => {}
            }
        }
        look
    }
}

/// The switches of "On the picture": what each says and does.
const OPT_LEVELS: Control = ("level lines", "The level lines of the loss in the slice; the slider beside it makes them fainter.");
const OPT_FLOOR: Control = ("the floor", "The floor (the minima) in the slice, coloured by how sharp it is.");
const OPT_LIMIT: Control = (r"$2/\eta$", r"The stretch of floor where descent can rest ($S \le 2/\eta$), and the level $2/\eta$ on the charts.");
const OPT_KEPT: Control = ("what the flow keeps", "The curve of the slice the flow from the start never leaves.");
const OPT_DESCENT: Control = ("descent", "Gradient descent's path, its dots and its curves.");
const OPT_FLOW: Control = ("the flow", "Gradient flow's path and its curves.");
const OPT_NAMES: Control = ("names", "The names and labels written over the picture.");
const OPT_NUMBERS: Control = ("numbers on the axes", "The numbers along every axis.");
const OPT_BARS: Control = ("the bars", "The weights as bars, under the slice.");
const OPT_GUIDES: Control = ("comparisons", "What the charts compare with: the other depths, two layers, the laws and levels; the slider makes them fainter.");

/// The things an experiment's caption points at, which its button turns on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Levels,
    Floor,
    Limit,
    Kept,
    Names,
    Bars,
    Guides,
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    set: Setting,
    lens: Lens,
    needs: &'static [Part],
}

const fn setting(layers: usize, a: f64, eta: f64, kind: Kind, size: f64, uv: [f64; 2]) -> Setting {
    Setting { layers, a, c: 1.0, eta, kind, size, uv, spread: 0.6, seed: 1, by_product: false, slopes: [3.0, 1.5, 0.75] }
}

const TRIALS: [Trial; 8] = [
    Trial {
        button: "two layers against four",
        caption: r"Every weight starts at 0.3: the product of four is $0.3^4 = 0.0081$, of two (grey) $0.09$. Two layers are half-way, at $a/2$, at $t = 1.16$; four at $t = 5.24$ (descent with $\eta = 0.05$ at step 107, $t = 5.35$). Four wait longer and then rise faster: from $a/10$ to $9a/10$ in 1.80 against 2.20. Under the flow, from a balanced start (every $|w_i|$ equal), the product obeys $\dot p = Lc\,p^{2-2/L}(a - p)$ (for $p > 0$, $a > 0$): near 0 its rate goes like $p^{1.5}$ for four layers, like $p$ for two. In the slice both runs climb the line of balanced points (purple, dashed), past level lines that lie flat near the origin, to the floor's flattest point $(1, 1, 1, 1)$, where $S = 4$: the flow approaches it, and descent comes to rest there, every weight within $10^{-11}$ of 1, after 218 steps.",
        set: setting(4, 1.0, 0.05, Kind::Balanced, 0.3, [0.3, 0.3]),
        lens: Lens::Product,
        needs: &[Part::Guides, Part::Kept, Part::Levels],
    },
    Trial {
        button: "every depth, 1 to 8",
        caption: r"Balanced starts with every weight 0.4, a curve for each depth from 1 to 8 (six, this one, bright; time on a logarithmic scale). The flow is half-way at $t =$ 0.18, 0.83, 1.57, 2.78, 5.08, 9.76, 19.6 and 40.8. One layer has no wait: its product closes on $a$ at the rate $c$ from the start, $\dot p = c(a - p)$. From three layers on, the lower chart's half-way time against $w_0$ runs, as $w_0$ shrinks, beside a straight line of slope $-(L - 2)$ (dashed: $w_0^{-(L-2)}/((L-2)\,c\,a)$): a power of $1/w_0$, where two layers wait like $\ln(1/w_0)$. Here, with $a = c = 1$, the rise from $a/10$ to $9a/10$ is the same, $\ln 9$, for one and two layers and then shortens with depth: 2.20, 2.20, 2.01, 1.80, 1.61, 1.45, 1.32 and 1.20, the same from every balanced start below $a/10$. Compared by the same product instead ($p_0 = 0.4^6 = 0.0041$ at every depth), the waits are 0.69, 2.75, 5.39, 7.51, 8.92, 9.76, 10.2 and 10.4: the deepest waits 10.4, not 40.8.",
        set: setting(6, 1.0, 0.05, Kind::Balanced, 0.4, [0.4, 0.4]),
        lens: Lens::Depth,
        needs: &[Part::Guides],
    },
    Trial {
        button: "each weight ten times smaller",
        caption: r"Each weight starts at 0.03 instead of 0.3, so the product of four is ten thousand times smaller, $8.1 \times 10^{-7}$. Two layers' wait grows by 2.35 (1.16 to 3.51; each tenfold smaller $w_0$ adds $\ln(100)/(2ca) = 2.30$ in the limit of small starts). Three layers' is multiplied by 13.3 (2.44 to 32.5), four layers' by 106 (5.24 to 555; the law $w_0^{-(L-2)}/((L-2)\,c\,a)$ gives 556). Descent with $\eta = 0.05$ is half-way at step 11 111 ($t = 555.55$). In the lower chart each line with $L \ge 3$ comes beside its dashed line of slope $-(L - 2)$ as $w_0$ shrinks: a tenfold smaller $w_0$ then waits about $10^{L-2}$ times as long. Not before: three layers from a tenfold smaller product wait 3.16 times as long at $p_0 = 0.1$ to 0.01, 2.43 at 0.01 to 0.001, and $10^{1/3} = 2.15$ only in the limit.",
        set: setting(4, 1.0, 0.05, Kind::Balanced, 0.03, [0.03, 0.03]),
        lens: Lens::Depth,
        needs: &[Part::Guides],
    },
    Trial {
        button: "the origin goes flat",
        caption: r"Every weight 0.15, beside the origin. With two layers the origin is a saddle (curvatures $\pm c|a|$); with three or more every first and second derivative of the loss is 0 there, and the gradient is 0 wherever two weights are 0: in the slice, along the whole line $v = 0$ (dashed white). Here, with four layers, the largest curvature is $S = 0.0225$ and each entry of the gradient $-0.0034$; two layers from $(0.15, 0.15)$ have $S = 0.98$ and $-0.15$. The flow is half-way only at $t = 21.9$ (two layers from the same weights 1.89, three 5.81). The level lines lie flat around the origin: set $L$ to 2 for the hyperbolas of the scene on two weights.",
        set: setting(4, 1.0, 0.05, Kind::Slice, 0.15, [0.15, 0.15]),
        lens: Lens::Sharp,
        needs: &[Part::Levels, Part::Floor, Part::Names],
    },
    Trial {
        button: "what is kept",
        caption: r"Four weights each its own ($w_0 = 0.35$, spread 0.4, seed 1): $(0.130, 0.193, 0.617, 0.718)$. Under the flow each difference $w_i^2 - w_{i+1}^2$ keeps its value at the start, $-0.0205$, $-0.343$ and $-0.135$ (in the lower chart, to within $10^{-11}$: the method's error). Descent with $\eta = 0.3$ changes them at every step, to $-0.0157$, $-0.317$ and $-0.131$: each step multiplies every $w_i^2 - w_j^2$ by $1 - \eta^2 c^2 r^2 \prod_{k \ne i,j} w_k^2$, here between 0.97 and 1 at every step, so none grows in size. Descent comes to rest a little nearer balanced than the flow's end, and a little flatter: $S = 4.08$ against 4.09 (the floor's flattest point: 4).",
        set: Setting { spread: 0.4, seed: 1, ..setting(4, 1.0, 0.3, Kind::Own, 0.35, [0.35, 0.35]) },
        lens: Lens::Kept,
        needs: &[Part::Bars],
    },
    Trial {
        button: "the flattest answer, and the longest step",
        caption: r"The floor's flattest points, where every $|w_i| = |a|^{1/L}$, have $S = Lc|a|^{2-2/L}$: with $a = c = 1$, $S = L$, so no point of the floor can hold a step longer than $2/L$ (the yellow bars). The scan runs descent from each depth's balanced start ($w_0 = 0.3$) with 72 steps, each 6.9% longer than the one before: at every depth every step tried below $2/S$ settles and none above it does (above, descent hops between two points, is still moving after 40 000 steps, or is thrown off). From a start above the floor, every weight 1.3, nothing changes for one to four layers, but within 40 000 steps the deeper rows fail long before $2/S$: the steps tried settle, from the shortest up, only to 0.156, 0.080 and 0.044 for five to seven layers (where $2/S = 0.4$, 0.33 and 0.29), and at eight not even the shortest does. From so steep a start the first step overshoots, to near the origin or beyond it, and some of these runs settle much later: at eight layers the shortest step settles after about 880 000 steps. How $2/S$ changes with depth depends on $|a|$: for $|a| > 1/2$ it falls with every layer added; for $|a| = 0.1$ it rises up to five layers.",
        set: setting(4, 1.0, 0.05, Kind::Balanced, 0.3, [0.3, 0.3]),
        lens: Lens::Steps,
        needs: &[Part::Limit],
    },
    Trial {
        button: "a step too long at depth",
        caption: r"With $\eta = 0.55$, $2/\eta = 3.64$ is below the sharpness of the four-layer floor's flattest point, 4: no point of the floor can hold descent. From the balanced start of weights 0.3, descent waits much as the flow does (half-way at step 11, $t = 6.05$; the flow at 5.24), then hops for ever between two balanced points, every weight 0.932 and then 1.041 (products 0.755 and 1.18), either side of the floor. With the same step and the same size of weights, one, two and three layers settle (their floors' flattest points have $S = 1$, 2 and 3), and five to eight are still moving after 50 000 steps. What a step too long does near a floor is the subject of the scene on two weights too sharp to stay.",
        set: setting(4, 1.0, 0.55, Kind::Balanced, 0.3, [0.3, 0.3]),
        lens: Lens::Sharp,
        needs: &[Part::Limit, Part::Floor],
    },
    Trial {
        button: "several modes",
        caption: r"A target map with three modes, $s = 3$, 1.5 and 0.75, learned by four layers of $3 \times 3$ matrices from a start lined up with its modes and balanced, every weight 0.3: each mode moves as a row of four numbers of its own with slope $s_k$, from strength $0.3^4 = 0.0081$. The flow has them half-way at $t = 1.80$, 3.54 and 6.92, each about twice as late as the one before (for a small start the wait is near $w_0^{-(L-2)}/((L-2)s_k)$: 1.85, 3.70, 7.41); descent ($\eta = 0.05$) at steps 38, 73 and 140. Two layers from the same size (grey): 0.58, 0.92 and 1.33, closer together. The flow from a random start of the same overall size (light blue, seed 1) begins with its product's three singular values far apart, 0.015, 0.0024 and $3.5 \times 10^{-5}$, and its modes are half-way at 2.85, 9.55 and 71.7: the weakest about ten times as late as from the lined-up start.",
        set: setting(4, 1.0, 0.05, Kind::Balanced, 0.3, [0.3, 0.3]),
        lens: Lens::Modes,
        needs: &[Part::Guides],
    },
];

/// The experiment the scene opens with.
const OPENING: usize = 0;

/// How long a hand must rest before what waits for it (the scan, the modes, the charts'
/// ranges) is done.
const HAND_REST: f64 = 0.25;
/// How fast the two moving points follow where the film has them: each of two eases
/// covers two thirds of the way in this many seconds; and how fast they glide to where
/// it has them after it has jumped.
const DOTS_FOLLOW: f64 = 0.035;
const CATCH_UP: f64 = 0.1;

// ----- where things go ---------------------------------------------------------------------------

/// Where everything goes in a window, in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    /// A phone's: everything one under another, in smaller type.
    narrow: bool,
    /// Room for the slice alone (the heading and the slice).
    compact: bool,
    /// Text sizes: headings, words, small print.
    big: f32,
    text: f32,
    small: f32,
    /// The heading's top-left corner, and how wide it may be.
    head: Vec2,
    head_width: f32,
    /// The slice (its square), and the bars of the weights.
    plane: Rect,
    bars: Rect,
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
        let (left, below) = (if narrow { 30.0 } else { 36.0 }, if narrow { 18.0 } else { 22.0 });
        let mut lay = Layout { view, narrow, compact: false, big, text, small, head: Vec2::new(side, top), head_width: view.x - 2.0 * side, plane: none, bars: none, film: [none; 3], tabs: [none; 7], lens: none };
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
            // the slice on top, the bars under it, then the film's buttons, the tabs in
            // two rows, and the lens
            let x1 = view.x - side;
            let y0 = top + head_h;
            let bh = (0.09 * tall).clamp(50.0, 90.0);
            let rest = below + 18.0 + bh + 22.0 + 6.0 + 30.0 + 56.0 + 180.0;
            let s = (x1 - side - left).min(0.42 * tall).min(view.y - y0 - rest).max(60.0);
            let x0 = side + left + ((x1 - side - left - s) * 0.5).max(0.0);
            lay.plane = r(x0, y0, x0 + s, y0 + s);
            let by = lay.plane.1.y + below + 20.0;
            lay.bars = r(side + left, by, x1, by + bh);
            let fy = lay.bars.1.y + 22.0;
            let film = row(side, x1, fy, 24.0, 3, 4.0);
            lay.film = [get(&film, 0), get(&film, 1), get(&film, 2)];
            let ty = fy + 24.0 + 6.0;
            let first = row(side, x1, ty, 22.0, 4, 4.0);
            let second = row(side, x1, ty + 26.0, 22.0, 3, 4.0);
            lay.tabs = [get(&first, 0), get(&first, 1), get(&first, 2), get(&first, 3), get(&second, 0), get(&second, 1), get(&second, 2)];
            lay.lens = r(side, ty + 26.0 + 22.0 + 8.0, x1, view.y - 6.0);
            lay.head_width = x1 - side;
            return lay;
        }
        // the slice on the left with the bars under it; on the right, the film's
        // buttons, the tabs and the lens
        let y0 = top + head_h + 8.0;
        let avail = view.y - y0 - below - 10.0;
        let bh = (0.2 * avail).clamp(70.0, 150.0);
        let s = (avail - bh - 44.0).min(0.5 * view.x - side - left - 16.0).max(80.0);
        lay.plane = r(side + left, y0, side + left + s, y0 + s);
        lay.head_width = s + left;
        let by = lay.plane.1.y + below + 26.0;
        lay.bars = r(side + left, by, side + left + s, (by + bh).min(view.y - below - 6.0));
        let (rx0, rx1) = (lay.plane.1.x + 34.0, view.x - side);
        let film = row(rx0, rx1, top, 26.0, 3, 6.0);
        lay.film = [get(&film, 0), get(&film, 1), get(&film, 2)];
        let ty = top + 26.0 + 12.0;
        // (one row of seven tabs where they fit, else two)
        let one = (rx1 - rx0 - 6.0 * 4.0) / 7.0 >= 104.0;
        if one {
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

pub struct ProdL {
    /// What is asked for, and the runs it makes (`run_id` counts them).
    set: Setting,
    run: Run,
    run_id: u64,
    lens: Lens,
    look: Look,
    /// The film: the time shown, from 0 to the run's horizon.
    film: Film,
    /// The setting as drawn: its numbers glide to a new one asked for by a button.
    shown: plot::Glide,
    /// A button's setting is gliding in: the runs are shown, and played, once it is there.
    waiting: bool,
    /// What the lenses need beyond the run: the sharpness along it (a slice at a time),
    /// every depth (at once: it is quick), the scan of steps and the modes (a slice at a
    /// time).
    sharps: Sharps,
    depths: Depths,
    scan: Scan,
    modes: Modes,
    /// The scene's clock (seconds of real time), and when a hand last moved a setting.
    clock: f64,
    hand_at: f64,
    /// Descent's weights and the flow's, as drawn, following where the film has them
    /// through two eases.
    drawn: [Vec<f64>; 2],
    between: [Vec<f64>; 2],
    /// The film's time as drawn (the line of "now" on the charts), following it the same way.
    time_drawn: [f64; 2],
    /// The film has jumped (a hand moved a setting, it started again): the points glide
    /// to where it has them more slowly than they follow it as it plays.
    catching: bool,
    ink: Drawing,
}

/// What is drawn, gliding to what it shows.
#[derive(Clone, Debug, Default)]
struct Drawing {
    /// The charts' ranges (see `ProdL::goal`).
    ranges: plot::Glide,
    ranges_moving: bool,
    axes: [Axis; 14],
    labels: [Labels; 4],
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
const L_BARS: usize = 1;
const L_TOP: usize = 2;
const L_LOW: usize = 3;

impl ProdL {
    fn new() -> ProdL {
        let t = &TRIALS[OPENING];
        let set = t.set.kept();
        let run = Run::new(set);
        let mut film = Film::new(run.horizon, FILM_SECONDS);
        film.play();
        let start = run.w0.clone();
        let mut s = ProdL {
            set,
            lens: t.lens,
            look: Look::FULL,
            film,
            shown: plot::Glide::default(),
            waiting: false,
            sharps: Sharps::default(),
            depths: Depths::new(&set),
            scan: Scan::new(&set),
            modes: Modes::new(&set),
            clock: 0.0,
            hand_at: f64::NEG_INFINITY,
            drawn: [start.clone(), start.clone()],
            between: [start.clone(), start],
            time_drawn: [0.0; 2],
            catching: false,
            ink: Drawing::default(),
            run,
            run_id: 1,
        };
        s.shown.snap(&set.numbers());
        let goal = s.goal();
        s.ink.ranges.snap(&goal);
        s
    }

    /// Set up experiment `k` of `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        for part in t.needs {
            match part {
                Part::Levels => self.look.levels = true,
                Part::Floor => self.look.floor = true,
                Part::Limit => self.look.limit = true,
                Part::Kept => self.look.kept = true,
                Part::Names => self.look.names = true,
                Part::Bars => self.look.bars = true,
                Part::Guides => self.look.guides = true,
            }
        }
        // (every experiment is about the two runs)
        (self.look.descent, self.look.flow) = (true, true);
        self.ask(t.set, t.lens);
    }

    fn new_run(&mut self) {
        self.run = Run::new(self.set);
        self.run_id += 1;
    }

    /// A setting asked for by a button: it glides in, and then its film plays.
    fn ask(&mut self, set: Setting, lens: Lens) {
        let set = set.kept();
        let layers_changed = set.layers != self.set.layers;
        self.set = set;
        self.new_run();
        self.lens = lens;
        self.film = Film::new(self.run.horizon, FILM_SECONDS);
        self.waiting = true;
        self.hand_at = f64::NEG_INFINITY;
        if layers_changed {
            self.snap_points();
        }
    }

    /// A setting moved by hand: at once, and the whole run shown (play shows it again
    /// from the start).
    fn hand(&mut self, set: Setting) {
        let set = set.kept();
        if set == self.set {
            return;
        }
        let layers_changed = set.layers != self.set.layers;
        self.set = set;
        self.new_run();
        self.shown.snap(&set.numbers());
        self.film = Film::new(self.run.horizon, FILM_SECONDS);
        self.film.seek(self.run.horizon);
        self.waiting = false;
        self.hand_at = self.clock;
        self.catching = true;
        if layers_changed {
            self.snap_points();
        }
    }

    /// The moving points at once where the film has them (when the number of weights
    /// changes, there is nothing to glide from).
    fn snap_points(&mut self) {
        let to = self.targets();
        self.drawn = to.clone();
        self.between = to;
    }

    fn hand_moving(&self) -> bool {
        self.clock - self.hand_at < HAND_REST
    }

    /// The setting as drawn.
    fn shown(&self) -> Setting {
        self.set.with_numbers(&self.shown.shown)
    }

    /// The time the film shows.
    fn now(&self) -> f64 {
        if self.waiting {
            0.0
        } else {
            self.film.at()
        }
    }

    /// Where the film has descent's weights and the flow's.
    fn targets(&self) -> [Vec<f64>; 2] {
        if self.waiting {
            let s = self.shown().start();
            return [s.clone(), s];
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
            self.ink.halves_moving = self.ink.halves.follow(&[a as f32, b as f32], real_dt, false);
        } else {
            self.ink.halves.snap(&halves.map(|h| h.unwrap_or(0.0) as f32));
            self.ink.halves_moving = false;
        }
        let resting = !self.hand_moving();
        // (what the lens shown needs is worked out for the setting asked for, while a new
        // one glides in too, once a hand has rested)
        if resting {
            let s = self.set;
            let budget = crate::clock::Budget::new(0.003);
            match self.lens {
                // (every depth at once: a few milliseconds)
                Lens::Depth if self.depths.key != Depths::key_of(&s) => self.depths = Depths::new(&s),
                Lens::Sharp => {
                    if self.sharps.run != self.run_id {
                        self.sharps = Sharps { run: self.run_id, ..Sharps::default() };
                    }
                    self.sharps.work(&self.run, &budget);
                }
                Lens::Steps => {
                    if self.scan.key != Scan::key_of(&s) {
                        self.scan = Scan::new(&s);
                    }
                    self.scan.work(&s, &budget);
                }
                Lens::Modes => {
                    if self.modes.key != Modes::key_of(&s) {
                        self.modes = Modes::new(&s);
                    }
                    self.modes.work(&budget);
                }
                _ => {}
            }
        }
        let goal = self.goal();
        self.ink.ranges_moving = resting && self.ink.ranges.follow(&goal, real_dt, false);
        // the two points, and the time, follow where the film has them
        let to = self.targets();
        if to[0].len() != self.drawn[0].len() || to[1].len() != self.drawn[1].len() {
            self.drawn = to.clone();
            self.between = to.clone();
        }
        let tau = if self.catching { CATCH_UP } else { DOTS_FOLLOW };
        let k = 1.0 - (-(real_dt.max(0.0) as f64) / tau).exp();
        let mut apart = 0.0f64;
        for i in 0..2 {
            for d in 0..to[i].len() {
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
            (self.drawn, self.between, self.time_drawn) = (to.clone(), to, [t; 2]);
            if !self.hand_moving() {
                self.catching = false;
            }
        }
    }

    fn dots_moving(&self) -> bool {
        let to = self.targets();
        self.drawn != to || self.between != self.drawn || self.time_drawn != [self.now(); 2]
    }

    /// Is what the lens shown needs still being worked out (or waiting for the hand to rest)?
    fn working(&self) -> bool {
        let s = self.set;
        match self.lens {
            Lens::Sharp => !(self.sharps.run == self.run_id && self.sharps.done(&self.run)),
            Lens::Steps => !(self.scan.key == Scan::key_of(&s) && self.scan.done()),
            Lens::Depth => self.depths.key != Depths::key_of(&s),
            Lens::Modes => !(self.modes.key == Modes::key_of(&s) && self.modes.done()),
            _ => false,
        }
    }

    fn at_rest(&self) -> bool {
        !self.waiting && !self.film.playing && !self.dots_moving() && !self.ink.ranges_moving && !self.ink.labels_moving && !self.ink.halves_moving && !self.working() && !self.hand_moving()
    }

    /// The charts' ranges as they should be for the setting asked for (see `R_…`).
    fn goal(&self) -> [f32; RANGES] {
        let mut out = [0.0f32; RANGES];
        for (o, v) in out.iter_mut().zip(self.run.ranges.iter()) {
            *o = *v as f32;
        }
        // (the sharpness: as high as it is found to go along the runs, once worked out)
        if self.sharps.run == self.run_id && self.sharps.done(&self.run) {
            let most = self.sharps.desc.iter().chain(&self.sharps.flow).copied().filter(|v| v.is_finite() && *v < 1e4).fold(0.0f64, f64::max);
            out[R_SHARP] = out[R_SHARP].max((1.08 * most) as f32);
        }
        let t = self.depths.time_range(self.set.c);
        let h = self.depths.half_range();
        out[R_DEPTH_T] = t[0] as f32;
        out[R_DEPTH_T + 1] = t[1] as f32;
        out[R_DEPTH_H] = h[0] as f32;
        out[R_DEPTH_H + 1] = h[1] as f32;
        let mut s = self.set.slopes;
        s.sort_by(|x, y| y.total_cmp(x));
        let mine = Modes::key_of(&self.set) == self.modes.key;
        let t = if mine { self.modes.time_range() } else { [self.ink.ranges.get(R_MODES) as f64, self.ink.ranges.get(R_MODES + 1) as f64] };
        out[R_MODES] = t[0] as f32;
        out[R_MODES + 1] = t[1].max(t[0] + 0.5) as f32;
        out[R_MODES + 2] = (1.12 * s[0]) as f32;
        out
    }

    /// The ranges the axes take their ticks from: those the charts are gliding to, or
    /// while a hand moves a setting (and the ranges hold still), the ranges as they are.
    fn axes_goal(&self) -> [f32; RANGES] {
        if self.hand_moving() {
            let mut out = [0.0f32; RANGES];
            for (i, o) in out.iter_mut().enumerate() {
                *o = self.ink.ranges.get(i);
            }
            out
        } else {
            self.goal()
        }
    }

    /// A chart's range of values, as drawn and as it is gliding to.
    fn range(&self, lo: usize, hi: usize) -> ([f64; 2], [f64; 2]) {
        let goal = self.axes_goal();
        let now = |i: usize| self.ink.ranges.get(i) as f64;
        ([now(lo), now(hi)], [goal[lo] as f64, goal[hi] as f64])
    }
}

// ----- kinds of line and dot, and drawing helpers -------------------------------------------------

use plot::{AXES, BUTTONS, CURVES, MARKS, OWN};

/// The kinds of line whose number of points changes, each on its own: the loss's level
/// lines, the floor, the curve the flow keeps (dashed) and descent's now, the flow
/// (dashed) and descent in the slice, descent's curves on the charts, guides across the
/// charts, the labels' leaders, the comparisons on the charts, the arrows at the
/// origin, the scan's marks, the bars.
const LEVELS: u8 = OWN;
const FLOOR: u8 = OWN + 1;
const KEPT_K: u8 = OWN + 2;
const KEPT_NOW: u8 = OWN + 3;
const FLOW_K: u8 = OWN + 4;
const DESC_K: u8 = OWN + 5;
const DESC_CHART: u8 = OWN + 6;
const GUIDES: u8 = OWN + 7;
const LEADERS: u8 = OWN + 8;
const COMPARE: u8 = OWN + 9;
const ARROWS: u8 = OWN + 10;
const SCAN_K: u8 = OWN + 11;
const BARS_K: u8 = OWN + 12;
const LEADERS2: u8 = OWN + 13;
/// The kinds of dot: descent's iterates in the slice, the two moving points, single
/// marks, the charts' points.
const D_ITER: u8 = 0;
const D_MOVING: u8 = 1;
const D_MARK: u8 = 2;
const D_CHART: u8 = 3;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, BUTTONS, LEVELS, FLOOR, KEPT_K, KEPT_NOW, FLOW_K, DESC_K, DESC_CHART, GUIDES, LEADERS, COMPARE, ARROWS, SCAN_K, BARS_K, LEADERS2],
        &[CURVES],
        &[D_ITER, D_MOVING, D_MARK, D_CHART],
    );
}

/// Somewhere off the picture: what is not drawn this frame waits here, unseen, keeping
/// its place in its batch.
const AWAY: Vec2 = Vec2::new(-4000.0, -4000.0);

/// A line through screen points, each with how much it is seen (0 to 1), in the batch of
/// `kind`: always as many points as given, so that the batch keeps its count. A point
/// that is not a number is a gap: it waits, unseen, where the line last was, and the line
/// is broken there.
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

/// The same line as exactly `n` points spread evenly along its length on the screen, and
/// dashed: lit for DASH_ON of every DASH pixels along it. Always `n` points, so the batch
/// keeps its count however the line lies; the dashes slide along with it as it changes.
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

/// The same line as exactly `n` points spread evenly along its length, solid.
fn even_line(f: &mut Frame, kind: u8, pts: &[(Vec2, f32)], n: usize, width: f32, color: Color) {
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
        let seen = if a.0.is_finite() && b.0.is_finite() { a.1 + (b.1 - a.1) * t } else { 0.0 };
        out.push((a.0.lerp(b.0, t), seen));
    }
    seen_line(f, kind, &out, width, color);
}

/// The dashes: so many pixels to a dash and its gap, and the dash's share.
const DASH: f32 = 9.0;
const DASH_ON: f32 = 5.5;

/// A line of `n` points off the picture, in the batch of `kind`.
fn away_line(f: &mut Frame, kind: u8, n: usize) {
    seen_line(f, kind, &vec![(AWAY, 0.0); n.max(2)], 1.0, Color::CLEAR);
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
/// flattest the floor gets to the sharpest seen in the slice (`lo` to `hi`): dark where
/// flat, bright where sharp (as in `prod1`).
fn sharp_color(s: f64, lo: f64, hi: f64) -> Color {
    let k = sharp_share(s, lo, hi);
    Color::hex(0x6B3A12).mix(CURVATURE, k).mix(Color::hex(0xFFE2C0), (k - 0.7).max(0.0) * 2.0)
}

/// Where `s` lies on that scale, from 0 to 1 (by its square root).
fn sharp_share(s: f64, lo: f64, hi: f64) -> f32 {
    if !(s.is_finite() && hi > lo) {
        return 0.0;
    }
    (((s - lo) / (hi - lo)).clamp(0.0, 1.0).sqrt()) as f32
}

/// A number for the words: three significant figures (a power of ten in a formula
/// where it is very small or large).
fn n3(v: f64) -> String {
    num_sig(v, 3)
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

/// A row of weights, written $(w_1, …)$ to two places.
fn point(w: &[f64]) -> String {
    tuple(w, 2)
}

/// Descent's path in the slice is drawn through this many points (spread evenly along
/// it), and dots at its first ITER_DOTS steps.
const PATH_POINTS: usize = 1600;
const ITER_DOTS: usize = 400;

/// Steps at least this many pixels wide on a chart are drawn each as itself; narrower,
/// a column of pixels at a time.
const STEP_PX: f64 = 3.0;

/// The levels of the loss's level lines: the products a ± d.
const LEVEL_D: [f64; 6] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
/// Points along each level line, and along each branch of the floor.
const LEVEL_PTS: usize = 48;
const FLOOR_PTS: usize = 96;

/// The points (u, v) of the slice where the product u·v^{L−1} is q, on the side where v
/// has the sign `side`, as far as the picture reaches (|u| to 1.3W, √(L − 1)·|v| to 1.3W):
/// `n` of them, by |v| evenly in its logarithm. For q = 0, the two half-axes of that side.
fn level_points(layers: usize, q: f64, side: f64, n: usize) -> Vec<[f64; 2]> {
    let reach = 1.3 * W;
    let lift = lift(layers);
    let n = n.max(2);
    let m = layers.max(2) as i32 - 1;
    let sign = if side < 0.0 { -1.0 } else { 1.0 };
    if q == 0.0 || !q.is_finite() {
        return (0..n)
            .map(|i| {
                let s = i as f64 / (n - 1) as f64;
                if s < 0.5 {
                    [reach * (1.0 - 2.0 * s), 0.0]
                } else {
                    [0.0, sign * reach / lift * (2.0 * s - 1.0)]
                }
            })
            .collect();
    }
    let lo = (q.abs() / reach).powf(1.0 / m as f64).max(1e-6);
    let hi = (reach / lift).max(lo * 1.001);
    let (l0, l1) = (lo.ln(), hi.ln());
    (0..n)
        .map(|i| {
            let s = i as f64 / (n - 1) as f64;
            let v = sign * (l0 + (l1 - l0) * s).exp();
            [q / v.powi(m), v]
        })
        .collect()
}

/// Points of the curve u² − v² = δ through the point (u, v) of the slice (the branch it
/// is on), `n` of them, out beyond the picture: what the flow from it never leaves (as
/// `prod1`'s curve w₁² − w₂² = δ).
fn kept_curve(w: [f64; 2], n: usize, reach: f64) -> Vec<[f64; 2]> {
    let n = n.max(2);
    let d = w[0] * w[0] - w[1] * w[1];
    if !d.is_finite() {
        return vec![[f64::NAN; 2]; n];
    }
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

/// A run's weights as a point of the slice's picture: (w₁, √(L − 1)·v) with v the mean
/// of the others (they are all equal for a start in the slice); one layer: (w₁, 0).
fn in_picture(w: &[f64]) -> [f64; 2] {
    let n = w.len();
    if n <= 1 {
        return [w.first().copied().unwrap_or(f64::NAN), 0.0];
    }
    let v = w[1..].iter().sum::<f64>() / (n - 1) as f64;
    [w[0], lift(n) * v]
}

impl Scene for ProdL {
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
        Some("cyan dot: drag the start in the slice    yellow dot on the sharpness chart: drag the step    buttons over the picture: click")
    }

    fn link(&self) -> Option<String> {
        let opening = &TRIALS[OPENING];
        if self.set == opening.set.kept() && self.lens == opening.lens && self.look == Look::FULL {
            return None;
        }
        let s = &self.set;
        let mut out = format!(
            "L={}&a={}&c={}&eta={}&start={}&w={}&uv={},{}&sp={}&seed={}&by={}&s={},{},{}&lens={}",
            s.layers,
            s.a,
            s.c,
            s.eta,
            s.kind.tag(),
            s.size,
            s.uv[0],
            s.uv[1],
            s.spread,
            s.seed,
            if s.by_product { "p" } else { "w" },
            s.slopes[0],
            s.slopes[1],
            s.slopes[2],
            self.lens.tag()
        );
        let look = self.look.tag();
        if !look.is_empty() {
            out.push_str(&format!("&look={look}"));
        }
        Some(out)
    }

    fn open_link(&mut self, state: &str) {
        let mut s = self.set;
        let mut lens = self.lens;
        let mut look = Look::FULL;
        for part in state.split('&') {
            let Some((key, value)) = part.split_once('=') else { continue };
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            let pair = || -> Option<[f64; 2]> {
                let (x, y) = value.split_once(',')?;
                Some([x.parse::<f64>().ok()?, y.parse::<f64>().ok()?])
            };
            match key {
                "L" => s.layers = value.parse::<usize>().unwrap_or(s.layers),
                "a" => s.a = number.unwrap_or(s.a),
                "c" => s.c = number.unwrap_or(s.c),
                "eta" => s.eta = number.unwrap_or(s.eta),
                "start" => s.kind = Kind::ALL.into_iter().find(|k| k.tag() == value).unwrap_or(s.kind),
                "w" => s.size = number.unwrap_or(s.size),
                "uv" => s.uv = pair().unwrap_or(s.uv),
                "sp" => s.spread = number.unwrap_or(s.spread),
                "seed" => s.seed = value.parse::<u64>().unwrap_or(s.seed),
                "by" => s.by_product = value == "p",
                "s" => {
                    let parts: Vec<f64> = value.split(',').filter_map(|x| x.parse::<f64>().ok()).collect();
                    if parts.len() == 3 {
                        s.slopes = [parts[0], parts[1], parts[2]];
                    }
                }
                "lens" => lens = Lens::ALL.into_iter().find(|l| l.tag() == value).unwrap_or(lens),
                "look" => look = Look::from_tag(value),
                _ => {}
            }
        }
        self.lens = lens;
        self.look = look;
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
        self.ink.labels_moving = false;
        // (the frame in which the axes' ticks are chosen afresh for new ranges has one
        // more point in their batch, so that `eidos motion` does not take one tick for
        // another)
        let goal = self.axes_goal();
        if goal != self.ink.last_goal {
            self.ink.last_goal = goal;
            plot::line_of(f, AXES, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
        }
        self.heading(f, &lay);
        self.draw_plane(f, &lay);
        if !lay.compact {
            self.draw_bars(f, &lay);
            self.draw_lens(f, &lay);
        }
    }
}

impl ProdL {
    fn plane_plot(lay: &Layout) -> Plot {
        Plot::new(lay.plane, [-W, W], [-W, W])
    }

    /// The buttons over the picture, and the handles: the start in the slice, and 2/η on
    /// the sharpness chart.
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
        let shown = self.shown();
        let plane = Self::plane_plot(lay);
        // the start: in the slice (a balanced start is in it too; dragging makes it a
        // start of the slice); one layer: along w₁
        if let Some(uv) = shown.in_slice().filter(|_| shown.kind != Kind::Own) {
            let lift = lift(shown.layers);
            let at = plane.at(uv[0], if shown.layers == 1 { 0.0 } else { lift * uv[1] });
            if let Some(to) = plot::screen_handle(f, 1, at.max(plane.rect.0).min(plane.rect.1), DESCENT) {
                let to = to.max(plane.rect.0).min(plane.rect.1);
                let (u, y) = (plane.x_at(to.x), plane.y_at(to.y));
                let v = if shown.layers == 1 { self.set.uv[1] } else { y / lift };
                self.hand(Setting { kind: Kind::Slice, uv: [u, v], ..self.set });
            }
        }
        if lay.compact {
            return;
        }
        if self.lens == Lens::Sharp {
            let charts = Self::stacked(lay, 1);
            if let Some(&(_, rect)) = charts.first() {
                let [t_hi, s_hi] = [self.ink.ranges.get(R_T) as f64, self.ink.ranges.get(R_SHARP) as f64];
                let p = Plot::new(rect, [0.0, t_hi], [0.0, s_hi]);
                let limit = 2.0 / shown.eta;
                if limit <= s_hi && self.look.limit {
                    if let Some((_, y)) = p.handle(f, 4, 0.94 * t_hi, limit, LIMIT) {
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
        // (two charts where there is room for two, else the first alone)
        let n = if max.y - min.y < 250.0 { 1 } else { n.max(1) };
        let (title, left, below, gap) = if lay.narrow { (16.0, 30.0, 18.0, 4.0) } else { (20.0, 40.0, 22.0, 10.0) };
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

// ----- words ----------------------------------------------------------------------------------------

impl ProdL {
    /// Where descent ends, in words, from the library's verdict.
    fn fate_words(run: &Run) -> String {
        let ch = run.chain();
        match &run.fate {
            Fate::Settles { at, steps } => format!(r"descent settles after {} steps, where $S = {}$", num_count(*steps), num(ch.floor_sharpness(at), 2)),
            Fate::Stuck { steps, .. } => format!("descent stops after {} steps where the gradient is 0, off the floor", num_count(*steps)),
            Fate::Hops { .. } => "descent hops between two points for ever".to_string(),
            Fate::Wanders { .. } => format!("descent is still moving after {} steps", num_count(MOST)),
            Fate::Escapes { steps } => format!("descent is thrown off after {} steps", num_count(*steps)),
        }
    }

    /// Where the flow ends, in words.
    fn flow_words(run: &Run) -> String {
        if run.on_floor {
            format!(r"the flow ends where $S = {}$", num(run.chain().floor_sharpness(&run.flow_end), 2))
        } else {
            "the flow ends where the gradient is 0, off the floor".to_string()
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
        let (d, w) = (product(run.at(k)), product(&run.flow_at(t)));
        format!(r"$t = {}$: descent after {} steps, product ${}$; the flow, product ${}$", num(t, 2), num_count(k), n3(d), n3(w))
    }

    fn heading(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.shown();
        let long = format!(r"$\ell = \tfrac12 c\,(w_1 \cdots w_L - a)^2$,  $L = {}$,  slope $a = {}$,  $c = {}$,  step $\eta = {}$", s.layers, short(s.a, 2), short(s.c, 2), short(s.eta, 3));
        let mid = format!(r"$L = {}$,  $a = {}$,  $c = {}$,  step $\eta = {}$", s.layers, short(s.a, 2), short(s.c, 2), short(s.eta, 3));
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

// ----- the slice ---------------------------------------------------------------------------------

impl ProdL {
    fn draw_plane(&mut self, f: &mut Frame, lay: &Layout) {
        let p = Self::plane_plot(lay);
        let s = self.shown();
        let (n, a, c, eta) = (s.layers, s.a, s.c, s.eta);
        let lift = lift(n);
        let look = self.look;
        let small = lay.small;
        let ch = Chain::new(a, c);
        let one = n == 1;
        // (a point (u, v) of the slice where it is drawn: (u, √(L − 1)·v))
        let up = |w: [f64; 2]| [w[0], if one { 0.0 } else { lift * w[1] }];
        // the axes: numbers round the square, and the lines through the origin
        if look.numbers {
            self.ink.axes[0].x(f, &p, p.x, "", small);
            self.ink.axes[1].y(f, &p, p.y, "", small);
        }
        // (the lines through the origin go with the numbers)
        let o = p.at(0.0, 0.0);
        let cross = if look.numbers { 0.3 } else { 0.0 };
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, o.y), Vec2::new(p.rect.1.x, o.y), 1.0, pal::DIM.a(cross));
        plot::line_of(f, AXES, Vec2::new(o.x, p.rect.0.y), Vec2::new(o.x, p.rect.1.y), 1.0, pal::DIM.a(if one { 0.0 } else { cross }));
        // the loss's level lines: where the product is a ± d (one layer: marks across the
        // line of w₁ where w₁ is)
        let level = look.level_strength();
        for (k, d) in LEVEL_D.iter().enumerate() {
            for q in [a - d, a + d] {
                for side in [1.0, -1.0] {
                    let color = pal::DIM.a((0.30 - 0.03 * k as f32) * level);
                    if one {
                        let pts: Vec<(Vec2, f32)> = (0..LEVEL_PTS).map(|i| (p.at(q, side * 0.08 * W * i as f64 / (LEVEL_PTS - 1) as f64), if q.abs() <= W { 1.0 } else { 0.0 })).collect();
                        seen_line(f, LEVELS, &pts, 1.0, color);
                    } else {
                        let pts = pressed(&p, level_points(n, q, side, LEVEL_PTS).into_iter().map(|w| (up(w), 1.0)));
                        seen_line(f, LEVELS, &pts, 1.0, color);
                    }
                }
            }
        }
        // the floor, brighter where it is sharper; under it, the stretch where descent can
        // rest, S ≤ 2/η
        let limit = 2.0 / eta;
        let lo = ch.flattest(n);
        let floor_s = |w: [f64; 2]| deepchain::slice_floor_sharpness(n, c, w[0], w[1]);
        // (the sharpest the floor is in the picture: where it leaves it)
        let hi = [1.0, -1.0].iter().flat_map(|side| level_points(n, a, *side, FLOOR_PTS)).filter(|w| w[0].abs() <= W && (lift * w[1]).abs() <= W).map(floor_s).filter(|v| v.is_finite()).fold(lo + 1e-6, f64::max);
        let floor_seen = Look::on(look.floor);
        let band_seen = Look::on(look.limit && look.floor);
        for side in [1.0, -1.0] {
            let floor: Vec<[f64; 2]> = if one { (0..FLOOR_PTS).map(|i| [a, side * 0.1 * W * i as f64 / (FLOOR_PTS - 1) as f64]).collect() } else { level_points(n, a, side, FLOOR_PTS) };
            let band: Vec<(Vec2, f32)> = pressed(
                &p,
                floor.iter().map(|w| {
                    let sh = if one { c } else { floor_s(*w) };
                    (up(*w), ((limit - sh) / (0.03 * limit) + 0.5).clamp(0.0, 1.0) as f32 * band_seen)
                }),
            );
            seen_line(f, FLOOR, &band, 11.0, LIMIT.a(0.22));
            let placed = pressed(&p, floor.iter().map(|w| (up(*w), floor_seen)));
            let colors: Vec<Color> = floor.iter().map(|w| sharp_color(if one { c } else { floor_s(*w) }, lo, hi)).collect();
            let pts: Vec<(Vec3, Color)> = placed.iter().zip(&colors).map(|((q, seen), col)| (f.hud(if q.is_finite() { *q } else { AWAY }), col.a(*seen))).collect();
            let batch = plot::apart(f, FLOOR, false);
            batch.brk();
            for (q, col) in pts {
                batch.push(q, if one { 4.0 } else { 2.8 }, col);
            }
            batch.brk();
        }
        // a tick across the floor at each end of the stretch
        let ends: Vec<[f64; 2]> = if one { Vec::new() } else { deepchain::slice_stretch(n, a, c, limit).into_iter().map(|v| [a / v.powi(n as i32 - 1), v]).collect() };
        for k in 0..4 {
            match ends.get(k).map(|w| up(*w)) {
                Some(w) if plot::within(p.at(w[0], w[1]), p.rect, 0.0) && look.limit && look.floor => {
                    let at = p.at(w[0], w[1]);
                    // (across the floor: along the gradient of u·v^{L−1} in the picture)
                    let v = w[1] / lift;
                    let grad = Vec2::new(v.powi(n as i32 - 1) as f32, -((n as f64 - 1.0) * w[0] * v.powi(n as i32 - 2) / lift) as f32);
                    let d = grad.normalize_or(Vec2::X) * 9.0;
                    plot::line_of(f, FLOOR, at - d, at + d, 2.4, LIMIT);
                }
                _ => plot::line_of(f, FLOOR, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR),
            }
        }
        // the curve the flow keeps to, u² − v² as at the start (for a start in the slice)
        let in_slice = s.in_slice().filter(|_| s.kind != Kind::Own && !one);
        let kept_seen = Look::on(look.kept && in_slice.is_some());
        let start_uv = in_slice.unwrap_or([0.0, 0.0]);
        let kept = pressed(&p, kept_curve(start_uv, 150, 1.5 * W).into_iter().map(|w| (up(w), kept_seen)));
        dashed_even(f, KEPT_K, &kept, 700, 1.5, KEPT.a(0.85));
        // and descent's, where it is now (where a step has changed it)
        let now_uv = {
            let d = &self.drawn[0];
            let v = if d.len() > 1 { d[1..].iter().sum::<f64>() / (d.len() - 1) as f64 } else { 0.0 };
            [d.first().copied().unwrap_or(0.0), v]
        };
        let imb = |w: [f64; 2]| w[0] * w[0] - w[1] * w[1];
        let differs = !self.waiting && kept_seen > 0.0 && (imb(now_uv) - imb(start_uv)).abs() > 0.02 * (0.05 + imb(start_uv).abs());
        // (while it is the start's own, it lies unseen on the start's: rounding would
        // otherwise turn its sign, and its points, over from frame to frame)
        let kept_now = pressed(&p, kept_curve(if differs { now_uv } else { start_uv }, 150, 1.5 * W).into_iter().map(|w| (up(w), if differs { kept_seen } else { 0.0 })));
        seen_line(f, KEPT_NOW, &kept_now, 1.2, KEPT.a(0.45));
        // the origin: for two layers a saddle (the direction that leads away from it, and
        // the one that leads in); for more, the line of w₁, where every other weight is
        // 0 and so is the gradient
        let px = p.width() / (2.0 * W) as f32;
        let (away, into) = if a >= 0.0 { (Vec2::new(1.0, -1.0), Vec2::new(1.0, 1.0)) } else { (Vec2::new(1.0, 1.0), Vec2::new(1.0, -1.0)) };
        let (away, into) = (away.normalize(), into.normalize());
        let len = (0.16 * px).clamp(26.0, 46.0);
        let saddle = if a != 0.0 && n == 2 && look.names { 1.0 } else { 0.0 };
        for sgn in [1.0, -1.0] {
            arrow_of(f, ARROWS, o + away * sgn * 6.0, o + away * sgn * len, 1.4, pal::DIM.mix(pal::TEXT, 0.4).a(saddle));
            arrow_of(f, ARROWS, o + into * sgn * len, o + into * sgn * 6.0, 1.4, pal::DIM.mix(pal::TEXT, 0.4).a(saddle));
        }
        let still = if n >= 3 && look.names { 0.55 } else { 0.0 };
        let still_line: Vec<(Vec2, f32)> = (0..=60).map(|i| (Vec2::new(p.rect.0.x + p.width() * i as f32 / 60.0, o.y), still)).collect();
        dashed_even(f, ARROWS, &still_line, 240, 2.2, pal::WHITE.a(0.5));

        // the two runs (in the slice: a start of every weight its own is not)
        let run = &self.run;
        let t = self.now();
        // (while a setting glides in, the new runs are drawn unseen in their places, so
        // that nothing leaps when they start)
        let show_runs = run.set.kind != Kind::Own || one;
        let flow_seen = Look::on(look.flow);
        let desc_seen = Look::on(look.descent);
        if show_runs {
            let upto = if self.waiting { -2.0 } else { t / run.horizon * FLOW_N as f64 };
            let flow = pressed(&p, (0..=FLOW_N).map(|j| (in_picture(run.flow_record(j)), ((upto - j as f64) + 1.0).clamp(0.0, 1.0) as f32 * flow_seen)));
            dashed_even(f, FLOW_K, &flow, 900, 1.6, FLOW.a(0.9));
            let steps = run.steps().min(run.count() - 1);
            let pts: Vec<(f64, f64)> = (0..=steps).map(|k| in_picture(run.at(k))).map(|w| (w[0], w[1])).collect();
            let shown_steps = if self.waiting { -2.0 } else { t / run.set.eta };
            p.reveal(f, DESC_K, &pts, shown_steps, true, PATH_POINTS, 2.0, DESCENT.a(desc_seen));
            for k in 0..=ITER_DOTS {
                let q = pts[k.min(pts.len() - 1)];
                let seen = if k < pts.len() { ((shown_steps - k as f64) + 1.0).clamp(0.0, 1.0) as f32 } else { 0.0 };
                dot_in(f, D_ITER, p.at(q.0, q.1), p.rect, 4.5, DESCENT.a(0.8 * seen * desc_seen));
            }
        } else {
            away_line(f, FLOW_K, 900);
            away_line(f, DESC_K, PATH_POINTS);
            for _ in 0..=ITER_DOTS {
                dot_in(f, D_ITER, AWAY, p.rect, 1.0, Color::CLEAR);
            }
        }
        // where they are now
        let in_view = run.set.kind != Kind::Own || one;
        let [d, w] = [in_picture(&self.drawn[0]), in_picture(&self.drawn[1])];
        dot_in(f, D_MOVING, if in_view { p.at(d[0], d[1]) } else { AWAY }, p.rect, 11.0, DESCENT.a(desc_seen.max(0.0)));
        dot_in(f, D_MOVING, if in_view { p.at(w[0], w[1]) } else { AWAY }, p.rect, 8.0, FLOW.a(flow_seen));
        // where the flow ends (once the film has got there)
        let done = !self.waiting && self.film.ended();
        let fe = in_picture(&run.flow_end);
        dot_in(f, D_MARK, if in_view { p.at(fe[0], fe[1]) } else { AWAY }, p.rect, 7.0, if done { FLOW.a(0.9 * flow_seen) } else { Color::CLEAR });

        // the names
        let mut labels: Vec<Label> = Vec::new();
        if look.names {
            if let Some(uv) = s.in_slice().filter(|_| s.kind != Kind::Own || one) {
                let w = up(uv);
                let at = p.at(w[0], w[1]);
                labels.push(Label::new(at + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, "start", DESCENT).or(at + Vec2::new(10.0, 8.0), Align2::LEFT_TOP).key("start"));
            }
            if a != 0.0 && n == 2 {
                labels.push(Label::new(o + Vec2::new(-10.0, 12.0), Align2::RIGHT_TOP, "saddle", pal::TEXT.a(0.8)).or(o + Vec2::new(10.0, 12.0), Align2::LEFT_TOP).key("origin"));
            }
            if n >= 3 {
                labels.push(
                    Label::new(Vec2::new(p.rect.0.x + 6.0, o.y + 6.0), Align2::LEFT_TOP, r"gradient 0 all along: $v = 0$", pal::TEXT.a(0.75)).or(Vec2::new(p.rect.0.x + 6.0, o.y - 6.0), Align2::LEFT_BOTTOM).key("origin"),
                );
            }
            if one {
                labels.push(Label::new(p.at(0.0, 0.25 * W), Align2::CENTER_BOTTOM, r"one layer: the only weight is $w_1$, along the line", pal::TEXT.a(0.8)).key("one"));
                if look.floor {
                    let q = p.at(a, 0.0);
                    labels.push(Label::new(q + Vec2::new(0.0, -14.0), Align2::CENTER_BOTTOM, r"the floor: $w_1 = a$", CURVATURE).leader(q).key("floor"));
                }
            } else if look.floor {
                // the floor's name, out along its arm on the right
                let arm = level_points(n, a, 1.0, FLOOR_PTS).into_iter().map(&up).map(|w| p.at(w[0], w[1])).find(|q| plot::within(*q, p.rect, -24.0));
                if let Some(q) = arm {
                    let name = if a == 0.0 { r"the floor: a weight 0".to_string() } else { r"the floor, $w_1 w_2 \cdots w_L = a$".to_string() };
                    labels.push(Label::new(q + Vec2::new(-4.0, -10.0), Align2::RIGHT_BOTTOM, name, CURVATURE).or(q + Vec2::new(-4.0, 10.0), Align2::RIGHT_TOP).key("floor"));
                }
            }
            if look.limit && look.floor {
                if let Some(e) = ends.first().map(|w| up(*w)).filter(|e| plot::within(p.at(e[0], e[1]), p.rect, 0.0)) {
                    let q = p.at(e[0], e[1]);
                    labels.push(Label::new(q + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM, format!(r"$S = 2/\eta = {}$", short(limit, 2)), LIMIT).or(q + Vec2::new(10.0, 10.0), Align2::LEFT_TOP).leader(q).key("limit"));
                }
                if ends.is_empty() && a != 0.0 && !one {
                    let b = up([a.signum() * a.abs().powf(1.0 / n as f64), a.abs().powf(1.0 / n as f64)]);
                    let q = p.at(b[0], b[1]);
                    labels.push(Label::new(q + Vec2::new(10.0, -10.0), Align2::LEFT_BOTTOM, format!(r"no point flat enough: $S \ge {} > 2/\eta$", short(lo, 2)), LIMIT).or(q + Vec2::new(10.0, 10.0), Align2::LEFT_TOP).leader(q).key("limit"));
                }
            }
            if !in_view {
                labels.push(Label::new(p.at(0.0, -0.55 * W), Align2::CENTER_TOP, "this start is not in the slice: see the bars and the charts", pal::TEXT.a(0.85)).key("own"));
            }
            if done && in_view {
                let q = p.at(fe[0], fe[1]);
                let text = if run.on_floor { format!(r"the flow ends: $S = {}$", num(ch_floor(run), 2)) } else { "the flow ends: gradient 0".to_string() };
                labels.push(Label::new(q + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, text, FLOW).or(q + Vec2::new(-10.0, 8.0), Align2::RIGHT_TOP).leader(q).key("flow end"));
                let end_words = match &run.fate {
                    Fate::Settles { at, .. } => Some((in_picture(at), format!(r"descent ends: $S = {}$", num(run.chain().floor_sharpness(at), 2)))),
                    Fate::Stuck { at, .. } => Some((in_picture(at), "descent stops: gradient 0".to_string())),
                    Fate::Hops { b, .. } => Some((in_picture(b), "descent hops for ever".to_string())),
                    Fate::Wanders { at } => Some((in_picture(at), "descent is still moving".to_string())),
                    Fate::Escapes { .. } => None,
                };
                if let Some((at, text)) = end_words {
                    let q = p.at(at[0], at[1]);
                    labels.push(Label::new(q + Vec2::new(-10.0, -8.0), Align2::RIGHT_BOTTOM, text, DESCENT).or(q + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM).leader(q).key("descent end"));
                }
            }
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, o.y - 4.0), Align2::RIGHT_BOTTOM, "$w_1$", pal::DIM).key("w1"));
            if !one {
                let name = if n == 2 { "$w_2$".to_string() } else { format!(r"$\sqrt{{{}}}\,v$: $w_2 = \cdots = w_{} = v$", n - 1, n) };
                labels.push(Label::new(Vec2::new(o.x + 6.0, p.rect.0.y + 2.0), Align2::LEFT_TOP, name, pal::DIM).key("up"));
            }
        }
        let moving = self.ink.labels[L_PLANE].place(f, p.rect, small + 0.5, LEADERS, labels);
        self.ink.labels_moving |= moving;
    }

    // ----- the bars of the weights

    fn draw_bars(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.bars;
        let s = self.shown();
        let n = s.layers;
        let seen = Look::on(self.look.bars);
        let reach = self.ink.ranges.get(R_BARS) as f64;
        let p = Plot::new(lay.bars, [0.0, n as f64], [-reach, reach]);
        if self.look.bars {
            let long = r"the weights now: descent's (bars) and the flow's (white marks); $w_L$ acts first";
            let text = if f.text_size(long, lay.text).x <= max.x - min.x + 30.0 { long } else { r"the weights now; $w_L$ acts first" };
            f.text_px(Vec2::new(min.x - if lay.narrow { 30.0 } else { 36.0 }, min.y - 6.0), text, lay.text, pal::TEXT, Align2::LEFT_BOTTOM);
        }
        if self.look.bars && self.look.numbers && !p.tiny() {
            let goal = self.axes_goal()[R_BARS] as f64;
            self.ink.axes[2].y(f, &p, [-goal, goal], "", lay.small);
        }
        let zero = p.px_y(0.0);
        plot::line_of(f, AXES, Vec2::new(min.x, zero), Vec2::new(max.x, zero), 1.0, pal::DIM.a(0.4 * seen));
        // where a balanced run ends, |a|^{1/L} (and its negative)
        let b = s.a.abs().powf(1.0 / n as f64);
        let guide = self.look.guide_strength() * seen;
        for y in [b, -b] {
            let at = p.px_y(y);
            let line: Vec<(Vec2, f32)> = (0..=40).map(|i| (Vec2::new(min.x + (max.x - min.x) * i as f32 / 40.0, at), if plot::within(Vec2::new(min.x, at), lay.bars, 0.5) { guide } else { 0.0 })).collect();
            dashed_even(f, COMPARE, &line, 160, 1.0, TARGET.a(0.55));
        }
        // the bars, always MAX_L of them (those past L unseen)
        let width = (max.x - min.x) / n.max(1) as f32;
        let [d, w] = [&self.drawn[0], &self.drawn[1]];
        for i in 0..MAX_L {
            let here = i < n;
            let x0 = min.x + width * (i as f32 + 0.2);
            let x1 = min.x + width * (i as f32 + 0.8);
            let dv = if here { d.get(i).copied().unwrap_or(0.0) } else { 0.0 };
            let fv = if here { w.get(i).copied().unwrap_or(0.0) } else { 0.0 };
            let y = p.px_y(dv).max(min.y).min(max.y);
            let col = layer_color(i, n).a(0.75 * seen * Look::on(self.look.descent) * if here { 1.0 } else { 0.0 });
            let (top, bottom) = (y.min(zero), y.max(zero));
            if here && self.look.descent && self.look.bars {
                plot::fill(f, (Vec2::new(x0, top), Vec2::new(x1, bottom.max(top + 0.5))), col);
            }
            let outline = [Vec2::new(x0, zero), Vec2::new(x0, y), Vec2::new(x1, y), Vec2::new(x1, zero)];
            let pts: Vec<(Vec2, f32)> = outline.iter().map(|q| (*q, 1.0)).collect();
            seen_line(f, BARS_K, &pts, 1.2, layer_color(i, n).a(seen * Look::on(self.look.descent) * if here { 1.0 } else { 0.0 }));
            let fy = p.px_y(fv).max(min.y).min(max.y);
            let mark = [(Vec2::new(x0 - 3.0, fy), 1.0), (Vec2::new(x1 + 3.0, fy), 1.0)];
            seen_line(f, BARS_K, &mark, 2.2, FLOW.a(seen * Look::on(self.look.flow) * if here { 1.0 } else { 0.0 }));
        }
        let mut labels = Vec::new();
        if self.look.bars && self.look.names {
            for i in 0..n {
                let x = min.x + width * (i as f32 + 0.5);
                labels.push(Label::new(Vec2::new(x, max.y + 3.0), Align2::CENTER_TOP, format!("$w_{}$", i + 1), layer_color(i, n)).key(("w", i)));
            }

        }
        let room = (min - Vec2::new(0.0, 4.0), max + Vec2::new(0.0, 22.0));
        let moving = self.ink.labels[L_BARS].place(f, room, lay.small, LEADERS2, labels);
        self.ink.labels_moving |= moving;
        if self.look.bars && self.look.guides && s.a != 0.0 && !lay.narrow {
            f.text_px(Vec2::new(min.x, max.y + 22.0), format!(r"green, dashed: $\pm|a|^{{1/L}} = \pm{}$, where a balanced start ends", short(b, 3)), lay.small, TARGET.a(0.8 * guide.max(0.3)), Align2::LEFT_TOP);
        }
    }
}

/// The sharpness of the floor where the flow ends.
fn ch_floor(run: &Run) -> f64 {
    run.chain().floor_sharpness(&run.flow_end)
}

// ----- the lenses ------------------------------------------------------------------------------------

impl Run {
    /// The flow at time t between its records, by the straight line from one to the next
    /// (for drawing only: the words take `flow_at`).
    fn flow_lerp(&self, t: f64) -> Vec<f64> {
        let x = if t.is_finite() { (t / self.horizon * FLOW_N as f64).max(0.0) } else { 0.0 };
        let j = (x.floor() as usize).min(FLOW_N);
        let k = (j + 1).min(FLOW_N);
        let s = (x - j as f64).clamp(0.0, 1.0);
        self.flow_record(j).iter().zip(self.flow_record(k)).map(|(a, b)| a + (b - a) * s).collect()
    }
}

impl ProdL {
    fn draw_lens(&mut self, f: &mut Frame, lay: &Layout) {
        match self.lens {
            Lens::Product => self.lens_product(f, lay),
            Lens::Weights => self.lens_weights(f, lay),
            Lens::Kept => self.lens_kept(f, lay),
            Lens::Sharp => self.lens_sharp(f, lay),
            Lens::Depth => self.lens_depth(f, lay),
            Lens::Steps => self.lens_steps(f, lay),
            Lens::Modes => self.lens_modes(f, lay),
        }
    }

    /// A chart over the runs' shared time, with its title, its axes, and the film's
    /// "now"; `y` its range of values (log₁₀ of them, with `log`) as drawn and as going to.
    #[allow(clippy::too_many_arguments)]
    fn time_chart(&mut self, f: &mut Frame, lay: &Layout, title_at: Vec2, rect: Rect, title: (&str, &str), y: ([f64; 2], [f64; 2]), axis: usize, log: bool, foot: bool) -> Plot {
        let t_hi = self.ink.ranges.get(R_T) as f64;
        let p = Plot::new(rect, [0.0, t_hi], y.0);
        Self::title(f, lay, title_at, title.0, title.1);
        if p.tiny() {
            return p;
        }
        if self.look.numbers {
            let name = if foot { "$t$" } else { "" };
            let t_goal = self.axes_goal()[R_T] as f64;
            self.ink.axes[axis].x(f, &p, [0.0, t_goal], name, lay.small);
            if log {
                self.ink.axes[axis + 1].log_y(f, &p, y.1, "", lay.small);
            } else {
                self.ink.axes[axis + 1].y(f, &p, y.1, "", lay.small);
            }
        }
        self.frame_of(f, &p);
        // the film's now
        let t = self.time_drawn[1];
        let seen = if self.waiting || self.film.ended() { 0.0 } else { 0.3 };
        let x = p.px_x(t).max(p.rect.0.x).min(p.rect.1.x);
        plot::line_of(f, GUIDES, Vec2::new(x, p.rect.0.y), Vec2::new(x, p.rect.1.y), 1.0, pal::WHITE.a(seen));
        p
    }

    /// The axes of a chart over the runs' time, its frame and the film's now: the same as
    /// `time_chart` without the title.
    #[allow(clippy::too_many_arguments)]
    fn time_axes(&mut self, f: &mut Frame, lay: &Layout, p: &Plot, goal_y: [f64; 2], axis: usize, log: bool, foot: bool) -> Plot {
        if self.look.numbers {
            let name = if foot { "$t$" } else { "" };
            let t_goal = self.axes_goal()[R_T] as f64;
            self.ink.axes[axis].x(f, p, [0.0, t_goal], name, lay.small);
            if log {
                self.ink.axes[axis + 1].log_y(f, p, goal_y, "", lay.small);
            } else {
                self.ink.axes[axis + 1].y(f, p, goal_y, "", lay.small);
            }
        }
        self.frame_of(f, p);
        let t = self.time_drawn[1];
        let seen = if self.waiting || self.film.ended() { 0.0 } else { 0.3 };
        let x = p.px_x(t).max(p.rect.0.x).min(p.rect.1.x);
        plot::line_of(f, GUIDES, Vec2::new(x, p.rect.0.y), Vec2::new(x, p.rect.1.y), 1.0, pal::WHITE.a(seen));
        *p
    }

    /// A chart's title: the long words where they fit the lens, else the short.
    fn title(f: &mut Frame, lay: &Layout, at: Vec2, long: &str, short: &str) {
        let room = lay.lens.1.x - at.x;
        let text = if f.text_size(long, lay.text).x <= room { long } else { short };
        f.text_px(at, text, lay.text, pal::TEXT, Align2::LEFT_TOP);
    }

    /// The chart's left and bottom edges, faint, where the numbers are off but something
    /// else is still on (the axes' own lines go with their numbers; a bare picture has
    /// neither).
    fn frame_of(&self, f: &mut Frame, p: &Plot) {
        let (min, max) = p.rect;
        let a = if self.look.numbers || self.look == Look::BARE { 0.0 } else { 0.35 };
        plot::line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(a));
        plot::line_of(f, AXES, min, Vec2::new(min.x, max.y), 1.0, pal::DIM.a(a));
    }

    /// Descent's values at each step (`values[k]` after k steps) as a staircase, each held
    /// for its step, shown as far as the film has got: where the steps are wide on the
    /// screen each step as itself, else four points for each column of pixels (the first,
    /// lowest, highest and last value of the steps in it). With `log`, the chart's x is
    /// log₁₀ of the time. Always as many points, so nothing hops as a hand changes the run.
    #[allow(clippy::too_many_arguments)]
    fn steps_line(&self, f: &mut Frame, p: &Plot, kind: u8, values: &[f64], log: bool, width: f32, color: Color) {
        self.steps_line_to(f, p, kind, values, log, self.now(), width, color);
    }

    /// The same, shown up to the time `now`.
    #[allow(clippy::too_many_arguments)]
    fn steps_line_to(&self, f: &mut Frame, p: &Plot, kind: u8, values: &[f64], log: bool, now: f64, width: f32, color: Color) {
        let cols = p.width().max(1.0).ceil() as usize;
        if self.waiting || p.tiny() || values.is_empty() || !self.look.descent {
            away_line(f, kind, 4 * cols);
            return;
        }
        let eta = self.set.eta;
        let to_t = |x: f64| if log { 10f64.powf(x) } else { x };
        let (left, top, bottom) = (p.rect.0.x, p.rect.0.y, p.rect.1.y);
        let last = values.len() - 1;
        if !log && p.width() as f64 * eta / (p.x[1] - p.x[0]) >= STEP_PX {
            let pts = pressed(
                p,
                values.iter().enumerate().flat_map(|(k, v)| {
                    let seen = if k as f64 * eta <= now + 1e-9 { 1.0 } else { 0.0 };
                    [([k as f64 * eta, *v], seen), ([(k + 1) as f64 * eta, *v], seen)]
                }),
            );
            even_line(f, kind, &pts, 4 * cols, width, color);
            return;
        }
        let mut out: Vec<(Vec2, f32)> = Vec::with_capacity(4 * cols);
        for c in 0..cols {
            let (t0, t1) = (to_t(p.x_at(left + c as f32)), to_t(p.x_at(left + c as f32 + 1.0)));
            let k0 = ((t0 / eta).floor().max(0.0) as usize).min(last);
            let k1 = (((t1 / eta).ceil() as usize).saturating_sub(1)).max(k0).min(last);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in &values[k0..=k1] {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
            let seen = if t0 <= now && t0 <= last as f64 * eta + eta { 1.0 } else { 0.0 };
            let x = left + c as f32 + 0.5;
            for v in [values[k0], lo, hi, values[k1]] {
                let y = p.px_y(v);
                let inside = y.is_finite() && y >= top - 0.5 && y <= bottom + 0.5;
                let y = if y.is_finite() { y.max(top).min(bottom) } else { bottom };
                out.push((Vec2::new(x, y), if inside { seen } else { 0.0 }));
            }
        }
        seen_line(f, kind, &out, width, color);
    }

    /// Descent's values of `g` at each step, as far as the chart reaches.
    fn desc_values(&self, p: &Plot, log: bool, g: impl Fn(&[f64]) -> f64) -> Vec<f64> {
        let reach = if log { 10f64.powf(p.x[1]) } else { p.x[1] };
        let upto = ((reach / self.set.eta).ceil() as usize + 1).min(self.run.count().saturating_sub(1)).min(2 * MOST);
        (0..=upto).map(|k| g(self.run.at(k))).collect()
    }

    /// The flow's values of `g`, dashed, across the chart (as far as the run reaches), as
    /// far as the film has got. With `log`, the chart's x is log₁₀ of the time.
    #[allow(clippy::too_many_arguments)]
    fn flow_line(&self, f: &mut Frame, p: &Plot, kind: u8, log: bool, g: impl Fn(&[f64]) -> f64, width: f32, color: Color) {
        if self.waiting || !self.look.flow {
            away_line(f, kind, 700);
            return;
        }
        let run = &self.run;
        let n = CHART_FLOW_N;
        let now = self.now();
        let pts = pressed(
            p,
            (0..=n).map(|j| {
                let x = p.x[0] + (p.x[1] - p.x[0]) * j as f64 / n as f64;
                let t = if log { 10f64.powf(x) } else { x };
                let seen = if t <= now + 1e-12 && t <= run.horizon * (1.0 + 1e-9) { 1.0 } else { 0.0 };
                ([x, g(&run.flow_lerp(t.min(run.horizon)))], seen)
            }),
        );
        dashed_even(f, kind, &pts, 700, width, color);
    }

    fn lens_product(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 2);
        let (prod, loss) = (self.range(R_PROD, R_PROD + 1), self.range(R_LOSS, R_LOSS + 1));
        let s = self.shown();
        let a = s.a;
        let guide = self.look.guide_strength();
        let (half_flow, half_desc, eta, ch) = (self.run.half_flow, self.run.half_desc, self.run.set.eta, self.run.chain());
        if let Some(&(title, rect)) = charts.first() {
            let p = self.time_chart(f, lay, title, rect, (r"the product $w_1 \cdots w_L$: descent's at each step, the flow's (dashed)", r"the product $w_1 \cdots w_L$"), prod, 4, false, false);
            p.hline(f, CURVES, a, 1.6, TARGET.a(0.8 * guide), false);
            p.hline(f, CURVES, 0.5 * a, 1.0, TARGET.a(0.5 * guide), true);
            // two layers from the start the depths are compared from
            let two = self.set.compared_size(2).filter(|_| self.set.layers != 2);
            let reference: Vec<([f64; 2], f32)> = (0..=200)
                .map(|j| {
                    let t = p.x[1] * j as f64 / 200.0;
                    let v = two.map_or(f64::NAN, |w| {
                        let p0 = a.signum() * w * w;
                        a / (1.0 + (a / p0 - 1.0) * (-2.0 * s.c * a * t).exp())
                    });
                    ([t, v], if two.is_some() && !self.waiting { guide } else { 0.0 })
                })
                .collect();
            let reference = pressed(&p, reference);
            even_line(f, COMPARE, &reference, 400, 1.3, pal::DIM.mix(pal::TEXT, 0.3));
            let values = self.desc_values(&p, false, product);
            self.steps_line(f, &p, DESC_CHART, &values, false, 1.8, DESCENT);
            self.flow_line(f, &p, FLOW_K, false, product, 1.6, FLOW);
            // when each is half-way, and the comparison's name
            let done = !self.waiting;
            let t = self.now();
            let mut labels = Vec::new();
            if self.look.names && self.look.guides {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(a) - 3.0), Align2::RIGHT_BOTTOM, format!("the slope $a = {}$", short(a, 2)), TARGET).key("a"));
                if let (Some(w), true) = (two, done) {
                    let p0 = a.signum() * w * w;
                    let th = ((a / p0 - 1.0).ln() / (2.0 * s.c * a)).max(0.0);
                    let at = p.at(th.min(p.x[1]), 0.5 * a);
                    let words = if self.set.by_product { "two layers, the same product" } else { "two layers, the same size of weights" };
                    labels.push(Label::new(at + Vec2::new(-8.0, -10.0), Align2::RIGHT_BOTTOM, words, pal::DIM.mix(pal::TEXT, 0.5)).or(at + Vec2::new(8.0, -10.0), Align2::LEFT_BOTTOM).leader(at).key("two"));
                }
            }
            let half = |when: Option<f64>| when.filter(|h| done && *h <= t + 1e-9);
            let hf = half(half_flow).filter(|_| self.look.flow);
            let hd = half(half_desc.map(|k| k as f64 * eta)).filter(|_| self.look.descent);
            for (k, (when, color)) in [(hf, FLOW), (hd, DESCENT)].into_iter().enumerate() {
                let x = when.map_or(AWAY.x, |_| p.px_x(self.ink.halves.get(k) as f64));
                let y = p.px_y(0.5 * a);
                plot::line_of(f, GUIDES, Vec2::new(x, y - 7.0), Vec2::new(x, y + 7.0), 2.0, color.a(if when.is_some() { 1.0 } else { 0.0 }));
                if let (Some(h), true) = (when, self.look.names) {
                    let text = if k == 0 { format!(r"half-way: $t = {}$", num(h, 2)) } else { format!(r"descent: $t = {}$", num(h, 2)) };
                    let at = Vec2::new(x, y);
                    labels.push(if k == 0 {
                        Label::new(at + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, text, color).or(at + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP).key("half flow")
                    } else {
                        Label::new(at + Vec2::new(6.0, 6.0), Align2::LEFT_TOP, text, color).or(at + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM).key("half descent")
                    });
                }
            }
            let moving = self.ink.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
            self.ink.labels_moving |= moving;
        }
        if let Some(&(title, rect)) = charts.get(1) {
            let p = self.time_chart(f, lay, title, rect, (r"the loss $\ell$ (logarithmic)", r"the loss $\ell$"), loss, 6, true, true);
            let log = |w: &[f64]| ch.loss(w).max(1e-300).log10();
            let values = self.desc_values(&p, false, log);
            self.steps_line(f, &p, DESC_CHART, &values, false, 1.8, DESCENT);
            self.flow_line(f, &p, FLOW_K, false, log, 1.6, FLOW);
            // the origin's loss, ½ca², where learning waits
            let waits = 0.5 * ch.scale * ch.target * ch.target;
            if waits > 0.0 {
                p.hline(f, CURVES, waits.log10(), 1.0, pal::DIM.a(0.6 * guide), true);
            }
        }
    }

    fn lens_weights(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let range = self.range(R_W, R_W + 1);
        let n = self.set.layers;
        let guide = self.look.guide_strength();
        if let Some(&(title, rect)) = charts.first() {
            let title_words = if n == 1 { r"the weight $w_1$ (descent's solid, the flow's dashed)".to_string() } else { format!(r"the weights $w_1$ (blue) to $w_{n}$ (pink, acting first): descent's solid, the flow's dashed") };
            let p = self.time_chart(f, lay, title, rect, (&title_words, "the weights over time"), range, 4, false, true);
            p.hline(f, CURVES, 0.0, 1.0, pal::DIM.a(0.4), false);
            let b = self.set.a.abs().powf(1.0 / n as f64);
            p.hline(f, CURVES, b, 1.0, TARGET.a(0.5 * guide), true);
            p.hline(f, CURVES, -b, 1.0, TARGET.a(0.5 * guide), true);
            for i in 0..MAX_L {
                let here = i < n;
                let values = if here { self.desc_values(&p, false, |w| w[i]) } else { Vec::new() };
                self.steps_line(f, &p, DESC_CHART, &values, false, 1.6, layer_color(i, n));
                if here {
                    self.flow_line(f, &p, FLOW_K, false, |w| w[i], 1.4, layer_color(i, n).mix(pal::WHITE, 0.4));
                } else {
                    away_line(f, FLOW_K, 700);
                }
            }
            let mut labels = Vec::new();
            if self.look.names && !self.waiting {
                for i in 0..n {
                    let w = self.run.at(self.run.steps())[i];
                    labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(w)), Align2::RIGHT_BOTTOM, format!("$w_{}$", i + 1), layer_color(i, n)).or(Vec2::new(p.rect.1.x - 4.0, p.px_y(w)), Align2::RIGHT_TOP).key(("w", i)));
                }
            }
            let moving = self.ink.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
            self.ink.labels_moving |= moving;
        }
    }

    fn lens_kept(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 2);
        let n = self.set.layers;
        let shade = |i: usize| KEPT.mix(pal::WHITE, 0.45 * i as f32 / (MAX_L - 1) as f32);
        let start = differences(&self.run.w0);
        // (where there is room for one chart, the change since the start: what shows the
        // difference between the two rules)
        let one = charts.len() == 1;
        for (c, (title, rect)) in charts.iter().take(2).enumerate() {
            let change = c == 1 || one;
            let range = if change { self.range(R_CHANGE, R_CHANGE + 1) } else { self.range(R_DIFF, R_DIFF + 1) };
            let (long, brief) = match (n, change) {
                (1, _) => ("one layer: no difference to keep", "one layer: nothing to keep"),
                (_, false) => (r"the differences $w_i^2 - w_{i+1}^2$: the flow keeps each (dashed), descent's steps change it", r"the differences $w_i^2 - w_{i+1}^2$"),
                (_, true) => (r"how much each has changed since the start: 0 for the flow, steps for descent", "the change since the start"),
            };
            let t_hi = self.ink.ranges.get(R_T) as f64;
            let p = Plot::new(*rect, [0.0, t_hi], range.0);
            Self::title(f, lay, *title, long, brief);
            let p = if p.tiny() { p } else { self.time_axes(f, lay, &p, range.1, 4 + 2 * c, false, true) };
            p.hline(f, CURVES, 0.0, 1.0, pal::DIM.a(0.4), false);
            for i in 0..MAX_L - 1 {
                let here = i + 1 < n;
                let base = if change { start.get(i).copied().unwrap_or(0.0) } else { 0.0 };
                let g = move |w: &[f64]| w[i] * w[i] - w[i + 1] * w[i + 1] - base;
                let values = if here { self.desc_values(&p, false, g) } else { Vec::new() };
                self.steps_line(f, &p, DESC_CHART, &values, false, 1.6, shade(i).mix(DESCENT, 0.35));
                if here {
                    self.flow_line(f, &p, FLOW_K, false, g, 1.4, shade(i));
                } else {
                    away_line(f, FLOW_K, 700);
                }
            }
            let mut labels = Vec::new();
            if self.look.names && !self.waiting {
                for i in 0..n.saturating_sub(1) {
                    let w = if change { self.run.at(self.run.steps())[i].powi(2) - self.run.at(self.run.steps())[i + 1].powi(2) - start[i] } else { start[i] };
                    let at = if change { Vec2::new(p.rect.1.x - 4.0, p.px_y(w)) } else { Vec2::new(p.rect.0.x + 6.0, p.px_y(w)) };
                    let (one, other) = if change { (Align2::RIGHT_BOTTOM, Align2::RIGHT_TOP) } else { (Align2::LEFT_BOTTOM, Align2::LEFT_TOP) };
                    labels.push(Label::new(at + Vec2::new(0.0, -2.0), one, format!("$w_{}^2 - w_{}^2$", i + 1, i + 2), shade(i)).or(at + Vec2::new(0.0, 2.0), other).key(("d", i)));
                }
            }
            let moving = self.ink.labels[L_TOP + c].place(f, p.rect, lay.small, if c == 0 { LEADERS } else { LEADERS2 }, labels);
            self.ink.labels_moving |= moving;
        }
    }

    fn lens_sharp(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let top = self.range(R_SHARP, R_SHARP);
        let ch = self.run.chain();
        let s = self.shown();
        let limit = 2.0 / s.eta;
        let flattest = ch.flattest(self.set.layers);
        let guide = self.look.guide_strength();
        if let Some(&(title, rect)) = charts.first() {
            let p = self.time_chart(f, lay, title, rect, (r"the sharpness $S$ where each run is, against $\textcolor{yellow}{2/\eta}$", r"the sharpness $S$"), ([0.0, top.0[1]], [0.0, top.1[1]]), 4, false, true);
            let ready = self.sharps.run == self.run_id && self.sharps.done(&self.run);
            if ready {
                self.steps_line(f, &p, DESC_CHART, &self.sharps.desc, false, 1.8, DESCENT);
                // the flow's, record by record
                let n = FLOW_N;
                let now = self.now();
                let pts = pressed(
                    &p,
                    (0..=n).map(|j| {
                        let t = self.run.horizon * j as f64 / n as f64;
                        ([t, self.sharps.flow.get(j).copied().unwrap_or(f64::NAN)], if t <= now + 1e-12 && self.look.flow && !self.waiting { 1.0 } else { 0.0 })
                    }),
                );
                dashed_even(f, FLOW_K, &pts, 700, 1.6, FLOW);
            } else {
                self.steps_line(f, &p, DESC_CHART, &[], false, 1.8, DESCENT);
                away_line(f, FLOW_K, 700);
            }
            p.hline(f, CURVES, limit, 1.8, LIMIT.a(Look::on(self.look.limit)), false);
            p.hline(f, CURVES, flattest, 1.0, CURVATURE.a(0.7 * guide), true);
            let mut labels = Vec::new();
            if self.look.names {
                if self.look.limit {
                    if limit <= top.0[1] {
                        labels.push(Label::new(Vec2::new(p.px_x(0.86 * p.x[1]), p.px_y(limit) - 4.0), Align2::RIGHT_BOTTOM, format!(r"$2/\eta = {}$: descent rests only at or below", short(limit, 2)), LIMIT).key("limit"));
                    } else {
                        labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, format!(r"$2/\eta = {}$, above", short(limit, 2)), LIMIT).key("limit"));
                    }
                }
                if self.look.guides && flattest <= top.0[1] {
                    labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.px_y(flattest) + 3.0), Align2::LEFT_TOP, format!(r"the flattest point of the floor: $L c |a|^{{2 - 2/L}} = {}$", short(flattest, 3)), CURVATURE).key("flattest"));
                }
                if !ready {
                    labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, "working out the sharpness along the runs ...", pal::DIM).key("working"));
                }
                if let (true, true, false) = (self.run.on_floor, self.film.ended(), self.waiting) {
                    let se = ch_floor(&self.run);
                    labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(se) + 4.0), Align2::RIGHT_TOP, format!(r"where the flow ends: $S = {}$", num(se, 2)), FLOW).key("flow end"));
                }
            }
            let moving = self.ink.labels[L_TOP].place(f, p.rect, lay.small, LEADERS, labels);
            self.ink.labels_moving |= moving;
        }
    }

    fn lens_depth(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 2);
        let s = self.set;
        let (a, n) = (s.a, s.layers);
        let guide = self.look.guide_strength();
        let small = lay.small;
        let compare = if s.by_product { "the same product" } else { "the same size of each weight" };
        let ready = !self.waiting && self.depths.key == Depths::key_of(&s);
        if let Some(&(title_at, rect)) = charts.first() {
            let tr = self.range(R_DEPTH_T, R_DEPTH_T + 1);
            let pr = self.range(R_PROD, R_PROD + 1);
            let p = Plot::new(rect, tr.0, [pr.0[0].min(0.0), pr.0[1].max(a)]);
            Self::title(f, lay, title_at, &format!("every depth: the product against time (logarithmic), from balanced starts of {compare}"), "every depth: the product against time");
            if !p.tiny() && self.look.numbers {
                self.ink.axes[4].log_x(f, &p, tr.1, "", small);
                self.ink.axes[5].y(f, &p, [pr.1[0].min(0.0), pr.1[1].max(a)], "", small);
            }
            self.frame_of(f, &p);
            p.hline(f, CURVES, a, 1.4, TARGET.a(0.7 * guide), false);
            p.hline(f, CURVES, 0.5 * a, 1.0, TARGET.a(0.4 * guide), true);
            let mut labels = Vec::new();
            for l in 1..=MAX_L {
                let curve = &self.depths.curves[l - 1];
                let mine = l == n;
                let seen = if ready && !curve.is_empty() { if mine { 1.0 } else { guide } } else { 0.0 };
                let mut pts: Vec<([f64; 2], f32)> = Vec::with_capacity(DEPTH_N + 1);
                if let Some(first) = curve.first() {
                    // (from the chart's left edge, where it is still at its start)
                    pts.push(([p.x[0] - 1.0, first.1], seen));
                }
                pts.extend(curve.iter().filter(|q| q.0 > 0.0).map(|q| ([q.0.log10(), q.1], seen)));
                let color = if mine { pal::TEXT } else { pal::DIM.a(0.75) };
                let placed = pressed(&p, pts);
                even_line(f, COMPARE, &placed, 360, if mine { 2.2 } else { 1.2 }, color);
                if let (true, Some(h)) = (ready && self.look.names && (mine || self.look.guides), self.depths.halves[l - 1]) {
                    let at = p.at(h.max(1e-9).log10(), 0.5 * a);
                    if plot::within(at, p.rect, 0.0) {
                        let words = if mine { format!("$L = {l}$ (this depth)") } else { format!("${l}$") };
                        labels.push(Label::new(at + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM, words, if mine { pal::TEXT } else { pal::DIM }).or(at + Vec2::new(4.0, 4.0), Align2::LEFT_TOP).key(("L", l)));
                    }
                }
            }
            // this run's own: descent's steps and the flow, on the same axis
            let values = self.desc_values(&p, true, product);
            self.steps_line(f, &p, DESC_CHART, &values, true, 1.6, DESCENT);
            self.flow_line(f, &p, FLOW_K, true, product, 1.4, FLOW);
            if self.look.names && self.depths.sizes.iter().all(|x| x.is_none()) {
                labels.push(Label::new(Vec2::new(p.rect.0.x + 6.0, p.rect.0.y + 4.0), Align2::LEFT_TOP, "no balanced start like this one: its product is 0, or not on the slope's side", pal::DIM).key("none"));
            }
            let moving = self.ink.labels[L_TOP].place(f, p.rect, small, LEADERS, labels);
            self.ink.labels_moving |= moving;
        }
        if let Some(&(title_at, rect)) = charts.get(1) {
            let xr = size_axis(s.by_product);
            let hr = self.range(R_DEPTH_H, R_DEPTH_H + 1);
            let p = Plot::new(rect, xr, hr.0);
            let (xname, title, brief) = if s.by_product {
                (r"$|p_0|$, the start's product", "when the product is half-way, against the start's product $|p_0|$", "half-way, against $|p_0|$")
            } else {
                (r"$w_0$, each weight's size at the start", "when the product is half-way, against each weight's size $w_0$ at the start", "half-way, against $w_0$")
            };
            Self::title(f, lay, title_at, title, brief);
            if !p.tiny() && self.look.numbers {
                self.ink.axes[6].log_x(f, &p, xr, xname, small);
                self.ink.axes[7].log_y(f, &p, hr.1, "", small);
            }
            self.frame_of(f, &p);
            let mut labels = Vec::new();
            for l in 1..=MAX_L {
                let mine = l == n;
                let seen = if ready { if mine { 1.0 } else { guide } } else { 0.0 };
                let line: Vec<([f64; 2], f32)> = (0..SIZES_N)
                    .map(|i| {
                        let t = self.depths.by_size[l - 1][i].filter(|t| *t > 0.0);
                        let x = size_at(i, s.by_product).log10();
                        ([x, t.map_or(f64::NAN, |t| t.log10())], seen)
                    })
                    .collect();
                let placed = pressed(&p, line);
                even_line(f, COMPARE, &placed, 240, if mine { 2.2 } else { 1.2 }, if mine { pal::TEXT } else { pal::DIM.a(0.75) });
                // the law for a small start, three layers and more
                let law: Vec<([f64; 2], f32)> = (0..=40)
                    .map(|i| {
                        let x = xr[0] + (xr[1] - xr[0]) * i as f64 / 40.0;
                        let w0 = if s.by_product { 10f64.powf(x / l as f64) } else { 10f64.powf(x) };
                        let t = deepchain::wait_law(l, a, s.c, w0);
                        ([x, t.map_or(f64::NAN, |t| t.log10())], if ready && t.is_some() { 0.6 * guide * if mine { 1.0 } else { 0.5 } } else { 0.0 })
                    })
                    .collect();
                let placed = pressed(&p, law);
                dashed_even(f, GUIDES, &placed, 160, 1.0, TARGET);
                if ready && self.look.names && (mine || self.look.guides) {
                    // (named at the left, where the line enters the chart)
                    if let Some(i) = (0..SIZES_N).find(|&i| self.depths.by_size[l - 1][i].is_some_and(|t| plot::within(p.at(size_at(i, s.by_product).log10(), t.log10()), p.rect, 0.0))) {
                        let t = self.depths.by_size[l - 1][i].unwrap_or(1.0);
                        let at = p.at(size_at(i, s.by_product).log10(), t.log10());
                        labels.push(Label::new(at + Vec2::new(4.0, 2.0), Align2::LEFT_TOP, format!("$L = {l}$"), if mine { pal::TEXT } else { pal::DIM }).key(("L", l)));
                    }
                }
            }
            // this start's size, and each depth's half-way time there
            let here = if s.by_product { s.compared_size(s.layers).map(|w| w.powi(s.layers as i32)) } else { s.compared_size(s.layers) };
            let x = here.map_or(f64::NAN, |v| v.log10());
            let seen = if ready && here.is_some() { 0.5 } else { 0.0 };
            let xp = p.px_x(x);
            let xp = if xp.is_finite() { xp.max(p.rect.0.x).min(p.rect.1.x) } else { AWAY.x };
            plot::line_of(f, MARKS, Vec2::new(xp, p.rect.0.y), Vec2::new(xp, p.rect.1.y), 1.0, DESCENT.a(seen));
            for l in 1..=MAX_L {
                let t = self.depths.halves[l - 1].filter(|_| ready);
                let at = t.map_or(AWAY, |t| p.at(x, t.log10()));
                dot_in(f, D_CHART, at, p.rect, if l == n { 7.0 } else { 4.5 }, if l == n { pal::TEXT } else { pal::DIM.a(guide) });
            }
            if self.look.names && self.look.guides && ready {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 4.0), Align2::RIGHT_TOP, r"dashed: the law for a small start, $w_0^{-(L-2)}/((L - 2)\,c\,|a|)$", TARGET.a(0.8)).key("law"));
            }
            let moving = self.ink.labels[L_LOW].place(f, p.rect, small, LEADERS2, labels);
            self.ink.labels_moving |= moving;
        }
    }

    fn lens_steps(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let Some(&(title_at, rect)) = charts.first() else { return };
        let s = self.set;
        let small = lay.small;
        let ready = self.scan.key == Scan::key_of(&s);
        let title = if s.by_product { r"the steps $\eta$ with which descent settles, every depth, from balanced starts of the same product" } else { r"the steps $\eta$ with which descent settles, every depth, from balanced starts of the same size of weights" };
        Self::title(f, lay, title_at, title, r"the steps $\eta$ with which descent settles");
        let full = if lay.narrow {
            r"green: settles; yellow: hops; grey: still moving; red: thrown off. Yellow bar: $2/S$ at the flattest point of the floor.".to_string()
        } else {
            format!(r"green: settles on the floor; yellow: hops for ever; grey: still moving after {} steps; red: thrown off; white: stops (the gradient is 0, or too small near the origin to change the weights). The yellow bar in each column: $2/S$ at the flattest point of the floor, $2/(L c |a|^{{2 - 2/L}})$, the longest step any point of the floor can hold.", num_count(SCAN_MOST))
        };
        // (room under the map for the depths' names and the key, as tall as the key once
        // it is all there, so that nothing moves when it is)
        let width = lay.lens.1.x - lay.lens.0.x;
        let key_h = 24.0 + wrapped_px_height(f, width, &full, small) + 4.0;
        let key = if !ready || !self.scan.done() { "working out where descent ends for every depth and step ...".to_string() } else { full };
        let rect = (rect.0, Vec2::new(rect.1.x, (lay.lens.1.y - key_h).max(rect.0.y + 20.0)));
        let p = Plot::new(rect, [0.0, MAX_L as f64], self.scan.range);
        if p.tiny() {
            return;
        }
        if self.look.numbers {
            self.ink.axes[8].log_y(f, &p, self.scan.range, "", small);
        }
        self.frame_of(f, &p);
        let ch = s.chain();
        let col_w = p.width() / MAX_L as f32;
        let cell_h = p.height() / STEP_N as f32;
        for l in 1..=MAX_L {
            let x0 = p.rect.0.x + col_w * (l as f32 - 1.0) + 2.0;
            let x1 = p.rect.0.x + col_w * l as f32 - 2.0;
            for i in 0..STEP_N {
                let y1 = p.rect.1.y - cell_h * i as f32;
                let y0 = y1 - cell_h;
                let verdict = if ready { self.scan.get(l, i) } else { None };
                let color = match verdict {
                    Some(Verdict::Settles) => TARGET.mix(Color::BLACK, 0.62),
                    Some(Verdict::Hops) => LIMIT.mix(Color::BLACK, 0.45),
                    Some(Verdict::Wanders) => pal::MUTED.mix(Color::BLACK, 0.35),
                    Some(Verdict::Escapes) => ALARM.mix(Color::BLACK, 0.5),
                    Some(Verdict::Stuck) => pal::WHITE.mix(Color::BLACK, 0.3),
                    None => Color::hex(0x0B0F1A),
                };
                plot::fill(f, (Vec2::new(x0, y0), Vec2::new(x1, y1 + 0.3)), color);
            }
            // 2/S at the flattest point of the floor, this depth
            let bound = 2.0 / ch.flattest(l);
            let y = p.px_y(bound.log10());
            let seen = if self.look.limit && y.is_finite() && y >= p.rect.0.y && y <= p.rect.1.y { 1.0 } else { 0.0 };
            let y = if y.is_finite() { y.max(p.rect.0.y).min(p.rect.1.y) } else { p.rect.1.y };
            plot::line_of(f, SCAN_K, Vec2::new(x0 - 2.0, y), Vec2::new(x1 + 2.0, y), 2.4, LIMIT.a(seen));
            // this depth
            let mine = if l == s.layers { 0.9 } else { 0.0 };
            let edge = [Vec2::new(x0 - 1.5, p.rect.0.y), Vec2::new(x1 + 1.5, p.rect.0.y), Vec2::new(x1 + 1.5, p.rect.1.y), Vec2::new(x0 - 1.5, p.rect.1.y), Vec2::new(x0 - 1.5, p.rect.0.y)];
            seen_line(f, SCAN_K, &edge.map(|q| (q, mine)), 1.5, pal::TEXT);
            if self.look.numbers || self.look.names {
                f.text_px(Vec2::new(0.5 * (x0 + x1), p.rect.1.y + 4.0), format!("$L = {l}$"), small, if l == s.layers { pal::TEXT } else { pal::DIM }, Align2::CENTER_TOP);
            }
        }
        // this step, across every depth
        let y = p.px_y(s.eta.log10());
        let seen = if y.is_finite() && y >= p.rect.0.y && y <= p.rect.1.y && self.look.descent { 1.0 } else { 0.0 };
        let y = if y.is_finite() { y.max(p.rect.0.y).min(p.rect.1.y) } else { p.rect.1.y };
        dashed_even(f, GUIDES, &[(Vec2::new(p.rect.0.x, y), seen), (Vec2::new(p.rect.1.x, y), seen)], 200, 1.6, DESCENT);
        let mut labels = Vec::new();
        if self.look.names && seen > 0.0 {
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, y - 3.0), Align2::RIGHT_BOTTOM, format!(r"this step, $\eta = {}$", short(s.eta, 3)), DESCENT).or(Vec2::new(p.rect.1.x - 4.0, y + 3.0), Align2::RIGHT_TOP).key("eta"));
        }
        let moving = self.ink.labels[L_TOP].place(f, p.rect, small, LEADERS, labels);
        self.ink.labels_moving |= moving;
        wrapped_px(f, Vec2::new(lay.lens.0.x, rect.1.y + 22.0), width, &key, small, pal::DIM);
    }

    fn lens_modes(&mut self, f: &mut Frame, lay: &Layout) {
        let charts = Self::stacked(lay, 1);
        let Some(&(title_at, rect)) = charts.first() else { return };
        let s = self.set;
        let small = lay.small;
        let guide = self.look.guide_strength();
        let ready = !self.waiting && self.modes.key == Modes::key_of(&s);
        let tr = self.range(R_MODES, R_MODES + 1);
        let top = self.ink.ranges.get(R_MODES + 2) as f64;
        let words = |cut: &str| format!(r"From a start lined up with the modes and balanced, each weight's size $w_0 = {}$: the flow (white, dashed), descent (cyan), two layers (grey). Light blue: the flow from a random start of the same overall size (Words).{cut}", short(s.size, 3));
        let cut = format!(r" It was followed to $t = {}$ only.", num_sig(self.modes.followed(), 3));
        // (room for the key as long as it can be, so that nothing moves when it is done)
        let width = lay.lens.1.x - lay.lens.0.x;
        let key_h = 26.0 + wrapped_px_height(f, width, &words(r" It was followed to $t = 1000$ only."), small) + 4.0;
        let key = if !ready || !self.modes.done() {
            "working out the flow from a random start ...".to_string()
        } else if self.modes.cut_short {
            words(&cut)
        } else {
            words("")
        };
        let rect = (rect.0, Vec2::new(rect.1.x, (lay.lens.1.y - key_h).max(rect.0.y + 20.0)));
        let p = Plot::new(rect, tr.0, [0.0, top.max(0.1)]);
        let words = format!(r"the strengths of the three modes of $A = \mathrm{{diag}}(s_1, s_2, s_3)$ against time (logarithmic), {} layers of $3 \times 3$ matrices", s.layers);
        Self::title(f, lay, title_at, &words, "the strengths of three modes");
        if p.tiny() {
            return;
        }
        if self.look.numbers {
            let goal = self.axes_goal();
            self.ink.axes[9].log_x(f, &p, tr.1, "$t$", small);
            self.ink.axes[10].y(f, &p, [0.0, goal[R_MODES + 2] as f64], "", small);
        }
        self.frame_of(f, &p);
        let log_t = |t: f64| if t > 0.0 { t.log10() } else { p.x[0] - 1.0 };
        let mut labels = Vec::new();
        for k in 0..3 {
            let sk = self.modes.slopes[k];
            p.hline(f, CURVES, sk, 1.0, TARGET.a(0.6 * guide), true);
            // the lined-up start at this depth (the flow, white) and at two (grey), from
            // the chart's left edge to its right at its slope
            for (which, color, width, seen) in [(0usize, FLOW, 1.8f32, Look::on(self.look.flow)), (1, pal::DIM, 1.2, guide)] {
                let curve = self.modes.lined[which].get(k).cloned().unwrap_or_default();
                let on = if ready && !curve.is_empty() { seen } else { 0.0 };
                let pts: Vec<([f64; 2], f32)> = curve.iter().map(|q| ([log_t(q.0), q.1], on)).chain(std::iter::once(([p.x[1] + 1.0, sk], on))).collect();
                let placed = pressed(&p, pts);
                if which == 0 {
                    dashed_even(f, FLOW_K, &placed, 500, width, color);
                } else {
                    even_line(f, COMPARE, &placed, 300, width, color);
                }
            }
            // descent from the lined-up start
            let values: &[f64] = if ready { self.modes.desc.get(k).map_or(&[], |v| v.as_slice()) } else { &[] };
            self.steps_line_to(f, &p, DESC_CHART, values, true, f64::INFINITY, 1.6, DESCENT);
            // the random start's flow, as far as it has been worked out: a point for each
            // record, each in its own place (those not yet worked out off the picture), so
            // that nothing slides as more come
            let seen = if ready { guide.max(0.5 * Look::on(self.look.flow)) } else { 0.0 };
            let random: Vec<(Vec2, f32)> = (0..=MODE_LONGER * MODE_N)
                .map(|j| match self.modes.random.get(j).filter(|r| r[k].is_finite()) {
                    Some(r) => {
                        let at = p.at(log_t(j as f64 * self.modes.spacing), r[k]);
                        let inside = plot::within(at, p.rect, 0.5);
                        (at.max(p.rect.0).min(p.rect.1), if inside { seen } else { 0.0 })
                    }
                    None => (AWAY, 0.0),
                })
                .collect();
            seen_line(f, GUIDES, &random, 1.4, pal::LINK);
            if self.look.names && self.look.guides {
                labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.px_y(sk) - 2.0), Align2::RIGHT_BOTTOM, format!("$s_{} = {}$", k + 1, short(sk, 2)), TARGET).key(("s", k)));
            }
        }
        let moving = self.ink.labels[L_TOP].place(f, p.rect, small, LEADERS, labels);
        self.ink.labels_moving |= moving;
        wrapped_px(f, Vec2::new(lay.lens.0.x, rect.1.y + 26.0), width, &key, small, pal::DIM);
    }
}

// ----- the panel ---------------------------------------------------------------------------------

const KINDS: [Control; 3] = [
    ("balanced", r"Every weight of the same size $w_0$ (the first negative where $a < 0$, so that the product is on the slope's side). In the slice, on its diagonal."),
    ("in the slice", r"$w_1 = u$ and every other weight $v$: a point of the slice, which the handle there moves."),
    ("every weight its own", r"$w_i = w_0 e^{\sigma \xi_i}$ with $\xi_i$ standard normal numbers from the seed: not in the slice, so the slice shows nothing of its runs."),
];
const COMPARES: [Control; 2] = [
    ("the same size of each weight", r"The depths are compared from balanced starts whose weights all have this start's size ($w_0$, or for another start the geometric mean of its weights' sizes): the deeper, the smaller the product."),
    ("the same product", r"The depths are compared from balanced starts with this start's product $p_0$: the deeper, the larger each weight."),
];
const CTRL_LAYERS: Control = ("layers $L$", r"How many weights are in the row, from 1 (ordinary regression: no product at all) to 8. Two is the scene on two weights.");
const CTRL_SLOPE: Control = ("the slope $a$", r"The least-squares slope of the data: the floor is where the product is $a$.");
const CTRL_C: Control = (r"$c$, the mean of $x^2$", r"It multiplies every rate and every curvature.");
const CTRL_SIZE: Control = (r"each weight's size $w_0$", r"The size of a balanced start's weights (logarithmic), and the middle of a start of every weight its own.");
const CTRL_UV: Control = ("$u$ and $v$", r"A start in the slice: $w_1 = u$ and every other weight $v$; or drag the cyan dot in the slice.");
const CTRL_SPREAD: Control = (r"spread $\sigma$ and seed", r"How far the weights of a start of every weight its own are from one another, and which random numbers they come from (the seed also draws the random start of matrices).");
const CTRL_STEP: Control = (r"step $\eta$", r"The length of descent's steps (logarithmic); or drag the yellow dot of $2/\eta$ on the sharpness chart.");
const CTRL_FILM: Control = ("play, one step, from the start", "Descent's film: play or pause it, move it on one step at a time, or start it again.");
const CTRL_SLOPES: Control = (r"$s_1$, $s_2$, $s_3$", r"The modes of the target map $A$ for the lens on several modes ($A$ is diagonal, its largest first).");

impl ProdL {
    fn panel(&mut self, ui: &mut egui::Ui) {
        // (the controls first, then what to try and what the scene measures, and the
        // reading matter at the foot: this is a bench to explore with)
        ui::note(
            ui,
            r"The scene on two weights with $L$ weights in a row instead: $y = w_1 w_2 \cdots w_L\, x$, fitted by least squares. The loss depends on the weights only through their product, which, from a small start, waits near it for longer the deeper the row, then rises fast. Gradient descent (cyan) and gradient flow (white) run from the same start.",
        );
        ui::section(ui, "The problem");
        let mut s = self.set;
        let mut layers = s.layers;
        if ui::slider_int(ui, CTRL_LAYERS.0, &mut layers, 1..=MAX_L) {
            s.layers = layers;
        }
        let mut a = s.a as f32;
        if ui::slider(ui, CTRL_SLOPE.0, &mut a, -A_MAX as f32..=A_MAX as f32) {
            s.a = a as f64;
        }
        let mut c = s.c as f32;
        if ui::slider_log(ui, CTRL_C.0, &mut c, C_LO as f32..=C_HI as f32) {
            s.c = c as f64;
        }
        ui::section(ui, "The start");
        let mut kind = Kind::ALL.iter().position(|k| *k == s.kind).unwrap_or(0);
        if bench::choice(ui, &KINDS, &mut kind) {
            s.kind = Kind::ALL[kind];
            // (a start of the slice begins where the start was, if that was in it)
            if s.kind == Kind::Slice {
                if let Some(uv) = self.set.in_slice() {
                    s.uv = uv;
                }
            }
        }
        match s.kind {
            Kind::Balanced | Kind::Own => {
                let mut size = s.size as f32;
                if ui::slider_log(ui, CTRL_SIZE.0, &mut size, SIZE_LO as f32..=SIZE_HI as f32) {
                    s.size = size as f64;
                }
            }
            Kind::Slice => {
                ui.horizontal(|ui| {
                    for (k, name) in ["$u$", "$v$"].into_iter().enumerate() {
                        ui.label(ui::label_text(ui, name, 12.5, Some(pal::DIM), false));
                        ui.add(egui::DragValue::new(&mut s.uv[k]).speed(0.01).max_decimals(4).range(-W..=W));
                    }
                });
            }
        }
        if s.kind == Kind::Own {
            let mut spread = s.spread as f32;
            if ui::slider(ui, r"spread $\sigma$", &mut spread, 0.0..=SPREAD_HI as f32) {
                s.spread = spread as f64;
            }
        }
        if s.kind == Kind::Own || self.lens == Lens::Modes {
            ui.horizontal(|ui| {
                ui.label(ui::label_text(ui, "seed", 12.5, Some(pal::DIM), false));
                ui.add(egui::DragValue::new(&mut s.seed).speed(0.2).range(0..=SEED_HI));
                if ui.button(ui::label_text(ui, "another", 12.5, None, false)).clicked() {
                    s.seed = (s.seed + 1) % (SEED_HI + 1);
                }
            });
        }
        ui.label(ui::label_text(ui, "depths compared from balanced starts of", 12.0, Some(pal::DIM), false));
        let mut by = s.by_product as usize;
        if bench::choice(ui, &COMPARES, &mut by) {
            s.by_product = by == 1;
        }
        ui::section(ui, "The step");
        let mut eta = s.eta as f32;
        if ui::slider_log(ui, CTRL_STEP.0, &mut eta, ETA_LO as f32..=ETA_HI as f32) {
            s.eta = eta as f64;
        }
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
        let lenses: Vec<Control> = Lens::ALL.iter().map(|l| (l.word(), l.does())).collect();
        if bench::choice(ui, &lenses, &mut lens) {
            self.lens = Lens::ALL[lens];
        }
        let mut s = self.set;
        if bench::fold(ui, "The target map (several modes)", false, "") {
            for k in 0..3 {
                let mut v = s.slopes[k] as f32;
                if ui::slider_log(ui, &format!("$s_{}$", k + 1), &mut v, SLOPE_LO as f32..=SLOPE_HI as f32) {
                    s.slopes[k] = v as f64;
                }
            }
        }
        if s != self.set {
            self.hand(s);
        }
        let off: Vec<&str> = [(self.look.levels, "levels"), (self.look.floor, "floor"), (self.look.names, "names"), (self.look.numbers, "numbers"), (self.look.bars, "bars"), (self.look.guides, "comparisons")].into_iter().filter_map(|(on, name)| (!on).then_some(name)).collect();
        let note = if self.look == Look::BARE {
            "bare".to_string()
        } else if off.is_empty() {
            String::new()
        } else {
            format!("{} off", off.len())
        };
        if bench::fold(ui, "On the picture", false, &note) {
            let look = &mut self.look;
            bench::fade(ui, &mut look.levels, &mut look.level, OPT_LEVELS);
            bench::option(ui, &mut look.floor, OPT_FLOOR);
            bench::option(ui, &mut look.limit, OPT_LIMIT);
            bench::option(ui, &mut look.kept, OPT_KEPT);
            bench::option(ui, &mut look.descent, OPT_DESCENT);
            bench::option(ui, &mut look.flow, OPT_FLOW);
            bench::option(ui, &mut look.names, OPT_NAMES);
            bench::option(ui, &mut look.numbers, OPT_NUMBERS);
            bench::option(ui, &mut look.bars, OPT_BARS);
            bench::fade(ui, &mut look.guides, &mut look.guide, OPT_GUIDES);
            match ui::buttons(ui, &["everything", "a bare picture"]) {
                Some(0) => *look = Look::FULL,
                Some(1) => *look = Look::BARE,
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
            r"An input $x$ passes through $L$ weights in a row, $y = w_1 w_2 \cdots w_L\, x$: $w_L$ acts first and $w_1$ last (many texts number the layers the other way). Fitted by least squares to points scattered about a line through the origin, as in the scene on two weights, half the mean squared error is",
        );
        ui::equation(ui, r"\ell(w) = \tfrac12 c\,(w_1 w_2 \cdots w_L - a)^2 + \text{what the weights cannot change}");
        ui::note(
            ui,
            r"with $a$ the slope of the best line and $c$ the mean of $x^2$. (Here $L$ is the number of weights, so the loss is $\ell$.) Its minima, the floor, are every point where the product is $a$. Gradient descent takes steps $w \to w - \eta \nabla \ell$; gradient flow is the path those steps trace as $\eta$ shrinks to nothing, worked out here by small Runge–Kutta steps (and, for the balanced starts of the lens on every depth, by integrating the product's own law). It comes ever closer to where it ends without arriving: its end is a limit. Both start from the same point, and step $k$ of descent is at time $t = k\eta$.",
        );
        ui::note(
            ui,
            r"The $L$ weights cannot be drawn as a point. The square is a slice that can be: the points with $w_1 = u$ and every other weight equal to $v$, drawn at height $\sqrt{L - 1}\,v$, so that lengths in the picture are lengths in the space of all the weights and the flow crosses the level lines at right angles. Both rules stay in the slice from a start in it. Under it, every weight as a bar.",
        );

        ui::section(ui, "The controls");
        bench::about(ui, &[CTRL_LAYERS, CTRL_SLOPE, CTRL_C, CTRL_SIZE, CTRL_UV, CTRL_SPREAD, CTRL_STEP, CTRL_FILM, CTRL_SLOPES]);
        ui::term(ui, "The start:", r"balanced, in the slice, or every weight its own (each says what it is on being hovered over).");
        ui::term(ui, "Depths compared from:", r"the lens on every depth and the scan of steps start each depth from a balanced start, of the same size of each weight as this start or of the same product.");
        ui::term(ui, "On the picture:", r"a switch for each kind of thing drawn, and a slider beside the level lines' and the comparisons' that makes them fainter. The button ``a bare picture'' leaves the two runs' paths and points; ``everything'' brings the rest back.");
        bench::about(ui, &[OPT_LEVELS, OPT_FLOOR, OPT_LIMIT, OPT_KEPT, OPT_GUIDES]);

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (DESCENT, "cyan: gradient descent, its path with a dot at each step, its point now (drag the start in the slice), its curves on the charts"),
                (FLOW, "white, dashed: gradient flow from the same start, and its point now"),
                (TARGET, r"green: the slope $a$ on the charts; $\pm|a|^{1/L}$ by the bars and on the weights chart, where a balanced start ends; the modes' $s_k$"),
                (CURVATURE, r"orange: the floor, where the product is $a$, brighter where it is sharper; on the sharpness chart, its flattest point"),
                (LIMIT, r"yellow: the stretch of floor where descent can rest, $S \le 2/\eta$, and the level $2/\eta$"),
                (KEPT, r"purple, dashed: in the slice, the curve $u^2 - v^2 = $ its value at the start, which the flow never leaves (faint: descent's, now); on the chart, the differences $w_i^2 - w_{i+1}^2$"),
                (OUTER, r"blue to pink: the weights from $w_1$ (acting last) to $w_L$ (acting first)"),
                (pal::DIM, r"grey: level lines of the loss in the slice; on the charts, the other depths and two layers"),
                (pal::LINK, "light blue: the flow from a random start of matrices (several modes)"),
            ],
        );

        ui::section(ui, "Words");
        ui::term(ui, "Depth:", r"$L$, the number of weights in the row. One weight is ordinary regression; two is the scene on two weights.");
        ui::term(ui, "The floor:", r"the minima: every point where $w_1 \cdots w_L = a$, for $a \ne 0$ a surface of dimension $L - 1$; for $a = 0$, every point with a weight equal to 0.");
        ui::term(ui, "Sharpness $S$:", r"the largest second derivative of the loss. On the floor (for $a \ne 0$) the loss curves in one direction only, with $S = c\,a^2 \sum_i 1/w_i^2$: least, $L c |a|^{2 - 2/L}$, where every $|w_i| = |a|^{1/L}$.");
        ui::term(ui, "Balanced:", r"every $|w_i|$ the same. The flow keeps every difference $w_i^2 - w_j^2$, so under the flow a balanced start stays balanced, and its product $p$ obeys $\dot p = L c\,|p|^{2 - 2/L}(a - p)$ while it is on the slope's side. (Under descent too it stays balanced: each step multiplies every weight by the same number.)");
        ui::term(ui, "The size of the start:", r"$w_0$, the size of each weight of a balanced start; its product is $p_0 = \pm w_0^L$.");
        ui::term(ui, "Half-way:", r"the moment the product reaches $a/2$. The rise: the time from $a/10$ to $9a/10$.");
        ui::term(ui, "What is kept:", r"under the flow, every $w_i^2 - w_j^2$ ($L - 1$ independent numbers: the neighbours' differences). One step of descent multiplies $w_i^2 - w_j^2$ by $1 - \eta^2 c^2 r^2 \prod_{k \ne i, j} w_k^2$, with $r = w_1 \cdots w_L - a$ (for two weights the product over nothing is 1).");
        ui::term(ui, "Settles:", r"comes to rest on the floor: its steps shrink below $10^{-12}(1 + |w|)$ with the product within $10^{-8}(1 + |a|)$ of $a$. Near a point of the floor of sharpness $S$, each step multiplies the distance across the floor by about $1 - \eta S$, so descent can rest only where $\eta S \le 2$.");
        ui::term(ui, "Hops, still moving, thrown off, stops:", "ends going back and forth between two points for ever; is still moving when the steps allowed run out; its weights grow without bound; or it stops: a step leaves the weights exactly as they were, where the gradient is 0 off the floor or, near the origin, so small that rounding loses it.");
        ui::term(ui, "A random start of matrices:", r"for the lens on several modes, every entry of every layer drawn independently, normal with standard deviation $w_0/\sqrt{3}$, so that each matrix is on average as large over its entries as $w_0$ times the identity. Its flow is followed until its loss is under $10^{-4}$ of $\tfrac12 \|A\|^2$, for at most 8 times as long as the lined-up start's and 150 000 steps of the method.");
        ui::term(ui, "Mode, strength:", r"for a target map $A$, a pair of directions with its singular value $s_k$; the strength of the product $P$ in it is $u_k^\top P v_k$, here $P_{kk}$. From a start lined up with the modes, each moves as a row of $L$ numbers with slope $s_k$ and $c = 1$.");

        ui::see_also(
            ui,
            &[
                ("prod1", "the same with two weights: the saddle, the hyperbolas, where every start ends"),
                ("prodn", "two layers of matrices of any size, mode by mode"),
                ("eostoy", "what a step too long for the floor does there"),
                ("gradflow", "a gradient through many layers: a product of their Jacobians"),
            ],
        );
    }

    fn numbers(&self, ui: &mut egui::Ui) {
        let run = &self.run;
        let s = &self.set;
        let ch = s.chain();
        ui::readout_colored(ui, r"$2/\eta$", short(2.0 / s.eta, 3), LIMIT);
        ui::readout_colored(ui, r"the flattest floor, $L c |a|^{2 - 2/L}$", short(ch.flattest(s.layers), 3), CURVATURE);
        ui::readout(ui, "start", format!("${}$", point(&run.w0)));
        ui::readout(ui, "its product $p_0$", format!("${}$", n3(product(&run.w0))));
        if s.layers > 1 {
            let d: Vec<String> = differences(&run.w0).iter().map(|v| n3(*v)).collect();
            ui::readout_colored(ui, r"its $w_i^2 - w_{i+1}^2$", format!("${}$", d.join(r",\ ")), KEPT);
        }
        if run.on_floor {
            ui::readout_colored(ui, "the flow ends at", format!("${}$", point(&run.flow_end)), FLOW);
            ui::readout_colored(ui, "$S$ there", num(ch_floor(run), 2), FLOW);
        } else {
            ui::readout_colored(ui, "the flow ends", "where the gradient is 0", FLOW);
        }
        let steps = |k: usize| format!("{} steps", num_count(k));
        let (label, what, at) = match &run.fate {
            Fate::Settles { at, steps: k } => ("descent settles after", steps(*k), Some(at.clone())),
            Fate::Stuck { steps: k, .. } => ("descent stops (gradient 0) after", steps(*k), None),
            Fate::Hops { .. } => ("descent", "hops for ever".to_string(), None),
            Fate::Wanders { .. } => ("descent is still moving after", steps(MOST), None),
            Fate::Escapes { steps: k } => ("descent is thrown off after", steps(*k), None),
        };
        ui::readout_colored(ui, label, what, DESCENT);
        if let Some(at) = at {
            ui::readout_colored(ui, "at", format!("${}$", point(&at)), DESCENT);
            ui::readout_colored(ui, "$S$ there", num(ch.floor_sharpness(&at), 2), DESCENT);
        }
        let half = |t: Option<f64>| t.map_or("never".to_string(), |t| format!("$t = {}$", num(t, 2)));
        ui::readout_colored(ui, "half-way, the flow", half(run.half_flow), FLOW);
        ui::readout_colored(ui, "half-way, descent", half(run.half_desc.map(|k| k as f64 * s.eta)), DESCENT);
        if let Some(r) = run.rise {
            ui::readout_colored(ui, r"the flow's rise, $a/10$ to $9a/10$", format!("$t = {}$", num(r, 2)), FLOW);
        }
        if self.scan.key == Scan::key_of(s) && self.scan.done() {
            let longest = self.scan.longest(s.layers).map_or("none".to_string(), |e| short(e, 3));
            ui::readout_colored(ui, r"the scan: every step tried settles up to", longest, LIMIT);
        }
        if s.kind == Kind::Balanced && s.layers >= 3 {
            if let Some(law) = deepchain::wait_law(s.layers, s.a, s.c, s.size) {
                ui::readout(ui, r"$w_0^{-(L-2)}/((L - 2)\,c\,|a|)$", format!("${}$", n3(law)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scene as experiment `k`'s button leaves it, run at 60 frames a second until it
    /// has come to rest.
    fn run(k: usize) -> ProdL {
        let mut scene = ProdL::new();
        for _ in 0..30 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
        }
        scene.set_up(k);
        for _ in 0..60 * 120 {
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

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn two_layers_against_four_does_what_its_caption_says() {
        let s = run(0);
        let r = &s.run;
        assert!(close(product(&r.w0), 0.0081, 1e-15) && close(s.set.compared_size(2).unwrap_or(0.0), 0.3, 1e-15));
        let two = deepchain::balanced_half(2, 1.0, 1.0, 0.3).unwrap_or(0.0);
        assert_eq!([num(two, 2), num(r.half_flow.unwrap_or(0.0), 2), num(r.half_desc.unwrap_or(0) as f64 * 0.05, 2)], ["1.16", "5.24", "5.35"]);
        assert_eq!(r.half_desc, Some(107));
        let rise2 = deepchain::balanced_rise(2, 1.0, 1.0).unwrap_or(0.0);
        assert_eq!([num(r.rise.unwrap_or(0.0), 2), num(rise2, 2)], ["1.80", "2.20"]);
        // both stay balanced: on the slice's diagonal
        assert!((0..r.count()).all(|k| r.at(k).iter().all(|x| close(*x, r.at(k)[0], 1e-12))));
        assert!((0..=FLOW_N).all(|j| r.flow_record(j).iter().all(|x| close(*x, r.flow_record(j)[0], 1e-9))));
        // the flow's end, the flattest point, S = 4; descent at rest there after 218 steps
        assert!(r.flow_end.iter().all(|x| close(*x, 1.0, 1e-12)) && close(ch_floor(r), 4.0, 1e-10));
        match &r.fate {
            Fate::Settles { at, steps } => assert!(*steps == 218 && at.iter().all(|x| (x - 1.0).abs() < 1e-11), "{at:?} {steps}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn every_depth_does_what_its_caption_says() {
        let s = run(1);
        let d = &s.depths;
        assert!(d.key == Depths::key_of(&s.set) && s.set.layers == 6);
        let h: Vec<f64> = d.halves.iter().map(|h| h.unwrap_or(f64::NAN)).collect();
        let shown: Vec<String> = h.iter().enumerate().map(|(i, t)| num(*t, if i < 6 { 2 } else { 1 })).collect();
        assert_eq!(shown, ["0.18", "0.83", "1.57", "2.78", "5.08", "9.76", "19.6", "40.8"]);
        // one layer: ṗ = c(a − p), half-way at ln(2(1 − p₀/a))/c
        assert!(close(h[0], (2.0 * (1.0 - 0.4f64)).ln(), 1e-12));
        let rises: Vec<String> = (1..=MAX_L).map(|l| num(deepchain::balanced_rise(l, 1.0, 1.0).unwrap_or(0.0), 2)).collect();
        assert_eq!(rises, ["2.20", "2.20", "2.01", "1.80", "1.61", "1.45", "1.32", "1.20"]);
        // (one and two layers take the same time exactly, ln 9; from there it shortens)
        let rise = |l: usize| deepchain::balanced_rise(l, 1.0, 1.0).unwrap_or(0.0);
        assert!(close(rise(1), 9f64.ln(), 1e-9) && close(rise(2), 9f64.ln(), 1e-9) && (2..MAX_L).all(|l| rise(l + 1) < rise(l)));
        // the lower chart: at its smallest sizes each line with L ≥ 3 falls with slope
        // −(L − 2), within 2%; two layers' time is ln(1/w₀² − 1)/2
        for l in 3..=MAX_L {
            let (t0, t1) = (d.by_size[l - 1][0].unwrap_or(f64::NAN), d.by_size[l - 1][1].unwrap_or(f64::NAN));
            let slope = (t1.ln() - t0.ln()) / (size_at(1, false).ln() - size_at(0, false).ln());
            assert!(close(slope, -((l - 2) as f64), 0.02 * (l - 2) as f64), "{l}: {slope}");
        }
        for i in 0..SIZES_N {
            let w = size_at(i, false);
            if let Some(t) = d.by_size[1][i] {
                assert!(close(t, (1.0 / (w * w) - 1.0).ln() / 2.0, 1e-10 * (1.0 + t)));
            }
        }
        // compared by the same product
        let by = Depths::new(&Setting { by_product: true, ..s.set });
        assert!(close(product(&s.run.w0), 0.4f64.powi(6), 1e-15) && num(0.4f64.powi(6), 4) == "0.0041");
        let shown: Vec<String> = by.halves.iter().enumerate().map(|(i, t)| num(t.unwrap_or(f64::NAN), if i < 6 { 2 } else { 1 })).collect();
        assert_eq!(shown, ["0.69", "2.75", "5.39", "7.51", "8.92", "9.76", "10.2", "10.4"]);
    }

    #[test]
    fn each_weight_ten_times_smaller_does_what_its_caption_says() {
        let s = run(2);
        let r = &s.run;
        assert!(close(product(&r.w0), 8.1e-7, 1e-20) && close(0.0081 / product(&r.w0), 1e4, 1e-6));
        let half = |l: usize, w: f64| deepchain::balanced_half(l, 1.0, 1.0, w).unwrap_or(f64::NAN);
        let (a2, b2) = (half(2, 0.3), half(2, 0.03));
        assert_eq!([num(a2, 2), num(b2, 2), num(b2 - a2, 2), num(100f64.ln() / 2.0, 2)], ["1.16", "3.51", "2.35", "2.30"]);
        let (a3, b3) = (half(3, 0.3), half(3, 0.03));
        assert_eq!([num(a3, 2), num(b3, 1), num(b3 / a3, 1)], ["2.44", "32.5", "13.3"]);
        let (a4, b4) = (half(4, 0.3), half(4, 0.03));
        assert_eq!([num(a4, 2), num(b4, 0), num(b4 / a4, 0), num(deepchain::wait_law(4, 1.0, 1.0, 0.03).unwrap_or(0.0), 0)], ["5.24", "555", "106", "556"]);
        assert!(close(r.half_flow.unwrap_or(0.0), b4, 1e-6 * b4));
        assert_eq!((r.half_desc, num(r.half_desc.unwrap_or(0) as f64 * 0.05, 2)), (Some(11_111), "555.55".to_string()));
        assert!(TRIALS[2].caption.contains(&format!("at step {} (", num_count(11_111))));
        // three layers from a tenfold smaller product: 3.16, 2.43, and 10^{1/3} in the limit
        let t: Vec<f64> = (1..=3).map(|k| balanced_time(3, 1.0, 1.0, 10f64.powi(-k), 0.5).unwrap_or(f64::NAN)).collect();
        assert_eq!([num(t[1] / t[0], 2), num(t[2] / t[1], 2), num(10f64.powf(1.0 / 3.0), 2)], ["3.16", "2.43", "2.15"]);
    }

    #[test]
    fn the_origin_goes_flat_does_what_its_caption_says() {
        let s = run(3);
        let r = &s.run;
        let ch = s.set.chain();
        assert!(r.w0 == vec![0.15; 4]);
        let g = ch.gradient(&r.w0);
        assert!(num_sig(ch.sharpness(&r.w0), 3) == "0.0225" && g.iter().all(|x| num(*x, 4) == "−0.0034"), "{} {g:?}", ch.sharpness(&r.w0));
        let w2 = [0.15, 0.15];
        let g2 = ch.gradient(&w2);
        assert!(num(ch.sharpness(&w2), 2) == "0.98" && g2.iter().all(|x| num(*x, 2) == "−0.15"));
        let three = ch.time_to(&[0.15; 3], 0.5, 1e4).unwrap_or(0.0);
        let two = ch.time_to(&w2, 0.5, 1e4).unwrap_or(0.0);
        assert_eq!([num(r.half_flow.unwrap_or(0.0), 1), num(two, 2), num(three, 2)], ["21.9", "1.89", "5.81"]);
        // the line v = 0 of the slice: every point has gradient 0 (three of its weights are 0)
        for u in [-2.0, -0.3, 0.0, 0.7, 2.9] {
            assert!(ch.gradient(&slice_start(4, u, 0.0)).iter().all(|x| *x == 0.0));
        }
        // two layers: a saddle at the origin, ±c|a|; four: every second derivative 0 there
        let k = ch.curvatures(&[0.0, 0.0]);
        assert!(close(k[0], 1.0, 1e-15) && close(k[1], -1.0, 1e-15) && ch.hessian(&[0.0; 4]).iter().all(|h| *h == 0.0));
    }

    #[test]
    fn what_is_kept_does_what_its_caption_says() {
        let s = run(4);
        let r = &s.run;
        let ch = s.set.chain();
        assert_eq!(point(&r.w0), tuple(&[0.130, 0.193, 0.617, 0.718], 2));
        assert_eq!(tuple(&r.w0, 3), tuple(&[0.130, 0.193, 0.617, 0.718], 3));
        let d0 = differences(&r.w0);
        assert_eq!(d0.iter().map(|x| n3(*x)).collect::<Vec<_>>(), ["−0.0205", "−0.343", "−0.135"]);
        let most = (0..=FLOW_N).flat_map(|j| differences(r.flow_record(j)).into_iter().zip(d0.clone()).map(|(a, b)| (a - b).abs()).collect::<Vec<f64>>()).fold(0.0, f64::max);
        assert!(most < 1e-11, "{most}");
        let Fate::Settles { at, steps } = &r.fate else { panic!("{:?}", r.fate) };
        let d1 = differences(at);
        assert_eq!(d1.iter().map(|x| n3(*x)).collect::<Vec<_>>(), ["−0.0157", "−0.317", "−0.131"]);
        assert!(d1.iter().zip(&d0).all(|(a, b)| a.abs() < b.abs()));
        // every pair's factor at every step, between 0.97 and 1
        for k in 0..=*steps {
            let w = r.at(k);
            let rr = ch.residual(w);
            for i in 0..4 {
                for j in i + 1..4 {
                    let factor = 1.0 - (s.set.eta * rr).powi(2) * deepchain::all_but_two(w, i, j).powi(2);
                    assert!((0.97..=1.0).contains(&factor), "{k} {i} {j}: {factor}");
                }
            }
        }
        assert_eq!([num(ch.floor_sharpness(at), 2), num(ch_floor(r), 2), num(ch.flattest(4), 0)], ["4.08", "4.09", "4"]);
    }

    #[test]
    fn the_flattest_answer_and_the_longest_step_does_what_its_caption_says() {
        let s = run(5);
        let scan = &s.scan;
        assert!(scan.done() && scan.key == Scan::key_of(&s.set));
        let ratio = scan.eta_at(1) / scan.eta_at(0);
        assert_eq!((STEP_N, num((ratio - 1.0) * 100.0, 1)), (72, "6.9".to_string()));
        assert!(TRIALS[5].caption.contains(&format!("still moving after {} steps", num_count(SCAN_MOST))));
        let mut above = Vec::new();
        for l in 1..=MAX_L {
            let bound = 2.0 / s.set.chain().flattest(l);
            assert!(close(bound, 2.0 / l as f64, 1e-12));
            for i in 0..STEP_N {
                let v = scan.get(l, i);
                if scan.eta_at(i) < bound {
                    assert_eq!(v, Some(Verdict::Settles), "{l} {}", scan.eta_at(i));
                } else {
                    assert!(matches!(v, Some(Verdict::Hops | Verdict::Wanders | Verdict::Escapes)), "{l} {}: {v:?}", scan.eta_at(i));
                    above.push(v);
                }
            }
        }
        for kind in [Verdict::Hops, Verdict::Wanders, Verdict::Escapes] {
            assert!(above.contains(&Some(kind)));
        }
        // from a start above the floor
        let large = Setting { size: 1.3, ..s.set };
        let mut big = Scan::new(&large);
        big.work(&large, &crate::clock::Budget::new(1e9));
        let longest: Vec<String> = (5..=7).map(|l| num(big.longest(l).unwrap_or(0.0), 3)).collect();
        assert_eq!(longest, ["0.156", "0.080", "0.044"]);
        assert_eq!([num(0.4, 1), num(2.0 / 6.0, 2), num(2.0 / 7.0, 2)], ["0.4", "0.33", "0.29"]);
        assert!(big.longest(8).is_none() && big.get(8, 0) != Some(Verdict::Settles));
        // ("fail" is within the steps allowed: the first step from 1.3 lands near the origin
        // (the shortest step) or beyond it (the longest), and followed far enough the
        // shortest step at eight layers settles after all)
        assert!(TRIALS[5].caption.contains(&format!("but within {} steps the deeper rows fail", num_count(SCAN_MOST))));
        let first = |eta: f64| 1.3 * (1.0 - eta * (1.3f64.powi(8) - 1.0) * 1.3f64.powi(6));
        assert!((0.0..0.2).contains(&first(big.eta_at(0))) && first(big.eta_at(STEP_N - 1)) < 0.0, "{} {}", first(big.eta_at(0)), first(big.eta_at(STEP_N - 1)));
        let Fate::Settles { steps, .. } = Chain::new(1.0, 1.0).fate(&[1.3; 8], big.eta_at(0), 2_000_000) else { panic!("the shortest step at eight layers never settles") };
        assert!((875_000..885_000).contains(&steps), "{steps}");
        assert!(TRIALS[5].caption.contains(&format!("settles after about {} steps", num_count(880_000))));
        for l in 1..=4 {
            assert_eq!(big.longest(l), scan.longest(l));
        }
        // how 2/S changes with depth
        let flat = |a: f64| (1..=MAX_L).map(|l| Chain::new(a, 1.0).flattest(l)).collect::<Vec<f64>>();
        for a in [0.51, 1.0, 2.0] {
            assert!(flat(a).windows(2).all(|p| p[1] > p[0]), "{a}");
        }
        let f = flat(0.1);
        assert!(f.windows(2).take(4).all(|p| p[1] < p[0]) && f[5] > f[4]);
    }

    #[test]
    fn a_step_too_long_at_depth_does_what_its_caption_says() {
        let s = run(6);
        let r = &s.run;
        let ch = s.set.chain();
        assert_eq!([num(2.0 / s.set.eta, 2), num(ch.flattest(4), 0)], ["3.64", "4"]);
        assert_eq!((r.half_desc, num(11.0 * 0.55, 2), num(r.half_flow.unwrap_or(0.0), 2)), (Some(11), "6.05".to_string(), "5.24".to_string()));
        let Fate::Hops { a, b } = &r.fate else { panic!("{:?}", r.fate) };
        let (lo, hi) = if a[0] < b[0] { (a, b) } else { (b, a) };
        assert!(lo.iter().all(|x| close(*x, lo[0], 1e-12)) && hi.iter().all(|x| close(*x, hi[0], 1e-12)));
        assert_eq!([num(lo[0], 3), num(hi[0], 3), num(product(lo), 3), num_sig(product(hi), 3)], ["0.932", "1.041", "0.755", "1.18"]);
        assert!(product(lo) < 1.0 && product(hi) > 1.0);
        for l in 1..=3 {
            assert_eq!(balanced_fate(l, 1.0, 1.0, 0.3, 0.55, MOST), Verdict::Settles);
            assert!(close(ch.flattest(l), l as f64, 1e-12));
        }
        for l in 5..=8 {
            assert_eq!(balanced_fate(l, 1.0, 1.0, 0.3, 0.55, MOST), Verdict::Wanders, "{l}");
        }
        assert!(TRIALS[6].caption.contains(&format!("still moving after {} steps", num_count(MOST))));
    }

    #[test]
    fn several_modes_does_what_its_caption_says() {
        let s = run(7);
        let m = &s.modes;
        assert!(m.done() && !m.cut_short && m.slopes == [3.0, 1.5, 0.75]);
        let lined: Vec<f64> = (0..3).map(|k| balanced_time(4, m.slopes[k], 1.0, 0.0081, 0.5 * m.slopes[k]).unwrap_or(f64::NAN)).collect();
        assert_eq!(lined.iter().map(|t| num(*t, 2)).collect::<Vec<_>>(), ["1.80", "3.54", "6.92"]);
        assert!(lined[1] / lined[0] > 1.9 && lined[1] / lined[0] < 2.1 && lined[2] / lined[1] > 1.9 && lined[2] / lined[1] < 2.1);
        let law: Vec<String> = m.slopes.iter().map(|sk| num(deepchain::wait_law(4, *sk, 1.0, 0.3).unwrap_or(0.0), 2)).collect();
        assert_eq!(law, ["1.85", "3.70", "7.41"]);
        let two: Vec<String> = m.slopes.iter().map(|sk| num(balanced_time(2, *sk, 1.0, 0.09, 0.5 * sk).unwrap_or(0.0), 2)).collect();
        assert_eq!(two, ["0.58", "0.92", "1.33"]);
        // the lined-up curves drawn are those times
        for k in 0..3 {
            let c = &m.lined[0][k];
            let i = c.iter().position(|q| q.1 >= 0.5 * m.slopes[k]).unwrap_or(0);
            assert!(c[i - 1].0 <= lined[k] && c[i].0 >= lined[k]);
        }
        let steps: Vec<Option<usize>> = (0..3).map(|k| m.desc[k].iter().position(|p| *p >= 0.5 * m.slopes[k])).collect();
        assert_eq!(steps, [Some(38), Some(73), Some(140)]);
        // the random start: its product's singular values, and its modes' half-way times
        let mut rng = Rng::new(s.set.seed.wrapping_add(1000));
        let ws: Vec<Mat> = (0..4).map(|_| Mat::random(3, 3, 0.3 / 3f64.sqrt(), &mut rng)).collect();
        let sv = deepchain::row_product(&ws).singular_values();
        assert!((0.0145..0.0155).contains(&sv[0]) && (0.00235..0.00245).contains(&sv[1]) && (3.45e-5..3.55e-5).contains(&sv[2]), "{sv:?}");
        let rh: Vec<f64> = m.random_half.iter().map(|t| t.unwrap_or(f64::NAN)).collect();
        assert_eq!([num(rh[0], 2), num(rh[1], 2), num(rh[2], 1)], ["2.85", "9.55", "71.7"]);
        assert!(rh[2] / lined[2] > 9.5 && rh[2] / lined[2] < 10.5, "{}", rh[2] / lined[2]);
    }

    /// A link leads back to the state it was made in, switches and all; one that says
    /// nothing, or nonsense, leaves things as they were (kept to the controls' ranges); and
    /// an old link with no switches in it opens with everything on.
    #[test]
    fn a_link_leads_back_to_its_state() {
        let mut scene = ProdL::new();
        assert_eq!(scene.link(), None);
        let set = Setting { layers: 6, a: -0.7, c: 2.5, eta: 0.037, kind: Kind::Own, size: 0.44, uv: [1.25, -0.125], spread: 0.9, seed: 17, by_product: true, slopes: [2.5, 0.5, 1.25] };
        scene.hand(set);
        scene.lens = Lens::Steps;
        scene.look = Look { levels: false, level: 0.5, guides: true, guide: 0.3, numbers: false, ..Look::FULL };
        let link = scene.link().expect("a link");
        let mut other = ProdL::new();
        other.open_link(&link);
        assert!(other.set == scene.set && other.lens == Lens::Steps && other.look == scene.look, "{link}: {:?} {:?}", other.set, other.look);
        assert_eq!(other.link(), Some(link));
        for lens in Lens::ALL {
            scene.lens = lens;
            let mut again = ProdL::new();
            again.open_link(&scene.link().unwrap_or_default());
            assert_eq!(again.lens, lens);
        }
        for kind in Kind::ALL {
            scene.hand(Setting { kind, ..set });
            let mut again = ProdL::new();
            again.open_link(&scene.link().unwrap_or_default());
            assert_eq!(again.set, scene.set);
        }
        // the bare picture, and every switch alone
        for look in [Look::BARE, Look { flow: false, ..Look::FULL }, Look { bars: false, guide: 0.15, ..Look::FULL }] {
            assert_eq!(Look::from_tag(&look.tag()), look);
        }
        assert!(Look::FULL.tag().is_empty());
        let mut old = ProdL::new();
        old.open_link("L=3&a=1&c=1&eta=0.1&lens=kept");
        assert!(old.look == Look::FULL && old.set.layers == 3 && old.lens == Lens::Kept);
        let mut odd = ProdL::new();
        odd.open_link("L=99&a=nan&c=-3&eta=1e9&uv=7,x&start=q&s=1,2&lens=nothing&look=zzL9&zzz");
        let want = Setting { layers: MAX_L, c: C_LO, eta: ETA_HI, ..TRIALS[OPENING].set }.kept();
        assert!(odd.set == want && odd.lens == TRIALS[OPENING].lens && odd.look == Look { level: 1.0, ..Look::FULL }, "{:?} {:?}", odd.set, odd.look);
    }

    /// "A bare picture" leaves the two runs (their paths, points and curves) and nothing
    /// else; "everything" brings the rest back; an experiment turns on what its caption
    /// points at and the two runs, and leaves the rest as the visitor had it.
    #[test]
    fn a_bare_picture_leaves_the_paths_and_their_points() {
        let b = Look::BARE;
        assert!(b.descent && b.flow);
        assert!(!(b.levels || b.floor || b.limit || b.kept || b.names || b.numbers || b.bars || b.guides));
        assert!(b.level_strength() == 0.0 && b.guide_strength() == 0.0);
        let f = Look::FULL;
        assert!(f.levels && f.floor && f.limit && f.kept && f.descent && f.flow && f.names && f.numbers && f.bars && f.guides && f.level == 1.0 && f.guide == 1.0);
        let mut scene = ProdL::new();
        scene.look = Look::BARE;
        scene.set_up(3);
        assert!(scene.look.levels && scene.look.floor && scene.look.names && !scene.look.bars && !scene.look.kept && scene.look.descent && scene.look.flow);
        scene.look = Look { descent: false, ..Look::BARE };
        scene.set_up(4);
        assert!(scene.look.bars && scene.look.descent && !scene.look.levels);
    }

    /// The scene draws with every switch off, and with the bare picture, at every lens,
    /// without a number that is not finite (the drawing functions keep their counts).
    #[test]
    fn every_lens_comes_to_rest_with_every_look() {
        for (i, lens) in Lens::ALL.into_iter().enumerate() {
            for look in [Look::FULL, Look::BARE, Look { levels: false, floor: false, limit: false, kept: false, descent: false, flow: false, names: false, numbers: false, bars: false, guides: false, ..Look::FULL }] {
                let mut scene = ProdL::new();
                scene.look = look;
                scene.lens = lens;
                scene.hand(Setting { layers: 1 + i, ..scene.set });
                for _ in 0..60 * 60 {
                    scene.advance(1.0 / 60.0, 1.0 / 60.0);
                    if scene.at_rest() {
                        break;
                    }
                }
                assert!(scene.at_rest(), "{lens:?} {look:?}");
            }
        }
    }

    /// The curves drawn in the slice are what they are said to be: the level lines and the
    /// floor have their products, the curve through a start of the slice its u² − v², a
    /// run's point is drawn at (w₁, √(L − 1)·v), and the ends of the stretch have S = 2/η.
    #[test]
    fn the_curves_of_the_slice_are_where_they_are_said_to_be() {
        for layers in 2..=MAX_L {
            for q in [1.0, -0.7, 2.0, 1e-3] {
                for side in [1.0, -1.0] {
                    let pts = level_points(layers, q, side, 50);
                    assert!(pts.iter().all(|w| close(product(&slice_start(layers, w[0], w[1])), q, 1e-9 * (1.0 + w[0].abs()))), "{layers} {q}");
                    assert!(pts.iter().all(|w| w[1] * side > 0.0));
                }
            }
            assert!(level_points(layers, 0.0, 1.0, 20).iter().all(|w| w[0] * w[1] == 0.0));
            let w = slice_start(layers, 0.4, -0.9);
            let at = in_picture(&w);
            assert!(close(at[0], 0.4, 1e-15) && close(at[1], -0.9 * ((layers - 1) as f64).sqrt(), 1e-12));
            for (a, eta) in [(1.0, 0.05), (-1.5, 0.1), (0.3, 0.5)] {
                for v in deepchain::slice_stretch(layers, a, 1.0, 2.0 / eta) {
                    let u = a / v.powi(layers as i32 - 1);
                    assert!(close(deepchain::slice_floor_sharpness(layers, 1.0, u, v), 2.0 / eta, 1e-8 / eta));
                }
            }
        }
        for w in [[0.3, 0.2], [2.5, 0.004], [-1.0, 0.5], [0.4, -0.4], [0.0, 1.0]] {
            let d = w[0] * w[0] - w[1] * w[1];
            assert!(kept_curve(w, 60, 4.5).iter().all(|p| close(p[0] * p[0] - p[1] * p[1], d, 1e-9 * (1.0 + p[0] * p[0]))));
        }
        // the slice's height is √(L − 1)·v so that a step of the flow, (du, dv) with every
        // other weight moving by dv, is as long in the picture as in the space of weights
        let ch = Chain::new(1.0, 1.0);
        for layers in 2..=MAX_L {
            let w = slice_start(layers, 0.7, 0.4);
            let g = ch.gradient(&w);
            let true_length = g.iter().map(|x| x * x).sum::<f64>().sqrt();
            let drawn = (g[0] * g[0] + (lift(layers) * g[1]).powi(2)).sqrt();
            assert!(close(true_length, drawn, 1e-12), "{layers}");
        }
    }

    /// Every depth's curve on the depth lens is the balanced flow: its points are times
    /// to products by the quadrature, and its half-way time is the library's.
    #[test]
    fn every_depth_is_the_balanced_flow() {
        let set = TRIALS[1].set.kept();
        let d = Depths::new(&set);
        for l in 1..=MAX_L {
            let w0 = d.sizes[l - 1].unwrap_or(f64::NAN);
            assert!(close(w0, set.size, 1e-15));
            let curve = &d.curves[l - 1];
            assert!(curve.len() == DEPTH_N && curve.windows(2).all(|p| p[1].0 >= p[0].0 && p[1].1 > p[0].1), "{l}");
            // against the flow of the whole row, at a few of its points
            for &(t, p) in curve.iter().step_by(40).skip(1) {
                let f = set.chain().flow(&balanced_start(l, 1.0, w0), t);
                assert!(close(product(&f), p, 1e-6), "{l}: {} for {p} at {t}", product(&f));
            }
            assert_eq!(d.halves[l - 1], deepchain::balanced_half(l, 1.0, 1.0, w0));
        }
        // the same product: each depth starts with this start's product
        let by = Depths::new(&Setting { by_product: true, ..set });
        for l in 1..=MAX_L {
            assert!(close(by.sizes[l - 1].unwrap_or(0.0).powi(l as i32), set.size.powi(set.layers as i32), 1e-15));
        }
        // and none where there is no balanced start like this one
        let wrong = Depths::new(&Setting { kind: Kind::Slice, uv: [-0.4, 0.5], ..set });
        assert!(wrong.sizes.iter().all(|x| x.is_none()) && wrong.curves.iter().all(|c| c.is_empty()));
    }

    /// Whatever is asked, by buttons, links or hands, every number stays finite, the words
    /// say nothing that is not a number, nothing panics, and the scene comes to rest.
    #[test]
    fn degenerate_input_leaves_everything_finite_and_comes_to_rest() {
        let starts = [[0.0, 0.0], [0.0, 1.5], [1.5, 0.0], [1.0, 1.0], [0.8, -0.8], [3.0, 3.0], [-3.0, 0.01], [f64::NAN, 1.0], [1e30, -1e30]];
        for layers in [1usize, 2, 3, 8] {
            for a in [0.0, 1.0, -2.0, f64::NAN] {
                for eta in [ETA_LO, 0.3, ETA_HI, f64::NAN] {
                    for (i, start) in starts.iter().enumerate() {
                        let kind = Kind::ALL[i % 3];
                        let set = Setting { layers, a, c: [C_LO, 1.0, C_HI][i % 3], eta, kind, size: [SIZE_LO, 0.3, SIZE_HI][i % 3], uv: *start, spread: [0.0, 1.0, SPREAD_HI][i % 3], seed: i as u64, by_product: i % 2 == 0, slopes: [3.0, 0.1, 4.0] };
                        let r = Run::new(set);
                        let k = r.set;
                        assert!(k.a.is_finite() && k.c > 0.0 && k.eta > 0.0 && k.uv.iter().all(|v| v.is_finite() && v.abs() <= W));
                        assert!(r.horizon.is_finite() && r.horizon > 0.0 && r.z.iter().all(|w| w.is_finite()), "{set:?}");
                        assert!(r.flow.iter().all(|w| w.is_finite()), "{set:?}");
                        assert!(r.ranges.iter().all(|v| v.is_finite()) && r.ranges[R_PROD] < r.ranges[R_PROD + 1], "{set:?}: {:?}", r.ranges);
                        for t in [0.0, 0.5 * r.horizon, r.horizon] {
                            assert!(r.along(t / k.eta).iter().all(|v| v.is_finite()) && r.flow_at(t).iter().all(|v| v.is_finite()));
                        }
                        let words = [ProdL::fate_words(&r), ProdL::flow_words(&r)].join(" ");
                        assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
                    }
                }
            }
        }
        // the scene, through buttons and hands, with every lens
        let mut scene = ProdL::new();
        for (i, start) in starts.iter().enumerate() {
            scene.lens = Lens::ALL[i % Lens::ALL.len()];
            scene.hand(Setting { layers: 1 + i % MAX_L, a: [0.0, 1.0, -2.0][i % 3], c: 1.0, eta: [0.05, 0.9, 2.0][i % 3], kind: Kind::ALL[i % 3], uv: *start, size: [0.02, 0.3, 2.0][i % 3], ..scene.set });
            for _ in 0..60 * 60 {
                scene.advance(1.0 / 60.0, 1.0 / 60.0);
                if scene.at_rest() {
                    break;
                }
            }
            assert!(scene.at_rest(), "{:?}", scene.set);
            assert!(scene.ink.ranges.shown.iter().all(|v| v.is_finite()), "{:?}", scene.ink.ranges.shown);
            assert!(scene.drawn.iter().flatten().all(|v| v.is_finite()));
            let words = scene.status();
            assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
            scene.set_up(i % TRIALS.len());
        }
    }

    /// A new setting from a button glides in: the start never jumps, and the film plays
    /// only once it has arrived; the two moving points never jump either.
    #[test]
    fn a_new_setting_glides_and_the_points_never_jump() {
        let mut scene = ProdL::new();
        for _ in 0..100 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
        }
        scene.set_up(2);
        let mut last = scene.shown().size;
        let mut dots = scene.drawn.clone();
        let mut played = false;
        for _ in 0..600 {
            scene.advance(1.0 / 60.0, 1.0 / 60.0);
            let now = scene.shown().size;
            assert!((now.ln() - last.ln()).abs() < 0.6, "{now} after {last}");
            for i in 0..2 {
                let d: f64 = scene.drawn[i].iter().zip(&dots[i]).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
                assert!(d < 0.6, "point {i} jumped {d}");
            }
            if scene.film.at() > 0.0 && !played {
                assert!(!scene.waiting && close(scene.shown().size, scene.set.size, 1e-5));
                played = true;
            }
            (last, dots) = (now, scene.drawn.clone());
        }
        assert!(played);
        // one step at a time
        scene.restart();
        scene.step_once();
        assert!(!scene.film.playing && close(scene.film.at(), scene.set.eta, 1e-9));
        scene.step_once();
        assert!(close(scene.film.at(), 2.0 * scene.set.eta, 1e-9));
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
                    assert!(inside(lay.bars) && inside(lay.lens) && lay.film.iter().chain(&lay.tabs).all(|r| inside(*r)), "{w}x{h}: {lay:?}");
                    let overlap = |a: Rect, b: Rect| a.0.x < b.1.x && b.0.x < a.1.x && a.0.y < b.1.y && b.0.y < a.1.y;
                    assert!(!overlap(lay.plane, lay.bars) && !overlap(lay.plane, lay.lens) && !overlap(lay.bars, lay.lens), "{w}x{h}: {lay:?}");
                    assert!(lay.lens.1.y - lay.lens.0.y > 120.0, "{w}x{h}: {lay:?}");
                }
            }
        }
    }
}
