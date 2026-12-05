//! A ReLU between two layers: y = Σⱼ w₁ⱼ σ(w₂ⱼ · x) for inputs x round a circle, with
//! σ(z) = z on the on side and ρz on the off side, beside the same network with ρ = 1,
//! which is the two linear layers of `prodn` with two inputs and one output. Gradient
//! descent and gradient flow from the same start, on one time axis.
//!
//! Three pictures: the plane of inner weights (each unit a dot at w₂ⱼ, the inputs on a
//! ring round it); the pull G(θ) of the residual on a unit pointing in each direction,
//! with every unit riding it (the picture of the turning); and the network's values
//! round the circle beside the targets. Charts over the shared time as tabs.
//!
//! The arithmetic is `crate::math::relunet`'s: the loss, its gradient, the flow (with a
//! step that adapts to the kinks), what each unit keeps, the pull, the Hessian.

use super::*;
use crate::math::relunet::{self, Flow, Net};
use crate::scenes::linalg::bench;
use crate::scenes::stats::plot::{self, Axis, Film, Label, Labels, Plot, Rect};
use std::f64::consts::PI;

pub const DEF: SceneDef = SceneDef {
    id: "prodrelu",
    title: "One ReLU in the middle: $y = w_1^\\top \\mathrm{relu}(W_2 x)$",
    group: GROUP,
    blurb: "Two layers with a ReLU between them, beside the same two layers without it: what of the linear story survives (the slow start, the balance each unit keeps, learning in stages) and what is new (several directions a unit can turn to, depending on where it starts, and units that go dark).",
    make: |_| Box::new(ProdRelu::new()),
};

// ----- the problem ---------------------------------------------------------------------

/// The most hidden units, and the fewest and most inputs.
const MOST_UNITS: usize = 16;
const INPUTS: [usize; 2] = [8, 48];
/// The arc the inputs cover (degrees), and the middle of it: straight up.
const ARC: [f64; 2] = [30.0, 360.0];
const ARC_MIDDLE: f64 = 90.0;
/// The size of the start, α (logarithmically), and the step η (logarithmically).
const SIZE: [f64; 2] = [1e-4, 1.0];
const ETA: [f64; 2] = [0.005, 4.0];

/// What is to be fitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    /// y = x₁: a line fits it.
    Line,
    /// y = |x₁|: no line fits better than the line y = 0.
    Abs,
    /// y = relu(d₁ · x) − ½ relu(d₂ · x): a network of two ReLU units.
    Teacher,
}

impl Target {
    const ALL: [Target; 3] = [Target::Line, Target::Abs, Target::Teacher];

    fn tag(self) -> &'static str {
        match self {
            Target::Line => "line",
            Target::Abs => "abs",
            Target::Teacher => "teacher",
        }
    }
}

/// A unit moved by hand: its weights (w₁ⱼ, w₂ⱼ) at the start, in place of the drawn ones.
type Moved = [Option<[f64; 3]>; MOST_UNITS];

/// Everything that defines the problem and the runs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    target: Target,
    /// The teacher's two directions (degrees).
    d1: f64,
    d2: f64,
    /// How many inputs, and the arc they cover (degrees).
    n: usize,
    arc: f64,
    /// Hidden units h, and ρ, the slope on the off side.
    h: usize,
    leak: f64,
    /// The start: α, balanced or not, its seed, and units moved by hand.
    size: f64,
    balanced: bool,
    seed: u64,
    moved: Moved,
    /// The step η.
    eta: f64,
}

impl Setup {
    /// The same, kept to the ranges the controls have (and a number for what is not one).
    fn kept(mut self) -> Setup {
        let keep = |v: f64, lo: f64, hi: f64, or: f64| if v.is_finite() { v.max(lo).min(hi) } else { or };
        self.d1 = keep(self.d1, -180.0, 180.0, 0.0);
        self.d2 = keep(self.d2, -180.0, 180.0, 120.0);
        self.n = self.n.max(INPUTS[0]).min(INPUTS[1]);
        self.arc = keep(self.arc, ARC[0], ARC[1], 360.0);
        self.h = self.h.clamp(1, MOST_UNITS);
        self.leak = keep(self.leak, 0.0, 1.0, 0.0);
        self.size = keep(self.size, SIZE[0], SIZE[1], 0.01);
        self.eta = keep(self.eta, ETA[0], ETA[1], 0.1);
        for m in self.moved.iter_mut() {
            if let Some(w) = m {
                if !w.iter().all(|v| v.is_finite() && v.abs() < 1e3) {
                    *m = None;
                }
            }
        }
        self
    }

    /// The inputs and their targets, and ρ.
    fn net(&self) -> Net {
        let xs = relunet::circle(self.n, self.arc.to_radians(), ARC_MIDDLE.to_radians());
        let ys = xs.iter().map(|x| self.target_at(*x)).collect();
        Net::new(xs, ys, self.leak)
    }

    /// The target at a point of the plane.
    fn target_at(&self, x: [f64; 2]) -> f64 {
        match self.target {
            Target::Line => x[0],
            Target::Abs => x[0].abs(),
            Target::Teacher => {
                let (a, b) = (relunet::heading(self.d1.to_radians()), relunet::heading(self.d2.to_radians()));
                relu(a[0] * x[0] + a[1] * x[1]) - 0.5 * relu(b[0] * x[0] + b[1] * x[1])
            }
        }
    }

    /// The start: drawn from the seed, with the units moved by hand in their places.
    fn start(&self) -> Vec<f64> {
        let mut w = relunet::start(self.h, self.size, self.balanced, self.seed);
        for (j, m) in self.moved.iter().enumerate().take(self.h) {
            if let Some(u) = m {
                w[3 * j..3 * j + 3].copy_from_slice(u);
            }
        }
        w
    }
}

fn relu(z: f64) -> f64 {
    z.max(0.0)
}

const NO_MOVED: Moved = [None; MOST_UNITS];

/// The setting the experiments start from, which each changes.
const BASE: Setup = Setup {
    target: Target::Line,
    d1: 0.0,
    d2: 120.0,
    n: 24,
    arc: 360.0,
    h: 8,
    leak: 0.0,
    size: 0.01,
    balanced: true,
    seed: 1,
    moved: NO_MOVED,
    eta: 0.1,
};

// ----- the runs -------------------------------------------------------------------------

/// The flow is recorded every REC of time (its own spacing, whatever η is).
const REC: f64 = 0.05;
/// The most steps of descent a run takes.
const MOST_STEPS: usize = 12_000;
/// The longest time a run is followed for, and the least before it may be called over.
const T_CAP: f64 = 300.0;
const T_LEAST: f64 = 12.0;
/// The most points a run's path or series is drawn through.
const DRAWN: usize = 500;
/// The most steps the flow of a run takes (a few seconds of work at the most units and
/// inputs): beyond them it is shown as far as it got.
const FLOW_STEPS_MOST: usize = 600_000;
/// The most sharpness samples a run takes, for each rule.
const SHARP_SAMPLES: usize = 300;

/// Where the work on a run has got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The flow (and descent beside it) until it is over.
    Running,
    /// Descent and the flow on to the time shown.
    Extending,
    /// The sharpness along both.
    Sharp,
    Done,
}

/// One setting worked out, a slice at a time: gradient flow (recorded every REC) and
/// gradient descent (every step) from the same start, until both are over, and the
/// sharpness along each.
#[derive(Clone, Debug)]
struct Run {
    setup: Setup,
    net: Net,
    h: usize,
    start: Vec<f64>,
    phase: Phase,
    flow: Flow,
    /// The flow's weights at t = k·REC (3h numbers each), and its losses there.
    fw: Vec<f64>,
    fl: Vec<f64>,
    /// Descent's weights after k steps, and its losses; where it is.
    dw: Vec<f64>,
    dl: Vec<f64>,
    /// Descent was thrown off (its weights grew without bound) at this step.
    thrown: Option<usize>,
    /// When the flow was found to be over (or the time ran out), and the time shown.
    over: f64,
    horizon: f64,
    /// The sharpness at every `fs_every`-th flow sample and every `ds_every`-th step.
    fs: Vec<f64>,
    ds: Vec<f64>,
    fs_every: usize,
    ds_every: usize,
    sdir: Option<Vec<f64>>,
    /// The pull at the start, G(θ), at 361 angles from −180° to 180°.
    g0: Vec<f64>,
}

/// The angles the pull and the function are drawn at: 361, from −180° to 180°.
const ANGLES: usize = 361;

fn angle_at(k: usize) -> f64 {
    (-180.0 + 360.0 * k as f64 / (ANGLES - 1) as f64).to_radians()
}

impl Run {
    fn new(setup: Setup) -> Run {
        let setup = setup.kept();
        let net = setup.net();
        let start = setup.start();
        let h = setup.h;
        let g0 = (0..ANGLES).map(|k| net.pull_at_start(angle_at(k))).collect();
        let l0 = net.loss(&start);
        Run {
            setup,
            h,
            phase: Phase::Running,
            flow: Flow::new(start.clone()),
            fw: start.clone(),
            fl: vec![l0],
            dw: start.clone(),
            dl: vec![l0],
            thrown: None,
            over: 0.0,
            horizon: 1.0,
            fs: Vec::new(),
            ds: Vec::new(),
            fs_every: 1,
            ds_every: 1,
            sdir: None,
            g0,
            start,
            net,
        }
    }

    fn done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// The flow's samples and descent's steps recorded.
    fn flow_samples(&self) -> usize {
        self.fl.len()
    }

    fn steps(&self) -> usize {
        self.dl.len() - 1
    }

    fn eta(&self) -> f64 {
        self.setup.eta
    }

    /// The flow's weights at sample k (the last past the end).
    fn fw_at(&self, k: usize) -> &[f64] {
        let m = 3 * self.h;
        let k = k.min(self.flow_samples() - 1);
        &self.fw[k * m..(k + 1) * m]
    }

    /// Descent's weights after k steps (the last past the end).
    fn dw_at(&self, k: usize) -> &[f64] {
        let m = 3 * self.h;
        let k = k.min(self.steps());
        &self.dw[k * m..(k + 1) * m]
    }

    /// One step of descent on, recorded; false once it is thrown off or the steps run out.
    fn descend(&mut self) -> bool {
        if self.thrown.is_some() || self.steps() >= MOST_STEPS {
            return false;
        }
        let next = self.net.step(self.dw_at(self.steps()), self.setup.eta);
        if !next.iter().all(|v| v.is_finite() && v.abs() < 1e6) {
            self.thrown = Some(self.steps() + 1);
            return false;
        }
        self.dl.push(self.net.loss(&next));
        self.dw.extend_from_slice(&next);
        true
    }

    /// The flow one REC on, recorded.
    /// (A slice of steps at a time, so that the work's allowance is looked at now and then:
    /// `Some(false)` when the slice ended before the next sample, `None` when the flow can go
    /// no further, its weights no longer numbers or its steps all spent.)
    fn flow_on(&mut self) -> Option<bool> {
        let to = self.flow_samples() as f64 * REC;
        if self.flow.steps >= FLOW_STEPS_MOST || !self.flow.w.iter().all(|v| v.is_finite()) {
            return None;
        }
        if !self.flow.advance(&self.net, to, 2000) {
            return if self.flow.w.iter().all(|v| v.is_finite()) && self.flow.t < to { Some(false) } else { None };
        }
        self.fl.push(self.net.loss(&self.flow.w));
        self.fw.extend_from_slice(&self.flow.w);
        Some(true)
    }

    /// The flow one REC on, recorded (all of it, whatever it takes): false if it can go
    /// no further.
    fn flow_whole(&mut self) -> bool {
        loop {
            match self.flow_on() {
                Some(true) => return true,
                Some(false) => continue,
                None => return false,
            }
        }
    }

    /// Whether the flow is over at its latest sample: the loss has fallen to a
    /// hundred-millionth of where it started; or it has fallen by less than a
    /// hundred-thousandth of that over the last half of the time and no unit's size is
    /// growing faster than a thousandth of itself per unit of time.
    fn flow_over(&self) -> bool {
        let k = self.flow_samples() - 1;
        let t = k as f64 * REC;
        let l0 = self.fl[0].max(1e-300);
        if t >= T_CAP - 1e-9 || self.fl[k] <= 1e-8 * l0 {
            return true;
        }
        if t < T_LEAST {
            return false;
        }
        let fell = self.fl[k / 2] - self.fl[k];
        if fell > 1e-5 * l0 {
            return false;
        }
        let w = self.fw_at(k);
        let g = self.net.gradient(w);
        (0..self.h).all(|j| {
            let u = &w[3 * j..3 * j + 3];
            let sq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
            sq == 0.0 || -(u[0] * g[3 * j] + u[1] * g[3 * j + 1] + u[2] * g[3 * j + 2]) / sq <= 1e-3
        })
    }

    /// Work on it until `budget` is spent (one piece of work at least).
    fn work(&mut self, budget: &crate::clock::Budget) {
        let mut first = true;
        while !self.done() && (first || !budget.spent()) {
            first = false;
            match self.phase {
                Phase::Running => {
                    // a sample at a go, descent beside it
                    match self.flow_on() {
                        Some(true) => {
                            let t = (self.flow_samples() - 1) as f64 * REC;
                        while (self.steps() as f64) * self.eta() < t - 1e-9 && self.descend() {}
                            let whole = (t - t.round()).abs() < 1e-9;
                            if whole && self.flow_over() {
                                self.over = t;
                                self.phase = Phase::Extending;
                            }
                        }
                        Some(false) => {}
                        None => {
                            self.over = (self.flow_samples() - 1) as f64 * REC;
                            self.phase = Phase::Extending;
                        }
                    }
                }
                Phase::Extending => {
                    // descent on to half as long again, then the time shown, then both to it
                    let reach = (1.5 * self.over).max(T_LEAST);
                    let mut n = 0;
                    while (self.steps() as f64) * self.eta() < reach && n < 4000 && self.descend() {
                        n += 1;
                    }
                    if n < 4000 {
                        self.horizon = self.horizon_of();
                        while ((self.flow_samples() - 1) as f64 * REC) < self.horizon - 1e-9 && self.flow_whole() {}
                        while (self.steps() as f64) * self.eta() < self.horizon - 1e-9 && self.descend() {}
                        self.fs_every = self.flow_samples().div_ceil(SHARP_SAMPLES).max(1);
                        self.ds_every = (self.steps() + 1).div_ceil(SHARP_SAMPLES).max(1);
                        self.phase = Phase::Sharp;
                    }
                }
                Phase::Sharp => {
                    for _ in 0..8 {
                        let (nf, nd) = (self.flow_samples().div_ceil(self.fs_every), (self.steps() + 1).div_ceil(self.ds_every));
                        if self.fs.len() < nf {
                            let w = self.fw_at(self.fs.len() * self.fs_every).to_vec();
                            let s = self.sharp(&w);
                            self.fs.push(s);
                        } else if self.ds.len() < nd {
                            let w = self.dw_at(self.ds.len() * self.ds_every).to_vec();
                            let s = self.sharp(&w);
                            self.ds.push(s);
                        } else {
                            self.phase = Phase::Done;
                            break;
                        }
                    }
                }
                Phase::Done => {}
            }
        }
    }

    /// The sharpness at `w` (the on/off pattern held), the search started from the last.
    fn sharp(&mut self, w: &[f64]) -> f64 {
        let (s, dir) = self.net.sharpness(w, self.sdir.as_deref(), 400);
        self.sdir = s.is_finite().then_some(dir);
        s
    }

    /// Work on it to the end (the tests, and the shots).
    fn finish(&mut self) {
        let unlimited = crate::clock::Budget::new(f64::INFINITY);
        while !self.done() {
            self.work(&unlimited);
        }
    }

    /// The time shown: until both have come within a thousandth of the way from their
    /// start to where they are last, with a fifth more; no longer than what was worked
    /// out, and at least a little.
    fn horizon_of(&self) -> f64 {
        let settle = |losses: &[f64], spacing: f64| {
            let (l0, end) = (losses[0], losses[losses.len() - 1]);
            let tol = 1e-3 * (l0 - end).abs().max(1e-12 * l0.max(1e-300));
            losses.iter().rposition(|l| (l - end).abs() > tol).map_or(0.0, |k| (k + 1) as f64 * spacing)
        };
        let f = settle(&self.fl, REC);
        let d = match self.thrown {
            Some(k) => k as f64 * self.eta(),
            None => settle(&self.dl, self.eta()),
        };
        let most = (1.5 * self.over).max(T_LEAST).min(MOST_STEPS as f64 * self.eta()).min(T_CAP);
        // (a flow that has not fitted is shown on to where it was found to stand still, or
        // twice as long as it took to get there, so that what it stands at can be seen)
        let fitted = self.fl[self.flow_samples() - 1] <= 1e-4 * self.fl[0];
        let settled = f.max(d);
        let shown = if fitted { 1.2 * settled } else { (1.2 * settled).max(self.over.min(2.0 * settled)) };
        shown.max(2.0).max(4.0 * self.eta()).min(most)
    }

    // ----- what is drawn at a time -----

    /// The flow at time t (between samples, on the straight line between them).
    fn flow_at(&self, t: f64) -> Vec<f64> {
        let place = (t.max(0.0) / REC).min((self.flow_samples() - 1) as f64);
        let k = place.floor() as usize;
        let s = place - k as f64;
        let (a, b) = (self.fw_at(k), self.fw_at(k + 1));
        a.iter().zip(b).map(|(x, y)| x + (y - x) * s).collect()
    }

    /// Descent at time t: after t/η steps (a share of a step is that much of the straight
    /// line to the next).
    fn desc_at(&self, t: f64) -> Vec<f64> {
        let place = (t.max(0.0) / self.eta()).min(self.steps() as f64);
        let k = place.floor() as usize;
        let s = place - k as f64;
        let (a, b) = (self.dw_at(k), self.dw_at(k + 1));
        a.iter().zip(b).map(|(x, y)| x + (y - x) * s).collect()
    }

    /// The flow's loss at time t, and descent's (its last whole step).
    fn flow_loss(&self, t: f64) -> f64 {
        self.net.loss(&self.flow_at(t))
    }

    fn desc_loss(&self, t: f64) -> f64 {
        let k = ((t / self.eta() + 1e-9).floor().max(0.0) as usize).min(self.steps());
        self.dl[k]
    }

    /// The flow's samples up to time t, every `every`-th (with the last).
    fn flow_times(&self, upto: f64) -> Vec<usize> {
        let last = ((upto / REC).ceil() as usize).min(self.flow_samples() - 1);
        let every = (last / DRAWN).max(1);
        let mut k: Vec<usize> = (0..=last).step_by(every).collect();
        if k.last() != Some(&last) {
            k.push(last);
        }
        k
    }

    /// Descent's steps up to time t, every `every`-th (with the last).
    fn desc_steps(&self, upto: f64) -> Vec<usize> {
        let last = ((upto / self.eta()).ceil() as usize).min(self.steps());
        let every = (last / DRAWN).max(1);
        let mut k: Vec<usize> = (0..=last).step_by(every).collect();
        if k.last() != Some(&last) {
            k.push(last);
        }
        k
    }
}

// ----- what the runs show ------------------------------------------------------------------

/// A stretch of time at least STAGE_LEAST long over which the flow's loss falls slowly
/// (by less than 1 % of itself over the two units of time about each of its moments, a
/// break of under a unit of time allowed), at a level below 95 % of where it started and
/// above 1 % of it: a stage the learning pauses at.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Stage {
    from: f64,
    to: f64,
    level: f64,
}

const STAGE_LEAST: f64 = 3.0;

impl Run {
    /// The stages of the flow's loss, in order.
    fn stages(&self) -> Vec<Stage> {
        let l0 = self.fl[0];
        // (as far as the time shown)
        let n = self.flow_samples().min((self.horizon / REC).floor() as usize + 1).max(1);
        let w = (1.0 / REC).round() as usize;
        let slow = |k: usize| {
            let (a, b) = (k.saturating_sub(w), (k + w).min(n - 1));
            let l = self.fl[k];
            l < 0.95 * l0 && l > 0.01 * l0 && self.fl[a] - self.fl[b] <= 0.01 * l
        };
        let mut out: Vec<(usize, usize)> = Vec::new();
        let mut k = 0;
        while k < n {
            if !slow(k) {
                k += 1;
                continue;
            }
            let a = k;
            while k + 1 < n && slow(k + 1) {
                k += 1;
            }
            out.push((a, k));
            k += 1;
        }
        // (a stretch broken for a moment, under a unit of time, is one stage)
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (a, b) in out {
            match merged.last_mut() {
                Some(last) if (a - last.1) as f64 * REC <= 1.0 => last.1 = b,
                _ => merged.push((a, b)),
            }
        }
        merged
            .into_iter()
            .filter(|(a, b)| (b - a) as f64 * REC >= STAGE_LEAST)
            .map(|(a, b)| Stage { from: a as f64 * REC, to: b as f64 * REC, level: self.fl[(a + b) / 2] })
            .collect()
    }

    /// The first time the flow's loss is at or below `level` (between samples, on the
    /// straight line between them), if it gets there.
    fn flow_reaches(&self, level: f64) -> Option<f64> {
        let k = self.fl.iter().position(|l| *l <= level)?;
        if k == 0 {
            return Some(0.0);
        }
        let (a, b) = (self.fl[k - 1], self.fl[k]);
        Some(((k - 1) as f64 + if a > b { (a - level) / (a - b) } else { 1.0 }) * REC)
    }

    /// The same for descent: its first step at or below `level`, times η.
    fn desc_reaches(&self, level: f64) -> Option<f64> {
        self.dl.iter().position(|l| *l <= level).map(|k| k as f64 * self.eta())
    }

    /// The units that grow: those whose size at the end of the flow is at least a tenth
    /// of the largest's.
    fn grown(&self) -> Vec<usize> {
        let end = self.fw_at(usize::MAX);
        let most = (0..self.h).map(|j| relunet::size(end, j)).fold(0.0, f64::max);
        (0..self.h).filter(|&j| most > 0.0 && relunet::size(end, j) >= 0.1 * most).collect()
    }

    /// When the turning is over: the first time after which every unit that grows stays
    /// within `within` degrees of the direction it ends in (under the flow).
    fn turned(&self, within: f64) -> f64 {
        let grown = self.grown();
        let end = self.fw_at(usize::MAX).to_vec();
        let last_out = (0..self.flow_samples()).rev().find(|&k| {
            let w = self.fw_at(k);
            grown.iter().any(|&j| apart_deg(relunet::direction(w, j), relunet::direction(&end, j)) > within)
        });
        last_out.map_or(0.0, |k| (k + 1) as f64 * REC)
    }

    /// The widest a group of units that grow is spread at time t, under the flow: units
    /// that end within 10° of each other are a group; its spread is the largest angle
    /// between two of its units at t (degrees).
    fn spread(&self, t: f64) -> f64 {
        let grown = self.grown();
        let end = self.fw_at(usize::MAX).to_vec();
        let now = self.flow_at(t);
        let mut most = 0.0f64;
        for &a in &grown {
            for &b in &grown {
                if apart_deg(relunet::direction(&end, a), relunet::direction(&end, b)) <= 10.0 {
                    most = most.max(apart_deg(relunet::direction(&now, a), relunet::direction(&now, b)));
                }
            }
        }
        most
    }
}

/// The angle between two directions given in radians, in degrees (0 to 180).
fn apart_deg(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(2.0 * PI);
    d.min(2.0 * PI - d).to_degrees()
}

// ----- the lenses, what is on the picture, and the experiments --------------------------------

/// The charts over the shared time axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    Loss,
    Sizes,
    Angles,
    Kept,
    Sharp,
}

impl Lens {
    const ALL: [Lens; 5] = [Lens::Loss, Lens::Sizes, Lens::Angles, Lens::Kept, Lens::Sharp];

    fn word(self) -> &'static str {
        match self {
            Lens::Loss => "loss",
            Lens::Sizes => "sizes",
            Lens::Angles => "directions",
            Lens::Kept => "kept",
            Lens::Sharp => "sharpness",
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Lens::Loss => "loss",
            Lens::Sizes => "sizes",
            Lens::Angles => "angles",
            Lens::Kept => "kept",
            Lens::Sharp => "sharp",
        }
    }
}

/// What a narrow screen shows under the plane: the pull, the function, or a time chart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phone {
    Pull,
    Function,
    Time,
}

/// What is drawn on the picture: a switch for each kind of thing, and how strongly the
/// dense ones are drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    /// The plane: each unit at a distance set by the logarithm of its size.
    log: bool,
    /// Each unit's edge, the line through the origin between its on and off sides.
    edges: bool,
    edges_k: f32,
    /// The paths of the flow and of descent in the plane.
    flow_paths: bool,
    desc_paths: bool,
    paths_k: f32,
    /// The units where the flow and descent have them now.
    flow_units: bool,
    desc_units: bool,
    /// The inputs on their ring; the pull at the start; each unit's own part of the
    /// function; names on the picture; numbers along the axes.
    inputs: bool,
    start_pull: bool,
    parts: bool,
    parts_k: f32,
    labels: bool,
    numbers: bool,
    /// The side charts: the pull, the function, the chart over time.
    pull_chart: bool,
    func_chart: bool,
    time_chart: bool,
}

impl Look {
    const FULL: Look = Look {
        log: false,
        edges: true,
        edges_k: 0.6,
        flow_paths: true,
        desc_paths: true,
        paths_k: 1.0,
        flow_units: true,
        desc_units: true,
        inputs: true,
        start_pull: true,
        parts: true,
        parts_k: 0.6,
        labels: true,
        numbers: true,
        pull_chart: true,
        func_chart: true,
        time_chart: true,
    };

    /// The paths and their points, and nothing else (the view kept as it is).
    fn bare(self) -> Look {
        Look { edges: false, inputs: false, start_pull: false, parts: false, labels: false, numbers: false, ..Look::FULL }.with_view(self.log)
    }

    fn with_view(self, log: bool) -> Look {
        Look { log, ..self }
    }

    /// As a link carries it: the switches as letters (capital: on), the strengths after.
    fn code(&self) -> String {
        let bits = [
            (self.log, 'g'),
            (self.edges, 'e'),
            (self.flow_paths, 'f'),
            (self.desc_paths, 'd'),
            (self.flow_units, 'u'),
            (self.desc_units, 'v'),
            (self.inputs, 'i'),
            (self.start_pull, 's'),
            (self.parts, 'p'),
            (self.labels, 'l'),
            (self.numbers, 'n'),
            (self.pull_chart, 'a'),
            (self.func_chart, 'b'),
            (self.time_chart, 'c'),
        ];
        let letters: String = bits.iter().map(|(on, c)| if *on { c.to_ascii_uppercase() } else { *c }).collect();
        format!("{letters},{},{},{}", bench::link_number(self.edges_k), bench::link_number(self.paths_k), bench::link_number(self.parts_k))
    }

    fn from_code(code: &str, or: Look) -> Look {
        let mut parts = code.split(',');
        let letters = parts.next().unwrap_or("");
        let mut l = or;
        for c in letters.chars() {
            let on = c.is_ascii_uppercase();
            match c.to_ascii_lowercase() {
                'g' => l.log = on,
                'e' => l.edges = on,
                'f' => l.flow_paths = on,
                'd' => l.desc_paths = on,
                'u' => l.flow_units = on,
                'v' => l.desc_units = on,
                'i' => l.inputs = on,
                's' => l.start_pull = on,
                'p' => l.parts = on,
                'l' => l.labels = on,
                'n' => l.numbers = on,
                'a' => l.pull_chart = on,
                'b' => l.func_chart = on,
                'c' => l.time_chart = on,
                _ => {}
            }
        }
        let mut k = parts.map(|p| p.parse::<f32>().ok().filter(|v| v.is_finite()).map(|v| v.clamp(0.15, 1.0)));
        if let Some(Some(v)) = k.next() {
            l.edges_k = v;
        }
        if let Some(Some(v)) = k.next() {
            l.paths_k = v;
        }
        if let Some(Some(v)) = k.next() {
            l.parts_k = v;
        }
        l
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    setup: Setup,
    lens: Lens,
    phone: Phone,
    log: bool,
}

const fn setup(target: Target, leak: f64, size: f64, seed: u64, eta: f64) -> Setup {
    Setup { target, leak, size, seed, eta, ..BASE }
}

const TRIALS: [Trial; 9] = [
    Trial {
        button: "a line, no ReLU",
        caption: r"With $\rho = 1$ this is the two linear layers of the scene on layers of any size, with two inputs and one output. Round the whole circle the inputs' second moments are $\tfrac12 I$, the best line is $A = 2\operatorname{mean}_i y_i x_i = (1, 0)$, and the pull is one cosine, $G(\theta) = \tfrac12\cos\theta$: one top, at 0°, and one bottom, at 180°. A unit with $w_{1j} > 0$ climbs towards 0° and one with $w_{1j} < 0$ descends towards 180°; both make the same line, and the loss falls once, half-way at $t = 7.55$ (descent, $\eta = 0.1$: 7.8). Here 7 of the 8 units have $w_{1j} > 0$; the four that grow end within 3.1° of 0°. Once the line is fitted $G$ is 0 in every direction, and the small units stop turning where they are.",
        setup: setup(Target::Line, 1.0, 0.01, 1, 0.1),
        lens: Lens::Loss,
        phone: Phone::Pull,
        log: true,
    },
    Trial {
        button: "a line, with the ReLU",
        caption: r"The same start with the ReLU. Each unit now answers on half the circle, and the pull is a quarter of a cosine (exactly $\tfrac14\cos\theta$ for an even number of inputs round the circle: paired with its opposite, a ReLU unit is half a line for a target that changes sign with $x$). The units still climb towards 0° or descend towards 180°, but the two groups now do different jobs: the units at 0° make $x_1$ where it is positive, and the one unit with $w_{1j} < 0$, at 180°, makes it where it is negative. Half-way at $t = 18.0$, 2.4 times as long as without the ReLU, in part because at the top a balanced unit's size grows at the rate $2G = \tfrac12$ instead of 1. The units that grow end within 2.9° of 0° or 180°.",
        setup: setup(Target::Line, 0.0, 0.01, 1, 0.1),
        lens: Lens::Loss,
        phone: Phone::Pull,
        log: true,
    },
    Trial {
        button: "no line fits, no ReLU",
        caption: r"$y = |x_1|$: $\operatorname{mean}_i y_i x_i = 0$, so the best line is the flat one and the pull at the start is 0 in every direction: the units hardly move (in the time shown none turns by as much as 0.4° or changes its size by as much as 2 %). Without the ReLU the loss is $\tfrac12\operatorname{mean} y^2 + \tfrac14|P|^2$, with $P = \sum_j w_{1j} w_{2j}$: it starts $\tfrac14|P_0|^2 = 1.31 \times 10^{-7}$ above 0.25 and falls towards 0.25 (to $1.25 \times 10^{-7}$ above it at the end shown), never below. Nothing is learned.",
        setup: setup(Target::Abs, 1.0, 0.01, 1, 0.1),
        lens: Lens::Loss,
        phone: Phone::Pull,
        log: true,
    },
    Trial {
        button: "no line fits, with the ReLU",
        caption: r"With the ReLU the pull at the start is highest at 0° and 180° (0.25) and above 0 everywhere: a unit with $w_{1j} > 0$ climbs towards a top and grows, one with $w_{1j} < 0$ shrinks. Here three reach 0° and grow, and the loss pauses at 0.125 from $t = 20$ to 43: a stage, the best fit there is with units pointing at 0° alone ($\tfrac18$; what is left is $\operatorname{relu}(-x_1)$). A fourth unit with $w_{1j} > 0$ had stopped beside them, at 29°, with inputs where $x_1 < 0$ on its on side; once they fit the right half the pull is highest at 180°, and it turns through 90° to 180° and grows. The loss is below 1 % of its start at $t = 58$. From the same start ten times smaller ($\alpha = 0.001$) that unit gathers with the others (3° from 0°), and the loss stays at 0.125 to the end shown, $t = 94$: a balanced unit's $w_{1j}$ never changes sign under the flow, so no unit with $w_{1j} < 0$ can help.",
        setup: setup(Target::Abs, 0.0, 0.01, 36, 0.1),
        lens: Lens::Loss,
        phone: Phone::Time,
        log: true,
    },
    Trial {
        button: "turn, then grow",
        caption: r"The start a hundred times smaller than in “a line, with the ReLU”, $\alpha = 10^{-4}$. While the weights are tiny a unit's direction moves at a speed that does not depend on its size, and the directions do the same in the same time: every unit that grows is within 5° of where it ends by $t = 16.3$ from this start, 16.4 from the larger. The loss has fallen by 1 % only at $t = 26.1$, against 7.58 from $\alpha = 10^{-2}$ and 16.9 from $10^{-3}$: 9.3 and 9.2 more for each tenfold smaller start, against $4\ln 10 = 9.21$, the time a unit's size takes to grow a hundredfold at the rate $2G(0°) = \tfrac12$. By then each group is gathered within 0.45° (4.50° from $10^{-3}$, 45.5° from $10^{-2}$): ten times tighter for each tenfold smaller start. First the units turn, then they grow.",
        setup: setup(Target::Line, 0.0, 1e-4, 1, 0.1),
        lens: Lens::Angles,
        phone: Phone::Pull,
        log: true,
    },
    Trial {
        button: "what each unit keeps",
        caption: r"An unbalanced start ($\alpha = 0.1$) with the ReLU and a long step, $\eta = 0.5$. Each unit has its own $w_{1j}^2 - |w_{2j}|^2$ (one level for each), and the flow keeps every one: the dashed lines are flat (they move by less than $10^{-10}$ in this run). Each step of descent changes it by $\eta^2(g_{1j}^2 - |g_{2j}|^2)$, the unit's two gradients' squared sizes: a staircase. The largest change, 0.0130, is from 0.0447 to 0.0316; another unit's goes from 0.0014 to −0.0083, through 0, so that by the end its $|w_{2j}|$ is the larger of its two. With this step descent stays near the flow: 0.031 apart, at most, in any weight at the flow's half-way time.",
        setup: Setup { balanced: false, ..setup(Target::Line, 0.0, 0.1, 1, 0.5) },
        lens: Lens::Kept,
        phone: Phone::Time,
        log: false,
    },
    Trial {
        button: "the slope on the off side",
        caption: r"$y = |x_1|$ with a leaky ReLU, $\rho = 0.5$. For this target the part of the pull a line could make is 0, so the pull at the start is $(1 - \rho)$ times the ReLU's (for inputs in opposite pairs): the same two tops, half as high, and everything early half as fast. Each unit's part is a line plus $(1 - \rho)$ times a ReLU unit's part, and only the second can help with this target, so the units grow larger (the largest ends at 1.36, against 0.677 with the ReLU). 99 % of the loss is gone at $t = 47.9$; with $\rho = 0$, 0.25, 0.75 and 0.9, at 23.1, 31.0, 101 and 271: about $1/(1 - \rho)$ times as long as with the ReLU, and more as $\rho$ nears 1. At $\rho = 1$, never. Drag $\rho$ from 1 down to 0 and watch the pull grow from 0 into its two tops.",
        setup: setup(Target::Abs, 0.5, 0.01, 1, 0.1),
        lens: Lens::Loss,
        phone: Phone::Pull,
        log: true,
    },
    Trial {
        button: "a teacher of two units",
        caption: r"A teacher, $\operatorname{relu}(d_1 \cdot x) - \tfrac12\operatorname{relu}(d_2 \cdot x)$, with $d_1$ at 0° and $d_2$ at 120°. The pull at the start is highest at −7.5°, near $d_1$, and lowest at 142.5°, 22.5° beyond $d_2$. The units with $w_{1j} > 0$ gather near $d_1$ and fit most of the teacher; the loss pauses at 0.0282 from $t = 25$ to 39 (a stage), those units held at −7.5° with their edges on an input (see “Gradient flow” under Words), while the one unit with $w_{1j} < 0$ that grows turns from 173° to 120°. Below 1 % of the start at $t = 65$. At the end the units that grow point within 0.1° of $d_1$ (their sizes adding up to 1.00) or of $d_2$ (size 0.500): the teacher's two units found. Turn the green arrows for another teacher.",
        setup: setup(Target::Teacher, 0.0, 0.01, 1, 0.1),
        lens: Lens::Loss,
        phone: Phone::Function,
        log: false,
    },
    Trial {
        button: "half a circle: a dark unit",
        caption: r"Inputs on the upper half of the circle only, $y = x_1$. The one unit with $w_{1j} < 0$ starts at −43°, descends the pull towards −90° and goes dark at $t = 8$: no input is left on its on side, both its gradients are 0, and it never moves again. The units with $w_{1j} > 0$ fit the right part of the arc; nothing can fit the left, and the loss stays at 0.125 to the end shown. Two more units end dark. With a little slope on the off side no unit is dark: with $\rho = 0.01$ that unit turns back, grows, and fits the left part, and 99 % of the loss is gone at $t = 85$ (with $\rho = 0.03$, at 49; 0.1, 38).",
        setup: Setup { arc: 180.0, ..setup(Target::Line, 0.0, 0.01, 1, 0.1) },
        lens: Lens::Angles,
        phone: Phone::Pull,
        log: true,
    },
];

/// The experiment the scene opens with.
const OPENING: usize = 1;

/// A run plays in this many seconds of the scene's time.
const FILM_SECONDS: f64 = 9.0;
/// How long a hand must rest before the charts' ranges move to the new run.
const HAND_REST: f64 = 0.3;
/// How fast what is drawn follows where the film has it (each of two eases covers two
/// thirds of the way in this many seconds), and after a jump.
const FOLLOW: f64 = 0.035;
const CATCH_UP: f64 = 0.12;

// ----- the scene ------------------------------------------------------------------------------

pub struct ProdRelu {
    setup: Setup,
    run: Run,
    lens: Lens,
    phone: Phone,
    look: Look,
    film: Film,
    /// The run is being worked out: the picture shows as far as it has got, and the
    /// film starts once it is done (from the start, for a button's setting).
    waiting: bool,
    play_when_done: bool,
    /// The scene's clock (real seconds), and when a hand last moved a setting.
    clock: f64,
    hand_at: f64,
    /// What is drawn of the units (flow, then descent: w₁, w₂ for each unit slot),
    /// following where the film has them through two eases; and the time drawn.
    drawn: [[[f64; 3]; MOST_UNITS]; 2],
    between: [[[f64; 3]; MOST_UNITS]; 2],
    time_drawn: [f64; 2],
    catching: bool,
    /// The charts' ranges, gliding; and the ranges they glide to, worked out once for
    /// each run, lens and view (the key: the run's number, the lens).
    ranges: plot::Glide,
    goal_cache: Option<((u64, Lens), [f32; RANGES])>,
    runs: u64,
    /// The ranges the axes took their ticks from last frame.
    axes_goal: [f64; RANGES],
    /// Each unit's path in the plane's units, the flow's and descent's, with the time of
    /// each point: kept while the run, the view and the plane's scale stand still.
    path_cache: Option<(PathKey, std::rc::Rc<Paths>)>,
    ranges_moving: bool,
    axes: [Axis; 8],
    labels: [Labels; 4],
    labels_moving: bool,
}

// (the ranges, by place in `ranges`)
const R_T: usize = 0;
const R_PLANE: usize = 1;
const R_LO: usize = 2;
const R_HI: usize = 3;
const R_G: usize = 4;
const R_F: usize = 6;
const R_LENS: usize = 8;
const RANGES: usize = 10;

impl ProdRelu {
    fn new() -> ProdRelu {
        let t = &TRIALS[OPENING];
        let setup = t.setup.kept();
        let mut run = Run::new(setup);
        // (the opening run is worked out at once, so that the scene opens playing)
        run.finish();
        let mut film = Film::new(run.horizon, FILM_SECONDS);
        film.play();
        let mut s = ProdRelu {
            setup,
            lens: t.lens,
            phone: t.phone,
            look: Look::FULL.with_view(t.log),
            film,
            waiting: false,
            play_when_done: false,
            clock: 0.0,
            hand_at: f64::NEG_INFINITY,
            drawn: [[[0.0; 3]; MOST_UNITS]; 2],
            between: [[[0.0; 3]; MOST_UNITS]; 2],
            time_drawn: [0.0; 2],
            catching: false,
            ranges: plot::Glide::default(),
            goal_cache: None,
            runs: 0,
            axes_goal: [0.0; RANGES],
            path_cache: None,
            ranges_moving: false,
            axes: Default::default(),
            labels: Default::default(),
            labels_moving: false,
            run,
        };
        let to = s.targets();
        (s.drawn, s.between) = (to, to);
        let goal = s.goal();
        s.ranges.snap(&goal);
        s.goal_cache = Some(((s.runs, s.lens), goal));
        s
    }

    /// Set up experiment k: every setting it depends on; its film plays from the start.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.lens = t.lens;
        self.phone = t.phone;
        self.look = self.look.with_view(t.log);
        self.ask(t.setup);
    }

    /// A setting asked for by a button: worked out, then played from the start.
    fn ask(&mut self, setup: Setup) {
        self.setup = setup.kept();
        self.run = Run::new(self.setup);
        self.runs += 1;
        self.waiting = true;
        self.play_when_done = true;
        self.catching = true;
        self.hand_at = f64::NEG_INFINITY;
    }

    /// A setting moved by hand: worked out, and shown whole (play shows it from the start).
    fn hand(&mut self, setup: Setup) {
        let setup = setup.kept();
        if setup == self.setup {
            return;
        }
        self.setup = setup;
        self.run = Run::new(setup);
        self.runs += 1;
        self.waiting = true;
        self.play_when_done = false;
        self.catching = true;
        self.hand_at = self.clock;
    }

    fn hand_moving(&self) -> bool {
        self.clock - self.hand_at < HAND_REST
    }

    /// The time shown: the film's, or while the run is worked out, as far as it has got.
    fn now(&self) -> f64 {
        if self.waiting {
            self.ready()
        } else {
            self.film.at()
        }
    }

    /// How far both runs have been worked out.
    fn ready(&self) -> f64 {
        let r = &self.run;
        if r.phase != Phase::Running {
            return r.horizon.min((r.flow_samples() - 1) as f64 * REC);
        }
        ((r.flow_samples() - 1) as f64 * REC).min(if r.thrown.is_some() { f64::INFINITY } else { r.steps() as f64 * r.eta() })
    }

    /// Where the film has the units: the flow's and descent's, unit by unit (slots past
    /// the units in use hold zeros).
    fn targets(&self) -> [[[f64; 3]; MOST_UNITS]; 2] {
        let t = self.now();
        let (f, d) = (self.run.flow_at(t), self.run.desc_at(t));
        let mut out = [[[0.0; 3]; MOST_UNITS]; 2];
        for j in 0..self.run.h.min(MOST_UNITS) {
            out[0][j] = [f[3 * j], f[3 * j + 1], f[3 * j + 2]];
            out[1][j] = [d[3 * j], d[3 * j + 1], d[3 * j + 2]];
        }
        out
    }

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
        let eta = self.run.eta();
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

    /// Move everything on: `dt` of the scene's time (the film), `real_dt` of the clock's.
    fn advance(&mut self, dt: f32, real_dt: f32) {
        self.clock += real_dt.max(0.0) as f64;
        if !self.run.done() {
            self.run.work(&crate::clock::frame_budget(real_dt, 0.006));
        }
        if self.waiting && self.run.done() {
            self.waiting = false;
            self.film = Film::new(self.run.horizon, FILM_SECONDS);
            if self.play_when_done {
                self.film.play();
            } else {
                self.film.seek(self.run.horizon);
            }
        }
        if !self.waiting {
            self.film.advance(dt);
        }
        let goal = self.goal_now();
        self.ranges_moving = !self.waiting && !self.hand_moving() && self.ranges.follow(&goal, real_dt, false);
        // what is drawn follows where the film has it
        let to = self.targets();
        let tau = if self.catching { CATCH_UP } else { FOLLOW };
        let k = 1.0 - (-(real_dt.max(0.0) as f64) / tau).exp();
        let mut apart = 0.0f64;
        for r in 0..2 {
            for j in 0..MOST_UNITS {
                for c in 0..3 {
                    self.between[r][j][c] += (to[r][j][c] - self.between[r][j][c]) * k;
                    self.drawn[r][j][c] += (self.between[r][j][c] - self.drawn[r][j][c]) * k;
                    let scale = 1e-4 * (to[r][j][c].abs() + 1e-6);
                    apart = apart.max((to[r][j][c] - self.drawn[r][j][c]).abs() / scale).max((to[r][j][c] - self.between[r][j][c]).abs() / scale);
                }
            }
        }
        let t = self.now();
        self.time_drawn[0] += (t - self.time_drawn[0]) * k;
        self.time_drawn[1] += (self.time_drawn[0] - self.time_drawn[1]) * k;
        let late = (t - self.time_drawn[1]).abs().max((t - self.time_drawn[0]).abs()) / self.run.horizon.max(1e-9);
        // (exactly there in the end: within a ten-thousandth of each number's own size)
        if (apart < 1.0 && late < 1e-4) || !apart.is_finite() || !late.is_finite() {
            (self.drawn, self.between, self.time_drawn) = (to, to, [t; 2]);
            if !self.hand_moving() {
                self.catching = false;
            }
        }
    }

    fn drawn_moving(&self) -> bool {
        self.drawn != self.targets() || self.between != self.drawn || self.time_drawn != [self.now(); 2]
    }

    fn at_rest(&self) -> bool {
        !self.waiting && !self.film.playing && !self.drawn_moving() && !self.ranges_moving && !self.labels_moving && !self.hand_moving()
    }

    /// The ranges the charts glide to, worked out once for each run and lens.
    fn goal_now(&mut self) -> [f32; RANGES] {
        let key = (self.runs, self.lens);
        if !self.run.done() {
            return self.goal();
        }
        match self.goal_cache {
            Some((k, g)) if k == key => g,
            _ => {
                let g = self.goal();
                self.goal_cache = Some((key, g));
                g
            }
        }
    }

    /// The range from entry `i` of the ranges to entry `i + 1` that an axis takes its
    /// ticks from: what the chart is gliding to, or while a hand moves a setting (and
    /// the ranges hold still), as it is.
    fn axis_goal(&self, i: usize) -> [f64; 2] {
        match self.goal_cache {
            Some(((runs, lens), g)) if runs == self.runs && lens == self.lens && !self.hand_moving() && self.run.done() => [g[i] as f64, g[i + 1] as f64],
            _ => [self.ranges.get(i) as f64, self.ranges.get(i + 1) as f64],
        }
    }

    /// The charts' ranges as they should be for the run (while it is worked out, as they
    /// are).
    fn goal(&self) -> [f32; RANGES] {
        if !self.run.done() && !self.ranges.shown.is_empty() {
            let mut out = [0.0f32; RANGES];
            for (i, o) in out.iter_mut().enumerate() {
                *o = self.ranges.get(i);
            }
            return out;
        }
        let r = &self.run;
        let mut g = [0.0f32; RANGES];
        g[R_T] = r.horizon as f32;
        // the plane: the largest |w₂| either run reaches; in logarithms, from a little
        // below the smallest start to a little above the largest size reached
        let (mut big, mut small) = (0.0f64, f64::INFINITY);
        let mut add = |w: &[f64]| {
            for j in 0..r.h {
                let len = w[3 * j + 1].hypot(w[3 * j + 2]);
                if len.is_finite() {
                    big = big.max(len);
                }
            }
        };
        for k in r.flow_times(r.horizon) {
            add(r.fw_at(k));
        }
        for k in r.desc_steps(r.horizon) {
            add(r.dw_at(k));
        }
        for j in 0..r.h {
            let len = r.start[3 * j + 1].hypot(r.start[3 * j + 2]);
            if len > 0.0 {
                small = small.min(len);
            }
        }
        let big = big.max(1e-9);
        g[R_PLANE] = ladder(big * 1.12).min(1e4) as f32;
        let hi = (2.0 * (big.log10() + 0.1)).ceil().min(8.0) / 2.0;
        let lo = if small.is_finite() { (small.log10() - 0.4).floor() } else { hi - 4.0 };
        g[R_LO] = lo.min(hi - 1.0).max(hi - 9.0) as f32;
        g[R_HI] = hi as f32;
        // the pull: G at the start and as the flow and descent have it, over the run
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        for v in &r.g0 {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
        let thetas: Vec<f64> = (0..ANGLES).step_by(8).map(angle_at).collect();
        for k in r.flow_times(r.horizon).into_iter().step_by(25) {
            for v in r.net.pulls(r.fw_at(k), &thetas) {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        // (a pull that is 0 everywhere is drawn flat in a range of its own)
        let (lo, hi) = (lo.min(-0.02), hi.max(0.02));
        let pad = 0.08 * (hi - lo);
        g[R_G] = (lo - pad) as f32;
        g[R_G + 1] = (hi + pad) as f32;
        // the function: the targets and both runs' values round the circle
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        for k in 0..ANGLES {
            let x = relunet::heading(angle_at(k));
            let v = r.setup.target_at(x);
            lo = lo.min(v);
            hi = hi.max(v);
            for w in [r.fw_at(usize::MAX), r.dw_at(usize::MAX)] {
                let v = r.net.output(w, x);
                if v.is_finite() && v.abs() < 10.0 {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
        }
        let pad = 0.1 * (hi - lo).max(0.1);
        g[R_F] = (lo - pad) as f32;
        g[R_F + 1] = (hi + pad) as f32;
        let [a, b] = self.lens_range();
        g[R_LENS] = a as f32;
        g[R_LENS + 1] = b as f32;
        g
    }
}

/// The round value at or above `x` from a ladder (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8
/// times a power of ten), so that a chart's top changes seldom.
fn ladder(x: f64) -> f64 {
    if !(x.is_finite() && x > 0.0) {
        return 1.0;
    }
    let power = 10f64.powf(x.log10().floor());
    let lead = x / power;
    let step = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0].into_iter().find(|v| *v >= lead - 1e-9).unwrap_or(10.0);
    step * power
}

// ----- the series the charts over time draw ---------------------------------------------------

impl Run {
    /// A unit's direction along a run, in degrees, followed continuously (no jump of
    /// 360° where it passes ±180°) and moved by whole turns so that it ends between −180°
    /// and 180°: at each of the given flow samples (`flow`) or descent steps.
    fn angles(&self, j: usize, ks: &[usize], flow: bool) -> Vec<f64> {
        let mut out: Vec<f64> = Vec::with_capacity(ks.len());
        for &k in ks {
            let w = if flow { self.fw_at(k) } else { self.dw_at(k) };
            let a = relunet::direction(w, j).to_degrees();
            let a = match out.last() {
                Some(b) => b + (a - b + 180.0).rem_euclid(360.0) - 180.0,
                None => a,
            };
            out.push(a);
        }
        if let Some(end) = out.last().copied() {
            let shift = 360.0 * ((end + 180.0).div_euclid(360.0));
            for a in &mut out {
                *a -= shift;
            }
        }
        out
    }

    /// What a lens draws of unit j (or, for the loss and the sharpness, of the run as a
    /// whole, j = 0) at the given flow samples or descent steps: as many values.
    fn series(&self, lens: Lens, j: usize, ks: &[usize], flow: bool) -> Vec<f64> {
        let at = |k: usize| if flow { self.fw_at(k) } else { self.dw_at(k) };
        match lens {
            Lens::Loss => ks.iter().map(|&k| if flow { self.fl[k.min(self.flow_samples() - 1)] } else { self.dl[k.min(self.steps())] }).map(log10_or_nan).collect(),
            Lens::Sizes => ks.iter().map(|&k| log10_or_nan(relunet::size(at(k), j))).collect(),
            Lens::Angles => self.angles(j, ks, flow),
            Lens::Kept => ks.iter().map(|&k| relunet::kept(at(k)).get(j).copied().unwrap_or(f64::NAN)).collect(),
            Lens::Sharp => {
                let (vals, every) = if flow { (&self.fs, self.fs_every) } else { (&self.ds, self.ds_every) };
                ks.iter().map(|&k| vals.get(k / every.max(1)).copied().unwrap_or(f64::NAN)).collect()
            }
        }
    }
}

impl Run {
    /// The sharpness at time t along the flow or descent, on the straight line between
    /// the samples it was worked out at.
    fn sharp_at(&self, t: f64, flow: bool) -> f64 {
        let (vals, every, spacing) = if flow { (&self.fs, self.fs_every, REC) } else { (&self.ds, self.ds_every, self.eta()) };
        if vals.is_empty() {
            return f64::NAN;
        }
        let place = (t.max(0.0) / (spacing * every.max(1) as f64)).min((vals.len() - 1) as f64);
        let k = place.floor() as usize;
        let (a, b) = (vals[k], vals[(k + 1).min(vals.len() - 1)]);
        a + (b - a) * (place - k as f64)
    }
}

fn log10_or_nan(v: f64) -> f64 {
    if v > 0.0 && v.is_finite() {
        v.log10()
    } else {
        f64::NAN
    }
}

impl ProdRelu {
    /// The range of the lens's values over both runs, to the time shown.
    fn lens_range(&self) -> [f64; 2] {
        let r = &self.run;
        let (fk, dk) = (r.flow_times(r.horizon), r.desc_steps(r.horizon));
        let mut vals: Vec<f64> = Vec::new();
        let units = if matches!(self.lens, Lens::Loss | Lens::Sharp) { 1 } else { r.h };
        for j in 0..units {
            vals.extend(r.series(self.lens, j, &fk, true));
            vals.extend(r.series(self.lens, j, &dk, false));
        }
        let finite: Vec<f64> = vals.into_iter().filter(|v| v.is_finite() && v.abs() < 1e6).collect();
        let (lo, hi) = finite.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (0.0, 1.0) };
        match self.lens {
            Lens::Loss => {
                let top = (r.fl[0].max(1e-12).log10() + 0.1).ceil();
                [lo.max(top - 10.0).floor().min(top - 1.0), top]
            }
            Lens::Sizes => {
                let top = (hi + 0.2).ceil();
                [lo.max(top - 14.0).floor().min(top - 1.0), top]
            }
            Lens::Angles => {
                let lo = (lo / 90.0).floor() * 90.0;
                let hi = (hi / 90.0).ceil() * 90.0;
                [lo.min(-180.0), hi.max(180.0)]
            }
            Lens::Kept => {
                let pad = 0.1 * (hi - lo).max(1e-6 * (hi.abs() + lo.abs()).max(1e-9));
                [lo - pad, hi + pad]
            }
            Lens::Sharp => {
                let limit = 2.0 / self.setup.eta;
                let top = if limit < 2.5 * hi.max(1e-9) { hi.max(limit) } else { hi };
                [0.0, ladder(top.max(1e-6) * 1.12)]
            }
        }
    }
}

// ----- where things go ----------------------------------------------------------------------

/// Where everything goes in a window, in logical pixels.
#[derive(Clone, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    compact: bool,
    /// One chart at a time under tabs (a narrow screen, or a wide one too short for three).
    stacked: bool,
    big: f32,
    text: f32,
    small: f32,
    head: Vec2,
    head_width: f32,
    plane: Rect,
    /// The film's buttons; the tabs (the time lenses; on a narrow screen the pull and the
    /// function first); the room of each chart (its title at the top-left corner).
    film: [Rect; 3],
    tabs: Vec<Rect>,
    pull: Rect,
    func: Rect,
    lens: Rect,
}

const NONE: Rect = (Vec2::new(-4000.0, -4000.0), Vec2::new(-3999.0, -3999.0));

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 720.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (15.0, 12.5, 11.5) };
        let side = if narrow { 8.0 } else { 18.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 12.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let head_h = if narrow { 36.0 } else { 46.0 };
        let mut lay = Layout {
            view,
            narrow,
            compact: false,
            stacked: narrow,
            big,
            text,
            small,
            head: Vec2::new(side, top),
            head_width: view.x - 2.0 * side,
            plane: NONE,
            film: [NONE; 3],
            tabs: Vec::new(),
            pull: NONE,
            func: NONE,
            lens: NONE,
        };
        let tall = view.y - top;
        let compact = if narrow { tall < 520.0 || view.x < 280.0 } else { tall < 420.0 };
        let get = |v: &[Rect], i: usize| v.get(i).copied().unwrap_or(NONE);
        if compact {
            (lay.compact, lay.narrow, lay.big, lay.text, lay.small) = (true, true, 13.0, 11.5, 10.5);
            let y0 = top + 36.0;
            let s = (view.x - 2.0 * side).min(view.y - y0 - 8.0).max(20.0);
            let x0 = side + ((view.x - 2.0 * side - s) * 0.5).max(0.0);
            lay.plane = r(x0, y0, x0 + s, y0 + s);
            return lay;
        }
        if narrow {
            // the plane on top, the film's buttons, the tabs in two rows, one chart
            let x1 = view.x - side;
            let y0 = top + head_h;
            let rest = 30.0 + 52.0 + 200.0;
            let s = (x1 - side).min(0.44 * tall).min(view.y - y0 - rest).max(60.0);
            let x0 = side + ((x1 - side - s) * 0.5).max(0.0);
            lay.plane = r(x0, y0, x0 + s, y0 + s);
            let by = lay.plane.1.y + 8.0;
            let film = plot::even_row(3, side, x1, by, 24.0, 4.0);
            lay.film = [get(&film, 0), get(&film, 1), get(&film, 2)];
            let ty = by + 30.0;
            let mut tabs = plot::even_row(4, side, x1, ty, 22.0, 4.0);
            tabs.extend(plot::even_row(3, side, x1, ty + 26.0, 22.0, 4.0));
            lay.tabs = tabs;
            lay.lens = r(side, ty + 26.0 + 22.0 + 8.0, x1, view.y - 6.0);
            lay.pull = lay.lens;
            lay.func = lay.lens;
            return lay;
        }
        // the plane on the left, with the function under it where there is room; on the
        // right the film's buttons, the pull, the tabs and the chart over time
        let y0 = top + head_h + 8.0;
        let s = (view.y - y0 - 30.0).min(0.5 * view.x - side - 30.0).max(80.0);
        lay.plane = r(side + 30.0, y0, side + 30.0 + s, y0 + s);
        lay.head_width = s + 30.0;
        let (rx0, rx1) = (lay.plane.1.x + 28.0, view.x - side);
        let film = plot::even_row(3, rx0, rx1, top, 26.0, 6.0);
        lay.film = [get(&film, 0), get(&film, 1), get(&film, 2)];
        let below = view.y - lay.plane.1.y - 30.0;
        let y = top + 26.0 + 12.0;
        let rest = view.y - 10.0 - y;
        if below >= 170.0 {
            lay.func = r(side, lay.plane.1.y + 26.0, lay.plane.1.x, view.y - 8.0);
            let ph = (0.38 * rest).max(120.0);
            lay.pull = r(rx0, y, rx1, y + ph);
            let ty = y + ph + 6.0;
            lay.tabs = plot::even_row(5, rx0, rx1, ty, 26.0, 4.0);
            lay.lens = r(rx0, ty + 26.0 + 10.0, rx1, view.y - 8.0);
        } else if rest >= 520.0 {
            let each = ((rest - 36.0) / 3.0).max(60.0);
            lay.pull = r(rx0, y, rx1, y + each);
            lay.func = r(rx0, y + each + 4.0, rx1, y + 2.0 * each);
            let ty = y + 2.0 * each + 6.0;
            lay.tabs = plot::even_row(5, rx0, rx1, ty, 26.0, 4.0);
            lay.lens = r(rx0, ty + 26.0 + 8.0, rx1, view.y - 8.0);
        } else {
            // too short for three charts: one at a time, under seven tabs in two rows
            lay.stacked = true;
            let mut tabs = plot::even_row(4, rx0, rx1, y, 24.0, 4.0);
            tabs.extend(plot::even_row(3, rx0, rx1, y + 28.0, 24.0, 4.0));
            lay.tabs = tabs;
            lay.lens = r(rx0, y + 28.0 + 24.0 + 10.0, rx1, view.y - 8.0);
            lay.pull = lay.lens;
            lay.func = lay.lens;
        }
        lay
    }

    /// A chart's rectangle in its room: under its title, with room for the numbers on the
    /// left and below.
    fn chart(&self, room: Rect) -> Rect {
        let (title, left, below) = if self.narrow { (16.0, 34.0, 32.0) } else { (20.0, 40.0, 36.0) };
        (room.0 + Vec2::new(left, title + 4.0), Vec2::new(room.1.x - 6.0, (room.1.y - below).max(room.0.y + title + 8.0)))
    }
}

// ----- colours, kinds of line and dot, drawing helpers -----------------------------------------

/// A unit whose outer weight is positive (and a positive target), and a negative one; a
/// dark unit (no input on its on side, with the ReLU).
const POS: Color = pal::AXIS[2];
const NEG: Color = pal::AXIS[0];
const DARK: Color = pal::DIM;

fn unit_color(w1: f64, dark: bool) -> Color {
    if dark {
        DARK
    } else if w1 >= 0.0 {
        POS
    } else {
        NEG
    }
}

/// The colour of an input whose target is y, on the scale of the largest |y|.
fn target_color(y: f64, most: f64) -> Color {
    let s = if most > 0.0 { (y.abs() / most).min(1.0) as f32 } else { 0.0 };
    pal::FAINT.mix(if y >= 0.0 { POS } else { NEG }, 0.25 + 0.75 * s)
}

use plot::{AXES, BUTTONS, CURVES, MARKS, OWN};

const K_RINGS: u8 = OWN;
const K_EDGES: u8 = OWN + 1;
const K_FPATH: u8 = OWN + 2;
const K_DPATH: u8 = OWN + 3;
const K_TEACH: u8 = OWN + 4;
const K_G: u8 = OWN + 5;
const K_GDASH: u8 = OWN + 6;
const K_FUNC: u8 = OWN + 7;
const K_FDASH: u8 = OWN + 8;
const K_PARTS: u8 = OWN + 9;
const K_TF: u8 = OWN + 10;
const K_TD: u8 = OWN + 11;
const K_GUIDES: u8 = OWN + 12;
const K_LEADERS: u8 = OWN + 13;
const K_LEVELS: u8 = OWN + 14;
const D_INPUTS: u8 = 0;
const D_UNITS: u8 = 1;
const D_PULL: u8 = 2;
const D_TARGETS: u8 = 3;

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, BUTTONS, K_RINGS, K_EDGES, K_DPATH, K_TEACH, K_G, K_FUNC, K_PARTS, K_TD, K_GUIDES, K_LEADERS],
        &[K_FPATH, K_GDASH, K_FDASH, K_TF, K_LEVELS],
        &[D_INPUTS, D_UNITS, D_PULL, D_TARGETS],
    );
}

/// Somewhere off the picture: what is not drawn this frame waits here, unseen.
const AWAY: Vec2 = Vec2::new(-4000.0, -4000.0);

/// The points a path in the plane, a trail, is drawn through; those a line over time
/// is; those the curves over the angle are.
const TRAIL_N: usize = 260;
const SERIES_N: usize = 260;
const CURVE_N: usize = 181;

/// A line through screen points, each with how much it is seen (0 to 1), always as many
/// points as given (so that its batch keeps its count). A point that is not a number is
/// a gap: it waits, unseen, where the line last was.
fn line(f: &mut Frame, kind: u8, dashed: bool, pts: &[(Vec2, f32)], width: f32, color: Color) {
    let mut last = pts.iter().map(|q| q.0).find(|p| p.is_finite()).unwrap_or(AWAY);
    let alpha = color.0[3] as f32 / 255.0;
    let placed: Vec<(Vec3, Color, bool)> = pts
        .iter()
        .map(|(p, s)| {
            if p.is_finite() && s.is_finite() {
                last = *p;
                (f.hud(*p), color.a(alpha * s.clamp(0.0, 1.0)), false)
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

/// The same line resampled to exactly `n` points, evenly in the order given (a gap
/// stays a gap).
fn line_n(f: &mut Frame, kind: u8, dashed: bool, pts: &[(Vec2, f32)], n: usize, width: f32, color: Color) {
    let n = n.max(2);
    if pts.len() < 2 {
        line(f, kind, dashed, &vec![(AWAY, 0.0); n], width, Color::CLEAR);
        return;
    }
    let last = (pts.len() - 1) as f32;
    let out: Vec<(Vec2, f32)> = (0..n)
        .map(|i| {
            let x = last * i as f32 / (n - 1) as f32;
            let k = (x.floor() as usize).min(pts.len() - 2);
            let s = x - k as f32;
            let (a, b) = (pts[k], pts[k + 1]);
            if a.0.is_finite() && b.0.is_finite() {
                (a.0.lerp(b.0, s), a.1 + (b.1 - a.1) * s)
            } else if s < 0.5 {
                a
            } else {
                b
            }
        })
        .collect();
    line(f, kind, dashed, &out, width, color);
}

/// A line of `n` points off the picture.
fn away_line(f: &mut Frame, kind: u8, dashed: bool, n: usize) {
    line(f, kind, dashed, &vec![(AWAY, 0.0); n.max(2)], 1.0, Color::CLEAR);
}

/// Points of a chart on the screen, with how much each is seen; those beyond its
/// rectangle pressed against its edge and unseen.
fn on_chart(p: &Plot, pts: impl IntoIterator<Item = (f64, f64, f32)>) -> Vec<(Vec2, f32)> {
    let (lo, hi) = p.rect;
    pts.into_iter()
        .map(|(x, y, seen)| {
            let at = p.at(x, y);
            if !at.is_finite() {
                return (Vec2::NAN, 0.0);
            }
            let inside = plot::within(at, p.rect, 0.5);
            (at.max(lo).min(hi), if inside { seen } else { 0.0 })
        })
        .collect()
}

/// A dot in dot batch `k`, unseen off the picture when it is not a number or lies
/// beyond `within`.
fn dot_in(f: &mut Frame, k: u8, at: Vec2, within: Rect, size: f32, color: Color) {
    let (at, color) = if at.is_finite() && plot::within(at, within, 0.5) { (at, color) } else { (AWAY, Color::CLEAR) };
    let p = f.hud(at);
    plot::dot_batch(f, k).push(p, size, color);
}

/// A handle of `size` pixels at a point of the screen: where the pointer has taken it,
/// while it is being dragged.
fn handle(f: &mut Frame, id: u32, at: Vec2, color: Color, size: f32) -> Option<Vec2> {
    if !at.is_finite() {
        return None;
    }
    let mut p = f.cam.pick_ground(at * f.px)?;
    if f.drag3_sized(id, &mut p, Some(Vec3::Z), color, size) {
        on_screen(f, p)
    } else {
        None
    }
}

/// A number for the words: three significant figures.
fn n3(v: f64) -> String {
    num_sig(v, 3)
}

/// A setting as a label names it: no zeros at its end.
fn short(v: f64) -> String {
    num_short(v, 3)
}

/// ρ in words, as the panel names its values.
fn leak_words(leak: f64) -> String {
    if leak == 0.0 {
        r"$\rho = 0$, the ReLU".to_string()
    } else if leak == 1.0 {
        r"$\rho = 1$, no nonlinearity".to_string()
    } else {
        format!(r"$\rho = {}$, a leaky ReLU", short(leak))
    }
}

/// In the log view a unit at the largest size shown is this far out (the plot's
/// half-width is 1); the inputs' ring is at INPUT_RING of the half-width in both views.
const RING: f64 = 0.86;
const INPUT_RING: f64 = 0.95;

impl ProdRelu {
    fn plane_plot(&self, lay: &Layout) -> Plot {
        let r = if self.look.log { 1.0 } else { self.ranges.get(R_PLANE).max(1e-9) as f64 };
        Plot::new(lay.plane, [-r, r], [-r, r])
    }

    /// Where w₂ⱼ is drawn in the plane's units: itself, or in the log view its direction
    /// at a distance set by log₁₀ |w₂ⱼ| (from the smallest size shown, at the middle, to
    /// the largest, at RING).
    fn place(&self, w: [f64; 2]) -> [f64; 2] {
        if !self.look.log {
            return w;
        }
        let len = w[0].hypot(w[1]);
        if !(len > 0.0 && len.is_finite()) {
            return [0.0, 0.0];
        }
        let (lo, hi) = (self.ranges.get(R_LO) as f64, self.ranges.get(R_HI) as f64);
        let s = ((len.log10() - lo) / (hi - lo).max(1e-9)).clamp(0.0, 1.0) * RING;
        [w[0] / len * s, w[1] / len * s]
    }

    /// The inner weights drawn at a point of the plane (the inverse of `place`).
    fn unplace(&self, p: [f64; 2]) -> [f64; 2] {
        if !self.look.log {
            return p;
        }
        let r = p[0].hypot(p[1]);
        if r <= 0.0 {
            return [0.0, 0.0];
        }
        let (lo, hi) = (self.ranges.get(R_LO) as f64, self.ranges.get(R_HI) as f64);
        let len = 10f64.powf(lo + (r / RING).min(1.0) * (hi - lo));
        [p[0] / r * len, p[1] / r * len]
    }

    /// Whether unit j's weights `u` are dark (with the ReLU, no input on its on side).
    fn dark(&self, u: [f64; 3]) -> bool {
        self.run.net.dark(&u, 0)
    }
}

// ----- the scene: the frame ---------------------------------------------------------------------

impl Scene for ProdRelu {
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
        Some("small dots in the plane: drag a unit's start    green arrows: drag to turn the teacher    buttons over the picture: click")
    }

    fn link(&self) -> Option<String> {
        self.state_link()
    }

    fn open_link(&mut self, state: &str) {
        self.take_link(state);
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
        // (the frame in which the axes take their ticks from new ranges, where a tick may
        // take another's place in the batch of axes, has one more point in that batch, so
        // that `eidos motion` does not take the one for the other)
        let mut goal = [0.0f64; RANGES];
        for i in 0..RANGES - 1 {
            goal[i] = self.axis_goal(i)[0];
        }
        if goal != self.axes_goal {
            self.axes_goal = goal;
            plot::line_of(f, AXES, AWAY, AWAY + Vec2::X, 1.0, Color::CLEAR);
        }
        self.heading(f, &lay);
        self.draw_plane(f, &lay);
        if lay.compact {
            return;
        }
        if lay.stacked {
            match self.phone {
                Phone::Pull => self.draw_pull(f, &lay, lay.lens),
                Phone::Function => self.draw_func(f, &lay, lay.lens),
                Phone::Time => self.draw_lens(f, &lay),
            }
        } else {
            self.draw_pull(f, &lay, lay.pull);
            self.draw_func(f, &lay, lay.func);
            self.draw_lens(f, &lay);
        }
    }
}

impl ProdRelu {
    /// The buttons over the picture, and the handles: each unit's start, the teacher's
    /// directions, 2/η on the sharpness chart.
    fn input(&mut self, f: &mut Frame, lay: &Layout) {
        if plot::pointer(f).is_some() {
            f.handles.capture();
            f.handles.claim_clicks();
        }
        if !lay.compact {
            if plot::button(f, lay.film[0], if self.waiting { "working…" } else { self.film.word() }, lay.small, false) {
                self.play();
            }
            if plot::button(f, lay.film[1], "one step", lay.small, false) {
                self.step_once();
            }
            if plot::button(f, lay.film[2], "from the start", lay.small, false) {
                self.restart();
            }
            let mut tabs: Vec<(&str, bool)> = Vec::new();
            if lay.stacked {
                tabs.push(("pull", self.phone == Phone::Pull));
                tabs.push(("function", self.phone == Phone::Function));
            }
            for l in Lens::ALL {
                tabs.push((l.word(), self.lens == l && (!lay.stacked || self.phone == Phone::Time)));
            }
            for (k, (word, on)) in tabs.iter().enumerate() {
                if let Some(rect) = lay.tabs.get(k) {
                    if plot::button(f, *rect, word, lay.small, *on) {
                        let k = if lay.stacked { k as isize - 2 } else { k as isize };
                        match k {
                            -2 => self.phone = Phone::Pull,
                            -1 => self.phone = Phone::Function,
                            _ => {
                                self.lens = Lens::ALL[(k as usize).min(4)];
                                self.phone = Phone::Time;
                            }
                        }
                    }
                }
            }
        }
        let p = self.plane_plot(lay);
        // each unit's start (the shown setting's), drawn small in its colour
        let start = self.run.start.clone();
        for j in 0..self.setup.h.min(self.run.h) {
            let u = [start[3 * j], start[3 * j + 1], start[3 * j + 2]];
            let at = self.place([u[1], u[2]]);
            let color = unit_color(u[0], self.dark(u)).a(0.9);
            if let Some(to) = handle(f, 10 + j as u32, p.at(at[0], at[1]), color, 8.0) {
                let to = to.max(p.rect.0).min(p.rect.1);
                let w2 = self.unplace([p.x_at(to.x), p.y_at(to.y)]);
                let len = w2[0].hypot(w2[1]);
                if len > 0.0 && len.is_finite() {
                    let w1 = if self.setup.balanced { u[0].signum() * len } else { u[0] };
                    let w1 = if w1 == 0.0 { len } else { w1 };
                    let mut s = self.setup;
                    s.moved[j] = Some([w1, w2[0], w2[1]]);
                    self.hand(s);
                }
            }
        }
        if self.setup.target == Target::Teacher {
            let reach = 0.8 * p.x[1];
            for (k, d) in [self.setup.d1, self.setup.d2].into_iter().enumerate() {
                let tip = relunet::heading(d.to_radians());
                if let Some(to) = handle(f, 1 + k as u32, p.at(reach * tip[0], reach * tip[1]), TARGET, 10.0) {
                    let o = p.at(0.0, 0.0);
                    let v = to - o;
                    if v.length() > 4.0 {
                        let deg = (-(v.y as f64)).atan2(v.x as f64).to_degrees();
                        let deg = (deg * 2.0).round() / 2.0;
                        let mut s = self.setup;
                        if k == 0 {
                            s.d1 = deg;
                        } else {
                            s.d2 = deg;
                        }
                        self.hand(s);
                    }
                }
            }
        }
        if !lay.compact && self.lens == Lens::Sharp && (!lay.stacked || self.phone == Phone::Time) && (self.look.time_chart || lay.stacked) {
            let rect = lay.chart(lay.lens);
            let [lo, hi] = [self.ranges.get(R_LENS) as f64, self.ranges.get(R_LENS + 1) as f64];
            let t_hi = self.ranges.get(R_T) as f64;
            let c = Plot::new(rect, [0.0, t_hi], [lo, hi]);
            let limit = 2.0 / self.setup.eta;
            if limit <= hi && !c.tiny() {
                if let Some(to) = handle(f, 3, c.at(0.94 * t_hi, limit), LIMIT, 10.0) {
                    let y = c.y_at(to.y);
                    if y > 0.0 {
                        self.hand(Setup { eta: 2.0 / y, ..self.setup });
                    }
                }
            }
        }
    }

    /// The heading: the network and its settings, and where the film has got.
    fn heading(&mut self, f: &mut Frame, lay: &Layout) {
        let s = &self.setup;
        let long = format!(r"$y = \sum_j w_{{1j}}\,\sigma(w_{{2j}} \cdot x)$,  {},  $h = {}$,  step $\eta = {}$", leak_words(s.leak), s.h, short(s.eta));
        let mid = format!(r"$\rho = {}$,  $h = {}$,  $\eta = {}$", short(s.leak), s.h, short(s.eta));
        let line1 = if f.text_size(&long, lay.big).x <= lay.head_width { long } else { mid };
        f.text_px(lay.head, line1, lay.big, pal::TEXT, Align2::LEFT_TOP);
        let status = self.status();
        let at = lay.head + Vec2::new(0.0, lay.big + 6.0);
        let size = if f.text_size(&status, lay.small).x <= lay.head_width { lay.small } else { lay.small - 1.0 };
        let text = if f.text_size(&status, size).x <= lay.head_width { status } else { status.split(';').next().unwrap_or("").to_string() };
        f.text_px(at, text, size, pal::DIM, Align2::LEFT_TOP);
    }

    /// Where the film has got: the time, and each run's loss there.
    fn status(&self) -> String {
        if self.waiting {
            return format!(r"working out the runs: $t = {}$ so far", num(self.ready(), 1));
        }
        let t = self.now();
        let k = (t / self.run.eta() + 1e-9).floor().max(0.0) as usize;
        format!(r"$t = {}$: loss, the flow ${}$; descent after {} steps ${}$", num(t, 2), n3(self.run.flow_loss(t)), num_count(k.min(self.run.steps())), n3(self.run.desc_loss(t)))
    }
}

// ----- the plane of inner weights ------------------------------------------------------------

/// Each unit's path in the plane's units with the time of each point: the flow's, then
/// descent's.
type Paths = [Vec<Vec<(f64, f64, f64)>>; 2];
/// What the paths drawn depend on: the run's number, how far it is drawn, the view, and
/// the scale (the bits of the numbers, so that the key can be compared exactly).
type PathKey = (u64, u64, bool, [u32; 3]);

/// The rings the log view draws: one at each power of ten from 10^RING_FIRST on.
const RINGS_MOST: usize = 14;
const RING_FIRST: f64 = -9.0;

impl ProdRelu {
    /// How far the runs are drawn: to the time shown once worked out, else as far as they
    /// have got.
    fn upto(&self) -> f64 {
        if self.run.done() {
            self.run.horizon
        } else {
            self.ready()
        }
    }

    /// The drawn units of a run (0 the flow, 1 descent) as one list of weights.
    fn drawn_weights(&self, r: usize) -> Vec<f64> {
        (0..self.run.h.min(MOST_UNITS)).flat_map(|j| self.drawn[r][j]).collect()
    }

    /// Each unit's path in the plane (worked out again only when what it depends on moves).
    fn paths(&mut self) -> std::rc::Rc<Paths> {
        let upto = self.upto();
        let key: PathKey = (self.runs, upto.to_bits(), self.look.log, [self.ranges.get(R_PLANE).to_bits(), self.ranges.get(R_LO).to_bits(), self.ranges.get(R_HI).to_bits()]);
        if let Some((k, p)) = &self.path_cache {
            if *k == key {
                return p.clone();
            }
        }
        let r = &self.run;
        let (fk, dk) = (r.flow_times(upto), r.desc_steps(upto));
        let along = |ks: &[usize], flow: bool, j: usize| -> Vec<(f64, f64, f64)> {
            ks.iter()
                .map(|&k| {
                    let (w, t) = if flow { (r.fw_at(k), k as f64 * REC) } else { (r.dw_at(k), k as f64 * r.eta()) };
                    let at = self.place([w[3 * j + 1], w[3 * j + 2]]);
                    (at[0], at[1], t)
                })
                .collect()
        };
        let paths: Paths = [(0..r.h).map(|j| along(&fk, true, j)).collect(), (0..r.h).map(|j| along(&dk, false, j)).collect()];
        let paths = std::rc::Rc::new(paths);
        self.path_cache = Some((key, paths.clone()));
        paths
    }

    fn draw_plane(&mut self, f: &mut Frame, lay: &Layout) {
        let paths = self.paths();
        let p = self.plane_plot(lay);
        let look = self.look;
        let small = lay.small;
        let half = p.x[1];
        let o = p.at(0.0, 0.0);
        // the axes, and their numbers in the plain view
        let seen = if look.numbers && !look.log { 1.0 } else { 0.0 };
        if seen > 0.0 {
            let r = self.axis_goal(R_PLANE)[0];
            self.axes[0].x(f, &p, [-r, r], "", small);
            self.axes[1].y(f, &p, [-r, r], "", small);
        }
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, o.y), Vec2::new(p.rect.1.x, o.y), 1.0, pal::DIM.a(0.3));
        plot::line_of(f, AXES, Vec2::new(o.x, p.rect.0.y), Vec2::new(o.x, p.rect.1.y), 1.0, pal::DIM.a(0.3));
        // the log view's rings, one at each power of ten, and the inputs' ring
        let (lo, hi) = (self.ranges.get(R_LO) as f64, self.ranges.get(R_HI) as f64);
        let circle = |radius: f64| -> Vec<(Vec2, f32)> { (0..=64).map(|k| (k as f64 / 64.0 * 2.0 * PI, 1.0)).map(|(a, s)| (p.at(radius * a.cos(), radius * a.sin()), s)).collect() };
        for k in 0..RINGS_MOST {
            // (each ring a power of ten of its own, so that it glides with the scale)
            let d = RING_FIRST + k as f64;
            let radius = ((d - lo) / (hi - lo).max(1e-9) * RING).max(0.0);
            let on = look.log && d >= lo - 1e-9 && d <= hi + 1e-9;
            line(f, K_RINGS, false, &circle(radius), 1.0, if on { pal::DIM.a(0.22) } else { Color::CLEAR });
            if on && look.numbers {
                let a = 1.25 * PI;
                f.text_px(p.at(radius * a.cos(), radius * a.sin()) + Vec2::new(-3.0, 2.0), format!("$10^{{{}}}$", d as i64), small - 1.0, pal::DIM, Align2::RIGHT_TOP);
            }
        }
        line(f, K_RINGS, false, &circle(INPUT_RING * half), 1.0, if look.inputs { pal::DIM.a(0.25) } else { Color::CLEAR });
        // the inputs, at their directions on the ring, coloured by their target
        let r = &self.run;
        let most = r.net.ys.iter().fold(0.0f64, |m, y| m.max(y.abs()));
        for (x, y) in r.net.xs.iter().zip(&r.net.ys) {
            let at = p.at(INPUT_RING * half * x[0], INPUT_RING * half * x[1]);
            dot_in(f, D_INPUTS, at, p.rect, 6.0, if look.inputs { target_color(*y, most) } else { Color::CLEAR });
        }
        // each unit's edge, between its on and off sides (the flow's units, where they are now)
        for j in 0..MOST_UNITS {
            let u = self.drawn[0][j];
            let len = u[1].hypot(u[2]);
            let on = j < r.h && look.edges && len > 0.0;
            let (a, b) = if on {
                let n = [-u[2] / len, u[1] / len];
                (p.at(-INPUT_RING * half * n[0], -INPUT_RING * half * n[1]), p.at(INPUT_RING * half * n[0], INPUT_RING * half * n[1]))
            } else {
                (AWAY, AWAY)
            };
            let color = if on { unit_color(u[0], self.dark(u)).a(0.4 * look.edges_k) } else { Color::CLEAR };
            line(f, K_EDGES, false, &[(a, 1.0), (b, 1.0)], 1.0, color);
        }
        // the paths: the flow's dashed, descent's solid, each in its unit's colour
        let now = self.now();
        for j in 0..MOST_UNITS {
            if j >= r.h {
                away_line(f, K_FPATH, true, TRAIL_N);
                away_line(f, K_DPATH, false, TRAIL_N);
                continue;
            }
            let color = unit_color(self.drawn[0][j][0], false);
            let seen = |pts: &[(f64, f64, f64)]| -> Vec<(f64, f64, f32)> { pts.iter().map(|&(x, y, t)| (x, y, if t <= now + 1e-9 { 1.0 } else { 0.0 })).collect() };
            line_n(f, K_FPATH, true, &on_chart(&p, seen(&paths[0][j])), TRAIL_N, 1.3, if look.flow_paths { color.a(0.8 * look.paths_k) } else { Color::CLEAR });
            line_n(f, K_DPATH, false, &on_chart(&p, seen(&paths[1][j])), TRAIL_N, 1.0, if look.desc_paths { DESCENT.mix(color, 0.35).a(0.55 * look.paths_k) } else { Color::CLEAR });
        }
        // the teacher's two directions
        let teach = self.setup.target == Target::Teacher;
        for (k, d) in [self.setup.d1, self.setup.d2].into_iter().enumerate() {
            let tip = relunet::heading(d.to_radians());
            let end = p.at(0.8 * half * tip[0], 0.8 * half * tip[1]);
            let color = if teach { TARGET.a(if k == 0 { 0.9 } else { 0.6 }) } else { Color::CLEAR };
            let dir = (end - o).normalize_or(Vec2::X);
            let nrm = Vec2::new(-dir.y, dir.x);
            line(f, K_TEACH, false, &[(o, 1.0), (end, 1.0)], 1.6, color);
            line(f, K_TEACH, false, &[(end - dir * 9.0 + nrm * 5.0, 1.0), (end, 1.0), (end - dir * 9.0 - nrm * 5.0, 1.0)], 1.6, color);
        }
        // the units now: descent's ringed in cyan, the flow's in white, each sized by |w₁ⱼ|
        for (run, ring) in [(1usize, DESCENT), (0, FLOW)] {
            let shown = if run == 0 { look.flow_units } else { look.desc_units };
            let most = (0..r.h.min(MOST_UNITS)).map(|j| self.drawn[run][j][0].abs()).fold(0.0f64, f64::max);
            for j in 0..MOST_UNITS {
                let u = self.drawn[run][j];
                let at = if j < r.h && shown {
                    let q = self.place([u[1], u[2]]);
                    p.at(q[0], q[1])
                } else {
                    AWAY
                };
                let size = 4.0 + 7.0 * if most > 0.0 { (u[0].abs() / most).sqrt() as f32 } else { 0.0 };
                dot_in(f, D_UNITS, at, p.rect, size + 3.5, ring);
                dot_in(f, D_UNITS, at, p.rect, size, unit_color(u[0], self.dark(u)));
            }
        }
        // the names
        let mut labels: Vec<Label> = Vec::new();
        if look.labels {
            let corner = Vec2::new(p.rect.0.x + 4.0, p.rect.1.y - 4.0);
            labels.push(Label::new(corner, Align2::LEFT_BOTTOM, if look.log { r"each unit at $w_{2j}$, at a distance set by $\log_{10}|w_{2j}|$" } else { r"each unit at its inner weights $w_{2j}$" }, pal::DIM).key("what"));
            let at = p.at(INPUT_RING * half * std::f64::consts::FRAC_1_SQRT_2, INPUT_RING * half * std::f64::consts::FRAC_1_SQRT_2);
            labels.push(Label::new(at + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, "the inputs, coloured by their targets", pal::DIM).or(at + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP).key("inputs"));
            if teach {
                for (k, d) in [self.setup.d1, self.setup.d2].into_iter().enumerate() {
                    let tip = relunet::heading(d.to_radians());
                    let end = p.at(0.8 * half * tip[0], 0.8 * half * tip[1]);
                    let text = if k == 0 { r"teacher $d_1$ (weight 1)" } else { r"teacher $d_2$ (weight $-\tfrac12$)" };
                    labels.push(Label::new(end + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, text, TARGET).or(end + Vec2::new(-8.0, 8.0), Align2::RIGHT_TOP).leader(end).key(("teacher", k as u32)));
                }
            }
        }
        let moving = self.labels[0].place(f, p.rect, small, K_LEADERS, labels);
        self.labels_moving |= moving;
    }
}

// ----- the pull and the function -----------------------------------------------------------

impl ProdRelu {
    /// A chart over the angle (degrees from −180 to 180) in a room, with its title.
    #[allow(clippy::too_many_arguments)]
    fn angle_chart(&mut self, f: &mut Frame, lay: &Layout, room: Rect, title: &str, y: [f64; 2], goal: [f64; 2], axes: usize, name: &str, shown: bool) -> Plot {
        let rect = lay.chart(room);
        let p = Plot::new(rect, [-180.0, 180.0], y);
        if shown {
            f.text_px(room.0, title, lay.text, pal::TEXT, Align2::LEFT_TOP);
            if self.look.numbers && !p.tiny() {
                // (the angle's ticks every 90°)
                let (min, max) = p.rect;
                plot::line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
                for k in 0..5 {
                    let v = -180.0 + 90.0 * k as f64;
                    let x = p.px_x(v);
                    plot::line_of(f, AXES, Vec2::new(x, max.y), Vec2::new(x, max.y + 4.0), 1.0, pal::DIM.a(0.8));
                    f.text_px(Vec2::new(x, max.y + 5.0), num(v, 0), lay.small, pal::DIM, Align2::CENTER_TOP);
                }
                f.text_px(Vec2::new(0.5 * (min.x + max.x), max.y + 7.0 + lay.small), name, lay.small, pal::DIM, Align2::CENTER_TOP);
                self.axes[axes].y(f, &p, goal, "", lay.small);
            }
            let z = p.px_y(0.0);
            if z >= p.rect.0.y && z <= p.rect.1.y {
                plot::line_of(f, AXES, Vec2::new(p.rect.0.x, z), Vec2::new(p.rect.1.x, z), 1.0, pal::DIM.a(0.35));
            }
        }
        p
    }

    fn draw_pull(&mut self, f: &mut Frame, lay: &Layout, room: Rect) {
        let shown = self.look.pull_chart || lay.stacked;
        let y = [self.ranges.get(R_G) as f64, self.ranges.get(R_G + 1) as f64];
        let title = r"the pull on a unit pointing at $\theta$: $G(\theta) = -\operatorname{mean}_i r_i\,\sigma(\hat x_\theta \cdot x_i)$";
        let goal = self.axis_goal(R_G);
        let p = self.angle_chart(f, lay, room, title, y, goal, 2, r"$\theta$, the direction of $w_{2j}$ (degrees)", shown);
        let thetas: Vec<f64> = (0..CURVE_N).map(|k| angle_at(2 * k)).collect();
        let deg = |t: f64| t.to_degrees();
        // at the start (while every weight is tiny), and now, for each run
        let g0: Vec<(f64, f64, f32)> = (0..CURVE_N).map(|k| (deg(thetas[k]), self.run.g0[2 * k], 1.0)).collect();
        line(f, K_GDASH, true, &on_chart(&p, g0), 1.3, if shown && self.look.start_pull { pal::DIM.a(0.8) } else { Color::CLEAR });
        let (wf, wd) = (self.drawn_weights(0), self.drawn_weights(1));
        let (gf, gd) = (self.run.net.pulls(&wf, &thetas), self.run.net.pulls(&wd, &thetas));
        let curve = |g: &[f64]| -> Vec<(f64, f64, f32)> { (0..CURVE_N).map(|k| (deg(thetas[k]), g[k], 1.0)).collect() };
        line(f, K_G, false, &on_chart(&p, curve(&gd)), 1.4, if shown { DESCENT.a(0.8) } else { Color::CLEAR });
        line(f, K_G, false, &on_chart(&p, curve(&gf)), 1.8, if shown { FLOW } else { Color::CLEAR });
        // every unit riding the curve of its run
        for (run, ring, w) in [(1usize, DESCENT, &wd), (0, FLOW, &wf)] {
            let on = shown && if run == 0 { self.look.flow_units } else { self.look.desc_units };
            for j in 0..MOST_UNITS {
                let u = self.drawn[run][j];
                let at = if j < self.run.h && on && (u[1] != 0.0 || u[2] != 0.0) {
                    let th = u[2].atan2(u[1]);
                    p.at(deg(th), self.run.net.pull(w, th))
                } else {
                    AWAY
                };
                dot_in(f, D_PULL, at, p.rect, 10.0, ring);
                dot_in(f, D_PULL, at, p.rect, 7.0, unit_color(u[0], self.dark(u)));
            }
        }
        let mut labels = Vec::new();
        if shown && self.look.labels {
            let top = (0..CURVE_N).max_by(|a, b| self.run.g0[2 * a].total_cmp(&self.run.g0[2 * b])).unwrap_or(0);
            let q = p.at(deg(thetas[top]), self.run.g0[2 * top]);
            if self.look.start_pull {
                labels.push(Label::new(q + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, "at the start", pal::DIM).or(q + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM).key("start"));
            }
            let corner = Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 2.0);
            labels.push(Label::new(corner, Align2::RIGHT_TOP, r"$w_{1j} > 0$: climbs, grows where $G > 0$", POS).key("pos"));
            labels.push(Label::new(corner + Vec2::new(0.0, lay.small + 8.0), Align2::RIGHT_TOP, r"$w_{1j} < 0$: descends, grows where $G < 0$", NEG).key("neg"));
        }
        let moving = self.labels[1].place(f, p.rect, lay.small, K_LEADERS, labels);
        self.labels_moving |= moving;
    }

    fn draw_func(&mut self, f: &mut Frame, lay: &Layout, room: Rect) {
        let shown = self.look.func_chart || lay.stacked;
        let y = [self.ranges.get(R_F) as f64, self.ranges.get(R_F + 1) as f64];
        let title = r"the network round the circle, $f(\hat x_\varphi)$, and the targets";
        let goal = self.axis_goal(R_F);
        let p = self.angle_chart(f, lay, room, title, y, goal, 4, r"$\varphi$, the direction of the input (degrees)", shown);
        let phis: Vec<f64> = (0..CURVE_N).map(|k| angle_at(2 * k)).collect();
        let deg = |t: f64| t.to_degrees();
        let target: Vec<(f64, f64, f32)> = phis.iter().map(|a| (deg(*a), self.setup.target_at(relunet::heading(*a)), 1.0)).collect();
        line(f, K_FUNC, false, &on_chart(&p, target), 1.2, if shown { TARGET.a(0.55) } else { Color::CLEAR });
        let (wf, wd) = (self.drawn_weights(0), self.drawn_weights(1));
        let values = |w: &[f64]| -> Vec<(f64, f64, f32)> { phis.iter().map(|a| (deg(*a), self.run.net.output(w, relunet::heading(*a)), 1.0)).collect() };
        line(f, K_FUNC, false, &on_chart(&p, values(&wd)), 1.5, if shown { DESCENT.a(0.85) } else { Color::CLEAR });
        line(f, K_FDASH, true, &on_chart(&p, values(&wf)), 1.8, if shown { FLOW } else { Color::CLEAR });
        // each unit's own part, faintly
        for j in 0..MOST_UNITS {
            if j >= self.run.h {
                away_line(f, K_PARTS, false, CURVE_N);
                continue;
            }
            let u = self.drawn[0][j];
            let pts: Vec<(f64, f64, f32)> = phis.iter().map(|a| (deg(*a), self.run.net.part(&u, 0, relunet::heading(*a)), 1.0)).collect();
            let on = shown && self.look.parts;
            line(f, K_PARTS, false, &on_chart(&p, pts), 1.0, if on { unit_color(u[0], self.dark(u)).a(0.45 * self.look.parts_k) } else { Color::CLEAR });
        }
        // the targets at the inputs
        for (x, yv) in self.run.net.xs.iter().zip(&self.run.net.ys) {
            let at = p.at(x[1].atan2(x[0]).to_degrees(), *yv);
            dot_in(f, D_TARGETS, at, p.rect, 5.5, if shown { TARGET } else { Color::CLEAR });
        }
        let mut labels = Vec::new();
        if shown && self.look.labels {
            let corner = Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 2.0);
            labels.push(Label::new(corner, Align2::RIGHT_TOP, "green: the targets", TARGET).key("targets"));
        }
        let moving = self.labels[2].place(f, p.rect, lay.small, K_LEADERS, labels);
        self.labels_moving |= moving;
    }
}

// ----- the chart over time --------------------------------------------------------------------

/// The most levels the loss chart marks: where it started, and its stages.
const LEVELS_MOST: usize = 4;

impl ProdRelu {
    fn draw_lens(&mut self, f: &mut Frame, lay: &Layout) {
        let shown = (self.look.time_chart || lay.stacked) && (!lay.stacked || self.phone == Phone::Time);
        let rect = lay.chart(lay.lens);
        let t_hi = self.ranges.get(R_T) as f64;
        let y = [self.ranges.get(R_LENS) as f64, self.ranges.get(R_LENS + 1) as f64];
        let p = Plot::new(rect, [0.0, t_hi], y);
        let lens = self.lens;
        let log = matches!(lens, Lens::Loss | Lens::Sizes);
        if shown {
            let title = match lens {
                Lens::Loss => "the loss (logarithmic)",
                Lens::Sizes => r"each unit's size $|w_{1j}|\,|w_{2j}|$ (logarithmic)",
                Lens::Angles => r"each unit's direction, the angle of $w_{2j}$ (degrees)",
                Lens::Kept => r"what each unit keeps, $w_{1j}^2 - |w_{2j}|^2$",
                Lens::Sharp => r"the sharpness (each unit's on and off sides held) against $2/\eta$",
            };
            f.text_px(lay.lens.0, title, lay.text, pal::TEXT, Align2::LEFT_TOP);
            if self.look.numbers && !p.tiny() {
                let (tg, yg) = (self.axis_goal(R_T), self.axis_goal(R_LENS));
                self.axes[6].x(f, &p, [0.0, tg[0]], "$t$", lay.small);
                if log {
                    self.axes[7].log_y(f, &p, yg, "", lay.small);
                } else {
                    self.axes[7].y(f, &p, yg, "", lay.small);
                }
            }
        }
        // the film's now
        let tx = p.px_x(self.time_drawn[1]).max(p.rect.0.x).min(p.rect.1.x);
        let seen = if shown && !self.waiting && !self.film.ended() { 0.3 } else { 0.0 };
        plot::line_of(f, K_GUIDES, Vec2::new(tx, p.rect.0.y), Vec2::new(tx, p.rect.1.y), 1.0, pal::WHITE.a(seen));
        // 2/η on the sharpness chart
        let limit = 2.0 / self.setup.eta;
        let (a, b) = if shown && lens == Lens::Sharp && limit <= y[1] { (p.at(0.0, limit), p.at(t_hi, limit)) } else { (AWAY, AWAY + Vec2::X) };
        plot::line_of(f, K_GUIDES, a, b, 1.5, LIMIT.a(0.85));
        // the levels: where the loss started, and its stages
        let mut levels: Vec<(f64, String)> = Vec::new();
        if lens == Lens::Loss && self.run.done() {
            levels.push((self.run.fl[0], format!(r"at the start, $L = {}$", n3(self.run.fl[0]))));
            for s in self.run.stages().into_iter().take(LEVELS_MOST - 1) {
                levels.push((s.level, format!("a stage: ${}$", n3(s.level))));
            }
        }
        for k in 0..LEVELS_MOST {
            let (a, b) = match levels.get(k) {
                Some((v, _)) if shown => (p.at(0.0, v.log10()), p.at(t_hi, v.log10())),
                _ => (AWAY, AWAY + Vec2::X),
            };
            let inside = plot::within(a, p.rect, 0.5);
            line(f, K_LEVELS, true, &[(a, 1.0), (b, 1.0)], 1.0, if inside { pal::DIM.a(0.7) } else { Color::CLEAR });
        }
        // the runs
        let now = self.now();
        let upto = self.upto();
        let r = &self.run;
        let fk = r.flow_times(upto);
        let dk = r.desc_steps(upto);
        let whole = matches!(lens, Lens::Loss | Lens::Sharp);
        let eta = r.eta();
        let staircase = (r.steps().min((upto / eta).ceil() as usize) + 1) * 2 <= SERIES_N;
        let mut ends: Vec<(Vec2, Color, usize)> = Vec::new();
        for j in 0..MOST_UNITS {
            if j >= r.h || (whole && j > 0) || !shown {
                away_line(f, K_TF, true, SERIES_N);
                away_line(f, K_TD, false, SERIES_N);
                continue;
            }
            let color = if whole { FLOW } else { unit_color(self.drawn[0][j][0], false) };
            let fv = r.series(lens, j, &fk, true);
            let pts: Vec<(f64, f64, f32)> = fk.iter().zip(&fv).map(|(&k, v)| (k as f64 * REC, *v, if k as f64 * REC <= now + 1e-9 { 1.0 } else { 0.0 })).collect();
            line_n(f, K_TF, true, &on_chart(&p, pts), SERIES_N, if whole { 1.8 } else { 1.3 }, color.a(0.9));
            let dcolor = if whole { DESCENT } else { DESCENT.mix(color, 0.5) };
            let pts: Vec<(f64, f64, f32)> = if staircase {
                let all: Vec<usize> = (0..=r.steps().min((upto / eta).ceil() as usize)).collect();
                let dv = r.series(lens, j, &all, false);
                all.iter().zip(&dv).flat_map(|(&k, v)| {
                    let s = if k as f64 * eta <= now + 1e-9 { 1.0 } else { 0.0 };
                    [(k as f64 * eta, *v, s), ((k + 1) as f64 * eta, *v, s)]
                }).collect()
            } else {
                let dv = r.series(lens, j, &dk, false);
                dk.iter().zip(&dv).map(|(&k, v)| (k as f64 * eta, *v, if k as f64 * eta <= now + 1e-9 { 1.0 } else { 0.0 })).collect()
            };
            if whole {
                // (the names ride where the film has each run now, between its samples)
                let t = now.min(upto);
                let (fnow, dnow) = match lens {
                    Lens::Loss => (log10_or_nan(r.flow_loss(t)), log10_or_nan(r.net.loss(&r.desc_at(t)))),
                    _ => (r.sharp_at(t, true), r.sharp_at(t, false)),
                };
                ends.push((p.at(t, dnow), DESCENT, 1));
                ends.push((p.at(t, fnow), FLOW, 0));
            }
            line_n(f, K_TD, false, &on_chart(&p, pts), SERIES_N, 1.2, dcolor.a(0.85));
        }
        let mut labels = Vec::new();
        if shown && self.look.labels {
            for (v, text) in levels.iter() {
                let q = p.at(0.02 * t_hi, v.log10());
                if plot::within(q, p.rect, 0.5) {
                    labels.push(Label::new(q + Vec2::new(4.0, -3.0), Align2::LEFT_BOTTOM, text.clone(), pal::DIM).or(q + Vec2::new(4.0, 3.0), Align2::LEFT_TOP).key(("level", labels.len() as u32)));
                }
            }
            for (at, color, k) in ends {
                let text = if k == 0 { "the flow" } else { "descent" };
                labels.push(Label::new(at + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM, text, color).or(at + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP).leader(at).key(text));
            }
            if lens == Lens::Sharp && limit <= y[1] {
                let q = p.at(0.5 * t_hi, limit);
                labels.push(Label::new(q + Vec2::new(0.0, -4.0), Align2::CENTER_BOTTOM, format!(r"$2/\eta = {}$ (drag)", short(limit)), LIMIT).key("limit"));
            }
            if !whole {
                let corner = Vec2::new(p.rect.1.x - 4.0, p.rect.0.y + 2.0);
                labels.push(Label::new(corner, Align2::RIGHT_TOP, "dashed: the flow; solid: descent", pal::DIM).key("which"));
            }
        }
        let moving = self.labels[3].place(f, p.rect, lay.small, K_LEADERS, labels);
        self.labels_moving |= moving;
    }
}

// ----- the panel ---------------------------------------------------------------------------------

const C_TARGET: bench::Control = ("what is fitted", r"$y = x_1$ (a line fits it exactly); $y = |x_1|$ (no line through the origin fits it better than $y = 0$); or a teacher, $\operatorname{relu}(d_1 \cdot x) - \tfrac12\operatorname{relu}(d_2 \cdot x)$, two ReLU units whose directions you set (or turn its green arrows in the plane).");
const C_INPUTS: bench::Control = ("inputs and arc", r"$N$ inputs evenly round an arc of the unit circle whose middle is straight up (90°); the whole circle as it opens.");
const C_UNITS: bench::Control = ("units and the slope on the off side", r"$h$ hidden units; $\rho$, the slope of $\sigma$ on the off side: 0 is the ReLU, between 0 and 1 a leaky ReLU, 1 no nonlinearity (the two linear layers of the scene on layers of any size).");
const C_START: bench::Control = ("the start", r"Each entry of every $w_{2j}$ normal with spread $\alpha$; $w_{1j}$ normal with the same spread, or (balanced) of the length of $w_{2j}$ with the sign it was drawn with. “new start” draws another. Drag a unit's small dot in the plane to start it elsewhere (balanced, its $w_{1j}$ follows, keeping its sign); “undo the moves” puts the drawn start back.");
const C_STEP: bench::Control = ("the step", r"$\eta$, the length of each step of gradient descent: step $k$ is at time $t = k\eta$. Also set by dragging the yellow line of $2/\eta$ on the sharpness chart.");
const C_FILM: bench::Control = ("the film", "play or pause the two runs on their shared time; one step of descent at a time; from the start again. A setting changed by hand shows the whole run at once.");
const O_LOG: bench::Control = ("sizes by their logarithm", r"Draw each unit in its direction at a distance set by $\log_{10}|w_{2j}|$ (rings at the powers of ten), so that a small start can be seen turning; off: at $w_{2j}$ itself.");
const O_EDGES: bench::Control = ("each unit's edge", r"The line through the origin at right angles to $w_{2j}$: the inputs on one side make the unit answer with slope 1 (its on side), those on the other with slope $\rho$. The slider beside it makes the edges fainter.");
const O_FLOW_PATHS: bench::Control = ("the flow's paths", "Where each unit has gone under gradient flow, dashed, in its colour. The slider beside it makes these and descent's fainter.");
const O_DESC_PATHS: bench::Control = ("descent's paths", "Where each unit has gone under gradient descent, solid.");
const O_FLOW_UNITS: bench::Control = ("the flow's units", "Each unit where the flow has it now: a dot ringed in white, in the plane and on the pull.");
const O_DESC_UNITS: bench::Control = ("descent's units", "Each unit where descent has it now: a dot ringed in cyan.");
const O_INPUTS: bench::Control = ("the inputs", "The inputs on a ring round the plane, at their directions, coloured by their targets.");
const O_START_PULL: bench::Control = ("the pull at the start", r"$G(\theta)$ while every weight is tiny, dashed: the guide to the turning.");
const O_PARTS: bench::Control = ("each unit's part", r"Each unit's own term $w_{1j}\,\sigma(w_{2j} \cdot x)$ round the circle, faintly. The slider makes them fainter.");
const O_LABELS: bench::Control = ("names", "The names written on the picture.");
const O_NUMBERS: bench::Control = ("numbers on the axes", "The numbers along the charts' axes, and the rings' powers of ten.");
const O_CHARTS: bench::Control = ("the side charts", "The pull, the function round the circle, and the chart over time (where the picture has room for one at a time, the tabs choose it).");

impl ProdRelu {
    fn panel(&mut self, ui: &mut egui::Ui) {
        // (The controls come first, then what to try, then what the scene measures, and the
        // reading matter is at the foot: a bench to explore with.)
        ui::note(
            ui,
            r"A network with two inputs, a hidden layer of $h$ units and one output, fitted to points round a circle. Between the layers each unit applies $\sigma$: the ReLU, or with the slider $\rho$ a leaky one, or (at $\rho = 1$) nothing, which is the two linear layers of the scenes before. Gradient descent and gradient flow run from the same start; the dots in the plane are the units.",
        );
        let mut s = self.setup;
        ui::section(ui, "The problem");
        let mut k = Target::ALL.iter().position(|t| *t == s.target).unwrap_or(0);
        if bench::choice(
            ui,
            &[(r"$y = x_1$", C_TARGET.1), (r"$y = |x_1|$", C_TARGET.1), (r"a teacher", C_TARGET.1)],
            &mut k,
        ) {
            s.target = Target::ALL[k.min(2)];
        }
        if s.target == Target::Teacher {
            let (mut a, mut b) = (s.d1 as f32, s.d2 as f32);
            if ui::slider(ui, r"teacher $d_1$ (degrees)", &mut a, -180.0..=180.0) {
                s.d1 = a as f64;
            }
            if ui::slider(ui, r"teacher $d_2$ (degrees)", &mut b, -180.0..=180.0) {
                s.d2 = b as f64;
            }
        }
        ui::slider_int(ui, r"inputs $N$", &mut s.n, INPUTS[0]..=INPUTS[1]);
        let mut arc = s.arc as f32;
        if ui::slider(ui, "the arc they cover (degrees)", &mut arc, ARC[0] as f32..=ARC[1] as f32) {
            s.arc = arc as f64;
        }
        ui::section(ui, "The network");
        ui::slider_int(ui, r"hidden units $h$", &mut s.h, 1..=MOST_UNITS);
        let mut leak = s.leak as f32;
        if ui::slider(ui, r"slope on the off side $\rho$", &mut leak, 0.0..=1.0) {
            s.leak = leak as f64;
        }
        match ui::buttons(ui, &[r"the ReLU, $\rho = 0$", r"no ReLU, $\rho = 1$"]) {
            Some(0) => s.leak = 0.0,
            Some(1) => s.leak = 1.0,
            _ => {}
        }
        ui::section(ui, "The start");
        let mut size = s.size as f32;
        if ui::slider_log(ui, r"size $\alpha$", &mut size, SIZE[0] as f32..=SIZE[1] as f32) {
            s.size = size as f64;
        }
        bench::option(ui, &mut s.balanced, (r"balanced, $|w_{1j}| = |w_{2j}|$", C_START.1));
        let moved = s.moved.iter().any(|m| m.is_some());
        let words: Vec<&str> = if moved { vec!["new start", "undo the moves"] } else { vec!["new start"] };
        match ui::buttons(ui, &words) {
            Some(0) => s.seed = s.seed.wrapping_add(1),
            Some(1) => s.moved = NO_MOVED,
            _ => {}
        }
        ui::section(ui, "The step");
        let mut eta = s.eta as f32;
        if ui::slider_log(ui, r"step $\eta$", &mut eta, ETA[0] as f32..=ETA[1] as f32) {
            s.eta = eta as f64;
        }
        // (units moved by hand belong to the start they were moved from)
        if s.seed != self.setup.seed || s.size != self.setup.size || s.balanced != self.setup.balanced {
            s.moved = NO_MOVED;
        }
        if s != self.setup {
            self.hand(s);
        }
        ui.horizontal(|ui| {
            let word = if self.waiting { "working…" } else { self.film.word() };
            if ui.button(ui::label_text(ui, word, 12.5, None, false)).clicked() {
                self.play();
            }
            if ui.button(ui::label_text(ui, "one step", 12.5, None, false)).clicked() {
                self.step_once();
            }
            if ui.button(ui::label_text(ui, "from the start", 12.5, None, false)).clicked() {
                self.restart();
            }
        });

        // (how the plane is drawn is a choice of view, wanted at hand: it stays out of the fold)
        bench::option(ui, &mut self.look.log, O_LOG);
        if bench::fold(ui, "On the picture", false, "") {
            let l = &mut self.look;
            bench::fade(ui, &mut l.edges, &mut l.edges_k, O_EDGES);
            bench::fade(ui, &mut l.flow_paths, &mut l.paths_k, O_FLOW_PATHS);
            bench::option(ui, &mut l.desc_paths, O_DESC_PATHS);
            bench::option(ui, &mut l.flow_units, O_FLOW_UNITS);
            bench::option(ui, &mut l.desc_units, O_DESC_UNITS);
            bench::option(ui, &mut l.inputs, O_INPUTS);
            bench::option(ui, &mut l.start_pull, O_START_PULL);
            bench::fade(ui, &mut l.parts, &mut l.parts_k, O_PARTS);
            bench::option(ui, &mut l.labels, O_LABELS);
            bench::option(ui, &mut l.numbers, O_NUMBERS);
            ui.horizontal_wrapped(|ui| {
                ui::checkbox(ui, &mut l.pull_chart, "the pull");
                ui::checkbox(ui, &mut l.func_chart, "the function");
                ui::checkbox(ui, &mut l.time_chart, "over time");
            });
            match ui::buttons(ui, &["everything", "a bare picture"]) {
                Some(0) => *l = Look::FULL.with_view(l.log),
                Some(1) => *l = l.bare(),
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
        ui::equation(ui, r"f(x) = \sum_{j=1}^{h} w_{1j}\,\sigma(w_{2j} \cdot x), \quad \sigma(z) = \begin{cases} z & z > 0 \\ \rho z & z \le 0 \end{cases}");
        ui::note(
            ui,
            r"$W_2$ acts first: unit $j$ takes the dot product of the input $x$ with its inner weights $w_{2j}$ (a point of the plane, row $j$ of $W_2$), and $w_{1j}$ (entry $j$ of $W_1$) weighs its answer. (Many texts number the layers the other way.) The loss is half the mean squared error over the inputs, $L = \tfrac12\operatorname{mean}_i (f(x_i) - y_i)^2$. With no biases, $f(\lambda x) = \lambda f(x)$ for $\lambda > 0$: the network is the same along every ray from the origin, so its values round the circle are all there is to it.",
        );
        ui::note(
            ui,
            r"Every unit keeps $w_{1j}^2 - |w_{2j}|^2$ under the flow, for every $\rho$, because $\sigma(z) = \sigma'(z)\,z$; a step of descent changes it by $\eta^2(g_{1j}^2 - |g_{2j}|^2)$, its two gradients' squared sizes. And whenever no input lies on a unit's edge, with $\theta_j$ the direction of $w_{2j}$ and $G$ the pull of the residual on the chart: $d|w_{2j}|/dt = w_{1j}\,G(\theta_j)$ and $d\theta_j/dt = (w_{1j}/|w_{2j}|)\,G'(\theta_j)$. A balanced unit turns uphill on $G$ if $w_{1j} > 0$, downhill if $w_{1j} < 0$, and grows where $w_{1j}G > 0$. While every weight is tiny the residual is about $-y$ and $G$ is the dashed curve; as the fit takes hold $G$ changes, and the dashed curve stops being the guide.",
        );
        ui::note(
            ui,
            r"At $\rho = 1$ the inputs' second moments are $\tfrac12 I$ round the whole circle: the best line is $A = 2\operatorname{mean}_i y_i x_i$, and the one mode is a pair of numbers with slope $a = |A|$ and $c = \tfrac12$, the mean of $x^2$ along $A$ (from a balanced start lined up with $A$, its strength grows like $e^{|A|t}$ while it is small). $G$ is then a cosine at every moment, at the start $\hat x_\theta \cdot \operatorname{mean}_i y_i x_i$: one top and one bottom (or, where that mean is 0, as for $y = |x_1|$, nothing at all).",
        );

        ui::section(ui, "The controls");
        bench::about(ui, &[C_TARGET, C_INPUTS, C_UNITS, C_START, C_STEP, C_FILM]);
        bench::about(ui, &[O_LOG, O_EDGES, O_FLOW_PATHS, O_DESC_PATHS, O_FLOW_UNITS, O_DESC_UNITS, O_INPUTS, O_START_PULL, O_PARTS, O_LABELS, O_NUMBERS, O_CHARTS]);
        ui::term(ui, "On the picture:", "\"a bare picture\" leaves the paths and the units on them; \"everything\" brings the rest back.");
        ui::term(ui, "The address:", "the address of the page holds every setting, the units moved by hand, the chart shown and what is switched on, a moment after any of them changes: copy it to come back to this very picture, or to send it to someone.");

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (POS, r"blue: a unit with $w_{1j} > 0$, and an input with a positive target"),
                (NEG, r"rose: a unit with $w_{1j} < 0$, and an input with a negative target"),
                (DARK, r"grey: a dark unit (with the ReLU, no input on its on side); the pull at the start, dashed"),
                (FLOW, "white: gradient flow (a white ring round a unit; dashed lines)"),
                (DESCENT, "cyan: gradient descent (a cyan ring; solid lines)"),
                (TARGET, "green: the targets, and the teacher's directions"),
                (LIMIT, r"yellow: $2/\eta$"),
            ],
        );
        ui::term(ui, "The plane:", r"each unit drawn in the direction of its inner weights $w_{2j}$, at $w_{2j}$ itself or, with “sizes by their logarithm” (as it opens), at a distance set by $\log_{10}|w_{2j}|$; its dot larger the larger $|w_{1j}|$; a small dot at each unit's start (drag it). The faint line through the origin is the unit's edge.");
        ui::term(ui, "The pull:", r"$G(\theta)$ for every direction $\theta$, with every unit as a dot at its own direction: the flow's units on the flow's curve, descent's on descent's.");
        ui::term(ui, "The function:", r"the network's value at the input in direction $\varphi$, each unit's own term faintly, and the targets.");

        ui::section(ui, "Words");
        ui::term(ui, "ReLU, leaky:", r"$\rho = 0$ is the ReLU, $\sigma(z) = \max(z, 0)$; $0 < \rho < 1$ a leaky ReLU.");
        ui::term(ui, "On side, edge:", r"the inputs with $w_{2j} \cdot x > 0$, where the unit answers with slope 1; the edge is the line $w_{2j} \cdot x = 0$.");
        ui::term(ui, "Dark unit:", r"with $\rho = 0$, a unit with no input on its on side (a dead unit, as the scene on activation functions as gates calls it): both its gradients are 0 and it never moves. Round a whole circle none (with $w_{2j} \ne 0$) can be dark; with $\rho > 0$ none is.");
        ui::term(ui, "Pull:", r"$G(\theta) = -\operatorname{mean}_i r_i\,\sigma(\hat x_\theta \cdot x_i)$, $r_i = f(x_i) - y_i$, $\hat x_\theta$ the unit vector at angle $\theta$.");
        ui::term(ui, "Size, direction:", r"a unit's size is $|w_{1j}|\,|w_{2j}|$, the height of its part; its direction is the angle of $w_{2j}$ (none where $w_{2j} = 0$).");
        ui::term(ui, "Balanced:", r"$|w_{1j}| = |w_{2j}|$ for every unit: what the flow then keeps is 0 for each.");
        ui::term(ui, "Stage:", "a stretch of at least 3 units of time over which the flow's loss falls by less than 1 % of itself in any 2 units of time, while it is below 95 % and above 1 % of where it started.");
        ui::term(ui, "Sharpness:", r"the largest second derivative of the loss, here with each unit's on and off sides held as they are (the loss has a crease where an input crosses an edge). Where no input lies on an edge, descent can rest only where $\eta S \le 2$.");
        ui::term(ui, "Gradient flow:", r"the path of ever shorter steps, $\dot w = -\nabla L$, followed here with a step that shortens where an input crosses an edge. Where the flow on both sides of an input would turn a unit's edge back onto it, the flow here holds the edge there: the part of the gradient that would turn the unit across is left out, so the unit stops turning and only its length changes (the steepest way down that keeps the input on the edge).");

        ui::see_also(
            ui,
            &[
                ("prodn", "the two linear layers of any size"),
                ("prod2", r"two layers of $2 \times 2$ matrices: the map drawn"),
                ("particles", "neurons as particles: a wide layer moving its units, or not"),
                ("fit1d", "building a function from ReLU pieces"),
            ],
        );
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let r = &self.run;
        let t = self.now();
        ui::readout(ui, "time shown", format!("${}$", num(t, 2)));
        if !r.done() {
            ui::note(ui, "Working out the runs.");
            return;
        }
        ui::readout_colored(ui, "loss now: the flow", format!("${}$", n3(r.flow_loss(t))), FLOW);
        ui::readout_colored(ui, "loss now: descent", format!("${}$", n3(r.desc_loss(t))), DESCENT);
        ui::readout(ui, "loss at the start", format!("${}$", n3(r.fl[0])));
        ui::readout(ui, r"$\tfrac12\operatorname{mean} y^2$, the network that answers 0", format!("${}$", n3(r.net.loss(&[]))));
        ui::readout(ui, "the best line's loss", format!("${}$", n3(r.net.task().floor().max(0.0))));
        let fit = |v: Option<f64>| v.map_or("not by the end".to_string(), |v| format!("$t = {}$", num(v, 2)));
        ui::readout_colored(ui, "loss below 1 % of the start: flow", fit(r.flow_reaches(0.01 * r.fl[0])), FLOW);
        ui::readout_colored(ui, "descent", match r.thrown {
            Some(k) => format!("thrown off at step {}", num_count(k)),
            None => fit(r.desc_reaches(0.01 * r.fl[0])),
        }, DESCENT);
        for s in r.stages() {
            ui::readout(ui, "a stage", format!(r"${}$ from $t = {}$ to ${}$", n3(s.level), num(s.from, 1), num(s.to, 1)));
        }
        ui::readout(ui, "units that grow (flow)", format!("{} of {}", r.grown().len(), r.h));
        ui::readout(ui, "each within 5° of its end direction from", format!("$t = {}$", num(r.turned(5.0), 2)));
        if let Some(t) = r.flow_reaches(0.99 * r.fl[0]) {
            ui::readout(ui, "loss 1 % below the start at", format!("$t = {}$", num(t, 2)));
            ui::readout(ui, "the groups then gathered within", format!("{}°", num(r.spread(t), 2)));
        }
        if r.setup.leak == 0.0 {
            let w = r.fw_at(usize::MAX);
            let dark = (0..r.h).filter(|&j| r.net.dark(w, j)).count();
            ui::readout(ui, "dark units at the end (flow)", format!("{dark}"));
        }
        if let Some(h) = r.flow_reaches(0.5 * r.fl[0]) {
            let k = (h / r.eta()).round();
            let (a, b) = (r.flow_at(h), r.desc_at(k * r.eta()));
            let gap = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            ui::readout(ui, "the two apart, at the flow's half-way", format!("${}$ (step {})", n3(gap), num_count(k as usize)));
        }
        ui::readout_colored(ui, r"$2/\eta$", format!("${}$", n3(2.0 / r.eta())), LIMIT);
        if let (Some(a), Some(b)) = (r.fs.last(), r.ds.last()) {
            ui::readout_colored(ui, "sharpness at the end: flow", format!("${}$", n3(*a)), FLOW);
            ui::readout_colored(ui, "descent", format!("${}$", n3(*b)), DESCENT);
        }
    }
}

// ----- the page's address ------------------------------------------------------------------

impl ProdRelu {
    /// The state as the page's address carries it (nothing as it opens).
    fn state_link(&self) -> Option<String> {
        let t = &TRIALS[OPENING];
        if self.setup == t.setup.kept() && self.lens == t.lens && self.phone == t.phone && self.look == Look::FULL.with_view(t.log) {
            return None;
        }
        let s = &self.setup;
        let mut out = format!(
            "y={}&d={},{}&n={}&arc={}&h={}&rho={}&a={}&b={}&seed={}&eta={}&lens={}&ph={}&look={}",
            s.target.tag(),
            s.d1,
            s.d2,
            s.n,
            s.arc,
            s.h,
            s.leak,
            s.size,
            if s.balanced { 1 } else { 0 },
            s.seed,
            s.eta,
            self.lens.tag(),
            match self.phone {
                Phone::Pull => "pull",
                Phone::Function => "function",
                Phone::Time => "time",
            },
            self.look.code()
        );
        let moved: Vec<String> = s.moved.iter().enumerate().filter_map(|(j, m)| m.map(|u| format!("{}:{}:{}:{}", j, u[0], u[1], u[2]))).collect();
        if !moved.is_empty() {
            out.push_str(&format!("&m={}", moved.join(";")));
        }
        Some(out)
    }

    /// Take up the state a link carries; what cannot be read is left as it is.
    fn take_link(&mut self, state: &str) {
        let mut s = self.setup;
        s.moved = NO_MOVED;
        for (key, value) in bench::link_parts(state) {
            let number = value.parse::<f64>().ok().filter(|v| v.is_finite());
            let whole = value.parse::<u64>().ok();
            match key {
                "y" => s.target = Target::ALL.into_iter().find(|t| t.tag() == value).unwrap_or(s.target),
                "d" => {
                    if let Some((a, b)) = value.split_once(',') {
                        if let (Ok(a), Ok(b)) = (a.parse::<f64>(), b.parse::<f64>()) {
                            (s.d1, s.d2) = (a, b);
                        }
                    }
                }
                "n" => s.n = whole.map_or(s.n, |v| v.min(1000) as usize),
                "arc" => s.arc = number.unwrap_or(s.arc),
                "h" => s.h = whole.map_or(s.h, |v| v.min(1000) as usize),
                "rho" => s.leak = number.unwrap_or(s.leak),
                "a" => s.size = number.unwrap_or(s.size),
                "b" => s.balanced = value != "0",
                "seed" => s.seed = whole.unwrap_or(s.seed),
                "eta" => s.eta = number.unwrap_or(s.eta),
                "lens" => self.lens = Lens::ALL.into_iter().find(|l| l.tag() == value).unwrap_or(self.lens),
                "ph" => {
                    self.phone = match value {
                        "pull" => Phone::Pull,
                        "function" => Phone::Function,
                        "time" => Phone::Time,
                        _ => self.phone,
                    }
                }
                "look" => self.look = Look::from_code(value, self.look),
                "m" => {
                    for part in value.split(';') {
                        let v: Vec<f64> = part.split(':').filter_map(|x| x.parse::<f64>().ok()).collect();
                        if let [j, a, b, c] = v[..] {
                            if j >= 0.0 && (j as usize) < MOST_UNITS && j.fract() == 0.0 {
                                s.moved[j as usize] = Some([a, b, c]);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        self.hand(s);
        // (a link is a fresh visit: nothing waits for a hand to rest, and it plays)
        self.hand_at = f64::NEG_INFINITY;
        self.play_when_done = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::product::Mat;

    /// The scene as experiment k's button leaves it, run at 60 frames a second until it
    /// has come to rest (its film played to the end).
    fn run(k: usize) -> ProdRelu {
        let mut scene = ProdRelu::new();
        for _ in 0..20 {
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
        assert!(scene.setup == t.setup.kept() && scene.lens == t.lens && scene.phone == t.phone && scene.look.log == t.log && scene.film.ended());
        scene
    }

    /// A run of a setting, worked out.
    fn worked(s: Setup) -> Run {
        let mut r = Run::new(s);
        r.finish();
        r
    }

    fn says(caption: &str, part: &str) -> bool {
        caption.contains(part)
    }

    /// The largest angle (degrees) of a grown unit's end from the nearer of 0° and 180°.
    fn off_axis(r: &Run) -> f64 {
        let end = r.fw_at(usize::MAX);
        r.grown().iter().map(|&j| apart_deg(relunet::direction(end, j), 0.0)).map(|d| d.min(180.0 - d)).fold(0.0, f64::max)
    }

    #[test]
    fn a_line_no_relu_does_what_its_caption_says() {
        let s = run(0);
        let r = &s.run;
        let c = TRIALS[0].caption;
        // the inputs' second moments, the best line, the pull a cosine of height ½
        let task = r.net.task();
        assert!(task.cov.plus(&Mat::identity(2).scaled(0.5), -1.0).square() < 1e-28);
        assert!(task.best().plus(&Mat::from_rows(&[&[1.0, 0.0]]), -1.0).square() < 1e-28);
        assert!((0..360).all(|k| (r.net.pull_at_start((k as f64).to_radians()) - 0.5 * (k as f64).to_radians().cos()).abs() < 1e-14));
        let l0 = r.fl[0];
        assert_eq!([num(r.flow_reaches(0.5 * l0).unwrap_or(0.0), 2), num(r.desc_reaches(0.5 * l0).unwrap_or(0.0), 1)], ["7.55", "7.8"]);
        assert!(says(c, "$t = 7.55$ (descent, $\\eta = 0.1$: 7.8)"));
        // 7 of 8 with w₁ > 0; the four that grow, all with w₁ > 0, within 3.1° of 0°
        assert_eq!((0..8).filter(|&j| r.start[3 * j] > 0.0).count(), 7);
        let end = r.fw_at(usize::MAX);
        let grown = r.grown();
        assert!(grown.len() == 4 && grown.iter().all(|&j| end[3 * j] > 0.0 && apart_deg(relunet::direction(end, j), 0.0) <= 3.1));
        assert_eq!(num((off_axis(r) * 10.0).ceil() / 10.0, 1), "3.1");
        // once fitted, the pull is 0 everywhere
        assert!((0..36).all(|k| r.net.pull(end, k as f64 * 0.1745).abs() < 1e-4) && *r.fl.last().unwrap_or(&1.0) < 1e-8 * l0);
    }

    #[test]
    fn a_line_with_the_relu_does_what_its_caption_says() {
        let s = run(1);
        let r = &s.run;
        let c = TRIALS[1].caption;
        // exactly a quarter of a cosine, for an even number of inputs
        for n in [8usize, 24, 30, 48] {
            let net = Setup { n, ..TRIALS[1].setup }.net();
            assert!((0..720).all(|k| (net.pull_at_start((k as f64 * 0.5).to_radians()) - 0.25 * (k as f64 * 0.5).to_radians().cos()).abs() < 1e-14), "{n}");
        }
        let l0 = r.fl[0];
        let lin = worked(TRIALS[0].setup);
        let (h, h1) = (r.flow_reaches(0.5 * l0).unwrap_or(0.0), lin.flow_reaches(0.5 * lin.fl[0]).unwrap_or(1.0));
        assert_eq!([num(h, 1), num(h / h1, 1)], ["18.0", "2.4"]);
        assert!(says(c, "Half-way at $t = 18.0$, 2.4 times as long"));
        // the one unit with w₁ < 0, at 180°, and the rest at 0°
        let end = r.fw_at(usize::MAX);
        let grown = r.grown();
        let neg: Vec<usize> = grown.iter().copied().filter(|&j| end[3 * j] < 0.0).collect();
        assert!(neg.len() == 1 && apart_deg(relunet::direction(end, neg[0]), PI) < 2.9);
        assert!(grown.iter().all(|&j| end[3 * j] < 0.0 || apart_deg(relunet::direction(end, j), 0.0) < 2.9));
        assert_eq!(num((off_axis(r) * 10.0).ceil() / 10.0, 1), "2.9");
    }

    #[test]
    fn no_line_fits_no_relu_does_what_its_caption_says() {
        let s = run(2);
        let r = &s.run;
        let c = TRIALS[2].caption;
        // the pull is 0 everywhere; the loss is ½ mean y² + ¼|P|², never below 0.25
        assert!((0..360).all(|k| r.net.pull_at_start((k as f64).to_radians()).abs() < 1e-15));
        let p = |w: &[f64]| [0, 1].map(|d| (0..r.h).map(|j| w[3 * j] * w[3 * j + 1 + d]).sum::<f64>());
        for k in r.flow_times(r.horizon) {
            let w = r.fw_at(k);
            let q = p(w);
            assert!((r.fl[k] - 0.25 - 0.25 * (q[0] * q[0] + q[1] * q[1])).abs() < 1e-15 && r.fl[k] >= 0.25);
        }
        let last = r.fl[(r.horizon / REC).round() as usize];
        assert_eq!([n3(r.fl[0] - 0.25), n3(last - 0.25)], ["1.31 \\times 10^{-7}", "1.25 \\times 10^{-7}"]);
        assert!(says(c, "$\\tfrac14|P_0|^2 = 1.31 \\times 10^{-7}$") && says(c, "$1.25 \\times 10^{-7}$ above it"));
        assert!(r.stages().is_empty() && r.flow_reaches(0.99 * r.fl[0]).is_none());
        // the units hardly move: how far any turns, and how much any size changes
        let (mut turned, mut resized) = (0f64, 0f64);
        for k in r.flow_times(r.horizon) {
            let w = r.fw_at(k);
            for j in 0..r.h {
                turned = turned.max(apart_deg(relunet::direction(w, j), relunet::direction(&r.start, j)));
                resized = resized.max((relunet::size(w, j) / relunet::size(&r.start, j) - 1.0).abs());
            }
        }
        assert!((0.3..0.4).contains(&turned) && (0.01..0.02).contains(&resized), "{turned} {resized}");
        assert!(says(c, "none turns by as much as 0.4° or changes its size by as much as 2 %"));
    }

    #[test]
    fn no_line_fits_with_the_relu_does_what_its_caption_says() {
        let s = run(3);
        let r = &s.run;
        let c = TRIALS[3].caption;
        // the pull at the start: highest at 0° and 180°, a quarter, above 0 everywhere
        let g: Vec<f64> = (0..720).map(|k| r.net.pull_at_start((k as f64 * 0.5).to_radians())).collect();
        let top = g.iter().cloned().fold(0.0, f64::max);
        assert!((g[0] - 0.25).abs() < 1e-15 && (g[360] - 0.25).abs() < 1e-15 && top <= 0.25 + 1e-15 && g.iter().all(|v| *v > 0.15));
        // three reach 0° and grow; the stage at 0.125, from 20 to 43, the best with 0° alone
        let st = r.stages();
        assert_eq!(st.len(), 1);
        assert_eq!([num(st[0].from, 0), num(st[0].to, 0), n3(st[0].level), n3(r.net.best_with(&[0.0]).1)], ["20", "43", "0.125", "0.125"]);
        let at = r.flow_at(0.5 * (st[0].from + st[0].to));
        let positive: Vec<usize> = (0..r.h).filter(|&j| r.start[3 * j] > 0.0).collect();
        let near0: Vec<usize> = positive.iter().copied().filter(|&j| apart_deg(relunet::direction(&at, j), 0.0) < 1.0 && relunet::size(&at, j) > 0.05).collect();
        assert_eq!((positive.len(), near0.len()), (4, 3));
        // the fourth, at 28° when the stage starts, with inputs where x₁ < 0 on its on side,
        // turns through 90° to 180° and grows
        let fourth = positive.iter().copied().find(|j| !near0.contains(j)).unwrap_or(0);
        let w = r.flow_at(st[0].from);
        assert_eq!(num(relunet::direction(&w, fourth).to_degrees(), 0), "29");
        assert!(r.net.xs.iter().any(|x| x[0] < 0.0 && w[3 * fourth + 1] * x[0] + w[3 * fourth + 2] * x[1] > 0.0));
        let end = r.fw_at(usize::MAX);
        assert!(apart_deg(relunet::direction(end, fourth), PI) < 1.0 && r.grown().contains(&fourth));
        assert!(r.flow_times(r.horizon).windows(2).any(|k| (relunet::direction(r.fw_at(k[0]), fourth).to_degrees() - 90.0) * (relunet::direction(r.fw_at(k[1]), fourth).to_degrees() - 90.0) <= 0.0));
        assert_eq!(num(r.flow_reaches(0.01 * r.fl[0]).unwrap_or(0.0), 0), "58");
        assert!(says(c, "from $t = 20$ to 43") && says(c, "at $t = 58$") && says(c, "at 29°"));
        // ten times smaller: it gathers with the others, and the loss stays at 0.125
        let small = worked(Setup { size: 0.001, ..TRIALS[3].setup });
        let e = small.fw_at(usize::MAX);
        assert_eq!(num(relunet::direction(e, fourth).to_degrees(), 0), "3");
        assert!(small.flow_reaches(0.01 * small.fl[0]).is_none() && n3(*small.fl.last().unwrap_or(&0.0)) == "0.125" && num(small.horizon, 0) == "94");
        assert!(says(c, "(3° from 0°)") && says(c, "$t = 94$"));
        // and every balanced unit's w₁ keeps its sign
        for k in small.flow_times(small.horizon).into_iter().chain(r.flow_times(r.horizon)) {
            for (run, w) in [(&small, small.fw_at(k)), (r, r.fw_at(k))] {
                assert!((0..8).all(|j| w[3 * j].signum() == run.start[3 * j].signum()));
            }
        }
    }

    #[test]
    fn turn_then_grow_does_what_its_caption_says() {
        let s = run(4);
        let r = &s.run;
        let c = TRIALS[4].caption;
        let [big, mid] = [0.01, 0.001].map(|size| worked(Setup { size, ..TRIALS[4].setup }));
        assert!(big.setup == TRIALS[1].setup.kept());
        let t1 = |r: &Run| r.flow_reaches(0.99 * r.fl[0]).unwrap_or(0.0);
        assert_eq!([num(r.turned(5.0), 1), num(big.turned(5.0), 1), num(mid.turned(5.0), 1)], ["16.3", "16.4", "16.3"]);
        assert_eq!([num(t1(r), 1), num(t1(&big), 2), num(t1(&mid), 1)], ["26.1", "7.58", "16.9"]);
        assert_eq!([num(t1(&mid) - t1(&big), 1), num(t1(r) - t1(&mid), 1), num(4.0 * 10f64.ln(), 2)], ["9.3", "9.2", "9.21"]);
        assert_eq!([num(r.spread(t1(r)), 2), num(mid.spread(t1(&mid)), 2), num(big.spread(t1(&big)), 1)], ["0.45", "4.50", "45.5"]);
        assert!(says(c, "by $t = 16.3$ from this start, 16.4 from the larger") && says(c, "$t = 26.1$, against 7.58") && says(c, "16.9 from") && says(c, "within 0.45° (4.50° from $10^{-3}$, 45.5° from"));
        // the pull's top: G(0°) = ¼, so a unit's size there grows at ½
        assert!((r.net.pull_at_start(0.0) - 0.25).abs() < 1e-15);
    }

    #[test]
    fn what_each_unit_keeps_does_what_its_caption_says() {
        let s = run(5);
        let r = &s.run;
        let c = TRIALS[5].caption;
        let k0 = relunet::kept(&r.start);
        // the flow keeps each to 1e-10; each step of descent changes it by η²(g₁² − |g₂|²)
        for k in 0..r.flow_samples() {
            assert!(relunet::kept(r.fw_at(k)).iter().zip(&k0).all(|(a, b)| (a - b).abs() < 1e-10));
        }
        for k in 0..r.steps() {
            let (w, next) = (r.dw_at(k), r.dw_at(k + 1));
            let g = r.net.gradient(w);
            let (a, b) = (relunet::kept(w), relunet::kept(next));
            for j in 0..r.h {
                let change = r.eta() * r.eta() * (g[3 * j] * g[3 * j] - g[3 * j + 1] * g[3 * j + 1] - g[3 * j + 2] * g[3 * j + 2]);
                assert!((b[j] - a[j] - change).abs() < 1e-15, "step {k} unit {j}");
            }
        }
        let shown = ((r.horizon / r.eta()).round() as usize).min(r.steps());
        let kd = relunet::kept(r.dw_at(shown));
        let (j, most) = (0..r.h).map(|j| (j, (kd[j] - k0[j]).abs())).fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
        assert_eq!([num(most, 4), num(k0[j], 4), num(kd[j], 4)], ["0.0130", "0.0447", "0.0316"]);
        let through = (0..r.h).find(|&i| k0[i] > 0.0 && kd[i] < 0.0).unwrap_or(99);
        assert_eq!([num(k0[through], 4), num(kd[through], 4)], ["0.0014", "−0.0083"]);
        assert!(says(c, "0.0130, is from 0.0447 to 0.0316") && says(c, "from 0.0014 to −0.0083"));
        // descent near the flow at the flow's half-way time
        let h = r.flow_reaches(0.5 * r.fl[0]).unwrap_or(0.0);
        let (a, b) = (r.flow_at(h), r.desc_at((h / r.eta()).round() * r.eta()));
        assert_eq!(num(a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max), 3), "0.031");
        assert!(!r.setup.balanced && r.thrown.is_none());
    }

    #[test]
    fn the_slope_on_the_off_side_does_what_its_caption_says() {
        let s = run(6);
        let r = &s.run;
        let c = TRIALS[6].caption;
        // the pull is (1 − ρ) times the ReLU's, for this target and inputs in opposite pairs
        let relu = Setup { leak: 0.0, ..TRIALS[6].setup }.net();
        for k in 0..360 {
            let th = (k as f64).to_radians();
            assert!((r.net.pull_at_start(th) - 0.5 * relu.pull_at_start(th)).abs() < 1e-15);
        }
        let largest = |r: &Run| (0..r.h).map(|j| relunet::size(r.fw_at(usize::MAX), j)).fold(0.0, f64::max);
        let rows: Vec<Run> = [0.0, 0.25, 0.75, 0.9].iter().map(|leak| worked(Setup { leak: *leak, ..TRIALS[6].setup })).collect();
        let gone = |r: &Run| r.flow_reaches(0.01 * r.fl[0]).unwrap_or(0.0);
        assert_eq!([num(largest(r), 2), num(largest(&rows[0]), 3), num(gone(r), 1)], ["1.36", "0.677", "47.9"]);
        assert_eq!([num(gone(&rows[0]), 1), num(gone(&rows[1]), 1), num(gone(&rows[2]), 0), num(gone(&rows[3]), 0)], ["23.1", "31.0", "101", "271"]);
        // about 1/(1 − ρ) times as long, and more as ρ nears 1
        let ratio = |r: &Run, leak: f64| gone(r) / gone(&rows[0]) * (1.0 - leak);
        let rs = [ratio(&rows[1], 0.25), ratio(r, 0.5), ratio(&rows[2], 0.75), ratio(&rows[3], 0.9)];
        assert!(rs.windows(2).all(|w| w[1] > w[0]) && rs[0] > 0.95 && rs[3] < 1.2, "{rs:?}");
        assert!(says(c, "1.36, against 0.677") && says(c, "$t = 47.9$") && says(c, "at 23.1, 31.0, 101 and 271"));
        // at ρ = 1, never
        let flat = worked(Setup { leak: 1.0, ..TRIALS[6].setup });
        assert!(flat.flow_reaches(0.99 * flat.fl[0]).is_none());
    }

    #[test]
    fn a_teacher_does_what_its_caption_says() {
        let s = run(7);
        let r = &s.run;
        let c = TRIALS[7].caption;
        let st = r.stages();
        assert_eq!(st.len(), 1);
        assert_eq!([num(st[0].from, 0), num(st[0].to, 0), num(st[0].level, 4)], ["25", "39", "0.0282"]);
        let end = r.fw_at(usize::MAX);
        let grown = r.grown();
        let neg: Vec<usize> = grown.iter().copied().filter(|&j| end[3 * j] < 0.0).collect();
        assert_eq!(neg.len(), 1);
        let n = neg[0];
        // during the stage the others sit at −7.5°, edges on an input, and it turns from 174°
        for t in [st[0].from + 1.0, 0.5 * (st[0].from + st[0].to), st[0].to] {
            let w = r.flow_at(t);
            for &j in grown.iter().filter(|&&j| j != n) {
                assert!((relunet::direction(&w, j).to_degrees() + 7.5).abs() < 0.05, "{t} {j}");
            }
        }
        assert_eq!(num(relunet::direction(&r.flow_at(st[0].from), n).to_degrees(), 0), "173");
        assert!(r.net.xs.iter().any(|x| (x[1].atan2(x[0]).to_degrees() - 82.5).abs() < 1e-9));
        assert_eq!(num(r.flow_reaches(0.01 * r.fl[0]).unwrap_or(0.0), 0), "65");
        let d1: f64 = grown.iter().filter(|&&j| j != n).map(|&j| relunet::size(end, j)).sum();
        assert!(grown.iter().all(|&j| apart_deg(relunet::direction(end, j), if j == n { 120f64.to_radians() } else { 0.0 }) < 0.1));
        assert_eq!([num(d1, 2), num(relunet::size(end, n), 3)], ["1.00", "0.500"]);
        assert!(says(c, "0.0282 from $t = 25$ to 39") && says(c, "from 173° to 120°") && says(c, "at $t = 65$"));
        // the pull at the start, highest near d₁ and lowest near d₂
        let g = &r.g0;
        let top = (0..ANGLES).max_by(|a, b| g[*a].total_cmp(&g[*b])).unwrap_or(0);
        let low = (0..ANGLES).min_by(|a, b| g[*a].total_cmp(&g[*b])).unwrap_or(0);
        assert!(apart_deg(angle_at(top), 0.0) < 30.0 && apart_deg(angle_at(low), 120f64.to_radians()) < 30.0, "{} {}", angle_at(top).to_degrees(), angle_at(low).to_degrees());
        // exactly where: both are corners of the pull, where a unit's edge lies on an input
        let fine: Vec<f64> = (0..3600).map(|k| r.net.pull_at_start((k as f64 * 0.1 - 180.0).to_radians())).collect();
        let at = |k: usize| num(k as f64 * 0.1 - 180.0, 1);
        let top = (0..3600).max_by(|a, b| fine[*a].total_cmp(&fine[*b])).unwrap_or(0);
        let low = (0..3600).min_by(|a, b| fine[*a].total_cmp(&fine[*b])).unwrap_or(0);
        assert_eq!([at(top), at(low)], ["−7.5", "142.5"]);
        assert!(says(c, "highest at −7.5°, near $d_1$, and lowest at 142.5°, 22.5° beyond $d_2$"));
    }

    #[test]
    fn half_a_circle_does_what_its_caption_says() {
        let s = run(8);
        let r = &s.run;
        let c = TRIALS[8].caption;
        let neg: Vec<usize> = (0..r.h).filter(|&j| r.start[3 * j] < 0.0).collect();
        assert_eq!(neg.len(), 1);
        let u = neg[0];
        assert_eq!(num(relunet::direction(&r.start, u).to_degrees(), 0), "−43");
        // dark from t = 8 on: no gradient, no movement
        let first = (0..r.flow_samples()).find(|&k| r.net.dark(r.fw_at(k), u)).unwrap_or(0);
        assert_eq!(num(first as f64 * REC, 0), "8");
        for k in first..r.flow_samples() {
            let w = r.fw_at(k);
            assert!(r.net.dark(w, u) && w[3 * u..3 * u + 3] == r.fw_at(first)[3 * u..3 * u + 3]);
            assert!(r.net.gradient(w)[3 * u..3 * u + 3].iter().all(|g| *g == 0.0));
        }
        let end = r.fw_at(usize::MAX);
        let dark: Vec<usize> = (0..r.h).filter(|&j| r.net.dark(end, j)).collect();
        assert_eq!(dark.len(), 3);
        assert!(n3(*r.fl.last().unwrap_or(&0.0)) == "0.125" && r.flow_reaches(0.01 * r.fl[0]).is_none());
        // a little slope: no unit dark, and the fit completes
        let rows: Vec<Run> = [0.01, 0.03, 0.1].iter().map(|leak| worked(Setup { leak: *leak, ..TRIALS[8].setup })).collect();
        let gone: Vec<String> = rows.iter().map(|r| num(r.flow_reaches(0.01 * r.fl[0]).unwrap_or(0.0), 0)).collect();
        assert_eq!(gone, ["85", "49", "38"]);
        assert!(rows.iter().all(|r| (0..r.h).all(|j| !r.net.dark(r.fw_at(usize::MAX), j))));
        let e = rows[0].fw_at(usize::MAX);
        assert!(apart_deg(relunet::direction(e, u), PI) < 1.0 && relunet::size(e, u) > 0.9);
        assert!(says(c, "at −43°") && says(c, "dark at $t = 8$") && says(c, "Two more units end dark") && says(c, "at $t = 85$ (with $\\rho = 0.03$, at 49; 0.1, 38)"));
    }

    #[test]
    fn the_scene_opens_on_its_opening_experiment_and_each_sets_everything() {
        let s = ProdRelu::new();
        let t = &TRIALS[OPENING];
        assert!(s.setup == t.setup.kept() && s.lens == t.lens && s.look == Look::FULL.with_view(t.log) && s.film.playing && s.run.done());
        assert_eq!(s.link(), None);
        // an experiment sets the same whatever was done before
        for k in 0..TRIALS.len() {
            let mut a = ProdRelu::new();
            a.hand(Setup { h: 3, leak: 0.3, n: 9, arc: 100.0, size: 0.5, balanced: false, seed: 77, eta: 1.3, target: Target::Teacher, d1: 40.0, d2: -70.0, moved: NO_MOVED });
            a.lens = Lens::Sharp;
            a.look.log = !TRIALS[k].log;
            a.set_up(k);
            let mut b = ProdRelu::new();
            b.set_up(k);
            assert!(a.setup == b.setup && a.lens == b.lens && a.phone == b.phone && a.look.log == b.look.log, "{k}");
        }
    }

    /// A link leads back to the state it was made in; one that says nothing, or nonsense,
    /// leaves things as they were (kept to the controls' ranges).
    #[test]
    fn a_link_leads_back_to_its_state() {
        let mut scene = ProdRelu::new();
        let mut s = Setup { target: Target::Teacher, d1: 33.5, d2: -101.0, n: 17, arc: 245.0, h: 5, leak: 0.37, size: 0.0042, balanced: false, seed: 9, eta: 0.73, moved: NO_MOVED };
        s.moved[2] = Some([0.25, -0.125, 0.5]);
        scene.hand(s);
        scene.lens = Lens::Kept;
        scene.phone = Phone::Function;
        scene.look = Look { edges: false, paths_k: 0.4, start_pull: false, ..Look::FULL.with_view(true) };
        let link = scene.link().expect("a link");
        let mut other = ProdRelu::new();
        other.open_link(&link);
        assert!(other.setup == scene.setup && other.lens == Lens::Kept && other.phone == Phone::Function && other.look == scene.look, "{link}");
        assert_eq!(other.link(), Some(link));
        for lens in Lens::ALL {
            scene.lens = lens;
            let mut again = ProdRelu::new();
            again.open_link(&scene.link().unwrap_or_default());
            assert_eq!(again.lens, lens);
        }
        let mut odd = ProdRelu::new();
        odd.open_link("y=nothing&n=9999&h=0&rho=-4&a=nan&eta=1e9&arc=x&m=99:1:1:1;1:nan:0:0;2:1:2&look=zz,9,x&lens=q&zzz");
        let want = Setup { n: INPUTS[1], h: 1, leak: 0.0, eta: ETA[1], ..TRIALS[OPENING].setup }.kept();
        assert!(odd.setup == want, "{:?}", odd.setup);
    }

    /// "A bare picture" leaves the paths and the units on them, and nothing else.
    #[test]
    fn a_bare_picture_leaves_only_the_paths_and_their_points() {
        for log in [false, true] {
            let b = Look::FULL.with_view(log).bare();
            assert!(b.flow_paths && b.desc_paths && b.flow_units && b.desc_units && b.log == log);
            assert!(!(b.edges || b.inputs || b.start_pull || b.parts || b.labels || b.numbers));
            assert_eq!(Look::from_code(&b.code(), Look::FULL), b);
        }
    }

    /// The flow is recorded at its own spacing whatever the step, and a longer step only
    /// changes descent.
    #[test]
    fn the_flow_does_not_depend_on_the_step() {
        let a = worked(Setup { eta: 0.05, ..TRIALS[1].setup });
        let b = worked(Setup { eta: 1.0, ..TRIALS[1].setup });
        let n = a.flow_samples().min(b.flow_samples());
        assert!(n > 500 && (0..n).all(|k| a.fw_at(k) == b.fw_at(k)));
    }

    /// Worked out in slices, a run is the same as worked out at once; the film waits for
    /// it and the scene comes to rest.
    #[test]
    fn work_in_slices_is_the_same_as_all_at_once_and_the_film_waits() {
        let mut sliced = Run::new(TRIALS[3].setup);
        let tiny = crate::clock::Budget::new(0.0);
        let mut pieces = 0;
        while !sliced.done() {
            sliced.work(&tiny);
            pieces += 1;
        }
        let whole = worked(TRIALS[3].setup);
        assert!(pieces > 10 && sliced.fw == whole.fw && sliced.dw == whole.dw && sliced.fs == whole.fs && sliced.horizon == whole.horizon);
        let mut s = ProdRelu::new();
        s.set_up(3);
        assert!(s.waiting && !s.at_rest());
        let mut frames = 0;
        while !s.at_rest() && frames < 60 * 60 {
            s.advance(1.0 / 60.0, 1.0 / 60.0);
            assert!(if s.waiting { s.now() <= s.ready() } else { s.now() <= s.run.horizon + 1e-9 });
            frames += 1;
        }
        assert!(s.at_rest() && s.film.ended() && !s.waiting);
        // one step at a time
        s.restart();
        s.step_once();
        assert!(!s.film.playing && (s.film.at() - s.run.eta()).abs() < 1e-9);
    }

    /// Whatever is asked, every number drawn stays finite, nothing panics, the words say
    /// nothing that is not a number, and the scene comes to rest.
    #[test]
    fn degenerate_input_leaves_everything_finite_and_comes_to_rest() {
        let mut zero = NO_MOVED;
        zero[0] = Some([0.0, 0.0, 0.0]);
        let mut big = NO_MOVED;
        big[1] = Some([30.0, -20.0, 5.0]);
        let cases = [
            Setup { h: 1, n: 8, arc: 30.0, ..BASE },
            Setup { size: 1.0, eta: 4.0, ..BASE },
            Setup { size: 1e-4, leak: 1.0, target: Target::Abs, ..BASE },
            Setup { target: Target::Teacher, d1: 50.0, d2: 50.0, h: 16, n: 48, ..BASE },
            Setup { moved: zero, ..BASE },
            Setup { moved: big, eta: 2.0, ..BASE },
            Setup { balanced: false, size: 0.3, leak: 0.999, arc: 359.0, n: 47, ..BASE },
            Setup { size: f64::NAN, eta: f64::INFINITY, leak: f64::NAN, arc: -5.0, d1: f64::NAN, ..BASE },
        ];
        for (i, c) in cases.iter().enumerate() {
            let mut scene = ProdRelu::new();
            scene.lens = Lens::ALL[i % 5];
            scene.hand(*c);
            for _ in 0..60 * 60 {
                scene.advance(1.0 / 60.0, 1.0 / 60.0);
                if scene.at_rest() {
                    break;
                }
            }
            assert!(scene.at_rest(), "{i}");
            let r = &scene.run;
            assert!(r.horizon.is_finite() && r.horizon > 0.0 && r.fw.iter().all(|v| v.is_finite()) && r.dw.iter().all(|v| v.is_finite()), "{i}");
            assert!(scene.ranges.shown.iter().all(|v| v.is_finite()) && scene.drawn.iter().flatten().flatten().all(|v| v.is_finite()), "{i}");
            for lens in Lens::ALL {
                scene.lens = lens;
                let [a, b] = scene.lens_range();
                assert!(a.is_finite() && b.is_finite() && b > a, "{i} {lens:?}");
            }
            let words = scene.status();
            assert!(!words.contains("NaN") && !words.contains("inf") && !words.contains('?'), "{words}");
            for t in [0.0, 0.5 * r.horizon, r.horizon] {
                assert!(r.flow_at(t).iter().chain(r.desc_at(t).iter()).all(|v| v.is_finite()));
            }
            let _ = (r.stages(), r.grown(), r.turned(5.0), r.spread(r.horizon));
        }
        // a step far too long is thrown off, and says so
        let mut r = Run::new(Setup { size: 1.0, eta: 4.0, h: 16, ..BASE });
        r.finish();
        assert!(r.thrown.is_some() || r.dl.iter().all(|v| v.is_finite()));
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
                assert!(lay.plane.0.y >= inset, "{w}x{h}");
                if !lay.compact {
                    assert!(inside(lay.lens) && lay.film.iter().chain(&lay.tabs).all(|r| inside(*r)), "{w}x{h}: {lay:?}");
                    let overlap = |a: Rect, b: Rect| a.0.x < b.1.x && b.0.x < a.1.x && a.0.y < b.1.y && b.0.y < a.1.y;
                    assert!(!overlap(lay.plane, lay.lens) && lay.tabs.iter().all(|t| !overlap(*t, lay.plane) && !overlap(*t, lay.lens)), "{w}x{h}: {lay:?}");
                    if !lay.stacked {
                        assert!(inside(lay.pull) && inside(lay.func) && !overlap(lay.pull, lay.func) && !overlap(lay.plane, lay.func) && !overlap(lay.pull, lay.lens), "{w}x{h}: {lay:?}");
                    }
                    let c = lay.chart(lay.lens);
                    assert!(c.1.y - c.0.y > 80.0, "{w}x{h}: {c:?}");
                }
            }
        }
    }
}
