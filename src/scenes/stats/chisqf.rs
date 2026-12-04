//! Chi-square and F: what a sum of squared normal numbers is, where its degrees of
//! freedom come from, and the ratio of two such sums.
//!
//! Three pictures share the scene. *Sums of squares*: n values are drawn (from a bell,
//! or from another shape to compare), their squared distances from the true mean, or
//! from their own mean, are laid end to end in a row, and each row's total falls into a
//! pile under the chi-square curve. For n up to 3 the values are also a point in space,
//! and their distances from their own mean are that point projected into the plane
//! where the coordinates add up to 0. *The F ratio*: two samples from one bell, their
//! two estimates of its variance, and the ratio of the two piling up under the F curve.
//! *Close, not exact*: tables of counts, whose Pearson statistic and likelihood-ratio
//! statistic are only nearly chi-square; their exact distributions are worked out by
//! going through every table.
//!
//! Conventions: the chi-square with ν degrees of freedom is the gamma with shape ν/2 and
//! rate 1/2 (the library's gamma takes a rate); F(d₁, d₂) has d₁ degrees of freedom
//! above, in the numerator, and d₂ below. Every value drawn has mean 0 and variance 1,
//! whatever its shape, so that σ² = 1 throughout and a sum of squares needs no scaling.

use super::plot::{self, Axis, Bars, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::clock::Budget;
use crate::math::laws::{self, AnyLaw, Law};
use crate::math::stats::{self as st, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "chisqf",
    title: "Chi-square and $F$: sums of squares",
    group: EACH,
    blurb: "The squared length of a normal vector, the spread of a sample scaled by the truth, and the ratio of two such: where degrees of freedom come from and what they count.",
    make: |_| Box::new(ChiSqF::create()),
};

// ----- the shapes the values are drawn from ------------------------------------------------

/// The shape the values are drawn from. Each has mean 0 and variance 1, so a sum of
/// squared values is already divided by σ².
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// The standard bell: the only one for which the sums are exactly chi-square.
    Bell,
    /// Flat (uniform) from −√3 to √3: no tails at all.
    Flat,
    /// The two-sided exponential (Laplace), scale 1/√2: tails heavier than a bell's.
    TwoSided,
    /// Student's t with 5 degrees of freedom, scaled by √(3/5): tails that fall like a power.
    Heavy,
}

const SHAPES: [Shape; 4] = [Shape::Bell, Shape::Flat, Shape::TwoSided, Shape::Heavy];

impl Shape {
    fn law(self) -> AnyLaw {
        match self {
            Shape::Bell => Dist::STANDARD_NORMAL.into(),
            Shape::Flat => Dist::Uniform { lo: -(3f64.sqrt()), hi: 3f64.sqrt() }.into(),
            Shape::TwoSided => laws::Laplace { location: 0.0, scale: std::f64::consts::FRAC_1_SQRT_2 }.into(),
            Shape::Heavy => laws::StudentT { df: 5.0, location: 0.0, scale: 0.6f64.sqrt() }.into(),
        }
    }

    fn draw(self, rng: &mut Rng) -> f64 {
        Law::sample(&self.law(), rng)
    }

    /// The fourth standardised moment less 3 (0 for a bell).
    fn kurtosis(self) -> f64 {
        Law::excess_kurtosis(&self.law()).unwrap_or(f64::NAN)
    }

    fn index(self) -> usize {
        SHAPES.iter().position(|s| *s == self).unwrap_or(0)
    }

    /// Its name in a sentence.
    fn name(self) -> &'static str {
        match self {
            Shape::Bell => "a bell",
            Shape::Flat => "a flat shape",
            Shape::TwoSided => "a two-sided exponential",
            Shape::Heavy => "a $t$ with 5 degrees of freedom",
        }
    }

    /// Its name on a button or in a table.
    fn short(self) -> &'static str {
        match self {
            Shape::Bell => "bell",
            Shape::Flat => "flat",
            Shape::TwoSided => "two-sided exp.",
            Shape::Heavy => "$t$, 5 d.f.",
        }
    }
}

/// The spread (standard deviation) of s² from n values of a shape with this excess
/// kurtosis, as a multiple of its spread for a bell. Exactly, for any shape with a fourth
/// moment, var(s²) = σ⁴ (2/(n − 1) + κ/n), against σ⁴ · 2/(n − 1) for a bell.
fn s2_spread_ratio(n: usize, kurtosis: f64) -> f64 {
    if n < 2 {
        return f64::NAN;
    }
    let n = n as f64;
    (1.0 + kurtosis * (n - 1.0) / (2.0 * n)).max(0.0).sqrt()
}

// ----- one draw --------------------------------------------------------------------------

/// The random numbers of draw `i` of a run with this seed: the same whatever the frame
/// rate, and however many draws were made in a frame.
fn rng_for(seed: u64, i: usize) -> Rng {
    Rng::new(seed.wrapping_mul(0xD1B5_4A32_D192_ED03).wrapping_add(i as u64))
}

fn values(shape: Shape, n: usize, rng: &mut Rng) -> Vec<f64> {
    (0..n).map(|_| shape.draw(rng)).collect()
}

/// Draw `i` of a pile of sums of squares: its n values.
fn squares_draw(shape: Shape, n: usize, seed: u64, i: usize) -> Vec<f64> {
    values(shape, n, &mut rng_for(seed, i))
}

/// The two sums of squares of a draw: of the values' distances from the true mean (0),
/// and from their own mean.
fn sums(z: &[f64]) -> [f64; 2] {
    let about_truth = z.iter().map(|v| v * v).sum();
    let m = st::mean(z);
    let about_mean = z.iter().map(|v| (v - m) * (v - m)).sum();
    [about_truth, about_mean]
}

/// Draw `i` of a pile of ratios: two samples, of `top` + 1 and `bottom` + 1 values (so
/// that their variances have `top` and `bottom` degrees of freedom).
fn ratio_draw(shape: Shape, top: usize, bottom: usize, seed: u64, i: usize) -> (Vec<f64>, Vec<f64>) {
    let mut rng = rng_for(seed, i);
    let a = values(shape, top + 1, &mut rng);
    let b = values(shape, bottom + 1, &mut rng);
    (a, b)
}

/// The ratio of two samples' variances (each dividing by its size less one).
fn ratio_of(a: &[f64], b: &[f64]) -> f64 {
    let below = st::variance(b);
    if below > 0.0 {
        st::variance(a) / below
    } else {
        f64::NAN
    }
}

/// The chances of the three faces of the die whose throws are counted.
const CHANCES: [f64; 3] = [0.5, 1.0 / 3.0, 1.0 / 6.0];

/// Draw `i` of a pile of tables: how many of `throws` throws came up each face.
fn table_draw(throws: usize, seed: u64, i: usize) -> [u32; 3] {
    let mut rng = rng_for(seed, i);
    let mut o = [0u32; 3];
    for _ in 0..throws {
        let u = st::unit(&mut rng);
        let face = if u < CHANCES[0] {
            0
        } else if u < CHANCES[0] + CHANCES[1] {
            1
        } else {
            2
        };
        o[face] += 1;
    }
    o
}

/// Pearson's statistic of a table: the sum of (observed − expected)²/expected.
fn pearson(o: [u32; 3]) -> f64 {
    let n: f64 = o.iter().map(|&c| c as f64).sum();
    o.iter().zip(CHANCES).map(|(&c, p)| (c as f64 - n * p).powi(2) / (n * p)).sum()
}

/// The likelihood-ratio statistic of a table: twice the log-likelihood of the shares
/// that fit it best (each face's count over the throws) less that of the die's own
/// chances, 2 Σ O ln(O/E).
fn g_stat(o: [u32; 3]) -> f64 {
    let n: f64 = o.iter().map(|&c| c as f64).sum();
    2.0 * o.iter().zip(CHANCES).filter(|(&c, _)| c > 0).map(|(&c, p)| c as f64 * (c as f64 / (n * p)).ln()).sum::<f64>()
}

// ----- laws and the gaps between them ----------------------------------------------------------

fn chi2(df: f64) -> AnyLaw {
    Dist::ChiSquare { df }.into()
}

fn f_law(d1: f64, d2: f64) -> AnyLaw {
    Dist::F { d1, d2 }.into()
}

/// The bell with the chi-square's mean ν and variance 2ν.
fn bell_like(df: f64) -> AnyLaw {
    Dist::Normal { mean: df, sd: (2.0 * df).sqrt() }.into()
}

/// The chi-square with d₁ degrees of freedom divided by d₁ (a gamma of shape and rate
/// d₁/2): what F(d₁, d₂) tends to as d₂ grows.
fn chi2_over(d1: f64) -> AnyLaw {
    Dist::Gamma { shape: 0.5 * d1, rate: 0.5 * d1 }.into()
}

/// The density of T² for T Student's t with ν degrees of freedom: f(√y)/√y.
fn t_squared_density(df: f64, y: f64) -> f64 {
    if y <= 0.0 {
        return if y == 0.0 { f64::INFINITY } else { 0.0 };
    }
    let r = y.sqrt();
    Law::density(&Dist::StudentT { df }, r) / r
}

/// The least round number at or above v (1, 1.2, 1.4, ... 2, 2.5, 3, 3.5, 4, 5, ... 9
/// times a power of ten): what the chart's ranges are rounded up to, so that a setting
/// dragged along changes them only now and then, and the axes keep their ticks between.
fn ladder(v: f64) -> f64 {
    if !(v > 0.0 && v.is_finite()) {
        return 1.0;
    }
    let power = 10f64.powf(v.log10().floor());
    let lead = v / power;
    const STEPS: [f64; 16] = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    STEPS.iter().find(|&&s| s >= lead * (1.0 - 1e-12)).map_or(10.0, |s| s * power)
}

/// The largest gap between two cumulative curves over `lo` to `hi`: at 600 points, then
/// closer round the largest (golden sections). About a millisecond; the tests hold it
/// to the library's careful `laws::largest_cdf_gap`.
fn gap_between(a: impl Fn(f64) -> f64, b: impl Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return f64::NAN;
    }
    let gap = |x: f64| (a(x) - b(x)).abs();
    let m = 600;
    let x = |i: usize| lo + (hi - lo) * i as f64 / m as f64;
    let (mut best, mut at) = (0.0, 0usize);
    for i in 0..=m {
        let g = gap(x(i));
        if g > best {
            (best, at) = (g, i);
        }
    }
    // (golden sections between the neighbours of the best point)
    let (mut u, mut v) = (x(at.saturating_sub(1)), x((at + 1).min(m)));
    const R: f64 = 0.618_033_988_749_894_9;
    for _ in 0..60 {
        let (c, d) = (v - R * (v - u), u + R * (v - u));
        if gap(c) >= gap(d) {
            v = d;
        } else {
            u = c;
        }
    }
    best.max(gap(0.5 * (u + v)))
}

/// The largest gap between the cumulative curves of the chi-square with ν degrees of
/// freedom and the bell of the same mean and variance.
fn bell_gap(df: f64) -> f64 {
    let (c, b) = (chi2(df), bell_like(df));
    let sd = (2.0 * df).sqrt();
    gap_between(|x| Law::cdf(&c, x), |x| Law::cdf(&b, x), (df - 8.0 * sd).min(-1e-9), df + 12.0 * sd)
}

/// The largest gap between F(d₁, d₂) and its limit for many degrees below, χ²(d₁)/d₁.
fn limit_gap(d1: f64, d2: f64) -> f64 {
    let (f, c) = (f_law(d1, d2), chi2_over(d1));
    let hi = Law::upper_quantile(&f, 1e-6).max(Law::upper_quantile(&c, 1e-6));
    gap_between(|x| Law::cdf(&f, x), |x| Law::cdf(&c, x), 0.0, hi)
}

// ----- the exact distributions of the two statistics of a table ------------------------------

/// A statistic's exact distribution, from every table it can come from.
#[derive(Clone, Debug, Default)]
struct Exact {
    /// Its values in rising order (equal ones merged) with their chances.
    atoms: Vec<(f64, f64)>,
    /// The chance of a value beyond the chi-square's 95 % point (the test's false alarms).
    beyond: f64,
    /// The largest gap between its cumulative curve and the chi-square's.
    gap: f64,
}

impl Exact {
    fn of(mut atoms: Vec<(f64, f64)>, df: f64) -> Exact {
        atoms.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(atoms.len());
        for (v, p) in atoms {
            match merged.last_mut() {
                Some(last) if (v - last.0).abs() <= 1e-9 * (1.0 + v.abs()) => last.1 += p,
                _ => merged.push((v, p)),
            }
        }
        let law = chi2(df);
        let point = Law::upper_quantile(&law, 0.05);
        let beyond = merged.iter().filter(|a| a.0 > point).map(|a| a.1).sum();
        // the cumulative curve jumps at each value: compare both sides of every jump
        let (mut below, mut gap) = (0.0, 0.0f64);
        for &(v, p) in &merged {
            let c = Law::cdf(&law, v);
            gap = gap.max((below - c).abs()).max((below + p - c).abs());
            below += p;
        }
        Exact { atoms: merged, beyond, gap }
    }

    /// The chances binned into `bins` bins of `width` from 0, as heights of a density.
    fn binned(&self, width: f64, bins: usize) -> Vec<f64> {
        let mut h = vec![0.0; bins];
        if width.is_nan() || width <= 0.0 {
            return h;
        }
        for &(v, p) in &self.atoms {
            let i = (v / width).floor();
            if i >= 0.0 && (i as usize) < bins {
                h[i as usize] += p / width;
            }
        }
        h
    }
}

/// The exact distributions of Pearson's statistic and of the likelihood-ratio statistic
/// for `throws` throws of the die: every table of counts, with its multinomial chance.
/// (n + 1)(n + 2)/2 tables: 20 301 for 200 throws, a few milliseconds.
fn counts_exact(throws: usize) -> [Exact; 2] {
    let n = throws;
    let ln_fact: Vec<f64> = (0..=n).map(|k| st::ln_gamma(k as f64 + 1.0)).collect();
    let ln_p = CHANCES.map(f64::ln);
    let mut x2 = Vec::with_capacity((n + 1) * (n + 2) / 2);
    let mut g = Vec::with_capacity(x2.capacity());
    for a in 0..=n {
        for b in 0..=n - a {
            let c = n - a - b;
            let o = [a as u32, b as u32, c as u32];
            let ln = ln_fact[n] - ln_fact[a] - ln_fact[b] - ln_fact[c] + a as f64 * ln_p[0] + b as f64 * ln_p[1] + c as f64 * ln_p[2];
            let p = ln.exp();
            x2.push((pearson(o), p));
            g.push((g_stat(o), p));
        }
    }
    [Exact::of(x2, 2.0), Exact::of(g, 2.0)]
}

/// The two statistics' chances of passing the chi-square's 95 % point, exactly, for
/// `throws` throws: what `counts_exact` says, without sorting the tables.
fn counts_beyond(throws: usize) -> [f64; 2] {
    let n = throws;
    let ln_fact: Vec<f64> = (0..=n).map(|k| st::ln_gamma(k as f64 + 1.0)).collect();
    let ln_p = CHANCES.map(f64::ln);
    let point = Law::upper_quantile(&chi2(2.0), 0.05);
    let mut out = [0.0; 2];
    for a in 0..=n {
        for b in 0..=n - a {
            let c = n - a - b;
            let o = [a as u32, b as u32, c as u32];
            let p = (ln_fact[n] - ln_fact[a] - ln_fact[b] - ln_fact[c] + a as f64 * ln_p[0] + b as f64 * ln_p[1] + c as f64 * ln_p[2]).exp();
            if pearson(o) > point {
                out[0] += p;
            }
            if g_stat(o) > point {
                out[1] += p;
            }
        }
    }
    out
}

/// The degrees of freedom at which the gap between the chi-square and the bell is
/// worked out for the small chart.
const GAP_NUS: [usize; 18] = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 63, 80, 100];

/// The small charts' numbers, worked out a few at a time while they are on the screen:
/// the chi-square's largest gap from the bell for each ν of `GAP_NUS`, and a table's two
/// shares beyond the 5 % point for each number of throws.
#[derive(Clone, Debug, Default)]
struct Series {
    gaps: Vec<(f64, f64)>,
    beyond: Vec<(f64, [f64; 2])>,
}

impl Series {
    fn done(&self, mode: Mode) -> bool {
        match mode {
            Mode::Squares => self.gaps.len() == GAP_NUS.len(),
            Mode::Counts => self.beyond.len() == MOST_THROWS,
            Mode::Ratio => true,
        }
    }

    /// More, until the allowance is spent (or, with none, all).
    fn work(&mut self, mode: Mode, budget: Option<&Budget>) {
        while !self.done(mode) {
            match mode {
                Mode::Squares => {
                    let nu = GAP_NUS[self.gaps.len()] as f64;
                    self.gaps.push((nu, bell_gap(nu)));
                }
                Mode::Counts => {
                    let n = self.beyond.len() + 1;
                    self.beyond.push((n as f64, counts_beyond(n)));
                }
                Mode::Ratio => return,
            }
            if budget.is_some_and(Budget::spent) {
                return;
            }
        }
    }
}

// ----- the table of coverage under other shapes ------------------------------------------------

/// The sizes of sample the table compares.
const COVER_N: [usize; 2] = [10, 50];
/// Samples for each cell of the table.
const COVER_RUNS: usize = 10_000;
const COVER_SEED: u64 = 77;

#[derive(Clone, Copy, Debug, Default)]
struct Cell {
    done: usize,
    /// Samples whose 95 % limits for σ² held the truth, σ² = 1.
    covered: usize,
    /// Pairs of samples whose ratio of variances the F test for equal variances (at 5 %,
    /// two tails) rejected.
    alarms: usize,
}

/// For each shape and each size in `COVER_N`: how often the 95 % limits for a variance
/// cover the truth, and how often the F test for two equal variances raises a false
/// alarm, over `COVER_RUNS` samples. Worked out a slice at a time.
#[derive(Clone, Debug)]
struct Coverage {
    cells: [[Cell; 2]; 4],
    /// The chi-square's 2.5 % and 97.5 % points and the F's, for each size.
    points: [[f64; 4]; 2],
}

impl Coverage {
    fn new() -> Coverage {
        let points = COVER_N.map(|n| {
            let df = (n - 1) as f64;
            let (c, f) = (chi2(df), f_law(df, df));
            [Law::quantile(&c, 0.025), Law::upper_quantile(&c, 0.025), Law::quantile(&f, 0.025), Law::upper_quantile(&f, 0.025)]
        });
        Coverage { cells: Default::default(), points }
    }

    fn done(&self) -> bool {
        self.cells.iter().flatten().all(|c| c.done >= COVER_RUNS)
    }

    /// The fewest samples any cell has had.
    fn least(&self) -> usize {
        self.cells.iter().flatten().map(|c| c.done).min().unwrap_or(0)
    }

    /// One sample (and its partner for the F test) of a cell.
    fn run(&mut self, s: usize, j: usize) {
        let (shape, n) = (SHAPES[s], COVER_N[j]);
        let cell = &mut self.cells[s][j];
        let mut rng = rng_for(COVER_SEED + 101 * s as u64 + 7 * j as u64, cell.done);
        let a = values(shape, n, &mut rng);
        let b = values(shape, n, &mut rng);
        let [c_lo, c_hi, f_lo, f_hi] = self.points[j];
        let q = (n - 1) as f64 * st::variance(&a);
        let ratio = ratio_of(&a, &b);
        cell.covered += (q > c_lo && q < c_hi) as usize;
        cell.alarms += (ratio < f_lo || ratio > f_hi) as usize;
        cell.done += 1;
    }

    /// More samples, a few hundred to each cell in turn (so that all fill together),
    /// until the allowance is spent (or, with none, to the end).
    fn work(&mut self, budget: Option<&Budget>) {
        while !self.done() {
            let least = self.least();
            for s in 0..SHAPES.len() {
                for j in 0..COVER_N.len() {
                    let goal = (least + 250).min(COVER_RUNS);
                    while self.cells[s][j].done < goal {
                        self.run(s, j);
                    }
                }
            }
            if budget.is_some_and(Budget::spent) {
                return;
            }
        }
    }

    /// The share covered and the share of false alarms in a cell, once it has samples.
    fn shares(&self, s: usize, j: usize) -> Option<(f64, f64)> {
        let c = self.cells.get(s)?.get(j)?;
        (c.done > 0).then(|| (c.covered as f64 / c.done as f64, c.alarms as f64 / c.done as f64))
    }
}

// ----- draws made faster and faster --------------------------------------------------------------

/// Draws in a pile.
const PILE: usize = 3000;
/// The shower's pace: draw i is made at τ ln(1 + i/a) seconds of the scene's time.
const SHOWER_A: f64 = 3.0;
const SHOWER_TAU: f64 = 2.2;
/// How long a draw falls into the pile (seconds).
const FLIGHT: f64 = 0.55;
/// Draws are shown as rows at most this often (seconds).
const ROW_GAP: f64 = 0.3;

/// The clock of a pile that fills faster and faster: draw i is made at τ ln(1 + i/a)
/// seconds, a rate of (a + i)/τ a second, so that the first few come one by one and can
/// be followed, and the last of 3 000 come over a thousand a second (all of them in
/// about sixteen seconds). Each falls for `FLIGHT` seconds and then counts in its bar,
/// over the time until the next lands (so the bars grow smoothly). By the scene's
/// clock: it stops while the scene is paused. (`plot::Rain` keeps one rate.)
#[derive(Clone, Copy, Debug)]
struct Shower {
    clock: f64,
    playing: bool,
}

impl Shower {
    fn new() -> Shower {
        Shower { clock: 0.0, playing: true }
    }

    /// How many draws are made by time t (the one being made counted in part).
    fn count_at(t: f64) -> f64 {
        if t > 0.0 {
            SHOWER_A * (t / SHOWER_TAU).exp_m1()
        } else {
            0.0
        }
    }

    fn time_of(i: usize) -> f64 {
        SHOWER_TAU * (i as f64 / SHOWER_A).ln_1p()
    }

    /// The clock when the last draw has landed.
    fn end() -> f64 {
        FLIGHT + Shower::time_of(PILE)
    }

    fn made(&self) -> usize {
        if self.clock < 0.0 {
            return 0;
        }
        ((Shower::count_at(self.clock) + 1e-9).floor() as usize + 1).min(PILE)
    }

    /// How many have landed, the one landing now counted in part.
    fn landing(&self) -> f64 {
        Shower::count_at(self.clock - FLIGHT).min(PILE as f64)
    }

    fn ended(&self) -> bool {
        self.landing() >= PILE as f64
    }

    fn busy(&self) -> bool {
        self.playing && !self.ended()
    }

    fn advance(&mut self, dt: f32) {
        if self.busy() && dt.is_finite() {
            self.clock = (self.clock + dt.max(0.0) as f64).min(Shower::end() + 1e-6);
        }
        if self.ended() {
            self.playing = false;
        }
    }

    /// How far draw i has fallen: 0 as it is made, 1 once it has landed.
    fn fall(&self, i: usize) -> f64 {
        ((self.clock - Shower::time_of(i)) / FLIGHT).clamp(0.0, 1.0)
    }

    fn restart(&mut self) {
        *self = Shower::new();
    }

    /// To the end at once.
    #[cfg(test)]
    fn finish(&mut self) {
        self.clock = Shower::end() + 1e-6;
        self.playing = false;
    }

    /// The draws shown as rows, newest first, at most `k`: of the draws made in each
    /// stretch of `ROW_GAP` seconds, the first (so that rows come at most so often).
    fn rows(&self, k: usize) -> Vec<usize> {
        let made = self.made();
        let mut out: Vec<usize> = Vec::with_capacity(k);
        if made == 0 {
            return out;
        }
        let mut m = (self.clock / ROW_GAP).floor().max(0.0) as i64;
        while m >= 0 && out.len() < k {
            let from = m as f64 * ROW_GAP;
            let i = (Shower::count_at(from) - 1e-9).ceil().max(0.0) as usize;
            if i < made && Shower::time_of(i) < from + ROW_GAP && out.last().is_none_or(|&last| i < last) {
                out.push(i);
            }
            m -= 1;
        }
        out
    }
}

// ----- the settings, and the pile they make ----------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Squares,
    Ratio,
    Counts,
}

const MODES: [Mode; 3] = [Mode::Squares, Mode::Ratio, Mode::Counts];

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Squares => "sums of squares",
            Mode::Ratio => "the $F$ ratio",
            Mode::Counts => "close, not exact",
        }
    }
}

const MOST_N: usize = 100;
const MOST_D1: usize = 100;
const MOST_D2: usize = 1000;
const MOST_THROWS: usize = 200;

/// Everything the picture depends on but the seed.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    mode: Mode,
    /// Sums of squares: how many values; measured from their own mean (else from the
    /// true mean); drawn from what; the 95 % limits for σ² marked; the bell of the same
    /// mean and variance drawn.
    n: usize,
    from_mean: bool,
    shape: Shape,
    limits: bool,
    bell: bool,
    /// The F ratio: the degrees of freedom above and below (samples of d₁ + 1 and d₂ + 1
    /// values, from `shape` too).
    d1: usize,
    d2: usize,
    /// Close, not exact: how many throws of the die, and the likelihood-ratio statistic
    /// (else Pearson's).
    throws: usize,
    g: bool,
}

impl Setup {
    /// Kept to the controls' ranges.
    fn kept(self) -> Setup {
        Setup { n: self.n.clamp(1, MOST_N), d1: self.d1.clamp(1, MOST_D1), d2: self.d2.clamp(1, MOST_D2), throws: self.throws.clamp(1, MOST_THROWS), ..self }
    }

    /// The degrees of freedom of the sum of squares shown: n, or n − 1 from the values'
    /// own mean.
    fn df(&self) -> usize {
        self.n - (self.from_mean as usize).min(self.n)
    }

    /// The pile's key: what its draws are made from.
    fn key(&self, seed: u64) -> Key {
        match self.mode {
            Mode::Squares => Key::Squares { n: self.n, shape: self.shape, seed },
            Mode::Ratio => Key::Ratio { top: self.d1, bottom: self.d2, shape: self.shape, seed },
            Mode::Counts => Key::Counts { throws: self.throws, seed },
        }
    }

    /// The pile's exact curve (for a bell): chi-square or F.
    fn law(&self) -> Option<AnyLaw> {
        match self.mode {
            Mode::Squares => (self.df() > 0).then(|| chi2(self.df() as f64)),
            Mode::Ratio => Some(f_law(self.d1 as f64, self.d2 as f64)),
            Mode::Counts => Some(chi2(2.0)),
        }
    }
}

/// What a pile's draws are made from: a new key starts it again. (A pile of ratios turned
/// over, d₁ and d₂ swapped, is the same pile with each ratio inverted.)
#[derive(Clone, Copy, Debug, PartialEq)]
enum Key {
    Squares { n: usize, shape: Shape, seed: u64 },
    Ratio { top: usize, bottom: usize, shape: Shape, seed: u64 },
    Counts { throws: usize, seed: u64 },
}

impl Key {
    /// The same draws: equal, or a pile of ratios turned over.
    fn same(&self, other: &Key) -> bool {
        match (*self, *other) {
            (Key::Ratio { top, bottom, shape, seed }, Key::Ratio { top: t, bottom: b, shape: s, seed: e }) => {
                shape == s && seed == e && ((top, bottom) == (t, b) || (top, bottom) == (b, t))
            }
            (a, b) => a == b,
        }
    }
}

/// The draws made so far and their statistics.
#[derive(Clone, Debug, Default)]
struct Pile {
    key: Option<Key>,
    /// For each draw: the two sums of squares (about the true mean, about the values'
    /// own); or the ratio as made (and 0); or Pearson's statistic and the likelihood
    /// ratio's.
    stats: Vec<[f64; 2]>,
    /// For each draw of up to three values: the values, for the picture of the point.
    points: Vec<[f32; 3]>,
}

impl Pile {
    fn len(&self) -> usize {
        self.stats.len()
    }

    /// Make draws until there are `upto`, within the allowance (or all, with none).
    fn make(&mut self, upto: usize, budget: Option<&Budget>) {
        let Some(key) = self.key else { return };
        let upto = upto.min(PILE);
        while self.stats.len() < upto {
            let i = self.stats.len();
            match key {
                Key::Squares { n, shape, seed } => {
                    let z = squares_draw(shape, n, seed, i);
                    self.stats.push(sums(&z));
                    if n <= 3 {
                        let at = |k: usize| z.get(k).copied().unwrap_or(0.0) as f32;
                        self.points.push([at(0), at(1), at(2)]);
                    }
                }
                Key::Ratio { top, bottom, shape, seed } => {
                    let (a, b) = ratio_draw(shape, top, bottom, seed, i);
                    self.stats.push([ratio_of(&a, &b), 0.0]);
                }
                Key::Counts { throws, seed } => {
                    let o = table_draw(throws, seed, i);
                    self.stats.push([pearson(o), g_stat(o)]);
                }
            }
            if budget.is_some_and(Budget::spent) {
                return;
            }
        }
    }

    /// Draw i's statistic as the setup shows it.
    fn value(&self, i: usize, s: &Setup) -> f64 {
        let Some(v) = self.stats.get(i) else { return f64::NAN };
        match self.key {
            Some(Key::Ratio { top, .. }) => {
                if top == s.d1 {
                    v[0]
                } else {
                    1.0 / v[0]
                }
            }
            Some(Key::Squares { .. }) => v[s.from_mean as usize],
            Some(Key::Counts { .. }) => v[s.g as usize],
            None => f64::NAN,
        }
    }

    /// The first `count` draws' statistics as the setup shows them.
    fn values(&self, count: usize, s: &Setup) -> Vec<f64> {
        (0..count.min(self.len())).map(|i| self.value(i, s)).collect()
    }
}

// ----- the experiments -------------------------------------------------------------------------

struct Trial {
    button: &'static str,
    caption: &'static str,
    setup: Setup,
}

const BASE: Setup = Setup { mode: Mode::Squares, n: 3, from_mean: false, shape: Shape::Bell, limits: false, bell: false, d1: 9, d2: 9, throws: 20, g: false };

/// Every experiment draws its pile with the seed `RUN_SEED`.
const RUN_SEED: u64 = 1;

const TRIALS: [Trial; 7] = [
    Trial {
        button: "three squares",
        caption: r"Three standard normal numbers are drawn, squared and added. Each row is one draw, its three squares laid end to end; where the row ends, at their sum, a dot falls into the pile. The sums pile up under the chi-square curve with 3 degrees of freedom: mean 3 (each square has mean 1), variance 6, leaning right (skewness 1.63). These 3 000 draws: mean 2.92, variance 5.64. At the right the three numbers are a point in space, and the sum is its squared distance from the centre. Set $n = 2$: the two numbers are where a dart lands on a board, and its squared distance from the centre is chi-square with 2, the exponential with mean 2.",
        setup: BASE,
    },
    Trial {
        button: "one degree lost to the mean",
        caption: r"The same draws, each value measured from the three's own mean $\bar x$ instead of the true mean $\mu$. Those distances add up to 0, so the point is projected into the plane $z_1 + z_2 + z_3 = 0$: the cloud is flat (drag it round to look along the plane). Its squared length is chi-square with 2, not 3, and the pile sits under the green curve, not the orange one: these 3 000 sums average 1.96, against 2.92 measured from $\mu$. What is lost is the orange piece $n(\bar x - \mu)^2$, the squared drop from the point to the plane. It is chi-square with 1 and independent of the rest, since for independent normal values of one spread, pieces at right angles to each other are independent.",
        setup: Setup { from_mean: true, ..BASE },
    },
    Trial {
        button: "many degrees: a bell",
        caption: r"Fifty squares a draw. The curve is centred on 50 with spread $\sqrt{100} = 10$ and leans only a little (skewness 0.40, against 1.63 for three). Beside the bell of the same mean and variance (orange), the largest gap between the two cumulative curves is 0.027 (0.111 for three); it shrinks about as $1/\sqrt{\nu}$, to 0.019 at $\nu = 100$. These 3 000 draws: mean 50.06, variance 95.5.",
        setup: Setup { n: 50, bell: true, ..BASE },
    },
    Trial {
        button: "two estimates of one variance",
        caption: r"Two samples of 10 values from the same bell, each with its own estimate $s^2$ of the same variance $\sigma^2 = 1$, on 9 degrees of freedom. Their ratio piles up under the $F$ curve with 9 and 9: centred on 1 (its median), but wide. In 31.6 % of pairs one estimate is more than twice the other (in these 3 000, 30.7 %). Drag the green dot of $d_2$ to the right: the curve tends to $\chi^2_9/9$ (orange), the largest gap falling from 0.139 to 0.0018 at $d_2 = 1000$. This is what the $F$ of an analysis of variance, and the test of two equal variances, are compared with.",
        setup: Setup { mode: Mode::Ratio, d1: 9, d2: 9, ..BASE },
    },
    Trial {
        button: "a $t$, squared",
        caption: r"One degree above: the top sample has two values, and $s_1^2 = (x_1 - x_2)^2/2$ is one squared standard normal number. The ratio is then the square of a $t$ with 4 degrees of freedom (a normal number over the root of an independent chi-square over its degrees): the white dots, the density of $t^2$ worked out from the $t$'s, lie on the $F(1, 4)$ curve exactly. Its mean is $4/(4 - 2) = 2$, the $t$'s variance; these 3 000 ratios average 1.90, and 71.7 % of them are more than a factor of 2 from 1.",
        setup: Setup { mode: Mode::Ratio, d1: 1, d2: 4, ..BASE },
    },
    Trial {
        button: "data that are not normal",
        caption: r"Ten values a draw from a two-sided exponential, variance 1 like the bell's but with heavier tails (excess kurtosis 3), measured from their mean. The pile is far wider than the chi-square with 9: 16.6 % of these 3 000 sums fall outside its middle 95 % (pink), and the 95 % limits for $\sigma^2$ miss the truth that often. The spread of $s^2$ is 1.53 times a bell's. In the table (10 000 samples each) the limits cover 84.5 % at $n = 10$ and 79.8 % at 50: worse with more data, not better. The $t$ limits for a mean come right as $n$ grows; these do not, since $\operatorname{var}(s^2) = \sigma^4 (2/(n - 1) + \kappa/n)$ keeps the kurtosis $\kappa$: $s^2$ stays about $\sqrt{1 + \kappa/2} = 1.58$ times as spread as the chi-square assumes, and the coverage sinks towards 78.5 %. The $F$ test of two equal variances raises 15.6 % and 19.8 % false alarms instead of 5 %. Flat data err the other way (in the table, 99.5 % covered at $n = 10$).",
        setup: Setup { n: 10, from_mean: true, shape: Shape::TwoSided, limits: true, ..BASE },
    },
    Trial {
        button: "counts: close, not exact",
        caption: r"Twenty throws of a die whose faces come up with chances $\tfrac12, \tfrac13, \tfrac16$, and each table's Pearson statistic $X^2$. With large counts it is close to chi-square with 2 degrees of freedom. Going through all 231 tables gives it exactly: the green steps, which follow the purple curve only roughly (the largest gap between the cumulative curves is 0.071). Yet it passes the 5 % point 4.5 % of the time. The likelihood ratio $G$, twice a difference of log-likelihoods, does so 6.9 % of the time. With 200 throws: 4.9 % and 5.1 %, the gaps 0.015 and 0.014.",
        setup: Setup { mode: Mode::Counts, throws: 20, ..BASE },
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

// ----- the picture of the point in space --------------------------------------------------------------

/// How the point in space is looked at: from the direction `yaw` round the vertical and
/// `pitch` above the floor.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look3 {
    yaw: f32,
    pitch: f32,
}

impl Look3 {
    /// Obliquely: the plane where the coordinates add up to 0 seen at 30° from edge on,
    /// so that a flat cloud in it looks flat and a round one round.
    const OBLIQUE: Look3 = Look3 { yaw: -0.38, pitch: 0.35 };
    /// From straight above, the first coordinate across and the second up: the plane of
    /// two values (or the line of one).
    const ABOVE: Look3 = Look3 { yaw: -std::f32::consts::FRAC_PI_2, pitch: std::f32::consts::FRAC_PI_2 };

    /// Where a point of space appears (right, up, in its units), and how near the eye.
    fn project(&self, p: [f32; 3]) -> (Vec2, f32) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let right = Vec3::new(-sy, cy, 0.0);
        let up = Vec3::new(-sp * cy, -sp * sy, cp);
        let eye = Vec3::new(cp * cy, cp * sy, sp);
        let p = Vec3::from_array(p);
        (Vec2::new(p.dot(right), p.dot(up)), p.dot(eye))
    }
}

// ----- the layout ---------------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the chart (and the buttons for the three pictures): the window is too small.
    compact: bool,
    big: f32,
    text: f32,
    small: f32,
    /// The buttons for the three pictures; the picture's own two; play and new draws.
    modes: [Rect; 3],
    toggles: [Rect; 2],
    run: [Rect; 2],
    /// The newest draw (its values, its samples, its table): from the top-left corner.
    story: Rect,
    /// The rows of squares (sums of squares only), on the chart's x scale.
    rows: Rect,
    /// How many rows there is room for.
    row_count: usize,
    /// The pile's chart (its plot's rectangle).
    chart: Rect,
    /// The column at the right (under the chart on a phone): the point in space, the
    /// table, the handles of the degrees of freedom, what this draw adds up to.
    side: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32, mode: Mode) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let (w, h) = (view.x, view.y);
        let narrow = w < 700.0;
        let compact = h < if narrow { 560.0 } else { 520.0 } || w < 300.0;
        let (big, text, small) = if narrow { (12.5, 11.5, 10.5) } else { (14.0, 12.5, 11.0) };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let side = if narrow { 10.0 } else { 18.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 10.0 };
        let button_h = if narrow { 26.0 } else { 28.0 };
        let three = |row: Vec<Rect>| [0, 1, 2].map(|i| row.get(i).copied().unwrap_or(none));
        let two = |row: Vec<Rect>| [0, 1].map(|i| row.get(i).copied().unwrap_or(none));
        let mut lay = Layout {
            view,
            narrow,
            compact,
            big,
            text,
            small,
            modes: [none; 3],
            toggles: [none; 2],
            run: [none; 2],
            story: none,
            rows: none,
            row_count: 0,
            chart: none,
            side: none,
        };
        if compact {
            lay.narrow = true;
            lay.modes = three(plot::even_row(3, side, w - side, top, 24.0, 6.0));
            lay.chart = r(side + 34.0, top + 30.0 + 44.0, w - side - 30.0, h - 36.0);
            return lay;
        }
        if narrow {
            let x1 = w - side;
            lay.modes = three(plot::even_row(3, side, x1, top, button_h, 6.0));
            let second = top + button_h + 6.0;
            lay.toggles = two(plot::even_row(4, side, x1, second, button_h, 6.0)[..2].to_vec());
            lay.run = two(plot::even_row(4, side, x1, second, button_h, 6.0)[2..].to_vec());
            let y0 = second + button_h + 10.0;
            let story_h = match mode {
                Mode::Squares => 58.0,
                Mode::Ratio => 112.0,
                Mode::Counts => 78.0,
            };
            lay.story = r(side, y0, x1, y0 + story_h);
            let column_h = ((h - 560.0) * 0.5 + 110.0).clamp(104.0, 220.0);
            let chart_bottom = h - 8.0 - column_h - 36.0;
            let (cx0, cx1) = (side + 34.0, x1 - 32.0);
            let mut y = lay.story.1.y;
            if mode == Mode::Squares {
                lay.row_count = 2;
                lay.rows = r(cx0, y + 32.0, cx1, y + 32.0 + 2.0 * 14.0);
                y = lay.rows.1.y;
            }
            lay.chart = r(cx0, y + 46.0, cx1, chart_bottom);
            lay.side = r(side, chart_bottom + 36.0, x1, h - 8.0);
        } else {
            let column = (w * 0.29).clamp(240.0, 330.0);
            let x1 = w - side - column - 26.0;
            lay.modes = three(plot::even_row(3, side, side + 3.0 * 132.0 + 12.0, top, button_h, 6.0));
            let right = w - side;
            lay.run = two(plot::even_row(2, right - 200.0, right, top, button_h, 6.0));
            let mid = side + 3.0 * 132.0 + 30.0;
            lay.toggles = two(plot::even_row(2, mid, (mid + 260.0).min(right - 214.0), top, button_h, 6.0));
            let y0 = top + button_h + 14.0;
            let story_h = match mode {
                Mode::Squares => 74.0,
                Mode::Ratio => 128.0,
                Mode::Counts => 96.0,
            };
            lay.story = r(side, y0, x1, y0 + story_h);
            let (cx0, cx1) = (side + 44.0, x1 - 36.0);
            let mut y = lay.story.1.y;
            if mode == Mode::Squares {
                lay.row_count = if h > 760.0 { 4 } else { 3 };
                lay.rows = r(cx0, y + 30.0, cx1, y + 30.0 + lay.row_count as f32 * 14.0);
                y = lay.rows.1.y;
            }
            lay.chart = r(cx0, y + 56.0, cx1, h - 46.0);
            lay.side = r(w - side - column, y0, right, h - 14.0);
        }
        lay
    }
}

// ----- the scene ---------------------------------------------------------------------------------

// The chart's numbers, in the order the glide keeps them.
const X_HI: usize = 0;
const Y_HI: usize = 1;
/// The curve's parameters: ν (or d₁) and d₂.
const P1: usize = 2;
const P2: usize = 3;
/// 1 where the curve is the truth (green), 0 where it is only assumed (purple).
const TRUE: usize = 4;
/// How much of the first comparison curve is seen (the wrong chi-square; the limit of F;
/// a table's statistic exactly).
const WRONG_ON: usize = 5;
/// How much of the second is seen (the bell; the t squared).
const BELL_ON: usize = 6;
/// How much of the limits for σ² (or the 5 % point) is seen.
const LIMITS_ON: usize = 7;
const LOOK_LEN: usize = 8;

/// Bins of the pile.
const BINS: usize = 40;
/// The pile's bars are heights of a density once it has this many draws; before, they
/// count against this many.
const HOLD: f64 = 40.0;

pub struct ChiSqF {
    setup: Setup,
    seed: u64,
    pile: Pile,
    shower: Shower,
    /// The pile's bars as drawn, gliding.
    bars: Bars,
    /// The chart's numbers as drawn (see `X_HI` and on), gliding.
    look: Glide,
    /// The newest draw's numbers as drawn (see `story_goal`), gliding from one draw to
    /// the next: its values, its first sample or its counts; and its second sample (each
    /// put in place at once where their number changes, the other still gliding); and the
    /// goal, kept for the draw it was worked out for.
    story: [Glide; 2],
    story_goal: (Option<(Key, usize, Setup)>, Vec<f32>),
    /// The newest draw's statistic, and its samples' means and variances (see
    /// `stat_goal`), as drawn: they glide even where the draw's numbers, changing in
    /// number, are put in place at once.
    stat: Glide,
    /// The exact distribution of a table's statistic in the pile's bins, as drawn, gliding
    /// from one number of throws to the next.
    outline: Glide,
    /// What the chart's numbers are going to, and the setup they were worked out for.
    goal: (Option<Setup>, Vec<f32>),
    labels: Labels,
    axes: [Axis; 2],
    rails: [Axis; 2],
    /// The point in space: how it is looked at (as drawn, and where that is going), and
    /// where a drag turning it was in the last frame.
    look3: Look3,
    look3_goal: Look3,
    turning: Option<Vec2>,
    coverage: Coverage,
    series: Series,
    small: [Axis; 2],
    /// The exact distributions of the two statistics of a table, and for how many throws.
    exact: Option<(usize, [Exact; 2])>,
    /// Gaps worked out once for each setting: the chi-square's from the bell (by ν),
    /// the F's from its limit (by d₁ and d₂).
    gaps: Vec<((usize, usize), f64)>,
    /// The window last drawn in, and the picture: a new one is drawn at once, without gliding.
    canvas: Option<(Vec2, Mode)>,
    moving: bool,
    dragging: bool,
}

impl ChiSqF {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> ChiSqF {
        let mut s = ChiSqF {
            setup: BASE,
            seed: RUN_SEED,
            pile: Pile::default(),
            shower: Shower::new(),
            bars: Bars::default(),
            look: Glide::default(),
            story: [Glide::default(), Glide::default()],
            story_goal: (None, Vec::new()),
            stat: Glide::default(),
            outline: Glide::default(),
            goal: (None, Vec::new()),
            labels: Labels::default(),
            axes: [Axis::default(), Axis::default()],
            rails: [Axis::default(), Axis::default()],
            look3: Look3::OBLIQUE,
            look3_goal: Look3::OBLIQUE,
            turning: None,
            coverage: Coverage::new(),
            series: Series::default(),
            small: [Axis::default(), Axis::default()],
            exact: None,
            gaps: Vec::new(),
            canvas: None,
            moving: false,
            dragging: false,
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`, its pile from the start.
    fn set_up(&mut self, k: usize) {
        let Some(t) = TRIALS.get(k) else { return };
        self.setup = t.setup;
        self.seed = RUN_SEED;
        self.pile = Pile::default();
        self.look3_goal = if t.setup.n >= 3 { Look3::OBLIQUE } else { Look3::ABOVE };
        self.refresh();
    }

    /// Bring what depends on the settings up to date with them: a pile of new draws
    /// where they are made differently, the exact distributions of a table's statistics.
    fn refresh(&mut self) {
        self.setup = self.setup.kept();
        let key = self.setup.key(self.seed);
        if !self.pile.key.is_some_and(|k| k.same(&key)) {
            self.pile = Pile { key: Some(key), ..Pile::default() };
            self.shower.restart();
        }
        if self.setup.mode == Mode::Counts && self.exact.as_ref().is_none_or(|e| e.0 != self.setup.throws) {
            self.exact = Some((self.setup.throws, counts_exact(self.setup.throws)));
        }
        if self.setup.mode == Mode::Squares {
            self.look3_goal = match self.setup.n {
                3 if self.look3_goal == Look3::ABOVE => Look3::OBLIQUE,
                1 | 2 => Look3::ABOVE,
                _ => self.look3_goal,
            };
        }
    }

    /// The exact distribution of the statistic of a table shown.
    fn exact(&self) -> Option<&Exact> {
        self.exact.as_ref().filter(|e| e.0 == self.setup.throws).map(|e| &e.1[self.setup.g as usize])
    }

    /// A gap, from the store or worked out now.
    fn gap(&mut self, d: (usize, usize)) -> f64 {
        if let Some(g) = self.gaps.iter().find(|g| g.0 == d) {
            return g.1;
        }
        let g = if d.1 == 0 { bell_gap(d.0 as f64) } else { limit_gap(d.0 as f64, d.1 as f64) };
        if self.gaps.len() > 400 {
            self.gaps.clear();
        }
        self.gaps.push((d, g));
        g
    }

    /// How many draws have landed (the one landing now in part), as far as they are made.
    fn landing(&self) -> f64 {
        self.shower.landing().min(self.pile.len() as f64)
    }

    /// The pile to its end at once (the tests of this file).
    #[cfg(test)]
    fn finish(&mut self) {
        self.refresh();
        self.shower.finish();
        self.pile.make(PILE, None);
    }

    /// Whether the table of coverage is on the screen (and so worked out).
    fn table_shown(&self) -> bool {
        self.setup.mode == Mode::Squares && (self.setup.shape != Shape::Bell || self.setup.limits)
            || self.setup.mode == Mode::Ratio && self.setup.shape != Shape::Bell
    }

    /// Whether a small chart of a series is on the screen (and so worked out): the gap
    /// from the bell where the point in space is not drawn, the exact shares for counts.
    fn series_shown(&self) -> bool {
        match self.setup.mode {
            Mode::Squares => self.setup.n > 3 && !self.table_shown(),
            Mode::Counts => true,
            Mode::Ratio => false,
        }
    }

    /// The range of the chart and the histogram's bins (from 0, `BINS` of them).
    fn x_goal(&self) -> f64 {
        let s = &self.setup;
        match s.mode {
            Mode::Squares => {
                let df = s.df() as f64;
                if df == 0.0 {
                    4.0
                } else {
                    ladder(df + 4.6 * (2.0 * df).sqrt() + 2.5)
                }
            }
            Mode::Ratio => {
                let f = f_law(s.d1 as f64, s.d2 as f64);
                ladder((1.12 * Law::upper_quantile(&f, 0.03)).clamp(3.0, 12.0))
            }
            Mode::Counts => 14.0,
        }
    }

    /// What the chart's numbers are going to: worked out again only when the setup changes.
    fn goal(&mut self) -> Vec<f32> {
        if self.goal.0 == Some(self.setup) && self.goal.1.len() == LOOK_LEN {
            return self.goal.1.clone();
        }
        let s = self.setup;
        let x_hi = self.x_goal();
        let width = x_hi / BINS as f64;
        // the height: the curve's highest away from 0, or its first bin's average where
        // it runs up to infinity there, a little above the taller
        let law = s.law();
        let mut tall = 0.0f64;
        if let Some(law) = law {
            for i in 0..=160 {
                let x = x_hi * (0.015 + 0.985 * i as f64 / 160.0);
                tall = tall.max(Law::density(&law, x));
            }
            tall = tall.max(Law::cdf(&law, width) / width);
        }
        // and the comparison curves shown
        let others: Vec<AnyLaw> = match s.mode {
            Mode::Squares if s.df() == 0 => Vec::new(),
            Mode::Squares => {
                let mut v = Vec::new();
                if s.from_mean && s.shape == Shape::Bell {
                    v.push(chi2(s.n as f64));
                }
                if s.bell {
                    v.push(bell_like(s.df() as f64));
                }
                v
            }
            Mode::Ratio => vec![chi2_over(s.d1 as f64)],
            Mode::Counts => Vec::new(),
        };
        for other in others {
            for i in 0..=80 {
                tall = tall.max(Law::density(&other, x_hi * (0.015 + 0.985 * i as f64 / 80.0)));
            }
        }
        if s.mode == Mode::Counts {
            if let Some(e) = self.exact() {
                tall = tall.max(e.binned(width, BINS).iter().copied().fold(0.0, f64::max));
            }
        }
        if s.mode == Mode::Squares && s.df() == 0 {
            // (every sum is 0: one bar, a whole draw's worth)
            tall = 1.0 / width;
        }
        let mut g = vec![0.0f32; LOOK_LEN];
        g[X_HI] = x_hi as f32;
        g[Y_HI] = ladder((1.15 * tall).max(1e-3)) as f32;
        let (p1, p2) = match s.mode {
            Mode::Squares => (s.df().max(1) as f32, 0.0),
            Mode::Ratio => (s.d1 as f32, s.d2 as f32),
            Mode::Counts => (2.0, s.throws as f32),
        };
        g[P1] = p1;
        g[P2] = p2;
        g[TRUE] = match s.mode {
            Mode::Counts => 0.0,
            _ if s.shape != Shape::Bell => 0.0,
            _ => 1.0,
        };
        g[WRONG_ON] = match s.mode {
            Mode::Squares => (s.from_mean && s.df() > 0 && s.shape == Shape::Bell) as u8 as f32,
            Mode::Ratio | Mode::Counts => 1.0,
        };
        g[BELL_ON] = match s.mode {
            Mode::Squares => (s.bell && s.df() > 0) as u8 as f32,
            Mode::Ratio => (s.d1 == 1) as u8 as f32,
            Mode::Counts => 0.0,
        };
        g[LIMITS_ON] = match s.mode {
            Mode::Squares => s.limits as u8 as f32,
            Mode::Ratio => (s.shape != Shape::Bell) as u8 as f32,
            Mode::Counts => 1.0,
        };
        self.goal = (Some(s), g.clone());
        g
    }

    /// The histogram of the draws landed so far (the one landing now in part), as heights
    /// of a density over `BINS` bins from 0 to `x_hi`; and how many lie beyond the chart.
    fn histogram(&self, x_hi: f64) -> (Vec<f64>, usize) {
        let landing = self.landing();
        let whole = landing.floor() as usize;
        let width = x_hi / BINS as f64;
        let mut counts = vec![0.0f64; BINS];
        let mut beyond = 0;
        let mut add = |v: f64, weight: f64| {
            let i = (v / width).floor();
            if i >= 0.0 && (i as usize) < BINS {
                counts[i as usize] += weight;
            } else if v.is_finite() && weight >= 1.0 {
                beyond += 1;
            }
        };
        for i in 0..whole {
            add(self.pile.value(i, &self.setup), 1.0);
        }
        if whole < self.pile.len() {
            add(self.pile.value(whole, &self.setup), landing - whole as f64);
        }
        // (until there are some tens of draws the bars count against that many, so that
        // they grow from nothing rather than leap about; the scale of counts says the same)
        let total = landing.max(HOLD);
        (counts.iter().map(|c| c / (total * width)).collect(), beyond)
    }

    /// The landed draws' statistics (whole ones only).
    fn landed(&self) -> Vec<f64> {
        self.pile.values(self.landing().floor() as usize, &self.setup)
    }

    /// The newest draw shown as a row (or as samples, or a table), if any.
    fn newest(&self) -> Option<usize> {
        self.shower.rows(1).first().copied().filter(|&i| i < self.pile.len())
    }
}

impl Scene for ChiSqF {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.moving
            || self.shower.busy()
            || self.dragging
            || self.table_shown() && !self.coverage.done()
            || self.series_shown() && !self.series.done(self.setup.mode)
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("green dots: drag to change the degrees of freedom    the point in space: drag to turn it    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"Square some standard normal numbers and add them up: the total follows the chi-square distribution, with as many degrees of freedom $\nu$ as numbers squared. It is the squared length of a point whose coordinates are those numbers.",
        );
        ui::equation(ui, r"\chi^2_\nu = Z_1^2 + Z_2^2 + \cdots + Z_\nu^2");
        ui::note(
            ui,
            r"Measure $n$ values from their own mean $\bar x$ instead of the true mean and one degree of freedom is lost, because those distances must add up to 0. In general a standard normal point's shadow in a flat space of $d$ dimensions through the centre has a squared length that is chi-square with $d$, and its shadows in perpendicular spaces are independent: that one fact gives the $n - 1$ of a sample's variance, the cells less one of a set of counts (nearly, for large counts), and the parts between and within groups of an analysis of variance.",
        );
        ui::note(
            ui,
            "The ratio of two independent such sums, each over its degrees of freedom, is the $F$ distribution: two estimates of one variance, compared.",
        );
        ui::equation(ui, r"F = \frac{\chi^2_{d_1} / d_1}{\chi^2_{d_2} / d_2}");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The picture");
        let mut mode = MODES.iter().position(|m| *m == self.setup.mode).unwrap_or(0);
        if ui::choice(ui, &MODES.map(Mode::name), &mut mode) {
            self.setup.mode = MODES[mode.min(2)];
        }
        let s = &mut self.setup;
        match s.mode {
            Mode::Squares => {
                ui::slider_int(ui, "values $n$", &mut s.n, 1..=MOST_N);
                let mut from = s.from_mean as usize;
                if ui::choice(ui, &[r"from the true mean $\mu$", r"from their own mean $\bar x$"], &mut from) {
                    s.from_mean = from == 1;
                }
                ui::note(
                    ui,
                    r"Each value's distance from the true mean $\mu = 0$, or from the mean $\bar x$ of the $n$ values, squared; the squares are added. (Every value here has $\sigma = 1$: for any other bell, divide each distance by $\sigma$.)",
                );
                checkbox(ui, &mut s.limits, r"the 95 % limits for $\sigma^2$");
                checkbox(ui, &mut s.bell, "a bell of the same mean and variance");
            }
            Mode::Ratio => {
                ui::slider_int_log(ui, "degrees above $d_1$", &mut s.d1, 1..=MOST_D1);
                ui::slider_int_log(ui, "degrees below $d_2$", &mut s.d2, 1..=MOST_D2);
                ui::note(
                    ui,
                    r"Two samples of $d_1 + 1$ and $d_2 + 1$ values from one bell; the ratio of their variances. Turned over (the two samples swapped), the same ratios, inverted, follow $F$ with $d_2$ and $d_1$.",
                );
                if ui.button("turn it over: swap the two").clicked() {
                    (s.d1, s.d2) = (s.d2.min(MOST_D1), s.d1);
                }
            }
            Mode::Counts => {
                ui::slider_int_log(ui, "throws $n$", &mut s.throws, 1..=MOST_THROWS);
                let mut g = s.g as usize;
                if ui::choice(ui, &[r"Pearson's $X^2$", r"likelihood ratio $G$"], &mut g) {
                    s.g = g == 1;
                }
                ui::note(
                    ui,
                    r"A die whose three faces come up with chances $\tfrac12, \tfrac13, \tfrac16$, thrown $n$ times; the counts against the $n/2, n/3, n/6$ expected.",
                );
            }
        }
        if s.mode != Mode::Counts {
            let mut shape = s.shape.index();
            if ui::choice(ui, &SHAPES.map(Shape::short), &mut shape) {
                s.shape = SHAPES[shape.min(3)];
            }
            ui::note(
                ui,
                r"The values' shape: a bell, or for comparison a flat one, a two-sided exponential or a $t$ with 5 degrees of freedom, each with mean 0 and variance 1.",
            );
        }
        ui.horizontal(|ui| {
            let word = if self.shower.busy() {
                "pause"
            } else if self.shower.ended() {
                "again"
            } else {
                "play"
            };
            if ui.button(word).clicked() {
                if self.shower.busy() {
                    self.shower.playing = false;
                } else if self.shower.ended() {
                    self.shower.restart();
                } else {
                    self.shower.playing = true;
                }
            }
            if ui.button("new draws").clicked() {
                self.seed = self.seed.wrapping_add(1);
            }
        });
        self.refresh();

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, "green: the exact distribution of the statistic (for values from a bell), and the true mean $\\mu$ and variance $\\sigma^2 = 1$; green dots can be dragged"),
                (DATA, "cyan: the values drawn, and the pile of their statistics, draw by draw"),
                (ESTIMATE, r"yellow: what is worked out from one draw: its mean $\bar x$, its variance $s^2$, its sum or ratio"),
                (OTHER, r"orange: a curve to compare with (the chi-square with $n$ where $n - 1$ is right, a bell, the limit of $F$), and the piece the mean takes, $n(\bar x - \mu)^2$"),
                (ASSUMED, "purple: what is assumed but not exact: the chi-square used for a table of counts or for data that are not from a bell, and its 95 % limits"),
                (ALARM, "pink: the draws beyond those limits"),
            ],
        );

        ui::section(ui, "Words");
        ui::term(
            ui,
            "Chi-square distribution:",
            r"the distribution of $Z_1^2 + \cdots + Z_\nu^2$ for independent standard normal $Z$'s. Mean $\nu$, variance $2\nu$. It is the gamma with shape $\nu/2$ and rate $1/2$ (scale 2). Two independent ones add to one with the degrees of freedom added.",
        );
        ui::term(
            ui,
            "Degrees of freedom:",
            r"how many independent standard normal numbers a sum of squares is worth: the dimension of the space its point can move in.",
        );
        ui::term(ui, "Sample variance:", r"$s^2 = \sum (x_i - \bar x)^2 / (n - 1)$. For a bell, $(n - 1)s^2/\sigma^2$ is chi-square with $n - 1$.");
        ui::term(
            ui,
            "95 % limits for a variance:",
            r"from $(n - 1)s^2/q_{97.5}$ to $(n - 1)s^2/q_{2.5}$, the $q$'s the chi-square's points with 2.5 % beyond them. They hold $\sigma^2$ exactly when $(n - 1)s^2/\sigma^2$ falls between the $q$'s: 95 % of the time, for a bell.",
        );
        ui::term(ui, "$F$ distribution:", r"the ratio of two independent chi-squares, each divided by its degrees of freedom; $d_1$ above, $d_2$ below.");
        ui::term(ui, "Projection:", r"the point of a plane (or of any flat subspace) nearest a given point: the foot of the perpendicular.");
        ui::term(ui, "Skewness:", "the third standardised moment: 0 for a symmetric distribution, positive for one with a long tail to the right.");
        ui::term(ui, "Cumulative curve:", r"$P(X \le x)$ against $x$. The largest gap between two such curves says how far apart two distributions are.");
        ui::term(
            ui,
            "Test of two equal variances:",
            r"rejects that two samples come from bells of one variance when their $F$ is beyond the $F$ distribution's 2.5 % points on either side. A false alarm is a rejection when they do.",
        );
        ui::term(
            ui,
            "Excess kurtosis $\\kappa$:",
            r"$E[(X - \mu)^4]/\sigma^4 - 3$: 0 for a bell, below for flat shapes, above for heavy tails. The spread of $s^2$ grows with it.",
        );
        ui::term(ui, "Pearson's $X^2$:", r"$\sum (O - E)^2/E$ over the cells of a table of counts.");
        ui::term(ui, "Likelihood ratio $G$:", r"twice the log-likelihood of the best-fitting chances less that of the chances assumed: $2 \sum O \ln(O/E)$.");

        ui::section(ui, "Numbers");
        self.readouts(ui);

        ui::see_also(
            ui,
            &[
                ("gamma", "the gamma: the chi-square is one, with rate ½"),
                ("normal", "the bell the squares are taken of"),
                ("studentt", r"Student's $t$: a normal over the root of a chi-square"),
                ("chisquare", "the test of counts, and its degrees of freedom"),
                ("anova", r"the $F$ ratio between and within groups"),
                ("likelihood", "likelihood ratios, and Wilks's theorem"),
                ("highdim", "lengths in many dimensions"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset, self.setup.mode);
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0;
        let was_dragging = self.dragging;
        self.dragging = false;
        if !tiny {
            self.buttons(f, &lay);
        }
        self.refresh();
        let snap = self.canvas != Some((lay.view, self.setup.mode));
        // the work of this frame: draws, the table
        self.shower.advance(f.dt);
        let budget = Budget::new(0.004);
        self.pile.make(self.shower.made(), Some(&budget));
        if self.table_shown() && !self.coverage.done() && !budget.spent() {
            let rest = Budget::new(0.003);
            self.coverage.work(Some(&rest));
        }
        if self.series_shown() && !self.series.done(self.setup.mode) && !budget.spent() {
            let rest = Budget::new(0.003);
            self.series.work(self.setup.mode, Some(&rest));
        }
        if tiny {
            return;
        }
        if snap {
            self.canvas = Some((lay.view, self.setup.mode));
        }
        self.follow(f.real_dt, snap);
        self.draw_chart(f, &lay);
        if !lay.compact {
            match self.setup.mode {
                Mode::Squares => {
                    self.draw_values(f, &lay);
                    self.draw_rows(f, &lay);
                }
                Mode::Ratio => self.draw_samples(f, &lay),
                Mode::Counts => self.draw_table_of_counts(f, &lay),
            }
            self.draw_side(f, &lay);
        }
        self.dragging |= was_dragging && f.handles.dragging();
        self.moving |= self.labels.gliding();
    }
}

// ----- the frame: buttons, glides ------------------------------------------------------------------

impl ChiSqF {
    /// The buttons over the picture.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        let s = &mut self.setup;
        for (k, mode) in MODES.into_iter().enumerate() {
            if plot::button(f, lay.modes[k], mode.name(), size, s.mode == mode) && s.mode != mode {
                s.mode = mode;
            }
        }
        if lay.compact {
            return;
        }
        let names: [&str; 2] = match s.mode {
            Mode::Squares => [r"from $\mu$", r"from $\bar x$"],
            Mode::Ratio => ["turn over", ""],
            Mode::Counts => [r"Pearson's $X^2$", r"ratio $G$"],
        };
        for (k, name) in names.into_iter().enumerate() {
            if name.is_empty() {
                continue;
            }
            let on = match s.mode {
                Mode::Squares => s.from_mean == (k == 1),
                Mode::Ratio => false,
                Mode::Counts => s.g == (k == 1),
            };
            if plot::button(f, lay.toggles[k], name, size, on) {
                match s.mode {
                    Mode::Squares => s.from_mean = k == 1,
                    Mode::Ratio => (s.d1, s.d2) = (s.d2.min(MOST_D1), s.d1),
                    Mode::Counts => s.g = k == 1,
                }
            }
        }
        let word = if self.shower.busy() {
            "❚❚ pause"
        } else if self.shower.ended() {
            "▶ again"
        } else {
            "▶ play"
        };
        if plot::button(f, lay.run[0], word, size, false) {
            if self.shower.busy() {
                self.shower.playing = false;
            } else if self.shower.ended() {
                self.shower.restart();
            } else {
                self.shower.playing = true;
            }
        }
        if plot::button(f, lay.run[1], "new draws", size, false) {
            self.seed = self.seed.wrapping_add(1);
        }
    }

    /// The chart's numbers and the bars a step nearer to where they are going (at once
    /// in a new window or picture).
    fn follow(&mut self, dt: f32, snap: bool) {
        let goal = self.goal();
        if snap {
            self.look.snap(&goal);
        }
        let mut moving = self.look.follow(&goal, dt, false);
        let x_hi = goal[X_HI] as f64;
        let (heights, _) = self.histogram(x_hi);
        if snap {
            self.bars.snap(0, &heights);
        } else {
            moving |= self.bars.follow(0, &heights, dt);
        }
        // the newest draw
        let key = self.pile.key.zip(self.newest()).map(|(k, i)| (k, i, self.setup));
        if key != self.story_goal.0 {
            self.story_goal = (key, self.story_goal());
        }
        let g = &self.story_goal.1;
        let (d1, d2) = (self.setup.d1, self.setup.d2);
        let parts: [Vec<f32>; 2] = match g.split_last() {
            Some((_, body)) if self.setup.mode == Mode::Ratio && body.len() == d1 + d2 + 2 => [body[..d1 + 1].to_vec(), body[d1 + 1..].to_vec()],
            Some((_, body)) => [body.to_vec(), Vec::new()],
            None => [Vec::new(), Vec::new()],
        };
        for (glide, part) in self.story.iter_mut().zip(&parts) {
            let keep = !snap && glide.shown.len() == part.len();
            moving |= glide.follow(part, dt, keep);
        }
        if !self.story_goal.1.is_empty() {
            let stat = self.stat_goal();
            moving |= self.stat.follow(&stat, dt, !snap);
        }
        // the exact distribution of a table's statistic
        if self.setup.mode == Mode::Counts {
            let width = x_hi / BINS as f64;
            let heights: Vec<f32> = self.exact().map(|e| e.binned(width, BINS)).unwrap_or_else(|| vec![0.0; BINS]).iter().map(|h| *h as f32).collect();
            moving |= self.outline.follow(&heights, dt, !snap);
        }
        // the point in space turns to where it is going
        let k = 1.0 - (-dt.max(0.0) / 0.12).exp();
        let (a, b) = (self.look3, self.look3_goal);
        let next = Look3 { yaw: a.yaw + (b.yaw - a.yaw) * k, pitch: a.pitch + (b.pitch - a.pitch) * k };
        if snap || ((next.yaw - b.yaw).abs() < 1e-4 && (next.pitch - b.pitch).abs() < 1e-4) {
            self.look3 = b;
        } else {
            self.look3 = next;
            moving = true;
        }
        self.moving = moving;
    }
}

// ----- kinds of line and dot ------------------------------------------------------------------------

/// The comparison curves (each a line of a fixed number of points, unseen when off).
const OVERLAY: u8 = OWN;
const OVERLAY_B: u8 = OWN + 1;
/// The chart's labels' leaders.
const LEADERS: u8 = OWN + 2;
/// The scale of counts beside the pile (its ticks come and go as it grows).
const COUNTS: u8 = OWN + 3;
/// The newest draw: its values' strip, its samples (their number changes with n).
const STORY: u8 = OWN + 4;
/// The picture of the point in space.
const SPACE: u8 = OWN + 5;
/// The rails of the degrees of freedom and of the throws.
const RAILS: u8 = OWN + 6;
/// The limits for σ² (or the 5 % point) and the tails' marks.
const LIMIT: u8 = OWN + 7;
/// The small chart's two series (they grow as they are worked out).
const SERIES: u8 = OWN + 8;
const SERIES_B: u8 = OWN + 9;

/// Dots: the newest draw's values; the cloud of points in space (it grows); the point
/// of the newest draw; the t squared along the F curve.
const DOT_VALUES: u8 = 0;
const DOT_CLOUD: u8 = 1;
const DOT_POINT: u8 = 2;
const DOT_T2: u8 = 3;
/// How many dots mark the t squared along the curve.
const T2_DOTS: usize = 48;

/// Every kind of line and dot this scene draws, asked for in the same order at the start
/// of every frame (see `plot::hold`).
fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, OVERLAY, OVERLAY_B, LEADERS, COUNTS, STORY, SPACE, RAILS, LIMIT, SERIES, SERIES_B],
        &[MARKS, SPACE],
        &[DOT_VALUES, DOT_CLOUD, DOT_POINT, DOT_T2],
    );
}

/// A line in the batch of `kind`, drawn in every frame so that the batch keeps its
/// count: unseen when `seen` is false, but in its place (so that it does not jump there
/// when it comes into sight), or at the corner of the view where it has none.
fn mark(f: &mut Frame, kind: u8, a: Vec2, b: Vec2, width: f32, color: Color, seen: bool) {
    if a.is_finite() && b.is_finite() {
        plot::line_of(f, kind, a, b, width, if seen { color } else { Color::CLEAR });
    } else {
        plot::line_of(f, kind, Vec2::ZERO, Vec2::ZERO, width, Color::CLEAR);
    }
}

/// A small filled disc on the screen, over the charts (triangles: for what comes and goes
/// many at a time, which `eidos motion` does not follow).
fn blob(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    if !(at.is_finite() && radius > 0.0) {
        return;
    }
    let c = f.hud_at(2, at);
    let rim: Vec<Vec3> = (0..10).map(|k| f.hud_at(2, at + Vec2::from_angle(k as f32 * TAU / 10.0) * radius)).collect();
    for k in 0..10 {
        f.dl.tris_alpha.tri(c, rim[k], rim[(k + 1) % 10], color);
    }
}

/// A height for value `i` of a strip, from 0 to 1, the same for every draw.
fn jitter(i: usize) -> f32 {
    let mut x = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// The colour of the pile's curve: green where it is the truth, purple where it is only
/// assumed, between while that changes.
fn curve_color(truth: f32) -> Color {
    ASSUMED.mix(TRUTH, truth.clamp(0.0, 1.0))
}

/// A share as a percentage, to a tenth of a per cent.
fn percent(share: f64) -> String {
    if !share.is_finite() {
        return "?".to_string();
    }
    format!("{} %", num(100.0 * share, 1))
}

// ----- the chart of the pile ------------------------------------------------------------------------

impl ChiSqF {
    fn chart_plot(&self, lay: &Layout) -> Plot {
        let x_hi = self.look.get(X_HI).max(1e-3) as f64;
        let y_hi = self.look.get(Y_HI).max(1e-6) as f64;
        Plot::new(lay.chart, [0.0, x_hi], [0.0, y_hi])
    }

    /// The pile's curve (as it glides), where there is one.
    fn shown_law(&self) -> Option<AnyLaw> {
        let (p1, p2) = (self.look.get(P1) as f64, self.look.get(P2) as f64);
        match self.setup.mode {
            Mode::Squares => (self.setup.df() > 0).then(|| chi2(p1.max(0.05))),
            Mode::Ratio => Some(f_law(p1.max(0.05), p2.max(0.05))),
            Mode::Counts => Some(chi2(2.0)),
        }
    }

    /// The limits marked on the chart, where there are any: the two points with 2.5 %
    /// beyond them (sums of squares, ratios), or the one with 5 % (counts, the lower
    /// at 0).
    fn limits(&self) -> Option<(f64, f64)> {
        let s = &self.setup;
        match s.mode {
            Mode::Squares if s.limits && s.df() > 0 => {
                let law = chi2(s.df() as f64);
                Some((Law::quantile(&law, 0.025), Law::upper_quantile(&law, 0.025)))
            }
            Mode::Ratio if s.shape != Shape::Bell => {
                let law = f_law(s.d1 as f64, s.d2 as f64);
                Some((Law::quantile(&law, 0.025), Law::upper_quantile(&law, 0.025)))
            }
            Mode::Counts => Some((0.0, Law::upper_quantile(&chi2(2.0), 0.05))),
            _ => None,
        }
    }

    /// What the chart shows, in a line above it.
    fn chart_title(&self, narrow: bool) -> String {
        let s = &self.setup;
        let df = s.df();
        match s.mode {
            Mode::Squares if df == 0 => "one value from its own mean: always 0".to_string(),
            Mode::Squares if narrow => format!("the sums, and the chi-square with {df}"),
            Mode::Squares if s.from_mean => {
                format!("the sums of squared distances from $\\bar x$, and the chi-square curve with {df} degree{} of freedom", if df == 1 { "" } else { "s" })
            }
            Mode::Squares => format!(
                "the sums of {} squared value{}, and the chi-square curve with {df} degree{} of freedom",
                s.n,
                if s.n == 1 { "" } else { "s" },
                if df == 1 { "" } else { "s" }
            ),
            Mode::Ratio if narrow => format!("the ratios, and $F({}, {})$", s.d1, s.d2),
            Mode::Ratio => format!("the ratios $s_1^2/s_2^2$, and the $F$ curve with {} and {} degrees of freedom", s.d1, s.d2),
            Mode::Counts => {
                let what = if s.g { "$G$" } else { "$X^2$" };
                if narrow {
                    format!("{what} of {} throws, and the chi-square with 2", s.throws)
                } else {
                    format!("{what} of tables of {} throws, and the chi-square curve with 2 degrees of freedom", s.throws)
                }
            }
        }
    }

    fn draw_chart(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.chart_plot(lay);
        if p.tiny() {
            return;
        }
        let s = self.setup;
        let size = lay.small;
        p.backing(f, if lay.narrow { 34.0 } else { 44.0 }, 34.0, 50.0, 40.0);
        p.title(f, &self.chart_title(lay.narrow), lay.text);
        let goal = self.goal();
        let x_name = match s.mode {
            Mode::Squares => "sum of squares",
            Mode::Ratio => "$F$",
            Mode::Counts if s.g => "$G$",
            Mode::Counts => "$X^2$",
        };
        self.axes[0].x(f, &p, [0.0, goal[X_HI] as f64], x_name, size);
        self.axes[1].y(f, &p, [0.0, goal[Y_HI] as f64], "density", size);

        // the pile
        let width = goal[X_HI] as f64 / BINS as f64;
        let limits = self.limits();
        let lit = self.look.get(LIMITS_ON);
        let bar_gap = if p.width() * (width / p.x[1]) as f32 >= 6.0 { 1.0 } else { 0.0 };
        for (i, h) in self.bars.heights().iter().enumerate() {
            let (a, b) = (i as f64 * width, (i + 1) as f64 * width);
            let mid = 0.5 * (a + b);
            let out = limits.is_some_and(|(lo, hi)| mid < lo || mid > hi) && lit > 0.5;
            p.bar(f, a, b, 0.0, *h, bar_gap, if out { ALARM.a(0.55) } else { DATA.a(0.42) });
        }
        // (the scale of counts by the bins' width as the chart's range glides, so that
        // its ticks glide with it to a new range rather than jump there)
        let landing = self.landing();
        p.count_scale(f, COUNTS, 1.0 / (landing.max(HOLD) * p.x[1] / BINS as f64), size);

        // the curves
        let truth = self.look.get(TRUE);
        let color = curve_color(truth);
        let law = self.shown_law();
        // (not at 0 itself: there the chi-square's density jumps from 0 to ½ as ν comes
        // down to 2 and on to infinity below, where just beside 0 it does not)
        let pdf = |x: f64| law.map_or(f64::NAN, |l| Law::density(&l, x.max(p.x[1] * 1e-7)));
        if let (Some((lo, hi)), true) = (limits, lit > 0.01) {
            let tail = ALARM.a(0.28 * lit);
            p.area(f, 0.0, lo, 0.0, 60, tail, pdf);
            p.area(f, hi, p.x[1], 0.0, 120, tail, pdf);
        }
        p.density(f, CURVES, pdf, None, 2.2, if law.is_some() { color } else { Color::CLEAR }, Color::CLEAR);
        let (p1, p2) = (self.look.get(P1) as f64, self.look.get(P2) as f64);
        let wrong_on = self.look.get(WRONG_ON);
        let bell_on = self.look.get(BELL_ON);
        let xs = |n: usize| (0..=n).map(move |i| p.x[1] * i as f64 / n as f64);
        // the first comparison: the wrong chi-square, the limit of F, the exact distribution of a table's statistic
        let first: Vec<(f64, f64)> = match s.mode {
            Mode::Squares => {
                // (ν + 1 as the curve glides: n, measured from the mean)
                let wrong = chi2(p1.max(0.0) + 1.0);
                xs(360).map(|x| (x, Law::density(&wrong, x.max(p.x[1] * 1e-7)))).collect()
            }
            Mode::Ratio => {
                let limit = chi2_over(p1.max(0.05));
                xs(360).map(|x| (x, Law::density(&limit, x.max(p.x[1] * 1e-7)))).collect()
            }
            Mode::Counts => {
                let mut pts = vec![(0.0, 0.0)];
                for (i, h) in self.outline.shown.iter().enumerate() {
                    pts.push((i as f64 * width, *h as f64));
                    pts.push(((i + 1) as f64 * width, *h as f64));
                }
                pts
            }
        };
        let first_color = match s.mode {
            Mode::Counts => TRUTH,
            _ => OTHER,
        };
        p.path_even(f, OVERLAY, first, 320, if s.mode == Mode::Counts { 1.6 } else { 1.8 }, first_color.a(0.9 * wrong_on));
        // the second: the bell of the same mean and variance
        let bell = bell_like(p1.max(0.05));
        let second: Vec<(f64, f64)> = xs(360).map(|x| (x, Law::density(&bell, x))).collect();
        let bell_seen = if s.mode == Mode::Squares { bell_on } else { 0.0 };
        p.path_even(f, OVERLAY_B, second, 320, 1.6, OTHER.a(0.9 * bell_seen));
        // the t squared, as dots along the F curve (one degree above)
        let t2_on = if s.mode == Mode::Ratio && s.d1 == 1 { bell_on } else { 0.0 };
        let dots: Vec<(f64, f64)> = (0..T2_DOTS)
            .map(|i| {
                let x = p.x[1] * (i as f64 + 0.5) / T2_DOTS as f64;
                (x, t_squared_density(p2.max(0.05), x))
            })
            .collect();
        p.dots(f, DOT_T2, &dots, 4.5, pal::WHITE.a(0.85 * t2_on));

        // marks: the limits, the mean, the newest draw's value, the spread
        let bottom = p.rect.1.y;
        // (the limits' marks stand where the curve as drawn has them whether they are
        // shown or not, so that they glide with it and fade in where they are)
        let marked: [f64; 2] = match (s.mode, law) {
            (Mode::Counts, Some(l)) => [f64::NAN, Law::upper_quantile(&l, 0.05)],
            (_, Some(l)) => [Law::quantile(&l, 0.025), Law::upper_quantile(&l, 0.025)],
            _ => [f64::NAN; 2],
        };
        for x in marked {
            let seen = x > p.x[0] && x < p.x[1] && lit > 0.01;
            let at = if x.is_finite() { x.min(p.x[1]) } else { f64::NAN };
            let top = p.px_y(pdf(at).min(p.y[1])).max(p.rect.0.y);
            mark(f, LIMIT, Vec2::new(p.px_x(at), bottom), Vec2::new(p.px_x(at), top - 14.0), 1.6, ASSUMED.a(lit), seen);
        }
        let mean = law.and_then(|l| Law::mean(&l)).filter(|m| *m < p.x[1]);
        if let Some(m) = mean {
            let y = p.px_y(pdf(m).min(p.y[1]));
            mark(f, MARKS, Vec2::new(p.px_x(m), bottom), Vec2::new(p.px_x(m), y), 1.2, color.a(0.75), true);
        } else {
            mark(f, MARKS, Vec2::ZERO, Vec2::ZERO, 1.2, Color::CLEAR, false);
        }
        // the spread: ±√(2ν) about the mean, as a bracket at a third of the peak
        let spread = law.filter(|_| s.mode == Mode::Squares).and_then(|l| Law::sd(&l)).zip(mean);
        let at_y = mean.map_or(0.0, |m| p.px_y(0.3 * pdf(m).min(p.y[1])));
        let (sa, sb) = spread.map_or((f32::NAN, f32::NAN), |(sd, m)| (p.px_x((m - sd).max(0.0)), p.px_x((m + sd).min(p.x[1]))));
        mark(f, MARKS, Vec2::new(sa, at_y), Vec2::new(sb, at_y), 1.4, color.a(0.75), spread.is_some());
        for x in [sa, sb] {
            mark(f, MARKS, Vec2::new(x, at_y - 4.0), Vec2::new(x, at_y + 4.0), 1.4, color.a(0.75), spread.is_some());
        }
        // F = 1: the two estimates equal
        let one = s.mode == Mode::Ratio && p.x[1] > 1.0;
        let (ua, ub) = if one { (p.at(1.0, 0.0), Vec2::new(p.px_x(1.0), p.rect.0.y + 18.0)) } else { (Vec2::ZERO, Vec2::ZERO) };
        plot::dashed_of(f, MARKS, ua, ub, 1.0, if one { pal::DIM.a(0.7) } else { Color::CLEAR });
        let newest = self.story_stat().filter(|v| v.is_finite());
        let nx = newest.map_or(f32::NAN, |v| p.px_x(v.min(p.x[1])));
        mark(f, MARKS, Vec2::new(nx, bottom), Vec2::new(nx, bottom - 16.0), 2.4, ESTIMATE, newest.is_some());

        // the handle: ν, at the curve's mean
        if s.mode == Mode::Squares && !lay.compact {
            // (where the curve's mean is drawn, gliding with it)
            let at = (self.look.get(P1).max(1.0) as f64).min(p.x[1]);
            if let Some((x, _)) = p.handle(f, 1, at, 0.0, TRUTH) {
                self.dragging = true;
                let df = x.round().max(1.0) as usize;
                let n = (df + s.from_mean as usize).clamp(1, MOST_N);
                if n != self.setup.n {
                    self.setup.n = n;
                    self.refresh();
                }
            }
        }

        // the falling draws
        let made = self.shower.made().min(self.pile.len());
        let heights = self.bars.heights();
        let land = |x: f64| {
            let i = (x / width).floor();
            if i >= 0.0 && (i as usize) < heights.len() {
                heights[i as usize]
            } else {
                0.0
            }
        };
        // (at most 60 of those in flight: at a high rate one in so many, counted from
        // draw 0, so that the same ones are shown from frame to frame)
        let first = (Shower::count_at(self.shower.clock - FLIGHT) - 1e-9).ceil().max(0.0) as usize;
        let stride = (made.saturating_sub(first) / 60 + 1).max(1);
        let mut i = first.div_ceil(stride) * stride;
        while i < made {
            let fall = self.shower.fall(i);
            let v = self.pile.value(i, &s);
            if fall < 1.0 && v >= p.x[0] && v <= p.x[1] {
                let ground = land(v).min(p.y[1]);
                let y = p.y[1] + (ground - p.y[1]) * fall * fall;
                blob(f, p.at(v, y), 3.0, DATA.a(0.9));
            }
            i += stride;
        }

        self.chart_labels(f, &p, lay, law, mean, spread, newest, limits);
    }

    #[allow(clippy::too_many_arguments)]
    fn chart_labels(
        &mut self,
        f: &mut Frame,
        p: &Plot,
        lay: &Layout,
        law: Option<AnyLaw>,
        mean: Option<f64>,
        spread: Option<(f64, f64)>,
        newest: Option<f64>,
        limits: Option<(f64, f64)>,
    ) {
        let s = self.setup;
        let size = lay.small;
        let truth = self.look.get(TRUE);
        let color = curve_color(truth);
        let pdf = |x: f64| law.map_or(f64::NAN, |l| Law::density(&l, x));
        let (p1, p2) = (self.look.get(P1) as f64, self.look.get(P2) as f64);
        let nan = Vec2::NAN;
        // the curve's name, beside it where it has fallen to half its height on the right
        let right_half = law.and_then(|l| {
            let m = Law::mode(&l)?;
            let peak = Law::density(&l, m.max(p.x[1] * 0.02)).min(p.y[1]);
            let mut x = m.max(0.0);
            while x < p.x[1] && Law::density(&l, x) > 0.5 * peak {
                x += p.x[1] / 200.0;
            }
            Some(p.at(x, Law::density(&l, x)))
        });
        let df = s.df();
        let name = match s.mode {
            Mode::Squares if df == 0 => "no degrees of freedom: every sum is 0".to_string(),
            Mode::Squares if s.shape == Shape::Bell => format!("chi-square, {df} degree{}", if df == 1 { "" } else { "s" }),
            Mode::Squares => format!("chi-square, {df}: exact only for a bell"),
            Mode::Ratio if s.shape == Shape::Bell => format!("$F({}, {})$", s.d1, s.d2),
            Mode::Ratio => format!("$F({}, {})$: exact only for a bell", s.d1, s.d2),
            Mode::Counts => "chi-square, 2: what the test uses".to_string(),
        };
        let name_at = right_half.unwrap_or(if df == 0 { p.at(0.0, p.y[1] * 0.8) } else { nan });
        let mut labels = vec![Label::new(name_at + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, name, color).key("curve")];
        // the comparison curve
        let (other, other_at, other_color) = match s.mode {
            Mode::Squares => {
                // (ν + 1 as the curve glides: n, measured from the mean)
                let n = p1.max(0.0) + 1.0;
                let wrong = chi2(n);
                let x = (n + 1.2 * (2.0 * n).sqrt()).min(p.x[1] * 0.9);
                (format!("chi-square with $n = {}$: the wrong one", s.n), p.at(x, Law::density(&wrong, x)), OTHER)
            }
            Mode::Ratio => {
                let limit = chi2_over(p1.max(0.05));
                let x = if s.d1 <= 2 { p.x[1] * 0.16 } else { (1.0 + 1.5 * (2.0 / p1.max(0.05)).sqrt()).min(p.x[1] * 0.85) };
                (format!("$\\chi^2_{{{}}}/{}$: the limit for many degrees below", s.d1, s.d1), p.at(x, Law::density(&limit, x)), OTHER)
            }
            Mode::Counts => {
                let name = if s.g { "$G$" } else { "$X^2$" };
                let width = self.goal.1.get(X_HI).copied().unwrap_or(14.0) as f64 / BINS as f64;
                let heights = &self.outline.shown;
                // (anchored at the top of its bin at 3, as it glides)
                let i = ((3.0 / width) as usize).min(heights.len().saturating_sub(1));
                let at = heights.get(i).map_or(nan, |h| p.at((i as f64 + 0.5) * width, (*h as f64).min(p.y[1])));
                (format!("{name} exactly, every table of {} throws", s.throws), at, TRUTH)
            }
        };
        let other_seen = match s.mode {
            Mode::Squares => s.from_mean && df > 0 && s.shape == Shape::Bell,
            _ => true,
        };
        labels.push(
            Label::new(if other_seen { other_at + Vec2::new(6.0, -6.0) } else { nan }, Align2::LEFT_BOTTOM, other, other_color).key("other").leader(other_at),
        );
        // the bell, or the t squared
        let (second, second_at) = match s.mode {
            Mode::Squares if s.bell && df > 0 => {
                let x = (p1 - 1.3 * (2.0 * p1).sqrt()).max(p.x[1] * 0.04);
                ("a bell, the same mean and variance".to_string(), p.at(x, Law::density(&bell_like(p1), x)))
            }
            Mode::Ratio if s.d1 == 1 => {
                let x = p.x[1] * 0.06;
                (format!("dots: a $t$ with {} degrees, squared", s.d2), p.at(x, t_squared_density(p2.max(0.05), x)))
            }
            _ => (String::new(), nan),
        };
        labels.push(
            Label::new(second_at + Vec2::new(6.0, -8.0), Align2::LEFT_BOTTOM, second, if s.mode == Mode::Ratio { pal::WHITE } else { OTHER })
                .key("second")
                .leader(second_at),
        );
        // the mean, the spread
        // (the words say the setting's own numbers; the marks glide to them)
        let exact = s.law();
        let mean_text = match (s.mode, mean, exact.and_then(|l| Law::mean(&l))) {
            (Mode::Squares, Some(_), Some(m)) => format!("mean $\\nu = {}$", num_short(m, 3)),
            (Mode::Ratio, Some(_), Some(m)) => format!("mean ${}$", num_sig(m, 3)),
            _ => String::new(),
        };
        let mean_at = mean.filter(|_| s.mode != Mode::Counts).map_or(nan, |m| p.at(m, pdf(m).min(p.y[1])));
        labels.push(
            Label::new(mean_at + Vec2::new(4.0, -8.0), Align2::LEFT_BOTTOM, mean_text, color)
                .key("mean")
                .or(mean_at + Vec2::new(-4.0, -8.0), Align2::RIGHT_BOTTOM),
        );
        let spread_at = spread.map_or(nan, |(sd, m)| p.at((m + sd).min(p.x[1]), 0.3 * pdf(m).min(p.y[1])));
        let spread_text = match (spread, exact.and_then(|l| Law::sd(&l))) {
            (Some(_), Some(sd)) => format!("$\\pm\\sqrt{{2\\nu}} = \\pm{}$", num_sig(sd, 3)),
            _ => String::new(),
        };
        labels.push(Label::new(spread_at + Vec2::new(6.0, 0.0), Align2::LEFT_CENTER, spread_text, color).key("spread"));
        // the newest draw
        let newest_at = newest.map_or(nan, |v| Vec2::new(p.px_x(v.min(p.x[1])), p.rect.1.y - 18.0));
        // (the mark glides to the draw's statistic; the words say it)
        let truth = self.story_goal.1.last().map(|v| *v as f64);
        let newest_text = newest.zip(truth).map_or(String::new(), |(_, v)| format!("this draw: {}", num_sig(v, 3)));
        labels.push(Label::new(newest_at, Align2::CENTER_BOTTOM, newest_text, ESTIMATE).key("newest").leader(newest_at + Vec2::new(0.0, 2.0)));
        // the limits (the label's point where the curve as drawn has the upper one, shown
        // or not, so that its leader glides with the curve)
        let lit = self.look.get(LIMITS_ON) > 0.5;
        let upper = law.map_or(f64::NAN, |l| Law::upper_quantile(&l, if s.mode == Mode::Counts { 0.05 } else { 0.025 }));
        let limit_at = if upper.is_finite() { p.at(upper.min(p.x[1]), pdf(upper).min(p.y[1])) } else { nan };
        let limit_text = match (limits, lit) {
            (Some((_, hi)), true) if s.mode == Mode::Counts => format!("5 % beyond {}", num_sig(hi, 3)),
            (Some((lo, hi)), true) => format!("95 % between {} and {}", num_sig(lo, 3), num_sig(hi, 3)),
            _ => String::new(),
        };
        // (unseen while there are no limits: its plate would show)
        let limit_color = if limit_text.is_empty() { Color::CLEAR } else { ASSUMED.mix(pal::WHITE, 0.25) };
        labels.push(
            Label::new(limit_at + Vec2::new(6.0, -18.0), Align2::LEFT_BOTTOM, limit_text, limit_color).key("limits").leader(limit_at + Vec2::new(0.0, -14.0)),
        );
        // F = 1
        let one_at = if s.mode == Mode::Ratio && p.x[1] > 1.0 { Vec2::new(p.px_x(1.0), p.rect.0.y + 16.0) } else { nan };
        labels.push(Label::new(one_at, Align2::CENTER_BOTTOM, "1: the two estimates equal", pal::DIM.mix(pal::TEXT, 0.4)).key("one"));
        // the draws beyond the chart
        let (_, beyond) = self.histogram(self.goal.1.get(X_HI).copied().unwrap_or(1.0) as f64);
        let beyond_text = if beyond > 0 { format!("{} beyond →", num_count(beyond)) } else { String::new() };
        let beyond_at = if beyond > 0 { Vec2::new(p.rect.1.x - 4.0, p.rect.1.y - 4.0) } else { nan };
        labels.push(Label::new(beyond_at, Align2::RIGHT_BOTTOM, beyond_text, DATA).key("beyond"));
        let moving = self.labels.place(f, p.rect, size, LEADERS, labels);
        self.moving |= moving;
    }
}

// ----- the newest draw ----------------------------------------------------------------------------

/// Smooth from 0 to 1 as t goes from 0 to 1.
fn ease(t: f64) -> f32 {
    let t = t.clamp(0.0, 1.0) as f32;
    t * t * (3.0 - 2.0 * t)
}

impl ChiSqF {
    /// The newest draw's numbers, for its picture: its values (sums of squares), its two
    /// samples (the ratio), or its three counts (a table); and its statistic last.
    fn story_goal(&self) -> Vec<f32> {
        let Some(i) = self.newest() else { return Vec::new() };
        let s = &self.setup;
        let stat = self.pile.value(i, s) as f32;
        let mut out: Vec<f32> = match self.pile.key {
            Some(Key::Squares { n, shape, seed }) => squares_draw(shape, n, seed, i).iter().map(|v| *v as f32).collect(),
            Some(Key::Ratio { top, bottom, shape, seed }) => {
                let (a, b) = ratio_draw(shape, top, bottom, seed, i);
                let (a, b) = if top == s.d1 { (a, b) } else { (b, a) };
                a.iter().chain(&b).map(|v| *v as f32).collect()
            }
            Some(Key::Counts { throws, seed }) => table_draw(throws, seed, i).iter().map(|&c| c as f32).collect(),
            None => Vec::new(),
        };
        out.push(if stat.is_finite() { stat } else { 0.0 });
        out
    }

    /// The newest draw's statistic, and the mean and variance of its values (sums of
    /// squares) or of each of its two samples (the ratio), from its numbers in
    /// `story_goal`: [statistic, mean₁, variance₁, mean₂, variance₂].
    fn stat_goal(&self) -> Vec<f32> {
        let g = &self.story_goal.1;
        let s = &self.setup;
        let Some(&stat) = g.last() else { return Vec::new() };
        let v: Vec<f64> = g[..g.len() - 1].iter().map(|v| *v as f64).collect();
        let (a, b): (&[f64], &[f64]) = match s.mode {
            Mode::Squares => (&v[..], &[]),
            Mode::Ratio if v.len() == s.d1 + s.d2 + 2 => v.split_at(s.d1 + 1),
            _ => (&[], &[]),
        };
        let pair = |x: &[f64]| if x.is_empty() { [0.0, 0.0] } else { [st::mean(x) as f32, st::variance(x) as f32] };
        let ([m1, v1], [m2, v2]) = (pair(a), pair(b));
        vec![stat, m1, v1, m2, v2]
    }

    /// The newest draw's numbers as drawn (gliding), its statistic last: as `story_goal`
    /// has them.
    fn shown(&self) -> Vec<f32> {
        let mut out: Vec<f32> = self.story[0].shown.iter().chain(&self.story[1].shown).copied().collect();
        if let Some(stat) = self.story_stat() {
            out.push(stat as f32);
        }
        out
    }

    /// The newest draw's statistic as drawn (gliding).
    fn story_stat(&self) -> Option<f64> {
        (self.stat.shown.len() == 5).then(|| self.stat.get(0) as f64)
    }

    /// The strip of the newest draw's values, their mean and their distances from the
    /// mean the sums are measured from (sums of squares).
    fn draw_values(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let (min, max) = lay.story;
        let size = lay.small;
        let n = s.n;
        let shown = &self.shown();
        if shown.len() != n + 1 {
            f.text_px(min, "the newest draw's values", size, pal::DIM, Align2::LEFT_TOP);
            return;
        }
        let z: Vec<f64> = shown[..n].iter().map(|v| *v as f64).collect();
        let from = if s.from_mean { "their own mean $\\bar x$" } else { "the true mean $\\mu = 0$" };
        let source = if s.shape == Shape::Bell { "a bell".to_string() } else { s.shape.name().to_string() };
        let head = if lay.narrow {
            format!("the newest draw: {n} value{} from {source}", if n == 1 { "" } else { "s" })
        } else {
            format!("the newest draw: {n} value{} from {source} ($\\sigma = 1$), each measured from {from}", if n == 1 { "" } else { "s" })
        };
        f.text_px(min, head, size, pal::TEXT.a(0.9), Align2::LEFT_TOP);
        let rect = (Vec2::new(lay.chart.0.x, min.y + 20.0), Vec2::new(lay.chart.1.x, max.y - 4.0));
        let p = Plot::new(rect, [-3.8, 3.8], [0.0, 1.0]);
        if p.tiny() {
            return;
        }
        let base = p.rect.1.y;
        plot::line_of(f, STORY, Vec2::new(p.rect.0.x, base), Vec2::new(p.rect.1.x, base), 1.0, pal::DIM.a(0.6));
        for k in -3..=3 {
            let x = p.px_x(k as f64);
            plot::line_of(f, STORY, Vec2::new(x, base), Vec2::new(x, base + 3.0), 1.0, pal::DIM.a(0.6));
        }
        // (the mean as it glides: the values are put in place at once when their number changes)
        let mean = if self.stat.shown.len() == 5 { self.stat.get(1) as f64 } else { st::mean(&z) };
        let centre = if s.from_mean { mean } else { 0.0 };
        // μ, and x̄
        mark(f, STORY, p.at(0.0, 0.0), p.at(0.0, 1.0), 1.6, TRUTH.a(0.9), true);
        f.text_px(p.at(0.0, 0.0) + Vec2::new(0.0, 4.0), "$\\mu$", size, TRUTH, Align2::CENTER_TOP);
        mark(f, STORY, p.at(mean, 0.0), p.at(mean, 1.0), 1.6, ESTIMATE.a(0.9), true);
        f.text_px(p.at(mean, 1.0) + Vec2::new(4.0, -2.0), "$\\bar x$", size, ESTIMATE, Align2::LEFT_TOP);
        // the distances, each at a height of its own when there are few
        let few = n <= 12;
        let height = |k: usize| if few { 0.12 + 0.76 * (k as f64 + 0.5) / n as f64 } else { 0.1 + 0.8 * jitter(k) as f64 };
        let pts: Vec<(f64, f64)> = z.iter().enumerate().map(|(k, &v)| (v, height(k))).collect();
        if few {
            for &(v, y) in &pts {
                mark(f, STORY, p.at(centre, y), p.at(v, y), 1.4, if s.from_mean { ESTIMATE.a(0.6) } else { DATA.a(0.6) }, true);
            }
        }
        p.dots(f, DOT_VALUES, &pts, if n > 40 { 4.0 } else { 6.0 }, DATA);
    }

    /// The rows of squares: each shown draw's squared distances laid end to end on the
    /// chart's scale, ending at their sum (and, measured from the mean, the piece the
    /// mean takes after them, in orange).
    fn draw_rows(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let Some(Key::Squares { n, shape, seed }) = self.pile.key else { return };
        let (min, max) = lay.rows;
        let size = lay.small;
        let x_hi = self.look.get(X_HI).max(1e-3) as f64;
        let p = Plot::new(lay.rows, [0.0, x_hi], [0.0, 1.0]);
        let head = match (s.from_mean, lay.narrow) {
            (true, false) => "each row a draw: its squared distances from $\\bar x$ end to end; in orange what $\\bar x$ takes, $n(\\bar x - \\mu)^2$",
            (true, true) => "rows: squared distances from $\\bar x$; orange, $n(\\bar x - \\mu)^2$",
            (false, false) => "each row a draw: its squares laid end to end, so that the row ends at their sum",
            (false, true) => "each row a draw: its squares end to end",
        };
        f.text_px(Vec2::new(lay.story.0.x, min.y - 18.0), head, size, pal::DIM, Align2::LEFT_TOP);
        let rows = self.shower.rows(lay.row_count + 1);
        let Some(&first) = rows.first() else { return };
        let slide = ease((self.shower.clock - Shower::time_of(first)) / 0.25);
        let step = (max.y - min.y) / lay.row_count.max(1) as f32;
        let thick = (step - 4.0).max(3.0);
        for (k, &i) in rows.iter().enumerate() {
            let pos = if k == 0 { 0.0 } else { k as f32 - 1.0 + slide };
            let alpha = if k == 0 { slide } else { (lay.row_count as f32 - pos).clamp(0.0, 1.0) };
            if alpha <= 0.0 || i >= self.pile.len() {
                continue;
            }
            let bottom = max.y - pos * step;
            let top = bottom - thick;
            let z = squares_draw(shape, n, seed, i);
            let mean = st::mean(&z);
            let centre = if s.from_mean { mean } else { 0.0 };
            let mut at = 0.0;
            for (j, v) in z.iter().enumerate() {
                let sq = (v - centre) * (v - centre);
                let shade = if j % 2 == 0 { DATA.a(0.8 * alpha) } else { DATA.mix(pal::WHITE, 0.35).a(0.55 * alpha) };
                let (a, b) = (p.px_x(at).min(max.x), p.px_x(at + sq).min(max.x));
                if b > a {
                    plot::fill(f, (Vec2::new(a, top), Vec2::new(b, bottom)), shade);
                }
                at += sq;
            }
            if s.from_mean {
                let piece = n as f64 * mean * mean;
                let (a, b) = (p.px_x(at).min(max.x), p.px_x(at + piece).min(max.x));
                if b > a {
                    plot::fill(f, (Vec2::new(a, top), Vec2::new(b, bottom)), OTHER.a(0.7 * alpha));
                }
            }
            // the end of the sum the pile is made of
            let end = p.px_x(at).min(max.x);
            plot::fill(f, (Vec2::new(end - 1.0, top - 2.0), Vec2::new(end + 1.0, bottom + 2.0)), ESTIMATE.a(alpha));
        }
    }

    /// The ratio's two samples, their variances as estimates of σ², and their ratio.
    fn draw_samples(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let (min, max) = lay.story;
        let size = lay.small;
        let (na, nb) = (s.d1 + 1, s.d2 + 1);
        let shown = &self.shown();
        let source = if s.shape == Shape::Bell { "one bell".to_string() } else { s.shape.name().to_string() };
        if shown.len() != na + nb + 1 {
            f.text_px(min, format!("two samples from {source}"), size, pal::DIM, Align2::LEFT_TOP);
            return;
        }
        let a: Vec<f64> = shown[..na].iter().map(|v| *v as f64).collect();
        let b: Vec<f64> = shown[na..na + nb].iter().map(|v| *v as f64).collect();
        // (the strips glide from one draw to the next; the words say the draw's own numbers)
        let truth = &self.story_goal.1;
        let (va, vb) = if truth.len() == shown.len() {
            let t: Vec<f64> = truth.iter().map(|v| *v as f64).collect();
            (st::variance(&t[..na]), st::variance(&t[na..na + nb]))
        } else {
            (st::variance(&a), st::variance(&b))
        };
        // the two strips, and beside them (below, on a phone) the two estimates of σ²
        let estimates_w = if lay.narrow { 0.0 } else { 220.0f32.min((max.x - min.x) * 0.32) };
        let x1 = lay.chart.1.x - estimates_w - if lay.narrow { 0.0 } else { 30.0 };
        let row_h = 46.0;
        let mut y = min.y;
        for (k, (sample, v, d)) in [(&a, va, s.d1), (&b, vb, s.d2)].into_iter().enumerate() {
            let sub = k + 1;
            let head = format!(
                "sample {sub}: {} values, $s_{sub}^2 = {}$ with {d} degree{} of freedom",
                num_count(d + 1),
                num_sig(v, 3),
                if d == 1 { "" } else { "s" }
            );
            f.text_px(Vec2::new(min.x, y), head, size, pal::TEXT.a(0.9), Align2::LEFT_TOP);
            let p = Plot::new((Vec2::new(lay.chart.0.x, y + 17.0), Vec2::new(x1, y + row_h - 6.0)), [-3.8, 3.8], [0.0, 1.0]);
            if !p.tiny() {
                let base = p.rect.1.y;
                plot::line_of(f, STORY, Vec2::new(p.rect.0.x, base), Vec2::new(p.rect.1.x, base), 1.0, pal::DIM.a(0.6));
                // (the mean and spread as they glide: the values are put in place at once
                // when their number changes)
                let (m, sd) = if self.stat.shown.len() == 5 {
                    (self.stat.get(1 + 2 * k) as f64, (self.stat.get(2 + 2 * k).max(0.0) as f64).sqrt())
                } else {
                    (st::mean(sample), st::variance(sample).sqrt())
                };
                mark(f, STORY, p.at(m - sd, 0.06), p.at(m + sd, 0.06), 2.0, ESTIMATE.a(0.8), true);
                mark(f, STORY, p.at(m, 0.0), p.at(m, 1.0), 1.4, ESTIMATE.a(0.9), true);
                let dot = if sample.len() > 200 {
                    2.5
                } else if sample.len() > 40 {
                    3.5
                } else {
                    5.5
                };
                let pts: Vec<(f64, f64)> = sample.iter().enumerate().map(|(i, &x)| (x, 0.2 + 0.75 * jitter(i + 7919 * k) as f64)).collect();
                p.dots(f, DOT_VALUES + if k == 0 { 0 } else { DOT_T2 + 1 }, &pts, dot, DATA.a(if sample.len() > 200 { 0.6 } else { 0.95 }));
            }
            y += row_h;
        }
        // the ratio
        let ratio = format!("$F = s_1^2 / s_2^2 = {} / {} = {}$", num_sig(va, 3), num_sig(vb, 3), num_sig(va / vb, 3));
        f.text_px(Vec2::new(min.x, y + 2.0), ratio, lay.text, ESTIMATE, Align2::LEFT_TOP);
        // the estimates of σ², beside the strips (as the strips glide)
        if estimates_w > 0.0 {
            let (va, vb) = if self.stat.shown.len() == 5 { (self.stat.get(2) as f64, self.stat.get(4) as f64) } else { (st::variance(&a), st::variance(&b)) };
            let rect = (Vec2::new(max.x - estimates_w, min.y + 20.0), Vec2::new(max.x, min.y + 2.0 * row_h - 10.0));
            let top = va.max(vb).max(1.0);
            let p = Plot::new(rect, [0.0, (1.25 * top).max(2.0)], [0.0, 2.0]);
            f.text_px(rect.0 - Vec2::new(0.0, 20.0), "two estimates of $\\sigma^2$", size, pal::TEXT.a(0.9), Align2::LEFT_TOP);
            for (k, v) in [va, vb].into_iter().enumerate() {
                let (y0, y1) = (1.95 - k as f64 * 0.95, 1.15 - k as f64 * 0.95);
                p.bar(f, 0.0, v.min(p.x[1]), y1, y0, 0.0, ESTIMATE.a(0.55));
                p.text(f, 0.0, 0.5 * (y0 + y1), Vec2::new(-4.0, 0.0), &format!("$s_{}^2$", k + 1), size, ESTIMATE, Align2::RIGHT_CENTER);
            }
            mark(f, STORY, p.at(1.0, 0.0), p.at(1.0, 2.0), 1.6, TRUTH, true);
            f.text_px(p.at(1.0, 0.0) + Vec2::new(0.0, 3.0), "$\\sigma^2 = 1$", size, TRUTH, Align2::CENTER_TOP);
        }
    }

    /// The newest table of counts against the counts expected.
    fn draw_table_of_counts(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.setup;
        let (min, max) = lay.story;
        let size = lay.small;
        let shown = &self.shown();
        f.text_px(min, format!("the newest table: {} throws of a die with three faces", s.throws), size, pal::TEXT.a(0.9), Align2::LEFT_TOP);
        if shown.len() != 4 {
            return;
        }
        // (the number of throws as it glides, for the picture; the words say the table's own)
        let n = self.look.get(P2).max(1.0) as f64;
        let o = [shown[0] as f64, shown[1] as f64, shown[2] as f64];
        let o_shown = o;
        let w = if lay.narrow { 130.0 } else { 170.0 };
        let rect = (Vec2::new(lay.chart.0.x, min.y + 20.0), Vec2::new(lay.chart.0.x + w, max.y - 14.0));
        let top = o.iter().copied().fold(n * CHANCES[0], f64::max) * 1.1;
        let p = Plot::new(rect, [-0.5, 2.5], [0.0, top.max(1.0)]);
        if p.tiny() {
            return;
        }
        let names = ["$\\frac12$", "$\\frac13$", "$\\frac16$"];
        for k in 0..3 {
            let x = k as f64;
            p.bar(f, x - 0.4, x + 0.4, 0.0, o_shown[k], 0.0, DATA.a(0.6));
            let e = n * CHANCES[k];
            let (l, r) = (p.px_x(x - 0.45), p.px_x(x + 0.45));
            mark(f, STORY, Vec2::new(l, p.px_y(e)), Vec2::new(r, p.px_y(e)), 1.6, ASSUMED, true);
            f.text_px(Vec2::new(p.px_x(x), p.rect.1.y + 2.0), names[k], size, pal::DIM, Align2::CENTER_TOP);
        }
        plot::line_of(f, STORY, Vec2::new(p.rect.0.x, p.rect.1.y), p.rect.1, 1.0, pal::DIM.a(0.6));
        // (the bars glide from one table to the next; the words say the table's own counts)
        let truth = &self.story_goal.1;
        let o = if truth.len() == 4 { [truth[0] as f64, truth[1] as f64, truth[2] as f64] } else { o };
        let x2 = pearson([o[0] as u32, o[1] as u32, o[2] as u32]);
        let g = g_stat([o[0] as u32, o[1] as u32, o[2] as u32]);
        let n = s.throws as f64;
        let words = [
            format!("observed {}, {}, {}", num_count(o[0] as u64), num_count(o[1] as u64), num_count(o[2] as u64)),
            format!("expected {}, {}, {}", num_sig(n * CHANCES[0], 3), num_sig(n * CHANCES[1], 3), num_sig(n * CHANCES[2], 3)),
            format!("$X^2 = \\sum (O - E)^2/E = {}$", num_sig(x2, 3)),
            format!("$G = 2 \\sum O \\ln(O/E) = {}$", num_sig(g, 3)),
        ];
        let colors = [DATA, ASSUMED.mix(pal::WHITE, 0.3), if s.g { pal::DIM } else { ESTIMATE }, if s.g { ESTIMATE } else { pal::DIM }];
        let x = rect.1.x + 16.0;
        for (k, (text, color)) in words.iter().zip(colors).enumerate() {
            f.text_px(Vec2::new(x, min.y + 20.0 + k as f32 * (size + 5.0)), text.as_str(), size, color, Align2::LEFT_TOP);
        }
    }
}

// ----- the column: the point in space, the table, the rails, the words -----------------------------------

impl ChiSqF {
    fn draw_side(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.side;
        if max.x - min.x < 60.0 || max.y - min.y < 60.0 {
            return;
        }
        let size = lay.small;
        let s = self.setup;
        // what is drawn in the column, top to bottom (side by side on a phone)
        let mut y = min.y;
        let mut x = min.x;
        let column_w = max.x - min.x;
        let space = s.mode == Mode::Squares && s.n <= 3;
        let table = self.table_shown();
        if space {
            let side = if lay.narrow { (max.y - min.y).min(column_w * 0.5) } else { column_w.min(300.0).min((max.y - min.y) * 0.55) };
            let rect = (Vec2::new(x, y), Vec2::new(x + side, y + side));
            self.draw_space(f, rect, size);
            if lay.narrow {
                x += side + 12.0;
            } else {
                y += side + 14.0;
            }
        } else if table && !(lay.narrow && s.mode == Mode::Ratio) {
            let h = 6.0 * (size + 8.0) + 34.0;
            let rect = (Vec2::new(x, y), Vec2::new(x + column_w, y + h));
            self.draw_coverage(f, rect, size);
            y += h + 12.0;
        }
        if s.mode != Mode::Squares {
            let (p1, p2) = (self.look.get(P1) as f64, self.look.get(P2) as f64);
            let rails: Vec<(&str, usize, f64, usize, u32)> = match s.mode {
                Mode::Ratio => vec![("degrees above $d_1$", s.d1, p1, MOST_D1, 2), ("degrees below $d_2$", s.d2, p2, MOST_D2, 3)],
                _ => vec![("throws $n$", s.throws, p2, MOST_THROWS, 4)],
            };
            for (k, (name, value, shown, most, id)) in rails.into_iter().enumerate() {
                let w = if lay.narrow { (column_w - 12.0) / 2.0 } else { column_w };
                let rx = if lay.narrow { min.x + k as f32 * (w + 12.0) } else { x };
                let rect = (Vec2::new(rx + 8.0, y + 22.0), Vec2::new(rx + w - 12.0, y + 40.0));
                if let Some(v) = self.rail(f, rect, id, k, (value, shown), most, name, size) {
                    match id {
                        2 => self.setup.d1 = v,
                        3 => self.setup.d2 = v,
                        _ => self.setup.throws = v,
                    }
                    self.refresh();
                }
                if !lay.narrow || k + 1 == 2 {
                    y += 68.0;
                }
            }
            if lay.narrow && s.mode == Mode::Counts {
                y += 68.0;
            }
        }
        // the small chart of a series
        if self.series_shown() {
            let h = if lay.narrow { (max.y - y).min(170.0) } else { 220.0 };
            let w = if lay.narrow && s.mode == Mode::Squares { column_w * 0.52 } else { max.x - x };
            if h >= 110.0 {
                self.draw_series(f, (Vec2::new(x, y), Vec2::new(x + w, y + h)), size);
                if lay.narrow && s.mode == Mode::Squares {
                    x += w + 12.0;
                } else {
                    y += h + 12.0;
                }
            }
        }
        // what this draw and the pile come to, and (where there is room) how to read it
        let text = self.summary(max.x - x);
        let used = wrapped_px(f, Vec2::new(x, y), max.x - x, &text, size, pal::TEXT.a(0.9));
        let note = self.note();
        let y = y + used + 12.0;
        if wrapped_px_height(f, max.x - x, note, size) <= max.y - y {
            wrapped_px(f, Vec2::new(x, y), max.x - x, note, size, pal::DIM);
        }
    }

    /// How to read the picture, in a few lines.
    fn note(&self) -> &'static str {
        match self.setup.mode {
            Mode::Squares => "Each draw is $n$ values (the strip at the top). Squared and laid end to end they make a row, and where the row ends, at their sum, a dot falls into the pile. The green curve is what the pile becomes; the green dot under it, at the curve's mean, can be dragged.",
            Mode::Ratio => "Each draw is two fresh samples from one bell. Each sample's variance estimates the same $\\sigma^2 = 1$; their ratio falls into the pile. Drag the green dots to change the samples' sizes.",
            Mode::Counts => "Each draw is a table of counts. The cyan pile is many such tables' statistic; the green steps its exact distribution, from every table there can be; the purple curve the chi-square the test uses in its place.",
        }
    }

    /// The small chart: the chi-square's largest gap from the bell against ν (both on
    /// logarithmic scales), or a table's two statistics' exact chances of passing the 5 %
    /// point against the number of throws.
    fn draw_series(&mut self, f: &mut Frame, (min, max): Rect, size: f32) {
        hud_panel(f, min, max);
        let s = self.setup;
        let inner = (min + Vec2::new(44.0, 44.0), max - Vec2::new(14.0, 34.0));
        let (title, goal_x, goal_y) = match s.mode {
            Mode::Squares => ("the largest gap to the bell, against $\\nu$ (grey: $0.19/\\sqrt{\\nu}$)", [0.0, 2.0], [-2.0, -0.5]),
            _ if s.g => ("exactly, the share beyond the 5 % point: $G$ (grey: $X^2$)", [0.0, (MOST_THROWS as f64).log10()], [0.0, 0.12]),
            _ => ("exactly, the share beyond the 5 % point: $X^2$ (grey: $G$)", [0.0, (MOST_THROWS as f64).log10()], [0.0, 0.12]),
        };
        // (room for two lines of title, whatever it takes: the chart does not shift as
        // the title is set)
        let inner = (inner.0 + Vec2::new(0.0, size + 3.0), inner.1);
        let p = Plot::new(inner, goal_x, goal_y);
        if p.tiny() {
            return;
        }
        wrapped_px(f, min + Vec2::new(8.0, 6.0), max.x - min.x - 16.0, title, size, pal::TEXT.a(0.9));
        let (name_x, name_y) = match s.mode {
            Mode::Squares => ("$\\nu$", ""),
            _ => ("throws $n$", ""),
        };
        self.small[0].log_x(f, &p, goal_x, name_x, size);
        match s.mode {
            Mode::Squares => self.small[1].log_y(f, &p, goal_y, name_y, size),
            _ => self.small[1].y(f, &p, goal_y, name_y, size),
        }
        let mut first: Vec<(f64, f64)> = Vec::new();
        let mut second: Vec<(f64, f64)> = Vec::new();
        let (mut here, mut here_seen) = ((0.0, 0.0), false);
        let (mut color_a, mut color_b) = (TRUTH, pal::DIM);
        match s.mode {
            Mode::Squares => {
                first = self.series.gaps.iter().map(|(nu, g)| (nu.log10(), g.log10())).collect();
                // the reference: 0.19/√ν
                second = (0..=40)
                    .map(|i| {
                        let lx = 2.0 * i as f64 / 40.0;
                        (lx, (0.19f64).log10() - 0.5 * lx)
                    })
                    .collect();
                // (at ν as it glides, between the measured points; on the reference line,
                // unseen, until they are measured)
                let at = (self.look.get(P1).max(1.0) as f64).log10();
                here = (at, (0.19f64).log10() - 0.5 * at);
                if let Some(y) = between(&first, at) {
                    here = (at, y);
                    here_seen = true;
                }
            }
            Mode::Counts => {
                let k = s.g as usize;
                first = self.series.beyond.iter().map(|(n, b)| (n.log10(), b[k])).collect();
                second = self.series.beyond.iter().map(|(n, b)| (n.log10(), b[1 - k])).collect();
                let at = (self.look.get(P2).max(1.0) as f64).log10();
                here = (at, 0.05);
                if let Some(y) = between(&first, at) {
                    here = (at, y);
                    here_seen = true;
                }
                (color_a, color_b) = (TRUTH, pal::DIM);
                // what the test promises
                let y = p.px_y(0.05);
                plot::dashed_of(f, MARKS, Vec2::new(p.rect.0.x, y), Vec2::new(p.rect.1.x, y), 1.2, ASSUMED.a(0.8));
                f.text_px(Vec2::new(p.rect.1.x - 2.0, y - 2.0), "5 %", size, ASSUMED.mix(pal::WHITE, 0.3), Align2::RIGHT_BOTTOM);
            }
            Mode::Ratio => {}
        }
        // (a series not yet worked out is not drawn at all, rather than as unseen points
        // waiting in a corner: they would seem to jump into place)
        let (n_b, w_b, c_b, n_a, w_a) = if s.mode == Mode::Squares { (120, 1.0, pal::DIM.a(0.8), 160, 1.8) } else { (200, 1.2, color_b.a(0.8), 200, 1.6) };
        if second.len() >= 2 {
            p.path_even(f, SERIES_B, second.iter().copied(), n_b, w_b, c_b);
        }
        if first.len() >= 2 {
            p.path_even(f, SERIES, first.iter().copied(), n_a, w_a, color_a);
        }
        let dot = if here_seen { ESTIMATE } else { Color::CLEAR };
        p.dots(f, DOT_POINT, &[here], 7.0, dot);
    }

    /// A rail for a whole number from 1 to `most` on a logarithmic scale, with a handle
    /// at `shown` (the number as it glides); the new number while it is dragged.
    #[allow(clippy::too_many_arguments)]
    fn rail(&mut self, f: &mut Frame, rect: Rect, id: u32, k: usize, (value, shown): (usize, f64), most: usize, name: &str, size: f32) -> Option<usize> {
        let p = Plot::new(rect, [0.0, (most as f64).log10()], [0.0, 1.0]);
        f.text_px(rect.0 - Vec2::new(0.0, 24.0), format!("{name} $= {}$", num_count(value)), size, TRUTH.mix(pal::WHITE, 0.3), Align2::LEFT_TOP);
        let goal = p.x;
        if let Some(axis) = self.rails.get_mut(k) {
            axis.log_x(f, &p, goal, "", size);
        }
        // (the dot where the number is drawn, gliding to it after a jump)
        let (x, _) = p.handle(f, id, shown.max(1.0).log10(), 0.0, TRUTH)?;
        self.dragging = true;
        Some(10f64.powf(x).round().clamp(1.0, most as f64) as usize)
    }

    /// The table of coverage: for each shape and size, the share of 95 % limits for σ²
    /// that hold it, and the share of F tests of two equal variances that reject.
    fn draw_coverage(&mut self, f: &mut Frame, (min, max): Rect, size: f32) {
        hud_panel(f, min, max);
        let s = self.setup;
        let pad = 8.0;
        let (x0, x1) = (min.x + pad, max.x - pad);
        let least = self.coverage.least();
        let head = if self.coverage.done() {
            format!("{} samples for each number:", num_count(COVER_RUNS))
        } else {
            format!("{} samples for each number so far:", num_count(least))
        };
        f.text_px(Vec2::new(x0, min.y + pad), head, size, pal::TEXT.a(0.9), Align2::LEFT_TOP);
        let col = [x0 + (x1 - x0) * 0.40, x0 + (x1 - x0) * 0.56, x0 + (x1 - x0) * 0.80, x0 + (x1 - x0) * 0.96];
        let row_h = size + 8.0;
        let y = min.y + pad + size + 8.0;
        f.text_px(Vec2::new(0.5 * (col[0] + col[1]), y), "limits cover", size, pal::DIM, Align2::CENTER_TOP);
        f.text_px(Vec2::new(0.5 * (col[2] + col[3]), y), "$F$ false alarms", size, pal::DIM, Align2::CENTER_TOP);
        let y = y + row_h;
        for (j, n) in COVER_N.iter().enumerate() {
            f.text_px(Vec2::new(col[j], y), format!("$n = {n}$"), size, pal::DIM, Align2::RIGHT_TOP);
            f.text_px(Vec2::new(col[2 + j], y), format!("$n = {n}$"), size, pal::DIM, Align2::RIGHT_TOP);
        }
        for (k, shape) in SHAPES.into_iter().enumerate() {
            let y = y + (k + 1) as f32 * row_h;
            let here = shape == s.shape;
            if here {
                hud_rect_at(f, 1, Vec2::new(min.x + 2.0, y - 3.0), Vec2::new(max.x - 2.0, y + row_h - 4.0), pal::WHITE.a(0.06));
            }
            f.text_px(Vec2::new(x0, y), shape.short(), size, if here { pal::TEXT } else { pal::DIM }, Align2::LEFT_TOP);
            for j in 0..2 {
                let Some((cover, alarm)) = self.coverage.shares(k, j) else { continue };
                // how far from what a bell gives (95 %, 5 %): the further, the pinker
                let off = |v: f64, want: f64| ((v - want).abs() / 0.05).min(1.0) as f32;
                f.text_px(Vec2::new(col[j], y), percent(cover), size, pal::TEXT.mix(ALARM, off(cover, 0.95)), Align2::RIGHT_TOP);
                f.text_px(
                    Vec2::new(col[2 + j], y),
                    percent(alarm),
                    size,
                    pal::TEXT.mix(ALARM, off(alarm, 0.05) * 0.8 + 0.2 * (alarm > 0.1) as u8 as f32),
                    Align2::RIGHT_TOP,
                );
            }
        }
        let foot = y + 5.0 * row_h + 2.0;
        f.text_px(Vec2::new(x0, foot), "for a bell: 95 % and 5 %", size, pal::DIM, Align2::LEFT_TOP);
    }

    /// The picture of the newest draw's values as a point in space (one, two or three
    /// values), the cloud of the draws before it, and, measured from the mean, the plane
    /// (or line) they are projected into.
    fn draw_space(&mut self, f: &mut Frame, (min, max): Rect, size: f32) {
        hud_panel(f, min, max);
        let s = self.setup;
        let n = s.n.min(3);
        let title = match (n, s.from_mean) {
            (3, false) => "the three values as a point in space",
            (3, true) => "the distances from $\\bar x$: a point in the plane",
            (2, false) => "the two values: a dart in the plane",
            (2, true) => "the distances from $\\bar x$: a point on the line",
            (_, false) => "one value: a point on a line",
            _ => "one value from its own mean: always 0",
        };
        wrapped_px(f, min + Vec2::new(8.0, 6.0), max.x - min.x - 16.0, title, size, pal::TEXT.a(0.9));
        // (room for two lines of title, whatever it takes: the picture does not shift as
        // the title is set)
        let centre = 0.5 * (min + max) + Vec2::new(0.0, 2.0 * (size + 3.0) - 10.0);
        let scale = 0.5 * (max.x - min.x).min(max.y - min.y - 30.0) / 3.7;
        if scale <= 0.0 {
            return;
        }
        let look = self.look3;
        let screen = |p: [f32; 3]| -> (Vec2, f32) {
            let (q, near) = look.project(p);
            (centre + Vec2::new(q.x, -q.y) * scale, near)
        };
        // turning it: a drag on the picture (of three values)
        let over = plot::pointer(f).is_some_and(|p| plot::within(p, (min, max), 0.0));
        if n == 3 {
            if over {
                f.handles.capture();
            }
            if f.ptr.down && (over || self.turning.is_some()) && !f.handles.on_handle() {
                if let Some(at) = plot::pointer(f) {
                    if let Some(was) = self.turning {
                        let d = at - was;
                        self.look3_goal.yaw -= d.x * 0.012;
                        self.look3_goal.pitch = (self.look3_goal.pitch + d.y * 0.012).clamp(-1.5, 1.5);
                        self.look3 = self.look3_goal;
                    }
                    self.turning = Some(at);
                    self.dragging = true;
                }
            } else {
                self.turning = None;
            }
        }
        // the axes
        let reach = 3.2;
        let names = ["$z_1$", "$z_2$", "$z_3$"];
        for k in 0..3 {
            let mut e = [0.0f32; 3];
            e[k] = reach;
            let a = screen(e.map(|v| -v)).0;
            let b = screen(e).0;
            mark(f, SPACE, a, b, 1.0, pal::DIM.a(0.55), k < n);
            if k < n {
                f.text_px(b + (b - centre).normalize_or_zero() * 9.0, names[k], size, pal::DIM, Align2::CENTER_CENTER);
            }
        }
        // the plane (or line) where the distances from the mean live, and the direction
        // in which all the values are equal
        let ones = 1.0 / (n.max(1) as f32).sqrt();
        let diag: [f32; 3] = [0, 1, 2].map(|k| if k < n { ones } else { 0.0 });
        let flat_seen = s.from_mean && n >= 2;
        if n == 3 {
            let u = [std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2, 0.0];
            let v = [1.0 / 6f32.sqrt(), 1.0 / 6f32.sqrt(), -2.0 / 6f32.sqrt()];
            let ring: Vec<Vec2> = (0..=48)
                .map(|k| {
                    let t = k as f32 * TAU / 48.0;
                    let (c, sn) = (t.cos() * reach, t.sin() * reach);
                    screen([0, 1, 2].map(|i| c * u[i] + sn * v[i])).0
                })
                .collect();
            if flat_seen {
                let c = f.hud_at(1, centre);
                for w in ring.windows(2) {
                    let (a, b) = (f.hud_at(1, w[0]), f.hud_at(1, w[1]));
                    f.dl.tris_alpha.tri(c, a, b, ESTIMATE.a(0.07));
                }
            }
            let color = if flat_seen { ESTIMATE.a(0.45) } else { Color::CLEAR };
            plot::path_of(f, SPACE, &ring, 1.0, color);
        } else {
            let a = screen([reach * 0.7, -reach * 0.7, 0.0]).0;
            let b = screen([-reach * 0.7, reach * 0.7, 0.0]).0;
            mark(f, SPACE, a, b, 1.4, ESTIMATE.a(0.5), flat_seen);
        }
        let (da, db) = (screen(diag.map(|v| -v * reach)).0, screen(diag.map(|v| v * reach)).0);
        mark(f, SPACE, da, db, 1.0, OTHER.a(0.45), s.from_mean);
        // the cloud of earlier draws
        let landed = (self.landing().floor() as usize).min(self.pile.points.len());
        let from = landed.saturating_sub(400);
        let mut cloud: Vec<(Vec3, f32, Color)> = Vec::with_capacity(landed - from);
        for p in &self.pile.points[from..landed] {
            let p = if s.from_mean { centred(*p, n) } else { *p };
            let (at, near) = screen(p);
            let fade = (0.55 + 0.12 * near).clamp(0.2, 0.9);
            cloud.push((f.hud(at), 3.0, DATA.a(0.45 * fade)));
        }
        let batch = plot::dot_batch(f, DOT_CLOUD);
        for (p, sz, c) in cloud {
            batch.push(p, sz, c);
        }
        // the newest draw: its point (and, from the mean, the point it is projected from)
        let shown = &self.shown();
        let point = (shown.len() == s.n + 1).then(|| [0, 1, 2].map(|k| if k < n { shown[k] } else { 0.0 }));
        let (seen, p) = match point {
            Some(p) => (true, p),
            None => (false, [0.0; 3]),
        };
        let q = if s.from_mean { centred(p, n) } else { p };
        let (pa, qa) = (screen(p).0, screen(q).0);
        mark(f, SPACE, pa, qa, 1.6, OTHER.a(0.85), seen && s.from_mean);
        let radius = Vec3::from_array(q).length() * scale;
        let ring: Vec<Vec2> = (0..=60).map(|k| centre + Vec2::from_angle(k as f32 * TAU / 60.0) * radius).collect();
        plot::path_of(f, SPACE, &ring, 1.0, if seen && radius > 1.0 { ESTIMATE.a(0.35) } else { Color::CLEAR });
        mark(f, SPACE, centre, qa, 1.6, ESTIMATE.a(0.9), seen);
        let dots = [(pa, if s.from_mean { DATA.a(0.5) } else { DATA }), (qa, ESTIMATE)];
        let placed: Vec<(Vec3, Color)> = dots.iter().map(|(at, c)| (f.hud(*at), if seen { *c } else { Color::CLEAR })).collect();
        let batch = plot::dot_batch(f, DOT_POINT);
        for (at, c) in placed {
            batch.push(at, 7.0, c);
        }
        // its squared length
        // its squared length, from the draw's own values (the point glides to them)
        let goal = &self.story_goal.1;
        let own = if goal.len() == s.n + 1 { [0, 1, 2].map(|k| if k < n { goal[k] } else { 0.0 }) } else { p };
        let length2: f32 = (if s.from_mean { centred(own, n) } else { own }).iter().map(|v| v * v).sum();
        let words = if !seen {
            String::new()
        } else if s.from_mean {
            let piece: f32 = own.iter().map(|v| v * v).sum::<f32>() - length2;
            format!("squared length {}: the sum; the drop to it, $n(\\bar x - \\mu)^2 = {}$", num_sig(length2 as f64, 3), num_sig(piece.max(0.0) as f64, 3))
        } else {
            format!("squared length {}: the sum of the squares", num_sig(length2 as f64, 3))
        };
        let width = max.x - min.x - 16.0;
        let h = wrapped_px_height(f, width, &words, size);
        wrapped_px(f, Vec2::new(min.x + 8.0, max.y - 6.0 - h), width, &words, size, ESTIMATE.mix(pal::WHITE, 0.2));
        if n == 3 && max.x - min.x > 240.0 {
            f.text_px(Vec2::new(max.x - 8.0, min.y + 6.0 + size + 4.0), "drag to turn", size - 1.0, pal::DIM.a(0.8), Align2::RIGHT_TOP);
        }
    }

    /// What the newest draw and the pile come to, in a few lines `room` pixels wide.
    fn summary(&self, room: f32) -> String {
        let s = self.setup;
        let landed = self.landed();
        let count = landed.len();
        let mean = st::mean(&landed);
        let var = st::variance(&landed);
        let these = if count == 0 { String::new() } else { format!("{} draw{} so far", num_count(count), if count == 1 { "" } else { "s" }) };
        match s.mode {
            Mode::Squares => {
                let df = s.df();
                if df == 0 {
                    return "One value is its own mean: its distance from it is 0, and nothing is left to measure a spread with. No degrees of freedom."
                        .to_string();
                }
                let mut out = String::new();
                // the newest draw's sum, written out where it is short
                let truth = &self.story_goal.1;
                // (where there is room for the sum on a line)
                if truth.len() == s.n + 1 && s.n <= 4 && room >= 200.0 {
                    let z = &truth[..s.n];
                    let centre = if s.from_mean { z.iter().sum::<f32>() / s.n as f32 } else { 0.0 };
                    let terms: Vec<String> = z
                        .iter()
                        .map(|v| {
                            let d = (v - centre) as f64;
                            if d < 0.0 {
                                format!("({})^2", num_sig(d, 3))
                            } else {
                                format!("{}^2", num_sig(d, 3))
                            }
                        })
                        .collect();
                    let total: f32 = z.iter().map(|v| (v - centre) * (v - centre)).sum();
                    let from = if s.from_mean { r"distances from $\bar x$" } else { "values" };
                    out += &format!("This draw's {from}, squared and added: ${} = {}$. ", terms.join(" + "), num_sig(total as f64, 3));
                }
                if count > 0 {
                    out += &format!("{these}: mean {}, variance {}. ", num_sig(mean, 3), num_sig(var, 3));
                }
                out += &format!("The curve's mean and variance: $\\nu = {df}$ and $2\\nu = {}$.", 2 * df);
                if s.from_mean {
                    out += &format!(" Measured from $\\bar x$, the sums lose one degree: {df}, not $n = {}$.", s.n);
                }
                if let Some((lo, hi)) = self.limits() {
                    let outside = landed.iter().filter(|v| **v < lo || **v > hi).count();
                    if count > 0 {
                        out += &format!(" Beyond the 95 % limits: {} of them ({}).", num_count(outside), percent(outside as f64 / count as f64));
                    }
                }
                if s.shape != Shape::Bell && s.n >= 2 {
                    out += &format!(
                        " For {}, $\\kappa = {}$: the spread of $s^2$ is {} times a bell's.",
                        s.shape.name(),
                        num_short(s.shape.kurtosis(), 3),
                        num_sig(s2_spread_ratio(s.n, s.shape.kurtosis()), 3)
                    );
                }
                out
            }
            Mode::Ratio => {
                let mut out = String::new();
                if count > 0 {
                    let mut sorted = landed.clone();
                    sorted.sort_by(f64::total_cmp);
                    let median = st::quantile_sorted(&sorted, 0.5);
                    let apart = landed.iter().filter(|v| **v > 2.0 || **v < 0.5).count();
                    out += &format!(
                        "{these}: median {}; more than twice apart (above 2 or under ½): {}. ",
                        num_sig(median, 3),
                        percent(apart as f64 / count as f64)
                    );
                }
                if let Some((lo, hi)) = self.limits() {
                    let outside = landed.iter().filter(|v| **v < lo || **v > hi).count();
                    if count > 0 {
                        out += &format!("The test of equal variances at 5 % rejects {} of them. ", percent(outside as f64 / count as f64));
                    }
                }
                out
            }
            Mode::Counts => {
                let mut out = String::new();
                if let Some(e) = self.exact() {
                    let name = if s.g { "$G$" } else { "$X^2$" };
                    out += &format!(
                        "Exactly, over all {} tables of {} throws: {name} is beyond the 5 % point {} of the time, and the largest gap between its cumulative curve and the chi-square's is {}.",
                        num_count((s.throws + 1) * (s.throws + 2) / 2),
                        s.throws,
                        percent(e.beyond),
                        num_sig(e.gap, 2)
                    );
                }
                if count > 0 {
                    let beyond = Law::upper_quantile(&chi2(2.0), 0.05);
                    let share = landed.iter().filter(|v| **v > beyond).count() as f64 / count as f64;
                    out += &format!(" In these {}: {}.", num_count(count), percent(share));
                }
                out
            }
        }
    }

    fn readouts(&mut self, ui: &mut egui::Ui) {
        let s = self.setup;
        match s.mode {
            Mode::Squares => {
                let df = s.df();
                ui::readout(ui, r"degrees of freedom $\nu$", df.to_string());
                if df > 0 {
                    let law = chi2(df as f64);
                    ui::readout(ui, r"mean $\nu$, variance $2\nu$", format!("{}, {}", df, 2 * df));
                    ui::readout(ui, r"skewness $\sqrt{8/\nu}$", num_sig(Law::skewness(&law).unwrap_or(f64::NAN), 3));
                    ui::readout(ui, "largest gap to the bell", num_sig(self.gap((df, 0)), 2));
                    if s.limits {
                        if let Some((lo, hi)) = self.limits() {
                            ui::readout(ui, "95 % between", format!("{} and {}", num_sig(lo, 3), num_sig(hi, 3)));
                        }
                    }
                }
            }
            Mode::Ratio => {
                let law = f_law(s.d1 as f64, s.d2 as f64);
                ui::readout(ui, r"$d_1$, $d_2$", format!("{}, {}", s.d1, s.d2));
                ui::readout(ui, r"mean $d_2/(d_2 - 2)$", Law::mean(&law).map_or("none (no mean below 3)".to_string(), |m| num_sig(m, 3)));
                ui::readout(ui, "median", num_sig(Law::median(&law), 3));
                ui::readout(ui, r"gap to $\chi^2_{d_1}/d_1$", num_sig(self.gap((s.d1, s.d2)), 2));
            }
            Mode::Counts => {
                if let Some(e) = self.exact() {
                    ui::readout(ui, "beyond the 5 % point, exactly", percent(e.beyond));
                    ui::readout(ui, "largest gap to the curve", num_sig(e.gap, 2));
                }
            }
        }
        let landed = self.landed();
        if !landed.is_empty() {
            ui::readout(ui, "draws so far", num_count(landed.len()));
            ui::readout(ui, "their mean", num_sig(st::mean(&landed), 3));
        }
    }
}

/// The height of a line through `points` (in rising x) at x, between the two points
/// either side; None outside them.
fn between(points: &[(f64, f64)], x: f64) -> Option<f64> {
    let i = points.windows(2).position(|w| w[0].0 <= x && x <= w[1].0)?;
    let (a, b) = (points[i], points[i + 1]);
    let t = if b.0 > a.0 { (x - a.0) / (b.0 - a.0) } else { 0.0 };
    Some(a.1 + (b.1 - a.1) * t)
}

/// A point of up to three values, less their mean: its projection into the plane (or
/// line) where the coordinates add up to 0.
fn centred(p: [f32; 3], n: usize) -> [f32; 3] {
    let n = n.clamp(1, 3);
    let mean = p[..n].iter().sum::<f32>() / n as f32;
    [0, 1, 2].map(|k| if k < n { p[k] - mean } else { 0.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// |a − b| within tol of |b|.
    fn rel(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs()
    }

    /// An experiment as its button sets it up, with its pile made to the end.
    fn run(k: usize) -> ChiSqF {
        let mut s = ChiSqF::create();
        s.set_up(k);
        s.finish();
        s
    }

    /// The largest gap between a sample's cumulative curve and a law's.
    fn ks(sample: &[f64], law: &AnyLaw) -> f64 {
        let mut v = sample.to_vec();
        v.sort_by(f64::total_cmp);
        let n = v.len() as f64;
        v.iter()
            .enumerate()
            .map(|(i, &x)| {
                let c = Law::cdf(law, x);
                (c - i as f64 / n).abs().max((c - (i + 1) as f64 / n).abs())
            })
            .fold(0.0, f64::max)
    }

    /// The chi-square is the gamma of shape ν/2 and rate 1/2, its moments are ν, 2ν,
    /// √(8/ν) and 12/ν (against quadrature), with 2 degrees it is the exponential of
    /// mean 2, and two independent ones add to one with the degrees added.
    #[test]
    fn the_chi_square_is_a_gamma_and_its_moments_are_the_formulas() {
        for df in [1.0, 2.0, 3.0, 7.5, 50.0] {
            let c = chi2(df);
            let g: AnyLaw = Dist::Gamma { shape: 0.5 * df, rate: 0.5 }.into();
            for x in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 40.0, 90.0] {
                assert!(rel(Law::density(&c, x), Law::density(&g, x), 1e-12), "{df} at {x}");
                assert!(close(Law::cdf(&c, x), Law::cdf(&g, x), 1e-13), "{df} at {x}");
            }
            let mean = laws::moment_by_quadrature(&c, 1, 0.0);
            let var = laws::moment_by_quadrature(&c, 2, df);
            let third = laws::moment_by_quadrature(&c, 3, df);
            let fourth = laws::moment_by_quadrature(&c, 4, df);
            assert!(rel(mean, df, 1e-9) && rel(var, 2.0 * df, 1e-9), "{df}: {mean} {var}");
            assert!(rel(third / var.powf(1.5), (8.0 / df).sqrt(), 1e-8), "{df}");
            assert!(rel(fourth / (var * var) - 3.0, 12.0 / df, 1e-7), "{df}");
            assert!(rel(Law::skewness(&c).unwrap_or(0.0), (8.0 / df).sqrt(), 1e-12));
        }
        let (dart, wait): (AnyLaw, AnyLaw) = (chi2(2.0), Dist::Exponential { rate: 0.5 }.into());
        for x in [0.01, 0.3, 1.0, 2.0, 7.0, 25.0] {
            assert!(close(Law::cdf(&dart, x), Law::cdf(&wait, x), 1e-14) && rel(Law::density(&dart, x), Law::density(&wait, x), 1e-13));
        }
        // the density of a sum is the convolution of the two densities
        let (a, b, both) = (chi2(2.0), chi2(3.0), chi2(5.0));
        for t in [0.5, 2.0, 4.5, 9.0, 16.0] {
            let conv = laws::integrate(|x| Law::density(&a, x) * Law::density(&b, t - x), 0.0, t);
            assert!(rel(conv, Law::density(&both, t), 1e-9), "{t}: {conv}");
        }
    }

    /// The F's relations: turned over it is F with the degrees swapped; with one degree
    /// above it is a t squared; its mean is d₂/(d₂ − 2); with many degrees below it tends
    /// to χ²(d₁)/d₁; and ratios of two samples' variances follow it.
    #[test]
    fn the_f_ratio_relations_hold() {
        for (d1, d2) in [(9.0, 9.0), (1.0, 4.0), (4.0, 12.0), (30.0, 3.0)] {
            let (f, turned) = (f_law(d1, d2), f_law(d2, d1));
            for x in [0.05, 0.3, 1.0, 2.5, 8.0] {
                assert!(close(Law::cdf(&f, x), Law::survival(&turned, 1.0 / x), 1e-12), "{d1} {d2} at {x}");
            }
            if d2 > 2.0 {
                assert!(rel(Law::mean(&f).unwrap_or(0.0), d2 / (d2 - 2.0), 1e-12));
                assert!(rel(laws::moment_by_quadrature(&f, 1, 0.0), d2 / (d2 - 2.0), 1e-8));
            }
        }
        // the median of F(d, d) is 1: the two estimates are equally likely to be the larger
        assert!(close(Law::median(&f_law(9.0, 9.0)), 1.0, 1e-9));
        for df in [1.0, 4.0, 9.0, 30.0] {
            let f = f_law(1.0, df);
            for y in [0.02, 0.4, 1.0, 3.0, 12.0] {
                assert!(rel(t_squared_density(df, y), Law::density(&f, y), 1e-11), "{df} at {y}");
            }
        }
        // the quick gap agrees with the library's careful one
        for (d1, d2) in [(9.0, 9.0), (9.0, 1000.0), (1.0, 4.0)] {
            let (lib, _) = laws::largest_cdf_gap(&f_law(d1, d2), &chi2_over(d1));
            assert!(close(limit_gap(d1, d2), lib, 2e-6), "{d1} {d2}: {} against {lib}", limit_gap(d1, d2));
        }
        for df in [1.0, 3.0, 50.0] {
            let (lib, _) = laws::largest_cdf_gap(&chi2(df), &bell_like(df));
            assert!(close(bell_gap(df), lib, 2e-6), "{df}: {} against {lib}", bell_gap(df));
        }
        assert!(limit_gap(9.0, 9.0) > limit_gap(9.0, 30.0) && limit_gap(9.0, 30.0) > limit_gap(9.0, 1000.0));
        // the scene's own ratios follow F(4, 12) (and not, say, F(5, 12))
        let ratios: Vec<f64> = (0..20_000)
            .map(|i| {
                let (a, b) = ratio_draw(Shape::Bell, 4, 12, 5, i);
                ratio_of(&a, &b)
            })
            .collect();
        let k = ks(&ratios, &f_law(4.0, 12.0));
        assert!(k < 0.012 && ks(&ratios, &f_law(5.0, 12.0)) > 0.02, "{k}");
    }

    /// Measured from the values' own mean the sums are chi-square with n − 1, not n;
    /// what is lost, n(x̄ − μ)², is chi-square with 1 and independent of the rest.
    #[test]
    fn sums_from_the_mean_lose_one_degree_and_the_lost_piece_is_independent() {
        for n in [3usize, 6] {
            let draws: Vec<Vec<f64>> = (0..20_000).map(|i| squares_draw(Shape::Bell, n, 11, i)).collect();
            let truth: Vec<f64> = draws.iter().map(|z| sums(z)[0]).collect();
            let rest: Vec<f64> = draws.iter().map(|z| sums(z)[1]).collect();
            let lost: Vec<f64> = draws.iter().map(|z| n as f64 * st::mean(z).powi(2)).collect();
            // the sum about μ is exactly the rest and the lost piece
            assert!(truth.iter().zip(&rest).zip(&lost).all(|((t, r), l)| close(*t, r + l, 1e-9)));
            let nf = n as f64;
            assert!(ks(&truth, &chi2(nf)) < 0.012, "{n}");
            assert!(ks(&rest, &chi2(nf - 1.0)) < 0.012 && ks(&rest, &chi2(nf)) > 0.1, "{n}");
            assert!(ks(&lost, &chi2(1.0)) < 0.012, "{n}");
            // independent: no correlation, and the rest is spread alike whether the lost
            // piece is small or large (a dependence without a slope would pass the first)
            assert!(st::correlation(&rest, &lost).abs() < 0.03, "{n}");
            let median = st::median(&lost);
            let (small, large): (Vec<f64>, Vec<f64>) = (0..rest.len()).partition_map_by(|i| lost[*i] < median, &rest);
            assert!(close(st::mean(&small), st::mean(&large), 0.08) && rel(st::variance(&small), st::variance(&large), 0.08), "{n}");
        }
        // the point of three values, less their mean, lies in the plane where they add to 0
        for i in 0..50 {
            let z = squares_draw(Shape::Bell, 3, 2, i);
            let q = centred([z[0] as f32, z[1] as f32, z[2] as f32], 3);
            assert!((q[0] + q[1] + q[2]).abs() < 1e-5);
        }
    }

    trait PartitionBy {
        fn partition_map_by(self, keep: impl Fn(&usize) -> bool, values: &[f64]) -> (Vec<f64>, Vec<f64>);
    }

    impl PartitionBy for std::ops::Range<usize> {
        fn partition_map_by(self, keep: impl Fn(&usize) -> bool, values: &[f64]) -> (Vec<f64>, Vec<f64>) {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for i in self {
                if keep(&i) {
                    a.push(values[i]);
                } else {
                    b.push(values[i]);
                }
            }
            (a, b)
        }
    }

    /// The shapes have mean 0 and variance 1 and the kurtoses said, and the spread of s²
    /// is σ⁴(2/(n − 1) + κ/n) for each, by simulation.
    #[test]
    fn the_spread_of_s2_follows_the_kurtosis() {
        for (shape, kurtosis) in [(Shape::Bell, 0.0), (Shape::Flat, -1.2), (Shape::TwoSided, 3.0), (Shape::Heavy, 6.0)] {
            let law = shape.law();
            assert!(close(laws::moment_by_quadrature(&law, 1, 0.0), 0.0, 1e-9) && close(laws::moment_by_quadrature(&law, 2, 0.0), 1.0, 1e-8), "{shape:?}");
            assert!(close(shape.kurtosis(), kurtosis, 1e-12), "{shape:?}");
            let n = 10;
            let v: Vec<f64> = (0..60_000).map(|i| st::variance(&squares_draw(shape, n, 3, i))).collect();
            let want = 2.0 / (n as f64 - 1.0) + kurtosis / n as f64;
            // (the t with 5 degrees has no eighth moment: its s² spreads raggedly)
            let tol = if shape == Shape::Heavy { 0.12 } else { 0.04 };
            assert!(close(st::mean(&v), 1.0, 0.01) && rel(st::variance(&v), want, tol), "{shape:?}: {} against {want}", st::variance(&v));
            assert!(rel(s2_spread_ratio(n, kurtosis).powi(2), want / (2.0 / (n as f64 - 1.0)), 1e-12));
        }
    }

    /// A table's two statistics exactly, against SciPy (scipy.stats and an enumeration
    /// in Python), and the simulated tables against the exact share.
    #[test]
    fn a_tables_statistics_exactly() {
        for n in [1usize, 5, 20, 200] {
            let e = counts_exact(n);
            for k in 0..2 {
                let total: f64 = e[k].atoms.iter().map(|a| a.1).sum();
                assert!(close(total, 1.0, 1e-12), "{n}: {total}");
                assert!(e[k].atoms.windows(2).all(|w| w[0].0 < w[1].0));
            }
        }
        for (n, x_beyond, x_gap, g_beyond, g_gap) in [
            (5usize, 0.0396, 0.2155, 0.0760, 0.2701),
            (20, 0.0447, 0.0714, 0.0688, 0.0816),
            (100, 0.0486, 0.0244, 0.0501, 0.0239),
            (200, 0.0489, 0.0151, 0.0507, 0.0139),
        ] {
            let e = counts_exact(n);
            assert!(close(e[0].beyond, x_beyond, 6e-5) && close(e[0].gap, x_gap, 6e-5), "{n}: {} {}", e[0].beyond, e[0].gap);
            assert!(close(e[1].beyond, g_beyond, 6e-5) && close(e[1].gap, g_gap, 6e-5), "{n}: {} {}", e[1].beyond, e[1].gap);
        }
        let point = Law::upper_quantile(&chi2(2.0), 0.05);
        let e = counts_exact(20);
        let k = 40_000;
        for g in [false, true] {
            let hits = (0..k)
                .filter(|&i| {
                    let o = table_draw(20, 9, i);
                    (if g { g_stat(o) } else { pearson(o) }) > point
                })
                .count();
            let want = e[g as usize].beyond;
            assert!((hits as f64 / k as f64 - want).abs() < 3.5 * (want * (1.0 - want) / k as f64).sqrt(), "{g}: {hits}");
        }
    }

    /// The table of coverage agrees with an independent simulation (NumPy, 40 000
    /// samples a cell) within its own noise.
    #[test]
    fn the_coverage_table_agrees_with_numpy() {
        let mut c = Coverage::new();
        c.work(None);
        assert!(c.done());
        let numpy = [
            (0, 0, 0.9511, 0.0508),
            (0, 1, 0.9501, 0.0491),
            (1, 0, 0.9927, 0.0107),
            (1, 1, 0.9972, 0.0030),
            (2, 0, 0.8412, 0.1604),
            (2, 1, 0.8003, 0.1971),
            (3, 0, 0.8718, 0.1287),
            (3, 1, 0.8075, 0.1923),
        ];
        for (s, j, cover, alarm) in numpy {
            let (c_, a_) = c.shares(s, j).unwrap_or((f64::NAN, f64::NAN));
            let se = |p: f64| (p * (1.0 - p) / COVER_RUNS as f64 + p * (1.0 - p) / 40_000.0).sqrt();
            assert!((c_ - cover).abs() < 3.5 * se(cover), "{:?} n = {}: cover {c_} against {cover}", SHAPES[s], COVER_N[j]);
            assert!((a_ - alarm).abs() < 3.5 * se(alarm), "{:?} n = {}: alarms {a_} against {alarm}", SHAPES[s], COVER_N[j]);
        }
    }

    /// The shower: draws made faster and faster, landing in order, all of them by its
    /// end; the rows it shows are among those made, newest first, at most so often.
    #[test]
    fn the_shower_makes_draws_faster_and_lands_them_in_order() {
        let mut sh = Shower::new();
        assert_eq!(sh.made(), 1);
        let (mut last_made, mut last_landing) = (0, 0.0);
        let mut frames = 0;
        while sh.busy() {
            sh.advance(1.0 / 60.0);
            frames += 1;
            assert!(sh.made() >= last_made && sh.landing() >= last_landing);
            assert!(sh.landing() <= sh.made() as f64);
            (last_made, last_landing) = (sh.made(), sh.landing());
            let rows = sh.rows(5);
            assert!(rows.windows(2).all(|w| w[0] > w[1]) && rows.iter().all(|&i| i < sh.made()));
            assert!(frames < 60 * 30);
        }
        assert!(sh.ended() && sh.made() == PILE && sh.landing() == PILE as f64);
        // about sixteen seconds, the first draws one by one
        assert!((14.0..18.0).contains(&Shower::end()), "{}", Shower::end());
        assert!(Shower::time_of(1) > 0.5 && Shower::time_of(PILE) - Shower::time_of(PILE - 1) < 0.002);
        // the rows come at most every ROW_GAP seconds
        let rows = sh.rows(50);
        assert!(rows.windows(2).all(|w| Shower::time_of(w[0]) - Shower::time_of(w[1]) > 0.5 * ROW_GAP));
        // paused, nothing moves
        let mut paused = Shower::new();
        paused.playing = false;
        paused.advance(1.0);
        assert_eq!(paused.clock, 0.0);
    }

    /// The numbers each experiment's caption says, from the scene as the button sets it up.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        let says = |k: usize, what: &str| assert!(TRIALS[k].caption.contains(what), "experiment {k} should say \"{what}\": {}", TRIALS[k].caption);
        let pile = num_count(PILE);
        // three squares: the pile's mean and variance, near 3 and 6 (within 3.5 standard errors)
        let s0 = run(0);
        let v0 = s0.landed();
        assert_eq!(v0.len(), PILE);
        let (m0, var0) = (st::mean(&v0), st::variance(&v0));
        says(0, &format!("These {pile} draws: mean {}, variance {}.", num_sig(m0, 3), num_sig(var0, 3)));
        assert!(close(m0, 3.0, 3.5 * (6.0 / PILE as f64).sqrt()) && close(var0, 6.0, 3.5 * ((252.0 - 36.0) / PILE as f64).sqrt()), "{m0} {var0}");
        says(0, &format!("skewness {}", num_sig((8.0f64 / 3.0).sqrt(), 3)));
        // one degree lost: the same draws, from their mean
        let s1 = run(1);
        assert!(s1.pile.key == s0.pile.key && s1.setup.from_mean && s1.setup.df() == 2);
        let v1 = s1.landed();
        says(1, &format!("these {pile} sums average {}, against {} measured from", num_sig(st::mean(&v1), 3), num_sig(m0, 3)));
        assert!(close(st::mean(&v1), 2.0, 3.5 * (4.0 / PILE as f64).sqrt()));
        // a bell: skewness, gaps, the pile
        let s2 = run(2);
        let v2 = s2.landed();
        says(2, &format!("skewness {}, against {}", num_sig((8.0f64 / 50.0).sqrt(), 2), num_sig((8.0f64 / 3.0).sqrt(), 3)));
        says(2, &format!("is {} ({} for three)", num_sig(bell_gap(50.0), 2), num_sig(bell_gap(3.0), 3)));
        says(2, &format!("to {} at $\\nu = 100$", num_sig(bell_gap(100.0), 2)));
        for df in [3.0, 10.0, 30.0, 50.0, 100.0] {
            let scaled = bell_gap(df) * f64::sqrt(df);
            assert!((0.18..0.20).contains(&scaled), "{df}: {scaled}");
        }
        says(2, &format!("These {pile} draws: mean {}, variance {}.", num_sig(st::mean(&v2), 4), num_sig(st::variance(&v2), 3)));
        // two estimates: the share more than twice apart, exactly and in the pile; the gaps
        let s3 = run(3);
        let v3 = s3.landed();
        let f99 = f_law(9.0, 9.0);
        let apart = Law::survival(&f99, 2.0) + Law::cdf(&f99, 0.5);
        says(3, &format!("In {} of pairs", percent(apart)));
        let measured = v3.iter().filter(|v| **v > 2.0 || **v < 0.5).count() as f64 / v3.len() as f64;
        says(3, &format!("(in these {pile}, {})", percent(measured)));
        assert!(close(measured, apart, 3.5 * (apart * (1.0 - apart) / PILE as f64).sqrt()));
        says(3, &format!("falling from {} to {} at $d_2 = 1000$", num_sig(limit_gap(9.0, 9.0), 3), num_sig(limit_gap(9.0, 1000.0), 2)));
        assert!(close(Law::median(&f99), 1.0, 1e-9));
        // a t squared: the mean 2, the pile's, the share apart
        let s4 = run(4);
        let v4 = s4.landed();
        assert!(s4.setup.d1 == 1 && s4.setup.d2 == 4 && rel(Law::mean(&f_law(1.0, 4.0)).unwrap_or(0.0), 2.0, 1e-12));
        says(4, &format!("these {pile} ratios average {}", num_sig(st::mean(&v4), 3)));
        let apart4 = v4.iter().filter(|v| **v > 2.0 || **v < 0.5).count() as f64 / v4.len() as f64;
        says(4, &format!("and {} of them are more than a factor of 2 from 1", percent(apart4)));
        // not normal: outside the limits, the spread, the table
        let s5 = run(5);
        let v5 = s5.landed();
        let (lo, hi) = s5.limits().unwrap_or((f64::NAN, f64::NAN));
        let outside = v5.iter().filter(|v| **v < lo || **v > hi).count() as f64 / v5.len() as f64;
        says(5, &format!("{} of these {pile} sums fall outside", percent(outside)));
        says(5, &format!("The spread of $s^2$ is {} times a bell's", num_sig(s2_spread_ratio(10, 3.0), 3)));
        let mut c = Coverage::new();
        c.work(None);
        let cell = |s: usize, j: usize| c.shares(s, j).unwrap_or((f64::NAN, f64::NAN));
        says(5, &format!("the limits cover {} at $n = 10$ and {} at 50", percent(cell(2, 0).0), percent(cell(2, 1).0)));
        says(5, &format!("raises {} and {} false alarms", percent(cell(2, 0).1), percent(cell(2, 1).1)));
        says(5, &format!("{} covered at $n = 10$", percent(cell(1, 0).0)));
        // (what the caption says of large samples: the spread ratio's limit, and the coverage
        // it leaves the chi-square limits with)
        let kappa = 3.0f64;
        says(5, &format!(r"= {}$ times as spread", num_sig((1.0 + kappa / 2.0).sqrt(), 3)));
        assert!((s2_spread_ratio(1_000_000, kappa) - (1.0 + kappa / 2.0).sqrt()).abs() < 1e-3);
        let sinks_to = 2.0 * st::normal_cdf(st::normal_quantile(0.975) * (2.0 / (2.0 + kappa)).sqrt()) - 1.0;
        says(5, &format!("sinks towards {}", percent(sinks_to)));
        assert!(cell(2, 1).0 < cell(2, 0).0 && cell(2, 1).0 > sinks_to);
        says(5, &format!("In the table ({} samples each)", num_count(COVER_RUNS)));
        assert!(cell(2, 1).0 < cell(2, 0).0 && cell(2, 1).1 > cell(2, 0).1 && cell(1, 0).0 > 0.99);
        // the pile and the table say the same, within their noise
        assert!(close(1.0 - outside, cell(2, 0).0, 3.5 * (0.15f64 * 0.85 / PILE as f64).sqrt()));
        // counts: exact shares and gaps for 20 and 200 throws
        let s6 = run(6);
        assert_eq!(s6.setup.throws, 20);
        let (e20, e200) = (counts_exact(20), counts_exact(200));
        says(6, &format!("all {} tables", num_count(21 * 22 / 2)));
        says(6, &format!("cumulative curves is {})", num_sig(e20[0].gap, 2)));
        says(6, &format!("passes the 5 % point {} of the time", percent(e20[0].beyond)));
        says(6, &format!("does so {} of the time", percent(e20[1].beyond)));
        says(
            6,
            &format!(
                "With 200 throws: {} and {}, the gaps {} and {}.",
                percent(e200[0].beyond),
                percent(e200[1].beyond),
                num_sig(e200[0].gap, 2),
                num_sig(e200[1].gap, 2)
            ),
        );
    }

    /// The scene opens as the first experiment sets it up.
    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let opened = ChiSqF::create();
        let mut pressed = ChiSqF::create();
        pressed.set_up(0);
        assert_eq!((opened.setup, opened.seed), (pressed.setup, pressed.seed));
    }

    /// Edges: one value measured from its own mean (no degrees of freedom), one degree
    /// above and below, the largest settings, one throw: every number finite, and the
    /// picture's words say what has happened.
    #[test]
    fn degenerate_settings_are_told_honestly() {
        let mut s = ChiSqF::create();
        s.setup = Setup { n: 1, from_mean: true, ..BASE };
        s.finish();
        assert_eq!(s.setup.df(), 0);
        assert!(s.setup.law().is_none() && s.landed().iter().all(|v| *v == 0.0));
        assert!(s.summary(300.0).contains("No degrees of freedom"));
        assert!(s.chart_title(false).contains("always 0"));
        let settings = [
            Setup { n: 1, from_mean: true, limits: true, bell: true, ..BASE },
            Setup { n: 1, ..BASE },
            Setup { n: MOST_N, bell: true, limits: true, shape: Shape::Heavy, ..BASE },
            Setup { mode: Mode::Ratio, d1: 1, d2: 1, ..BASE },
            Setup { mode: Mode::Ratio, d1: MOST_D1, d2: MOST_D2, shape: Shape::Flat, ..BASE },
            Setup { mode: Mode::Ratio, d1: 1, d2: 2, shape: Shape::Heavy, ..BASE },
            Setup { mode: Mode::Counts, throws: 1, ..BASE },
            Setup { mode: Mode::Counts, throws: MOST_THROWS, g: true, ..BASE },
        ];
        for setup in settings {
            s.setup = setup;
            s.finish();
            let goal = s.goal();
            assert!(goal.iter().all(|v| v.is_finite()) && goal[X_HI] > 0.0 && goal[Y_HI] > 0.0, "{setup:?}: {goal:?}");
            let (heights, _) = s.histogram(goal[X_HI] as f64);
            assert!(heights.iter().all(|h| h.is_finite() && *h >= 0.0), "{setup:?}");
            assert!(s.story_goal().iter().all(|v| v.is_finite()), "{setup:?}");
            assert!(!s.summary(300.0).contains('?') && !s.chart_title(true).is_empty(), "{setup:?}: {}", s.summary(300.0));
        }
        // settings beyond the controls' ranges are brought back into them
        s.setup = Setup { n: 0, d1: 0, d2: 5000, throws: 0, ..BASE };
        s.refresh();
        assert!(s.setup.n == 1 && s.setup.d1 == 1 && s.setup.d2 == MOST_D2 && s.setup.throws == 1);
    }

    /// Turned over, a pile of ratios keeps its draws, each inverted.
    #[test]
    fn a_pile_turned_over_keeps_its_draws() {
        let mut s = ChiSqF::create();
        s.set_up(3);
        s.setup.d2 = 20;
        s.finish();
        let before = s.landed();
        (s.setup.d1, s.setup.d2) = (s.setup.d2, s.setup.d1);
        s.refresh();
        let after = s.landed();
        assert_eq!(before.len(), after.len());
        assert!(before.iter().zip(&after).all(|(a, b)| close(a * b, 1.0, 1e-12)));
        assert!(ks(&after, &f_law(20.0, 9.0)) < 0.03);
    }

    /// The layout keeps everything in the window and apart, from a phone to a desktop.
    #[test]
    fn the_layout_fits_every_window() {
        for mode in MODES {
            for (w, h) in [
                (1075.0, 1000.0),
                (1100.0, 700.0),
                (1600.0, 1000.0),
                (390.0, 800.0),
                (360.0, 640.0),
                (700.0, 560.0),
                (300.0, 600.0),
                (500.0, 400.0),
                (240.0, 180.0),
            ] {
                let lay = Layout::of(Vec2::new(w, h), 40.0, mode);
                let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= 0.0 && b.x <= w + 0.5 && b.y <= h + 0.5 && a.is_finite() && b.is_finite();
                let apart = |(a, b): Rect, (c, d): Rect| b.x <= c.x || d.x <= a.x || b.y <= c.y || d.y <= a.y;
                assert!(inside(lay.chart), "{mode:?} {w}x{h}: {:?}", lay.chart);
                if lay.compact {
                    continue;
                }
                let mut boxes = vec![lay.story, lay.chart, lay.side];
                if mode == Mode::Squares {
                    boxes.push(lay.rows);
                }
                boxes.extend(lay.modes);
                boxes.extend(lay.toggles);
                boxes.extend(lay.run);
                for (i, a) in boxes.iter().enumerate() {
                    assert!(inside(*a), "{mode:?} {w}x{h}: box {i} {a:?}");
                    for b in &boxes[i + 1..] {
                        assert!(apart(*a, *b), "{mode:?} {w}x{h}: {a:?} and {b:?} overlap");
                    }
                }
                assert!(lay.chart.1.y - lay.chart.0.y > 140.0 && lay.chart.1.x - lay.chart.0.x > 200.0, "{mode:?} {w}x{h}: {:?}", lay.chart);
            }
        }
    }

    /// The picture's glides come to rest after a change.
    #[test]
    fn glides_arrive_and_stop() {
        let mut s = ChiSqF::create();
        s.finish();
        s.follow(0.016, true);
        s.follow(0.016, false);
        assert!(!s.moving);
        for k in [2, 3, 0, 5, 6, 4, 1] {
            s.set_up(k);
            s.finish();
            let mut frames = 0;
            s.follow(1.0 / 60.0, false);
            while s.moving {
                s.follow(1.0 / 60.0, false);
                frames += 1;
                assert!(frames < 400, "experiment {k} still moving");
            }
            assert!(frames > 3, "experiment {k}: {frames}");
        }
    }

    /// The numbers behind the captions (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore_numbers() {
        for k in 0..TRIALS.len() {
            let s = run(k);
            let v = s.landed();
            let mut sorted = v.clone();
            sorted.sort_by(f64::total_cmp);
            println!(
                "{k} {:<32} n {} mean {:.4} var {:.4} median {:.4} limits {:?}",
                TRIALS[k].button,
                v.len(),
                st::mean(&v),
                st::variance(&v),
                st::quantile_sorted(&sorted, 0.5),
                s.limits()
            );
            if let Some((lo, hi)) = s.limits() {
                let out = v.iter().filter(|x| **x < lo || **x > hi).count();
                println!("   outside {} = {:.4}", out, out as f64 / v.len() as f64);
            }
            if s.setup.mode == Mode::Ratio {
                let apart = v.iter().filter(|x| **x > 2.0 || **x < 0.5).count();
                println!("   apart {:.4}  exact {:.4}", apart as f64 / v.len() as f64, {
                    let l = f_law(s.setup.d1 as f64, s.setup.d2 as f64);
                    Law::survival(&l, 2.0) + Law::cdf(&l, 0.5)
                });
            }
            if s.setup.mode == Mode::Squares {
                // the other statistic of the same draws
                let other: Vec<f64> = (0..s.pile.len()).map(|i| s.pile.stats[i][1 - s.setup.from_mean as usize]).collect();
                println!("   other statistic mean {:.4} var {:.4}", st::mean(&other), st::variance(&other));
            }
        }
        for df in [1usize, 2, 3, 5, 10, 30, 50, 100] {
            println!("bell gap {df}: {:.5}  skew {:.4}", bell_gap(df as f64), (8.0 / df as f64).sqrt());
        }
        for (d1, d2) in [(9usize, 9usize), (1, 4), (9, 1000), (9, 30), (1, 1000)] {
            println!("limit gap {d1} {d2}: {:.5}", limit_gap(d1 as f64, d2 as f64));
        }
        for n in [5usize, 10, 20, 30, 50, 100, 200] {
            let e = counts_exact(n);
            println!("counts {n}: X2 beyond {:.4} gap {:.4}   G beyond {:.4} gap {:.4}", e[0].beyond, e[0].gap, e[1].beyond, e[1].gap);
        }
        let mut c = Coverage::new();
        c.work(None);
        for (k, shape) in SHAPES.iter().enumerate() {
            for j in 0..2 {
                let (cover, alarm) = c.shares(k, j).unwrap();
                println!(
                    "{shape:?} n {}: cover {cover:.4} alarms {alarm:.4}  kappa {:.3} spread x{:.3}",
                    COVER_N[j],
                    shape.kurtosis(),
                    s2_spread_ratio(COVER_N[j], shape.kurtosis())
                );
            }
        }
    }
}
