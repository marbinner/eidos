//! Extremes: the largest of many.
//!
//! Draw n values from one distribution (the source), keep the largest, and do it again:
//! the kept values pile up with a law of their own, P(M ≤ x) = F(x)ⁿ, exact for any n
//! ([`OrderStat`]). Centred and scaled, the largest of n can tend to only three shapes
//! (Gumbel, Fréchet, reversed Weibull: one family, the generalised extreme value law
//! with shape ξ), with the centring and scaling of the library ([`max_limit`], and for
//! the bell the better constants of [`normal_max_by_quantile`]). The smallest of n is
//! the largest of the negatives, with the limits reflected.
//!
//! Beside the pile, a second chart chosen by tabs: where the largest sits against n for
//! the four sources; the three limit shapes with the normalised pile and the measured
//! gap; a century of yearly maxima against the hundred-year level; thirty years fitted
//! by a Gumbel and by a Fréchet; a row of values with its records; and Gumbel noise
//! added to scores, whose largest picks each item with its softmax probability.
//!
//! Conventions (the library's): the exponential has rate 1, the bell is the standard
//! normal, the uniform runs from 0 to 1, the Pareto has P(X > x) = x^{−α} for x ≥ 1; the
//! Gumbel is exp(−e^{−(x−μ)/β}), the Fréchet exp(−(x/s)^{−α}), and the generalised
//! extreme value law exp(−(1 + ξz)^{−1/ξ}) (hydrologists and scipy write c = −ξ).

use super::plot::{self, button, even_row, fill, line_of, Axis, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::clock::Budget;
use crate::math::laws::{self, expected_records, find_root, max_limit, normal_max_by_quantile, AnyLaw, Extreme, Frechet, Gev, Gumbel, Law, OrderStat};
use crate::math::stats::{normal, unit, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "extremes",
    title: "Extremes: the largest of many",
    group: EACH,
    blurb: "The largest of many draws has laws of its own: three shapes that a maximum can settle on, how often a record falls, and what a hundred-year flood is.",
    make: |_| Box::new(Extremes::create()),
};

// ----- the sources ---------------------------------------------------------------------------

/// The distributions the values are drawn from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// Rate 1: P(X > x) = e^{−x}.
    Exponential,
    /// The standard normal.
    Bell,
    /// Every value from 0 to 1 alike.
    Uniform,
    /// P(X > x) = x^{−α} for x ≥ 1.
    Pareto,
}

const SOURCES: [Source; 4] = [Source::Exponential, Source::Bell, Source::Uniform, Source::Pareto];

/// The Pareto's tail index as the scene opens, and the range of its slider.
const ALPHA: f64 = 3.0;
const ALPHA_RANGE: [f64; 2] = [0.5, 6.0];

impl Source {
    fn index(self) -> usize {
        SOURCES.iter().position(|s| *s == self).unwrap_or(0)
    }

    /// Its button's word.
    fn word(self) -> &'static str {
        match self {
            Source::Exponential => "exponential",
            Source::Bell => "bell",
            Source::Uniform => "uniform",
            Source::Pareto => "Pareto",
        }
    }

    /// Its name with its parameters, as the panel and the charts say it.
    fn name(self, alpha: f64) -> String {
        match self {
            Source::Exponential => "exponential, mean 1".to_string(),
            Source::Bell => r"bell, mean 0, spread 1".to_string(),
            Source::Uniform => "uniform from 0 to 1".to_string(),
            Source::Pareto => format!(r"Pareto, $\alpha = {}$", num_short(alpha, 3)),
        }
    }

    fn law(self, alpha: f64) -> AnyLaw {
        match self {
            Source::Exponential => Dist::Exponential { rate: 1.0 }.into(),
            Source::Bell => Dist::Normal { mean: 0.0, sd: 1.0 }.into(),
            Source::Uniform => Dist::Uniform { lo: 0.0, hi: 1.0 }.into(),
            Source::Pareto => laws::Pareto { scale: 1.0, shape: alpha }.into(),
        }
    }

    /// One draw, by the shortest way to it.
    fn draw(self, alpha: f64, rng: &mut Rng) -> f64 {
        match self {
            Source::Exponential => -unit(rng).ln(),
            Source::Bell => normal(rng),
            Source::Uniform => unit(rng),
            Source::Pareto => unit(rng).powf(-1.0 / alpha),
        }
    }
}

/// Which of each batch is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keep {
    Largest,
    Smallest,
}

impl Keep {
    fn word(self) -> &'static str {
        match self {
            Keep::Largest => "largest",
            Keep::Smallest => "smallest",
        }
    }
}

/// The law of the kept one of n draws: P(M ≤ x) = F(x)ⁿ for the largest, P(m > x) =
/// (1 − F(x))ⁿ for the smallest, exact.
fn kept_law(law: &AnyLaw, keep: Keep, n: u32) -> OrderStat<'_, AnyLaw> {
    match keep {
        Keep::Largest => OrderStat::largest(law, n.max(1)),
        Keep::Smallest => OrderStat::smallest(law, n.max(1)),
    }
}

/// The kept value's quantile at p, exact and in closed form for any real n ≥ 1: for the
/// largest, the x with F(x) = p^{1/n} (found from its upper tail, so that it keeps its
/// digits as p^{1/n} comes near 1); for the smallest, the x with F(x) = 1 − (1 − p)^{1/n}.
fn kept_quantile(law: &AnyLaw, keep: Keep, n: f64, p: f64) -> f64 {
    match keep {
        Keep::Largest => law.upper_quantile(-(p.ln() / n).exp_m1()),
        Keep::Smallest => law.quantile(-((-p).ln_1p() / n).exp_m1()),
    }
}

// ----- the three limits ----------------------------------------------------------------------

/// Which of the three shapes a centred and scaled extreme tends to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Family {
    Gumbel,
    Frechet,
    /// For the largest: the reversed Weibull, bounded above; for the smallest, the
    /// Weibull, bounded below.
    Weibull,
}

/// A standard limit: the generalised extreme value law `gev` (for the largest), or the
/// law of minus one (`flip`, for the smallest, which is minus the largest of the negatives).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Limit {
    gev: Gev,
    flip: bool,
}

impl Limit {
    fn density(&self, z: f64) -> f64 {
        if self.flip {
            self.gev.density(-z)
        } else {
            self.gev.density(z)
        }
    }

    fn cdf(&self, z: f64) -> f64 {
        if self.flip {
            self.gev.survival(-z)
        } else {
            self.gev.cdf(z)
        }
    }

    fn quantile(&self, p: f64) -> f64 {
        if self.flip {
            -self.gev.upper_quantile(p)
        } else {
            self.gev.quantile(p)
        }
    }

    fn upper_quantile(&self, q: f64) -> f64 {
        if self.flip {
            -self.gev.quantile(q)
        } else {
            self.gev.upper_quantile(q)
        }
    }

    fn mode(&self) -> Option<f64> {
        let m = self.gev.mode()?;
        Some(if self.flip { -m } else { m })
    }

    fn mean(&self) -> Option<f64> {
        let m = self.gev.mean()?;
        Some(if self.flip { -m } else { m })
    }
}

/// The library's standard limits: the Gumbel GEV(0, 1, 0), the Fréchet of index α as
/// GEV(1, 1/α, 1/α) (that is exp(−z^{−α})), the reversed Weibull of index 1 as
/// GEV(−1, 1, −1) (that is e^{z} for z < 0).
const GUMBEL: Gev = Gev { location: 0.0, scale: 1.0, shape: 0.0 };
const REVERSED_WEIBULL: Gev = Gev { location: -1.0, scale: 1.0, shape: -1.0 };

fn frechet_limit(alpha: f64) -> Gev {
    Gev { location: 1.0, scale: 1.0 / alpha, shape: 1.0 / alpha }
}

/// The centring b and scaling a under which (kept − b)/a tends to `limit`, and which of
/// the three that is.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Norm {
    centre: f64,
    scale: f64,
    limit: Limit,
    family: Family,
}

impl Norm {
    /// The density of centre + scale × the limit: what the kept value's law is close to.
    fn density(&self, x: f64) -> f64 {
        self.limit.density((x - self.centre) / self.scale) / self.scale
    }
}

/// The library's centring and scaling for the kept one of n ≥ 2 draws (None below 2: one
/// draw is the source itself). For the largest: `max_limit` (exponential: b = ln n, a = 1;
/// uniform: b = 1, a = 1/n; Pareto: b = 0, a = n^{1/α}) and for the bell the constants by
/// its quantile, b = the level one draw exceeds with chance 1/n and a = 1/(n f(b)). For the
/// smallest, those of the largest of the negatives, reflected: the bell's by its symmetry,
/// and for the three with a lower end, the end itself and a = 1/(n f(end)), the Weibull of
/// index 1 (the exponential).
fn norming(source: Source, alpha: f64, keep: Keep, n: u32) -> Option<Norm> {
    let nf = n as f64;
    if n < 2 {
        return None;
    }
    let law = source.law(alpha);
    match keep {
        Keep::Largest => {
            let m = match source {
                Source::Bell => normal_max_by_quantile(0.0, 1.0, nf)?,
                _ => max_limit(&law, nf)?,
            };
            let family = match m.family {
                Extreme::Gumbel => Family::Gumbel,
                Extreme::Frechet { .. } => Family::Frechet,
                Extreme::ReversedWeibull { .. } => Family::Weibull,
            };
            Some(Norm { centre: m.centre, scale: m.scale, limit: Limit { gev: m.limit, flip: false }, family })
        }
        Keep::Smallest => {
            let (end, scale, gev, family) = match source {
                Source::Bell => {
                    let m = normal_max_by_quantile(0.0, 1.0, nf)?;
                    (-m.centre, m.scale, GUMBEL, Family::Gumbel)
                }
                Source::Exponential | Source::Uniform => (0.0, 1.0 / nf, REVERSED_WEIBULL, Family::Weibull),
                Source::Pareto => (1.0, 1.0 / (nf * alpha), REVERSED_WEIBULL, Family::Weibull),
            };
            Some(Norm { centre: end, scale, limit: Limit { gev, flip: true }, family })
        }
    }
}

/// The largest gap between the cumulative curve of (kept − b)/a and its limit's: on 2 000
/// points between the limit's quantiles at a millionth from each end, refined round the
/// largest. None where there is no limit (n < 2).
fn limit_gap(source: Source, alpha: f64, keep: Keep, n: u32) -> Option<f64> {
    let norm = norming(source, alpha, keep, n)?;
    let law = source.law(alpha);
    let kept = kept_law(&law, keep, n);
    let gap = |z: f64| (kept.cdf(norm.centre + norm.scale * z) - norm.limit.cdf(z)).abs();
    let (lo, hi) = (norm.limit.quantile(1e-6), norm.limit.upper_quantile(1e-6));
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return None;
    }
    let steps = 2000;
    let h = (hi - lo) / steps as f64;
    let (mut best, mut at) = (0.0f64, lo);
    for i in 0..=steps {
        let z = lo + h * i as f64;
        let g = gap(z);
        if g > best {
            best = g;
            at = z;
        }
    }
    // (a golden-section search in the step either side of the best point)
    let (mut a, mut b) = (at - h, at + h);
    let r = 0.5 * (5f64.sqrt() - 1.0);
    for _ in 0..40 {
        let (c, d) = (b - r * (b - a), a + r * (b - a));
        if gap(c) > gap(d) {
            b = d;
        } else {
            a = c;
        }
    }
    Some(best.max(gap(0.5 * (a + b))))
}

// ----- the pile ------------------------------------------------------------------------------

/// How many batches the pile is made of.
const PILE: usize = 2000;

/// When the k-th of a run of things is made: the first `slow` one by one, `gap` seconds
/// apart, then faster and faster (each `rise` seconds the rate grows e-fold), up to `most`.
#[derive(Clone, Copy, Debug)]
struct Schedule {
    slow: usize,
    gap: f64,
    ramp: f64,
    rise: f64,
    most: usize,
}

impl Schedule {
    /// The scene time (seconds from the run's start) at which the k-th (from 0) is made.
    fn time(&self, k: usize) -> f64 {
        if k < self.slow {
            k as f64 * self.gap
        } else {
            self.slow as f64 * self.gap + self.rise * (1.0 + (k - self.slow) as f64 / self.ramp).ln()
        }
    }

    /// How many are made by time t.
    fn count_by(&self, t: f64) -> usize {
        if t.is_nan() || t < 0.0 {
            return 0;
        }
        let start = self.slow as f64 * self.gap;
        let count = if t < start {
            (t / self.gap + 1e-9).floor() + 1.0
        } else {
            self.slow as f64 + (self.ramp * ((t - start) / self.rise).exp_m1() + 1e-9).floor() + 1.0
        };
        count.min(self.most as f64) as usize
    }
}

/// The batches: three one by one, 0.8 s apart, then faster until all 2 000 are in, about
/// eight seconds from the start.
const PILE_PACE: Schedule = Schedule { slow: 3, gap: 0.8, ramp: 6.0, rise: 1.0, most: PILE };
/// How long a batch's kept value waits in its batch before it falls, and how long it falls.
const HOLD: f64 = 0.3;
const FLIGHT: f64 = 0.5;
/// Once the batches come fast, the batch shown is a new one this often (seconds).
const SHOWN_EVERY: f64 = 0.25;

/// Everything the pile depends on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PileKey {
    source: Source,
    alpha: f64,
    keep: Keep,
    n: u32,
    seed: u64,
}

impl PileKey {
    fn law(&self) -> AnyLaw {
        self.source.law(self.alpha)
    }
}

/// Batches of n draws, the kept value of each, and the one batch shown.
struct Pile {
    key: PileKey,
    rng: Rng,
    /// The kept value of each batch made, in the order made.
    kept: Vec<f64>,
    /// Seconds of the scene's time since the first batch.
    clock: f64,
    /// The batch shown (its values), which one it is, and when it was made.
    shown: Vec<f64>,
    shown_batch: usize,
    shown_at: f64,
    buf: Vec<f64>,
}

impl Pile {
    fn new(key: PileKey) -> Pile {
        Pile { key, rng: Rng::new(key.seed), kept: Vec::with_capacity(PILE), clock: 0.0, shown: Vec::new(), shown_batch: 0, shown_at: f64::NEG_INFINITY, buf: Vec::new() }
    }

    /// Make the next batch and keep its largest (or smallest).
    fn make_one(&mut self) {
        let k = self.kept.len();
        if k >= PILE {
            return;
        }
        let PileKey { source, alpha, keep, n, .. } = self.key;
        self.buf.clear();
        let mut extreme = match keep {
            Keep::Largest => f64::NEG_INFINITY,
            Keep::Smallest => f64::INFINITY,
        };
        for _ in 0..n.max(1) {
            let v = source.draw(alpha, &mut self.rng);
            self.buf.push(v);
            extreme = match keep {
                Keep::Largest => extreme.max(v),
                Keep::Smallest => extreme.min(v),
            };
        }
        self.kept.push(extreme);
        let at = PILE_PACE.time(k);
        if k < PILE_PACE.slow || at - self.shown_at >= SHOWN_EVERY || k + 1 == PILE {
            std::mem::swap(&mut self.shown, &mut self.buf);
            self.shown_batch = k;
            self.shown_at = at;
        }
    }

    /// The clock `dt` seconds on, making the batches due by then while the allowance
    /// lasts (the clock waits for those it could not make).
    fn advance(&mut self, dt: f64, budget: &Budget) {
        if !self.busy() || dt.is_nan() || dt <= 0.0 {
            return;
        }
        self.clock += dt;
        let due = PILE_PACE.count_by(self.clock);
        while self.kept.len() < due && !budget.spent() {
            self.make_one();
        }
        if self.kept.len() < due {
            self.clock = self.clock.min(PILE_PACE.time(self.kept.len()) - 1e-9);
        }
    }

    /// Every batch made and landed at once (the tests; and `eidos` with no time).
    #[cfg(test)]
    fn settle(&mut self) {
        while self.kept.len() < PILE {
            self.make_one();
        }
        self.clock = PILE_PACE.time(PILE - 1) + HOLD + FLIGHT;
    }

    /// How many kept values have landed in the pile.
    fn landed(&self) -> usize {
        PILE_PACE.count_by(self.clock - HOLD - FLIGHT).min(self.kept.len())
    }

    fn busy(&self) -> bool {
        self.landed() < PILE
    }

    /// How far batch k's kept value has fallen: 0 until it starts, 1 once it has landed.
    fn fall(&self, k: usize) -> f64 {
        ((self.clock - PILE_PACE.time(k) - HOLD) / FLIGHT).clamp(0.0, 1.0)
    }
}

/// The middle of a list of numbers (None if empty).
fn median_of(values: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    Some(if v.len() % 2 == 1 { v[m] } else { 0.5 * (v[m - 1] + v[m]) })
}

// ----- what is worked out once for a setting ---------------------------------------------

/// Bins of the pile's histogram.
const BINS: usize = 40;

/// What the charts of the story need for one setting of the pile: the ranges they glide
/// to, the bins, the centring and scaling, and the gap to the limit.
#[derive(Clone, Debug)]
struct Shape {
    key: PileKey,
    /// The source's chart: x and the top of y.
    source_x: [f64; 2],
    source_top: f64,
    /// The pile's chart.
    pile_x: [f64; 2],
    pile_top: f64,
    /// Where the bins start and how wide each is (over the pile's own range).
    bin_lo: f64,
    bin_w: f64,
    norm: Option<Norm>,
    gap: Option<f64>,
    /// The kept value's median and its 5 % and 95 % quantiles (exact).
    median: f64,
    band: [f64; 2],
    /// An end of the source's values that the kept value presses against, if any.
    bound: Option<f64>,
    /// The top of the chart of the three shapes: above the tallest of them and of the
    /// kept value's law, centred and scaled.
    shapes_top: f64,
}

impl Shape {
    fn of(key: PileKey) -> Shape {
        let law = key.law();
        let (n, keep) = (key.n.max(1), key.keep);
        let kept = kept_law(&law, keep, n);
        let q = |p: f64| kept_quantile(&law, keep, n as f64, p);
        let (lo_s, hi_s) = law.support();
        // the source's chart: its bulk and the kept value's reach
        let mut a = if lo_s.is_finite() { lo_s.min(0.0) } else { law.quantile(0.002) };
        let mut b = if hi_s.is_finite() { hi_s } else { law.upper_quantile(0.002) };
        match keep {
            Keep::Largest => b = b.max(q(0.995)),
            Keep::Smallest => a = a.min(q(0.005)),
        }
        let pad = 0.03 * (b - a);
        let source_x = [a - pad, b + pad];
        let peak = |g: &dyn Fn(f64) -> f64, [x0, x1]: [f64; 2]| (0..=600).map(|i| g(x0 + (x1 - x0) * i as f64 / 600.0)).filter(|v| v.is_finite()).fold(0.0f64, f64::max);
        let source_top = (peak(&|x| law.density(x), source_x) * 1.15).max(1e-9);
        // the pile's chart: the kept value's middle 99.9 %, out to the bound it presses on
        let (mut c, mut d) = (q(0.0005), q(0.9995));
        let bound = match keep {
            Keep::Largest => hi_s.is_finite().then_some(hi_s),
            Keep::Smallest => lo_s.is_finite().then_some(lo_s),
        };
        if let Some(e) = bound {
            if keep == Keep::Largest {
                d = e;
            } else {
                c = e;
            }
        }
        if d.is_nan() || c.is_nan() || d <= c {
            d = c + 1.0;
        }
        let pad = 0.05 * (d - c);
        let pile_x = [c - pad, d + pad];
        let norm = norming(key.source, key.alpha, keep, n);
        let tallest = peak(&|x| kept.density(x), pile_x).max(norm.map_or(0.0, |m| peak(&|x| m.density(x), pile_x)));
        let pile_top = (tallest * 1.15).max(1e-9);
        let bin_w = (d - c) / BINS as f64;
        let zs = |i: usize| SHAPES_X[0] + (SHAPES_X[1] - SHAPES_X[0]) * i as f64 / 400.0;
        let mut tallest = 0.0f64;
        for (lim, _) in limits_for(key) {
            tallest = (0..=400).map(|i| lim.density(zs(i))).filter(|v| v.is_finite()).fold(tallest, f64::max);
        }
        if let Some(m) = norm {
            tallest = (0..=400).map(|i| centred_density(&kept, &m, zs(i))).filter(|v| v.is_finite()).fold(tallest, f64::max);
        }
        Shape {
            key,
            source_x,
            source_top,
            pile_x,
            pile_top,
            bin_lo: c,
            bin_w,
            norm,
            gap: limit_gap(key.source, key.alpha, keep, n),
            median: q(0.5),
            band: [q(0.05), q(0.95)],
            bound,
            shapes_top: (tallest * 1.12).clamp(0.5, 3.0),
        }
    }

    /// The histogram of these values: counts in each bin (values beyond the bins are not
    /// counted).
    fn counts(&self, values: &[f64]) -> Vec<u64> {
        let mut c = vec![0u64; BINS];
        for v in values {
            let i = ((v - self.bin_lo) / self.bin_w).floor();
            if i >= 0.0 && i < BINS as f64 {
                c[i as usize] += 1;
            }
        }
        c
    }
}

// ----- floods ----------------------------------------------------------------------------------

/// Days in a year: a year's level is the largest of 365 daily values from the source.
const DAYS: u32 = 365;
/// Years in a century.
const YEARS: usize = 100;
/// Centuries simulated for the tally of how many years in each pass the level.
const CENTURIES: usize = 2000;
/// The return period of the level: exceeded in any one year with chance 1/100.
const PERIOD: f64 = 100.0;

/// The level a year's largest passes with chance q (the law of the largest of 365 days,
/// found from its upper tail). With q drawn uniform from 0 to 1, a year's largest drawn
/// from its law.
fn year_upper(law: &AnyLaw, q: f64) -> f64 {
    // F(x)^365 = 1 − q, so S(x) = 1 − (1 − q)^{1/365}
    law.upper_quantile(-((-q).ln_1p() / DAYS as f64).exp_m1())
}

/// A year's largest of 365 daily draws, drawn day by day.
fn draw_year(source: Source, alpha: f64, rng: &mut Rng) -> f64 {
    (0..DAYS).map(|_| source.draw(alpha, rng)).fold(f64::NEG_INFINITY, f64::max)
}

/// The chance of exactly k years past the hundred-year level in a century (binomial).
fn exceed_chance(k: u32) -> f64 {
    let p = 1.0 / PERIOD;
    let b = Dist::Binomial { n: YEARS as u32, p };
    Law::density(&b, k as f64)
}

/// A century of yearly levels against the hundred-year level, and a tally over many.
struct Flood {
    key: (Source, f64, u64),
    level: f64,
    years: Vec<f64>,
    /// Centuries with 0, 1, 2, 3, and 4 or more years past the level.
    tally: [u64; 5],
    centuries: usize,
    rng: Rng,
    film: Film,
}

impl Flood {
    fn new(source: Source, alpha: f64, seed: u64) -> Flood {
        let law = source.law(alpha);
        let mut rng = Rng::new(seed);
        let years = (0..YEARS).map(|_| draw_year(source, alpha, &mut rng)).collect();
        let mut film = Film::new(YEARS as f64, 5.0);
        film.play();
        Flood { key: (source, alpha, seed), level: year_upper(&law, 1.0 / PERIOD), years, tally: [0; 5], centuries: 0, rng: Rng::new(seed ^ 0x5DEE_CE66), film }
    }

    /// Years past the level in the century shown.
    fn passed(&self) -> usize {
        self.years.iter().filter(|y| **y > self.level).count()
    }

    /// More centuries for the tally, while the allowance lasts. Each year's level is drawn
    /// from the law of the largest of 365 days (by its quantile: the same law as drawing
    /// the days, without the days).
    fn work(&mut self, budget: &Budget) {
        let law = self.key.0.law(self.key.1);
        while self.centuries < CENTURIES && !budget.spent() {
            let mut k = 0usize;
            for _ in 0..YEARS {
                if year_upper(&law, unit(&mut self.rng)) > self.level {
                    k += 1;
                }
            }
            self.tally[k.min(4)] += 1;
            self.centuries += 1;
        }
    }

    fn busy(&self) -> bool {
        self.centuries < CENTURIES || self.film.playing
    }

    /// The share of centuries tallied with k years past the level (k = 4: 4 or more).
    fn share(&self, k: usize) -> f64 {
        if self.centuries == 0 {
            0.0
        } else {
            self.tally[k.min(4)] as f64 / self.centuries as f64
        }
    }
}

// ----- thirty years and two fits --------------------------------------------------------------

/// Years in the record that is fitted.
const THIRTY: usize = 30;
/// Samples of thirty years for the summary of how far apart the two fits' levels are.
const SAMPLES: usize = 1000;

/// The Gumbel that makes these values most probable (maximum likelihood): its scale β
/// solves β = x̄ − Σ xᵢ e^{−xᵢ/β} / Σ e^{−xᵢ/β}, its location is then −β ln(Σ e^{−xᵢ/β}/n).
/// None for fewer than two values, values not all finite, or all equal.
fn fit_gumbel(x: &[f64]) -> Option<Gumbel> {
    if x.len() < 2 || x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = hi - lo;
    if span.is_nan() || span <= 0.0 {
        return None;
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    // (the weights are taken from the least value, so that none overflows)
    let score = |beta: f64| {
        let (mut sw, mut swx) = (0.0, 0.0);
        for v in x {
            let w = (-(v - lo) / beta).exp();
            sw += w;
            swx += w * v;
        }
        mean - swx / sw - beta
    };
    let beta = find_root(score, span * 1e-6, span * 10.0)?;
    let s = x.iter().map(|v| (-(v - lo) / beta).exp()).sum::<f64>() / n;
    let g = Gumbel { location: lo - beta * s.ln(), scale: beta };
    g.valid().then_some(g)
}

/// The Fréchet that makes these values most probable: if X is Fréchet(α, s), ln X is a
/// Gumbel of location ln s and scale 1/α, and the likelihoods differ by a factor that does
/// not depend on (α, s); so it is the Gumbel fit to the logarithms. None unless every
/// value is above 0.
fn fit_frechet(x: &[f64]) -> Option<Frechet> {
    if x.iter().any(|v| v.is_nan() || *v <= 0.0) {
        return None;
    }
    let logs: Vec<f64> = x.iter().map(|v| v.ln()).collect();
    let g = fit_gumbel(&logs)?;
    let f = Frechet { shape: 1.0 / g.scale, scale: g.location.exp() };
    f.valid().then_some(f)
}

/// The level a law of the yearly largest passes once in `period` years on average.
fn return_level<L: Law + ?Sized>(law: &L, period: f64) -> f64 {
    law.upper_quantile(1.0 / period)
}

/// Thirty yearly levels, the two fits, and a summary of the fits over many such records.
struct Thirty {
    key: (Source, f64, u64),
    years: Vec<f64>,
    gumbel: Option<Gumbel>,
    frechet: Option<Frechet>,
    /// The true hundred-year level.
    truth: f64,
    /// For each record of thirty years summed up so far: the Gumbel's hundred-year level
    /// and the Fréchet's.
    summary: Vec<(f64, f64)>,
    rng: Rng,
}

impl Thirty {
    fn new(source: Source, alpha: f64, seed: u64) -> Thirty {
        let law = source.law(alpha);
        let mut rng = Rng::new(seed);
        let years: Vec<f64> = (0..THIRTY).map(|_| draw_year(source, alpha, &mut rng)).collect();
        Thirty {
            key: (source, alpha, seed),
            gumbel: fit_gumbel(&years),
            frechet: fit_frechet(&years),
            years,
            truth: year_upper(&law, 1.0 / PERIOD),
            summary: Vec::with_capacity(SAMPLES),
            rng: Rng::new(seed ^ 0x2545_F491),
        }
    }

    /// More records for the summary, while the allowance lasts (each year's level drawn
    /// from the law of the largest of 365 days by its quantile).
    fn work(&mut self, budget: &Budget) {
        let law = self.key.0.law(self.key.1);
        let mut x = [0.0; THIRTY];
        while self.summary.len() < SAMPLES && !budget.spent() {
            for v in x.iter_mut() {
                *v = year_upper(&law, unit(&mut self.rng));
            }
            let g = fit_gumbel(&x).map_or(f64::NAN, |g| return_level(&g, PERIOD));
            let f = fit_frechet(&x).map_or(f64::NAN, |f| return_level(&f, PERIOD));
            self.summary.push((g, f));
        }
    }

    fn busy(&self) -> bool {
        self.summary.len() < SAMPLES
    }

    /// The two fits' hundred-year levels for the record shown.
    fn levels(&self) -> (Option<f64>, Option<f64>) {
        (self.gumbel.map(|g| return_level(&g, PERIOD)), self.frechet.map(|f| return_level(&f, PERIOD)))
    }

    /// Over the records summed up: the median of the Gumbel's level, of the Fréchet's,
    /// of the Fréchet's less the Gumbel's, and the share in which the Fréchet's is higher.
    fn summed(&self) -> Option<[f64; 4]> {
        let both: Vec<(f64, f64)> = self.summary.iter().copied().filter(|(g, f)| g.is_finite() && f.is_finite()).collect();
        if both.is_empty() {
            return None;
        }
        let g: Vec<f64> = both.iter().map(|p| p.0).collect();
        let f: Vec<f64> = both.iter().map(|p| p.1).collect();
        let d: Vec<f64> = both.iter().map(|p| p.1 - p.0).collect();
        let higher = both.iter().filter(|p| p.1 > p.0).count() as f64 / both.len() as f64;
        Some([median_of(&g)?, median_of(&f)?, median_of(&d)?, higher])
    }

    /// The largest distance between the two fits' levels over the return periods the
    /// thirty years cover (from 31/30 to 31 years).
    fn agreement(&self) -> Option<f64> {
        let (g, f) = (self.gumbel?, self.frechet?);
        let n = THIRTY as f64 + 1.0;
        let (a, b) = ((n / THIRTY as f64).ln(), n.ln());
        Some((0..=200).map(|i| (a + (b - a) * i as f64 / 200.0).exp()).map(|t| (return_level(&g, t) - return_level(&f, t)).abs()).fold(0.0, f64::max))
    }
}

// ----- records ---------------------------------------------------------------------------------

/// Values in a row.
const ROW: usize = 1000;
/// Rows from each source for the tally of records.
const ROWS: usize = 2000;

/// The places (from 0) of the records in a row: each value larger than every one before.
fn record_places(row: &[f64]) -> Vec<usize> {
    let mut best = f64::NEG_INFINITY;
    let mut out = Vec::new();
    for (i, v) in row.iter().enumerate() {
        if *v > best {
            best = *v;
            out.push(i);
        }
    }
    out
}

/// A row of values with its records, and a tally of records from each source.
struct Records {
    key: (Source, f64, u64),
    row: Vec<f64>,
    places: Vec<usize>,
    /// For each source: rows done, and the sum of their record counts.
    tally: [(usize, f64); 4],
    rngs: [Rng; 4],
    film: Film,
}

impl Records {
    fn new(source: Source, alpha: f64, seed: u64) -> Records {
        let mut rng = Rng::new(seed);
        let row: Vec<f64> = (0..ROW).map(|_| source.draw(alpha, &mut rng)).collect();
        let places = record_places(&row);
        let mut film = Film::log((ROW - 1) as f64, 6.0);
        film.play();
        Records { key: (source, alpha, seed), row, places, tally: [(0, 0.0); 4], rngs: std::array::from_fn(|i| Rng::new(seed.wrapping_mul(31).wrapping_add(i as u64 + 7))), film }
    }

    fn work(&mut self, budget: &Budget) {
        let alpha = self.key.1;
        'all: for (i, s) in SOURCES.iter().enumerate() {
            while self.tally[i].0 < ROWS {
                if budget.spent() {
                    break 'all;
                }
                let rng = &mut self.rngs[i];
                let (mut best, mut count) = (f64::NEG_INFINITY, 0.0);
                for _ in 0..ROW {
                    let v = s.draw(alpha, rng);
                    if v > best {
                        best = v;
                        count += 1.0;
                    }
                }
                self.tally[i].0 += 1;
                self.tally[i].1 += count;
            }
        }
    }

    fn busy(&self) -> bool {
        self.tally.iter().any(|t| t.0 < ROWS) || self.film.playing
    }

    /// The mean count of records per row from source i so far.
    fn mean(&self, i: usize) -> Option<f64> {
        let (rows, sum) = self.tally[i];
        (rows > 0).then(|| sum / rows as f64)
    }
}

// ----- Gumbel noise ----------------------------------------------------------------------------

/// The items and their scores as the scene opens.
const SCORES: [f64; 4] = [2.0, 1.0, 0.5, 0.0];
/// How many times the noise is drawn.
const TRIES: usize = 5000;
/// Draws one by one, 0.8 s apart, then faster: all in after about ten seconds.
const NOISE_PACE: Schedule = Schedule { slow: 5, gap: 0.8, ramp: 6.0, rise: 1.0, most: TRIES };

/// e^{sᵢ} / Σⱼ e^{sⱼ}.
fn softmax(s: &[f64]) -> Vec<f64> {
    let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = s.iter().map(|v| (v - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// A standard Gumbel number: −ln(−ln U).
fn gumbel_noise(rng: &mut Rng) -> f64 {
    -(-unit(rng).ln()).ln()
}

/// Scores, Gumbel noise added to them again and again, and how often each comes out on top.
struct Noise {
    scores: [f64; 4],
    seed: u64,
    rng: Rng,
    wins: [u64; 4],
    made: usize,
    clock: f64,
    /// The newest draw: each score with its noise, and which came out on top.
    last: [f64; 4],
    winner: Option<usize>,
}

impl Noise {
    fn new(scores: [f64; 4], seed: u64) -> Noise {
        Noise { scores, seed, rng: Rng::new(seed), wins: [0; 4], made: 0, clock: 0.0, last: scores, winner: None }
    }

    fn draw_one(&mut self) {
        let mut best = (f64::NEG_INFINITY, 0usize);
        for i in 0..4 {
            let v = self.scores[i] + gumbel_noise(&mut self.rng);
            self.last[i] = v;
            if v > best.0 {
                best = (v, i);
            }
        }
        self.wins[best.1] += 1;
        self.winner = Some(best.1);
        self.made += 1;
    }

    fn advance(&mut self, dt: f64, budget: &Budget) {
        if !self.busy() || dt.is_nan() || dt <= 0.0 {
            return;
        }
        self.clock += dt;
        let due = NOISE_PACE.count_by(self.clock);
        while self.made < due && !budget.spent() {
            self.draw_one();
        }
        if self.made < due {
            self.clock = self.clock.min(NOISE_PACE.time(self.made) - 1e-9);
        }
    }

    #[cfg(test)]
    fn settle(&mut self) {
        while self.made < TRIES {
            self.draw_one();
        }
    }

    fn busy(&self) -> bool {
        self.made < TRIES
    }

    fn share(&self, i: usize) -> f64 {
        if self.made == 0 {
            0.0
        } else {
            self.wins[i] as f64 / self.made as f64
        }
    }
}

// ----- the things to try -----------------------------------------------------------------------

/// What the second chart shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tab {
    /// Where the largest of n sits against n, for the four sources.
    Where,
    /// The three limit shapes, with the pile centred and scaled.
    Shapes,
    /// A century of yearly levels and the hundred-year level.
    Century,
    /// Thirty yearly levels fitted by a Gumbel and by a Fréchet.
    Thirty,
    /// A row of values and its records.
    Records,
    /// Gumbel noise added to scores.
    Noise,
}

const TABS: [Tab; 6] = [Tab::Where, Tab::Shapes, Tab::Century, Tab::Thirty, Tab::Records, Tab::Noise];

impl Tab {
    fn word(self) -> &'static str {
        match self {
            Tab::Where => "where it sits",
            Tab::Shapes => "three shapes",
            Tab::Century => "a century",
            Tab::Thirty => "thirty years",
            Tab::Records => "records",
            Tab::Noise => "Gumbel noise",
        }
    }

    fn index(self) -> usize {
        TABS.iter().position(|t| *t == self).unwrap_or(0)
    }
}

/// One of the "things to try": every setting its lesson depends on.
struct Trial {
    button: &'static str,
    caption: &'static str,
    source: Source,
    n: u32,
    tab: Tab,
}

const TRIALS: [Trial; 7] = [
    Trial {
        button: "the largest of 10, 100, 1000",
        caption: r"Batches of 100 exponential draws: the largest of each falls into the pile, and the pile settles under the green curve, the exact law of the largest, $P(M_{100} \le x) = F(x)^{100}$. Press $n = 10$, 100, 1000 over the pile: each tenfold $n$ moves it right by about $\ln 10 = 2.30$ (its mean goes from 2.93 to 5.19 to 7.49) and keeps its shape, with a spread of 1.24, 1.28, 1.28. In the chart of where it sits, four sources up to a million: the exponential's band soon keeps one width, the bell's narrows, the uniform's is pressed against 1, and the Pareto's widens in proportion to its middle (on its logarithmic axis, one width).",
        source: Source::Exponential,
        n: 100,
        tab: Tab::Where,
    },
    Trial {
        button: "three shapes",
        caption: r"Centre and scale the largest of $n$, $(M_n - b_n)/a_n$, and let $n$ grow: if it settles on a shape at all, the shape is one of three, a Gumbel, a Fréchet or a reversed Weibull, all in one family with a shape number $\xi$. Here the Pareto with $\alpha = 3$, whose tail falls like a power, settles on the Fréchet with $\xi = 1/3$. Press the other sources and $n$: the table gives the largest gap between each one's cumulative curve and its limit's.",
        source: Source::Pareto,
        n: 100,
        tab: Tab::Shapes,
    },
    Trial {
        button: "a bell is slow to settle",
        caption: r"The largest of 1000 bell draws, centred and scaled, against the Gumbel it tends to. The gap between their cumulative curves is 0.052 at $n = 10$, 0.027 at 100, 0.018 at 1000: it falls only like $1/\ln n$. The exponential's falls tenfold each time, 0.028, 0.0027, 0.00027. With the classical constants, $b_n$ near $\sqrt{2 \ln n}$, the bell does worse still: 0.064, 0.059, 0.048, and still 0.031 at a million.",
        source: Source::Bell,
        n: 1000,
        tab: Tab::Shapes,
    },
    Trial {
        button: "a hundred-year flood",
        caption: r"Each year's level is the largest of 365 daily exponential values, and the hundred-year level (green, 10.50) is the one a year passes with chance $1/100$. In a hundred independent years, all alike, the chance of at least one year past it is $1 - 0.99^{100} = 0.63$, not certainty; of none, 0.37; of two or more, 0.26. Below, 2 000 simulated centuries: 0.63, 0.37 and 0.26 of them.",
        source: Source::Exponential,
        n: 100,
        tab: Tab::Century,
    },
    Trial {
        button: "thirty years, two answers",
        caption: r"Thirty simulated yearly levels (each the largest of 365 exponential days), against how many years apart such levels come, fitted by maximum likelihood two ways: a Gumbel (yellow) and a Fréchet (orange). The Gumbel makes these thirty years only 1.45 times as probable as the Fréchet does, and over their span the two curves stay within 0.65 of each other. At a hundred years they part: 9.86 against 11.23 (the truth is 10.50). What the Gumbel calls a hundred-year level the Fréchet expects once in 40 years; the Fréchet's, the Gumbel expects once in 490.",
        source: Source::Exponential,
        n: 100,
        tab: Tab::Thirty,
    },
    Trial {
        button: "records",
        caption: r"A row of 1000 values; each larger than every one before it is a record (yellow). The $k$-th value is the largest of the first $k$ with chance exactly $1/k$, whatever the continuous distribution, so a row of 1000 has on average $1 + 1/2 + \dots + 1/1000 = 7.49$ records, near $\ln 1000 + 0.577$. Under the row, 2 000 rows from each of the four sources: on average 7.44, 7.37, 7.51 and 7.46 records: the same count, near enough.",
        source: Source::Exponential,
        n: 100,
        tab: Tab::Records,
    },
    Trial {
        button: "Gumbel noise picks by softmax",
        caption: r"Four scores (green), each with its own standard Gumbel noise added (cyan), and the largest of the four wins (yellow). Item $i$ wins with chance exactly $e^{s_i} / \sum_j e^{s_j}$, the softmax of the scores. Drag a score and the shares follow.",
        source: Source::Exponential,
        n: 100,
        tab: Tab::Noise,
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;
/// The seeds the experiments start from.
const SEED: u64 = 1;
const FLOOD_SEED: u64 = 3;
const THIRTY_SEED: u64 = 5;
const RECORDS_SEED: u64 = 7;
const NOISE_SEED: u64 = 11;

// ----- the scene -------------------------------------------------------------------------------

/// The gaps between the centred and scaled kept value and its limit, for each source at
/// n = 10, 100, 1000: worked out a few at a time (each takes a few thousand cumulative
/// probabilities).
const GAP_NS: [u32; 3] = [10, 100, 1000];

#[derive(Clone, Debug)]
struct Gaps {
    key: (Keep, f64),
    cells: [[Option<f64>; 3]; 4],
    done: usize,
}

impl Gaps {
    fn new(keep: Keep, alpha: f64) -> Gaps {
        Gaps { key: (keep, alpha), cells: [[None; 3]; 4], done: 0 }
    }

    fn work(&mut self, budget: &Budget) {
        while self.done < 12 && !budget.spent() {
            let (i, j) = (self.done / 3, self.done % 3);
            self.cells[i][j] = limit_gap(SOURCES[i], self.key.1, self.key.0, GAP_NS[j]);
            self.done += 1;
        }
    }
}

/// Where the largest of n sits, for one source: (log₁₀ n, its 5 % quantile, median, 95 %
/// quantile) from n = 1 to a million (for the Pareto, log₁₀ of the values).
fn where_curve(source: Source, alpha: f64) -> Vec<[f64; 4]> {
    let law = source.law(alpha);
    (0..=120)
        .map(|i| {
            let l = 6.0 * i as f64 / 120.0;
            let n = 10f64.powf(l);
            let q = |p: f64| {
                let v = kept_quantile(&law, Keep::Largest, n, p);
                if source == Source::Pareto {
                    v.log10()
                } else {
                    v
                }
            };
            [l, q(0.05), q(0.5), q(0.95)]
        })
        .collect()
}

/// The picture as drawn, gliding to where the settings put it.
#[derive(Default)]
struct Look {
    /// The source's chart (x from, x to, top), the pile's, and the three shapes' top.
    source: Glide,
    pile: Glide,
    shapes: Glide,
    /// log₁₀ n, marked on the charts of where it sits.
    mark: Glide,
    /// Where the kept value of the batch shown is (its label glides there from the last).
    kept: Glide,
    /// The newest draw of the Gumbel noise as shown (a new one at most four times a second).
    noise: Glide,
    /// The curves: the source's density, the kept value's and its limit's, and on the
    /// chart of the three shapes the kept value's centred and scaled and the three limits.
    curves: [Curve; 7],
    /// When the noise shown was last renewed (seconds of the run), and what it glides to.
    noise_at: f64,
    noise_goal: Vec<f32>,
    noise_winner: Option<usize>,
    moving: bool,
}

pub struct Extremes {
    source: Source,
    alpha: f64,
    keep: Keep,
    n: u32,
    seed: u64,
    tab: Tab,
    pile: Pile,
    shape: Shape,
    gaps: Gaps,
    wheres: (f64, Vec<Vec<[f64; 4]>>),
    flood: Flood,
    thirty: Thirty,
    records: Records,
    noise: Noise,
    seeds: [u64; 4],
    look: Look,
    /// The canvas last drawn (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
    labels: [Labels; 3],
    axes: [Axis; 4],
    /// Which score is held (Gumbel noise).
    held: Option<usize>,
}

impl Extremes {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Extremes {
        let key = PileKey { source: Source::Exponential, alpha: ALPHA, keep: Keep::Largest, n: 100, seed: SEED };
        let mut s = Extremes {
            source: key.source,
            alpha: key.alpha,
            keep: key.keep,
            n: key.n,
            seed: SEED,
            tab: Tab::Where,
            pile: Pile::new(key),
            shape: Shape::of(key),
            gaps: Gaps::new(Keep::Largest, ALPHA),
            wheres: (ALPHA, SOURCES.iter().map(|s| where_curve(*s, ALPHA)).collect()),
            flood: Flood::new(Source::Exponential, ALPHA, FLOOD_SEED),
            thirty: Thirty::new(Source::Exponential, ALPHA, THIRTY_SEED),
            records: Records::new(Source::Exponential, ALPHA, RECORDS_SEED),
            noise: Noise::new(SCORES, NOISE_SEED),
            seeds: [FLOOD_SEED, THIRTY_SEED, RECORDS_SEED, NOISE_SEED],
            look: Look::default(),
            canvas: None,
            labels: Default::default(),
            axes: Default::default(),
            held: None,
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments in `TRIALS`: every setting it depends on.
    fn set_up(&mut self, k: usize) {
        let t = &TRIALS[k.min(TRIALS.len() - 1)];
        self.source = t.source;
        self.alpha = ALPHA;
        self.keep = Keep::Largest;
        self.n = t.n;
        self.seed = SEED;
        self.tab = t.tab;
        self.seeds = [FLOOD_SEED, THIRTY_SEED, RECORDS_SEED, NOISE_SEED];
        self.held = None;
        // (a fresh pile, and fresh runs of the second chart, even where nothing changed)
        self.pile = Pile::new(self.key());
        self.flood = Flood::new(self.source, self.alpha, self.seeds[0]);
        self.thirty = Thirty::new(self.source, self.alpha, self.seeds[1]);
        self.records = Records::new(self.source, self.alpha, self.seeds[2]);
        self.noise = Noise::new(SCORES, self.seeds[3]);
        self.refresh();
    }

    fn key(&self) -> PileKey {
        PileKey { source: self.source, alpha: self.alpha, keep: self.keep, n: self.n.clamp(1, 1000), seed: self.seed }
    }

    /// Bring everything worked out from the settings up to date with them.
    fn refresh(&mut self) {
        self.alpha = self.alpha.max(ALPHA_RANGE[0]).min(ALPHA_RANGE[1]);
        self.n = self.n.clamp(1, 1000);
        let key = self.key();
        if self.pile.key != key {
            self.pile = Pile::new(key);
        }
        if self.shape.key != key {
            self.shape = Shape::of(key);
        }
        if self.gaps.key != (self.keep, self.alpha) {
            self.gaps = Gaps::new(self.keep, self.alpha);
        }
        if self.wheres.0 != self.alpha {
            self.wheres.1[Source::Pareto.index()] = where_curve(Source::Pareto, self.alpha);
            self.wheres.0 = self.alpha;
        }
        let daily = (self.source, self.alpha);
        if (self.flood.key.0, self.flood.key.1, self.flood.key.2) != (daily.0, daily.1, self.seeds[0]) {
            self.flood = Flood::new(daily.0, daily.1, self.seeds[0]);
        }
        if self.thirty.key != (daily.0, daily.1, self.seeds[1]) {
            self.thirty = Thirty::new(daily.0, daily.1, self.seeds[1]);
        }
        if self.records.key != (daily.0, daily.1, self.seeds[2]) {
            self.records = Records::new(daily.0, daily.1, self.seeds[2]);
        }
        if self.noise.seed != self.seeds[3] {
            self.noise = Noise::new(self.noise.scores, self.seeds[3]);
        }
    }

    /// The scene's time `dt` on: the pile, and the run of the chart on the right.
    fn work(&mut self, dt: f32, real_dt: f32) {
        let budget = crate::clock::frame_budget(real_dt, 0.004);
        self.pile.advance(dt as f64, &budget);
        match self.tab {
            Tab::Where => {}
            Tab::Shapes => self.gaps.work(&budget),
            Tab::Century => {
                self.flood.film.advance(dt);
                self.flood.work(&budget);
            }
            Tab::Thirty => self.thirty.work(&budget),
            Tab::Records => {
                self.records.film.advance(dt);
                self.records.work(&budget);
            }
            // (while a score is held the draws wait: they start again from the new scores
            // when it is let go)
            Tab::Noise if self.held.is_some() => {}
            Tab::Noise => self.noise.advance(dt as f64, &budget),
        }
    }

    fn busy(&self) -> bool {
        self.pile.busy()
            || match self.tab {
                Tab::Where => false,
                Tab::Shapes => self.gaps.done < 12,
                Tab::Century => self.flood.busy(),
                Tab::Thirty => self.thirty.busy(),
                Tab::Records => self.records.busy(),
                Tab::Noise => self.noise.busy(),
            }
    }

    /// Everything run to its end at once (the tests of this file).
    #[cfg(test)]
    fn settle(&mut self) {
        self.pile.settle();
        let budget = Budget::new(1e9);
        self.gaps.work(&budget);
        self.flood.work(&budget);
        self.flood.film.seek(YEARS as f64);
        self.flood.film.pause();
        self.thirty.work(&budget);
        self.records.work(&budget);
        self.records.film.seek(ROW as f64);
        self.records.film.pause();
        self.noise.settle();
    }

    /// Start the pile again from a new seed.
    fn draw_again(&mut self) {
        self.seed = self.seed.wrapping_add(1);
        self.refresh();
    }

    /// What the picture glides to.
    fn follow(&mut self, dt: f32, snap: bool) {
        let dt = if snap { 1e6 } else { dt };
        let s = &self.shape;
        let mut moving = self.look.source.follow(&[s.source_x[0] as f32, s.source_x[1] as f32, s.source_top as f32], dt, false);
        moving |= self.look.pile.follow(&[s.pile_x[0] as f32, s.pile_x[1] as f32, s.pile_top as f32], dt, false);
        moving |= self.look.shapes.follow(&[s.shapes_top as f32], dt, false);
        moving |= self.look.mark.follow(&[(self.n.max(1) as f32).log10()], dt, false);
        let ext = self.shown_extreme();
        if ext.is_finite() {
            moving |= self.look.kept.follow(&[ext as f32], dt, false);
        }
        // (the noise shown is renewed with each draw while they come slowly, and four
        // times a second once they come fast, gliding to each)
        let nz = &self.noise;
        let fresh = self.look.noise_goal.len() != 4 || nz.made <= NOISE_PACE.slow || !nz.busy() || !(nz.clock - self.look.noise_at < SHOWN_EVERY && nz.clock >= self.look.noise_at);
        if fresh {
            self.look.noise_at = nz.clock;
            self.look.noise_goal = nz.last.iter().map(|v| *v as f32).collect();
            self.look.noise_winner = nz.winner;
        }
        let goal = self.look.noise_goal.clone();
        moving |= self.look.noise.follow(&goal, dt, false);
        // the curves, at the ranges as drawn
        let key = self.key();
        let law = key.law();
        let kept = kept_law(&law, key.keep, key.n);
        let norm = self.shape.norm;
        let (sl, pl) = (&self.look.source, &self.look.pile);
        let (sx, stop) = ([sl.get(0) as f64, sl.get(1) as f64], sl.get(2) as f64);
        let (px, ptop) = ([pl.get(0) as f64, pl.get(1) as f64], pl.get(2) as f64);
        let c = &mut self.look.curves;
        moving |= c[0].follow(|x| law.density(x), sx, 3.0 * stop, dt);
        moving |= c[1].follow(|x| kept.density(x), px, 3.0 * ptop, dt);
        moving |= c[2].follow(|x| norm.map_or(f64::NAN, |m| m.density(x)), px, 3.0 * ptop, dt);
        if self.tab == Tab::Shapes {
            let top = 3.0 * self.look.shapes.get(0) as f64;
            moving |= c[3].follow(|z| norm.map_or(f64::NAN, |m| centred_density(&kept, &m, z)), SHAPES_X, top, dt);
            for (i, (lim, _)) in limits_for(key).iter().enumerate() {
                moving |= c[4 + i].follow(|z| lim.density(z), SHAPES_X, top, dt);
            }
        }
        self.look.moving = moving && !snap;
    }

    fn limits(&self) -> [(Limit, Family); 3] {
        limits_for(self.key())
    }
}

/// The three standard limits for the kept value (reflected for the smallest), and which
/// family each is; the Fréchet's index the Pareto's (3 for the other sources).
fn limits_for(key: PileKey) -> [(Limit, Family); 3] {
    let flip = key.keep == Keep::Smallest;
    let alpha = if key.source == Source::Pareto { key.alpha } else { ALPHA };
    [
        (Limit { gev: GUMBEL, flip }, Family::Gumbel),
        (Limit { gev: frechet_limit(alpha), flip }, Family::Frechet),
        (Limit { gev: REVERSED_WEIBULL, flip }, Family::Weibull),
    ]
}

/// The density of the kept value centred and scaled, (kept − b)/a, at z.
fn centred_density(kept: &OrderStat<'_, AnyLaw>, norm: &Norm, z: f64) -> f64 {
    kept.density(norm.centre + norm.scale * z) * norm.scale
}

/// How many places a curve that glides is drawn through.
const CURVE_POINTS: usize = 241;

/// A curve through values at evenly spaced places across a chart, gliding to new values
/// when what it shows changes (a new source, a new n), and fading out where it has no
/// value at all (the limit of one draw).
#[derive(Default)]
struct Curve {
    ys: Glide,
    seen: Glide,
}

impl Curve {
    /// Bring it `dt` seconds nearer to y = g(x) across `x`, its values kept within ±`cap`
    /// (a density infinite at a point runs off the chart). Says whether it is still on its way.
    fn follow(&mut self, g: impl Fn(f64) -> f64, [a, b]: [f64; 2], cap: f64, dt: f32) -> bool {
        let mut any = false;
        let ys: Vec<f32> = (0..CURVE_POINTS)
            .map(|i| {
                let y = g(a + (b - a) * i as f64 / (CURVE_POINTS - 1) as f64);
                if y.is_nan() {
                    0.0
                } else {
                    any = true;
                    y.max(-cap).min(cap) as f32
                }
            })
            .collect();
        let seen = if any { 1.0 } else { 0.0 };
        // (a curve that was not there appears where it is, fading in, without gliding up)
        if self.seen.shown.first().is_none_or(|s| *s == 0.0) {
            self.ys.snap(&ys);
        }
        self.ys.follow(&ys, dt, false) | self.seen.follow(&[seen], dt, false)
    }

    /// Its points, across `x` (the chart's range as drawn).
    fn points(&self, [a, b]: [f64; 2]) -> Vec<(f64, f64)> {
        let n = self.ys.shown.len();
        self.ys.shown.iter().enumerate().map(|(i, y)| (a + (b - a) * i as f64 / (n.max(2) - 1) as f64, *y as f64)).collect()
    }

    fn alpha(&self) -> f32 {
        self.seen.get(0).clamp(0.0, 1.0)
    }

    fn draw(&self, f: &mut Frame, p: &Plot, width: f32, color: Color) {
        let c = color.a(color.0[3] as f32 / 255.0 * self.alpha());
        p.path_even(f, CURVES, self.points(p.x), CURVE_POINTS - 1, width, c);
    }
}

/// The range of the chart of the three shapes, in the centred and scaled units.
const SHAPES_X: [f64; 2] = [-4.0, 5.0];

// ----- where things go -----------------------------------------------------------------------

/// Where everything goes on a canvas (logical pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Text sizes: titles, small print.
    text: f32,
    small: f32,
    /// The buttons of the sources, of n and of the tabs.
    sources: [Rect; 4],
    ns: [Rect; 3],
    tabs: [Rect; 6],
    /// The source's chart and the pile's (the rectangles the data fill).
    source: Rect,
    pile: Rect,
    /// The room for the chart the tabs choose (everything of it, its axes too).
    second: Rect,
    /// Too small a canvas for the charts.
    compact: bool,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 820.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (13.0, 12.0) };
        let side = if narrow { 8.0 } else { 16.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 10.0 };
        let bh = if narrow { 22.0 } else { 24.0 };
        let lay = if narrow {
            let free = (view.y - top).max(0.0);
            let sources = even_row(4, side, view.x - side, top, bh, 5.0);
            // the source's chart, its title over it and its numbers under it
            let s0 = top + bh + 42.0;
            let hs = (free * 0.10).clamp(40.0, 100.0);
            let source = (Vec2::new(side + 32.0, s0), Vec2::new(view.x - side - 6.0, s0 + hs));
            // the pile's title and the buttons of n on one row, then the chart
            let ny = source.1.y + 22.0;
            let nw = 52.0;
            let ns = even_row(3, view.x - side - 3.0 * nw - 8.0, view.x - side, ny, bh, 4.0);
            let p0 = ny + bh + 34.0;
            let hp = (free * 0.19).clamp(60.0, 190.0);
            let pile = (Vec2::new(side + 32.0, p0), Vec2::new(view.x - side - 34.0, p0 + hp));
            let ty = pile.1.y + 36.0;
            let r1 = even_row(3, side, view.x - side, ty, bh, 5.0);
            let r2 = even_row(3, side, view.x - side, ty + bh + 4.0, bh, 5.0);
            let tabs = [r1[0], r1[1], r1[2], r2[0], r2[1], r2[2]];
            let second = (Vec2::new(side, ty + 2.0 * bh + 10.0), Vec2::new(view.x - side, view.y - 4.0));
            Layout { view, narrow, text, small, sources: four(&sources), ns: three(&ns), tabs, source, pile, second, compact: false }
        } else {
            let split = (view.x * 0.47).round();
            let (l0, l1) = (side, split - 14.0);
            let (r0, r1) = (split + 14.0, view.x - side);
            let sources = even_row(4, l0, l0 + (l1 - l0).min(4.0 * 104.0 + 18.0), top, bh, 6.0);
            let one_row = r1 - r0 >= 6.0 * 92.0 + 30.0;
            let tabs = if one_row {
                let r = even_row(6, r0, r1, top, bh, 6.0);
                [r[0], r[1], r[2], r[3], r[4], r[5]]
            } else {
                let a = even_row(3, r0, r1, top, bh, 6.0);
                let b = even_row(3, r0, r1, top + bh + 5.0, bh, 6.0);
                [a[0], a[1], a[2], b[0], b[1], b[2]]
            };
            let free = (view.y - top).max(0.0);
            let s0 = top + bh + 52.0;
            let hs = (free * 0.25).clamp(60.0, 280.0);
            let source = (Vec2::new(l0 + 44.0, s0), Vec2::new(l1 - 8.0, s0 + hs));
            let ny = source.1.y + 36.0;
            let ns = even_row(3, l1 - 3.0 * 76.0 - 8.0, l1, ny, bh, 4.0);
            let p0 = ny + bh + 52.0;
            let pile = (Vec2::new(l0 + 44.0, p0), Vec2::new(l1 - 40.0, (view.y - 46.0).max(p0 + 1.0)));
            let below_tabs = tabs[5].1.y + 8.0;
            let second = (Vec2::new(r0, below_tabs), Vec2::new(r1, view.y - 8.0));
            Layout { view, narrow, text, small, sources: four(&sources), ns: three(&ns), tabs, source, pile, second, compact: false }
        };
        let h = |r: Rect| r.1.y - r.0.y;
        let w = |r: Rect| r.1.x - r.0.x;
        let compact = h(lay.source) < 36.0 || h(lay.pile) < 50.0 || h(lay.second) < 140.0 || w(lay.pile) < 120.0 || w(lay.second) < 200.0;
        Layout { compact, ..lay }
    }
}

/// The first four rectangles of a row (empty ones if there are fewer).
fn four(r: &[Rect]) -> [Rect; 4] {
    std::array::from_fn(|i| r.get(i).copied().unwrap_or((Vec2::ZERO, Vec2::ZERO)))
}

/// The first three rectangles of a row.
fn three(r: &[Rect]) -> [Rect; 3] {
    std::array::from_fn(|i| r.get(i).copied().unwrap_or((Vec2::ZERO, Vec2::ZERO)))
}

/// A filled disc on the screen (falling points: many come and go in a frame, which a
/// batch of dots would take for one another).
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

/// A curve across a chart as a dashed line, on as many points always (a point beyond the
/// chart pressed against its edge), in the dashed batch of `MARKS`: drawn over a solid
/// curve it lies on, both can be seen.
fn dashed_curve(f: &mut Frame, p: &Plot, curve: &Curve, width: f32, color: Color) {
    let (lo, hi) = p.rect;
    let color = color.a(color.0[3] as f32 / 255.0 * curve.alpha());
    let pts: Vec<(Vec3, Color)> = curve
        .points(p.x)
        .into_iter()
        .map(|(x, y)| {
            let at = p.at(x, y);
            let (at, c) = if at.is_finite() { (at.max(lo).min(hi), color) } else { (lo, Color::CLEAR) };
            (f.hud(at), c)
        })
        .collect();
    let batch = plot::apart(f, MARKS, true);
    batch.brk();
    for (at, c) in pts {
        batch.push(at, width, c);
    }
    batch.brk();
}

/// The first of these texts that fits in `room` pixels at this size (the last if none
/// does).
fn fitting(f: &Frame, options: &[String], room: f32, size: f32) -> String {
    options.iter().find(|t| f.text_size(t, size).x <= room).or(options.last()).cloned().unwrap_or_default()
}

/// A chart's title, the longest of these that fits over it.
fn title(f: &mut Frame, p: &Plot, options: &[String], size: f32) {
    let t = fitting(f, options, p.width() + 30.0, size);
    p.title(f, &t, size);
}

/// Lines of text, each in its colour, from the top-left corner down; returns the height used.
fn lines(f: &mut Frame, at: Vec2, rows: &[(String, Color)], size: f32) -> f32 {
    let mut y = at.y;
    for (text, color) in rows {
        f.text_px(Vec2::new(at.x, y), text.as_str(), size, *color, Align2::LEFT_TOP);
        y += size + 5.0;
    }
    y - at.y
}

/// A number to three figures, between dollars.
fn n3(v: f64) -> String {
    format!("${}$", num_sig(v, 3))
}

/// A level, to two decimals, between dollars.
fn lv(v: f64) -> String {
    format!("${}$", num(v, 2))
}

/// A share as a percentage, whole.
fn pct(v: f64) -> String {
    format!("{} %", num(100.0 * v, 0))
}

/// The value at x of a curve tabulated at evenly spaced points from `x0` (`step` apart).
fn tabled(points: &[[f64; 4]], j: usize, x: f64) -> f64 {
    if points.len() < 2 {
        return f64::NAN;
    }
    let (x0, step) = (points[0][0], points[1][0] - points[0][0]);
    let h = ((x - x0) / step).max(0.0).min((points.len() - 1) as f64);
    // (the last point is the end of the last piece, at its share 1)
    let i = (h.floor() as usize).min(points.len() - 2);
    let t = h - i as f64;
    points[i][j] + (points[i + 1][j] - points[i][j]) * t
}

/// Kinds of line of this scene's own.
const LEADERS: [u8; 3] = [OWN, OWN + 1, OWN + 2];
const SCALE: u8 = OWN + 3;
/// Dot batches: the thirty years, the row of values, its records, the noisy scores.
const YEAR_DOTS: u8 = 0;
const ROW_DOTS: u8 = 1;
const RECORD_DOTS: u8 = 2;
const NOISE_DOTS: u8 = 3;

/// Dots at fixed places, each seen as much as its share says (0 to 1), in dot batch `k`:
/// a dot comes and goes by fading where it stands, so the batch keeps its count and
/// nothing jumps (one beyond the chart is unseen against its edge).
fn dots_seen(f: &mut Frame, p: &Plot, k: u8, pts: &[(f64, f64, f32)], size: f32, color: Color) {
    let (lo, hi) = p.rect;
    let alpha = color.0[3] as f32 / 255.0;
    let placed: Vec<(Vec3, Color)> = pts
        .iter()
        .map(|&(x, y, seen)| {
            let at = p.at(x, y);
            let inside = at.is_finite() && plot::within(at, p.rect, 0.5);
            let at = if at.is_finite() { at.max(lo).min(hi) } else { lo };
            (f.hud(at), color.a(alpha * if inside { seen.clamp(0.0, 1.0) } else { 0.0 }))
        })
        .collect();
    let batch = plot::dot_batch(f, k);
    for (at, c) in placed {
        batch.push(at, size, c);
    }
}

impl Scene for Extremes {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.busy() || self.look.moving || self.held.is_some() || self.labels.iter().any(|l| l.gliding())
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("buttons over the picture: click    green scores of the Gumbel noise: drag")
    }

    fn link(&self) -> Option<String> {
        let opening = &TRIALS[OPENING];
        if (self.source, self.n, self.keep, self.alpha, self.tab) == (opening.source, opening.n, Keep::Largest, ALPHA, opening.tab) {
            return None;
        }
        let k = if self.keep == Keep::Largest { "max" } else { "min" };
        Some(format!("s={}&n={}&k={k}&a={}&t={}", self.source.index(), self.n, num_short(self.alpha, 3), self.tab.index()))
    }

    fn open_link(&mut self, state: &str) {
        for (name, value) in state.split('&').filter_map(|part| part.split_once('=')) {
            let number = value.trim().parse::<f64>().ok().filter(|v| v.is_finite());
            match (name, number) {
                ("s", Some(v)) if v >= 0.0 => self.source = SOURCES[(v as usize).min(3)],
                ("n", Some(v)) if v >= 1.0 => self.n = v.min(1000.0) as u32,
                ("a", Some(v)) => self.alpha = v,
                ("t", Some(v)) if v >= 0.0 => self.tab = TABS[(v as usize).min(5)],
                ("k", _) => self.keep = if value == "min" { Keep::Smallest } else { Keep::Largest },
                _ => {}
            }
        }
        self.refresh();
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(ui, r"Draw $n$ values from one distribution, keep the largest, and do it again and again: the largest values pile up with a distribution of their own. All $n$ values must be at most $x$ for the largest to be, so for independent draws $P(M_n \le x) = F(x)^n$, where $F$ is the source's cumulative curve.");
        ui::note(ui, r"Sums of many values with a finite variance, centred and scaled, tend to a bell. The largest of many, centred and scaled, has limits of its own: there are three, and they answer other questions, such as how high the highest of many floods may go, or how weak the weakest of many links may be.");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The draws");
        let mut which = self.source.index();
        if ui::choice(ui, &["exponential", "bell", "uniform", "Pareto"], &mut which) {
            self.source = SOURCES[which.min(3)];
            self.refresh();
        }
        ui::note(ui, r"The exponential has rate 1, $P(X > x) = e^{-x}$; the bell is the standard normal; the uniform runs from 0 to 1; the Pareto has $P(X > x) = x^{-\alpha}$ for $x \ge 1$ (some books add a scale $x_m$; here it is 1).");
        if self.source == Source::Pareto {
            let mut a = self.alpha as f32;
            if ui::slider(ui, r"tail index $\alpha$", &mut a, ALPHA_RANGE[0] as f32..=ALPHA_RANGE[1] as f32) {
                self.alpha = a as f64;
                self.refresh();
            }
        }
        let mut n = self.n as usize;
        if ui::slider_int_log(ui, r"$n$, draws in a batch", &mut n, 1..=1000) {
            self.n = n as u32;
            self.refresh();
        }
        let mut k = (self.keep == Keep::Smallest) as usize;
        if ui::choice(ui, &["keep the largest", "keep the smallest"], &mut k) {
            self.keep = if k == 1 { Keep::Smallest } else { Keep::Largest };
            self.refresh();
        }
        ui::note(ui, r"The smallest of many is minus the largest of their negatives: the weakest of many links. Its limits are the three shapes reflected; for lifetimes that cannot be negative, whose chance of ending by a short time $t$ grows like $t^k$, it is the Weibull with shape $k$ ($k = 1$ for the three sources here with a lower end, each with a density neither 0 nor infinite there).");
        if ui::buttons(ui, &["draw again"]).is_some() {
            self.draw_again();
        }

        ui::section(ui, "The chart on the right");
        let mut t = self.tab.index();
        if ui::choice(ui, &TABS.map(|t| t.word()), &mut t) {
            self.tab = TABS[t.min(5)];
        }
        match self.tab {
            Tab::Century | Tab::Thirty | Tab::Records => {
                ui::note(ui, "Daily values, and the row of values, come from the source chosen above.");
                if ui::buttons(ui, &["another draw"]).is_some() {
                    let i = match self.tab {
                        Tab::Century => 0,
                        Tab::Thirty => 1,
                        _ => 2,
                    };
                    self.seeds[i] = self.seeds[i].wrapping_add(100);
                    self.refresh();
                }
            }
            Tab::Noise => {
                if let Some(b) = ui::buttons(ui, &["another draw", "scores as they were"]) {
                    if b == 0 {
                        self.seeds[3] = self.seeds[3].wrapping_add(100);
                    } else {
                        self.noise = Noise::new(SCORES, self.seeds[3]);
                    }
                    self.refresh();
                }
            }
            _ => {}
        }

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, "green: the source's density; the exact law of the largest (or smallest) of $n$; on the right, true chances and levels"),
                (DATA, "cyan: one batch of draws (ticks), the pile of kept values, simulated years and rows"),
                (ESTIMATE, "yellow: the kept value of a batch as it falls; records; the Gumbel fit"),
                (OTHER, "orange: the limit law the kept value tends to; the Fréchet fit"),
                (ALARM, "pink: years past the hundred-year level"),
                (pal::WHITE, "white: the $n$ of the batches, on the charts of where the largest sits"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, r"Largest of $n$, $M_n$:", r"the greatest of $n$ independent draws from one distribution; $P(M_n \le x) = F(x)^n$. The smallest, $m_n$, has $P(m_n > x) = (1 - F(x))^n$.");
        ui::term(ui, "Centring and scaling:", r"numbers $b_n$ and $a_n$, chosen for each $n$, such that $(M_n - b_n)/a_n$ settles on a fixed shape as $n$ grows. The ones used here are under Numbers.");
        ui::term(ui, "Gumbel:", r"the limit for many sources whose tails fall faster than any power (exponential, bell, gamma, log-normal), though not for all (the Poisson's largest has no limit at all): $P(Z \le z) = \exp(-e^{-z})$. It leans right; its mean is $\gamma = 0.5772$ (Euler's constant), above its peak at 0, and its variance $\pi^2/6 = 1.645$.");
        ui::term(ui, "Fréchet:", r"the limit for tails that fall like a power, $P(X > x) \approx c\,x^{-\alpha}$: $\exp(-z^{-\alpha})$ for $z > 0$.");
        ui::term(ui, "Reversed Weibull:", r"the limit for sources bounded above whose chance of coming within $t$ of the bound behaves like $t^{\alpha}$: $\exp(-(-z)^{\alpha})$ for $z < 0$ ($\alpha = 1$ for the uniform). Turned round, the Weibull is the limit of the smallest of many lifetimes whose chance of ending by a short time $t$ grows like a power of $t$.");
        ui::term(ui, "Generalised extreme value law:", r"the three in one family, $\exp(-(1 + \xi z)^{-1/\xi})$: $\xi = 0$ the Gumbel, $\xi > 0$ the Fréchet with $\alpha = 1/\xi$, $\xi < 0$ the reversed Weibull. (scipy writes $c = -\xi$.)");
        ui::term(ui, "Greatest gap:", "the largest vertical distance between two cumulative curves: no interval's probability differs between the two laws by more than twice it.");
        ui::term(ui, "Hundred-year level:", r"the level a year's largest passes with chance $1/100$; on average, once in a hundred years, if the years are independent and alike.");
        ui::term(ui, "Record:", "a value larger than every one before it in a row.");
        ui::term(ui, "Softmax:", r"the chances $e^{s_i} / \sum_j e^{s_j}$ made from scores $s_i$: larger scores get larger chances, and they add up to 1.");

        ui::section(ui, "Numbers");
        let s = &self.shape;
        ui::readout(ui, "source", self.source.name(self.alpha));
        ui::readout(ui, "kept", format!("the {} of {}", self.keep.word(), num_count(self.n)));
        ui::readout(ui, "its median (exact)", n3(s.median));
        ui::readout(ui, "90 % of the time between", format!("{} and {}", n3(s.band[0]), n3(s.band[1])));
        let landed = self.pile.landed();
        ui::readout(ui, "batches in the pile", num_count(landed));
        if let Some(m) = median_of(&self.pile.kept[..landed]) {
            ui::readout(ui, "the pile's median", n3(m));
        }
        match s.norm {
            Some(norm) => {
                ui::readout(ui, r"centring $b_n$", n3(norm.centre));
                ui::readout(ui, r"scaling $a_n$", n3(norm.scale));
                ui::readout(ui, "limit", family_name(norm.family, self.keep, self.source, self.alpha));
                if let Some(g) = s.gap {
                    ui::readout(ui, "greatest gap to it", n3(g));
                }
            }
            None => ui::readout(ui, "limit", "none: one draw is the source itself"),
        }
        match self.tab {
            Tab::Century => {
                ui::readout(ui, "hundred-year level", lv(self.flood.level));
                ui::readout(ui, "years past it, this century", num_count(self.flood.passed()));
                ui::readout(ui, "centuries simulated", num_count(self.flood.centuries));
                ui::readout(ui, "with none past it", pct(self.flood.share(0)));
                ui::readout(ui, "with two or more", pct(1.0 - self.flood.share(0) - self.flood.share(1)));
            }
            Tab::Thirty => {
                let (g, fr) = self.thirty.levels();
                ui::readout(ui, "true hundred-year level", n3(self.thirty.truth));
                ui::readout(ui, "Gumbel's", g.map_or("no fit".to_string(), n3));
                ui::readout(ui, "Fréchet's", fr.map_or("no fit".to_string(), n3));
                if let Some([mg, mf, md, higher]) = self.thirty.summed() {
                    ui::readout(ui, "records summed up", num_count(self.thirty.summary.len()));
                    ui::readout(ui, "median Gumbel level", n3(mg));
                    ui::readout(ui, "median Fréchet level", n3(mf));
                    ui::readout(ui, "median difference", n3(md));
                    ui::readout(ui, "Fréchet's higher in", pct(higher));
                }
            }
            Tab::Records => {
                ui::readout(ui, "records in this row", num_count(self.records.places.len()));
                ui::readout(ui, "expected", n3(expected_records(ROW as u64)));
                for (i, src) in SOURCES.iter().enumerate() {
                    if let Some(m) = self.records.mean(i) {
                        ui::readout(ui, &format!("mean, {}", src.word()), n3(m));
                    }
                }
            }
            Tab::Noise => {
                let soft = softmax(&self.noise.scores);
                ui::readout(ui, "draws", num_count(self.noise.made));
                for i in 0..4 {
                    ui::readout(ui, &format!("item {}: wins, softmax", i + 1), format!("{}, {}", n3(self.noise.share(i)), n3(soft[i])));
                }
            }
            _ => {}
        }
        ui::see_also(
            ui,
            &[
                ("exponential", "the exponential and the Weibull: waiting, and the smallest of lifetimes"),
                ("heavytails", "tails that fall like a power"),
                ("normal", "the bell"),
                ("clt", "sums of many tend to a bell"),
                ("multinomial", "several outcomes, and the softmax"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0;
        self.refresh();
        let drawn = !tiny && !lay.compact;
        if drawn {
            plot::hold(f, &[AXES, CURVES, MARKS, plot::BUTTONS, LEADERS[0], LEADERS[1], LEADERS[2], SCALE], &[MARKS], &[YEAR_DOTS, ROW_DOTS, RECORD_DOTS, NOISE_DOTS]);
            self.buttons(f, &lay);
        } else {
            self.held = None;
        }
        self.work(f.dt, f.real_dt);
        let snap = self.canvas != Some(lay.view) || self.look.source.shown.is_empty();
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        if lay.compact {
            self.draw_compact(f, &lay);
            return;
        }
        let (sp, pp) = self.plots(&lay);
        self.draw_source(f, &lay, &sp);
        self.draw_pile(f, &lay, &sp, &pp);
        match self.tab {
            Tab::Where => self.draw_where(f, &lay),
            Tab::Shapes => self.draw_shapes(f, &lay),
            Tab::Century => self.draw_century(f, &lay),
            Tab::Thirty => self.draw_thirty(f, &lay),
            Tab::Records => self.draw_records(f, &lay),
            Tab::Noise => self.draw_noise(f, &lay),
        }
    }
}

/// The name of a limit, as the charts and the panel write it.
fn family_name(family: Family, keep: Keep, source: Source, alpha: f64) -> String {
    let a = if source == Source::Pareto { alpha } else { ALPHA };
    match (family, keep) {
        (Family::Gumbel, Keep::Largest) => r"Gumbel, $\xi = 0$".to_string(),
        (Family::Gumbel, Keep::Smallest) => "Gumbel, for the smallest".to_string(),
        (Family::Frechet, Keep::Largest) => format!(r"Fréchet, $\alpha = {}$", num_short(a, 3)),
        (Family::Frechet, Keep::Smallest) => "Fréchet, for the smallest".to_string(),
        (Family::Weibull, Keep::Largest) => r"reversed Weibull, $\xi = -1$".to_string(),
        (Family::Weibull, Keep::Smallest) => r"Weibull, $k = 1$ (exponential)".to_string(),
    }
}

impl Extremes {
    /// The buttons over the picture: the sources, n, and the tabs.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        for (i, s) in SOURCES.iter().enumerate() {
            if button(f, lay.sources[i], s.word(), size, self.source == *s) {
                self.source = *s;
                self.refresh();
            }
        }
        for (i, n) in GAP_NS.iter().enumerate() {
            let word = if lay.narrow { format!("${}$", n) } else { format!("$n = {}$", n) };
            if button(f, lay.ns[i], &word, size, self.n == *n) {
                self.n = *n;
                self.refresh();
            }
        }
        for (i, t) in TABS.iter().enumerate() {
            if button(f, lay.tabs[i], t.word(), size, self.tab == *t) {
                self.tab = *t;
            }
        }
    }

    /// The source's chart and the pile's, at their ranges as drawn.
    fn plots(&self, lay: &Layout) -> (Plot, Plot) {
        let (s, p) = (&self.look.source, &self.look.pile);
        (Plot::new(lay.source, [s.get(0) as f64, s.get(1) as f64], [0.0, s.get(2) as f64]), Plot::new(lay.pile, [p.get(0) as f64, p.get(1) as f64], [0.0, p.get(2) as f64]))
    }

    /// The kept value of the batch shown.
    fn shown_extreme(&self) -> f64 {
        let v = self.pile.shown.iter().copied();
        match self.keep {
            Keep::Largest => v.fold(f64::NEG_INFINITY, f64::max),
            Keep::Smallest => v.fold(f64::INFINITY, f64::min),
        }
    }

    /// The source's density, the batch shown, and its kept value until it falls.
    fn draw_source(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        let law = self.key().law();
        let size = lay.small;
        p.backing(f, 40.0, 26.0, 46.0, 10.0);
        let goal = [self.shape.source_x, [0.0, self.shape.source_top]];
        self.axes[0].x(f, p, goal[0], "", size);
        self.axes[1].y(f, p, goal[1], "density", size);
        let n = num_count(self.n);
        let draws = if self.n == 1 { "draw" } else { "draws" };
        title(f, p, &[format!("the source, {}: one batch of $n = {n}$ {draws}", self.source.name(self.alpha)), format!("{}: a batch of $n = {n}$", self.source.word()), format!("a batch of $n = {n}$")], lay.text);
        // the part of this axis the pile's chart enlarges
        let [a, b] = [self.look.pile.get(0) as f64, self.look.pile.get(1) as f64];
        let (x0, x1) = (p.px_x(a.max(p.x[0])), p.px_x(b.min(p.x[1])));
        if x1 > x0 + 0.5 {
            fill(f, (Vec2::new(x0, p.rect.0.y), Vec2::new(x1, p.rect.1.y)), DATA.a(0.035));
        }
        self.look.curves[0].draw(f, p, 2.0, TRUTH);
        // the batch: a tick for each value, fading in as it is made
        let fast = self.pile.shown_batch >= PILE_PACE.slow;
        let age = (self.pile.clock - self.pile.shown_at).max(0.0);
        let alpha = (age / 0.15).min(1.0) as f32 * if fast { 0.3 } else { 0.65 };
        let bottom = p.rect.1.y;
        for v in &self.pile.shown {
            let x = p.px_x(*v);
            if x >= p.rect.0.x && x <= p.rect.1.x {
                fill(f, (Vec2::new(x - 0.6, bottom - 10.0), Vec2::new(x + 0.6, bottom - 1.0)), DATA.a(alpha));
            }
        }
        // the batch's kept value, in full while it waits to fall (it is then drawn on its
        // way down), faint after
        let ext = self.shown_extreme();
        let waiting = self.pile.fall(self.pile.shown_batch) <= 0.0;
        let at = Vec2::new(p.px_x(ext), bottom - 15.0);
        if at.is_finite() {
            blob(f, at, 3.8, ESTIMATE.a(if waiting { 1.0 } else { 0.35 }));
        }
        let glided = if self.pile.shown.is_empty() { Vec2::NAN } else { Vec2::new(p.px_x(self.look.kept.get(0) as f64), bottom - 15.0) };
        // the names of what is drawn
        let peak_x = law.median();
        let curve_at = p.at(peak_x, law.density(peak_x));
        let mut labels = vec![
            Label::new(curve_at + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, "one draw: density $f$", TRUTH).or(curve_at + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM).key("density"),
            Label::new(glided + Vec2::new(0.0, -8.0), Align2::CENTER_BOTTOM, format!("its {}", self.keep.word()), ESTIMATE).key("kept"),
        ];
        // (what the pile's chart shows of this axis: enlarged, where it is a small part)
        let words = if b - a < 0.6 * (p.x[1] - p.x[0]) { "enlarged below" } else { "the range below" };
        let at = if x1 > x0 + 0.5 { Vec2::new(0.5 * (x0 + x1), p.rect.0.y + 4.0) } else { Vec2::NAN };
        labels.push(Label::new(at, Align2::CENTER_TOP, words, DATA.a(0.9)).key("zoom"));
        self.labels[0].place(f, p.rect, size, LEADERS[0], labels);
    }

    /// The pile: its histogram, the exact law of the kept value, its limit, and the values
    /// falling into it.
    fn draw_pile(&mut self, f: &mut Frame, lay: &Layout, sp: &Plot, p: &Plot) {
        let key = self.key();
        let law = key.law();
        let kept = kept_law(&law, key.keep, key.n);
        let size = lay.small;
        let s = self.shape.clone();
        p.backing(f, 40.0, 40.0, 46.0, 40.0);
        let m = if self.keep == Keep::Largest { "M" } else { "m" };
        let xname = format!("${m}_{{{}}}$, the {} of {}", key.n, self.keep.word(), num_count(key.n));
        self.axes[2].x(f, p, s.pile_x, &xname, size);
        self.axes[3].y(f, p, [0.0, s.pile_top], "density", size);
        let landed = self.pile.landed();
        let room = lay.ns[0].0.x - p.rect.0.x + 20.0;
        let t = fitting(f, &[format!("the {} of each batch: {} of {} so far", self.keep.word(), num_count(landed), num_count(PILE)), format!("the pile: {} of {}", num_count(landed), num_count(PILE)), format!("the pile: {}", num_count(landed))], room, lay.text);
        p.title(f, &t, lay.text);
        // the pile, its bars growing to the curve as the batches come in
        let counts = s.counts(&self.pile.kept[..landed]);
        let per = 1.0 / (PILE as f64 * s.bin_w);
        let heights: Vec<f64> = counts.iter().map(|c| *c as f64 * per).collect();
        p.histogram(f, s.bin_lo, s.bin_w, &heights, &[], DATA.a(0.45), size);
        p.count_scale(f, SCALE, per, size);
        // a tick at the foot for each value landed
        let bottom = p.rect.1.y;
        for v in &self.pile.kept[..landed] {
            let x = p.px_x(*v);
            if x >= p.rect.0.x && x <= p.rect.1.x {
                fill(f, (Vec2::new(x - 0.5, bottom - 6.0), Vec2::new(x + 0.5, bottom - 1.0)), DATA.a(0.3));
            }
        }
        // the exact law, and the limit
        self.look.curves[1].draw(f, p, 2.2, TRUTH);
        dashed_curve(f, p, &self.look.curves[2], 2.0, OTHER);
        if let Some(e) = s.bound {
            p.vline(f, MARKS, e, 1.0, pal::DIM.a(0.7), true);
        }
        // the kept values on their way down, from their batch to the pile (the newest 60)
        let made = self.pile.kept.len();
        let bar_top = |v: f64| {
            let i = ((v - s.bin_lo) / s.bin_w).floor();
            if i >= 0.0 && (i as usize) < heights.len() {
                heights[i as usize]
            } else {
                0.0
            }
        };
        let mut shown = 0;
        let mut k = made;
        while k > landed && shown < 60 {
            k -= 1;
            let fall = self.pile.fall(k);
            if fall <= 0.0 || fall >= 1.0 {
                continue;
            }
            let v = self.pile.kept[k];
            let from = Vec2::new(sp.px_x(v).max(sp.rect.0.x).min(sp.rect.1.x), sp.rect.1.y - 15.0);
            let to = Vec2::new(p.px_x(v).max(p.rect.0.x).min(p.rect.1.x), p.px_y(bar_top(v)).max(p.rect.0.y).min(bottom) - 3.0);
            let t = fall as f32;
            let across = t * t * (3.0 - 2.0 * t);
            blob(f, Vec2::new(from.x + (to.x - from.x) * across, from.y + (to.y - from.y) * t * t), 2.8, ESTIMATE);
            shown += 1;
        }
        // names
        let mode = s.median;
        let tip = p.at(mode, kept.density(mode));
        let limit_name = s.norm.map(|nm| format!("limit: {}", family_name(nm.family, self.keep, self.source, self.alpha)));
        let lim_at = s.norm.map_or(Vec2::NAN, |nm| {
            let x = s.band[1];
            p.at(x, nm.density(x))
        });
        let exact = match (self.keep, key.n) {
            (_, 1) => "exact: one draw, the source itself".to_string(),
            (Keep::Largest, n) => format!(r"exact: $P(M_{{{n}}} \le x) = F(x)^{{{n}}}$"),
            (Keep::Smallest, n) => format!("exact: $P(m_{{{n}}} > x) = (1 - F(x))^{{{n}}}$"),
        };
        let bound_at = s.bound.filter(|e| *e >= p.x[0] && *e <= p.x[1]).map_or(Vec2::NAN, |e| Vec2::new(p.px_x(e), p.rect.0.y + 0.3 * p.height()));
        let bound_words = match (self.keep, s.bound) {
            (Keep::Largest, Some(e)) => format!("the upper end, {}", num_short(e, 3)),
            (Keep::Smallest, Some(e)) => format!("the lower end, {}", num_short(e, 3)),
            _ => String::new(),
        };
        let (side, align, other) = if self.keep == Keep::Largest { (-6.0, Align2::RIGHT_CENTER, Align2::LEFT_CENTER) } else { (6.0, Align2::LEFT_CENTER, Align2::RIGHT_CENTER) };
        let labels = vec![
            Label::new(bound_at + Vec2::new(side, 0.0), align, bound_words, pal::DIM).or(bound_at - Vec2::new(side, 0.0), other).key("bound"),
            Label::new(tip + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, exact, TRUTH).or(tip + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM).leader(tip).key("exact"),
            Label::new(lim_at + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM, limit_name.unwrap_or_default(), OTHER).or(lim_at + Vec2::new(-8.0, -2.0), Align2::RIGHT_BOTTOM).leader(lim_at).key("limit"),
            Label::new(Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 6.0), Align2::RIGHT_TOP, if lay.narrow { "bars: the pile" } else { "bars: the pile, reaching the curve when all are in" }, DATA).key("pile"),
        ];
        self.labels[1].place(f, p.rect, size, LEADERS[1], labels);
    }

    /// Where the largest of n sits against n, for each source: its median and the band
    /// it falls in 90 times in 100, n from 1 to a million.
    fn draw_where(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.second;
        let size = lay.small;
        let head = if lay.narrow { "the largest of $n$: its median and its middle 90 %" } else { "where the largest of $n$ sits, $n$ from 1 to a million: its median (line) and where it falls 90 times in 100 (band)" };
        let used = wrapped_px(f, min + Vec2::new(0.0, 2.0), max.x - min.x, head, lay.text, pal::TEXT);
        let top = min.y + used + 8.0;
        let (w, h) = ((max.x - min.x) * 0.5, (max.y - top) * 0.5);
        let mark = self.look.mark.get(0) as f64;
        let landed = self.pile.landed();
        let pile_median = if self.keep == Keep::Largest && landed >= 20 { median_of(&self.pile.kept[..landed]) } else { None };
        for (i, src) in SOURCES.iter().enumerate() {
            let cell = (Vec2::new(min.x + (i % 2) as f32 * w, top + (i / 2) as f32 * h), Vec2::new(min.x + ((i % 2) + 1) as f32 * w, top + ((i / 2) + 1) as f32 * h));
            let rect = (cell.0 + Vec2::new(40.0, 24.0), cell.1 - Vec2::new(10.0, 34.0));
            let curve = &self.wheres.1[i];
            let log = *src == Source::Pareto;
            let y = match src {
                Source::Exponential => [0.0, 18.0],
                Source::Bell => [-2.0, 6.0],
                Source::Uniform => [0.0, 1.08],
                Source::Pareto => [0.0, (curve.last().map_or(2.0, |c| c[3]) * 1.08).max(0.5)],
            };
            let p = Plot::new(rect, [0.0, 6.0], y);
            if p.tiny() {
                continue;
            }
            let on = *src == self.source;
            p.backing(f, 36.0, 30.0, 22.0, 6.0);
            let mut ax = Axis::default();
            ax.log_x(f, &p, [0.0, 6.0], "$n$", size);
            let mut ay = Axis::default();
            if log {
                ay.log_y(f, &p, y, "", size);
            } else {
                ay.y(f, &p, y, "", size);
            }
            let alpha = if self.source == Source::Pareto { self.alpha } else { ALPHA };
            let name = match (src, lay.narrow) {
                (Source::Exponential, false) => r"exponential: like $\ln n$, same width".to_string(),
                (Source::Bell, false) => r"bell: like $\sqrt{2 \ln n}$, narrowing".to_string(),
                (Source::Uniform, false) => "uniform: pressed against 1".to_string(),
                (Source::Pareto, false) => format!(r"Pareto: like $n^{{1/{}}}$ (log axis)", num_short(alpha, 2)),
                (Source::Exponential, true) => r"exponential: $\ln n$".to_string(),
                (Source::Bell, true) => r"bell: $\sqrt{2 \ln n}$".to_string(),
                (Source::Uniform, true) => "uniform: to 1".to_string(),
                (Source::Pareto, true) => format!(r"Pareto: $n^{{1/{}}}$, log", num_short(alpha, 2)),
            };
            f.text_px(Vec2::new(rect.0.x - 34.0, rect.0.y - 6.0), name, size, if on { pal::TEXT } else { pal::DIM }, Align2::LEFT_BOTTOM);
            p.band(f, 0.0, 6.0, 121, TRUTH.a(if on { 0.16 } else { 0.09 }), |x| tabled(curve, 1, x), |x| tabled(curve, 3, x));
            p.path_even(f, CURVES, curve.iter().map(|c| (c[0], c[2])), 160, if on { 2.2 } else { 1.5 }, TRUTH.a(if on { 1.0 } else { 0.6 }));
            p.vline(f, MARKS, mark, 1.0, pal::WHITE.a(0.7), true);
            if i == 0 {
                let at = Vec2::new(p.px_x(mark), p.rect.0.y + 4.0);
                f.text_px(at + Vec2::new(4.0, 0.0), format!("$n = {}$", num_count(self.n)), size, pal::WHITE.a(0.85), Align2::LEFT_TOP);
            }
            // (filled: it comes once the pile has twenty, and goes with a new pile)
            if let Some(m) = pile_median.filter(|_| on) {
                let at = p.at(mark, if log { m.log10() } else { m });
                if at.is_finite() && plot::within(at, p.rect, 0.0) {
                    blob(f, at, 3.5, DATA);
                }
            }
        }
    }
}

impl Extremes {
    /// The three limit shapes, the kept value centred and scaled (its pile and its exact
    /// law), and the table of gaps.
    fn draw_shapes(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.second;
        let size = lay.small;
        // the words under the chart, measured first, so that the chart takes the rest
        let width = max.x - min.x;
        let formula = r"one family: $P(Z \le z) = \exp(-(1 + \xi z)^{-1/\xi})$, and at $\xi = 0$, $\exp(-e^{-z})$";
        let g = Gumbel { location: 0.0, scale: 1.0 };
        let (gm, gv) = (num(g.mean().unwrap_or(f64::NAN), 4), num(g.variance().unwrap_or(f64::NAN), 3));
        let about = match self.keep {
            Keep::Largest => format!(r"the Gumbel leans right: its mean, $\gamma = {gm}$, lies above its peak at 0; its variance is $\pi^2/6 = {gv}$"),
            Keep::Smallest => format!(r"the Gumbel for the smallest leans left: its mean, $-\gamma = -{gm}$, lies below its peak at 0; its variance is $\pi^2/6 = {gv}$"),
        };
        let head = format!("the greatest gap between the cumulative curves of the {} of $n$, centred and scaled, and its limit:", self.keep.word());
        // (on a narrow canvas the table alone: the panel has the rest)
        let full = !lay.narrow;
        let head = if full { head } else { "the greatest gap to the limit:".to_string() };
        let extra = if full { wrapped_px_height(f, width, formula, size) + wrapped_px_height(f, width, &about, size) + 10.0 } else { 0.0 };
        let words_h = extra + wrapped_px_height(f, width, &head, size) + 5.0 * (size + 5.0) + 12.0;
        let rect = (min + Vec2::new(40.0, 50.0), Vec2::new(max.x - 10.0, max.y - words_h - 44.0));
        let p = Plot::new(rect, SHAPES_X, [0.0, self.look.shapes.get(0) as f64]);
        if p.tiny() {
            return;
        }
        p.backing(f, 36.0, 38.0, 46.0, 6.0);
        let mut ax = Axis::default();
        let m = if self.keep == Keep::Largest { "M" } else { "m" };
        ax.x(f, &p, SHAPES_X, &format!("${m}_n$ centred and scaled: $({m}_n - b_n)/a_n$"), size);
        let mut ay = Axis::default();
        ay.y(f, &p, p.y, "density", size);
        title(f, &p, &[format!("the three shapes the {} of many can settle on", self.keep.word()), "the three shapes".to_string()], lay.text);
        let norm = self.shape.norm;
        let s = self.shape.clone();
        // the pile, in the centred and scaled units
        if let Some(nm) = norm {
            let landed = self.pile.landed();
            let counts = s.counts(&self.pile.kept[..landed]);
            let wz = s.bin_w / nm.scale;
            let heights: Vec<f64> = counts.iter().map(|c| *c as f64 / (PILE as f64 * wz)).collect();
            p.histogram(f, (s.bin_lo - nm.centre) / nm.scale, wz, &heights, &[], DATA.a(0.4), size);
        }
        // the three limits, the one this source tends to in full
        let mut labels = Vec::new();
        for (i, (lim, family)) in self.limits().into_iter().enumerate() {
            let on = norm.is_some_and(|nm| nm.family == family);
            self.look.curves[4 + i].draw(f, &p, if on { 2.4 } else { 1.3 }, OTHER.a(if on { 1.0 } else { 0.4 }));
            let peak = lim.mode().unwrap_or(0.0);
            let x = match family {
                Family::Gumbel => peak + if self.keep == Keep::Largest { 1.4 } else { -1.4 },
                _ => peak,
            };
            let at = p.at(x, lim.density(x));
            let xi = lim.gev.shape;
            let name = match family {
                Family::Gumbel => r"Gumbel, $\xi = 0$".to_string(),
                Family::Frechet => format!(r"Fréchet, $\xi = {}$", num_short(xi, 2)),
                Family::Weibull if self.keep == Keep::Largest => r"reversed Weibull, $\xi = -1$".to_string(),
                Family::Weibull => r"Weibull, $k = 1$".to_string(),
            };
            let (side, align, other) = if x >= 0.0 { (Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, Align2::RIGHT_BOTTOM) } else { (Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, Align2::LEFT_BOTTOM) };
            labels.push(Label::new(at + side, align, name, OTHER.a(if on { 1.0 } else { 0.7 })).or(at - Vec2::new(side.x, -side.y), other).leader(at).key(("limit", family as u32)));
        }
        // the Gumbel's peak and its mean, Euler's constant, to the right of it
        let gumbel = self.limits()[0].0;
        let (mode, mean) = (gumbel.mode().unwrap_or(0.0), gumbel.mean().unwrap_or(0.0));
        for x in [mode, mean] {
            let (foot, head) = (p.at(x, 0.0), p.at(x, gumbel.density(x)));
            line_of(f, MARKS, foot, head, 1.0, OTHER.a(0.6));
        }
        let tag = |x: f64| p.at(x, 0.5 * gumbel.density(x));
        labels.push(Label::new(tag(mode) + Vec2::new(-4.0, 0.0), Align2::RIGHT_CENTER, format!("peak ${}$", num(mode, 0)), OTHER.a(0.85)).key("peak"));
        labels.push(Label::new(tag(mean) + Vec2::new(4.0, 0.0), Align2::LEFT_CENTER, format!(r"mean ${}\gamma$", if mean < 0.0 { "-" } else { "" }), OTHER.a(0.85)).key("mean"));
        // the kept value's exact law, centred and scaled
        self.look.curves[3].draw(f, &p, 2.0, TRUTH);
        let words = match norm {
            Some(_) if lay.narrow => "green: exact; bars: the pile".to_string(),
            Some(_) => format!("green: the {} of $n = {}$, exact; bars: the pile", self.keep.word(), num_count(self.n)),
            None => "one draw: nothing to centre and scale".to_string(),
        };
        labels.push(Label::new(Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 6.0), Align2::RIGHT_TOP, words, TRUTH).key("exact"));
        self.labels[2].place(f, p.rect, size, LEADERS[2], labels);
        // the family's formula and the table of gaps
        let mut y = rect.1.y + 40.0;
        if full {
            y += wrapped_px(f, Vec2::new(min.x, y), width, formula, size, pal::DIM) + 4.0;
            y += wrapped_px(f, Vec2::new(min.x, y), width, &about, size, pal::DIM) + 6.0;
        }
        y += wrapped_px(f, Vec2::new(min.x, y), width, &head, size, pal::DIM) + 4.0;
        let col = |j: usize| min.x + (max.x - min.x) * (0.34 + 0.22 * j as f32);
        for (j, n) in GAP_NS.iter().enumerate() {
            f.text_px(Vec2::new(col(j), y), format!("$n = {}$", n), size, pal::DIM, Align2::LEFT_TOP);
        }
        y += size + 6.0;
        for (i, src) in SOURCES.iter().enumerate() {
            let c = if *src == self.source { pal::TEXT } else { pal::DIM };
            f.text_px(Vec2::new(min.x, y), src.word(), size, c, Align2::LEFT_TOP);
            for j in 0..3 {
                let v = match self.gaps.cells[i][j] {
                    // (the smallest of n exponentials is exactly exponential: a gap of rounding)
                    Some(g) if g < 1e-12 => "0".to_string(),
                    Some(g) => n3(g),
                    None if self.gaps.done <= i * 3 + j => "…".to_string(),
                    None => "none".to_string(),
                };
                f.text_px(Vec2::new(col(j), y), v, size, c, Align2::LEFT_TOP);
            }
            y += size + 5.0;
        }
    }

    /// A century of yearly levels against the hundred-year level, and how many years pass
    /// it in 2 000 simulated centuries against the binomial chances.
    fn draw_century(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.second;
        let size = lay.small;
        let fl = &self.flood;
        let law = self.source.law(self.alpha);
        let low = year_upper(&law, 0.999);
        let high = fl.years.iter().copied().fold(fl.level, f64::max);
        let span = (high - low).max(1e-9);
        let y = [low - 0.02 * span, high + 0.1 * span];
        // (where there is no room for the chart of the tally, its numbers in words)
        let short = max.y - min.y < 430.0;
        let none = exceed_chance(0);
        let two = 1.0 - none - exceed_chance(1);
        let (s0, s1) = (fl.share(0), fl.share(1));
        let mut said = vec![
            (format!("at least one year past it: chance {}, simulated {}", num(1.0 - none, 3), num(1.0 - s0, 3)), pal::DIM),
            (format!("two or more: chance {}, simulated {}", num(two, 3), num(1.0 - s0 - s1, 3)), pal::DIM),
        ];
        if short {
            said.insert(0, (format!("in {} simulated centuries, none past it: chance {}, simulated {}", num_count(fl.centuries), num(none, 3), num(s0, 3)), pal::DIM));
        }
        let tall = if short { max.y - min.y - said.len() as f32 * (size + 5.0) - 44.0 } else { (max.y - min.y) * 0.56 };
        let rect = (min + Vec2::new(40.0, 50.0), Vec2::new(max.x - 10.0, min.y + tall));
        let p = Plot::new(rect, [0.5, YEARS as f64 + 0.5], y);
        if p.tiny() {
            return;
        }
        p.backing(f, 36.0, 34.0, 46.0, 6.0);
        let mut ax = Axis::default();
        ax.x(f, &p, p.x, "year", size);
        let mut ay = Axis::default();
        ay.y(f, &p, y, "the year's level", size);
        let shown = fl.film.at();
        let passed_so_far = fl.years.iter().take(shown.floor() as usize).filter(|v| **v > fl.level).count();
        title(f, &p, &[format!("a century: each year's level is the largest of 365 days; {} past the line so far", passed_so_far), format!("a century: {} past the line so far", passed_so_far)], lay.text);
        for (i, v) in fl.years.iter().enumerate() {
            let seen = ((shown - i as f64) * 2.0).clamp(0.0, 1.0) as f32;
            if seen <= 0.0 {
                continue;
            }
            let c = if *v > fl.level { ALARM } else { DATA };
            p.bar(f, i as f64 + 0.5, i as f64 + 1.5, y[0], *v, 1.0, c.a(0.7 * seen));
        }
        p.hline(f, MARKS, fl.level, 1.4, TRUTH, true);
        let labels = vec![Label::new(p.at(p.x[1], fl.level) + Vec2::new(-6.0, -4.0), Align2::RIGHT_BOTTOM, format!("the hundred-year level, {}", lv(fl.level)), TRUTH).key("level")];
        self.labels[2].place(f, p.rect, size, LEADERS[2], labels);
        // the tally
        if short {
            lines(f, Vec2::new(min.x, rect.1.y + 36.0), &said, size);
            return;
        }
        let t0 = rect.1.y + 50.0;
        let r2 = (Vec2::new(min.x + 40.0, t0 + 40.0), Vec2::new(max.x - 10.0, max.y - 26.0 - 2.0 * (size + 5.0)));
        let q = Plot::new(r2, [-0.5, 4.5], [0.0, 0.45]);
        if q.tiny() {
            return;
        }
        q.backing(f, 36.0, 30.0, 40.0, 6.0);
        let mut ay = Axis::default();
        ay.y(f, &q, q.y, "share of centuries", size);
        let c = num_count(fl.centuries);
        title(f, &q, &[format!("years past it in a century: the chance (green), and the share of {c} simulated centuries (cyan)"), format!("years past it: chance (green), {c} centuries (cyan)"), "years past it in a century".to_string()], lay.text);
        for k in 0..5usize {
            let chance = if k < 4 { exceed_chance(k as u32) } else { 1.0 - (0..4).map(exceed_chance).sum::<f64>() };
            let x = k as f64;
            q.bar(f, x - 0.38, x, 0.0, chance, 1.0, TRUTH.a(0.55));
            q.bar(f, x, x + 0.38, 0.0, fl.share(k), 1.0, DATA.a(0.6));
            let word = if k < 4 { format!("{k}") } else { "4 or more".to_string() };
            f.text_px(Vec2::new(q.px_x(x), q.rect.1.y + 6.0), word, size, pal::DIM, Align2::CENTER_TOP);
            q.text(f, x - 0.19, chance, Vec2::new(0.0, -3.0), &num(chance, 2), size - 1.0, TRUTH, Align2::CENTER_BOTTOM);
        }
        lines(f, Vec2::new(min.x, q.rect.1.y + size + 12.0), &said, size);
    }

    /// Thirty yearly levels against their return periods, the Gumbel and the Fréchet
    /// fitted to them, the truth, and the hundred-year levels of the three.
    fn draw_thirty(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.second;
        let size = lay.small;
        let th = &self.thirty;
        let law = self.source.law(self.alpha);
        let n = THIRTY as f64 + 1.0;
        let mut sorted = th.years.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let truth = |t: f64| year_upper(&law, 1.0 / t);
        let g = th.gumbel;
        let fr = th.frechet;
        let reach = [truth(1000.0), g.map_or(f64::NAN, |g| return_level(&g, 1000.0)), fr.map_or(f64::NAN, |f| return_level(&f, 1000.0))];
        let low = truth(1.05).min(sorted.last().copied().unwrap_or(0.0));
        let high = reach.iter().copied().filter(|v| v.is_finite()).fold(sorted.first().copied().unwrap_or(1.0), f64::max);
        let span = (high - low).max(1e-9);
        let y = [low - 0.04 * span, high + 0.06 * span];
        // what thirty years can and cannot say, measured (the room for it is that of the
        // words with the widest numbers they can have, so that the chart keeps its size
        // while the records are summed up)
        let (lg, lf) = th.levels();
        let rows = |agree: f64, once: [f64; 2], summed: [f64; 4], records: usize| -> Vec<String> {
            let mut out = vec![format!("over the thirty years the two curves stay within ${}$ of each other", num(agree, 2))];
            if lg.is_some() && lf.is_some() {
                out.push(format!("the Fréchet expects the Gumbel's hundred-year level once in ${}$ years, and the Gumbel expects the Fréchet's once in ${}$", num_sig(once[0], 2), num_sig(once[1], 2)));
            }
            let [mg, mf, md, higher] = summed;
            out.push(format!("in {} runs of thirty years: the Gumbel's hundred-year level has median {}, the Fréchet's {}; the Fréchet's is higher in {} of them, by {} at the median; the true one is {}", num_count(records), lv(mg), lv(mf), pct(higher), lv(md), lv(th.truth)));
            out
        };
        let width = max.x - min.x;
        let room: f32 = rows(88.88, [8888.0, 8888.0], [88.88, 88.88, 88.88, 1.0], SAMPLES).iter().map(|t| wrapped_px_height(f, width, t, size) + 4.0).sum();
        let once = match (g, fr, lg, lf) {
            (Some(g), Some(fr), Some(lg), Some(lf)) => [1.0 / fr.survival(lg), 1.0 / g.survival(lf)],
            _ => [f64::NAN; 2],
        };
        let said = rows(th.agreement().unwrap_or(f64::NAN), once, th.summed().unwrap_or([f64::NAN; 4]), th.summary.len());
        let rect = (min + Vec2::new(44.0, 50.0), Vec2::new(max.x - 10.0, max.y - room - 44.0));
        let p = Plot::new(rect, [0.0, 3.0], y);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 36.0, 46.0, 6.0);
        let mut ax = Axis::with_grid();
        ax.log_x(f, &p, [0.0, 3.0], if lay.narrow { "return period, years" } else { "years between such levels, on average (return period)" }, size);
        let mut ay = Axis::default();
        ay.y(f, &p, y, "the year's level", size);
        p.title(f, "thirty years, fitted two ways", lay.text);
        let curve = |level: &dyn Fn(f64) -> f64| -> Vec<(f64, f64)> {
            (0..=240)
                .map(|i| {
                    let l = (1.02f64).log10() + (3.0 - (1.02f64).log10()) * i as f64 / 240.0;
                    (l, level(10f64.powf(l)))
                })
                .collect()
        };
        p.vline(f, MARKS, PERIOD.log10(), 1.0, pal::DIM.a(0.8), true);
        p.path_even(f, CURVES, curve(&truth), 240, 1.6, TRUTH.a(0.8));
        p.path_even(f, CURVES, curve(&|t| g.map_or(f64::NAN, |g| return_level(&g, t))), 240, 2.0, ESTIMATE);
        p.path_even(f, CURVES, curve(&|t| fr.map_or(f64::NAN, |f| return_level(&f, t))), 240, 2.0, OTHER);
        let pts: Vec<(f64, f64)> = sorted.iter().enumerate().map(|(i, v)| ((n / (i as f64 + 1.0)).log10(), *v)).collect();
        p.dots(f, YEAR_DOTS, &pts, 6.0, DATA);
        let x100 = PERIOD.log10();
        let mark = |v: Option<f64>| p.at(x100, v.unwrap_or(f64::NAN));
        let (at_t, at_g, at_f) = (mark(Some(th.truth)), mark(lg), mark(lf));
        for (at, c) in [(at_t, TRUTH), (at_g, ESTIMATE), (at_f, OTHER)] {
            if at.is_finite() && plot::within(at, p.rect, 0.0) {
                blob(f, at, 4.0, c);
            }
        }
        let labels = vec![
            Label::new(at_g + Vec2::new(-8.0, 2.0), Align2::RIGHT_TOP, format!("Gumbel: {}", lg.map_or("no fit".to_string(), lv)), ESTIMATE).or(at_g + Vec2::new(8.0, 2.0), Align2::LEFT_TOP).leader(at_g).key("g"),
            Label::new(at_f + Vec2::new(-8.0, -2.0), Align2::RIGHT_BOTTOM, format!("Fréchet: {}", lf.map_or("no fit".to_string(), lv)), OTHER).or(at_f + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM).leader(at_f).key("f"),
            Label::new(at_t + Vec2::new(8.0, 2.0), Align2::LEFT_TOP, format!("true: {}", lv(th.truth)), TRUTH).or(at_t + Vec2::new(-8.0, 2.0), Align2::RIGHT_TOP).leader(at_t).key("t"),
            Label::new(p.at(PERIOD.log10(), y[1]) + Vec2::new(4.0, 4.0), Align2::LEFT_TOP, "100 years", pal::DIM).key("100"),
        ];
        self.labels[2].place(f, p.rect, size, LEADERS[2], labels);
        let mut yy = rect.1.y + 44.0;
        for text in said {
            yy += wrapped_px(f, Vec2::new(min.x, yy), width, &text, size, pal::DIM) + 4.0;
        }
    }

    /// A row of values with its records lit, and the mean count of records from each source.
    fn draw_records(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.second;
        let size = lay.small;
        let rec = &self.records;
        let log = self.source == Source::Pareto;
        let val = |v: f64| if log { v.log10() } else { v };
        let lo = rec.row.iter().copied().map(val).fold(f64::INFINITY, f64::min);
        let hi = rec.row.iter().copied().map(val).fold(f64::NEG_INFINITY, f64::max);
        let span = (hi - lo).max(1e-9);
        let y = [lo - 0.04 * span, hi + 0.08 * span];
        // (where there is no room for the chart of the tally, its numbers in words)
        let short = max.y - min.y < 430.0;
        let h = expected_records(ROW as u64);
        let rows = rec.tally.iter().map(|t| t.0).min().unwrap_or(0);
        let means: Vec<String> = SOURCES.iter().enumerate().map(|(i, s)| format!("{} {}", s.word(), num(rec.mean(i).unwrap_or(f64::NAN), 2))).collect();
        let said = [
            (format!("mean records in {} rows of {}: {}", num_count(rows), num_count(ROW), means.join(", ")), pal::DIM),
            (format!(r"expected: $1 + 1/2 + \dots + 1/{} = {}$", ROW, num(h, 2)), TRUTH),
        ];
        let tall = if short { max.y - min.y - 2.0 * wrapped_px_height(f, max.x - min.x, &said[0].0, size) - 52.0 } else { (max.y - min.y) * 0.56 };
        let rect = (min + Vec2::new(44.0, 50.0), Vec2::new(max.x - 10.0, min.y + tall));
        let p = Plot::new(rect, [0.0, 3.0], y);
        if p.tiny() {
            return;
        }
        p.backing(f, 40.0, 34.0, 46.0, 6.0);
        let mut ax = Axis::default();
        ax.log_x(f, &p, [0.0, 3.0], "place in the row", size);
        let mut ay = Axis::default();
        if log {
            ay.log_y(f, &p, y, "value", size);
        } else {
            ay.y(f, &p, y, "value", size);
        }
        let at = rec.film.at();
        let so_far = rec.places.iter().filter(|i| (**i as f64) <= at).count();
        title(f, &p, &[format!("a row of {} values from the {} source: {} records so far", num_count(ROW), self.source.word(), so_far), format!("a row of {}: {} records so far", num_count(ROW), so_far)], lay.text);
        let seen = |i: usize| ((at - i as f64) * 2.0 + 1.0).clamp(0.0, 1.0) as f32;
        let pts: Vec<(f64, f64, f32)> = rec.row.iter().enumerate().map(|(i, v)| (((i + 1) as f64).log10(), val(*v), seen(i))).collect();
        dots_seen(f, &p, ROW_DOTS, &pts, 3.0, DATA.a(0.7));
        let mut best = f64::NEG_INFINITY;
        let run: Vec<(f64, f64)> = rec
            .row
            .iter()
            .enumerate()
            .map(|(i, v)| {
                best = best.max(*v);
                (((i + 1) as f64).log10(), val(best))
            })
            .collect();
        p.reveal(f, CURVES, &run, at, false, 400, 1.6, ESTIMATE.a(0.8));
        let lit: Vec<(f64, f64, f32)> = rec.places.iter().map(|&i| (((i + 1) as f64).log10(), val(rec.row[i]), seen(i))).collect();
        dots_seen(f, &p, RECORD_DOTS, &lit, 7.0, ESTIMATE);
        // the tally
        if short {
            let mut y = rect.1.y + 36.0;
            for (text, c) in &said {
                y += wrapped_px(f, Vec2::new(min.x, y), max.x - min.x, text, size, *c) + 4.0;
            }
            return;
        }
        let t0 = rect.1.y + 50.0;
        let r2 = (Vec2::new(min.x + 44.0, t0 + 40.0), Vec2::new(max.x - 10.0, max.y - 30.0));
        let q = Plot::new(r2, [-0.5, 3.5], [0.0, (h * 1.35).ceil()]);
        if q.tiny() {
            return;
        }
        q.backing(f, 40.0, 26.0, 40.0, 6.0);
        let mut ay = Axis::default();
        ay.y(f, &q, q.y, "records in a row", size);
        let sum = format!(r"$1 + 1/2 + \dots + 1/{} = {}$", ROW, num(h, 2));
        title(f, &q, &[format!("records per row, the mean of {} rows of {}; dashed, {sum}", num_count(rows), num_count(ROW)), format!("mean records per row; dashed, {sum}"), "mean records per row".to_string()], lay.text);
        q.hline(f, MARKS, h, 1.4, TRUTH, true);
        for (i, src) in SOURCES.iter().enumerate() {
            let x = i as f64;
            let mean = rec.mean(i).unwrap_or(0.0);
            q.bar(f, x - 0.3, x + 0.3, 0.0, mean, 1.0, DATA.a(0.6));
            q.text(f, x, mean, Vec2::new(0.0, -4.0), &num(mean, 2), size, DATA, Align2::CENTER_BOTTOM);
            f.text_px(Vec2::new(q.px_x(x), q.rect.1.y + 6.0), src.word(), size, if *src == self.source { pal::TEXT } else { pal::DIM }, Align2::CENTER_TOP);
        }
    }

    /// Scores with Gumbel noise added, the winner of the newest draw, and how often each
    /// has won against its softmax probability.
    fn draw_noise(&mut self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.second;
        let size = lay.small;
        let tall = (max.y - min.y) * 0.52;
        let rect = (min + Vec2::new(40.0, 50.0), Vec2::new(max.x - 10.0, min.y + tall));
        let y = [-3.0, 9.0];
        let p = Plot::new(rect, [-0.5, 3.5], y);
        if p.tiny() {
            return;
        }
        p.backing(f, 36.0, 26.0, 46.0, 6.0);
        let mut ay = Axis::default();
        ay.y(f, &p, y, "score, and score + noise", size);
        title(f, &p, &["each draw: every score gets its own Gumbel noise; the largest wins".to_string(), "scores plus Gumbel noise: the largest wins".to_string()], lay.text);
        // the scores, which can be dragged
        let mut changed = None;
        let mut held = None;
        for i in 0..4 {
            let x = i as f64;
            let s = self.noise.scores[i];
            line_of(f, CURVES, p.at(x - 0.3, s), p.at(x + 0.3, s), 2.4, TRUTH);
            if let Some((_, to)) = p.handle(f, 40 + i as u32, x + 0.3, s, TRUTH) {
                held = Some(i);
                changed = Some((i, to));
            }
            f.text_px(Vec2::new(p.px_x(x), p.rect.1.y + 6.0), format!("item {}", i + 1), size, pal::DIM, Align2::CENTER_TOP);
        }
        self.held = held;
        if let Some((i, v)) = changed {
            let v = v.max(-2.0).min(6.0);
            if v != self.noise.scores[i] {
                let mut scores = self.noise.scores;
                scores[i] = v;
                self.noise = Noise::new(scores, self.seeds[3]);
            }
        }
        // the newest draw (as shown: gliding from one to the next)
        let nz = &self.noise;
        let shown = |i: usize| self.look.noise.get(i) as f64;
        let winner = self.look.noise_winner;
        let seen = if nz.made > 0 { 1.0 } else { 0.0 };
        for i in 0..4 {
            let x = i as f64;
            let (a, b) = (p.at(x, nz.scores[i]), p.at(x, shown(i)));
            let c = if winner == Some(i) { ESTIMATE } else { DATA };
            line_of(f, CURVES, a, b.max(p.rect.0).min(p.rect.1), 1.2, c.a(0.6 * seen));
        }
        // (the winner's dot gives way to a yellow one in its place)
        let dots: Vec<(f64, f64, f32)> = (0..4).map(|i| (i as f64, shown(i), if winner == Some(i) { 0.0 } else { seen })).collect();
        dots_seen(f, &p, NOISE_DOTS, &dots, 8.0, DATA);
        if let Some(w) = winner {
            let at = p.at(w as f64, shown(w));
            if at.is_finite() && plot::within(at, p.rect, 0.0) {
                blob(f, at, 4.6, ESTIMATE);
            }
        }
        let words = winner.map_or("no draw yet: the scores alone".to_string(), |w| format!("this draw: item {} is the largest", w + 1));
        let labels = vec![
            Label::new(Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 6.0), Align2::RIGHT_TOP, words, ESTIMATE).key("win"),
            Label::new(p.at(-0.3, nz.scores[0]) + Vec2::new(0.0, 6.0), Align2::LEFT_TOP, "score", TRUTH).key("score"),
        ];
        self.labels[2].place(f, p.rect, size, LEADERS[2], labels);
        // the tally against the softmax
        let soft = softmax(&nz.scores);
        let r2 = (Vec2::new(min.x + 40.0, rect.1.y + 76.0), Vec2::new(max.x - 10.0, max.y - 30.0));
        let q = Plot::new(r2, [-0.5, 3.5], [0.0, 1.1]);
        if q.tiny() {
            return;
        }
        q.backing(f, 36.0, 26.0, 40.0, 6.0);
        let mut ay = Axis::default();
        ay.y(f, &q, q.y, "share of wins", size);
        let m = format!("{} {}", num_count(nz.made), if nz.made == 1 { "draw" } else { "draws" });
        title(f, &q, &[format!(r"after {m}: wins (cyan) against the softmax $e^{{s_i}} / \sum_j e^{{s_j}}$ (green)"), format!("after {m}: wins (cyan), softmax (green)")], lay.text);
        for i in 0..4 {
            let x = i as f64;
            q.bar(f, x - 0.36, x, 0.0, soft[i], 1.0, TRUTH.a(0.55));
            q.bar(f, x, x + 0.36, 0.0, nz.share(i), 1.0, DATA.a(0.6));
            // (the numbers in a row of their own, which stays put as the bars change)
            let top = q.rect.0.y + 4.0;
            f.text_px(Vec2::new(q.px_x(x - 0.18), top), num(soft[i], 3), size - 1.0, TRUTH, Align2::CENTER_TOP);
            f.text_px(Vec2::new(q.px_x(x + 0.18), top), num(nz.share(i), 3), size - 1.0, DATA, Align2::CENTER_TOP);
            f.text_px(Vec2::new(q.px_x(x), q.rect.1.y + 6.0), format!("item {}", i + 1), size, pal::DIM, Align2::CENTER_TOP);
        }
    }

    /// Too small a canvas for the charts: the main numbers as words.
    fn draw_compact(&mut self, f: &mut Frame, lay: &Layout) {
        let s = &self.shape;
        let rows = vec![
            (format!("the {} of {} draws, {}", self.keep.word(), num_count(self.n), self.source.word()), pal::TEXT),
            (format!("median {}, 90 % between {} and {}", n3(s.median), n3(s.band[0]), n3(s.band[1])), TRUTH),
            (format!("{} batches piled up", num_count(self.pile.landed())), DATA),
        ];
        lines(f, Vec2::new(8.0, f.top_inset.max(0.0) + 8.0), &rows, lay.small);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An experiment as its button sets it up, run to its end.
    fn run(k: usize) -> Extremes {
        let mut s = Extremes::create();
        s.set_up(k);
        s.settle();
        s
    }

    fn near(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// The largest distance between a sample's own cumulative curve and a law's.
    fn ks(values: &[f64], cdf: impl Fn(f64) -> f64) -> f64 {
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        let n = v.len() as f64;
        v.iter().enumerate().map(|(i, x)| (cdf(*x) - i as f64 / n).abs().max(((i + 1) as f64 / n - cdf(*x)).abs())).fold(0.0, f64::max)
    }

    /// "the largest of 10, 100, 1000": the means and spreads of the largest of n
    /// exponentials, the pile under its curve, and the four bands of where it sits.
    #[test]
    fn the_largest_of_ten_a_hundred_a_thousand() {
        let law: AnyLaw = Dist::Exponential { rate: 1.0 }.into();
        let (mut means, mut sds) = (Vec::new(), Vec::new());
        for n in GAP_NS {
            let m = OrderStat::largest(&law, n);
            let (mean, sd) = (m.mean().unwrap(), m.sd().unwrap());
            // the mean is the harmonic number, the variance 1 + 1/4 + ... + 1/n²
            assert!(near(mean, expected_records(n as u64), 1e-9), "{n}: {mean}");
            let v: f64 = (1..=n).map(|k| 1.0 / (k as f64 * k as f64)).sum();
            assert!(near(sd * sd, v, 1e-9), "{n}: {sd}");
            means.push(mean);
            sds.push(sd);
        }
        assert_eq!(means.iter().map(|m| num(*m, 2)).collect::<Vec<_>>(), ["2.93", "5.19", "7.49"]);
        assert_eq!(sds.iter().map(|m| num(*m, 2)).collect::<Vec<_>>(), ["1.24", "1.28", "1.28"]);
        assert_eq!(num(10f64.ln(), 2), "2.30");
        for k in 0..2 {
            let step = means[k + 1] - means[k];
            assert!(step > 2.25 && step < 10f64.ln(), "{step}");
        }
        // the pile, as the button sets it up: 100 draws a batch, its largest kept
        let s = run(0);
        assert_eq!((s.source, s.n, s.keep, s.tab), (Source::Exponential, 100, Keep::Largest, Tab::Where));
        assert_eq!(s.pile.landed(), PILE);
        let kept = OrderStat::largest(&law, 100);
        let d = ks(&s.pile.kept, |x| kept.cdf(x));
        assert!(d < 0.02, "{d}");
        // where it sits, n from 1 to a million: the exponential's band keeps one width
        // from a hundred on; the bell's narrows; the uniform's is pressed against 1; the
        // Pareto's is one width on its logarithmic axis
        let w = &s.wheres.1;
        let width = |c: &[[f64; 4]], l: f64| tabled(c, 3, l) - tabled(c, 1, l);
        let e = &w[Source::Exponential.index()];
        assert!((2..=6).all(|l| near(width(e, l as f64), 4.067, 0.02)), "{:?}", (0..=6).map(|l| width(e, l as f64)).collect::<Vec<_>>());
        assert!(width(e, 0.0) < 3.0);
        let b = &w[Source::Bell.index()];
        assert!((1..=6).all(|l| width(b, l as f64) < width(b, l as f64 - 1.0)));
        assert!(near(width(b, 1.0), 1.92, 0.01) && near(width(b, 6.0), 0.80, 0.01));
        let u = &w[Source::Uniform.index()];
        assert!(tabled(u, 2, 3.0) > 0.999 && tabled(u, 1, 4.0) > 0.9997);
        let p = &w[Source::Pareto.index()];
        assert!((2..=6).all(|l| near(width(p, l as f64), (3.88f64).log10(), 0.01)));
        // and the Pareto's median grows like n^{1/3}: tenfold from a thousand to a million
        assert!(near(tabled(p, 2, 6.0) - tabled(p, 2, 3.0), 1.0, 1e-3), "{} {}", tabled(p, 2, 6.0), tabled(p, 2, 3.0));
    }

    /// "three shapes" and "a bell is slow to settle": the limits, and the gaps measured.
    #[test]
    fn three_shapes_and_a_slow_bell() {
        let s = run(1);
        assert_eq!((s.source, s.n, s.tab), (Source::Pareto, 100, Tab::Shapes));
        let norm = s.shape.norm.unwrap();
        assert_eq!(norm.family, Family::Frechet);
        assert!(near(norm.limit.gev.shape, 1.0 / 3.0, 1e-12));
        // the pile, centred and scaled, settles on the Fréchet
        let z: Vec<f64> = s.pile.kept.iter().map(|v| (v - norm.centre) / norm.scale).collect();
        let d = ks(&z, |x| norm.limit.cdf(x));
        assert!(d < 0.025, "{d}");
        // the table: exponential, uniform and Pareto alike, tenfold down each time; the bell slow
        let g = &s.gaps.cells;
        let at = |i: Source, j: usize| g[i.index()][j].unwrap();
        for src in [Source::Exponential, Source::Uniform, Source::Pareto] {
            for (j, want) in [0.0280, 0.00272, 0.000271].iter().enumerate() {
                assert!(near(at(src, j), *want, 0.005 * want), "{src:?} {j}: {}", at(src, j));
            }
        }
        let s = run(2);
        assert_eq!((s.source, s.n, s.tab), (Source::Bell, 1000, Tab::Shapes));
        let bell: Vec<String> = (0..3).map(|j| num(s.gaps.cells[Source::Bell.index()][j].unwrap(), 3)).collect();
        assert_eq!(bell, ["0.052", "0.027", "0.018"]);
        let expo: Vec<String> = (0..3).map(|j| num_sig(s.gaps.cells[Source::Exponential.index()][j].unwrap(), 2)).collect();
        assert_eq!(expo, ["0.028", "0.0027", "2.7 \\times 10^{-4}"]);
        // it falls like 1/ln n: the gap times ln n stays near 0.12
        for (j, n) in GAP_NS.iter().enumerate() {
            let k = s.gaps.cells[Source::Bell.index()][j].unwrap() * (*n as f64).ln();
            assert!(k > 0.11 && k < 0.13, "{n}: {k}");
        }
        // the classical constants, b near √(2 ln n): 0.064, 0.059, 0.048, and 0.031 at a million
        let z: AnyLaw = Dist::Normal { mean: 0.0, sd: 1.0 }.into();
        let classical = |n: u32| {
            let m = max_limit(&z, n as f64).unwrap();
            let kept = OrderStat::largest(&z, n);
            (0..=20_000).map(|i| -4.0 + 14.0 * i as f64 / 20_000.0).map(|x| (kept.cdf(m.centre + m.scale * x) - m.limit.cdf(x)).abs()).fold(0.0, f64::max)
        };
        let c: Vec<String> = [10, 100, 1000, 1_000_000].iter().map(|n| num(classical(*n), 3)).collect();
        assert_eq!(c, ["0.064", "0.059", "0.048", "0.031"]);
    }

    /// "a hundred-year flood": the chances in a century, and the simulated ones.
    #[test]
    fn a_hundred_year_flood() {
        assert_eq!(num(1.0 - 0.99f64.powi(100), 2), "0.63");
        assert!(near(exceed_chance(0), 0.99f64.powi(100), 1e-12));
        assert_eq!(num(exceed_chance(0), 2), "0.37");
        assert_eq!(num(1.0 - exceed_chance(0) - exceed_chance(1), 2), "0.26");
        let s = run(3);
        assert_eq!((s.source, s.tab), (Source::Exponential, Tab::Century));
        let fl = &s.flood;
        // the level: the largest of 365 exponential days passes it with chance 1/100
        let law: AnyLaw = Dist::Exponential { rate: 1.0 }.into();
        assert!(near(OrderStat::largest(&law, DAYS).survival(fl.level), 0.01, 1e-12));
        assert_eq!(num(fl.level, 2), "10.50");
        assert_eq!(fl.centuries, CENTURIES);
        assert_eq!(num(1.0 - fl.share(0), 2), "0.63");
        assert_eq!(num(fl.share(0), 2), "0.37");
        assert_eq!(num(1.0 - fl.share(0) - fl.share(1), 2), "0.26");
        assert_eq!(fl.years.len(), YEARS);
    }

    /// "thirty years, two answers": the fits, their hundred-year levels and what each
    /// makes of the other's, measured on the record the button draws.
    #[test]
    fn thirty_years_two_answers() {
        let s = run(4);
        assert_eq!((s.source, s.tab), (Source::Exponential, Tab::Thirty));
        let th = &s.thirty;
        let (g, fr) = (th.gumbel.unwrap(), th.frechet.unwrap());
        let ll = |l: &dyn Fn(f64) -> f64| th.years.iter().map(|x| l(*x)).sum::<f64>();
        let ratio = (ll(&|x| g.ln_density(x)) - ll(&|x| fr.ln_density(x))).exp();
        assert_eq!(num(ratio, 2), "1.45");
        assert_eq!(num(th.agreement().unwrap(), 2), "0.65");
        let (lg, lf) = th.levels();
        let (lg, lf) = (lg.unwrap(), lf.unwrap());
        assert_eq!([num(lg, 2), num(lf, 2), num(th.truth, 2)], ["9.86", "11.23", "10.50"]);
        assert_eq!(num(1.0 / fr.survival(lg), 0), "40");
        assert_eq!(num((1.0 / g.survival(lf) / 10.0).round() * 10.0, 0), "490");
        // over a thousand records the Fréchet's level is the higher in every one
        let [mg, mf, md, higher] = th.summed().unwrap();
        assert_eq!(th.summary.len(), SAMPLES);
        assert_eq!(higher, 1.0);
        assert!(near(mg, 10.37, 0.01) && near(mf, 12.18, 0.01) && near(md, 1.80, 0.01), "{mg} {mf} {md}");
    }

    /// The fits are the most likely ones: the score equations hold, and they agree with
    /// scipy's (`gumbel_r.fit`, `invweibull.fit` with the location at 0) on a fixed sample.
    #[test]
    fn the_fits_are_maximum_likelihood() {
        let x = [3.1, 4.7, 2.2, 5.9, 3.3, 4.0, 7.4, 3.8, 2.9, 4.4];
        let g = fit_gumbel(&x).unwrap();
        // scipy's negative log-likelihoods minimised (Nelder-Mead to 1e-10): the Gumbel at
        // (3.509037, 1.105580); the Fréchet with its lower end at 0 at (α 3.270100, s 3.340643)
        assert!(near(g.location, 3.509_037, 1e-5) && near(g.scale, 1.105_580, 1e-5), "{g:?}");
        let f = fit_frechet(&x).unwrap();
        assert!(near(f.shape, 3.270_100, 1e-5) && near(f.scale, 3.340_643, 1e-5), "{f:?}");
        // a small step either way lowers the likelihood
        let ll = |l: Gumbel| x.iter().map(|v| l.ln_density(*v)).sum::<f64>();
        for d in [(1e-3, 0.0), (-1e-3, 0.0), (0.0, 1e-3), (0.0, -1e-3)] {
            assert!(ll(Gumbel { location: g.location + d.0, scale: g.scale + d.1 }) < ll(g));
        }
        // no fit where none can be made
        assert!(fit_gumbel(&[2.0, 2.0, 2.0]).is_none() && fit_gumbel(&[1.0]).is_none() && fit_gumbel(&[1.0, f64::NAN]).is_none());
        assert!(fit_frechet(&[1.0, -2.0, 3.0]).is_none() && fit_frechet(&[0.0, 1.0]).is_none());
    }

    /// "records": the chance 1/k is exact (every order of six values counted), the mean
    /// count is the harmonic number, and the four sources' tallies agree with it.
    #[test]
    fn records_come_at_the_harmonic_rate() {
        // every order of 1..=6, each as likely: the records of each counted
        let mut order: Vec<f64> = (1..=6).map(|v| v as f64).collect();
        let (mut total, mut count, mut kth) = (0usize, 0usize, [0usize; 6]);
        permute(&mut order, 0, &mut |row| {
            let p = record_places(row);
            total += p.len();
            count += 1;
            for i in p {
                kth[i] += 1;
            }
        });
        assert_eq!(count, 720);
        for (k, c) in kth.iter().enumerate() {
            assert_eq!(c * (k + 1), 720, "{k}");
        }
        assert!(near(total as f64 / 720.0, expected_records(6), 1e-12));
        assert_eq!(num(expected_records(1000), 2), "7.49");
        assert!(near(1000f64.ln() + 0.577, expected_records(1000), 0.001));
        let s = run(5);
        assert_eq!(s.tab, Tab::Records);
        let se = (laws::records_variance(1000) / ROWS as f64).sqrt();
        for i in 0..4 {
            let m = s.records.mean(i).unwrap();
            assert!((m - expected_records(1000)).abs() < 3.0 * se, "{i}: {m}");
        }
        assert_eq!(s.records.places, [0, 15, 19, 59, 105, 405]);
        let means: Vec<String> = (0..4).map(|i| num(s.records.mean(i).unwrap(), 2)).collect();
        assert_eq!(means, ["7.44", "7.37", "7.51", "7.46"]);
    }

    fn permute(v: &mut Vec<f64>, k: usize, each: &mut dyn FnMut(&[f64])) {
        if k == v.len() {
            each(v);
            return;
        }
        for i in k..v.len() {
            v.swap(k, i);
            permute(v, k + 1, each);
            v.swap(k, i);
        }
    }

    /// "Gumbel noise picks by softmax": exact by integration, and in the 5 000 draws.
    #[test]
    fn gumbel_noise_picks_by_softmax() {
        let g = Gumbel { location: 0.0, scale: 1.0 };
        let soft = softmax(&SCORES);
        for i in 0..4 {
            // P(item i on top) = ∫ g(x − sᵢ) Πⱼ≠ᵢ G(x − sⱼ) dx
            let p = laws::integrate(|x| g.density(x - SCORES[i]) * (0..4).filter(|j| *j != i).map(|j| g.cdf(x - SCORES[j])).product::<f64>(), f64::NEG_INFINITY, f64::INFINITY);
            assert!(near(p, soft[i], 1e-10), "{i}: {p} {}", soft[i]);
        }
        let s = run(6);
        assert_eq!((s.tab, s.noise.made), (Tab::Noise, TRIES));
        for i in 0..4 {
            assert!(near(s.noise.share(i), soft[i], 0.01), "{i}");
        }
    }

    /// The smallest is the largest of the negatives: the smallest of n exponentials is
    /// exactly exponential with n times the rate, so its gap to the limit is 0; the
    /// uniform's and the bell's are those of their largest.
    #[test]
    fn the_smallest_reflects_the_largest() {
        for n in [10u32, 100] {
            let g = limit_gap(Source::Exponential, ALPHA, Keep::Smallest, n).unwrap();
            assert!(g < 1e-12, "{g}");
            for src in [Source::Uniform, Source::Bell] {
                let (a, b) = (limit_gap(src, ALPHA, Keep::Smallest, n).unwrap(), limit_gap(src, ALPHA, Keep::Largest, n).unwrap());
                assert!(near(a, b, 1e-9), "{src:?} {n}: {a} {b}");
            }
            let m = norming(Source::Pareto, ALPHA, Keep::Smallest, n).unwrap();
            assert_eq!((m.family, m.centre), (Family::Weibull, 1.0));
            assert!(limit_gap(Source::Pareto, ALPHA, Keep::Smallest, n).unwrap() < 0.02);
        }
        // the kept quantiles are those of the exact laws
        let law = Source::Bell.law(ALPHA);
        for keep in [Keep::Largest, Keep::Smallest] {
            let k = kept_law(&law, keep, 50);
            for p in [0.01, 0.5, 0.99] {
                assert!(near(k.cdf(kept_quantile(&law, keep, 50.0, p)), p, 1e-10));
            }
        }
    }

    /// Every setting, its ends too, gives numbers that can be drawn.
    #[test]
    fn every_setting_stays_finite() {
        for src in SOURCES {
            for keep in [Keep::Largest, Keep::Smallest] {
                for alpha in [ALPHA_RANGE[0], ALPHA, ALPHA_RANGE[1]] {
                    for n in [1u32, 2, 10, 1000] {
                        let key = PileKey { source: src, alpha, keep, n, seed: 1 };
                        let sh = Shape::of(key);
                        let all = [sh.source_x[0], sh.source_x[1], sh.source_top, sh.pile_x[0], sh.pile_x[1], sh.pile_top, sh.bin_lo, sh.bin_w, sh.median, sh.band[0], sh.band[1]];
                        assert!(all.iter().all(|v| v.is_finite()), "{key:?}: {all:?}");
                        assert!(sh.source_x[1] > sh.source_x[0] && sh.pile_x[1] > sh.pile_x[0] && sh.bin_w > 0.0);
                        assert_eq!(sh.norm.is_none(), n < 2);
                        if let Some(g) = sh.gap {
                            assert!((0.0..=1.0).contains(&g));
                        }
                        let mut pile = Pile::new(key);
                        for _ in 0..20 {
                            pile.make_one();
                        }
                        assert!(pile.kept.iter().all(|v| v.is_finite()));
                    }
                }
                let th = Thirty::new(src, ALPHA, 9);
                assert!(th.truth.is_finite() && th.levels().0.is_some_and(f64::is_finite) && th.levels().1.is_some_and(f64::is_finite), "{src:?}");
                let fl = Flood::new(src, ALPHA, 9);
                assert!(fl.level.is_finite() && fl.years.iter().all(|v| v.is_finite()));
            }
        }
        // n out of its range is brought back into it
        let mut s = Extremes::create();
        s.n = 0;
        s.alpha = 100.0;
        s.refresh();
        assert_eq!((s.n, s.alpha), (1, ALPHA_RANGE[1]));
    }

    /// The batches come at their pace: one by one, then faster, all landed in time.
    #[test]
    fn the_pile_comes_in_at_its_pace() {
        for k in 0..PILE {
            assert_eq!(PILE_PACE.count_by(PILE_PACE.time(k)), k + 1, "{k}");
            if k > 0 {
                assert!(PILE_PACE.time(k) > PILE_PACE.time(k - 1));
            }
        }
        let end = PILE_PACE.time(PILE - 1) + HOLD + FLIGHT;
        assert!(end > 6.0 && end < 10.0, "{end}");
        for hz in [30.0, 60.0, 144.0] {
            let mut p = Pile::new(PileKey { source: Source::Bell, alpha: ALPHA, keep: Keep::Largest, n: 1000, seed: 2 });
            let budget = Budget::new(1e9);
            let mut t = 0.0;
            while t < end + 0.5 {
                p.advance(1.0 / hz, &budget);
                t += 1.0 / hz;
                assert!(p.landed() <= p.kept.len());
            }
            assert_eq!(p.landed(), PILE, "{hz}");
            assert!(!p.busy());
        }
        // paused, nothing moves
        let mut p = Pile::new(PileKey { source: Source::Bell, alpha: ALPHA, keep: Keep::Largest, n: 10, seed: 2 });
        p.advance(0.0, &Budget::new(1e9));
        assert_eq!((p.kept.len(), p.clock), (0, 0.0));
    }

    /// After a change the picture glides to the new one and comes to rest there.
    #[test]
    fn glides_arrive_and_stop() {
        for hz in [30.0f32, 60.0, 144.0] {
            let mut s = Extremes::create();
            s.follow(1.0 / hz, true);
            assert!(!s.look.moving);
            s.source = Source::Pareto;
            s.n = 1000;
            s.refresh();
            let mut frames = 0;
            loop {
                s.follow(1.0 / hz, false);
                frames += 1;
                if !s.look.moving {
                    break;
                }
                assert!(frames < (hz * 3.0) as usize, "{hz}");
            }
            assert_eq!(s.look.pile.get(1), s.shape.pile_x[1] as f32);
        }
    }

    #[test]
    fn the_layout_fits_every_window() {
        for (w, h, inset) in [(1075.0, 1000.0, 0.0), (1400.0, 760.0, 0.0), (390.0, 756.0, 44.0), (578.0, 700.0, 0.0), (820.0, 640.0, 0.0), (3000.0, 2000.0, 0.0)] {
            let lay = Layout::of(Vec2::new(w, h), inset);
            assert!(!lay.compact, "{w}x{h}");
            let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= inset && b.x <= w + 0.5 && b.y <= h + 0.5 && b.x >= a.x && b.y >= a.y;
            for r in [lay.source, lay.pile, lay.second].iter().chain(&lay.sources).chain(&lay.ns).chain(&lay.tabs) {
                assert!(inside(*r), "{w}x{h}: {r:?}");
            }
            // the charts one under another or side by side, never on top of each other
            assert!(lay.source.1.y < lay.ns[0].0.y && lay.ns[0].1.y < lay.pile.0.y, "{w}x{h}");
            let apart = |a: Rect, b: Rect| a.1.x <= b.0.x || b.1.x <= a.0.x || a.1.y <= b.0.y || b.1.y <= a.0.y;
            assert!(apart(lay.pile, lay.second) && apart(lay.source, lay.second), "{w}x{h}");
            assert!(lay.second.1.y - lay.second.0.y > 250.0, "{w}x{h}: {:?}", lay.second);
        }
        assert!(Layout::of(Vec2::new(240.0, 180.0), 44.0).compact);
    }
}
