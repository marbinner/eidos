//! Geometric and negative binomial: waiting for successes.
//!
//! The binomial fixes the number of tries and counts the successes; this turns it round.
//! Tries are made one after another, each a success with chance p, independently, until
//! the first success: the number of the try that brings it, T = 1, 2, 3, ..., is
//! geometric (the library's convention, `Dist::Geometric`; some books count the failures
//! before it, T − 1). Until the r-th success: T is the sum of r geometric waits, and
//! T − r, the failures on the way, is the library's `NegativeBinomial` (which counts
//! failures). The same negative binomial is also a Poisson count whose own mean is drawn
//! from a gamma, with r any positive number.
//!
//! Four pictures share one layout. At the top, the first twelve runs of a simulation, a
//! row each, played try by try; under them the pile their waits make (dots for the first
//! few, then bars of the share of runs) over the exact probabilities (green bars), with
//! the same axis as the rows, so that a run's last dot drops straight into its bar; and a
//! side chart: the chance of success at the next try given none so far (tries), the
//! gamma of the uncertain mean (counts), the two cumulative curves (a rare success
//! against the exponential), or the mean wait for each new kind (collecting).
//!
//! What is said about the distributions is worked out from `math::laws`; what is said
//! about the runs is measured from them (seeded), and the tests at the end hold both.

use super::plot::{self, button, even_row, Axis, Bars, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{Law, NegativeBinomial};
use crate::math::stats::{unit, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "geometric",
    title: "Geometric and negative binomial: waiting for successes",
    group: EACH,
    blurb: "Trying until it works: how long the wait is, why a long run of failures makes success no nearer, and the wait for several successes as a count that spreads more than Poisson's.",
    make: |_| Box::new(Waits::create()),
};

/// How many runs each simulation makes.
const MOST: usize = 4000;
/// The runs drawn as rows, try by try.
const ROWS: usize = 12;
/// The runs drawn as dots in the pile before its bars take over, and the counts of runs
/// landed over which the bars come in and the dots go.
const DOTS: usize = 60;
const BARS_FROM: f64 = 30.0;
const BARS_TO: f64 = 60.0;
/// How long a run's value takes to fall into the pile, and to count in it once there
/// (seconds of the scene's time).
const FLIGHT: f64 = 0.5;
const RAMP: f64 = 0.12;
/// After the rows: runs made a second, growing by this share of themselves each second,
/// up to the cap.
const GROWTH: f64 = 0.9;
const RATE_CAP: f64 = 1200.0;
/// Runs at risk before their own chance at the next try is shown.
const AT_RISK: f64 = 100.0;
/// The values of r the counts are compared at.
const COMPARE: [f64; 3] = [1.0, 4.0, 20.0];
/// The most dots a row draws.
const ROW_DOTS_MOST: usize = 1200;

// ----- what is shown ----------------------------------------------------------------------

/// What the picture is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Show {
    /// Tries until the r-th success (r = 1: the geometric).
    Tries,
    /// The negative binomial as a count of events, with a mean fixed.
    Counts,
    /// The wait for a rare success, in units of 1/p tries, against the exponential.
    Rare,
    /// Collecting every one of n kinds.
    Collect,
}

/// The negative binomial's two stories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Face {
    /// A Poisson count whose mean is drawn first from a gamma.
    Mixture,
    /// The failures before the r-th success.
    Failures,
}

/// Every setting a picture depends on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    view: Show,
    /// The chance of success at each try (tries, rare).
    p: f64,
    /// The successes awaited (tries: whole; counts: any positive number, whole for the
    /// failures' face).
    r: f64,
    /// Tries: the runs still waiting after this many tries are followed on.
    m: usize,
    /// Counts: the mean count, and its story.
    mean: f64,
    face: Face,
    /// Counts: the bars at r = 1, 4 and 20 drawn too.
    compare: bool,
    /// Collect: the number of kinds.
    n: usize,
    seed: u64,
}

impl Setting {
    const fn tries(p: f64, r: f64, m: usize, seed: u64) -> Setting {
        Setting { view: Show::Tries, p, r, m, mean: 4.0, face: Face::Mixture, compare: false, n: 6, seed }
    }

    /// The successes awaited, as the view takes them.
    fn r(&self) -> f64 {
        match self.view {
            Show::Tries => self.r.round().clamp(1.0, 10.0),
            Show::Counts if self.face == Face::Failures => self.r.round().clamp(1.0, 100.0),
            Show::Counts => self.r.clamp(0.2, 100.0),
            _ => 1.0,
        }
    }

    /// The chance a try succeeds: the counts' own is r/(r + μ).
    fn p(&self) -> f64 {
        match self.view {
            Show::Counts => self.r() / (self.r() + self.mean),
            Show::Rare => self.p.clamp(0.02, 0.5),
            _ => self.p.clamp(0.05, 1.0),
        }
    }

    /// The law of a run's value, where one law gives it: the failures before the r-th
    /// success (tries: the value is this plus r).
    fn negative_binomial(&self) -> NegativeBinomial {
        NegativeBinomial { r: self.r(), p: self.p() }
    }
}

/// One of the "things to try": every setting its lesson depends on.
struct Trial {
    button: &'static str,
    caption: &'static str,
    set: Setting,
}

/// The experiments' seeds (see the tests for what each gives).
const SIX_SEED: u64 = 11;

const TRIALS: [Trial; 6] = [
    Trial {
        button: "waiting for a six",
        caption: r"A die thrown until a six comes up: each throw a success with chance $p = 1/6$. Each green bar is $5/6$ of the one before, so the most likely wait is the shortest, one throw. The mean wait is $1/p = 6$ throws, yet half the waits are 4 throws or fewer (the median): a few very long waits pull the mean up. In these 4 000 runs the mean was MEAN6 and the longest LONG6.",
        set: Setting::tries(1.0 / 6.0, 1.0, 0, SIX_SEED),
    },
    Trial {
        button: "still waiting after ten",
        caption: r"Keep only the runs with no six in their first ten throws (orange): SURV10 of these 4 000, close to the share $(5/6)^{10} = 0.16$ expected. Count their throws again from the eleventh, and their further wait has the first wait's distribution again: the orange lids, the distribution of that further wait, lie exactly on the green bars, and these runs' own orange bars follow them. Ten failures make a six no nearer: the chance at the next throw is still $1/6$ (the flat line, in the side chart). For a six to be due, that chance would have to rise with the wait; with independent throws and a fixed chance it cannot.",
        set: Setting::tries(1.0 / 6.0, 1.0, 10, SIX_SEED),
    },
    Trial {
        button: "the third success",
        caption: r"Throw until the third six. The wait is three geometric waits one after another, so its mean is $3/p = 18$ throws and its variance $3(1-p)/p^2 = 90$ (standard deviation 9.5). The bars are now a hump: the most likely waits are 12 and 13 throws (a tie). The chance that the next throw brings the third six, given it has not come, now rises with the wait towards $1/6$: a run still waiting at the 18th throw or later has most likely had two sixes already, and needs only one more.",
        set: Setting::tries(1.0 / 6.0, 3.0, 0, 11),
    },
    Trial {
        button: "counts that spread more",
        caption: r"Counts with mean 4, each a Poisson count whose own mean $\lambda$ is drawn first from a gamma (the side chart). The variance is $4 + 4^2/r$: 20 at $r = 1$, 8 at $r = 4$ (the bars) and 4.8 at $r = 20$, each drawn as a green outline, always above the Poisson's 4 (orange) and closer to it as $r$ grows. The tail shows it most: a count of 10 or more has probability 0.107, 0.046 and 0.015, against 0.008 for the Poisson. In these 4 000 counts at $r = 4$ the variance was VAR4.",
        set: Setting { view: Show::Counts, p: 0.5, r: 4.0, m: 0, mean: 4.0, face: Face::Mixture, compare: true, n: 6, seed: 5 },
    },
    Trial {
        button: "a small $p$ against the exponential",
        caption: r"With $p = 0.05$, the wait $T$ measured in units of $1/p = 20$ tries, $pT$, against the exponential wait of mean 1 (orange). Both have mean 1; over each try the bars fall by $0.95$ and the curve by $e^{-0.05} = 0.951$. Their cumulative curves (the side chart) are never more than 0.049 apart, at the very start, where no wait can be shorter than one try; at the whole tries they agree to 0.0094. At $p = 0.02$ the two gaps are 0.020 and 0.0037: they shrink with $p$.",
        set: Setting { view: Show::Rare, p: 0.05, r: 1.0, m: 0, mean: 4.0, face: Face::Mixture, compare: false, n: 6, seed: 3 },
    },
    Trial {
        button: "every face of a die",
        caption: r"Throw a die until every face has come up. The first throw always brings a new face; after that a new one comes with chance $5/6$, then $4/6$, ..., $1/6$: six geometric waits one after another, with means 1, 1.2, 1.5, 2, 3 and 6 (the side chart). Their sum, $6(1 + 1/2 + \cdots + 1/6) = 14.7$ throws, is the mean wait. The last face alone takes 6 throws on average, longer than the first four together. In these 4 000 runs the mean was MEAN14.",
        set: Setting { view: Show::Collect, p: 1.0 / 6.0, r: 1.0, m: 0, mean: 4.0, face: Face::Mixture, compare: false, n: 6, seed: 2 },
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;

// ----- the exact distributions -------------------------------------------------------------

/// What the distribution of a run's value is, worked out from the library when a setting
/// changes (nothing here is computed in a frame).
#[derive(Clone, Debug, Default)]
struct Exact {
    /// P(value = first + i) = probs[i], over the range the pile shows.
    first: i64,
    probs: Vec<f64>,
    mean: f64,
    var: f64,
    median: f64,
    /// The most likely values (two where they tie).
    modes: Vec<i64>,
    /// The pile's x range (in its own units: tries, a count, or p times the tries) and the
    /// top of its y range.
    x: [f64; 2],
    top: f64,
    /// Tries: the chance of success at try k given none before, from k = first.
    hazard: Vec<f64>,
    /// Tries: P(T > m), and the further wait of the runs still waiting after m tries,
    /// P(T = m + j | T > m) for j = 1, 2, ... (from j = 1).
    beyond_m: f64,
    after_m: Vec<f64>,
    /// Counts: the Poisson of the same mean, and the negative binomials compared, from 0.
    poisson: Vec<f64>,
    others: Vec<(f64, Vec<f64>)>,
    /// Counts: the right end of the chart of the gamma of the mean λ (shape r, rate r/μ).
    gamma_x: f64,
    /// Rare: the greatest gap between the cumulative curves of p T and of the exponential
    /// of mean 1, and where it is (x); the greatest at the whole tries.
    gap: f64,
    gap_at: f64,
    gap_whole: f64,
    /// Collect: the mean wait for each new kind.
    stages: Vec<f64>,
    /// The top of the side chart's y range.
    side_top: f64,
}

impl Exact {
    fn of(s: &Setting) -> Exact {
        match s.view {
            Show::Tries => Exact::tries(s),
            Show::Counts => Exact::counts(s),
            Show::Rare => Exact::rare(s),
            Show::Collect => Exact::collect(s.n.clamp(2, 40)),
        }
    }

    /// The tries until the r-th success: T = X + r, X the negative binomial's failures.
    fn tries(s: &Setting) -> Exact {
        let (r, p) = (s.r(), s.p());
        let nb = s.negative_binomial();
        let last = (nb.upper_quantile(0.004) + r).max(r + 9.0).min(r + 20_000.0);
        let last = if last.is_finite() { last as i64 } else { r as i64 + 9 };
        let rr = r as i64;
        let density = |k: i64| if k >= rr { nb.density((k - rr) as f64) } else { 0.0 };
        let probs: Vec<f64> = (1..=last).map(density).collect();
        // (where no run can still be waiting, with p = 1 beyond the r-th try, it has no value)
        let hazard: Vec<f64> = (1..=last).map(|k| if k >= rr { nb.hazard((k - rr) as f64) } else { 0.0 }).collect();
        let m = s.m as i64;
        let beyond_m = if m < rr { 1.0 } else { nb.survival((m - rr) as f64) };
        let after_m: Vec<f64> = if s.m > 0 && beyond_m > 0.0 { (1..=last).map(|j| density(m + j) / beyond_m).collect() } else { Vec::new() };
        let most = probs.iter().chain(&after_m).copied().fold(0.0, f64::max);
        let hazard_top = hazard.iter().copied().filter(|h| h.is_finite()).fold(0.0, f64::max).max(p);
        Exact {
            first: 1,
            modes: modes(1, &probs),
            probs,
            mean: r / p,
            var: r * (1.0 - p) / (p * p),
            median: nb.median() + r,
            x: [0.5, last as f64 + 0.5],
            top: most * 1.18,
            side_top: (hazard_top * 1.55).min(1.12),
            hazard,
            beyond_m,
            after_m,
            ..Default::default()
        }
    }

    /// A count with mean μ: the negative binomial with r and p = r/(r + μ), the Poisson of
    /// the same mean, and the gamma of the mean.
    fn counts(s: &Setting) -> Exact {
        let (r, mu) = (s.r(), s.mean);
        let nb = s.negative_binomial();
        let last = nb.upper_quantile(0.004).max(10.0).min(5000.0);
        let last = if last.is_finite() { last as i64 } else { 10 };
        let probs: Vec<f64> = (0..=last).map(|k| nb.density(k as f64)).collect();
        let poisson_law = Dist::Poisson { mean: mu };
        let poisson: Vec<f64> = (0..=last).map(|k| Law::density(&poisson_law, k as f64)).collect();
        let others: Vec<(f64, Vec<f64>)> = COMPARE
            .iter()
            .map(|&q| {
                let law = NegativeBinomial { r: q, p: q / (q + mu) };
                (q, (0..=last).map(|k| law.density(k as f64)).collect())
            })
            .collect();
        let mut most = probs.iter().chain(&poisson).copied().fold(0.0, f64::max);
        if s.compare {
            most = others.iter().flat_map(|o| o.1.iter()).copied().fold(most, f64::max);
        }
        let gamma = Dist::Gamma { shape: r, rate: r / mu };
        let gamma_x = Law::upper_quantile(&gamma, 0.01).max(2.0 * mu).min(10.0 * mu);
        let gamma_x = if gamma_x.is_finite() { gamma_x } else { 4.0 * mu };
        // (a density infinite at 0, for r below 1, runs off the top: the chart is as tall
        // as the curve beyond its first fortieth)
        let gamma_top = (0..=200).map(|i| gamma_x * (0.025 + 0.975 * i as f64 / 200.0)).map(|x| Law::density(&gamma, x)).fold(0.0, f64::max) * 1.2;
        Exact {
            first: 0,
            modes: modes(0, &probs),
            probs,
            mean: mu,
            var: mu + mu * mu / r,
            median: nb.median(),
            x: [-0.5, last as f64 + 0.5],
            top: most * 1.18,
            poisson,
            others,
            gamma_x,
            side_top: gamma_top,
            beyond_m: 1.0,
            ..Default::default()
        }
    }

    /// A rare success: T geometric with a small p, shown as p T against the exponential
    /// of mean 1. Its bars are densities: P(T = k)/p over (p(k − 1), pk].
    fn rare(s: &Setting) -> Exact {
        let p = s.p();
        let g = Dist::Geometric { p };
        let last = (5.0 / p).ceil() as i64;
        let probs: Vec<f64> = (1..=last).map(|k| Law::density(&g, k as f64)).collect();
        // the cumulative curves: p T's is a staircase, rising at each p k; the gap is
        // greatest just before a rise or just at one
        let (mut gap, mut gap_at, mut gap_whole) = (0.0f64, 0.0, 0.0f64);
        for k in 1..=(40.0 / p).ceil() as i64 {
            let x = p * k as f64;
            let before = Law::cdf(&g, (k - 1) as f64);
            let after = Law::cdf(&g, k as f64);
            let smooth = -(-x).exp_m1();
            if (smooth - before).abs() > gap {
                gap = (smooth - before).abs();
                gap_at = x;
            }
            if (after - smooth).abs() > gap {
                gap = (after - smooth).abs();
                gap_at = x;
            }
            gap_whole = gap_whole.max((after - smooth).abs());
        }
        Exact {
            first: 1,
            modes: vec![1],
            probs,
            mean: 1.0 / p,
            var: (1.0 - p) / (p * p),
            median: Law::median(&g),
            x: [0.0, 5.0],
            top: 1.15,
            side_top: 1.08,
            gap,
            gap_at,
            gap_whole,
            beyond_m: 1.0,
            ..Default::default()
        }
    }

    /// Collecting n kinds: T = G₁ + ... + Gₙ, Gᵢ geometric with chance (n − i + 1)/n. Its
    /// probabilities by adding one wait at a time: with Y = X + G and G geometric with
    /// chance q, P(Y = k) = (1 − q) P(Y = k − 1) + q P(X = k − 1).
    fn collect(n: usize) -> Exact {
        let chances: Vec<f64> = (1..=n).map(|i| (n - i + 1) as f64 / n as f64).collect();
        let mean: f64 = chances.iter().map(|q| 1.0 / q).sum();
        let var: f64 = chances.iter().map(|q| (1.0 - q) / (q * q)).sum();
        let room = (mean + 14.0 * var.sqrt() + 12.0).ceil() as usize;
        let mut x = vec![0.0f64; room + 1];
        x[0] = 1.0;
        for &q in &chances {
            let mut y = vec![0.0f64; room + 1];
            for k in 1..=room {
                y[k] = (1.0 - q) * y[k - 1] + q * x[k - 1];
            }
            x = y;
        }
        // the range drawn: up to where all but 0.004 is covered
        let mut sum = 0.0;
        let mut last = room;
        for (k, v) in x.iter().enumerate() {
            sum += v;
            if sum >= 0.996 {
                last = k;
                break;
            }
        }
        let last = last.max(n + 8);
        let probs: Vec<f64> = x[1..=last.min(room)].to_vec();
        let mut cum = 0.0;
        let median = probs
            .iter()
            .enumerate()
            .find_map(|(i, v)| {
                cum += v;
                (cum >= 0.5).then_some(i as f64 + 1.0)
            })
            .unwrap_or(mean);
        let stages: Vec<f64> = chances.iter().map(|q| 1.0 / q).collect();
        Exact {
            first: 1,
            modes: modes(1, &probs),
            top: probs.iter().copied().fold(0.0, f64::max) * 1.18,
            probs,
            mean,
            var,
            median,
            x: [0.5, last as f64 + 0.5],
            side_top: n as f64 * 1.2,
            stages,
            beyond_m: 1.0,
            ..Default::default()
        }
    }

    /// P(value = k), 0 outside the range kept.
    fn prob(&self, k: i64) -> f64 {
        usize::try_from(k - self.first).ok().and_then(|i| self.probs.get(i)).copied().unwrap_or(0.0)
    }

    fn sd(&self) -> f64 {
        self.var.max(0.0).sqrt()
    }
}

/// The values whose probability is the greatest (within a part in a billion: two that tie
/// in exact arithmetic may differ in the last digits), from `first`.
fn modes(first: i64, probs: &[f64]) -> Vec<i64> {
    let most = probs.iter().copied().fold(0.0, f64::max);
    probs.iter().enumerate().filter(|(_, v)| **v >= most * (1.0 - 1e-9)).map(|(i, _)| first + i as i64).collect()
}

// ----- the runs ----------------------------------------------------------------------------

/// A run drawn as a row: its dots (where along the row, in the row's units, and whether
/// each is marked: a success, a new kind, an event) and how long it is in those units.
#[derive(Clone, Debug, Default)]
struct Row {
    dots: Vec<(f64, bool)>,
    length: f64,
}

/// The runs of one simulation, all made at once from the seed (each is a few random
/// numbers, so four thousand cost well under a millisecond); the story then shows them
/// arriving.
#[derive(Clone, Debug, Default)]
struct Runs {
    /// What each run came to, in the order they are made: the try that brought the r-th
    /// success (tries, rare), the count (counts), the throws to see every kind (collect).
    value: Vec<f64>,
    /// The first `ROWS` runs, as rows.
    rows: Vec<Row>,
    /// Counts with a gamma mean: each run's mean λ.
    lambda: Vec<f64>,
    /// Collect: each run's wait for each new kind, n a run.
    stages: Vec<u32>,
}

impl Runs {
    /// Every run of a setting, made from its seed. Each wait for a success is made from
    /// one uniform random number (the geometric's quantile at it: the same distribution
    /// as trying one try after another), so that the same seed at a nearby p gives
    /// nearby waits, and a slider moves the pile smoothly.
    fn make(s: &Setting) -> Runs {
        let mut rng = Rng::new(s.seed);
        let mut runs = Runs { value: Vec::with_capacity(MOST), ..Default::default() };
        let (r, p) = (s.r(), s.p());
        let geometric = |p: f64, rng: &mut Rng| Dist::Geometric { p }.sample(rng).max(1.0);
        for i in 0..MOST {
            let row = i < ROWS;
            match s.view {
                Show::Tries | Show::Rare => {
                    let (mut t, mut marks) = (0.0, Vec::new());
                    for _ in 0..r as usize {
                        t += geometric(p, &mut rng);
                        marks.push(t);
                    }
                    runs.value.push(t);
                    if row {
                        let unit = if s.view == Show::Rare { p } else { 1.0 };
                        runs.rows.push(tries_row(t, &marks, unit));
                    }
                }
                Show::Counts if s.face == Face::Failures => {
                    let (mut t, mut marks) = (0.0, Vec::new());
                    for _ in 0..r as usize {
                        t += geometric(p, &mut rng);
                        marks.push(t);
                    }
                    runs.value.push(t - r);
                    if row {
                        runs.rows.push(tries_row(t, &marks, 1.0));
                    }
                }
                Show::Counts => {
                    let lambda = Dist::Gamma { shape: r, rate: r / s.mean }.sample(&mut rng);
                    let count = if lambda > 0.0 && lambda.is_finite() { Dist::Poisson { mean: lambda }.sample(&mut rng) } else { 0.0 };
                    runs.value.push(count);
                    runs.lambda.push(lambda);
                    if row {
                        // (given the count, the events of a Poisson stream fall evenly over
                        // the stretch of time)
                        let mut times: Vec<f64> = (0..(count as usize).min(ROW_DOTS_MOST)).map(|_| unit(&mut rng)).collect();
                        times.sort_by(f64::total_cmp);
                        runs.rows.push(Row { dots: times.into_iter().map(|t| (t, true)).collect(), length: 1.0 });
                    }
                }
                Show::Collect => {
                    let n = s.n.clamp(2, 40);
                    let (mut t, mut marks) = (0.0, Vec::new());
                    for k in 1..=n {
                        let gap = geometric((n - k + 1) as f64 / n as f64, &mut rng);
                        runs.stages.push(gap.min(u32::MAX as f64) as u32);
                        t += gap;
                        marks.push(t);
                    }
                    runs.value.push(t);
                    if row {
                        runs.rows.push(tries_row(t, &marks, 1.0));
                    }
                }
            }
        }
        runs
    }
}

/// A row of tries 1 to t, those in `marks` marked, at `unit` apart (1, or p for the wait
/// in units of 1/p tries).
fn tries_row(t: f64, marks: &[f64], unit: f64) -> Row {
    let count = (t as usize).min(ROW_DOTS_MOST);
    let mut dots: Vec<(f64, bool)> = (1..=count).map(|k| (k as f64 * unit, false)).collect();
    for &m in marks {
        if let Some(d) = dots.get_mut(m as usize - 1) {
            d.1 = true;
        }
    }
    Row { dots, length: t * unit }
}

/// The clock of runs arriving: the first `ROWS` played try by try, each taking time in
/// proportion to its length (a long wait takes long), quicker one after another; then
/// the rest at a rate that grows. A run is made when its last try is played, falls into
/// the pile for `FLIGHT` seconds and counts there over `RAMP` more.
#[derive(Clone, Debug, Default)]
struct Story {
    /// Runs made so far, the one being played counted in part (0 to `MOST`).
    made: f64,
    /// Seconds of the scene's time since the story began.
    clock: f64,
    /// When each run made so far was made.
    made_at: Vec<f64>,
    /// How long each row's run takes to play.
    plays: Vec<f64>,
    playing: bool,
}

impl Story {
    /// From the start, playing: the rows' runs taking time by their lengths (`lengths`,
    /// and their mean `typical`).
    fn begin(lengths: &[f64], typical: f64) -> Story {
        let plays = lengths
            .iter()
            .enumerate()
            .map(|(i, len)| {
                let share = if typical > 0.0 && len.is_finite() { len / typical } else { 1.0 };
                (1.2 * share * 0.78f64.powi(i as i32)).clamp(0.08, 3.5)
            })
            .collect();
        Story { made: 0.0, clock: 0.0, made_at: Vec::with_capacity(MOST), plays, playing: true }
    }

    /// Everything made and landed at once.
    fn finished() -> Story {
        let mut s = Story { made: MOST as f64, clock: FLIGHT + RAMP + 1.0, ..Default::default() };
        s.made_at = vec![0.0; MOST];
        s
    }

    /// `dt` seconds of the scene's time on.
    fn advance(&mut self, dt: f64) {
        if !self.playing || dt.is_nan() || dt <= 0.0 {
            return;
        }
        let mut left = dt.min(0.25);
        while left > 0.0 && self.made < MOST as f64 {
            let i = self.made.floor() as usize;
            let rate = if i < ROWS {
                1.0 / self.plays.get(i).copied().unwrap_or(0.1).max(1e-3)
            } else {
                (GROWTH * self.made.max(4.0)).min(RATE_CAP)
            };
            // (in steps that end where a run is made, or after 1/240 s at most)
            let to_next = (i as f64 + 1.0 - self.made) / rate;
            let step = left.min(to_next).min(1.0 / 240.0);
            self.made += step * rate;
            self.clock += step;
            left -= step;
            if step >= to_next - 1e-12 {
                self.made = (i + 1) as f64;
                self.made_at.push(self.clock);
            }
        }
        self.clock += left;
        if self.made >= MOST as f64 && self.landed_whole() >= MOST {
            self.playing = false;
        }
    }

    /// How far run i has been played: 0 before, 1 once made.
    fn progress(&self, i: usize) -> f64 {
        (self.made - i as f64).clamp(0.0, 1.0)
    }

    /// How much run i counts in the pile: 0 until it has fallen, 1 once it has landed.
    fn weight(&self, i: usize) -> f64 {
        match self.made_at.get(i) {
            Some(t) => ((self.clock - t - FLIGHT) / RAMP).clamp(0.0, 1.0),
            None => 0.0,
        }
    }

    /// How far run i has fallen: 0 as it is made, 1 once in the pile (None before it is made).
    fn fall(&self, i: usize) -> Option<f64> {
        self.made_at.get(i).map(|t| ((self.clock - t) / FLIGHT).clamp(0.0, 1.0))
    }

    /// The runs landed whole (they are a prefix: runs are made in order).
    fn landed_whole(&self) -> usize {
        self.made_at.partition_point(|t| self.clock - t >= FLIGHT + RAMP)
    }
}

/// What the runs landed so far show, as weights (a run landing counts in part).
#[derive(Clone, Debug, Default)]
struct Seen {
    /// How many runs have landed (in part), and how many whole.
    n: f64,
    whole: usize,
    /// Their values' weights from `first`, over the pile's range (the rest beyond it).
    first: i64,
    hist: Vec<f64>,
    mean: f64,
    var: f64,
    longest: f64,
    /// Tries: the runs still waiting after m, and their further waits from j = 1.
    survivors: f64,
    after: Vec<f64>,
    /// Tries: the runs' own chance of success at try k given none before, from k = 1 (NaN
    /// where none was still waiting), and how many were still waiting.
    hazard: Vec<f64>,
    at_risk: Vec<f64>,
    /// Collect: their mean wait for each new kind.
    stages: Vec<f64>,
    /// Counts with a gamma mean: the weights of their means λ in 30 bins over the gamma's
    /// chart.
    lambda: Vec<f64>,
}

impl Seen {
    fn of(s: &Setting, exact: &Exact, runs: &Runs, story: &Story) -> Seen {
        let made = story.made_at.len().min(runs.value.len());
        let span = exact.probs.len();
        let mut seen = Seen { first: exact.first, hist: vec![0.0; span], whole: story.landed_whole(), ..Default::default() };
        let (mut sum, mut sum2, mut longest) = (0.0, 0.0, 0.0f64);
        let m = s.m as f64;
        let tries = s.view == Show::Tries;
        if tries {
            seen.after = vec![0.0; span];
        }
        let n_kinds = s.n.clamp(2, 40);
        if s.view == Show::Collect {
            seen.stages = vec![0.0; n_kinds];
        }
        let mixture = s.view == Show::Counts && s.face == Face::Mixture;
        if mixture {
            seen.lambda = vec![0.0; 30];
        }
        for i in 0..made {
            let w = story.weight(i);
            if w <= 0.0 {
                continue;
            }
            let v = runs.value[i];
            seen.n += w;
            sum += w * v;
            sum2 += w * v * v;
            longest = longest.max(v);
            if let Some(h) = usize::try_from(v as i64 - exact.first).ok().and_then(|k| seen.hist.get_mut(k)) {
                *h += w;
            }
            if tries && s.m > 0 && v > m {
                seen.survivors += w;
                if let Some(a) = seen.after.get_mut((v - m) as usize - 1) {
                    *a += w;
                }
            }
            if s.view == Show::Collect {
                for (k, st) in seen.stages.iter_mut().enumerate() {
                    *st += w * runs.stages.get(i * n_kinds + k).copied().unwrap_or(0) as f64;
                }
            }
            if mixture {
                let l = runs.lambda.get(i).copied().unwrap_or(0.0);
                let bin = (l / exact.gamma_x * 30.0).floor();
                if (0.0..30.0).contains(&bin) {
                    seen.lambda[bin as usize] += w;
                }
            }
        }
        if seen.n > 0.0 {
            seen.mean = sum / seen.n;
            seen.var = (sum2 / seen.n - seen.mean * seen.mean).max(0.0) * if seen.n > 1.0 { seen.n / (seen.n - 1.0) } else { 1.0 };
            for st in &mut seen.stages {
                *st /= seen.n;
            }
        }
        seen.longest = longest;
        if tries {
            // at risk at try k: the runs whose wait is k or longer (those beyond the range
            // counted too)
            let beyond = seen.n - seen.hist.iter().sum::<f64>();
            let mut at_risk = beyond;
            let (mut hazard, mut risk) = (vec![f64::NAN; span], vec![0.0; span]);
            for k in (0..span).rev() {
                at_risk += seen.hist[k];
                risk[k] = at_risk;
                if at_risk > 0.0 {
                    hazard[k] = seen.hist[k] / at_risk;
                }
            }
            seen.hazard = hazard;
            seen.at_risk = risk;
        }
        seen
    }

    /// The share of the runs landed with value k.
    fn share(&self, k: i64) -> f64 {
        if self.n <= 0.0 {
            return 0.0;
        }
        usize::try_from(k - self.first).ok().and_then(|i| self.hist.get(i)).map_or(0.0, |h| h / self.n)
    }
}

// ----- the scene ---------------------------------------------------------------------------

pub struct Waits {
    set: Setting,
    exact: Exact,
    runs: Runs,
    story: Story,
    seen: Seen,
    /// The landed weight and clock `seen` was worked out at (it is worked out again only
    /// when they change).
    seen_at: (f64, f64),
    /// The pile's x range, y top and the side chart's y top, as drawn (gliding).
    ranges: Glide,
    /// The green bars, the runs' bars, the orange lids, the histogram of the runs' means λ.
    bars: Bars,
    sample: Bars,
    lids: Bars,
    after: Bars,
    lambdas: Bars,
    /// The marks of the pile (mean, median, the runs' mean, the line after m), as drawn.
    marks: Glide,
    /// The heights of the runs' own chance at each try, as drawn.
    seen_dots: Glide,
    labels: [Labels; 3],
    axes: [Axis; 4],
    /// The canvas and view last drawn (a new one is drawn at once, without gliding).
    canvas: Option<(Vec2, Show)>,
    moving: bool,
    /// New runs asked for so far (each a new seed).
    fresh: u64,
}

impl Waits {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Waits {
        let mut s = Waits {
            set: TRIALS[OPENING].set,
            exact: Exact::default(),
            runs: Runs::default(),
            story: Story::default(),
            seen: Seen::default(),
            seen_at: (f64::NAN, f64::NAN),
            ranges: Glide::default(),
            bars: Bars::default(),
            sample: Bars::default(),
            lids: Bars::default(),
            after: Bars::default(),
            lambdas: Bars::default(),
            marks: Glide::default(),
            seen_dots: Glide::default(),
            labels: Default::default(),
            axes: Default::default(),
            canvas: None,
            moving: false,
            fresh: 0,
        };
        s.set_up(OPENING);
        s
    }

    /// Set up one of the experiments: every setting it depends on, and its runs played
    /// from the start.
    fn set_up(&mut self, k: usize) {
        self.set = TRIALS[k.min(TRIALS.len() - 1)].set;
        self.remake(true);
    }

    /// The runs of the setting as it is now, made afresh: played from the start, or all
    /// landed at once (a slider moved).
    fn remake(&mut self, play: bool) {
        self.exact = Exact::of(&self.set);
        self.runs = Runs::make(&self.set);
        self.story = if play { Story::begin(&self.row_lengths(), self.typical_length()) } else { Story::finished() };
        self.seen_at = (f64::NAN, f64::NAN);
        self.refresh_seen();
    }

    /// A setting changed by a control: the same seed's runs for it, all landed.
    fn changed(&mut self) {
        self.remake(false);
    }

    /// The rows' lengths in tries (or, for the counts with a gamma mean, 1 each).
    fn row_lengths(&self) -> Vec<f64> {
        self.runs
            .rows
            .iter()
            .map(|row| match self.set.view {
                Show::Rare => row.length / self.set.p(),
                _ => row.length,
            })
            .collect()
    }

    /// A typical row's length, in the same units.
    fn typical_length(&self) -> f64 {
        match self.set.view {
            Show::Tries | Show::Rare => self.set.r() / self.set.p(),
            Show::Counts if self.set.face == Face::Failures => self.set.r() + self.set.mean,
            Show::Counts => 1.0,
            Show::Collect => self.exact.mean,
        }
    }

    /// Work out what the landed runs show, if anything has landed since it was last.
    fn refresh_seen(&mut self) {
        let key = (self.story.made_at.len() as f64 + self.story.landed_whole() as f64 * 1e-7, self.story.clock);
        let landing = self.story.made_at.len() > self.story.landed_whole();
        if self.seen_at.0 == key.0 && !landing && !self.seen_at.0.is_nan() {
            return;
        }
        self.seen = Seen::of(&self.set, &self.exact, &self.runs, &self.story);
        self.seen_at = key;
    }

    /// Everything landed at once (the tests' end of an experiment, and "all at once").
    fn settle(&mut self) {
        self.story = Story::finished();
        self.seen_at = (f64::NAN, f64::NAN);
        self.refresh_seen();
    }

    /// The same runs again, from the start.
    fn replay(&mut self) {
        self.story = Story::begin(&self.row_lengths(), self.typical_length());
        self.seen_at = (f64::NAN, f64::NAN);
        self.refresh_seen();
    }

    /// New runs (a new seed), played from the start.
    fn new_runs(&mut self) {
        self.fresh += 1;
        self.set.seed = 1000 + self.fresh;
        self.remake(true);
    }

    /// The scene's time on: runs arrive and land.
    fn work(&mut self, dt: f32) {
        self.story.advance(dt as f64);
        self.refresh_seen();
    }

    /// How much the bars of shares count, against the dots, as the runs land: 0 below
    /// `BARS_FROM` runs, 1 from `BARS_TO`.
    fn bar_share(&self) -> f64 {
        ((self.seen.n - BARS_FROM) / (BARS_TO - BARS_FROM)).clamp(0.0, 1.0)
    }
}

// ----- words -------------------------------------------------------------------------------

/// p as a label names it: 1/6 where it is, else its digits.
fn p_name(p: f64) -> String {
    if (p - 1.0 / 6.0).abs() < 1e-9 {
        "1/6".to_string()
    } else {
        num_short(p, 3)
    }
}

/// 1 − p, the same way.
fn q_name(p: f64) -> String {
    if (p - 1.0 / 6.0).abs() < 1e-9 {
        "5/6".to_string()
    } else {
        num_short(1.0 - p, 3)
    }
}

/// A number to three figures, whole where it is whole.
fn short(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e6 {
        num_count(v.round() as i64)
    } else {
        num_sig(v, 3)
    }
}

/// The most likely values as words.
fn modes_words(modes: &[i64]) -> String {
    match modes {
        [a] => num_count(*a),
        [a, b] => format!("{} and {} (a tie)", num_count(*a), num_count(*b)),
        _ => "?".to_string(),
    }
}

impl Waits {
    /// What the runs are, in a sentence, over the picture.
    fn head_words(&self) -> String {
        let s = &self.set;
        let p = s.p();
        match s.view {
            Show::Tries if s.r() == 1.0 => format!(
                r"Tries one after another, each a success with chance $p = {}$, independently, until the first success. $T$, the number of the try that brings it ($1, 2, 3, \ldots$), is geometric.",
                p_name(p)
            ),
            Show::Tries => format!(
                r"Tries one after another, each a success with chance $p = {}$, until the {} success. $T$, the number of the try that brings it, is the sum of {} geometric waits.",
                p_name(p),
                ordinal(s.r() as usize),
                s.r()
            ),
            Show::Counts if s.face == Face::Mixture => format!(
                r"Counts with mean $\mu = {}$: each a Poisson count whose own mean $\lambda$ is drawn first from a gamma with shape $r = {}$. Their distribution is the negative binomial.",
                num_short(s.mean, 3),
                num_short(s.r(), 3)
            ),
            Show::Counts => format!(
                r"The same counts told the other way: the failures before the {} success, each try a success with chance $p = r/(r + \mu) = {}$.",
                ordinal(s.r() as usize),
                num_short(p, 3)
            ),
            Show::Rare => format!(
                r"A success with a small chance $p = {}$ a try, its wait $T$ measured in units of $1/p = {}$ tries: $pT$, against the exponential wait of mean 1.",
                num_short(p, 3),
                num_short(1.0 / p, 3)
            ),
            Show::Collect if s.n == 6 => r"A die thrown until every face has come up: each new face a geometric wait whose chance falls as the faces are collected.".to_string(),
            Show::Collect => format!(
                r"Draws of {} kinds, each kind as likely, until every kind has come up: each new kind a geometric wait whose chance falls as the kinds are collected.",
                s.n.clamp(2, 40)
            ),
        }
    }
}

/// "first", "second", "3rd", ... up to the tenth in words.
fn ordinal(k: usize) -> String {
    const WORDS: [&str; 10] = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];
    match k {
        1..=10 => WORDS[k - 1].to_string(),
        _ => format!("{k}th"),
    }
}

// ----- the layout --------------------------------------------------------------------------

/// Kinds of line of this scene's own, whose numbers of points change (see `plot::apart`).
const LIDS: u8 = OWN;
const PROFILES: u8 = OWN + 1;
const SIDE: u8 = OWN + 2;
const COUNT_TICKS: u8 = OWN + 3;
const LEADERS: u8 = OWN + 4;
const OUTLINE: u8 = OWN + 5;
const AFTER: u8 = OWN + 6;
/// Dot batches: the rows' tries, the pile's dots, the side chart's exact points, the
/// runs' own points there, the profiles' points.
const ROW_DOTS: u8 = 0;
const PILE_DOTS: u8 = 1;
const SIDE_DOTS: u8 = 2;
const SEEN_DOTS: u8 = 3;
const PROFILE_DOTS: u8 = 4;

/// Where everything goes on a canvas (logical pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Text sizes: words, small print.
    text: f32,
    small: f32,
    /// The sentence at the top (none on a phone), and the buttons.
    head: Rect,
    buttons: [Rect; 3],
    /// The rows, the pile under them (the same across), the side chart.
    rows: Rect,
    pile: Rect,
    side: Rect,
    /// The numbers (none on a phone).
    numbers: Rect,
    /// Too small a canvas for more than the pile.
    compact: bool,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 640.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (13.0, 11.5) };
        let side = if narrow { 8.0 } else { 18.0 };
        // room at the left of a chart for its y axis's numbers, and at its right for a
        // scale of counts
        let (left, right) = if narrow { (36.0, 30.0) } else { (50.0, 40.0) };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 10.0 };
        let button_h = 24.0;
        let beside = !narrow && view.x >= 1000.0 && view.x > 1.3 * view.y;
        let column = if beside { (view.x * 0.3).clamp(300.0, 430.0) } else { 0.0 };
        let main_right = view.x - side - right - if beside { column + 20.0 } else { 0.0 };
        let (buttons, head, below) = if narrow {
            let b = even_row(3, side, view.x - side, top, button_h, 6.0);
            ([b[0], b[1], b[2]], (Vec2::new(side, top), Vec2::new(side, top)), top + button_h + 6.0)
        } else {
            let width = 100.0;
            let x0 = view.x - side - 3.0 * width - 12.0;
            let b = even_row(3, x0, view.x - side, top, button_h, 6.0);
            let head = (Vec2::new(side, top), Vec2::new((x0 - 18.0).max(side + 1.0), top + 2.0 * (text + 5.0)));
            ([b[0], b[1], b[2]], head, head.1.y + 8.0)
        };
        // under the head: the rows (a title above them), the pile (a title above, an axis
        // below), and unless beside, a band for the side chart
        let title = if narrow { small + 10.0 } else { text + 14.0 };
        let pile_above = if narrow { 30.0 } else { 44.0 };
        let axis_below = if narrow { 30.0 } else { 36.0 };
        let avail = view.y - below - 6.0;
        let rows_h = (avail * if narrow { 0.15 } else { 0.21 }).clamp(ROWS as f32 * 7.0, ROWS as f32 * 18.0);
        let rows = (Vec2::new(side + left, below + title), Vec2::new(main_right, below + title + rows_h));
        let pile_top = rows.1.y + pile_above;
        let (pile, side_chart, numbers) = if beside {
            let pile = (Vec2::new(side + left, pile_top), Vec2::new(main_right, view.y - axis_below - 6.0));
            let x0 = view.x - side - column + left - 10.0;
            let chart = (Vec2::new(x0, below + pile_above), Vec2::new(view.x - side - 8.0, below + pile_above + (avail * 0.42).max(120.0)));
            let numbers = (Vec2::new(view.x - side - column, chart.1.y + axis_below + 10.0), Vec2::new(view.x - side, view.y - 8.0));
            (pile, chart, numbers)
        } else {
            let rest = view.y - pile_top - axis_below - pile_above - axis_below - 8.0;
            let pile_h = rest * if narrow { 0.62 } else { 0.58 };
            let pile = (Vec2::new(side + left, pile_top), Vec2::new(main_right, pile_top + pile_h));
            let band = pile.1.y + axis_below + pile_above;
            let bottom = view.y - axis_below - 4.0;
            if narrow {
                let chart = (Vec2::new(side + left, band), Vec2::new(view.x - side - 10.0, bottom));
                (pile, chart, (Vec2::ZERO, Vec2::ZERO))
            } else {
                let split = side + (view.x - 2.0 * side) * 0.55;
                let chart = (Vec2::new(side + left, band), Vec2::new(split - 24.0, bottom));
                let numbers = (Vec2::new(split + 10.0, band - pile_above + 6.0), Vec2::new(view.x - side, view.y - 8.0));
                (pile, chart, numbers)
            }
        };
        let compact = pile.1.y - pile.0.y < 70.0 || pile.1.x - pile.0.x < 140.0 || side_chart.1.y - side_chart.0.y < 50.0;
        if compact {
            // the pile alone, filling what there is
            let pile = (Vec2::new(side + 30.0, top + 30.0), Vec2::new(view.x - side - 4.0, view.y - 24.0));
            let none = (Vec2::ZERO, Vec2::ZERO);
            return Layout { view, narrow, text, small, head: none, buttons: [none; 3], rows: none, pile, side: none, numbers: none, compact };
        }
        Layout { view, narrow, text, small, head, buttons, rows, pile, side: side_chart, numbers, compact }
    }

    /// The middle of row i, down the screen.
    fn row_y(&self, i: usize) -> f32 {
        let h = (self.rows.1.y - self.rows.0.y) / ROWS as f32;
        self.rows.0.y + (i as f32 + 0.5) * h
    }

    fn row_h(&self) -> f32 {
        (self.rows.1.y - self.rows.0.y) / ROWS as f32
    }
}

/// A small filled disc on the screen, over the charts: a value falling into the pile
/// (triangles, which `eidos motion` does not follow: many come and go at a time).
fn falling_disc(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    if !(at.is_finite() && radius > 0.0) {
        return;
    }
    let c = f.hud_at(2, at);
    let rim: Vec<Vec3> = (0..10).map(|k| f.hud_at(2, at + Vec2::from_angle(k as f32 * TAU / 10.0) * radius)).collect();
    for k in 0..10 {
        f.dl.tris_alpha.tri(c, rim[k], rim[(k + 1) % 10], color);
    }
}

/// The shown ranges: [x0, x1, pile top, side top].
fn ranges_of(e: &Exact) -> [f32; 4] {
    [e.x[0] as f32, e.x[1] as f32, e.top as f32, e.side_top as f32]
}

impl Scene for Waits {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.story.playing || self.moving
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("purple dot (tries until success): drag the line after $m$ tries    buttons over the picture: pause, new runs, all at once")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
    }

    fn frame(&mut self, f: &mut Frame) {
        let lay = Layout::of(f.view_size(), f.top_inset);
        let tiny = lay.view.x < 120.0 || lay.view.y < 120.0;
        if !tiny && !lay.compact {
            self.buttons(f, &lay);
        }
        self.work(f.dt);
        // the ranges and bars glide to the setting's; a new canvas or view is drawn at once
        let snap = self.canvas != Some((lay.view, self.set.view));
        if snap && !tiny {
            self.canvas = Some((lay.view, self.set.view));
        }
        let goal = ranges_of(&self.exact);
        let mut moving = if snap || self.ranges.shown.len() != 4 {
            self.ranges.snap(&goal);
            false
        } else {
            self.ranges.follow(&goal, f.real_dt, false)
        };
        let (probs, sample, lids) = self.bar_goals();
        let lambdas = self.lambda_goals();
        let after = self.after_goals();
        if snap {
            self.bars.snap(self.exact.first, &probs);
            self.sample.snap(self.exact.first, &sample);
            self.lids.snap(1, &lids);
            self.after.snap(1, &after);
            self.lambdas.snap(0, &lambdas);
        } else {
            moving |= self.bars.follow(self.exact.first, &probs, f.real_dt);
            moving |= self.sample.follow(self.exact.first, &sample, f.real_dt);
            moving |= self.lids.follow(1, &lids, f.real_dt);
            moving |= self.after.follow(1, &after, f.real_dt);
            moving |= self.lambdas.follow(0, &lambdas, f.real_dt);
        }
        let marks = self.mark_goals();
        if snap || self.marks.shown.len() != marks.len() {
            self.marks.snap(&marks);
        } else {
            moving |= self.marks.follow(&marks, f.real_dt, false);
        }
        self.moving = moving;
        if tiny {
            return;
        }
        plot::hold(f, &[AXES, CURVES, MARKS, plot::BUTTONS, LIDS, PROFILES, SIDE, COUNT_TICKS, LEADERS, OUTLINE, AFTER], &[MARKS], &[ROW_DOTS, PILE_DOTS, SIDE_DOTS, SEEN_DOTS, PROFILE_DOTS]);
        let pile = self.pile_plot(&lay);
        if lay.compact {
            self.draw_pile(f, &lay, &pile);
            return;
        }
        self.handle_m(f, &pile);
        self.draw_head(f, &lay);
        self.draw_rows(f, &lay, &pile);
        self.draw_pile(f, &lay, &pile);
        self.draw_side(f, &lay, &pile);
        self.draw_numbers(f, &lay);
        self.draw_falling(f, &lay, &pile);
    }
}

impl Waits {
    /// The heights the green bars, the runs' bars and the orange lids glide to.
    fn bar_goals(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let e = &self.exact;
        let p = self.set.p();
        let rare = self.set.view == Show::Rare;
        let probs: Vec<f64> = e.probs.iter().map(|v| if rare { v / p } else { *v }).collect();
        let shares = self.bar_share();
        let sample: Vec<f64> = (0..e.probs.len()).map(|i| self.seen.share(e.first + i as i64) * shares / if rare { p } else { 1.0 }).collect();
        let lids = if self.set.view == Show::Tries && self.set.m > 0 { e.after_m.clone() } else { Vec::new() };
        (probs, sample, lids)
    }

    /// The shares of the further waits of the runs still waiting after m tries (from j = 1),
    /// coming in with the pile's bars; none unless they are followed.
    fn after_goals(&self) -> Vec<f64> {
        if self.set.view != Show::Tries || self.set.m == 0 || self.seen.survivors <= 0.0 {
            return Vec::new();
        }
        let shares = self.bar_share();
        self.seen.after.iter().map(|w| w / self.seen.survivors * shares).collect()
    }

    /// The heights of the histogram of the runs' means λ (a density), coming in with the
    /// pile's bars; none in the failures' face.
    fn lambda_goals(&self) -> Vec<f64> {
        if self.set.view != Show::Counts || self.set.face != Face::Mixture || self.seen.n <= 0.0 {
            return vec![0.0; 30];
        }
        let w = self.exact.gamma_x / 30.0;
        let shares = self.bar_share();
        (0..30).map(|b| self.seen.lambda.get(b).copied().unwrap_or(0.0) / (self.seen.n * w) * shares).collect()
    }

    /// The marks of the pile: the mean, the median, the runs' mean (in the pile's units).
    fn mark_goals(&self) -> Vec<f32> {
        let unit = if self.set.view == Show::Rare { self.set.p() } else { 1.0 };
        let runs_mean = if self.seen.n > 0.0 { self.seen.mean } else { self.exact.mean };
        vec![(self.exact.mean * unit) as f32, (self.exact.median * unit) as f32, (runs_mean * unit) as f32, self.set.m as f32 + 0.5]
    }

    /// Where the line after m tries is drawn (gliding from one whole number of tries to
    /// the next as m is dragged).
    fn m_line(&self) -> f64 {
        if self.marks.shown.len() == 4 {
            self.marks.get(3) as f64
        } else {
            self.set.m as f64 + 0.5
        }
    }

    /// The handle of m, at the top of its line on the pile (tries only): dragged, it sets
    /// m to the whole number of tries nearest the pointer.
    fn handle_m(&mut self, f: &mut Frame, p: &Plot) {
        if self.set.view != Show::Tries || p.tiny() {
            return;
        }
        let at = self.m_line().max(p.x[0]);
        if let Some((x, _)) = p.handle(f, 1, at, p.y[0] + 0.92 * (p.y[1] - p.y[0]), ASSUMED) {
            let m = (x - 0.5).round().clamp(0.0, 40.0) as usize;
            if m != self.set.m {
                self.set.m = m;
                self.changed();
            }
        }
    }

    /// The pile's chart as drawn (its ranges gliding).
    fn pile_plot(&self, lay: &Layout) -> Plot {
        let r = &self.ranges;
        Plot::new(lay.pile, [r.get(0) as f64, r.get(1) as f64], [0.0, r.get(2).max(1e-6) as f64])
    }

    /// The buttons over the picture.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let first = if self.story.playing {
            "❚❚ pause"
        } else if self.story.made >= MOST as f64 {
            "▶ again"
        } else {
            "▶ play"
        };
        let size = lay.small;
        if button(f, lay.buttons[0], first, size, false) {
            if self.story.playing {
                self.story.playing = false;
            } else if self.story.made >= MOST as f64 && self.story.landed_whole() >= MOST {
                self.replay();
            } else {
                self.story.playing = true;
            }
        }
        if button(f, lay.buttons[1], "new runs", size, false) {
            self.new_runs();
        }
        if button(f, lay.buttons[2], "all at once", size, false) {
            self.settle();
        }
    }

    fn draw_head(&self, f: &mut Frame, lay: &Layout) {
        if lay.narrow {
            return;
        }
        let width = lay.head.1.x - lay.head.0.x;
        if width > 80.0 {
            wrapped_px(f, lay.head.0, width, &self.head_words(), lay.text, pal::TEXT.a(0.9));
        }
    }
}

// ----- the rows ----------------------------------------------------------------------------

impl Waits {
    /// The rows' x range: the pile's, where they share an axis (tries, throws, p T); the
    /// stretch of time 0 to 1 for counts with a gamma mean; the tries of the longest row
    /// for the failures' face.
    fn rows_range(&self, pile: &Plot) -> [f64; 2] {
        match (self.set.view, self.set.face) {
            (Show::Counts, Face::Mixture) => [-0.02, 1.02],
            (Show::Counts, Face::Failures) => {
                let longest = self.runs.rows.iter().map(|r| r.length).fold(0.0, f64::max);
                [0.5, (longest * 1.04 + 1.5).max(10.5)]
            }
            _ => pile.x,
        }
    }

    fn draw_rows(&mut self, f: &mut Frame, lay: &Layout, pile: &Plot) {
        let rows = &self.runs.rows;
        let range = self.rows_range(pile);
        let chart = Plot::new(lay.rows, range, [0.0, 1.0]);
        let (min, max) = lay.rows;
        let lambdas = self.set.view == Show::Counts && self.set.face == Face::Mixture && !lay.narrow;
        chart.backing(f, if lambdas { 48.0 } else { 10.0 }, 6.0, if lay.narrow { lay.small + 12.0 } else { lay.text + 16.0 }, 36.0);
        let title = match (self.set.view, self.set.face) {
            (Show::Counts, Face::Mixture) => "the first 12 counts: each row a stretch of time with its own rate $\\lambda$, its dots the events",
            (Show::Counts, Face::Failures) => "the first 12 counts, try by try: grey dots are failures, the count; cyan ones successes",
            (Show::Collect, _) => "the first 12 runs, throw by throw: cyan dots bring a new kind, grey ones repeat one",
            (Show::Tries, _) if self.set.r() > 1.0 => "the first 12 runs, try by try: grey dots fail, cyan ones succeed; the last ends the run",
            _ => "the first 12 runs, try by try: grey dots fail, the cyan one succeeds",
        };
        let title = if lay.narrow { "the first 12 runs" } else { title };
        f.text_px(Vec2::new(min.x - 30.0, min.y - 6.0), title, if lay.narrow { lay.small } else { lay.text }, pal::TEXT, Align2::LEFT_BOTTOM);
        let row_h = lay.row_h();
        let size = (row_h * 0.42).clamp(2.5, 6.0);
        let big = (row_h * 0.62).clamp(3.5, 8.5);
        let m = self.set.m as f64;
        let following = self.set.view == Show::Tries && self.set.m > 0;
        // the row standing out: the longest (until the runs past m are followed)
        let longest = if following || matches!(self.set.view, Show::Counts) {
            None
        } else {
            (0..rows.len()).max_by(|a, b| rows[*a].length.total_cmp(&rows[*b].length))
        };
        // every row's dots in one batch, in the same order in every frame (those not yet
        // played unseen in their places)
        let mut pts: Vec<(Vec2, f32, Color)> = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let y = lay.row_y(i);
            let played = self.story.progress(i) * row.length;
            let step = row.dots.first().map_or(1.0, |d| d.0.max(1e-9)).min(1.0);
            let survivor = following && self.runs.value.get(i).is_some_and(|v| *v > m);
            for &(x, marked) in &row.dots {
                // (a try comes into sight over the time it takes)
                let seen = if (self.set.view, self.set.face) == (Show::Counts, Face::Mixture) {
                    ((played - x) / 0.04 + 1.0).clamp(0.0, 1.0)
                } else {
                    ((played - (x - step)) / step).clamp(0.0, 1.0)
                } as f32;
                let tries_x = if self.set.view == Show::Rare { x / self.set.p() } else { x };
                let after = following && tries_x > m;
                let color = if marked {
                    if after && survivor {
                        OTHER
                    } else if following && !survivor {
                        DATA.a(0.4)
                    } else {
                        DATA
                    }
                } else if after && survivor {
                    OTHER.a(0.55)
                } else if Some(i) == longest {
                    ALARM.a(0.55)
                } else if following && !survivor {
                    pal::DIM.a(0.3)
                } else {
                    pal::DIM.a(0.62)
                };
                let at = Vec2::new(chart.px_x(x), y);
                let inside = at.x >= min.x - 0.5 && at.x <= max.x + 0.5;
                let shown = if inside { seen } else { 0.0 };
                pts.push((at.max(min).min(max), if marked { big } else { size }, color.a(color.0[3] as f32 / 255.0 * shown)));
            }
        }
        let placed: Vec<(Vec3, f32, Color)> = pts.into_iter().map(|(p, s, c)| (f.hud(p), s, c)).collect();
        let batch = plot::dot_batch(f, ROW_DOTS);
        for (p, s, c) in placed {
            batch.push(p, s, c);
        }
        // each run's value at its end, once played
        for (i, row) in rows.iter().enumerate() {
            if self.story.progress(i) < 1.0 {
                continue;
            }
            let y = lay.row_y(i);
            let v = self.runs.value.get(i).copied().unwrap_or(0.0);
            let end = row.dots.last().map_or(range[0], |d| d.0);
            let (words, color) = match self.set.view {
                Show::Counts => (short(v), pal::DIM),
                _ if Some(i) == longest => (format!("{} (the longest here)", short(v)), ALARM),
                _ => (short(v), pal::DIM),
            };
            let words = if lay.narrow { short(v) } else { words };
            let (at, align) = if self.set.view == Show::Counts && self.set.face == Face::Mixture {
                (Vec2::new(max.x + 6.0, y), Align2::LEFT_CENTER)
            } else {
                let x = chart.px_x(end) + big;
                if x + 30.0 > max.x + 34.0 {
                    (Vec2::new(max.x + 4.0, y), Align2::LEFT_CENTER)
                } else {
                    (Vec2::new(x + 2.0, y), Align2::LEFT_CENTER)
                }
            };
            let words = if chart.px_x(end) > max.x + 1.0 { format!("→ {words}") } else { words };
            f.text_px(at, words, (row_h * 0.8).clamp(8.5, lay.small), color, align);
            if lambdas {
                let l = self.runs.lambda.get(i).copied().unwrap_or(0.0);
                let words = if l < 0.01 { r"$\lambda < 0.01$".to_string() } else { format!(r"$\lambda = {}$", num_short(l, 2)) };
                f.text_px(Vec2::new(min.x - 8.0, y), words, (row_h * 0.75).clamp(8.5, lay.small), TRUTH.a(0.85), Align2::RIGHT_CENTER);
            }
        }
        // the line after m tries, through the rows
        if following {
            chart.vline(f, MARKS, self.m_line(), 1.4, ASSUMED, true);
        }
    }
}

// ----- the pile ----------------------------------------------------------------------------

impl Waits {
    fn draw_pile(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        if p.tiny() {
            return;
        }
        let view = self.set.view;
        p.backing(f, if lay.narrow { 34.0 } else { 48.0 }, if lay.narrow { 28.0 } else { 34.0 }, if lay.narrow { 24.0 } else { 40.0 }, if lay.narrow { 30.0 } else { 40.0 });
        let x_name = match view {
            Show::Tries => r"$T$: the try that brings the success ($1, 2, \ldots$)",
            Show::Counts => r"$X$: the count ($0, 1, 2, \ldots$)",
            Show::Rare => r"$pT$: the wait in units of $1/p$ tries",
            Show::Collect => r"$T$: the throws until every kind has come",
        };
        let x_name = if lay.narrow {
            match view {
                Show::Counts => "$X$",
                Show::Rare => "$pT$",
                _ => "$T$",
            }
        } else {
            x_name
        };
        let goal = self.exact.x;
        self.axes[0].x(f, p, goal, x_name, lay.small);
        let y_name = if view == Show::Rare { "density" } else { "probability" };
        self.axes[1].y(f, p, [0.0, self.exact.top], y_name, lay.small);
        let runs = num_count(self.seen.whole);
        let title = match view {
            Show::Counts => format!("the distribution of the count (green) and {runs} counts (cyan)"),
            _ => format!("the distribution of the wait (green) and {runs} runs (cyan)"),
        };
        let title = if lay.narrow {
            if view == Show::Counts {
                format!("{runs} counts (cyan) and the distribution (green)")
            } else {
                format!("{runs} runs (cyan) and the distribution (green)")
            }
        } else {
            title
        };
        if lay.narrow {
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 16.0), title, lay.small, pal::TEXT, Align2::LEFT_BOTTOM);
        } else {
            p.title(f, &title, lay.text);
        }
        let heights = self.bars.heights();
        let first = self.bars.first();
        let unit = if view == Show::Rare { self.set.p() } else { 1.0 };
        let following = view == Show::Tries && self.set.m > 0 && self.exact.beyond_m > 0.0;
        let m = self.set.m as i64;
        // the green bars (the tail beyond m orange, where the runs past m are followed)
        for (i, h) in heights.iter().enumerate() {
            let k = first + i as i64;
            let (a, b) = if view == Show::Rare { ((k - 1) as f64 * unit, k as f64 * unit) } else { (k as f64 - 0.5, k as f64 + 0.5) };
            let wide = p.width() * ((b - a) / (p.x[1] - p.x[0])) as f32;
            let gap = if wide >= 6.0 { 1.0 } else { 0.0 };
            let color = if following && k > m { OTHER.a(0.4) } else { TRUTH.a(0.42) };
            p.bar(f, a, b, 0.0, *h, gap, color);
        }
        // the runs: dots while they are few, then the bars of their shares
        let shares = self.bar_share();
        // (while the runs past m are followed, theirs stand in for these)
        let g = self.group(p);
        let alpha = if following { 0.0 } else { shares };
        self.draw_shares(f, p, OUTLINE, self.sample.first(), &self.sample.heights(), g, DATA, alpha);
        // (a scale of counts once the runs are in: while they pour in it would slide
        // down the chart faster than it can be read)
        if shares > 0.0 && self.seen.n > 0.0 && !self.story.playing {
            let per = if view == Show::Rare { 1.0 / (self.seen.n * unit * g as f64) } else { 1.0 / (self.seen.n * g as f64) };
            p.count_scale(f, COUNT_TICKS, per, lay.small);
        }
        self.draw_pile_dots(f, p, 1.0 - shares);
        // the runs past m: their further waits, laid over the first pile
        for (j, h) in self.lids.heights().iter().enumerate() {
            let k = (j + 1) as f64;
            held_line(f, p, LIDS, &[(k - 0.48, *h), (k + 0.48, *h)], 2.6, OTHER);
        }
        let alpha = if following && self.seen.survivors > 0.0 { shares } else { 0.0 };
        self.draw_shares(f, p, AFTER, self.after.first(), &self.after.heights(), g, OTHER, alpha);
        if view == Show::Tries && self.set.m > 0 {
            p.vline(f, MARKS, self.m_line(), 1.4, ASSUMED, true);
        }
        // counts: the Poisson of the same mean and the comparisons, as profiles
        if view == Show::Counts {
            self.draw_profiles(f, p);
        }
        // rare: the exponential density
        if view == Show::Rare {
            p.curve(f, CURVES, 240, 2.2, OTHER, |x| if x >= 0.0 { (-x).exp() } else { f64::NAN });
        }
        self.pile_labels(f, lay, p);
    }

    /// How many whole numbers go into one bin of the runs' histogram: one where the green
    /// bars are wide enough for a narrow bar inside each, else enough for a bin about 8
    /// pixels wide; and for a rare success at least a tenth of the unit's worth, so that
    /// a bin holds enough runs to be seen settling.
    fn group(&self, p: &Plot) -> usize {
        let rare = self.set.view == Show::Rare;
        let unit = if rare { self.set.p() } else { 1.0 };
        let wide = p.width() * (unit / (p.x[1] - p.x[0])) as f32;
        let by_width = if wide >= 7.0 { 1 } else { (8.0 / wide.max(0.01)).ceil() as usize };
        let by_unit = if rare { (0.1 / unit).round() as usize } else { 1 };
        by_width.max(by_unit).clamp(1, 10_000)
    }

    /// Shares of the runs, `heights[i]` for the value `first + i` (in the pile's units),
    /// `alpha` times as opaque as they are: as narrow bars inside the green ones where
    /// `g` is 1, else as an outline over a faint fill, the shares averaged over bins of
    /// `g` values (in the batch of `kind`; a line as many points as bins, twice).
    #[allow(clippy::too_many_arguments)]
    fn draw_shares(&self, f: &mut Frame, p: &Plot, kind: u8, first: i64, heights: &[f64], g: usize, color: Color, alpha: f64) {
        let unit = if self.set.view == Show::Rare { self.set.p() } else { 1.0 };
        // where value k's bar stands: tries end at their time in units of 1/p tries
        let span = |lo: i64, hi: i64| if self.set.view == Show::Rare { ((lo - 1) as f64 * unit, hi as f64 * unit) } else { (lo as f64 - 0.5, hi as f64 + 0.5) };
        let a = alpha as f32;
        if g <= 1 {
            for (i, h) in heights.iter().enumerate() {
                let (lo, hi) = span(first + i as i64, first + i as i64);
                let (mid, half) = (0.5 * (lo + hi), 0.15 * (hi - lo));
                p.bar(f, mid - half, mid + half, 0.0, *h, 0.0, color.a(0.85 * a));
            }
            held_line(f, p, kind, &[], 1.6, color.a(0.0));
            return;
        }
        let bins = heights.len().div_ceil(g);
        let mut outline = Vec::with_capacity(2 * bins);
        for b in 0..bins {
            let (lo, hi) = (b * g, ((b + 1) * g).min(heights.len()));
            let h: f64 = heights[lo..hi].iter().sum::<f64>() / g as f64;
            let (x0, x1) = span(first + lo as i64, first + hi as i64 - 1);
            p.bar(f, x0, x1, 0.0, h, 0.0, color.a(0.16 * a));
            outline.push((x0, h));
            outline.push((x1, h));
        }
        held_line(f, p, kind, &outline, 1.6, color.a(a));
    }

    /// The first `DOTS` runs as dots stacked in their bars, each once it has landed.
    fn draw_pile_dots(&self, f: &mut Frame, p: &Plot, alpha: f64) {
        let unit = if self.set.view == Show::Rare { self.set.p() } else { 1.0 };
        let wide = p.width() * (unit / (p.x[1] - p.x[0])) as f32;
        let size = (wide - 2.0).clamp(2.5, 7.0);
        let step = size + 1.0;
        let (min, max) = p.rect;
        let mut levels: Vec<(i64, usize)> = Vec::new();
        let mut placed: Vec<(Vec3, Color)> = Vec::with_capacity(DOTS);
        for i in 0..DOTS.min(self.runs.value.len()) {
            let v = self.runs.value[i] as i64;
            let level = match levels.iter_mut().find(|l| l.0 == v) {
                Some(l) => {
                    l.1 += 1;
                    l.1 - 1
                }
                None => {
                    levels.push((v, 1));
                    0
                }
            };
            let x = if self.set.view == Show::Rare { (v as f64 - 0.5) * unit } else { v as f64 };
            let at = Vec2::new(p.px_x(x), max.y - 0.5 * size - 1.0 - level as f32 * step);
            let w = self.story.weight(i).min(1.0);
            let seen = if within(at, p.rect) { (w * alpha) as f32 } else { 0.0 };
            placed.push((f.hud(at.max(min).min(max)), DATA.a(seen)));
        }
        let batch = plot::dot_batch(f, PILE_DOTS);
        for (at, c) in placed {
            batch.push(at, size, c);
        }
    }

    /// The Poisson of the same mean (orange) and, to compare, the counts at r = 1, 4 and
    /// 20 (green outlines), each a line through its probabilities.
    fn draw_profiles(&mut self, f: &mut Frame, p: &Plot) {
        let e = &self.exact;
        let pts = |probs: &[f64]| -> Vec<(f64, f64)> { probs.iter().enumerate().map(|(k, v)| (k as f64, *v)).collect() };
        let n = (e.poisson.len() * 4).clamp(120, 1200);
        p.path_even(f, PROFILES, pts(&e.poisson), n, 1.8, OTHER);
        let dots: Vec<(f64, f64)> = pts(&e.poisson);
        p.dots(f, PROFILE_DOTS, &dots, 5.0, OTHER);
        for (i, (_, probs)) in e.others.iter().enumerate() {
            let shade = [TRUTH.mix(pal::WHITE, 0.45), TRUTH, TRUTH.mix(pal::BLUE, 0.35)][i.min(2)];
            let seen = if self.set.compare { 0.9 } else { 0.0 };
            p.path_even(f, PROFILES, pts(probs), n, 1.4, shade.a(seen));
        }
    }

    /// The labels of the pile: the formula, the mean and median, the runs' mean, and the
    /// ratio of one bar to the next.
    fn pile_labels(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        let size = lay.small;
        let view = self.set.view;
        let e = &self.exact;
        let unit = if view == Show::Rare { self.set.p() } else { 1.0 };
        let [mean, median, runs_mean] = [self.marks.get(0), self.marks.get(1), self.marks.get(2)].map(|v| v as f64);
        let (min, max) = p.rect;
        let top = min.y + 4.0;
        // the lines of the mean and median, and the runs' mean at the foot
        p.vline(f, MARKS, mean, 1.2, TRUTH, true);
        let foot = Vec2::new(p.px_x(runs_mean), max.y);
        let seen_mean = if self.seen.n > 0.0 && runs_mean >= p.x[0] && runs_mean <= p.x[1] { 1.0 } else { 0.0 };
        plot::line_of(f, MARKS, foot, foot - Vec2::new(0.0, (p.height() * 0.16).min(40.0)), 2.4, ESTIMATE.a(seen_mean));
        let mut labels = Vec::new();
        let formula = match view {
            Show::Tries if self.set.r() == 1.0 => r"$P(T = k) = (1-p)^{k-1}\,p$".to_string(),
            Show::Tries => r"$P(T = k) = \binom{k-1}{r-1}\,p^r(1-p)^{k-r}$".to_string(),
            Show::Counts => r"$P(X = k) = \frac{\Gamma(k + r)}{k!\,\Gamma(r)}\,p^r(1-p)^k$".to_string(),
            Show::Rare => r"$P(pT > x) \approx e^{-x}$".to_string(),
            Show::Collect => r"$T = G_1 + G_2 + \cdots + G_n$".to_string(),
        };
        if !lay.narrow {
            labels.push(Label::new(Vec2::new(max.x - 6.0, top + 2.0), Align2::RIGHT_TOP, formula, TRUTH).key("formula"));
        }
        let mean_words = match view {
            Show::Tries => format!("mean $r/p = {}$", short(e.mean)),
            Show::Counts => format!(r"mean $\mu = {}$", short(e.mean)),
            Show::Rare => "mean 1".to_string(),
            Show::Collect => format!("mean {}", short(e.mean)),
        };
        let mean_words = if view == Show::Tries && self.set.r() == 1.0 { format!("mean $1/p = {}$", short(e.mean)) } else { mean_words };
        let at_mean = Vec2::new(p.px_x(mean), top + 22.0);
        labels.push(Label::new(at_mean + Vec2::new(4.0, 0.0), Align2::LEFT_TOP, mean_words, TRUTH).or(at_mean - Vec2::new(4.0, 0.0), Align2::RIGHT_TOP).key("mean"));
        let median_words = if view == Show::Rare { format!("median {}", num_sig(e.median * unit, 2)) } else { format!("median {}", short(e.median)) };
        let at_median = Vec2::new(p.px_x(median), max.y - p.height() * 0.42);
        labels.push(Label::new(at_median + Vec2::new(4.0, 0.0), Align2::LEFT_CENTER, median_words, TRUTH.a(0.85)).or(at_median - Vec2::new(4.0, 0.0), Align2::RIGHT_CENTER).leader(at_median).key("median"));
        p.vline(f, MARKS, median, 1.0, TRUTH.a(0.5), true);
        if self.seen.n > 0.0 {
            let words = if lay.narrow {
                format!("runs: {}", num_sig(self.seen.mean * unit, 3))
            } else {
                format!("these runs' mean {}", num_sig(self.seen.mean * unit, 3))
            };
            let at = foot - Vec2::new(0.0, (p.height() * 0.16).min(40.0) + 2.0);
            labels.push(Label::new(at + Vec2::new(4.0, 0.0), Align2::LEFT_BOTTOM, words, ESTIMATE).or(at - Vec2::new(4.0, 0.0), Align2::RIGHT_BOTTOM).leader(at).key("runs"));
        }
        // each bar 1 − p times the one before
        if view == Show::Tries && self.set.r() == 1.0 && self.set.p() < 1.0 && !lay.narrow {
            let h = e.prob(2);
            let at = p.at(2.0, h) + Vec2::new(10.0, -4.0);
            labels.push(Label::new(at, Align2::LEFT_BOTTOM, format!(r"each bar $\times\,{}$", q_name(self.set.p())), TRUTH).leader(p.at(2.0, h)).key("ratio"));
        }
        if view == Show::Tries {
            // (what the purple handle is)
            let at = p.at(self.m_line().max(p.x[0]), p.y[0] + 0.92 * (p.y[1] - p.y[0]));
            labels.push(Label::new(at + Vec2::new(9.0, 0.0), Align2::LEFT_CENTER, format!("$m = {}$", self.set.m), ASSUMED).or(at - Vec2::new(9.0, 0.0), Align2::RIGHT_CENTER).key("m"));
        }
        if view == Show::Tries && self.set.m > 0 {
            let words = if e.beyond_m > 0.0 {
                format!(r"after ${}$ tries: the {} runs still waiting, their further wait (orange)", self.set.m, num_count(self.seen.survivors.round() as i64))
            } else {
                format!(r"no run can still be waiting after ${}$ tries", self.set.m)
            };
            let at = Vec2::new(p.px_x(self.m_line()) + 6.0, top + 48.0);
            if !lay.narrow {
                labels.push(Label::new(at, Align2::LEFT_TOP, words, OTHER).key("after"));
            }
        }
        if view == Show::Counts {
            let words = format!(r"variance $\mu + \mu^2/r = {}$; Poisson's: ${}$", num_sig(e.var, 3), short(e.mean));
            let at = Vec2::new(max.x - 6.0, top + 34.0);
            labels.push(Label::new(at, Align2::RIGHT_TOP, words, pal::TEXT).key("variance"));
            if self.set.compare && !lay.narrow {
                for (i, (r, probs)) in e.others.iter().enumerate() {
                    let k = modes(0, probs).last().copied().unwrap_or(0);
                    let h = probs.get(k as usize).copied().unwrap_or(0.0);
                    let at = p.at(k as f64, h);
                    let shade = [TRUTH.mix(pal::WHITE, 0.45), TRUTH, TRUTH.mix(pal::BLUE, 0.35)][i.min(2)];
                    labels.push(Label::new(at + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM, format!("$r = {}$", short(*r)), shade).or(at + Vec2::new(-8.0, -2.0), Align2::RIGHT_BOTTOM).leader(at).key(("compare", i as u32)));
                }
            }
            let k = (e.mean.floor() as usize).min(e.poisson.len().saturating_sub(1));
            let at = p.at(k as f64 + 0.5, e.poisson.get(k).copied().unwrap_or(0.0));
            labels.push(Label::new(at + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, "Poisson, the same mean", OTHER).leader(at).key("poisson"));
        }
        if view == Show::Rare {
            let x = 1.2;
            let at = p.at(x, (-x).exp());
            labels.push(Label::new(at + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, "the exponential, mean 1: $e^{-x}$", OTHER).leader(at).key("exponential"));
        }
        self.moving |= self.labels[1].place(f, p.rect, size, LEADERS, labels);
    }
}

/// A line through points in a chart's units with one point on the screen for each, what
/// lies beyond the chart pressed against its edge: none added and none taken away, so
/// that `eidos motion` follows each point from frame to frame. (`Plot::path_even` spreads
/// its points evenly along the line, and where one height of a histogram changes, all
/// of them slide along it.) For a histogram's outline, whose heights change as the runs
/// land; the pieces of a line are its points, in order.
fn held_line(f: &mut Frame, p: &Plot, kind: u8, pts: &[(f64, f64)], width: f32, color: Color) {
    let (min, max) = p.rect;
    let screen: Vec<Vec2> = pts
        .iter()
        .map(|&(x, y)| {
            let at = p.at(x, y);
            if at.is_finite() {
                at.max(min).min(max)
            } else {
                min
            }
        })
        .collect();
    plot::path_of(f, kind, &screen, width, color);
}

/// How far the cumulative curves of a rare success are drawn: thirty tries, from 1.5 to 5
/// units of 1/p, so that the staircase's steps can be told apart.
fn rare_reach(p: f64) -> f64 {
    (30.0 * p).clamp(1.5, 5.0)
}

/// Whether a point is inside a rectangle.
fn within(at: Vec2, (min, max): Rect) -> bool {
    at.is_finite() && at.x >= min.x - 0.5 && at.x <= max.x + 0.5 && at.y >= min.y - 0.5 && at.y <= max.y + 0.5
}

// ----- the side chart ----------------------------------------------------------------------

impl Waits {
    fn draw_side(&mut self, f: &mut Frame, lay: &Layout, pile: &Plot) {
        let rect = lay.side;
        let top = self.ranges.get(3).max(1e-6) as f64;
        let e = &self.exact;
        let (p, title, x_name, y_name) = match self.set.view {
            Show::Tries => (
                Plot::new(rect, pile.x, [0.0, top]),
                if self.set.r() == 1.0 { "the chance of success at the next try, given none so far" } else { "the chance the next try brings the last success, given it has not come" },
                "the try $k$",
                "chance",
            ),
            Show::Counts => (
                Plot::new(rect, [0.0, e.gamma_x], [0.0, top]),
                if self.set.face == Face::Mixture {
                    r"the uncertain mean $\lambda$ of each count: a gamma, mean $\mu$"
                } else {
                    r"the other story of the same counts: a Poisson count whose mean $\lambda$ is drawn from this gamma"
                },
                r"$\lambda$",
                "density",
            ),
            Show::Rare => (Plot::new(rect, [0.0, rare_reach(self.set.p())], [0.0, top]), "the cumulative curves of $pT$ (green) and of the exponential (orange)", "$x$", "probability"),
            Show::Collect => (
                Plot::new(rect, [0.5, e.stages.len() as f64 + 0.5], [0.0, top]),
                "the mean wait for each new kind",
                "the kind collected, in turn",
                "throws",
            ),
        };
        if p.tiny() {
            return;
        }
        p.backing(f, if lay.narrow { 34.0 } else { 48.0 }, if lay.narrow { 28.0 } else { 34.0 }, if lay.narrow { 24.0 } else { 40.0 }, 10.0);
        if lay.narrow {
            f.text_px(Vec2::new(p.rect.0.x - 30.0, p.rect.0.y - 16.0), title, lay.small, pal::TEXT, Align2::LEFT_BOTTOM);
        } else {
            p.title(f, title, lay.text);
        }
        let goal_x = match self.set.view {
            Show::Tries => e.x,
            _ => p.x,
        };
        self.axes[2].x(f, &p, goal_x, if lay.narrow { "" } else { x_name }, lay.small);
        self.axes[3].y(f, &p, [0.0, e.side_top], y_name, lay.small);
        let mut labels = Vec::new();
        match self.set.view {
            Show::Tries => self.side_hazard(f, &p, &mut labels, lay),
            Show::Counts => self.side_gamma(f, &p, &mut labels),
            Show::Rare => self.side_cumulative(f, &p, &mut labels),
            Show::Collect => self.side_stages(f, &p, &mut labels),
        }
        self.moving |= self.labels[2].place(f, p.rect, lay.small, LEADERS, labels);
    }

    /// The chance of success at try k given none before: the exact one (green), the runs'
    /// own (cyan, where enough of them were still waiting), and the line after m tries.
    fn side_hazard(&mut self, f: &mut Frame, p: &Plot, labels: &mut Vec<Label>, lay: &Layout) {
        let e = &self.exact;
        let pts: Vec<(f64, f64)> = e.hazard.iter().enumerate().map(|(i, h)| ((i + 1) as f64, *h)).collect();
        p.path_even(f, SIDE, pts.iter().copied(), (pts.len() * 3).clamp(60, 1200), 1.8, TRUTH);
        let wide = p.width() / (p.x[1] - p.x[0]) as f32;
        if wide >= 5.0 {
            p.dots(f, SIDE_DOTS, &pts, (wide * 0.35).clamp(3.0, 6.0), TRUTH);
        }
        // the runs' own, at every try: on the green line and unseen while fewer than
        // `AT_RISK` runs were still waiting there, coming off it to their own value as
        // more arrive (so that no dot appears or leaps)
        let mut seen = Vec::with_capacity(e.hazard.len());
        let mut placed = Vec::with_capacity(e.hazard.len());
        for (i, exact) in e.hazard.iter().enumerate() {
            let own = self.seen.hazard.get(i).copied().unwrap_or(f64::NAN);
            let risk = self.seen.at_risk.get(i).copied().unwrap_or(0.0);
            let s = ((risk - AT_RISK) / (0.5 * AT_RISK)).clamp(0.0, 1.0);
            let y = if own.is_finite() { exact + (own - exact) * s } else { *exact };
            if s > 0.0 {
                seen.push(((i + 1) as f64, own));
            }
            placed.push(((i + 1) as f64, y, s * self.bar_share()));
        }
        // (their heights glide: all the runs can land at once, at "all at once" or when a
        // control changes)
        let goal: Vec<f32> = placed.iter().map(|q| if q.1.is_finite() { q.1 as f32 } else { f32::NAN }).collect();
        if self.seen_dots.shown.len() != goal.len() || goal.iter().any(|v| v.is_nan()) {
            self.seen_dots.snap(&goal);
        } else {
            self.moving |= self.seen_dots.follow(&goal, f.real_dt, false);
        }
        let (min, max) = p.rect;
        let dots: Vec<(Vec3, Color)> = placed
            .iter()
            .enumerate()
            .map(|(i, &(x, _, s))| {
                let y = self.seen_dots.shown.get(i).map_or(f64::NAN, |v| *v as f64);
                let at = p.at(x, y);
                let inside = within(at, p.rect);
                (f.hud(if at.is_finite() { at.max(min).min(max) } else { min }), DATA.a(if inside { s as f32 } else { 0.0 }))
            })
            .collect();
        let batch = plot::dot_batch(f, SEEN_DOTS);
        for (at, c) in dots {
            batch.push(at, 4.5, c);
        }
        let pp = self.set.p();
        let r = self.set.r();
        let words = if pp >= 1.0 {
            "$p = 1$: every try succeeds".to_string()
        } else if r == 1.0 {
            format!("$p = {}$ at every try", p_name(pp))
        } else {
            format!("rising towards $p = {}$", p_name(pp))
        };
        let k = if r == 1.0 { (p.x[0] + 0.62 * (p.x[1] - p.x[0])).round() } else { (e.mean * 1.6).min(p.x[1] - 1.0).round() };
        let h = e.hazard.get((k as usize).saturating_sub(1)).copied().filter(|h| h.is_finite()).unwrap_or(pp);
        let at = p.at(k, h);
        labels.push(Label::new(at + Vec2::new(0.0, -10.0), Align2::CENTER_BOTTOM, words, TRUTH).or(at + Vec2::new(0.0, 10.0), Align2::CENTER_TOP).key("hazard"));
        if !seen.is_empty() && !lay.narrow {
            let corner = Vec2::new(p.rect.1.x - 6.0, p.rect.0.y + 4.0);
            labels.push(Label::new(corner, Align2::RIGHT_TOP, "cyan dots: these runs' own, where 100 or more were still waiting", DATA.a(self.bar_share() as f32)).key("seen"));
        }
        if self.set.m > 0 {
            p.vline(f, MARKS, self.m_line(), 1.4, ASSUMED, true);
            let h = e.hazard.get(self.set.m).copied().unwrap_or(f64::NAN);
            let at = p.at(self.m_line() + 0.5, if h.is_finite() { h } else { 0.0 });
            if h.is_finite() {
                labels.push(
                    Label::new(at + Vec2::new(8.0, 14.0), Align2::LEFT_TOP, format!("after {} tries: ${}$", self.set.m, num_sig(h, 3)), ASSUMED)
                        .leader(at)
                        .key("after"),
                );
            }
        }
    }

    /// The gamma of each count's mean, and the means the runs drew.
    fn side_gamma(&self, f: &mut Frame, p: &Plot, labels: &mut Vec<Label>) {
        let e = &self.exact;
        let gamma = Dist::Gamma { shape: self.set.r(), rate: self.set.r() / self.set.mean };
        // the runs' means as a histogram (with a gamma mean; the failures' face draws none:
        // the same line, unseen, so that the batch keeps its count)
        let w = e.gamma_x / 30.0;
        let drawn = self.set.face == Face::Mixture;
        let heights = self.lambdas.heights();
        let mut outline = Vec::with_capacity(60);
        for b in 0..30 {
            let h = heights.get(b).copied().unwrap_or(0.0);
            let (a, z) = (b as f64 * w, (b + 1) as f64 * w);
            if drawn {
                p.bar(f, a, z, 0.0, h, 0.0, DATA.a(0.18));
            }
            outline.push((a, h));
            outline.push((z, h));
        }
        held_line(f, p, OUTLINE, &outline, 1.4, DATA.a(if drawn { self.bar_share() as f32 } else { 0.0 }));
        p.density(f, SIDE, |x| Law::density(&gamma, x), None, 2.0, TRUTH, TRUTH.a(0.2));
        p.vline(f, MARKS, self.set.mean, 1.2, TRUTH, true);
        let x = (self.set.mean * 1.25).min(e.gamma_x * 0.8);
        let at = p.at(x, Law::density(&gamma, x).min(p.y[1]));
        labels.push(Label::new(at + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, format!("gamma: shape $r = {}$", num_short(self.set.r(), 3)), TRUTH).leader(at).key("gamma"));
    }

    /// The cumulative curves of p T (a staircase) and of the exponential, with the
    /// greatest gap between them.
    fn side_cumulative(&self, f: &mut Frame, p: &Plot, labels: &mut Vec<Label>) {
        let e = &self.exact;
        let unit = self.set.p();
        let g = Dist::Geometric { p: unit };
        let mut stairs = vec![(0.0, 0.0)];
        let last = (p.x[1] / unit).ceil() as i64;
        let mut below = 0.0;
        for k in 1..=last {
            let x = k as f64 * unit;
            let c = Law::cdf(&g, k as f64);
            stairs.push((x, below));
            stairs.push((x, c));
            below = c;
        }
        stairs.push((p.x[1], below));
        p.path_even(f, SIDE, stairs, 900, 1.8, TRUTH);
        p.curve(f, CURVES, 240, 1.8, OTHER, |x| -(-x).exp_m1());
        // the greatest gap
        let x = e.gap_at;
        let smooth = -(-x).exp_m1();
        let (lo, hi) = (Law::cdf(&g, (x / unit).round() - 1.0), smooth);
        let (a, b) = (p.at(x, lo), p.at(x, hi));
        plot::line_of(f, MARKS, a, b, 2.4, ALARM);
        labels.push(Label::new(b + Vec2::new(10.0, -4.0), Align2::LEFT_BOTTOM, format!("greatest gap {}", num_sig(e.gap, 2)), ALARM).leader(b).key("gap"));
        let x = 0.62 * p.x[1];
        let at = p.at(x, -(-x).exp_m1());
        labels.push(Label::new(at + Vec2::new(8.0, 10.0), Align2::LEFT_TOP, "$1 - e^{-x}$", OTHER).leader(at).key("exponential"));
    }

    /// The mean wait for each new kind (green) and the runs' (cyan).
    fn side_stages(&self, f: &mut Frame, p: &Plot, labels: &mut Vec<Label>) {
        let e = &self.exact;
        for (i, m) in e.stages.iter().enumerate() {
            let k = (i + 1) as f64;
            p.bar(f, k - 0.42, k + 0.42, 0.0, *m, 1.0, TRUTH.a(0.42));
        }
        // the runs' own, coming off the bars' tops as the runs come in
        let s = self.bar_share();
        let pts: Vec<(f64, f64)> = e.stages.iter().enumerate().map(|(i, m)| ((i + 1) as f64, m + (self.seen.stages.get(i).copied().unwrap_or(*m) - m) * s)).collect();
        p.dots(f, SEEN_DOTS, &pts, 5.0, DATA.a(s as f32));
        let n = e.stages.len();
        if let Some(last) = e.stages.last() {
            let at = p.at(n as f64, *last);
            labels.push(Label::new(at + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, format!("the last: chance $1/{}$, mean {}", n, short(*last)), TRUTH).leader(at).key("last"));
        }
        let at = p.at(1.0, 1.0);
        labels.push(Label::new(at + Vec2::new(4.0, -10.0), Align2::LEFT_BOTTOM, "the first: always new", TRUTH.a(0.85)).leader(at).key("first"));
    }
}

// ----- the numbers, and what falls -----------------------------------------------------------

impl Waits {
    /// The lines of numbers written beside or under the charts.
    fn number_lines(&self) -> Vec<(String, Color)> {
        let e = &self.exact;
        let s = &self.set;
        let seen = &self.seen;
        let n = num_count(seen.whole);
        let mut out = Vec::new();
        match s.view {
            Show::Tries => {
                let r = s.r();
                if r == 1.0 {
                    out.push((r"$T$ counts the tries up to and with the success. Some books count the failures before it, $T - 1$ ($0, 1, 2, \ldots$).".to_string(), pal::DIM));
                    out.push((format!(r"mean $1/p = {}$, standard deviation $\sqrt{{1-p}}/p = {}$", short(e.mean), num_sig(e.sd(), 3)), TRUTH));
                } else {
                    out.push((format!(r"mean $r/p = {}$, variance $r(1-p)/p^2 = {}$, standard deviation ${}$", short(e.mean), short(e.var), num_sig(e.sd(), 3)), TRUTH));
                }
                out.push((format!("median {}, most likely {}", short(e.median), modes_words(&e.modes)), TRUTH));
                if seen.n > 0.0 {
                    out.push((format!("these {n} runs: mean {}, standard deviation {}, longest {}", num_sig(seen.mean, 3), num_sig(seen.var.sqrt(), 3), short(seen.longest)), DATA));
                }
                if s.m > 0 {
                    out.push((format!(r"$P(T > {}) = {}$; still waiting after {} tries: {} of these runs", s.m, num_sig(e.beyond_m, 3), s.m, num_count(seen.survivors.round() as i64)), OTHER));
                }
            }
            Show::Counts => {
                let whole = (s.r() - s.r().round()).abs() < 1e-9;
                let story = if whole {
                    format!(r"$X$ counts from 0. Told as tries, it is the failures before the {} success, each try a success with chance $p = r/(r+\mu) = {}$.", ordinal_r(s.r()), num_sig(s.p(), 3))
                } else {
                    format!(r"$X$ counts from 0. With $r$ whole it would also be the failures before the $r$-th success; $r = {}$ is not whole, and only the gamma story holds.", num_short(s.r(), 3))
                };
                out.push((story, pal::DIM));
                out.push((format!(r"mean ${}$, variance $\mu + \mu^2/r = {}$ (Poisson's: ${}$)", short(e.mean), num_sig(e.var, 3), short(e.mean)), TRUTH));
                out.push((format!("median {}, most likely {}", short(e.median), modes_words(&e.modes)), TRUTH));
                if seen.n > 0.0 {
                    out.push((format!("these {n} counts: mean {}, variance {}", num_sig(seen.mean, 3), num_sig(seen.var, 3)), DATA));
                }
            }
            Show::Rare => {
                out.push((format!(r"mean of $pT$: 1 (the exponential's: 1); its standard deviation $\sqrt{{1-p}} = {}$ (the exponential's: 1)", num_sig((1.0 - s.p()).sqrt(), 3)), TRUTH));
                out.push((format!(r"greatest gap between the cumulative curves: {} (at $x = {}$); at the whole tries: {}", num_sig(e.gap, 2), num_sig(e.gap_at, 2), num_sig(e.gap_whole, 2)), ALARM));
                out.push((
                    format!(r"Exactly, $T$ is an exponential wait with rate $-\ln(1-p) = {}$ a try, rounded up to a whole try: $P(T > k) = e^{{k \ln(1-p)}} = (1-p)^k$.", num_sig(-(-s.p()).ln_1p(), 3)),
                    pal::DIM,
                ));
                if seen.n > 0.0 {
                    out.push((format!("these {n} runs: mean of $pT$ {}", num_sig(seen.mean * s.p(), 3)), DATA));
                }
            }
            Show::Collect => {
                let k = s.n.clamp(2, 40);
                out.push((format!(r"mean $n(1 + 1/2 + \cdots + 1/n) = {}$ with $n = {}$; standard deviation {}", num_sig(e.mean, 3), k, num_sig(e.sd(), 3)), TRUTH));
                out.push((format!("median {}, most likely {}", short(e.median), modes_words(&e.modes)), TRUTH));
                if seen.n > 0.0 {
                    out.push((format!("these {n} runs: mean {}, longest {}", num_sig(seen.mean, 3), short(seen.longest)), DATA));
                }
            }
        }
        out
    }

    fn draw_numbers(&self, f: &mut Frame, lay: &Layout) {
        let (min, max) = lay.numbers;
        let width = max.x - min.x;
        if width < 120.0 || max.y - min.y < 40.0 {
            return;
        }
        let mut y = min.y;
        for (line, color) in self.number_lines() {
            if y + lay.small + 3.0 > max.y {
                break;
            }
            y += wrapped_px(f, Vec2::new(min.x, y), width, &line, lay.small, color) + 6.0;
        }
    }

    /// The runs made and not yet landed, falling into the pile: those of the rows from the
    /// end of their row, the rest from the top of the chart.
    fn draw_falling(&self, f: &mut Frame, lay: &Layout, p: &Plot) {
        let made = self.story.made_at.len();
        let from = self.story.landed_whole();
        let rows = Plot::new(lay.rows, self.rows_range(p), [0.0, 1.0]);
        let shares = self.bar_share();
        let unit = if self.set.view == Show::Rare { self.set.p() } else { 1.0 };
        let mut shown = 0;
        let stride = (((made - from.min(made)) as f64 / 40.0).ceil() as usize).max(1);
        let mut i = made;
        while i > from && shown < 40 {
            i -= stride.min(i - from).max(1);
            let Some(fall) = self.story.fall(i) else { continue };
            if fall >= 1.0 {
                continue;
            }
            let v = self.runs.value[i];
            let x = if self.set.view == Show::Rare { (v - 0.5) * unit } else { v };
            let start = if i < ROWS && !(self.set.view == Show::Counts) {
                let end = self.runs.rows[i].dots.last().map_or(0.0, |d| d.0);
                Vec2::new(rows.px_x(end).min(lay.rows.1.x), lay.row_y(i))
            } else if i < ROWS {
                Vec2::new(lay.rows.1.x + 10.0, lay.row_y(i))
            } else {
                Vec2::new(p.px_x(x), p.rect.0.y)
            };
            // where it lands: on its stack of dots while they show, else on its bar
            let level = (0..i.min(DOTS)).filter(|j| self.runs.value[*j] == v).count() as f32;
            let size = (p.width() * (unit / (p.x[1] - p.x[0])) as f32 - 2.0).clamp(2.5, 7.0);
            let on_dots = p.rect.1.y - 0.5 * size - 1.0 - level * (size + 1.0);
            let on_bar = p.px_y(self.seen.share(v as i64) * shares / if self.set.view == Show::Rare { unit } else { 1.0 });
            let ground = if i < DOTS && shares < 1.0 { on_dots } else { on_bar };
            let end = Vec2::new(p.px_x(x), ground.max(p.rect.0.y).min(p.rect.1.y));
            let t = fall as f32;
            let at = Vec2::new(start.x + (end.x - start.x) * t, start.y + (end.y - start.y) * t * t);
            falling_disc(f, at, (size * 0.5).max(2.5), DATA);
            shown += 1;
        }
    }
}

/// The r-th, as words, for a whole r; "r-th" otherwise.
fn ordinal_r(r: f64) -> String {
    if (r - r.round()).abs() < 1e-9 && r >= 1.0 {
        ordinal(r.round() as usize)
    } else {
        "$r$-th".to_string()
    }
}

// ----- the panel ---------------------------------------------------------------------------

impl Waits {
    fn panel(&mut self, ui: &mut egui::Ui) {
        ui::note(ui, r"Tries one after another, each a success with the same chance $p$, independently, until the first success: how many tries does it take? That number, $T$, is geometric. Wait instead for the $r$-th success and it is the negative binomial, which is also what a count becomes when its own mean is uncertain. Every run here is simulated.");
        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            let caption = captions().get(k).cloned().unwrap_or_default();
            if ui::experiment(ui, trial.button, &caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "What to show");
        let mut which = match self.set.view {
            Show::Tries => 0,
            Show::Counts => 1,
            Show::Rare => 2,
            Show::Collect => 3,
        };
        if ui::choice(ui, &["tries until success", "a count that spreads", "a rare success", "collecting every kind"], &mut which) {
            let view = [Show::Tries, Show::Counts, Show::Rare, Show::Collect][which.min(3)];
            self.set.view = view;
            match view {
                Show::Rare => self.set.p = self.set.p.min(0.1),
                Show::Tries => self.set.p = self.set.p.max(0.05),
                _ => {}
            }
            self.remake(true);
        }
        let mut changed = false;
        match self.set.view {
            Show::Tries => {
                let mut p = self.set.p() as f32;
                if ui::slider(ui, "chance of success $p$", &mut p, 0.05..=1.0) {
                    self.set.p = p as f64;
                    changed = true;
                }
                let mut r = self.set.r() as usize;
                if ui::slider_int(ui, "successes awaited $r$", &mut r, 1..=10) {
                    self.set.r = r as f64;
                    changed = true;
                }
                let mut m = self.set.m;
                if ui::slider_int(ui, "follow the runs still waiting after $m$ tries", &mut m, 0..=40) {
                    self.set.m = m;
                    changed = true;
                }
                ui::note(ui, r"With $m > 0$ the runs with no $r$-th success in their first $m$ tries are followed on (orange), their wait counted again from try $m + 1$.");
                ui::note(ui, r"$T$ counts the tries up to and with the success, $1, 2, \ldots$; some books count the failures before it, $T - 1$.");
            }
            Show::Counts => {
                let mut mean = self.set.mean as f32;
                if ui::slider(ui, r"mean count $\mu$", &mut mean, 0.5..=12.0) {
                    self.set.mean = mean as f64;
                    changed = true;
                }
                let mut r = self.set.r() as f32;
                if ui::slider_log(ui, "$r$", &mut r, 0.2..=100.0) {
                    self.set.r = r as f64;
                    changed = true;
                }
                ui::note(ui, r"Smaller $r$, a more uncertain mean and a wider spread; as $r$ grows the counts tend to the Poisson's. In the gamma story $r$ need not be whole.");
                let mut face = (self.set.face == Face::Failures) as usize;
                if ui::choice(ui, &[r"a Poisson count, gamma mean", r"failures before the $r$-th success"], &mut face) {
                    self.set.face = if face == 1 { Face::Failures } else { Face::Mixture };
                    if self.set.face == Face::Failures {
                        self.set.r = self.set.r.round().max(1.0);
                    }
                    self.remake(true);
                }
                ui::note(ui, "Two stories with the same distribution: the green bars are the same in both. Counting failures needs a whole $r$ (it is rounded).");
                if ui::checkbox(ui, &mut self.set.compare, "the counts at $r = 1, 4, 20$ too").changed() {
                    changed = true;
                }
            }
            Show::Rare => {
                let mut p = self.set.p() as f32;
                if ui::slider_log(ui, "chance of success $p$", &mut p, 0.02..=0.5) {
                    self.set.p = p as f64;
                    changed = true;
                }
                ui::note(ui, r"The exponential is the geometric of continuous time. In the same way, as $p$ shrinks, $p$ times the wait for the $r$-th success tends to the gamma with shape $r$ and rate 1, the wait for $r$ events.");
            }
            Show::Collect => {
                let mut n = self.set.n.clamp(2, 40);
                if ui::slider_int(ui, "kinds $n$", &mut n, 2..=40) {
                    self.set.n = n;
                    changed = true;
                }
            }
        }
        if changed {
            self.changed();
        }

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, "green: the distribution (each bar the probability of that value), its mean and median; on the right, what it says there"),
                (DATA, "cyan: the runs, simulated: their tries (the successes), the pile of their values, and on the right their own measurements"),
                (ESTIMATE, "yellow: the mean of the runs' values"),
                (OTHER, "orange: the runs still waiting after $m$ tries and their further wait; the Poisson; the exponential"),
                (ASSUMED, "purple: the line after $m$ tries"),
                (ALARM, "pink: the longest of the twelve rows; the greatest gap between two cumulative curves"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Geometric distribution:", r"the number $T$ of the try that brings the first success, in independent tries each a success with chance $p$: $P(T = k) = (1-p)^{k-1}p$ for $k = 1, 2, \ldots$ (here; some books count the failures before it, $T - 1$).");
        ui::term(ui, "Negative binomial:", r"the wait for the $r$-th success. Counted in tries, $T = r, r + 1, \ldots$ (the first picture); counted in the failures before it, $X = T - r = 0, 1, 2, \ldots$ (the counts' picture). Books use both.");
        ui::term(ui, "No memory:", r"$P(T > m + j \mid T > m) = P(T > j)$: having waited $m$ tries changes nothing about the wait still to come.");
        ui::term(ui, "Hazard:", "the chance that the wait ends at this try, given that it has not ended before.");
        ui::term(ui, "Median, most likely value:", "the least value with at least half the probability at or below it; the value whose bar is tallest (the mode).");
        ui::term(ui, "Poisson count:", r"the number of events in a stretch of time when they come independently at a steady rate; its variance equals its mean.");
        ui::term(ui, "Gamma distribution:", r"a distribution of positive numbers; with shape $r$ and mean $\mu$ its variance is $\mu^2/r$.");
        ui::term(ui, "Exponential distribution:", r"the wait for an event that comes at a steady rate, in continuous time: $P(\text{wait} > x) = e^{-x}$ at rate 1.");

        ui::section(ui, "Numbers");
        self.readouts(ui);
        ui::see_also(
            ui,
            &[
                ("bernoulli", "one try: the Bernoulli and the binomial"),
                ("poisson", "counting rare events"),
                ("exponential", "the wait in continuous time, and no memory there"),
                ("gamma", "the wait for several events in continuous time"),
            ],
        );
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let e = &self.exact;
        let seen = &self.seen;
        let s = &self.set;
        match s.view {
            Show::Tries | Show::Collect => {
                ui::readout_colored(ui, "mean", short(e.mean), TRUTH);
                ui::readout_colored(ui, "standard deviation", num_sig(e.sd(), 3), TRUTH);
                ui::readout_colored(ui, "median", short(e.median), TRUTH);
                ui::readout_colored(ui, "most likely", modes_words(&e.modes), TRUTH);
            }
            Show::Counts => {
                ui::readout_colored(ui, "mean", short(e.mean), TRUTH);
                ui::readout_colored(ui, "variance", num_sig(e.var, 3), TRUTH);
                ui::readout_colored(ui, "the Poisson's variance", short(e.mean), OTHER);
                ui::readout_colored(ui, "chance a try succeeds", format!("${}$", num_sig(s.p(), 3)), TRUTH);
            }
            Show::Rare => {
                ui::readout_colored(ui, "mean of $pT$", "1", TRUTH);
                ui::readout_colored(ui, "its standard deviation", num_sig((1.0 - s.p()).sqrt(), 3), TRUTH);
                ui::readout_colored(ui, "greatest gap", num_sig(e.gap, 2), ALARM);
                ui::readout_colored(ui, "gap at the whole tries", num_sig(e.gap_whole, 2), ALARM);
            }
        }
        ui::readout_colored(ui, "runs landed", num_count(seen.whole), DATA);
        if seen.n > 0.0 {
            let unit = if s.view == Show::Rare { s.p() } else { 1.0 };
            ui::readout_colored(ui, "their mean", num_sig(seen.mean * unit, 3), ESTIMATE);
            ui::readout_colored(ui, "their variance", num_sig(seen.var * unit * unit, 3), DATA);
        }
        if s.view == Show::Tries && s.m > 0 {
            ui::readout_colored(ui, &format!("$P(T > {})$", s.m), format!("${}$", num_sig(e.beyond_m, 3)), OTHER);
            ui::readout_colored(ui, "runs still waiting", num_count(seen.survivors.round() as i64), OTHER);
        }
    }
}

/// What an experiment's runs show once all have landed.
fn measured(k: usize) -> Seen {
    let s = TRIALS[k.min(TRIALS.len() - 1)].set;
    Seen::of(&s, &Exact::of(&s), &Runs::make(&s), &Story::finished())
}

/// A caption with the numbers its experiment's runs gave written in where it says MEAN6,
/// LONG6, SURV10, VAR4 and MEAN14.
fn filled(caption: &str) -> String {
    let words = |v: f64| num_sig(v, 3);
    let (six, ten, counts, die) = (measured(0), measured(1), measured(3), measured(5));
    caption
        .replace("MEAN6", &words(six.mean))
        .replace("LONG6", &short(six.longest))
        .replace("SURV10", &num_count(ten.survivors.round() as i64))
        .replace("VAR4", &words(counts.var))
        .replace("MEAN14", &words(die.mean))
}

thread_local! {
    /// The experiments' captions, filled in once (a few milliseconds of simulation).
    static CAPTIONS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The experiments' captions with their numbers, worked out the first time they are asked for.
fn captions() -> Vec<String> {
    CAPTIONS.with(|kept| {
        let mut kept = kept.borrow_mut();
        if kept.is_empty() {
            *kept = TRIALS.iter().map(|t| filled(t.caption)).collect();
        }
        kept.clone()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::laws::sum_count;
    use crate::math::stats::ln_choose;

    /// An experiment as its button sets it up, all its runs landed.
    fn run(k: usize) -> Waits {
        let mut s = Waits::create();
        s.set_up(k);
        s.settle();
        s
    }

    /// A setting's runs, all landed.
    fn landed(set: Setting) -> Waits {
        let mut s = Waits::create();
        s.set = set;
        s.remake(false);
        s
    }

    fn rel(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-300)
    }

    /// The share of runs whose value is at most k.
    fn share_up_to(s: &Waits, k: f64) -> f64 {
        s.runs.value.iter().filter(|v| **v <= k).count() as f64 / s.runs.value.len() as f64
    }

    /// The captions of the "things to try", held to account: their numbers, and what they
    /// say should be seen.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // waiting for a six: each bar 5/6 of the one before; mode 1, mean 6, median 4
        // (half the waits 4 or fewer, fewer than half 3 or fewer); a long tail
        let s = run(0);
        let e = &s.exact;
        assert_eq!((s.set.view, s.set.r(), s.set.m), (Show::Tries, 1.0, 0));
        assert!((s.set.p() - 1.0 / 6.0).abs() < 1e-15);
        for k in 1..e.probs.len() {
            assert!(rel(e.probs[k] / e.probs[k - 1], 5.0 / 6.0, 1e-12), "bar {k}");
        }
        assert_eq!(e.modes, vec![1]);
        assert_eq!((short(e.mean), short(e.median)), ("6".to_string(), "4".to_string()));
        let g = Dist::Geometric { p: 1.0 / 6.0 };
        assert!(Law::cdf(&g, 4.0) >= 0.5 && Law::cdf(&g, 3.0) < 0.5);
        // in these runs too, about half are 4 or fewer, and the mean is near 6
        assert!((share_up_to(&s, 4.0) - 0.518).abs() < 0.02, "{}", share_up_to(&s, 4.0));
        assert!(s.seen.n == MOST as f64 && (s.seen.mean - 6.0).abs() < 0.15 && s.seen.longest >= 35.0, "{} {}", s.seen.mean, s.seen.longest);
        let caption = captions()[0].clone();
        assert!(caption.contains(&format!("the mean was {} and the longest {}", num_sig(s.seen.mean, 3), short(s.seen.longest))), "{caption}");
        assert_eq!((num_sig(s.seen.mean, 3), short(s.seen.longest)), ("6.04".to_string(), "43".to_string()));

        // still waiting after ten: about (5/6)^10 of the runs; their further wait has
        // exactly the first wait's distribution, and their own pile follows it; the chance
        // at the next throw is 1/6
        let s = run(1);
        let e = &s.exact;
        assert_eq!(s.set.m, 10);
        assert!(rel(e.beyond_m, (5.0f64 / 6.0).powi(10), 1e-12) && num_sig(e.beyond_m, 2) == "0.16");
        assert_eq!(num_count(s.seen.survivors as i64), "651");
        assert!((s.seen.survivors / MOST as f64 - e.beyond_m).abs() < 0.01);
        assert!(!e.after_m.is_empty());
        for (j, a) in e.after_m.iter().enumerate() {
            assert!(rel(*a, e.probs[j], 1e-11), "lid {}: {a} for {}", j + 1, e.probs[j]);
        }
        // (their own shares within three standard errors of the lids, at every wait)
        for (j, w) in s.seen.after.iter().enumerate().take(12) {
            let (share, want) = (w / s.seen.survivors, e.probs[j]);
            let se = (want * (1.0 - want) / s.seen.survivors).sqrt();
            assert!((share - want).abs() < 3.0 * se, "further wait {}: {share} for {want}", j + 1);
        }
        assert!(e.hazard.iter().all(|h| rel(*h, 1.0 / 6.0, 1e-12)) && rel(e.hazard[10], 1.0 / 6.0, 1e-12));
        assert!(captions()[1].contains("651 of these 4 000"));
        // (the same runs as the first experiment's: the same seed)
        assert_eq!(run(0).runs.value, s.runs.value);

        // the third success: mean 18, variance 90, sd 9.5; most likely 12 and 13; the
        // chance at the next throw rises towards 1/6; from the 18th throw on, a run still
        // waiting has more likely than not had two sixes
        let s = run(2);
        let e = &s.exact;
        assert_eq!((s.set.r(), short(e.mean), short(e.var), num_sig(e.sd(), 2)), (3.0, "18".to_string(), "90".to_string(), "9.5".to_string()));
        assert_eq!(e.modes, vec![12, 13]);
        let h: Vec<f64> = e.hazard[2..].to_vec();
        assert!(h.windows(2).all(|w| w[1] > w[0]) && h.iter().all(|v| *v < 1.0 / 6.0), "{h:?}");
        // (towards 1/6: at the right of the chart 0.138, and far beyond, within a hundredth)
        assert_eq!(num_sig(*h.last().unwrap_or(&0.0), 3), "0.138");
        assert!((s.set.negative_binomial().hazard(2000.0) - 1.0 / 6.0).abs() < 0.01 / 6.0);
        let p = 1.0 / 6.0f64;
        for k in 18..200 {
            // given fewer than 3 successes in the first k − 1 throws, the chance there were 2
            let ways = |j: f64| (ln_choose(k as f64 - 1.0, j) + j * p.ln() + (k as f64 - 1.0 - j) * (1.0 - p).ln()).exp();
            let two = ways(2.0) / (ways(0.0) + ways(1.0) + ways(2.0));
            assert!(two > 0.5, "{k}: {two}");
        }
        assert!((s.seen.mean - 18.0).abs() < 0.4 && (s.seen.var - 90.0).abs() < 8.0, "{} {}", s.seen.mean, s.seen.var);

        // counts that spread more: variance 4 + 16/r at r = 1, 4, 20 (by summing the
        // probabilities), always above 4; a count of 10 or more: 0.107, 0.046, 0.015,
        // against 0.008 for the Poisson
        let s = run(3);
        assert!(s.set.compare && s.set.face == Face::Mixture && s.set.r() == 4.0);
        for (r, want, tail) in [(1.0, "20", "0.107"), (4.0, "8", "0.046"), (20.0, "4.8", "0.015")] {
            let nb = NegativeBinomial { r, p: r / (r + 4.0) };
            let mean = sum_count(&nb, |k| k);
            let var = sum_count(&nb, |k| (k - mean) * (k - mean));
            assert!(rel(mean, 4.0, 1e-10) && rel(var, 4.0 + 16.0 / r, 1e-10) && var > 4.0);
            assert_eq!(num_short(var, 3), want);
            assert_eq!(num(Law::survival(&nb, 9.0), 3), tail);
        }
        assert_eq!(num(Law::survival(&Dist::Poisson { mean: 4.0 }, 9.0), 3), "0.008");
        assert_eq!(s.exact.others.iter().map(|o| o.0).collect::<Vec<_>>(), COMPARE.to_vec());
        assert!((s.seen.var - 8.0).abs() < 0.6 && (s.seen.mean - 4.0).abs() < 0.15, "{} {}", s.seen.var, s.seen.mean);
        assert!(captions()[3].contains(&format!("the variance was {}.", num_sig(s.seen.var, 3))));

        // a small p against the exponential: mean 1 both; bars by 0.95, the curve by
        // 0.951; the greatest gap 0.049 at the first try, 0.0094 at whole tries; at
        // p = 0.02, 0.020 and 0.0037
        let s = run(4);
        let e = &s.exact;
        assert_eq!(s.set.view, Show::Rare);
        assert!(rel(e.mean * s.set.p(), 1.0, 1e-12));
        assert_eq!((num_short(1.0 - s.set.p(), 3), num(0.05f64.mul_add(-1.0, 0.0).exp(), 3)), ("0.95".to_string(), "0.951".to_string()));
        assert_eq!((num_sig(e.gap, 2), num_sig(e.gap_whole, 2)), ("0.049".to_string(), "0.0094".to_string()));
        assert!(rel(e.gap_at, 0.05, 1e-12), "{}", e.gap_at);
        // (the gap at the start is 1 − e^{−p}: the staircase is still at 0 there)
        assert!(rel(e.gap, -(-0.05f64).exp_m1(), 1e-12));
        let small = Exact::rare(&Setting { p: 0.02, ..TRIALS[4].set });
        assert_eq!((num_sig(small.gap, 2), num_sig(small.gap_whole, 2)), ("0.020".to_string(), "0.0037".to_string()));
        assert!((s.seen.mean * s.set.p() - 1.0).abs() < 0.05);

        // every face of a die: stage means 1, 1.2, 1.5, 2, 3, 6; mean 14.7; the last
        // longer than the first four together
        let s = run(5);
        let e = &s.exact;
        assert_eq!(e.stages.iter().map(|v| num_short(*v, 3)).collect::<Vec<_>>(), ["1", "1.2", "1.5", "2", "3", "6"]);
        let h6: f64 = (1..=6).map(|i| 1.0 / i as f64).sum();
        assert!(rel(e.mean, 6.0 * h6, 1e-12) && num_sig(e.mean, 3) == "14.7");
        assert!(e.stages[5] > e.stages[..4].iter().sum::<f64>());
        assert!((s.seen.mean - 14.7).abs() < 0.3);
        for (k, m) in s.seen.stages.iter().enumerate() {
            assert!((m - e.stages[k]).abs() < 0.03 * e.stages[k] + 0.02, "stage {k}: {m}");
        }
        assert!(captions()[5].contains(&format!("the mean was {}.", num_sig(s.seen.mean, 3))));
    }

    /// The tries' distribution is the library's: the geometric for one success, and for r
    /// the count of orders C(k − 1, r − 1) pʳ (1 − p)^(k − r) (the last try a success,
    /// the other r − 1 anywhere before it); its mean and variance are r/p and r(1 − p)/p².
    #[test]
    fn the_waits_are_what_the_formulas_say() {
        for p in [0.05, 1.0 / 6.0, 0.3, 0.75] {
            let g = Dist::Geometric { p };
            let one = Exact::of(&Setting::tries(p, 1.0, 0, 1));
            for (i, v) in one.probs.iter().enumerate() {
                assert!(rel(*v, Law::density(&g, (i + 1) as f64), 1e-12));
                assert!(rel(*v, (1.0 - p).powi(i as i32) * p, 1e-12));
            }
            for r in 1..=6 {
                let e = Exact::of(&Setting::tries(p, r as f64, 0, 1));
                assert!(e.probs.iter().sum::<f64>() >= 0.996 - 1e-12);
                for k in r..(r + 40).min(e.probs.len()) {
                    let orders = (ln_choose(k as f64 - 1.0, r as f64 - 1.0) + r as f64 * p.ln() + (k - r) as f64 * (1.0 - p).ln()).exp();
                    assert!(rel(e.probs[k - 1], orders, 1e-11), "r {r} k {k}");
                }
                assert!(e.probs[..r - 1].iter().all(|v| *v == 0.0));
                // the mean and variance against a sum over the whole support
                let nb = NegativeBinomial { r: r as f64, p };
                let mean = sum_count(&nb, |x| x + r as f64);
                let var = sum_count(&nb, |x| (x + r as f64 - mean).powi(2));
                assert!(rel(mean, e.mean, 1e-10) && rel(var, e.var, 1e-9), "r {r} p {p}: {mean} {var}");
            }
        }
        // a sum of r geometric waits, by convolution, is the same distribution
        let (r, p) = (3usize, 0.25f64);
        let g: Vec<f64> = (0..200).map(|k| if k == 0 { 0.0 } else { (1.0 - p).powi(k - 1) * p }).collect();
        let mut conv = vec![0.0; 200];
        conv[0] = 1.0;
        for _ in 0..r {
            let mut next = vec![0.0; 200];
            for (a, ca) in conv.iter().enumerate() {
                for (b, gb) in g.iter().enumerate().take(200 - a) {
                    next[a + b] += ca * gb;
                }
            }
            conv = next;
        }
        let e = Exact::of(&Setting::tries(p, r as f64, 0, 1));
        assert!(e.probs.len() > 30);
        for k in 1..=e.probs.len() {
            assert!(rel(conv[k], e.prob(k as i64), 1e-11) || (conv[k] == 0.0 && e.prob(k as i64) == 0.0), "{k}");
        }
    }

    /// No memory: for one success the further wait after m failures has exactly the first
    /// wait's distribution, at any p and m, and the chance at each try is p; for several
    /// it does not: the further wait is shorter (memory), and the chance rises.
    #[test]
    fn only_the_geometric_forgets() {
        for p in [0.05, 0.2, 0.6] {
            for m in [1usize, 5, 20] {
                let e = Exact::of(&Setting::tries(p, 1.0, m, 1));
                assert!(rel(e.beyond_m, (1.0 - p).powi(m as i32), 1e-12));
                for (j, a) in e.after_m.iter().enumerate().take(e.probs.len() - m) {
                    assert!(rel(*a, e.probs[j], 1e-10), "p {p} m {m} j {j}");
                }
                assert!(e.hazard.iter().all(|h| rel(*h, p, 1e-12)));
                // and the survival multiplies: P(T > m + j) = P(T > m) P(T > j)
                let g = Dist::Geometric { p };
                for j in [1.0, 3.0, 10.0] {
                    assert!(rel(Law::survival(&g, m as f64 + j), Law::survival(&g, m as f64) * Law::survival(&g, j), 1e-12));
                }
            }
        }
        let e = Exact::of(&Setting::tries(1.0 / 6.0, 3.0, 10, 1));
        let (mut a, mut b) = (0.0, 0.0);
        for j in 0..e.after_m.len().min(e.probs.len()) {
            a += e.after_m[j];
            b += e.probs[j];
            assert!(a >= b - 1e-12, "the further wait is not shorter at {}", j + 1);
        }
        assert!(e.after_m[0] > e.probs[0] + 0.01);
    }

    /// For a small p, p T is near the exponential of mean 1, and p times the wait for the
    /// r-th success near the gamma with shape r and rate 1: the greatest gap between their
    /// cumulative curves shrinks with p. And T is exactly an exponential wait of rate
    /// −ln(1 − p), rounded up.
    #[test]
    fn a_rare_success_tends_to_the_exponential_and_the_gamma() {
        for r in [1.0, 3.0] {
            let mut last = f64::INFINITY;
            for p in [0.2, 0.05, 0.01] {
                let nb = NegativeBinomial { r, p };
                let gamma = Dist::Gamma { shape: r, rate: 1.0 };
                let mut gap = 0.0f64;
                for k in 0..(40.0 / p) as i64 {
                    // the staircase of p(X + r) rises at p(k + r); look just before and at it
                    let x = p * (k as f64 + r);
                    let smooth = Law::cdf(&gamma, x);
                    gap = gap.max((smooth - Law::cdf(&nb, k as f64 - 1.0)).abs()).max((Law::cdf(&nb, k as f64) - smooth).abs());
                }
                assert!(gap < last * 0.6, "r {r} p {p}: {gap} after {last}");
                last = gap;
            }
            assert!(last < 0.02 * r, "{r}: {last}");
        }
        for p in [0.02f64, 0.05, 0.3] {
            let rate = -(-p).ln_1p();
            for k in [1.0, 4.0, 30.0] {
                assert!(rel((-rate * k).exp(), Law::survival(&Dist::Geometric { p }, k), 1e-12));
            }
        }
    }

    /// The counts: the negative binomial with p = r/(r + μ) has mean μ and variance
    /// μ + μ²/r, and its two stories give the same distribution (sampled both ways).
    #[test]
    fn both_faces_give_the_same_counts() {
        for (r, mu) in [(0.5, 4.0), (2.0, 3.0), (3.0, 4.0), (20.0, 4.0)] {
            let set = Setting { view: Show::Counts, r, mean: mu, ..TRIALS[3].set };
            let e = Exact::of(&set);
            let nb = set.negative_binomial();
            assert!(rel(sum_count(&nb, |k| k), mu, 1e-10) && rel(e.var, mu + mu * mu / r, 1e-12));
            // the gamma mixture of Poissons, by quadrature over the mean
            let gamma = Dist::Gamma { shape: r, rate: r / mu };
            for k in [0i64, 1, 3, 8] {
                let mix = crate::math::laws::expect(&gamma, |l| Law::density(&Dist::Poisson { mean: l }, k as f64));
                assert!(rel(mix, e.prob(k), 1e-9), "r {r} k {k}: {mix} for {}", e.prob(k));
            }
        }
        // sampled both ways at r = 3: each within sampling error of the same bars
        let base = Setting { view: Show::Counts, r: 3.0, mean: 4.0, compare: false, ..TRIALS[3].set };
        for face in [Face::Mixture, Face::Failures] {
            let s = landed(Setting { face, ..base });
            assert_eq!(s.exact.probs, Exact::of(&base).probs);
            for k in 0..12 {
                let (share, want) = (s.seen.share(k), s.exact.prob(k));
                let se = (want * (1.0 - want) / MOST as f64).sqrt();
                assert!((share - want).abs() < 4.0 * se, "{face:?} at {k}: {share} for {want}");
            }
            assert!((s.seen.var - (4.0 + 16.0 / 3.0)).abs() < 0.8, "{face:?}: {}", s.seen.var);
        }
        // the failures' face counts the grey dots of each row: tries less r
        let s = landed(Setting { face: Face::Failures, ..base });
        for (i, row) in s.runs.rows.iter().enumerate() {
            assert_eq!(row.dots.iter().filter(|d| !d.1).count() as f64, s.runs.value[i]);
            assert_eq!(row.dots.iter().filter(|d| d.1).count(), 3);
        }
    }

    /// Collecting: the probabilities worked out a wait at a time are those of the sum of
    /// the waits, added up directly, and their mean is n(1 + 1/2 + ... + 1/n).
    #[test]
    fn collecting_is_a_sum_of_waits() {
        for n in [2usize, 6, 10] {
            let e = Exact::collect(n);
            let mut conv = vec![0.0; 400];
            conv[0] = 1.0;
            for i in 1..=n {
                let q = (n - i + 1) as f64 / n as f64;
                let mut next = vec![0.0; 400];
                for (a, ca) in conv.iter().enumerate() {
                    if *ca == 0.0 {
                        continue;
                    }
                    for b in 1..400 - a {
                        next[a + b] += ca * (1.0 - q).powi(b as i32 - 1) * q;
                    }
                }
                conv = next;
            }
            for k in 1..e.probs.len().min(300) {
                assert!((conv[k] - e.prob(k as i64)).abs() < 1e-13, "n {n} k {k}");
            }
            let h: f64 = (1..=n).map(|i| 1.0 / i as f64).sum();
            let mean: f64 = conv.iter().enumerate().map(|(k, v)| k as f64 * v).sum();
            assert!(rel(mean, n as f64 * h, 1e-9) && rel(e.mean, n as f64 * h, 1e-12));
            // each row ends with its n-th new kind
            let s = landed(Setting { view: Show::Collect, n, ..TRIALS[5].set });
            for (i, row) in s.runs.rows.iter().enumerate() {
                assert_eq!(row.dots.iter().filter(|d| d.1).count(), n);
                assert!(row.dots.last().is_some_and(|d| d.1) && row.dots.len() as f64 == s.runs.value[i]);
            }
        }
    }

    /// The runs of every view follow their distribution: their values' shares within
    /// sampling error of the bars, and the rows are the first runs.
    #[test]
    fn the_runs_follow_their_distribution() {
        let views = [
            Setting::tries(0.3, 1.0, 0, 4),
            Setting::tries(0.2, 4.0, 0, 4),
            Setting { view: Show::Counts, r: 0.7, mean: 3.0, ..TRIALS[3].set },
            Setting { view: Show::Rare, p: 0.1, ..TRIALS[4].set },
            Setting { view: Show::Collect, n: 10, ..TRIALS[5].set },
        ];
        for set in views {
            let s = landed(set);
            assert_eq!(s.runs.value.len(), MOST);
            assert_eq!(s.runs.rows.len(), ROWS);
            let e = &s.exact;
            let mut worst = 0.0f64;
            for (i, want) in e.probs.iter().enumerate() {
                let share = s.seen.share(e.first + i as i64);
                let se = (want * (1.0 - want) / MOST as f64).sqrt().max(1e-4);
                worst = worst.max((share - want).abs() / se);
            }
            assert!(worst < 4.5, "{:?}: {worst} standard errors", set.view);
            let sd = e.sd() / (MOST as f64).sqrt();
            assert!((s.seen.mean - e.mean).abs() < 4.0 * sd, "{:?}: {} for {}", set.view, s.seen.mean, e.mean);
        }
    }

    /// The runs come in at their pace in the scene's time: the rows first, one by one,
    /// then the rest, faster; nothing while the time stands still; all landed in the end
    /// and the scene then at rest.
    #[test]
    fn the_runs_arrive_and_come_to_rest() {
        let mut s = Waits::create();
        s.set_up(0);
        assert!(s.story.playing && s.seen.n == 0.0);
        let dt = 1.0 / 60.0;
        s.work(0.0);
        assert!(s.story.made == 0.0);
        let mut t = 0.0;
        let mut rows_done = None;
        while s.story.playing {
            let before = s.story.made;
            s.work(dt);
            t += dt;
            assert!(s.story.made >= before && s.story.made <= MOST as f64);
            assert!(s.seen.n <= s.story.made_at.len() as f64 + 1e-9);
            if rows_done.is_none() && s.story.made >= ROWS as f64 {
                rows_done = Some(t);
            }
            assert!(t < 40.0, "still arriving after 40 s");
        }
        let rows_done = rows_done.unwrap_or(0.0);
        assert!(rows_done > 2.0 && rows_done < 12.0, "the rows took {rows_done} s");
        assert!(t > rows_done + 3.0 && t < rows_done + 12.0, "the rest took {} s", t - rows_done);
        assert_eq!((s.seen.whole, s.seen.n), (MOST, MOST as f64));
        assert!(!s.animated() || s.moving);
        // the rows are played in order, each through its tries
        let mut s = Waits::create();
        s.set_up(0);
        s.work(0.3);
        assert!(s.story.progress(0) > 0.0 && s.story.progress(1) == 0.0);
        // all at once
        s.settle();
        assert!(!s.story.playing && s.seen.whole == MOST);
    }

    /// Settings at their ends, and a window of every size: every number drawn is finite,
    /// and nothing panics.
    #[test]
    fn the_ends_of_the_settings_are_fine() {
        let ends = [
            Setting::tries(1.0, 1.0, 0, 1),
            Setting::tries(1.0, 10.0, 40, 1),
            Setting::tries(0.05, 10.0, 40, 1),
            Setting::tries(0.05, 1.0, 40, 1),
            Setting { view: Show::Counts, r: 0.2, mean: 12.0, ..TRIALS[3].set },
            Setting { view: Show::Counts, r: 100.0, mean: 0.5, ..TRIALS[3].set },
            Setting { view: Show::Counts, r: 100.0, mean: 12.0, face: Face::Failures, ..TRIALS[3].set },
            Setting { view: Show::Rare, p: 0.02, ..TRIALS[4].set },
            Setting { view: Show::Rare, p: 0.5, ..TRIALS[4].set },
            Setting { view: Show::Collect, n: 2, ..TRIALS[5].set },
            Setting { view: Show::Collect, n: 40, ..TRIALS[5].set },
        ];
        for set in ends {
            let s = landed(set);
            let e = &s.exact;
            assert!(!e.probs.is_empty() && e.probs.iter().all(|v| v.is_finite() && *v >= 0.0), "{set:?}");
            assert!(e.mean.is_finite() && e.var.is_finite() && e.median.is_finite() && !e.modes.is_empty(), "{set:?}");
            assert!(e.x[0].is_finite() && e.x[1] > e.x[0] && e.top > 0.0 && e.top.is_finite() && e.side_top > 0.0 && e.side_top.is_finite(), "{set:?}: {:?} {} {}", e.x, e.top, e.side_top);
            assert!(e.after_m.iter().chain(&e.stages).all(|v| v.is_finite()), "{set:?}");
            // (the chance at the next try has no value only where no run can be waiting)
            for (i, h) in e.hazard.iter().enumerate() {
                assert!(h.is_finite() || (set.p() == 1.0 && i as f64 + 1.0 > set.r()), "{set:?} at {}", i + 1);
            }
            assert!(s.runs.value.iter().all(|v| v.is_finite() && *v >= 0.0), "{set:?}");
            assert!(s.seen.mean.is_finite() && s.seen.var.is_finite());
            let (probs, sample, lids) = s.bar_goals();
            assert!(probs.iter().chain(&sample).chain(&lids).all(|v| v.is_finite()));
            assert!(s.mark_goals().iter().all(|v| v.is_finite()));
            assert!(!s.number_lines().is_empty());
        }
        // certainty: with p = 1 every wait is r, and no run is still waiting after it
        let s = landed(Setting::tries(1.0, 3.0, 5, 1));
        assert!(s.runs.value.iter().all(|v| *v == 3.0) && s.exact.beyond_m == 0.0 && s.exact.after_m.is_empty() && s.seen.survivors == 0.0);
        assert_eq!((s.exact.mean, s.exact.var, s.exact.median, s.exact.modes.clone()), (3.0, 0.0, 3.0, vec![3]));
    }

    /// The layout of every window: finite, inside the canvas, the rows above the pile,
    /// and room for each chart; a canvas too small for more shows the pile alone.
    #[test]
    fn the_layout_fits_every_window() {
        for (w, h, inset) in [(1075.0, 1000.0, 0.0), (1600.0, 1000.0, 0.0), (1100.0, 700.0, 0.0), (390.0, 756.0, 44.0), (578.0, 700.0, 0.0), (3000.0, 2000.0, 0.0)] {
            let lay = Layout::of(Vec2::new(w, h), inset);
            let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= inset && b.x <= w + 0.5 && b.y <= h + 0.5 && b.x > a.x && b.y > a.y;
            assert!(!lay.compact, "{w}x{h}");
            for r in [lay.rows, lay.pile, lay.side] {
                assert!(inside(r), "{w}x{h}: {r:?}");
            }
            assert!(lay.buttons.iter().all(|b| inside(*b)), "{w}x{h}");
            assert!(lay.rows.1.y < lay.pile.0.y, "{w}x{h}");
            assert!(lay.pile.1.y - lay.pile.0.y > 150.0 && lay.pile.1.x - lay.pile.0.x > 250.0, "{w}x{h}: {:?}", lay.pile);
            assert!(lay.side.1.y - lay.side.0.y > 100.0, "{w}x{h}: {:?}", lay.side);
            assert!(lay.row_h() >= 7.0, "{w}x{h}");
            // the rows and the pile share their x extent
            assert!(lay.rows.0.x == lay.pile.0.x && lay.rows.1.x == lay.pile.1.x);
        }
        let lay = Layout::of(Vec2::new(240.0, 180.0), 44.0);
        assert!(lay.compact && lay.pile.0.is_finite() && lay.pile.1.is_finite());
    }

    /// After a change the bars glide to their new heights and come to rest exactly there,
    /// at any frame rate.
    #[test]
    fn the_bars_glide_and_stop() {
        for hz in [30.0f32, 60.0, 144.0] {
            let mut s = run(0);
            let (probs, sample, _) = s.bar_goals();
            s.bars.snap(s.exact.first, &probs);
            s.sample.snap(s.exact.first, &sample);
            s.set.p = 0.3;
            s.changed();
            let (probs, _, _) = s.bar_goals();
            let mut frames = 0;
            while s.bars.follow(s.exact.first, &probs, 1.0 / hz) {
                frames += 1;
                assert!((frames as f32) < 2.0 * hz, "still gliding after two seconds at {hz} Hz");
            }
            assert!(frames as f32 > 0.1 * hz, "arrived in {frames} frames at {hz} Hz: no glide");
            let shown = s.bars.heights();
            assert!(shown.iter().zip(&probs).all(|(a, b)| (a - b).abs() < 1e-6));
        }
    }

    /// Print the numbers behind the captions, and what other seeds would give (run with
    /// --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        for k in 0..TRIALS.len() {
            let s = run(k);
            let e = &s.exact;
            println!(
                "{}: mean {:.4} var {:.4} median {} modes {:?} | runs mean {:.4} var {:.4} longest {} survivors {} | gap {:.5} at {:.4} whole {:.5}",
                TRIALS[k].button, e.mean, e.var, e.median, e.modes, s.seen.mean, s.seen.var, s.seen.longest, s.seen.survivors, e.gap, e.gap_at, e.gap_whole
            );
            println!("    rows {:?}", &s.runs.value[..ROWS]);
        }
    }
}
