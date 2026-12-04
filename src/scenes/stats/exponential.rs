//! Exponential and Weibull: waiting, with and without memory.
//!
//! Events at a steady rate λ, each independent of the others: the wait from any moment
//! to the next is exponential, P(T > t) = e^{−λt}. Six pictures ("lenses") look at it
//! from six sides: the stream and its waits piling up under the density, with the
//! survival and the hazard; no memory (the waits longer than a, less a, are the first
//! pile again); the first of three clocks; the bus stop (a random moment falls in a long
//! gap more often); lifetimes that age (the Weibull, P(T > t) = exp(−(t/s)^k), the
//! library's convention); and lifetimes watched for a limited time (censored), with
//! three estimates of the rate, one of them right.
//!
//! Every sample is simulated from a seed. All of them are made from standard
//! exponential numbers E (rate 1): a rate λ divides them by λ, and a Weibull of shape k
//! and scale s takes s E^{1/k}. So a change of λ only stretches time, and a change of k
//! moves each draw smoothly to its new place.

use super::plot::{self, Axis, Bars, Film, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, AnyLaw, Law, Weibull};
use crate::math::stats::{self as st, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "exponential",
    title: "Exponential and Weibull: waiting, with and without memory",
    group: EACH,
    blurb: "The wait for an event that comes at a steady rate forgets how long it has lasted; lifetimes whose risk rises or falls with age do not.",
    make: |_| Box::new(Waiting::create()),
};

// ----- the laws ------------------------------------------------------------------------

/// A law of waits or lifetimes: the exponential of rate λ, or the Weibull of shape k and
/// scale s, P(T > t) = exp(−(t/s)^k) (the library's convention; the exponential of rate
/// 1/s at k = 1).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Life {
    Exp { rate: f64 },
    Weib { shape: f64, scale: f64 },
}

impl Life {
    fn law(self) -> AnyLaw {
        match self {
            Life::Exp { rate } => Dist::Exponential { rate }.into(),
            Life::Weib { shape, scale } => Weibull { scale, shape }.into(),
        }
    }

    fn density(self, t: f64) -> f64 {
        Law::density(&self.law(), t)
    }

    fn survival(self, t: f64) -> f64 {
        Law::survival(&self.law(), t)
    }

    /// The rate of the event at t, given none before: f(t)/S(t).
    fn hazard(self, t: f64) -> f64 {
        match self {
            Life::Exp { rate } => rate,
            // (in closed form: the library's f/S is 0/0 far out)
            Life::Weib { shape, scale } => {
                if t <= 0.0 {
                    return if shape < 1.0 {
                        f64::INFINITY
                    } else if shape == 1.0 {
                        1.0 / scale
                    } else {
                        0.0
                    };
                }
                shape / scale * (t / scale).powf(shape - 1.0)
            }
        }
    }

    fn mean(self) -> f64 {
        Law::mean(&self.law()).unwrap_or(f64::NAN)
    }

    fn median(self) -> f64 {
        Law::median(&self.law())
    }

    fn upper_quantile(self, q: f64) -> f64 {
        Law::upper_quantile(&self.law(), q)
    }

    /// A draw of this law made from a standard exponential number e (rate 1).
    fn of_standard(self, e: f64) -> f64 {
        match self {
            Life::Exp { rate } => e / rate,
            Life::Weib { shape, scale } => scale * e.powf(1.0 / shape),
        }
    }

    /// The mean further wait of those that have already waited a: E[T − a | T > a],
    /// the integral of S from a on, over S(a). For the Weibull, with x = (a/s)^k, it is
    /// s Γ(1 + 1/k) Q(1/k, x) eˣ (Q the upper regularised incomplete gamma function);
    /// far out, where Q and e^{−x} are beyond the numbers, its first two terms in 1/x.
    fn further_mean(self, a: f64) -> f64 {
        match self {
            Life::Exp { rate } => 1.0 / rate,
            Life::Weib { shape, scale } => {
                let a = a.max(0.0);
                let x = (a / scale).powf(shape);
                let q = st::gamma_q(1.0 / shape, x);
                if x < 600.0 && q > 1e-290 {
                    scale * laws::ln_gamma1p(1.0 / shape).exp() * q * x.exp()
                } else {
                    // Γ(b, x) eˣ ≈ x^{b−1} (1 + (b − 1)/x), and the mean is (s/k) Γ(1/k, x) eˣ
                    let b = 1.0 / shape;
                    scale / shape * x.powf(b - 1.0) * (1.0 + (b - 1.0) / x)
                }
            }
        }
    }

    /// The density of the further wait T − a of those still waiting at a.
    fn further_density(self, a: f64, t: f64) -> f64 {
        let s = self.survival(a);
        if s > 0.0 && t >= 0.0 {
            self.density(t + a) / s
        } else {
            0.0
        }
    }
}

// ----- the samples ---------------------------------------------------------------------

/// How many waits the stream gives the first picture (and the second and fifth).
const N_WAITS: usize = 2000;
/// How many races of three clocks.
const N_RACES: usize = 2000;
/// How many buses, and passengers for each gap between buses on average.
const N_BUSES: usize = 20_000;
const RIDERS_PER_GAP: usize = 4;
const N_RIDERS: usize = N_BUSES * RIDERS_PER_GAP;
/// How many parts are put on test (the last picture).
const N_PARTS: usize = 1000;

const WAIT_SEED: u64 = 5;
const RACE_SEED: u64 = 9;
const BUS_SEED: u64 = 17;
const PART_SEED: u64 = 3;

/// The timeline's stretch, in mean waits; and the bus stop's.
const WINDOW: f64 = 20.0;
const BUS_WINDOW: f64 = 8.0;

/// Standard exponential numbers (rate 1) from a seed.
fn standard(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| -st::unit(&mut rng).ln()).collect()
}

/// Running sums: the times of the events whose gaps these are, the stream starting at 0.
fn running(gaps: &[f64]) -> Vec<f64> {
    gaps.iter()
        .scan(0.0, |sum, g| {
            *sum += g;
            Some(*sum)
        })
        .collect()
}

/// Every sample of the scene, in standard units (rate 1).
struct Samples {
    /// The stream's gaps (the waits) and the times of its events.
    gaps: Vec<f64>,
    events: Vec<f64>,
    /// Each race: the three clocks' standard times (clock i's time is this over λᵢ).
    races: Vec<[f64; 3]>,
    /// The buses at random: the times of the buses, the first at 0.
    buses: Vec<f64>,
    /// The passengers' moments of arrival, in order, before the last bus (random or not).
    riders: Vec<f64>,
    /// The lifetimes of the parts on test.
    parts: Vec<f64>,
}

impl Samples {
    fn new() -> Samples {
        let gaps = standard(WAIT_SEED, N_WAITS);
        let events = running(&gaps);
        let flat = standard(RACE_SEED, 3 * N_RACES);
        let races = flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        let bus_gaps = standard(BUS_SEED, N_BUSES);
        let buses: Vec<f64> = std::iter::once(0.0).chain(running(&bus_gaps)).collect();
        // passengers come at moments spread evenly at random over the stretch both
        // timetables cover (the random buses' and the regular ones' every 1)
        let span = buses.last().copied().unwrap_or(1.0).min(N_BUSES as f64);
        let mut rng = Rng::new(BUS_SEED + 1);
        let mut riders: Vec<f64> = (0..N_RIDERS).map(|_| span * st::unit(&mut rng)).collect();
        riders.sort_by(f64::total_cmp);
        Samples { gaps, events, races, buses, riders, parts: standard(PART_SEED, N_PARTS) }
    }
}

// ----- what the samples show -----------------------------------------------------------

/// The waits in the stream so far, against the half-life and the mean.
#[derive(Clone, Copy, Debug)]
struct WaitStats {
    mean: f64,
    sd: f64,
    /// The shares shorter than the half-life ln 2/λ and than the mean 1/λ.
    below_half: f64,
    below_mean: f64,
}

fn wait_stats(gaps: &[f64], rate: f64) -> WaitStats {
    let n = gaps.len();
    let share = |limit: f64| gaps.iter().filter(|&&g| g < limit).count() as f64 / n.max(1) as f64;
    WaitStats { mean: st::mean(gaps) / rate, sd: st::sd(gaps) / rate, below_half: share(std::f64::consts::LN_2), below_mean: share(1.0) }
}

/// The hazard a sorted sample shows from `from` to `to`: the waits that end in that
/// stretch over the time spent waiting in it by all that reached it (each wait that
/// goes past it counts the whole stretch, each that ends in it the part up to its end).
/// The share that end in it over its width would be too small: the ones that stop early
/// in the stretch are not waiting for the rest of it. None where fewer than `least`
/// reach the stretch.
fn hazard_estimate(sorted: &[f64], from: f64, to: f64, least: usize) -> Option<f64> {
    let first = sorted.partition_point(|&g| g < from);
    let past = sorted.partition_point(|&g| g < to);
    let reached = sorted.len() - first;
    if reached < least.max(1) {
        return None;
    }
    let ended = past - first;
    let time = (sorted.len() - past) as f64 * (to - from) + sorted[first..past].iter().map(|g| g - from).sum::<f64>();
    (time > 0.0).then(|| ended as f64 / time)
}

/// The waits longer than a, and what is left of them.
#[derive(Clone, Copy, Debug)]
struct Memory {
    n: usize,
    kept: usize,
    further_mean: f64,
}

fn memory(gaps: &[f64], life: Life, a: f64) -> Memory {
    let (mut kept, mut sum) = (0usize, 0.0);
    for &e in gaps {
        let t = life.of_standard(e);
        if t > a {
            kept += 1;
            sum += t - a;
        }
    }
    Memory { n: gaps.len(), kept, further_mean: if kept > 0 { sum / kept as f64 } else { f64::NAN } }
}

/// The first of the three clocks in each of the first `n` races.
#[derive(Clone, Copy, Debug)]
struct RaceStats {
    first_mean: f64,
    wins: [usize; 3],
}

/// Race i's three times, and which clock came first.
fn race(r: &[f64; 3], rates: [f64; 3]) -> ([f64; 3], usize) {
    let t = [r[0] / rates[0], r[1] / rates[1], r[2] / rates[2]];
    let first = if t[0] <= t[1] && t[0] <= t[2] {
        0
    } else if t[1] <= t[2] {
        1
    } else {
        2
    };
    (t, first)
}

fn race_stats(races: &[[f64; 3]], rates: [f64; 3]) -> RaceStats {
    let (mut wins, mut sum) = ([0usize; 3], 0.0);
    for r in races {
        let (t, first) = race(r, rates);
        wins[first] += 1;
        sum += t[first];
    }
    RaceStats { first_mean: sum / races.len().max(1) as f64, wins }
}

/// The bus times with the buses `regular` of the way from their random times to
/// clockwork every 1 (standard units).
fn bus_times(random: &[f64], regular: f64) -> Vec<f64> {
    random.iter().enumerate().map(|(i, &b)| b + (i as f64 - b) * regular).collect()
}

/// Each passenger's wait for the next bus and the length of the gap they arrived in, the
/// passengers in order of arrival and the buses in order, the first at or before the
/// first passenger (one pass along both). After the last bus: not a number.
fn rides(buses: &[f64], riders: &[f64]) -> Vec<(f64, f64)> {
    let mut next = 1;
    riders
        .iter()
        .map(|&r| {
            while next < buses.len() && buses[next] <= r {
                next += 1;
            }
            match (buses.get(next - 1), buses.get(next)) {
                (Some(&before), Some(&after)) if before <= r => (after - r, after - before),
                _ => (f64::NAN, f64::NAN),
            }
        })
        .collect()
}

/// What the bus stop's charts show (standard units), kept while the buses' regularity
/// and the number of passengers counted stay as they are.
#[derive(Clone, Debug, Default)]
struct BusLook {
    /// The regularity the rides are for, and each passenger's wait and gap.
    regular: Option<u32>,
    rides: Vec<(f64, f64)>,
    /// How many passengers the counts are of, and their histograms and means.
    counted: Option<usize>,
    waits: Vec<u64>,
    gaps: Vec<u64>,
    mean_wait: f64,
    mean_landed: f64,
}

impl BusLook {
    fn update(&mut self, samples: &Samples, regular: f64, done: usize) {
        let key = (regular as f32).to_bits();
        if self.regular != Some(key) {
            self.rides = rides(&bus_times(&samples.buses, regular), &samples.riders);
            self.regular = Some(key);
            self.counted = None;
        }
        let done = done.min(self.rides.len());
        if self.counted != Some(done) {
            let r = &self.rides[..done];
            self.waits = counts(r.iter().map(|r| r.0), BIN, BINS);
            self.gaps = counts(r.iter().map(|r| r.1), BIN, BINS);
            let n = done.max(1) as f64;
            self.mean_wait = r.iter().map(|r| r.0).sum::<f64>() / n;
            self.mean_landed = r.iter().map(|r| r.1).sum::<f64>() / n;
            self.counted = Some(done);
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BusStats {
    n: usize,
    mean_wait: f64,
    mean_landed: f64,
    mean_gap: f64,
}

fn bus_stats(buses: &[f64], rides: &[(f64, f64)], rate: f64) -> BusStats {
    let n = rides.len();
    let gaps = buses.len().saturating_sub(1).max(1) as f64;
    let span = buses.last().copied().unwrap_or(0.0) - buses.first().copied().unwrap_or(0.0);
    BusStats {
        n,
        mean_wait: rides.iter().map(|r| r.0).sum::<f64>() / n.max(1) as f64 / rate,
        mean_landed: rides.iter().map(|r| r.1).sum::<f64>() / n.max(1) as f64 / rate,
        mean_gap: span / gaps / rate,
    }
}

/// Parts on test watched until c: three estimates of the rate.
#[derive(Clone, Copy, Debug)]
struct Censored {
    n: usize,
    finished: usize,
    /// Leaving out the parts still running: the finished over their own lifetimes.
    dropped: f64,
    /// Counting the running ones as if they had failed at c.
    as_done: f64,
    /// Failures seen over the total time watched.
    right: f64,
}

/// The estimates for a stop at c (standard units: the true rate is 1), from the parts'
/// lifetimes sorted, with their running sums.
fn censored_sorted(sorted: &[f64], sums: &[f64], c: f64) -> Censored {
    let n = sorted.len();
    let finished = sorted.partition_point(|&t| t <= c);
    let seen = if finished > 0 { sums[finished - 1] } else { 0.0 };
    let watched = seen + (n - finished) as f64 * c;
    let per = |events: usize, time: f64| if time > 0.0 { events as f64 / time } else { f64::NAN };
    Censored { n, finished, dropped: per(finished, seen), as_done: per(n, watched), right: per(finished, watched) }
}

/// The same for lifetimes at rate λ, stopped at c.
fn censored(parts: &[f64], rate: f64, c: f64) -> Censored {
    let mut sorted = parts.to_vec();
    sorted.sort_by(f64::total_cmp);
    let sums = running(&sorted);
    let e = censored_sorted(&sorted, &sums, c * rate);
    Censored { dropped: e.dropped * rate, as_done: e.as_done * rate, right: e.right * rate, ..e }
}

/// Where the two wrong estimates settle with many parts: λ/(1 − e^{−λc}) counting the
/// running ones as finished, and 1/E[T | T ≤ c] leaving them out.
fn censored_limits(rate: f64, c: f64) -> (f64, f64) {
    let done = -(-rate * c).exp_m1();
    let as_done = rate / done;
    let dropped = 1.0 / (1.0 / rate - c * (-rate * c).exp() / done);
    (dropped, as_done)
}

// ----- the settings and the experiments ------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    Waits,
    Memory,
    Race,
    Bus,
    Ageing,
    Censor,
}

const LENSES: [Lens; 6] = [Lens::Waits, Lens::Memory, Lens::Race, Lens::Bus, Lens::Ageing, Lens::Censor];

impl Lens {
    fn index(self) -> usize {
        LENSES.iter().position(|l| *l == self).unwrap_or(0)
    }

    fn tab(self) -> &'static str {
        match self {
            Lens::Waits => "the wait",
            Lens::Memory => "no memory",
            Lens::Race => "three clocks",
            Lens::Bus => "the bus stop",
            Lens::Ageing => "ageing",
            Lens::Censor => "stop watching",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    lens: Lens,
    /// The stream's rate λ (and the buses', a minute).
    rate: f64,
    /// The Weibull's shape k and scale s.
    shape: f64,
    scale: f64,
    /// The time already waited, a.
    age: f64,
    /// "No memory" with the Weibull instead of the exponential.
    weibull: bool,
    /// The survival on a logarithmic axis.
    log_survival: bool,
    /// The three clocks' rates.
    rates: [f64; 3],
    /// Buses like clockwork instead of at random.
    regular: bool,
    /// When watching stops, c.
    stop: f64,
}

const BASE: Setting = Setting {
    lens: Lens::Waits,
    rate: 0.5,
    shape: 3.0,
    scale: 2.0,
    age: 2.0,
    weibull: false,
    log_survival: true,
    rates: [0.5, 1.0, 1.5],
    regular: false,
    stop: 2.0,
};

/// The ranges of the settings.
const RATE: [f64; 2] = [0.05, 10.0];
const SHAPE: [f64; 2] = [0.4, 5.0];
const SCALE: [f64; 2] = [0.2, 10.0];
const CLOCK: [f64; 2] = [0.1, 5.0];

impl Setting {
    /// The settings kept in their ranges (anything not a number put back to the base's).
    fn kept(self) -> Setting {
        let fit = |v: f64, [lo, hi]: [f64; 2], base: f64| if v.is_finite() { v.max(lo).min(hi) } else { base };
        let rate = fit(self.rate, RATE, BASE.rate);
        let scale = fit(self.scale, SCALE, BASE.scale);
        let shape = fit(self.shape, SHAPE, BASE.shape);
        // (the age's range is the picture's: up to three scales for ageing, else where a
        // hundredth of the waits are still going)
        let most = match self.lens {
            Lens::Ageing => 3.0 * scale,
            _ => self.age_most_for(if self.weibull { Life::Weib { shape, scale } } else { Life::Exp { rate } }),
        };
        Setting {
            rate,
            shape,
            scale,
            age: fit(self.age, [0.0, most], BASE.age),
            rates: [0, 1, 2].map(|i| fit(self.rates[i], CLOCK, BASE.rates[i])),
            stop: fit(self.stop, [0.01 / rate, 4.0 / rate], 1.0 / rate),
            ..self
        }
    }

    /// The law of "no memory" and its waited time's largest value.
    fn memory_life(&self) -> Life {
        if self.weibull {
            Life::Weib { shape: self.shape, scale: self.scale }
        } else {
            Life::Exp { rate: self.rate }
        }
    }

    fn ageing_life(&self) -> Life {
        Life::Weib { shape: self.shape, scale: self.scale }
    }

    /// How long a may be: where a hundredth of the waits are still going, at most.
    fn age_most_for(&self, life: Life) -> f64 {
        let q = life.upper_quantile(0.01);
        if q.is_finite() && q > 0.0 {
            q
        } else {
            10.0
        }
    }
}

struct Trial {
    button: &'static str,
    caption: &'static str,
    setting: Setting,
}

const TRIALS: [Trial; 6] = [
    Trial {
        button: "half-life against mean",
        caption: r"Events at a steady rate $\lambda = 0.5$, each independent of the others. The waits between them pile up under $\lambda e^{-\lambda t}$, highest at 0: short waits are the most common. The mean wait is $1/\lambda = 2$, and so is the standard deviation; but half of all waits are over by the half-life $\ln 2/\lambda = 1.39$, and $1 - e^{-1} = 63\,\%$ are shorter than the mean. Of these 2 000 simulated waits, 50.4 % were shorter than 1.39 and 63.4 % shorter than 2; their mean was 1.99. On a logarithmic axis the survival $e^{-\lambda t}$ is a straight line; the hazard is flat at $\lambda$.",
        setting: Setting { lens: Lens::Waits, ..BASE },
    },
    Trial {
        button: "waited already: no nearer",
        caption: r"Keep only the waits longer than $a = 2$ (732 of the 2 000, near $e^{-1} = 37\,\%$ of them), take 2 off each and pile them up again: the pink pile slides left and lands on the first curve. Having waited 2 already, the further wait has the same distribution as a new one (its mean here 1.98, against 1.99 for all the waits). With a steady rate and independent events nothing is ever due. Click “Weibull” on the picture: lifetimes that wear out (shape 3) have a shorter further life, 0.465 on average (0.457 in the sample), and the pile no longer lands.",
        setting: Setting { lens: Lens::Memory, ..BASE },
    },
    Trial {
        button: "three clocks race",
        caption: r"Three independent exponential clocks with rates 0.5, 1 and 1.5. The first of them to ring is exponential with the sum of the rates, 3: its mean is $1/3 = 0.333$ (0.331 in these 2 000 races). Each clock is first with its share of the sum: $1/6$, $1/3$ and $1/2$ (here 0.173, 0.327 and 0.500).",
        setting: Setting { lens: Lens::Race, ..BASE },
    },
    Trial {
        button: "the bus stop",
        caption: r"Buses come as a stream of independent events, on average one every 10 minutes, and you arrive at a random moment. Your mean wait is 10 minutes, not 5 (10.0 for these 80 000 simulated passengers), and the gap you land in is 20 minutes long on average (20.0): long gaps cover more of the timeline, so a random moment falls in one more often. For buses like clockwork every 10 minutes the wait averages 5 and every gap is 10 (click “like clockwork”): the effect comes from the gaps varying: exponential gaps make the wait a whole mean gap, steadier gaps a smaller one, and only buses like clockwork escape it.",
        setting: Setting { lens: Lens::Bus, rate: 0.1, ..BASE },
    },
    Trial {
        button: "lifetimes that wear out, and that harden",
        caption: r"Weibull lifetimes of scale $s = 2$, their shape $k$ gliding from 3 to $1/2$. At $k = 3$ the hazard rises: parts wear. New, one lives 1.79 on average; one that has lasted 2 has only 0.465 left. At $k = 1$, the exponential, the hazard is flat and the further life is 2 at every age. At $k = 1/2$ the hazard falls: the weak fail early and the survivors are the strong. New, one lives 4 on average; one that has lasted 2 has 8 left.",
        setting: Setting { lens: Lens::Ageing, ..BASE },
    },
    Trial {
        button: "stop watching early",
        caption: r"1 000 parts with lifetimes at rate $\lambda = 0.5$, watched until $c = 2$: 623 have failed; the other 377 are still running, known only to last longer than 2. Leaving them out gives a rate of 1.19; counting them as failed at 2 gives 0.782; the failures seen over the total time watched give 0.487, near the true 0.5. The two wrong ones are too high (with many parts they settle at 1.20 and 0.791), and more so the earlier watching stops (the curves).",
        setting: Setting { lens: Lens::Censor, ..BASE },
    },
];

/// The scene opens as the first experiment sets it up.
const OPENING: usize = 0;
/// The shapes the fifth experiment glides between, and how long it takes.
const SWEEP: [f64; 2] = [3.0, 0.5];
const SWEEP_SECONDS: f64 = 8.0;

/// The shape k at a share u of the sweep: evenly on a logarithmic scale, easing in and
/// out (it passes k = 1 some three fifths of the way).
fn swept(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    let e = u * u * (3.0 - 2.0 * u);
    (SWEEP[0].ln() + (SWEEP[1].ln() - SWEEP[0].ln()) * e).exp()
}

/// Eased: 0 to 1, slow at both ends.
fn ease(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

// ----- the scene ---------------------------------------------------------------------------

/// What is drawn glides: these are the settings as shown.
const G_RATE: usize = 0;
const G_SHAPE: usize = 1;
const G_SCALE: usize = 2;
const G_AGE: usize = 3;
const G_STOP: usize = 4;
const G_R1: usize = 5;
const G_REGULAR: usize = 8;
const G_LEN: usize = 9;

pub struct Waiting {
    set: Setting,
    samples: Samples,
    /// One film for each picture: the stream running, the shift, the races, the
    /// passengers, the sweep of k, the watching.
    films: [Film; 6],
    /// Which pictures have been looked at (a film plays the first time).
    seen: [bool; 6],
    shown: Glide,
    /// What a sample shows that moves as it grows (its mean, its survival, ...), gliding.
    marks: Glide,
    bars: [Bars; 2],
    labels: [Labels; 5],
    axes: [[Axis; 2]; 5],
    /// The stream's waits so far, sorted, for the survival curve (and how many).
    sorted: Vec<f64>,
    /// The bus stop's passengers, for the buses as shown.
    bus: BusLook,
    /// The mean further wait's curves, for "no memory" and for ageing (see
    /// `further_curve`).
    kept: [KeptCurve; 2],
    /// The parts' lifetimes sorted, with running sums (for the estimates against c).
    parts_sorted: (Vec<f64>, Vec<f64>),
    /// The range of "no memory"'s charts, gliding (held while its handle is dragged).
    range: Glide,
    /// Whether a handle is held this frame, and was last frame; whether the picture is
    /// still moving.
    dragging: bool,
    holding: bool,
    moving: bool,
    canvas: Option<Vec2>,
}

impl Waiting {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Waiting {
        let samples = Samples::new();
        let end = samples.events.last().copied().unwrap_or(1.0);
        let mut parts = samples.parts.clone();
        parts.sort_by(f64::total_cmp);
        let sums = running(&parts);
        let mut s = Waiting {
            set: BASE,
            films: [
                Film::log(end, 14.0),
                Film::new(1.0, 2.6),
                Film::log(N_RACES as f64, 10.0),
                Film::log(N_RIDERS as f64, 10.0),
                Film::new(1.0, SWEEP_SECONDS),
                Film::new(1.0, 5.0),
            ],
            samples,
            seen: [false; 6],
            shown: Glide::default(),
            marks: Glide::default(),
            bars: Default::default(),
            labels: Default::default(),
            axes: Default::default(),
            sorted: Vec::new(),
            bus: BusLook::default(),
            kept: Default::default(),
            parts_sorted: (parts, sums),
            range: Glide::default(),
            dragging: false,
            holding: false,
            moving: false,
            canvas: None,
        };
        s.set_up(OPENING);
        s.shown.snap(&s.goal());
        s
    }

    /// Set up one of the experiments in `TRIALS`.
    fn set_up(&mut self, k: usize) {
        let t = &TRIALS[k.min(TRIALS.len() - 1)];
        self.set = t.setting.kept();
        let i = self.set.lens.index();
        self.seen[i] = true;
        if self.set.lens == Lens::Ageing {
            self.set.shape = SWEEP[0];
        }
        self.films[i].restart();
    }

    /// Look at another picture: its film plays the first time.
    fn look(&mut self, lens: Lens) {
        if self.set.lens == Lens::Ageing && lens != Lens::Ageing {
            self.films[Lens::Ageing.index()].pause();
        }
        self.set.lens = lens;
        let i = lens.index();
        if !self.seen[i] {
            self.seen[i] = true;
            // (the sweep of k is the fifth experiment's: looked at, the shape stays)
            if lens != Lens::Ageing {
                self.films[i].restart();
            }
        }
    }

    fn film(&self) -> &Film {
        &self.films[self.set.lens.index()]
    }

    /// The numbers the picture glides to.
    fn goal(&self) -> Vec<f32> {
        let s = &self.set;
        let mut g = vec![0.0f32; G_LEN];
        g[G_RATE] = s.rate.ln() as f32;
        g[G_SHAPE] = s.shape.ln() as f32;
        g[G_SCALE] = s.scale.ln() as f32;
        g[G_AGE] = s.age as f32;
        g[G_STOP] = (s.stop * s.rate) as f32;
        for i in 0..3 {
            g[G_R1 + i] = s.rates[i].ln() as f32;
        }
        g[G_REGULAR] = if s.regular { 1.0 } else { 0.0 };
        g
    }

    /// The settings as shown (gliding), with the true ones' lens and switches.
    fn view_set(&self) -> Setting {
        let g = |i: usize| self.shown.get(i) as f64;
        let s = self.set;
        let rate = g(G_RATE).exp();
        Setting {
            rate,
            shape: g(G_SHAPE).exp(),
            scale: g(G_SCALE).exp(),
            age: g(G_AGE),
            rates: [g(G_R1).exp(), g(G_R1 + 1).exp(), g(G_R1 + 2).exp()],
            stop: g(G_STOP) / rate,
            ..s
        }
    }

    /// The regularity of the buses as shown, 0 at random to 1 like clockwork.
    fn regular_shown(&self) -> f64 {
        (self.shown.get(G_REGULAR) as f64).clamp(0.0, 1.0)
    }

    // ----- what the experiments' captions say, as numbers -----

    fn wait_stats(&self, n: usize) -> WaitStats {
        wait_stats(&self.samples.gaps[..n.min(N_WAITS)], self.set.rate)
    }

    fn memory(&self) -> Memory {
        memory(&self.samples.gaps, self.set.memory_life(), self.set.age)
    }

    fn race_stats(&self, n: usize) -> RaceStats {
        race_stats(&self.samples.races[..n.min(N_RACES)], self.set.rates)
    }

    fn bus_stats(&self, regular: bool) -> BusStats {
        let buses = bus_times(&self.samples.buses, if regular { 1.0 } else { 0.0 });
        bus_stats(&buses, &rides(&buses, &self.samples.riders), self.set.rate)
    }

    fn censored(&self) -> Censored {
        censored(&self.samples.parts, self.set.rate, self.set.stop)
    }

    /// How many of the stream's waits are over, as the film shows it.
    fn waits_done(&self) -> usize {
        let at = self.films[0].at();
        self.samples.events.partition_point(|&e| e <= at)
    }

    /// The fifth experiment's sweep of k, as far as its film has gone.
    fn sweep(&mut self) {
        let film = &self.films[Lens::Ageing.index()];
        if film.playing {
            self.set.shape = swept(film.share());
        }
    }

    /// Everything run to its end at once (the tests of this file).
    #[cfg(test)]
    fn finish(&mut self) {
        for film in self.films.iter_mut() {
            if film.playing {
                film.advance(1e6);
            }
        }
        let film = &self.films[Lens::Ageing.index()];
        if film.ended() && self.set.lens == Lens::Ageing {
            self.set.shape = swept(1.0);
        }
    }
}

// ----- the layout ------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    big: f32,
    text: f32,
    small: f32,
    /// The six pictures' buttons.
    tabs: Vec<Rect>,
    /// The line under them: what the picture is (top-left corner and width).
    head: Vec2,
    head_width: f32,
    /// The picture's own buttons.
    buttons: Vec<Rect>,
    /// The strip (a timeline, rows of waits) as a plot's rectangle; empty if none.
    strip: Rect,
    /// The charts' rectangles, the first the main one.
    charts: Vec<Rect>,
    /// A few lines on how to read it, where there is room.
    note: Rect,
    /// Only the main chart: the window is too small for the rest.
    compact: bool,
}

/// The room a chart needs round its rectangle: tick numbers to its left, its title and
/// the y axis's name above, the x axis's numbers and name below, a count scale right.
const LEFT: f32 = 44.0;
const ABOVE: f32 = 44.0;
const BELOW: f32 = 34.0;
const RIGHT: f32 = 38.0;

fn none() -> Rect {
    (Vec2::ZERO, Vec2::ZERO)
}

fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Rect {
    (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)))
}

/// A chart's rectangle in a cell of the screen, leaving its margins (`scale`: with room
/// at its right for a count scale).
fn inside(cell: Rect, scale: bool) -> Rect {
    rect(cell.0.x + LEFT, cell.0.y + ABOVE, cell.1.x - if scale { RIGHT } else { 14.0 }, cell.1.y - BELOW)
}

/// Whether chart k of a picture has a count scale at its right.
fn scaled(lens: Lens, k: usize) -> bool {
    matches!((lens, k), (Lens::Waits, 0) | (Lens::Race, 0) | (Lens::Bus, _))
}

/// How many charts each picture has, and how tall its strip is (pixels; on a phone).
fn shape_of(lens: Lens) -> (usize, f32, f32) {
    match lens {
        Lens::Waits => (3, 44.0, 40.0),
        Lens::Memory => (3, 118.0, 88.0),
        Lens::Race => (2, 112.0, 84.0),
        Lens::Bus => (2, 62.0, 56.0),
        Lens::Ageing => (4, 0.0, 0.0),
        Lens::Censor => (1, 0.0, 0.0),
    }
}

/// The words of a picture's own buttons (the widest each can say).
fn button_words(lens: Lens, narrow: bool) -> &'static [&'static str] {
    match (lens, narrow) {
        (Lens::Waits, _) => &["❚❚ pause", "log scale"],
        (Lens::Memory, false) => &["❚❚ pause", "exponential", "Weibull"],
        (Lens::Memory, true) => &["❚❚ pause", "exponential", "Weibull"],
        (Lens::Race, _) => &["❚❚ pause"],
        (Lens::Bus, false) => &["❚❚ pause", "at random", "like clockwork"],
        (Lens::Bus, true) => &["❚❚ pause", "at random", "clockwork"],
        (Lens::Ageing, _) => &["▶ sweep k"],
        (Lens::Censor, _) => &["❚❚ pause"],
    }
}

impl Layout {
    fn of(view: Vec2, inset: f32, lens: Lens) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 760.0;
        let (big, text, small) = if narrow { (13.0, 11.5, 10.5) } else { (14.5, 12.5, 11.5) };
        let side = if narrow { 10.0 } else { 20.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 12.0 };
        let (x0, x1) = (side, view.x - side);
        let mut lay = Layout {
            view,
            narrow,
            big,
            text,
            small,
            tabs: Vec::new(),
            head: Vec2::ZERO,
            head_width: 0.0,
            buttons: Vec::new(),
            strip: none(),
            charts: Vec::new(),
            note: none(),
            compact: false,
        };
        let (n, strip_wide, strip_narrow) = shape_of(lens);
        // the main chart alone, where the rest does not fit
        let compact = |mut lay: Layout| {
            lay.compact = true;
            lay.narrow = true;
            lay.tabs.clear();
            lay.buttons.clear();
            lay.strip = none();
            lay.head = Vec2::new(x0, top);
            lay.head_width = x1 - x0;
            lay.charts = vec![inside(rect(x0, top, x1, view.y - 4.0), scaled(lens, 0))];
            lay
        };
        if view.x < 300.0 {
            return compact(lay);
        }
        // the tabs: one row, or two of three on a phone
        let tab_h = if narrow { 25.0 } else { 27.0 };
        let mut y = top;
        if narrow {
            lay.tabs = plot::even_row(3, x0, x1, y, tab_h, 5.0);
            lay.tabs.extend(plot::even_row(3, x0, x1, y + tab_h + 5.0, tab_h, 5.0));
            y += 2.0 * tab_h + 5.0;
        } else {
            lay.tabs = plot::even_row(6, x0, x1, y, tab_h, 6.0);
            y += tab_h;
        }
        y += if narrow { 8.0 } else { 12.0 };
        // the head: words at the left, the picture's buttons at the right (on a phone,
        // in a row of their own under the words)
        let words = button_words(lens, narrow);
        let button_h = if narrow { 24.0 } else { 26.0 };
        let widths: Vec<f32> = words.iter().map(|w| text_width(w, small) + 22.0).collect();
        let all: f32 = widths.iter().sum::<f32>() + 6.0 * (widths.len() as f32 - 1.0);
        lay.head = Vec2::new(x0, y);
        if narrow {
            lay.head_width = x1 - x0;
            // (two lines of words, then the buttons)
            let row = y + 2.0 * (big + 4.0) + 4.0;
            let mut left = x1 - all;
            for w in &widths {
                lay.buttons.push(rect(left, row, left + w, row + button_h));
                left += w + 6.0;
            }
            y = row + button_h + 6.0;
        } else {
            lay.head_width = (x1 - x0 - all - 24.0).max(100.0);
            let mut left = x1 - all;
            for w in &widths {
                lay.buttons.push(rect(left, y, left + w, y + button_h));
                left += w + 6.0;
            }
            // (two lines of words beside the buttons)
            y += 2.0 * (big + 4.0) + 6.0;
        }
        // the strip, with room above for its labels and below for its axis, as tall as
        // it wants where the charts keep the room they need, shorter where not
        let bottom = view.y - if narrow { 6.0 } else { 10.0 };
        let note_h = if !narrow && view.y > 760.0 { 46.0 } else { 0.0 };
        let body_bottom = bottom - note_h;
        let room = body_bottom - y;
        // (a chart needs some 70 pixels of its own and its margins, and the smallest
        // has this share of the height)
        let least = match (n, narrow) {
            (1, _) | (2, false) => 1.0,
            (2, true) => 0.45,
            (3, true) => 0.48,
            _ => 0.5,
        };
        let need = (70.0 + ABOVE + BELOW) / least;
        let want = match lens {
            Lens::Censor => room * if narrow { 0.44 } else { 0.48 },
            _ => {
                if narrow {
                    strip_narrow
                } else {
                    strip_wide
                }
            }
        };
        let strip_h = if want > 0.0 { want.min(room - need - 48.0) } else { 0.0 };
        if (want > 0.0 && strip_h < 30.0) || room < need {
            return compact(lay);
        }
        if strip_h > 0.0 {
            lay.strip = rect(x0 + LEFT, y + 18.0, x1 - 12.0, y + 18.0 + strip_h);
            y = lay.strip.1.y + 30.0;
        }
        // the charts
        let (w, h) = (x1 - x0, body_bottom - y);
        let cell = |a: f32, b: f32, c: f32, d: f32| rect(x0 + a * w, y + b * h, x0 + c * w, y + d * h);
        let cells: Vec<Rect> = match (n, narrow) {
            (1, _) => vec![cell(0.0, 0.0, 1.0, 1.0)],
            (2, false) => vec![cell(0.0, 0.0, 0.58, 1.0), cell(0.58, 0.0, 1.0, 1.0)],
            (2, true) => vec![cell(0.0, 0.0, 1.0, 0.55), cell(0.0, 0.55, 1.0, 1.0)],
            (3, false) => vec![cell(0.0, 0.0, 0.58, 1.0), cell(0.58, 0.0, 1.0, 0.5), cell(0.58, 0.5, 1.0, 1.0)],
            (3, true) => vec![cell(0.0, 0.0, 1.0, 0.52), cell(0.0, 0.52, 0.5, 1.0), cell(0.5, 0.52, 1.0, 1.0)],
            _ => vec![cell(0.0, 0.0, 0.5, 0.5), cell(0.5, 0.0, 1.0, 0.5), cell(0.0, 0.5, 0.5, 1.0), cell(0.5, 0.5, 1.0, 1.0)],
        };
        lay.charts = cells.into_iter().enumerate().map(|(k, c)| inside(c, scaled(lens, k))).collect();
        if note_h > 0.0 {
            lay.note = rect(x0, body_bottom + 4.0, x1, bottom);
        }
        lay
    }
}

// ----- kinds of line and dot ---------------------------------------------------------------

/// The timeline's cursor, the rows' lines.
const TRACK: u8 = OWN;
/// Curves drawn with a fixed count of points, one kind each.
const CURVE_A: u8 = OWN + 1;
const CURVE_B: u8 = OWN + 2;
const CURVE_C: u8 = OWN + 3;
const CURVE_D: u8 = OWN + 4;
/// The leaders of labels.
const LEADERS: u8 = OWN + 5;
/// Count scales beside histograms (their ticks come and go).
const COUNTS: u8 = OWN + 6;
const COUNTS_B: u8 = OWN + 7;
/// Marks drawn as lines of two points each, in a fixed number.
const TICKS: u8 = OWN + 8;

/// Dot batches: events and passengers, ends of rows, markers on curves, estimates.
const DOT_EVENTS: u8 = 0;
const DOT_ENDS: u8 = 1;
const DOT_MARKS: u8 = 2;
const DOT_DATA: u8 = 3;

/// The clocks' colours (none of the course's meanings).
const CLOCKS: [Color; 3] = [pal::BLUE, pal::ORANGE, pal::PURPLE];

fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, TRACK, CURVE_A, CURVE_B, CURVE_C, CURVE_D, LEADERS, COUNTS, COUNTS_B, TICKS],
        &[MARKS, CURVE_D],
        &[DOT_EVENTS, DOT_ENDS, DOT_MARKS, DOT_DATA],
    );
}

/// A histogram's counts in `bins` bins of `width` from 0.
fn counts(values: impl Iterator<Item = f64>, width: f64, bins: usize) -> Vec<u64> {
    let mut c = vec![0u64; bins];
    if !(width > 0.0 && width.is_finite()) {
        return c;
    }
    for v in values {
        let b = v / width;
        if b >= 0.0 && b < bins as f64 {
            c[b as usize] += 1;
        }
    }
    c
}

/// A histogram of a sample that grows is scaled as if it had at least this many points:
/// the first few would otherwise stand as tall as the chart and halve at each new one.
const FEW: usize = 40;

/// Counts as densities for a sample of `n`.
fn densities(c: &[u64], n: usize, width: f64) -> Vec<f64> {
    let per = 1.0 / (n.max(1) as f64 * width);
    c.iter().map(|&k| k as f64 * per).collect()
}

/// Dots at (x, y, colour) on a chart, `size` pixels across, in dot batch `k`, as
/// `Plot::dots` draws them but each in its own colour: what comes and goes does so by
/// its colour (unseen in its place), so that no dot leaves its place when it is shown or
/// hidden. One beyond the chart is unseen against its edge.
fn dots_coloured(f: &mut Frame, p: &Plot, k: u8, pts: &[(f64, f64, Color)], size: f32) {
    let (lo, hi) = p.rect;
    let placed: Vec<(Vec3, Color)> = pts
        .iter()
        .map(|&(x, y, c)| {
            let at = p.at(x, y);
            let seen = at.is_finite() && plot::within(at, p.rect, 0.5);
            let at = if at.is_finite() { at.max(lo).min(hi) } else { lo };
            (f.hud(at), if seen { c } else { c.a(0.0) })
        })
        .collect();
    let batch = plot::dot_batch(f, k);
    for (at, c) in placed {
        batch.push(at, size, c);
    }
}

/// A curve kept with what it was worked out for (see `further_curve`).
type KeptCurve = (Vec<u64>, Vec<(f64, f64)>);

/// The mean further wait at 161 ages from 0 to `end`, kept while the law and the range
/// are the same (each point costs an incomplete gamma function for the Weibull: the
/// curve is worked out when they change, not in every frame).
fn further_curve(kept: &mut KeptCurve, life: Life, end: f64) -> Vec<(f64, f64)> {
    let key: Vec<u64> = match life {
        Life::Exp { rate } => vec![0, rate.to_bits(), end.to_bits()],
        Life::Weib { shape, scale } => vec![1, shape.to_bits(), scale.to_bits(), end.to_bits()],
    };
    if kept.0 != key || kept.1.is_empty() {
        kept.1 = (0..=160).map(|i| end * i as f64 / 160.0).map(|t| (t, life.further_mean(t))).collect();
        kept.0 = key;
    }
    kept.1.clone()
}

/// A number as the scene writes it: three figures, no zeros at its end.
fn n3(v: f64) -> String {
    num_short(v, 3)
}

impl Scene for Waiting {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.moving || self.dragging || self.film().playing
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("white dots on the axes: drag the time waited $a$ and when watching stops $c$    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"Events that come at a steady rate $\lambda$, each independent of the others: the wait from any moment to the next one is exponential. It has no memory: however long the wait has lasted, what is left of it has the same distribution as a whole wait at the start. Many real lifetimes do age; the Weibull adds that with one more number. Every sample in the picture is simulated.",
        );
        ui::equation(ui, r"P(T > t) = e^{-\lambda t}, \quad f(t) = \lambda e^{-\lambda t}");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The picture");
        let mut lens = self.set.lens.index();
        let names: Vec<&str> = LENSES.iter().map(|l| l.tab()).collect();
        if ui::choice(ui, &names, &mut lens) {
            self.look(LENSES[lens]);
        }
        let s = &mut self.set;
        let slider = |ui: &mut egui::Ui, label: &str, v: &mut f64, range: [f64; 2], log: bool| {
            let mut x = *v as f32;
            let r = range[0] as f32..=range[1] as f32;
            let changed = if log { ui::slider_log(ui, label, &mut x, r) } else { ui::slider(ui, label, &mut x, r) };
            if changed {
                *v = x as f64;
            }
            changed
        };
        let mut stop_sweep = false;
        match s.lens {
            Lens::Waits => {
                slider(ui, r"rate $\lambda$", &mut s.rate, RATE, true);
                ui::note(ui, r"Events a unit of time, on average. A change of $\lambda$ only stretches time: $\lambda T$ has the same distribution, $e^{-x}$, for every rate, so the picture keeps its shape and its numbers change.");
                ui::checkbox(ui, &mut s.log_survival, "survival on a logarithmic axis");
            }
            Lens::Memory => {
                let mut law = s.weibull as usize;
                if ui::choice(ui, &["exponential", "Weibull"], &mut law) {
                    s.weibull = law == 1;
                }
                if s.weibull {
                    stop_sweep |= slider(ui, "shape $k$", &mut s.shape, SHAPE, true);
                    slider(ui, "scale $s$", &mut s.scale, SCALE, true);
                } else {
                    slider(ui, r"rate $\lambda$", &mut s.rate, RATE, true);
                }
                let most = s.age_most_for(s.memory_life());
                slider(ui, "time waited $a$", &mut s.age, [0.0, most], false);
                ui::note(ui, "Also the white dot on the chart's axis. The pink waits are those longer than $a$, with $a$ taken off.");
            }
            Lens::Race => {
                for (i, name) in [r"rate $\lambda_1$", r"rate $\lambda_2$", r"rate $\lambda_3$"].into_iter().enumerate() {
                    slider(ui, name, &mut s.rates[i], CLOCK, true);
                }
            }
            Lens::Bus => {
                let mut gap = 1.0 / s.rate;
                if slider(ui, "mean gap between buses (minutes)", &mut gap, [1.0 / RATE[1], 1.0 / RATE[0]], true) {
                    s.rate = 1.0 / gap;
                }
                ui::checkbox(ui, &mut s.regular, "buses like clockwork");
            }
            Lens::Ageing => {
                stop_sweep |= slider(ui, "shape $k$", &mut s.shape, SHAPE, true);
                slider(ui, "scale $s$", &mut s.scale, SCALE, true);
                ui::note(ui, r"Written here $P(T > t) = \exp(-(t/s)^k)$, with shape $k$ and scale $s$. Some books write $\exp(-\beta t^k)$ with $\beta = s^{-k}$, or call the scale $\lambda$.");
                let most = 3.0 * s.scale;
                slider(ui, "age $a$", &mut s.age, [0.0, most], false);
            }
            Lens::Censor => {
                slider(ui, r"rate $\lambda$", &mut s.rate, RATE, true);
                let r = s.rate;
                slider(ui, "watching stops at $c$", &mut s.stop, [0.01 / r, 4.0 / r], true);
                ui::note(ui, "Also the white dot under the rows of parts.");
            }
        }
        if stop_sweep {
            self.films[Lens::Ageing.index()].pause();
        }
        self.set = self.set.kept();

        ui::section(ui, "Reading the picture");
        self.key(ui);
        ui::section(ui, "Words");
        ui::term(ui, r"Rate $\lambda$:", "how many events come a unit of time, on average.");
        ui::term(ui, "Exponential distribution:", r"of the wait for the next of a stream of events at a steady rate: $P(T > t) = e^{-\lambda t}$, mean $1/\lambda$, standard deviation also $1/\lambda$.");
        ui::term(ui, "Survival:", r"$S(t) = P(T > t)$, the share still waiting at $t$.");
        ui::term(ui, "Hazard:", r"$h(t) = f(t)/S(t)$: the rate of the event in the next instant after $t$, among those still waiting.");
        ui::term(ui, "Half-life:", r"the median, $\ln 2/\lambda$: half the waits are over by then.");
        ui::term(ui, "No memory:", r"$P(T > a + t \mid T > a) = P(T > t)$ for every $a$ and $t$: what has been waited changes nothing. Of the distributions of a time that can take any positive value, only the exponential has it (of a number of tries, only the geometric).");
        ui::term(ui, "Weibull distribution:", r"$P(T > t) = \exp(-(t/s)^k)$, with shape $k$ and scale $s$: its hazard rises with age for $k > 1$ and falls for $k < 1$. The smallest of many independent lifetimes with one law, suitably scaled, tends to a Weibull when the chance of failing by a short time grows like a power of it (see the scene on extremes).");
        ui::term(ui, "Mean further life:", r"$E[T - a \mid T > a]$, how much longer, on average, among those that have lasted $a$.");
        ui::term(ui, "Censored:", "a time known only to be longer than when watching stopped.");
        ui::term(ui, "Entropy:", r"how spread out a distribution is (see the maximum entropy scene). Of all distributions on the positive numbers with a given mean, the exponential has the largest.");

        ui::section(ui, "Numbers");
        self.numbers(ui);
        ui::see_also(
            ui,
            &[
                ("poisson", "the number of events in a fixed time"),
                ("geometric", "waiting in whole tries: the same lack of memory"),
                ("gamma", "the wait for several events"),
                ("extremes", "the smallest of many lifetimes: the Weibull"),
                ("maxent", "the most spread out for a given mean"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset, self.set.lens);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0;
        let was_dragging = self.dragging;
        self.holding = was_dragging;
        self.dragging = false;
        if !tiny {
            self.buttons(f, &lay);
        }
        let i = self.set.lens.index();
        self.films[i].advance(f.dt);
        self.sweep();
        self.set = self.set.kept();
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        let goal = self.goal();
        let mut moving = if snap {
            self.shown.snap(&goal);
            false
        } else if was_dragging {
            // (what the hand holds answers it at once)
            self.shown.snap(&goal);
            false
        } else {
            self.shown.follow(&goal, f.real_dt, false)
        };
        if tiny {
            self.moving = moving;
            return;
        }
        moving |= match self.set.lens {
            Lens::Waits => self.draw_waits(f, &lay),
            Lens::Memory => self.draw_memory(f, &lay),
            Lens::Race => self.draw_race(f, &lay),
            Lens::Bus => self.draw_bus(f, &lay),
            Lens::Ageing => self.draw_ageing(f, &lay),
            Lens::Censor => self.draw_censor(f, &lay),
        };
        self.moving = moving;
    }
}

impl Waiting {
    /// The six tabs and the picture's own buttons.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        for (k, lens) in LENSES.iter().enumerate() {
            if let Some(r) = lay.tabs.get(k) {
                if plot::button(f, *r, lens.tab(), lay.small, self.set.lens == *lens) && self.set.lens != *lens {
                    self.look(*lens);
                    // (the rest of this frame is laid out for the old picture: the next
                    // one draws the new)
                    return;
                }
            }
        }
        let i = self.set.lens.index();
        let size = lay.small;
        let b = |k: usize| lay.buttons.get(k).copied().unwrap_or_else(none);
        let word = self.films[i].word();
        match self.set.lens {
            Lens::Ageing => {
                let film = &self.films[i];
                let text = if film.playing { "❚❚ pause" } else { "▶ sweep k" };
                if plot::button(f, b(0), text, size, false) {
                    let film = &mut self.films[i];
                    if film.playing {
                        film.pause();
                    } else {
                        film.restart();
                        self.set.shape = SWEEP[0];
                    }
                }
            }
            _ => {
                if plot::button(f, b(0), word, size, false) {
                    self.films[i].click();
                }
            }
        }
        let s = &mut self.set;
        match s.lens {
            Lens::Waits if plot::button(f, b(1), "log scale", size, s.log_survival) => {
                s.log_survival = !s.log_survival;
            }
            Lens::Memory => {
                for (k, (word, on)) in [("exponential", false), ("Weibull", true)].into_iter().enumerate() {
                    if plot::button(f, b(1 + k), word, size, s.weibull == on) && s.weibull != on {
                        s.weibull = on;
                        self.films[i].restart();
                    }
                }
            }
            Lens::Bus => {
                let words = if lay.narrow { ["at random", "clockwork"] } else { ["at random", "like clockwork"] };
                for (k, word) in words.into_iter().enumerate() {
                    let on = k == 1;
                    if plot::button(f, b(1 + k), word, size, s.regular == on) {
                        s.regular = on;
                    }
                }
            }
            _ => {}
        }
    }

    /// The words at the head of the picture.
    fn head(&self, f: &mut Frame, lay: &Layout, text: &str) {
        // (a window too small for more than the main chart has no room for words either)
        if lay.compact {
            return;
        }
        let at = lay.head;
        wrapped_px(f, at, lay.head_width, text, lay.text, pal::TEXT);
    }

    /// A few lines on how to read the picture, where there is room.
    fn note(&self, f: &mut Frame, lay: &Layout, text: &str) {
        let (min, max) = lay.note;
        if max.x - min.x < 200.0 || max.y - min.y < 20.0 {
            return;
        }
        wrapped_px(f, min, max.x - min.x, text, lay.small, pal::DIM);
    }

    /// A chart's plot, if its rectangle is there and large enough.
    fn chart(lay: &Layout, k: usize, x: [f64; 2], y: [f64; 2]) -> Option<Plot> {
        let r = *lay.charts.get(k)?;
        let p = Plot::new(r, x, y);
        (!p.tiny()).then_some(p)
    }
}

// ----- the first picture: the stream and its waits ----------------------------------------

/// How far the survival chart reaches (in mean waits), and at how many steps the
/// sample's is drawn; the stretches the sample's hazard is taken over.
const SURVIVAL_END: f64 = 7.0;
const STAIRS: usize = 280;
const HAZARDS: usize = 10;
const HAZARD_WIDTH: f64 = 0.5;

/// The bins of the waits' histograms, in mean waits.
const BIN: f64 = 0.25;
const BINS: usize = 24;

impl Waiting {
    fn draw_waits(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let v = self.view_set();
        let rate = v.rate;
        let mean = 1.0 / rate;
        let done = self.waits_done();
        let film_at = self.films[0].at();
        let mut moving = false;
        // the head
        let window_events = self.samples.events.partition_point(|&e| e <= WINDOW);
        let r = self.set.rate;
        let head = if lay.narrow {
            format!(r"Events at a steady rate $\lambda = {}$, independent (simulated). The waits between them pile up below.", n3(r))
        } else {
            format!(
                r"Events at a steady rate $\lambda = {}$ a unit of time, each independent of the others (simulated). In the first {} units of time there are {}: such a count is Poisson, with mean $\lambda \times {} = {}$. The waits between events pile up below.",
                n3(r),
                n3(WINDOW / r),
                window_events,
                n3(WINDOW / r),
                n3(WINDOW)
            )
        };
        self.head(f, lay, &head);
        // the timeline
        if !lay.compact {
            self.draw_timeline(f, lay, rate, film_at);
        }
        // what the sample shows, in mean waits, gliding to it as waits come in: its mean,
        // its survival at fixed points, its hazard over each half of a mean wait
        if self.sorted.len() != done {
            self.sorted = self.samples.gaps[..done].to_vec();
            self.sorted.sort_by(f64::total_cmp);
        }
        let n = self.sorted.len();
        let mut marks = Vec::with_capacity(2 + STAIRS + HAZARDS);
        marks.push(if n > 0 { st::mean(&self.sorted) as f32 } else { 1.0 });
        for i in 0..=STAIRS {
            let t = SURVIVAL_END * i as f64 / STAIRS as f64;
            let longer = n - self.sorted.partition_point(|&g| g <= t);
            marks.push(if n > 0 { (longer as f64 / n as f64) as f32 } else { 1.0 });
        }
        let hazards: Vec<Option<f64>> = (0..HAZARDS).map(|j| hazard_estimate(&self.sorted, j as f64 * HAZARD_WIDTH, (j + 1) as f64 * HAZARD_WIDTH, 40)).collect();
        marks.extend(hazards.iter().map(|h| h.unwrap_or(1.0) as f32));
        moving |= self.marks.follow(&marks, f.real_dt, false);
        let mark = |i: usize| self.marks.get(i) as f64;
        // the histogram and the density
        let w = BIN * mean;
        let c = counts(self.samples.gaps[..done].iter().map(|g| g * mean), w, BINS);
        let heights = densities(&c, done.max(FEW), w);
        moving |= self.bars[0].follow(0, &heights, f.real_dt);
        let life = Life::Exp { rate };
        let (median, top) = (std::f64::consts::LN_2 * mean, 1.18 * rate);
        if let Some(p) = Self::chart(lay, 0, [0.0, 5.0 * mean], [0.0, top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, RIGHT - 8.0);
            p.title(f, r"the waits between events, and their density $\lambda e^{-\lambda t}$", lay.text);
            let goal_x = [0.0, 5.0 / self.set.rate];
            self.axes[1][0].x(f, &p, goal_x, "wait $t$", lay.small);
            self.axes[1][1].y(f, &p, [0.0, 1.18 * self.set.rate], "density", lay.small);
            if !p.histogram(f, 0.0, w, &self.bars[0].heights(), &c, DATA.a(0.42), lay.small - 1.0) && done > 0 {
                p.count_scale(f, COUNTS, 1.0 / (done.max(FEW) as f64 * w), lay.small);
            } else {
                p.count_scale(f, COUNTS, f64::NAN, lay.small);
            }
            p.density(f, CURVE_A, |t| life.density(t), Some([0.0, median]), 2.2, TRUTH, TRUTH.a(0.16));
            p.vline(f, MARKS, mean, 1.4, TRUTH.a(0.9), true);
            let shown_mean = mark(0) * mean;
            dots_coloured(f, &p, DOT_DATA, &[(shown_mean, 0.0, ESTIMATE.a(if n > 0 { 1.0 } else { 0.0 }))], 9.0);
            let sample_mean = if n > 0 { self.wait_stats(n).mean } else { f64::NAN };
            let labels = vec![
                Label::new(p.at(median, life.density(median)) + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, format!(r"half-life $\ln 2/\lambda = {}$: half the waits are shorter", n3(median)), TRUTH)
                    .or(p.at(median, life.density(median)) + Vec2::new(6.0, 4.0), Align2::LEFT_TOP)
                    .leader(p.at(median, life.density(median))),
                Label::new(p.at(mean, 0.62 * top), Align2::LEFT_CENTER, format!(r"mean $1/\lambda = {}$", n3(mean)), TRUTH).or(p.at(mean, 0.62 * top), Align2::RIGHT_CENTER),
                Label::new(p.at(0.0, rate) + Vec2::new(8.0, -2.0), Align2::LEFT_BOTTOM, "highest at 0: short waits are the most common", TRUTH.mix(pal::WHITE, 0.3)),
                Label::new(p.at(shown_mean, 0.0) + Vec2::new(8.0, -10.0), Align2::LEFT_BOTTOM, if n > 0 { format!("the sample's mean {}", n3(sample_mean)) } else { "the sample's mean".to_string() }, ESTIMATE.a(if n > 0 { 1.0 } else { 0.0 }))
                .leader(p.at(shown_mean, 0.0))
                .key("sample mean"),
            ];
            moving |= self.labels[1].place(f, p.rect, lay.small, LEADERS, labels);
        }
        // the survival
        let log = self.set.log_survival;
        let (lo, hi) = if log { (-3.3, 0.12) } else { (0.0, 1.06) };
        let y = |s: f64| if log { s.log10() } else { s };
        if let Some(p) = Self::chart(lay, 1, [0.0, SURVIVAL_END * mean], [lo, hi]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, r"survival $S(t) = P(T > t) = e^{-\lambda t}$", lay.text);
            self.axes[2][0].x(f, &p, [0.0, SURVIVAL_END / self.set.rate], "$t$", lay.small);
            if log {
                self.axes[2][1].log_y(f, &p, [lo, hi], "share still waiting", lay.small);
            } else {
                self.axes[2][1].y(f, &p, [lo, hi], "share still waiting", lay.small);
            }
            let truth: Vec<(f64, f64)> = (0..=160).map(|i| SURVIVAL_END * mean * i as f64 / 160.0).map(|t| (t, y(life.survival(t)))).collect();
            p.path_even(f, CURVE_B, truth, 200, 2.0, TRUTH);
            // the sample's: the share of the waits so far longer than t (none at all: off
            // the bottom of a logarithmic axis)
            let stairs: Vec<(f64, f64)> = (0..=STAIRS).map(|i| (SURVIVAL_END * mean * i as f64 / STAIRS as f64, y(mark(1 + i).max(0.0)))).collect();
            p.path_even(f, CURVE_C, stairs, 260, 1.6, DATA.a(if n > 0 { 0.9 } else { 0.0 }));
            let at = 2.5 * mean;
            let words = if log { "a straight line on this axis" } else { r"$e^{-\lambda t}$: down by the same factor in each equal step" };
            let labels = vec![
                Label::new(p.at(at, y(life.survival(at))) + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, words, TRUTH).leader(p.at(at, y(life.survival(at)))).key("line"),
                Label::new(p.at(0.4 * mean, y(0.04)), Align2::LEFT_CENTER, "the sample's share", DATA),
            ];
            moving |= self.labels[2].place(f, p.rect, lay.small, LEADERS, labels);
        }
        // the hazard
        if let Some(p) = Self::chart(lay, 2, [0.0, 5.0 * mean], [0.0, 2.2 * rate]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, r"hazard $h(t) = f(t)/S(t)$", lay.text);
            self.axes[3][0].x(f, &p, [0.0, 5.0 / self.set.rate], "$t$", lay.small);
            self.axes[3][1].y(f, &p, [0.0, 2.2 * self.set.rate], "per unit of time", lay.small);
            p.path_even(f, CURVE_D, [(0.0, rate), (5.0 * mean, rate)], 120, 2.0, TRUTH);
            let pts: Vec<(f64, f64, Color)> = (0..HAZARDS)
                .map(|j| ((j as f64 + 0.5) * HAZARD_WIDTH * mean, mark(2 + STAIRS + j) * rate, DATA.a(if hazards[j].is_some() { 1.0 } else { 0.0 })))
                .collect();
            dots_coloured(f, &p, DOT_MARKS, &pts, 7.0);
            let labels = vec![
                Label::new(p.at(3.5 * mean, rate) + Vec2::new(0.0, -10.0), Align2::CENTER_BOTTOM, format!(r"$\lambda = {}$ at every $t$", n3(rate)), TRUTH).key("flat"),
                Label::new(p.at(3.5 * mean, 0.35 * rate), Align2::CENTER_CENTER, "the sample's", DATA),
            ];
            moving |= self.labels[3].place(f, p.rect, lay.small, LEADERS, labels);
        }
        self.note(
            f,
            lay,
            r"How to read it. Each gap between two events of the timeline is one wait; as the line marked now passes an event, the wait that ended there drops into the histogram. Green is the exponential law, cyan the simulated sample, yellow what is worked out from it. The survival is the share of waits longer than $t$; the hazard, the rate at which those still waiting stop. The wait for the $k$-th event, a sum of $k$ waits, is a gamma.",
        );
        moving
    }

    /// The stream's first stretch, with the present moment moving along it.
    fn draw_timeline(&mut self, f: &mut Frame, lay: &Layout, rate: f64, at: f64) {
        let span = WINDOW / rate;
        let p = Plot::new(lay.strip, [0.0, span], [0.0, 1.0]);
        if p.tiny() {
            return;
        }
        p.backing(f, LEFT - 6.0, 30.0, 18.0, 6.0);
        self.axes[0][0].x(f, &p, [0.0, WINDOW / self.set.rate], "", lay.small);
        let events = &self.samples.events;
        let shown = events.partition_point(|&e| e <= WINDOW + 4.0);
        // the gaps: those over in cyan, two shades in turn; the one under way in white
        let (base, band) = (0.18, 0.5);
        let mut last = 0.0;
        for (k, &e) in events[..shown].iter().enumerate() {
            if e > at {
                // the present wait: from now to the next event
                let now = at.max(last);
                if now < WINDOW {
                    p.bar(f, last.min(WINDOW) / rate, now.min(WINDOW) / rate, base, base + band, 0.0, pal::WHITE.a(0.10));
                    p.bar(f, now / rate, e.min(WINDOW) / rate, base, base + band, 0.0, ESTIMATE.a(0.22));
                }
                break;
            }
            let shade = if k % 2 == 0 { 0.42 } else { 0.26 };
            p.bar(f, last / rate, e.min(WINDOW) / rate, base, base + band, 0.0, DATA.a(shade));
            last = e;
        }
        // the events: lit once passed, faint while still to come
        let y = base + 0.5 * band;
        let dots: Vec<(f64, f64, Color)> = events[..shown]
            .iter()
            .map(|&e| {
                let a = if e > WINDOW {
                    0.0
                } else if e <= at {
                    0.95
                } else {
                    0.35
                };
                (e / rate, y, pal::WHITE.a(a))
            })
            .collect();
        dots_coloured(f, &p, DOT_EVENTS, &dots, 7.0);
        // now
        let inside = at <= WINDOW;
        let x = (at.min(WINDOW)) / rate;
        let (top, bottom) = (p.rect.0.y - 4.0, p.rect.1.y);
        let cx = p.px_x(x);
        plot::line_of(f, TRACK, Vec2::new(cx, top), Vec2::new(cx, bottom), 1.6, pal::WHITE.a(if inside { 0.95 } else { 0.0 }));
        let next = events.iter().find(|&&e| e > at).copied();
        let text = match next {
            Some(e) if inside => format!("now: the next event in {}", n3((e - at) / rate)),
            _ => format!("… and on: {} waits so far", num_count(self.waits_done())),
        };
        let place = if inside { Vec2::new(cx + 4.0, top - 2.0) } else { Vec2::new(p.rect.1.x, top - 2.0) };
        let align = if inside && cx < p.rect.1.x - 200.0 { Align2::LEFT_BOTTOM } else { Align2::RIGHT_BOTTOM };
        let place = if align == Align2::RIGHT_BOTTOM && inside { Vec2::new(cx - 4.0, top - 2.0) } else { place };
        f.text_px(place, text, lay.small, pal::TEXT, align);
        f.text_px(Vec2::new(p.rect.0.x - 8.0, p.rect.1.y + 6.0), "time", lay.small, pal::DIM, Align2::RIGHT_TOP);
    }
}

// ----- the second picture: no memory -------------------------------------------------------

/// How many waits the rows show (on a phone fewer).
const MEMORY_ROWS: usize = 12;
const MEMORY_BINS: usize = 40;

impl Waiting {
    fn draw_memory(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let v = self.view_set();
        let life = v.memory_life();
        let a = v.age;
        let u = ease(self.films[1].share());
        let mut moving = false;
        let s = &self.set;
        let head = if s.weibull {
            format!(r"Weibull waits ($k = {}$, $s = {}$), simulated. Those longer than $a = {}$, less $a$ (pink), pile up again; for the exponential they would land on the first curve.", n3(s.shape), n3(s.scale), n3(s.age))
        } else {
            format!(r"Exponential waits at rate $\lambda = {}$ (simulated). Those longer than $a = {}$, less $a$ (pink), pile up again: on the first curve.", n3(s.rate), n3(s.age))
        };
        self.head(f, lay, &head);
        // the range: the waits, and what is left of those beyond a
        let law_end = life.upper_quantile(0.005);
        let rest_end = life.upper_quantile(0.01 * life.survival(a));
        let goal_end = law_end.max(rest_end).min(40.0 * life.mean()).max(1e-6);
        // (held while a is dragged on the chart: a range that widened under the hand
        // would carry a further than the hand went; it follows once let go)
        if !self.holding || self.range.shown.is_empty() {
            moving |= self.range.follow(&[goal_end.ln() as f32], f.real_dt, false);
        }
        let x_end = (self.range.get(0) as f64).exp();
        let values: Vec<f64> = self.samples.gaps.iter().map(|&e| life.of_standard(e)).collect();
        // the rows: the first waits, their part beyond a sliding to 0
        let rows = if lay.narrow { 9 } else { MEMORY_ROWS };
        let strip = Plot::new(lay.strip, [0.0, x_end], [0.0, rows as f64]);
        if !lay.compact && !strip.tiny() {
            strip.backing(f, LEFT - 6.0, 30.0, 18.0, 6.0);
            self.axes[0][0].x(f, &strip, [0.0, x_end], "", lay.small);
            for (i, &t) in values.iter().take(rows).enumerate() {
                let y = rows as f64 - i as f64 - 0.5;
                // (what is shifted is the part up to a, so that a row passes smoothly from
                // still waiting to over as a is dragged past its end)
                let shift = u * t.min(a);
                let before = t.min(a);
                let fade = 1.0 - 0.65 * u;
                let lit = if t > a { 0.95 } else { 0.0 };
                strip.path(f, TRACK, [(0.0, y), (before, y)], 2.0, DATA.a((0.55 * fade) as f32));
                let ends = [(a - shift, y), ((t - shift).max(a - shift), y)];
                let (p0, p1) = (strip.at(ends[0].0.min(x_end), y), strip.at(ends[1].0.min(x_end), y));
                plot::line_of(f, TRACK, p0, p1, 2.4, ALARM.a(lit));
            }
            let ends: Vec<(f64, f64, Color)> = values.iter().take(rows).enumerate().map(|(i, &t)| (t - u * t.min(a), rows as f64 - i as f64 - 0.5, pal::WHITE.a(if t > a { 0.9 } else { 0.9 * (1.0 - u) as f32 }))).collect();
            dots_coloured(f, &strip, DOT_ENDS, &ends, 6.0);
            strip.vline(f, MARKS, a, 1.4, pal::WHITE.a(0.8), true);
            f.text_px(Vec2::new(strip.px_x(a) + 4.0, strip.rect.0.y - 3.0), format!("$a = {}$", n3(a)), lay.small, pal::WHITE, Align2::LEFT_BOTTOM);
            f.text_px(Vec2::new(strip.rect.0.x - 8.0, strip.rect.1.y + 6.0), "time", lay.small, pal::DIM, Align2::RIGHT_TOP);
        }
        // the piles
        let w = x_end / MEMORY_BINS as f64;
        let all = counts(values.iter().copied(), w, MEMORY_BINS);
        let rest = counts(values.iter().filter(|&&t| t > a).map(|&t| t - a), w, MEMORY_BINS);
        let n = values.len();
        let kept = values.iter().filter(|&&t| t > a).count();
        moving |= self.bars[0].follow(0, &densities(&all, n, w), f.real_dt);
        moving |= self.bars[1].follow(0, &densities(&rest, n, w), f.real_dt);
        let stretch = 1.0 + u * (n as f64 / kept.max(1) as f64 - 1.0);
        let peak = (0..=200).map(|i| x_end * i as f64 / 200.0).map(|t| life.density(t).min(1e9).max(life.further_density(a, t).min(1e9))).fold(0.0, f64::max);
        let top = 1.2 * peak.min(4.0 / life.mean()).max(0.5 / life.mean());
        if let Some(p) = Self::chart(lay, 0, [0.0, x_end], [0.0, top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, r"the waits longer than $a$, less $a$, piled up again", lay.text);
            self.axes[1][0].x(f, &p, [0.0, x_end], "wait $t$", lay.small);
            self.axes[1][1].y(f, &p, [0.0, top], "density", lay.small);
            p.bars(f, 0.0, w, &self.bars[0].heights(), 1.0, DATA.a(0.3));
            // (the pink bars narrower, so that the cyan ones show beside them)
            let pink: Vec<f64> = self.bars[1].heights().iter().map(|h| h * stretch).collect();
            let narrow = (0.22 * p.width() * (w / x_end) as f32).max(1.0);
            p.bars(f, (1.0 - u) * a, w, &pink, narrow, ALARM.a(0.7));
            p.density(f, CURVE_A, |t| life.density(t), None, 2.2, TRUTH, TRUTH);
            let res: Vec<(f64, f64)> = (0..=240).map(|i| x_end * i as f64 / 240.0).map(|t| (t, life.further_density(a, t))).collect();
            p.path_even(f, CURVE_B, res, 240, 1.8, ALARM.mix(pal::WHITE, 0.2).a(if self.set.weibull { 0.95 } else { 0.0 }));
            if let Some((x, _)) = p.handle(f, 1, a, 0.0, pal::WHITE) {
                self.set.age = x.max(0.0);
                self.dragging = true;
            }
            let t1 = 0.55 * x_end;
            let mut labels = vec![
                Label::new(p.at(t1, life.density(t1)) + Vec2::new(4.0, -6.0), Align2::LEFT_BOTTOM, format!("all {} waits", num_count(n)), TRUTH.mix(pal::WHITE, 0.2)).leader(p.at(t1, life.density(t1))),
                Label::new(p.rect.0 + Vec2::new(p.width() * 0.45, 22.0), Align2::LEFT_TOP, format!("the {} longer than $a$, less $a$", num_count(kept)), ALARM.mix(pal::WHITE, 0.25)),
            ];
            if self.set.weibull {
                let t2 = (0.3 * x_end).min(life.further_mean(a));
                labels.push(
                    Label::new(p.at(t2, life.further_density(a, t2)) + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, "where they land: not the first curve", ALARM.mix(pal::WHITE, 0.3))
                        .leader(p.at(t2, life.further_density(a, t2)))
                        .key("lands"),
                );
            } else {
                // (the same label, unseen: for the exponential they land on the first curve)
                let t2 = 0.3 * x_end;
                labels.push(Label::new(p.at(t2, life.further_density(a, t2)) + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, "where they land: not the first curve", Color::CLEAR).leader(p.at(t2, life.further_density(a, t2))).key("lands"));
            }
            moving |= self.labels[1].place(f, p.rect, lay.small, LEADERS, labels);
        }
        // the hazard, and the mean further wait
        let h_top = (2.4 / life.mean()).max(1.25 * life.hazard(a).min(1e6));
        if let Some(p) = Self::chart(lay, 1, [0.0, x_end], [0.0, h_top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, if lay.narrow { "hazard $h(t)$" } else { "hazard: the rate of the event, given none yet" }, lay.text);
            self.axes[2][0].x(f, &p, [0.0, x_end], "$t$", lay.small);
            self.axes[2][1].y(f, &p, [0.0, h_top], "", lay.small);
            let pts: Vec<(f64, f64)> = (0..=200).map(|i| x_end * i as f64 / 200.0).map(|t| (t, life.hazard(t))).collect();
            p.path_even(f, CURVE_C, pts, 200, 2.0, TRUTH);
            p.dots(f, DOT_MARKS, &[(a, life.hazard(a))], 9.0, pal::WHITE);
            let text = if self.set.weibull { format!("at $a$: {}", n3(life.hazard(a))) } else { format!(r"$\lambda = {}$ at every age", n3(life.hazard(a))) };
            let labels = vec![Label::new(p.at(a, life.hazard(a)) + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, text, TRUTH).or(p.at(a, life.hazard(a)) + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM).key("hazard at a")];
            moving |= self.labels[2].place(f, p.rect, lay.small, LEADERS, labels);
        }
        let ma = life.further_mean(a);
        let curve = further_curve(&mut self.kept[0], life, x_end);
        let m_top = 1.35 * curve.iter().map(|p| p.1).filter(|v| v.is_finite()).fold(life.mean(), f64::max);
        if let Some(p) = Self::chart(lay, 2, [0.0, x_end], [0.0, m_top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, if lay.narrow { "mean further wait" } else { r"mean further wait, having waited $a$" }, lay.text);
            self.axes[3][0].x(f, &p, [0.0, x_end], "$a$", lay.small);
            self.axes[3][1].y(f, &p, [0.0, m_top], "", lay.small);
            p.path_even(f, CURVE_D, curve, 200, 2.0, TRUTH);
            p.dots(f, DOT_MARKS, &[(a, ma)], 9.0, pal::WHITE);
            // (the sample's mean further wait steps as waits drop out: it glides)
            let measured = memory(&self.samples.gaps, life, a).further_mean;
            let goal = [(if measured.is_finite() { measured } else { ma } / life.mean()) as f32];
            moving |= self.marks.follow(&goal, f.real_dt, false);
            let shown = self.marks.get(0) as f64 * life.mean();
            dots_coloured(f, &p, DOT_DATA, &[(a, shown, ESTIMATE.a(if measured.is_finite() { 1.0 } else { 0.0 }))], 7.0);
            let labels = vec![
                Label::new(p.at(a, ma) + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, format!("{} more on average", n3(ma)), TRUTH).or(p.at(a, ma) + Vec2::new(-8.0, -8.0), Align2::RIGHT_BOTTOM).key("further"),
                Label::new(p.at(a, shown) + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, if measured.is_finite() { format!("these waits: {}", n3(measured)) } else { "no wait lasts so long".to_string() }, ESTIMATE)
                    .or(p.at(a, shown) + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP)
                    .key("measured"),
            ];
            moving |= self.labels[3].place(f, p.rect, lay.small, LEADERS, labels);
        }
        self.note(
            f,
            lay,
            r"How to read it. The rows are the first waits; the dashed line is the time already waited, $a$. The waits that end before $a$ drop out; what is left of the others (pink) slides back to start at 0 and is piled up on its own, scaled to the share it is. For the exponential it lands on the first curve: the further wait has the same law as a new one (under this model a part that has run a while is as good as new), and the hazard and the mean further wait are flat.",
        );
        moving
    }
}

// ----- the third picture: three clocks -----------------------------------------------------

const RACE_ROWS: usize = 10;
const RACE_BINS: usize = 25;

impl Waiting {
    fn draw_race(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let v = self.view_set();
        let rates = v.rates;
        let total: f64 = rates.iter().sum();
        let done = (self.films[2].at().floor() as usize).min(N_RACES);
        let mut moving = false;
        let s = &self.set;
        let true_total: f64 = s.rates.iter().sum();
        let head = format!(
            r"Three independent exponential clocks with rates $\lambda_1 = {}$, $\lambda_2 = {}$, $\lambda_3 = {}$ (simulated). In each race the first to ring is lit; its time piles up below.",
            n3(s.rates[0]),
            n3(s.rates[1]),
            n3(s.rates[2])
        );
        self.head(f, lay, &head);
        // the rows: one race each
        let slow = rates.iter().copied().fold(f64::INFINITY, f64::min);
        let x_end = (2.2 / slow).min(8.0 / total * 4.0);
        let rows = if lay.narrow { 7 } else { RACE_ROWS };
        let strip = Plot::new(lay.strip, [0.0, x_end], [0.0, rows as f64]);
        if !lay.compact && !strip.tiny() {
            strip.backing(f, LEFT - 6.0, 30.0, 18.0, 6.0);
            self.axes[0][0].x(f, &strip, [0.0, x_end], "", lay.small);
            // (the first to ring as a large dot, the others small: each dot is in both
            // batches, unseen in the one it is not in)
            let (mut small, mut large) = (Vec::with_capacity(3 * rows), Vec::with_capacity(3 * rows));
            // (race i runs while the film goes from place i to i + 1: its white line grows
            // to the first ring, and the rings show as it arrives)
            let at = self.films[2].at();
            for (i, r) in self.samples.races.iter().take(rows).enumerate() {
                let y = rows as f64 - i as f64 - 0.5;
                let run = (at - i as f64).clamp(0.0, 1.0);
                let a = run as f32;
                let (t, first) = race(r, rates);
                let (p0, p1) = (strip.at(0.0, y), strip.at(x_end, y));
                plot::line_of(f, TRACK, p0, p1, 1.0, pal::FAINT.a(0.5));
                let reach = strip.at((t[first] * run).min(x_end), y);
                plot::line_of(f, TRACK, p0, reach, 2.2, pal::WHITE.a(if run > 0.0 { 0.8 } else { 0.0 }));
                for k in 0..3 {
                    let (s, l) = if k == first { (0.0, a) } else { (0.7 * a, 0.0) };
                    small.push((t[k], y, CLOCKS[k].a(s)));
                    large.push((t[k], y, CLOCKS[k].a(l)));
                }
            }
            dots_coloured(f, &strip, DOT_EVENTS, &small, 6.0);
            dots_coloured(f, &strip, DOT_ENDS, &large, 11.0);
            f.text_px(Vec2::new(strip.rect.0.x - 8.0, strip.rect.1.y + 6.0), "time", lay.small, pal::DIM, Align2::RIGHT_TOP);
            if !lay.narrow {
                let names = format!("{} races so far of {}", num_count(done), num_count(N_RACES));
                f.text_px(Vec2::new(strip.rect.1.x, strip.rect.0.y - 3.0), names, lay.small, pal::DIM, Align2::RIGHT_BOTTOM);
            }
            let mut x = strip.rect.0.x;
            for k in 0..3 {
                let text = if lay.narrow { format!(r"$\lambda_{} = {}$", k + 1, n3(self.set.rates[k])) } else { format!(r"clock {}: $\lambda_{} = {}$", k + 1, k + 1, n3(self.set.rates[k])) };
                f.text_px(Vec2::new(x, strip.rect.0.y - 3.0), text.as_str(), lay.small, CLOCKS[k], Align2::LEFT_BOTTOM);
                x += f.text_size(&text, lay.small).x + 16.0;
            }
        }
        // the first ring
        let mean = 1.0 / total;
        let w = 5.0 * mean / RACE_BINS as f64;
        let firsts: Vec<f64> = self.samples.races[..done].iter().map(|r| {
            let (t, first) = race(r, rates);
            t[first]
        }).collect();
        let c = counts(firsts.iter().copied(), w, RACE_BINS);
        moving |= self.bars[0].follow(0, &densities(&c, done.max(FEW), w), f.real_dt);
        // the races' mean first time (in units of the mean) and the clocks' shares of
        // first places, gliding as races come in
        let stats = race_stats(&self.samples.races[..done], rates);
        let share = |k: usize| if done > 0 { stats.wins[k] as f64 / done as f64 } else { 0.0 };
        let marks: Vec<f32> = [if done > 0 { stats.first_mean * total } else { 1.0 }, share(0), share(1), share(2)].iter().map(|&v| v as f32).collect();
        moving |= self.marks.follow(&marks, f.real_dt, false);
        let mark = |i: usize| self.marks.get(i) as f64;
        let top = 1.15 * total;
        if let Some(p) = Self::chart(lay, 0, [0.0, 5.0 * mean], [0.0, top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, RIGHT - 8.0);
            p.title(f, r"the first ring: exponential with rate $\lambda_1 + \lambda_2 + \lambda_3$", lay.text);
            self.axes[1][0].x(f, &p, [0.0, 5.0 / true_total], "time of the first ring", lay.small);
            self.axes[1][1].y(f, &p, [0.0, 1.15 * true_total], "density", lay.small);
            if !p.histogram(f, 0.0, w, &self.bars[0].heights(), &c, DATA.a(0.42), lay.small - 1.0) && done > 0 {
                p.count_scale(f, COUNTS, 1.0 / (done.max(FEW) as f64 * w), lay.small);
            } else {
                p.count_scale(f, COUNTS, f64::NAN, lay.small);
            }
            for (k, kind) in [CURVE_B, CURVE_C, CURVE_D].into_iter().enumerate() {
                let one = Life::Exp { rate: rates[k] };
                let pts: Vec<(f64, f64)> = (0..=120).map(|i| 5.0 * mean * i as f64 / 120.0).map(|t| (t, one.density(t))).collect();
                p.path_even(f, kind, pts, 160, 1.3, CLOCKS[k].a(0.75));
            }
            let life = Life::Exp { rate: total };
            p.density(f, CURVE_A, |t| life.density(t), None, 2.4, TRUTH, TRUTH);
            p.vline(f, MARKS, mean, 1.4, TRUTH.a(0.9), true);
            dots_coloured(f, &p, DOT_DATA, &[(mark(0) * mean, 0.0, ESTIMATE.a(if done > 0 { 1.0 } else { 0.0 }))], 9.0);
            let t1 = 0.35 * mean;
            let labels = vec![
                Label::new(
                    p.at(t1, life.density(t1)) + Vec2::new(6.0, -4.0),
                    Align2::LEFT_BOTTOM,
                    format!(r"$\lambda_1 + \lambda_2 + \lambda_3 = {}$: mean $1/{} = {}$", n3(total), n3(total), n3(mean)),
                    TRUTH,
                )
                .leader(p.at(t1, life.density(t1))),
                Label::new(p.at(2.6 * mean, 0.5 * top), Align2::LEFT_CENTER, "each clock alone (thin)", pal::DIM),
            ];
            moving |= self.labels[1].place(f, p.rect, lay.small, LEADERS, labels);
        }
        // who rings first
        if let Some(p) = Self::chart(lay, 1, [0.4, 3.6], [0.0, 1.0]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, "which clock rings first", lay.text);
            self.axes[2][1].y(f, &p, [0.0, 1.0], "share of the races", lay.small);
            plot::line_of(f, AXES, Vec2::new(p.rect.0.x, p.rect.1.y), p.rect.1, 1.0, pal::DIM.a(0.8));
            let mut labels = Vec::new();
            for k in 0..3 {
                let (share, shown) = (share(k), mark(1 + k));
                let exact = rates[k] / total;
                let x = k as f64 + 1.0;
                p.bar(f, x - 0.3, x + 0.3, 0.0, shown, 0.0, CLOCKS[k].a(0.7));
                let (l, r) = (p.at(x - 0.38, exact), p.at(x + 0.38, exact));
                plot::line_of(f, TICKS, l, r, 2.2, TRUTH);
                f.text_px(Vec2::new(p.px_x(x), p.rect.1.y + 6.0), format!("clock {}", k + 1), lay.small, CLOCKS[k], Align2::CENTER_TOP);
                let text = if lay.narrow { format!("{} ({})", n3(share), n3(exact)) } else { format!("first in {}; its share of the rate {}", n3(share), n3(exact)) };
                labels.push(Label::new(p.at(x, exact.max(shown)) + Vec2::new(0.0, -6.0), Align2::CENTER_BOTTOM, text, CLOCKS[k].mix(pal::WHITE, 0.3)).key(("share", k)));
            }
            moving |= self.labels[2].place(f, p.rect, lay.small - 0.5, LEADERS, labels);
        }
        self.note(
            f,
            lay,
            r"How to read it. Each row is one race: three clocks started together, each ringing after its own exponential time. The white line runs to the first ring. That first time is exponential with the sum of the rates (green); each clock is first with chance $\lambda_i/(\lambda_1 + \lambda_2 + \lambda_3)$ (the green marks on the bars).",
        );
        moving
    }
}

// ----- the fourth picture: the bus stop ------------------------------------------------------

impl Waiting {
    fn draw_bus(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let v = self.view_set();
        let rate = v.rate;
        let mean = 1.0 / rate;
        let rho = self.regular_shown();
        let done = (self.films[3].at().floor() as usize).min(N_RIDERS);
        let mut moving = false;
        let s = &self.set;
        let head = if s.regular {
            format!(r"Buses like clockwork, one every {} minutes. Passengers come at random moments (simulated); each waits for the next bus.", n3(1.0 / s.rate))
        } else {
            format!(r"Buses as a stream of independent events, on average one every {} minutes; passengers at random moments (simulated), each waiting for the next bus.", n3(1.0 / s.rate))
        };
        self.head(f, lay, &head);
        self.bus.update(&self.samples, rho, done);
        let buses = bus_times(&self.samples.buses, rho);
        // the timeline
        let strip = Plot::new(lay.strip, [0.0, BUS_WINDOW * mean], [0.0, 1.0]);
        if !lay.compact && !strip.tiny() {
            strip.backing(f, LEFT - 6.0, 30.0, 18.0, 6.0);
            self.axes[0][0].x(f, &strip, [0.0, BUS_WINDOW / self.set.rate], "", lay.small);
            let count = self.samples.buses.partition_point(|&b| b <= BUS_WINDOW + 1.0).max(BUS_WINDOW as usize + 2);
            for k in 0..count.min(buses.len()) {
                let b = buses[k];
                if k + 1 < buses.len() && b < BUS_WINDOW {
                    let shade = if k % 2 == 0 { 0.16 } else { 0.08 };
                    strip.bar(f, b * mean, buses[k + 1].min(BUS_WINDOW) * mean, 0.55, 0.95, 0.0, pal::WHITE.a(shade));
                }
                let x = b.min(BUS_WINDOW + 0.5) * mean;
                let (p0, p1) = (strip.at(x.min(BUS_WINDOW * mean), 0.5), strip.at(x.min(BUS_WINDOW * mean), 1.0));
                plot::line_of(f, TICKS, p0, p1, 2.6, pal::WHITE.a(if b <= BUS_WINDOW { 0.9 } else { 0.0 }));
            }
            let riders = &self.samples.riders;
            let in_window = riders.partition_point(|&r| r <= BUS_WINDOW);
            let mut dots = Vec::with_capacity(in_window);
            for (j, &r) in riders[..in_window].iter().enumerate() {
                let a = if j < done { 1.0 } else { 0.0 };
                let wait = self.bus.rides.get(j).map_or(0.0, |r| r.0);
                // (spread up and down a little, so that passengers who come close together
                // can be told apart)
                let y = 0.1 + 0.3 * ((j * 7919) % 11) as f64 / 10.0;
                dots.push((r * mean, y, DATA.a(a)));
                let (p0, p1) = (strip.at(r * mean, y), strip.at((r + wait).min(BUS_WINDOW) * mean, 0.55));
                plot::line_of(f, TRACK, p0, p1, 1.0, DATA.a(0.5 * a));
            }
            dots_coloured(f, &strip, DOT_EVENTS, &dots, 6.0);
            f.text_px(Vec2::new(strip.rect.0.x - 8.0, strip.rect.1.y + 6.0), "minutes", lay.small, pal::DIM, Align2::RIGHT_TOP);
            let words = if lay.narrow { "buses (white); passengers (cyan) and their waits" } else { "buses (white), the gaps between them shaded; passengers (cyan), each with a line to the bus they take" };
            f.text_px(Vec2::new(strip.rect.0.x, strip.rect.0.y - 3.0), words, lay.small, pal::DIM, Align2::LEFT_BOTTOM);
        }
        // the wait
        let w = BIN * mean;
        let c = self.bus.waits.clone();
        moving |= self.bars[0].follow(0, &densities(&c, done.max(FEW), w), f.real_dt);
        let stats = BusStats { n: done, mean_wait: self.bus.mean_wait * mean, mean_landed: self.bus.mean_landed * mean, mean_gap: mean };
        // the passengers' means (in mean gaps), gliding as passengers come in
        let marks = [if done > 0 { self.bus.mean_wait as f32 } else { 1.0 }, if done > 0 { self.bus.mean_landed as f32 } else { 2.0 }];
        moving |= self.marks.follow(&marks, f.real_dt, false);
        let (wait_shown, landed_shown) = (self.marks.get(0) as f64 * mean, self.marks.get(1) as f64 * mean);
        let seen = if done > 0 { 1.0 } else { 0.0 };
        let exact_wait = (1.0 - rho) * mean + rho * 0.5 * mean;
        if let Some(p) = Self::chart(lay, 0, [0.0, 5.0 * mean], [0.0, 1.18 * rate]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, RIGHT - 8.0);
            p.title(f, "your wait for the next bus", lay.text);
            self.axes[1][0].x(f, &p, [0.0, 5.0 / self.set.rate], "minutes", lay.small);
            self.axes[1][1].y(f, &p, [0.0, 1.18 * self.set.rate], "density", lay.small);
            if !p.histogram(f, 0.0, w, &self.bars[0].heights(), &c, DATA.a(0.42), lay.small - 1.0) && done > 0 {
                p.count_scale(f, COUNTS, 1.0 / (done.max(FEW) as f64 * w), lay.small);
            } else {
                p.count_scale(f, COUNTS, f64::NAN, lay.small);
            }
            let life = Life::Exp { rate };
            p.density(f, CURVE_A, |t| life.density(t), None, 2.2, TRUTH.a((1.0 - rho) as f32), TRUTH);
            let flat = [(0.0, rate), (mean, rate), (mean, 0.0)];
            p.path_even(f, CURVE_B, flat, 160, 2.2, TRUTH.a(rho as f32));
            p.vline(f, MARKS, exact_wait, 1.4, TRUTH.a(0.9), true);
            dots_coloured(f, &p, DOT_DATA, &[(wait_shown, 0.0, ESTIMATE.a(seen))], 9.0);
            let labels = vec![
                Label::new(p.at(exact_wait, 0.75 * rate), Align2::LEFT_CENTER, format!("mean {} minutes", n3(exact_wait)), TRUTH).or(p.at(exact_wait, 0.75 * rate), Align2::RIGHT_CENTER).key("mean"),
                Label::new(p.at(wait_shown, 0.0) + Vec2::new(8.0, -10.0), Align2::LEFT_BOTTOM, format!("these passengers: {}", n3(stats.mean_wait)), ESTIMATE.a(seen))
                    .leader(p.at(wait_shown, 0.0))
                    .key("measured"),
            ];
            moving |= self.labels[1].place(f, p.rect, lay.small, LEADERS, labels);
        }
        // the gap landed in
        let c2 = self.bus.gaps.clone();
        moving |= self.bars[1].follow(0, &densities(&c2, done.max(FEW), w), f.real_dt);
        let exact_landed = (1.0 - rho) * 2.0 * mean + rho * mean;
        if let Some(p) = Self::chart(lay, 1, [0.0, 6.0 * mean], [0.0, 0.62 * rate]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, RIGHT - 8.0);
            p.title(f, "the gap between buses you land in", lay.text);
            self.axes[2][0].x(f, &p, [0.0, 6.0 / self.set.rate], "minutes", lay.small);
            self.axes[2][1].y(f, &p, [0.0, 0.62 * self.set.rate], "density", lay.small);
            if !p.histogram(f, 0.0, w, &self.bars[1].heights(), &c2, DATA.a(0.42), lay.small - 1.0) && done > 0 {
                p.count_scale(f, COUNTS_B, 1.0 / (done.max(FEW) as f64 * w), lay.small);
            } else {
                p.count_scale(f, COUNTS_B, f64::NAN, lay.small);
            }
            let biased = |t: f64| rate * rate * t * (-rate * t).exp();
            let fade = (1.0 - rho) as f32;
            p.density(f, CURVE_C, biased, None, 2.2, TRUTH.a(fade), TRUTH);
            let all: Vec<(f64, f64)> = (0..=160).map(|i| 6.0 * mean * i as f64 / 160.0).map(|t| (t, rate * (-rate * t).exp())).collect();
            p.path_even(f, CURVE_D, all, 200, 1.6, OTHER.a(0.9 * fade));
            p.vline(f, MARKS, exact_landed, 1.4, TRUTH.a(0.9), true);
            dots_coloured(f, &p, DOT_MARKS, &[(landed_shown, 0.0, ESTIMATE.a(seen))], 9.0);
            let t1 = 3.2 * mean;
            let labels = vec![
                Label::new(p.at(exact_landed, 0.85 * 0.62 * rate), Align2::LEFT_CENTER, format!("mean {} minutes", n3(exact_landed)), TRUTH).or(p.at(exact_landed, 0.85 * 0.62 * rate), Align2::RIGHT_CENTER).key("mean"),
                Label::new(p.at(t1, biased(t1)) + Vec2::new(6.0, -4.0), Align2::LEFT_BOTTOM, r"$\lambda^2 t e^{-\lambda t}$: long gaps caught more often", TRUTH.a(fade)).leader(p.at(t1, biased(t1))).key("biased"),
                Label::new(p.at(0.5 * mean, rate * (-0.5f64).exp()) + Vec2::new(8.0, 0.0), Align2::LEFT_TOP, format!("all gaps: mean {}", n3(mean)), OTHER.a(fade)).key("all"),
            ];
            moving |= self.labels[2].place(f, p.rect, lay.small, LEADERS, labels);
        }
        self.note(
            f,
            lay,
            r"How to read it. The timeline shows the first buses and the passengers who came meanwhile: more of them land in the long gaps, because those cover more of the time. So the gap a passenger lands in is longer than a typical gap, and with exponential gaps what is left of it after a random moment is a whole exponential wait.",
        );
        moving
    }
}

// ----- the fifth picture: ageing --------------------------------------------------------------

const AGE_BINS: usize = 36;

impl Waiting {
    fn draw_ageing(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let v = self.view_set();
        let (k, sc) = (v.shape, v.scale);
        let life = v.ageing_life();
        let flat = Life::Exp { rate: 1.0 / sc };
        let a = v.age.min(3.0 * sc);
        let x_end = 3.0 * sc;
        let mut moving = false;
        let s = &self.set;
        let mean = s.ageing_life().mean();
        let head = format!(
            r"Weibull lifetimes, shape $k = {}$ and scale $s = {}$: $P(T > t) = \exp(-(t/s)^k)$, mean $s\,\Gamma(1 + 1/k) = {}$ (simulated). Orange: the exponential, $k = 1$, with the same scale.",
            n3(s.shape),
            n3(s.scale),
            n3(mean)
        );
        self.head(f, lay, &head);
        // the lifetimes
        let values: Vec<f64> = self.samples.gaps.iter().map(|&e| life.of_standard(e)).collect();
        let w = x_end / AGE_BINS as f64;
        let c = counts(values.iter().copied(), w, AGE_BINS);
        moving |= self.bars[0].follow(0, &densities(&c, values.len(), w), f.real_dt);
        // (the highest the density comes from a little way in: it runs to infinity at 0
        // for k < 1; taken over the same points for every k, so that the chart's height
        // changes smoothly with k)
        let mode_height = (0..=60).map(|i| life.density(sc * (0.08 + 2.92 * i as f64 / 60.0))).fold(0.0, f64::max);
        // (the charts' heights glide: the highest point of a curve passes from one end
        // to the other as k passes 1, and the height would turn there with a kink)
        let ma = life.further_mean(a);
        let curve = further_curve(&mut self.kept[1], life, x_end);
        let most = curve.iter().map(|p| p.1).filter(|v| v.is_finite()).fold(sc, f64::max);
        let goal = [(1.2 * mode_height.max(1.0 / sc).min(6.0 / sc) * sc) as f32, (1.25 * most / sc) as f32];
        moving |= self.marks.follow(&goal, f.real_dt, false);
        let (top, m_top) = (self.marks.get(0) as f64 / sc, self.marks.get(1) as f64 * sc);
        let off = 1.0 - Law::cdf(&life.law(), x_end);
        if let Some(p) = Self::chart(lay, 0, [0.0, x_end], [0.0, top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, if lay.narrow { "lifetimes" } else { "lifetimes and their density" }, lay.text);
            self.axes[1][0].x(f, &p, [0.0, x_end], "lifetime $t$", lay.small);
            self.axes[1][1].y(f, &p, [0.0, top], "density", lay.small);
            p.bars(f, 0.0, w, &self.bars[0].heights(), 1.0, DATA.a(0.42));
            let pts: Vec<(f64, f64)> = (0..=200).map(|i| x_end * i as f64 / 200.0).map(|t| (t, flat.density(t))).collect();
            p.path_even(f, CURVE_B, pts, 200, 1.6, OTHER.a(0.9));
            // (likewise the density, infinite at 0 for k < 1)
            let from = 0.004 * x_end;
            p.density(f, CURVE_A, |t| life.density(t.max(from)), None, 2.2, TRUTH, TRUTH);
            let m = life.mean();
            p.vline(f, MARKS, m, 1.4, TRUTH.a(0.85), true);
            let labels = vec![
                Label::new(p.at(m, 0.88 * top), Align2::LEFT_CENTER, format!("mean {}", n3(m)), TRUTH).or(p.at(m, 0.88 * top), Align2::RIGHT_CENTER).key("mean"),
                Label::new(
                    p.rect.1 + Vec2::new(-4.0, -6.0),
                    Align2::RIGHT_BOTTOM,
                    if off >= 0.0005 { format!("beyond the chart: {} %", num(100.0 * off, 1)) } else { "next to none beyond the chart".to_string() },
                    pal::DIM,
                )
                .key("beyond"),
            ];
            moving |= self.labels[1].place(f, p.rect, lay.small, LEADERS, labels);
        }
        // the hazard
        let h_top = 4.0 / sc;
        if let Some(p) = Self::chart(lay, 1, [0.0, x_end], [0.0, h_top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, if lay.narrow { "hazard" } else { r"hazard $h(t) = (k/s)(t/s)^{k-1}$" }, lay.text);
            self.axes[2][0].x(f, &p, [0.0, x_end], "age $t$", lay.small);
            self.axes[2][1].y(f, &p, [0.0, h_top], "", lay.small);
            p.path_even(f, CURVE_C, [(0.0, 1.0 / sc), (x_end, 1.0 / sc)], 120, 1.6, OTHER.a(0.9));
            // (from a little way in: at 0 the hazard is 0, 1/s or infinite as k is above,
            // at or below 1, and the line would jump as k passes 1)
            let pts: Vec<(f64, f64)> = (0..=240).map(|i| x_end * (0.004 + 0.996 * i as f64 / 240.0)).map(|t| (t, life.hazard(t).min(1e6))).collect();
            p.path_even(f, CURVE_D, pts, 240, 2.2, TRUTH);
            p.dots(f, DOT_MARKS, &[(a, life.hazard(a))], 9.0, pal::WHITE);
            let words = if k > 1.0 + 1e-6 {
                "rising: wear"
            } else if k < 1.0 - 1e-6 {
                "falling: the weak fail early"
            } else {
                "flat: the exponential"
            };
            let t1 = 2.2 * sc;
            let labels = vec![Label::new(p.at(t1, life.hazard(t1).min(h_top)) + Vec2::new(0.0, -8.0), Align2::RIGHT_BOTTOM, words, TRUTH).or(p.at(t1, life.hazard(t1).min(h_top)) + Vec2::new(0.0, 8.0), Align2::RIGHT_TOP).key("hazard")];
            moving |= self.labels[2].place(f, p.rect, lay.small, LEADERS, labels);
        }
        // the survival
        if let Some(p) = Self::chart(lay, 2, [0.0, x_end], [0.0, 1.06]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, if lay.narrow { "survival" } else { r"survival $P(T > t) = \exp(-(t/s)^k)$" }, lay.text);
            self.axes[3][0].x(f, &p, [0.0, x_end], "$t$", lay.small);
            self.axes[3][1].y(f, &p, [0.0, 1.06], "share still going", lay.small);
            let pts: Vec<(f64, f64)> = (0..=200).map(|i| x_end * i as f64 / 200.0).map(|t| (t, flat.survival(t))).collect();
            p.path_even(f, CURVE_A, pts, 200, 1.6, OTHER.a(0.9));
            let pts: Vec<(f64, f64)> = (0..=240).map(|i| x_end * i as f64 / 240.0).map(|t| (t, life.survival(t))).collect();
            p.path_even(f, CURVE_B, pts, 240, 2.2, TRUTH);
            let e1 = (-1.0f64).exp();
            p.dots(f, DOT_DATA, &[(sc, e1)], 8.0, pal::WHITE.a(0.8));
            p.dots(f, DOT_MARKS, &[(a, life.survival(a))], 9.0, pal::WHITE);
            let labels = vec![Label::new(p.at(sc, e1) + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, r"every $k$: $e^{-1} = 0.37$ at $t = s$", pal::DIM.mix(pal::WHITE, 0.3)).leader(p.at(sc, e1)).key("cross")];
            moving |= self.labels[3].place(f, p.rect, lay.small, LEADERS, labels);
        }
        // the mean further life

        if let Some(p) = Self::chart(lay, 3, [0.0, x_end], [0.0, m_top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, if lay.narrow { "further life at age $a$" } else { r"mean further life at age $a$" }, lay.text);
            self.axes[4][0].x(f, &p, [0.0, x_end], "age $a$", lay.small);
            self.axes[4][1].y(f, &p, [0.0, m_top], "", lay.small);
            p.path_even(f, TRACK, curve, 200, 2.2, TRUTH);
            plot::dashed_of(f, CURVE_D, p.at(0.0, sc), p.at(x_end, sc), 1.6, OTHER.a(0.9));
            p.dots(f, DOT_EVENTS, &[(a, ma)], 9.0, pal::WHITE);
            if let Some((x, _)) = p.handle(f, 2, a, 0.0, pal::WHITE) {
                self.set.age = x.max(0.0);
                self.films[4].pause();
                self.dragging = true;
            }
            let labels = vec![
                Label::new(p.at(a, ma) + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, format!("at age {}: {} more", n3(a), n3(ma)), TRUTH).or(p.at(a, ma) + Vec2::new(-8.0, -8.0), Align2::RIGHT_BOTTOM).key("further"),
                Label::new(p.at(0.0, life.further_mean(0.0)) + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, format!("new: {}", n3(life.further_mean(0.0))), TRUTH.mix(pal::WHITE, 0.3)).key("new"),
            ];
            moving |= self.labels[4].place(f, p.rect, lay.small, LEADERS, labels);
        }
        self.note(
            f,
            lay,
            r"How to read it. Green is the Weibull with the shape $k$ chosen, orange the exponential with the same scale. The white dots are at the age $a$ (drag it on the last chart's axis). Where the hazard rises, a part that has lasted has less life left than a new one; where it falls, more.",
        );
        moving
    }
}

// ----- the sixth picture: watching stops -------------------------------------------------------

const CENSOR_ROWS: usize = 24;
const ESTIMATE_POINTS: usize = 240;

impl Waiting {
    fn draw_censor(&mut self, f: &mut Frame, lay: &Layout) -> bool {
        let v = self.view_set();
        let rate = v.rate;
        let mean = 1.0 / rate;
        let c = v.stop;
        let watch = c * ease(self.films[5].share());
        let x_end = 4.0 * mean;
        let mut moving = false;
        let s = &self.set;
        let e = self.censored();
        let head = format!(
            r"{} parts with lifetimes at rate $\lambda = {}$ (simulated), put on test at time 0 and watched until $c = {}$: {} have failed, {} are still running. The first {} are shown.",
            num_count(N_PARTS),
            n3(s.rate),
            n3(s.stop),
            num_count(e.finished),
            num_count(e.n - e.finished),
            if lay.narrow { 16 } else { CENSOR_ROWS }
        );
        self.head(f, lay, &head);
        let rows = if lay.narrow { 16 } else { CENSOR_ROWS };
        let strip = Plot::new(lay.strip, [0.0, x_end], [0.0, rows as f64]);
        if !lay.compact && !strip.tiny() {
            strip.backing(f, LEFT - 6.0, 30.0, 18.0, 6.0);
            self.axes[0][0].x(f, &strip, [0.0, 4.0 / self.set.rate], "", lay.small);
            let mut ends = Vec::with_capacity(rows);
            let mut open = Vec::with_capacity(rows);
            for (i, &life) in self.samples.parts.iter().take(rows).enumerate() {
                let t = life * mean;
                let y = rows as f64 - i as f64 - 0.5;
                let failed = t <= watch;
                let seen_to = t.min(watch);
                let colour = if failed { DATA } else { ALARM };
                plot::line_of(f, TRACK, strip.at(0.0, y), strip.at(seen_to.min(x_end), y), 2.0, colour.a(0.8));
                plot::dashed_of(f, MARKS, strip.at(watch.min(x_end), y), strip.at(t.min(x_end), y), 1.0, pal::FAINT.a(if failed { 0.0 } else { 0.7 }));
                ends.push((t, y, DATA.a(if failed { 1.0 } else { 0.0 })));
                open.push((t.min(watch), y, ALARM.a(if failed { 0.0 } else { 1.0 })));
            }
            dots_coloured(f, &strip, DOT_EVENTS, &ends, 7.0);
            dots_coloured(f, &strip, DOT_ENDS, &open, 7.0);
            strip.vline(f, CURVES, watch, 1.6, pal::WHITE.a(0.9), false);
            if let Some((x, _)) = strip.handle(f, 3, c, 0.0, pal::WHITE) {
                self.set.stop = x.max(0.01 * mean);
                self.dragging = true;
            }
            // (the words slide from the line's right to its left as it nears the end)
            let text = format!("watching until ${}$", n3(watch));
            let (x, left, right) = (strip.px_x(watch), strip.rect.0.x, strip.rect.1.x);
            let share = ((x - left) / (right - left).max(1.0)).clamp(0.0, 1.0);
            let width = f.text_size(&text, lay.small).x + 8.0;
            f.text_px(Vec2::new(x + 4.0 - share * width, strip.rect.0.y - 3.0), text, lay.small, pal::WHITE, Align2::LEFT_BOTTOM);
            f.text_px(Vec2::new(strip.rect.0.x - 8.0, strip.rect.1.y + 6.0), "time", lay.small, pal::DIM, Align2::RIGHT_TOP);
        }
        // the estimates against when watching stops
        let (sorted, sums) = (&self.parts_sorted.0, &self.parts_sorted.1);
        let at = |c: f64| {
            let e = censored_sorted(sorted, sums, c * rate);
            [e.dropped * rate, e.as_done * rate, e.right * rate]
        };
        let top = 3.2 * rate;
        if let Some(p) = Self::chart(lay, 0, [0.0, x_end], [0.0, top]) {
            p.backing(f, LEFT - 6.0, BELOW - 4.0, ABOVE - 6.0, 10.0);
            p.title(f, r"the rate estimated if watching stops at $c$", lay.text);
            self.axes[1][0].x(f, &p, [0.0, 4.0 / self.set.rate], "when watching stops, $c$", lay.small);
            self.axes[1][1].y(f, &p, [0.0, 3.2 * self.set.rate], "estimate of the rate", lay.small);
            p.hline(f, MARKS, rate, 1.4, TRUTH, true);
            let grid: Vec<f64> = (1..=ESTIMATE_POINTS).map(|i| x_end * i as f64 / ESTIMATE_POINTS as f64).collect();
            let curves: Vec<[f64; 3]> = grid.iter().map(|&c| at(c)).collect();
            let colours = [ALARM, OTHER, ESTIMATE];
            for (k, kind) in [CURVE_A, CURVE_B, CURVE_C].into_iter().enumerate() {
                let pts: Vec<(f64, f64)> = grid.iter().zip(&curves).map(|(&c, e)| (c, e[k])).collect();
                p.path_even(f, kind, pts, 260, if k == 2 { 2.4 } else { 1.8 }, colours[k]);
            }
            let now = at(watch.max(1e-9));
            // (the marks glide along the curves, which step at each failure; in units
            // of the rate, kept to just above the chart)
            let goal: Vec<f32> = now.iter().map(|&e| if e.is_finite() { (e / rate).min(3.4) as f32 } else { 3.4 }).collect();
            moving |= self.marks.follow(&goal, f.real_dt, false);
            let marks: Vec<(f64, f64, Color)> = (0..3).map(|k| (watch, self.marks.get(k) as f64 * rate, pal::WHITE.a(if now[k].is_finite() { 1.0 } else { 0.0 }))).collect();
            dots_coloured(f, &p, DOT_MARKS, &marks, 9.0);
            let words = [
                format!("leaving the running ones out: {}", n3(now[0])),
                format!("counting them as failed at $c$: {}", n3(now[1])),
                format!("failures over time watched: {}", n3(now[2])),
            ];
            let mut labels = Vec::new();
            for k in [2usize, 0, 1] {
                let y = (self.marks.get(k) as f64 * rate).min(top);
                labels.push(
                    Label::new(p.at(watch, y) + Vec2::new(10.0, -4.0), Align2::LEFT_BOTTOM, words[k].clone(), colours[k].mix(pal::WHITE, 0.15))
                        .or(p.at(watch, y) + Vec2::new(-10.0, -4.0), Align2::RIGHT_BOTTOM)
                        .key(("estimate", k)),
                );
            }
            labels.push(Label::new(p.at(x_end, rate) + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, format!(r"the true rate $\lambda = {}$", n3(rate)), TRUTH).key("truth"));
            moving |= self.labels[1].place(f, p.rect, lay.small, LEADERS, labels);
        }
        self.note(
            f,
            lay,
            r"How to read it. Each row is a part: cyan to the moment it failed, pink while it is still running when watching stops (what happens after is not seen; faintly, what would have). The estimates are worked out from all the parts as if watching had stopped at each $c$ along the axis.",
        );
        moving
    }
}

// ----- the panel's key and numbers -----------------------------------------------------------

impl Waiting {
    fn key(&self, ui: &mut egui::Ui) {
        let entries: Vec<(Color, &str)> = match self.set.lens {
            Lens::Waits => vec![
                (DATA, "cyan: the simulated stream: its gaps on the timeline, the waits' histogram, the sample's survival and hazard"),
                (TRUTH, r"green: the exponential law: density, survival $e^{-\lambda t}$, hazard $\lambda$; shaded, the half of the waits shorter than the half-life"),
                (ESTIMATE, "yellow: the present wait, from now to the next event; on the axis, the sample's mean"),
            ],
            Lens::Memory => vec![
                (DATA, "cyan: all the waits"),
                (ALARM, r"pink: the waits longer than $a$, with $a$ taken off: their own histogram, scaled to the share they are"),
                (TRUTH, "green: the law's density, hazard and mean further wait"),
                (ESTIMATE, "yellow: the mean further wait of the pink waits"),
            ],
            Lens::Race => vec![
                (CLOCKS[0], "blue, orange, purple: the three clocks"),
                (DATA, "cyan: the time of the first ring in each race"),
                (TRUTH, "green: the exponential with the sum of the rates; on the bars, each clock's share of the sum"),
                (ESTIMATE, "yellow: the races' mean first time"),
            ],
            Lens::Bus => vec![
                (pal::WHITE, "white: the buses"),
                (DATA, "cyan: the passengers, their waits and the gaps they land in"),
                (TRUTH, r"green: the exact laws: the wait $\lambda e^{-\lambda t}$, the gap landed in $\lambda^2 t e^{-\lambda t}$"),
                (OTHER, "orange: the law of all gaps, for comparison"),
                (ESTIMATE, "yellow: the passengers' means"),
            ],
            Lens::Ageing => vec![
                (DATA, "cyan: simulated Weibull lifetimes"),
                (TRUTH, "green: the Weibull with the shape chosen"),
                (OTHER, "orange: the exponential with the same scale"),
            ],
            Lens::Censor => vec![
                (DATA, "cyan: parts that failed while watched"),
                (ALARM, "pink: parts still running when watching stops; the estimate that leaves them out"),
                (OTHER, "orange: the estimate that counts them as failed at $c$"),
                (ESTIMATE, "yellow: failures seen over the total time watched"),
                (TRUTH, r"green: the true rate $\lambda$"),
            ],
        };
        ui::key(ui, &entries);
    }

    fn numbers(&self, ui: &mut egui::Ui) {
        let s = &self.set;
        match s.lens {
            Lens::Waits => {
                let life = Life::Exp { rate: s.rate };
                ui::readout(ui, r"mean $1/\lambda$", n3(life.mean()));
                ui::readout(ui, r"standard deviation $1/\lambda$", n3(1.0 / s.rate));
                ui::readout(ui, r"half-life $\ln 2/\lambda$", n3(life.median()));
                ui::readout(ui, r"most likely wait", "0");
                ui::readout(ui, "entropy (nats)", n3(Law::entropy(&life.law()).unwrap_or(f64::NAN)));
                let done = self.waits_done();
                if done > 0 {
                    let w = self.wait_stats(done);
                    ui::readout(ui, "waits so far", num_count(done));
                    ui::readout(ui, "  their mean", n3(w.mean));
                    ui::readout(ui, "  their standard deviation", n3(w.sd));
                    ui::readout(ui, "  shorter than the half-life", format!("{} %", num_short(100.0 * w.below_half, 3)));
                    ui::readout(ui, "  shorter than the mean", format!("{} %", num_short(100.0 * w.below_mean, 3)));
                }
            }
            Lens::Memory => {
                let life = s.memory_life();
                let m = self.memory();
                ui::readout(ui, r"share longer than $a$, $S(a)$", n3(life.survival(s.age)));
                ui::readout(ui, "  in the sample", format!("{} of {}", num_count(m.kept), num_count(m.n)));
                ui::readout(ui, "mean wait, new", n3(life.mean()));
                ui::readout(ui, r"mean further wait at $a$", n3(life.further_mean(s.age)));
                ui::readout(ui, "  in the sample", if m.kept > 0 { n3(m.further_mean) } else { "none left".to_string() });
                ui::readout(ui, r"hazard at $a$", n3(life.hazard(s.age)));
            }
            Lens::Race => {
                let total: f64 = s.rates.iter().sum();
                let done = (self.films[2].at().floor() as usize).min(N_RACES);
                let r = self.race_stats(done);
                ui::readout(ui, r"sum of the rates", n3(total));
                ui::readout(ui, r"mean first ring $1/\sum \lambda_i$", n3(1.0 / total));
                if done > 0 {
                    ui::readout(ui, "races so far", num_count(done));
                    ui::readout(ui, "  their mean first ring", n3(r.first_mean));
                }
                for k in 0..3 {
                    let share = if done > 0 { format!("{} (exact {})", n3(r.wins[k] as f64 / done as f64), n3(s.rates[k] / total)) } else { n3(s.rates[k] / total) };
                    ui::readout_colored(ui, &format!("clock {} first", k + 1), share, CLOCKS[k]);
                }
            }
            Lens::Bus => {
                let b = self.bus_stats(s.regular);
                let gap = 1.0 / s.rate;
                ui::readout(ui, "mean gap between buses", format!("{} min (these: {})", n3(gap), n3(b.mean_gap)));
                ui::readout(ui, "mean wait", format!("{} min (exact {})", n3(b.mean_wait), n3(if s.regular { gap / 2.0 } else { gap })));
                ui::readout(ui, "mean gap landed in", format!("{} min (exact {})", n3(b.mean_landed), n3(if s.regular { gap } else { 2.0 * gap })));
                ui::readout(ui, "passengers", num_count(b.n));
            }
            Lens::Ageing => {
                let life = s.ageing_life();
                let same_mean = Life::Exp { rate: 1.0 / life.mean() };
                ui::readout(ui, r"mean $s\,\Gamma(1 + 1/k)$", n3(life.mean()));
                ui::readout(ui, "median", n3(life.median()));
                ui::readout(ui, r"mean further life at $a$", n3(life.further_mean(s.age)));
                ui::readout(ui, r"hazard at $a$", n3(life.hazard(s.age)));
                ui::readout(ui, "entropy (nats)", n3(Law::entropy(&life.law()).unwrap_or(f64::NAN)));
                ui::readout(ui, "  the exponential's, same mean", n3(Law::entropy(&same_mean.law()).unwrap_or(f64::NAN)));
            }
            Lens::Censor => {
                let e = self.censored();
                let (dropped, as_done) = censored_limits(s.rate, s.stop);
                ui::readout(ui, r"true rate $\lambda$", n3(s.rate));
                ui::readout(ui, "failed while watched", format!("{} of {}", num_count(e.finished), num_count(e.n)));
                ui::readout_colored(ui, "leaving the running out", format!("{} (many parts: {})", n3(e.dropped), n3(dropped)), ALARM);
                ui::readout_colored(ui, r"running counted as failed at $c$", format!("{} (many parts: {})", n3(e.as_done), n3(as_done)), OTHER);
                ui::readout_colored(ui, "failures over time watched", n3(e.right), ESTIMATE);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::LN_2;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// An experiment as its button sets it up, with its film run to the end.
    fn run(k: usize) -> Waiting {
        let mut s = Waiting::create();
        s.set_up(k);
        s.finish();
        s
    }

    fn says(k: usize, what: &str) {
        assert!(TRIALS[k].caption.contains(what), "experiment {k} should say \"{what}\": {}", TRIALS[k].caption);
    }

    /// The exponential: its density has area 1; mean and standard deviation 1/λ; half-life
    /// ln 2/λ; the share below the mean 1 − 1/e; the hazard λ everywhere; λT the same law
    /// for every rate; the library's numbers against quadrature.
    #[test]
    fn the_exponential_is_what_the_panel_says() {
        for rate in [0.05, 0.5, 2.0, 10.0] {
            let life = Life::Exp { rate };
            let law = life.law();
            assert!(close(laws::integrate(|t| life.density(t), 0.0, f64::INFINITY), 1.0, 1e-10));
            let mean = laws::integrate(|t| t * life.density(t), 0.0, f64::INFINITY);
            let var = laws::integrate(|t| (t - mean).powi(2) * life.density(t), 0.0, f64::INFINITY);
            assert!(close(mean * rate, 1.0, 1e-9) && close(var.sqrt() * rate, 1.0, 1e-9), "{rate}: {mean} {var}");
            assert!(close(life.mean() * rate, 1.0, 1e-12) && close(life.median() * rate, LN_2, 1e-12));
            assert!(close(Law::cdf(&law, life.mean()), 1.0 - (-1.0f64).exp(), 1e-12));
            assert!(close(Law::cdf(&law, life.median()), 0.5, 1e-12));
            assert_eq!(Law::mode(&law), Some(0.0));
            for t in [0.0, 0.3, 1.0, 7.0, 40.0] {
                let t = t / rate;
                assert!(close(life.survival(t), (-rate * t).exp(), 1e-15));
                assert!(close(Law::hazard(&law, t) / rate, 1.0, 1e-10) && life.hazard(t) == rate);
                // λT is the exponential of rate 1, whatever λ
                assert!(close(life.survival(t), Life::Exp { rate: 1.0 }.survival(rate * t), 1e-15));
            }
            // the entropy, 1 − ln λ
            let h = Law::entropy(&law).unwrap_or(f64::NAN);
            assert!(close(h, 1.0 - rate.ln(), 1e-12) && close(h, laws::entropy_by_quadrature(&law), 1e-9));
        }
        assert!(close(LN_2 / 0.5, 1.386_294, 1e-6));
    }

    /// No memory: P(T > a + t | T > a) = P(T > t) for the exponential at every a and t;
    /// for a Weibull with k ≠ 1 it fails, and the further wait is shorter (k > 1) or
    /// longer (k < 1). The mean further wait against quadrature, and its monotony.
    #[test]
    fn only_the_exponential_forgets() {
        let exp = Life::Exp { rate: 0.5 };
        for a in [0.0, 0.5, 2.0, 9.0] {
            for t in [0.1, 1.0, 4.0] {
                assert!(close(exp.survival(a + t) / exp.survival(a), exp.survival(t), 1e-14));
                assert!(close(exp.further_density(a, t), exp.density(t), 1e-14));
            }
            assert_eq!(exp.further_mean(a), 2.0);
        }
        for (shape, scale) in [(3.0, 2.0), (0.5, 2.0), (1.5, 0.7), (0.8, 3.0), (5.0, 1.0), (0.4, 1.0)] {
            let w = Life::Weib { shape, scale };
            // the closed form against the integral of the survival
            for a in [0.0, 0.3, 1.0, 2.0, 3.0] {
                let a = a * scale;
                // ∫ S(a + u)/S(a) du, the ratio taken in the exponent (S(a) may be 1e-106),
                // over the scale of the further wait
                let x = (a / scale).powf(shape);
                let rest = |u: f64| (x - ((a + u) / scale).powf(shape)).exp();
                let integral = laws::quadrature(rest, 0.0, f64::INFINITY, 1e-13, 1.0 / w.hazard(a).max(1.0 / scale)).value;
                assert!(close(w.further_mean(a) / integral, 1.0, 1e-8), "k {shape} s {scale} a {a}: {} against {integral}", w.further_mean(a));
            }
            assert!(close(w.further_mean(0.0) / w.mean(), 1.0, 1e-10));
            // far out, the asymptotic form joins the exact one
            let x = 590.0f64;
            let a = scale * x.powf(1.0 / shape);
            let (near, far) = (w.further_mean(a * 0.999_999), Life::Weib { shape, scale }.further_mean(scale * 700f64.powf(1.0 / shape)));
            assert!(near.is_finite() && near > 0.0 && far.is_finite() && far > 0.0);
            let b = 1.0 / shape;
            let asymptotic = scale / shape * x.powf(b - 1.0) * (1.0 + (b - 1.0) / x);
            assert!(close(w.further_mean(a) / asymptotic, 1.0, 1e-4), "k {shape}: {} against {asymptotic}", w.further_mean(a));
            // no memory fails, in the direction of the hazard
            let (a, t) = (scale, 0.5 * scale);
            let further = w.survival(a + t) / w.survival(a);
            if shape > 1.0 {
                assert!(further < w.survival(t) - 0.01 && w.further_mean(a) < w.mean());
                let ms: Vec<f64> = (0..20).map(|i| w.further_mean(0.2 * i as f64 * scale)).collect();
                assert!(ms.windows(2).all(|p| p[1] < p[0]), "k {shape}: {ms:?}");
            } else {
                assert!(further > w.survival(t) + 0.01 && w.further_mean(a) > w.mean());
                let ms: Vec<f64> = (0..20).map(|i| w.further_mean(0.2 * i as f64 * scale)).collect();
                assert!(ms.windows(2).all(|p| p[1] > p[0]), "k {shape}: {ms:?}");
            }
            // the hazard in closed form is f/S
            for t in [0.2, 1.0, 2.5] {
                let t = t * scale;
                assert!(close(w.hazard(t) / Law::hazard(&w.law(), t), 1.0, 1e-9));
            }
        }
        // the Weibull is the exponential at k = 1, with rate 1/s
        let one = Life::Weib { shape: 1.0, scale: 2.0 };
        for t in [0.0, 0.7, 3.0] {
            assert!(close(one.survival(t), exp.survival(t), 1e-15) && close(one.density(t), exp.density(t), 1e-15));
        }
        assert!(close(one.further_mean(1.3), 2.0, 1e-12) && one.hazard(0.0) == 0.5);
    }

    /// The Weibull's convention and numbers: P(T > t) = exp(−(t/s)^k), as scipy's
    /// weibull_min; mean s Γ(1 + 1/k); every one has survived to s with chance 1/e; the
    /// numbers the fifth experiment says (scipy: mean 1.785959 for k = 3, s = 2; 4 for k =
    /// 1/2); and the smallest of n is the Weibull of scale s n^{−1/k}.
    #[test]
    fn the_weibull_is_the_librarys() {
        for (shape, scale) in [(3.0, 2.0), (0.5, 2.0), (1.7, 0.4)] {
            let w = Life::Weib { shape, scale };
            for t in [0.1, 0.9, 2.0, 5.0] {
                assert!(close(w.survival(t), (-(t / scale).powf(shape)).exp(), 1e-14));
            }
            let gamma = laws::ln_gamma1p(1.0 / shape).exp();
            assert!(close(w.mean(), scale * gamma, 1e-12));
            assert!(close(w.mean(), laws::integrate(|t| t * w.density(t), 0.0, f64::INFINITY), 1e-8));
            assert!(close(w.survival(scale), (-1.0f64).exp(), 1e-15));
            // the smallest of n: S(t)^n is the survival of the Weibull of scale s n^(−1/k)
            for n in [2.0, 10.0, 1000.0] {
                let small = Life::Weib { shape, scale: scale * f64::powf(n, -1.0 / shape) };
                for t in [0.01, 0.1, 0.5] {
                    let t = t * scale;
                    assert!(close(w.survival(t).powf(n), small.survival(t), 1e-12));
                }
            }
        }
        let wear = Life::Weib { shape: 3.0, scale: 2.0 };
        assert!(close(wear.mean(), 1.785_959_023, 1e-8) && close(wear.further_mean(2.0), 0.464_654_013_6, 1e-8));
        let harden = Life::Weib { shape: 0.5, scale: 2.0 };
        assert!(close(harden.mean(), 4.0, 1e-12) && close(harden.further_mean(2.0), 8.0, 1e-9));
        assert!(close(Life::Weib { shape: 1.0, scale: 2.0 }.further_mean(2.0), 2.0, 1e-12));
        says(4, &format!("one lives {} on average", n3(wear.mean())));
        says(4, &format!("has only {} left", n3(wear.further_mean(2.0))));
        says(4, &format!("one lives {} on average; one that has lasted 2 has {} left", n3(harden.mean()), n3(harden.further_mean(2.0))));
        // the sweep goes from 3 to 1/2, through 1 some three fifths of the way
        assert!(close(swept(0.0), 3.0, 1e-12) && close(swept(1.0), 0.5, 1e-12) && close(swept(0.5), 1.5f64.sqrt(), 1e-12));
        assert!(swept(0.55) > 1.0 && swept(0.65) < 1.0);
    }

    /// The smallest of many lifetimes tends to a Weibull where the chance of failing by a
    /// short time grows like a power of it: for the gamma of shape 2 (F(t) ≈ t²/2), √n
    /// times the smallest of n tends to the Weibull of shape 2 and scale √2. Measured.
    #[test]
    fn the_smallest_of_many_tends_to_a_weibull() {
        let g = Dist::Gamma { shape: 2.0, rate: 1.0 };
        let limit = Life::Weib { shape: 2.0, scale: 2f64.sqrt() };
        let gap = |n: f64| (1..400).map(|i| i as f64 * 0.01).map(|y| (Law::survival(&g, y / n.sqrt()).powf(n) - limit.survival(y)).abs()).fold(0.0, f64::max);
        let (g10, g100, g1000) = (gap(10.0), gap(100.0), gap(1000.0));
        // (0.108, 0.037 and 0.012: about 0.35/√n)
        assert!(g10 > g100 && g100 > g1000 && g1000 < 0.013 && close(g1000 * 1000f64.sqrt(), g100 * 10.0, 0.03), "{g10} {g100} {g1000}");
    }

    /// The first of independent exponential clocks is exponential with the sum of the
    /// rates; each is first with its share of the sum (both by quadrature).
    #[test]
    fn the_first_of_three_clocks() {
        for rates in [[0.5, 1.0, 1.5], [0.1, 3.0, 0.7], [2.0, 2.0, 2.0]] {
            let total: f64 = rates.iter().sum();
            for t in [0.1, 0.5, 2.0] {
                let all: f64 = rates.iter().map(|r| (-r * t).exp()).product();
                assert!(close(all, (-total * t).exp(), 1e-14));
            }
            for k in 0..3 {
                let others = total - rates[k];
                let first = laws::integrate(|t| rates[k] * (-rates[k] * t).exp() * (-others * t).exp(), 0.0, f64::INFINITY);
                assert!(close(first, rates[k] / total, 1e-10), "{rates:?} {k}: {first}");
            }
        }
        // the simulated races agree, within sampling error
        let s = Waiting::create();
        let r = race_stats(&s.samples.races, [0.5, 1.0, 1.5]);
        let n = N_RACES as f64;
        assert!(close(r.first_mean, 1.0 / 3.0, 3.0 / 3.0 / n.sqrt()), "{}", r.first_mean);
        for (k, p) in [1.0 / 6.0, 1.0 / 3.0, 0.5].into_iter().enumerate() {
            assert!(close(r.wins[k] as f64 / n, p, 3.0 * (p * (1.0 - p) / n).sqrt()));
        }
    }

    /// The sum of k independent waits is a gamma of shape k, and the number of events in
    /// a fixed time is Poisson: on the scene's own stream, the sums of three waits against
    /// the gamma (their largest cdf gap, against Kolmogorov's 1 % level), and the counts in
    /// windows of 4 mean waits against the Poisson of mean 4 (mean and variance).
    #[test]
    fn sums_are_gamma_and_counts_poisson() {
        let s = Waiting::create();
        let mut sums: Vec<f64> = s.samples.gaps.chunks(3).filter(|c| c.len() == 3).map(|c| c.iter().sum()).collect();
        sums.sort_by(f64::total_cmp);
        let g = Dist::Gamma { shape: 3.0, rate: 1.0 };
        let n = sums.len() as f64;
        let ks = sums.iter().enumerate().map(|(i, &x)| (Law::cdf(&g, x) - i as f64 / n).abs().max((Law::cdf(&g, x) - (i + 1) as f64 / n).abs())).fold(0.0, f64::max);
        assert!(ks < 1.63 / n.sqrt(), "{ks}");
        let windows = (s.samples.events.last().copied().unwrap_or(0.0) / 4.0).floor() as usize;
        let counts: Vec<f64> = (0..windows).map(|w| s.samples.events.iter().filter(|&&e| e > 4.0 * w as f64 && e <= 4.0 * (w + 1) as f64).count() as f64).collect();
        let (mean, var) = (st::mean(&counts), st::variance(&counts));
        assert!(close(mean, 4.0, 3.0 * (4.0 / windows as f64).sqrt()) && close(var / mean, 1.0, 0.25), "{mean} {var} over {windows}");
        // and the two are one fact: P(N(t) ≥ k) = P(the k-th event by t)
        for (k, t) in [(1u32, 0.7), (3, 2.0), (5, 9.0)] {
            let poisson = Law::survival(&Dist::Poisson { mean: t }, k as f64 - 1.0);
            let gamma = Law::cdf(&Dist::Gamma { shape: k as f64, rate: 1.0 }, t);
            assert!(close(poisson, gamma, 1e-12));
        }
    }

    /// The bus stop: with exponential gaps the gap a random moment lands in has density
    /// λ²te^{−λt} (mean 2/λ) and the wait has mean 1/λ; with gaps all 1/λ, 1/λ and 1/(2λ).
    #[test]
    fn the_bus_stop_by_its_formulas() {
        let rate = 0.1;
        let biased = |t: f64| rate * rate * t * (-rate * t).exp();
        assert!(close(laws::integrate(biased, 0.0, f64::INFINITY), 1.0, 1e-10));
        assert!(close(laws::integrate(|t| t * biased(t), 0.0, f64::INFINITY), 20.0, 1e-8));
        // the wait: a share t of a gap of length t, on average half of it: E[g²]/(2E[g])
        let e2 = laws::integrate(|t| t * t * rate * (-rate * t).exp(), 0.0, f64::INFINITY);
        assert!(close(e2 / (2.0 * 10.0), 10.0, 1e-8));
        let s = run(3);
        let (random, regular) = (s.bus_stats(false), s.bus_stats(true));
        // (the gaps and the passengers are all simulated: within sampling error)
        assert!(close(random.mean_wait, 10.0, 0.25) && close(random.mean_landed, 20.0, 0.5), "{random:?}");
        assert!(close(regular.mean_wait, 5.0, 0.05) && close(regular.mean_landed, 10.0, 1e-9), "{regular:?}");
        says(3, &format!("({} for these 80 000 simulated passengers)", num(random.mean_wait, 1)));
        says(3, &format!("20 minutes long on average ({})", num(random.mean_landed, 1)));
        // the regular buses are every 1 in standard units, over the passengers' stretch
        let buses = bus_times(&s.samples.buses, 1.0);
        assert!(s.samples.riders.last().copied().unwrap_or(f64::INFINITY) <= buses.last().copied().unwrap_or(0.0));
        assert!(rides(&buses, &s.samples.riders).iter().all(|r| r.0 > 0.0 && r.0 <= 1.0 + 1e-12 && close(r.1, 1.0, 1e-12)));
    }

    /// Watching stops at c: the estimate from failures over time watched settles on λ;
    /// the two others on λ/(1 − e^{−λc}) and 1/E[T | T ≤ c], both too high (by quadrature
    /// and with many simulated parts).
    #[test]
    fn censored_estimates_settle_where_the_formulas_say() {
        for (rate, c) in [(0.5, 2.0), (1.0, 0.3), (2.0, 3.0)] {
            let (dropped, as_done) = censored_limits(rate, c);
            let life = Life::Exp { rate };
            let done = 1.0 - life.survival(c);
            let below = laws::integrate(|t| t * life.density(t), 0.0, c) / done;
            assert!(close(dropped, 1.0 / below, 1e-9) && close(as_done, rate / done, 1e-12));
            assert!(dropped > as_done && as_done > rate);
            let parts = standard(99, 200_000);
            let e = censored(&parts, rate, c);
            assert!(close(e.right / rate, 1.0, 0.02) && close(e.dropped / dropped, 1.0, 0.02) && close(e.as_done / as_done, 1.0, 0.02), "{e:?}");
        }
    }

    /// The hazard a sample shows: events over the time spent waiting in each stretch.
    /// On many exponential waits it is flat at 1; the share that end in a stretch over
    /// its width would be (1 − e^{−w})/w, too low.
    #[test]
    fn the_samples_hazard_is_events_over_exposure() {
        let mut g = standard(4, 200_000);
        g.sort_by(f64::total_cmp);
        for j in 0..8 {
            let from = 0.5 * j as f64;
            let h = hazard_estimate(&g, from, from + 0.5, 25).unwrap_or(f64::NAN);
            assert!(close(h, 1.0, 0.06), "{from}: {h}");
        }
        assert!(hazard_estimate(&g, 50.0, 51.0, 25).is_none());
        assert!(hazard_estimate(&[], 0.0, 1.0, 1).is_none());
    }

    /// Of all laws on the positive numbers with a given mean, the exponential has the
    /// largest entropy: against Weibulls, a gamma, a uniform, a half-normal and a
    /// log-normal with the same mean (the library's entropies, two by quadrature too).
    #[test]
    fn the_exponential_has_the_largest_entropy_for_its_mean() {
        let m = 2.0;
        let best = Law::entropy(&Life::Exp { rate: 1.0 / m }.law()).unwrap_or(f64::NAN);
        assert!(close(best, 1.0 + m.ln(), 1e-12));
        let mut rivals: Vec<(String, AnyLaw)> = Vec::new();
        for k in [0.5, 0.8, 1.5, 2.0, 3.0] {
            let scale = m / laws::ln_gamma1p(1.0 / k).exp();
            rivals.push((format!("Weibull {k}"), Weibull { scale, shape: k }.into()));
        }
        rivals.push(("gamma 2".into(), Dist::Gamma { shape: 2.0, rate: 2.0 / m }.into()));
        rivals.push(("gamma 0.5".into(), Dist::Gamma { shape: 0.5, rate: 0.5 / m }.into()));
        rivals.push(("uniform".into(), Dist::Uniform { lo: 0.0, hi: 2.0 * m }.into()));
        rivals.push(("log-normal".into(), Dist::LogNormal { mu: m.ln() - 0.5, sigma: 1.0 }.into()));
        for (name, law) in &rivals {
            assert!(close(Law::mean(law).unwrap_or(f64::NAN), m, 1e-9), "{name}");
            let h = Law::entropy(law).unwrap_or(f64::NAN);
            assert!(h < best - 0.01, "{name}: {h} against {best}");
        }
        // a half-normal of mean m: |Z| σ with σ = m √(π/2), entropy ½ ln(πeσ²/2)
        let sigma = m * (std::f64::consts::PI / 2.0).sqrt();
        let half = 0.5 * (std::f64::consts::PI * std::f64::consts::E * sigma * sigma / 2.0).ln();
        assert!(half < best);
        let w: AnyLaw = Weibull { scale: 2.0, shape: 3.0 }.into();
        assert!(close(Law::entropy(&w).unwrap_or(f64::NAN), laws::entropy_by_quadrature(&w), 1e-8));
    }

    /// The numbers each experiment's caption says, from the scene as its button sets it up.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // the wait: the shares below the half-life and the mean, the sample's mean
        let s = run(0);
        assert_eq!(s.waits_done(), N_WAITS);
        let w = s.wait_stats(N_WAITS);
        says(0, &format!("$\\ln 2/\\lambda = {}$", n3(LN_2 / s.set.rate)));
        says(0, &format!("{} % were shorter than {} and {} % shorter than 2", num(100.0 * w.below_half, 1), n3(LN_2 / s.set.rate), num(100.0 * w.below_mean, 1)));
        says(0, &format!("their mean was {}", n3(w.mean)));
        assert!(close(w.below_half, 0.5, 0.012) && close(w.below_mean, 1.0 - (-1.0f64).exp(), 0.012) && close(w.mean, 2.0, 0.05));
        // no memory: the waits longer than 2, and what is left of them
        let s = run(1);
        let m = s.memory();
        assert_eq!((N_WAITS, N_RACES, N_RIDERS, N_PARTS), (2000, 2000, 80_000, 1000));
        says(1, &format!("({} of the 2 000, near", m.kept));
        says(1, &format!("its mean here {}, against {} for all the waits", n3(m.further_mean), n3(s.wait_stats(N_WAITS).mean)));
        assert!(close(m.kept as f64 / N_WAITS as f64, (-1.0f64).exp(), 0.012) && close(m.further_mean, 2.0, 0.15));
        let weibull = memory(&s.samples.gaps, Life::Weib { shape: 3.0, scale: 2.0 }, 2.0);
        says(1, &format!("{} on average ({} in the sample)", n3(Life::Weib { shape: 3.0, scale: 2.0 }.further_mean(2.0)), n3(weibull.further_mean)));
        // three clocks
        let s = run(2);
        let r = s.race_stats(N_RACES);
        says(2, &format!("({} in these 2 000 races)", n3(r.first_mean)));
        let shares: Vec<String> = r.wins.iter().map(|&w| num(w as f64 / N_RACES as f64, 3)).collect();
        says(2, &format!("(here {}, {} and {})", shares[0], shares[1], shares[2]));
        // the bus stop: see `the_bus_stop_by_its_formulas`
        assert_eq!((s.set.lens, run(3).set.rate), (Lens::Race, 0.1));
        // ageing: the sweep ends at k = 1/2, from 3
        let s = run(4);
        assert!(close(s.set.shape, 0.5, 1e-9) && s.set.lens == Lens::Ageing && s.set.scale == 2.0);
        let mut start = Waiting::create();
        start.set_up(4);
        assert_eq!(start.set.shape, 3.0);
        // watching stops: the three estimates
        let s = run(5);
        let e = s.censored();
        let (dropped, as_done) = censored_limits(0.5, 2.0);
        says(5, &format!("{} have failed; the other {} are still running", e.finished, num_count(e.n - e.finished)));
        says(5, &format!("gives a rate of {}; counting them as failed at 2 gives {}", n3(e.dropped), n3(e.as_done)));
        says(5, &format!("give {}, near the true 0.5", n3(e.right)));
        says(5, &format!("settle at {} and {}", num(dropped, 2), n3(as_done)));
        assert!(e.dropped > e.as_done && e.as_done > 0.5 && close(e.right, 0.5, 0.03));
    }

    /// The scene opens as the first experiment sets it up.
    #[test]
    fn the_scene_opens_on_the_first_experiment() {
        let opened = Waiting::create();
        let mut pressed = Waiting::create();
        pressed.set_up(OPENING);
        assert_eq!(opened.set, pressed.set);
        assert!(opened.films[0].playing);
    }

    /// Films come to rest; the glides arrive; looking at a picture plays its film once.
    #[test]
    fn films_end_and_glides_arrive() {
        let mut s = Waiting::create();
        for k in 0..TRIALS.len() {
            s.set_up(k);
            let i = s.set.lens.index();
            let mut frames = 0;
            while s.films[i].advance(1.0 / 60.0) {
                s.sweep();
                frames += 1;
                assert!(frames < 60 * 20, "experiment {k}'s film never ends");
            }
            s.sweep();
            let goal = s.goal();
            let mut frames = 0;
            while s.shown.follow(&goal, 1.0 / 60.0, false) {
                frames += 1;
                assert!(frames < 300, "experiment {k} still gliding");
            }
        }
        // a picture looked at for the first time plays its film; the second time not again
        let mut s = Waiting::create();
        s.look(Lens::Race);
        assert!(s.films[2].playing);
        s.films[2].advance(1e6);
        s.look(Lens::Waits);
        s.look(Lens::Race);
        assert!(!s.films[2].playing);
    }

    /// Settings at the ends of their ranges, and beyond, give finite numbers everywhere.
    #[test]
    fn the_ends_of_the_settings_are_fine() {
        let mut s = Waiting::create();
        for rate in [RATE[0], RATE[1], f64::NAN, -3.0, 1e9] {
            for (shape, scale) in [(SHAPE[0], SCALE[0]), (SHAPE[1], SCALE[1]), (SHAPE[0], SCALE[1]), (f64::INFINITY, 0.0)] {
                for age in [0.0, 1e9, f64::NAN] {
                    s.set = Setting { rate, shape, scale, age, stop: age, rates: [rate, shape, scale], ..BASE }.kept();
                    let t = s.set;
                    assert!(t.rate.is_finite() && t.shape.is_finite() && t.scale.is_finite() && t.age.is_finite() && t.stop > 0.0, "{t:?}");
                    for weibull in [false, true] {
                        s.set.weibull = weibull;
                        let life = s.set.memory_life();
                        let a = s.set.age;
                        for v in [life.further_mean(a), life.survival(a), life.mean(), life.further_mean(0.0)] {
                            assert!(v.is_finite() && v >= 0.0, "{t:?} {weibull}: {v}");
                        }
                        // (a hazard falling with age starts infinite)
                        let h = life.hazard(a);
                        assert!(h >= 0.0 && (h.is_finite() || (a == 0.0 && weibull && s.set.shape < 1.0)), "{t:?}: {h}");
                        let m = s.memory();
                        assert!(m.kept == 0 || m.further_mean.is_finite());
                    }
                    let e = s.censored();
                    assert!(e.right.is_finite() || e.finished == 0, "{t:?}: {e:?}");
                    let r = s.race_stats(N_RACES);
                    assert!(r.first_mean.is_finite() && r.wins.iter().sum::<usize>() == N_RACES);
                    for v in s.goal() {
                        assert!(v.is_finite());
                    }
                }
            }
        }
        // an age where no wait lasts so long: none kept, said honestly
        let m = memory(&s.samples.gaps, Life::Exp { rate: 1.0 }, 1e6);
        assert!(m.kept == 0 && m.further_mean.is_nan());
        // stopping before any part fails
        let e = censored(&s.samples.parts, 1.0, 1e-9);
        assert!(e.finished == 0 && e.dropped.is_nan() && e.right == 0.0);
    }

    /// The layout keeps everything in the window and apart, from a phone to a desktop,
    /// for every picture.
    #[test]
    fn the_layout_fits_every_window() {
        for lens in LENSES {
            for (w, h) in [(1078.0, 1000.0), (1360.0, 1000.0), (578.0, 700.0), (390.0, 800.0), (360.0, 640.0), (760.0, 500.0), (300.0, 600.0), (500.0, 430.0), (240.0, 180.0)] {
                let lay = Layout::of(Vec2::new(w, h), 40.0, lens);
                let inside = |(a, b): Rect| a.x >= -0.5 && a.y >= -0.5 && b.x <= w + 0.5 && b.y <= h + 0.5 && a.is_finite() && b.is_finite();
                let apart = |(a, b): Rect, (c, d): Rect| b.x <= c.x + 0.5 || d.x <= a.x + 0.5 || b.y <= c.y + 0.5 || d.y <= a.y + 0.5;
                if lay.compact {
                    assert!(lay.charts.len() == 1);
                    continue;
                }
                assert_eq!(lay.tabs.len(), 6);
                let mut boxes: Vec<Rect> = lay.tabs.clone();
                boxes.extend(lay.buttons.iter().copied());
                // (each chart with the room round it for its numbers and names)
                boxes.extend(lay.charts.iter().enumerate().map(|(k, r)| {
                    let right = if scaled(lens, k) { RIGHT } else { 14.0 };
                    (r.0 - Vec2::new(LEFT - 8.0, ABOVE - 8.0), r.1 + Vec2::new(right - 8.0, BELOW - 8.0))
                }));
                if lay.strip.1.x > lay.strip.0.x + 2.0 {
                    boxes.push((lay.strip.0 - Vec2::new(0.0, 14.0), lay.strip.1 + Vec2::new(0.0, 22.0)));
                }
                for (i, a) in boxes.iter().enumerate() {
                    assert!(inside(*a), "{lens:?} {w}x{h}: box {i} {a:?}");
                    for b in &boxes[i + 1..] {
                        assert!(apart(*a, *b), "{lens:?} {w}x{h}: {a:?} and {b:?} overlap");
                    }
                }
                for c in &lay.charts {
                    assert!(c.1.x - c.0.x > 75.0 && c.1.y - c.0.y > 60.0, "{lens:?} {w}x{h}: {c:?}");
                }
            }
        }
    }

    /// The numbers behind the captions (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        let s = Waiting::create();
        let w = s.wait_stats(N_WAITS);
        println!("waits: mean {:.4} sd {:.4} below half {:.4} below mean {:.4}", w.mean, w.sd, w.below_half, w.below_mean);
        let m = memory(&s.samples.gaps, Life::Exp { rate: 0.5 }, 2.0);
        println!("memory: kept {} further {:.4}", m.kept, m.further_mean);
        let m = memory(&s.samples.gaps, Life::Weib { shape: 3.0, scale: 2.0 }, 2.0);
        println!("memory weibull: kept {} further {:.4}", m.kept, m.further_mean);
        let r = race_stats(&s.samples.races, [0.5, 1.0, 1.5]);
        println!("race: first {:.4} wins {:?}", r.first_mean, r.wins.map(|w| w as f64 / N_RACES as f64));
        let mut t = Waiting::create();
        t.set_up(3);
        for regular in [false, true] {
            let b = t.bus_stats(regular);
            println!("bus regular {regular}: wait {:.4} landed {:.4} gap {:.4}", b.mean_wait, b.mean_landed, b.mean_gap);
        }
        let e = censored(&s.samples.parts, 0.5, 2.0);
        println!("censored: finished {} dropped {:.4} as done {:.4} right {:.4} limits {:?}", e.finished, e.dropped, e.as_done, e.right, censored_limits(0.5, 2.0));
        println!("window events {}", s.samples.events.partition_point(|&e| e <= WINDOW));
    }

    /// How typical each seed's sample is: its numbers' distances from what they settle
    /// to with many draws, in standard errors (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore_seeds() {
        for seed in 1..40u64 {
            let g = standard(seed, N_WAITS);
            let n = N_WAITS as f64;
            let w = wait_stats(&g, 1.0);
            let half_se = (0.25 / n).sqrt();
            let mean_se = (0.632 * 0.368 / n).sqrt();
            let flat = standard(seed, 3 * N_RACES);
            let races: Vec<[f64; 3]> = flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
            let r = race_stats(&races, [0.5, 1.0, 1.5]);
            let win = |k: usize, p: f64| (r.wins[k] as f64 / N_RACES as f64 - p) / (p * (1.0 - p) / N_RACES as f64).sqrt();
            let parts = standard(seed, N_PARTS);
            let c = censored(&parts, 1.0, 1.0);
            println!(
                "{seed:>3} waits mean {:+.1} half {:+.1} below-mean {:+.1} | race first {:+.1} wins {:+.1} {:+.1} {:+.1} | parts right {:.3} finished {}",
                (w.mean - 1.0) * n.sqrt(),
                (w.below_half - 0.5) / half_se,
                (w.below_mean - 0.632) / mean_se,
                (r.first_mean - 1.0 / 3.0) / (1.0 / 3.0) * (N_RACES as f64).sqrt(),
                win(0, 1.0 / 6.0),
                win(1, 1.0 / 3.0),
                win(2, 0.5),
                c.right,
                c.finished
            );
        }
        for seed in 1..30u64 {
            let gaps = standard(seed, N_BUSES);
            let buses: Vec<f64> = std::iter::once(0.0).chain(running(&gaps)).collect();
            let span = buses.last().copied().unwrap_or(1.0).min(N_BUSES as f64);
            let mut rng = Rng::new(seed + 1);
            let mut riders: Vec<f64> = (0..N_RIDERS).map(|_| span * st::unit(&mut rng)).collect();
            riders.sort_by(f64::total_cmp);
            let b = bus_stats(&buses, &rides(&buses, &riders), 1.0);
            println!("{seed:>3} bus: mean gap {:.4} wait {:.4} landed {:.4}", st::mean(&gaps), b.mean_wait, b.mean_landed);
        }
    }
}
