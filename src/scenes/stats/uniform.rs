//! Uniform: the raw material of chance. The flat density, and what it does: every other
//! distribution is made from uniform numbers (through its quantile function, or by
//! keeping the points thrown evenly under its curve), a right model turns its data back
//! into them (the probability integral transform), their sums come close to the bell,
//! their sorted values are betas with gaps all alike, and their largest estimates an
//! unknown upper end.
//!
//! Seven pictures, each under a strip of the uniform numbers it uses, chosen by tabs over
//! the picture. Each makes its draws in a run on a logarithmic clock ([`Run`]): the first
//! one at a time, so that the mechanism can be watched, then thousands; everything
//! counted and written is of the draws landed so far, and the captions' numbers are of
//! the runs the experiments make, held by the tests at the end of the file.

use super::plot::{self, Axis, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, AnyLaw, IrwinHall, Law};
use crate::math::stats::{unit, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "uniform",
    title: "Uniform: the raw material of chance",
    group: EACH,
    blurb: "Every value as likely as every other: how all other random numbers are made from it, why a correct model turns data back into it, and what its largest and $k$-th smallest values do.",
    make: |_| Box::new(Uniform::create()),
};

// ----- the distributions made and tested -------------------------------------------------

/// The two humps: a mixture on 0 to 1 of two betas, `HUMPS_W` of the first.
const HUMPS_W: f64 = 0.6;
const HUMP_A: Dist = Dist::Beta { a: 3.0, b: 10.0 };
const HUMP_B: Dist = Dist::Beta { a: 10.0, b: 4.0 };

fn humps_density(x: f64) -> f64 {
    HUMPS_W * Law::density(&HUMP_A, x) + (1.0 - HUMPS_W) * Law::density(&HUMP_B, x)
}

fn humps_cdf(x: f64) -> f64 {
    HUMPS_W * Law::cdf(&HUMP_A, x) + (1.0 - HUMPS_W) * Law::cdf(&HUMP_B, x)
}

/// The cumulative curve of the humps at 257 points from 0 to 1, worked out once: a
/// quantile is then found by a root search inside one of its 256 stretches.
fn humps_table() -> &'static [f64] {
    static TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| (0..=256).map(|i| humps_cdf(i as f64 / 256.0)).collect())
}

fn humps_quantile(u: f64) -> f64 {
    if u.is_nan() {
        return f64::NAN;
    }
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    let t = humps_table();
    let i = t.partition_point(|&c| c < u).clamp(1, t.len() - 1);
    let (a, b) = ((i - 1) as f64 / 256.0, i as f64 / 256.0);
    laws::find_root(|x| humps_cdf(x) - u, a, b).unwrap_or(0.5 * (a + b))
}

/// The humps' greatest density, the height of the box points are thrown into.
fn humps_peak() -> f64 {
    static PEAK: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *PEAK.get_or_init(|| {
        let (mut best, mut at) = (0.0, 0.0);
        for i in 0..=2000 {
            let x = i as f64 / 2000.0;
            if humps_density(x) > best {
                (best, at) = (humps_density(x), x);
            }
        }
        // (refined by golden sections round the best of the grid)
        let (mut a, mut b) = (at - 1.0 / 2000.0, at + 1.0 / 2000.0);
        let g = 0.5 * (5f64.sqrt() - 1.0);
        for _ in 0..60 {
            let (c, d) = (b - g * (b - a), a + g * (b - a));
            if humps_density(c) > humps_density(d) {
                b = d;
            } else {
                a = c;
            }
        }
        humps_density(0.5 * (a + b)).max(best)
    })
}

/// The mean of the Poisson count made and tested.
const COUNT_MEAN: f64 = 3.0;

/// What the uniform numbers are pushed through, in "any distribution".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    Bell,
    Exponential,
    Humps,
    Count,
}

impl Target {
    const ALL: [Target; 4] = [Target::Humps, Target::Bell, Target::Exponential, Target::Count];

    fn word(self) -> &'static str {
        match self {
            Target::Bell => "bell",
            Target::Exponential => "exponential",
            Target::Humps => "two humps",
            Target::Count => "a count",
        }
    }

    /// The library's law, for all but the humps.
    fn law(self) -> Option<AnyLaw> {
        match self {
            Target::Bell => Some(Dist::STANDARD_NORMAL.into()),
            Target::Exponential => Some(Dist::Exponential { rate: 1.0 }.into()),
            Target::Count => Some(Dist::Poisson { mean: COUNT_MEAN }.into()),
            Target::Humps => None,
        }
    }

    fn discrete(self) -> bool {
        self == Target::Count
    }

    fn density(self, x: f64) -> f64 {
        match self.law() {
            Some(l) => l.density(x),
            None => humps_density(x),
        }
    }

    #[cfg(test)]
    fn cdf(self, x: f64) -> f64 {
        match self.law() {
            Some(l) => l.cdf(x),
            None => humps_cdf(x),
        }
    }

    fn quantile(self, u: f64) -> f64 {
        match self.law() {
            Some(l) => l.quantile(u),
            None => humps_quantile(u),
        }
    }

    /// The values shown.
    fn range(self) -> [f64; 2] {
        match self {
            Target::Bell => [-3.3, 3.3],
            Target::Exponential => [0.0, 6.0],
            Target::Humps => [0.0, 1.0],
            Target::Count => [-0.5, 9.5],
        }
    }
}

/// The data and the model in "and back": a model that is right, three that are wrong
/// (all normal, the data standard normal), and a count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Right,
    Narrow,
    Wide,
    Shifted,
    Count,
}

/// The wrong models' spreads and shift.
const NARROW_SD: f64 = 0.6;
const WIDE_SD: f64 = 1.6;
const SHIFT: f64 = 0.5;

impl Case {
    const ALL: [Case; 5] = [Case::Right, Case::Narrow, Case::Wide, Case::Shifted, Case::Count];

    fn word(self) -> &'static str {
        match self {
            Case::Right => "right",
            Case::Narrow => "too narrow",
            Case::Wide => "too wide",
            Case::Shifted => "shifted",
            Case::Count => "a count",
        }
    }

    /// The same in a word, for a narrow screen.
    fn short(self) -> &'static str {
        match self {
            Case::Right => "right",
            Case::Narrow => "narrow",
            Case::Wide => "wide",
            Case::Shifted => "shifted",
            Case::Count => "count",
        }
    }

    /// Where the data come from.
    fn truth(self) -> AnyLaw {
        match self {
            Case::Count => Dist::Poisson { mean: COUNT_MEAN }.into(),
            _ => Dist::STANDARD_NORMAL.into(),
        }
    }

    /// What the data are taken to come from.
    fn model(self) -> AnyLaw {
        match self {
            Case::Right => Dist::STANDARD_NORMAL.into(),
            Case::Narrow => Dist::Normal { mean: 0.0, sd: NARROW_SD }.into(),
            Case::Wide => Dist::Normal { mean: 0.0, sd: WIDE_SD }.into(),
            Case::Shifted => Dist::Normal { mean: SHIFT, sd: 1.0 }.into(),
            Case::Count => Dist::Poisson { mean: COUNT_MEAN }.into(),
        }
    }

    fn range(self) -> [f64; 2] {
        match self {
            Case::Count => [-0.5, 9.5],
            _ => [-3.3, 3.3],
        }
    }

    /// The share of the data whose cumulative value F(x) under the model falls between
    /// p and q: exactly, from the truth (for a count, the chance of the counts whose
    /// F lies in (p, q]).
    fn share_between(self, p: f64, q: f64) -> f64 {
        let (truth, model) = (self.truth(), self.model());
        if self == Case::Count {
            (0..60).map(|k| k as f64).filter(|&k| model.cdf(k) > p && model.cdf(k) <= q).map(|k| truth.density(k)).sum()
        } else {
            truth.cdf(model.quantile(q)) - truth.cdf(model.quantile(p))
        }
    }
}

// ----- the run of draws ------------------------------------------------------------------

/// The clock of a run of `n` draws, on a logarithmic clock: draw i is made at
/// `seconds` × ln(1 + i) / ln n, so that the first come one at a time and each tenfold
/// more take the same time; each falls (or travels) for `flight` seconds, and then
/// counts in its bar over the time to the next landing (counted in part: the bars grow
/// in every frame rather than by whole draws as they fall into frames). All by the
/// scene's clock.
#[derive(Clone, Copy, Debug)]
struct Run {
    clock: f64,
    n: usize,
    seconds: f64,
    flight: f64,
    playing: bool,
}

impl Run {
    fn new(n: usize, seconds: f64, flight: f64) -> Run {
        Run { clock: 0.0, n, seconds: seconds.max(1e-3), flight: flight.max(0.0), playing: true }
    }

    /// ln n, the clock's unit (and 1 for a run of one draw).
    fn ln_n(&self) -> f64 {
        (self.n.max(2) as f64).ln()
    }

    /// When draw i is made.
    fn born(&self, i: usize) -> f64 {
        self.seconds * (1.0 + i as f64).ln() / self.ln_n()
    }

    /// The place among the draws reached at time t (fractional; −1 before the first).
    fn reach(&self, t: f64) -> f64 {
        if t < 0.0 {
            return -1.0;
        }
        ((t / self.seconds * self.ln_n()).exp() - 1.0).min(self.n as f64)
    }

    /// How many draws have been made.
    fn made(&self) -> usize {
        ((self.reach(self.clock).floor() + 1.0).max(0.0) as usize).min(self.n)
    }

    /// How many have landed, the one landing now counted in part.
    fn landing(&self) -> f64 {
        self.reach(self.clock - self.flight).max(0.0).min(self.n as f64)
    }

    /// How far draw i has gone: 0 as it is made, 1 when it has landed.
    fn fall(&self, i: usize) -> f64 {
        let age = self.clock - self.born(i);
        if self.flight > 0.0 {
            (age / self.flight).clamp(0.0, 1.0)
        } else if age >= 0.0 {
            1.0
        } else {
            0.0
        }
    }

    fn busy(&self) -> bool {
        self.landing() < self.n as f64
    }

    fn advance(&mut self, dt: f32) -> bool {
        if self.playing && self.busy() && dt.is_finite() {
            self.clock += dt.max(0.0) as f64;
        }
        if !self.busy() {
            self.playing = false;
        }
        self.playing
    }

    /// To the end at once.
    fn finish(&mut self) {
        while self.busy() {
            self.clock = self.clock.max(self.born(self.n)) + self.flight + 1.0;
        }
        self.playing = false;
    }

    /// The first draws on their way: the indices from the newest made back to the
    /// oldest not yet landed, at most `most` of them (one in so many when there are more).
    fn in_flight(&self, most: usize) -> Vec<usize> {
        let made = self.made();
        if made == 0 {
            return Vec::new();
        }
        let from = (self.reach(self.clock - self.flight).floor() + 1.0).max(0.0) as usize;
        let count = made.saturating_sub(from);
        let stride = count.div_ceil(most.max(1)).max(1);
        (from..made).rev().step_by(stride).filter(|&i| self.fall(i) < 1.0).collect()
    }
}

// ----- what is simulated -----------------------------------------------------------------

/// The pictures the scene shows, one at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pane {
    Shape,
    Make,
    Under,
    Back,
    Sums,
    Order,
    Largest,
}

impl Pane {
    const ALL: [Pane; 7] = [Pane::Shape, Pane::Make, Pane::Under, Pane::Back, Pane::Sums, Pane::Order, Pane::Largest];

    /// Its tab on the picture.
    fn word(self) -> &'static str {
        match self {
            Pane::Shape => "flat",
            Pane::Make => "any distribution",
            Pane::Under => "under a curve",
            Pane::Back => "and back",
            Pane::Sums => "sums",
            Pane::Order => "in order",
            Pane::Largest => "the largest",
        }
    }

    /// How many draws a run of it makes.
    fn draws(self) -> usize {
        match self {
            Pane::Shape => 1000,
            Pane::Make | Pane::Under | Pane::Back => 2000,
            Pane::Sums | Pane::Order | Pane::Largest => 4000,
        }
    }
}

/// The settings a picture depends on.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings {
    view: Pane,
    /// What "any distribution" makes.
    target: Target,
    /// The model of "and back".
    case: Case,
    /// How many uniform numbers a sum adds, 1 to 12.
    terms: usize,
    /// How many are sorted, 2 to 20, and which of them is followed, 1 to n.
    sorted: usize,
    kth: usize,
    /// How many a sample of "the largest" has, 2 to 100.
    many: usize,
    /// "Under a curve": the box twice as tall as the curve's peak.
    loose: bool,
    /// "Flat": the ends a and b, and a die of so many faces in place of the density.
    lo: f64,
    hi: f64,
    die: bool,
    faces: usize,
    /// The seed of the run.
    seed: u64,
}

/// Limits of the settings.
const MOST_TERMS: usize = 12;
const MOST_SORTED: usize = 20;
const MOST_MANY: usize = 100;
const MOST_FACES: usize = 20;
/// "Flat": the axis it is drawn on, and the narrowest interval.
const SHAPE_AXIS: [f64; 2] = [0.0, 10.0];
const NARROWEST: f64 = 0.5;
/// The upper end of "the largest", which the estimates do not know.
const TOP: f64 = 10.0;

impl Settings {
    /// The settings kept in their ranges.
    fn kept(mut self) -> Settings {
        self.terms = self.terms.clamp(1, MOST_TERMS);
        self.sorted = self.sorted.clamp(2, MOST_SORTED);
        self.kth = self.kth.clamp(1, self.sorted);
        self.many = self.many.clamp(2, MOST_MANY);
        self.faces = self.faces.clamp(2, MOST_FACES);
        let (a, b) = (SHAPE_AXIS[0], SHAPE_AXIS[1]);
        let lo = if self.lo.is_finite() { self.lo } else { 2.0 };
        let hi = if self.hi.is_finite() { self.hi } else { 8.0 };
        self.lo = lo.max(a).min(b - NARROWEST);
        self.hi = hi.max(self.lo + NARROWEST).min(b);
        self
    }

    /// What a run of draws depends on: two settings with the same key share their run.
    fn key(&self) -> (Pane, u64, u64) {
        let what = match self.view {
            Pane::Shape => 0,
            Pane::Make => self.target as u64,
            Pane::Under => self.loose as u64,
            Pane::Back => self.case as u64,
            Pane::Sums => self.terms as u64,
            Pane::Order => self.sorted as u64,
            Pane::Largest => self.many as u64,
        };
        (self.view, what, self.seed)
    }

    /// The height of the box of "under a curve".
    fn box_height(&self) -> f64 {
        humps_peak() * if self.loose { 2.0 } else { 1.0 }
    }

    /// How many uniform numbers one draw takes (those shown in the strip).
    fn per_draw(&self) -> usize {
        match self.view {
            Pane::Sums => self.terms,
            Pane::Order => self.sorted,
            Pane::Largest => self.many,
            _ => 1,
        }
    }
}

/// A run of draws for one picture, and what each came to.
struct Sim {
    key: (Pane, u64, u64),
    run: Run,
    rng: Rng,
    /// The uniform numbers shown in the strip, `per` to a draw (in "and back", the
    /// cumulative values of the data; in "in order", each draw's sorted).
    us: Vec<f64>,
    per: usize,
    /// One number for each draw: the value made ("any distribution", "flat"), the
    /// height thrown ("under a curve"), the data's value ("and back"), the sum less
    /// half the terms ("sums"), the largest ("the largest").
    x: Vec<f64>,
    /// A second: kept or not, 1 or 0 ("under a curve"); twice the mean ("the largest").
    y: Vec<f64>,
}

impl Sim {
    fn new(s: &Settings) -> Sim {
        let n = s.view.draws();
        Sim {
            key: s.key(),
            run: Run::new(n, RUN_SECONDS, FLIGHT),
            rng: Rng::new(s.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (s.view as u64 + 1) ^ (s.key().1 << 32)),
            us: Vec::with_capacity(n * s.per_draw()),
            per: s.per_draw(),
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
        }
    }

    fn len(&self) -> usize {
        self.x.len()
    }

    /// One more draw.
    fn step(&mut self, s: &Settings) {
        let rng = &mut self.rng;
        match s.view {
            Pane::Shape => {
                let u = unit(rng);
                self.us.push(u);
                self.x.push(u);
            }
            Pane::Make => {
                let u = unit(rng);
                self.us.push(u);
                self.x.push(s.target.quantile(u));
            }
            Pane::Under => {
                let (u, v) = (unit(rng), unit(rng));
                let height = v * s.box_height();
                self.us.push(u);
                self.x.push(height);
                self.y.push(if height < humps_density(u) { 1.0 } else { 0.0 });
            }
            Pane::Back => {
                let x = s.case.truth().sample(rng);
                self.us.push(s.case.model().cdf(x));
                self.x.push(x);
            }
            Pane::Sums => {
                let mut sum = 0.0;
                for _ in 0..s.terms {
                    let u = unit(rng);
                    self.us.push(u);
                    sum += u;
                }
                self.x.push(sum - 0.5 * s.terms as f64);
            }
            Pane::Order => {
                let from = self.us.len();
                for _ in 0..s.sorted {
                    self.us.push(unit(rng));
                }
                self.us[from..].sort_by(f64::total_cmp);
                self.x.push(0.0);
            }
            Pane::Largest => {
                let (mut most, mut sum) = (0.0f64, 0.0);
                for _ in 0..s.many {
                    let u = unit(rng);
                    self.us.push(u);
                    most = most.max(u);
                    sum += u;
                }
                self.x.push(TOP * most);
                self.y.push(2.0 * TOP * sum / s.many as f64);
            }
        }
    }

    /// Make the draws the clock has reached (at most `most` in one go: the rest in the
    /// next frames).
    fn catch_up(&mut self, s: &Settings, most: usize) {
        let goal = self.run.made().min(self.len() + most);
        while self.len() < goal {
            self.step(s);
        }
    }

    /// Every draw at once (the tests, and "all at once").
    fn finish(&mut self, s: &Settings) {
        self.run.finish();
        while self.len() < self.run.n {
            self.step(s);
        }
    }

    /// The uniform numbers of draw i.
    fn of(&self, i: usize) -> &[f64] {
        let (a, b) = (i * self.per, (i + 1) * self.per);
        if b <= self.us.len() {
            &self.us[a..b]
        } else {
            &[]
        }
    }

    /// How many have landed, counted in part, and as many as there are to count.
    fn landing(&self) -> f64 {
        self.run.landing().min(self.len() as f64)
    }
}

/// How long a run takes (seconds of the scene's time), and how long one draw travels.
const RUN_SECONDS: f64 = 14.0;
const FLIGHT: f64 = 0.7;

/// Counts in `bins` equal bins from `lo` to `hi` of the values `value(i)` of the draws
/// landed, the one landing counted in part; values outside are not counted.
fn binned(sim: &Sim, bins: usize, lo: f64, hi: f64, value: impl Fn(usize) -> Option<f64>) -> Vec<f64> {
    let mut counts = vec![0.0; bins.max(1)];
    let landing = sim.landing();
    let whole = (landing.floor() as usize).min(sim.len());
    let width = (hi - lo) / bins.max(1) as f64;
    let mut add = |v: Option<f64>, w: f64| {
        if let Some(v) = v.filter(|v| *v >= lo && *v <= hi) {
            let k = (((v - lo) / width) as usize).min(bins.max(1) - 1);
            counts[k] += w;
        }
    };
    for i in 0..whole {
        add(value(i), 1.0);
    }
    if whole < sim.len() {
        add(value(whole), landing - whole as f64);
    }
    counts
}

/// Bar heights as a density from counts: each over n times the bin's width, with n
/// held at 30 or more so that the first few draws do not stand off the chart.
fn as_density(counts: &[f64], landing: f64, width: f64) -> Vec<f64> {
    let per = 1.0 / (landing.max(30.0) * width);
    counts.iter().map(|c| c * per).collect()
}


// ----- the experiments ---------------------------------------------------------------------

struct Trial {
    button: &'static str,
    caption: &'static str,
    view: Pane,
}

/// The seed every experiment runs with.
const SEED: u64 = 1;

const TRIALS: [Trial; 6] = [
    Trial {
        button: "any distribution from a uniform one",
        caption: r"Each uniform number $u$ drops to the quantile curve and goes across to $x = Q(u)$. Here two humps, a mixture of two betas: where the curve is nearly flat, a wide stretch of $u$ lands on a narrow stretch of $x$ and the draws pile up (its slope at $u$ is $1/f(x)$). Click “a count”: the curve becomes a staircase, and each step is as wide as its count's chance. Drag the white dot along the strip.",
        view: Pane::Make,
    },
    Trial {
        button: "points under a curve",
        caption: r"Each point takes two uniform numbers, one across and one up the box, and is kept if it falls under the curve. The kept points' $x$ have the curve's density. In these 2 000 throws 935 were kept, 0.468; on average the share kept is $1/M = 0.465$, the curve's area over the box's. Make the box twice as tall and half as many are kept.",
        view: Pane::Under,
    },
    Trial {
        button: "a model that is right, and three that are wrong",
        caption: r"Standard normal data, each put through the cumulative curve $F$ of a model (choose it over the picture). The right model turns them into uniform numbers: the bars stand level. Too narrow a model ($\sigma = 0.6$) has tails too light: 16 % of the data fall in each of its outer twentieths, not 5 %. Too wide ($\sigma = 1.6$): a hump, and 0.4 % at each end. Shifted by 0.5: a slope. A count's values are not uniform even under the right model. A $p$-value of a continuous statistic is such a value: uniform when the null hypothesis is true and fixes that statistic's distribution.",
        view: Pane::Back,
    },
    Trial {
        button: "add twelve",
        caption: r"The sum of twelve uniform numbers less 6, against the standard bell (orange): the largest gap between their cumulative curves is 0.0023, so no interval's chance differs by more than 0.005. Click 1, 2 and 3: flat, a triangle, three arcs of parabola (the dots mark where the pieces join). The gap falls from 0.057 for one to 0.016 for two and 0.0099 for three, and from five on it is about $0.028/n$.",
        view: Pane::Sums,
    },
    Trial {
        button: "the $k$-th of $n$",
        caption: r"Seven uniform numbers, sorted. The $k$-th smallest has the beta density $\mathrm{Beta}(k, 8 - k)$: the row of humps, the third lit, with the bars where the third smallest of 4 000 samples fell. The eight gaps of this one sample look uneven (from 0.028 to 0.30), yet every gap, the two at the ends too, has the same distribution, $\mathrm{Beta}(1, 7)$, with mean $1/8$: over the 4 000 samples each averages between 0.122 and 0.129. With more numbers the gaps come close to the exponential with the same mean: the two cumulative curves are at most 0.031 apart for seven, 0.011 for twenty. Click a hump to follow another.",
        view: Pane::Order,
    },
    Trial {
        button: "guess the upper end",
        caption: r"Ten numbers from 0 to an upper end $b = 10$ that the estimates do not know. The largest of them is below $x$ with chance $(x/b)^{10}$. It is the most likely $b$ (the likelihood is 0 below it and falls after it), and it is always too low: on average $10b/11 = 9.09$ (9.07 over these 4 000 samples). $11/10$ of it is right on average, and so is twice the mean, but twice the mean spreads twice as far: 1.85 against 0.92 here, and $\sqrt{(n + 2)/3} = 2$ times exactly. Its spread falls like $1/n$, twice the mean's like $1/\sqrt n$.",
        view: Pane::Largest,
    },
];

/// The scene opens on the first experiment.
const OPENING: usize = 0;

// ----- the scene ---------------------------------------------------------------------------

pub struct Uniform {
    s: Settings,
    sim: Sim,
    /// Where the white probe stands on the strip of "any distribution" and "and back".
    probe: f64,
    look: Look,
    labels: [Labels; 6],
    axes: [Axis; 12],
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
    /// A handle is held (the probe, an end of the interval).
    holding: bool,
    /// The goals of the gliding curves, kept for the settings they were worked out for.
    flow_cache: Option<(FlowKey, Vec<f32>, Vec<f32>)>,
    sums_cache: Option<(usize, Vec<f32>)>,
}

/// What the curves of "any distribution" and "and back" depend on.
type FlowKey = (Pane, Target, Case);

/// A function of one number, chosen while the program runs.
type Curve = Box<dyn Fn(f64) -> f64>;

/// Numbers that glide when a setting changes, kept apart from the true ones.
#[derive(Default)]
struct Look {
    /// "any distribution" and "and back": the value axis's ends and the curve x = Q(u)
    /// at `CURVE_N` places of u; the density at `CURVE_N` places along the value axis
    /// (and the model's, in "and back"); the density axis's end.
    map: Glide,
    side: Glide,
    /// "sums": the sum's density and the bell's at `CURVE_N` places.
    sums: Glide,
    /// Ends of ranges: "flat" (the density's top), "the largest" (the piles' x range
    /// and top), "in order" (the humps' top).
    range: Glide,
    moving: bool,
}

/// How many points a gliding curve has.
const CURVE_N: usize = 241;
/// The u at place j of a curve x = Q(u): from just inside 0 to just inside 1.
fn curve_u(j: usize) -> f64 {
    (j as f64 + 0.5) / CURVE_N as f64
}

impl Uniform {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Uniform {
        let s = Settings {
            view: Pane::Make,
            target: Target::Humps,
            case: Case::Right,
            terms: 12,
            sorted: 7,
            kth: 3,
            many: 10,
            loose: false,
            lo: 2.0,
            hi: 8.0,
            die: false,
            faces: 6,
            seed: SEED,
        };
        let mut u = Uniform {
            sim: Sim::new(&s),
            s,
            probe: 0.3,
            look: Look::default(),
            labels: Default::default(),
            axes: Default::default(),
            canvas: None,
            holding: false,
            flow_cache: None,
            sums_cache: None,
        };
        u.set_up(OPENING);
        u
    }

    /// Set up one of the experiments in `TRIALS`: every setting its lesson depends on.
    fn set_up(&mut self, k: usize) {
        let view = TRIALS[k.min(TRIALS.len() - 1)].view;
        self.s = Settings {
            view,
            target: Target::Humps,
            case: Case::Right,
            terms: 12,
            sorted: 7,
            kth: 3,
            many: 10,
            loose: false,
            lo: 2.0,
            hi: 8.0,
            die: false,
            faces: 6,
            seed: SEED,
        };
        self.probe = 0.3;
        self.sim = Sim::new(&self.s);
        self.refresh();
    }

    /// Bring the run up to date with the settings: a new run when what it depends on
    /// has changed.
    fn refresh(&mut self) {
        self.s = self.s.kept();
        if self.sim.key != self.s.key() {
            self.sim = Sim::new(&self.s);
        }
    }

    /// Another run of the same picture, with new draws.
    fn new_draws(&mut self) {
        self.s.seed = self.s.seed.wrapping_add(1);
        self.refresh();
    }

    /// The run to its end at once.
    fn all_at_once(&mut self) {
        let s = self.s;
        self.sim.finish(&s);
    }

    fn running(&self) -> bool {
        self.sim.run.playing && self.sim.run.busy()
    }
}

// ----- the panel ---------------------------------------------------------------------------

impl Uniform {
    /// The key to the colours of the picture shown.
    fn key(&self) -> Vec<(Color, &'static str)> {
        let strip = (DATA, "cyan: uniform numbers from 0 to 1 (the strip at the top), what is made from them, and their histograms");
        match self.s.view {
            Pane::Shape => vec![
                strip,
                (TRUTH, r"green: the uniform density $1/(b - a)$ on $a$ to $b$ (drag its ends), its mean and one standard deviation either side; below, the average squared distance from the middle"),
                (OTHER, r"orange: the squared distance from the middle, $(x - m)^2$"),
            ],
            Pane::Make => vec![
                strip,
                (TRUTH, r"green: the distribution made: its quantile curve $x = Q(u)$, and its density $f$ standing sideways at the right"),
                (pal::WHITE, r"white: a $u$ of your choosing (drag it along the strip) and the $x = Q(u)$ it gives"),
            ],
            Pane::Under => vec![
                (DATA, "cyan: uniform numbers from 0 to 1, the points kept, and the histogram of where they lie across"),
                (TRUTH, r"green: the density the kept points follow"),
                (ALARM, "pink: the points thrown away, above the curve"),
                (pal::DIM, r"grey: the box, as tall as $M$"),
            ],
            Pane::Back => vec![
                (DATA, r"cyan: the data, and their cumulative values $u = F(x)$ under the model (the strip and the histogram under it)"),
                (ASSUMED, r"purple: the model: its density, its curve $x = Q(u)$, and the level 1 that a right model's values settle on"),
                (TRUTH, r"green: where the data really come from, and where the bars of $u$ settle"),
                (pal::WHITE, r"white: a $u$ of your choosing and the $x = Q(u)$ the model gives it"),
            ],
            Pane::Sums => vec![
                (DATA, "cyan: uniform numbers (the newest group lit), and the histogram of their sums"),
                (TRUTH, "green: the exact density of the sum (dots where its pieces join); in the small chart, the largest gap for each number of terms"),
                (OTHER, "orange, dashed: the bell with the same mean and variance"),
            ],
            Pane::Order => vec![
                (DATA, r"cyan: one sample, sorted; the histogram of the $k$-th smallest of many samples, and of all their gaps"),
                (TRUTH, r"green: the densities of the 1st to $n$-th smallest (the one followed lit), and the gaps' density and mean"),
                (OTHER, "orange: the gaps between the sorted numbers, and their average lengths over the samples"),
            ],
            Pane::Largest => vec![
                (DATA, r"cyan: one sample, $x = bu$"),
                (TRUTH, r"green: the upper end $b$ the estimates try to find"),
                (ALARM, r"pink: the largest value seen, the most likely $b$, always too low"),
                (ESTIMATE, r"yellow: $(n + 1)/n$ times the largest, right on average; thin, the likelihood of $b$"),
                (OTHER, "orange: twice the mean, right on average, but more spread out"),
            ],
        }
    }

    /// The numbers of the picture shown.
    fn numbers(&self, ui: &mut egui::Ui) {
        let s = &self.s;
        let sim = &self.sim;
        ui::readout(ui, "draws", format!("{} of {}", num_count(sim.landing().floor() as usize), num_count(sim.run.n)));
        match s.view {
            Pane::Shape => {
                let (a, b) = (s.lo, s.hi);
                if s.die {
                    let n = s.faces as f64;
                    ui::readout(ui, "faces", num_count(s.faces));
                    ui::readout(ui, "mean", num_short((n + 1.0) / 2.0, 3));
                    ui::readout(ui, r"variance $(n^2 - 1)/12$", num_sig((n * n - 1.0) / 12.0, 3));
                } else {
                    ui::readout(ui, r"height $1/(b - a)$", num_sig(1.0 / (b - a), 3));
                    ui::readout(ui, r"mean $(a + b)/2$", num_sig(0.5 * (a + b), 3));
                    ui::readout(ui, r"variance $(b - a)^2/12$", num_sig((b - a) * (b - a) / 12.0, 3));
                    ui::readout(ui, "standard deviation", num_sig((b - a) / 12f64.sqrt(), 3));
                    ui::readout(ui, r"entropy $\ln(b - a)$", format!("${}$", num_sig((b - a).ln(), 3)));
                }
                if let Some(v) = self.shape_sample_variance() {
                    ui::readout(ui, "these draws' mean squared distance", num_sig(v, 3));
                }
            }
            Pane::Make => {
                let u = self.probe;
                let x = s.target.quantile(u);
                ui::readout(ui, "distribution", s.target.word());
                ui::readout(ui, r"probe $u$", num(u, 3));
                ui::readout(ui, r"$x = Q(u)$", num_sig(x, 3));
                if !s.target.discrete() {
                    ui::readout(ui, r"density $f(x)$", num_sig(s.target.density(x), 3));
                }
            }
            Pane::Under => {
                let (kept, thrown) = self.under_counts();
                ui::readout(ui, r"box height $M$", num_sig(s.box_height(), 3));
                ui::readout(ui, "points kept", format!("{} of {}", num_count(kept), num_count(thrown)));
                if thrown > 0 {
                    ui::readout(ui, "share kept", num_sig(kept as f64 / thrown as f64, 3));
                }
                ui::readout(ui, r"on average $1/M$", num_sig(1.0 / s.box_height(), 3));
            }
            Pane::Back => {
                ui::readout(ui, "model", self.model_name());
                let (lo, hi) = self.back_ends();
                ui::readout(ui, r"share with $u < 0.05$", format!("{} (exactly {})", num(lo.0, 3), num(lo.1, 3)));
                ui::readout(ui, r"share with $u > 0.95$", format!("{} (exactly {})", num(hi.0, 3), num(hi.1, 3)));
            }
            Pane::Sums => {
                let n = s.terms as f64;
                ui::readout(ui, "terms $n$", num_count(s.terms));
                ui::readout(ui, r"variance of the sum $n/12$", num_sig(n / 12.0, 3));
                ui::readout(ui, "largest gap to the bell", num_sig(sum_gap(s.terms), 2));
            }
            Pane::Order => {
                let (n, k) = (s.sorted as f64, s.kth as f64);
                ui::readout(ui, r"$n$, $k$", format!("{}, {}", s.sorted, s.kth));
                ui::readout(ui, r"mean of the $k$-th, $k/(n + 1)$", num_sig(k / (n + 1.0), 3));
                if let Some(m) = self.kth_mean() {
                    ui::readout(ui, "  in these samples", num_sig(m, 3));
                }
                ui::readout(ui, r"mean gap $1/(n + 1)$", num_sig(1.0 / (n + 1.0), 3));
            }
            Pane::Largest => {
                ui::note(ui, r"Each estimate: its mean $\pm$ its standard deviation over samples of $n$, exactly, and in the samples drawn.");
                for (name, e) in [("largest", Estimate::Largest), (r"$(n + 1)/n \times$ largest", Estimate::Unbiased), ("twice the mean", Estimate::TwiceMean)] {
                    let (mean, sd) = e.exact(s.many);
                    ui::readout(ui, name, format!(r"${} \pm {}$", num_sig(mean, 3), num_sig(sd, 2)));
                    if let Some((m, d)) = self.measured(e) {
                        ui::readout(ui, "  in these samples", format!(r"${} \pm {}$", num_sig(m, 3), num_sig(d, 2)));
                    }
                }
            }
        }
    }

    fn model_name(&self) -> String {
        match self.s.case {
            Case::Right => r"normal, $\mu = 0$, $\sigma = 1$ (right)".to_string(),
            Case::Narrow => format!(r"normal, $\sigma = {}$ (too narrow)", num_short(NARROW_SD, 2)),
            Case::Wide => format!(r"normal, $\sigma = {}$ (too wide)", num_short(WIDE_SD, 2)),
            Case::Shifted => format!(r"normal, $\mu = {}$ (shifted)", num_short(SHIFT, 2)),
            Case::Count => format!(r"Poisson, mean {} (right)", num_short(COUNT_MEAN, 2)),
        }
    }
}

impl Scene for Uniform {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        self.running() || self.look.moving || self.holding
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("buttons over the picture: click    white dots: drag    a hump of \"in order\": click to follow it")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"A uniform number on an interval is as likely to be in any one stretch of it as in any other of the same length: its density is flat. It looks like the dullest of all distributions. Yet it is the one all the others are made from (a computer's random numbers are uniform from 0 to 1), and the one a right model turns its data back into. The strip at the top of the picture is always made of numbers from 0 to 1.",
        );
        ui::equation(ui, r"f(x) = \frac{1}{b - a} \text{ on } a \le x \le b, \quad \text{mean } \frac{a + b}{2}, \quad \text{variance } \frac{(b - a)^2}{12}");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The picture");
        let mut which = Pane::ALL.iter().position(|v| *v == self.s.view).unwrap_or(0);
        let words: Vec<&str> = Pane::ALL.iter().map(|v| v.word()).collect();
        if ui::choice(ui, &words, &mut which) {
            self.s.view = Pane::ALL[which.min(Pane::ALL.len() - 1)];
        }
        match self.s.view {
            Pane::Shape => {
                let mut die = self.s.die as usize;
                if ui::choice(ui, &["a density", "a die"], &mut die) {
                    self.s.die = die == 1;
                }
                if self.s.die {
                    ui::slider_int(ui, "faces $n$", &mut self.s.faces, 2..=MOST_FACES);
                    ui::note(ui, r"A die with faces 1 to $n$ has variance $(n^2 - 1)/12$: $1/12$ less than the flat density as wide as its $n$ faces, from $1/2$ to $n + 1/2$, whose variance is $n^2/12$.");
                } else {
                    let (mut a, mut b) = (self.s.lo as f32, self.s.hi as f32);
                    if ui::slider(ui, "lower end $a$", &mut a, 0.0..=9.5) {
                        self.s.lo = a as f64;
                    }
                    if ui::slider(ui, "upper end $b$", &mut b, 0.5..=10.0) {
                        self.s.hi = b as f64;
                    }
                    ui::note(ui, r"Or drag the white dots. The squared distance from the middle $m$ is a parabola, $h^2$ at the ends ($h = (b - a)/2$); its average over the interval is a third of that, $h^2/3 = (b - a)^2/12$: the 12.");
                }
            }
            Pane::Make => {
                let mut t = Target::ALL.iter().position(|t| *t == self.s.target).unwrap_or(0);
                let words: Vec<&str> = Target::ALL.iter().map(|t| t.word()).collect();
                if ui::choice(ui, &words, &mut t) {
                    self.s.target = Target::ALL[t.min(Target::ALL.len() - 1)];
                }
                ui::note(ui, r"The bell is the standard normal; the exponential has rate 1, so $Q(u) = -\ln(1 - u)$, and since $1 - u$ is as uniform as $u$, $-\ln u$ is exponential too; the count is a Poisson count with mean 3, whose $Q(u)$ is the least whole number $k$ with $F(k) \ge u$.");
            }
            Pane::Under => {
                let mut loose = self.s.loose as usize;
                if ui::choice(ui, &["box as tall as the peak", "twice as tall"], &mut loose) {
                    self.s.loose = loose == 1;
                }
                ui::note(ui, r"The share kept is the area under the curve, 1, over the box's, $M$ (its width is 1): the taller the box, the more points are thrown away.");
            }
            Pane::Back => {
                let mut c = Case::ALL.iter().position(|c| *c == self.s.case).unwrap_or(0);
                let words: Vec<&str> = Case::ALL.iter().map(|c| c.word()).collect();
                if ui::choice(ui, &words, &mut c) {
                    self.s.case = Case::ALL[c.min(Case::ALL.len() - 1)];
                }
                ui::note(ui, r"The data are standard normal (or, for the count, Poisson with mean 3). For a count, $F(X)$ takes only the values $F(0), F(1), \ldots$, each with the chance of its count, so even the right model's values pile up in spikes.");
            }
            Pane::Sums => {
                ui::slider_int(ui, "numbers added $n$", &mut self.s.terms, 1..=MOST_TERMS);
            }
            Pane::Order => {
                ui::slider_int(ui, "numbers sorted $n$", &mut self.s.sorted, 2..=MOST_SORTED);
                let most = self.s.sorted;
                ui::slider_int(ui, "the $k$-th smallest", &mut self.s.kth, 1..=most);
            }
            Pane::Largest => {
                ui::slider_int_log(ui, "sample size $n$", &mut self.s.many, 2..=MOST_MANY);
            }
        }
        ui.horizontal(|ui| {
            let word = if self.running() {
                "pause"
            } else if self.sim.run.busy() {
                "play"
            } else {
                "again"
            };
            if ui.button(ui::label_text(ui, word, 12.5, None, false)).clicked() {
                self.play_or_pause();
            }
            if ui.button(ui::label_text(ui, "new draws", 12.5, None, false)).clicked() {
                self.new_draws();
            }
            if ui.button(ui::label_text(ui, "all at once", 12.5, None, false)).clicked() {
                self.all_at_once();
            }
        });
        ui::note(ui, "Each run makes its draws one at a time at first, then faster and faster. Every number shown is simulated, from a seed.");
        self.refresh();

        ui::section(ui, "Reading the picture");
        ui::key(ui, &self.key());

        ui::section(ui, "Words");
        ui::term(ui, "Uniform:", r"every value from $a$ to $b$ equally likely: a flat density $1/(b - a)$. On 0 to 1, the computer's random numbers.");
        ui::term(ui, "Cumulative curve:", r"$F(x) = P(X \le x)$, the share of the distribution up to $x$.");
        ui::term(ui, "Quantile function:", r"$Q(u)$, the $x$ with $F(x) = u$: the cumulative curve read the other way (for a count, the least whole number $k$ with $F(k) \ge u$).");
        ui::term(ui, "Mixture:", "a distribution made by first choosing one of several at random, then drawing from it.");
        ui::term(ui, "Accept and reject:", "making draws from a density by throwing points evenly into a box round its curve and keeping those under it.");
        ui::term(ui, "Probability integral transform:", r"$U = F(X)$. If $X$ is continuous and $F$ is its own cumulative curve, $U$ is uniform on 0 to 1.");
        ui::term(ui, "Order statistic:", r"the $k$-th smallest of $n$ numbers.");
        ui::term(ui, r"$\mathrm{Beta}(a, b)$:", r"the distribution on 0 to 1 whose density is proportional to $x^{a - 1}(1 - x)^{b - 1}$.");
        ui::term(ui, "Bell:", r"the normal distribution; the standard bell has mean 0 and standard deviation 1.");
        ui::term(ui, "$p$-value:", "the chance, if the null hypothesis is true, of a result at least as far from it as the one seen.");
        ui::term(ui, "Gap:", r"the distance between two neighbours of a sorted sample (also called a spacing), or from an end of the interval to the nearest.");
        ui::term(ui, "Unbiased:", "right on average: the average of the estimate over many samples is the true value.");
        ui::term(ui, "Most likely value (maximum likelihood):", "the parameter under which the data seen are most probable.");
        ui::term(ui, "Entropy:", r"how unpredictable a distribution is, $-E[\ln f(X)]$: for the uniform on $a$ to $b$, $\ln(b - a)$, the largest of any density on that interval.");

        ui::section(ui, "Numbers");
        self.numbers(ui);
        ui::see_also(
            ui,
            &[
                ("distributions", "the quantile curve of every distribution"),
                ("beta", r"the beta distribution, the $k$-th smallest's"),
                ("exponential", r"the exponential, $-\ln u$"),
                ("clt", "sums of many: the central limit theorem"),
                ("pvalues", r"$p$-values, uniform when nothing is going on"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        self.draw(f);
    }
}

// ----- what the numbers come to ------------------------------------------------------------

/// The three estimates of the upper end in "the largest".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Estimate {
    /// The largest value seen: the most likely upper end.
    Largest,
    /// (n + 1)/n times it: right on average.
    Unbiased,
    /// Twice the sample's mean: right on average too.
    TwiceMean,
}

impl Estimate {
    const ALL: [Estimate; 3] = [Estimate::Largest, Estimate::Unbiased, Estimate::TwiceMean];

    fn color(self) -> Color {
        match self {
            Estimate::Largest => ALARM,
            Estimate::Unbiased => ESTIMATE,
            Estimate::TwiceMean => OTHER,
        }
    }

    /// Its value from a draw's largest and twice its mean, for samples of n.
    fn of(self, largest: f64, twice_mean: f64, n: usize) -> f64 {
        match self {
            Estimate::Largest => largest,
            Estimate::Unbiased => largest * (n as f64 + 1.0) / n as f64,
            Estimate::TwiceMean => twice_mean,
        }
    }

    /// Its mean and standard deviation over samples of n from 0 to `TOP`, exactly:
    /// the largest has mean nb/(n + 1) and variance nb²/((n + 1)²(n + 2)); twice the mean,
    /// mean b and variance b²/(3n).
    fn exact(self, n: usize) -> (f64, f64) {
        self.exact_at(n as f64)
    }

    /// The same for any n of 1 or more (for a smooth curve against n).
    fn exact_at(self, n: f64) -> (f64, f64) {
        let (n, b) = (n.max(1.0), TOP);
        match self {
            Estimate::Largest => (n * b / (n + 1.0), b * (n / ((n + 1.0) * (n + 1.0) * (n + 2.0))).sqrt()),
            Estimate::Unbiased => (b, b / (n * (n + 2.0)).sqrt()),
            Estimate::TwiceMean => (b, b / (3.0 * n).sqrt()),
        }
    }

    /// Its density at v, exactly: the largest's cdf is (v/b)ⁿ; twice the mean is 2b/n
    /// times an Irwin–Hall sum of n.
    fn density(self, v: f64, n: usize) -> f64 {
        let (nf, b) = (n as f64, TOP);
        let largest = |v: f64| if (0.0..=b).contains(&v) { nf / b * (v / b).powf(nf - 1.0) } else { 0.0 };
        match self {
            Estimate::Largest => largest(v),
            Estimate::Unbiased => {
                let c = (nf + 1.0) / nf;
                largest(v / c) / c
            }
            Estimate::TwiceMean => {
                let scale = 2.0 * b / nf;
                IrwinHall { n: n as u32 }.density(v / scale) / scale
            }
        }
    }
}

/// The largest gap between the cumulative curves of the sum of n uniform numbers and
/// the normal with its mean and variance (worked out once for each n).
fn sum_gap(n: usize) -> f64 {
    static GAPS: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    let gaps = GAPS.get_or_init(|| {
        (1..=MOST_TERMS)
            .map(|n| {
                let nf = n as f64;
                laws::largest_cdf_gap(&IrwinHall { n: n as u32 }, &Dist::Normal { mean: nf / 2.0, sd: (nf / 12.0).sqrt() }).0
            })
            .collect()
    });
    gaps.get(n.clamp(1, MOST_TERMS) - 1).copied().unwrap_or(f64::NAN)
}

impl Uniform {
    fn play_or_pause(&mut self) {
        if self.running() {
            self.sim.run.playing = false;
        } else if self.sim.run.busy() {
            self.sim.run.playing = true;
        } else {
            // (again: the same draws, from the start)
            self.sim = Sim::new(&self.s);
        }
    }

    /// The draws landed whole.
    fn landed(&self) -> usize {
        (self.sim.landing().floor() as usize).min(self.sim.len())
    }

    /// "flat": the mean squared distance from the middle of the draws landed.
    fn shape_sample_variance(&self) -> Option<f64> {
        let n = self.landed();
        if n == 0 {
            return None;
        }
        let s = &self.s;
        let sq: f64 = if s.die {
            let m = (s.faces as f64 + 1.0) / 2.0;
            self.sim.x[..n].iter().map(|u| face(*u, s.faces) - m).map(|d| d * d).sum()
        } else {
            let (a, b) = (s.lo, s.hi);
            let m = 0.5 * (a + b);
            self.sim.x[..n].iter().map(|u| a + (b - a) * u - m).map(|d| d * d).sum()
        };
        Some(sq / n as f64)
    }

    /// "under a curve": the points kept and thrown, of those landed.
    fn under_counts(&self) -> (usize, usize) {
        let n = self.landed().min(self.sim.y.len());
        (self.sim.y[..n].iter().filter(|k| **k > 0.5).count(), n)
    }

    /// "and back": the shares of u below 0.05 and above 0.95, measured (of those landed)
    /// and exactly.
    fn back_ends(&self) -> ((f64, f64), (f64, f64)) {
        let n = self.landed();
        let us = &self.sim.us[..n.min(self.sim.us.len())];
        let share = |keep: &dyn Fn(f64) -> bool| if n == 0 { f64::NAN } else { us.iter().filter(|u| keep(**u)).count() as f64 / n as f64 };
        let case = self.s.case;
        ((share(&|u| u < 0.05), case.share_between(0.0, 0.05)), (share(&|u| u > 0.95), case.share_between(0.95, 1.0)))
    }

    /// "in order": the mean of the k-th smallest over the samples landed.
    fn kth_mean(&self) -> Option<f64> {
        let n = self.landed();
        let k = self.s.kth - 1;
        (n > 0).then(|| (0..n).map(|i| self.sim.of(i).get(k).copied().unwrap_or(0.0)).sum::<f64>() / n as f64)
    }

    /// "in order": the mean length of each of the n + 1 gaps over the samples landed.
    fn gap_means(&self) -> Vec<f64> {
        let (n, count) = (self.s.sorted, self.landed());
        let mut sums = vec![0.0; n + 1];
        for i in 0..count {
            each_gap(self.sim.of(i), |j, g| {
                if let Some(s) = sums.get_mut(j) {
                    *s += g;
                }
            });
        }
        sums.iter().map(|s| if count > 0 { s / count as f64 } else { 0.0 }).collect()
    }

    /// "the largest": the mean and standard deviation of an estimate over the samples
    /// landed (two at least).
    fn measured(&self, e: Estimate) -> Option<(f64, f64)> {
        let n = self.landed().min(self.sim.y.len());
        if n < 2 {
            return None;
        }
        let v: Vec<f64> = (0..n).map(|i| e.of(self.sim.x[i], self.sim.y[i], self.s.many)).collect();
        let mean = v.iter().sum::<f64>() / n as f64;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1) as f64;
        Some((mean, var.sqrt()))
    }
}

/// The face of a die of n faces that a uniform number u gives: 1 to n.
fn face(u: f64, n: usize) -> f64 {
    ((u * n as f64).floor() + 1.0).min(n as f64)
}

/// The n + 1 gaps of a sorted sample from 0 to 1, the two at the ends included.
#[cfg(test)]
fn gaps_of(sorted: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(sorted.len() + 1);
    each_gap(sorted, |_, g| out.push(g));
    out
}

/// Each of the n + 1 gaps of a sorted sample from 0 to 1 in turn, with its place (0 from
/// 0 to the smallest, n from the largest to 1).
fn each_gap(sorted: &[f64], mut each: impl FnMut(usize, f64)) {
    let mut last = 0.0;
    for (j, &v) in sorted.iter().enumerate() {
        each(j, v - last);
        last = v;
    }
    each(sorted.len(), 1.0 - last);
}

// ----- the layout --------------------------------------------------------------------------

/// Where the parts common to every picture go in a window: the tabs, the buttons of the
/// run and of the picture's options, the strip's title and its band, the area left for
/// the picture's charts, and the line of numbers at the foot.
struct Layout {
    size: Vec2,
    narrow: bool,
    text: f32,
    small: f32,
    tabs: Vec<Rect>,
    run: [Rect; 2],
    /// The row of the picture's own buttons: from x0 to x1 at y.
    options: (f32, f32, f32),
    button_h: f32,
    head_y: f32,
    strip_y: (f32, f32),
    area: Rect,
    foot: Rect,
}

impl Layout {
    fn of(f: &Frame) -> Layout {
        let size = f.view_size().max(Vec2::splat(1.0));
        let narrow = size.x < 760.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (12.5, 11.5) };
        let margin = if narrow { 10.0 } else { 22.0 };
        let top = f.top_inset.max(0.0) + if narrow { 8.0 } else { 12.0 };
        let (x0, x1) = (margin, (size.x - margin).max(margin + 1.0));
        let button_h = if narrow { 24.0 } else { 26.0 };
        let words: Vec<&str> = Pane::ALL.iter().map(|v| v.word()).collect();
        let run_words = ["❚❚ pause", "new draws"];
        let run_w = [f.text_size(run_words[0], text).x + 18.0, f.text_size(run_words[1], text).x + 18.0];
        let one_row = plot::button_row(f, &words, x0, top, button_h, text, 6.0);
        let row_end = one_row.last().map_or(x0, |r| r.1.x);
        let (tabs, mut y, run);
        if !narrow && row_end + 16.0 + run_w[0] + run_w[1] + 6.0 <= x1 {
            tabs = one_row;
            let r1 = (Vec2::new(x1 - run_w[1], top), Vec2::new(x1, top + button_h));
            let r0 = (Vec2::new(r1.0.x - 6.0 - run_w[0], top), Vec2::new(r1.0.x - 6.0, top + button_h));
            run = [r0, r1];
            y = top + button_h + 8.0;
        } else {
            let mut t = plot::even_row(4, x0, x1, top, button_h, 5.0);
            t.extend(plot::even_row(3, x0, x1, top + button_h + 5.0, button_h, 5.0));
            tabs = t;
            y = top + 2.0 * (button_h + 5.0) + 3.0;
            // the run's buttons at the end of the options' row
            let (w0, w1) = (f.text_size("❚❚", text).x + 18.0, f.text_size("new", text).x + 18.0);
            let r1 = (Vec2::new(x1 - w1, y), Vec2::new(x1, y + button_h));
            let r0 = (Vec2::new(r1.0.x - 5.0 - w0, y), Vec2::new(r1.0.x - 5.0, y + button_h));
            run = [r0, r1];
        }
        let options_end = if run[0].0.y >= y - 0.5 { run[0].0.x - 10.0 } else { x1 };
        let options = (x0, options_end, y);
        y += button_h + if narrow { 10.0 } else { 14.0 };
        let head_y = y;
        let strip_y = (y + small + 6.0, y + small + 6.0 + if narrow { 30.0 } else { 38.0 });
        let foot_lines = if narrow { 2.0 } else { 1.0 };
        let foot = (Vec2::new(x0, size.y - 8.0 - foot_lines * (small + 4.0)), Vec2::new(x1, size.y - 6.0));
        let area = (Vec2::new(x0, strip_y.1 + 12.0), Vec2::new(x1, (foot.0.y - 6.0).max(strip_y.1 + 13.0)));
        Layout { size, narrow, text, small, tabs, run, options, button_h, head_y, strip_y, area, foot }
    }

    fn strip(&self, x0: f32, x1: f32) -> Rect {
        (Vec2::new(x0, self.strip_y.0), Vec2::new(x1.max(x0 + 1.0), self.strip_y.1))
    }
}

// ----- drawing helpers ---------------------------------------------------------------------

// The kinds of line drawn (see `plot::hold`), each with a count of its own.
/// A picture's main curve.
const K_MAIN: u8 = OWN;
/// Its second and third.
const K_SECOND: u8 = OWN + 1;
const K_THIRD: u8 = OWN + 2;
/// The row of humps of "in order" (as many as are sorted).
const K_HUMPS: u8 = OWN + 3;
/// Leaders of labels.
const K_LEADERS: u8 = OWN + 4;
/// The probe's lines, and the marks of "flat".
const K_PROBE: u8 = OWN + 5;
/// Marks whose number changes with a setting.
const K_MARKS: u8 = OWN + 6;
/// The small charts' lines.
const K_SMALL: u8 = OWN + 7;

fn hold(f: &mut Frame) {
    plot::hold(f, &[AXES, CURVES, MARKS, plot::BUTTONS, K_MAIN, K_SECOND, K_THIRD, K_HUMPS, K_LEADERS, K_PROBE, K_MARKS, K_SMALL], &[MARKS, K_MARKS], &[]);
}

// The axes kept from frame to frame, by place.
const A_X: usize = 0;
const A_Y: usize = 1;
const A_X2: usize = 2;
const A_Y2: usize = 3;
const A_X3: usize = 4;
const A_Y3: usize = 5;

// The label sets, by chart.
const L_ONE: usize = 0;
const L_TWO: usize = 1;
const L_THREE: usize = 2;

/// A filled disc on the screen over the charts: triangles, which `eidos motion` does not
/// follow (for dots that come and go many at a time).
fn blob(f: &mut Frame, at: Vec2, radius: f32, color: Color) {
    if !(at.is_finite() && radius > 0.0) || color.0[3] == 0 {
        return;
    }
    let k = if radius < 2.5 { 6 } else { 12 };
    let c = f.hud_at(2, at);
    let mut rim = [Vec3::ZERO; 12];
    for (j, r) in rim.iter_mut().enumerate().take(k) {
        *r = f.hud_at(2, at + Vec2::from_angle(j as f32 * TAU / k as f32) * radius);
    }
    for j in 0..k {
        f.dl.tris_alpha.tri(c, rim[j], rim[(j + 1) % k], color);
    }
}

/// A thin straight streak from a to b (a filled quad: not followed by `eidos motion`).
fn streak(f: &mut Frame, a: Vec2, b: Vec2, width: f32, color: Color) {
    let d = b - a;
    if !(a.is_finite() && b.is_finite()) || d.length() < 1e-3 {
        return;
    }
    let n = Vec2::new(-d.y, d.x).normalize() * (0.5 * width);
    let c = [a + n, b + n, b - n, a - n].map(|p| f.hud_at(2, p));
    f.dl.tris_alpha.quad(c[0], c[1], c[2], c[3], color);
}

/// A bar lying on its side in a chart whose y axis holds the values and whose x axis a
/// density: from value v0 to v1, reaching out to `len`.
fn side_bar(f: &mut Frame, p: &Plot, v0: f64, v1: f64, len: f64, gap: f32, color: Color) {
    if p.tiny() || !(v0.is_finite() && v1.is_finite() && len.is_finite()) || len <= 0.0 {
        return;
    }
    let (min, max) = p.rect;
    let (top, bottom) = (p.px_y(v0.max(v1)).max(min.y), p.px_y(v0.min(v1)).min(max.y));
    let (top, bottom) = if bottom - top > 2.0 * gap + 1.0 { (top + gap, bottom - gap) } else { (top, bottom) };
    let (left, right) = (min.x, p.px_x(len).min(max.x));
    if right > left && bottom > top {
        plot::fill(f, (Vec2::new(left, top), Vec2::new(right, bottom)), color);
    }
}

/// A height for draw i in a strip, from 0 to 1, the same in every frame.
fn jitter(i: usize) -> f32 {
    let mut x = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// The ease of a fall: slow at first, faster as it goes.
fn eased(t: f64) -> f32 {
    let t = t.clamp(0.0, 1.0) as f32;
    t * t
}

/// The chart's dark backing, as the course's charts have it, and its title.
fn chart(f: &mut Frame, p: &Plot, title: &str, size: f32) {
    if p.tiny() {
        return;
    }
    p.backing(f, 38.0, 30.0, 34.0, 8.0);
    p.title(f, title, size);
}

/// A number written for a sentence on the picture: three figures.
fn n3(v: f64) -> String {
    num_sig(v, 3)
}

// ----- the frame ---------------------------------------------------------------------------

impl Uniform {
    fn draw(&mut self, f: &mut Frame) {
        hold(f);
        let lay = Layout::of(f);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.size.x < 160.0 || lay.size.y < 160.0;
        let snap = self.canvas != Some(lay.size);
        if !tiny {
            self.canvas = Some(lay.size);
            self.buttons(f, &lay);
        }
        self.refresh();
        self.sim.run.advance(f.dt);
        let s = self.s;
        self.sim.catch_up(&s, 1500);
        self.look.moving = self.follow(f.real_dt, snap);
        self.holding = false;
        if tiny {
            return;
        }
        match self.s.view {
            Pane::Shape => self.draw_shape(f, &lay),
            Pane::Make | Pane::Back => self.draw_flow(f, &lay),
            Pane::Under => self.draw_under(f, &lay),
            Pane::Sums => self.draw_sums(f, &lay),
            Pane::Order => self.draw_order(f, &lay),
            Pane::Largest => self.draw_largest(f, &lay),
        }
        // (in a window too small for the charts, the line under them is left out too)
        if lay.foot.0.y > lay.strip_y.1 + 60.0 {
            let foot = self.foot();
            wrapped_px(f, lay.foot.0, lay.foot.1.x - lay.foot.0.x, &foot, lay.small, pal::DIM);
        }
    }

    /// The buttons over the picture: the tabs, the run's, and the picture's own options.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        for (i, r) in lay.tabs.iter().enumerate().take(Pane::ALL.len()) {
            let v = Pane::ALL[i];
            if plot::button(f, *r, v.word(), lay.text, self.s.view == v) {
                self.s.view = v;
            }
        }
        let word = if lay.narrow {
            if self.running() {
                "❚❚"
            } else {
                "▶"
            }
        } else if self.running() {
            "❚❚ pause"
        } else if self.sim.run.busy() {
            "▶ play"
        } else {
            "▶ again"
        };
        if plot::button(f, lay.run[0], word, lay.text, false) {
            self.play_or_pause();
        }
        if plot::button(f, lay.run[1], if lay.narrow { "new" } else { "new draws" }, lay.text, false) {
            self.new_draws();
        }
        let (x0, x1, y) = lay.options;
        let (lead, words, on): (&str, Vec<String>, usize) = match self.s.view {
            Pane::Shape => ("", vec!["a density".into(), "a die".into()], self.s.die as usize),
            Pane::Make => ("", Target::ALL.iter().map(|t| t.word().to_string()).collect(), Target::ALL.iter().position(|t| *t == self.s.target).unwrap_or(0)),
            Pane::Under => ("", vec!["box as tall as the peak".into(), "twice as tall".into()], self.s.loose as usize),
            Pane::Back => (
                if lay.narrow { "" } else { "model:" },
                Case::ALL.iter().map(|c| if lay.narrow { c.short() } else { c.word() }.to_string()).collect(),
                Case::ALL.iter().position(|c| *c == self.s.case).unwrap_or(0),
            ),
            Pane::Sums => ("added:", (1..=MOST_TERMS).map(|n| n.to_string()).collect(), self.s.terms - 1),
            Pane::Order => ("sorted:", ORDER_CHOICES.iter().map(|n| n.to_string()).collect(), ORDER_CHOICES.iter().position(|n| *n == self.s.sorted).unwrap_or(usize::MAX)),
            Pane::Largest => (if lay.narrow { "size:" } else { "sample size:" }, LARGEST_CHOICES.iter().map(|n| n.to_string()).collect(), LARGEST_CHOICES.iter().position(|n| *n == self.s.many).unwrap_or(usize::MAX)),
        };
        let mut x = x0;
        if !lead.is_empty() {
            f.text_px(Vec2::new(x, y + 0.5 * lay.button_h), lead, lay.text, pal::DIM, Align2::LEFT_CENTER);
            x += f.text_size(lead, lay.text).x + 8.0;
        }
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        // (numbers share the row evenly; words take what they need, and if they do not
        // fit, share it evenly too)
        let natural = plot::button_row(f, &refs, x, y, lay.button_h, lay.text, 5.0);
        let rects = if natural.last().is_some_and(|r| r.1.x > x1) || refs.iter().all(|w| w.len() <= 3) {
            let k = refs.len();
            let most = if refs.iter().all(|w| w.len() <= 3) { (x1 - x).min(k as f32 * 44.0) } else { x1 - x };
            plot::even_row(k, x, x + most.max(k as f32 * 8.0), y, lay.button_h, if lay.narrow { 3.0 } else { 5.0 })
        } else {
            natural
        };
        for (i, r) in rects.iter().enumerate() {
            if plot::button(f, *r, refs[i], lay.text, i == on) {
                self.choose(i);
            }
        }
    }

    /// The i-th of the picture's own options.
    fn choose(&mut self, i: usize) {
        let s = &mut self.s;
        match s.view {
            Pane::Shape => s.die = i == 1,
            Pane::Make => s.target = Target::ALL[i.min(Target::ALL.len() - 1)],
            Pane::Under => s.loose = i == 1,
            Pane::Back => s.case = Case::ALL[i.min(Case::ALL.len() - 1)],
            Pane::Sums => s.terms = i + 1,
            Pane::Order => {
                let was = s.sorted;
                s.sorted = ORDER_CHOICES[i.min(ORDER_CHOICES.len() - 1)];
                // (the same share of the way along)
                s.kth = ((s.kth as f64 / (was + 1) as f64 * (s.sorted + 1) as f64).round() as usize).clamp(1, s.sorted);
            }
            Pane::Largest => s.many = LARGEST_CHOICES[i.min(LARGEST_CHOICES.len() - 1)],
        }
        self.refresh();
    }

    /// The line of numbers at the foot of the picture.
    fn foot(&self) -> String {
        let s = &self.s;
        match s.view {
            Pane::Shape => {
                if s.die {
                    let n = s.faces as f64;
                    format!(r"A die with faces 1 to $n = {}$: variance $(n^2 - 1)/12 = {}$, $1/12$ less than the {} of a flat density as wide as its faces, from $1/2$ to $n + 1/2$.", s.faces, n3((n * n - 1.0) / 12.0), n3(n * n / 12.0))
                } else {
                    format!(r"Of all densities on $a$ to $b$, the uniform has the largest entropy, $\ln(b - a) = {}$: it is the least predictable, though not the most spread out by standard deviation.", n3((s.hi - s.lo).ln()))
                }
            }
            Pane::Make => match s.target {
                Target::Count => r"A staircase: every $u$ on a step gives that step's count, so each count comes out with its step's width as its chance.".to_string(),
                Target::Exponential => r"$x = -\ln(1 - u)$: exponential with rate 1. Where the curve is steep, the draws spread thin.".to_string(),
                _ => r"Where the curve is flat, many $u$ land close together: its slope at $u$ is $1/f(x)$.".to_string(),
            },
            Pane::Under => {
                let (kept, thrown) = self.under_counts();
                let average = format!(r"On average a share $1/M = {}$ is kept: the area under the curve, 1, over the box's, $M = {}$.", n3(1.0 / s.box_height()), n3(s.box_height()));
                if thrown > 0 {
                    format!(r"Kept {} of {} points: {}. {average}", num_count(kept), num_count(thrown), n3(kept as f64 / thrown as f64))
                } else {
                    average
                }
            }
            Pane::Back => match s.case {
                Case::Right => r"The right model: the data's values $u = F(x)$ are uniform, and the bars stand level at 1.".to_string(),
                Case::Narrow => r"Too narrow: its tails are too light, so too many data fall far out in them, and too many $u$ near 0 and 1.".to_string(),
                Case::Wide => r"Too wide: its tails are too heavy, so too few data reach them, and the $u$ crowd the middle.".to_string(),
                Case::Shifted => r"Shifted up: most data fall below the model's middle, and the $u$ slope down from 0 to 1.".to_string(),
                Case::Count => r"A count, with the right model: $F(X)$ takes only the values $F(0), F(1), \ldots$, each with the chance of its count. Not uniform.".to_string(),
            },
            Pane::Sums => format!(r"The sum of {} uniform numbers, less {}: its largest gap to the bell's cumulative curve is {}.", s.terms, num_short(0.5 * s.terms as f64, 2), num_sig(sum_gap(s.terms), 2)),
            Pane::Order => {
                let means = self.gap_means();
                let (lo, hi) = means.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &m| (a.min(m), b.max(m)));
                if self.landed() > 0 {
                    format!(r"Every gap has mean $1/(n + 1) = {}$; over these {} samples they average from {} to {}.", n3(1.0 / (s.sorted + 1) as f64), num_count(self.landed()), n3(lo), n3(hi))
                } else {
                    format!(r"Every gap has mean $1/(n + 1) = {}$.", n3(1.0 / (s.sorted + 1) as f64))
                }
            }
            Pane::Largest => {
                let (m, sd) = Estimate::Unbiased.exact(s.many);
                let (_, sd2) = Estimate::TwiceMean.exact(s.many);
                format!(r"Both $(n + 1)/n \times$ largest and twice the mean average {}; their spreads are {} and {}.", n3(m), n3(sd), n3(sd2))
            }
        }
    }

    /// The gliding numbers brought `dt` seconds nearer to the settings' (at once with
    /// `snap`). Says whether any is still on its way.
    fn follow(&mut self, dt: f32, snap: bool) -> bool {
        let dt = if snap { 1e3 } else { dt };
        let (map, side) = self.flow_goals();
        let mut moving = self.look.map.follow(&map, dt, false);
        moving |= self.look.side.follow(&side, dt, false);
        let (sums, range) = (self.sums_goal(), self.range_goal());
        moving |= self.look.sums.follow(&sums, dt, false);
        moving |= self.look.range.follow(&range, dt, false);
        moving
    }
}

/// The sample sizes of "in order" and "the largest" on the picture's buttons.
const ORDER_CHOICES: [usize; 6] = [2, 3, 5, 7, 10, 20];
const LARGEST_CHOICES: [usize; 6] = [2, 5, 10, 20, 50, 100];

// ----- the gliding curves' goals -----------------------------------------------------------

/// The value axis of "any distribution" and "and back".
fn flow_range(s: &Settings) -> [f64; 2] {
    if s.view == Pane::Back {
        s.case.range()
    } else {
        s.target.range()
    }
}

/// The value at place j of the `CURVE_N` along a value axis.
fn along(range: [f64; 2], j: usize) -> f64 {
    range[0] + (range[1] - range[0]) * j as f64 / (CURVE_N - 1) as f64
}

/// A count's probability as a density in bars of width 1 about each whole number.
fn as_steps(law: &AnyLaw, v: f64) -> f64 {
    let k = v.round();
    if k >= 0.0 {
        law.density(k)
    } else {
        0.0
    }
}

impl Uniform {
    /// "any distribution" and "and back": the curve x = Q(u) with the value axis's ends
    /// ([lo, hi, Q at each place]), and the densities along the value axis with the
    /// density axis's end ([end, the made or true density at each place, the model's]).
    /// Other pictures: as they are shown (nothing glides).
    fn flow_goals(&mut self) -> (Vec<f32>, Vec<f32>) {
        let s = self.s;
        if !matches!(s.view, Pane::Make | Pane::Back) {
            return (self.look.map.shown.clone(), self.look.side.shown.clone());
        }
        let key = (s.view, s.target, if s.view == Pane::Back { s.case } else { Case::Right });
        if let Some((k, map, side)) = &self.flow_cache {
            if *k == key {
                return (map.clone(), side.clone());
            }
        }
        let range = flow_range(&s);
        let reach = |v: f64| v.max(range[0] - 50.0).min(range[1] + 50.0) as f32;
        let (quantile, density, model): (Curve, Curve, Curve) = if s.view == Pane::Back {
            let (truth, model) = (s.case.truth(), s.case.model());
            if s.case == Case::Count {
                (Box::new(move |u| model.quantile(u)), Box::new(move |v| as_steps(&truth, v)), Box::new(move |v| as_steps(&model, v)))
            } else {
                (Box::new(move |u| model.quantile(u)), Box::new(move |v| truth.density(v)), Box::new(move |v| model.density(v)))
            }
        } else {
            let t = s.target;
            match t.law() {
                Some(law) if t.discrete() => (Box::new(move |u| t.quantile(u)), Box::new(move |v| as_steps(&law, v)), Box::new(move |v| as_steps(&law, v))),
                _ => (Box::new(move |u| t.quantile(u)), Box::new(move |v| t.density(v)), Box::new(move |v| t.density(v))),
            }
        };
        let mut map = vec![range[0] as f32, range[1] as f32];
        map.extend((0..CURVE_N).map(|j| reach(quantile(curve_u(j)))));
        let f: Vec<f32> = (0..CURVE_N).map(|j| density(along(range, j)) as f32).collect();
        let g: Vec<f32> = (0..CURVE_N).map(|j| model(along(range, j)) as f32).collect();
        let most = f.iter().chain(&g).copied().filter(|v| v.is_finite()).fold(0.0f32, f32::max);
        let mut side = vec![(most * 1.25).max(0.05)];
        side.extend(f.iter().map(|v| if v.is_finite() { *v } else { 0.0 }));
        side.extend(g.iter().map(|v| if v.is_finite() { *v } else { 0.0 }));
        self.flow_cache = Some((key, map.clone(), side.clone()));
        (map, side)
    }

    /// "sums": the sum's density less half the terms and the bell's, at `CURVE_N`
    /// places each across `SUMS_RANGE`.
    fn sums_goal(&mut self) -> Vec<f32> {
        if self.s.view != Pane::Sums {
            return self.look.sums.shown.clone();
        }
        let n = self.s.terms;
        if let Some((k, v)) = &self.sums_cache {
            if *k == n {
                return v.clone();
            }
        }
        let ih = IrwinHall { n: n as u32 };
        let bell: AnyLaw = Dist::Normal { mean: 0.0, sd: (n as f64 / 12.0).sqrt() }.into();
        let half = 0.5 * n as f64;
        let mut v: Vec<f32> = (0..CURVE_N).map(|j| ih.density(along(SUMS_RANGE, j) + half) as f32).collect();
        v.extend((0..CURVE_N).map(|j| bell.density(along(SUMS_RANGE, j)) as f32));
        self.sums_cache = Some((n, v.clone()));
        v
    }

    /// The ends of the ranges that glide, for the picture shown.
    fn range_goal(&self) -> Vec<f32> {
        let s = &self.s;
        match s.view {
            Pane::Shape => {
                if s.die {
                    let n = s.faces as f32;
                    let h = 0.5 * (n - 1.0);
                    vec![0.0, n + 1.0, 1.5 / n, (h * h * 1.2).max(0.3)]
                } else {
                    let w = (s.hi - s.lo) as f32;
                    vec![SHAPE_AXIS[0] as f32, SHAPE_AXIS[1] as f32, 1.5 / w, (0.25 * w * w * 1.2).max(0.05)]
                }
            }
            Pane::Under => vec![(s.box_height() * 1.08) as f32],
            Pane::Sums => vec![(sums_peak(s.terms) * 1.2) as f32],
            Pane::Back => {
                let most = (0..20).map(|j| s.case.share_between(j as f64 / 20.0, (j + 1) as f64 / 20.0) * 20.0).fold(1.0, f64::max);
                vec![(most * 1.22).max(1.6) as f32]
            }
            Pane::Order => {
                let (n, k) = (s.sorted as f64, s.kth as f64);
                let peak = |k: f64| hump_peak(k, n);
                vec![(peak(k).max(peak((0.5 * (n + 1.0)).floor())) * 1.15) as f32]
            }
            Pane::Largest => {
                let n = s.many;
                let (mut lo, mut hi, mut top) = (f64::INFINITY, TOP * 1.04, 0.0f64);
                for e in Estimate::ALL {
                    let (m, sd) = e.exact(n);
                    lo = lo.min(m - 4.0 * sd);
                    hi = hi.max(m + 4.0 * sd);
                    let peak = match e {
                        Estimate::Largest => e.density(TOP, n),
                        Estimate::Unbiased => e.density(TOP * (n as f64 + 1.0) / n as f64, n),
                        Estimate::TwiceMean => e.density(TOP, n),
                    };
                    top = top.max(peak);
                }
                vec![lo.max(0.0) as f32, hi.min(2.0 * TOP) as f32, (top * 1.15) as f32]
            }
            _ => self.look.range.shown.clone(),
        }
    }
}

/// The highest of the density of the sum of n uniform numbers and of the bell's.
fn sums_peak(n: usize) -> f64 {
    let nf = n as f64;
    IrwinHall { n: n as u32 }.density(0.5 * nf).max(1.0 / (std::f64::consts::TAU * nf / 12.0).sqrt())
}

/// The range of "sums": the sum less half the terms.
const SUMS_RANGE: [f64; 2] = [-3.6, 3.6];

/// The greatest density of the k-th smallest of n uniform numbers, Beta(k, n − k + 1).
fn hump_peak(k: f64, n: f64) -> f64 {
    let (a, b) = (k, n - k + 1.0);
    let mode = if a <= 1.0 {
        0.0
    } else if b <= 1.0 {
        1.0
    } else {
        (a - 1.0) / (a + b - 2.0)
    };
    Law::density(&Dist::Beta { a, b }, mode)
}

// ----- the strip ---------------------------------------------------------------------------

impl Uniform {
    /// The strip's band, its title and the count of draws, and its ends' numbers.
    fn strip_frame(&self, f: &mut Frame, lay: &Layout, r: Rect, title: &str) {
        hud_rect(f, r.0 - Vec2::new(4.0, 3.0), r.1 + Vec2::new(4.0, 3.0), Color::hex(0x0C1222).a(0.92));
        let count = format!("{} of {}", num_count(self.sim.landing().floor() as usize), num_count(self.sim.run.n));
        let count_w = f.text_size(&count, lay.small).x;
        f.text_px(Vec2::new(r.1.x + 4.0, lay.head_y + 1.0), count.as_str(), lay.small, pal::DIM, Align2::RIGHT_TOP);
        // (the title, if it fits beside the count)
        let room = r.1.x - r.0.x - count_w - 12.0;
        if f.text_size(title, lay.text).x <= room + 8.0 {
            f.text_px(Vec2::new(r.0.x - 4.0, lay.head_y), title, lay.text, pal::TEXT, Align2::LEFT_TOP);
        }
        let mid = 0.5 * (r.0.y + r.1.y);
        f.text_px(Vec2::new(r.0.x - 8.0, mid), "0", lay.small, pal::DIM, Align2::RIGHT_CENTER);
        f.text_px(Vec2::new(r.1.x + 8.0, mid), "1", lay.small, pal::DIM, Align2::LEFT_CENTER);
    }

    /// Where the uniform number u of draw i stands in the strip.
    fn in_strip(r: Rect, i: usize, u: f64) -> Vec2 {
        let h = r.1.y - r.0.y;
        Vec2::new(r.0.x + (r.1.x - r.0.x) * u as f32, r.0.y + h * (0.12 + 0.76 * jitter(i)))
    }

    /// The strip of one number a draw: every draw made (the latest 2 000), those in
    /// flight larger; with `arrive`, a draw is shown only once it has arrived ("and
    /// back", where the numbers are where the draws end up).
    fn strip_dots(&self, f: &mut Frame, r: Rect, arrive: bool, small: bool) {
        let run = &self.sim.run;
        let made = run.made().min(self.sim.us.len());
        let dot = if small { 1.25 } else { 1.5 };
        for i in made.saturating_sub(2000)..made {
            let u = self.sim.us[i];
            if !u.is_finite() {
                continue;
            }
            let fall = run.fall(i);
            if arrive && fall < 1.0 {
                continue;
            }
            let at = Self::in_strip(r, i, u);
            if fall < 1.0 {
                blob(f, at, 2.6, DATA);
            } else {
                blob(f, at, dot, DATA.a(0.6));
            }
        }
    }
}

// ----- "any distribution" and "and back" ---------------------------------------------------

impl Uniform {
    fn draw_flow(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.s;
        let back = s.view == Pane::Back;
        let (a0, a1) = lay.area;
        let (w, h) = (a1.x - a0.x, a1.y - a0.y);
        let side_w = if lay.narrow { (w * 0.33).clamp(60.0, 150.0) } else { (w * 0.3).clamp(120.0, 330.0) };
        let x0 = a0.x + 40.0;
        let x1 = (a1.x - side_w - 30.0).max(x0 + 40.0);
        let mut top = a0.y;
        let uhist = back.then(|| {
            let uh = (h * 0.24).clamp(50.0, 150.0);
            let r = (Vec2::new(x0, top + 32.0), Vec2::new(x1, top + 32.0 + uh));
            top = r.1.y + 26.0;
            r
        });
        let map_rect = (Vec2::new(x0, top + 32.0), Vec2::new(x1, (a1.y - 30.0).max(top + 60.0)));
        let side_rect = (Vec2::new(x1 + 30.0, map_rect.0.y), Vec2::new((a1.x - 8.0).max(x1 + 60.0), map_rect.1.y));
        let m = self.look.map.shown.clone();
        let sd = self.look.side.shown.clone();
        if m.len() < 2 + CURVE_N || sd.len() < 1 + 2 * CURVE_N {
            return;
        }
        let range = [m[0] as f64, m[1] as f64];
        let goal = flow_range(&s);
        let map = Plot::new(map_rect, [0.0, 1.0], range);
        let side = Plot::new(side_rect, [0.0, sd[0] as f64], range);
        let strip = lay.strip(x0, x1);
        let narrow = lay.narrow;
        let title = match (back, narrow) {
            (false, false) => r"uniform numbers $u$ from 0 to 1: the computer's random numbers",
            (false, true) => r"uniform numbers $u$",
            (true, false) => r"the data's cumulative values $u = F(x)$, with $F$ the model's",
            (true, true) => r"the values $u = F(x)$",
        };
        self.strip_frame(f, lay, strip, title);
        // the charts
        let (curve_color, map_title, side_title) = if back {
            (ASSUMED, if narrow { r"the model's $Q$, backwards" } else { r"the model's quantile curve, read backwards: each datum $x$ goes to $u = F(x)$" }, if narrow { "the data" } else { r"the data $x$" })
        } else {
            (TRUTH, if narrow { r"the curve $x = Q(u)$" } else { r"the quantile curve: each $u$ goes down to it and across to $x = Q(u)$" }, if narrow { r"the $x$ made" } else { r"where the $x$ land" })
        };
        chart(f, &map, map_title, lay.text);
        chart(f, &side, side_title, lay.text);
        let uplot = uhist.map(|r| Plot::new(r, [0.0, 1.0], [0.0, self.look.range.get(0).max(1.0) as f64]));
        if let Some(up) = &uplot {
            chart(f, up, if narrow { r"the $u$: level if the model is right" } else { r"the values $u = F(x)$: level at 1 if the model is right" }, lay.text);
        }
        // the histograms
        let landing = self.sim.landing();
        let (bins, lo, width) = if (back && s.case == Case::Count) || (!back && s.target.discrete()) { (10, -0.5, 1.0) } else { (36, goal[0], (goal[1] - goal[0]) / 36.0) };
        let counts = binned(&self.sim, bins, lo, lo + width * bins as f64, |i| self.sim.x.get(i).copied());
        let gap = if side.height() / bins as f32 >= 6.0 { 1.0 } else { 0.0 };
        for (j, hgt) in as_density(&counts, landing, width).iter().enumerate() {
            side_bar(f, &side, lo + j as f64 * width, lo + (j + 1) as f64 * width, *hgt, gap, DATA.a(0.45));
        }
        if let Some(up) = &uplot {
            let ucounts = binned(&self.sim, 20, 0.0, 1.0, |i| self.sim.us.get(i).copied());
            up.bars(f, 0.0, 0.05, &as_density(&ucounts, landing, 0.05), 1.0, DATA.a(0.5));
            // where the bars settle, exactly
            let mut steps = Vec::with_capacity(42);
            for j in 0..20 {
                let v = s.case.share_between(j as f64 / 20.0, (j + 1) as f64 / 20.0) * 20.0;
                steps.push((j as f64 / 20.0, v));
                steps.push(((j + 1) as f64 / 20.0, v));
            }
            up.path_even(f, K_SMALL, steps, 240, 1.6, TRUTH);
            up.hline(f, MARKS, 1.0, 1.2, ASSUMED.a(0.9), true);
            self.axes[A_X3].x(f, up, [0.0, 1.0], "", lay.small);
            let ytop = self.look.range.get(0) as f64;
            self.axes[A_Y3].y(f, up, [0.0, ytop.max(1.0)], "", lay.small);
        } else {
            plot::path_of(f, K_SMALL, &[], 1.0, Color::CLEAR);
        }
        // the curves
        let curve: Vec<(f64, f64)> = (0..CURVE_N).map(|j| (curve_u(j), m[2 + j] as f64)).collect();
        map.path_even(f, K_MAIN, curve, 360, 2.2, curve_color);
        let dens = |k: usize| -> Vec<(f64, f64)> { (0..CURVE_N).map(|j| (sd[1 + k * CURVE_N + j] as f64, along(range, j))).collect() };
        side.path_even(f, K_SECOND, dens(0), 300, 2.0, TRUTH);
        side.path_even(f, K_THIRD, dens(1), 300, if back { 1.8 } else { 0.0 }, if back { ASSUMED } else { Color::CLEAR });
        self.axes[A_X].x(f, &map, [0.0, 1.0], "$u$", lay.small);
        self.axes[A_Y].y(f, &map, goal, "$x$", lay.small);
        let side_goal = self.flow_cache.as_ref().map_or(sd[0] as f64, |c| c.2[0] as f64);
        self.axes[A_X2].x(f, &side, [0.0, side_goal], "density", lay.small);
        // the strip, and the draws on their way
        self.strip_dots(f, strip, back, narrow);
        let run = self.sim.run;
        for i in run.in_flight(40) {
            let (Some(&u), Some(&x)) = (self.sim.us.get(i), self.sim.x.get(i)) else { continue };
            let p_strip = Self::in_strip(strip, i, u);
            let y = map.px_y(x).max(map.rect.0.y).min(map.rect.1.y);
            let p_curve = Vec2::new(map.px_x(u), y);
            let p_side = Vec2::new(side.rect.0.x + 2.0, y);
            let (from, mid, to) = if back { (p_side, p_curve, p_strip) } else { (p_strip, p_curve, p_side) };
            let t = run.fall(i);
            let split = if back { 0.5 } else { 0.45 };
            let trail = DATA.a(0.3);
            let at = if t < split {
                let at = from.lerp(mid, eased(t / split));
                streak(f, from, at, 1.0, trail);
                at
            } else {
                let at = mid.lerp(to, eased((t - split) / (1.0 - split)));
                streak(f, from, mid, 1.0, trail);
                streak(f, mid, at, 1.0, trail);
                at
            };
            blob(f, at, 3.0, DATA);
        }
        // the probe
        let model_q = |u: f64| if back { s.case.model().quantile(u) } else { s.target.quantile(u) };
        let probe_at = Vec2::new(map.px_x(self.probe), 0.5 * (strip.0.y + strip.1.y));
        if let Some(to) = plot::screen_handle(f, 1, probe_at, pal::WHITE) {
            self.probe = map.x_at(to.x).clamp(0.001, 0.999);
            self.holding = true;
        }
        let (u, x) = (self.probe, model_q(self.probe));
        let y = map.px_y(x).max(map.rect.0.y).min(map.rect.1.y);
        let pu = map.px_x(u);
        let white = pal::WHITE.a(0.7);
        plot::line_of(f, K_PROBE, Vec2::new(pu, strip.1.y + 4.0), Vec2::new(pu, y), 1.2, white);
        plot::line_of(f, K_PROBE, Vec2::new(map.rect.0.x, y), Vec2::new(side.rect.1.x, y), 1.0, white.a(0.5));
        let discrete = if back { s.case == Case::Count } else { s.target.discrete() };
        // (a count's value is a whole number; and its F there is the top of its step,
        // not the u that led to it)
        let value = if discrete { num_short(x, 3) } else { num_sig(x, 3) };
        let names = if back {
            let fx = if discrete { format!(r"$Q({}) = {}$, $F({}) = {}$", num(u, 2), value, value, num(s.case.model().cdf(x), 3)) } else { format!(r"$F({}) = {}$", value, num(u, 3)) };
            (r"the model's curve".to_string(), fx)
        } else {
            let name = match s.target {
                Target::Exponential => r"$x = -\ln(1 - u)$".to_string(),
                Target::Count => r"$x = Q(u)$: a staircase".to_string(),
                _ => r"$x = Q(u)$".to_string(),
            };
            (name, format!(r"$Q({}) = {}$", num(u, 2), value))
        };
        let at_curve = Vec2::new(pu, y);
        let u_name = 0.84;
        let name_at = map.at(u_name, m[2 + ((u_name * CURVE_N as f64) as usize).min(CURVE_N - 1)] as f64);
        let labels = vec![
            Label::new(at_curve + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, names.1, pal::WHITE).or(at_curve + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP).key("probe").leader(at_curve),
            Label::new(name_at + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, names.0, curve_color).or(name_at + Vec2::new(8.0, 4.0), Align2::LEFT_TOP).key("curve").leader(name_at),
        ];
        self.look.moving |= self.labels[L_ONE].place(f, map.rect, lay.small, K_LEADERS, labels);
        // the side chart's curves named at their peaks
        // (at the peaks of the curves the glide is going to, so that a label does not
        // leap from one hump to the other on the way)
        let goal_side = self.flow_cache.as_ref().map_or(sd.clone(), |c| c.2.clone());
        let peak = |k: usize| (0..CURVE_N).max_by(|&a, &b| goal_side[1 + k * CURVE_N + a].total_cmp(&goal_side[1 + k * CURVE_N + b])).unwrap_or(0);
        let mut side_labels = Vec::new();
        for (k, name, color) in if back { vec![(0, "truth", TRUTH), (1, "model", ASSUMED)] } else { vec![(0, "$f(x)$", TRUTH)] } {
            let j = peak(k);
            let at = side.at(sd[1 + k * CURVE_N + j] as f64, along(range, j));
            side_labels.push(Label::new(at + Vec2::new(4.0, if k == 0 { -4.0 } else { 4.0 }), if k == 0 { Align2::LEFT_BOTTOM } else { Align2::LEFT_TOP }, name, color).or(at + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM).key(("side", k as u32)));
        }
        self.look.moving |= self.labels[L_TWO].place(f, side.rect, lay.small, K_LEADERS, side_labels);
    }
}

// ----- "under a curve" ---------------------------------------------------------------------

impl Uniform {
    fn draw_under(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.s;
        let (a0, a1) = lay.area;
        let h = a1.y - a0.y;
        let (x0, x1) = (a0.x + 40.0, (a1.x - 10.0).max(a0.x + 80.0));
        let box_h = ((h - 2.0 * 32.0 - 30.0 - 26.0) * 0.58).max(20.0);
        let box_rect = (Vec2::new(x0, a0.y + 32.0), Vec2::new(x1, a0.y + 32.0 + box_h));
        let hist_rect = (Vec2::new(x0, box_rect.1.y + 26.0 + 32.0), Vec2::new(x1, (a1.y - 30.0).max(box_rect.1.y + 80.0)));
        let peak = humps_peak();
        let top = self.look.range.get(0).max(0.1) as f64;
        let bx = Plot::new(box_rect, [0.0, 1.0], [0.0, top]);
        let hp = Plot::new(hist_rect, [0.0, 1.0], [0.0, peak * 1.15]);
        let strip = lay.strip(x0, x1);
        self.strip_frame(f, lay, strip, if lay.narrow { r"uniform numbers $u$, one a point" } else { r"uniform numbers $u$: where each point is thrown across the box" });
        chart(f, &bx, if lay.narrow { "points thrown into the box" } else { r"each point: $u$ across, a second uniform number up; kept if under the curve" }, lay.text);
        chart(f, &hp, if lay.narrow { r"where the kept points lie across" } else { r"where the kept points lie across: the curve's density" }, lay.text);
        let goal_top = (s.box_height() * 1.08).max(0.1);
        self.axes[A_X].x(f, &bx, [0.0, 1.0], "", lay.small);
        self.axes[A_Y].y(f, &bx, [0.0, goal_top], "", lay.small);
        self.axes[A_X2].x(f, &hp, [0.0, 1.0], "$x$", lay.small);
        self.axes[A_Y2].y(f, &hp, [0.0, peak * 1.15], "density", lay.small);
        // the histogram of the kept points' places across
        let kept = |i: usize| (self.sim.y.get(i).copied().unwrap_or(0.0) > 0.5).then(|| self.sim.us.get(i).copied()).flatten();
        let counts = binned(&self.sim, 36, 0.0, 1.0, kept);
        let landing = counts.iter().sum::<f64>();
        hp.bars(f, 0.0, 1.0 / 36.0, &as_density(&counts, landing, 1.0 / 36.0), 1.0, DATA.a(0.45));
        let curve: Vec<(f64, f64)> = (0..=300).map(|j| j as f64 / 300.0).map(|x| (x, humps_density(x))).collect();
        bx.path_even(f, K_MAIN, curve.clone(), 360, 2.2, TRUTH);
        hp.path_even(f, K_SECOND, curve, 360, 2.0, TRUTH);
        // the box
        let m = s.box_height();
        for (p, q) in [((0.0, 0.0), (0.0, m)), ((0.0, m), (1.0, m)), ((1.0, m), (1.0, 0.0))] {
            let (p, q) = (bx.at(p.0, p.1.min(top)), bx.at(q.0, q.1.min(top)));
            plot::dashed_of(f, MARKS, p, q, 1.2, pal::DIM.a(0.9));
        }
        // the points: those thrown, and those on their way
        let run = self.sim.run;
        let landed = self.landed();
        let r = if lay.narrow { 1.3 } else { 1.6 };
        for i in 0..landed.min(self.sim.y.len()) {
            let (u, height) = (self.sim.us[i], self.sim.x[i]);
            if self.sim.y[i] > 0.5 {
                blob(f, bx.at(u, height), r, DATA.a(0.8));
            } else {
                blob(f, bx.at(u, height), r, ALARM.a(0.45));
            }
        }
        self.strip_dots(f, strip, false, lay.narrow);
        for i in run.in_flight(40) {
            let (Some(&u), Some(&height)) = (self.sim.us.get(i), self.sim.x.get(i)) else { continue };
            let from = Self::in_strip(strip, i, u);
            let to = bx.at(u, height);
            let at = from.lerp(to, eased(run.fall(i)));
            streak(f, from, at, 1.0, DATA.a(0.25));
            blob(f, at, 2.8, pal::WHITE.a(0.85));
        }
        let hump = |x: f64| bx.at(x, humps_density(x));
        let labels = vec![
            Label::new(hump(0.78) + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, "$f(x)$", TRUTH).or(hump(0.78) + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM),
            Label::new(bx.at(0.02, m.min(top)) + Vec2::new(4.0, 4.0), Align2::LEFT_TOP, format!(r"box height $M = {}$", n3(m)), pal::DIM),
            Label::new(bx.at(0.47, 0.5 * (m.min(top) + humps_density(0.47))), Align2::CENTER_CENTER, "thrown away", ALARM),
            Label::new(bx.at(0.2, 0.3 * humps_density(0.2)), Align2::CENTER_CENTER, "kept", DATA),
        ];
        self.look.moving |= self.labels[L_ONE].place(f, bx.rect, lay.small, K_LEADERS, labels);
    }
}

// ----- "sums" ------------------------------------------------------------------------------

impl Uniform {
    fn draw_sums(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.s;
        let n = s.terms;
        let (a0, a1) = lay.area;
        let h = a1.y - a0.y;
        let (main_rect, gap_rect) = if lay.narrow {
            let small = (h * 0.28).clamp(70.0, 140.0);
            let main = (Vec2::new(a0.x + 40.0, a0.y + 32.0), Vec2::new(a1.x - 10.0, (a1.y - 30.0 - small - 26.0 - 32.0).max(a0.y + 80.0)));
            (main, (Vec2::new(a0.x + 40.0, main.1.y + 26.0 + 32.0), Vec2::new(a1.x - 10.0, a1.y - 30.0)))
        } else {
            let main = (Vec2::new(a0.x + 40.0, a0.y + 32.0), Vec2::new((a1.x - 290.0).max(a0.x + 120.0), a1.y - 30.0));
            (main, (Vec2::new(main.1.x + 70.0, a0.y + 32.0), Vec2::new(a1.x - 10.0, (a0.y + 32.0 + (h * 0.5).min(300.0)).min(a1.y - 30.0))))
        };
        let top = self.look.range.get(0).max(0.1) as f64;
        let goal_top = sums_peak(n) * 1.2;
        let p = Plot::new(main_rect, SUMS_RANGE, [0.0, top]);
        let strip = lay.strip(main_rect.0.x, main_rect.1.x);
        let title = if lay.narrow { format!(r"uniform numbers, {n} to a sum") } else { format!(r"uniform numbers $u$, added {n} at a time (the newest lit)") };
        self.strip_frame(f, lay, strip, &title);
        let half = num_short(0.5 * n as f64, 2);
        chart(f, &p, &if lay.narrow { format!(r"the sum of {n}, less {half}") } else { format!(r"the sum of {n} uniform numbers, less {half}: its density and the bell's") }, lay.text);
        self.axes[A_X].x(f, &p, SUMS_RANGE, "", lay.small);
        self.axes[A_Y].y(f, &p, [0.0, goal_top], "density", lay.small);
        let counts = binned(&self.sim, 72, SUMS_RANGE[0], SUMS_RANGE[1], |i| self.sim.x.get(i).copied());
        p.bars(f, SUMS_RANGE[0], 0.1, &as_density(&counts, self.sim.landing(), 0.1), 1.0, DATA.a(0.45));
        let v = &self.look.sums.shown;
        if v.len() >= 2 * CURVE_N {
            let curve = |k: usize| -> Vec<(f64, f64)> { (0..CURVE_N).map(|j| (along(SUMS_RANGE, j), v[k * CURVE_N + j] as f64)).collect() };
            p.path_even(f, K_SECOND, curve(1), 360, 1.5, OTHER);
            p.path_even(f, K_MAIN, curve(0), 360, 2.4, TRUTH);
        }
        // the joins of the pieces
        let ih = IrwinHall { n: n as u32 };
        for k in 0..=n {
            let x = k as f64 - 0.5 * n as f64;
            if (SUMS_RANGE[0]..=SUMS_RANGE[1]).contains(&x) {
                // (for one, the density jumps at the ends: the dot at its top)
                let y = if n == 1 { 1.0 } else { ih.density(k as f64) };
                blob(f, p.at(x, y), 3.2, TRUTH);
            }
        }
        // the strip: the latest numbers, those of the sums on their way lit
        let run = self.sim.run;
        let made = run.made().min(self.sim.len());
        let total = made * n;
        for t in total.saturating_sub(1500)..total {
            let (i, u) = (t / n, self.sim.us.get(t).copied().unwrap_or(f64::NAN));
            if run.fall(i) < 1.0 {
                blob(f, Self::in_strip(strip, t, u), 2.6, DATA);
            } else {
                blob(f, Self::in_strip(strip, t, u), if lay.narrow { 1.25 } else { 1.5 }, DATA.a(0.55));
            }
        }
        for i in run.in_flight(30) {
            let Some(&x) = self.sim.x.get(i) else { continue };
            let land = p.at(x, 0.0);
            let from = Vec2::new(land.x, p.rect.0.y);
            blob(f, from.lerp(land, eased(run.fall(i))), 3.0, DATA);
        }
        let gap = sum_gap(n);
        let peak = p.at(0.0, v.get(CURVE_N / 2).copied().unwrap_or(0.0) as f64);
        let bell_at = p.at(-1.6 * (n as f64 / 12.0).sqrt().max(0.3), v.get(CURVE_N + (CURVE_N as f64 * (0.5 - 0.22 * (n as f64 / 12.0).sqrt().max(0.3))) as usize).copied().unwrap_or(0.0) as f64);
        let labels = vec![
            Label::new(peak + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, format!(r"sum of {n}, less {half}"), TRUTH).key("sum"),
            Label::new(bell_at + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM, if n == 12 { r"the standard bell".to_string() } else { "the bell with its mean and variance".to_string() }, OTHER).key("bell").leader(bell_at),
            Label::new(p.at(SUMS_RANGE[1], top) + Vec2::new(-6.0, 6.0), Align2::RIGHT_TOP, format!(r"largest gap between the cumulative curves: {}", num_sig(gap, 2)), pal::TEXT).key("gap"),
        ];
        self.look.moving |= self.labels[L_ONE].place(f, p.rect, lay.small, K_LEADERS, labels);
        // the gap for each number of terms
        let g = Plot::new(gap_rect, [0.5, MOST_TERMS as f64 + 0.5], [-2.85, -1.0]);
        chart(f, &g, if lay.narrow { "largest gap, by $n$" } else { "the largest gap, for each $n$" }, lay.text);
        self.axes[A_X2].x(f, &g, [0.5, MOST_TERMS as f64 + 0.5], "$n$", lay.small);
        self.axes[A_Y2].log_y(f, &g, [-2.85, -1.0], "", lay.small);
        let rate: Vec<(f64, f64)> = (0..=60).map(|j| 1.0 + 11.0 * j as f64 / 60.0).map(|k| (k, (0.028 / k).log10())).collect();
        g.path_even(f, K_SMALL, rate, 120, 1.0, pal::DIM.a(0.7));
        for k in 1..=MOST_TERMS {
            let at = g.at(k as f64, sum_gap(k).log10());
            if k == n {
                blob(f, at, 5.0, TRUTH);
            } else {
                blob(f, at, 3.0, TRUTH.a(0.5));
            }
        }
        let mark = g.at(n as f64, gap.log10());
        let small_labels = vec![
            Label::new(mark + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, num_sig(gap, 2), TRUTH).or(mark + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM).key("value"),
            Label::new(g.at(8.0, (0.028f64 / 8.0).log10()) + Vec2::new(0.0, 8.0), Align2::CENTER_TOP, "$0.028/n$", pal::DIM).key("rate"),
        ];
        self.look.moving |= self.labels[L_TWO].place(f, g.rect, lay.small, K_LEADERS, small_labels);
    }
}

// ----- "in order" --------------------------------------------------------------------------

impl Uniform {
    fn draw_order(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.s;
        let (n, k) = (s.sorted, s.kth);
        let nf = n as f64;
        let (a0, a1) = lay.area;
        let h = a1.y - a0.y;
        let (x0, x1) = (a0.x + 40.0, (a1.x - 10.0).max(a0.x + 80.0));
        let humps_h = ((h - 2.0 * 32.0 - 30.0 - 26.0) * 0.58).max(20.0);
        let humps_rect = (Vec2::new(x0, a0.y + 32.0), Vec2::new(x1, a0.y + 32.0 + humps_h));
        let below = (humps_rect.1.y + 26.0 + 32.0, (a1.y - 30.0).max(humps_rect.1.y + 80.0));
        let split = 0.5 * (x0 + x1);
        let means_rect = (Vec2::new(x0, below.0), Vec2::new(split - 30.0, below.1));
        let pool_rect = (Vec2::new(split + 40.0, below.0), Vec2::new(x1, below.1));
        let top = self.look.range.get(0).max(0.5) as f64;
        let hp = Plot::new(humps_rect, [0.0, 1.0], [0.0, top]);
        let strip = lay.strip(x0, x1);
        let title = if lay.narrow { format!("one sample of {n}, sorted") } else { format!("one sample of {n} uniform numbers, sorted, and the {} gaps they leave", n + 1) };
        self.strip_frame(f, lay, strip, &title);
        let ord = ordinal(k);
        chart(f, &hp, &if lay.narrow { format!(r"the 1st to {n}th smallest") } else { format!(r"the densities of the 1st to {n}th smallest, $\mathrm{{Beta}}(k, n - k + 1)$; the {ord} lit") }, lay.text);
        let goal_top = self.range_goal().first().copied().unwrap_or(1.0) as f64;
        self.axes[A_X].x(f, &hp, [0.0, 1.0], "", lay.small);
        self.axes[A_Y].y(f, &hp, [0.0, goal_top], "", lay.small);
        // the k-th of many samples
        let counts = binned(&self.sim, 50, 0.0, 1.0, |i| self.sim.of(i).get(k - 1).copied());
        hp.bars(f, 0.0, 0.02, &as_density(&counts, self.sim.landing(), 0.02), 1.0, DATA.a(0.45));
        // the row of humps
        for j in 1..=n {
            let beta: AnyLaw = Dist::Beta { a: j as f64, b: nf - j as f64 + 1.0 }.into();
            let pts: Vec<(f64, f64)> = (0..=160).map(|t| t as f64 / 160.0).map(|x| (x, beta.density(x))).collect();
            let (width, color) = if j == k { (2.4, TRUTH) } else { (1.2, TRUTH.a(0.4)) };
            hp.path_even(f, K_HUMPS, pts, 200, width, color);
        }
        // a click on the chart follows the hump nearest it
        if f.clicked_canvas() {
            if let Some((x, _)) = hp.under_pointer(f) {
                self.s.kth = ((x * (nf + 1.0)).round() as usize).clamp(1, n);
            }
        }
        // the sample shown, its gaps, and the k-th of it
        let run = self.sim.run;
        let first = self.sim.of(0).to_vec();
        let mid = 0.5 * (strip.0.y + strip.1.y);
        if !first.is_empty() {
            let gaps_y = strip.1.y - 5.0;
            let mut last = 0.0;
            for (j, &v) in first.iter().chain(std::iter::once(&1.0)).enumerate() {
                let color = if j % 2 == 0 { OTHER } else { OTHER.a(0.45) };
                let (a, b) = (strip.0.x + (strip.1.x - strip.0.x) * last as f32, strip.0.x + (strip.1.x - strip.0.x) * v as f32);
                streak(f, Vec2::new(a + 1.0, gaps_y), Vec2::new(b - 1.0, gaps_y), 4.0, color);
                last = v;
            }
            for (j, &v) in first.iter().enumerate() {
                let at = Vec2::new(strip.0.x + (strip.1.x - strip.0.x) * v as f32, mid - 3.0);
                blob(f, at, if j + 1 == k { 5.0 } else { 3.6 }, if j + 1 == k { pal::WHITE } else { DATA });
            }
            if let Some(&v) = first.get(k - 1) {
                let x = hp.px_x(v);
                plot::dashed_of(f, MARKS, Vec2::new(x, strip.1.y + 2.0), Vec2::new(x, hp.rect.1.y), 1.0, pal::WHITE.a(0.5));
            }
        }
        for i in run.in_flight(30) {
            let Some(&v) = self.sim.of(i).get(k - 1) else { continue };
            let from = Vec2::new(hp.px_x(v), mid);
            blob(f, from.lerp(hp.at(v, 0.0), eased(run.fall(i))), 2.8, DATA);
        }
        let mode = if k == 1 { 0.0 } else if k == n { 1.0 } else { (k as f64 - 1.0) / (nf - 1.0) };
        let peak = hp.at(mode, hump_peak(k as f64, nf).min(top));
        let labels = vec![Label::new(peak + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, format!(r"the {ord} smallest: $\mathrm{{Beta}}({}, {})$", k, n - k + 1), TRUTH)
            .or(peak + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM)
            .key("hump")
            .leader(peak)];
        self.look.moving |= self.labels[L_ONE].place(f, hp.rect, lay.small, K_LEADERS, labels);
        // each gap's average length over the samples
        let means = self.gap_means();
        let mp = Plot::new(means_rect, [-0.5, nf + 0.5], [0.0, 2.0 / (nf + 1.0)]);
        chart(f, &mp, if lay.narrow { "each gap's average" } else { "each gap's average length over the samples" }, lay.text);
        self.axes[A_X2].x(f, &mp, [-0.5, nf + 0.5], "gap", lay.small);
        self.axes[A_Y2].y(f, &mp, [0.0, 2.0 / (nf + 1.0)], "", lay.small);
        for (j, m) in means.iter().enumerate() {
            mp.bar(f, j as f64 - 0.5, j as f64 + 0.5, 0.0, *m, 1.0, if j % 2 == 0 { OTHER.a(0.75) } else { OTHER.a(0.4) });
        }
        mp.hline(f, K_MARKS, 1.0 / (nf + 1.0), 1.4, TRUTH, true);
        let level = mp.at(nf + 0.5, 1.0 / (nf + 1.0));
        let mean_labels = vec![Label::new(level + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM, format!(r"$1/(n + 1) = {}$", n3(1.0 / (nf + 1.0))), TRUTH).key("level")];
        self.look.moving |= self.labels[L_TWO].place(f, mp.rect, lay.small, K_LEADERS, mean_labels);
        // every gap of every sample, against Beta(1, n) and the exponential
        let reach = 1.0 - 0.01f64.powf(1.0 / nf);
        let pp = Plot::new(pool_rect, [0.0, reach], [0.0, nf * 1.12]);
        chart(f, &pp, if lay.narrow { "all the gaps" } else { r"all the gaps: $\mathrm{Beta}(1, n)$, near the exponential" }, lay.text);
        self.axes[A_X3].x(f, &pp, [0.0, reach], "", lay.small);
        self.axes[A_Y3].y(f, &pp, [0.0, nf * 1.12], "", lay.small);
        let width = reach / 30.0;
        let landing = self.sim.landing();
        let mut counts = vec![0.0; 30];
        let whole = (landing.floor() as usize).min(self.sim.len());
        for i in 0..=whole.min(self.sim.len().saturating_sub(1)) {
            let weight = if i < whole { 1.0 } else { landing - whole as f64 };
            if weight <= 0.0 {
                continue;
            }
            each_gap(self.sim.of(i), |_, g| {
                if g < reach {
                    counts[((g / width) as usize).min(29)] += weight;
                }
            });
        }
        pp.bars(f, 0.0, width, &as_density(&counts, landing * (nf + 1.0), width), 1.0, DATA.a(0.45));
        let beta: AnyLaw = Dist::Beta { a: 1.0, b: nf }.into();
        let expo: AnyLaw = Dist::Exponential { rate: nf + 1.0 }.into();
        let at = |law: AnyLaw| -> Vec<(f64, f64)> { (0..=200).map(|t| reach * t as f64 / 200.0).map(|x| (x, law.density(x))).collect() };
        pp.path_even(f, K_SECOND, at(expo), 240, 1.5, OTHER);
        pp.path_even(f, K_MAIN, at(beta), 240, 2.2, TRUTH);
        let b_at = pp.at(0.25 * reach, beta.density(0.25 * reach));
        let e_at = pp.at(0.55 * reach, expo.density(0.55 * reach));
        let pool_labels = vec![
            Label::new(b_at + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$\mathrm{{Beta}}(1, {n})$"), TRUTH).key("beta").leader(b_at),
            Label::new(e_at + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, if lay.narrow { "exponential".to_string() } else { format!(r"exponential, mean $1/{}$", n + 1) }, OTHER).key("expo").leader(e_at),
        ];
        self.look.moving |= self.labels[L_THREE].place(f, pp.rect, lay.small, K_LEADERS, pool_labels);
    }
}

/// "1st", "2nd", "3rd", "4th", ...
fn ordinal(k: usize) -> String {
    let tail = match (k % 10, k % 100) {
        (1, r) if r != 11 => "st",
        (2, r) if r != 12 => "nd",
        (3, r) if r != 13 => "rd",
        _ => "th",
    };
    format!("{k}{tail}")
}

// ----- "the largest" -----------------------------------------------------------------------

impl Uniform {
    fn draw_largest(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.s;
        let n = s.many;
        let (a0, a1) = lay.area;
        let h = a1.y - a0.y;
        let (x0, x1) = (a0.x + 40.0, (a1.x - 10.0).max(a0.x + 80.0));
        let sample_h = if lay.narrow { 84.0 } else { 100.0 };
        let sample_rect = (Vec2::new(x0, a0.y + 32.0), Vec2::new(x1, a0.y + 32.0 + sample_h));
        let rest = (sample_rect.1.y + 26.0 + 32.0, (a1.y - 30.0).max(sample_rect.1.y + 120.0));
        let (piles_rect, spread_rect) = if lay.narrow {
            let small = ((rest.1 - rest.0) * 0.36).clamp(60.0, 150.0);
            ((Vec2::new(x0, rest.0), Vec2::new(x1, rest.1 - small - 26.0 - 32.0)), (Vec2::new(x0, rest.1 - small), Vec2::new(x1, rest.1)))
        } else {
            let piles = (Vec2::new(x0, rest.0), Vec2::new((x1 - 290.0).max(x0 + 100.0), rest.1));
            (piles, (Vec2::new(piles.1.x + 70.0, rest.0), Vec2::new(x1, (rest.0 + (h * 0.42).min(300.0)).min(rest.1))))
        };
        let reach = TOP * 1.25;
        let sp = Plot::new(sample_rect, [0.0, reach], [0.0, 1.0]);
        let strip = lay.strip(sp.px_x(0.0), sp.px_x(TOP));
        self.strip_frame(f, lay, strip, &if lay.narrow { format!("one sample of {n}") } else { format!(r"one sample of {n} uniform numbers $u$; the data are $x = bu$") });
        chart(f, &sp, if lay.narrow { r"the data, and three guesses at $b$" } else { r"the data $x$ from 0 to an unknown $b$, and three estimates of $b$" }, lay.text);
        self.axes[A_X].x(f, &sp, [0.0, reach], "", lay.small);
        let first: Vec<f64> = self.sim.of(0).iter().map(|u| TOP * u).collect();
        let (largest, twice) = (first.iter().copied().fold(0.0, f64::max), 2.0 * first.iter().sum::<f64>() / n as f64);
        let have = !first.is_empty();
        let mid = 0.5 * (strip.0.y + strip.1.y);
        for (&x, &u) in first.iter().zip(self.sim.of(0)) {
            blob(f, sp.at(x, 0.14), 3.4, DATA);
            blob(f, Vec2::new(strip.0.x + (strip.1.x - strip.0.x) * u as f32, mid), 3.4, DATA);
        }
        // the likelihood of b: 0 below the largest, falling as b^(−n) after it
        // (from the largest on: below it, no b could have given the data)
        let from = if have { largest } else { reach };
        let mut like: Vec<(f64, f64)> = vec![(from, 0.0)];
        like.extend((0..=300).map(|j| from + (reach - from) * j as f64 / 300.0).map(|b| (b, if b > 0.0 { 0.92 * (from / b).powi(n as i32) } else { 0.0 })));
        sp.path_even(f, K_SMALL, like, 300, 1.4, if have { ESTIMATE.a(0.7) } else { Color::CLEAR });
        sp.vline(f, MARKS, TOP, 1.8, TRUTH, false);
        let marks = [(Estimate::Largest, largest), (Estimate::Unbiased, largest * (n as f64 + 1.0) / n as f64), (Estimate::TwiceMean, twice)];
        for (e, v) in marks {
            let x = sp.px_x(v);
            plot::line_of(f, K_MARKS, Vec2::new(x, sp.rect.0.y + 0.35 * sample_h), Vec2::new(x, sp.rect.1.y), if have { 1.6 } else { 0.0 }, e.color());
        }
        let top_at = |v: f64| sp.at(v, 1.0);
        let mut labels = vec![Label::new(top_at(TOP) + Vec2::new(5.0, 3.0), Align2::LEFT_TOP, format!(r"$b = {}$", num_short(TOP, 2)), TRUTH).key("b")];
        if have {
            let foot_at = |v: f64| sp.at(v, 0.62);
            let narrow = lay.narrow;
            let named = |word: &str, v: f64| if narrow { word.to_string() } else { format!("{word} {}", n3(v)) };
            labels.push(Label::new(foot_at(largest) + Vec2::new(-5.0, 0.0), Align2::RIGHT_CENTER, named("largest", largest), ALARM).key("largest"));
            labels.push(Label::new(foot_at(marks[1].1) + Vec2::new(5.0, 0.0), Align2::LEFT_CENTER, if narrow { format!(r"$\times {}/{}$", n + 1, n) } else { format!(r"$\times {}/{}$: {}", n + 1, n, n3(marks[1].1)) }, ESTIMATE).key("unbiased"));
            labels.push(Label::new(foot_at(twice) + Vec2::new(5.0, -12.0), Align2::LEFT_CENTER, named(if narrow { r"$2 \times$ mean" } else { "twice the mean" }, twice), OTHER).or(foot_at(twice) + Vec2::new(-5.0, -12.0), Align2::RIGHT_CENTER).key("twice"));
            if !narrow {
                let l_at = sp.at((largest * 1.12).min(reach), 0.92 * (1.0 / 1.12f64).powi(n as i32));
                labels.push(Label::new(l_at + Vec2::new(6.0, -2.0), Align2::LEFT_BOTTOM, "likelihood of $b$", ESTIMATE).key("likelihood").leader(l_at));
            }
        }
        self.look.moving |= self.labels[L_ONE].place(f, sp.rect, lay.small, K_LEADERS, labels);
        // the piles of the estimates over many samples
        let r = &self.look.range.shown;
        let (lo, hi, ytop) = (r.first().copied().unwrap_or(0.0) as f64, r.get(1).copied().unwrap_or(20.0) as f64, r.get(2).copied().unwrap_or(1.0) as f64);
        let goal = self.range_goal();
        let (glo, ghi, gtop) = (goal[0] as f64, goal[1] as f64, goal[2] as f64);
        let pp = Plot::new(piles_rect, [lo, hi], [0.0, ytop.max(0.01)]);
        chart(f, &pp, &if lay.narrow { format!("the three over {} samples", num_count(self.sim.run.n)) } else { format!("each estimate over {} samples of {n}", num_count(self.sim.run.n)) }, lay.text);
        self.axes[A_X2].x(f, &pp, [glo, ghi], "", lay.small);
        self.axes[A_Y2].y(f, &pp, [0.0, gtop], "", lay.small);
        let width = (ghi - glo) / 60.0;
        let landing = self.sim.landing();
        for e in Estimate::ALL {
            let counts = binned(&self.sim, 60, glo, ghi, |i| Some(e.of(*self.sim.x.get(i)?, *self.sim.y.get(i)?, n)));
            pp.bars(f, glo, width, &as_density(&counts, landing, width), 0.0, e.color().a(0.2));
        }
        for (e, kind) in [(Estimate::TwiceMean, K_THIRD), (Estimate::Unbiased, K_SECOND), (Estimate::Largest, K_MAIN)] {
            let pts: Vec<(f64, f64)> = (0..=400).map(|j| lo + (hi - lo) * j as f64 / 400.0).map(|v| (v, e.density(v, n))).collect();
            pp.path_even(f, kind, pts, 400, 2.0, e.color());
        }
        pp.vline(f, MARKS, TOP, 1.4, TRUTH, true);
        let crest = |e: Estimate| {
            let at = match e {
                Estimate::Largest => TOP * 0.985,
                Estimate::Unbiased => TOP * (n as f64 + 1.0) / n as f64 * 0.985,
                Estimate::TwiceMean => TOP + 1.2 * e.exact(n).1,
            };
            pp.at(at, e.density(at, n).min(ytop))
        };
        let pile_labels = vec![
            Label::new(crest(Estimate::Largest) + Vec2::new(-6.0, -2.0), Align2::RIGHT_BOTTOM, "largest", ALARM).key("largest"),
            Label::new(crest(Estimate::Unbiased) + Vec2::new(6.0, -2.0), Align2::LEFT_BOTTOM, format!(r"$\times {}/{}$", n + 1, n), ESTIMATE).key("unbiased"),
            Label::new(crest(Estimate::TwiceMean) + Vec2::new(6.0, -2.0), Align2::LEFT_BOTTOM, "twice the mean", OTHER).key("twice").leader(crest(Estimate::TwiceMean)),
        ];
        self.look.moving |= self.labels[L_THREE].place(f, pp.rect, lay.small, K_LEADERS, pile_labels);
        let run = self.sim.run;
        for i in run.in_flight(20) {
            let (Some(&x), Some(&y)) = (self.sim.x.get(i), self.sim.y.get(i)) else { continue };
            for e in Estimate::ALL {
                let land = pp.at(e.of(x, y, n), 0.0);
                blob(f, Vec2::new(land.x, pp.rect.0.y).lerp(land, eased(run.fall(i))), 2.6, e.color());
            }
        }
        // the spread of the two right on average, against n
        let g = Plot::new(spread_rect, [2f64.log10(), 2.0], [-1.15, 0.75]);
        chart(f, &g, if lay.narrow { "spread against $n$" } else { "spread of each, against $n$" }, lay.text);
        self.axes[A_X3].log_x(f, &g, [2f64.log10(), 2.0], "$n$", lay.small);
        self.axes[A_Y3].log_y(f, &g, [-1.15, 0.75], "", lay.small);
        for (e, kind) in [(Estimate::Unbiased, K_HUMPS), (Estimate::TwiceMean, K_PROBE)] {
            let pts: Vec<(f64, f64)> = (0..=120).map(|j| 2f64.log10() + (2.0 - 2f64.log10()) * j as f64 / 120.0).map(|l| (l, e.exact_at(10f64.powf(l)).1.log10())).collect();
            g.path_even(f, kind, pts, 160, 1.8, e.color());
            blob(f, g.at((n as f64).log10(), e.exact(n).1.log10()), 4.5, e.color());
            if let Some((_, sd)) = self.measured(e) {
                blob(f, g.at((n as f64).log10(), sd.log10()), 2.2, pal::WHITE);
            }
        }
        let at = |e: Estimate, n: f64| g.at(n.log10(), e.exact_at(n).1.log10());
        let spread_labels = vec![
            Label::new(at(Estimate::TwiceMean, 30.0) + Vec2::new(4.0, -4.0), Align2::LEFT_BOTTOM, r"$\propto 1/\sqrt n$", OTHER).key("root"),
            Label::new(at(Estimate::Unbiased, 30.0) + Vec2::new(-4.0, 4.0), Align2::RIGHT_TOP, r"$\propto 1/n$", ESTIMATE).key("one"),
        ];
        self.look.moving |= self.labels[L_TWO].place(f, g.rect, lay.small, K_LEADERS, spread_labels);
    }
}

// ----- "flat" ------------------------------------------------------------------------------

impl Uniform {
    fn draw_shape(&mut self, f: &mut Frame, lay: &Layout) {
        let s = self.s;
        let (a0, a1) = lay.area;
        let h = a1.y - a0.y;
        let (x0, x1) = (a0.x + 40.0, (a1.x - 10.0).max(a0.x + 80.0));
        let dens_h = ((h - 2.0 * 32.0 - 30.0 - 26.0) * 0.55).max(20.0);
        let dens_rect = (Vec2::new(x0, a0.y + 32.0), Vec2::new(x1, a0.y + 32.0 + dens_h));
        let sq_rect = (Vec2::new(x0, dens_rect.1.y + 26.0 + 32.0), Vec2::new(x1, (a1.y - 30.0).max(dens_rect.1.y + 80.0)));
        let r = &self.look.range.shown;
        if r.len() < 4 {
            return;
        }
        let [xlo, xhi, top, sqtop] = [r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64];
        let goal = self.range_goal();
        let dp = Plot::new(dens_rect, [xlo, xhi], [0.0, top.max(0.01)]);
        let qp = Plot::new(sq_rect, [xlo, xhi], [0.0, sqtop.max(0.01)]);
        let (a, b, height, m, var) = if s.die {
            let n = s.faces as f64;
            (0.5, n + 0.5, 1.0 / n, 0.5 * (n + 1.0), (n * n - 1.0) / 12.0)
        } else {
            (s.lo, s.hi, 1.0 / (s.hi - s.lo), 0.5 * (s.lo + s.hi), (s.hi - s.lo) * (s.hi - s.lo) / 12.0)
        };
        let sd = var.sqrt();
        let strip = lay.strip(dp.px_x(a), dp.px_x(b));
        let title = if s.die {
            if lay.narrow {
                r"$u$, to a face".to_string()
            } else {
                format!(r"uniform numbers $u$, each to a face: the whole number $\lfloor {} u \rfloor + 1$", s.faces)
            }
        } else if lay.narrow {
            r"$u$, stretched to $a + (b - a)u$".to_string()
        } else {
            r"uniform numbers $u$ from 0 to 1, stretched to $x = a + (b - a)u$".to_string()
        };
        self.strip_frame(f, lay, strip, &title);
        chart(f, &dp, if s.die { r"a fair die: each face with chance $1/n$" } else if lay.narrow { r"the density $1/(b - a)$" } else { r"the density: flat at $1/(b - a)$ from $a$ to $b$" }, lay.text);
        chart(f, &qp, if lay.narrow { "squared distance from the middle" } else { r"the squared distance from the middle $m$, and its average: the variance" }, lay.text);
        self.axes[A_X].x(f, &dp, [goal[0] as f64, goal[1] as f64], "", lay.small);
        self.axes[A_Y].y(f, &dp, [0.0, goal[2] as f64], "", lay.small);
        self.axes[A_X2].x(f, &qp, [goal[0] as f64, goal[1] as f64], "$x$", lay.small);
        self.axes[A_Y2].y(f, &qp, [0.0, goal[3] as f64], "", lay.small);
        // the draws
        let landing = self.sim.landing();
        if s.die {
            let n = s.faces;
            let counts = binned(&self.sim, n, 0.0, 1.0, |i| self.sim.x.get(i).copied());
            for (j, c) in counts.iter().enumerate() {
                let k = (j + 1) as f64;
                dp.bar(f, k - 0.32, k + 0.32, 0.0, c / landing.max(30.0), 0.0, DATA.a(0.5));
            }
        } else {
            let counts = binned(&self.sim, 20, 0.0, 1.0, |i| self.sim.x.get(i).copied());
            let width = (b - a) / 20.0;
            dp.bars(f, a, width, &as_density(&counts, landing, width), 1.0, DATA.a(0.45));
        }
        dp.area(f, a, b, 0.0, 2, TRUTH.a(0.1), |_| height);
        let outline = [(xlo, 0.0), (a, 0.0), (a, height), (b, height), (b, 0.0), (xhi, 0.0)];
        dp.path_even(f, K_MAIN, outline, 360, 2.2, TRUTH);
        // the mean, and a standard deviation either side
        let y_sd = (height * 1.12).min(top * 0.97);
        dp.vline(f, MARKS, m, 1.2, TRUTH.a(0.8), true);
        let (l, rr) = (dp.at(m - sd, y_sd), dp.at(m + sd, y_sd));
        plot::line_of(f, K_PROBE, l, rr, 1.4, TRUTH);
        plot::line_of(f, K_PROBE, l + Vec2::new(0.0, -4.0), l + Vec2::new(0.0, 4.0), 1.4, TRUTH);
        plot::line_of(f, K_PROBE, rr + Vec2::new(0.0, -4.0), rr + Vec2::new(0.0, 4.0), 1.4, TRUTH);
        for (i, &u) in self.sim.us.iter().enumerate().take(self.sim.run.made()) {
            let fall = self.sim.run.fall(i);
            let at = Self::in_strip(strip, i, u);
            if fall < 1.0 {
                let x = if s.die { face(u, s.faces) } else { a + (b - a) * u };
                let land = dp.at(x, 0.0);
                streak(f, at, at.lerp(land, eased(fall)), 1.0, DATA.a(0.25));
                blob(f, at.lerp(land, eased(fall)), 2.8, DATA);
                blob(f, at, 2.4, DATA);
            } else {
                blob(f, at, if lay.narrow { 1.25 } else { 1.5 }, DATA.a(0.6));
            }
        }
        // the ends, dragged
        if !s.die {
            if let Some((x, _)) = dp.handle(f, 10, s.lo, 0.0, pal::WHITE) {
                self.s.lo = x;
                self.holding = true;
            }
            if let Some((x, _)) = dp.handle(f, 11, s.hi, 0.0, pal::WHITE) {
                self.s.hi = x;
                self.holding = true;
            }
        }
        let labels = vec![
            Label::new(dp.at(m, y_sd) + Vec2::new(0.0, -5.0), Align2::CENTER_BOTTOM, format!(r"$m \pm \sigma$: $\sigma = {} = {}$", if s.die { r"\sqrt{(n^2 - 1)/12}" } else { r"(b - a)/\sqrt{12}" }, n3(sd)), TRUTH).key("sd"),
            Label::new(dp.at(m, 0.0) + Vec2::new(5.0, -6.0), Align2::LEFT_BOTTOM, format!(r"mean $m = {}$", num_short(m, 3)), TRUTH).key("mean"),
            Label::new(dp.at(if s.die { 1.0 } else { a }, height) + Vec2::new(0.0, -6.0), Align2::LEFT_BOTTOM, if s.die { format!(r"$1/n = {}$", n3(height)) } else { format!(r"$1/(b - a) = {}$", n3(height)) }, TRUTH).key("height"),
        ];
        self.look.moving |= self.labels[L_ONE].place(f, dp.rect, lay.small, K_LEADERS, labels);
        // the squared distance from the middle, its average, and the draws' average
        let half = 0.5 * (b - a);
        if s.die {
            for k in 1..=s.faces {
                let d = k as f64 - m;
                qp.bar(f, k as f64 - 0.3, k as f64 + 0.3, 0.0, d * d, 0.0, OTHER.a(0.45));
            }
            qp.path_even(f, K_SECOND, vec![(xlo, 0.0), (xlo, 0.0)], 360, 0.0, Color::CLEAR);
        } else {
            let pts: Vec<(f64, f64)> = (0..=200).map(|j| a + (b - a) * j as f64 / 200.0).map(|x| (x, (x - m) * (x - m))).collect();
            qp.area(f, a, b, 0.0, 120, OTHER.a(0.1), |x| (x - m) * (x - m));
            qp.path_even(f, K_SECOND, pts, 360, 2.0, OTHER);
        }
        let (from, to) = if s.die { (1.0, s.faces as f64) } else { (a, b) };
        plot::line_of(f, K_PROBE, qp.at(from, var), qp.at(to, var), 2.0, TRUTH);
        let sample = self.shape_sample_variance();
        if let Some(v) = sample {
            plot::dashed_of(f, MARKS, qp.at(from, v), qp.at(to, v), 1.2, DATA);
        }
        let end = if s.die { s.faces as f64 } else { b };
        let ends = (end - m) * (end - m);
        let mut sq_labels = vec![
            Label::new(qp.at(to, var) + Vec2::new(6.0, -2.0), Align2::LEFT_BOTTOM, format!(r"average {} $= {}$", if s.die { r"$(n^2 - 1)/12$" } else { r"$(b - a)^2/12$" }, n3(var)), TRUTH)
                .or(qp.at(from, var) + Vec2::new(-6.0, -2.0), Align2::RIGHT_BOTTOM)
                .key("variance"),
            Label::new(qp.at(end, ends) + Vec2::new(-8.0, 2.0), Align2::RIGHT_TOP, if s.die { format!(r"$(n - m)^2 = {}$", n3(ends)) } else { format!(r"$h^2 = {}$ at the ends", n3(half * half)) }, OTHER).key("ends"),
        ];
        if let Some(v) = sample {
            sq_labels.push(Label::new(qp.at(to, v) + Vec2::new(6.0, 2.0), Align2::LEFT_TOP, format!("these draws: {}", n3(v)), DATA).or(qp.at(from, v) + Vec2::new(-6.0, 2.0), Align2::RIGHT_TOP).key("draws"));
        }
        self.look.moving |= self.labels[L_TWO].place(f, qp.rect, lay.small, K_LEADERS, sq_labels);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An experiment as its button sets it up, its run made to the end.
    fn run(k: usize) -> Uniform {
        let mut u = Uniform::create();
        u.set_up(k);
        u.all_at_once();
        u
    }

    /// The same scene with one setting changed, run to the end.
    fn run_with(k: usize, change: impl FnOnce(&mut Settings)) -> Uniform {
        let mut u = run(k);
        change(&mut u.s);
        u.refresh();
        u.all_at_once();
        u
    }

    fn says(k: usize, what: &str) {
        assert!(TRIALS[k].caption.contains(what), "experiment {k} should say \"{what}\": {}", TRIALS[k].caption);
    }

    /// The largest gap between a sample's cumulative staircase and a cdf (the
    /// Kolmogorov–Smirnov distance).
    fn ks(values: &[f64], cdf: impl Fn(f64) -> f64) -> f64 {
        let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
        v.sort_by(f64::total_cmp);
        let n = v.len() as f64;
        v.iter().enumerate().map(|(i, &x)| ((i + 1) as f64 / n - cdf(x)).abs().max((cdf(x) - i as f64 / n).abs())).fold(0.0, f64::max)
    }

    /// The gap a sample of n from the distribution itself stays under 99 times in 100.
    fn ks_bound(n: usize) -> f64 {
        1.63 / (n as f64).sqrt()
    }

    #[test]
    fn the_run_makes_its_draws_one_at_a_time_then_faster_and_comes_to_rest() {
        let mut r = Run::new(2000, RUN_SECONDS, FLIGHT);
        assert_eq!((r.made(), r.landing()), (1, 0.0));
        // the first ten take a third of the time; the last thousand under a tenth
        assert!((r.born(10) / RUN_SECONDS - 11f64.ln() / 2000f64.ln()).abs() < 1e-12);
        assert!(r.born(1) > 1.0 && r.born(1999) - r.born(1000) < 0.1 * RUN_SECONDS);
        let (mut frames, mut last) = (0, 0.0);
        while r.advance(1.0 / 60.0) {
            let now = r.landing();
            assert!(now >= last && r.made() <= 2000 && now <= r.made() as f64);
            // (never more than a few hundred draws in one frame)
            assert!(now - last < 300.0, "{} in a frame", now - last);
            last = now;
            frames += 1;
            assert!(frames < 2000);
        }
        assert!(!r.busy() && r.landing() == 2000.0 && r.made() == 2000);
        let seconds = frames as f64 / 60.0;
        assert!(seconds > RUN_SECONDS && seconds < RUN_SECONDS + 2.0 * FLIGHT + 0.2, "{seconds}");
        // at rest it stays at rest; a paused run does not move
        assert!(!r.advance(1.0) && r.landing() == 2000.0);
        let mut p = Run::new(100, 5.0, 0.5);
        p.advance(1.0);
        p.playing = false;
        let at = p.landing();
        p.advance(1.0);
        assert_eq!(p.landing(), at);
        // in flight: the newest first, all unlanded
        let mut q = Run::new(1000, 10.0, 0.5);
        q.advance(8.0);
        let flying = q.in_flight(40);
        assert!(!flying.is_empty() && flying.len() <= 41 && flying.iter().all(|&i| q.fall(i) < 1.0 && i < q.made()));
        let mut one = Run::new(1, 3.0, 0.5);
        one.finish();
        assert!(!one.busy() && one.landing() == 1.0);
    }

    /// The quantile function turns uniform numbers into each distribution: Q undoes F,
    /// its slope is 1/f, a count's steps are as wide as its chances, and the 2 000 draws
    /// of each run match the distribution as closely as a sample of 2 000 does.
    #[test]
    fn the_quantile_curve_makes_each_distribution() {
        for t in Target::ALL {
            for &u in &[0.01, 0.2, 0.5, 0.77, 0.99] {
                let x = t.quantile(u);
                if t.discrete() {
                    // the least whole number whose F reaches u
                    assert!(t.cdf(x) >= u && t.cdf(x - 1.0) < u, "{t:?} at {u}");
                } else {
                    assert!((t.cdf(x) - u).abs() < 1e-10, "{t:?}: F(Q({u})) = {}", t.cdf(x));
                    // the slope of Q at u is 1/f(Q(u))
                    let h = 1e-6;
                    let slope = (t.quantile(u + h) - t.quantile(u - h)) / (2.0 * h);
                    assert!((slope * t.density(x) - 1.0).abs() < 1e-4, "{t:?} at {u}: slope {slope}, f {}", t.density(x));
                }
            }
            let u = run_with(0, |s| s.target = t);
            assert_eq!(u.sim.len(), 2000);
            let gap = ks(&u.sim.x, |x| t.cdf(x));
            if t.discrete() {
                // (a count's staircase: compare at whole numbers only)
                let n = u.sim.len() as f64;
                let most = (0..15).map(|k| (u.sim.x.iter().filter(|&&x| x <= k as f64).count() as f64 / n - t.cdf(k as f64)).abs()).fold(0.0, f64::max);
                assert!(most < ks_bound(2000), "{t:?}: {most}");
            } else {
                assert!(gap < ks_bound(2000), "{t:?}: {gap}");
            }
        }
        // a count's step k is as wide as its chance: the u that give k fill (F(k − 1), F(k)]
        let law: AnyLaw = Dist::Poisson { mean: COUNT_MEAN }.into();
        for k in 0..8 {
            let kf = k as f64;
            let width = law.cdf(kf) - if k == 0 { 0.0 } else { law.cdf(kf - 1.0) };
            assert!((width - law.density(kf)).abs() < 1e-12);
            let inside = (law.cdf(kf) + if k == 0 { 0.0 } else { law.cdf(kf - 1.0) }) / 2.0;
            assert_eq!(Target::Count.quantile(inside), kf);
        }
        // the exponential: Q(u) = −ln(1 − u), and −ln u is exponential as well
        for &u in &[0.1, 0.5, 0.9] {
            assert!((Target::Exponential.quantile(u) + (1.0 - u).ln()).abs() < 1e-12);
        }
        let mut rng = Rng::new(5);
        let minus_log: Vec<f64> = (0..4000).map(|_| -unit(&mut rng).ln()).collect();
        assert!(ks(&minus_log, |x| Target::Exponential.cdf(x)) < ks_bound(4000));
        // the humps: a density (area 1), its peak, its quantile undoing its cdf
        let area = laws::integrate(humps_density, 0.0, 1.0);
        assert!((area - 1.0).abs() < 1e-10, "{area}");
        assert!((0..=10_000).all(|i| humps_density(i as f64 / 10_000.0) <= humps_peak() + 1e-12));
        assert!((humps_peak() - 2.151_026).abs() < 1e-5, "{}", humps_peak());
        for &u in &[1e-9, 0.3, 0.999_999] {
            assert!((humps_cdf(humps_quantile(u)) - u).abs() < 1e-12);
        }
        says(0, r"its slope at $u$ is $1/f(x)$");
        says(0, "each step is as wide as its count's chance");
    }

    /// Points thrown evenly into a box and kept under the curve: the share kept, and
    /// the kept points' places across follow the curve's density.
    #[test]
    fn points_kept_under_the_curve_have_its_density() {
        let u = run(1);
        assert_eq!(u.s.view, Pane::Under);
        let (kept, thrown) = u.under_counts();
        assert_eq!(thrown, 2000);
        let share = kept as f64 / thrown as f64;
        let m = u.s.box_height();
        // within two standard errors of 1/M
        assert!((share - 1.0 / m).abs() < 2.0 * (share * (1.0 - share) / 2000.0).sqrt(), "{share} against {}", 1.0 / m);
        says(1, &format!("In these 2 000 throws {} were kept, {}", kept, num_sig(share, 3)));
        says(1, &format!("$1/M = {}$", num_sig(1.0 / m, 3)));
        let xs: Vec<f64> = (0..2000).filter(|&i| u.sim.y[i] > 0.5).map(|i| u.sim.us[i]).collect();
        assert!(ks(&xs, humps_cdf) < ks_bound(xs.len()));
        // twice as tall: half as many kept, on average and in this run
        let loose = run_with(1, |s| s.loose = true);
        let (kept2, _) = loose.under_counts();
        let share2 = kept2 as f64 / 2000.0;
        assert!((loose.s.box_height() - 2.0 * m).abs() < 1e-12);
        assert!((share2 - 0.5 / m).abs() < 2.0 * (share2 * (1.0 - share2) / 2000.0).sqrt(), "{share2}");
        says(1, "Make the box twice as tall and half as many are kept");
    }

    /// Data put through the model's cumulative curve: uniform under the right model;
    /// piled at the ends, humped, sloped under the wrong ones; spikes for a count.
    #[test]
    fn a_right_model_turns_data_back_into_uniform_numbers() {
        let right = run(2);
        assert_eq!((right.s.view, right.s.case), (Pane::Back, Case::Right));
        assert!(ks(&right.sim.us, |u| u.clamp(0.0, 1.0)) < ks_bound(2000));
        let twentieths = |c: Case| -> Vec<f64> { (0..20).map(|j| c.share_between(j as f64 / 20.0, (j + 1) as f64 / 20.0)).collect() };
        assert!(twentieths(Case::Right).iter().all(|s| (s - 0.05).abs() < 1e-12));
        // too narrow: 16 % in each outer twentieth
        let narrow = twentieths(Case::Narrow);
        assert!((narrow[0] - 0.162).abs() < 0.001 && (narrow[19] - narrow[0]).abs() < 1e-12, "{narrow:?}");
        says(2, &format!("{} % of the data fall in each of its outer twentieths, not 5 %", num(100.0 * narrow[0], 0)));
        says(2, &format!(r"($\sigma = {}$)", num_short(NARROW_SD, 2)));
        // too wide: a hump, 0.4 % at each end
        let wide = twentieths(Case::Wide);
        assert!(wide[9] > 1.5 * 0.05 && wide[0] < 0.005);
        says(2, &format!("a hump, and {} % at each end", num(100.0 * wide[0], 1)));
        says(2, &format!(r"Too wide ($\sigma = {}$)", num_short(WIDE_SD, 2)));
        // shifted: a slope, every twentieth below the one before
        let shifted = twentieths(Case::Shifted);
        assert!(shifted.windows(2).all(|w| w[1] < w[0]), "{shifted:?}");
        says(2, &format!("Shifted by {}: a slope", num_short(SHIFT, 2)));
        // the measured runs show the same
        for c in [Case::Narrow, Case::Wide, Case::Shifted] {
            let u = run_with(2, |s| s.case = c);
            // (P(U ≤ v) = P(X ≤ Q(v)), Q the model's quantile and P the truth's)
            let (truth, model) = (c.truth(), c.model());
            assert!(ks(&u.sim.us, |v| truth.cdf(model.quantile(v.clamp(0.0, 1.0)))) < ks_bound(2000), "{c:?}");
        }
        // a count: only the values F(k), each with the chance of k
        let count = run_with(2, |s| s.case = Case::Count);
        let law: AnyLaw = Dist::Poisson { mean: COUNT_MEAN }.into();
        assert!(count.sim.us.iter().all(|&u| (0..40).any(|k| (law.cdf(k as f64) - u).abs() < 1e-12)));
        says(2, "A count's values are not uniform even under the right model");
        // a p-value is such a value: two-sided p of a standard normal statistic is uniform
        let mut rng = Rng::new(3);
        let p: Vec<f64> = (0..4000).map(|_| 2.0 * crate::math::stats::normal_cdf(-crate::math::stats::normal(&mut rng).abs())).collect();
        assert!(ks(&p, |u| u.clamp(0.0, 1.0)) < ks_bound(4000));
    }

    /// Sums of uniform numbers: the exact density of the sum, its pieces, and how close
    /// it comes to the bell.
    #[test]
    fn sums_of_uniform_numbers_approach_the_bell() {
        let u = run(3);
        assert_eq!((u.s.view, u.s.terms), (Pane::Sums, 12));
        says(3, &format!("the largest gap between their cumulative curves is {}", num_sig(sum_gap(12), 2)));
        assert!(2.0 * sum_gap(12) < 0.005);
        says(3, "no interval's chance differs by more than 0.005");
        says(3, &format!("from {} for one to {} for two and {} for three", num_sig(sum_gap(1), 2), num_sig(sum_gap(2), 2), num_sig(sum_gap(3), 2)));
        for n in 5..=12 {
            assert!((sum_gap(n) * n as f64 - 0.028).abs() < 0.001, "{n}: {}", sum_gap(n) * n as f64);
        }
        says(3, r"from five on it is about $0.028/n$");
        // the draws follow the exact density
        let ih = IrwinHall { n: 12 };
        assert!(ks(&u.sim.x, |x| ih.cdf(x + 6.0)) < ks_bound(4000));
        // one: flat; two: a triangle; three: arcs of parabola (each piece's second
        // differences constant)
        let one = IrwinHall { n: 1 };
        assert!((one.density(0.3) - 1.0).abs() < 1e-12);
        let two = IrwinHall { n: 2 };
        for &x in &[0.2, 0.7, 1.3] {
            assert!((two.density(x) - (1.0 - (x - 1.0f64).abs())).abs() < 1e-12);
        }
        let three = IrwinHall { n: 3 };
        for piece in 0..3 {
            let h = 0.1;
            let d2: Vec<f64> = (1..9).map(|i| piece as f64 + i as f64 * h).map(|x| three.density(x - h) - 2.0 * three.density(x) + three.density(x + h)).collect();
            assert!(d2.iter().all(|d| (d - d2[0]).abs() < 1e-10), "piece {piece}: {d2:?}");
        }
        says(3, "flat, a triangle, three arcs of parabola");
    }

    /// Sorted uniform numbers: the k-th is Beta(k, n − k + 1); every gap is Beta(1, n)
    /// with mean 1/(n + 1), close to the exponential.
    #[test]
    fn the_k_th_of_n_is_a_beta_and_the_gaps_are_alike() {
        let u = run(4);
        assert_eq!((u.s.view, u.s.sorted, u.s.kth), (Pane::Order, 7, 3));
        let unit_law: AnyLaw = Dist::Uniform { lo: 0.0, hi: 1.0 }.into();
        for k in 1..=7u32 {
            let beta: AnyLaw = Dist::Beta { a: k as f64, b: 8.0 - k as f64 }.into();
            let order = laws::OrderStat::new(&unit_law, k, 7);
            for &x in &[0.1, 0.35, 0.6, 0.9] {
                assert!((order.cdf(x) - beta.cdf(x)).abs() < 1e-12);
            }
            let kth: Vec<f64> = (0..u.sim.len()).map(|i| u.sim.of(i)[k as usize - 1]).collect();
            assert!(ks(&kth, |x| beta.cdf(x)) < ks_bound(4000), "{k}");
        }
        says(4, r"$\mathrm{Beta}(k, 8 - k)$");
        // this sample's gaps
        let first = gaps_of(u.sim.of(0));
        let (lo, hi) = first.iter().fold((f64::INFINITY, 0.0f64), |(a, b), &g| (a.min(g), b.max(g)));
        says(4, &format!("(from {} to {})", num_sig(lo, 2), num_sig(hi, 2)));
        // each gap's average over the samples, and the distribution of all of them
        let means = u.gap_means();
        let (mlo, mhi) = means.iter().fold((f64::INFINITY, 0.0f64), |(a, b), &g| (a.min(g), b.max(g)));
        says(4, &format!("each averages between {} and {}", num_sig(mlo, 3), num_sig(mhi, 3)));
        // (each within three standard errors of 1/8: sd of Beta(1, 7) is √7/(8√9))
        let se = (7.0f64 / (64.0 * 9.0) / 4000.0).sqrt();
        assert!(means.iter().all(|m| (m - 0.125).abs() < 3.0 * se), "{means:?}");
        let beta17: AnyLaw = Dist::Beta { a: 1.0, b: 7.0 }.into();
        for j in 0..8 {
            let gaps: Vec<f64> = (0..u.sim.len()).map(|i| gaps_of(u.sim.of(i))[j]).collect();
            assert!(ks(&gaps, |x| beta17.cdf(x)) < ks_bound(4000), "gap {j}");
        }
        says(4, r"$\mathrm{Beta}(1, 7)$, with mean $1/8$");
        // close to the exponential with the same mean, closer as n grows
        let expo = |n: f64| laws::largest_cdf_gap(&Dist::Beta { a: 1.0, b: n }, &Dist::Exponential { rate: n + 1.0 }).0;
        assert!(expo(20.0) < expo(7.0));
        says(4, &format!("at most {} apart for seven, {} for twenty", num_sig(expo(7.0), 2), num_sig(expo(20.0), 2)));
    }

    /// The upper end of a uniform: the largest is too low, (n + 1)/n of it and twice the
    /// mean are right on average, and twice the mean spreads √((n + 2)/3) times as far.
    #[test]
    fn the_largest_is_too_low_and_its_correction_beats_twice_the_mean() {
        let u = run(5);
        assert_eq!((u.s.view, u.s.many), (Pane::Largest, 10));
        let (m_largest, _) = Estimate::Largest.exact(10);
        assert!((m_largest - 100.0 / 11.0).abs() < 1e-12);
        says(5, &format!("$10b/11 = {}$", num_sig(m_largest, 3)));
        let measured = |e| u.measured(e).unwrap();
        says(5, &format!("({} over these 4 000 samples)", num_sig(measured(Estimate::Largest).0, 3)));
        says(5, &format!("{} against {} here", num_sig(measured(Estimate::TwiceMean).1, 3), num_sig(measured(Estimate::Unbiased).1, 2)));
        assert!(measured(Estimate::Largest).0 < TOP && u.sim.x.iter().all(|&x| x < TOP));
        // both corrections right on average (within three standard errors)
        for e in [Estimate::Unbiased, Estimate::TwiceMean] {
            let (m, sd) = measured(e);
            assert!((m - TOP).abs() < 3.0 * sd / 4000f64.sqrt(), "{e:?}: {m}");
            assert!((sd / e.exact(10).1 - 1.0).abs() < 0.05, "{e:?}: {sd}");
        }
        let ratio = Estimate::TwiceMean.exact(10).1 / Estimate::Unbiased.exact(10).1;
        assert!((ratio - 2.0).abs() < 1e-12);
        says(5, r"$\sqrt{(n + 2)/3} = 2$ times exactly");
        // the exact densities are densities, with the exact means and spreads
        for n in [2usize, 10, 50] {
            for e in Estimate::ALL {
                let (m, sd) = e.exact(n);
                let hi = 2.0 * TOP + 1.0;
                let pieces: Vec<f64> = (0..=40).map(|j| hi * j as f64 / 40.0).chain([TOP, TOP * (n as f64 + 1.0) / n as f64]).collect();
                let mut pts = pieces.clone();
                pts.sort_by(f64::total_cmp);
                let area = laws::integrate_pieces(|v| e.density(v, n), &pts);
                let mean = laws::integrate_pieces(|v| v * e.density(v, n), &pts);
                let var = laws::integrate_pieces(|v| (v - m) * (v - m) * e.density(v, n), &pts);
                assert!((area - 1.0).abs() < 1e-6 && (mean - m).abs() < 1e-5 && (var.sqrt() - sd).abs() < 1e-5, "{e:?} {n}: {area} {mean} {}", var.sqrt());
            }
        }
        // the spread of the corrected largest falls like 1/n, twice the mean's like 1/√n
        let slope = |e: Estimate| (e.exact(100).1 / e.exact(1000).1).log10();
        assert!((slope(Estimate::Unbiased) - 1.0).abs() < 0.01 && (slope(Estimate::TwiceMean) - 0.5).abs() < 1e-9);
        says(5, r"Its spread falls like $1/n$, twice the mean's like $1/\sqrt n$");
        // the likelihood b^(−n) for b at or above the largest is greatest at the largest
        says(5, "the likelihood is 0 below it and falls after it");
        // the largest's cumulative curve is (x/b)^n: against the run's largest values
        assert!(ks(&u.sim.x, |x| (x / TOP).clamp(0.0, 1.0).powi(10)) < ks_bound(4000));
        says(5, r"The largest of them is below $x$ with chance $(x/b)^{10}$");
    }

    /// The flat density's mean, variance, the die's, and the entropy that no other
    /// distribution on the interval reaches.
    #[test]
    fn the_flat_density_and_the_die() {
        for (a, b) in [(2.0, 8.0), (0.0, 1.0), (3.3, 3.8)] {
            let law: AnyLaw = Dist::Uniform { lo: a, hi: b }.into();
            let m = 0.5 * (a + b);
            let var = laws::integrate(|x| (x - m) * (x - m) / (b - a), a, b);
            assert!((var - (b - a) * (b - a) / 12.0).abs() < 1e-12 && (law.variance().unwrap() - var).abs() < 1e-12);
            // the average of the parabola is a third of its height at the ends
            assert!((var - 0.25 * (b - a) * (b - a) / 3.0).abs() < 1e-12);
            assert!((law.entropy().unwrap() - (b - a).ln()).abs() < 1e-12);
            // rivals on the same interval all have less entropy
            for rival in [Dist::Beta { a: 2.0, b: 2.0 }, Dist::Beta { a: 0.7, b: 0.7 }, Dist::Beta { a: 1.2, b: 1.0 }, Dist::Beta { a: 3.0, b: 8.0 }] {
                let h = Law::entropy(&rival).unwrap() + (b - a).ln();
                assert!(h < (b - a).ln(), "{rival:?}");
            }
        }
        for n in 2..=MOST_FACES {
            let nf = n as f64;
            let m = (nf + 1.0) / 2.0;
            let var: f64 = (1..=n).map(|k| (k as f64 - m) * (k as f64 - m)).sum::<f64>() / nf;
            assert!((var - (nf * nf - 1.0) / 12.0).abs() < 1e-9 && (nf * nf / 12.0 - var - 1.0 / 12.0).abs() < 1e-9);
            // and the faces made from uniform numbers are 1 to n, each a share 1/n of them
            assert!((0..1000).map(|i| face((i as f64 + 0.5) / 1000.0, n)).all(|k| (1.0..=nf).contains(&k)));
        }
        let mut u = Uniform::create();
        u.s.view = Pane::Shape;
        u.refresh();
        u.all_at_once();
        let v = u.shape_sample_variance().unwrap();
        assert!((v - 3.0).abs() < 4.0 * (0.8f64 * 9.0 * 9.0 / 1000.0).sqrt() / 3.0);
    }

    /// The scene opens as the first experiment sets it up, and every experiment sets
    /// every setting its lesson depends on, whatever was done before.
    #[test]
    fn experiments_set_everything_up() {
        let opened = Uniform::create();
        let mut pressed = Uniform::create();
        pressed.s.view = Pane::Sums;
        pressed.s.terms = 3;
        pressed.s.seed = 77;
        pressed.set_up(0);
        assert_eq!(opened.s, pressed.s);
        for k in 0..TRIALS.len() {
            let mut a = Uniform::create();
            a.s = Settings { view: Pane::Largest, target: Target::Count, case: Case::Wide, terms: 2, sorted: 20, kth: 19, many: 100, loose: true, lo: 0.0, hi: 0.5, die: true, faces: 3, seed: 9 };
            a.set_up(k);
            let mut b = Uniform::create();
            b.set_up(k);
            assert_eq!(a.s, b.s, "{k}");
            assert_eq!(a.s.view, TRIALS[k].view);
        }
    }

    /// Settings at and beyond their ends stay in range, and every number shown stays a
    /// number.
    #[test]
    fn degenerate_settings_stay_finite() {
        let mut u = Uniform::create();
        for (lo, hi) in [(5.0, 5.0), (9.9, 0.1), (f64::NAN, f64::INFINITY), (-3.0, 30.0), (10.0, 10.0)] {
            u.s.lo = lo;
            u.s.hi = hi;
            u.refresh();
            assert!(u.s.lo >= SHAPE_AXIS[0] && u.s.hi <= SHAPE_AXIS[1] && u.s.hi - u.s.lo >= NARROWEST - 1e-12, "{lo} {hi}: {:?}", u.s);
        }
        u.s.terms = 0;
        u.s.sorted = 1000;
        u.s.kth = 0;
        u.s.many = 0;
        u.s.faces = 1;
        u.refresh();
        assert!(u.s.terms == 1 && u.s.sorted == MOST_SORTED && u.s.kth == 1 && u.s.many == 2 && u.s.faces == 2);
        for view in Pane::ALL {
            for k in [1, MOST_SORTED] {
                u.s.view = view;
                u.s.sorted = k.max(2);
                u.s.kth = k.max(1);
                u.s.many = 2;
                u.refresh();
                // before any draw has landed, and at the end
                assert!(u.range_goal().iter().all(|v| v.is_finite()), "{view:?}");
                assert!(!u.foot().contains('?'), "{view:?}: {}", u.foot());
                u.all_at_once();
                assert!(u.range_goal().iter().all(|v| v.is_finite()), "{view:?}");
                let (map, side) = u.flow_goals();
                assert!(map.iter().chain(&side).all(|v| v.is_finite()), "{view:?}");
                assert!(u.sums_goal().iter().all(|v| v.is_finite()));
                assert!(!u.foot().contains('?'), "{view:?}: {}", u.foot());
            }
        }
        for c in Case::ALL {
            u.s.view = Pane::Back;
            u.s.case = c;
            u.refresh();
            let (map, side) = u.flow_goals();
            assert!(map.iter().chain(&side).all(|v| v.is_finite()), "{c:?}");
        }
        for t in Target::ALL {
            u.s.view = Pane::Make;
            u.s.target = t;
            u.refresh();
            let (map, side) = u.flow_goals();
            assert!(map.iter().chain(&side).all(|v| v.is_finite()), "{t:?}");
            assert!(t.quantile(0.0).is_finite() || !t.discrete());
        }
        assert_eq!(ordinal(1), "1st");
        assert_eq!(ordinal(12), "12th");
        assert_eq!(ordinal(22), "22nd");
        assert_eq!(ordinal(3), "3rd");
        assert!((hump_peak(1.0, 7.0) - 7.0).abs() < 1e-9 && (hump_peak(7.0, 7.0) - 7.0).abs() < 1e-9);
    }
}
