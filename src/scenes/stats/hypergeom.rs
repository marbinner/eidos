//! Hypergeometric: drawing without putting back.
//!
//! A lot of N things, K of them marked: n are drawn one at a time, none put back, and
//! the marked ones among them are counted. Every draw changes what is left, so the
//! draws are not independent, and the count is narrower than the binomial's (each ball
//! put back) by the factor (N − n)/(N − 1). The urn runs round after round, each
//! round's count dropping into a pile over the bars of both; a third chart, chosen by
//! the lesson, shows that factor against n, how near the binomial comes for a lot so
//! many times the sample, the likelihood of a lake's size from a catch of marked fish
//! (and what fish that shun the net do to it), and a two-by-two table with its margins
//! fixed (Fisher's exact test).

use super::plot::{self, Axis, Bars, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{Hypergeometric, Law};
use crate::math::stats::{ln_choose, unit, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "hypergeom",
    title: "Hypergeometric: drawing without putting back",
    group: EACH,
    blurb: "Draws from a finite lot with no replacement: how the count of marked ones differs from the binomial's, and what it says about card hands, recaptured fish and a two-by-two table.",
    make: |_| Box::new(Hypergeom::create()),
};

// ----- the counts, exactly ---------------------------------------------------------------

/// The largest lot the sliders allow.
const MOST_N: u32 = 2000;

/// P(X = k) of the hypergeometric (`big_n` in the lot, `marked` of them marked, `n`
/// drawn) for every k of its support, from the least on: (that k, the list). From the
/// library's value at the mode, by the ratio of neighbours,
/// P(k + 1)/P(k) = (K − k)(n − k) / ((k + 1)(N − K − n + k + 1)),
/// so that a support of two thousand costs as many multiplications and one call of the
/// library (whose every value costs up to thirty microseconds). Empty for a lot that is
/// not one.
fn hyper_probs(big_n: u32, marked: u32, n: u32) -> (u32, Vec<f64>) {
    let law = Hypergeometric { population: big_n, successes: marked, draws: n };
    if !law.valid() {
        return (0, Vec::new());
    }
    let (lo, hi) = law.support();
    let (lo, hi) = (lo as u32, hi as u32);
    let mode = (law.mode().unwrap_or(lo as f64).max(lo as f64).min(hi as f64)) as u32;
    let (nn, kk, dd) = (big_n as f64, marked as f64, n as f64);
    let mut p = vec![0.0; (hi - lo + 1) as usize];
    p[(mode - lo) as usize] = law.density(mode as f64);
    for k in mode..hi {
        let kf = k as f64;
        let ratio = (kk - kf) * (dd - kf) / ((kf + 1.0) * (nn - kk - dd + kf + 1.0));
        p[(k + 1 - lo) as usize] = p[(k - lo) as usize] * ratio;
    }
    for k in (lo + 1..=mode).rev() {
        let kf = k as f64;
        let ratio = kf * (nn - kk - dd + kf) / ((kk - kf + 1.0) * (dd - kf + 1.0));
        p[(k - 1 - lo) as usize] = p[(k - lo) as usize] * ratio;
    }
    (lo, p)
}

/// P(X = k) of the binomial (n tries, chance p each) for k = 0 to n, the same way: from
/// the library's value at the mode by the ratio of neighbours.
fn binom_probs(n: u32, p: f64) -> Vec<f64> {
    if !(0.0..=1.0).contains(&p) {
        return Vec::new();
    }
    let mut out = vec![0.0; n as usize + 1];
    if p == 0.0 || p == 1.0 {
        out[if p == 0.0 { 0 } else { n as usize }] = 1.0;
        return out;
    }
    let mode = (((n as f64 + 1.0) * p).floor() as u32).min(n);
    let (q, odds) = (1.0 - p, p / (1.0 - p));
    out[mode as usize] = Law::density(&Dist::Binomial { n, p }, mode as f64);
    for k in mode..n {
        out[k as usize + 1] = out[k as usize] * (n - k) as f64 / (k + 1) as f64 * odds;
    }
    for k in (1..=mode).rev() {
        out[k as usize - 1] = out[k as usize] * k as f64 / (n - k + 1) as f64 * (q / p);
    }
    out
}

/// The hypergeometric's probabilities on k = 0 to n (zero outside its support).
fn hyper_on_all(big_n: u32, marked: u32, n: u32) -> Vec<f64> {
    let (first, probs) = hyper_probs(big_n, marked, n);
    let mut out = vec![0.0; n as usize + 1];
    for (i, p) in probs.iter().enumerate() {
        if let Some(o) = out.get_mut(first as usize + i) {
            *o = *p;
        }
    }
    out
}

/// The largest gap between two cumulative curves given by their probabilities on the
/// same whole numbers.
fn cdf_gap(a: &[f64], b: &[f64]) -> f64 {
    let (mut sa, mut sb, mut most) = (0.0, 0.0, 0.0f64);
    for i in 0..a.len().max(b.len()) {
        sa += a.get(i).copied().unwrap_or(0.0);
        sb += b.get(i).copied().unwrap_or(0.0);
        most = most.max((sa - sb).abs());
    }
    most
}

/// The variance of the count drawn without putting back over the variance with each put
/// back: (N − n)/(N − 1); 0 for a lot of one (nothing can vary).
fn factor(big_n: u32, n: u32) -> f64 {
    if big_n <= 1 {
        0.0
    } else {
        (big_n - n.min(big_n)) as f64 / (big_n - 1) as f64
    }
}

/// The number of ways to choose `b` of `a` exactly, where it is below 10¹² (so that it
/// can be written out in full).
fn choose_exact(a: u32, b: u32) -> Option<u64> {
    if b > a {
        return Some(0);
    }
    let b = b.min(a - b);
    let mut c: u128 = 1;
    for i in 0..b as u128 {
        c = c * (a as u128 - i) / (i + 1);
        if c >= 1_000_000_000_000 {
            return None;
        }
    }
    Some(c as u64)
}

/// A number given by its natural logarithm, as markup: in full below a million, else
/// as a power of ten with three figures (`2.21 \times 10^{55}`, which `num_sig` cannot
/// reach beyond 10³⁰⁸).
fn by_log(ln: f64) -> String {
    if !ln.is_finite() {
        return "?".to_string();
    }
    let decades = ln / std::f64::consts::LN_10;
    if decades < 6.0 {
        return num_sig(ln.exp(), 3);
    }
    let mut power = decades.floor();
    let mut lead = 10f64.powf(decades - power);
    if (lead * 100.0).round() >= 1000.0 {
        lead /= 10.0;
        power += 1.0;
    }
    format!(r"{} \times 10^{{{}}}", num(lead, 2), power as i64)
}

/// C(a, b) written out: in full where it is below 10¹², else as a power of ten.
fn choose_text(a: u32, b: u32) -> String {
    match choose_exact(a, b) {
        Some(c) => num_count(c),
        None => by_log(ln_choose(a as f64, b as f64)),
    }
}

/// ln of the likelihood of a lake of `big_n` fish when `marked` were marked, `n` caught
/// and `k` of those were marked, up to a constant that does not depend on N:
/// ln C(N − K, n − k) − ln C(N, n). −∞ where the lake cannot have given that catch.
fn ln_lake(big_n: f64, marked: u32, n: u32, k: u32) -> f64 {
    let (kk, dd, kf) = (marked as f64, n as f64, k as f64);
    if !(big_n >= kk + dd - kf && big_n >= dd && k <= marked && k <= n) {
        return f64::NEG_INFINITY;
    }
    ln_choose(big_n - kk, dd - kf) - ln_choose(big_n, dd)
}

/// The size of the lake under which that catch is likeliest: the whole number at or
/// just under Kn/k (from the ratio L(N)/L(N − 1) = (N − K)(N − n)/(N(N − K − n + k)),
/// which is at least 1 exactly while N ≤ Kn/k; where Kn/k is whole, N = Kn/k − 1 is as
/// likely). None when no marked fish was caught: then every larger lake is likelier
/// still, and there is no largest.
fn lake_estimate(marked: u32, n: u32, k: u32) -> Option<u32> {
    (k > 0 && k <= marked && k <= n).then(|| (marked as u64 * n as u64 / k as u64) as u32)
}

/// How far below its peak a log-likelihood may be and still count as near it: the 95 %
/// likelihood interval of the scene `likelihood` (half of 3.84, the chi-square's 95 %
/// point for one degree of freedom).
const NEAR_PEAK: f64 = 1.92;

/// The lake sizes whose likelihood is within `NEAR_PEAK` of the peak's in logarithms:
/// (the least, the greatest), the greatest None where it runs beyond a hundred million.
fn lake_interval(marked: u32, n: u32, k: u32) -> Option<(f64, Option<f64>)> {
    let peak = lake_estimate(marked, n, k)? as f64;
    let top = ln_lake(peak, marked, n, k);
    let floor = (marked + n - k) as f64;
    let near = |big_n: f64| ln_lake(big_n, marked, n, k) >= top - NEAR_PEAK;
    // below the peak the likelihood rises with N: the least N near the peak, by halving
    let lo = if near(floor) {
        floor
    } else {
        let (mut a, mut b) = (floor, peak);
        while b - a > 1.0 {
            let m = ((a + b) * 0.5).floor();
            if near(m) {
                b = m;
            } else {
                a = m;
            }
        }
        b
    };
    // above it the likelihood falls: double out, then halve back
    let mut b = peak.max(1.0);
    while near(b) {
        b *= 2.0;
        if b > 1e8 {
            return Some((lo, None));
        }
    }
    let mut a = peak;
    while b - a > 1.0 {
        let m = ((a + b) * 0.5).floor();
        if near(m) {
            a = m;
        } else {
            b = m;
        }
    }
    Some((lo, Some(a)))
}

/// The tables of a two-by-two count with its margins fixed: for `k` of the n drawn
/// marked, the cells [k, K − k; n − k, N − K − n + k].
fn table_cells(big_n: u32, marked: u32, n: u32, k: u32) -> [[i64; 2]; 2] {
    let (nn, kk, dd, k) = (big_n as i64, marked as i64, n as i64, k as i64);
    [[k, kk - k], [dd - k, nn - kk - dd + k]]
}

/// Pearson's chi-square of the table for k (no correction for continuity, as in the
/// scene `chisquare`), and its p-value against the chi-square of one degree of freedom:
/// None where a margin is 0 (no table to test).
fn chi_square(big_n: u32, marked: u32, n: u32, k: u32) -> Option<(f64, f64)> {
    let cells = table_cells(big_n, marked, n, k);
    let rows = [marked as f64, (big_n - marked) as f64];
    let cols = [n as f64, (big_n - n) as f64];
    if rows.contains(&0.0) || cols.contains(&0.0) {
        return None;
    }
    let total = big_n as f64;
    let mut stat = 0.0;
    for i in 0..2 {
        for j in 0..2 {
            let e = rows[i] * cols[j] / total;
            stat += (cells[i][j] as f64 - e).powi(2) / e;
        }
    }
    Some((stat, Law::survival(&Dist::ChiSquare { df: 1.0 }, stat)))
}

/// Fisher's exact test of the table for k: the chance, with the margins fixed and no
/// association, of a table at least as lopsided as this one: one-sided (k or more of
/// the drawn marked) and two-sided (every table no more probable than this one).
fn fisher(big_n: u32, marked: u32, n: u32, k: u32) -> (f64, f64) {
    let (first, probs) = hyper_probs(big_n, marked, n);
    let at = |j: u32| if j >= first { probs.get((j - first) as usize).copied().unwrap_or(0.0) } else { 0.0 };
    let this = at(k);
    let one: f64 = (k.max(first)..first + probs.len() as u32).map(at).sum();
    let two: f64 = probs.iter().filter(|p| **p <= this * (1.0 + 1e-7)).sum();
    (one.min(1.0), two.min(1.0))
}

// ----- the draws ---------------------------------------------------------------------------

/// The balls of the lot, ids 0 to N − 1, the first K of them marked, and the draws made
/// from them. Each draw takes a marked ball with chance w g / (w g + u), g marked and u
/// unmarked being left (w = 1: every ball left equally likely), and then a ball of that
/// kind with every one of them equally likely; without putting back, a ball drawn is
/// gone until the round is over.
struct Draws {
    rng: Rng,
    marked: Vec<u32>,
    plain: Vec<u32>,
}

impl Draws {
    fn new(seed: u64, big_n: u32, marked: u32) -> Draws {
        let marked = marked.min(big_n);
        Draws { rng: Rng::new(seed), marked: (0..marked).collect(), plain: (marked..big_n).collect() }
    }

    /// One round of `n` draws: the ids drawn, in order, into `picks`; returns how many
    /// were marked. (Without putting back, the first draws of a shuffle of each kind:
    /// what is left of a shuffle is a shuffle, so the lists need no putting back
    /// between rounds.)
    fn round(&mut self, n: u32, put_back: bool, weight: f64, picks: &mut Vec<u32>) -> u32 {
        picks.clear();
        let (big_k, big_u) = (self.marked.len(), self.plain.len());
        let (mut taken_k, mut taken_u) = (0usize, 0usize);
        let mut k = 0;
        for _ in 0..n {
            let (g, u) = if put_back { (big_k, big_u) } else { (big_k - taken_k, big_u - taken_u) };
            if g + u == 0 {
                break;
            }
            let pull = weight * g as f64;
            let marked = g > 0 && (u == 0 || unit(&mut self.rng) * (pull + u as f64) < pull);
            let (list, taken) = if marked { (&mut self.marked, &mut taken_k) } else { (&mut self.plain, &mut taken_u) };
            let id = if put_back {
                list[self.rng.below(list.len())]
            } else {
                let j = *taken + self.rng.below(list.len() - *taken);
                list.swap(*taken, j);
                *taken += 1;
                list[*taken - 1]
            };
            picks.push(id);
            k += marked as u32;
        }
        k
    }
}

// ----- the clock of the rounds -------------------------------------------------------------

/// How many rounds a run makes.
const ROUNDS: usize = 1000;
/// The first round's length (seconds), each next one this share of the last, down to
/// the shortest: the first rounds can be followed ball by ball, and the thousand are
/// done in about twenty seconds.
const FIRST: f64 = 2.4;
const SHRINK: f64 = 0.8;
const SHORTEST: f64 = 0.01;
/// The least time a round is shown in the urn for: faster than that, only a round now
/// and then is shown, and the others are counted without being drawn.
const SHOWN_FOR: f64 = 0.9;
/// Until this many rounds have landed, each is a block of 1/HELD in the pile.
const HELD: usize = 20;
/// How long a round's count takes to fly into the pile.
const FLIGHT: f64 = 0.6;
/// The share of a round's time after which its count leaves for the pile.
const COUNTED_AT: f64 = 0.75;

/// The rounds that are shorter than the first by the factor SHRINK each (after these,
/// every round is the shortest).
fn shrinking() -> usize {
    ((SHORTEST / FIRST).ln() / SHRINK.ln()).ceil().max(0.0) as usize
}

/// How long round i takes.
fn duration(i: usize) -> f64 {
    (FIRST * SHRINK.powi(i.min(10_000) as i32)).max(SHORTEST)
}

/// When round i starts.
fn start(i: usize) -> f64 {
    let m = shrinking();
    let geometric = |j: usize| FIRST * (1.0 - SHRINK.powi(j as i32)) / (1.0 - SHRINK);
    if i <= m {
        geometric(i)
    } else {
        geometric(m) + (i - m) as f64 * SHORTEST
    }
}

/// The round going on at time t (the last that has started; 0 before the first).
fn round_at(t: f64) -> usize {
    if t.is_nan() || t <= 0.0 {
        return 0;
    }
    let m = shrinking();
    let mut i = if t < start(m) {
        let share = 1.0 - t * (1.0 - SHRINK) / FIRST;
        if share > 0.0 {
            (share.ln() / SHRINK.ln()).floor().max(0.0) as usize
        } else {
            m
        }
    } else {
        m + ((t - start(m)) / SHORTEST).floor().min(1e9) as usize
    };
    // (the formula's rounding put right)
    while i > 0 && start(i) > t {
        i -= 1;
    }
    while start(i + 1) <= t {
        i += 1;
    }
    i
}

/// When round i's count leaves for the pile, and when it lands.
fn leaves(i: usize) -> f64 {
    start(i) + COUNTED_AT * duration(i)
}

fn lands(i: usize) -> f64 {
    leaves(i) + FLIGHT
}

/// The next round to be shown in the urn after round s: the first to start at least
/// `SHOWN_FOR` after it.
fn next_shown(s: usize) -> usize {
    let goal = start(s) + SHOWN_FOR;
    let i = round_at(goal);
    let i = if start(i) < goal - 1e-9 { i + 1 } else { i };
    i.max(s + 1)
}

// ----- what the scene can be set to ------------------------------------------------------

/// What the lot is a lot of, which names its parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Story {
    Balls,
    Cards,
    Fish,
    Tea,
}

/// The third chart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lens {
    /// The variance factor against n.
    Spread,
    /// The gap to the binomial against the size of the lot.
    Gap,
    /// The likelihood of a lake's size.
    Lake,
    /// The two-by-two table.
    Table,
}

const LENSES: [Lens; 4] = [Lens::Spread, Lens::Gap, Lens::Lake, Lens::Table];

impl Lens {
    fn tab(self, narrow: bool) -> &'static str {
        match (self, narrow) {
            (Lens::Spread, _) => "the spread",
            (Lens::Gap, false) => "near the binomial",
            (Lens::Gap, true) => "binomial",
            (Lens::Lake, false) => "likelihood of $N$",
            (Lens::Lake, true) => "lake size",
            (Lens::Table, false) => r"$2 \times 2$ table",
            (Lens::Table, true) => "table",
        }
    }

    fn index(self) -> usize {
        LENSES.iter().position(|l| *l == self).unwrap_or(0)
    }
}

/// Everything a lesson sets.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setup {
    /// N, the lot; K of them marked; n drawn.
    big_n: u32,
    marked: u32,
    n: u32,
    /// Each ball put back before the next draw (the binomial).
    put_back: bool,
    /// How much likelier a marked ball is to be drawn than an unmarked one (1: all alike).
    weight: f64,
    story: Story,
    lens: Lens,
    /// The count asked about: lit on the bars; the k of the catch, of the table.
    asked: u32,
    /// The seed of the rounds.
    seed: u64,
}

impl Setup {
    /// Inside the sliders' ranges, whatever was asked.
    fn kept(mut self) -> Setup {
        self.big_n = self.big_n.clamp(1, MOST_N);
        self.marked = self.marked.min(self.big_n);
        self.n = self.n.clamp(1, self.big_n);
        self.weight = if self.weight.is_finite() { self.weight.clamp(0.1, 10.0) } else { 1.0 };
        self.asked = self.asked.min(self.n);
        self
    }

    fn share(&self) -> f64 {
        self.marked as f64 / self.big_n.max(1) as f64
    }

    fn mean(&self) -> f64 {
        self.n as f64 * self.share()
    }

    /// The variance with each ball put back, n p (1 − p).
    fn var_binom(&self) -> f64 {
        self.mean() * (1.0 - self.share())
    }

    /// The variance without, that times (N − n)/(N − 1).
    fn var_hyper(&self) -> f64 {
        self.var_binom() * factor(self.big_n, self.n)
    }

    /// What the marked ones are called.
    fn marked_word(&self) -> &'static str {
        match self.story {
            Story::Balls | Story::Fish => "marked",
            Story::Cards => "aces",
            Story::Tea => "milk first",
        }
    }
}

/// One of the things to try.
struct Trial {
    button: &'static str,
    caption: &'static str,
    setup: Setup,
}

#[allow(clippy::too_many_arguments)]
const fn setup(big_n: u32, marked: u32, n: u32, story: Story, lens: Lens, asked: u32, weight: f64, seed: u64) -> Setup {
    Setup { big_n, marked, n, put_back: false, weight, story, lens, asked, seed }
}

/// The scene as it opens: an urn of twenty, eight marked, half of it drawn, where the
/// two ways of drawing differ most plainly.
const OPENING: Setup = setup(20, 8, 10, Story::Balls, Lens::Spread, 4, 1.0, 5);

const TRIALS: [Trial; 6] = [
    Trial {
        button: "aces in a hand",
        caption: r"Five cards from a deck of 52, four of them aces. No ace at all has chance 0.659, and at least one 0.341; a hand dealt with each card put back would have no ace with chance 0.670. Five cards are under a tenth of the deck, so the factor $(N - n)/(N - 1) = 47/51 = 0.92$ is near 1 and the two sets of bars are close. Several kinds counted at once go the same way: two aces and three kings come in $\binom{4}{2}\binom{4}{3} = 24$ of the 2 598 960 hands.",
        setup: setup(52, 4, 5, Story::Cards, Lens::Spread, 1, 1.0, 11),
    },
    Trial {
        button: "draw the whole lot",
        caption: r"Twenty balls, eight marked, and all twenty drawn: every round finds exactly 8 marked, so the green bar stands alone at 8 with height 1 and the spread is 0, the factor's end at $n = N$. Put each ball back and the count still averages 8 but spreads with standard deviation 2.19 (the orange bars): putting back is what lets a count vary when the whole lot is drawn.",
        setup: setup(20, 8, 20, Story::Balls, Lens::Spread, 8, 1.0, 3),
    },
    Trial {
        button: "a lot 100 times the sample",
        caption: r"Twenty drawn from 2 000, of which 600 are marked: the two sets of bars can hardly be told apart. The largest gap between their cumulative curves is 0.0013. The usual rule of thumb, a sample of at most a twentieth of the lot, allows a lot as small as 400: there the gap is 0.0065, still small. The chart below shows the gap shrinking about as $1/N$.",
        setup: setup(2000, 600, 20, Story::Balls, Lens::Gap, 6, 1.0, 7),
    },
    Trial {
        button: "fish in a lake",
        caption: r"In a lake of 400 fish, 40 were caught, marked and let go; once they have mixed in, 40 are caught again, and the first catch here holds 3 marked. The fisher does not know $N$: its likelihood peaks at $\hat N = 533$, the whole number under $Kn/k$, and stays within 1.92 of its peak, in logarithms, from 231 up to 2 023: it falls steeply below and slowly above. With $k = 0$ (click its bar) it has no peak: the larger the lake, the likelier a catch with no marked fish.",
        setup: setup(400, 40, 40, Story::Fish, Lens::Lake, 3, 1.0, 3),
    },
    Trial {
        button: "eight cups of tea",
        caption: r"Eight cups, four with the milk poured first; a taster picks the four she thinks they are. If she cannot tell, every choice of four is as likely: 70 in all, and one of them is all four right, chance $1/70 = 0.014$. Three right would not convince: three or more come up by chance 17 times in 70, 0.24. The chi-square test of the same table, the approximation for large counts, would give 0.0047 for all four right, against the exact two-sided 0.029.",
        setup: setup(8, 4, 4, Story::Tea, Lens::Table, 4, 1.0, 2),
    },
    Trial {
        button: "fish that shun the net",
        caption: r"The same lake, but a fish once caught and marked is half as likely as the others to be caught again: the draws are no longer equally likely among what is left. Catches now hold too few marked fish: the cyan pile sits left of the green bars. The first catch here has 2, so the estimate is 800, twice the lake; over the thousand catches drawn, the median estimate is 800 too, and 9 % of the catches find no marked fish and give no estimate at all.",
        setup: setup(400, 40, 40, Story::Fish, Lens::Lake, 2, 0.5, 6),
    },
];

// ----- what is worked out for the settings ---------------------------------------------

/// The two distributions for the settings, and what is read from them.
#[derive(Clone, Debug, Default)]
struct Worked {
    key: (u32, u32, u32),
    /// The hypergeometric's probabilities from k = `first`, and the binomial's from 0.
    first: u32,
    hyper: Vec<f64>,
    binom: Vec<f64>,
    /// The largest gap between their cumulative curves.
    gap: f64,
}

impl Worked {
    fn of(s: &Setup) -> Worked {
        let (first, hyper) = hyper_probs(s.big_n, s.marked, s.n);
        let binom = binom_probs(s.n, s.share());
        let gap = cdf_gap(&hyper_on_all(s.big_n, s.marked, s.n), &binom);
        Worked { key: (s.big_n, s.marked, s.n), first, hyper, binom, gap }
    }

    fn hyper_at(&self, k: u32) -> f64 {
        if k < self.first {
            0.0
        } else {
            self.hyper.get((k - self.first) as usize).copied().unwrap_or(0.0)
        }
    }

    /// The k from which on, and up to which, either distribution has a chance worth a
    /// bar (above a ten-thousandth).
    fn bulk(&self) -> (u32, u32) {
        let mut lo = u32::MAX;
        let mut hi = 0;
        let mut take = |k: u32, p: f64| {
            if p > 1e-4 {
                lo = lo.min(k);
                hi = hi.max(k);
            }
        };
        for (i, p) in self.hyper.iter().enumerate() {
            take(self.first + i as u32, *p);
        }
        for (k, p) in self.binom.iter().enumerate() {
            take(k as u32, *p);
        }
        if lo > hi {
            (0, 0)
        } else {
            (lo, hi)
        }
    }
}

/// The gap to the binomial for lots from n to a thousand times n with the same share
/// marked: (log₁₀ of N/n, the gap) at `GAP_POINTS` sizes, for the chart "near the
/// binomial". Each costs a list of probabilities: worked out when the settings change.
const GAP_POINTS: usize = 81;

fn gap_curve(n: u32, big_n: u32, marked: u32) -> Vec<(f64, f64)> {
    let share = marked as f64 / big_n.max(1) as f64;
    let step = least_lot(big_n, marked) as f64;
    let binom = binom_probs(n, share);
    (0..GAP_POINTS)
        .map(|i| {
            let goal = n as f64 * 10f64.powf(3.0 * i as f64 / (GAP_POINTS - 1) as f64);
            // (a lot whose share marked is exactly the same, where one is near: else the
            // nearest whole number marked, which wobbles the share at small lots)
            let big_n = if step <= 0.5 * goal { (goal / step).round() * step } else { goal.round() }.max(n as f64);
            big_n as u32
        })
        .fold(Vec::<u32>::new(), |mut lots, big_n| {
            if lots.last() != Some(&big_n) {
                lots.push(big_n);
            }
            lots
        })
        .into_iter()
        .map(|big_n| ((big_n as f64 / n as f64).log10(), gap_at(big_n, n, share, &binom)))
        .collect()
}

/// The smallest lot with exactly the share `marked`/`big_n` marked: big_n over the
/// greatest common divisor of the two.
fn least_lot(big_n: u32, marked: u32) -> u32 {
    let (mut a, mut b) = (big_n, marked);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    big_n / a.max(1)
}

/// The gap to the binomial (whose probabilities are `binom`) for a lot of `big_n` with
/// the same share marked (as near as a whole number of marked ones comes).
fn gap_at(big_n: u32, n: u32, share: f64, binom: &[f64]) -> f64 {
    let marked = (share * big_n as f64).round() as u32;
    cdf_gap(&hyper_on_all(big_n, marked.min(big_n), n.min(big_n)), binom)
}

/// The gap where the usual rule of thumb draws the line: a lot twenty times the sample.
fn gap_at_thumb(n: u32, share: f64) -> f64 {
    gap_at(20 * n, n, share, &binom_probs(n, share))
}

// ----- the scene ---------------------------------------------------------------------------

pub struct Hypergeom {
    setup: Setup,
    worked: Worked,
    /// The gap curve and the (n, K/N) it is for.
    gaps: ((u32, u64), Vec<(f64, f64)>),
    draws: Draws,
    /// Every round's count of marked ones, for the rounds made so far.
    counts: Vec<u32>,
    /// How many rounds of each count have landed in the pile (k = 0 to n), and how many
    /// in all.
    tally: Vec<u32>,
    landed: usize,
    /// The run's clock (seconds of the scene's time) and whether it goes.
    clock: f64,
    playing: bool,
    /// The round shown in the urn, its balls in the order drawn, and the next to be shown.
    shown: usize,
    /// How many rounds have been shown since the run began (its parity marks the batch
    /// of the drawn balls: see `draw_balls`).
    shows: usize,
    picks: Vec<u32>,
    next: usize,
    scratch: Vec<u32>,
    /// Where each ball sits in the urn (a shuffle, so the marked ones are spread about).
    slot_of: Vec<u32>,
    look: Look,
    /// The window last drawn in (a new one is drawn at once, without gliding).
    canvas: Option<Vec2>,
}

/// What is drawn, gliding to what the numbers say.
#[derive(Default)]
struct Look {
    hyper: Bars,
    binom: Bars,
    sample: Bars,
    /// The main chart's x range and top; the lens's ranges.
    main: Glide,
    lens: Glide,
    main_x: Axis,
    main_y: Axis,
    lens_x: Axis,
    lens_y: Axis,
    main_labels: Labels,
    lens_labels: Labels,
    /// The rounds' mean, standard deviation and variance over the binomial's, once there
    /// are `HELD` of them (empty before).
    moments: Glide,
    /// The likelihood curve as last worked out: its key and points.
    lake: (Option<[u64; 5]>, Vec<(f64, f64)>),
    moving: bool,
}

/// The settings of the main chart's glide: x from, x to, the top.
const MAIN_LEN: usize = 3;

impl Hypergeom {
    fn create() -> Hypergeom {
        let mut s = Hypergeom {
            setup: OPENING,
            worked: Worked::default(),
            gaps: ((0, 0), Vec::new()),
            draws: Draws::new(0, 1, 0),
            counts: Vec::new(),
            tally: Vec::new(),
            landed: 0,
            clock: 0.0,
            playing: true,
            shown: 0,
            shows: 0,
            picks: Vec::new(),
            next: 0,
            scratch: Vec::new(),
            slot_of: Vec::new(),
            look: Look::default(),
            canvas: None,
        };
        s.apply(OPENING);
        s
    }

    /// Set up one of the experiments.
    fn set_up(&mut self, k: usize) {
        if let Some(t) = TRIALS.get(k) {
            self.apply(t.setup);
        }
    }

    /// The number drawn and the number marked swapped (where none is marked, nothing:
    /// at least one is always drawn).
    fn swap(&mut self) {
        let mut s = self.setup;
        if s.marked >= 1 {
            (s.marked, s.n) = (s.n, s.marked);
            s.story = Story::Balls;
            self.apply(s);
        }
    }

    /// The unmarked counted instead: K becomes N − K, and the count asked about n − k.
    fn mirror(&mut self) {
        let mut s = self.setup;
        s.marked = s.big_n - s.marked;
        s.asked = s.n - s.asked.min(s.n);
        s.story = Story::Balls;
        self.apply(s);
    }

    /// Take these settings and start the rounds again.
    fn apply(&mut self, s: Setup) {
        self.setup = s.kept();
        self.restart();
    }

    /// The rounds from the start, with the settings as they are.
    fn restart(&mut self) {
        self.setup = self.setup.kept();
        let s = self.setup;
        self.refresh();
        self.draws = Draws::new(s.seed, s.big_n, s.marked);
        self.counts.clear();
        self.tally = vec![0; s.n as usize + 1];
        self.landed = 0;
        self.clock = 0.0;
        self.playing = true;
        self.shown = 0;
        self.shows = 0;
        self.picks.clear();
        self.next = 0;
        // (the urn's arrangement: its own seed, so that the rounds do not move it)
        if self.slot_of.len() != s.big_n as usize {
            let mut slots: Vec<u32> = (0..s.big_n).collect();
            Rng::new(0x5EED ^ s.big_n as u64).shuffle(&mut slots);
            self.slot_of = slots;
        }
        // the first round is made at once, so that the urn has something to show
        self.advance(0.0);
    }

    /// What depends on the settings, brought up to date.
    fn refresh(&mut self) {
        self.setup = self.setup.kept();
        let s = self.setup;
        if self.worked.key != (s.big_n, s.marked, s.n) || self.worked.hyper.is_empty() {
            self.worked = Worked::of(&s);
        }
        let key = (s.n, s.share().to_bits());
        if s.lens == Lens::Gap && self.gaps.0 != key {
            self.gaps = (key, gap_curve(s.n, s.big_n, s.marked));
        }
    }

    /// The clock `dt` seconds on (while it goes), the rounds that have started made, and
    /// the counts that have landed put in the pile.
    fn advance(&mut self, dt: f64) {
        if self.playing && dt.is_finite() {
            self.clock += dt.max(0.0);
        }
        let s = self.setup;
        let due = (round_at(self.clock) + 1).min(ROUNDS);
        // (at most so many in a frame: a long pause catches up over a few frames)
        let mut made = 0;
        while self.counts.len() < due && made < 200 {
            let i = self.counts.len();
            let k = self.draws.round(s.n, s.put_back, s.weight, &mut self.scratch);
            self.counts.push(k);
            if i == self.next {
                self.shown = i;
                self.shows += 1;
                std::mem::swap(&mut self.picks, &mut self.scratch);
                self.next = next_shown(i);
            }
            made += 1;
        }
        if self.counts.len() < due {
            self.clock = self.clock.min(start(self.counts.len()));
        }
        while self.landed < self.counts.len() && lands(self.landed) <= self.clock {
            if let Some(t) = self.tally.get_mut(self.counts[self.landed] as usize) {
                *t += 1;
            }
            self.landed += 1;
        }
        if self.landed >= ROUNDS {
            self.playing = false;
        }
    }

    /// All the rounds at once (the tests of this file).
    #[cfg(test)]
    fn finish(&mut self) {
        while self.landed < ROUNDS {
            self.advance(1.0);
        }
    }

    fn done(&self) -> bool {
        self.landed >= ROUNDS
    }

    /// The share of the rounds landed that gave each count (k = 0 to n); while fewer
    /// than `HELD` have landed, each counts 1/`HELD` (a pile of blocks of one size), so
    /// that the first rounds do not stand as tall as the chart.
    fn shares(&self) -> Vec<f64> {
        let total = self.landed.max(HELD) as f64;
        self.tally.iter().map(|c| *c as f64 / total).collect()
    }

    /// The mean and variance of the counts landed (the variance dividing by the number
    /// of rounds less one), with how many: None with fewer than two.
    fn sample_moments(&self) -> Option<(f64, f64, usize)> {
        let n = self.landed;
        if n < 2 {
            return None;
        }
        let (mut sum, mut sq) = (0.0, 0.0);
        for (k, c) in self.tally.iter().enumerate() {
            sum += k as f64 * *c as f64;
            sq += (k * k) as f64 * *c as f64;
        }
        let mean = sum / n as f64;
        Some((mean, ((sq - n as f64 * mean * mean) / (n - 1) as f64).max(0.0), n))
    }

    /// For the lake: each catch's estimate (by its count), and the median of them over
    /// the catches landed (infinite where more than half found no marked fish).
    fn median_estimate(&self) -> Option<f64> {
        let s = &self.setup;
        let total = self.landed;
        if total == 0 {
            return None;
        }
        // estimates fall as k grows: walk k down from the top, the largest k first, so
        // that the estimates come in rising order
        let mut seen = 0usize;
        for k in (0..self.tally.len()).rev() {
            seen += self.tally[k] as usize;
            if 2 * seen > total {
                return Some(lake_estimate(s.marked, s.n, k as u32).map_or(f64::INFINITY, |e| e as f64));
            }
        }
        None
    }

    /// The share of the catches landed with no marked fish.
    fn share_empty(&self) -> f64 {
        self.tally.first().copied().unwrap_or(0) as f64 / self.landed.max(1) as f64
    }
}

// ----- the layout ----------------------------------------------------------------------------

/// Where everything goes in a window.
#[derive(Clone, Copy, Debug)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Only the main chart: the window is too small for the rest.
    compact: bool,
    big: f32,
    text: f32,
    small: f32,
    /// The region for the urn and the drawn balls, with the urn's heading above it.
    balls: Rect,
    /// The counting formula: its top-left and width.
    sum: Vec2,
    sum_width: f32,
    /// The main chart and the third one (their plots' rectangles), the third's tabs.
    main: Rect,
    lens: Rect,
    tabs: [Rect; 4],
    /// The buttons: without and with putting back; play; again.
    put: [Rect; 2],
    play: Rect,
    again: Rect,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 760.0;
        let compact = view.y < if narrow { 560.0 } else { 460.0 } || view.x < 300.0;
        let (big, text, small) = if narrow { (12.5, 11.5, 10.5) } else { (14.0, 12.5, 11.5) };
        let side = if narrow { 10.0 } else { 22.0 };
        let top = inset.max(0.0) + if narrow { 8.0 } else { 14.0 };
        let r = |x0: f32, y0: f32, x1: f32, y1: f32| (Vec2::new(x0, y0), Vec2::new(x1.max(x0 + 1.0), y1.max(y0 + 1.0)));
        let none = r(0.0, 0.0, 0.0, 0.0);
        let mut lay = Layout {
            view,
            narrow,
            compact,
            big,
            text,
            small,
            balls: none,
            sum: Vec2::ZERO,
            sum_width: 0.0,
            main: none,
            lens: none,
            tabs: [none; 4],
            put: [none; 2],
            play: none,
            again: none,
        };
        if compact {
            lay.main = r(side + 34.0, top + 44.0, view.x - side - 6.0, view.y - 40.0);
            return lay;
        }
        let button_h = if narrow { 26.0 } else { 28.0 };
        let four = |x0: f32, x1: f32, y: f32| {
            let row = plot::even_row(4, x0, x1, y, button_h, 6.0);
            [0, 1, 2, 3].map(|i| row.get(i).copied().unwrap_or(none))
        };
        if narrow {
            let x1 = view.x - side;
            let bottom = view.y - 8.0;
            // from the foot up: the buttons, the third chart, its tabs; from the top
            // down: the urn, the sum, the main chart
            let row = four(side, x1, bottom - button_h);
            (lay.put, lay.play, lay.again) = ([row[0], row[1]], row[2], row[3]);
            let h = view.y - top;
            let balls_h = (h * 0.25).clamp(120.0, 230.0);
            lay.balls = r(side, top + 18.0, x1, top + 18.0 + balls_h);
            lay.sum = Vec2::new(side, lay.balls.1.y + 6.0);
            lay.sum_width = x1 - side;
            let main_top = lay.sum.y + 34.0 + 44.0;
            let lens_bottom = bottom - button_h - 34.0;
            let room = (lens_bottom - main_top - 36.0 - button_h - 8.0 - 44.0).max(40.0);
            let main_h = room * 0.6;
            lay.main = r(side + 34.0, main_top, x1 - 4.0, main_top + main_h);
            let tabs_y = lay.main.1.y + 36.0;
            lay.tabs = four(side, x1, tabs_y);
            lay.lens = r(side + 34.0, tabs_y + button_h + 8.0 + 44.0, x1 - 4.0, lens_bottom);
        } else {
            let column = (view.x * 0.36).clamp(250.0, 470.0);
            let (c0, c1) = (side, side + column);
            let bottom = view.y - 16.0;
            // the left column: the urn, the sum, the buttons
            let buttons_y = bottom - 2.0 * button_h - 8.0;
            let two = |y: f32| {
                let row = plot::even_row(2, c0, c1, y, button_h, 8.0);
                [row.first().copied().unwrap_or(none), row.get(1).copied().unwrap_or(none)]
            };
            lay.put = two(buttons_y);
            [lay.play, lay.again] = two(buttons_y + button_h + 8.0);
            let sum_h = 92.0;
            lay.balls = r(c0, top + 22.0, c1, buttons_y - sum_h - 12.0);
            lay.sum = Vec2::new(c0, lay.balls.1.y + 10.0);
            lay.sum_width = column;
            // the right: the main chart over the third
            let (x0, x1) = (c1 + 74.0, view.x - side);
            let main_top = top + 44.0;
            let room = bottom - main_top - 34.0 - 30.0 - button_h - 10.0 - 44.0 - 34.0;
            let main_h = (room * 0.56).max(40.0);
            lay.main = r(x0, main_top, x1, main_top + main_h);
            let tabs_y = lay.main.1.y + 40.0;
            lay.tabs = four(x0 - 40.0, x1, tabs_y);
            lay.lens = r(x0, tabs_y + button_h + 10.0 + 44.0, x1, bottom - 34.0);
        }
        lay
    }
}

/// Where the balls go: the urn's slots and the drawn ones', on a grid of one spacing
/// fitted to the region (as large as lets all of them in, up to a most).
#[derive(Clone, Copy, Debug)]
struct Grid {
    /// Pixels from one ball to the next; balls in a row.
    step: f32,
    cols: usize,
    /// The urn's box and the drawn balls' box.
    urn: Rect,
    tray: Rect,
}

/// The room between the urn and the drawn balls, for the drawn ones' heading.
const TRAY_GAP: f32 = 30.0;

impl Grid {
    fn of(region: Rect, big_n: u32, n: u32) -> Grid {
        let (w, h) = (region.1.x - region.0.x, region.1.y - region.0.y);
        let fits = |step: f32| {
            let cols = ((w - 8.0) / step).floor().max(1.0) as usize;
            let rows = |count: u32| (count as usize).div_ceil(cols).max(1) as f32;
            (cols, (rows(big_n) + rows(n)) * step + TRAY_GAP + 16.0 <= h)
        };
        let mut step = 54.0f32;
        while step > 2.0 && !fits(step).1 {
            step *= 0.97;
        }
        let cols = fits(step).0;
        let rows = |count: u32| (count as usize).div_ceil(cols).max(1) as f32;
        let width = (cols as f32 * step).min(w);
        let x0 = region.0.x + 0.5 * (w - width);
        let urn = (Vec2::new(x0, region.0.y), Vec2::new(x0 + width, region.0.y + rows(big_n) * step + 8.0));
        let tray_top = urn.1.y + TRAY_GAP;
        let tray = (Vec2::new(x0, tray_top), Vec2::new(x0 + width, tray_top + rows(n) * step + 8.0));
        Grid { step, cols, urn, tray }
    }

    fn cell(&self, from: Vec2, i: usize) -> Vec2 {
        let (row, col) = (i / self.cols.max(1), i % self.cols.max(1));
        from + Vec2::new(4.0 + (col as f32 + 0.5) * self.step, 4.0 + (row as f32 + 0.5) * self.step)
    }

    fn urn_at(&self, slot: usize) -> Vec2 {
        self.cell(self.urn.0, slot)
    }

    fn tray_at(&self, j: usize) -> Vec2 {
        self.cell(self.tray.0, j)
    }

    fn size(&self) -> f32 {
        (self.step * 0.74).max(2.0)
    }
}

// ----- the frame ---------------------------------------------------------------------------

// The kinds of lines drawn, each its own batch (see `plot::apart`).
const SAMPLE: u8 = OWN;
const LENS_LINE: u8 = OWN + 1;
const LENS_MARKS: u8 = OWN + 2;
const MAIN_LEADERS: u8 = OWN + 3;
const LENS_LEADERS: u8 = OWN + 4;
const BOXES: u8 = OWN + 5;
const SPIKES: u8 = OWN + 6;
const SAMPLE_MARKS: u8 = OWN + 7;
// and of dots
const URN_DOTS: u8 = 0;
const TRAY_DOTS: u8 = 1;
const LENS_DOTS: u8 = 2;

/// A marked ball, and an unmarked one.
const MARKED: Color = pal::RED;
const PLAIN: Color = Color::hex(0xAEB6C6);

/// Every batch the scene draws in, in the same order in every frame.
fn hold_batches(f: &mut Frame) {
    plot::hold(
        f,
        &[AXES, CURVES, MARKS, plot::BUTTONS, SAMPLE, LENS_LINE, LENS_MARKS, MAIN_LEADERS, LENS_LEADERS, BOXES, SPIKES, SAMPLE_MARKS],
        &[MARKS, LENS_MARKS],
        &[URN_DOTS, TRAY_DOTS, LENS_DOTS],
    );
}

/// A smooth step from 0 to 1.
fn ease(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// A small filled disc on the screen (triangles, which `eidos motion` does not follow:
/// for what comes and goes many at a time).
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

/// The outline of a rectangle in the batch of `kind`.
fn outline(f: &mut Frame, kind: u8, (a, b): Rect, width: f32, color: Color) {
    plot::path_of(f, kind, &[a, Vec2::new(b.x, a.y), b, Vec2::new(a.x, b.y), a], width, color);
}

/// A chance as the panel writes it: three figures, a power of ten below a thousandth.
fn chance(p: f64) -> String {
    format!("${}$", num_sig(p, 3))
}

impl Scene for Hypergeom {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        // (the counts in flight move with the run's clock, which goes only while it plays)
        self.playing || self.look.moving
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("click a bar: ask about that count    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        ui::note(
            ui,
            r"A lot of $N$ things, $K$ of them marked. Draw $n$ of them one at a time without putting any back, and count the marked ones: the count $X$ is hypergeometric. Every draw changes what is left, so the draws are not independent. The chance of each count is a matter of counting: the ways to choose $k$ of the $K$ marked, times the ways to choose the other $n - k$ of the $N - K$ unmarked, over the ways to choose $n$ of $N$.",
        );
        ui::equation(ui, r"P(X = k) = \frac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}}");
        ui::note(
            ui,
            r"Put each ball back before the next draw and the count is binomial, $n$ independent tries with chance $p = K/N$. The mean is $nK/N$ either way; without putting back the variance is the binomial's times $(N - n)/(N - 1)$, smaller once two or more are drawn.",
        );

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "The lot and the draw");
        let mut s = self.setup;
        let mut big_n = s.big_n as usize;
        let mut marked = s.marked as usize;
        let mut n = s.n as usize;
        let mut lot = false;
        lot |= ui::slider_int_log(ui, "the lot $N$", &mut big_n, 1..=MOST_N as usize);
        lot |= ui::slider_int(ui, "marked $K$", &mut marked, 0..=big_n);
        lot |= ui::slider_int(ui, "drawn $n$", &mut n, 1..=big_n);
        let mut how = s.put_back as usize;
        lot |= ui::choice(ui, &["none put back", "each put back"], &mut how);
        let mut weight = s.weight as f32;
        let shy = ui::slider_log(ui, "pull of a marked one $w$", &mut weight, 0.1..=10.0);
        ui::note(ui, r"A marked ball left is $w$ times as likely as an unmarked one to come out next. At $w = 1$ every ball left is as likely as every other; below 1 the marked ones hang back (fish that shun the net once caught), above 1 they come forward. The bars stay those of equally likely draws, to compare.");
        if lot || shy {
            s.big_n = big_n as u32;
            s.marked = marked as u32;
            s.n = n as u32;
            s.put_back = how == 1;
            s.weight = weight as f64;
            if s.story == Story::Cards && (s.big_n != 52 || s.marked != 4) {
                s.story = Story::Balls;
            }
            self.apply(s);
        }
        let mut asked = self.setup.asked as usize;
        if ui::slider_int(ui, "count asked about $k$", &mut asked, 0..=self.setup.n as usize) {
            self.setup.asked = asked as u32;
        }
        ui::note(ui, "Or click its bar. It is lit on the bars, and it is the catch's count for the likelihood of the lake and the table's count for the test.");
        match ui::buttons(ui, &[r"swap $n$ and $K$", "count the unmarked"]) {
            Some(0) => self.swap(),
            Some(1) => self.mirror(),
            _ => {}
        }
        ui::note(ui, r"Two symmetries. Swapping the number drawn with the number marked leaves the green bars where they were (not the orange): $\binom{K}{k}\binom{N-K}{n-k}/\binom{N}{n} = \binom{n}{k}\binom{N-n}{K-k}/\binom{N}{K}$, choosing which balls are marked and which are drawn being the same choice made the other way round. Counting the unmarked ones instead turns all the bars round: $n - X$ is hypergeometric with $N - K$ marked. (With none marked there is nothing to swap: at least one is always drawn.)");

        ui::section(ui, "The rounds");
        ui.horizontal(|ui| {
            if ui.button(if self.playing { "pause" } else if self.done() { "draw again" } else { "go on" }).clicked() {
                if self.done() {
                    self.setup.seed = self.setup.seed.wrapping_add(1);
                    self.restart();
                } else {
                    self.playing = !self.playing;
                }
            }
            if ui.button("new rounds").clicked() {
                self.setup.seed = self.setup.seed.wrapping_add(1);
                self.restart();
            }
        });
        ui::note(ui, r"A thousand rounds, each $n$ draws from the full lot: the first slowly, then faster, only one in so many shown in the urn. Every one is simulated.");
        ui::section(ui, "The third chart");
        let names: Vec<&str> = LENSES.iter().map(|l| l.tab(false)).collect();
        let mut lens = self.setup.lens.index();
        if ui::choice(ui, &names, &mut lens) {
            self.setup.lens = LENSES[lens];
        }
        ui::note(ui, r"The spread: the variance factor against $n$. Near the binomial: the gap between the two against the size of the lot, the share marked kept. Likelihood of $N$: what $k$ marked in a catch says about the size of the lake. The table: the same count as a two-by-two table, and Fisher's exact test.");
        self.refresh();

        ui::section(ui, "Reading the picture");
        let mut key = vec![
            (MARKED, "red balls: the marked ones; grey: the others. Those drawn move down to the row under the urn"),
            (TRUTH, "green bars: the hypergeometric, the chance of each count drawn with none put back"),
            (OTHER, "orange bars: the binomial, the chance of each count with each ball put back"),
            (DATA, "cyan: the rounds drawn here, the share giving each count (the first twenty a twentieth each); each round's count flies into the pile"),
            (pal::TEXT, r"dashed: the mean; across the top, one standard deviation either side of the mean, each in its distribution's colour"),
        ];
        match self.setup.lens {
            Lens::Spread => key.push((TRUTH, r"the spread: the factor $(N - n)/(N - 1)$ for every $n$, a dot at this one; cyan, the rounds' variance over the binomial's")),
            Lens::Gap => key.push((ALARM, r"pink: the largest gap between the cumulative curves, for lots from $n$ to $1\,000n$; dashed, the rule of thumb $N = 20n$")),
            Lens::Lake => {
                key.push((ESTIMATE, r"yellow: the likelihood of the lake's size $N$, its peak $\hat N$, and the sizes within 1.92 of the peak in logarithms (the band)"));
                key.push((TRUTH, r"green dashed: the lake as it really is"));
                key.push((DATA, r"cyan spikes: each catch's estimate $Kn/k$, as often as it came up"));
            }
            Lens::Table => {
                key.push((ASSUMED, "purple bars: the hypergeometric as the chance of each table if there is no association"));
                key.push((ALARM, "pink: the tables at least as lopsided as the one asked about, whose chances add up to the test's $p$-value"));
            }
        }
        ui::key(ui, &key);

        ui::section(ui, "Words");
        ui::term(ui, "Hypergeometric:", r"the count of marked ones among $n$ drawn without putting back from $N$, $K$ of which are marked.");
        ui::term(ui, "Binomial:", r"the count of successes in $n$ independent tries with the same chance $p$: drawing with each ball put back, $p = K/N$.");
        ui::term(ui, r"$\binom{a}{b}$:", r"the number of ways to choose $b$ things of $a$, order not counting: $a!/(b!\,(a - b)!)$.");
        ui::term(ui, "Finite population correction:", r"the factor $(N - n)/(N - 1)$ by which drawing without putting back shrinks the binomial's variance.");
        ui::term(ui, "Largest gap:", r"the greatest difference, over $k$, between the chances of a count at most $k$ under the two distributions.");
        ui::term(ui, "Likelihood:", r"the chance of the data actually seen, as a function of the unknown (here the lake's size $N$); its peak is the maximum likelihood estimate.");
        ui::term(ui, "Mark and recapture:", r"counting a population by marking $K$, catching $n$ again and counting the $k$ marked: $\hat N$ is about $Kn/k$.");
        ui::term(ui, "Two-by-two table:", "counts sorted two ways at once, two rows by two columns; its margins are the rows' and columns' totals.");
        ui::term(ui, "Fisher's exact test:", r"with both margins fixed and no association, one cell of the table is hypergeometric: the $p$-value is the chance of a table at least as lopsided as the one seen.");

        ui::section(ui, "Numbers");
        let s = self.setup;
        let w = &self.worked;
        ui::readout(ui, "lot, marked, drawn", format!("{}, {}, {}", num_count(s.big_n), num_count(s.marked), num_count(s.n)));
        ui::readout(ui, &format!(r"$P(X = {})$ none put back", s.asked), chance(w.hyper_at(s.asked)));
        ui::readout(ui, &format!(r"$P(X = {})$ each put back", s.asked), chance(w.binom.get(s.asked as usize).copied().unwrap_or(0.0)));
        ui::readout(ui, r"mean $nK/N$", num_sig(s.mean(), 4));
        ui::readout(ui, "standard deviation, none put back", num_sig(s.var_hyper().sqrt(), 3));
        ui::readout(ui, "standard deviation, each put back", num_sig(s.var_binom().sqrt(), 3));
        ui::readout(ui, r"factor $(N - n)/(N - 1)$", num_sig(factor(s.big_n, s.n), 3));
        ui::readout(ui, "largest gap between the cumulative curves", format!("${}$", num_sig(w.gap, 2)));
        ui::readout(ui, "rounds landed", num_count(self.landed));
        if let Some((mean, var, _)) = self.sample_moments() {
            ui::readout(ui, "  their mean", num_sig(mean, 4));
            ui::readout(ui, "  their variance", num_sig(var, 3));
        }
        if s.lens == Lens::Lake {
            ui::readout(
                ui,
                &format!(r"estimate $\hat N$ from $k = {}$", s.asked),
                lake_estimate(s.marked, s.n, s.asked).map_or("none: no peak".to_string(), num_count),
            );
            if let Some((lo, hi)) = lake_interval(s.marked, s.n, s.asked) {
                ui::readout(ui, "  within 1.92 of the peak", format!("{} to {}", num_count(lo as u64), hi.map_or("beyond".to_string(), |h| num_count(h as u64))));
            }
            if let Some(m) = self.median_estimate() {
                ui::readout(ui, "  median estimate of the catches", if m.is_finite() { num_count(m as u64) } else { "none".to_string() });
                ui::readout(ui, "  catches with no marked fish", format!("{} %", num(100.0 * self.share_empty(), 1)));
            }
        }
        if s.lens == Lens::Table {
            let (one, two) = fisher(s.big_n, s.marked, s.n, s.asked);
            ui::readout(ui, r"$p$, one-sided (as many or more)", chance(one));
            ui::readout(ui, r"$p$, two-sided", chance(two));
            if let Some((stat, p)) = chi_square(s.big_n, s.marked, s.n, s.asked) {
                ui::readout(ui, r"chi-square $\chi^2$ and its $p$", format!("${}$, ${}$", num_sig(stat, 3), num_sig(p, 2)));
            }
        }
        ui::see_also(
            ui,
            &[
                ("bernoulli", "the binomial: drawing with each ball put back"),
                ("multinomial", "several colours at once"),
                ("likelihood", "the likelihood and its peak, for other models"),
                ("chisquare", "the chi-square test of a table, for large counts"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        hold_batches(f);
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 140.0;
        if !tiny && !lay.compact {
            self.buttons(f, &lay);
        }
        if !tiny {
            self.ask(f, &lay);
        }
        self.refresh();
        self.advance(f.dt as f64);
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        self.follow(f.real_dt, snap);
        if tiny {
            return;
        }
        let grid = Grid::of(lay.balls, self.setup.big_n, self.setup.n);
        let main = self.main_plot(&lay);
        if !lay.compact {
            self.draw_balls(f, &lay, &grid);
            self.draw_sum(f, &lay, &grid);
            self.draw_lens(f, &lay);
        }
        self.draw_main(f, &lay, &main);
        if !lay.compact {
            self.draw_flying(f, &grid, &main);
        }
    }
}

impl Hypergeom {
    /// The buttons over the picture.
    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let size = lay.small;
        let names = if lay.narrow { ["none back", "put back"] } else { ["none put back", "each put back"] };
        for (k, name) in names.into_iter().enumerate() {
            let on = self.setup.put_back == (k == 1);
            if plot::button(f, lay.put[k], name, size, on) && !on {
                self.setup.put_back = k == 1;
                self.restart();
            }
        }
        let word = if self.playing {
            "❚❚ pause"
        } else if self.done() {
            "▶ again"
        } else {
            "▶ go on"
        };
        if plot::button(f, lay.play, word, size, false) {
            if self.done() {
                self.restart();
            } else {
                self.playing = !self.playing;
            }
        }
        if plot::button(f, lay.again, "new rounds", size, false) {
            self.setup.seed = self.setup.seed.wrapping_add(1);
            self.restart();
        }
        for (i, lens) in LENSES.into_iter().enumerate() {
            let on = self.setup.lens == lens;
            if plot::button(f, lay.tabs[i], lens.tab(lay.narrow), size, on) && !on {
                self.setup.lens = lens;
                self.refresh();
            }
        }
    }

    /// A click on the main chart asks about the count under it.
    fn ask(&mut self, f: &mut Frame, lay: &Layout) {
        if !f.clicked_canvas() {
            return;
        }
        let p = self.main_plot(lay);
        if let Some((x, _)) = p.under_pointer(f) {
            let k = x.round();
            if k >= 0.0 && k <= self.setup.n as f64 {
                self.setup.asked = k as u32;
            }
        }
    }

    /// The main chart's goal: its x range and top.
    fn main_goal(&self) -> Vec<f32> {
        let w = &self.worked;
        let s = &self.setup;
        let (mut lo, mut hi) = w.bulk();
        lo = lo.min(s.asked);
        hi = hi.max(s.asked);
        // (at least seven counts across, so that a narrow support still reads as bars)
        let (mut a, mut b) = (lo as f64 - 0.6, hi as f64 + 0.6);
        if b - a < 7.0 {
            let mid = 0.5 * (a + b);
            a = (mid - 3.5).max(-0.6);
            b = a + 7.0;
        }
        let tallest = w.hyper.iter().chain(&w.binom).copied().fold(0.0f64, f64::max);
        let sample = if self.landed >= 30 { self.shares().into_iter().fold(0.0f64, f64::max) } else { 0.0 };
        vec![a as f32, b as f32, (tallest.max(sample) * 1.45).max(0.05) as f32]
    }

    fn main_plot(&self, lay: &Layout) -> Plot {
        let g = &self.look.main.shown;
        if g.len() == MAIN_LEN {
            Plot::new(lay.main, [g[0] as f64, g[1] as f64], [0.0, g[2] as f64])
        } else {
            let goal = self.main_goal();
            Plot::new(lay.main, [goal[0] as f64, goal[1] as f64], [0.0, goal[2] as f64])
        }
    }

    /// Bring the picture `dt` seconds nearer to what the numbers say (`snap`: there at
    /// once).
    fn follow(&mut self, dt: f32, snap: bool) {
        let goal = self.main_goal();
        let lens = self.lens_goal();
        let w = &self.worked;
        let shares = self.shares();
        let moments: Vec<f32> = match self.sample_moments().filter(|m| m.2 >= HELD) {
            Some((m, v, _)) => vec![m as f32, v.sqrt() as f32, (v / self.setup.var_binom()) as f32],
            None => Vec::new(),
        };
        let moments: Vec<f32> = if moments.iter().all(|v| v.is_finite()) { moments } else { Vec::new() };
        let look = &mut self.look;
        if snap {
            look.moments.snap(&moments);
            look.main.snap(&goal);
            look.lens.snap(&lens);
            look.hyper.snap(w.first as i64, &w.hyper);
            look.binom.snap(0, &w.binom);
            look.sample.snap(0, &shares);
            look.moving = false;
            return;
        }
        let mut moving = look.main.follow(&goal, dt, false);
        moving |= look.lens.follow(&lens, dt, false);
        moving |= look.hyper.follow(w.first as i64, &w.hyper, dt);
        moving |= look.binom.follow(0, &w.binom, dt);
        moving |= look.sample.follow(0, &shares, dt);
        moving |= look.moments.follow(&moments, dt, false);
        moving |= look.main_labels.gliding() || look.lens_labels.gliding();
        look.moving = moving;
    }

    // ----- the urn ------------------------------------------------------------------------

    /// The round shown in the urn: the share of its time gone, and whether another is
    /// shown after it (its balls then go back before the next).
    fn shown_phase(&self) -> (f32, bool) {
        let s = self.shown;
        let t0 = start(s);
        let (span, more) = if self.next < ROUNDS { (start(self.next) - t0, true) } else { (duration(s).max(SHOWN_FOR), false) };
        (((self.clock - t0) / span.max(1e-9)).clamp(0.0, 1.0) as f32, more)
    }

    /// Ball j of n of the shown round on its way down: from 0 (in the urn) to 1 (in its
    /// place in the row). The draws take the first 60 % of the round's time.
    fn flight(phase: f32, j: usize, n: usize) -> f32 {
        let each = if n <= 1 { 0.3 } else { 0.25 };
        let first = if n <= 1 { 0.0 } else { (0.6 - each) * j as f32 / (n - 1) as f32 };
        ease((phase - first) / each)
    }

    fn draw_balls(&mut self, f: &mut Frame, lay: &Layout, grid: &Grid) {
        let s = self.setup;
        let marked_word = s.marked_word();
        let size = grid.size();
        let (phase, more) = self.shown_phase();
        // the balls go back once the round is over, before the next is shown
        let back = if more { ease((phase - 0.86) / 0.12) } else { 0.0 };
        let n = self.picks.len();
        let flights: Vec<f32> = (0..n).map(|j| Self::flight(phase, j, n)).collect();
        // the headings
        let urn_head = match s.story {
            Story::Balls => format!(r"the urn: $N = {}$ balls, $K = {}$ marked", num_count(s.big_n), num_count(s.marked)),
            Story::Cards => format!(r"the deck: $N = {}$ cards, $K = {}$ aces", num_count(s.big_n), num_count(s.marked)),
            Story::Fish => format!(r"the lake: $N = {}$ fish, $K = {}$ marked", num_count(s.big_n), num_count(s.marked)),
            Story::Tea => format!(r"$N = {}$ cups, $K = {}$ with the milk first", num_count(s.big_n), num_count(s.marked)),
        };
        f.text_px(Vec2::new(lay.balls.0.x, lay.balls.0.y - 4.0), urn_head, lay.big, pal::TEXT, Align2::LEFT_BOTTOM);
        let how = if s.put_back { "each put back" } else { "none put back" };
        let tray_head = match s.story {
            Story::Balls => format!(r"drawn, {how}: $n = {}$", num_count(s.n)),
            Story::Cards => format!(r"the hand, {how}: $n = {}$", num_count(s.n)),
            Story::Fish => format!(r"the catch, {how}: $n = {}$", num_count(s.n)),
            Story::Tea => format!(r"the $n = {}$ she calls milk first, guessing", num_count(s.n)),
        };
        f.text_px(Vec2::new(grid.tray.0.x, grid.tray.0.y - 5.0), tray_head, lay.text, pal::DIM, Align2::LEFT_BOTTOM);
        outline(f, BOXES, grid.urn, 1.0, pal::DIM.a(0.45));
        outline(f, BOXES, grid.tray, 1.0, pal::DIM.a(0.3));
        // which balls are out of the urn
        let mut out = vec![0.0f32; s.big_n as usize];
        if !s.put_back {
            for (j, id) in self.picks.iter().enumerate() {
                if flights[j] > 0.0 {
                    if let Some(o) = out.get_mut(*id as usize) {
                        *o = 1.0 - back;
                    }
                }
            }
        }
        let urn: Vec<(Vec3, Color)> = (0..s.big_n as usize)
            .map(|id| {
                let slot = self.slot_of.get(id).copied().unwrap_or(id as u32) as usize;
                let color = if (id as u32) < s.marked { MARKED } else { PLAIN };
                (f.hud(grid.urn_at(slot)), color.a(1.0 - 0.85 * out[id]))
            })
            .collect();
        let batch = plot::dot_batch(f, URN_DOTS);
        for (p, c) in urn {
            batch.push(p, size, c);
        }
        // the drawn ones, each on its way from its place in the urn to its place in the row
        let tray: Vec<(Vec3, Color)> = self
            .picks
            .iter()
            .enumerate()
            .map(|(j, id)| {
                let slot = self.slot_of.get(*id as usize).copied().unwrap_or(*id) as usize;
                let (from, to) = (grid.urn_at(slot), grid.tray_at(j));
                let u = flights[j];
                // (an arc, so that a ball drawn does not slide across the others)
                let lift = Vec2::new(0.0, -0.25 * (to.y - from.y).abs().max(30.0) * 4.0 * u * (1.0 - u));
                let at = from.lerp(to, u) + lift;
                let color = if *id < s.marked { MARKED } else { PLAIN };
                let seen = if u > 0.0 { 1.0 - back } else { 0.0 };
                (f.hud(at), color.a(seen))
            })
            .collect();
        // (each new round shown takes its balls from other places in the urn: one unseen
        // dot more in every other round, so that `eidos motion` does not take the
        // new round's balls for the last one's, jumping)
        let corner = f.hud(Vec2::ZERO);
        let batch = plot::dot_batch(f, TRAY_DOTS);
        for (p, c) in tray {
            batch.push(p, size, c);
        }
        if self.shows % 2 == 1 {
            batch.push(corner, 1.0, Color::CLEAR);
        }
        // the count so far
        let got = self.picks.iter().zip(&flights).filter(|(id, u)| **id < s.marked && **u >= 1.0).count();
        let all_in = flights.last().is_none_or(|u| *u >= 1.0);
        let count = if all_in {
            format!(r"$k = {}$ {}", got, marked_word)
        } else {
            format!(r"$k = {}$ so far", got)
        };
        f.text_px(Vec2::new(grid.tray.1.x, grid.tray.0.y - 5.0), count, lay.text, DATA.a(1.0 - back), Align2::RIGHT_BOTTOM);
    }

    /// Where each round's count leaves from: by the count written over the row.
    fn count_spot(grid: &Grid) -> Vec2 {
        Vec2::new(grid.tray.1.x - 12.0, grid.tray.0.y - 10.0)
    }

    /// The counts on their way to the pile, each from the row to the top of its bar.
    fn draw_flying(&self, f: &mut Frame, grid: &Grid, main: &Plot) {
        if main.tiny() {
            return;
        }
        let from = Self::count_spot(grid);
        let sample = self.look.sample.heights();
        let first = self.look.sample.first();
        let top = |k: u32| {
            let h = (k as i64 - first).try_into().ok().and_then(|i: usize| sample.get(i).copied()).unwrap_or(0.0);
            main.at((k as f64).max(main.x[0]).min(main.x[1]), h.max(main.y[0]).min(main.y[1]))
        };
        // the latest first, at most sixty
        let mut shown = 0;
        let mut i = self.counts.len();
        while i > self.landed && shown < 60 {
            i -= 1;
            let gone = (self.clock - leaves(i)) / FLIGHT;
            if !(0.0..1.0).contains(&gone) {
                continue;
            }
            let u = gone as f32;
            let to = top(self.counts[i]);
            let at = from.lerp(to, u) + Vec2::new(0.0, -60.0 * 4.0 * u * (1.0 - u));
            blob(f, at, 3.2, DATA.a(0.9));
            shown += 1;
        }
    }

    /// The counting, worked out for the count asked about.
    fn draw_sum(&self, f: &mut Frame, lay: &Layout, grid: &Grid) {
        let s = &self.setup;
        let k = s.asked;
        let (big_n, marked, n) = (s.big_n, s.marked, s.n);
        let p = self.worked.hyper_at(k);
        let text = if k > marked {
            format!(r"$P(X = {k}) = 0$: only {} are marked.", num_count(marked))
        } else if n - k > big_n - marked {
            format!(r"$P(X = {k}) = 0$: the other {} drawn would need as many unmarked, and there are {}.", num_count(n - k), num_count(big_n - marked))
        } else {
            let tail = format!(r" $= {} \times {} / {}$", choose_text(marked, k), choose_text(big_n - marked, n - k), choose_text(big_n, n));
            format!(r"$P(X = {k}) = \binom{{{marked}}}{{{k}}}\binom{{{}}}{{{}}} / \binom{{{big_n}}}{{{n}}}${tail} $= {}$", big_n - marked, n - k, num_sig(p, 3))
        };
        let size = lay.text;
        let at = Vec2::new(lay.sum.x, lay.sum.y.min(grid.tray.1.y + 12.0));
        let used = wrapped_px(f, at, lay.sum_width, &text, size, pal::TEXT);
        if !lay.narrow {
            let q = self.worked.binom.get(k as usize).copied().unwrap_or(0.0);
            let put = format!(r"each put back: $\binom{{{n}}}{{{k}}} p^{{{k}}} (1 - p)^{{{}}} = {}$, $p = {}$", n - k, num_sig(q, 3), num_short(s.share(), 3));
            let more = wrapped_px(f, at + Vec2::new(0.0, used + 6.0), lay.sum_width, &put, lay.small, OTHER);
            // what the picture shows, in a few lines, where there is room for them
            let y = at.y + used + more + 22.0;
            let note = self.note();
            let room = lay.put[0].0.y - 14.0 - y;
            if room > wrapped_px_height(f, lay.sum_width, note, lay.small) {
                wrapped_px(f, Vec2::new(at.x, y), lay.sum_width, note, lay.small, pal::DIM);
            }
        }
    }

    /// A few lines on what the picture shows, by lesson.
    fn note(&self) -> &'static str {
        let s = &self.setup;
        match s.lens {
            _ if s.marked == 0 || s.marked == s.big_n => r"With none marked, or all, every round gives the same count, put back or not: there is nothing left to chance.",
            _ if s.n == 1 => r"One draw: putting back or not makes no difference yet, and the two sets of bars are the same. They part from the second draw on.",
            _ if s.put_back => r"Each ball goes back before the next draw, so every draw is from the full lot with the same chance $K/N$ of a marked one, whatever came before: the draws are independent and the count is binomial. The rounds now follow the orange bars.",
            Lens::Gap => r"With the lot far larger than the sample, taking a ball out hardly changes what is left: the draws are nearly independent, and the hypergeometric comes close to the binomial. The gap between their cumulative curves shrinks in proportion to $1/N$ once the lot is large.",
            Lens::Lake if s.weight < 1.0 => r"Mark and recapture relies on every fish being as likely as every other to be caught. Here the marked ones shun the net: catches hold too few of them, $k$ comes out small and the estimate $Kn/k$ too large.",
            Lens::Lake => r"Mark and recapture: once the $K$ marked fish have mixed in, a catch of $n$ is a draw from the lake without putting back, so $k/n$ should be near $K/N$, which puts $N$ near $Kn/k$. The likelihood says how well each $N$ explains the catch.",
            Lens::Table => r"With both margins fixed, the table is settled by its top-left cell. If there is no association (she only guesses), that cell is hypergeometric. The tables at least as lopsided as the one asked about are shaded pink: their chances add up to the $p$-value.",
            _ if s.weight != 1.0 => r"The draws are not equally likely here: a marked ball's pull is not that of the others, and the rounds (cyan) part from the green bars, which are those of equally likely draws.",
            _ if s.n == s.big_n => r"The whole lot is drawn: every round finds all $K$ marked ones, and the count cannot vary. Put each ball back and it can: the orange bars.",
            _ => r"Without putting back, a marked ball once drawn cannot come again: a round that has drawn many marked ones has fewer left to draw, one that has drawn few has more. The counts are held towards the middle: the green bars are narrower than the orange, with the same mean.",
        }
    }

    // ----- the main chart -----------------------------------------------------------------

    fn draw_main(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        if p.tiny() {
            return;
        }
        let s = self.setup;
        p.backing(f, 40.0, 34.0, 46.0, 10.0);
        let tea = s.lens == Lens::Table;
        let title = match s.story {
            Story::Tea => r"the chance of each count $k$ right, if she guesses",
            _ if lay.narrow => r"the chance of each count $k$",
            _ => r"the chance of each count $k$, and the rounds drawn",
        };
        p.title(f, title, lay.big);
        let rounds = format!("{} {}", num_count(self.landed), if self.landed == 1 { "round" } else { "rounds" });
        let hyper_word = match (tea, s.story) {
            (true, Story::Tea) => "if guessing",
            (true, _) => "no association",
            _ => "none put back",
        };
        // (where there is room beside the axis's name)
        if p.width() > 330.0 {
            legend(f, Vec2::new(p.rect.1.x, p.rect.0.y - 6.0), &[(if tea { ASSUMED } else { TRUTH }, hyper_word), (OTHER, "each put back"), (DATA, &rounds)], lay.small);
        }
        let goal = self.main_goal();
        let name = match s.story {
            Story::Balls => format!("$k$, the marked among the $n = {}$ drawn", num_count(s.n)),
            Story::Cards => format!("$k$, the aces among the $n = {}$ cards", num_count(s.n)),
            Story::Fish => format!("$k$, the marked fish among the $n = {}$ caught", num_count(s.n)),
            Story::Tea => format!("$k$, the milk-first cups among the $n = {}$ picked", num_count(s.n)),
        };
        self.look.main_x.x(f, p, [goal[0] as f64, goal[1] as f64], &name, lay.small);
        self.look.main_y.y(f, p, [0.0, goal[2] as f64], "chance", lay.small);
        // the bars, side by side: the hypergeometric to the left of each count, the
        // binomial to the right
        let hyper_color = if tea { ASSUMED } else { TRUTH };
        let asked = s.asked as i64;
        let lit = |k: i64| if tea { k >= asked } else { k == asked };
        let (first, heights) = (self.look.hyper.first(), self.look.hyper.heights());
        for (i, h) in heights.iter().enumerate() {
            let k = first + i as i64;
            let color = if lit(k) {
                if tea {
                    ALARM.a(0.85)
                } else {
                    hyper_color.a(0.95)
                }
            } else {
                hyper_color.a(0.55)
            };
            p.bar(f, k as f64 - 0.44, k as f64, 0.0, *h, 0.0, color);
        }
        let (first, heights) = (self.look.binom.first(), self.look.binom.heights());
        for (i, h) in heights.iter().enumerate() {
            let k = first + i as i64;
            p.bar(f, k as f64, k as f64 + 0.44, 0.0, *h, 0.0, OTHER.a(if lit(k) && !tea { 0.9 } else { 0.5 }));
        }
        // the rounds drawn: an outline over both
        let (first, heights) = (self.look.sample.first(), self.look.sample.heights());
        let mut steps = Vec::with_capacity(2 * heights.len() + 2);
        for (i, h) in heights.iter().enumerate() {
            let k = (first + i as i64) as f64;
            steps.push((k - 0.5, *h));
            steps.push((k + 0.5, *h));
        }
        let seen = if self.landed > 0 { DATA } else { DATA.a(0.0) };
        p.path_even(f, SAMPLE, steps, 400, 1.8, seen);
        // the mean and the spreads, across the top
        let top = p.y[1];
        let mean = s.mean();
        p.vline(f, MARKS, mean, 1.2, pal::TEXT.a(0.5), true);
        let sd_h = s.var_hyper().sqrt();
        let sd_b = s.var_binom().sqrt();
        let rows = [(0.93, mean, sd_h, hyper_color), (0.86, mean, sd_b, OTHER)];
        let mut labels = Vec::new();
        for (share, m, sd, color) in rows {
            let y = top * share;
            whisker(f, p, m, sd, y, color);
        }
        // the rounds' own, once there are enough of them (a batch of its own, which has
        // nothing in it before)
        let g = &self.look.moments.shown;
        let sample = (g.len() == 3).then(|| (g[0] as f64, g[1] as f64));
        if let Some((sm, ssd)) = sample {
            whisker_in(f, SAMPLE_MARKS, p, sm, ssd, top * 0.79, DATA);
        }
        let right = |m: f64, sd: f64, share: f64| p.at(m + sd, top * share) + Vec2::new(6.0, 0.0);
        labels.push(Label::new(p.at(mean, top) + Vec2::new(4.0, 2.0), Align2::LEFT_TOP, format!("mean ${}$", num_short(mean, 4)), pal::TEXT).key("mean"));
        labels.push(Label::new(right(mean, sd_h, 0.93), Align2::LEFT_CENTER, format!(r"$\sigma = {}$ {hyper_word}", num_sig(sd_h, 3)), hyper_color).key("sd none"));
        labels.push(Label::new(right(mean, sd_b, 0.86), Align2::LEFT_CENTER, format!(r"$\sigma = {}$ each put back", num_sig(sd_b, 3)), OTHER).key("sd each"));
        if let (Some((sm, ssd)), Some((_, v, count))) = (sample, self.sample_moments()) {
            labels.push(Label::new(right(sm, ssd, 0.79), Align2::LEFT_CENTER, format!(r"$s = {}$ in {} rounds", num_sig(v.sqrt(), 3), num_count(count)), DATA).key("sd rounds"));
        }
        self.look.moving |= self.look.main_labels.place(f, p.rect, lay.small, MAIN_LEADERS, labels);
    }

    // ----- the third chart -------------------------------------------------------------------

    /// The third chart's goal: its x range and y top (and what it needs to glide).
    fn lens_goal(&self) -> Vec<f32> {
        let s = &self.setup;
        match s.lens {
            Lens::Spread => vec![0.0, s.big_n.max(2) as f32, 0.0, 1.12],
            Lens::Gap => {
                // (log₁₀ of the gap: from below the least shown to above the greatest)
                let logs = self.gaps.1.iter().map(|g| g.1).chain([self.worked.gap]).filter(|g| *g > 0.0).map(f64::log10);
                let (lo, hi) = logs.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
                if lo.is_finite() && hi.is_finite() {
                    vec![0.0, 3.0, (lo - 0.3) as f32, (hi + 0.35).max(lo + 1.0) as f32]
                } else {
                    vec![0.0, 3.0, -4.0, 0.0]
                }
            }
            Lens::Lake => {
                let (lo, hi) = self.lake_range();
                vec![lo as f32, hi as f32, 0.0, 1.18]
            }
            Lens::Table => vec![0.0, 1.0, 0.0, 1.0],
        }
    }

    /// The lake chart's range, in log₁₀ of N: from the least lake that could have given
    /// the catch to well past where the likelihood has fallen away (or, with no marked
    /// fish caught, to a hundred thousand).
    fn lake_range(&self) -> (f64, f64) {
        let s = &self.setup;
        let k = s.asked.min(s.marked).min(s.n);
        let floor = (s.marked + s.n - k).max(1) as f64;
        let hi = match lake_estimate(s.marked, s.n, k) {
            Some(peak) => {
                // (where the likelihood is down to a hundredth of its peak)
                let top = ln_lake(peak as f64, s.marked, s.n, k);
                let mut b = (peak as f64).max(floor) * 1.5;
                while b < 1e7 && ln_lake(b, s.marked, s.n, k) > top - 4.6 {
                    b *= 1.5;
                }
                b.max(s.big_n as f64 * 1.5)
            }
            None => 1e5,
        };
        let lo = floor.min(s.big_n as f64) * 0.8;
        (lo.max(1.0).log10(), hi.log10().max(lo.max(1.0).log10() + 0.5))
    }

    fn lens_plot(&self, lay: &Layout) -> Plot {
        let g = &self.look.lens.shown;
        let goal = self.lens_goal();
        let g = if g.len() == 4 { g.clone() } else { goal };
        Plot::new(lay.lens, [g[0] as f64, g[1] as f64], [g[2] as f64, g[3] as f64])
    }

    fn draw_lens(&mut self, f: &mut Frame, lay: &Layout) {
        let p = self.lens_plot(lay);
        if p.tiny() {
            // (still every batch, so that their order holds)
            return;
        }
        p.backing(f, 40.0, 34.0, 46.0, 10.0);
        match self.setup.lens {
            Lens::Spread => self.draw_spread(f, lay, &p),
            Lens::Gap => self.draw_gap(f, lay, &p),
            Lens::Lake => self.draw_lake(f, lay, &p),
            Lens::Table => self.draw_table(f, lay, &p),
        }
    }

    fn draw_spread(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        let s = self.setup;
        let big_n = s.big_n;
        p.title(f, r"the variance without putting back over that with: $(N - n)/(N - 1)$", lay.text);
        let goal = self.lens_goal();
        self.look.lens_x.x(f, p, [goal[0] as f64, goal[1] as f64], "$n$, how many are drawn", lay.small);
        self.look.lens_y.y(f, p, [goal[2] as f64, goal[3] as f64], "", lay.small);
        // putting back: 1 whatever n is
        p.path_even(f, LENS_MARKS, [(1.0, 1.0), (big_n as f64, 1.0)], 2, 1.4, OTHER.a(0.8));
        // the factor, a straight line from 1 at one draw to 0 at the whole lot
        p.path_even(f, LENS_LINE, (0..=60).map(|i| {
            let n = 1.0 + (big_n as f64 - 1.0) * i as f64 / 60.0;
            (n, if big_n > 1 { (big_n as f64 - n) / (big_n as f64 - 1.0) } else { 0.0 })
        }), 120, 2.2, TRUTH);
        let here = factor(big_n, s.n);
        let g = &self.look.moments.shown;
        let measured = (g.len() == 3).then(|| g[2] as f64).filter(|r| r.is_finite());
        p.dots(f, LENS_DOTS, &[(s.n as f64, here)], 9.0, TRUTH);
        // (in the batch only once there is a measure: one point more then)
        if let Some(r) = measured {
            lens_dot(f, p.at(s.n as f64, r.max(p.y[0]).min(p.y[1])), 6.0, DATA);
        }
        let mut labels = vec![
            Label::new(p.at(s.n as f64, here) + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$n = {}$: ${}$", num_count(s.n), num_sig(here, 3)), TRUTH)
                .or(p.at(s.n as f64, here) + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM)
                .key("here")
                .leader(p.at(s.n as f64, here)),
            Label::new(Vec2::new(p.rect.1.x - 4.0, p.at(0.0, 1.0).y - 4.0), Align2::RIGHT_BOTTOM, "each put back: 1 for every $n$", OTHER).key("put"),
        ];
        let said = self.sample_moments().filter(|m| m.2 >= HELD).map(|(_, v, _)| v / s.var_binom());
        if let (Some(r), Some(said)) = (measured, said) {
            labels.push(
                Label::new(p.at(s.n as f64, r) + Vec2::new(8.0, 6.0), Align2::LEFT_TOP, format!("the rounds: ${}$", num_sig(said, 3)), DATA)
                    .or(p.at(s.n as f64, r) + Vec2::new(-8.0, 6.0), Align2::RIGHT_TOP)
                    .key("rounds")
                    .leader(p.at(s.n as f64, r)),
            );
        }
        self.look.moving |= self.look.lens_labels.place(f, p.rect, lay.small, LENS_LEADERS, labels);
    }

    fn draw_gap(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        let s = self.setup;
        p.title(f, r"largest gap to the binomial's cumulative curve, $K/N$ kept", lay.text);
        let goal = self.lens_goal();
        self.look.lens_x.log_x(f, p, [goal[0] as f64, goal[1] as f64], "$N/n$, the lot over the sample", lay.small);
        self.look.lens_y.log_y(f, p, [goal[2] as f64, goal[3] as f64], "", lay.small);
        let curve: Vec<(f64, f64)> = self.gaps.1.iter().map(|&(x, g)| (x, if g > 0.0 { g.log10() } else { f64::NAN })).collect();
        p.path_even(f, LENS_LINE, curve.iter().copied(), 240, 2.0, ALARM);
        let here = if self.worked.gap > 0.0 { self.worked.gap.log10() } else { p.y[0] };
        // the rule of thumb, at N = 20 n
        let thumb = 20f64.log10();
        p.vline(f, LENS_MARKS, thumb, 1.2, pal::DIM.a(0.8), true);
        let ratio = (s.big_n as f64 / s.n as f64).log10();
        let at_thumb = gap_at_thumb(s.n, s.share());
        p.dots(f, LENS_DOTS, &[(ratio, here)], 9.0, ALARM);
        let thumb_at = if at_thumb > 0.0 { p.at(thumb, at_thumb.log10()) } else { p.rect.0 };
        lens_dot(f, thumb_at, 6.0, if at_thumb > 0.0 { pal::DIM } else { Color::CLEAR });
        let labels = vec![
            Label::new(p.at(ratio, here) + Vec2::new(8.0, -6.0), Align2::LEFT_BOTTOM, format!(r"$N = {}$: ${}$", num_count(s.big_n), num_sig(self.worked.gap, 2)), ALARM)
                .or(p.at(ratio, here) + Vec2::new(-8.0, -6.0), Align2::RIGHT_BOTTOM)
                .key("here")
                .leader(p.at(ratio, here)),
            Label::new(p.at(thumb, p.y[1]) + Vec2::new(5.0, 4.0), Align2::LEFT_TOP, format!(r"rule of thumb, $N = 20n$: ${}$", num_sig(at_thumb, 2)), pal::DIM).key("thumb"),
        ];
        self.look.moving |= self.look.lens_labels.place(f, p.rect, lay.small, LENS_LEADERS, labels);
    }

    fn draw_lake(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        let s = self.setup;
        let k = s.asked.min(s.marked).min(s.n);
        let title = if lay.narrow {
            format!(r"likelihood of the lake's size $N$: $k = {k}$ of $n = {}$", num_count(s.n))
        } else {
            format!(r"the likelihood of the lake's size $N$, for $k = {k}$ marked in a catch of $n = {}$", num_count(s.n))
        };
        p.title(f, &title, lay.text);
        let goal = self.lens_goal();
        self.look.lens_x.log_x(f, p, [goal[0] as f64, goal[1] as f64], "$N$, the size of the lake", lay.small);
        let name = if k == 0 { "the chance of that catch" } else { "over its peak" };
        self.look.lens_y.y(f, p, [goal[2] as f64, goal[3] as f64], name, lay.small);
        // the curve, over the range shown (worked out again only when that moves)
        let key = [p.x[0].to_bits(), p.x[1].to_bits(), s.marked as u64, s.n as u64, k as u64];
        if self.look.lake.0 != Some(key) {
            let peak = lake_estimate(s.marked, s.n, k);
            let top = match peak {
                Some(e) => ln_lake(e as f64, s.marked, s.n, k),
                // (no peak: the likelihood rises towards that of an endless lake, 1)
                None => 0.0,
            };
            let pts: Vec<(f64, f64)> = (0..=300)
                .map(|i| {
                    let x = p.x[0] + (p.x[1] - p.x[0]) * i as f64 / 300.0;
                    let big_n = 10f64.powf(x).floor();
                    let l = ln_lake(big_n, s.marked, s.n, k) - top;
                    // (no marked fish: the chance of none, C(N − K, n)/C(N, n), itself)
                    (x, if l.is_finite() { l.exp() } else { 0.0 })
                })
                .collect();
            self.look.lake = (Some(key), pts);
        }
        let pts = self.look.lake.1.clone();
        let interval = lake_interval(s.marked, s.n, k);
        if let Some((lo, hi)) = interval {
            let hi = hi.unwrap_or(10f64.powf(p.x[1]));
            p.band(f, lo.log10(), hi.log10(), 2, ESTIMATE.a(0.16), |_| 0.0, |_| (p.y[1] * 0.06).min(0.06));
        }
        p.path_even(f, LENS_LINE, pts.iter().copied(), 300, 2.2, ESTIMATE);
        // the lake as it is (which the fisher does not know)
        let truth = (s.big_n as f64).log10();
        p.vline(f, LENS_MARKS, truth, 1.4, TRUTH.a(0.9), true);
        // each catch's estimate, as often as it came up: a spike at Kn/k for each count k
        // (the pile's heights as drawn, gliding, on a scale that puts the likeliest count
        // of the hypergeometric at half the chart's height)
        let (first, shown) = (self.look.sample.first(), self.look.sample.heights());
        let scale = 0.5 / self.worked.hyper.iter().copied().fold(1e-9, f64::max);
        let spikes: Vec<(f64, f64)> = (1..=s.n.min(s.marked))
            .map(|c| {
                let e = lake_estimate(s.marked, s.n, c).unwrap_or(1) as f64;
                let share = (c as i64 - first).try_into().ok().and_then(|i: usize| shown.get(i).copied()).unwrap_or(0.0);
                (e.max(1.0).log10(), share)
            })
            .collect();
        for (x, share) in &spikes {
            let h = (share * scale).min(p.y[1]);
            let (a, b) = (p.at(*x, 0.0), p.at(*x, h));
            let seen = *share > 0.0 && *x >= p.x[0] && *x <= p.x[1];
            let (a, b) = (a.max(p.rect.0).min(p.rect.1), b.max(p.rect.0).min(p.rect.1));
            plot::line_of(f, SPIKES, a, b, 3.0, DATA.a(if seen { 0.6 } else { 0.0 }));
        }
        let peak = lake_estimate(s.marked, s.n, k);
        let peak_at = peak.map_or((p.x[1], 1.0), |e| ((e as f64).log10(), 1.0));
        let peak_seen = if peak.is_some() { ESTIMATE } else { ESTIMATE.a(0.0) };
        p.dots(f, LENS_DOTS, &[peak_at], 9.0, peak_seen);
        lens_dot(f, p.rect.0, 1.0, Color::CLEAR);
        let mut labels = Vec::new();
        let peak_text = match peak {
            Some(e) => format!(r"$\hat N = {}$", num_count(e)),
            None => "no peak: no estimate".to_string(),
        };
        let anchor = p.at(peak_at.0, peak_at.1);
        labels.push(Label::new(anchor + Vec2::new(8.0, 2.0), Align2::LEFT_TOP, peak_text, ESTIMATE).or(anchor + Vec2::new(-8.0, 2.0), Align2::RIGHT_TOP).key("peak"));
        labels.push(Label::new(p.at(truth, p.y[1]) + Vec2::new(5.0, 4.0), Align2::LEFT_TOP, format!("the lake: ${}$", num_count(s.big_n)), TRUTH).or(p.at(truth, p.y[1]) + Vec2::new(-5.0, 4.0), Align2::RIGHT_TOP).key("truth"));
        if let Some((lo, hi)) = interval {
            let text = match hi {
                Some(h) => format!("within 1.92 of the peak: {} to {}", num_count(lo as u64), num_count(h as u64)),
                None => format!("within 1.92 of the peak: from {}", num_count(lo as u64)),
            };
            labels.push(Label::new(p.at(lo.log10(), 0.06) + Vec2::new(0.0, -4.0), Align2::LEFT_BOTTOM, text, ESTIMATE).key("interval"));
        }
        if self.landed > 0 {
            let median = self.median_estimate().filter(|m| m.is_finite());
            let text = match median {
                Some(m) => format!("cyan: each catch's estimate; median {}", num_count(m as u64)),
                None => "cyan: each catch's estimate".to_string(),
            };
            labels.push(Label::new(Vec2::new(p.rect.1.x - 4.0, p.rect.1.y - 4.0), Align2::RIGHT_BOTTOM, text, DATA).key("spikes"));
        }
        self.look.moving |= self.look.lens_labels.place(f, p.rect, lay.small, LENS_LEADERS, labels);
    }

    fn draw_table(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        let s = self.setup;
        let (big_n, marked, n) = (s.big_n, s.marked, s.n);
        let k = s.asked;
        let title = if lay.narrow { r"the $2 \times 2$ table, its margins fixed" } else { r"the $2 \times 2$ table, its margins fixed, and every table it could have been" };
        p.title(f, title, lay.text);
        let (rows, cols) = match s.story {
            Story::Tea => (["milk first", "tea first"], ["she says milk", "she says tea"]),
            Story::Cards => (["aces", "others"], ["in the hand", "left"]),
            Story::Fish => (["marked", "unmarked"], ["caught", "not caught"]),
            Story::Balls => (["marked", "unmarked"], ["drawn", "left"]),
        };
        let (min, max) = p.rect;
        let size = lay.small;
        // the table asked about, at the left
        let cell = Vec2::new(((max.x - min.x) * 0.16).clamp(36.0, 74.0), ((max.y - min.y) * 0.2).clamp(18.0, 30.0));
        let head = Vec2::new(text_width("unmarked", size).max(text_width(rows[0], size)) + 8.0, size + 8.0);
        let at = min + Vec2::new(4.0 + head.x, head.y + 4.0);
        let cells = table_cells(big_n, marked, n, k);
        let possible = k <= marked && n - k.min(n) <= big_n - marked;
        for i in 0..2 {
            f.text_px(at + Vec2::new(-6.0, (i as f32 + 0.5) * cell.y), rows[i], size, pal::DIM, Align2::RIGHT_CENTER);
            f.text_px(at + Vec2::new((i as f32 + 0.5) * cell.x, -4.0), cols[i], size, pal::DIM, Align2::CENTER_BOTTOM);
            for j in 0..2 {
                let c0 = at + Vec2::new(j as f32 * cell.x, i as f32 * cell.y);
                let color = if i == 0 && j == 0 { ESTIMATE } else { pal::TEXT };
                let v = if possible { num_count(cells[i][j]) } else { "–".to_string() };
                f.text_px(c0 + cell * 0.5, v, lay.text, color, Align2::CENTER_CENTER);
            }
        }
        let margins = [marked as i64, (big_n - marked) as i64];
        for i in 0..2 {
            f.text_px(at + Vec2::new(2.0 * cell.x + 8.0, (i as f32 + 0.5) * cell.y), num_count(margins[i]), size, pal::DIM, Align2::LEFT_CENTER);
        }
        let col_sums = [n as i64, (big_n - n) as i64];
        for j in 0..2 {
            f.text_px(at + Vec2::new((j as f32 + 0.5) * cell.x, 2.0 * cell.y + 4.0), num_count(col_sums[j]), size, pal::DIM, Align2::CENTER_TOP);
        }
        let grid_lines = [
            (at, at + Vec2::new(2.0 * cell.x, 0.0)),
            (at + Vec2::new(0.0, cell.y), at + Vec2::new(2.0 * cell.x, cell.y)),
            (at + Vec2::new(0.0, 2.0 * cell.y), at + Vec2::new(2.0 * cell.x, 2.0 * cell.y)),
            (at, at + Vec2::new(0.0, 2.0 * cell.y)),
            (at + Vec2::new(cell.x, 0.0), at + Vec2::new(cell.x, 2.0 * cell.y)),
            (at + Vec2::new(2.0 * cell.x, 0.0), at + Vec2::new(2.0 * cell.x, 2.0 * cell.y)),
        ];
        for (a, b) in grid_lines {
            plot::line_of(f, LENS_MARKS, a, b, 1.0, pal::DIM.a(0.6));
        }
        // every table with these margins, by its top-left count, when there are few
        let (first, probs) = hyper_probs(big_n, marked, n);
        let right = at.x + 2.0 * cell.x + 44.0;
        let room = max.x - right;
        // (each little table needs some forty pixels)
        let few = probs.len() <= 9 && room >= 44.0 * probs.len() as f32;
        let all = choose_exact(big_n, n);
        let mut y = at.y + 2.0 * cell.y + size + 14.0;
        if few {
            let w = (room / probs.len() as f32).min(80.0);
            let mini = Vec2::new((w - 10.0).min(44.0), ((max.y - min.y) * 0.14).clamp(14.0, 24.0));
            for (i, prob) in probs.iter().enumerate() {
                let j = first + i as u32;
                let c = table_cells(big_n, marked, n, j);
                let x0 = right + i as f32 * w;
                let box0 = Vec2::new(x0, at.y);
                let lopsided = j >= k;
                if lopsided {
                    plot::fill(f, (box0, box0 + Vec2::new(mini.x, 2.0 * mini.y)), ALARM.a(0.28));
                }
                for (r, row) in c.iter().enumerate() {
                    for (q, v) in row.iter().enumerate() {
                        let centre = box0 + Vec2::new((q as f32 + 0.5) * mini.x * 0.5, (r as f32 + 0.5) * mini.y);
                        f.text_px(centre, num_count(*v), size - 0.5, if r == 0 && q == 0 { ESTIMATE } else { pal::TEXT.a(0.8) }, Align2::CENTER_CENTER);
                    }
                }
                let edge = if j == k { ESTIMATE } else { pal::DIM.a(0.35) };
                outline(f, LENS_MARKS, (box0, box0 + Vec2::new(mini.x, 2.0 * mini.y)), if j == k { 1.6 } else { 1.0 }, edge);
                let ways = all.and_then(|a| {
                    let w = (*prob * a as f64).round();
                    (a < 100_000).then(|| format!("${}/{}$", num_count(w as u64), num_count(a)))
                });
                f.text_px(box0 + Vec2::new(mini.x * 0.5, 2.0 * mini.y + 4.0), ways.unwrap_or_else(|| chance(*prob)), size - 0.5, pal::DIM, Align2::CENTER_TOP);
            }
            f.text_px(Vec2::new(right, at.y - 4.0), "every table with these margins, and its chance:", size, pal::DIM, Align2::LEFT_BOTTOM);
            y = y.max(at.y + 2.0 * mini.y + size + 16.0);
        }
        let (one, two) = fisher(big_n, marked, n, k);
        let lines = if !possible {
            vec![(format!(r"no table with these margins has {k} there: ask about a count with a bar"), ALARM)]
        } else {
            vec![
            (format!(r"at least as lopsided ({} or more): $p = {}$, one-sided", k, num_sig(one, 3)), ALARM),
            (format!(r"two-sided (every table no likelier than this): $p = {}$", num_sig(two, 3)), pal::TEXT),
            (
                match chi_square(big_n, marked, n, k) {
                    Some((stat, pv)) => format!(r"the chi-square test, for large counts: $\chi^2 = {}$, $p = {}$", num_sig(stat, 3), num_sig(pv, 2)),
                    None => "the chi-square test: none (a margin is 0)".to_string(),
                },
                pal::DIM,
            ),
            ]
        };
        for (text, color) in lines {
            if y + size < max.y {
                y += wrapped_px(f, Vec2::new(min.x + 4.0, y), max.x - min.x - 8.0, &text, size, color) + 4.0;
            }
        }
        self.look.moving |= self.look.lens_labels.place(f, p.rect, lay.small, LENS_LEADERS, Vec::new());
    }
}

/// The third chart's second dot (one in every frame, unseen where it has nothing to show).
fn lens_dot(f: &mut Frame, at: Vec2, size: f32, color: Color) {
    let p = f.hud(at);
    plot::dot_batch(f, LENS_DOTS + 1).push(p, size, color);
}

/// A key in a row, ending at `right` (its baseline's right end): a swatch and words for
/// each entry.
fn legend(f: &mut Frame, right: Vec2, entries: &[(Color, &str)], size: f32) {
    let mut x = right.x;
    for (color, words) in entries.iter().rev() {
        let w = f.text_size(words, size).x;
        f.text_px(Vec2::new(x, right.y), *words, size, pal::DIM, Align2::RIGHT_BOTTOM);
        x -= w + 5.0;
        let box0 = Vec2::new(x - size * 0.8, right.y - size * 0.95);
        hud_rect(f, box0, box0 + Vec2::splat(size * 0.8), color.a(0.8));
        x -= size * 0.8 + 12.0;
    }
}

/// A standard deviation either side of a mean, at height y: a bar with ends.
fn whisker(f: &mut Frame, p: &Plot, mean: f64, sd: f64, y: f64, color: Color) {
    whisker_in(f, MARKS, p, mean, sd, y, color);
}

/// The same in the batch of `kind`.
#[allow(clippy::too_many_arguments)]
fn whisker_in(f: &mut Frame, kind: u8, p: &Plot, mean: f64, sd: f64, y: f64, color: Color) {
    let (a, b) = (p.at(mean - sd, y), p.at(mean + sd, y));
    let keep = |v: Vec2| v.max(p.rect.0).min(p.rect.1);
    plot::line_of(f, kind, keep(a), keep(b), 2.0, color);
    for end in [a, b] {
        let e = keep(end);
        plot::line_of(f, kind, e + Vec2::new(0.0, -4.0), e + Vec2::new(0.0, 4.0), 1.6, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plain counting, with no logarithms: C(a, b) as a float from exact products.
    fn plain_choose(a: u64, b: u64) -> f64 {
        if b > a {
            return 0.0;
        }
        let mut c = 1.0f64;
        for i in 0..b {
            c = c * (a - i) as f64 / (i + 1) as f64;
        }
        c
    }

    /// The probabilities by recurrence agree with plain counting for small lots, and with
    /// the library's own for large ones; they add up to 1.
    #[test]
    fn the_probabilities_are_counts() {
        for big_n in 1..=14u32 {
            for marked in 0..=big_n {
                for n in 1..=big_n {
                    let (first, probs) = hyper_probs(big_n, marked, n);
                    let sum: f64 = probs.iter().sum();
                    assert!((sum - 1.0).abs() < 1e-12, "{big_n} {marked} {n}: sums to {sum}");
                    for (i, p) in probs.iter().enumerate() {
                        let k = first + i as u32;
                        let want = plain_choose(marked as u64, k as u64) * plain_choose((big_n - marked) as u64, (n - k) as u64) / plain_choose(big_n as u64, n as u64);
                        assert!((p - want).abs() < 1e-13 * want.max(1e-3), "{big_n} {marked} {n} at {k}: {p} against {want}");
                    }
                }
            }
        }
        for (big_n, marked, n) in [(52, 4, 5), (2000, 600, 20), (400, 40, 40), (2000, 1000, 1000), (1999, 3, 1500)] {
            let law = Hypergeometric { population: big_n, successes: marked, draws: n };
            let (first, probs) = hyper_probs(big_n, marked, n);
            for (i, p) in probs.iter().enumerate() {
                let want = law.density((first + i as u32) as f64);
                assert!((p - want).abs() <= 1e-11 * want + 1e-300, "{big_n} {marked} {n} at {}: {p} against {want}", first + i as u32);
            }
        }
        // the binomial's the same way
        for (n, p) in [(10, 0.4), (20, 0.3), (5, 4.0 / 52.0), (1000, 0.001), (7, 0.0), (7, 1.0)] {
            let probs = binom_probs(n, p);
            for (k, q) in probs.iter().enumerate() {
                let want = Law::density(&Dist::Binomial { n, p }, k as f64);
                assert!((q - want).abs() <= 1e-12 * want + 1e-300, "binomial {n} {p} at {k}: {q} against {want}");
            }
        }
        // the two aces and three kings of the first caption
        assert_eq!(choose_exact(4, 2).unwrap() * choose_exact(4, 3).unwrap(), 24);
        assert_eq!(choose_exact(52, 5), Some(2_598_960));
        assert_eq!(choose_text(400, 40), r"1.97 \times 10^{55}", "{}", choose_text(400, 40));
    }

    /// The mean is nK/N, the binomial's exactly; the variance the binomial's times
    /// (N − n)/(N − 1); and the two symmetries: n and K swapped change nothing, and the
    /// unmarked counted turn the bars round.
    #[test]
    fn mean_variance_and_symmetries() {
        for (big_n, marked, n) in [(20, 8, 10), (52, 4, 5), (8, 4, 4), (2000, 600, 20), (20, 8, 20), (7, 0, 3), (7, 7, 3), (1, 1, 1)] {
            let s = Setup { big_n, marked, n, ..OPENING };
            let (first, probs) = hyper_probs(big_n, marked, n);
            let mean: f64 = probs.iter().enumerate().map(|(i, p)| (first as f64 + i as f64) * p).sum();
            let var: f64 = probs.iter().enumerate().map(|(i, p)| (first as f64 + i as f64 - mean).powi(2) * p).sum();
            assert!((mean - s.mean()).abs() < 1e-10, "{big_n} {marked} {n}: mean {mean}");
            assert!((var - s.var_hyper()).abs() < 1e-9 * (1.0 + var), "{big_n} {marked} {n}: variance {var} against {}", s.var_hyper());
            let b = binom_probs(n, s.share());
            let bvar: f64 = b.iter().enumerate().map(|(k, p)| (k as f64 - mean).powi(2) * p).sum();
            assert!((bvar - s.var_binom()).abs() < 1e-9 * (1.0 + bvar));
            // swapped
            let swapped = hyper_on_all(big_n, n, marked);
            let here = hyper_on_all(big_n, marked, n);
            for k in 0..=n.min(marked) as usize {
                assert!((swapped.get(k).copied().unwrap_or(0.0) - here[k]).abs() < 1e-13, "{big_n} {marked} {n} swapped, at {k}");
            }
            // the unmarked counted
            let other = hyper_on_all(big_n, big_n - marked, n);
            for k in 0..=n as usize {
                assert!((other[n as usize - k] - here[k]).abs() < 1e-13);
            }
        }
        // the factor's ends: 1 for one draw, 0 for the whole lot
        assert_eq!((factor(20, 1), factor(20, 20), factor(1, 1)), (1.0, 0.0, 0.0));
    }

    /// The likelihood of the lake: its peak at the whole number under Kn/k (a tie with
    /// the one below it where Kn/k is whole), found by plain search over N; no peak with
    /// no marked fish; the interval as the first caption says.
    #[test]
    fn the_lake_is_likeliest_under_kn_over_k() {
        for (marked, n, k) in [(40u32, 40u32, 3u32), (40, 40, 2), (40, 40, 4), (50, 60, 7), (10, 5, 5), (3, 8, 1)] {
            let law = |big_n: u32| Hypergeometric { population: big_n, successes: marked, draws: n }.ln_density(k as f64);
            let floor = marked + n - k;
            let (mut best, mut at) = (f64::NEG_INFINITY, 0);
            for big_n in floor..20_000 {
                let l = law(big_n);
                if l > best + 1e-12 {
                    best = l;
                    at = big_n;
                }
            }
            let e = lake_estimate(marked, n, k).unwrap();
            let exact = (marked * n) % k == 0;
            // (where Kn/k is whole, the first found is the one below it, as likely)
            assert!(if exact && e > floor { at + 1 == e && (law(e) - law(e - 1)).abs() < 1e-9 } else { at == e }, "{marked} {n} {k}: search {at}, formula {e}");
            // the cheap form agrees with the library's up to a constant
            let c = law(e) - ln_lake(e as f64, marked, n, k);
            for big_n in [floor, e, 3 * e, 10 * e] {
                assert!((law(big_n) - ln_lake(big_n as f64, marked, n, k) - c).abs() < 1e-8);
            }
        }
        assert_eq!(lake_estimate(40, 40, 0), None);
        // with none marked caught, every larger lake is likelier
        let none = |big_n: f64| ln_lake(big_n, 40, 40, 0);
        assert!(none(100.0) < none(1000.0) && none(1000.0) < none(1e5) && none(1e5) < 0.0);
        let (lo, hi) = lake_interval(40, 40, 3).unwrap();
        assert_eq!((lo, hi), (231.0, Some(2023.0)));
        assert_eq!(lake_interval(40, 40, 0), None);
    }

    /// The tea: 70 ways to choose four cups, one all right; three or more right 17 in
    /// 70; the chi-square's p-value against the exact two-sided one.
    #[test]
    fn eight_cups_of_tea() {
        assert_eq!(choose_exact(8, 4), Some(70));
        let (one, two) = fisher(8, 4, 4, 4);
        assert!((one - 1.0 / 70.0).abs() < 1e-14 && (two - 2.0 / 70.0).abs() < 1e-14);
        let (three, _) = fisher(8, 4, 4, 3);
        assert!((three - 17.0 / 70.0).abs() < 1e-14);
        let (stat, p) = chi_square(8, 4, 4, 4).unwrap();
        assert!((stat - 8.0).abs() < 1e-12 && (p - 0.004_677_7).abs() < 1e-6, "{stat} {p}");
        assert!(chi_square(8, 0, 4, 0).is_none());
        // the ways each table has, as the chart writes them
        let (first, probs) = hyper_probs(8, 4, 4);
        let ways: Vec<u64> = probs.iter().map(|p| (p * 70.0).round() as u64).collect();
        assert_eq!((first, ways), (0, vec![1, 16, 36, 16, 1]));
    }

    /// The clock of the rounds: each starts when the last ends, the formula for the round
    /// going on agrees with counting, and the thousand are done in about twenty seconds.
    #[test]
    fn the_rounds_keep_time() {
        let mut t = 0.0;
        for i in 0..ROUNDS + 5 {
            assert!((start(i) - t).abs() < 1e-9, "round {i} starts at {} not {t}", start(i));
            assert_eq!(round_at(t + 1e-7), i, "at {t}");
            if i > 0 {
                assert_eq!(round_at(t - 1e-7), i - 1);
            }
            t += duration(i);
        }
        assert!((start(1) - FIRST).abs() < 1e-12 && duration(1) < duration(0));
        let end = lands(ROUNDS - 1);
        assert!(end > 18.0 && end < 26.0, "{end}");
        // shown rounds: every one while they are slow, then one every SHOWN_FOR or so
        assert_eq!((next_shown(0), next_shown(1), next_shown(2)), (1, 2, 3));
        let late = next_shown(500);
        assert!(start(late) - start(500) >= SHOWN_FOR - 1e-9 && start(late - 1) - start(500) < SHOWN_FOR);
    }

    /// The draws are the story told: without putting back the counts of many rounds come
    /// out hypergeometric, with each put back binomial (a chi-square of the tallies).
    #[test]
    fn the_draws_give_the_right_counts() {
        let rounds = 40_000;
        for put_back in [false, true] {
            let (big_n, marked, n) = (20, 8, 10);
            let mut d = Draws::new(9, big_n, marked);
            let mut picks = Vec::new();
            let mut tally = vec![0u32; n as usize + 1];
            for _ in 0..rounds {
                let k = d.round(n, put_back, 1.0, &mut picks);
                assert_eq!(picks.len(), n as usize);
                assert_eq!(picks.iter().filter(|id| **id < marked).count() as u32, k);
                if !put_back {
                    let mut seen = picks.clone();
                    seen.sort();
                    seen.dedup();
                    assert_eq!(seen.len(), n as usize, "a ball drawn twice");
                }
                tally[k as usize] += 1;
            }
            let want = if put_back { binom_probs(n, 0.4) } else { hyper_on_all(big_n, marked, n) };
            let stat: f64 = tally.iter().zip(&want).filter(|(_, p)| **p * rounds as f64 > 5.0).map(|(c, p)| (*c as f64 - p * rounds as f64).powi(2) / (p * rounds as f64)).sum();
            // (seven to nine cells: the 99.9 % point of a chi-square on 8 is 26)
            assert!(stat < 26.0, "put back {put_back}: chi-square {stat}");
        }
    }

    /// The scene after the rounds of experiment `k`.
    fn after(k: usize) -> Hypergeom {
        let mut s = Hypergeom::create();
        s.set_up(k);
        s.finish();
        s
    }

    fn close(a: f64, b: f64, within: f64) -> bool {
        (a - b).abs() <= within
    }

    /// Each caption's numbers, from the scene set up by the same function its button calls.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // aces in a hand
        let s = after(0);
        let w = &s.worked;
        assert!(close(w.hyper_at(0), 0.659, 5e-4) && close(1.0 - w.hyper_at(0), 0.341, 5e-4));
        assert!(close(w.binom[0], 0.670, 5e-4));
        assert!(close(factor(52, 5), 47.0 / 51.0, 1e-15) && close(47.0 / 51.0, 0.92, 5e-3));
        assert_eq!(s.setup.story, Story::Cards);
        // the whole lot: every round 8, the binomial's spread 2.19
        let s = after(1);
        assert!(s.counts.iter().all(|k| *k == 8) && s.counts.len() == ROUNDS);
        assert!(close(s.worked.hyper_at(8), 1.0, 1e-12) && close(s.setup.var_binom().sqrt(), 2.19, 5e-3) && s.setup.var_hyper() == 0.0);
        // a lot a hundred times the sample: the gaps, and about 1/N
        let s = after(2);
        assert!(close(s.worked.gap, 0.0013, 5e-5), "{}", s.worked.gap);
        let thumb = cdf_gap(&hyper_on_all(400, 120, 20), &binom_probs(20, 0.3));
        assert!(close(thumb, 0.0065, 5e-5), "{thumb}");
        let ten_times = cdf_gap(&hyper_on_all(20_000, 6000, 20), &binom_probs(20, 0.3));
        assert!(close(s.worked.gap / ten_times, 10.0, 0.5), "{}", s.worked.gap / ten_times);
        assert_eq!(s.setup.lens, Lens::Gap);
        // the chart's mark for the rule of thumb is that gap
        assert!(close(gap_at_thumb(20, 0.3), thumb, 1e-15));
        // fish in a lake: this catch holds 3; the peak, the interval
        let s = after(3);
        assert_eq!(s.counts[0], 3, "the first catch");
        assert_eq!(s.setup.asked, 3);
        assert_eq!(lake_estimate(40, 40, 3), Some(533));
        assert_eq!(lake_interval(40, 40, 3), Some((231.0, Some(2023.0))));
        // the tea
        let s = after(4);
        assert!(close(s.worked.hyper_at(4), 1.0 / 70.0, 1e-15) && close(1.0 / 70.0, 0.014, 5e-4));
        assert!(close(fisher(8, 4, 4, 3).0, 0.24, 5e-3));
        assert!(close(chi_square(8, 4, 4, 4).unwrap().1, 0.0047, 5e-5) && close(fisher(8, 4, 4, 4).1, 0.029, 5e-4));
        // fish that shun the net: too few marked; the first catch 2, estimate 800, twice
        // the lake; the median 800; 9 % with none
        let s = after(5);
        assert_eq!(s.counts[0], 2, "the first catch");
        assert_eq!(lake_estimate(40, 40, 2), Some(800));
        let (mean, _, _) = s.sample_moments().unwrap();
        assert!(mean < 0.6 * s.setup.mean(), "the catches' mean {mean}");
        assert_eq!(s.median_estimate(), Some(800.0));
        assert!(close(s.share_empty(), 0.09, 0.005), "{}", s.share_empty());
    }

    /// The two buttons of the symmetries: n and K swapped leave the hypergeometric's
    /// bars as they were and change the binomial's; the unmarked counted turn both round.
    #[test]
    fn the_symmetry_buttons_do_what_the_note_says() {
        let mut s = Hypergeom::create();
        let before = s.worked.clone();
        s.swap();
        assert_eq!((s.setup.marked, s.setup.n), (10, 8));
        assert_eq!(s.worked.first, before.first);
        assert!(s.worked.hyper.iter().zip(&before.hyper).all(|(a, b)| (a - b).abs() < 1e-14) && s.worked.hyper.len() == before.hyper.len());
        assert!(cdf_gap(&s.worked.binom, &before.binom) > 0.01, "the binomial's bars change");
        let mut m = Hypergeom::create();
        m.mirror();
        assert_eq!((m.setup.marked, m.setup.asked), (12, 6));
        let flip = |v: &[f64]| v.iter().rev().copied().collect::<Vec<f64>>();
        let all = hyper_on_all(20, 8, 10);
        assert!(hyper_on_all(20, 12, 10).iter().zip(flip(&all)).all(|(a, b)| (a - b).abs() < 1e-14));
        assert!(m.worked.binom.iter().zip(flip(&before.binom)).all(|(a, b)| (a - b).abs() < 1e-14));
        // none marked: nothing to swap
        let mut z = Hypergeom::create();
        z.apply(Setup { marked: 0, ..OPENING });
        z.swap();
        assert_eq!((z.setup.marked, z.setup.n), (0, 10));
    }

    /// The rounds of the opening come out as the bars say: their variance near the
    /// hypergeometric's, well under the binomial's.
    #[test]
    fn the_opening_rounds_are_narrower() {
        let mut s = Hypergeom::create();
        s.finish();
        let (mean, var, count) = s.sample_moments().unwrap();
        assert_eq!(count, ROUNDS);
        assert!(close(mean, 4.0, 0.12) && var < 0.65 * s.setup.var_binom() && close(var / s.setup.var_hyper(), 1.0, 0.12), "{mean} {var}");
    }

    /// Nothing panics and every number stays finite at the ends of the sliders.
    #[test]
    fn the_ends_of_the_sliders_are_fine() {
        for (big_n, marked, n) in [(1, 0, 1), (1, 1, 1), (2, 0, 2), (2000, 0, 1), (2000, 2000, 2000), (2000, 1, 2000), (2000, 1000, 1000), (3, 3, 1)] {
            for put_back in [false, true] {
                for lens in LENSES {
                    let mut s = Hypergeom::create();
                    s.apply(Setup { big_n, marked, n, put_back, lens, asked: n / 2, ..OPENING });
                    for _ in 0..40 {
                        s.advance(0.3);
                    }
                    s.refresh();
                    let goal = s.main_goal();
                    assert!(goal.iter().all(|v| v.is_finite()) && goal[1] > goal[0] && goal[2] > 0.0, "{big_n} {marked} {n}: {goal:?}");
                    let lens_goal = s.lens_goal();
                    assert!(lens_goal.iter().all(|v| v.is_finite()) && lens_goal[1] > lens_goal[0], "{big_n} {marked} {n} {lens:?}: {lens_goal:?}");
                    assert!(s.worked.gap.is_finite());
                    let _ = s.median_estimate();
                }
            }
        }
        for view in [Vec2::new(1600.0, 1000.0), Vec2::new(390.0, 800.0), Vec2::new(240.0, 180.0), Vec2::new(1100.0, 700.0), Vec2::new(800.0, 400.0)] {
            let lay = Layout::of(view, 0.0);
            for big_n in [1, 20, 400, 2000] {
                let g = Grid::of(lay.balls, big_n, big_n);
                assert!(g.step.is_finite() && g.step > 0.0 && g.cols >= 1);
            }
        }
    }

    /// The seeds of the experiments' first catches (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        for k in [3usize, 5] {
            let t = &TRIALS[k];
            let firsts: Vec<String> = (0..40u64)
                .map(|seed| {
                    let mut d = Draws::new(seed, t.setup.big_n, t.setup.marked);
                    let mut picks = Vec::new();
                    format!("{seed}:{}", d.round(t.setup.n, false, t.setup.weight, &mut picks))
                })
                .collect();
            println!("{}: {}", t.button, firsts.join(" "));
        }
        for k in 0..TRIALS.len() {
            let s = after(k);
            println!("{}: moments {:?} median {:?} empty {}", TRIALS[k].button, s.sample_moments(), s.median_estimate(), s.share_empty());
        }
    }
}
