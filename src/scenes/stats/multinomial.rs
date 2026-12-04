//! Several outcomes at once: the categorical, the multinomial and the Dirichlet.
//!
//! A try with three outcomes (a die whose faces are counted in three groups) is a list
//! of three chances adding up to 1, and such a list is a point of a triangle: corner i
//! is outcome i every time, and a point's height above the side facing corner i, as a
//! share of the triangle's height, is its chance pᵢ. The scene keeps that triangle for
//! all it shows, in three layers:
//!
//! - the rolls: samples of n rolls of the die, each a table of three counts, their shares
//!   a point of the triangle; many samples make a cloud round the die. The cloud is made
//!   from two fixed random numbers a sample by inversion (the first count is binomial,
//!   the second binomial in what is left), so that it moves with the die when the die is
//!   dragged instead of being drawn afresh. Pearson's sum of (count − expected)² /
//!   expected is worked out exactly, over every table of n rolls ([`exact_pearson`]), and
//!   the curve where it equals the chi-square curve's 5 % point is drawn in the triangle:
//!   it is an ellipse (the sum is the squared distance from the die in the metric of the
//!   counts' own covariance);
//! - a Dirichlet: a distribution over dice, its density shaded over the triangle, made
//!   by dividing three gamma numbers by their sum (each draw from a stream of its own,
//!   so that the draws move with α rather than jump);
//! - a belief: a Dirichlet prior about the die, updated by rolls of it into the posterior
//!   Dirichlet(α + counts).

// (`!(x > a)` is written so on purpose: unlike `x <= a` it is true of a NaN too, which is
// how a number that is not one is turned away)
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use super::plot::{self, button, Axis, Bars, Glide, Label, Labels, Plot, Rect, AXES, CURVES, MARKS, OWN};
use super::*;
use crate::math::laws::{self, Family, Law};
use crate::math::stats::{ln_gamma, normal, unit, Dist};

pub const DEF: SceneDef = SceneDef {
    id: "multinomial",
    title: "Categorical, multinomial and Dirichlet: several outcomes",
    group: EACH,
    blurb: "A die with unequal faces, the counts of many rolls as a point in a triangle, and the Dirichlet as a distribution over the die itself.",
    make: |_| Box::new(Multi::create()),
};

// ----- the triangle ------------------------------------------------------------------------

/// Three chances (or shares) adding up to 1.
type Shares = [f64; 3];

/// The height of the triangle whose side is 1.
const H: f64 = 0.866_025_403_784_438_6;

/// Where shares (x₁, x₂, x₃) are in the triangle's plane: corner 1 at the top, (½, H);
/// corner 2 at the bottom left, (0, 0); corner 3 at the bottom right, (1, 0). Each share
/// is the point's height above the side facing its corner, as a share of H.
fn place(x: Shares) -> (f64, f64) {
    (0.5 * x[0] + x[2], H * x[0])
}

/// The shares of a point of the triangle's plane (they add up to 1 anywhere in it, and
/// are all at least 0 inside the triangle).
fn shares_at(px: f64, py: f64) -> Shares {
    let a = py / H;
    let c = px - 0.5 * a;
    [a, 1.0 - a - c, c]
}

/// The point of the triangle nearest to shares that add up to 1 (one below 0 lies
/// outside). The map from shares to the plane only scales distances, so nearest in one
/// is nearest in the other: this is the Euclidean projection onto the simplex.
fn onto_triangle(x: Shares) -> Shares {
    if x.iter().any(|v| !v.is_finite()) {
        return [1.0 / 3.0; 3];
    }
    let mut s = x;
    s.sort_by(|a, b| b.total_cmp(a));
    let (mut sum, mut shift) = (0.0, 0.0);
    for (i, v) in s.iter().enumerate() {
        sum += v;
        let t = (sum - 1.0) / (i as f64 + 1.0);
        if v - t > 0.0 {
            shift = t;
        }
    }
    let out = x.map(|v| (v - shift).max(0.0));
    let total: f64 = out.iter().sum();
    if total > 0.0 {
        out.map(|v| v / total)
    } else {
        [1.0 / 3.0; 3]
    }
}

/// The chart the triangle is drawn in: x from 0 to 1, y from 0 to H, one unit as long
/// across as up.
fn tri_plot(r: Rect) -> Plot {
    Plot::new(r, [0.0, 1.0], [0.0, H])
}

fn at(p: &Plot, x: Shares) -> Vec2 {
    let (a, b) = place(x);
    p.at(a, b)
}

// ----- the multinomial -------------------------------------------------------------------

/// The count of a binomial (n, p) at the share u of its probability: the smallest k
/// with P(X ≤ k) ≥ u. A draw for u uniform on 0 to 1; and for one fixed u the count
/// moves little when n or p does, which is what keeps the cloud in place as the die is
/// dragged. (Worked from the end whose chance is the smaller, so that the first term,
/// (1 − p)ⁿ, never underflows for the counts here.)
fn binomial_at(n: u32, p: f64, u: f64) -> u32 {
    if n == 0 || p.is_nan() || p <= 0.0 || u.is_nan() {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    if p > 0.5 {
        return n - binomial_at(n, 1.0 - p, 1.0 - u).min(n);
    }
    let ratio = p / (1.0 - p);
    let mut pmf = (n as f64 * (-p).ln_1p()).exp();
    let mut cdf = pmf;
    let mut k = 0u32;
    while cdf < u && k < n {
        pmf *= (n - k) as f64 / (k + 1) as f64 * ratio;
        k += 1;
        cdf += pmf;
    }
    k
}

/// One table of counts of n rolls of the die p, from two numbers between 0 and 1: the
/// count of 1 is binomial (n, p₁); the count of 2 is binomial in the rolls that are not
/// 1, each 2 with chance p₂/(p₂ + p₃); the rest are 3. That is the multinomial exactly.
fn table(n: u32, p: Shares, u: [f64; 2]) -> [u32; 3] {
    let x1 = binomial_at(n, p[0], u[0]).min(n);
    let rest = 1.0 - p[0];
    let q = if rest > 1e-12 { (p[1] / rest).max(0.0).min(1.0) } else { 0.0 };
    let x2 = binomial_at(n - x1, q, u[1]).min(n - x1);
    [x1, x2, n - x1 - x2]
}

/// The outcome of one roll of the die p from a number u between 0 and 1: 1 below p₁,
/// 2 below p₁ + p₂, else 3 (as 0, 1, 2). One of chance 0 never comes up.
fn roll_of(p: Shares, u: f64) -> usize {
    if u < p[0] {
        0
    } else if u < p[0] + p[1] || p[2] <= 0.0 {
        1
    } else {
        2
    }
}

/// The outcomes as counted: all three, or 1 and "2 or 3" (then the third is 0).
fn merged_counts(x: [u32; 3], merged: bool) -> [f64; 3] {
    if merged {
        [x[0] as f64, (x[1] + x[2]) as f64, 0.0]
    } else {
        x.map(|v| v as f64)
    }
}

/// The chances as counted (the merged pair's chances added), and how many outcomes.
fn merged_chances(p: Shares, merged: bool) -> ([f64; 3], usize) {
    if merged {
        ([p[0], p[1] + p[2], 0.0], 2)
    } else {
        (p, 3)
    }
}

/// Pearson's sum Σ (xᵢ − n qᵢ)² / (n qᵢ) over the outcomes of chance above 0 (one of
/// chance 0 never comes up, and adds nothing). NaN for no rolls.
fn pearson(x: &[f64], q: &[f64], n: f64) -> f64 {
    if !(n > 0.0) {
        return f64::NAN;
    }
    x.iter().zip(q).filter(|(_, q)| **q > 0.0).map(|(x, q)| (x - n * q) * (x - n * q) / (n * q)).sum()
}

/// The outcomes that can come up (chance above 0), less one: Pearson's sum's degrees of
/// freedom. 0 at a corner, where every roll is the same.
fn degrees(q: &[f64], k: usize) -> usize {
    q.iter().take(k).filter(|v| **v > 0.0).count().saturating_sub(1)
}

/// The chi-square curve's share below x, for 1 or 2 degrees of freedom (for 2 it is
/// 1 − e^{−x/2}, which is cheap where it is asked thousands of times).
fn chi_cdf(df: usize, x: f64) -> f64 {
    match df {
        2 => {
            if x <= 0.0 {
                0.0
            } else {
                -(-x / 2.0).exp_m1()
            }
        }
        _ => Law::cdf(&Dist::ChiSquare { df: df.max(1) as f64 }, x),
    }
}

/// The chi-square curve's 95 % point: where a test at the 5 % level starts to reject.
fn chi_crit(df: usize) -> f64 {
    Law::quantile(&Dist::ChiSquare { df: df.max(1) as f64 }, LEVEL)
}

/// Pearson's sum for every table of n rolls, with its chance: what the chi-square curve
/// stands in for, worked out exactly.
#[derive(Clone, Debug, PartialEq)]
struct Exact {
    df: usize,
    /// The curve's 95 % point, and the exact chance of a sum above it.
    crit: f64,
    tail: f64,
    /// The largest gap between the exact share of tables at or below a value and the
    /// curve's share below it.
    gap: f64,
    /// The mean of the sum (k − 1 exactly, whatever n is).
    mean: f64,
    /// The number of tables.
    tables: usize,
}

/// The exact law of Pearson's sum for n rolls of a die whose outcomes have chances `q`
/// (those of chance 0 left out: they never come up). None with no rolls, or with one
/// outcome that can come up (every roll the same: no sum to speak of). Costs a pass
/// over the (n + 1)(n + 2)/2 tables and a sort: a few milliseconds at the most rolls.
fn exact_pearson(n: u32, q: &[f64]) -> Option<Exact> {
    let live: Vec<f64> = q.iter().copied().filter(|v| *v > 0.0).collect();
    let total: f64 = live.iter().sum();
    if n == 0 || live.len() < 2 || !(total > 0.0) {
        return None;
    }
    let live: Vec<f64> = live.iter().map(|v| v / total).collect();
    let df = live.len() - 1;
    let nf = n as f64;
    let ln_fact: Vec<f64> = (0..=n).map(|k| ln_gamma(k as f64 + 1.0)).collect();
    let ln_q: Vec<f64> = live.iter().map(|v| v.ln()).collect();
    let mut rows: Vec<(f64, f64)> = Vec::new();
    let mut push = |x: &[u32]| {
        let mut lp = ln_fact[n as usize];
        let mut sum = 0.0;
        for (i, &c) in x.iter().enumerate() {
            lp += c as f64 * ln_q[i] - ln_fact[c as usize];
            let e = nf * live[i];
            sum += (c as f64 - e) * (c as f64 - e) / e;
        }
        rows.push((sum, lp.exp()));
    };
    if live.len() == 2 {
        for a in 0..=n {
            push(&[a, n - a]);
        }
    } else {
        for a in 0..=n {
            for b in 0..=n - a {
                push(&[a, b, n - a - b]);
            }
        }
    }
    let tables = rows.len();
    let mean = rows.iter().map(|(s, p)| s * p).sum();
    let crit = chi_crit(df);
    let tail = rows.iter().filter(|(s, _)| *s > crit + 1e-9).map(|(_, p)| p).sum();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    // the largest gap between the exact staircase and the curve, either side of each step
    let (mut below, mut gap) = (0.0f64, 0.0f64);
    let mut i = 0;
    while i < rows.len() {
        let v = rows[i].0;
        let mut step = 0.0;
        while i < rows.len() && rows[i].0 - v <= 1e-9 * v.max(1.0) {
            step += rows[i].1;
            i += 1;
        }
        let curve = chi_cdf(df, v);
        gap = gap.max((below - curve).abs()).max((below + step - curve).abs());
        below += step;
    }
    Some(Exact { df, crit, tail, gap, mean, tables })
}

/// The curve in the triangle's plane where Pearson's sum of a sample of n rolls equals
/// `c`: the die's point plus, in each direction, as far as the sum allows. Its points'
/// shares x have Σ (xᵢ − pᵢ)² / pᵢ = c / n, so a sample's point lies outside it exactly
/// when its sum is above c. (The sum is the squared distance from the die measured by
/// the counts' own covariance, so the curve is an ellipse, the bell's level line; on an
/// edge, where a chance is 0, it is a segment of the edge, and at a corner a point.)
fn pearson_curve(p: Shares, n: f64, c: f64, steps: usize) -> Vec<(f64, f64)> {
    let (cx, cy) = place(p);
    let steps = steps.max(8);
    let live: Vec<usize> = (0..3).filter(|&i| p[i] > 0.0).collect();
    if live.len() == 2 {
        // on an edge: with two outcomes the sum is n (xⱼ − pⱼ)² / (pⱼ pₖ), so the curve is
        // the stretch of the edge where xⱼ is within √(c pⱼ pₖ / n) of pⱼ, gone over there
        // and back
        let (j, k) = (live[0], live[1]);
        let reach = if n > 0.0 { (c * p[j] * p[k] / n).sqrt() } else { 0.0 };
        return (0..=steps)
            .map(|i| {
                let t = (i as f64 / steps as f64 * std::f64::consts::TAU).cos();
                let mut x = [0.0; 3];
                x[j] = (p[j] + t * reach).clamp(-1.0, 2.0);
                x[k] = 1.0 - x[j];
                place(x)
            })
            .collect();
    }
    (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64 * std::f64::consts::TAU;
            let (dx, dy) = (t.cos(), t.sin());
            // the shares' change for a step (dx, dy) in the plane
            let d1 = dy / H;
            let d3 = dx - 0.5 * d1;
            let u = [d1, -d1 - d3, d3];
            let mut q = 0.0;
            for (ui, pi) in u.iter().zip(p) {
                if pi > 0.0 {
                    q += ui * ui / pi;
                } else if ui.abs() > 1e-9 {
                    q = f64::INFINITY;
                }
            }
            let r = if q.is_finite() && q > 0.0 && n > 0.0 { (c / (n * q)).sqrt().min(2.0) } else { 0.0 };
            (cx + r * dx, cy + r * dy)
        })
        .collect()
}

// ----- the Dirichlet ------------------------------------------------------------------------

/// The least and greatest α a slider or a handle gives.
const ALPHA_RANGE: [f64; 2] = [0.1, 50.0];

/// ln of the Dirichlet(α) density at x with respect to the triangle's area, as a share of
/// the flat one's (the flat Dirichlet(1, 1, 1) is 2 in the first two shares' units): 0
/// where it is as dense as the flat one. `front` is ln Γ(α₀) − Σ ln Γ(αᵢ) − ln 2, worked
/// out once.
fn ln_rel(alpha: [f64; 3], front: f64, x: Shares) -> f64 {
    front + (0..3).map(|i| if alpha[i] == 1.0 { 0.0 } else { (alpha[i] - 1.0) * x[i].ln() }).sum::<f64>()
}

fn front_of(alpha: [f64; 3]) -> f64 {
    ln_gamma(alpha.iter().sum()) - alpha.iter().map(|a| ln_gamma(*a)).sum::<f64>() - std::f64::consts::LN_2
}

/// One draw of a Dirichlet, as it is made: three gamma numbers of shapes αᵢ (their
/// logarithms, which stay finite for the smallest shapes) and the shares they make
/// when each is divided by their sum.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Draw {
    ln_g: [f64; 3],
    x: Shares,
}

/// ln of a gamma number of shape a and rate 1: Marsaglia and Tsang's draw of shape
/// a + 1, times U^{1/a} (for every shape, so that the stream is used the same way
/// whatever a is, and a draw moves smoothly as a changes, but where an acceptance
/// flips).
fn ln_gamma_draw(a: f64, rng: &mut Rng) -> f64 {
    let d = a + 1.0 - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for _ in 0..1000 {
        let z = normal(rng);
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v = v * v * v;
        let u = unit(rng);
        if u.ln() < 0.5 * z * z + d - d * v + d * v.ln() {
            return (d * v).ln() + unit(rng).ln() / a;
        }
    }
    d.ln()
}

/// The `i`th draw of a Dirichlet(α) from the stream of `seed`: each draw has a stream of
/// its own, so that it moves with α instead of jumping.
fn dirichlet_draw(alpha: [f64; 3], seed: u64, i: usize) -> Draw {
    let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(i as u64 * 0x2545_F491_4F6C_DD1D + 1));
    let ln_g = alpha.map(|a| ln_gamma_draw(a, &mut rng));
    let top = ln_g.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w = ln_g.map(|l| (l - top).exp());
    let s: f64 = w.iter().sum();
    Draw { ln_g, x: w.map(|v| v / s) }
}

/// The finer the triangle's mesh, the smoother its shading: this many rows of cells.
const MESH: usize = 60;
/// How much of a Dirichlet the line drawn round it holds.
const HELD: f64 = 0.9;
/// Draws used to find that line's level.
const LEVEL_DRAWS: usize = 2000;

/// A Dirichlet's density over the triangle, worked out when its α changes: its value at
/// each corner of the mesh (as `ln_rel`), the level of the line that holds 90 % of it,
/// and that line, as pieces (see `chains`).
#[derive(Clone, Debug)]
struct Field {
    alpha: [f64; 3],
    ln_rel: Vec<f64>,
    level: f64,
    line: Vec<Vec<(f64, f64)>>,
}

/// The mesh's corners, row by row, as shares.
fn mesh_shares() -> Vec<Shares> {
    let mut out = Vec::with_capacity((MESH + 1) * (MESH + 2) / 2);
    for a in 0..=MESH {
        for b in 0..=MESH - a {
            let (x1, x3) = (a as f64 / MESH as f64, b as f64 / MESH as f64);
            out.push([x1, (1.0 - x1 - x3).max(0.0), x3]);
        }
    }
    out
}

/// The cells of the mesh, as three corners each.
fn mesh_cells() -> Vec<[usize; 3]> {
    let start: Vec<usize> = (0..=MESH).scan(0usize, |s, a| {
        let here = *s;
        *s += MESH + 1 - a;
        Some(here)
    }).collect();
    let mut out = Vec::with_capacity(MESH * MESH);
    for a in 0..MESH {
        for b in 0..MESH - a {
            let (p, q, r) = (start[a] + b, start[a + 1] + b, start[a] + b + 1);
            out.push([p, q, r]);
            if b + 1 < MESH - a {
                out.push([q, start[a + 1] + b + 1, r]);
            }
        }
    }
    out
}

impl Field {
    fn of(alpha: [f64; 3], shares: &[Shares], cells: &[[usize; 3]]) -> Field {
        let front = front_of(alpha);
        // (a corner on an edge is taken a little inside, where the density is finite)
        let inset = 0.3 / MESH as f64;
        let values: Vec<f64> = shares
            .iter()
            .map(|x| {
                let y = x.map(|v| v.max(inset));
                let s: f64 = y.iter().sum();
                ln_rel(alpha, front, y.map(|v| v / s))
            })
            .collect();
        // the level: the density's 10 % point over draws of the law itself, so that the
        // line holds 90 % of it whatever its shape
        let mut dens: Vec<f64> = (0..LEVEL_DRAWS).map(|i| ln_rel(alpha, front, dirichlet_draw(alpha, LEVEL_SEED, i).x)).filter(|v| !v.is_nan()).collect();
        dens.sort_by(f64::total_cmp);
        let level = dens.get(((1.0 - HELD) * dens.len() as f64) as usize).copied().unwrap_or(0.0);
        // where the level crosses each edge of the mesh (an edge known by its two corners,
        // so that the two cells it parts find the same point), and which crossings each
        // cell joins
        // (for the line the density on an edge is what it is there where that is 0, an
        // α above 1, so that a line round a peak never meets the edge; it is taken a
        // little inside only where it is infinite. Crossings are placed by the density
        // itself, in units of the level, which handles the 0s.)
        let at_level: Vec<f64> = shares
            .iter()
            .zip(&values)
            .map(|(x, v)| if (0..3).any(|i| x[i] == 0.0 && alpha[i] > 1.0) { 0.0 } else { (v - level).clamp(-700.0, 700.0).exp() })
            .collect();
        let mut points: std::collections::HashMap<(usize, usize), (f64, f64)> = std::collections::HashMap::new();
        let mut joins: Vec<[(usize, usize); 2]> = Vec::new();
        for cell in cells {
            let mut ends: Vec<(usize, usize)> = Vec::with_capacity(2);
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (cell[i].min(cell[j]), cell[i].max(cell[j]));
                let (va, vb) = (at_level[a] - 1.0, at_level[b] - 1.0);
                if (va < 0.0) != (vb < 0.0) && va.is_finite() && vb.is_finite() {
                    let t = va / (va - vb);
                    let (pa, pb) = (place(shares[a]), place(shares[b]));
                    points.entry((a, b)).or_insert((pa.0 + (pb.0 - pa.0) * t, pa.1 + (pb.1 - pa.1) * t));
                    ends.push((a, b));
                }
            }
            if let [e0, e1] = ends[..] {
                joins.push([e0, e1]);
            }
        }
        // (a density nearly as even as the flat one has no line worth drawing: any nine
        // tenths of the triangle hold about 90 % of it, and its line would leap about with
        // the least change of α)
        let (low, high) = values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
        let line = if high - low >= std::f64::consts::LN_2 { chains(&points, &joins) } else { Vec::new() };
        Field { alpha, ln_rel: values, level, line }
    }
}

/// The pieces of a level line from the joins between its crossings: each piece a list of
/// points, in an order that does not depend on the order the cells were looked at, so
/// that a line that moves a little is drawn moved a little: a loop starts at its
/// highest point and goes round anticlockwise, an open piece starts at its higher end,
/// and the longest piece comes first.
fn chains(points: &std::collections::HashMap<(usize, usize), (f64, f64)>, joins: &[[(usize, usize); 2]]) -> Vec<Vec<(f64, f64)>> {
    type Key = (usize, usize);
    let mut next: std::collections::HashMap<Key, Vec<Key>> = std::collections::HashMap::new();
    for [a, b] in joins {
        next.entry(*a).or_default().push(*b);
        next.entry(*b).or_default().push(*a);
    }
    let mut keys: Vec<Key> = next.keys().copied().collect();
    // (open pieces first, from an end, then the loops)
    keys.sort_by_key(|k| (next.get(k).map_or(0, Vec::len) != 1, *k));
    let mut seen: std::collections::HashSet<Key> = std::collections::HashSet::new();
    let mut out: Vec<Vec<(f64, f64)>> = Vec::new();
    for start in keys {
        if seen.contains(&start) {
            continue;
        }
        let mut piece = vec![start];
        seen.insert(start);
        let mut at = start;
        while let Some(&to) = next.get(&at).and_then(|n| n.iter().find(|k| !seen.contains(*k))) {
            seen.insert(to);
            piece.push(to);
            at = to;
        }
        let closed = piece.len() > 2 && next.get(&at).is_some_and(|n| n.contains(&start));
        let mut pts: Vec<(f64, f64)> = piece.iter().filter_map(|k| points.get(k).copied()).collect();
        if pts.len() < 2 {
            continue;
        }
        let higher = |a: &(f64, f64), b: &(f64, f64)| a.1.total_cmp(&b.1).then(b.0.total_cmp(&a.0));
        if closed {
            let area: f64 = (0..pts.len()).map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                a.0 * b.1 - b.0 * a.1
            }).sum();
            if area < 0.0 {
                pts.reverse();
            }
            // (it starts where it crosses the upright line through its middle, at the top:
            // a place that moves smoothly with the loop, where its highest corner would
            // step from one cell to the next)
            let mid = pts.iter().map(|q| q.0).sum::<f64>() / pts.len() as f64;
            let len = pts.len();
            let crossing = (0..len)
                .filter_map(|i| {
                    let (a, b) = (pts[i], pts[(i + 1) % len]);
                    ((a.0 - mid) * (b.0 - mid) <= 0.0 && a.0 != b.0).then(|| {
                        let t = (mid - a.0) / (b.0 - a.0);
                        (i, (mid, a.1 + (b.1 - a.1) * t))
                    })
                })
                .max_by(|a, b| a.1 .1.total_cmp(&b.1 .1));
            match crossing {
                Some((i, q)) => {
                    pts.rotate_left((i + 1) % len);
                    pts.insert(0, q);
                    pts.push(q);
                }
                None => {
                    let top = (0..len).max_by(|&i, &j| higher(&pts[i], &pts[j])).unwrap_or(0);
                    pts.rotate_left(top);
                    pts.push(pts[0]);
                }
            }
        } else if higher(&pts[pts.len() - 1], &pts[0]).is_gt() {
            pts.reverse();
        }
        out.push(pts);
    }
    let length = |p: &Vec<(f64, f64)>| p.windows(2).map(|w| ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt()).sum::<f64>();
    out.sort_by(|a, b| length(b).total_cmp(&length(a)));
    out
}

/// Points of a line drawn gliding (see `Multi::line_look`).
const LINE_POINTS: usize = 240;

/// `n` points (at least 2) spread evenly along a line, from its first point to its last.
fn resample(pts: &[(f64, f64)], n: usize) -> Vec<(f64, f64)> {
    let n = n.max(2);
    let Some(&first) = pts.first() else { return vec![(0.5, H / 3.0); n] };
    let lengths: Vec<f64> = pts.windows(2).map(|w| ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt()).collect();
    let total: f64 = lengths.iter().sum();
    if !(total > 0.0) {
        return vec![first; n];
    }
    let (mut j, mut done) = (0usize, 0.0);
    (0..n)
        .map(|k| {
            let s = total * k as f64 / (n - 1) as f64;
            while j + 1 < lengths.len() && done + lengths[j] < s {
                done += lengths[j];
                j += 1;
            }
            let t = if lengths[j] > 0.0 { ((s - done) / lengths[j]).clamp(0.0, 1.0) } else { 0.0 };
            let (a, b) = (pts[j], pts[j + 1]);
            (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
        })
        .collect()
}

/// The share of a Dirichlet(α) with some share below ε, exactly: 1 less the integral of
/// its density over the smaller triangle where every share is at least ε (away from the
/// edges, where the density is smooth). NaN for an α that is not a Dirichlet's.
fn some_share_below(alpha: [f64; 3], eps: f64) -> f64 {
    if !(alpha.iter().all(|a| *a > 0.0 && a.is_finite()) && eps > 0.0 && eps < 1.0 / 3.0) {
        return f64::NAN;
    }
    let front = front_of(alpha) + std::f64::consts::LN_2;
    let inner = laws::integrate(
        |x1| {
            laws::integrate(
                |x3| {
                    let x = [x1, 1.0 - x1 - x3, x3];
                    (front + (0..3).map(|i| (alpha[i] - 1.0) * x[i].ln()).sum::<f64>()).exp()
                },
                eps,
                1.0 - eps - x1,
            )
        },
        eps,
        1.0 - 2.0 * eps,
    );
    (1.0 - inner).max(0.0).min(1.0)
}

// ----- runs ------------------------------------------------------------------------------------

/// The most samples kept in the layer of rolls, draws in the Dirichlet's, and rolls in a
/// sample (or seen, in the belief's).
const MOST_SAMPLES: usize = 600;
const MOST_DRAWS: usize = 500;
const MOST_N: usize = 300;
/// The level of the test whose rejections are drawn pink: 95 % of the chi-square curve
/// is below its point.
const LEVEL: f64 = 0.95;
/// How near an edge a share counts as "near" (the Dirichlet's numbers).
const NEAR: f64 = 0.05;
const SEED: u64 = 7;
const LEVEL_SEED: u64 = 991;

/// Seconds the first sample's rolls take: about twenty a second, from a second and a
/// half to four.
fn first_secs(n: usize) -> f64 {
    (n as f64 / 20.0).clamp(1.5, 4.0)
}

/// Samples landed `s` seconds after the first sample's last roll: the first at once,
/// then four a second up to eleven, then 45 % more each second, up to the most kept
/// (with the newest counted in part).
fn samples_after(s: f64) -> f64 {
    if !(s >= 0.0) {
        return 0.0;
    }
    let k = if s <= 2.5 { 1.0 + 4.0 * s } else { 1.0 + 10.0 * (0.45 * (s - 2.5)).exp() };
    k.min(MOST_SAMPLES as f64)
}

/// Draws of the Dirichlet landed after `t` seconds: one a second to begin with (time to
/// see each made from its gammas), then 70 % more a second, up to the most kept.
fn draws_after(t: f64) -> f64 {
    if !(t >= 0.0) {
        return 0.0;
    }
    let k = if t <= 2.0 { 1.0 + t } else { 3.0 * (0.7 * (t - 2.0)).exp() };
    k.min(MOST_DRAWS as f64)
}

/// Rolls seen by the belief after `t` seconds, of `n`: three a second up to nine, then
/// 35 % more a second.
fn rolls_after(t: f64, n: usize) -> f64 {
    if !(t >= 0.0) {
        return 0.0;
    }
    let k = if t <= 3.0 { 3.0 * t } else { 9.0 * (0.35 * (t - 3.0)).exp() };
    k.min(n as f64)
}

/// The tour of the Dirichlet's shapes, every α the same: 1 (flat) for two seconds, up to
/// 10 (a peak) over a second and a half, 10 for two and a half, down to 0.3 (the
/// corners) over a second and a half.
const TOUR: [(f64, f64); 5] = [(0.0, 1.0), (2.0, 1.0), (3.5, 10.0), (6.0, 10.0), (7.5, 0.3)];

fn tour_alpha(t: f64) -> f64 {
    let t = if t.is_nan() { 0.0 } else { t };
    for w in TOUR.windows(2) {
        let ((t0, a0), (t1, a1)) = (w[0], w[1]);
        if t < t1 {
            let s = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            let s = s * s * (3.0 - 2.0 * s);
            return (a0.ln() + (a1.ln() - a0.ln()) * s).exp();
        }
    }
    TOUR[TOUR.len() - 1].1
}

fn tour_end() -> f64 {
    TOUR[TOUR.len() - 1].0
}

// ----- what can be chosen ---------------------------------------------------------------------

/// What the picture shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layer {
    /// Samples of n rolls of the die.
    Rolls,
    /// A Dirichlet and draws from it.
    Dirichlet,
    /// A Dirichlet prior about the die, and the posterior after rolls of it.
    Belief,
}

/// What the second chart shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tab {
    /// Two counts against each other, over the samples.
    Pair,
    /// One count alone, over the samples, against its binomial.
    One,
    /// Pearson's sum over the samples, against the chi-square curve.
    Chi,
    /// One share alone: a beta.
    Share,
    /// The newest draw made from gamma numbers.
    Gammas,
}

impl Layer {
    fn tabs(self) -> &'static [(Tab, &'static str)] {
        match self {
            Layer::Rolls => &[(Tab::Pair, "two counts"), (Tab::One, "one count"), (Tab::Chi, "Pearson's sum")],
            Layer::Dirichlet => &[(Tab::Share, "one share"), (Tab::Gammas, "from gammas")],
            Layer::Belief => &[(Tab::Share, "one share")],
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The pairs of outcomes the first chart can set against each other.
const PAIRS: [[usize; 2]; 3] = [[0, 1], [0, 2], [1, 2]];

/// One of the "things to try": every setting its lesson depends on.
struct Trial {
    button: &'static str,
    caption: &'static str,
    layer: Layer,
    die: Shares,
    n: usize,
    alpha: [f64; 3],
    merge: bool,
    pair: usize,
    one: usize,
    tab: Tab,
    tour: bool,
}

const FAIR: Shares = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
const LOADED: Shares = [0.5, 0.3, 0.2];

const TRIALS: [Trial; 6] = [
    Trial {
        button: "a fair die, in pairs of faces",
        caption: r"A fair die rolled 60 times, its faces counted in pairs (1 or 2, 3 or 4, 5 or 6): three outcomes of chance $1/3$ each, the triangle's centre. The first sample's shares wander in from a corner as its rolls come; then every sample of 60 rolls is a dot, on a grid, since counts are whole. For many rolls the cloud is close to a bell, and the green ellipse is its level line where Pearson's sum is 5.99, beyond which lies 5 % of the chi-square curve with 2 degrees of freedom. Worked out over all 1 891 tables of 60 rolls, the chance of a sum beyond it is 5.4 %, and the sum's mean is exactly 2. In these 600 samples 40 (6.7 %) lie outside it, in pink.",
        layer: Layer::Rolls,
        die: FAIR,
        n: 60,
        alpha: [1.0, 1.0, 1.0],
        merge: false,
        pair: 0,
        one: 0,
        tab: Tab::Chi,
        tour: false,
    },
    Trial {
        button: "a loaded die",
        caption: r"Chances 0.5, 0.3 and 0.2: the die's point is half way up ($p_1 = 0.5$) and nearest the left side, its height above which is $p_3 = 0.2$; the cloud has moved with it. The count of 3 alone is binomial$(60, 0.2)$, in the second chart: mean 12, variance 9.6; in these 600 samples 11.97 and 10.54. Drag the green dot: the cloud follows the die.",
        layer: Layer::Rolls,
        die: LOADED,
        n: 60,
        alpha: [1.0, 1.0, 1.0],
        merge: false,
        pair: 0,
        one: 2,
        tab: Tab::One,
        tour: false,
    },
    Trial {
        button: "more of one, fewer of another",
        caption: r"The samples' counts of 1 and of 2 against each other. The 60 rolls are shared out, so a sample with more of outcome 1 has fewer rolls left for outcome 2: the cloud leans down. The covariance is $-n p_1 p_2 = -9$ and the correlation $-\sqrt{p_1 p_2 / ((1 - p_1)(1 - p_2))} = -0.65$; in these 600 samples $-8.93$ and $-0.63$. Given the count of 1, the count of 2 is binomial in the rolls left, so its mean, $(60 - x_1) \times 0.3 / 0.5$, is a straight line (green).",
        layer: Layer::Rolls,
        die: LOADED,
        n: 60,
        alpha: [1.0, 1.0, 1.0],
        merge: false,
        pair: 0,
        one: 0,
        tab: Tab::Pair,
        tour: false,
    },
    Trial {
        button: "a Dirichlet: flat, a peak, the corners",
        caption: r"Dice drawn at random from a Dirichlet whose three $\alpha$'s are equal, as they go from 1 up to 10 and down to 0.3. At 1 it is flat: every die as likely as every other, the shading even. At 10 it is a peak round the fair die. Below 1 it piles up at the corners and edges: dice that favour one or two outcomes. With $\alpha = 0.3$ the chance of a die with some chance below 0.05 is 76 % (flat, 28 %; at 10, $2.4 \times 10^{-6}$); in these 500 draws 386 have one.",
        layer: Layer::Dirichlet,
        die: LOADED,
        n: 60,
        alpha: [0.3, 0.3, 0.3],
        merge: false,
        pair: 0,
        one: 0,
        tab: Tab::Share,
        tour: true,
    },
    Trial {
        button: "rolls update a belief",
        caption: r"The prior $\mathrm{Dir}(2, 2, 2)$ (purple) leans mildly towards a fair die; in the posterior's mean it counts as 2 imagined rolls of each outcome. 100 rolls of the die $(0.5, 0.3, 0.2)$ come in: 56, 25 and 19 of the three. The posterior is $\mathrm{Dir}(58, 27, 21)$ (yellow): each $\alpha_i$ grows by its count. Its mean, $(58, 27, 21)/106 = (0.55, 0.25, 0.20)$, lies on the dashed line from the prior's mean to the shares seen, $(0.56, 0.25, 0.19)$, $6/106$ of the way back: the prior counts as 6 imagined rolls.",
        layer: Layer::Belief,
        die: LOADED,
        n: 100,
        alpha: [2.0, 2.0, 2.0],
        merge: false,
        pair: 0,
        one: 0,
        tab: Tab::Share,
        tour: false,
    },
    Trial {
        button: "merge two outcomes",
        caption: r"Outcomes 2 and 3 counted as one, '2 or 3', of chance $0.3 + 0.2 = 0.5$. Each sample's dot slides along its level of outcome 1 to the middle line: only its share of 1 is kept. Merging outcomes gives a multinomial again, with their chances added; with two left it is the binomial$(30, 0.5)$, whose chances the samples' counts of 1 follow: mean 15, variance 7.5, in these 600 samples 15.08 and 7.68. The pairs of faces of the first experiment are a die's faces merged in the same way.",
        layer: Layer::Rolls,
        die: LOADED,
        n: 30,
        alpha: [1.0, 1.0, 1.0],
        merge: true,
        pair: 0,
        one: 0,
        tab: Tab::One,
        tour: false,
    },
];

/// The Dirichlets offered by name: (name, α).
const ALPHAS: [(&str, [f64; 3]); 4] = [
    ("flat", [1.0, 1.0, 1.0]),
    ("a peak", [10.0, 10.0, 10.0]),
    ("the corners", [0.3, 0.3, 0.3]),
    ("lopsided", [6.0, 3.0, 1.5]),
];

// ----- the scene -------------------------------------------------------------------------------

pub struct Multi {
    layer: Layer,
    /// The second chart's choice in each layer.
    tabs: [Tab; 3],
    /// The die as set, and as drawn (gliding to it).
    die: Shares,
    die_look: Glide,
    /// Rolls in a sample (and rolls the belief sees).
    n: usize,
    /// Outcomes 2 and 3 counted as one, and how far the picture has gone to that.
    merge: bool,
    merge_look: Glide,
    /// The two outcomes set against each other, and the one shown alone.
    pair: usize,
    one: usize,
    /// The Dirichlet as set, and as drawn (its logarithms gliding).
    alpha: [f64; 3],
    alpha_look: Glide,
    /// Seconds into the tour of the Dirichlet's shapes, while it plays.
    tour: Option<f64>,
    seed: u64,
    /// Two numbers for each sample, from which its table is made (see `table`).
    us: Vec<[f64; 2]>,
    /// The tables of the samples, for the die drawn and n, and what they were made for.
    tables: Vec<[u32; 3]>,
    tables_for: Option<(usize, [u64; 3])>,
    /// The first sample's rolls in the order they came (outcome 0, 1 or 2).
    first: Vec<u8>,
    /// The Dirichlet's draws for the α drawn, and what they were made for.
    draws: Vec<Draw>,
    draws_for: Option<[u64; 3]>,
    /// A number for each roll the belief sees, and for each roll of the first sample,
    /// from which the roll is made.
    roll_us: Vec<f64>,
    first_us: Vec<f64>,
    /// Seconds of the run in this layer, and whether it runs.
    clock: f64,
    playing: bool,
    /// Seconds the first sample's rolls take in this run (set as it starts).
    first_t: f64,
    /// Worked out when what they depend on changes.
    exact: Option<(ExactKey, Option<Exact>)>,
    near: Option<([u64; 3], f64)>,
    field: Option<Field>,
    prior_field: Option<Field>,
    mesh: (Vec<Shares>, Vec<[usize; 3]>),
    /// The picture: the samples' counts and the draws' shares as drawn, gliding to
    /// theirs (so that a dot that steps glides instead); the single dots (see
    /// `spot_goals`), and which of them are shown.
    cloud_look: Glide,
    draws_look: Glide,
    path_look: Glide,
    line_look: Glide,
    post_look: Glide,
    spots: Glide,
    spot_seen: [bool; 4],
    bars: Bars,
    tops: [Glide; 2],
    labels: [Labels; 3],
    axes: [Axis; 4],
    held: Option<u32>,
    canvas: Option<Vec2>,
    moving: bool,
}

/// The settings in a page's address: `l=0&p=0.5,0.3,0.2&n=60&a=1,1,1&m=0&t=2&c=0&o=0`.
#[allow(clippy::too_many_arguments)]
fn link_of(layer: Layer, die: Shares, n: usize, alpha: [f64; 3], merge: bool, tab: usize, pair: usize, one: usize) -> String {
    let three = |x: [f64; 3]| x.map(|v| format!("{}", (v * 1000.0).round() / 1000.0)).join(",");
    format!("l={}&p={}&n={}&a={}&m={}&t={}&c={}&o={}", layer.index(), three(die), n, three(alpha), merge as u8, tab, pair, one)
}

/// What the exact law of Pearson's sum was worked out for: n, the die's bits, the merging.
type ExactKey = (u32, [u64; 3], bool);

/// The bits of shares, to tell when they have changed.
fn bits(x: Shares) -> [u64; 3] {
    x.map(f64::to_bits)
}

impl Multi {
    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Multi {
        let mut s = Multi {
            layer: Layer::Rolls,
            tabs: [Tab::Chi, Tab::Share, Tab::Share],
            die: FAIR,
            die_look: Glide::default(),
            n: 60,
            merge: false,
            merge_look: Glide::default(),
            pair: 0,
            one: 0,
            alpha: [1.0; 3],
            alpha_look: Glide::default(),
            tour: None,
            seed: SEED,
            us: Vec::new(),
            tables: Vec::new(),
            tables_for: None,
            first: Vec::new(),
            draws: Vec::new(),
            draws_for: None,
            roll_us: Vec::new(),
            first_us: Vec::new(),
            clock: 0.0,
            playing: true,
            first_t: first_secs(60),
            exact: None,
            near: None,
            field: None,
            prior_field: None,
            mesh: (mesh_shares(), mesh_cells()),
            cloud_look: Glide::default(),
            draws_look: Glide::default(),
            path_look: Glide::default(),
            line_look: Glide::default(),
            post_look: Glide::default(),
            spots: Glide::default(),
            spot_seen: [false; 4],
            bars: Bars::default(),
            tops: Default::default(),
            labels: Default::default(),
            axes: Default::default(),
            held: None,
            canvas: None,
            moving: false,
        };
        s.reseed(SEED);
        s.set_up(0);
        s.snap();
        s
    }

    /// Set up one of the experiments in `TRIALS`: every setting it depends on.
    fn set_up(&mut self, k: usize) {
        let t = &TRIALS[k.min(TRIALS.len() - 1)];
        let other = self.layer != t.layer;
        self.layer = t.layer;
        self.tabs[t.layer.index()] = t.tab;
        self.die = t.die;
        self.n = t.n;
        self.alpha = t.alpha;
        self.merge = t.merge;
        self.pair = t.pair;
        self.one = t.one;
        self.reseed(SEED);
        self.restart();
        self.tour = None;
        // (the Dirichlet is put in place at once: the experiment opens its layer afresh)
        self.alpha_look.snap(&self.alpha.map(|a| a.ln() as f32));
        if t.tour {
            self.tour = Some(0.0);
            // every draw at once: the tour shows the cloud changing shape
            self.clock = 1e3;
            self.alpha_look.snap(&[0.0; 3]);
        }
        if other {
            self.field = None;
            self.refresh();
            self.snap_clouds();
        }
    }

    /// New random numbers for every sample, draw and roll.
    fn reseed(&mut self, seed: u64) {
        self.seed = seed;
        let mut rng = Rng::new(seed);
        self.us = (0..MOST_SAMPLES).map(|_| [unit(&mut rng), unit(&mut rng)]).collect();
        let mut rng = Rng::new(seed.wrapping_add(1000));
        self.roll_us = (0..MOST_N).map(|_| unit(&mut rng)).collect();
        let mut rng = Rng::new(seed.wrapping_add(2000));
        self.first_us = (0..MOST_N).map(|_| unit(&mut rng)).collect();
        self.tables_for = None;
        self.draws_for = None;
    }

    /// The run of this layer from its start.
    fn restart(&mut self) {
        self.clock = 0.0;
        self.playing = true;
        self.first_t = first_secs(self.n);
    }

    /// Everything drawn where it is going, at once (a new window; the tests).
    fn snap(&mut self) {
        self.die_look.snap(&self.die.map(|v| v as f32));
        self.merge_look.snap(&[self.merge as u8 as f32]);
        if self.tour.is_none() {
            self.alpha_look.snap(&self.alpha.map(|a| a.ln() as f32));
        }
        self.post_look.snap(&self.posterior_goal().map(|v| v as f32));
        self.refresh();
        self.snap_clouds();
    }

    /// The clouds of samples and draws, and the first sample's path, drawn where they are.
    fn snap_clouds(&mut self) {
        self.cloud_look.snap(&self.tables.iter().flat_map(|t| t.map(|v| v as f32)).collect::<Vec<_>>());
        self.draws_look.snap(&self.draws.iter().flat_map(|d| d.x.map(|v| v as f32)).collect::<Vec<_>>());
        self.path_look.snap(&walk(&self.first).iter().flat_map(|&(x, y)| [x as f32, y as f32]).collect::<Vec<_>>());
    }

    /// The run to its end at once, and the tour too (the tests).
    #[cfg(test)]
    fn settle(&mut self) {
        self.clock = 1e4;
        self.playing = false;
        if self.tour.is_some() {
            self.tour = None;
        }
        self.snap();
    }

    /// The settings as a page's address carries them (see `Scene::link`).
    fn state_link(&self) -> String {
        let tab = self.layer.tabs().iter().position(|(t, _)| *t == self.tab()).unwrap_or(0);
        link_of(self.layer, self.die, self.n, self.alpha, self.merge, tab, self.pair, self.one)
    }

    /// The same as the scene opens (the first experiment's).
    fn create_link() -> String {
        let t = &TRIALS[0];
        let tab = t.layer.tabs().iter().position(|(k, _)| *k == t.tab).unwrap_or(0);
        link_of(t.layer, t.die, t.n, t.alpha, t.merge, tab, t.pair, t.one)
    }

    /// The die as drawn (the die itself once the glide has arrived).
    fn die_shown(&self) -> Shares {
        let g = &self.die_look;
        if g.shown.len() != 3 || g.shown == self.die.map(|v| v as f32) {
            return self.die;
        }
        onto_triangle([g.get(0) as f64, g.get(1) as f64, g.get(2) as f64])
    }

    /// The Dirichlet as drawn: the tour's while it plays.
    fn alpha_shown(&self) -> [f64; 3] {
        if let Some(t) = self.tour {
            return [tour_alpha(t); 3];
        }
        let g = &self.alpha_look;
        if g.shown.len() != 3 || g.shown == self.alpha.map(|a| a.ln() as f32) {
            return self.alpha;
        }
        [0, 1, 2].map(|i| (g.get(i) as f64).exp().max(ALPHA_RANGE[0] * 0.999).min(ALPHA_RANGE[1] * 1.001))
    }

    /// How far outcomes 2 and 3 are drawn merged: 0 apart, 1 as one.
    fn merge_shown(&self) -> f64 {
        (self.merge_look.get(0) as f64).clamp(0.0, 1.0)
    }

    /// The tables, draws and densities for what is drawn now (each worked out again only
    /// when what it depends on has changed).
    fn refresh(&mut self) {
        let die = self.die_shown();
        let key = (self.n, bits(die));
        if self.tables_for != Some(key) {
            let n = self.n.min(MOST_N) as u32;
            self.tables = self.us.iter().map(|u| table(n, die, *u)).collect();
            self.tables_for = Some(key);
            // the first sample is rolled one roll at a time, each roll from a number of
            // its own (so that its rolls, too, change little as the die moves), and its
            // table is what they come to
            self.first = self.first_us.iter().take(n as usize).map(|&u| roll_of(die, u) as u8).collect();
            if let Some(t) = self.tables.first_mut() {
                *t = [0, 1, 2].map(|i| self.first.iter().filter(|&&o| o as usize == i).count() as u32);
            }
        }
        let alpha = self.alpha_shown();
        if self.draws_for != Some(bits(alpha)) {
            self.draws = (0..MOST_DRAWS).map(|i| dirichlet_draw(alpha, self.seed, i)).collect();
            self.draws_for = Some(bits(alpha));
        }
        let want = match self.layer {
            Layer::Rolls => None,
            Layer::Dirichlet => Some(alpha),
            Layer::Belief => Some(self.posterior_shown()),
        };
        if let Some(a) = want {
            if self.field.as_ref().is_none_or(|f| f.alpha != a) {
                self.field = Some(Field::of(a, &self.mesh.0, &self.mesh.1));
            }
        }
        if self.layer == Layer::Belief && self.prior_field.as_ref().is_none_or(|f| f.alpha != alpha) {
            self.prior_field = Some(Field::of(alpha, &self.mesh.0, &self.mesh.1));
        }
    }

    // ----- where the runs are ---------------------------------------------------------------

    /// The rolls layer: how many of the first sample's rolls are shown (fractional), and
    /// how many samples have landed (fractional: the newest counts in part).
    fn rolls_progress(&self) -> (f64, f64) {
        let t1 = self.first_t;
        if self.clock < t1 {
            (self.n as f64 * self.clock / t1, 0.0)
        } else {
            (self.n as f64, samples_after(self.clock - t1))
        }
    }

    /// Samples landed, whole.
    fn samples(&self) -> usize {
        (self.rolls_progress().1.floor() as usize).min(self.tables.len())
    }

    /// The Dirichlet's draws landed (fractional), and whole.
    fn draws_progress(&self) -> f64 {
        draws_after(self.clock)
    }

    fn draws_landed(&self) -> usize {
        (self.draws_progress().floor() as usize).min(self.draws.len())
    }

    /// Rolls the belief has seen (fractional), and whole.
    fn rolls_progress_belief(&self) -> f64 {
        rolls_after(self.clock, self.n.min(MOST_N))
    }

    fn rolls_seen(&self) -> usize {
        (self.rolls_progress_belief().floor() as usize).min(self.roll_us.len())
    }

    fn finished(&self) -> bool {
        match self.layer {
            Layer::Rolls => self.rolls_progress().1 >= MOST_SAMPLES as f64,
            Layer::Dirichlet => self.draws_progress() >= MOST_DRAWS as f64,
            Layer::Belief => self.rolls_progress_belief() >= self.n.min(MOST_N) as f64,
        }
    }

    /// The outcome of the belief's roll from the number u, for the die drawn.
    fn roll(&self, u: f64) -> usize {
        roll_of(self.die_shown(), u)
    }

    /// The counts of the first `k` rolls the belief has seen, and with the next counted
    /// in part by `share` (what the picture shows as it comes in).
    fn belief_counts(&self, k: usize, share: f64) -> [f64; 3] {
        let mut c = [0.0; 3];
        for &u in self.roll_us.iter().take(k) {
            c[self.roll(u)] += 1.0;
        }
        if share > 0.0 {
            if let Some(&u) = self.roll_us.get(k) {
                c[self.roll(u)] += share;
            }
        }
        c
    }

    /// The counts the belief has seen, whole.
    fn counts_seen(&self) -> [f64; 3] {
        self.belief_counts(self.rolls_seen(), 0.0)
    }

    /// The posterior after the rolls seen: Dirichlet(α + counts).
    fn posterior(&self) -> [f64; 3] {
        let c = self.counts_seen();
        [0, 1, 2].map(|i| self.alpha[i] + c[i])
    }

    /// The posterior as drawn: gliding to `posterior_goal` (so that a roll whose outcome
    /// changes as the die moves does not make it jump).
    fn posterior_shown(&self) -> [f64; 3] {
        let g = &self.post_look;
        let goal = self.posterior_goal();
        if g.shown.len() != 3 || g.shown == goal.map(|v| v as f32) {
            return goal;
        }
        [0, 1, 2].map(|i| (g.get(i) as f64).max(ALPHA_RANGE[0] * 0.999))
    }

    /// The posterior the picture goes to: the α drawn, and the newest roll counted in part.
    fn posterior_goal(&self) -> [f64; 3] {
        let k = self.rolls_progress_belief();
        let whole = (k.floor() as usize).min(self.roll_us.len());
        let c = self.belief_counts(whole, k - whole as f64);
        let a = self.alpha_shown();
        [0, 1, 2].map(|i| a[i] + c[i])
    }

    /// The exact law of Pearson's sum for the die drawn, n and the merging.
    fn exact(&mut self) -> Option<Exact> {
        let die = self.die_shown();
        let key = (self.n as u32, bits(die), self.merge);
        if self.exact.as_ref().map(|e| e.0) != Some(key) {
            let (q, k) = merged_chances(die, self.merge);
            self.exact = Some((key, exact_pearson(self.n as u32, &q[..k])));
        }
        self.exact.as_ref().and_then(|e| e.1.clone())
    }

    /// The Dirichlet's exact chance of a share below `NEAR`.
    fn near_edge(&mut self) -> f64 {
        let a = self.alpha;
        if self.near.map(|n| n.0) != Some(bits(a)) {
            self.near = Some((bits(a), some_share_below(a, NEAR)));
        }
        self.near.map_or(f64::NAN, |n| n.1)
    }

    /// The samples' Pearson sums, for the outcomes as counted.
    fn sums(&self) -> Vec<f64> {
        let (q, k) = merged_chances(self.die_shown(), self.merge);
        let n = self.n as f64;
        self.tables[..self.samples()].iter().map(|t| pearson(&merged_counts(*t, self.merge)[..k], &q[..k], n)).collect()
    }

    /// Switch to another layer, its run from the start.
    fn switch(&mut self, layer: Layer) {
        if layer != self.layer {
            self.layer = layer;
            self.tour = None;
            self.restart();
            self.field = None;
            self.refresh();
            self.snap_clouds();
        }
    }

    /// The Dirichlet's mean dragged to `m`, its total kept (each α kept in its range).
    fn set_mean(&mut self, m: Shares) {
        let total: f64 = self.alpha.iter().sum();
        let m = onto_triangle(m);
        self.alpha = m.map(|v| (v * total).max(ALPHA_RANGE[0]).min(ALPHA_RANGE[1]));
        self.alpha_look.snap(&self.alpha.map(|a| a.ln() as f32));
        self.tour = None;
    }
}

// ----- where everything goes ----------------------------------------------------------------

/// Kinds of line of this scene's own, whose numbers of points change (see `plot::apart`).
const PATH: u8 = OWN;
const CURVE: u8 = OWN + 1;
const CONTOUR: u8 = OWN + 2;
const PRIOR_CONTOUR: u8 = OWN + 3;
const LEADERS: u8 = OWN + 4;
const SIDE: u8 = OWN + 5;
/// Batches of dots: the cloud, the second chart's, a count's chances, and the marks.
const CLOUD: u8 = 0;
const SCATTER: u8 = 1;
const CHANCES: u8 = 2;
const SPOTS: u8 = 3;

/// Where everything goes on a canvas (logical pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layout {
    view: Vec2,
    narrow: bool,
    /// Text sizes: words, small print.
    text: f32,
    small: f32,
    /// The line saying where the run is, and the buttons beside it.
    head: Vec2,
    buttons: [Rect; 2],
    /// The triangle's bounding box (as wide as its side, as tall as its height).
    tri: Rect,
    /// The sentence under the triangle (empty on a phone).
    note: Rect,
    /// The first chart (counts, chances or α), and the lines of words under it; the row
    /// of the second chart's choices, the second chart, and the lines under it.
    a: Rect,
    a_note: Rect,
    tabs: Rect,
    b: Rect,
    b_note: Rect,
    /// The room a chart takes beyond its rectangle: at its left (the tick numbers) and
    /// above it (its title and the y axis's name).
    left: f32,
    above: f32,
    /// Too small for the charts: the triangle alone.
    compact: bool,
}

impl Layout {
    fn of(view: Vec2, inset: f32) -> Layout {
        let view = view.max(Vec2::splat(1.0));
        let narrow = view.x < 640.0;
        let (text, small) = if narrow { (11.5, 10.5) } else { (13.0, 12.0) };
        let side = if narrow { 8.0 } else { 20.0 };
        let top = inset.max(0.0) + if narrow { 6.0 } else { 12.0 };
        let bh = if narrow { 22.0 } else { 24.0 };
        let bw = if narrow { 78.0 } else { 92.0 };
        // (room round the triangle for the corners' names)
        let corner = if narrow { 20.0 } else { 26.0 };
        let head = Vec2::new(side, top + 4.0);
        let line = small + 5.0;
        let none = (Vec2::ZERO, Vec2::ZERO);
        let h = H as f32;
        let right_buttons = |x1: f32| [(Vec2::new(x1 - 2.0 * bw - 6.0, top), Vec2::new(x1 - bw - 6.0, top + bh)), (Vec2::new(x1 - bw, top), Vec2::new(x1, top + bh))];
        // a triangle of side s, centred across from x0 to x1, its top corner's name under y
        let tri_at = |x0: f32, x1: f32, y: f32, s: f32| {
            let s = s.max(10.0);
            let left = x0 + ((x1 - x0) - s) * 0.5;
            (Vec2::new(left, y + corner), Vec2::new(left + s, y + corner + s * h))
        };
        let (left, above, axis) = if narrow { (30.0, 38.0, 28.0) } else { (44.0, 44.0, 34.0) };
        let notes = 2.0 * line + 4.0;
        // (the lines a chart's words take at a width: about a thousand pixels of words)
        let notes_for = |width: f32| (1000.0 / width.max(1.0)).ceil().clamp(2.0, 4.0) * line + 4.0;
        let compact = view.x < 300.0 || view.y < 420.0;
        let mut lay = Layout { view, narrow, text, small, head, buttons: right_buttons(view.x - side), tri: none, note: none, a: none, a_note: none, tabs: none, b: none, b_note: none, left, above, compact };
        let y0 = top + bh + if narrow { 4.0 } else { 10.0 };
        if compact {
            let s = (view.x - 2.0 * side - 2.0 * corner).min((view.y - y0 - 2.0 * corner - 4.0) / h);
            lay.tri = tri_at(side, view.x - side, y0, s);
            return lay;
        }
        // (a chart's words under it start where its tick numbers do, below its axis)
        let under = |r: Rect, gap: f32, notes: f32| (Vec2::new(r.0.x - left, r.1.y + gap), Vec2::new(r.1.x, r.1.y + gap + notes));
        if !narrow && view.x >= 1.35 * view.y {
            // side by side: the triangle at the left, the two charts in a column at the right
            let split = (view.x * 0.52).round();
            lay.buttons = right_buttons(split);
            let note_h = 3.0 * line;
            let s = (split - side - 2.0 * corner - 10.0).min((view.y - y0 - 2.0 * corner - note_h - 16.0) / h);
            lay.tri = tri_at(side, split, y0, s);
            lay.note = (Vec2::new(side + 10.0, lay.tri.1.y + corner + 2.0), Vec2::new(split - 10.0, lay.tri.1.y + corner + 2.0 + note_h));
            let (x0, x1) = (split + 40.0 + left, view.x - side - 10.0);
            let notes = notes_for(x1 - x0 + left);
            let usable = view.y - top - 2.0 * (above + notes) - (axis - 8.0) - axis - bh - 26.0;
            let ha = (usable * 0.45).max(40.0);
            lay.a = (Vec2::new(x0, top + above), Vec2::new(x1, top + above + ha));
            lay.a_note = under(lay.a, axis - 10.0, notes);
            lay.tabs = (Vec2::new(x0 - left, lay.a_note.1.y + 10.0), Vec2::new(x1, lay.a_note.1.y + 10.0 + bh));
            lay.b = (Vec2::new(x0, lay.tabs.1.y + above), Vec2::new(x1, (view.y - 8.0 - notes - axis).max(lay.tabs.1.y + above + 30.0)));
            lay.b_note = under(lay.b, axis, notes);
            return lay;
        }
        if !narrow {
            // the triangle at the top left, the first chart beside it, the second along
            // the bottom
            let split = (view.x * 0.56).round();
            let note_h = 2.0 * line;
            let bottom = (view.y * 0.36).max(bh + above + 110.0 + axis + notes);
            let s = (split - side - 2.0 * corner - 10.0).min((view.y - bottom - y0 - 2.0 * corner - note_h - 10.0) / h);
            lay.tri = tri_at(side, split, y0, s);
            lay.note = (Vec2::new(side + 10.0, lay.tri.1.y + corner + 2.0), Vec2::new(split - 10.0, lay.tri.1.y + corner + 2.0 + note_h));
            let (x0, x1) = (split + 20.0 + left, view.x - side - 10.0);
            let a_notes = notes_for(x1 - x0 + left);
            lay.a = (Vec2::new(x0, y0 + above), Vec2::new(x1, (lay.note.1.y - a_notes - (axis - 10.0)).max(y0 + above + 40.0)));
            lay.a_note = under(lay.a, axis - 10.0, a_notes);
            let tabs_y = lay.a_note.1.y.max(lay.note.1.y) + 10.0;
            lay.tabs = (Vec2::new(side + 10.0, tabs_y), Vec2::new(view.x - side - 10.0, tabs_y + bh));
            lay.b = (Vec2::new(side + 10.0 + left, lay.tabs.1.y + above), Vec2::new(view.x - side - 10.0, (view.y - 8.0 - notes - axis).max(lay.tabs.1.y + above + 30.0)));
            lay.b_note = under(lay.b, axis, notes);
            return lay;
        }
        // a phone: one under another, the triangle first
        let charts = 2.0 * (above + 90.0 + axis + notes) + bh + 8.0;
        let s = (view.x - 2.0 * side - 2.0 * corner).min((view.y - y0 - 2.0 * corner - charts) / h);
        lay.tri = tri_at(side, view.x - side, y0, s);
        let rest = lay.tri.1.y + corner + 2.0;
        // (the second chart's words get a third line, and its axis's name more room)
        let ch = ((view.y - rest - 2.0 * (above + notes) - line - (axis - 8.0) - (axis + 4.0) - bh - 10.0) * 0.5).max(30.0);
        lay.a = (Vec2::new(side + left, rest + above), Vec2::new(view.x - side - 4.0, rest + above + ch));
        lay.a_note = under(lay.a, axis - 8.0, notes);
        lay.tabs = (Vec2::new(side, lay.a_note.1.y + 4.0), Vec2::new(view.x - side, lay.a_note.1.y + 4.0 + bh));
        lay.b = (Vec2::new(side + left, lay.tabs.1.y + above), Vec2::new(view.x - side - 4.0, lay.tabs.1.y + above + ch));
        let note = under(lay.b, axis + 4.0, notes);
        lay.b_note = (note.0, note.1 + Vec2::new(0.0, line));
        lay
    }
}

// ----- drawing helpers --------------------------------------------------------------------------

/// How opaque the shading is where a Dirichlet is `ln_rel` (see `ln_rel`): on a scale of
/// logarithms from a tenth of the flat density (nothing) to thirty times it (full).
fn shade_alpha(ln_rel: f64) -> f32 {
    if ln_rel.is_nan() {
        return 0.0;
    }
    let s = ((ln_rel / std::f64::consts::LN_10 + 1.0) / (30f64.log10() + 1.0)).clamp(0.0, 1.0);
    (0.7 * s.powf(1.6)) as f32
}

/// The shares with xᵢ = t, xⱼ = 1 − t and the third 0: a point of an edge.
fn edge_point(i: usize, t: f64, j: usize) -> Shares {
    let mut x = [0.0; 3];
    x[i] = t;
    x[j] = 1.0 - t;
    x
}

/// The two outcomes other than i.
fn others(i: usize) -> (usize, usize) {
    match i {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    }
}

/// The foot of the line from x straight down onto the side facing corner i.
fn foot(x: Shares, i: usize) -> Shares {
    let (j, k) = others(i);
    let mut y = x;
    // (along the side's normal: the other two shares take xᵢ between them, half each)
    y[j] += 0.5 * x[i];
    y[k] += 0.5 * x[i];
    y[i] = 0.0;
    y
}

/// A small number in a sentence, to two decimals.
fn two(v: f64) -> String {
    num(v, 2)
}

/// Three numbers as a list in brackets, to `d` decimals.
fn triple(x: &[f64], d: usize) -> String {
    format!("({})", x.iter().map(|v| num(*v, d)).collect::<Vec<_>>().join(", "))
}

/// A Dirichlet's α as its name has it: whole numbers whole, others to two places.
fn alpha_name(a: &[f64]) -> String {
    let one = |v: f64| if (v - v.round()).abs() < 1e-9 { num(v, 0) } else { num_short(v, 3) };
    format!(r"\mathrm{{Dir}}({})", a.iter().map(|v| one(*v)).collect::<Vec<_>>().join(", "))
}

/// The name of outcome i as counted (with 2 and 3 merged, 1 is "2 or 3").
fn outcome_name(i: usize, merged: bool) -> &'static str {
    match (i, merged) {
        (0, _) => "1",
        (1, true) => "2 or 3",
        (1, false) => "2",
        _ => "3",
    }
}

/// The chance of outcome i as counted, as markup.
fn p_name(i: usize, merged: bool) -> &'static str {
    match (i, merged) {
        (0, _) => "p_1",
        (1, true) => "(p_2 + p_3)",
        (1, false) => "p_2",
        _ => "p_3",
    }
}

/// A chart's title over it: the long form where it fits, else the short.
fn heading(f: &mut Frame, p: &Plot, long: &str, short: &str, size: f32) {
    let room = p.width() + 30.0;
    p.title(f, if f.text_size(long, size).x <= room { long } else { short }, size);
}

/// A small, fixed offset for sample i in a scatter of counts, so that samples with the
/// same counts show as a little heap instead of one dot.
fn jitter(i: usize) -> (f64, f64) {
    let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let a = ((h >> 11) & 0xFFFF) as f64 / 65535.0 - 0.5;
    let b = ((h >> 33) & 0xFFFF) as f64 / 65535.0 - 0.5;
    (0.55 * a, 0.55 * b)
}

/// The count of each outcome among the first `k` of a sample's rolls in their order, the
/// next counted in part by `share`.
fn counts_after(order: &[u8], k: f64) -> [f64; 3] {
    let whole = (k.max(0.0).floor() as usize).min(order.len());
    let mut c = [0.0; 3];
    for &o in &order[..whole] {
        c[o as usize] += 1.0;
    }
    if let Some(&o) = order.get(whole) {
        c[o as usize] += k - whole as f64;
    }
    c
}

/// The shares after each roll of a sample, in the triangle's plane: the first at a
/// corner, then wandering towards the die.
fn walk(order: &[u8]) -> Vec<(f64, f64)> {
    let mut c = [0.0; 3];
    order
        .iter()
        .enumerate()
        .map(|(k, &o)| {
            c[o as usize] += 1.0;
            let n = (k + 1) as f64;
            place(c.map(|v| v / n))
        })
        .collect()
}

impl Scene for Multi {
    fn view(&self) -> View {
        View::Flat { center: Vec2::ZERO, half_height: 1.0 }
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid = false;
        s.bloom = s.bloom.min(0.2);
    }

    fn animated(&self) -> bool {
        (self.playing && !self.finished()) || self.tour.is_some() || self.moving || self.held.is_some()
    }

    fn pointer_hint(&self) -> Option<&'static str> {
        Some("dots in the triangle: drag (green the die, or the Dirichlet's mean; purple the prior's mean)    buttons over the picture: click")
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        self.panel(ui);
    }

    fn link(&self) -> Option<String> {
        let state = self.state_link();
        (state != Multi::create_link()).then_some(state)
    }

    fn open_link(&mut self, state: &str) {
        for (name, value) in state.split('&').filter_map(|part| part.split_once('=')) {
            let numbers: Option<Vec<f64>> = value.split(',').map(|v| v.trim().parse::<f64>().ok().filter(|x| x.is_finite())).collect();
            let numbers = numbers.unwrap_or_default();
            let whole = value.parse::<usize>().ok();
            match (name, numbers.len(), whole) {
                ("l", _, Some(k)) if k < 3 => self.switch([Layer::Rolls, Layer::Dirichlet, Layer::Belief][k]),
                ("p", 3, _) if numbers.iter().all(|v| *v >= 0.0) => self.die = onto_triangle([numbers[0], numbers[1], numbers[2]]),
                ("n", _, Some(n)) => self.n = n.clamp(1, MOST_N),
                ("a", 3, _) => self.alpha = [0, 1, 2].map(|i| numbers[i].clamp(ALPHA_RANGE[0], ALPHA_RANGE[1])),
                ("m", _, Some(m)) => self.merge = m == 1,
                ("t", _, Some(t)) => {
                    if let Some((tab, _)) = self.layer.tabs().get(t) {
                        self.tabs[self.layer.index()] = *tab;
                    }
                }
                ("c", _, Some(c)) if c < 3 => self.pair = c,
                ("o", _, Some(o)) if o < 3 => self.one = o,
                _ => {}
            }
        }
        self.tour = None;
        self.restart();
        self.snap();
    }

    fn frame(&mut self, f: &mut Frame) {
        let lay = Layout::of(f.view_size(), f.top_inset);
        // (a canvas squeezed to a sliver is one the controls have opened over, on a phone)
        let tiny = lay.view.x < 160.0 || lay.view.y < 160.0;
        if !tiny {
            plot::hold(f, &[AXES, CURVES, MARKS, plot::BUTTONS, PATH, CURVE, CONTOUR, PRIOR_CONTOUR, LEADERS, SIDE], &[MARKS], &[CLOUD, SCATTER, CHANCES, SPOTS]);
            self.buttons(f, &lay);
        }
        let dt = f.dt.max(0.0) as f64;
        if self.playing && !self.finished() {
            self.clock += dt;
        }
        if self.finished() {
            self.playing = false;
        }
        if let Some(t) = self.tour {
            let t = t + dt;
            if t >= tour_end() {
                self.tour = None;
                self.alpha_look.snap(&self.alpha.map(|a| a.ln() as f32));
            } else {
                self.tour = Some(t);
            }
        }
        let snap = self.canvas != Some(lay.view);
        if snap && !tiny {
            self.canvas = Some(lay.view);
        }
        let rdt = if snap { 1e6 } else { f.real_dt };
        let mut moving = self.die_look.follow(&self.die.map(|v| v as f32), rdt, false);
        moving |= self.merge_look.follow(&[self.merge as u8 as f32], rdt, false);
        if self.tour.is_none() {
            moving |= self.alpha_look.follow(&self.alpha.map(|a| a.ln() as f32), rdt, false);
        }
        if !tiny {
            self.handles(f, &lay);
        } else {
            self.held = None;
        }
        moving |= self.post_look.follow(&self.posterior_goal().map(|v| v as f32), rdt, false);
        self.refresh();
        // (only the layer shown glides: the others are put in place as it is switched to)
        if self.layer == Layer::Rolls {
            let cloud: Vec<f32> = self.tables.iter().flat_map(|t| t.map(|v| v as f32)).collect();
            moving |= self.cloud_look.follow(&cloud, rdt, false);
            let path: Vec<f32> = walk(&self.first).iter().flat_map(|&(x, y)| [x as f32, y as f32]).collect();
            moving |= self.path_look.follow(&path, rdt, false);
        } else if self.layer == Layer::Dirichlet {
            let draws: Vec<f32> = self.draws.iter().flat_map(|d| d.x.map(|v| v as f32)).collect();
            moving |= self.draws_look.follow(&draws, rdt, false);
        }
        moving |= self.follow_spots(rdt);
        match self.field.as_ref().map(|f| &f.line[..]) {
            Some([piece]) if self.layer != Layer::Rolls => {
                let to: Vec<f32> = resample(piece, LINE_POINTS).iter().flat_map(|&(x, y)| [x as f32, y as f32]).collect();
                moving |= self.line_look.follow(&to, rdt, false);
            }
            _ => self.line_look.snap(&[]),
        }
        if tiny {
            self.moving = moving;
            return;
        }
        let p = tri_plot(lay.tri);
        moving |= self.draw_triangle(f, &lay, &p);
        self.draw_head(f, &lay);
        if !lay.compact {
            moving |= self.draw_first(f, &lay, rdt);
            moving |= self.draw_second(f, &lay, rdt);
        }
        self.moving = moving;
    }
}

impl Multi {
    // ----- the buttons and handles over the picture --------------------------------------------

    fn buttons(&mut self, f: &mut Frame, lay: &Layout) {
        let run = if self.playing && !self.finished() {
            "❚❚ pause"
        } else if self.finished() {
            "▶ again"
        } else {
            "▶ run"
        };
        let new = match self.layer {
            Layer::Rolls | Layer::Belief => "new rolls",
            Layer::Dirichlet => "new draws",
        };
        if button(f, lay.buttons[0], run, lay.small, false) {
            if self.playing && !self.finished() {
                self.playing = false;
            } else if self.finished() {
                self.restart();
            } else {
                self.playing = true;
            }
        }
        if !lay.compact && button(f, lay.buttons[1], new, lay.small, false) {
            let seed = self.seed.wrapping_add(1);
            self.reseed(seed);
            self.restart();
            if self.layer == Layer::Dirichlet {
                // (new dice for the same Dirichlet: they rain in again)
                self.tour = None;
            }
        }
        if lay.compact {
            return;
        }
        let tabs = self.layer.tabs();
        if tabs.len() > 1 {
            let words: Vec<&str> = tabs.iter().map(|t| t.1).collect();
            let gap = 6.0;
            let rects = plot::button_row(f, &words, lay.tabs.0.x, lay.tabs.0.y, lay.tabs.1.y - lay.tabs.0.y, lay.small, gap);
            for (r, (tab, word)) in rects.iter().zip(tabs) {
                // (a row too wide for its place is squeezed rather than cut off)
                let squeeze = ((lay.tabs.1.x - lay.tabs.0.x) / (rects.last().map_or(1.0, |l| l.1.x) - lay.tabs.0.x).max(1.0)).min(1.0);
                let r = (Vec2::new(lay.tabs.0.x + (r.0.x - lay.tabs.0.x) * squeeze, r.0.y), Vec2::new(lay.tabs.0.x + (r.1.x - lay.tabs.0.x) * squeeze, r.1.y));
                if button(f, r, word, lay.small, self.tab() == *tab) {
                    self.tabs[self.layer.index()] = *tab;
                }
            }
        }
    }

    /// The second chart's choice in this layer (the layer's first, if it has no other).
    fn tab(&self) -> Tab {
        let t = self.tabs[self.layer.index()];
        if self.layer.tabs().iter().any(|(k, _)| *k == t) {
            t
        } else {
            self.layer.tabs()[0].0
        }
    }

    /// The dots that can be dragged in the triangle: the die (green) where there are
    /// rolls, the Dirichlet's mean (green) or the prior's (purple).
    fn handles(&mut self, f: &mut Frame, lay: &Layout) {
        let p = tri_plot(lay.tri);
        if p.tiny() {
            self.held = None;
            return;
        }
        let mut held = None;
        let to_shares = |q: Vec2| onto_triangle(shares_at(p.x_at(q.x), p.y_at(q.y)));
        if self.layer != Layer::Dirichlet {
            if let Some(q) = plot::screen_handle(f, 1, at(&p, self.die_shown()), TRUTH) {
                self.die = to_shares(q);
                self.die_look.snap(&self.die.map(|v| v as f32));
                held = Some(1);
            }
        }
        if self.layer != Layer::Rolls {
            let total: f64 = self.alpha.iter().sum();
            let mean = self.alpha.map(|a| a / total);
            let color = if self.layer == Layer::Belief { ASSUMED } else { TRUTH };
            if let Some(q) = plot::screen_handle(f, 2, at(&p, mean), color) {
                self.set_mean(to_shares(q));
                held = Some(2);
            }
        }
        if f.handles.dragging() && held.is_none() {
            held = self.held;
        }
        if !f.handles.dragging() {
            held = None;
        }
        self.held = held;
    }

    // ----- the line at the top ------------------------------------------------------------------

    fn draw_head(&self, f: &mut Frame, lay: &Layout) {
        let words = match self.layer {
            Layer::Rolls => {
                let (rolled, _) = self.rolls_progress();
                let s = self.samples();
                if s == 0 {
                    format!("the first sample: {} of {} rolls", num_count(rolled.floor() as usize), num_count(self.n))
                } else {
                    format!("{} samples of {} rolls", num_count(s), num_count(self.n))
                }
            }
            Layer::Dirichlet => format!("{} dice drawn from ${}$", num_count(self.draws_landed()), alpha_name(&self.alpha_shown())),
            Layer::Belief => format!("{} of {} rolls seen", num_count(self.rolls_seen()), num_count(self.n.min(MOST_N))),
        };
        f.text_px(lay.head, words, lay.text, pal::TEXT, Align2::LEFT_TOP);
    }

    // ----- the triangle ------------------------------------------------------------------------

    /// The triangle and what the layer puts in it. Says whether a label is still gliding.
    fn draw_triangle(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) -> bool {
        if p.tiny() {
            return false;
        }
        let (min, max) = lay.tri;
        let pad = if lay.narrow { 20.0 } else { 26.0 };
        hud_panel(f, min - Vec2::new(pad, pad), max + Vec2::new(pad, pad));
        // the density, shaded
        match self.layer {
            Layer::Rolls => {}
            Layer::Dirichlet => self.shade(f, p, TRUTH),
            Layer::Belief => self.shade(f, p, ESTIMATE),
        }
        // the edges and the lines of equal shares, a tenth apart
        let corners = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|x| at(p, x));
        plot::path_of(f, AXES, &[corners[0], corners[1], corners[2], corners[0]], 1.3, pal::DIM.a(0.75));
        for i in 0..3 {
            let (j, k) = others(i);
            for t in 1..10 {
                let t = t as f64 / 10.0;
                let strength = if t == 0.5 { 0.22 } else { 0.1 };
                plot::line_of(f, AXES, at(p, edge_point(i, t, j)), at(p, edge_point(i, t, k)), 1.0, pal::DIM.a(strength));
            }
        }
        // the corners' names
        let big = lay.text + 3.0;
        f.text_px(corners[0] + Vec2::new(0.0, -6.0), "1", big, pal::TEXT, Align2::CENTER_BOTTOM);
        f.text_px(corners[1] + Vec2::new(-6.0, 4.0), "2", big, pal::TEXT, Align2::RIGHT_TOP);
        f.text_px(corners[2] + Vec2::new(6.0, 4.0), "3", big, pal::TEXT, Align2::LEFT_TOP);
        if !lay.narrow {
            f.text_px(corners[0] + Vec2::new(-14.0, -8.0), "outcome 1 every time", lay.small, pal::DIM, Align2::RIGHT_BOTTOM);
        }
        let mut labels = Vec::new();
        match self.layer {
            Layer::Rolls => self.triangle_rolls(f, lay, p, &mut labels),
            Layer::Dirichlet => self.triangle_dirichlet(f, lay, p, &mut labels),
            Layer::Belief => self.triangle_belief(f, lay, p),
        }
        // the sentence under it
        if lay.note.1.y - lay.note.0.y > 4.0 {
            let words = match self.layer {
                Layer::Rolls => r"A point's chance $p_i$ is its height above the side facing corner $i$, as a share of the full height (the dashed drops). Other distances in the triangle are not chances.",
                Layer::Dirichlet => r"Each dot is a die drawn from the Dirichlet, its density shaded (the key is at the top). Drag its mean; $\alpha_0 = \sum_i \alpha_i$ says how tightly the dice keep to it.",
                Layer::Belief => r"Purple: the prior's 90 % line. Yellow: the posterior, shaded, with its 90 % line; its mean lies on the dashed line from the prior's mean to the shares seen.",
            };
            wrapped_px(f, lay.note.0, lay.note.1.x - lay.note.0.x, words, lay.small, pal::DIM);
        }
        let within = (min - Vec2::new(pad - 2.0, pad - 2.0), max + Vec2::new(pad - 2.0, pad - 2.0));
        self.labels[0].place(f, within, lay.small, LEADERS, labels)
    }

    /// The Dirichlet's density over the mesh, shaded in `color`, and its 90 % line; in
    /// the belief's layer the prior's line too, in purple.
    fn shade(&self, f: &mut Frame, p: &Plot, color: Color) {
        let Some(field) = &self.field else { return };
        let pts: Vec<Vec3> = self.mesh.0.iter().map(|x| f.hud_at(1, at(p, *x))).collect();
        let cols: Vec<Color> = field.ln_rel.iter().map(|v| color.a(shade_alpha(*v))).collect();
        for cell in &self.mesh.1 {
            for &i in cell {
                if let (Some(q), Some(c)) = (pts.get(i), cols.get(i)) {
                    f.dl.tris_alpha.vert(*q, *c, [0; 4]);
                }
            }
        }
        // (each line with the same number of points in every frame, its pieces apart)
        let joined = |line: &[Vec<(f64, f64)>]| -> Vec<(f64, f64)> {
            let mut out = Vec::new();
            for piece in line {
                if !out.is_empty() {
                    out.push((f64::NAN, f64::NAN));
                }
                out.extend_from_slice(piece);
            }
            if out.is_empty() {
                out = vec![(0.5, H / 3.0); 2];
            }
            out
        };
        // (a line that is not there is not drawn: where it comes, its batch gains its
        // points, which `eidos motion` counts as a new line rather than a jump)
        if field.line.len() == 1 && self.line_look.shown.len() == 2 * LINE_POINTS {
            // (one piece, as drawn: gliding to the line, so that it moves evenly as the
            // density changes from frame to frame)
            let g = &self.line_look.shown;
            p.path_even(f, CONTOUR, (0..LINE_POINTS).map(|i| (g[2 * i] as f64, g[2 * i + 1] as f64)), 400, 1.6, color.a(0.95));
        } else if !field.line.is_empty() {
            p.path_even(f, CONTOUR, joined(&field.line), 400, 1.6, color.a(0.95));
        }
        if let Some(prior) = self.prior_field.as_ref().filter(|p| self.layer == Layer::Belief && !p.line.is_empty()) {
            p.path_even(f, PRIOR_CONTOUR, joined(&prior.line), 400, 1.6, ASSUMED.a(0.95));
        }
    }

    /// The highest point of a field's line, to name it by.
    fn line_top(field: &Field) -> Option<(f64, f64)> {
        field.line.iter().flat_map(|s| s.iter().copied()).max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// The samples' shares as drawn (gliding to their tables), in the triangle's plane,
    /// slid towards the middle line as far as outcomes 2 and 3 are merged.
    fn cloud_places(&self) -> Vec<(f64, f64)> {
        let m = self.merge_shown();
        let g = &self.cloud_look.shown;
        (0..g.len() / 3)
            .map(|i| {
                let c = [g[3 * i] as f64, g[3 * i + 1] as f64, g[3 * i + 2] as f64];
                let total: f64 = c.iter().sum();
                let (x, y) = place(c.map(|v| v / total.max(1e-9)));
                (x + (0.5 - x) * m, y)
            })
            .collect()
    }

    /// Where the picture's single dots are going, in the triangle's plane (None where one
    /// is not shown): the first sample's shares as its rolls come, or the newest sample
    /// while they come slowly enough to follow; the Dirichlet's newest draw, likewise; the
    /// shares the belief has seen; and its posterior's mean.
    fn spot_goals(&self) -> [Option<(f64, f64)>; 4] {
        let mut out = [None; 4];
        let m = self.merge_shown();
        let slide = |(x, y): (f64, f64)| (x + (0.5 - x) * m, y);
        match self.layer {
            Layer::Rolls => {
                let (rolled, landed) = self.rolls_progress();
                let shown = self.samples();
                let at = |i: usize| self.tables.get(i).map(|t| slide(place(t.map(|v| v as f64 / (self.n as f64).max(1.0)))));
                out[0] = if rolled >= 1.0 && landed <= 0.0 {
                    let c = counts_after(&self.first, rolled);
                    let total: f64 = c.iter().sum();
                    Some(slide(place(c.map(|v| v / total.max(1e-9)))))
                } else if shown > 0 && shown < 12 && m == 0.0 {
                    // on its way from the newest sample to the one landing, arriving as it
                    // lands (so that it never stops between them)
                    let share = (landed - shown as f64).clamp(0.0, 1.0);
                    match (at(shown - 1), at(shown)) {
                        (Some(a), Some(b)) => Some((a.0 + (b.0 - a.0) * share, a.1 + (b.1 - a.1) * share)),
                        (a, _) => a,
                    }
                } else {
                    None
                };
            }
            Layer::Dirichlet => {
                let shown = self.draws_landed();
                let share = (self.draws_progress() - shown as f64).clamp(0.0, 1.0);
                let at = |i: usize| self.draws.get(i).map(|d| place(d.x));
                out[1] = if shown > 0 && shown < 4 && self.tour.is_none() {
                    match (at(shown - 1), at(shown)) {
                        (Some(a), Some(b)) => Some((a.0 + (b.0 - a.0) * share, a.1 + (b.1 - a.1) * share)),
                        (a, _) => a,
                    }
                } else {
                    None
                };
            }
            Layer::Belief => {
                let alpha = self.alpha_shown();
                let post = self.posterior_shown();
                let k = self.rolls_progress_belief();
                out[2] = (k > 1e-9).then(|| place([0, 1, 2].map(|i| (post[i] - alpha[i]) / k)));
                let p0: f64 = post.iter().sum();
                out[3] = Some(place(post.map(|a| a / p0)));
            }
        }
        out
    }

    /// The single dots glide to where they are going; one not shown stays where it was.
    fn follow_spots(&mut self, dt: f32) -> bool {
        let goals = self.spot_goals();
        let mut to = [0.0f32; 8];
        // (the shares seen wait at the prior's mean, where the dashed line starts)
        let alpha = self.alpha_shown();
        let a0: f64 = alpha.iter().sum();
        let prior_mean = place(alpha.map(|a| a / a0));
        for (i, g) in goals.iter().enumerate() {
            let (x, y) = match g {
                Some(q) => *q,
                None if i == 2 => prior_mean,
                None if self.spots.shown.len() == 8 => (self.spots.get(2 * i) as f64, self.spots.get(2 * i + 1) as f64),
                None => (0.5, H / 3.0),
            };
            to[2 * i] = x as f32;
            to[2 * i + 1] = y as f32;
        }
        self.spot_seen = goals.map(|g| g.is_some());
        self.spots.follow(&to, dt, false)
    }

    /// Single dot i as drawn, on the screen.
    fn spot(&self, p: &Plot, i: usize) -> Vec2 {
        p.at(self.spots.get(2 * i) as f64, self.spots.get(2 * i + 1) as f64)
    }

    fn triangle_rolls(&mut self, f: &mut Frame, lay: &Layout, p: &Plot, labels: &mut Vec<Label>) {
        let die = self.die_shown();
        let m = self.merge_shown();
        let n = self.n as f64;
        let dot = if lay.narrow { 3.4 } else { 4.2 };
        // where a point goes as outcomes 2 and 3 merge: along its level of outcome 1 to
        // the line down the middle
        let slide = |(x, y): (f64, f64)| (x + (0.5 - x) * m, y);
        // the curve where Pearson's sum is the curve's 95 % point: an ellipse, or with
        // two outcomes an interval of the middle line
        let (q, k) = merged_chances(die, self.merge);
        let df = degrees(&q, k);
        // (the 95 % point for the outcomes that can come up, apart and merged)
        let (apart, merged) = (degrees(&die, 3), degrees(&merged_chances(die, true).0, 2));
        let c = chi_crit(apart.max(1)) + (chi_crit(merged.max(1)) - chi_crit(apart.max(1))) * m;
        let curve: Vec<(f64, f64)> = pearson_curve(die, n, c, 160).into_iter().map(slide).collect();
        p.path_even(f, CURVE, curve, 240, 1.6, TRUTH.a(if df == 0 { 0.0 } else { 0.85 }));
        // the middle line, where the merged samples are
        let foot1 = at(p, foot([1.0, 0.0, 0.0], 0));
        plot::line_of(f, MARKS, at(p, [1.0, 0.0, 0.0]), foot1, 1.0, pal::DIM.a(0.5 * m as f32));
        // the cloud: each sample's shares, pink where its sum is beyond the 95 % point
        let crit = chi_crit(df.max(1));
        let shown = self.samples();
        let places = self.cloud_places();
        let pts: Vec<(Vec3, Color)> = self.tables[..shown]
            .iter()
            .zip(&places)
            .map(|(t, &(a, b))| {
                let out = df > 0 && pearson(&merged_counts(*t, self.merge)[..k], &q[..k], n) > crit + 1e-9;
                (f.hud(p.at(a, b)), if out { ALARM } else { DATA }.a(0.45))
            })
            .collect();
        let batch = plot::dot_batch(f, CLOUD);
        for (q, c) in pts {
            batch.push(q, dot, c);
        }
        // the first sample's rolls, the shares after each, and where they have got to
        let (rolled, landed) = self.rolls_progress();
        let g = &self.path_look.shown;
        let path: Vec<(f64, f64)> = (0..g.len() / 2).map(|i| (g[2 * i] as f64, g[2 * i + 1] as f64)).collect();
        let fade = if landed <= 0.0 { 1.0 } else { (1.0 - (self.clock - self.first_t) / 1.5).clamp(0.0, 1.0) } as f32;
        p.reveal(f, PATH, &path.iter().map(|&q| slide(q)).collect::<Vec<_>>(), rolled - 1.0, false, 300, 1.6, DATA.a(0.9 * fade));
        let hud = f.hud(self.spot(p, 0));
        plot::dot_batch(f, SPOTS).push(hud, dot + 4.0, if self.spot_seen[0] { pal::WHITE.a(0.9) } else { Color::CLEAR });
        // the die, and its chances as drops onto the sides
        let die_at = at(p, die);
        for i in 0..3 {
            let to = at(p, foot(die, i));
            plot::dashed_of(f, MARKS, die_at, to, 1.0, TRUTH.a(0.55 * (1.0 - m as f32)));
            let mid = (die_at + to) * 0.5;
            let side = (to - die_at).perp().normalize_or_zero() * 6.0;
            if m < 0.5 {
                labels.push(
                    Label::new(mid + side, Align2::LEFT_CENTER, format!("$p_{} = {}$", i + 1, two(die[i])), TRUTH).or(mid - side, Align2::RIGHT_CENTER).key(("drop", i)),
                );
            }
        }
        if m >= 0.5 {
            labels.push(Label::new(die_at + Vec2::new(10.0, 0.0), Align2::LEFT_CENTER, format!("$p_1 = {}$", two(die[0])), TRUTH).key(("drop", 0usize)).leader(die_at));
        }
        if df > 0 {
            let top = pearson_curve(die, n, c, 64).into_iter().map(slide).max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((a, b)) = top {
                let q = p.at(a, b);
                labels.push(
                    Label::new(q + Vec2::new(8.0, -4.0), Align2::LEFT_BOTTOM, format!("Pearson's sum ${}$", num(crit, 2)), TRUTH).or(q + Vec2::new(-8.0, -4.0), Align2::RIGHT_BOTTOM).key("curve"),
                );
            }
        }
        if m > 0.5 {
            labels.push(Label::new(foot1 + Vec2::new(8.0, -8.0), Align2::LEFT_BOTTOM, "outcome 1, or not", pal::DIM).key("middle"));
        }
    }

    fn triangle_dirichlet(&mut self, f: &mut Frame, lay: &Layout, p: &Plot, labels: &mut Vec<Label>) {
        let dot = if lay.narrow { 3.2 } else { 4.0 };
        let shown = self.draws_landed();
        let g = &self.draws_look.shown;
        let pts: Vec<Vec3> = (0..shown.min(g.len() / 3)).map(|i| f.hud(at(p, [g[3 * i] as f64, g[3 * i + 1] as f64, g[3 * i + 2] as f64]))).collect();
        let batch = plot::dot_batch(f, CLOUD);
        for q in pts {
            batch.push(q, dot, DATA.a(0.6));
        }
        let hud = f.hud(self.spot(p, 1));
        plot::dot_batch(f, SPOTS).push(hud, dot + 4.0, if self.spot_seen[1] { pal::WHITE.a(0.9) } else { Color::CLEAR });
        let alpha = self.alpha_shown();
        let total: f64 = alpha.iter().sum();
        let mean_at = at(p, alpha.map(|a| a / total));
        labels.push(Label::new(mean_at + Vec2::new(10.0, -6.0), Align2::LEFT_BOTTOM, "its mean", TRUTH).or(mean_at + Vec2::new(-10.0, -6.0), Align2::RIGHT_BOTTOM).key("mean"));
        if let Some(field) = &self.field {
            if let Some((a, b)) = Multi::line_top(field) {
                let q = p.at(a, b);
                // (the dense side is inside the line when the mean is: a peak; for α below
                // 1 the dense side is towards the edges)
                let words = if ln_rel(alpha, front_of(alpha), alpha.map(|v| v / total)) >= field.level { "90 % of the dice inside" } else { "90 % of the dice outside" };
                labels.push(Label::new(q + Vec2::new(6.0, -6.0), Align2::LEFT_BOTTOM, words, TRUTH).or(q + Vec2::new(-6.0, -6.0), Align2::RIGHT_BOTTOM).key("held").leader(q));
            }
        }
        self.shading_key(f, lay, TRUTH);
    }

    fn triangle_belief(&mut self, f: &mut Frame, lay: &Layout, p: &Plot) {
        let alpha = self.alpha_shown();
        let a0: f64 = alpha.iter().sum();
        let prior_mean = alpha.map(|a| a / a0);
        // the posterior's mean on the line from the prior's mean to the shares seen
        let from = at(p, prior_mean);
        let seen = self.spot_seen[2];
        let (to, pm) = (self.spot(p, 2), self.spot(p, 3));
        plot::dashed_of(f, MARKS, from, to, 1.0, pal::DIM.a(if seen { 0.8 } else { 0.0 }));
        let (hud_seen, hud_post) = (f.hud(to), f.hud(pm));
        let dot = if lay.narrow { 6.0 } else { 7.0 };
        let batch = plot::dot_batch(f, SPOTS);
        batch.push(hud_seen, dot, DATA.a(if seen { 1.0 } else { 0.0 }));
        batch.push(hud_post, dot, ESTIMATE);
        // (a key in the panel's corner rather than labels: at the end of a run the dots
        // are close together, where labels would crowd one another)
        let size = lay.small - 1.0;
        let pad = if lay.narrow { 20.0 } else { 26.0 };
        let corner = lay.tri.0 - Vec2::new(pad - 6.0, pad - 4.0);
        let rows = [(TRUTH, "the true die (drag it)"), (ASSUMED, "the prior's mean (drag it)"), (DATA, "the shares seen"), (ESTIMATE, "the posterior's mean")];
        for (k, (color, words)) in rows.iter().enumerate() {
            let at = corner + Vec2::new(0.0, k as f32 * (size + 5.0));
            f.text_px(at, "●", size, *color, Align2::LEFT_TOP);
            f.text_px(at + Vec2::new(size + 2.0, 0.0), *words, size, pal::DIM, Align2::LEFT_TOP);
        }
        self.shading_key(f, lay, ESTIMATE);
    }

    /// The key to the shading, in the corner of the triangle's panel: from a tenth of
    /// the flat density to thirty times it.
    fn shading_key(&self, f: &mut Frame, lay: &Layout, color: Color) {
        let (min, max) = lay.tri;
        let s = max.x - min.x;
        let w = (0.3 * s).min(170.0);
        let x1 = max.x + if lay.narrow { 12.0 } else { 16.0 };
        let x0 = x1 - w;
        let y0 = min.y - if lay.narrow { 10.0 } else { 12.0 };
        let h = 7.0;
        let n = 12;
        let ln_at = |t: f64| (-1.0 + t * (30f64.log10() + 1.0)) * std::f64::consts::LN_10;
        for i in 0..n {
            let (t0, t1) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
            let (a, b) = (x0 + w * t0 as f32, x0 + w * t1 as f32);
            let c = [Vec2::new(a, y0), Vec2::new(b, y0), Vec2::new(b, y0 + h), Vec2::new(a, y0 + h)].map(|q| f.hud_at(1, q));
            let (ca, cb) = (color.a(shade_alpha(ln_at(t0))), color.a(shade_alpha(ln_at(t1))));
            f.dl.tris_alpha.quad_grad(c, [ca, cb, cb, ca]);
        }
        let size = lay.small - 1.0;
        let x_of = |v: f64| x0 + w * (((v.log10() + 1.0) / (30f64.log10() + 1.0)) as f32);
        for (v, name) in [(0.1, "0.1"), (1.0, "1: flat"), (30.0, "30")] {
            f.text_px(Vec2::new(x_of(v), y0 + h + 2.0), name, size, pal::DIM, Align2::CENTER_TOP);
        }
        f.text_px(Vec2::new(x1, y0 - 2.0), "density, times the flat one's", size, pal::DIM, Align2::RIGHT_BOTTOM);
    }
}

// ----- the charts -----------------------------------------------------------------------------

impl Multi {
    /// The first chart: the newest sample's counts, the newest draw's shares, or the
    /// belief's imagined and real rolls; with a line of arithmetic under it. Says
    /// whether anything still glides.
    fn draw_first(&mut self, f: &mut Frame, lay: &Layout, rdt: f32) -> bool {
        let r = lay.a;
        if r.1.x - r.0.x < 30.0 || r.1.y - r.0.y < 24.0 {
            return false;
        }
        hud_panel(f, r.0 - Vec2::new(lay.left + 2.0, lay.above), Vec2::new(r.1.x + 8.0, lay.a_note.1.y + 2.0));
        match self.layer {
            Layer::Rolls => self.first_rolls(f, lay, rdt),
            Layer::Dirichlet => self.first_dirichlet(f, lay, rdt),
            Layer::Belief => self.first_belief(f, lay, rdt),
        }
    }

    /// The outcomes' names under the bars of the first chart.
    fn outcome_names(f: &mut Frame, p: &Plot, k: usize, merged: bool, size: f32) {
        for i in 0..k {
            f.text_px(Vec2::new(p.px_x((i + 1) as f64), p.rect.1.y + 5.0), outcome_name(i, merged), size, pal::DIM, Align2::CENTER_TOP);
        }
    }

    fn first_rolls(&mut self, f: &mut Frame, lay: &Layout, rdt: f32) -> bool {
        let n = self.n as f64;
        let die = self.die_shown();
        let (q, k) = merged_chances(die, self.merge);
        let (rolled, landed) = self.rolls_progress();
        let counts: [f64; 3] = if landed < 1.0 {
            let c = counts_after(&self.first, rolled);
            if self.merge {
                [c[0], c[1] + c[2], 0.0]
            } else {
                c
            }
        } else {
            merged_counts(self.tables[self.samples().max(1) - 1], self.merge)
        };
        let mut moving = self.bars.follow(1, &counts[..k], rdt);
        let goal = (0..k).map(|i| n * q[i] + 3.0 * (n * q[i] * (1.0 - q[i])).sqrt()).fold(1.0f64, f64::max).min(n).max(counts.iter().copied().fold(0.0, f64::max));
        let goal = goal * 1.12 + 0.5;
        moving |= self.tops[0].follow(&[goal as f32], rdt, false);
        let top = (self.tops[0].get(0) as f64).max(1.0);
        let p = Plot::new(lay.a, [0.4, k as f64 + 0.6], [0.0, top]);
        self.axes[0].y(f, &p, [0.0, goal.max(1.0)], "count", lay.small);
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, p.rect.1.y), p.rect.1, 1.0, pal::DIM.a(0.8));
        Multi::outcome_names(f, &p, k, self.merge, lay.small);
        p.pmf(f, self.bars.first(), &self.bars.heights(), |_| false, DATA.a(0.55), DATA);
        // (the means for the rolls so far, while the first sample is rolled)
        let made = if landed < 1.0 { rolled } else { n };
        for i in 0..3 {
            let (a, b) = (p.at(i as f64 + 0.62, made * q[i]), p.at(i as f64 + 1.38, made * q[i]));
            let seen = if i < k { 0.9 } else { 0.0 };
            plot::dashed_of(f, MARKS, a, b, 1.6, TRUTH.a(seen));
        }
        let heights = self.bars.heights();
        for i in 0..k {
            let h = heights.get(i).copied().unwrap_or(0.0);
            p.text(f, (i + 1) as f64, h.min(top), Vec2::new(0.0, -3.0), &num_count(counts[i].round() as i64), lay.small, pal::TEXT, Align2::CENTER_BOTTOM);
        }
        let (done, n_rolls) = (num_count(rolled.floor() as usize), num_count(self.n));
        if landed < 1.0 {
            heading(f, &p, &format!("the first sample, roll by roll: {done} of {n_rolls}"), &format!("first sample: {done} of {n_rolls}"), lay.text);
        } else {
            heading(f, &p, &format!("the newest sample: its counts in {n_rolls} rolls"), &format!("newest sample, {n_rolls} rolls"), lay.text);
        }
        f.text_px(Vec2::new(p.rect.1.x, p.rect.0.y - 6.0), r"green: $n p_i$, the mean", lay.small, TRUTH, Align2::RIGHT_BOTTOM);
        // the chance of this table: the orders it can come in, times the chance of one
        let words = if landed < 1.0 {
            "Each roll adds one to the bar of its outcome. When the sample is complete it becomes a dot of the cloud in the triangle.".to_string()
        } else {
            let x: Vec<u32> = counts[..k].iter().map(|v| v.round() as u32).collect();
            let ln_orders = ln_gamma(n + 1.0) - x.iter().map(|c| ln_gamma(*c as f64 + 1.0)).sum::<f64>();
            let ln_one: f64 = x.iter().zip(&q).map(|(c, qi)| if *c == 0 { 0.0 } else { *c as f64 * qi.ln() }).sum();
            let facts = x.iter().map(|c| format!("{}!", c)).collect::<Vec<_>>().join(r"\,");
            let powers = x.iter().enumerate().map(|(i, c)| if self.merge && i == 1 { format!("(p_2 + p_3)^{{{c}}}") } else { format!("p_{}^{{{c}}}", i + 1) }).collect::<Vec<_>>().join(" ");
            format!(
                r"Its chance: ${}!/({}) = {}$ orders of these counts, each of chance ${} = {}$; together ${}$.",
                self.n,
                facts,
                num_sig(ln_orders.exp(), 2),
                powers,
                num_sig(ln_one.exp(), 2),
                num_sig((ln_orders + ln_one).exp(), 2)
            )
        };
        wrapped_px(f, lay.a_note.0, lay.a_note.1.x - lay.a_note.0.x, &words, lay.small, pal::DIM);
        moving
    }

    fn first_dirichlet(&mut self, f: &mut Frame, lay: &Layout, rdt: f32) -> bool {
        let alpha = self.alpha_shown();
        let a0: f64 = alpha.iter().sum();
        let shown = self.draws_landed();
        let x = if shown > 0 { self.draws[shown - 1].x } else { [0.0; 3] };
        let moving = self.bars.follow(1, &x, rdt);
        let p = Plot::new(lay.a, [0.4, 3.6], [0.0, 1.0]);
        self.axes[0].y(f, &p, [0.0, 1.0], "chance", lay.small);
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, p.rect.1.y), p.rect.1, 1.0, pal::DIM.a(0.8));
        Multi::outcome_names(f, &p, 3, false, lay.small);
        p.pmf(f, self.bars.first(), &self.bars.heights(), |_| false, DATA.a(0.55), DATA);
        for i in 0..3 {
            let m = alpha[i] / a0;
            plot::dashed_of(f, MARKS, p.at(i as f64 + 0.62, m), p.at(i as f64 + 1.38, m), 1.6, TRUTH.a(0.9));
        }
        let heights = self.bars.heights();
        for i in 0..3 {
            if shown > 0 {
                p.text(f, (i + 1) as f64, heights.get(i).copied().unwrap_or(0.0), Vec2::new(0.0, -3.0), &two(x[i]), lay.small, pal::TEXT, Align2::CENTER_BOTTOM);
            }
        }
        heading(f, &p, "the newest draw: a die, its three chances", "the newest draw", lay.text);
        f.text_px(Vec2::new(p.rect.1.x, p.rect.0.y - 6.0), r"green: the mean, $\alpha_i / \alpha_0$", lay.small, TRUTH, Align2::RIGHT_BOTTOM);
        let words = format!(
            r"$\alpha = {}$, $\alpha_0 = {}$: the mean is $\alpha$ in proportion, ${}$. The larger $\alpha_0$, the more tightly the dice keep to it.",
            triple(&alpha, 2),
            num(a0, 2),
            triple(&alpha.map(|a| a / a0), 2)
        );
        wrapped_px(f, lay.a_note.0, lay.a_note.1.x - lay.a_note.0.x, &words, lay.small, pal::DIM);
        moving
    }

    fn first_belief(&mut self, f: &mut Frame, lay: &Layout, rdt: f32) -> bool {
        let alpha = self.alpha_shown();
        let post = self.posterior_shown();
        let total: Vec<f64> = post.to_vec();
        let mut moving = self.bars.follow(1, &total, rdt);
        let goal = total.iter().copied().fold(1.0, f64::max) * 1.15;
        moving |= self.tops[0].follow(&[goal as f32], rdt, false);
        let top = (self.tops[0].get(0) as f64).max(1.0);
        let p = Plot::new(lay.a, [0.4, 3.6], [0.0, top]);
        self.axes[0].y(f, &p, [0.0, goal.max(1.0)], "rolls", lay.small);
        plot::line_of(f, AXES, Vec2::new(p.rect.0.x, p.rect.1.y), p.rect.1, 1.0, pal::DIM.a(0.8));
        Multi::outcome_names(f, &p, 3, false, lay.small);
        // each bar: the prior's imagined rolls, and the rolls seen on top
        let heights = self.bars.heights();
        for i in 0..3 {
            let h = heights.get(i).copied().unwrap_or(0.0);
            let a = alpha[i].min(h);
            let x = (i + 1) as f64;
            p.bar(f, x - 0.5, x + 0.5, 0.0, a, 1.0, ASSUMED.a(0.6));
            p.bar(f, x - 0.5, x + 0.5, a, h, 1.0, DATA.a(0.55));
            p.text(f, x, h.min(top), Vec2::new(0.0, -3.0), &format!("${}$", num_short(post[i], 3)), lay.small, ESTIMATE, Align2::CENTER_BOTTOM);
        }
        heading(f, &p, r"the posterior's $\alpha_i$: imagined rolls and rolls seen", r"the posterior's $\alpha_i$", lay.text);
        f.text_px(Vec2::new(p.rect.1.x, p.rect.0.y - 6.0), "purple: the prior's; cyan: seen", lay.small, pal::DIM, Align2::RIGHT_BOTTOM);
        let a0: f64 = alpha.iter().sum();
        let p0: f64 = post.iter().sum();
        let k = p0 - a0;
        let words = format!(
            r"Posterior ${}$. Its mean, $(\alpha_i + x_i)/(\alpha_0 + n) = {}$, counts the prior as ${}$ imagined rolls beside the ${}$ seen.",
            alpha_name(&post),
            triple(&post.map(|a| a / p0), 2),
            num_short(a0, 3),
            num_count(k.round() as i64)
        );
        wrapped_px(f, lay.a_note.0, lay.a_note.1.x - lay.a_note.0.x, &words, lay.small, pal::DIM);
        moving
    }

    /// The second chart, as its choice says. Says whether anything still glides.
    fn draw_second(&mut self, f: &mut Frame, lay: &Layout, rdt: f32) -> bool {
        let r = lay.b;
        if r.1.x - r.0.x < 30.0 || r.1.y - r.0.y < 24.0 {
            return false;
        }
        hud_panel(f, r.0 - Vec2::new(lay.left + 2.0, lay.above), Vec2::new(r.1.x + 8.0, lay.b_note.1.y + 2.0));
        let mut labels = Vec::new();
        let mut note = String::new();
        let moving = match self.tab() {
            Tab::Pair => self.second_pair(f, lay, rdt, &mut note),
            Tab::One => self.second_one(f, lay, rdt, &mut note),
            Tab::Chi => self.second_chi(f, lay, rdt, &mut note),
            Tab::Share => self.second_share(f, lay, rdt, &mut labels, &mut note),
            Tab::Gammas => self.second_gammas(f, lay, rdt, &mut labels, &mut note),
        };
        wrapped_px(f, lay.b_note.0, lay.b_note.1.x - lay.b_note.0.x, &note, lay.small, pal::DIM);
        let within = (r.0 - Vec2::new(lay.left - 4.0, lay.above - 4.0), r.1 + Vec2::new(4.0, 2.0));
        self.labels[2].place(f, within, lay.small, LEADERS, labels) || moving
    }

    /// A range of counts round a binomial's mean: 4.5 standard deviations either side,
    /// inside 0 to n, at least 6 wide.
    fn count_range(n: f64, q: f64) -> [f64; 2] {
        let (m, s) = (n * q, (n * q * (1.0 - q)).sqrt());
        let (mut lo, mut hi) = ((m - 4.5 * s - 1.0).floor().max(0.0), (m + 4.5 * s + 1.0).ceil().min(n));
        if hi - lo < 6.0 {
            hi = (lo + 6.0).min(n.max(6.0));
            lo = (hi - 6.0).max(0.0);
        }
        [lo - 0.5, hi + 0.5]
    }

    fn second_pair(&mut self, f: &mut Frame, lay: &Layout, rdt: f32, note: &mut String) -> bool {
        let n = self.n as f64;
        let (q, _) = merged_chances(self.die_shown(), self.merge);
        let [a, b] = if self.merge { [0, 1] } else { PAIRS[self.pair.min(2)] };
        let goal = [Multi::count_range(n, q[a]), Multi::count_range(n, q[b])];
        let moving = self.tops[1].follow(&[goal[0][0], goal[0][1], goal[1][0], goal[1][1]].map(|v| v as f32), rdt, false);
        let g = |i: usize| self.tops[1].get(i) as f64;
        // (about as wide as tall, so that the cloud's lean shows as it is; the words go
        // beside it where there is room)
        let (min, max) = lay.b;
        let wide = (max.y - min.y) * 1.5;
        let beside = max.x - min.x - wide > 220.0;
        let rect = if beside { (min, Vec2::new(min.x + wide, max.y)) } else { lay.b };
        let p = Plot::new(rect, [g(0), g(1)], [g(2), g(3)]);
        self.axes[2].x(f, &p, goal[0], &format!("count of {}", outcome_name(a, self.merge)), lay.small);
        self.axes[3].y(f, &p, goal[1], &format!("count of {}", outcome_name(b, self.merge)), lay.small);
        // where the counts would add up to n: none can lie beyond it
        let line = [(0.0, n), (n, 0.0)];
        p.path_even(f, SIDE, line, 120, 1.0, pal::DIM.a(0.7));
        // the mean count of b for each count of a: (n − x) p_b / (1 − p_a)
        let slope = if q[a] < 1.0 { q[b] / (1.0 - q[a]) } else { 0.0 };
        p.path_even(f, SIDE, [(0.0, n * slope), (n, 0.0)], 120, 1.8, TRUTH.a(0.9));
        let shown = self.samples();
        // (the counts as drawn, gliding; "2 or 3" gathering the 3s in as the merge glides)
        let m = self.merge_shown();
        let g = &self.cloud_look.shown;
        let pts: Vec<(f64, f64)> = (0..shown.min(g.len() / 3))
            .map(|i| {
                let c = [g[3 * i] as f64, g[3 * i + 1] as f64, g[3 * i + 2] as f64];
                let c = if self.merge || m > 0.0 { [c[0], c[1] + m * c[2], (1.0 - m) * c[2]] } else { c };
                let (ja, jb) = jitter(i);
                (c[a] + ja, c[b] + jb)
            })
            .collect();
        p.dots(f, SCATTER, &pts, if lay.narrow { 3.0 } else { 3.6 }, DATA.a(0.6));
        let (na, nb) = (outcome_name(a, self.merge), outcome_name(b, self.merge));
        heading(f, &p, &format!("the count of {na} against the count of {nb}, over the samples"), &format!("count of {na} against {nb}"), lay.text);
        // the covariance, exact and in the samples
        let exact = -n * q[a] * q[b];
        let words = if shown >= 3 {
            let xs: Vec<f64> = self.tables[..shown].iter().map(|t| merged_counts(*t, self.merge)[a]).collect();
            let ys: Vec<f64> = self.tables[..shown].iter().map(|t| merged_counts(*t, self.merge)[b]).collect();
            let corr = -(q[a] * q[b] / ((1.0 - q[a]) * (1.0 - q[b]))).sqrt();
            let corr = if corr.is_finite() { format!(", their correlation ${}$", num(corr, 2)) } else { String::new() };
            format!(
                r"Their covariance is $-n {} {} = {}${corr}; in these samples ${}$ and ${}$",
                p_name(a, self.merge),
                p_name(b, self.merge),
                num(exact, 2),
                num(crate::math::stats::covariance(&xs, &ys), 2),
                num(crate::math::stats::correlation(&xs, &ys), 2)
            )
        } else {
            format!(r"Their covariance is $-n {} {} = {}$", p_name(a, self.merge), p_name(b, self.merge), num(exact, 2))
        };
        let mean_words = if self.merge {
            r"With two outcomes one count fixes the other, $x_2 + x_3 = n - x_1$: every sample lies on the grey line, where the two add up to all the rolls.".to_string()
        } else {
            format!(
                r"Green: the mean count of {} for each count of {}, $(n - x_{}) p_{} / (1 - p_{})$. Grey: where the two would add up to all {} rolls.",
                outcome_name(b, false),
                outcome_name(a, false),
                a + 1,
                b + 1,
                a + 1,
                num_count(self.n)
            )
        };
        let words = format!("The rolls are shared out among the outcomes, so more of one leaves fewer for the others: the counts lean down together. {words}. {mean_words}");
        if beside {
            let x0 = rect.1.x + 30.0;
            wrapped_px(f, Vec2::new(x0, min.y), max.x - x0, &words, lay.small, pal::DIM);
        } else {
            *note = words;
        }
        moving
    }

    fn second_one(&mut self, f: &mut Frame, lay: &Layout, rdt: f32, note: &mut String) -> bool {
        let n = self.n as f64;
        let (q, k) = merged_chances(self.die_shown(), self.merge);
        let i = self.one.min(k - 1);
        let goal = Multi::count_range(n, q[i]);
        let shown = self.samples();
        let mut hist = vec![0.0f64; self.n + 1];
        for t in &self.tables[..shown] {
            let c = merged_counts(*t, self.merge)[i] as usize;
            if let Some(h) = hist.get_mut(c) {
                *h += 1.0;
            }
        }
        let law = Dist::Binomial { n: self.n as u32, p: q[i].max(0.0).min(1.0) };
        let lo = (goal[0] + 0.5).max(0.0) as usize;
        let hi = ((goal[1] - 0.5).max(0.0) as usize).min(self.n);
        // (a steady top, from the binomial's highest chance: see `second_chi`)
        let peak = (lo..=hi).map(|c| Law::density(&law, c as f64)).fold(0.0, f64::max);
        let high = peak * 1.3;
        let moving = self.tops[1].follow(&[goal[0] as f32, goal[1] as f32, (high * 1.15).max(1e-3) as f32], rdt, false);
        let p = Plot::new(lay.b, [self.tops[1].get(0) as f64, self.tops[1].get(1) as f64], [0.0, self.tops[1].get(2) as f64]);
        self.axes[2].x(f, &p, goal, &format!("count of {}", outcome_name(i, self.merge)), lay.small);
        self.axes[3].y(f, &p, [0.0, (high * 1.15).max(1e-3)], "share", lay.small);
        let heights: Vec<f64> = hist[lo..=hi].iter().map(|h| h / shown.max(1) as f64).collect();
        p.bars(f, lo as f64 - 0.5, 1.0, &heights, 1.0, DATA.a(0.5));
        // (every count from 0 to n, those beyond the chart unseen at its edge, so that the
        // dots keep their places as the chart's range moves)
        let chances: Vec<(f64, f64)> = (0..=self.n).map(|c| (c as f64, Law::density(&law, c as f64))).collect();
        p.dots(f, CHANCES, &chances, if lay.narrow { 4.0 } else { 5.0 }, TRUTH);
        let qn = if self.merge && i == 1 { r"p_2 + p_3".to_string() } else { format!("p_{}", i + 1) };
        heading(f, &p, &format!(r"the count of {} alone: binomial$(n, {})$", outcome_name(i, self.merge), qn), &format!(r"count of {}: binomial$(n, {})$", outcome_name(i, self.merge), qn), lay.text);
        let words = if shown >= 2 {
            let xs: Vec<f64> = self.tables[..shown].iter().map(|t| merged_counts(*t, self.merge)[i]).collect();
            format!(
                r"mean $n p = {}$, variance $n p (1-p) = {}$; in these samples ${}$ and ${}$",
                num(n * q[i], 2),
                num(n * q[i] * (1.0 - q[i]), 2),
                num(crate::math::stats::mean(&xs), 2),
                num(crate::math::stats::variance(&xs), 2)
            )
        } else {
            format!(r"mean $n p = {}$, variance $n p (1-p) = {}$", num(n * q[i], 2), num(n * q[i] * (1.0 - q[i]), 2))
        };
        *note = format!("Green: the binomial's chances; cyan: the share of the samples with each count. Its {words}.");
        moving
    }

    fn second_chi(&mut self, f: &mut Frame, lay: &Layout, rdt: f32, note: &mut String) -> bool {
        let exact = self.exact();
        let (q, k) = merged_chances(self.die_shown(), self.merge);
        let df = degrees(&q, k);
        let crit = chi_crit(df.max(1));
        let right = (2.4 * crit).ceil();
        let sums = self.sums();
        let bins = 28usize;
        let w = right / bins as f64;
        let mut hist = vec![0.0f64; bins];
        for s in &sums {
            let b = (s / w).floor();
            if b >= 0.0 && (b as usize) < bins {
                hist[b as usize] += 1.0;
            }
        }
        let total = sums.len().max(1) as f64;
        let heights: Vec<f64> = hist.iter().map(|h| h / (total * w)).collect();
        // (a steady top, from the curve: a histogram of a few samples that reaches above
        // it is cut off there, rather than the axis changing its numbers as it fills)
        let goal = if df == 1 { 1.2 } else { 0.6 };
        let moving = self.tops[1].follow(&[0.0, right as f32, goal as f32], rdt, false);
        let p = Plot::new(lay.b, [0.0, self.tops[1].get(1).max(1.0) as f64], [0.0, self.tops[1].get(2).max(0.05) as f64]);
        self.axes[2].x(f, &p, [0.0, right], "Pearson's sum", lay.small);
        self.axes[3].y(f, &p, [0.0, goal], "density", lay.small);
        let law = Dist::ChiSquare { df: df.max(1) as f64 };
        if df > 0 {
            p.bars(f, 0.0, w, &heights, 1.0, DATA.a(0.5));
            p.density(f, CURVES, |x| Law::density(&law, x), Some([crit, p.x[1]]), 2.0, OTHER, ALARM.a(0.22));
        } else {
            // (no sum: the curve's batch keeps its points, unseen)
            p.density(f, CURVES, |x| Law::density(&law, x), None, 2.0, Color::CLEAR, Color::CLEAR);
        }
        heading(f, &p, r"Pearson's sum $\sum (x_i - n p_i)^2 / (n p_i)$, over the samples", "Pearson's sum, over the samples", lay.text);
        let words = match &exact {
            Some(e) => {
                let seen = sums.iter().filter(|s| **s > crit + 1e-9).count();
                let here = if sums.is_empty() { String::new() } else { format!("; in these samples ${}$", num_sig(seen as f64 / sums.len() as f64, 2)) };
                format!(
                    r"Orange: chi-square with ${}$ degrees of freedom, $5\%$ of it beyond ${}$ (pink). Beyond it exactly, over all {} tables of {} rolls: ${}${here}.",
                    e.df,
                    num(crit, 2),
                    num_count(e.tables),
                    num_count(self.n),
                    num_sig(e.tail, 2),
                )
            }
            None => "Every roll comes up the same: there is no sum to speak of.".to_string(),
        };
        *note = words;
        moving
    }

    fn second_share(&mut self, f: &mut Frame, lay: &Layout, rdt: f32, labels: &mut Vec<Label>, note: &mut String) -> bool {
        let i = self.one.min(2);
        let alpha = self.alpha_shown();
        let a0: f64 = alpha.iter().sum();
        let prior = Dist::Beta { a: alpha[i], b: a0 - alpha[i] };
        // (the top of the chart: the curves' highest inside the ends, where they may be
        // infinite, and the histogram's)
        let grid = |d: &Dist| (1..200).map(|j| Law::density(d, j as f64 / 200.0)).filter(|v| v.is_finite()).fold(0.0, f64::max);
        let p_of = |top: f64| Plot::new(lay.b, [0.0, 1.0], [0.0, top]);
        // (a beta's curve is drawn from just inside its ends: at an end itself it jumps
        // from 0 to its finite value, or to infinity, as a shape passes through 1)
        let inside = |x: f64| x.clamp(1e-4, 1.0 - 1e-4);
        let moving;
        let p;
        let goal;
        match self.layer {
            Layer::Belief => {
                let post = self.posterior_shown();
                let p0: f64 = post.iter().sum();
                let after = Dist::Beta { a: post[i], b: p0 - post[i] };
                goal = (grid(&prior).max(grid(&after)) * 1.12).max(1.2);
                moving = self.tops[1].follow(&[goal as f32], rdt, false);
                p = p_of(self.tops[1].get(0).max(0.1) as f64);
                p.density(f, CURVES, |x| Law::density(&prior, inside(x)), None, 1.8, ASSUMED, ASSUMED);
                p.density(f, CURVE, |x| Law::density(&after, inside(x)), None, 2.2, ESTIMATE, ESTIMATE);
                let die = self.die_shown();
                p.vline(f, MARKS, die[i], 1.6, TRUTH, false);
                heading(f, &p, &format!("the chance of {} alone: prior and posterior betas", i + 1), &format!("chance of {}: prior, posterior", i + 1), lay.text);
                *note = format!(r"One chance of a Dirichlet alone is a beta: prior $\mathrm{{Beta}}({}, {})$ (purple), posterior $\mathrm{{Beta}}({}, {})$ (yellow).", num_short(alpha[i], 3), num_short(a0 - alpha[i], 3), num_short(post[i], 3), num_short(p0 - post[i], 3));
                let top = p.at(die[i], p.y[1]);
                labels.push(Label::new(top + Vec2::new(5.0, 18.0), Align2::LEFT_TOP, format!("true $p_{} = {}$", i + 1, two(die[i])), TRUTH).or(top + Vec2::new(-5.0, 18.0), Align2::RIGHT_TOP).key("truth"));
            }
            _ => {
                let shown = self.draws_landed();
                let bins = 20usize;
                let mut hist = vec![0.0f64; bins];
                for d in &self.draws[..shown] {
                    let b = ((d.x[i] * bins as f64).floor() as usize).min(bins - 1);
                    hist[b] += 1.0;
                }
                let heights: Vec<f64> = hist.iter().map(|h| h * bins as f64 / shown.max(1) as f64).collect();
                // (steady while the tour plays, its highest being under 8)
                goal = if self.tour.is_some() { 8.0 } else { (grid(&prior).max(heights.iter().copied().fold(0.0, f64::max)) * 1.12).clamp(1.2, 14.0) };
                moving = self.tops[1].follow(&[goal as f32], rdt, false);
                p = p_of(self.tops[1].get(0).max(0.1) as f64);
                p.bars(f, 0.0, 1.0 / bins as f64, &heights, 1.0, DATA.a(0.5));
                p.density(f, CURVES, |x| Law::density(&prior, inside(x)), None, 2.0, TRUTH, TRUTH);
                heading(f, &p, &format!("the chance of {} alone, over the dice: a beta", i + 1), &format!("chance of {}: a beta", i + 1), lay.text);
                *note = format!(r"One chance of a Dirichlet alone is a beta: $\mathrm{{Beta}}(\alpha_{}, \alpha_0 - \alpha_{}) = \mathrm{{Beta}}({}, {})$ (green), over the histogram of the dice's chances of {} (cyan).", i + 1, i + 1, num_short(alpha[i], 3), num_short(a0 - alpha[i], 3), i + 1);
            }
        }
        self.axes[2].x(f, &p, p.x, &format!("$x_{}$", i + 1), lay.small);
        self.axes[3].y(f, &p, [0.0, goal], "density", lay.small);
        moving
    }

    fn second_gammas(&mut self, f: &mut Frame, lay: &Layout, rdt: f32, labels: &mut Vec<Label>, note: &mut String) -> bool {
        let shown = self.draws_landed();
        let d = if shown > 0 { self.draws[shown - 1] } else { dirichlet_draw(self.alpha_shown(), self.seed, 0) };
        let g = d.ln_g.map(f64::exp);
        let sum: f64 = g.iter().sum();
        let moving = self.tops[1].follow(&[(sum * 1.08).max(1e-6) as f32], rdt, false);
        let (min, max) = lay.b;
        let h = max.y - min.y;
        let bar = (h * 0.16).clamp(10.0, 30.0);
        let upper = Plot::new((Vec2::new(min.x, min.y + 0.18 * h), Vec2::new(max.x, min.y + 0.18 * h + bar)), [0.0, self.tops[1].get(0).max(1e-6) as f64], [0.0, 1.0]);
        let lower = Plot::new((Vec2::new(min.x, max.y - bar), max), [0.0, 1.0], [0.0, 1.0]);
        self.axes[2].x(f, &lower, lower.x, "the shares: each divided by the sum", lay.small);
        plot::line_of(f, AXES, Vec2::new(upper.rect.0.x, upper.rect.1.y), upper.rect.1, 1.0, pal::DIM.a(0.8));
        let shade = [0.75f32, 0.5, 0.3];
        let mut from = 0.0;
        let mut share_from = 0.0;
        for i in 0..3 {
            let (a, b) = (from, from + g[i]);
            let (sa, sb) = (share_from, share_from + d.x[i]);
            upper.bar(f, a, b, 0.0, 1.0, 0.0, DATA.a(shade[i]));
            lower.bar(f, sa, sb, 0.0, 1.0, 0.0, DATA.a(shade[i]));
            // the boundary carried down from one bar to the other
            plot::line_of(f, MARKS, upper.at(b, 0.0), lower.at(sb, 1.0), 1.0, pal::DIM.a(if i < 2 { 0.6 } else { 0.0 }));
            let mid = upper.at((a + b) * 0.5, 1.0);
            labels.push(Label::new(mid + Vec2::new(0.0, -4.0), Align2::CENTER_BOTTOM, format!("$g_{} = {}$", i + 1, num_sig(g[i], 2)), pal::TEXT).key(("g", i)));
            let low = lower.at((sa + sb) * 0.5, 0.0);
            labels.push(Label::new(low + Vec2::new(0.0, -bar - 4.0), Align2::CENTER_BOTTOM, format!("$x_{} = {}$", i + 1, two(d.x[i])), pal::TEXT).key(("x", i)));
            from = b;
            share_from = sb;
        }
        let alpha = self.alpha_shown();
        heading(f, &upper, &format!(r"three gamma numbers, shapes $\alpha_i = {}$, rate 1", triple(&alpha, 2)), "three gamma numbers", lay.text);
        f.text_px(Vec2::new(upper.rect.1.x, upper.rect.1.y + 4.0), format!("their sum ${}$", num_sig(sum, 3)), lay.small, pal::DIM, Align2::RIGHT_TOP);
        *note = r"Three independent gamma numbers $g_i$ of shapes $\alpha_i$, each divided by their sum: the shares $x_i = g_i / (g_1 + g_2 + g_3)$ add up to 1, and are a draw of the Dirichlet.".to_string();
        moving
    }
}

// ----- the panel ------------------------------------------------------------------------------

impl Multi {
    fn panel(&mut self, ui: &mut egui::Ui) {
        ui::note(ui, r"A try with more than two outcomes, such as a die whose faces need not be equally likely, has a categorical distribution: a list of chances, one for each outcome, adding up to 1. Make $n$ such tries, independently, and count each outcome: the counts together are multinomial. A distribution over the list of chances itself, a die chosen at random, is a Dirichlet.");
        ui::note(ui, r"Three chances adding up to 1 are a point of a triangle, which the picture keeps throughout. Four would need a solid (a tetrahedron), and more would need more dimensions than a picture has, so the scene keeps to three outcomes. The chance of a table of counts is the number of orders the rolls can come in, times the chance of any one order:");
        ui::equation(ui, r"P(x_1, x_2, x_3) = \frac{n!}{x_1!\,x_2!\,x_3!}\,p_1^{x_1} p_2^{x_2} p_3^{x_3}");

        ui::section(ui, "Things to try");
        for (k, trial) in TRIALS.iter().enumerate() {
            if ui::experiment(ui, trial.button, trial.caption) {
                self.set_up(k);
            }
        }

        ui::section(ui, "What is shown");
        let mut which = self.layer.index();
        if ui::choice(ui, &["the rolls", "a Dirichlet", "a belief"], &mut which) {
            self.switch([Layer::Rolls, Layer::Dirichlet, Layer::Belief][which.min(2)]);
        }
        ui::note(
            ui,
            match self.layer {
                Layer::Rolls => r"Samples of $n$ rolls of the die: each sample's three counts, and its shares as a dot. With two outcomes the multinomial is the binomial (merge 2 and 3 to see it). And independent Poisson counts with means $\lambda_i$, once their total $n$ is known, are multinomial too, with chances $\lambda_i / \sum_j \lambda_j$.",
                Layer::Dirichlet => r"Dice drawn at random from the Dirichlet, each made from three gamma numbers divided by their sum. Its density is in proportion to $p_1^{\alpha_1 - 1} p_2^{\alpha_2 - 1} p_3^{\alpha_3 - 1}$.",
                Layer::Belief => r"A Dirichlet as a belief about the die (the prior, purple), and the belief after the rolls seen (the posterior, yellow): Dirichlet$(\alpha_i + x_i)$. The Dirichlet is to the multinomial what the beta is to the binomial.",
            },
        );

        ui::section(ui, "The die");
        if let Some(k) = ui::buttons(ui, &["fair", r"loaded $(0.5, 0.3, 0.2)$"]) {
            self.die = if k == 0 { FAIR } else { LOADED };
        }
        ui::note(ui, "Or drag the green dot in the triangle.");
        let mut n = self.n;
        if ui::slider_int_log(ui, r"rolls $n$", &mut n, 1..=MOST_N) {
            self.n = n.clamp(1, MOST_N);
        }
        ui::note(ui, "In each sample; in the belief, the rolls it sees.");
        ui::checkbox(ui, &mut self.merge, "count 2 and 3 as one outcome");
        let mut pair = self.pair;
        ui::note(ui, "two counts against each other:");
        if ui::choice(ui, &["1 and 2", "1 and 3", "2 and 3"], &mut pair) {
            self.pair = pair.min(2);
        }
        let mut one = self.one;
        ui::note(ui, "one outcome alone:");
        if ui::choice(ui, &["1", "2", "3"], &mut one) {
            self.one = one.min(2);
        }

        ui::section(ui, "The Dirichlet");
        let names: Vec<&str> = ALPHAS.iter().map(|a| a.0).collect();
        if let Some(k) = ui::buttons(ui, &names) {
            self.alpha = ALPHAS[k.min(ALPHAS.len() - 1)].1;
            self.tour = None;
        }
        for i in 0..3 {
            let mut a = self.alpha[i] as f32;
            if ui::slider_log(ui, &format!(r"$\alpha_{}$", i + 1), &mut a, ALPHA_RANGE[0] as f32..=ALPHA_RANGE[1] as f32) {
                self.alpha[i] = (a as f64).clamp(ALPHA_RANGE[0], ALPHA_RANGE[1]);
                self.tour = None;
            }
        }
        ui::note(ui, r"In the belief it is the prior. Its mean is $\alpha$ in proportion, $\alpha_i / \alpha_0$ with $\alpha_0 = \alpha_1 + \alpha_2 + \alpha_3$; drag the mean in the triangle and $\alpha_0$ stays.");

        ui::section(ui, "Reading the picture");
        ui::key(
            ui,
            &[
                (TRUTH, r"green: the die (drag it), its chances $p_i$ as drops onto the sides, and the means $n p_i$; in the second layer the Dirichlet the dice come from, shaded, with its mean"),
                (DATA, "cyan: the data: the samples (a dot each, at its shares) and the newest one's counts; the Dirichlet's dice; the rolls the belief has seen"),
                (ALARM, r"pink: samples whose Pearson sum is beyond the chi-square curve's 95 % point: those outside the green ellipse"),
                (OTHER, "orange: the chi-square curve"),
                (ASSUMED, "purple: the prior belief about the die, and its 90 % line"),
                (ESTIMATE, "yellow: the posterior belief, shaded, its 90 % line and its mean"),
                (pal::WHITE, "white: the newest sample or die, while they come slowly enough to follow"),
            ],
        );
        ui::section(ui, "Words");
        ui::term(ui, "Categorical distribution:", r"one try with several outcomes, outcome $i$ with chance $p_i$, the chances adding up to 1.");
        ui::term(ui, "Multinomial distribution:", r"the counts of each outcome in $n$ independent tries of one categorical distribution.");
        ui::term(ui, "The triangle (a simplex):", r"the lists of chances: the points whose shares are at least 0 and add up to 1. Corner $i$ is outcome $i$ every time.");
        ui::term(ui, "Binomial distribution:", r"the multinomial with two outcomes: the count of one of them in $n$ tries.");
        ui::term(ui, "Covariance:", r"how two counts vary together: the average of (one less its mean) times (the other less its mean). Negative when more of one goes with less of the other.");
        ui::term(ui, "Pearson's sum:", r"$\sum_i (x_i - n p_i)^2 / (n p_i)$, the chi-square statistic: the counts' squared misses from their means, each divided by that mean.");
        ui::term(ui, "Dirichlet distribution:", r"a distribution over lists of chances, with density in proportion to $\prod_i p_i^{\alpha_i - 1}$; every $\alpha_i > 0$.");
        ui::term(ui, "Gamma distribution:", r"here with rate 1 and shape $\alpha$: a positive number of mean $\alpha$ (the wait for $\alpha$ events of rate 1, when $\alpha$ is whole).");
        ui::term(ui, "Beta distribution:", r"the Dirichlet with two outcomes: a distribution over one chance between 0 and 1.");
        ui::term(ui, "Prior, posterior:", "the belief before the data, and after them.");
        ui::term(ui, "Conjugate prior:", "a family of beliefs that data of one kind keep within it: a Dirichlet prior and rolls give a Dirichlet posterior.");
        ui::term(ui, "Softmax:", r"the chances $e^{\eta_i} / \sum_j e^{\eta_j}$ from any numbers $\eta_i$.");

        ui::section(ui, "Numbers");
        let die = self.die_shown();
        ui::readout(ui, r"die $(p_1, p_2, p_3)$", format!("${}$", triple(&die, 3)));
        match self.layer {
            Layer::Rolls => self.numbers_rolls(ui, die),
            Layer::Dirichlet => self.numbers_dirichlet(ui),
            Layer::Belief => self.numbers_belief(ui),
        }
        // the categorical in exponential-family form
        let fam = Family::Categorical { k: 3 };
        let eta = fam.natural(&die);
        let finite = eta.iter().all(|e| e.is_finite());
        ui::readout(
            ui,
            r"natural parameters $\eta_i = \ln(p_i / p_3)$",
            if finite { format!("${}$", triple(&eta, 2)) } else { r"none: a chance is 0".to_string() },
        );
        if finite {
            let back = fam.usual(&eta);
            ui::readout(ui, r"softmax of $(\eta_1, \eta_2, 0)$", format!("${}$", triple(&back, 3)));
        }
        ui::note(ui, r"In exponential-family form a categorical's natural parameters are the logarithms of its chances, up to a constant they share (here $\ln p_3$ is taken off each); the softmax gives the chances back.");
        ui::see_also(
            ui,
            &[
                ("bernoulli", "two outcomes: the Bernoulli and the binomial"),
                ("chisquare", "Pearson's sum as a test: is the die fair?"),
                ("beta", "one share of a Dirichlet: the beta"),
                ("gamma", "the gamma numbers a Dirichlet is made from"),
                ("conjugate", "priors that data keep in their family"),
            ],
        );
    }

    fn numbers_rolls(&mut self, ui: &mut egui::Ui, die: Shares) {
        let n = self.n as f64;
        let (q, k) = merged_chances(die, self.merge);
        ui::readout(ui, r"means $n p_i$", format!("${}$", triple(&q[..k].iter().map(|v| v * n).collect::<Vec<_>>(), 2)));
        let s = self.samples();
        ui::readout(ui, "samples", num_count(s));
        if s > 0 {
            let t = merged_counts(self.tables[s - 1], self.merge);
            ui::readout(ui, "the newest sample", format!("${}$", triple(&t[..k], 0)));
        }
        let [a, b] = if self.merge { [0, 1] } else { PAIRS[self.pair.min(2)] };
        let cov = -n * q[a] * q[b];
        let name = |i: usize| outcome_name(i, self.merge);
        ui::readout(ui, &format!("covariance of {} and {}", name(a), name(b)), format!("${}$", num(cov, 2)));
        let corr = -(q[a] * q[b] / ((1.0 - q[a]) * (1.0 - q[b]))).sqrt();
        ui::readout(ui, "their correlation", if corr.is_finite() { format!("${}$", num(corr, 3)) } else { "none: a count that cannot vary".to_string() });
        if s >= 3 {
            let xs: Vec<f64> = self.tables[..s].iter().map(|t| merged_counts(*t, self.merge)[a]).collect();
            let ys: Vec<f64> = self.tables[..s].iter().map(|t| merged_counts(*t, self.merge)[b]).collect();
            ui::readout(ui, "in these samples", format!("${}$, ${}$", num(crate::math::stats::covariance(&xs, &ys), 2), num(crate::math::stats::correlation(&xs, &ys), 3)));
        }
        match self.exact() {
            Some(e) => {
                ui::readout(ui, &format!("tables of {} rolls", num_count(self.n)), num_count(e.tables));
                ui::readout(ui, &format!("exact chance of a sum beyond ${}$", num(e.crit, 2)), format!("${}$", num_sig(e.tail, 3)));
                ui::readout(ui, "largest gap from the curve", format!("${}$", num_sig(e.gap, 2)));
                ui::readout(ui, "mean of the sum, exactly", format!("${}$", num(e.mean, 3)));
                let sums = self.sums();
                if !sums.is_empty() {
                    let beyond = sums.iter().filter(|v| **v > e.crit + 1e-9).count();
                    ui::readout(ui, "in these samples: beyond, mean", format!("${}$, ${}$", num_sig(beyond as f64 / sums.len() as f64, 3), num(crate::math::stats::mean(&sums), 3)));
                }
            }
            None => ui::readout(ui, "Pearson's sum", "none: every roll the same"),
        }
    }

    fn numbers_dirichlet(&mut self, ui: &mut egui::Ui) {
        let a = self.alpha;
        let a0: f64 = a.iter().sum();
        ui::readout(ui, r"$\alpha$", format!("${}$", triple(&a, 2)));
        ui::readout(ui, r"$\alpha_0$", format!("${}$", num(a0, 2)));
        ui::readout(ui, r"mean $\alpha_i / \alpha_0$", format!("${}$", triple(&a.map(|v| v / a0), 3)));
        let i = self.one.min(2);
        ui::readout(ui, &format!("the chance of {} alone", i + 1), format!(r"$\mathrm{{Beta}}({}, {})$", num_short(a[i], 3), num_short(a0 - a[i], 3)));
        let near = self.near_edge();
        ui::readout(ui, &format!("chance of a share below ${}$", num(NEAR, 2)), format!("${}$", num_sig(near, 3)));
        let shown = self.draws_landed();
        if shown > 0 && self.tour.is_none() {
            let k = self.draws[..shown].iter().filter(|d| d.x.iter().any(|v| *v < NEAR)).count();
            ui::readout(ui, "in these draws", format!("{} of {}", num_count(k), num_count(shown)));
        }
    }

    fn numbers_belief(&mut self, ui: &mut egui::Ui) {
        let a = self.alpha;
        let a0: f64 = a.iter().sum();
        ui::readout(ui, "prior", format!("${}$", alpha_name(&a)));
        ui::readout(ui, "prior's mean", format!("${}$", triple(&a.map(|v| v / a0), 3)));
        let c = self.counts_seen();
        let k: f64 = c.iter().sum();
        ui::readout(ui, "rolls seen", format!("${}$", triple(&c, 0)));
        if k > 0.0 {
            ui::readout(ui, "their shares", format!("${}$", triple(&c.map(|v| v / k), 3)));
        }
        let post = self.posterior();
        let p0: f64 = post.iter().sum();
        ui::readout(ui, "posterior", format!("${}$", alpha_name(&post)));
        ui::readout(ui, "posterior's mean", format!("${}$", triple(&post.map(|v| v / p0), 3)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An experiment as its button sets it up, run to its end.
    fn run(k: usize) -> Multi {
        let mut s = Multi::create();
        s.set_up(k);
        s.settle();
        s
    }

    fn mean(x: &[f64]) -> f64 {
        crate::math::stats::mean(x)
    }

    /// The samples' counts of outcome i (as counted).
    fn counts_of(s: &Multi, i: usize) -> Vec<f64> {
        s.tables[..s.samples()].iter().map(|t| merged_counts(*t, s.merge)[i]).collect()
    }

    /// The captions of the "things to try", held to account.
    #[test]
    fn the_experiments_show_what_their_captions_say() {
        // a fair die in pairs: 1 891 tables, 5.4 % beyond 5.99, the sum's mean exactly 2;
        // in these 600 samples 40 beyond (6.7 %)
        let mut s = run(0);
        assert!(s.layer == Layer::Rolls && s.tab() == Tab::Chi && s.n == 60 && s.die == FAIR && !s.merge);
        let e = s.exact().expect("a sum");
        assert_eq!((e.tables, e.df, num(e.crit, 2), num(100.0 * e.tail, 1)), (1891, 2, "5.99".to_string(), "5.4".to_string()));
        assert!((e.mean - 2.0).abs() < 1e-9, "{}", e.mean);
        let sums = s.sums();
        let beyond = sums.iter().filter(|v| **v > e.crit + 1e-9).count();
        assert_eq!((sums.len(), beyond, num(100.0 * beyond as f64 / 600.0, 1)), (600, 40, "6.7".to_string()));
        // the first sample's rolls begin at a corner
        let w = walk(&s.first);
        assert_eq!(w.len(), 60);
        assert!([(0.5, H), (0.0, 0.0), (1.0, 0.0)].iter().any(|c| (c.0 - w[0].0).abs() < 1e-12 && (c.1 - w[0].1).abs() < 1e-12));

        // a loaded die: the point half way up, the count of 3 binomial(60, 0.2): 12 and 9.6;
        // in the samples 11.97 and 10.54
        let s = run(1);
        assert!(s.die == LOADED && s.tab() == Tab::One && s.one == 2);
        let (x, y) = place(s.die);
        assert!((y / H - 0.5).abs() < 1e-12 && x < 0.5);
        let c3 = counts_of(&s, 2);
        assert_eq!([num(60.0 * 0.2, 0), num(60.0 * 0.2 * 0.8, 1)], ["12", "9.6"]);
        assert_eq!([num(mean(&c3), 2), num(crate::math::stats::variance(&c3), 2)], ["11.97", "10.54"]);

        // more of one, fewer of another: −9 and −0.65; in the samples −8.93 and −0.63
        let s = run(2);
        assert!(s.tab() == Tab::Pair && s.pair == 0 && s.die == LOADED);
        let (c1, c2) = (counts_of(&s, 0), counts_of(&s, 1));
        let corr = -(0.5f64 * 0.3 / (0.5 * 0.7)).sqrt();
        assert_eq!([num(-60.0 * 0.5 * 0.3, 0), num(corr, 2)], ["−9", "−0.65"]);
        assert_eq!([num(crate::math::stats::covariance(&c1, &c2), 2), num(crate::math::stats::correlation(&c1, &c2), 2)], ["−8.93", "−0.63"]);
        // and the samples lean down: their least-squares slope is negative, near −0.6
        let slope = crate::math::stats::covariance(&c1, &c2) / crate::math::stats::variance(&c1);
        assert!((slope + 0.6).abs() < 0.05, "{slope}");

        // a Dirichlet's tour: 1, then 10, then 0.3; at 0.3 a share below 0.05 has chance
        // 76 % (flat 28 %, at 10 2.4e-6); 386 of these 500 draws have one
        let mut s = Multi::create();
        s.set_up(3);
        assert!(s.layer == Layer::Dirichlet && s.tour == Some(0.0) && s.draws_landed() == MOST_DRAWS);
        for (t, a) in [(1.0, 1.0), (4.5, 10.0), (7.6, 0.3)] {
            assert!((tour_alpha(t) - a).abs() < 1e-9, "{t}");
        }
        let mut s = run(3);
        assert_eq!(s.alpha_shown(), [0.3; 3]);
        assert_eq!(num(100.0 * s.near_edge(), 0), "76");
        assert_eq!([num(100.0 * some_share_below([1.0; 3], NEAR), 0), num_sig(some_share_below([10.0; 3], NEAR), 2)], ["28", r"2.4 \times 10^{-6}"]);
        let near = s.draws.iter().filter(|d| d.x.iter().any(|v| *v < NEAR)).count();
        assert_eq!((s.draws_landed(), near), (500, 386));

        // a belief: Dir(2, 2, 2), 56, 25 and 19 seen, Dir(58, 27, 21), mean (0.55, 0.25, 0.20),
        // shares (0.56, 0.25, 0.19), 6/106 of the way back to the prior's mean
        let s = run(4);
        assert!(s.layer == Layer::Belief && s.alpha == [2.0; 3] && s.n == 100 && s.die == LOADED);
        assert_eq!(s.counts_seen(), [56.0, 25.0, 19.0]);
        let post = s.posterior();
        assert_eq!(post, [58.0, 27.0, 21.0]);
        assert_eq!(triple(&post.map(|v| v / 106.0), 2), "(0.55, 0.25, 0.20)");
        assert_eq!(triple(&s.counts_seen().map(|v| v / 100.0), 2), "(0.56, 0.25, 0.19)");
        for i in 0..3 {
            let (prior, seen, m) = (1.0 / 3.0, s.counts_seen()[i] / 100.0, post[i] / 106.0);
            assert!((m - (seen + (prior - seen) * 6.0 / 106.0)).abs() < 1e-12);
        }

        // merged: binomial(30, 0.5), 15 and 7.5; in the samples 15.08 and 7.68
        let s = run(5);
        assert!(s.merge && s.n == 30 && s.tab() == Tab::One && s.one == 0);
        let c1 = counts_of(&s, 0);
        assert_eq!([num(mean(&c1), 2), num(crate::math::stats::variance(&c1), 2)], ["15.08", "7.68"]);
        assert_eq!(merged_chances(s.die, true), ([0.5, 0.5, 0.0], 2));
        // every sample's merged count of "2 or 3" is what 1 leaves
        assert!(s.tables.iter().all(|t| merged_counts(*t, true)[1] == 30.0 - t[0] as f64));
    }

    /// Pearson's sum worked out over every table agrees with what scipy gives for the
    /// same enumeration, and its mean is k − 1 exactly, whatever n.
    #[test]
    fn pearsons_sum_is_worked_out_exactly() {
        let e = exact_pearson(60, &FAIR).expect("a sum");
        assert!((e.tail - 0.053_593_789_541_065_92).abs() < 1e-7 && (e.gap - 0.065_878_875_888_759_93).abs() < 1e-6, "{e:?}");
        let e = exact_pearson(60, &LOADED).expect("a sum");
        assert!((e.tail - 0.047_575_232_565_077_37).abs() < 1e-7 && (e.gap - 0.038_947_865_166_273_69).abs() < 1e-6, "{e:?}");
        let e = exact_pearson(300, &FAIR).expect("a sum");
        assert!((e.tail - 0.052_309_815_861_541_59).abs() < 1e-6 && e.tables == 45_451, "{e:?}");
        for n in [1u32, 2, 5, 17, 60, 150] {
            for q in [FAIR, LOADED, [0.8, 0.15, 0.05], [0.5, 0.5, 0.0]] {
                let e = exact_pearson(n, &q).expect("a sum");
                let k = q.iter().filter(|v| **v > 0.0).count();
                assert!((e.mean - (k - 1) as f64).abs() < 1e-8, "{n} {q:?}: {}", e.mean);
                let total = (n as usize + 1) * if k == 3 { n as usize + 2 } else { 2 } / 2;
                assert_eq!(e.tables, total);
            }
        }
        // one outcome that can come up, or no rolls: no sum
        assert!(exact_pearson(10, &[1.0, 0.0, 0.0]).is_none() && exact_pearson(0, &FAIR).is_none());
        // the two-outcome sum against the binomial's tails: beyond 3.84 is |x − 15| ≥ 6
        let e = exact_pearson(30, &[0.5, 0.5]).expect("a sum");
        let b = Dist::Binomial { n: 30, p: 0.5 };
        assert!((e.tail - (Law::cdf(&b, 9.0) + Law::survival(&b, 20.0))).abs() < 1e-9);
        // the curve's cumulative share for two degrees of freedom is the library's
        for x in [0.1, 1.0, 5.99, 12.0] {
            assert!((chi_cdf(2, x) - Law::cdf(&Dist::ChiSquare { df: 2.0 }, x)).abs() < 1e-12);
        }
    }

    /// The curve drawn in the triangle is where Pearson's sum of a sample equals c: its
    /// points' shares make that sum; inside it the sum is less, outside more; on an edge it
    /// lies along the edge, and at a corner it is a point.
    #[test]
    fn the_ellipse_is_where_the_sum_is_its_point() {
        let (n, c) = (60.0, chi_crit(2));
        for die in [FAIR, LOADED, [0.7, 0.2, 0.1]] {
            let sum_at = |px: f64, py: f64| {
                let x = shares_at(px, py);
                n * (0..3).map(|i| (x[i] - die[i]) * (x[i] - die[i]) / die[i]).sum::<f64>()
            };
            let (cx, cy) = place(die);
            for (px, py) in pearson_curve(die, n, c, 48) {
                assert!((sum_at(px, py) - c).abs() < 1e-9, "{die:?}");
                let (ix, iy) = (cx + 0.9 * (px - cx), cy + 0.9 * (py - cy));
                let (ox, oy) = (cx + 1.1 * (px - cx), cy + 1.1 * (py - cy));
                assert!(sum_at(ix, iy) < c && sum_at(ox, oy) > c);
            }
            // its reach in share i is √(c pᵢ (1 − pᵢ) / n): the merged interval at the end
            let reach = pearson_curve(die, n, c, 2000).iter().map(|&(_, y)| (y / H - die[0]).abs()).fold(0.0, f64::max);
            assert!((reach - (c * die[0] * (1.0 - die[0]) / n).sqrt()).abs() < 1e-5, "{reach}");
        }
        // on an edge: a stretch of the edge; at a corner: the corner
        let edge = pearson_curve([0.5, 0.5, 0.0], n, c, 64);
        assert!(edge.iter().all(|&(x, y)| shares_at(x, y)[2].abs() < 1e-12));
        assert!(edge.iter().any(|&(x, y)| (x - 0.25).abs() > 0.01 || (y - 0.5 * H).abs() > 0.01));
        let corner = pearson_curve([1.0, 0.0, 0.0], n, c, 64);
        assert!(corner.iter().all(|&(x, y)| (x - 0.5).abs() < 1e-12 && (y - H).abs() < 1e-12));
        // and the identity behind it: Pearson's sum of a table is that of its shares
        let t = [26u32, 20, 14];
        let direct = pearson(&t.map(|v| v as f64), &LOADED, 60.0);
        let (px, py) = place(t.map(|v| v as f64 / 60.0));
        let x = shares_at(px, py);
        assert!((direct - 60.0 * (0..3).map(|i| (x[i] - LOADED[i]).powi(2) / LOADED[i]).sum::<f64>()).abs() < 1e-9);
    }

    /// The tables made from two numbers each are the multinomial: on an even grid of the
    /// two numbers the share of each table is its chance, and so are the covariances.
    #[test]
    fn the_cloud_is_the_multinomial() {
        for (n, p) in [(7u32, LOADED), (12, FAIR), (9, [0.6, 0.0, 0.4]), (5, [0.05, 0.9, 0.05])] {
            let law = laws::Multinomial::new(n, &p);
            let m = 1500;
            let mut seen = std::collections::HashMap::new();
            for i in 0..m {
                for j in 0..m {
                    let u = [(i as f64 + 0.5) / m as f64, (j as f64 + 0.5) / m as f64];
                    *seen.entry(table(n, p, u)).or_insert(0.0) += 1.0 / (m * m) as f64;
                }
            }
            let mut total = 0.0;
            for (t, share) in &seen {
                assert_eq!(t.iter().sum::<u32>(), n);
                assert!((share - law.prob(t)).abs() < 3e-3, "{n} {p:?} {t:?}: {share} {}", law.prob(t));
                total += law.prob(t);
            }
            // (the grid's rows are 1/1500 apart: a count of 1 rarer than that may be missed)
            assert!(total > 1.0 - 1e-3, "every table with a chance worth counting is made: {total}");
        }
        // the binomial at u: P(X ≤ k − 1) < u ≤ P(X ≤ k)
        for (n, p) in [(60u32, 0.2), (60, 0.8), (300, 0.5), (1, 0.3), (40, 0.0), (40, 1.0)] {
            let law = Dist::Binomial { n, p };
            for u in [1e-9, 0.01, 0.3, 0.5, 0.77, 0.999_999] {
                let k = binomial_at(n, p, u) as f64;
                assert!(Law::cdf(&law, k) >= u - 1e-12 && (k == 0.0 || Law::cdf(&law, k - 1.0) < u + 1e-12), "{n} {p} {u}: {k}");
            }
        }
    }

    /// The covariance and the line of means the second chart draws are exact: summed
    /// over every table of the multinomial.
    #[test]
    fn more_of_one_means_fewer_of_another() {
        let (n, p) = (20u32, LOADED);
        let law = laws::Multinomial::new(n, &p);
        let mut cov = 0.0;
        let mut by_x1 = vec![(0.0f64, 0.0f64); n as usize + 1];
        for a in 0..=n {
            for b in 0..=n - a {
                let t = [a, b, n - a - b];
                let pr = law.prob(&t);
                cov += pr * (a as f64 - n as f64 * p[0]) * (b as f64 - n as f64 * p[1]);
                by_x1[a as usize].0 += pr;
                by_x1[a as usize].1 += pr * b as f64;
            }
        }
        assert!((cov + n as f64 * p[0] * p[1]).abs() < 1e-9, "{cov}");
        for (x1, (pr, sum)) in by_x1.iter().enumerate() {
            let line = (n as f64 - x1 as f64) * p[1] / (1.0 - p[0]);
            assert!((sum / pr - line).abs() < 1e-9, "{x1}");
        }
    }

    /// Merging outcomes adds their chances and leaves a multinomial (with two left, the
    /// binomial); and independent Poisson counts, given their total, are multinomial.
    #[test]
    fn merging_and_poisson_counts_give_multinomials() {
        let (n, p) = (15u32, LOADED);
        let law = laws::Multinomial::new(n, &p);
        let merged = laws::Multinomial::new(n, &[p[0], p[1] + p[2]]);
        for a in 0..=n {
            let sum: f64 = (0..=n - a).map(|b| law.prob(&[a, b, n - a - b])).sum();
            assert!((sum - merged.prob(&[a, n - a])).abs() < 1e-12);
            assert!((sum - Law::density(&Dist::Binomial { n, p: p[0] }, a as f64)).abs() < 1e-12);
        }
        let lambda = [3.0, 1.5, 0.5];
        let total: f64 = lambda.iter().sum();
        let given = laws::Multinomial::new(8, &lambda);
        for t in [[8u32, 0, 0], [4, 3, 1], [2, 2, 4], [0, 0, 8]] {
            let joint: f64 = (0..3).map(|i| Law::density(&Dist::Poisson { mean: lambda[i] }, t[i] as f64)).product();
            let sum_law = Law::density(&Dist::Poisson { mean: total }, 8.0);
            assert!((joint / sum_law - given.prob(&t)).abs() < 1e-12, "{t:?}");
        }
    }

    /// The Dirichlet as the scene makes it: its density is the library's (as a share of
    /// the flat one), and its draws, gammas divided by their sum, have the library's mean
    /// and covariance, and each share the library's beta.
    #[test]
    fn the_dirichlet_is_made_from_gammas() {
        for alpha in [[1.0, 1.0, 1.0], [0.3, 0.3, 0.3], [6.0, 3.0, 1.5], [58.0, 27.0, 21.0]] {
            let law = laws::Dirichlet::new(&alpha);
            for x in [[0.2, 0.3, 0.5], [0.9, 0.05, 0.05], FAIR] {
                assert!((ln_rel(alpha, front_of(alpha), x) - (law.ln_density(&x) - std::f64::consts::LN_2)).abs() < 1e-9);
            }
            let m = 40_000;
            let draws: Vec<Draw> = (0..m).map(|i| dirichlet_draw(alpha, 12345, i)).collect();
            for d in &draws[..50] {
                let g = d.ln_g.map(f64::exp);
                let s: f64 = g.iter().sum();
                assert!((0..3).all(|i| (d.x[i] - g[i] / s).abs() < 1e-12));
            }
            let (mean, cov) = (law.mean(), law.covariance());
            for i in 0..3 {
                let xi: Vec<f64> = draws.iter().map(|d| d.x[i]).collect();
                let sd = cov[i * 3 + i].sqrt();
                assert!((self::mean(&xi) - mean[i]).abs() < 4.0 * sd / (m as f64).sqrt(), "{alpha:?} {i}");
                assert!((crate::math::stats::variance(&xi) / cov[i * 3 + i] - 1.0).abs() < 0.05, "{alpha:?} {i}");
                // the share alone is the beta: its cumulative share at three points
                let beta = law.marginal(i);
                for q in [0.25, 0.5, 0.75] {
                    let x = Law::quantile(&beta, q);
                    let below = xi.iter().filter(|v| **v <= x).count() as f64 / m as f64;
                    assert!((below - q).abs() < 0.012, "{alpha:?} {i} {q}: {below}");
                }
            }
            let x0: Vec<f64> = draws.iter().map(|d| d.x[0]).collect();
            let x1: Vec<f64> = draws.iter().map(|d| d.x[1]).collect();
            assert!((crate::math::stats::covariance(&x0, &x1) - cov[1]).abs() < 0.08 * cov[1].abs() + 2e-5, "{alpha:?}");
        }
    }

    /// The line drawn round a Dirichlet holds 90 % of it, measured on draws it was not
    /// found from; and the shading's claims: flat is even, a peak is densest at its mean,
    /// α below 1 thins the middle and piles up at the edges.
    #[test]
    fn the_line_holds_ninety_percent() {
        let (shares, cells) = (mesh_shares(), mesh_cells());
        assert_eq!((shares.len(), cells.len()), ((MESH + 1) * (MESH + 2) / 2, MESH * MESH));
        for alpha in [[10.0, 10.0, 10.0], [0.3, 0.3, 0.3], [6.0, 3.0, 1.5], [58.0, 27.0, 21.0], [1.2, 1.0, 1.0]] {
            let field = Field::of(alpha, &shares, &cells);
            let front = front_of(alpha);
            let m = 20_000;
            let held = (0..m).filter(|&i| ln_rel(alpha, front, dirichlet_draw(alpha, 4242, i).x) >= field.level).count() as f64 / m as f64;
            assert!((held - HELD).abs() < 0.015, "{alpha:?}: {held}");
            assert!(field.ln_rel.iter().all(|v| v.is_finite()) && field.line.iter().flatten().all(|(x, y)| x.is_finite() && y.is_finite()));
        }
        // (the flat one is as dense everywhere: no line, since any nine tenths of the
        // triangle would do)
        let flat = Field::of([1.0; 3], &shares, &cells);
        assert!(flat.ln_rel.iter().all(|v| v.abs() < 1e-9) && flat.line.is_empty());
        let at = |a: f64, x: Shares| ln_rel([a; 3], front_of([a; 3]), x);
        assert!(at(10.0, FAIR) > at(10.0, [0.5, 0.25, 0.25]) && at(10.0, FAIR) > 0.0);
        assert!(at(0.3, FAIR) < 0.0 && at(0.3, [0.02, 0.49, 0.49]) > at(0.3, [0.2, 0.4, 0.4]) && at(0.3, [0.02, 0.02, 0.96]) > at(0.3, [0.02, 0.49, 0.49]));
        // the chance near an edge: exact for the flat one (the triangle a share of 0.05 in
        // from every edge has (1 − 3 × 0.05)² of the area), and as scipy integrates it
        assert!((some_share_below([1.0; 3], NEAR) - (1.0 - 0.85f64.powi(2))).abs() < 1e-9);
        assert!((some_share_below([0.3; 3], NEAR) - 0.756_910_425_830_393_6).abs() < 1e-7);
        assert!((some_share_below([10.0; 3], NEAR) - 2.432_736_544_877_301e-6).abs() < 1e-10);
    }

    /// The categorical's natural parameters, and the softmax that gives the chances back.
    #[test]
    fn the_softmax_gives_the_chances_back() {
        let fam = Family::Categorical { k: 3 };
        for p in [FAIR, LOADED, [0.01, 0.01, 0.98]] {
            let eta = fam.natural(&p);
            assert!((eta[0] - (p[0] / p[2]).ln()).abs() < 1e-12 && (eta[1] - (p[1] / p[2]).ln()).abs() < 1e-12);
            let e = [eta[0].exp(), eta[1].exp(), 1.0];
            let z: f64 = e.iter().sum();
            let back = fam.usual(&eta);
            assert!((0..3).all(|i| (back[i] - p[i]).abs() < 1e-12 && (e[i] / z - p[i]).abs() < 1e-12));
        }
        assert!(fam.natural(&[0.5, 0.5, 0.0]).iter().any(|e| !e.is_finite()));
    }

    /// The triangle's coordinates: the corners, a share as a height, and the nearest
    /// point of the triangle for a hand dragged outside it.
    #[test]
    fn the_triangle_reads_as_chances() {
        assert_eq!(place([1.0, 0.0, 0.0]), (0.5, H));
        assert_eq!(place([0.0, 1.0, 0.0]), (0.0, 0.0));
        assert_eq!(place([0.0, 0.0, 1.0]), (1.0, 0.0));
        for x in [LOADED, FAIR, [0.1, 0.6, 0.3]] {
            let (a, b) = place(x);
            let back = shares_at(a, b);
            assert!((0..3).all(|i| (back[i] - x[i]).abs() < 1e-12));
            // each share is the height above the side facing its corner, over H
            for i in 0..3 {
                let (fa, fb) = place(foot(x, i));
                let height = ((a - fa).powi(2) + (b - fb).powi(2)).sqrt();
                assert!((height / H - x[i]).abs() < 1e-12, "{x:?} {i}");
                assert!(foot(x, i)[i] == 0.0);
            }
            let y = onto_triangle(x);
            assert!((0..3).all(|i| (y[i] - x[i]).abs() < 1e-12));
        }
        for x in [[1.4, -0.2, -0.2], [-0.5, 0.75, 0.75], [0.6, 0.6, -0.2], [f64::NAN, 0.0, 1.0]] {
            let y = onto_triangle(x);
            assert!(y.iter().all(|v| *v >= 0.0) && (y.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{x:?}");
        }
        let y = onto_triangle([0.6, 0.6, -0.2]);
        assert!((y[0] - 0.5).abs() < 1e-12 && (y[1] - 0.5).abs() < 1e-12 && y[2] == 0.0);
    }

    /// A die dragged a little moves the cloud a little: each sample keeps its random
    /// numbers, and no count moves by more than one roll.
    #[test]
    fn the_cloud_follows_the_die() {
        let mut s = run(1);
        let before = s.tables.clone();
        s.die = [0.505, 0.3, 0.195];
        s.snap();
        let moved = before.iter().zip(&s.tables).filter(|(a, b)| a != b).count();
        assert!(before.iter().zip(&s.tables).all(|(a, b)| (0..3).all(|i| (a[i] as i64 - b[i] as i64).abs() <= 1)));
        assert!(moved > 0 && moved < 300, "{moved}");
        // and the same for the Dirichlet's draws as α moves a little
        let a = dirichlet_draw([2.0, 3.0, 4.0], 3, 17).x;
        let b = dirichlet_draw([2.02, 3.0, 4.0], 3, 17).x;
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 0.02), "{a:?} {b:?}");
    }

    /// Degenerate settings are told honestly and nothing is not a number: a die at a
    /// corner or on an edge, one roll, the α's at their ends, every layer.
    #[test]
    fn degenerate_cases_are_fine() {
        for die in [[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0], FAIR] {
            for n in [1usize, 2, 60, MOST_N] {
                for merge in [false, true] {
                    let mut s = run(0);
                    (s.die, s.n, s.merge) = (die, n, merge);
                    s.snap();
                    assert!(s.tables.iter().all(|t| t.iter().sum::<u32>() == n as u32));
                    let (q, k) = merged_chances(die, merge);
                    let e = s.exact();
                    assert_eq!(e.is_none(), degrees(&q, k) == 0, "{die:?} {merge}");
                    assert!(s.sums().iter().all(|v| v.is_finite()));
                    assert!(pearson_curve(die, n as f64, chi_crit(2), 32).iter().all(|(x, y)| x.is_finite() && y.is_finite()));
                }
            }
        }
        // a corner: every sample is all of one outcome, and no sum
        let mut s = run(0);
        s.die = [1.0, 0.0, 0.0];
        s.snap();
        assert!(s.tables.iter().all(|t| *t == [60, 0, 0]) && s.exact().is_none());
        // the α's at their ends, in each layer, and the tour's extremes
        for alpha in [[ALPHA_RANGE[0]; 3], [ALPHA_RANGE[1]; 3], [ALPHA_RANGE[0], ALPHA_RANGE[1], 1.0]] {
            for layer in [Layer::Dirichlet, Layer::Belief] {
                let mut s = run(4);
                s.switch(layer);
                s.alpha = alpha;
                s.settle();
                let field = s.field.as_ref().expect("a field");
                assert!(field.ln_rel.iter().all(|v| v.is_finite()) && field.level.is_finite(), "{alpha:?}");
                assert!(s.draws.iter().all(|d| d.x.iter().all(|v| v.is_finite() && *v >= 0.0) && (d.x.iter().sum::<f64>() - 1.0).abs() < 1e-9));
                assert!(some_share_below(alpha, NEAR).is_finite());
            }
        }
        assert!(tour_alpha(f64::NAN).is_finite() && tour_alpha(-5.0) == 1.0 && tour_alpha(1e9) == 0.3);
        assert_eq!(binomial_at(10, f64::NAN, 0.5), 0);
        assert!(shade_alpha(f64::NAN) == 0.0 && shade_alpha(f64::INFINITY) <= 0.7 && shade_alpha(f64::NEG_INFINITY) == 0.0);
    }

    /// The layout of every window: finite, inside the canvas, the parts in their order
    /// and clear of one another, and room for each.
    #[test]
    fn the_layout_fits_every_window() {
        let overlap = |a: Rect, b: Rect| a.0.x < b.1.x && b.0.x < a.1.x && a.0.y < b.1.y && b.0.y < a.1.y;
        for (w, h, inset) in [(1075.0, 1000.0, 0.0), (1600.0, 1000.0, 0.0), (1400.0, 760.0, 0.0), (390.0, 756.0, 44.0), (390.0, 800.0, 0.0), (578.0, 700.0, 0.0), (700.0, 500.0, 0.0), (3000.0, 2000.0, 0.0)] {
            let lay = Layout::of(Vec2::new(w, h), inset);
            assert!(!lay.compact, "{w}x{h}");
            let inside = |(a, b): Rect| a.x >= 0.0 && a.y >= inset && b.x <= w + 0.5 && b.y <= h + 0.5 && b.x >= a.x && b.y >= a.y;
            for r in [lay.tri, lay.a, lay.a_note, lay.tabs, lay.b, lay.b_note] {
                assert!(inside(r), "{w}x{h}: {r:?}");
            }
            assert!(lay.buttons.iter().all(|b| inside(*b)), "{w}x{h}");
            // the charts with their titles above and words below, clear of the triangle
            let chart = |r: Rect, note: Rect| (r.0 - Vec2::new(lay.left, lay.above), Vec2::new(r.1.x, note.1.y));
            let tri = (lay.tri.0 - Vec2::splat(20.0), lay.tri.1 + Vec2::splat(20.0));
            for (a, b) in [(chart(lay.a, lay.a_note), chart(lay.b, lay.b_note)), (tri, chart(lay.a, lay.a_note)), (tri, chart(lay.b, lay.b_note)), (lay.tabs, chart(lay.a, lay.a_note)), (lay.note, chart(lay.b, lay.b_note))] {
                assert!(!overlap(a, b), "{w}x{h}: {a:?} {b:?}");
            }
            let side = lay.tri.1.x - lay.tri.0.x;
            assert!((lay.tri.1.y - lay.tri.0.y - side * H as f32).abs() < 0.5);
            // (a small desktop window, 700 by 500, has everything in its place, only small)
            if h >= 640.0 {
                let least = if w < 640.0 { 240.0 } else { 380.0 };
                assert!(side > least, "{w}x{h}: {side}");
                for r in [lay.a, lay.b] {
                    assert!(r.1.y - r.0.y > 70.0 && r.1.x - r.0.x > 200.0, "{w}x{h}: {r:?}");
                }
            }
        }
        // too small for the charts: the triangle alone, inside
        let lay = Layout::of(Vec2::new(240.0, 180.0), 44.0);
        assert!(lay.compact && lay.tri.0.y >= 44.0 && lay.tri.1.y <= 180.5 && lay.tri.1.x <= 240.5);
    }

    /// After a change the picture glides to the new one and comes to rest exactly there,
    /// at any frame rate.
    #[test]
    fn glides_arrive_and_stop() {
        for hz in [30.0f32, 60.0, 144.0] {
            let mut s = run(1);
            s.die = [0.2, 0.2, 0.6];
            s.merge = true;
            let mut frames = 0;
            loop {
                let mut moving = s.die_look.follow(&s.die.map(|v| v as f32), 1.0 / hz, false);
                moving |= s.merge_look.follow(&[1.0], 1.0 / hz, false);
                frames += 1;
                if !moving {
                    assert_eq!(s.die_shown(), s.die);
                    assert_eq!(s.merge_shown(), 1.0);
                    break;
                }
                assert!((frames as f32) < 2.0 * hz, "still gliding after two seconds at {hz} Hz");
            }
            assert!(frames as f32 > 0.2 * hz, "arrived in {frames} frames at {hz} Hz: no glide");
        }
    }

    /// The runs come at their rates and stop where they should: the first sample's rolls
    /// over its seconds, then the samples, the draws and the belief's rolls, each without
    /// a jump.
    #[test]
    fn runs_come_at_their_rates() {
        assert!((samples_after(2.5) - 11.0).abs() < 1e-12 && (samples_after(2.5 + 1e-9) - 11.0).abs() < 1e-6);
        assert!((draws_after(2.0) - 3.0).abs() < 1e-12 && (draws_after(2.0 + 1e-9) - 3.0).abs() < 1e-6);
        assert!((rolls_after(3.0, 100) - 9.0).abs() < 1e-12 && (rolls_after(3.0 + 1e-9, 100) - 9.0).abs() < 1e-6);
        for f in [samples_after as fn(f64) -> f64, draws_after, |t| rolls_after(t, MOST_N)] {
            let mut last = f(0.0);
            for i in 1..4000 {
                let v = f(i as f64 * 0.005);
                assert!(v >= last && v - last < 0.2 * last.max(1.0) + 0.05, "{i}");
                last = v;
            }
            assert!(f(f64::NAN) == 0.0 && f(1e6).is_finite());
        }
        // the whole run of samples takes about fifteen seconds for 60 rolls
        let mut s = Multi::create();
        s.set_up(0);
        s.clock = 14.0;
        assert!(!s.finished());
        s.clock = 16.0;
        assert!(s.finished() && s.samples() == MOST_SAMPLES);
        s.clock = 1.0;
        assert_eq!(s.samples(), 0);
        assert!((s.rolls_progress().0 - 20.0).abs() < 1e-9);
    }

    /// The truth decides what comes next, and nothing else: the posterior after the
    /// rolls seen is Dirichlet(α + counts), and dragging the prior's mean keeps α₀.
    #[test]
    fn the_belief_updates_by_adding_counts() {
        let mut s = run(4);
        let c = s.counts_seen();
        assert_eq!(s.posterior(), [0, 1, 2].map(|i| s.alpha[i] + c[i]));
        assert_eq!(laws::Dirichlet::new(&s.alpha).posterior(&c).alpha, s.posterior().to_vec());
        s.set_mean([0.6, 0.3, 0.1]);
        assert!((s.alpha.iter().sum::<f64>() - 6.0).abs() < 1e-12 && (s.alpha[0] - 3.6).abs() < 1e-12);
        // the rolls one at a time: the counts after k are those of the first k
        let k = 37;
        let first = s.belief_counts(k, 0.0);
        assert_eq!(first.iter().sum::<f64>(), k as f64);
        assert_eq!(s.belief_counts(k, 0.5).iter().sum::<f64>(), k as f64 + 0.5);
    }

    /// Print the numbers behind the captions (run with --ignored --nocapture).
    #[test]
    #[ignore]
    fn explore() {
        for k in 0..TRIALS.len() {
            let mut s = run(k);
            println!("== {}", TRIALS[k].button);
            match s.layer {
                Layer::Rolls => {
                    let e = s.exact();
                    let sums = s.sums();
                    let (q, kk) = merged_chances(s.die_shown(), s.merge);
                    let crit = chi_crit(degrees(&q, kk));
                    let beyond = sums.iter().filter(|v| **v > crit + 1e-9).count();
                    println!("exact {:?}; samples {} beyond {} mean sum {:.4}", e, sums.len(), beyond, crate::math::stats::mean(&sums));
                    for i in 0..kk {
                        let xs: Vec<f64> = s.tables.iter().map(|t| merged_counts(*t, s.merge)[i]).collect();
                        println!("  outcome {i}: mean {:.3} var {:.3} (exact {:.3} {:.3})", crate::math::stats::mean(&xs), crate::math::stats::variance(&xs), s.n as f64 * q[i], s.n as f64 * q[i] * (1.0 - q[i]));
                    }
                    let xs: Vec<f64> = s.tables.iter().map(|t| t[0] as f64).collect();
                    let ys: Vec<f64> = s.tables.iter().map(|t| t[1] as f64).collect();
                    println!("  cov12 {:.3} corr {:.4}", crate::math::stats::covariance(&xs, &ys), crate::math::stats::correlation(&xs, &ys));
                    println!("  newest {:?} first {:?}", s.tables.last(), s.tables.first());
                }
                Layer::Dirichlet => {
                    let near = s.near_edge();
                    let k = s.draws.iter().filter(|d| d.x.iter().any(|v| *v < NEAR)).count();
                    println!("alpha {:?} near {:.4} draws near {} of {}", s.alpha_shown(), near, k, s.draws.len());
                    for a in [1.0, 10.0, 0.3] {
                        println!("  a={a}: exact near {:.4}", some_share_below([a; 3], NEAR));
                        let draws: Vec<Draw> = (0..MOST_DRAWS).map(|i| dirichlet_draw([a; 3], s.seed, i)).collect();
                        let k = draws.iter().filter(|d| d.x.iter().any(|v| *v < NEAR)).count();
                        let corner = draws.iter().filter(|d| d.x.iter().any(|v| *v > 0.9)).count();
                        println!("    draws near edge {k}, some share above 0.9: {corner}; P(max>0.9) exact {:.4}", 3.0 * Law::survival(&Dist::Beta { a, b: 2.0 * a }, 0.9));
                    }
                }
                Layer::Belief => {
                    println!("counts {:?} posterior {:?} mean {:?}", s.counts_seen(), s.posterior(), s.posterior().map(|v| v / s.posterior().iter().sum::<f64>()));
                }
            }
        }
    }
}

