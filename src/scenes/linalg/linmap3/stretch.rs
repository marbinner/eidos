//! The stretch layer: how much the map lengthens each direction.
//!
//! Before the map: the ball of arrows of length 1 and the three directions at right
//! angles, v₁, v₂ and v₃, that are stretched most, in between and least. After it: the
//! stretched ball they land on (an ellipsoid), with A v₁, A v₂ and A v₃ as its
//! half-axes, of lengths σ₁, σ₂ and σ₃ (the singular values) and at right angles again.
//!
//! The stretched ball is drawn to read as a solid: as a lit, see-through surface, with
//! its outline as seen from where the view is, and the three ellipses through two
//! half-axes each, brighter on the side of the ball that faces the viewer than on the
//! far side.
//!
//! The tips of the half-axes can be dragged: the length sets that singular value and
//! the direction turns the three directions they land along as one rigid frame, v₁,
//! v₂ and v₃ staying as they are.

use super::eigen::{hold, own_path};
use super::*;
use crate::scenes::stats::plot;
use glam::DQuat;

pub struct State {
    /// The tips of the half-axes can be dragged.
    handles: bool,
    /// The chart of how much the arrows of one great circle are stretched.
    chart: bool,
    /// The three directions v₁, v₂, v₃ as last drawn, in the order of their handles and
    /// pointing the way they were drawn (see [`follow_frame`]), and which singular value
    /// each carries.
    slots: Option<([DVec3; 3], [usize; 3])>,
    /// A tip being dragged.
    held: Option<Held>,
}

impl Default for State {
    fn default() -> Self {
        State { handles: true, chart: false, slots: None, held: None }
    }
}

/// The tip of a half-axis, while it is dragged: the map as Σ sₖ uₖ vₖᵀ, the v's staying,
/// the u's turning together, the dragged s following the tip.
#[derive(Clone, Copy, Debug)]
struct Held {
    /// Whose handle it is.
    slot: usize,
    v: [DVec3; 3],
    u: [DVec3; 3],
    /// The half-axes' lengths, the dragged one negative once its tip has been taken
    /// through 0 (then the map turns space inside out).
    s: [f64; 3],
    /// Where the tip was last put.
    at: Vec3,
}

impl Held {
    fn map(&self) -> DMat3 {
        (0..3).fold(DMat3::ZERO, |m, k| m + maps3::outer(self.u[k] * self.s[k], self.v[k]))
    }
}

/// Handles of this layer: 40, 41 and 42, one for each half-axis.
const HANDLE: u32 = 40;
/// How far (logical pixels) a tip must be from the scene's own handles to be offered.
const CLEAR: f32 = 14.0;
/// Singular values within this share of the largest (or of 1) are as good as equal:
/// the directions they belong to are not settled by the map, and are kept as near as
/// can be to those drawn before.
const ALIKE: f64 = 1e-4;
/// The batches of lines of this layer's own (see `eigen::own`).
const OWN: u8 = 4;
/// How many points each curve of the ball is drawn with.
const ROUND: usize = 72;

/// The layer's own options: what each says, and what it does.
const OPT_HANDLES: bench::Control = (
    "drag the half-axes of the stretched ball",
    r"Drag the tip of a purple half-axis: its length sets that $\sigma$, and its direction turns the three directions $Av_1$, $Av_2$, $Av_3$ land along as one rigid frame. $v_1$, $v_2$ and $v_3$ stay as they are, and the matrix follows.",
);
const OPT_CHART: bench::Control = (
    "chart: the stretch round a great circle",
    r"How long the arrows of length 1 land, going round the circle through $v_1$ and $v_3$: every stretch the map has, from $\sigma_3$ up to $\sigma_1$, is met on the way.",
);

pub fn controls(state: &mut State, ui: &mut egui::Ui) {
    ui.indent("stretch", |ui| {
        bench::option(ui, &mut state.handles, OPT_HANDLES);
        bench::option(ui, &mut state.chart, OPT_CHART);
    });
}

/// What the layer's options do, written out (for the foot of the panel).
pub fn about(ui: &mut egui::Ui) {
    bench::about(ui, &[OPT_HANDLES, OPT_CHART]);
}

pub fn key(state: &State) -> Vec<(Color, String)> {
    let mut key = vec![
        (STRETCH, "purple: the ball of arrows of length 1 (thin circles), and the stretched ball it lands on, a see-through solid".to_string()),
        (STRETCH, r"$v_1$, $v_2$, $v_3$: the three directions at right angles that land at right angles; where they land are the stretched ball's half-axes, $\sigma_1$, $\sigma_2$ and $\sigma_3$ long. The ellipses through two half-axes each are where the circles through two of $v_1$, $v_2$, $v_3$ land (fainter on the far side of the ball)".to_string()),
    ];
    if state.handles {
        key.push((STRETCH, r"the purple dot at the tip of a half-axis: drag it to set that $\sigma$ and turn the half-axes together".to_string()));
    }
    if state.chart {
        key.push((
            STRETCH,
            r"the chart: how long each arrow of length 1 on the great circle through $v_1$ and $v_3$ lands, by its angle from $v_1$. Every stretch any arrow has is met on it, $\sigma_2$ and that of $v$ (the white line) among them".to_string(),
        ));
    }
    key
}

pub fn words(ui: &mut egui::Ui) {
    ui::term(ui, "Singular values:", r"$\sigma_1 \ge \sigma_2 \ge \sigma_3 \ge 0$: the half-axes of the stretched ball (an ellipsoid) the unit ball lands on. The largest and the smallest are the most and the least the map stretches any arrow, and their product is $|\det A|$.");
    ui::term(ui, "Singular vectors:", r"the directions $v_1$, $v_2$, $v_3$ at right angles whose arrows land at right angles, on the half-axes; and the directions they land along.");
    ui::term(ui, "Condition number:", r"$\sigma_1 / \sigma_3$: how much more the map stretches its most stretched direction than its least. 1 for a map that keeps shapes; without end as the map comes to squash space flat.");
    ui::term(ui, "Norm of a matrix:", "a single number for how large a matrix is. Numbers gives three often used, each worked out from the singular values.");
}

/// The three sizes of a matrix that its singular values give: the most it stretches
/// any arrow, the root of the summed squares of its entries, and their sum.
fn sizes(sigma: [f64; 3]) -> [f64; 3] {
    [sigma[0], (sigma[0] * sigma[0] + sigma[1] * sigma[1] + sigma[2] * sigma[2]).sqrt(), sigma[0] + sigma[1] + sigma[2]]
}

/// What the numbers say each of the three sizes is.
const SIZES: [(&str, &str); 3] = [
    (r"$\sigma_1$", r"the most it stretches anything: $|Av| \le \sigma_1 |v|$ for every $v$ (the spectral norm)."),
    (r"$\sqrt{\sigma_1^2 + \sigma_2^2 + \sigma_3^2}$", "the root of the summed squares of its nine entries (the Frobenius norm): the size the tags' \"away\" is measured in."),
    (r"$\sigma_1 + \sigma_2 + \sigma_3$", r"the three half-axes of the stretched ball added (the nuclear norm): the most $\tr(QA)$ can be, for $Q$ a turn, or a turn and a mirror."),
];

pub fn numbers(_: &State, ui: &mut egui::Ui, facts: &Facts3) {
    let s = facts.sigma;
    ui::readout_colored(ui, r"singular values $\sigma_1$, $\sigma_2$, $\sigma_3$", format!("${}, {}, {}$", num(s[0], 3), num(s[1], 3), num(s[2], 3)), STRETCH);
    for k in 0..3 {
        let (v, u) = (facts.v.col(k), facts.u.col(k));
        ui::readout(ui, &format!("$v_{}$, and the direction it lands along", k + 1), format!("${}, {}$", tuple(&[v.x, v.y, v.z], 2), tuple(&[u.x, u.y, u.z], 2)));
    }
    ui::readout(ui, r"$\sigma_1 / \sigma_3$ (condition number)", if facts.rank == 3 { format!("${}$", num(facts.condition(), 3)) } else { r"$\infty$".to_string() });
    ui::readout(ui, r"$\sigma_1 \sigma_2 \sigma_3 = |\det A|$", format!("${}$", num(s[0] * s[1] * s[2], 3)));
    ui::note(ui, "Three sizes of the matrix, from its singular values:");
    for ((name, says), value) in SIZES.iter().zip(sizes(s)) {
        ui::readout(ui, name, format!("${}$", num(value, 3)));
        ui::note(ui, says);
    }
    let g = facts.m.transpose() * facts.m;
    ui::note(ui, r"The lengths of the columns and the angles between them are what $A^\top A$ holds: its entries are the dot products of the columns.");
    ui::equation(ui, &format!(r"A^\top A = {}", bmatrix(&[[g.x_axis.x, g.y_axis.x, g.z_axis.x], [g.x_axis.y, g.y_axis.y, g.z_axis.y], [g.x_axis.z, g.y_axis.z, g.z_axis.z]], 2)));
}

// ----- the frame of directions, from one frame to the next -------------------------------

/// The orders in which three things can be put.
const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

/// The directions v₁, v₂, v₃ (the columns of `v`, with singular values `sigma`) as they
/// are to be drawn, carrying on from those drawn `before`: in the order that keeps each
/// nearest the one in its place before, each pointing the way that one did, and, among
/// directions whose singular values are as good as equal (so that any arrows of their
/// line or plane would do), the arrows of it nearest to those before. With which
/// singular value each place carries.
fn follow_frame(before: Option<[DVec3; 3]>, v: DMat3, sigma: [f64; 3]) -> ([DVec3; 3], [usize; 3]) {
    let found = [v.col(0), v.col(1), v.col(2)];
    let Some(was) = before.filter(|w| w.iter().all(|e| e.is_finite())) else { return (found, [0, 1, 2]) };
    let fits = |o: &[usize; 3]| (0..3).map(|j| found[o[j]].dot(was[j]).abs()).sum::<f64>();
    let order = ORDERS.iter().copied().max_by(|a, b| fits(a).total_cmp(&fits(b))).unwrap_or([0, 1, 2]);
    let mut drawn: [DVec3; 3] = std::array::from_fn(|j| found[order[j]]);
    // the places whose singular values are as good as equal, as groups
    let alike = |a: usize, b: usize| (sigma[a] - sigma[b]).abs() <= ALIKE * sigma[0].max(1.0);
    let places_of = |k: usize| (0..3).find(|j| order[*j] == k).unwrap_or(k);
    if alike(0, 1) && alike(1, 2) {
        // every direction is stretched alike: the frame before will do as it is
        drawn = was;
    } else {
        for (a, b) in [(0, 1), (1, 2)] {
            if alike(a, b) {
                // a plane of directions stretched alike: its two arrows nearest those before
                let (p, q) = (places_of(a), places_of(b));
                let (s, t) = (drawn[p], drawn[q]);
                let m = [[was[p].dot(s), was[p].dot(t)], [was[q].dot(s), was[q].dot(t)]];
                let side = if m[0][0] * m[1][1] - m[0][1] * m[1][0] < 0.0 { -1.0 } else { 1.0 };
                // (the orthogonal matrix nearest to m is m plus its cofactors, scaled)
                let near = [[m[0][0] + side * m[1][1], m[0][1] - side * m[1][0]], [m[1][0] - side * m[0][1], m[1][1] + side * m[0][0]]];
                let scale = near[0][0].hypot(near[0][1]);
                if scale > 1e-9 {
                    drawn[p] = (s * near[0][0] + t * near[0][1]) / scale;
                    drawn[q] = (s * near[1][0] + t * near[1][1]) / scale;
                }
            }
        }
    }
    for j in 0..3 {
        if drawn[j].dot(was[j]) < 0.0 {
            drawn[j] = -drawn[j];
        }
    }
    (drawn, order)
}

// ----- the outline of the stretched ball ------------------------------------------------------

/// What the ball A(unit ball) looks like from `eye` (a point of the same space): the
/// points x of the unit sphere that A sends to its outline are those with
/// x · g = det A, g = adj(A) eye (for an invertible A, x · A⁻¹eye = 1: the circle of
/// the sphere seen from A⁻¹eye; written with the adjugate so that a flat ball has one
/// too). A point x of the sphere lands on the side facing the eye when (x · g − det A)
/// has the sign of det A.
#[derive(Clone, Copy, Debug)]
struct Seen {
    /// g / |g|, and det A / |g|.
    normal: DVec3,
    height: f64,
    /// The sign of det A (0 for a flat ball, which has no far side).
    side: f64,
}

impl Seen {
    fn of(a: DMat3, eye: DVec3) -> Option<Seen> {
        let g = cofactors(a).transpose() * eye;
        let det = a.determinant();
        let length = g.length();
        // (a ball squashed onto a line or a point, or all but, has no outline worth the
        // name: what g there is then is rounding; and an eye inside the ball sees none)
        if length.partial_cmp(&(1e-6 * maps3::size(a).powi(2).max(1e-12) * eye.length())) != Some(std::cmp::Ordering::Greater) || det.abs() >= length {
            return None;
        }
        Some(Seen { normal: g / length, height: det / length, side: if det == 0.0 { 0.0 } else { det.signum() } })
    }

    /// How far a point x of the unit sphere lands on the side facing the eye: above 0
    /// if it does, 0 on the outline. (Everything faces the eye on a flat ball.)
    fn facing(&self, x: DVec3) -> f64 {
        if self.side == 0.0 {
            1.0
        } else {
            (x.dot(self.normal) - self.height) * self.side
        }
    }

    /// The circle of the unit sphere that lands on the outline: its centre and two arrows
    /// at right angles along it (each as long as its radius), the first towards `toward`.
    fn circle(&self, toward: DVec3) -> (DVec3, DVec3, DVec3) {
        let n = self.normal;
        let first = (toward - n * toward.dot(n)).try_normalize().unwrap_or_else(|| n.any_orthonormal_vector());
        let radius = (1.0 - self.height * self.height).max(0.0).sqrt();
        (n * self.height, first * radius, n.cross(first) * radius)
    }
}

/// A curve of the ball: points of the unit sphere, drawn where the map sends them in a
/// space, each point as bright as it faces the eye (`front` on the near side, `back` on
/// the far side, and between the two over a narrow band round the outline), in batch `k`.
#[allow(clippy::too_many_arguments)]
fn ball_curve(f: &mut Frame, k: u8, space: Space, a: Mat3, seen: Option<Seen>, points: &[DVec3], width: f32, color: Color, [front, back]: [f32; 2]) {
    let batch = super::eigen::own(f, k);
    batch.brk();
    for x in points {
        let near = seen.map_or(1.0, |s| (s.facing(*x) / 0.12 + 0.5).max(0.0).min(1.0) as f32);
        let ink = back + (front - back) * near * near * (3.0 - 2.0 * near);
        batch.push(space.at(a * x.as_vec3()), width, color.a(color.0[3] as f32 / 255.0 * ink));
    }
    batch.brk();
}

/// The circle of the unit sphere through the unit arrows `p` and `q` at right angles, at
/// height `h` along the third direction `n` (0 for a great circle).
fn sphere_ring(p: DVec3, q: DVec3, n: DVec3, h: f64) -> Vec<DVec3> {
    let r = (1.0 - h * h).max(0.0).sqrt();
    (0..=ROUND).map(|i| (i as f64 / ROUND as f64 * std::f64::consts::TAU).sin_cos()).map(|(s, c)| n * h + (p * c + q * s) * r).collect()
}

/// The outline of the ball A(unit ball) of a space as seen from the eye, as points of
/// that space: starting from the top of the picture where it can (so that its points
/// keep their places as the ball changes). None for a ball squashed onto a line or a
/// point, or one the eye is inside.
pub(super) fn outline(f: &Frame, space: Space, a: Mat3) -> Option<Vec<Vec3>> {
    let am = a.as_dmat3();
    let (centre, p, q) = Seen::of(am, (f.cam.eye - space.shift).as_dvec3())?.circle(am.transpose() * f.cam.up.as_dvec3());
    Some((0..=ROUND).map(|i| (i as f64 / ROUND as f64 * std::f64::consts::TAU).sin_cos()).map(|(sn, c)| a * (centre + p * c + q * sn).as_vec3()).collect())
}

/// The ball as one space shows it, through the map `a`: the outline seen from the eye,
/// and the three great circles through two of the directions `v`, in the batches `k`
/// (the outline's, the great circles').
#[allow(clippy::too_many_arguments)]
fn draw_ball(f: &mut Frame, k: [u8; 2], space: Space, a: Mat3, v: [DVec3; 3], width: f32, color: Color) {
    let seen = Seen::of(a.as_dmat3(), (f.cam.eye - space.shift).as_dvec3());
    own_path(f, k[0], space, &outline(f, space, a).unwrap_or_default(), width * 0.8, color.a(color.0[3] as f32 / 255.0 * 0.8));
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let third = 3 - i - j;
        ball_curve(f, k[1], space, a, seen, &sphere_ring(v[i], v[j], v[third], 0.0), width, color, [1.0, 0.25]);
    }
}

/// The cofactor matrix of `a`: its columns are the cross products of the columns of `a`,
/// and it is det A times A⁻ᵀ (where there is an inverse). Its transpose is the adjugate.
fn cofactors(a: DMat3) -> DMat3 {
    let (c0, c1, c2) = (a.x_axis, a.y_axis, a.z_axis);
    DMat3::from_cols(c1.cross(c2), c2.cross(c0), c0.cross(c1))
}

/// How many bands of latitude, and how many steps round, the surface of the stretched
/// ball is made of.
const BANDS: usize = 14;
const AROUND: usize = 28;

/// The stretched ball as a lit, see-through surface: the unit sphere's bands of latitude
/// and longitude (about `v[0]`) carried by the map, each corner with the ball's normal
/// there, which is the cofactor matrix of A times x (so that a flat ball has one too:
/// the shading is two-sided, and the normal's sign does not matter), drawn far side
/// first. Not drawn for a ball thinner than a pixel (whose slivers of triangles the
/// renderer can make a blot of).
pub(super) fn glass(f: &mut Frame, space: Space, a: DMat3, v: [DVec3; 3], color: Color) {
    let cof = cofactors(a);
    let pixel = (f.cam.world_per_px(space.at(Vec3::ZERO)) * f.px) as f64;
    let (_, s, _) = maps3::svd(a);
    if s[1].is_nan() || s[1] <= pixel {
        return;
    }
    let corner = |i: usize, j: usize| -> (Vec3, [i8; 4]) {
        let (st, ct) = (std::f64::consts::PI * i as f64 / BANDS as f64).sin_cos();
        let (sp, cp) = (std::f64::consts::TAU * j as f64 / AROUND as f64).sin_cos();
        let x = v[0] * ct + (v[1] * cp + v[2] * sp) * st;
        let n = (cof * x).as_vec3().normalize_or_zero() * 127.0;
        (space.at((a * x).as_vec3()), [n.x as i8, n.y as i8, n.z as i8, 0])
    };
    let grid: Vec<(Vec3, [i8; 4])> = (0..=BANDS).flat_map(|i| (0..=AROUND).map(move |j| (i, j))).map(|(i, j)| corner(i, j)).collect();
    let at = |i: usize, j: usize| grid[i * (AROUND + 1) + j];
    let eye = f.cam.eye;
    let mut quads: Vec<(f32, usize, usize)> = (0..BANDS).flat_map(|i| (0..AROUND).map(move |j| (i, j))).map(|(i, j)| ((at(i, j).0 + at(i + 1, j + 1).0).distance(eye), i, j)).collect();
    quads.sort_by(|p, q| q.0.total_cmp(&p.0));
    let tris = &mut f.dl.tris_alpha;
    for (_, i, j) in quads {
        let [p, q, r, t] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
        for (pos, n) in [p, q, r, p, r, t] {
            tris.vert(pos, color, n);
        }
    }
}

// ----- the handles ---------------------------------------------------------------------------

/// The map a dragged tip asks for: the dragged half-axis through `p`, as long as the
/// tip is far out along it (negative once taken through 0), its line turned there from
/// where it was the short way, and the other two half-axes turned with it, keeping their
/// lengths. Within `calm` of 0, where a small move of the tip would swing its line a
/// long way round, the line is turned only part of the way (none at all at 0), and the
/// tip lands where the pointer is taken along that line. None if the matrix is not one
/// the scene can hold.
fn dragged(held: &Held, p: DVec3, calm: f64) -> Option<(DMat3, Held)> {
    let k = held.slot;
    let mut next = *held;
    if let Some(d) = p.try_normalize() {
        let d = if d.dot(held.u[k]) < 0.0 { -d } else { d };
        let share = (p.length() / calm.max(1e-12)).min(1.0);
        let turn = DQuat::IDENTITY.slerp(DQuat::from_rotation_arc(held.u[k], d), share * share * (3.0 - 2.0 * share));
        next.u = held.u.map(|u| (turn * u).normalize());
    }
    next.s[k] = p.dot(next.u[k]);
    let m = next.map();
    (m.is_finite() && m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX as f64)).then_some((m, next))
}

/// How far from 0 (logical pixels) a dragged tip turns its line the whole way.
const CALM: f32 = 24.0;

/// The half-axes as a drag of the tip in place `slot` begins: the directions `v` as
/// drawn (each carrying the singular value `order` says), and the directions they land
/// along, from the map's own frame `u`, `fv` (so that they are at right angles even for
/// a map that squashes space).
fn grip(slot: usize, v: [DVec3; 3], order: [usize; 3], facts: &Facts3, at: Vec3) -> Held {
    // the drawn arrows in the map's own frame: v = fv R, so they land along u R
    let r = facts.v.transpose() * DMat3::from_cols(v[0], v[1], v[2]);
    let u = facts.u * r;
    Held { slot, v, u: [u.col(0), u.col(1), u.col(2)], s: order.map(|k| facts.sigma[k]), at }
}

/// Is a tip at `tip` (in space after the map) clear of the scene's own handles?
fn clear_of_handles(f: &Frame, cx: &Cx, tip: Vec3, others: &[Vec3]) -> bool {
    let Some(at) = on_screen(f, cx.now.at(tip)) else { return false };
    let mut taken: Vec<Vec3> = columns(cx.a).iter().map(|c| cx.now.at(*c)).collect();
    taken.extend([cx.was.at(cx.v), cx.now.at(cx.a * cx.v)]);
    if let Some(w) = cx.w {
        taken.extend([cx.was.at(w), cx.now.at(cx.a * w)]);
    }
    taken.extend(others.iter().map(|p| cx.now.at(*p)));
    taken.iter().filter_map(|p| on_screen(f, *p)).all(|p| (p - at).length() >= CLEAR)
}

pub fn draw(state: &mut State, f: &mut Frame, cx: &mut Cx) {
    hold(f, OWN..OWN + 4);
    if !f.ptr.down || !cx.settled || !state.handles {
        state.held = None;
    }
    let (a, was, now) = (cx.a, cx.was, cx.now);
    let facts = cx.facts.clone();
    let (v, order) = follow_frame(state.slots.map(|s| s.0), facts.v, facts.sigma);
    state.slots = Some((v, order));
    let sigma = order.map(|k| facts.sigma[k]);
    // Before the map, the unit ball, faint (its outline a circle facing the eye); after
    // it, the stretched ball as a see-through solid. (The unit ball's outline and great
    // circles have as many points in every frame, and share a batch; the stretched
    // ball's outline is missing for a needle, and has a batch of its own.)
    draw_ball(f, [OWN, OWN], was, Mat3::IDENTITY, v, 1.0, STRETCH.a(if cx.split { 0.8 } else { 0.45 }));
    glass(f, now, a.as_dmat3(), v, STRETCH.a(0.16));
    draw_ball(f, [OWN + 1, OWN + 2], now, a, v, 1.9, STRETCH);
    let tips: Vec<Vec3> = (0..3).map(|j| a * v[j].as_vec3()).collect();
    for j in 0..3 {
        let (from, to) = (v[j].as_vec3(), tips[j]);
        now.line(f, -to, to, 1.0, STRETCH.a(0.5));
        was.arrow(f, Vec3::ZERO, from, 1.4, STRETCH.a(0.7));
        cx.arrow(f, now, to, 2.3, STRETCH);
        cx.name(("singular", j), was, from, format!("$v_{}$", order[j] + 1), 12.5, STRETCH.a(0.9));
        cx.name(("sigma", j), now, to, format!(r"$\sigma_{} = {}$", order[j] + 1, num(sigma[j], 2)), 13.0, STRETCH);
    }

    // the handles: the tips of the half-axes
    let calm = (CALM * f.cam.world_per_px(now.at(Vec3::ZERO)) * f.px) as f64;
    if state.handles && cx.settled {
        match state.held {
            // (while one is held it alone is offered, where it was last put)
            Some(h) => {
                let mut p = h.at;
                if now.drag(f, HANDLE + h.slot as u32, &mut p, STRETCH) {
                    if let Some((m, next)) = dragged(&h, p.as_dvec3(), calm) {
                        cx.wish = Some(m.as_mat3());
                        state.held = Some(Held { at: p, ..next });
                    }
                }
            }
            None => {
                let mut offered: Vec<Vec3> = Vec::new();
                // (the longest first: where two tips lie together, at 0, the one offered is the longer's)
                let mut places = [0, 1, 2];
                places.sort_by(|p, q| sigma[*q].total_cmp(&sigma[*p]));
                for j in places {
                    let tip = tips[j];
                    if !clear_of_handles(f, cx, tip, &offered) {
                        continue;
                    }
                    offered.push(tip);
                    let mut p = tip;
                    if now.drag(f, HANDLE + j as u32, &mut p, STRETCH) {
                        let held = grip(j, v, order, &facts, tip);
                        state.held = Some(match dragged(&held, p.as_dvec3(), calm) {
                            Some((m, next)) => {
                                cx.wish = Some(m.as_mat3());
                                Held { at: p, ..next }
                            }
                            None => held,
                        });
                    }
                }
            }
        }
    }

    if state.chart {
        draw_chart(f, cx, v, order);
    }
}

// ----- the chart -------------------------------------------------------------------------------

/// How many points the chart's curve is drawn with.
const POINTS: usize = 121;

/// The arrow of length 1 at `degrees` from v₁ towards v₃ on the great circle through them.
fn on_circle(v1: DVec3, v3: DVec3, degrees: f64) -> DVec3 {
    let (s, c) = degrees.to_radians().sin_cos();
    v1 * c + v3 * s
}

/// The chart: for each arrow of length 1 on the great circle through v₁ and v₃, how long
/// it lands; with σ₂ and the stretch of v, which the curve meets.
fn draw_chart(f: &mut Frame, cx: &mut Cx, v: [DVec3; 3], order: [usize; 3]) {
    let facts = cx.facts.clone();
    let Some((min, max)) = super::eigen::chart_room(f, cx, Vec2::new(288.0, 196.0)) else { return };
    let (place, m) = (|k: usize| (0..3).find(|j| order[*j] == k).unwrap_or(k), facts.m);
    let (v1, v3) = (v[place(0)], v[place(2)]);
    let top = facts.sigma[0].max(1.0) * 1.3;
    let chart = plot::Plot::new((min + Vec2::new(40.0, 46.0), max - Vec2::new(12.0, 36.0)), [0.0, 180.0], [0.0, top]);
    hud_panel(f, min, max);
    chart.y_grid(f);
    chart.x_axis(f, r"angle from $v_1$ towards $v_3$ (degrees)", 11.0);
    chart.y_axis(f, "", 11.0);
    chart.title(f, r"how long each arrow of length 1 lands", 12.0);
    chart.hline(f, plot::MARKS, 1.0, 1.0, pal::DIM, true);
    chart.text(f, 180.0, 1.0, Vec2::new(-4.0, 3.0), "1: length kept", 10.5, pal::DIM, Align2::RIGHT_TOP);
    chart.hline(f, plot::MARKS, facts.sigma[1], 1.0, STRETCH.a(0.6), true);
    chart.text(f, 180.0, facts.sigma[1], Vec2::new(-4.0, -3.0), r"$\sigma_2$", 11.0, STRETCH, Align2::RIGHT_BOTTOM);
    let v_in = cx.v.as_dvec3();
    if v_in.length() > 1e-9 {
        let stretch = (m * v_in).length() / v_in.length();
        chart.hline(f, plot::MARKS, stretch, 1.2, INPUT.a(0.8), false);
        chart.text(f, 0.0, stretch, Vec2::new(4.0, -3.0), "$v$", 11.0, INPUT, Align2::LEFT_BOTTOM);
    }
    chart.curve(f, plot::CURVES, POINTS, 2.0, STRETCH, |x| (m * on_circle(v1, v3, x)).length());
    for (at, k) in [(0.0, 0), (90.0, 2)] {
        let y = facts.sigma[k];
        chart.dot(f, at, y, 7.0, STRETCH);
        chart.text(f, at, y, Vec2::new(if at == 0.0 { 6.0 } else { 0.0 }, -7.0), &format!(r"$\sigma_{}$", k + 1), 11.5, STRETCH, if at == 0.0 { Align2::LEFT_BOTTOM } else { Align2::CENTER_BOTTOM });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::{apart, rows, size};

    fn random(rng: &mut Rng, spread: f64) -> DMat3 {
        DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * spread))
    }

    fn unit(rng: &mut Rng) -> DVec3 {
        DVec3::new(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64).normalize()
    }

    /// What the key says: the half-axes drawn are where v₁, v₂, v₃ land, they are at
    /// right angles before and after, and each great circle drawn lands on an ellipse
    /// with two of them as its half-axes.
    #[test]
    fn the_half_axes_are_where_the_three_directions_land() {
        let mut rng = Rng::new(81);
        for _ in 0..100 {
            let m = random(&mut rng, 1.0);
            let facts = Facts3::of(m);
            for k in 0..3 {
                assert!((m * facts.v.col(k) - facts.u.col(k) * facts.sigma[k]).length() < 1e-9);
                for j in 0..k {
                    assert!(facts.v.col(k).dot(facts.v.col(j)).abs() < 1e-9 && facts.u.col(k).dot(facts.u.col(j)).abs() < 1e-9);
                }
            }
            let (v, u, s) = (facts.v, facts.u, facts.sigma);
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let n = 3 - i - j;
                for x in sphere_ring(v.col(i), v.col(j), v.col(n), 0.0) {
                    let q = m * x;
                    let (a, b) = (q.dot(u.col(i)) / s[i], q.dot(u.col(j)) / s[j]);
                    assert!((x.length() - 1.0).abs() < 1e-12 && (a * a + b * b - 1.0).abs() < 1e-9 && q.dot(u.col(n)).abs() < 1e-9, "{m}");
                }
            }
        }
    }

    /// The outline: the points of the sphere the outline is drawn from land where the
    /// eye's line of sight grazes the stretched ball (at right angles to its normal
    /// there), and a point of the sphere is drawn as facing the eye exactly when the
    /// eye is on the outer side of the ball's surface there. A flat ball is all front.
    #[test]
    fn the_outline_is_where_the_eye_grazes_the_ball() {
        let mut rng = Rng::new(88);
        let mut seen = 0;
        for i in 0..300 {
            let m = random(&mut rng, if i % 3 == 0 { 3.0 } else { 1.0 });
            let eye = unit(&mut rng) * 11.0;
            let Some(s) = Seen::of(m, eye) else { continue };
            seen += 1;
            let back = m.inverse();
            let (centre, p, q) = s.circle(DVec3::Z);
            for k in 0..24 {
                let x = centre + p * (k as f64 * 0.26).cos() + q * (k as f64 * 0.26).sin();
                assert!((x.length() - 1.0).abs() < 1e-9 && s.facing(x).abs() < 1e-9, "{m}");
                // the ball's outward normal at m x is m⁻ᵀ x; the line of sight is at right angles to it
                let normal = back.transpose() * x;
                assert!((eye - m * x).normalize().dot(normal.normalize()).abs() < 1e-6, "{m}");
            }
            for _ in 0..20 {
                let x = unit(&mut rng);
                let outer = (eye - m * x).dot(back.transpose() * x);
                assert!(outer * s.facing(x) >= -1e-9, "{m}: {x}");
            }
        }
        assert!(seen > 200, "{seen}");
        // the surface's shading: the cofactor matrix times x is at right angles to the
        // ball's surface at m x, whatever the rank (and the adjugate is its transpose)
        for i in 0..200 {
            let m = match i % 3 {
                0 => random(&mut rng, 1.0),
                1 => Kind3::Singular.nearest(random(&mut rng, 1.0)),
                _ => maps3::outer(unit(&mut rng), unit(&mut rng)),
            };
            let x = unit(&mut rng);
            let along = x.any_orthonormal_vector();
            for t in [along, x.cross(along)] {
                assert!((cofactors(m) * x).dot(m * t).abs() < 1e-9, "{m}");
            }
            if m.determinant().abs() > 1e-3 {
                assert!(apart(cofactors(m), m.inverse().transpose() * m.determinant()) < 1e-9 * size(m).max(1.0).powi(2));
            }
        }
        // flat: the outline is the rim, and nothing is behind
        let flat = DMat3::from_diagonal(DVec3::new(2.0, 1.0, 0.0));
        let s = Seen::of(flat, DVec3::new(3.0, 2.0, 9.0)).unwrap();
        assert!(s.side == 0.0 && s.facing(DVec3::Z) == 1.0 && s.normal.cross(DVec3::Z).length() < 1e-12);
        // a needle, a point, an eye inside: none
        assert!(Seen::of(maps3::outer(DVec3::X, DVec3::Y), DVec3::new(3.0, 2.0, 9.0)).is_none());
        assert!(Seen::of(DMat3::ZERO, DVec3::new(3.0, 2.0, 9.0)).is_none());
        assert!(Seen::of(DMat3::IDENTITY * 20.0, DVec3::new(3.0, 2.0, 9.0)).is_none());
    }

    /// Dragging the tip of a half-axis: the tip lands where it is put; the directions
    /// v₁, v₂, v₃ stay and still land at right angles; the other half-axes keep their
    /// lengths and turn with the dragged one, the short way; the singular values may
    /// pass each other (and the dragged one through 0) with no jump in the matrix.
    #[test]
    fn a_dragged_half_axis_sets_its_length_and_turns_the_frame() {
        let mut rng = Rng::new(89);
        for i in 0..300 {
            let m = if i % 10 == 0 { Kind3::Singular.nearest(random(&mut rng, 1.2)) } else { random(&mut rng, 1.2) };
            let facts = Facts3::of(m);
            let (v, order) = follow_frame(None, facts.v, facts.sigma);
            let slot = rng.below(3);
            let held = grip(slot, v, order, &facts, Vec3::ZERO);
            assert!(apart(held.map(), m) < 1e-9 * size(m).max(1.0), "{m}");
            let p = DVec3::new(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64) * 1.3;
            let calm = 0.2;
            let (n, next) = dragged(&held, p, calm).unwrap();
            // (within the calm of 0 the tip is taken along the line, turned part of the way)
            if p.length() >= calm {
                assert!((n * v[slot] - p).length() < 1e-9 * size(n).max(1.0), "{m}");
            } else {
                assert!((n * v[slot] - next.u[slot] * p.dot(next.u[slot])).length() < 1e-9 * size(n).max(1.0), "{m}");
            }
            for j in (0..3).filter(|j| *j != slot) {
                assert!(((n * v[j]).length() - (m * v[j]).length()).abs() < 1e-9 * size(m).max(1.0), "{m}");
            }
            for j in 0..3 {
                for k in 0..j {
                    assert!((n * v[j]).dot(n * v[k]).abs() < 1e-9 * size(n).max(1.0).powi(2) && next.u[j].dot(next.u[k]).abs() < 1e-12);
                }
            }
            // the frame turned the short way: by no more than a quarter turn
            assert!(next.u[slot].dot(held.u[slot]) >= -1e-12 && next.u[(slot + 1) % 3].dot(held.u[(slot + 1) % 3]) >= -1e-12 && next.u[(slot + 2) % 3].dot(held.u[(slot + 2) % 3]) >= -1e-12);
        }
        // a half-axis dragged out past the others, and in through 0: the matrix moves on evenly
        let m = DMat3::from_diagonal(DVec3::new(2.0, 1.0, 0.5));
        let facts = Facts3::of(m);
        let (v, order) = follow_frame(None, facts.v, facts.sigma);
        let slot = (0..3).find(|j| order[*j] == 2).unwrap();
        let mut held = grip(slot, v, order, &facts, Vec3::ZERO);
        let mut last = m;
        // (out from 0.5 to 3, past the other two, then back in through 0 to −1, a little
        // off the line so that it turns too)
        for k in 0..=700 {
            let along = if k <= 250 { 0.5 + 2.5 * k as f64 / 250.0 } else { 3.0 - 4.0 * (k - 250) as f64 / 450.0 };
            let p = v[slot] * along + held.u[(slot + 1) % 3] * 0.001;
            let (n, next) = dragged(&held, p, 0.2).unwrap();
            assert!(apart(n, last) < 0.03, "{n} {last}");
            assert!((n * v[slot] - p).length() < 1e-9 || p.length() < 0.2);
            (held, last) = (next, n);
        }
        assert!(last.determinant() < 0.0 && Facts3::of(last).sigma[0] > 1.0);
        // the sizes: σ₁ is the most any arrow is stretched, the second is the root of
        // the summed squares of the entries, and the third the half-axes added and the
        // most the trace of QA can be, Q keeping lengths (reached at Q = V Uᵀ)
        for _ in 0..200 {
            let m = random(&mut rng, 1.5);
            let facts = Facts3::of(m);
            let [top, root, sum] = sizes(facts.sigma);
            assert!((root - size(m)).abs() < 1e-9 && (top - (0..2000).map(|_| (m * unit(&mut rng)).length()).fold(0.0, f64::max)).abs() < 0.05 * top);
            assert!((0..2000).all(|_| (m * unit(&mut rng)).length() <= top + 1e-9));
            let trace = |q: DMat3| (q * m).x_axis.x + (q * m).y_axis.y + (q * m).z_axis.z;
            assert!((trace(facts.v * facts.u.transpose()) - sum).abs() < 1e-9, "{m}");
            // (the three half-axes of the stretched ball, added)
            assert!(((0..3).map(|k| (m * facts.v.col(k)).length()).sum::<f64>() - sum).abs() < 1e-9);
            for _ in 0..50 {
                let q = Kind3::Lengths.nearest(random(&mut rng, 1.0));
                assert!(trace(q) <= sum + 1e-9);
            }
        }
        for (name, says) in SIZES {
            assert!(crate::typeset::inspect(name).error.is_none() && crate::typeset::inspect(says).error.is_none());
        }
    }

    /// The directions keep their places and their sides from one frame to the next; and
    /// where singular values are as good as equal, the arrows drawn for them stay where
    /// they were, still directions the map sends at right angles.
    #[test]
    fn the_directions_keep_their_places() {
        let mut rng = Rng::new(90);
        // passing singular values swap names, not places
        let a = DMat3::from_diagonal(DVec3::new(2.0, 1.0, 0.5));
        let (v, order) = follow_frame(None, Facts3::of(a).v, Facts3::of(a).sigma);
        let b = DMat3::from_diagonal(DVec3::new(0.9, 1.0, 0.5));
        let (w, next) = follow_frame(Some(v), Facts3::of(b).v, Facts3::of(b).sigma);
        assert!((0..3).all(|j| w[j] == v[j]) && order == [0, 1, 2] && next == [1, 0, 2], "{w:?} {next:?}");
        // a turn, or a turn scaled: every direction alike, the frame before kept
        let turned = maps3::turn(unit(&mut rng), 0.8) * 1.3;
        let before = [DVec3::X, DVec3::Y, DVec3::Z];
        let facts = Facts3::of(turned);
        assert_eq!(follow_frame(Some(before), facts.v, facts.sigma).0, before);
        // two alike: the plane of the two is theirs, and the arrows in it nearest those before
        for _ in 0..100 {
            let (q, r) = (Kind3::Rotation.nearest(random(&mut rng, 1.0)), Kind3::Rotation.nearest(random(&mut rng, 1.0)));
            let m = q * DMat3::from_diagonal(DVec3::new(1.5, 1.5, 0.4)) * r.transpose();
            let facts = Facts3::of(m);
            let was = [r.col(0), r.col(1), r.col(2)].map(|e| (e + unit(&mut rng) * 0.05).normalize());
            let (drawn, order) = follow_frame(Some(was), facts.v, facts.sigma);
            for j in 0..3 {
                assert!((drawn[j].length() - 1.0).abs() < 1e-9 && drawn[j].dot(was[j]) > 0.9, "{m}: {drawn:?}");
                for k in 0..j {
                    assert!(drawn[j].dot(drawn[k]).abs() < 1e-9 && (m * drawn[j]).dot(m * drawn[k]).abs() < 1e-6, "{m}");
                }
                assert!(((m * drawn[j]).length() - facts.sigma[order[j]]).abs() < 1e-6);
            }
        }
        // the chart's circle: its arrows have length 1, and the curve runs from σ₁ to σ₃ and back
        let m = rows([[1.0, 2.0, 0.3], [-0.5, 0.4, 1.0], [0.2, 0.1, 0.8]]);
        let facts = Facts3::of(m);
        let (v1, v3) = (facts.v.col(0), facts.v.col(2));
        assert!(((m * on_circle(v1, v3, 0.0)).length() - facts.sigma[0]).abs() < 1e-9 && ((m * on_circle(v1, v3, 90.0)).length() - facts.sigma[2]).abs() < 1e-9);
        for k in 0..=180 {
            let l = (m * on_circle(v1, v3, k as f64)).length();
            assert!((on_circle(v1, v3, k as f64).length() - 1.0).abs() < 1e-12 && l <= facts.sigma[0] + 1e-9 && l >= facts.sigma[2] - 1e-9);
        }
        // (so, the curve being unbroken, it meets every stretch from σ₃ to σ₁: σ₂ among
        // them, and that of any arrow)
        for _ in 0..100 {
            let x = unit(&mut rng);
            let l = (m * x).length();
            assert!(l <= facts.sigma[0] + 1e-9 && l >= facts.sigma[2] - 1e-9 && facts.sigma[1] <= facts.sigma[0] && facts.sigma[1] >= facts.sigma[2]);
        }
        for (_, text) in key(&State { chart: true, ..Default::default() }) {
            assert!(crate::typeset::inspect(&text).error.is_none(), "{text}");
        }
    }
}
