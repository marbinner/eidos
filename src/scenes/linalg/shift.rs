//! A multiple of a matrix taken off the map: `A − cB`, with `c` on a slider. `B` is one
//! of the bench's special matrices, or an outer product whose arrows are on the picture
//! to be dragged: `ppᵀ`, an arrow times itself, or `pqᵀ`, an arrow times another.
//! What both benches share of it: the slider's state and its easing, the special
//! matrices, the arrows of an outer product, and the chart of `det(A − cB)` against
//! `c`, whose zeros are where the map goes flat (for `B = I` they are the eigenvalues
//! of `A`: the chart is then the characteristic polynomial; for an outer product it is
//! a straight line).
//!
//! The matrix on the bench is always `A − cB` itself: moving the slider by so much
//! takes that many more `B` off it, and everything the bench shows follows. `A`, the
//! matrix at `c = 0`, is what the bench's matrix plus `cB` comes to: dragging an arrow
//! of an outer product leaves it where it is.

use super::*;
use crate::scenes::stats::plot;

/// The colour of what belongs to the slider: the curve, the tracks of the arrow tips,
/// the arrow `p` of an outer product.
pub const SHIFT: Color = Color::hex(0xC8F03C);

/// The colour of the arrow that reads the input, and of the inputs it reads as 0.
pub const READS: Color = Color::hex(0xE6F7AE);

/// How far the slider goes either way.
pub const RANGE: f32 = 4.0;

/// How long an arrow of an outer product can be made.
pub const ARROW_MAX: f32 = 3.0;

/// What is taken off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Of {
    /// One of the bench's special matrices (`State::b` says which).
    #[default]
    Special,
    /// The outer product of an arrow with itself, `ppᵀ`.
    Square,
    /// The outer product of two arrows, `pqᵀ`.
    Pair,
}

/// The outer products, as the list of what can be taken off names them.
pub const OUTERS: [(&str, Of); 2] = [(r"$pp^\top$: an arrow $p$ times itself", Of::Square), (r"$pq^\top$: an arrow $p$ times another, $q$", Of::Pair)];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub on: bool,
    pub of: Of,
    /// Which special matrix is taken off (its place in the bench's list).
    pub b: usize,
    /// How many of it have been taken off.
    pub c: f32,
    /// Where `c` is on its way to, after a button: from where, and how far along (0 to 1).
    pub to: Option<(f32, f32, f32)>,
    /// The arrows of an outer product `pqᵀ` (in the plane, their third number is 0):
    /// what lands is moved along `p`, and `q` reads the input.
    pub p: Vec3,
    pub q: Vec3,
    /// Where the two arrows are on their way to, after a button: from where, to where,
    /// and how far along.
    pub arrows: Option<([Vec3; 2], [Vec3; 2], f32)>,
}

impl Default for State {
    fn default() -> State {
        // (two arrows of length 1, neither along the other nor across it)
        State { on: false, of: Of::Special, b: 0, c: 0.0, to: None, p: Vec3::new(0.8, 0.6, 0.0), q: Vec3::new(0.28, 0.96, 0.0), arrows: None }
    }
}

impl State {
    /// Send `c` to a value: it glides there.
    pub fn send(&mut self, to: f32) {
        if to.is_finite() && to != self.c {
            self.to = Some((self.c, to, 0.0));
        }
    }

    /// Send the arrows somewhere: they glide there.
    pub fn send_arrows(&mut self, p: Vec3, q: Vec3) {
        if p.is_finite() && q.is_finite() && (p, q) != (self.p, self.q) {
            self.arrows = Some(([self.p, self.q], [p, q], 0.0));
        }
    }

    /// Something of it is on its way after a button.
    pub fn moving(&self) -> bool {
        self.to.is_some() || self.arrows.is_some()
    }

    /// The arrow that reads the input: `q`, or `p` again when the arrow is taken times
    /// itself.
    pub fn reads(&self) -> Vec3 {
        if self.of == Of::Pair {
            self.q
        } else {
            self.p
        }
    }

    /// The outer product as a matrix of space (of the plane: its upper left corner):
    /// column `j` is `p` times the `j`th number of the arrow that reads.
    pub fn outer(&self) -> Mat3 {
        let reads = self.reads();
        Mat3::from_cols(self.p * reads.x, self.p * reads.y, self.p * reads.z)
    }

    /// What is taken off, as a formula names it.
    pub fn tex(&self) -> &'static str {
        match self.of {
            Of::Special => "B",
            Of::Square => r"pp^\top",
            Of::Pair => r"pq^\top",
        }
    }

    /// `c` times the dot product of the arrow that reads with `p`, as a formula names it.
    pub fn dot_tex(&self) -> &'static str {
        if self.of == Of::Pair {
            r"c\,(q \cdot p)"
        } else {
            r"c\,|p|^2"
        }
    }

    /// The chart's title, at full length and shorter.
    pub fn titles(&self) -> [&'static str; 3] {
        match (self.of, self.b) {
            (Of::Special, 0) => [r"$\det(A - cI)$: 0 at the eigenvalues of $A$", r"$\det(A - cI)$ against $c$", r"$\det(A - cI)$"],
            (Of::Special, _) => [r"$\det(A - cB)$ against $c$", r"$\det(A - cB)$", r"$\det(A - cB)$"],
            (Of::Square, _) => [r"$\det(A - c\,pp^\top)$ against $c$: a straight line", r"$\det(A - c\,pp^\top)$ against $c$", r"$\det(A - c\,pp^\top)$"],
            (Of::Pair, _) => [r"$\det(A - c\,pq^\top)$ against $c$: a straight line", r"$\det(A - c\,pq^\top)$ against $c$", r"$\det(A - c\,pq^\top)$"],
        }
    }
}

/// Move `c` and the arrows on towards where a button sent them (half a second's glide,
/// eased at both ends). Says whether anything moved: the bench then changes its own
/// matrix by what is now taken off, less what was.
pub fn advance(state: &mut State, dt: f32) -> bool {
    let step = dt.max(0.0) / 0.5;
    let mut moved = false;
    if let Some((from, to, t)) = state.to {
        let t = t + step;
        if t >= 1.0 {
            (state.c, state.to) = (to, None);
        } else {
            (state.c, state.to) = (from + (to - from) * smoothstep(t), Some((from, to, t)));
        }
        moved = true;
    }
    if let Some((from, to, t)) = state.arrows {
        let t = t + step;
        if t >= 1.0 {
            ([state.p, state.q], state.arrows) = (to, None);
        } else {
            let s = smoothstep(t);
            (state.p, state.q, state.arrows) = (from[0].lerp(to[0], s), from[1].lerp(to[1], s), Some((from, to, t)));
        }
        moved = true;
    }
    moved
}

/// Where an arrow dragged to `at` goes: to a special place if one is within `reach`.
/// The special places are the points one step from 0 along the `lines` given (unit
/// directions: an axis, an eigenvector's line), then the nearest point of such a line,
/// then length 1. Never longer than [`ARROW_MAX`].
pub fn snap(at: Vec3, lines: &[Vec3], reach: f32) -> Vec3 {
    let at = at.clamp_length_max(ARROW_MAX);
    if reach <= 0.0 || reach.is_nan() {
        return at;
    }
    let nearest = |places: &mut dyn Iterator<Item = Vec3>, reach: f32| {
        places.filter(|p| p.is_finite() && p.distance(at) <= reach).min_by(|a, b| a.distance(at).total_cmp(&b.distance(at)))
    };
    let lines: Vec<Vec3> = lines.iter().filter_map(|d| d.try_normalize()).collect();
    // (one long and along a line: a little further off still counts)
    if let Some(to) = nearest(&mut lines.iter().flat_map(|d| [*d, -*d]), 1.4 * reach) {
        return to;
    }
    if let Some(to) = nearest(&mut lines.iter().map(|d| *d * at.dot(*d)), reach) {
        return to;
    }
    match at.try_normalize() {
        Some(unit) if unit.distance(at) <= reach => unit,
        _ => at,
    }
}

/// The special matrices of the plane, each with what the list calls it: its rows.
pub const SPECIAL2: [(&str, [[f32; 2]; 2]); 9] = [
    ("the identity, $I$", [[1.0, 0.0], [0.0, 1.0]]),
    ("the quarter turn", [[0.0, -1.0], [1.0, 0.0]]),
    ("the mirror in the $x$ axis", [[1.0, 0.0], [0.0, -1.0]]),
    ("the swap of the two coordinates", [[0.0, 1.0], [1.0, 0.0]]),
    ("all ones", [[1.0, 1.0], [1.0, 1.0]]),
    ("a single 1, top left", [[1.0, 0.0], [0.0, 0.0]]),
    ("a single 1, top right", [[0.0, 1.0], [0.0, 0.0]]),
    ("a single 1, bottom left", [[0.0, 0.0], [1.0, 0.0]]),
    ("a single 1, bottom right", [[0.0, 0.0], [0.0, 1.0]]),
];

/// The special matrices of space.
pub const SPECIAL3: [(&str, [[f32; 3]; 3]); 9] = [
    ("the identity, $I$", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ("all ones", [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
    ("the cross product with $e_3$", [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ("the three coordinates moved round", [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    ("the swap of $x$ and $y$", [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ("a single 1, top left", [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ("a single 1, in the middle", [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
    ("a single 1, bottom right", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ("a single 1, first row, second column", [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
];

pub const OPT_SHIFT: bench::Control = (
    "$A - cB$: take a multiple of a matrix off",
    "A slider for $c$, and a matrix $B$ from a list: a special one, or an outer product whose arrows are on the picture to be dragged. The matrix on the bench becomes $A - cB$, where $A$ is what it was at $c = 0$, and everything the bench shows follows. The chart draws the determinant of $A - cB$ against $c$: where it crosses 0 the map is flat. With $B = I$ those places are the eigenvalues of $A$. The white dot on the chart is where $c$ is now: it can be dragged along, as the slider can.",
);

/// What taking multiples of the identity off shows, and of any other matrix.
pub const OF_IDENTITY: &str = "Taking $c$ times the identity off lowers every eigenvalue by $c$ and leaves the eigenvector lines where they are. So $A - cI$ is flat exactly when $c$ is an eigenvalue of $A$, and what it then sends to 0 is that eigenvalue's eigenvector line.";
pub const OF_ANOTHER: &str = "The determinant of $A - cB$ is a polynomial in $c$: where it is 0, the map is flat. The dashed lines are the tracks the arrow tips move along as $c$ changes.";

/// What an outer product is, what taking multiples of one off does, and the cases
/// worth finding with the arrows.
pub const OF_OUTER: &str = r"The outer product $pq^\top$ sends an input $x$ to $(q \cdot x)\,p$: the arrow $q$ reads the input, and what comes out is that many times the arrow $p$. So taking $c$ of them off moves where $x$ lands along $p$, by $-c\,(q \cdot x)$ times $p$. Inputs at right angles to $q$ land where they did, whatever $c$ is, and the determinant of $A - c\,pq^\top$ is a straight line in $c$. $pp^\top$ is the same with $q = p$. Drag the arrows by their tips, or type their numbers in; an arrow dragged close to an axis, to an eigenvector line of $A$ or to length 1 goes to it (if tips are drawn to special places).";
pub const OF_OUTER_EIGEN: &str = r"When $p$ is an eigenvector of $A$, taking $c\,pq^\top$ off moves that one eigenvalue, down by $c\,(q \cdot p)$, and leaves the others where they are. A symmetric matrix is a sum of outer products, one for each eigenvalue: the eigenvalue times $xx^\top$, for its eigenvector $x$ of length 1. Taking one of those off ($p$ that eigenvector, $pp^\top$, and $c$ its eigenvalue) takes that eigenvalue to 0 and leaves the rest of the matrix as it was. For any symmetric $A$ and any $p$, taking a positive multiple of $pp^\top$ off moves every eigenvalue down, none to below the next eigenvalue of $A$.";
pub const OF_OUTER_IDENTITY: &str = r"From the identity, with $p$ of length 1: $I - pp^\top$ drops everything onto what is at right angles to $p$, and $I - 2pp^\top$ is the mirror in it. With $q$ at right angles to $p$, $I - c\,pq^\top$ is a shear along $p$.";

/// What the buttons for the arrows of an outer product do.
pub const ARROW_BUTTONS: &str = r"The arrows' buttons: one makes the arrows 1 long, keeping their directions; and for each real eigenvalue of $A$ there is one that lays $p$ along its eigenvector, 1 long.";

/// What the key says of the slider's marks on the picture, and of an outer product's.
pub const KEY_TRACKS: &str = "lime: the determinant of $A - cB$ on the chart, and dashed, the tracks the arrow tips move along as $c$ changes";
pub const KEY_P: &str = r"the lime arrow $p$: what the outer product puts out lies along it, and so do the tracks. Drag its tip";
pub const KEY_Q: &str = r"the pale arrow $q$: it reads the input, and $pq^\top$ sends $x$ to $(q \cdot x)\,p$. Drag its tip";
pub const KEY_KEPT: [&str; 2] = [
    r"pale, dashed: the inputs at right angles to $p$, which $pp^\top$ sends to 0; solid: where they land, the same for every $c$",
    r"pale, dashed: the inputs at right angles to $q$, which $pq^\top$ sends to 0; solid: where they land, the same for every $c$",
];

/// The eigenvalues in a list: the real ones, and a complex pair as one entry.
pub fn eigen_list(eigen: &[(f64, f64)]) -> String {
    let mut said: Vec<String> = Vec::new();
    for (re, im) in eigen {
        if *im > 0.0 {
            said.push(format!(r"{} \pm {}\,i", num(*re, 2), num(*im, 2)));
        } else if *im == 0.0 {
            said.push(num(*re, 2));
        }
    }
    format!("${}$", said.join(", "))
}

/// What the panel says of an outer product taken off: each number measured on the
/// matrices themselves.
#[derive(Clone, Debug, PartialEq)]
pub struct Outer {
    /// The determinant of `A`, and of `A` less one outer product: the straight line
    /// through the two is the determinant for every `c`.
    pub det: [f64; 2],
    /// The trace of the matrix on the bench.
    pub trace: f64,
    /// The eigenvalues of `A` and of the matrix on the bench (real and imaginary parts).
    pub eigen: [Vec<(f64, f64)>; 2],
    /// `A` is symmetric.
    pub symmetric: bool,
    /// `p` is an eigenvector of `A`, for this eigenvalue.
    pub along: Option<f64>,
    /// The dot product of the arrow that reads with `p`, and with the input `v` if
    /// that is on the picture.
    pub dot: f64,
    pub reads_v: Option<f64>,
}

/// `p` is an eigenvector of a matrix that sends it to `landed`: says for which
/// eigenvalue. (`size`: of the matrix, for how near counts.)
pub fn eigenvalue_along(p: Vec3, landed: Vec3, size: f32) -> Option<f64> {
    let long = p.length_squared();
    if long < 1e-8 {
        return None;
    }
    let l = landed.dot(p) / long;
    ((landed - p * l).length() <= 2e-3 * size.max(1.0) * long.sqrt()).then_some(l as f64)
}

/// `a + b c` written out, as a formula.
fn line_tex(a: f64, b: f64) -> String {
    if b.abs() < 0.005 {
        return num(a, 2);
    }
    format!(r"{} {} {}\,c", num(a, 2), if b < 0.0 { "-" } else { "+" }, num(b.abs(), 2))
}

/// What the panel says of an outer product taken off: its read-outs, each a label and
/// a value, and a sentence under them if there is one to say.
pub fn said(state: &State, o: &Outer) -> (Vec<(String, String)>, Option<String>) {
    let (name, dot, c) = (state.tex(), state.dot_tex(), state.c as f64);
    let mut rows = vec![
        (format!(r"$\det(A - c\,{name})$, a straight line in $c$"), format!("${}$", line_tex(o.det[0], o.det[1] - o.det[0]))),
        ("eigenvalues of $A$".to_string(), eigen_list(&o.eigen[0])),
        (format!(r"eigenvalues of $A - c\,{name}$"), eigen_list(&o.eigen[1])),
        (format!(r"its trace, $\tr A - {dot}$"), format!("${}$", num(o.trace, 2))),
    ];
    if let Some(d) = o.reads_v {
        let reads = if state.of == Of::Pair { "q" } else { "p" };
        rows.push((format!(r"$v$ lands moved by $-c\,({reads} \cdot v)$ times $p$"), format!(r"${}\,p$", num(-c * d, 2))));
    }
    let note = if let Some(l) = o.along {
        Some(format!(
            r"$p$ is an eigenvector of $A$, for the eigenvalue ${}$. Only that eigenvalue moves: down by ${dot}$, to ${}$.",
            num(l, 2),
            num(l - c * o.dot, 2)
        ))
    } else if o.symmetric && state.of == Of::Square {
        Some(r"$A$ is symmetric, and stays so. A positive $c$ moves every eigenvalue down, none to below the next eigenvalue of $A$; a negative $c$ moves them up, none to above the next.".to_string())
    } else {
        None
    };
    (rows, note)
}

/// The panel's numbers for an outer product taken off.
pub fn numbers(state: &State, o: &Outer, ui: &mut egui::Ui) {
    let (rows, note) = said(state, o);
    for (label, value) in rows {
        ui::readout(ui, &label, value);
    }
    if let Some(note) = note {
        ui::note(ui, &note);
    }
}

/// The numbers of the arrows, to drag or to type: `dims` of them each. Says what the
/// arrows are to be, if one was changed.
pub fn arrows_edit(state: &State, ui: &mut egui::Ui, dims: usize) -> Option<(Vec3, Vec3)> {
    let (mut p, mut q) = (state.p, state.q);
    let row = |ui: &mut egui::Ui, name: &str, a: &mut Vec3, color: Color| {
        ui.horizontal(|ui| {
            ui.label(ui::label_text(ui, name, 13.0, Some(color), false));
            for k in 0..dims {
                ui.add(egui::DragValue::new(&mut a[k]).speed(0.01).fixed_decimals(2).range(-ARROW_MAX..=ARROW_MAX).custom_parser(super::bench::typed_number));
            }
        });
    };
    row(ui, "$p =$", &mut p, SHIFT);
    if state.of == Of::Pair {
        row(ui, "$q =$", &mut q, READS);
    }
    let (p, q) = (p.clamp_length_max(ARROW_MAX), q.clamp_length_max(ARROW_MAX));
    ((p, q) != (state.p, state.q) && p.is_finite() && q.is_finite()).then_some((p, q))
}

/// The places between `lo` and `hi` where `p` is 0: where it changes sign, and where
/// it comes down (or up) to 0 and turns back. Found on a grid of 400 steps and then
/// closed in on; in order, none twice.
pub fn roots(p: &dyn Fn(f64) -> f64, lo: f64, hi: f64) -> Vec<f64> {
    const STEPS: usize = 400;
    let x = |i: usize| lo + (hi - lo) * i as f64 / STEPS as f64;
    let values: Vec<f64> = (0..=STEPS).map(|i| p(x(i))).collect();
    let scale = values.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    let mut found: Vec<f64> = Vec::new();
    for i in 0..STEPS {
        let (a, b) = (values[i], values[i + 1]);
        if !(a.is_finite() && b.is_finite()) {
            continue;
        }
        if a == 0.0 {
            found.push(x(i));
        } else if a * b < 0.0 {
            // a change of sign: halved until it is closed in on
            let (mut left, mut right, mut at_left) = (x(i), x(i + 1), a);
            for _ in 0..60 {
                let mid = 0.5 * (left + right);
                let value = p(mid);
                if value == 0.0 {
                    (left, right) = (mid, mid);
                } else if value * at_left < 0.0 {
                    right = mid;
                } else {
                    (left, at_left) = (mid, value);
                }
            }
            found.push(0.5 * (left + right));
        } else if i > 0 && a.abs() <= values[i - 1].abs() && a.abs() <= b.abs() && a.abs() < 1e-3 * scale {
            // a dip towards 0 between two points of one sign: closed in on by thirds,
            // and counted if it gets there
            let (mut left, mut right) = (x(i - 1), x(i + 1));
            for _ in 0..80 {
                let (m1, m2) = (left + (right - left) / 3.0, right - (right - left) / 3.0);
                if p(m1).abs() < p(m2).abs() {
                    right = m2;
                } else {
                    left = m1;
                }
            }
            let at = 0.5 * (left + right);
            if p(at).abs() < 1e-9 * scale {
                found.push(at);
            }
        }
    }
    if values[STEPS] == 0.0 {
        found.push(hi);
    }
    found.dedup_by(|b, a| (*b - *a).abs() < 1e-6 * (hi - lo));
    found
}

/// The chart, in the box from `min` to `max` (logical pixels of the picture): the
/// determinant `p(c)` of `A − cB` against `c`, the places where it is 0, and where
/// `c` is now, under the first of the `titles` that fits. With `handle`, the dot at
/// `c` can be dragged along the chart: says where `c` has been dragged to, while it is.
pub fn chart(f: &mut Frame, (min, max): plot::Rect, p: &dyn Fn(f64) -> f64, c: f64, roots: &[f64], titles: &[&str], handle: Option<u32>) -> Option<f64> {
    hud_panel(f, min, max);
    let rect = (min + Vec2::new(40.0, 50.0), max - Vec2::new(14.0, 38.0));
    let range = RANGE as f64;
    // the determinant's range: what it reaches near the middle (far out, a cubic runs
    // away), 0 always in it, and a margin
    let near = (0..=120).map(|i| p(-2.5 + 5.0 * i as f64 / 120.0)).filter(|v| v.is_finite());
    let (low, high) = near.fold((0.0f64, 0.0f64), |(low, high), v| (low.min(v), high.max(v)));
    let margin = 0.12 * (high - low).max(1.0);
    let chart = plot::Plot::new(rect, [-range, range], [low - margin, high + margin]);
    let room = max.x - min.x - 20.0;
    let title = titles.iter().find(|t| f.text_size(t, 12.0).x <= room).or(titles.last())?;
    f.text_px(min + Vec2::new(10.0, 8.0), *title, 12.0, pal::TEXT, Align2::LEFT_TOP);
    let now = p(c);
    let flat = roots.iter().any(|r| (r - c).abs() < 2e-3);
    let says = if flat {
        format!("$c = {}$: the map is flat", num(c, 2))
    } else if handle.is_some() && f.text_size(&format!(r"$c = {}$: the determinant is ${}$ (drag the dot)", num(c, 2), num(now, 2)), 11.0).x <= room {
        format!(r"$c = {}$: the determinant is ${}$ (drag the dot)", num(c, 2), num(now, 2))
    } else {
        format!(r"$c = {}$: the determinant is ${}$", num(c, 2), num(now, 2))
    };
    f.text_px(min + Vec2::new(10.0, 25.0), says, 11.0, SHIFT.mix(pal::TEXT, 0.5), Align2::LEFT_TOP);
    chart.y_grid(f);
    chart.x_axis(f, "$c$", 10.5);
    chart.y_axis(f, "", 10.5);
    chart.hline(f, plot::MARKS, 0.0, 1.2, pal::DIM, false);
    chart.vline(f, plot::MARKS, c, 1.0, SHIFT.a(0.45), true);
    chart.curve(f, plot::CURVES, 161, 1.8, SHIFT, p);
    // where it is 0: a fixed number of marks at most, the rest left out
    for r in roots.iter().take(3) {
        let at = chart.at(*r, 0.0);
        if at.is_finite() && plot::within(at, chart.rect, 0.5) {
            let point = f.hud(at);
            plot::dot_batch(f, 28).push(point, 7.0, SHIFT.mix(pal::WHITE, 0.3));
            f.text_px(at + Vec2::new(0.0, 7.0), format!("${}$", num(*r, 2)), 10.0, SHIFT.mix(pal::TEXT, 0.5), Align2::CENTER_TOP);
        }
    }
    let at = chart.at(c, now.max(chart.y[0]).min(chart.y[1]));
    if !at.is_finite() {
        return None;
    }
    match handle {
        // (dragged along: only where it is across the chart counts)
        Some(id) => bench::knob(f, id, at, pal::WHITE).map(|to| chart.x_at(to.x).max(-range).min(range)),
        None => {
            let point = f.hud(at);
            plot::dot_batch(f, 29).push(point, 12.0, Color::hex(0x0D111B));
            plot::dot_batch(f, 29).push(point, 8.5, pal::WHITE);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The zeros found are the zeros there are: of polynomials whose zeros are known,
    /// those that cross and those that only touch.
    #[test]
    fn the_zeros_of_a_polynomial_are_found() {
        let close = |found: Vec<f64>, want: &[f64]| found.len() == want.len() && found.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(close(roots(&|x| (x - 1.0) * (x + 2.5), -4.5, 4.5), &[-2.5, 1.0]));
        assert!(close(roots(&|x| (x - 0.3) * (x - 0.3), -4.5, 4.5), &[0.3]), "{:?}", roots(&|x| (x - 0.3) * (x - 0.3), -4.5, 4.5));
        assert!(close(roots(&|x| x * x + 1.0, -4.5, 4.5), &[]));
        assert!(close(roots(&|x| -(x - 2.0) * (x + 1.0) * (x - 0.1), -4.5, 4.5), &[-1.0, 0.1, 2.0]));
        assert!(close(roots(&|x| (x - 2.0) * (x - 2.0) * (x + 3.0), -4.5, 4.5), &[-3.0, 2.0]));
        assert!(close(roots(&|x| 2.0 - x, -4.5, 4.5), &[2.0]));
        assert!(close(roots(&|_| 1.7, -4.5, 4.5), &[]));
        assert!(close(roots(&|x| x, -4.5, 4.5), &[0.0]));
    }

    /// What is said of taking multiples of the identity off: every eigenvalue comes
    /// down by `c`, the eigenvector lines stay, and the map is flat exactly where `c`
    /// is an eigenvalue: which is where the chart's curve is found to be 0.
    #[test]
    fn the_identity_taken_off_lowers_the_eigenvalues_and_keeps_their_lines() {
        use crate::math::maps::{Eigen2, Facts2};
        use crate::math::maps3::Facts3;
        use glam::{DMat2, DMat3, DVec3};
        let mut rng = Rng::new(15);
        let (mut two, mut three) = (0, 0);
        for _ in 0..300 {
            let c = rng.normal() as f64;
            let m = DMat2::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64 * 1.2));
            if let (Eigen2::Two { l, v }, Eigen2::Two { l: lowered, v: kept }) = (Facts2::of(m).eigen, Facts2::of(m - DMat2::IDENTITY * c).eigen) {
                two += 1;
                for k in 0..2 {
                    assert!((lowered[k] - (l[k] - c)).abs() < 1e-9 && v[k].perp_dot(kept[k]).abs() < 1e-7, "{m} {c}");
                    assert!((m - DMat2::IDENTITY * l[k]).determinant().abs() < 1e-9);
                }
                // the chart's zeros are the eigenvalues (those the slider reaches)
                let found = roots(&|x| (m - DMat2::IDENTITY * x).determinant(), -RANGE as f64, RANGE as f64);
                let within: Vec<f64> = l.iter().copied().filter(|x| x.abs() < RANGE as f64).collect();
                assert!(found.len() == within.len() && within.iter().all(|x| found.iter().any(|r| (r - x).abs() < 1e-6)), "{m}: {found:?} {l:?}");
            }
            let m = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            let (before, after) = (Facts3::of(m), Facts3::of(m - DMat3::IDENTITY * c));
            if before.eigen.pair.is_none() && after.eigen.pair.is_none() && before.eigen.real.len() == 3 && after.eigen.real.len() == 3 {
                three += 1;
                for (r, lowered) in before.eigen.real.iter().zip(&after.eigen.real) {
                    assert!((lowered.l - (r.l - c)).abs() < 1e-7 && r.along[0].cross(lowered.along[0]).length() < 1e-5, "{m} {c}");
                    assert!((m - DMat3::IDENTITY * r.l).determinant().abs() < 1e-7);
                }
            }
            // and a column of A − cB is A's column less c times B's: the tips' tracks
            let b = DMat3::from_cols_array_2d(&SPECIAL3[1].1.map(|row| row.map(f64::from))).transpose();
            assert!(((m - b * c).y_axis - (m.y_axis - b.y_axis * c)).length() < 1e-12 && b.y_axis == DVec3::ONE);
        }
        assert!(two > 80 && three > 20, "{two} {three}");
    }

    /// A button sends `c` somewhere and it gets there in half a second; and the arrows
    /// of an outer product, sent somewhere, get there too.
    #[test]
    fn the_slider_and_the_arrows_arrive_where_they_are_sent() {
        let mut state = State { on: true, c: 0.4, ..Default::default() };
        state.send(-1.3);
        let mut frames = 0;
        while state.to.is_some() {
            let before = state.c;
            assert!(advance(&mut state, 1.0 / 60.0) && state.c < before);
            frames += 1;
            assert!(frames < 100);
        }
        // (half a second, near enough)
        assert!((28..=32).contains(&frames), "{frames}");
        assert!(!state.moving() && state.c == -1.3, "{state:?}");
        assert!(!advance(&mut state, 1.0 / 60.0));
        let (p, q) = (Vec3::new(-0.6, 0.8, 0.0), Vec3::new(0.0, 1.0, 2.0));
        state.send_arrows(p, q);
        let mut frames = 0;
        while state.moving() {
            assert!(advance(&mut state, 1.0 / 60.0) && state.p.is_finite() && state.q.is_finite());
            frames += 1;
            assert!(frames < 100);
        }
        assert!((28..=32).contains(&frames) && (state.p, state.q) == (p, q) && state.c == -1.3, "{frames} {state:?}");
        // sent to where they are, nothing sets out
        state.send_arrows(p, q);
        state.send(-1.3);
        assert!(!state.moving());
        // every special matrix has a name that is set as it should be, and no two are one
        for (i, (name, rows)) in SPECIAL2.iter().enumerate() {
            assert!(crate::typeset::inspect(name).error.is_none() && crate::headless::mathlint::lint("linmap2", name).is_empty(), "{name}");
            assert!(SPECIAL2[..i].iter().all(|o| o.0 != *name && o.1 != *rows));
        }
        for (i, (name, rows)) in SPECIAL3.iter().enumerate() {
            assert!(crate::typeset::inspect(name).error.is_none() && crate::headless::mathlint::lint("linmap3", name).is_empty(), "{name}");
            assert!(SPECIAL3[..i].iter().all(|o| o.0 != *name && o.1 != *rows));
        }
        let mut texts = vec![
            OPT_SHIFT.0,
            OPT_SHIFT.1,
            OF_IDENTITY,
            OF_ANOTHER,
            OF_OUTER,
            OF_OUTER_EIGEN,
            OF_OUTER_IDENTITY,
            ARROW_BUTTONS,
            KEY_TRACKS,
            KEY_P,
            KEY_Q,
            KEY_KEPT[0],
            KEY_KEPT[1],
            OUTERS[0].0,
            OUTERS[1].0,
        ];
        for of in [Of::Special, Of::Square, Of::Pair] {
            for b in 0..2 {
                texts.extend(State { of, b, ..Default::default() }.titles());
            }
        }
        for text in texts {
            assert!(crate::typeset::inspect(text).error.is_none() && crate::headless::mathlint::lint("linmap2", text).is_empty(), "{text}");
        }
    }

    fn outer64(p: glam::DVec3, q: glam::DVec3) -> glam::DMat3 {
        glam::DMat3::from_cols(p * q.x, p * q.y, p * q.z)
    }

    fn random3(rng: &mut Rng) -> glam::DVec3 {
        glam::DVec3::new(rng.normal() as f64, rng.normal() as f64, rng.normal() as f64)
    }

    /// What is said of an outer product: `pqᵀ` sends `x` to `(q·x) p`, so taking `c` of
    /// them off moves where `x` lands along `p` by `−c (q·x)`, and not at all if `x`
    /// is at right angles to `q`; the determinant of `A − c pqᵀ` is the straight line
    /// through the two values the panel measures, the trace is down by `c (q·p)`, and
    /// the chart finds the one place where the map is flat. In the plane and in space,
    /// for an arrow times itself and times another.
    #[test]
    fn an_outer_product_taken_off_moves_what_lands_along_p() {
        use glam::{DMat2, DMat3, DVec3};
        let mut rng = Rng::new(21);
        let mut flats = 0;
        for round in 0..400 {
            let (pair, plane) = (round % 2 == 0, round % 4 < 2);
            let mut state = State { of: if pair { Of::Pair } else { Of::Square }, ..Default::default() };
            let arrow = |rng: &mut Rng| Vec3::new(rng.normal(), rng.normal(), if plane { 0.0 } else { rng.normal() });
            (state.p, state.q) = (arrow(&mut rng), arrow(&mut rng));
            let (p, q) = (state.p.as_dvec3(), state.reads().as_dvec3());
            assert!(pair || q == p);
            let b = outer64(p, q);
            // (the matrix the bench takes off is this one, as nearly as its numbers go)
            assert!(crate::math::maps3::apart(state.outer().as_dmat3(), b) < 1e-5, "{state:?}");
            let mut a = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            if plane {
                // (a matrix of the plane, as a matrix of space that leaves the third axis alone)
                (a.z_axis, a.x_axis.z, a.y_axis.z) = (DVec3::Z, 0.0, 0.0);
            }
            let (c, x) = (rng.normal() as f64 * 1.5, random3(&mut rng) * DVec3::new(1.0, 1.0, if plane { 0.0 } else { 1.0 }));
            let m = a - b * c;
            assert!((b * x - p * q.dot(x)).length() < 1e-12);
            assert!((m * x - (a * x - p * (c * q.dot(x)))).length() < 1e-12);
            let across = x - q * (q.dot(x) / q.length_squared());
            assert!(q.dot(across).abs() < 1e-12 && (m * across - a * across).length() < 1e-12);
            // the determinant: a straight line in c, through its values at c = 0 and c = 1
            let (d0, d1) = (a.determinant(), (a - b).determinant());
            assert!((m.determinant() - (d0 + c * (d1 - d0))).abs() < 1e-9 * (1.0 + d0.abs() + d1.abs()), "{round}");
            if d0.abs() > 0.05 {
                assert!((m.determinant() - d0 * (1.0 - c * q.dot(a.inverse() * p))).abs() < 1e-8 * (1.0 + d0.abs()) / d0.abs().min(1.0));
            }
            if plane {
                // (and the same of the 2 by 2 corner, which is the plane's own matrix)
                let corner = |m: DMat3| DMat2::from_cols(m.x_axis.truncate(), m.y_axis.truncate());
                assert!((corner(m).determinant() - m.determinant()).abs() < 1e-12 && (corner(a).determinant() - d0).abs() < 1e-12);
            }
            let trace = |m: DMat3| m.x_axis.x + m.y_axis.y + m.z_axis.z;
            assert!((trace(m) - (trace(a) - c * q.dot(p))).abs() < 1e-12);
            // where the chart finds the map flat: the one place the line crosses 0
            let found = roots(&|x| (a - b * x).determinant(), -RANGE as f64, RANGE as f64);
            let at = d0 / (d0 - d1);
            if (d0 - d1).abs() > 1e-3 && at.abs() < RANGE as f64 - 0.01 {
                flats += 1;
                assert!(found.len() == 1 && (found[0] - at).abs() < 1e-6, "{found:?} {at}");
            } else if at.abs() > RANGE as f64 + 0.01 {
                assert!(found.is_empty(), "{found:?} {at}");
            }
        }
        assert!(flats > 100, "{flats}");
    }

    /// What is said of eigenvalues. With `p` an eigenvector of `A`, taking `c pqᵀ` off
    /// moves that eigenvalue down by `c (q·p)` and leaves the others (and the panel
    /// knows `p` for an eigenvector). A symmetric matrix is the sum of its eigenvalues
    /// times the outer products of its unit eigenvectors, and taking one term off
    /// takes that eigenvalue to 0 and leaves the rest. And for a symmetric `A`, taking
    /// a positive multiple of `ppᵀ` off moves every eigenvalue down, none to below the
    /// next of `A`; a negative one up, none to above the next.
    #[test]
    fn an_outer_product_on_an_eigenvector_moves_that_eigenvalue_alone() {
        use crate::math::maps3::{apart, eig_sym};
        use glam::{DMat3, DVec3};
        let mut rng = Rng::new(22);
        let mut known = 0;
        for round in 0..300 {
            // a matrix with eigenvalues and eigenvectors that are known: S D S⁻¹
            let s = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            if s.determinant().abs() < 0.2 {
                continue;
            }
            let l = random3(&mut rng) * 1.5;
            let a = s * DMat3::from_diagonal(l) * s.inverse();
            let (p, q, c) = (s.x_axis * rng.range(0.5, 1.5) as f64, random3(&mut rng), rng.normal() as f64);
            let q = if round % 2 == 0 { q } else { p };
            let m = a - outer64(p, q) * c;
            let moved = l.x - c * q.dot(p);
            let size = 1.0 + crate::math::maps3::size(m).powi(3);
            assert!((m * p - p * moved).length() < 1e-9 * size, "{round}");
            for eigenvalue in [moved, l.y, l.z] {
                assert!((m - DMat3::IDENTITY * eigenvalue).determinant().abs() < 1e-8 * size, "{round} {eigenvalue}");
            }
            // (the panel's test for it, on the bench's own numbers)
            let (a32, p32) = (a.as_mat3(), p.as_vec3());
            if crate::math::maps3::size(a) < 20.0 {
                known += 1;
                let said = eigenvalue_along(p32, a32 * p32, crate::math::maps3::size(a) as f32);
                assert!(said.is_some_and(|said| (said - l.x).abs() < 1e-3 * (1.0 + crate::math::maps3::size(a))), "{said:?} {}", l.x);
                // (and an arrow well off every eigenvector is not taken for one)
                let off = (s.x_axis.normalize() + s.y_axis.normalize()).as_vec3();
                if (l.x - l.y).abs() > 0.3 && off.length() > 0.5 {
                    assert!(eigenvalue_along(off, a32 * off, crate::math::maps3::size(a) as f32).is_none(), "{round}");
                }
            }

            // a symmetric matrix: the sum of its terms, and one of them taken off
            let r = DMat3::from_cols_array(&std::array::from_fn(|_| rng.normal() as f64));
            let sym = (r + r.transpose()) * 0.5;
            let (l, x) = eig_sym(sym);
            let term = |k: usize| outer64(x[k], x[k]) * l[k];
            assert!(apart(sym, term(0) + term(1) + term(2)) < 1e-9);
            let less = sym - outer64(x[0], x[0]) * l[0];
            assert!(apart(less, term(1) + term(2)) < 1e-9 && (less * x[0]).length() < 1e-9);
            assert!((less * x[1] - x[1] * l[1]).length() < 1e-9 && (less * x[2] - x[2] * l[2]).length() < 1e-9);
            // any arrow times itself, taken off a symmetric matrix: the eigenvalues
            // move one way, and none passes the next one's old place
            let (p, c) = (random3(&mut rng), rng.normal() as f64 * 2.0);
            let (after, _) = eig_sym(sym - outer64(p, p) * c);
            for k in 0..3 {
                if c >= 0.0 {
                    assert!(after[k] <= l[k] + 1e-9 && (k == 2 || after[k] >= l[k + 1] - 1e-9), "{l:?} {after:?} {c}");
                } else {
                    assert!(after[k] >= l[k] - 1e-9 && (k == 0 || after[k] <= l[k - 1] + 1e-9), "{l:?} {after:?} {c}");
                }
            }
            // and the same in the plane (a symmetric matrix of it, the third axis left alone)
            let (flat, p2) = (
                DMat3::from_cols(DVec3::new(sym.x_axis.x, sym.x_axis.y, 0.0), DVec3::new(sym.x_axis.y, sym.y_axis.y, 0.0), DVec3::Z * 50.0),
                DVec3::new(p.x, p.y, 0.0),
            );
            let ((before, _), (after, _)) = (eig_sym(flat), eig_sym(flat - outer64(p2, p2) * c));
            assert!((before[0] - 50.0).abs() < 1e-9 && (after[0] - 50.0).abs() < 1e-9);
            if c >= 0.0 {
                assert!(after[1] <= before[1] + 1e-9 && after[1] >= before[2] - 1e-9 && after[2] <= before[2] + 1e-9);
            } else {
                assert!(after[2] >= before[2] - 1e-9 && after[2] <= before[1] + 1e-9 && after[1] >= before[1] - 1e-9);
            }
        }
        assert!(known > 150, "{known}");
    }

    /// From the identity, with `p` of length 1: `I − ppᵀ` drops everything onto what
    /// is at right angles to `p`, `I − 2ppᵀ` is the mirror in it, and with `q` at
    /// right angles to `p`, `I − c pqᵀ` is a shear along `p`.
    #[test]
    fn from_the_identity_an_outer_product_makes_a_drop_a_mirror_and_a_shear() {
        use crate::math::maps3::apart;
        use glam::DMat3;
        let mut rng = Rng::new(23);
        for _ in 0..200 {
            let p = random3(&mut rng).normalize();
            let x = random3(&mut rng);
            let across = x - p * p.dot(x);
            let (drop, mirror) = (DMat3::IDENTITY - outer64(p, p), DMat3::IDENTITY - outer64(p, p) * 2.0);
            assert!(apart(drop * drop, drop) < 1e-12 && (drop * p).length() < 1e-12 && (drop * x - across).length() < 1e-12);
            assert!(apart(mirror.transpose() * mirror, DMat3::IDENTITY) < 1e-12 && (mirror.determinant() + 1.0).abs() < 1e-12);
            assert!((mirror * p + p).length() < 1e-12 && (mirror * across - across).length() < 1e-12);
            let (q, c) = (across, rng.normal() as f64);
            let shear = DMat3::IDENTITY - outer64(p, q) * c;
            let moves = shear - DMat3::IDENTITY;
            assert!(apart(moves * moves, DMat3::ZERO) < 1e-12 && (shear.determinant() - 1.0).abs() < 1e-12);
            // (every point moves along p, and those of the plane at right angles to q stay)
            assert!((shear * x - x).cross(p).length() < 1e-12 && (shear * p - p).length() < 1e-12);
        }
    }

    /// An arrow dragged close to a special place goes to it, and nowhere else: the
    /// point one step along a line, a line, length 1; never far from where it was
    /// dragged to, never longer than an arrow may be, and left alone with no reach.
    #[test]
    fn a_dragged_arrow_goes_to_a_special_place_close_by() {
        let mut rng = Rng::new(24);
        let (mut on_point, mut on_line, mut one_long, mut free) = (0, 0, 0, 0);
        for round in 0..2000 {
            let plane = round % 2 == 0;
            let arrow = |rng: &mut Rng, long: f32| Vec3::new(rng.normal(), rng.normal(), if plane { 0.0 } else { rng.normal() }) * long;
            let lines: Vec<Vec3> = vec![Vec3::X, Vec3::Y, arrow(&mut rng, 1.0).normalize(), arrow(&mut rng, 3.0)];
            let units: Vec<Vec3> = lines.iter().map(|d| d.normalize()).collect();
            let reach = 0.06;
            // (dragged to somewhere near one of the special places, or to anywhere)
            let at = match round % 4 {
                0 => units[round / 4 % 4] * (if round % 8 == 0 { 1.0 } else { -1.0 }) + arrow(&mut rng, 0.03),
                1 => units[round / 4 % 4] * (rng.normal() * 1.2) + arrow(&mut rng, 0.02),
                2 => arrow(&mut rng, 1.0).normalize() * (1.0 + rng.normal() * 0.03),
                _ => arrow(&mut rng, 1.5),
            };
            let to = snap(at, &lines, reach);
            let held = at.clamp_length_max(ARROW_MAX);
            assert!(to.is_finite() && to.length() <= ARROW_MAX + 1e-5 && to.distance(held) <= 1.4 * reach + 1e-6, "{at} {to}");
            assert!(!plane || to.z == 0.0);
            assert_eq!(snap(at, &lines, 0.0), held);
            let point = units.iter().any(|d| to == *d || to == -*d);
            let line = units.iter().any(|d| to.cross(*d).length() < 1e-5);
            if point {
                on_point += 1;
            } else if line {
                on_line += 1;
                assert!(units.iter().all(|d| held.distance(*d) > 1.4 * reach && held.distance(-*d) > 1.4 * reach));
            } else if to != held {
                one_long += 1;
                assert!((to.length() - 1.0).abs() < 1e-5 && to.cross(held).length() < 1e-5);
            } else {
                free += 1;
                // (nothing special was within reach)
                assert!((held.length() - 1.0).abs() > reach - 1e-6 && units.iter().all(|d| (held - *d * held.dot(*d)).length() > reach - 1e-6));
            }
        }
        assert!(on_point > 200 && on_line > 200 && one_long > 200 && free > 200, "{on_point} {on_line} {one_long} {free}");
    }

    /// What the panel says of an outer product is set as it should be, whichever
    /// product it is and whatever there is to say; and the sentence about an
    /// eigenvector gives the eigenvalue it moves to.
    #[test]
    fn the_panels_words_for_an_outer_product_are_well_set() {
        for of in [Of::Square, Of::Pair] {
            for (along, symmetric, reads_v) in [(None, false, None), (Some(1.5), false, Some(0.7)), (None, true, Some(-2.0)), (Some(-0.25), true, None)] {
                let state = State { of, c: 0.8, ..Default::default() };
                let o = Outer {
                    det: [2.0, 0.7],
                    trace: 2.1,
                    eigen: [vec![(2.0, 0.0), (1.0, 0.0)], vec![(1.3, 0.4), (1.3, -0.4)]],
                    symmetric,
                    along,
                    dot: 0.5,
                    reads_v,
                };
                let (rows, note) = said(&state, &o);
                assert_eq!(rows.len(), 4 + reads_v.is_some() as usize);
                assert_eq!(note.is_some(), along.is_some() || (symmetric && of == Of::Square));
                for text in rows.iter().flat_map(|(label, value)| [label, value]).chain(&note) {
                    assert!(crate::typeset::inspect(text).error.is_none() && crate::headless::mathlint::lint("linmap2", text).is_empty(), "{text}");
                }
                assert_eq!(rows[0].1, r"$2.00 - 1.30\,c$");
                if let (Some(l), Some(note)) = (along, &note) {
                    assert!(note.contains(&format!("to ${}$", num(l - 0.8 * 0.5, 2))), "{note}");
                }
            }
        }
    }

    /// The eigenvalues are listed as they are: real ones each, a complex pair once.
    #[test]
    fn eigenvalues_are_listed_plainly() {
        assert_eq!(eigen_list(&[(2.0, 0.0), (0.5, 0.0)]), "$2.00, 0.50$");
        assert_eq!(eigen_list(&[(1.25, 0.5), (1.25, -0.5)]), r"$1.25 \pm 0.50\,i$");
        assert_eq!(eigen_list(&[(-1.0, 0.0), (0.0, 2.0), (0.0, -2.0)]), "$−1.00, 0.00 \\pm 2.00\\,i$");
        assert_eq!(line_tex(1.9, -2.31), r"1.90 - 2.31\,c");
        assert_eq!(line_tex(-0.5, 0.25), "−0.50 + 0.25\\,c");
        assert_eq!(line_tex(3.0, 0.001), "3.00");
        for text in [eigen_list(&[(1.25, 0.5), (1.25, -0.5)]), format!("${}$", line_tex(1.9, -2.31))] {
            assert!(crate::typeset::inspect(&text).error.is_none() && crate::headless::mathlint::lint("linmap2", &text).is_empty(), "{text}");
        }
    }
}
