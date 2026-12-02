//! Linear maps of space: the bench of `linmap2`, one dimension up.
//!
//! The visitor sets a map by dragging where the three basis arrows land, and the
//! scene says what that makes it: in a sentence, in tags for the kinds of map it is
//! (and is nearest to), and layer by layer on the picture: volumes, stretches,
//! eigenvectors, what it loses and how to undo it.
//!
//! The parts: [`words`] is the sentence and the names of the kinds; [`stretch`],
//! [`eigen`] and [`undo`] the layers, each with its drawing, its controls and its
//! numbers. The arithmetic is `crate::math::maps3`; what lies over the picture is
//! shared with the plane's bench (`super::bench`).

use super::bench::{self, Lit, Overlay, Tag as Chip};
use super::shift;
use super::spectrum;
use super::*;
use crate::math::maps3::{self, Facts3, Kind3, KINDS3};
use glam::{DMat3, DVec3, Quat};

mod eigen;
mod flow;
mod gallery;
mod moves;
mod steps;
mod stretch;
mod theorems;
mod undo;
mod words;

use steps::{on_the_way, Route};

pub const DEF: SceneDef = SceneDef {
    id: "linmap3",
    title: "Linear maps in 3D",
    group: "Linear algebra: vectors and maps",
    blurb: "Drag where the three basis arrows land and see what kind of map of space that makes: what it keeps, what it stretches, which lines and planes stay put, what it loses.",
    make: |g| Box::new(LinearMap3::new(g)),
};

// ----- the colours: one for each thing the picture shows --------------------------------

/// The three basis arrows and where they land: the columns of the matrix.
const COLUMNS: [Color; 3] = pal::AXIS;
/// The solid the unit cube becomes, and the same once space is turned inside out.
const SOLID: Color = Color::hex(0x3C6BD6);
const INSIDE_OUT: Color = Color::hex(0xC0407A);
/// The inputs: v, and the second one, w.
const INPUT: Color = pal::WHITE;
const OTHER: Color = Color::hex(0xA9B6D0);
/// A third input, when the map is set by where three arrows land.
const THIRD: Color = Color::hex(0xD9C39A);
/// The layers.
const EIGEN: Color = pal::ORANGE;
const STRETCH: Color = pal::PURPLE;
const UNDO: Color = pal::CYAN;
/// What follows the pointer: a point of the floor and where it lands.
const PROBE: Color = Color::hex(0xBFE3FF);

/// The largest entry dragging may give the matrix (typing allows the same).
const ENTRY_MAX: f32 = 100.0;

/// The scene's charts: the key each is asked for by, and what the bar of one folded
/// away says.
const CHARTS: [(&str, &str); 5] = [
    ("eigenvalues", r"the eigenvalues $\lambda$"),
    ("lands", "how long each arrow of length 1 lands"),
    ("where", "where the eigenvalues can be"),
    ("poly", r"$\det(A - xI)$ against $x$"),
    ("shift", r"$\det(A - cB)$ against $c$"),
];

/// The map the scene opens with: of no special kind, and with three eigenvector lines
/// (three real eigenvalues, about 1.65, 1.23 and 0.72).
const OPENING: Mat3 = Mat3::from_cols(Vec3::new(1.2, 0.3, 0.0), Vec3::new(0.4, 1.0, 0.3), Vec3::new(0.2, 0.2, 1.4));
/// How near (in logical pixels) a dragged tip must come to a special place to be
/// drawn to it.
const SNAP_PIXELS: f32 = 8.0;

/// The solid whose volume the map is seen to scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Cube,
    Ball,
    Dots,
}

const SHAPES: [Shape; 3] = [Shape::Cube, Shape::Ball, Shape::Dots];

impl Shape {
    fn name(self) -> &'static str {
        match self {
            Shape::Cube => "unit cube",
            Shape::Ball => "unit ball",
            Shape::Dots => "a grid of dots",
        }
    }

    /// Its volume before the map, if it has one.
    fn volume(self) -> Option<f32> {
        match self {
            Shape::Cube => Some(1.0),
            Shape::Ball => Some(4.0 / 3.0 * PI),
            Shape::Dots => None,
        }
    }
}

/// What stays as it is while a column is dragged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lock {
    Free,
    Volume,
    RightAngles,
    Shape,
    Lengths,
    Symmetric,
}

const LOCKS: [Lock; 6] = [Lock::Free, Lock::Volume, Lock::RightAngles, Lock::Shape, Lock::Lengths, Lock::Symmetric];

impl Lock {
    fn name(self) -> &'static str {
        match self {
            Lock::Free => "nothing",
            Lock::Volume => "the volume",
            Lock::RightAngles => "right angles",
            Lock::Shape => "shapes",
            Lock::Lengths => "lengths",
            Lock::Symmetric => "symmetry",
        }
    }

    fn note(self) -> &'static str {
        match self {
            Lock::Free => "Each arrow tip goes where you drag it (within the plane that faces you: turn the view to reach every place).",
            Lock::Volume => r"The tip you drag stays in a plane parallel to the other two arrows, so the box keeps its volume: $\det A$ stays what it is. Every such move is a shear.",
            Lock::RightAngles => "The other two arrows turn with the one you drag, keeping their lengths and right angles all round: the box stays a brick.",
            Lock::Shape => r"The other two arrows turn with the one you drag and take its length: $A$ stays a map that keeps lengths, times a scaling, and every solid keeps its shape.",
            Lock::Lengths => "All three arrows keep length 1 and right angles between them, and turn together: $A$ stays a rotation (or one with a mirror).",
            Lock::Symmetric => r"Entries of the other two columns change with the one you drag so that $A$ stays equal to $A^\top$: the map stays a scaling along three lines at right angles.",
        }
    }
}

fn columns(m: Mat3) -> [Vec3; 3] {
    [m.x_axis, m.y_axis, m.z_axis]
}

/// The matrix after column `j` has been dragged to `p`, with `lock` kept.
fn locked(lock: Lock, m: Mat3, j: usize, p: Vec3) -> Mat3 {
    let mut cols = columns(m);
    let old = cols[j];
    // The turn that takes the dragged arrow's old direction to its new one the short
    // way carries the other two arrows along (scaled by `scale`).
    let carried = |scale: f32| match (old.try_normalize(), p.try_normalize()) {
        (Some(from), Some(to)) => {
            let turn = Mat3::from_quat(Quat::from_rotation_arc(from, to));
            Some(columns(m).map(|c| turn * c * scale))
        }
        _ => None,
    };
    match lock {
        Lock::Free => cols[j] = p,
        Lock::Volume => {
            // the determinant is the dragged column's dot product with this arrow: the
            // tip goes to the nearest place where the determinant is what it was
            let across = cols[(j + 1) % 3].cross(cols[(j + 2) % 3]);
            cols[j] = if across.length_squared() < 1e-10 { p } else { p + across * ((m.determinant() - p.dot(across)) / across.length_squared()) };
        }
        Lock::RightAngles => {
            if let Some(turned) = carried(1.0) {
                cols = turned;
            }
            cols[j] = p;
        }
        Lock::Shape => {
            if let Some(turned) = carried(p.length() / old.length().max(1e-9)) {
                cols = turned;
            }
            cols[j] = p;
        }
        Lock::Lengths => {
            if let Some(turned) = carried(1.0) {
                cols = turned.map(|c| c.normalize_or_zero());
            }
        }
        Lock::Symmetric => {
            cols[j] = p;
            for k in (0..3).filter(|k| *k != j) {
                cols[k][j] = p[k];
            }
        }
    }
    Mat3::from_cols(cols[0], cols[1], cols[2])
}

/// A map that has what a lock keeps, near `m`: what the matrix glides to when the
/// lock is chosen.
fn fit_for(lock: Lock, m: Mat3) -> Mat3 {
    let d = m.as_dmat3();
    match lock {
        Lock::Free | Lock::Volume => m,
        Lock::RightAngles => {
            // the arrows' lengths kept, their directions made the nearest three at right angles
            let lengths = columns(m).map(|c| c.length());
            let directions = Mat3::from_cols(m.x_axis.normalize_or(Vec3::X), m.y_axis.normalize_or(Vec3::Y), m.z_axis.normalize_or(Vec3::Z));
            Kind3::Lengths.nearest(directions.as_dmat3()).as_mat3() * Mat3::from_diagonal(Vec3::from_array(lengths))
        }
        Lock::Shape => Kind3::Angles.nearest(d).as_mat3(),
        Lock::Lengths => Kind3::Lengths.nearest(d).as_mat3(),
        Lock::Symmetric => Kind3::Symmetric.nearest(d).as_mat3(),
    }
}

/// The kinds a dragged tip is drawn to. (Not the three found by a search over the
/// sphere, which cost too much to be asked sixty times a frame; where a tip lands on a
/// shear or a projection for another reason, its tag lights up all the same.)
const MAGNETS: [Kind3; 13] = [
    Kind3::Lengths,
    Kind3::Angles,
    Kind3::Volumes,
    Kind3::Identity,
    Kind3::Scaling,
    Kind3::Rotation,
    Kind3::Reflection,
    Kind3::OrthProjection,
    Kind3::Symmetric,
    Kind3::Skew,
    Kind3::Diagonal,
    Kind3::Triangular,
    Kind3::Singular,
];

/// Where a column's tip dragged to `p` goes instead, if within `reach` of it there is
/// a place that makes the map of a kind it is not yet of (two kinds, if one place does
/// for both). Otherwise `p` itself. (See `magnet` in the plane's bench.)
fn magnet(m: Mat3, j: usize, p: Vec3, reach: f32) -> Vec3 {
    if reach <= 0.0 || !p.is_finite() {
        return p;
    }
    let with = |p: Vec3| {
        let mut cols = columns(m);
        cols[j] = p;
        Mat3::from_cols(cols[0], cols[1], cols[2]).as_dmat3()
    };
    let here = with(p);
    if !here.is_finite() {
        return p;
    }
    let pull = |kinds: &[Kind3], from: Vec3| -> Option<Vec3> {
        let mut q = from;
        for _ in 0..60 {
            let before = q;
            for kind in kinds {
                q = kind.nearest(with(q)).col(j).as_vec3();
            }
            if !q.is_finite() || (q - p).length() > 2.0 * reach {
                return None;
            }
            if (q - before).length() <= 1e-7 * (1.0 + q.length()) {
                break;
            }
        }
        let m = with(q);
        let exact = 1e-5 * maps3::size(m).max(1.0);
        (m.is_finite() && (q - p).length() <= reach && kinds.iter().all(|k| k.off(m) <= exact)).then_some(q)
    };
    // (a column moved by so much is a matrix moved by as much: only a kind the map is
    // that close to can have such a place close by)
    let close: Vec<Kind3> = MAGNETS.into_iter().filter(|k| !k.is(here) && k.off(here) <= reach as f64).collect();
    let nearest = |found: Vec<(Kind3, Vec3)>| found.into_iter().min_by(|a, b| (a.1 - p).length().total_cmp(&(b.1 - p).length()));
    let Some((first, at)) = nearest(close.iter().filter_map(|k| pull(&[*k], p).map(|q| (*k, q))).collect()) else { return p };
    let both = nearest(close.iter().filter(|k| **k != first && !k.is(with(at))).filter_map(|k| pull(&[first, *k], at).map(|q| (*k, q))).collect());
    let q = both.map_or(at, |(_, q)| q);
    (q * 1e5).round() / 1e5
}

// ----- the controls: what each says, and what it does -------------------------------------
//
// (What a control does is not written under it: it comes up on hovering, and is
// written out with the rest at the foot of the panel. See `bench::Control`.)

const DRAGS: [bench::Control; 3] = [
    ("where $e_1$, $e_2$, $e_3$ land", "Drag the tips of $Ae_1$, $Ae_2$ and $Ae_3$: they are the columns of the matrix. A tip moves within the plane that faces you: turn the view to reach every place."),
    (
        "where $u$, $v$, $w$ land",
        "A linear map of space is settled by where any three arrows land, as long as they do not lie in one plane. Drag the tips of $Au$, $Av$ and $Aw$ to say where $u$, $v$ and $w$ land, or drag $u$, $v$ and $w$ themselves, their landing places staying put: the matrix follows.",
    ),
    ("the whole map", "Knobs on the picture move the map as a whole, by one simple move: a turn about a line, a mirror in a plane, a scaling or a stretch. All three columns go together."),
];
const OPT_SNAP: bench::Control = (
    "snap to special places",
    "A tip dragged close to a place where the map becomes of a kind it was not (a rotation, symmetric, one that keeps volumes, one that squashes space flat, ...) goes to that place, and the tag of that kind lights up.",
);
const OPT_INPUT: bench::Control = ("an input $v$, and where it lands", "The white dot $v$ is an arrow to try the map on: drag it. The white arrow is $Av$, where the map sends it.");
const OPT_SECOND: bench::Control =
    ("a second input $w$, and the sum $v + w$", "A second arrow to try the map on, and where the sum of the two lands: at the sum of where the two land, as for every linear map.");
const OPT_REPEAT: bench::Control = ("repeat: $Av$, $A^2v$, $A^3v$, ...", "The map applied to $v$ again and again: each dot is where the map sends the one before it.");
const OPT_VOLUME: bench::Control =
    ("a solid and its volume", r"A solid before the map (the faint wire) and after it, with the volume it lands with: the volume it had, times $\det A$. The slider beside it makes its faces more see-through, down to a wire frame.");
const OPT_SPLIT: bench::Control = (
    "before and after side by side",
    "Space as it was on the left and where the map sends it on the right (one above the other in an upright window), instead of both in one place.",
);
const OPT_STRETCH: bench::Control =
    ("stretch: singular values", "How much the map lengthens each direction: the ball of arrows of length 1 and the stretched ball it lands on, with its three half-axes.");
const OPT_EIGEN: bench::Control = (
    "eigenvectors: what stays put",
    "The lines through $0$ that the map sends onto themselves, with the factor it scales each by, and the planes it sends onto themselves.",
);
const OPT_UNDO: bench::Control = (
    "undo: the inverse, and what is lost",
    "Which inputs land where: the arrows that land on $e_1$, $e_2$ and $e_3$, the input that lands on a target and, when the map squashes space, the inputs it can no longer tell apart.",
);
const OPT_PARTS: bench::Control = ("parts: the map as simpler maps", "Among the numbers further down: the map as a sum of a symmetric and a skew-symmetric part, and as a stretch followed by a map that keeps lengths.");
const OPT_FLOOR: bench::Control = ("grid on the floor", "The squared floor under everything. The slider beside it makes it fainter.");
const OPT_NAMES: bench::Control = ("names of the arrows and points", "");
const OPT_BEFORE: bench::Control =
    ("faint marks of what was there before", "With both spaces in one place: the arrows $e_1$, $e_2$, $e_3$ and the solid as they were before the map, faint.");
const OPT_TAGS: bench::Control = ("the sentence and tags over the picture", "");
const OPT_DEPTH: bench::Control = (
    "shadows on the floor, and fading with depth",
    "Each arrow's shadow on the floor (faint, in the arrow's colour), with a thin line dropped from its tip: where over the floor the tip is, and how high. And what lies further from the viewer than the middle of the picture is drawn fainter.",
);
const OPT_MATRIX: bench::Control = ("the matrix, on the picture", "The matrix as it stands, at the foot of the picture: each column in the colour of the arrow whose landing place it is.");
const OPT_PROBE: bench::Control = (
    "a probe on the floor, under the pointer",
    "Rest the pointer on the floor: a thin arrow goes from that point of the floor to where the map sends it, and both are written out. (While the grid on the floor is shown.)",
);

/// A thing to do to the matrix: what the list calls it, and what it does.
type Operation = (&'static str, fn(DMat3) -> Option<DMat3>);

/// Things to do to the matrix as it stands, each taking it to another: what the list
/// calls it, and what it does (nothing, where there is nothing to be had: no inverse of
/// a map that squashes space).
const OPERATIONS: [Operation; 14] = [
    ("its transpose, $A^\\top$", |m| Some(m.transpose())),
    ("its inverse, $A^{-1}$", |m| (m.determinant().abs() > 1e-6).then(|| m.inverse())),
    ("its square, $A^2$", |m| Some(m * m)),
    ("minus it, $-A$", |m| Some(m * -1.0)),
    ("twice it, $2A$", |m| Some(m * 2.0)),
    ("half of it", |m| Some(m * 0.5)),
    ("its symmetric part", |m| Some((m + m.transpose()) * 0.5)),
    ("its skew-symmetric part", |m| Some((m - m.transpose()) * 0.5)),
    ("$A^\\top A$", |m| Some(m.transpose() * m)),
    ("$AA^\\top$", |m| Some(m * m.transpose())),
    ("scaled to keep volumes", |m| (m.determinant().abs() > 1e-9).then(|| m * (1.0 / m.determinant().abs().cbrt()))),
    ("its columns cycled", |m| Some(DMat3::from_cols(m.y_axis, m.z_axis, m.x_axis))),
    ("its rows cycled", |m| {
        let t = m.transpose();
        Some(DMat3::from_cols(t.y_axis, t.z_axis, t.x_axis).transpose())
    }),
    ("its exponential, $e^A$", |m| Some(maps3::exp(m))),
];

/// How much of the picture's furniture is drawn: for a visitor who wants a barer picture.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    /// The grid on the floor: whether it is drawn, and how strongly, from faint to 1.
    floor_on: bool,
    floor: f32,
    /// How solid the solid is: from a wire frame (0) to 1.
    solid: f32,
    /// The names of the arrows and points; the faint marks of what was there before
    /// the map; the sentence and the tags over the picture.
    names: bool,
    before: bool,
    tags: bool,
    /// The matrix at the foot of the picture; the probe that follows the pointer.
    matrix: bool,
    probe: bool,
    /// The arrows' shadows on the floor, and fading with depth.
    depth: bool,
}

impl Look {
    const FULL: Look = Look { floor_on: true, floor: 1.0, solid: 1.0, names: true, before: true, tags: true, matrix: true, probe: true, depth: true };
    /// The map's own marks and nothing else.
    const BARE: Look = Look { floor_on: false, floor: 1.0, solid: 1.0, names: false, before: false, tags: false, matrix: false, probe: false, depth: false };
}

/// What the scene notes to go back to: the matrix, and what is taken off it.
type Kept = (Mat3, shift::State);

/// The matrix on its way to another, after a tag was clicked.
#[derive(Clone, Copy, Debug)]
struct Glide {
    from: Mat3,
    to: Mat3,
    t: f32,
    /// The move it goes by, if it goes by one (a turn turns on the way there; every
    /// other change goes straight).
    by: Option<moves::By>,
}

// ----- what a layer draws with -----------------------------------------------------------

/// A name asked for, to be written once everything is drawn and the room is known.
struct Ask {
    tag: Tag,
    space: Space,
    at: Vec3,
    text: String,
    size: f32,
    color: Color,
}

/// Space as it lies on the picture: before the map or after it. On top of each other
/// the two are one; side by side each is drawn about a middle of its own, a point `p`
/// of it at `p + shift`. Everything is drawn through one of the two.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Space {
    pub shift: Vec3,
    /// What lies further from the viewer than the middle of the view is drawn fainter.
    pub fade: bool,
}

/// How much of its strength a mark keeps that lies `behind` the middle of the view
/// (in space's units along the line of sight; in front of the middle: under 0): all
/// of it in front, down evenly to a little under half of it five units behind.
fn kept_at(behind: f32) -> f32 {
    if behind.is_finite() {
        1.0 - 0.55 * (behind / 5.0).max(0.0).min(1.0)
    } else {
        1.0
    }
}

impl Space {
    pub fn at(&self, p: Vec3) -> Vec3 {
        p + self.shift
    }

    /// The colour of a mark at the point `world` of the picture: fainter, the further
    /// behind the middle of the view it lies (if this space fades with depth).
    fn dimmed(&self, f: &Frame, world: Vec3, color: Color) -> Color {
        if self.fade {
            color.a(color.0[3] as f32 / 255.0 * kept_at((world - f.cam.target()).dot(f.cam.fwd)))
        } else {
            color
        }
    }

    pub fn line(&self, f: &mut Frame, a: Vec3, b: Vec3, width: f32, color: Color) {
        let color = self.dimmed(f, self.at((a + b) * 0.5), color);
        f.line(self.at(a), self.at(b), width, color);
    }

    pub fn dashed(&self, f: &mut Frame, a: Vec3, b: Vec3, width: f32, color: Color) {
        let color = self.dimmed(f, self.at((a + b) * 0.5), color);
        f.dashed(self.at(a), self.at(b), width, color);
    }

    pub fn arrow(&self, f: &mut Frame, a: Vec3, b: Vec3, width: f32, color: Color) {
        if a.is_finite() && b.is_finite() {
            let color = self.dimmed(f, self.at((a + b) * 0.5), color);
            f.arrow(self.at(a), self.at(b), width, color);
        }
    }

    pub fn path(&self, f: &mut Frame, points: impl IntoIterator<Item = Vec3>, width: f32, color: Color) {
        let shift = self.shift;
        if !self.fade {
            f.path(points.into_iter().map(move |p| p + shift), width, color);
            return;
        }
        // (a curve fades as a whole, by where its middle lies)
        let points: Vec<Vec3> = points.into_iter().map(|p| p + shift).collect();
        let middle = points.iter().copied().filter(|p| p.is_finite()).sum::<Vec3>() / points.iter().filter(|p| p.is_finite()).count().max(1) as f32;
        let color = self.dimmed(f, middle, color);
        f.path(points, width, color);
    }

    pub fn dashed_path(&self, f: &mut Frame, points: impl IntoIterator<Item = Vec3>, width: f32, color: Color) {
        let shift = self.shift;
        if !self.fade {
            f.dashed_path(points.into_iter().map(move |p| p + shift), width, color);
            return;
        }
        let points: Vec<Vec3> = points.into_iter().map(|p| p + shift).collect();
        let middle = points.iter().copied().filter(|p| p.is_finite()).sum::<Vec3>() / points.iter().filter(|p| p.is_finite()).count().max(1) as f32;
        let color = self.dimmed(f, middle, color);
        f.dashed_path(points, width, color);
    }

    pub fn dot(&self, f: &mut Frame, p: Vec3, size: f32, color: Color) {
        let color = self.dimmed(f, self.at(p), color);
        f.dot(self.at(p), size, color);
    }

    /// The shadow of the arrow from 0 to `tip` on the floor: faint, in the arrow's
    /// colour, with a thin line dropped from the tip to where the shadow ends. It
    /// shows where over the floor the tip is, and how high. (An arrow that lies in the
    /// floor has none; one that stands straight up, only its drop.)
    pub fn shadow(&self, f: &mut Frame, tip: Vec3, color: Color) {
        let foot = Vec3::new(tip.x, tip.y, 0.0);
        if !tip.is_finite() {
            return;
        }
        // (the same marks in every frame, unseen where there is nothing to show: one
        // that came and went as a tip crossed the floor would shift every mark drawn
        // after it, which `eidos motion` takes for a jump)
        let seen = |on: bool, c: Color| if on { c } else { Color::CLEAR };
        let up = tip.z.abs() >= 0.03;
        self.line(f, Vec3::ZERO, foot, 2.2, seen(up && foot.length() > 0.03, color.a(0.28)));
        self.line(f, tip, foot, 1.0, seen(up, color.a(0.5)));
        self.dot(f, foot, 4.0, seen(up, color.a(0.5)));
    }

    pub fn ball(&self, f: &mut Frame, p: Vec3, size: f32, color: Color) {
        f.sphere(self.at(p), size, color);
    }

    /// A dot that can be dragged, at the point `p` of this space: true while it is
    /// being moved (within the plane that faces the visitor).
    pub fn drag(&self, f: &mut Frame, id: u32, p: &mut Vec3, color: Color) -> bool {
        let mut world = self.at(*p);
        if f.drag3(id, &mut world, None, color) {
            *p = world - self.shift;
            true
        } else {
            false
        }
    }

    /// A plane through `centre` as a faint sheet: the part of it spanned by the unit
    /// arrows `u` and `v`, out to `half` either way, with a few lines across it.
    pub fn plane(&self, f: &mut Frame, centre: Vec3, u: Vec3, v: Vec3, half: f32, color: Color) {
        let q = |s: f32, t: f32| self.at(centre + u * s + v * t);
        f.dl.tris_alpha.quad(q(-half, -half), q(half, -half), q(half, half), q(-half, half), color.a(0.04));
        for k in -2i32..=2 {
            let s = k as f32 * half / 2.0;
            let ink = if k.abs() == 2 { 0.4 } else { 0.14 };
            f.line(q(s, -half), q(s, half), 1.0, color.a(ink));
            f.line(q(-half, s), q(half, s), 1.0, color.a(ink));
        }
    }

    /// The part of a plane through 0 inside an ellipse, as a faint sheet with its rim:
    /// the ellipse through the tips of `u` and `v`, which is what a round disc on two
    /// arrows at right angles lands as (a circle, for two equally long).
    pub fn disc(&self, f: &mut Frame, u: Vec3, v: Vec3, color: Color, dashed: bool) {
        const SIDES: usize = 48;
        let shift = self.shift;
        let rim = move |k: usize| {
            let t = std::f32::consts::TAU * k as f32 / SIDES as f32;
            u * t.cos() + v * t.sin() + shift
        };
        for k in 0..SIDES {
            f.dl.tris_alpha.tri(shift, rim(k), rim(k + 1), color.a(0.05));
        }
        if dashed {
            f.dashed_path((0..=SIDES).map(rim), 1.1, color.a(0.6));
        } else {
            f.path((0..=SIDES).map(rim), 1.3, color.a(0.75));
        }
    }
}

/// The part of the segment from `a` to `b` that is within `far` of 0, if any is.
fn near(a: Vec3, b: Vec3, far: f32) -> Option<(Vec3, Vec3)> {
    let d = b - a;
    let (dd, ad, out) = (d.length_squared(), a.dot(d), a.length_squared() - far * far);
    if dd <= 0.0 || !dd.is_finite() {
        return (out <= 0.0).then_some((a, b));
    }
    let disc = ad * ad - dd * out;
    if disc <= 0.0 || disc.is_nan() {
        return None;
    }
    let (from, to) = (((-ad - disc.sqrt()) / dd).max(0.0), ((-ad + disc.sqrt()) / dd).min(1.0));
    (from < to).then(|| (a + d * from, a + d * to))
}

/// What a layer is given to draw with in a frame.
pub(super) struct Cx<'a> {
    /// Space before the map, and space after it (one and the same place, unless they
    /// are shown side by side).
    pub was: Space,
    pub now: Space,
    /// They are shown side by side.
    pub split: bool,
    /// The map as it is on the picture now: on its way from the identity while the
    /// animation plays, the matrix itself otherwise. A layer draws this one.
    pub a: Mat3,
    /// Its facts.
    pub facts: Facts3,
    /// The picture shows the map itself (the animation is at its end): what the map
    /// lands can be dragged.
    pub settled: bool,
    /// The inputs: v, and the second one, w, if it is shown.
    #[allow(dead_code)] // (for the layers)
    pub v: Vec3,
    #[allow(dead_code)]
    pub w: Option<Vec3>,
    /// A layer whose own handle was dragged (the tip of an eigenvector's arrow, of a
    /// half-axis of the stretched ball) says here what the map should become: the
    /// scene makes it so, if it is a matrix it can hold. Offer such handles only
    /// while `settled`.
    pub wish: Option<Mat3>,
    room: &'a mut Room,
    asks: Vec<Ask>,
    /// A layer is only being looked at (the pointer rests on its button): it gets no chart.
    pub glance: bool,
    /// The charts.
    charts: &'a mut bench::Charts,
    /// How much of the picture's left edge, from the bottom up, plaques have taken.
    feet: f32,
    /// Names are written at all (the visitor may have asked for none).
    names: bool,
}

impl Cx<'_> {
    /// Ask for `text` beside a point of the picture (a point of one of the two spaces,
    /// through `was.at` or `now.at`), on whichever side is clear, trying first the
    /// side away from that space's origin. Names are written when everything is drawn,
    /// in the order asked.
    pub fn name(&mut self, tag: impl Into<Tag>, space: Space, at: Vec3, text: impl Into<String>, size: f32, color: Color) {
        self.asks.push(Ask { tag: tag.into(), space, at, text: text.into(), size, color });
    }

    /// Keep names off the segment from `a` to `b` of a space.
    pub fn busy(&mut self, f: &Frame, space: Space, a: Vec3, b: Vec3) {
        self.room.line(f, space.at(a), space.at(b));
    }

    /// An arrow from a space's origin to `tip`, which names keep clear of.
    pub fn arrow(&mut self, f: &mut Frame, space: Space, tip: Vec3, width: f32, color: Color) {
        if tip.is_finite() {
            space.arrow(f, Vec3::ZERO, tip, width, color);
            self.busy(f, space, Vec3::ZERO, tip);
        }
    }

    /// Room for the chart `key` (one of [`CHARTS`]), of up to `want` logical pixels
    /// across and down, in the picture's lower right corner, above any placed before
    /// it: its top-left and bottom-right corners, or nothing, when the chart is folded
    /// away or the picture cannot spare the room ([`bench::Charts`]). (Charts are drawn
    /// in the picture's own pixels, with `crate::scenes::stats::plot`.)
    pub fn chart(&mut self, f: &mut Frame, key: &'static str, want: Vec2) -> Option<(Vec2, Vec2)> {
        if self.glance {
            return None;
        }
        let title = CHARTS.iter().find(|c| c.0 == key).map_or("a chart", |c| c.1);
        self.charts.room(f, self.room, key, title, want)
    }

    /// The matrix at the foot of the picture, on the left, under whatever else is
    /// placed there after it: its name and its entries, each in its colour.
    fn matrix(&mut self, f: &mut Frame, name: &str, rows: &[Vec<(String, Color)>]) {
        let view = f.view_size();
        if view.x < 230.0 || view.y < 320.0 {
            return;
        }
        let corner = Vec2::new(12.0, view.y - 44.0 - self.feet);
        self.feet += bench::matrix_plaque(f, self.room, corner, name, rows).y + 8.0;
    }

    /// A plaque at the foot of the picture, on the left, above any placed before it: a
    /// heading and a few lines under it, for a theorem's statement or the factors of a
    /// factorisation. Left out of a picture too small to spare the room (the panel
    /// says the same).
    pub fn plaque(&mut self, f: &mut Frame, heading: (&str, Color), lines: &[(&str, Color)]) {
        let view = f.view_size();
        let width = (view.x * 0.45 - 28.0).min(440.0);
        if width < 230.0 || view.y < 420.0 {
            return;
        }
        let corner = Vec2::new(12.0, view.y - 44.0 - self.feet);
        self.feet += bench::plaque(f, self.room, corner, width, heading, lines) + 8.0;
    }

    /// The same with rows of a formula and, beside it, what it is: for the factors of a
    /// factorisation.
    pub fn plaque_rows(&mut self, f: &mut Frame, heading: (&str, Color), rows: &[(&str, &str, Color)]) {
        let view = f.view_size();
        let width = (view.x * 0.45 - 28.0).min(440.0);
        if width < 230.0 || view.y < 420.0 {
            return;
        }
        let corner = Vec2::new(12.0, view.y - 44.0 - self.feet);
        self.feet += bench::plaque_rows(f, self.room, corner, width, heading, rows) + 8.0;
    }

    /// A row of buttons at the foot of the picture, on the left, above what was placed
    /// there before it; `lit` is the one drawn as chosen. Says which was clicked.
    pub fn strip(&mut self, f: &mut Frame, words: &[String], lit: Option<usize>) -> Option<usize> {
        let view = f.view_size();
        let width = (view.x * 0.45 - 28.0).min(440.0);
        if width < 230.0 || view.y < 420.0 {
            return None;
        }
        let (boxes, bottom) = bench::flow(f, words, 12.0, 12.0 + width, 0.0, 22.0, 12.0);
        // (laid out from 0 down: moved to stand on what is there already)
        let lift = view.y - 44.0 - self.feet - bottom;
        let mut clicked = None;
        for (k, (min, max)) in boxes.iter().enumerate() {
            let rect = (*min + Vec2::new(0.0, lift), *max + Vec2::new(0.0, lift));
            if bench::chip(f, rect, &words[k], 12.0, lit == Some(k), true) {
                clicked = Some(k);
            }
        }
        self.room.wall(Vec2::new(12.0, lift), Vec2::new(12.0 + width, lift + bottom));
        self.feet += bottom + 8.0;
        clicked
    }

    fn write(&mut self, f: &mut Frame) {
        if !self.names {
            self.asks.clear();
        }
        for ask in std::mem::take(&mut self.asks) {
            if !ask.at.is_finite() {
                continue;
            }
            let towards = match (on_screen(f, ask.space.at(Vec3::ZERO)), on_screen(f, ask.space.at(ask.at))) {
                (Some(o), Some(p)) if (p - o).length() > 2.0 => p - o,
                _ => Vec2::new(1.0, -1.0),
            };
            self.room.label(f, ask.tag, ask.space.at(ask.at), &ask.text, ask.size, ask.color, towards, 9.0, false);
        }
    }
}

/// The twelve edges of the unit cube, as pairs of corners.
const CUBE_EDGES: [([f32; 3], [f32; 3]); 12] = [
    ([0., 0., 0.], [1., 0., 0.]),
    ([0., 1., 0.], [1., 1., 0.]),
    ([0., 0., 1.], [1., 0., 1.]),
    ([0., 1., 1.], [1., 1., 1.]),
    ([0., 0., 0.], [0., 1., 0.]),
    ([1., 0., 0.], [1., 1., 0.]),
    ([0., 0., 1.], [0., 1., 1.]),
    ([1., 0., 1.], [1., 1., 1.]),
    ([0., 0., 0.], [0., 0., 1.]),
    ([1., 0., 0.], [1., 0., 1.]),
    ([0., 1., 0.], [0., 1., 1.]),
    ([1., 1., 0.], [1., 1., 1.]),
];

/// The solid spanned by `a`, `b`, `c` from `origin`. Each pair of opposite faces has
/// its own tone, as if lit from above and to one side, so that the shape reads as a
/// solid; the faces are drawn back to front because they are translucent (`fill` says
/// how much they hide: 1 their usual self, 0 nothing at all, leaving the wire frame).
fn shaded_solid(f: &mut Frame, origin: Vec3, a: Vec3, b: Vec3, c: Vec3, body: Color, fill: f32) {
    if fill <= 0.0 {
        return;
    }
    let light = Vec3::new(0.55, -0.25, 0.8).normalize();
    let eye = f.cam.eye;
    let mut faces = [(origin, a, b), (origin + c, a, b), (origin, a, c), (origin + b, a, c), (origin, b, c), (origin + a, b, c)];
    let far = |(o, u, v): &(Vec3, Vec3, Vec3)| (*o + (*u + *v) * 0.5).distance(eye);
    faces.sort_by(|p, q| far(q).total_cmp(&far(p)));
    for (o, u, v) in faces {
        let tone = 0.3 + u.cross(v).normalize_or_zero().dot(light).abs().powf(1.5);
        f.dl.tris_alpha.quad(o, o + u, o + u + v, o + v, Color::from_linear(body.to_linear() * tone).a(0.5 * fill));
    }
}

/// The points carried along by the map: a 5×5×5 grid, each with the colour that
/// says where it started.
fn lattice() -> impl Iterator<Item = (Vec3, Color)> {
    (0..125).map(|n| {
        let (i, j, k) = (n / 25 % 5, n / 5 % 5, n % 5);
        let p = Vec3::new(i as f32 - 2.0, j as f32 - 2.0, k as f32 - 2.0);
        (p, Color::linear(0.25 + 0.18 * i as f32, 0.25 + 0.18 * j as f32, 0.3 + 0.17 * k as f32))
    })
}

/// The circle of radius 1 in the plane of the unit arrows `a` and `b`, as points.
pub(super) fn ring(a: Vec3, b: Vec3) -> Vec<Vec3> {
    const N: usize = 72;
    (0..=N).map(|i| (i as f32 / N as f32 * TAU).sin_cos()).map(|(s, c)| a * c + b * s).collect()
}

// ----- the scene ---------------------------------------------------------------------------

pub struct LinearMap3 {
    m: Mat3,
    v: Vec3,
    w: Vec3,
    second: bool,
    /// A third input, u, and the map set by where u, v and w land, not by where the
    /// basis arrows do.
    u: Vec3,
    by_inputs: bool,
    lock: Lock,
    snap: bool,
    shape: Shape,
    morph: f32,
    playing: bool,
    route: Route,
    glide: Option<Glide>,
    show_volume: bool,
    show_stretch: bool,
    show_eigen: bool,
    show_undo: bool,
    show_repeat: bool,
    /// The paths of the flow whose velocities the matrix gives.
    show_flow: bool,
    /// The map taken apart, in the panel's numbers.
    show_parts: bool,
    /// The input v and where it lands are drawn.
    show_v: bool,
    look: Look,
    /// Moving the whole map by a simple move.
    moves: moves::State,
    /// The map as last noted, the maps before it (to go back to) and those gone back
    /// from (to go on to again).
    recorded: Kept,
    done: Vec<Kept>,
    undone: Vec<Kept>,
    /// Space as it was and space after the map side by side, not on top of each other.
    split: bool,
    /// A new view to glide to: asked for when the two are set side by side or brought
    /// back together.
    wanted: Option<View>,
    stretch: stretch::State,
    eigen: eigen::State,
    undo: undo::State,
    theorems: theorems::State,
    /// A multiple of a special matrix taken off the map, on a slider.
    shift: shift::State,
    rolls: u64,
    /// Space's units to a logical pixel at the origin, in the last frame (for how
    /// close a dragged tip must come to a special place).
    wpp: f32,
    /// The charts: where each stands, and which are folded away.
    charts: bench::Charts,
    /// What the pointer rests on in the panel that the picture answers, and what the
    /// picture last answered; and what it rests on over the picture, and since when.
    lit: Option<Lit>,
    lit_drawn: Option<Lit>,
    over: Option<(Lit, f64)>,
    /// What is typed in the line under the matrix, and what was wrong with it when
    /// it was last entered.
    typed: String,
    typed_wrong: Option<String>,
    /// The state as a link carries it: as the scene opened, and as it was when the
    /// last frame was drawn.
    opened: String,
    linked: String,
    /// The handle the arrow keys move, which wears the grips: the last one taken hold
    /// of (by its number); and the axis the keys move it along.
    picked: Option<u32>,
    axis: usize,
}

impl LinearMap3 {
    pub fn new(_: &Gfx) -> Self {
        Self::create()
    }

    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Self {
        let mut scene = LinearMap3 {
            m: OPENING,
            v: Vec3::new(1.0, 1.4, 0.8),
            w: Vec3::new(1.6, -0.4, 0.6),
            second: false,
            u: Vec3::new(-0.6, 1.0, 1.5),
            by_inputs: false,
            lock: Lock::Free,
            snap: true,
            shape: Shape::Cube,
            morph: 0.0,
            playing: true,
            route: Route::Straight,
            glide: None,
            show_volume: true,
            show_stretch: false,
            show_eigen: false,
            show_undo: false,
            show_repeat: false,
            show_flow: false,
            show_parts: false,
            show_v: true,
            look: Look::FULL,
            moves: Default::default(),
            recorded: (OPENING, Default::default()),
            done: Vec::new(),
            undone: Vec::new(),
            split: false,
            wanted: None,
            stretch: Default::default(),
            eigen: Default::default(),
            undo: Default::default(),
            theorems: Default::default(),
            // (the arrows of an outer product: of length 1, neither along the other nor across it)
            shift: shift::State { p: Vec3::new(0.48, 0.6, 0.64), q: Vec3::new(0.8, 0.36, -0.48), ..Default::default() },
            rolls: 0,
            wpp: 0.012,
            charts: Default::default(),
            lit: None,
            lit_drawn: None,
            over: None,
            typed: String::new(),
            typed_wrong: None,
            opened: String::new(),
            linked: String::new(),
            picked: None,
            axis: 0,
        };
        // (what an undo goes back to first: the scene as it opens)
        scene.recorded = scene.kept();
        scene.opened = scene.state();
        scene.linked = scene.opened.clone();
        scene
    }

    /// The matrix the slider takes multiples of off the map.
    fn special(&self) -> Mat3 {
        Self::taken(&self.shift)
    }

    /// The matrix a slider in that state takes multiples of: one of the special ones,
    /// or the outer product of its arrows.
    fn taken(shift: &shift::State) -> Mat3 {
        if shift.of != shift::Of::Special {
            return shift.outer();
        }
        let rows = shift::SPECIAL3[shift.b.min(shift::SPECIAL3.len() - 1)].1;
        Mat3::from_cols_array_2d(&rows).transpose()
    }

    /// Change how many are taken off, or the arrows of the outer product that is: the
    /// matrix changes with it, so that `A`, the matrix at `c = 0`, stays what it was.
    /// Refused, and nothing changes, if that is a matrix the bench cannot hold.
    fn retake(&mut self, to: shift::State) -> bool {
        let wish = self.m + self.special() * self.shift.c - Self::taken(&to) * to.c;
        let held = wish.is_finite() && wish.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX);
        if held {
            (self.m, self.shift) = (wish, to);
        }
        held
    }

    /// An arrow of the outer product (0 for `p`, 1 for `q`) has been dragged to `at`:
    /// it goes there, or to a special place close by (an axis, an eigenvector line of
    /// `A`, the other arrow's line, length 1).
    fn drag_arrow(&mut self, which: usize, at: Vec3) {
        let base = self.m + self.special() * self.shift.c;
        let mut lines = vec![Vec3::X, Vec3::Y, Vec3::Z];
        if which == 0 {
            lines.extend(Facts3::of(base.as_dmat3()).eigen.real.iter().filter(|r| r.along.len() == 1).map(|r| r.along[0].as_vec3()));
        } else {
            lines.push(self.shift.p);
        }
        let reach = if self.snap { SNAP_PIXELS * self.wpp } else { 0.0 };
        let mut state = self.shift;
        *(if which == 0 { &mut state.p } else { &mut state.q }) = shift::snap(at, &lines, reach);
        self.retake(state);
    }

    /// What the panel says of the outer product taken off.
    fn outer_numbers(&self) -> shift::Outer {
        let (b, c) = (self.special(), self.shift.c);
        let base = self.m + b * c;
        let (facts, now) = (Facts3::of(base.as_dmat3()), Facts3::of(self.m.as_dmat3()));
        let (p, reads) = (self.shift.p, self.shift.reads());
        let size = maps3::size(base.as_dmat3()) as f32;
        shift::Outer {
            det: [facts.det, (base - b).as_dmat3().determinant()],
            trace: now.trace,
            eigen: [spectrum::Spectrum::of3(&facts).eigen, spectrum::Spectrum::of3(&now).eigen],
            symmetric: (base - base.transpose()).to_cols_array().iter().all(|e| e.abs() <= 1e-4 * size.max(1.0)),
            along: shift::eigenvalue_along(p, base * p, size),
            dot: reads.dot(p) as f64,
            reads_v: (self.show_v || self.by_inputs || theorems::needs_v(&self.theorems)).then(|| reads.dot(self.v) as f64),
        }
    }

    /// Move the animations on by `dt` seconds of scene time.
    fn advance(&mut self, dt: f32) {
        // (the slider or the arrows on their way to where a button sent them: the
        // matrix follows, and if it cannot they stop where they are)
        let mut shift = self.shift;
        if shift::advance(&mut shift, dt) && !self.retake(shift) {
            (self.shift.to, self.shift.arrows) = (None, None);
        }
        if self.playing {
            // (a second and a half for each step of the route, and a little to begin with)
            let stages = steps::moving(self.route, self.m.as_dmat3()).len() as f32;
            self.morph += dt / (0.5 + 1.5 * stages);
            if self.morph >= 1.0 {
                self.morph = 1.0;
                self.playing = false;
            }
        }
        if let Some(g) = &mut self.glide {
            g.t += dt / 0.4;
            if g.t >= 1.0 {
                self.m = g.to;
                self.glide = None;
            } else {
                let s = smoothstep(g.t);
                self.m = match g.by {
                    Some(by) => moves::moved(by, g.from, s),
                    None => Mat3::from_cols(g.from.x_axis.lerp(g.to.x_axis, s), g.from.y_axis.lerp(g.to.y_axis, s), g.from.z_axis.lerp(g.to.z_axis, s)),
                };
            }
        }
    }

    /// Note the map as it stands, once it has come to rest somewhere new, so that the
    /// change can be undone. (`at_rest`: no knob is held and nothing is on its way.)
    fn record(&mut self, at_rest: bool) {
        let now = self.kept();
        if at_rest && self.glide.is_none() && !self.shift.moving() && now != self.recorded {
            self.undone.clear();
            self.done.push(self.recorded);
            if self.done.len() > 200 {
                self.done.remove(0);
            }
            self.recorded = now;
        }
    }

    /// Back to the map before the last change (`back`), or on again to the one after.
    fn step_history(&mut self, back: bool) {
        let (from, to) = if back { (&mut self.done, &mut self.undone) } else { (&mut self.undone, &mut self.done) };
        if let Some((m, shift)) = from.pop() {
            to.push(self.recorded);
            self.recorded = (m, shift);
            // (what is taken off the map is as it was at once; the matrix glides there)
            self.shift = shift;
            self.glide = Some(Glide { from: self.m, to: m, t: 0.0, by: None });
        }
    }

    /// The switches a link carries, each by a letter.
    fn switches(&mut self) -> Vec<(char, &mut bool)> {
        vec![
            ('g', &mut self.look.floor_on),
            ('n', &mut self.look.names),
            ('f', &mut self.look.before),
            ('t', &mut self.look.tags),
            ('m', &mut self.look.matrix),
            ('o', &mut self.look.probe),
            ('d', &mut self.look.depth),
            ('a', &mut self.show_volume),
            ('s', &mut self.show_stretch),
            ('e', &mut self.show_eigen),
            ('u', &mut self.show_undo),
            ('r', &mut self.show_repeat),
            ('w', &mut self.show_flow),
            ('p', &mut self.show_parts),
            ('v', &mut self.show_v),
            ('2', &mut self.second),
            ('x', &mut self.split),
        ]
    }

    /// The scene's state as a link carries it: the matrix row by row, the inputs,
    /// a letter for each thing switched on, and then, where there is one, what is
    /// taken off the map, the way it is taken apart, and the theorem shown.
    fn state(&mut self) -> String {
        let entries: [f32; 9] = self.m.transpose().to_cols_array();
        let mut parts = vec![format!("m={}", bench::link_numbers(&entries))];
        for (name, x) in [("v", self.v), ("w", self.w), ("u", self.u)] {
            parts.push(format!("{name}={}", bench::link_numbers(&[x.x, x.y, x.z])));
        }
        let on: String = self.switches().into_iter().filter(|(_, on)| **on).map(|(letter, _)| letter).collect();
        parts.push(format!("on={on}"));
        if self.shift.on {
            let of = match self.shift.of {
                shift::Of::Special => format!("s{}", self.shift.b),
                shift::Of::Square => "pp".to_string(),
                shift::Of::Pair => "pq".to_string(),
            };
            parts.push(format!("sub={of}&c={}", bench::link_number(self.shift.c)));
            if self.shift.of != shift::Of::Special {
                for (name, a) in [("p", self.shift.p), ("q", self.shift.q)] {
                    parts.push(format!("{name}={}", bench::link_numbers(&[a.x, a.y, a.z])));
                }
            }
        }
        if self.route != Route::Straight {
            parts.push(format!("by={}", format!("{:?}", self.route).to_lowercase()));
        }
        if let Some(which) = self.theorems.which {
            parts.push(format!("thm={}", format!("{which:?}").to_lowercase()));
        }
        parts.join("&")
    }

    /// Take up a state as [`Self::state`] writes it. What a link leaves out is as the
    /// scene opens (nothing taken off, the map shown in one go, no theorem); what it
    /// says that cannot be read is left as it is.
    fn take_state(&mut self, state: &str) {
        (self.shift.on, self.route, self.theorems.which, self.glide) = (false, Route::Straight, None, None);
        let split = self.split;
        for (key, value) in bench::link_parts(state) {
            match key {
                "m" => {
                    if let Some(n) = bench::linked_numbers(value, 9, ENTRY_MAX) {
                        self.m = Mat3::from_cols_slice(&n).transpose();
                    }
                }
                "v" | "w" | "u" => {
                    if let Some(n) = bench::linked_numbers(value, 3, 50.0) {
                        *(match key {
                            "v" => &mut self.v,
                            "w" => &mut self.w,
                            _ => &mut self.u,
                        }) = Vec3::new(n[0], n[1], n[2]);
                    }
                }
                "on" => {
                    for (letter, on) in self.switches() {
                        *on = value.contains(letter);
                    }
                }
                "sub" => {
                    let of = match value {
                        "pp" => Some((shift::Of::Square, self.shift.b)),
                        "pq" => Some((shift::Of::Pair, self.shift.b)),
                        _ => value.strip_prefix('s').and_then(|k| k.parse::<usize>().ok()).filter(|k| *k < shift::SPECIAL3.len()).map(|k| (shift::Of::Special, k)),
                    };
                    if let Some((of, b)) = of {
                        self.shift = shift::State { on: true, of, b, to: None, arrows: None, ..self.shift };
                    }
                }
                "c" => {
                    if let Some(n) = bench::linked_numbers(value, 1, shift::RANGE) {
                        self.shift.c = n[0];
                    }
                }
                "p" | "q" => {
                    if let Some(n) = bench::linked_numbers(value, 3, shift::ARROW_MAX) {
                        *(if key == "p" { &mut self.shift.p } else { &mut self.shift.q }) = Vec3::new(n[0], n[1], n[2]);
                    }
                }
                "by" => {
                    if let Some(route) = steps::routes().find(|r| format!("{r:?}").to_lowercase() == value) {
                        self.route = route;
                    }
                }
                "thm" => {
                    self.theorems.which = theorems::GROUPS.iter().flat_map(|g| g.1.iter()).map(|t| t.which).find(|w| format!("{w:?}").to_lowercase() == value);
                }
                _ => {}
            }
        }
        // (the picture shows the map itself, and an undo has nothing to go back to)
        (self.morph, self.playing) = (1.0, false);
        if self.split != split {
            self.wanted = Some(self.fitting_view());
        }
        self.recorded = self.kept();
        self.done.clear();
        self.undone.clear();
    }

    /// Where the handle the keyboard moves is, in its own space (true: space after
    /// the map), if that handle is on the picture: the tip of a basis arrow's landing
    /// place (10 to 12), an input (20 to 22), an arrow of an outer product (64, 65).
    fn picked_point(&self) -> Option<(bool, Vec3)> {
        let outer = self.shift.on && self.shift.of != shift::Of::Special;
        let shown = [self.show_v || self.by_inputs || theorems::needs_v(&self.theorems), self.second || self.by_inputs, self.by_inputs];
        match self.picked? {
            id @ 10..=12 if !self.by_inputs && !self.moves.on && self.morph >= 1.0 && self.glide.is_none() => Some((true, columns(self.m)[id as usize - 10])),
            id @ 20..=22 if shown[id as usize - 20] => Some((false, self.inputs()[id as usize - 20])),
            64 if outer => Some((true, self.shift.p)),
            65 if outer && (self.shift.of == shift::Of::Pair || self.split) => Some((false, self.shift.reads())),
            _ => None,
        }
    }

    /// The handle the keyboard moves goes to `to`: as if dragged there, but exactly
    /// there (no special place close by draws it aside).
    fn move_picked(&mut self, to: Vec3) {
        if !to.is_finite() {
            return;
        }
        match self.picked {
            Some(id @ 10..=12) => self.set(locked(self.lock, self.m, id as usize - 10, to)),
            Some(id @ 20..=22) if self.by_inputs => self.drag_input(id as usize - 20, to),
            Some(id @ 20..=22) => *self.input_mut(id as usize - 20) = to,
            Some(id @ (64 | 65)) => {
                let mut state = self.shift;
                let arrow = if id == 65 && self.shift.of == shift::Of::Pair { &mut state.q } else { &mut state.p };
                *arrow = to.clamp_length_max(shift::ARROW_MAX);
                self.retake(state);
            }
            _ => {}
        }
    }

    /// The arrow keys: the handle last taken hold of goes a step on along the chosen
    /// axis (right and up: forwards), to a round number.
    fn nudge(&mut self, dir: Vec2, step: f32) {
        let Some((_, mut at)) = self.picked_point() else { return };
        let way = if dir.x != 0.0 { dir.x } else { dir.y };
        at[self.axis.min(2)] = bench::stepped(at[self.axis.min(2)], way * step);
        self.move_picked(at);
    }

    /// The grips of the handle the keyboard moves: a short line through it along each
    /// axis (the chosen one stronger), with a dot on its end that moves the handle
    /// along that axis alone. A grip nearly end-on to the viewer has no dot.
    fn draw_grips(&mut self, f: &mut Frame, cx: &Cx) {
        let Some((after, at)) = self.picked_point() else { return };
        let space = if after { cx.now } else { cx.was };
        const REACH: f32 = 0.45;
        let mut moved = None;
        for i in 0..3 {
            let mut e = Vec3::ZERO;
            e[i] = 1.0;
            let chosen = i == self.axis;
            space.line(f, at - e * REACH, at + e * REACH, if chosen { 2.2 } else { 1.2 }, pal::AXIS[i].a(if chosen { 0.95 } else { 0.5 }));
            // (dragged within the plane through the axis that most faces the viewer)
            let facing = -f.cam.fwd - e * (-f.cam.fwd).dot(e);
            if facing.length() < 0.3 || !cx.settled {
                continue;
            }
            let mut knob = space.at(at + e * REACH);
            if f.drag3_sized(90 + i as u32, &mut knob, Some(facing.normalize()), pal::AXIS[i], 9.0) {
                let mut to = at;
                to[i] = (knob - space.shift).dot(e) - REACH;
                // (to a round tenth, if that is within reach)
                let round = (to[i] * 10.0).round() / 10.0;
                if self.snap && (round - to[i]).abs() < SNAP_PIXELS * self.wpp {
                    to[i] = round;
                }
                moved = Some((i, to));
            }
        }
        if let Some(px) = on_screen(f, space.at(at)) {
            bench::ring(f, px, 12.5, pal::WHITE.a(0.75));
        }
        if let Some((i, to)) = moved {
            self.axis = i;
            self.move_picked(to);
        }
    }

    /// What an undo goes back to: the matrix, and what is taken off it (the multiple
    /// and the arrows of an outer product, as they stand: not where a button has sent
    /// them and they have yet to arrive).
    fn kept(&self) -> Kept {
        (self.m, shift::State { to: None, arrows: None, ..self.shift })
    }

    /// Go by a move, to be watched: a turn turning, a mirror flipping through.
    fn go_by(&mut self, by: moves::By) {
        let to = moves::moved(by, self.m, 1.0);
        if to.is_finite() && to.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
            self.glide = Some(Glide { from: self.m, to, t: 0.0, by: Some(by) });
        }
    }

    /// The matrix as drawn (on its way from the identity while the animation plays),
    /// and the stage of the route it is on.
    fn shown(&self) -> (Mat3, usize) {
        on_the_way(self.route, self.m, self.morph)
    }

    fn go_to(&mut self, to: Mat3) {
        if to.is_finite() && to != self.m && to.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
            self.glide = Some(Glide { from: self.m, to, t: 0.0, by: None });
        }
    }

    fn replay(&mut self) {
        (self.morph, self.playing) = (0.0, true);
    }

    /// Give the matrix the value `m`, if it is one the scene can hold.
    fn set(&mut self, m: Mat3) {
        if m.is_finite() && m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
            self.m = m;
        }
    }

    /// Column `j` has been dragged to `p`.
    fn drag_column(&mut self, j: usize, p: Vec3) {
        let reach = if self.snap && self.lock == Lock::Free { SNAP_PIXELS * self.wpp } else { 0.0 };
        self.set(locked(self.lock, self.m, j, magnet(self.m, j, p, reach)));
    }

    /// The three inputs, when the map is set by where they land.
    fn inputs(&self) -> [Vec3; 3] {
        [self.v, self.w, self.u]
    }

    fn input_mut(&mut self, k: usize) -> &mut Vec3 {
        match k {
            0 => &mut self.v,
            1 => &mut self.w,
            _ => &mut self.u,
        }
    }

    /// An input has been dragged to `p` while the map is set by where the inputs land:
    /// the three landing places stay, and the map changes. (Not into the plane of the
    /// other two inputs, where no map would do.)
    fn drag_input(&mut self, k: usize, p: Vec3) {
        let [v, w, u] = self.inputs();
        let landed = self.m * Mat3::from_cols(v, w, u);
        let mut to = [v, w, u];
        to[k] = p;
        let inputs = Mat3::from_cols(to[0], to[1], to[2]);
        if inputs.determinant().abs() < 0.05 * (to[0].length() * to[1].length() * to[2].length()).max(0.05) {
            return;
        }
        let m = landed * inputs.inverse();
        if m.is_finite() && m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
            self.m = m;
            *self.input_mut(k) = p;
        }
    }

    /// Where an input lands has been dragged to `p`: the map changes so that it lands
    /// there, and the other two inputs' landing places stay.
    fn drag_landing(&mut self, k: usize, p: Vec3) {
        let [v, w, u] = self.inputs();
        let inputs = Mat3::from_cols(v, w, u);
        if inputs.determinant().abs() < 1e-4 {
            return;
        }
        let mut landed = [self.m * v, self.m * w, self.m * u];
        landed[k] = p;
        self.set(Mat3::from_cols(landed[0], landed[1], landed[2]) * inputs.inverse());
    }

    /// The view the scene opens with, and the one for the two spaces side by side
    /// (from further off, to take both in).
    fn fitting_view(&self) -> View {
        View::Orbit { target: Vec3::new(0.3, 0.3, 0.8), yaw: -0.35, pitch: 0.42, dist: if self.split { 15.0 } else { 11.0 } }
    }

    fn set_split(&mut self, on: bool) {
        if self.split != on {
            self.split = on;
            self.wanted = Some(self.fitting_view());
        }
    }

    /// The next random matrix: entries of ordinary size, no two rolls the same.
    fn roll(&mut self) -> Mat3 {
        self.rolls += 1;
        let mut rng = Rng::new(3000 + self.rolls);
        Mat3::from_cols_array(&std::array::from_fn(|_| (rng.normal() * 0.9 * 10.0).round() / 10.0))
    }

    /// What lies over the picture: the sentence, the tags, and the buttons for what
    /// the picture shows.
    fn overlay(&mut self, f: &mut Frame, room: &mut Room, stage: usize) -> (f32, Option<Lit>) {
        let facts = Facts3::of(self.m.as_dmat3());
        let moving = steps::moving(self.route, facts.m);
        let told = if self.playing && moving.len() > 1 {
            let now = &moving[moving.len() - 1 - stage.min(moving.len() - 1)];
            format!("Step ${}$ of ${}$, the factor ${}$: {}.", stage + 1, moving.len(), now.name, now.what)
        } else {
            words::describe(&facts).line().to_string()
        };
        let mut keeps: Vec<Chip> = KINDS3[..3].iter().map(|k| Chip { kind: Some(k.index()), text: words::name(*k).to_string(), lit: facts.is(*k) }).collect();
        if facts.rank == 3 {
            keeps.push(Chip { kind: None, text: "which side is out".to_string(), lit: facts.flip > 0.0 });
        }
        let is: Vec<Chip> = KINDS3[3..].iter().filter(|k| facts.is(**k)).map(|k| Chip { kind: Some(k.index()), text: words::name(*k).to_string(), lit: true }).collect();
        let mut near: Vec<(Kind3, f64)> = KINDS3.iter().filter(|k| !facts.is(**k)).map(|k| (*k, k.off(facts.m))).collect();
        near.sort_by(|p, q| p.1.total_cmp(&q.1));
        let nearest: Vec<Chip> = near.iter().take(3).map(|(k, off)| Chip { kind: Some(k.index()), text: format!("{} ${}$", words::name(*k), bench::away(*off)), lit: false }).collect();
        let show = [
            ("floor grid", self.look.floor_on),
            ("volume", self.show_volume),
            ("stretch", self.show_stretch),
            ("eigenvectors", self.show_eigen),
            ("undo", self.show_undo),
            ("repeat", self.show_repeat),
            ("flow", self.show_flow),
            ("side by side", self.split),
        ];
        let clicked = bench::overlay(f, room, &Overlay { sentence: &told, keeps, is, nearest, show: &show }, f.view_size().x);
        if let Some(kind) = clicked.go {
            self.go_to(KINDS3[kind].nearest(facts.m).as_mat3());
        }
        match clicked.show {
            Some(0) => self.look.floor_on ^= true,
            Some(1) => self.show_volume ^= true,
            Some(2) => self.show_stretch ^= true,
            Some(3) => self.show_eigen ^= true,
            Some(4) => self.show_undo ^= true,
            Some(5) => self.show_repeat ^= true,
            Some(6) => self.show_flow ^= true,
            Some(7) => self.set_split(!self.split),
            _ => {}
        }
        // what the pointer rests on: a kind the map is not of, a layer that is off (a
        // button just clicked answers nothing until the pointer has left it), the
        // sentence. (The floor is the renderer's: there is no looking at it for a moment.)
        if let Some(k) = clicked.show {
            self.over = Some((Lit::Layer(k), f64::INFINITY));
        }
        let on = [true, self.show_volume, self.show_stretch, self.show_eigen, self.show_undo, self.show_repeat, self.show_flow];
        let over = if let Some(kind) = clicked.over_kind {
            Some(Lit::Kind(kind))
        } else if let Some(k) = clicked.over_show.filter(|k| on.get(*k) == Some(&false)) {
            Some(Lit::Layer(k))
        } else {
            (clicked.over_sentence && !self.show_stretch).then_some(Lit::Sentence)
        };
        (clicked.bottom, over)
    }

    /// The factors of the route on the picture, at its foot: each with its matrix and
    /// what it is, in the order they are applied, the one being applied lit; and over
    /// them a button a step, to go to the picture after that many.
    fn draw_steps(&mut self, f: &mut Frame, cx: &mut Cx, stage: usize) {
        if self.route == Route::Straight {
            return;
        }
        let m = self.m.as_dmat3();
        let heading = (self.route.name(), pal::TEXT);
        let factors = match steps::steps(self.route, m) {
            Ok(factors) => factors,
            Err(why) => {
                cx.plaque(f, heading, &[(&why, pal::YELLOW.mix(pal::TEXT, 0.4)), ("The picture goes straight there instead.", pal::DIM)]);
                if let Some((label, to)) = steps::remedy(self.route, m) {
                    if cx.strip(f, &[label.to_string()], None) == Some(0) {
                        self.go_to(to.as_mat3());
                    }
                }
                return;
            }
        };
        if self.route == Route::Powers {
            // the way each arrow's tip goes: where the powers from 0 to 1 send it
            if let Some(log) = maps3::log(m) {
                let now = cx.now;
                let shown = [self.show_v || self.by_inputs || theorems::needs_v(&self.theorems), self.second || self.by_inputs, self.by_inputs];
                let mut tips = vec![(Vec3::X, COLUMNS[0]), (Vec3::Y, COLUMNS[1]), (Vec3::Z, COLUMNS[2])];
                tips.extend([(self.v, INPUT), (self.w, OTHER), (self.u, THIRD)].into_iter().zip(shown).filter(|t| t.1).map(|t| t.0));
                let powers: Vec<DMat3> = (0..=40).map(|k| maps3::exp(log * (k as f64 / 40.0))).collect();
                for (x, color) in tips {
                    now.dashed_path(f, powers.iter().map(|p| (*p * x.as_dvec3()).as_vec3()), 1.2, color.a(0.6));
                }
            }
        }
        let moving = steps::moving(self.route, m);
        let stages = moving.len();
        // (how many of the moving steps are done, and whether one is under way)
        let done = if self.morph >= 1.0 { stages } else { stage };
        let mut lines: Vec<(String, &str, Color)> = Vec::new();
        let mut order = 0;
        for factor in factors.iter().rev() {
            let color = if factor.idle {
                pal::DIM
            } else {
                order += 1;
                if self.morph < 1.0 && order == done + 1 {
                    pal::YELLOW
                } else if order <= done {
                    pal::TEXT
                } else {
                    pal::DIM
                }
            };
            let what = if factor.idle { "the identity: nothing to do" } else { factor.what };
            lines.push((format!("${} = {}$", factor.name, factor.tex), what, color));
        }
        let shown: Vec<(&str, &str, Color)> = lines.iter().map(|(formula, what, color)| (formula.as_str(), *what, *color)).collect();
        cx.plaque_rows(f, heading, &shown);
        if stages > 1 {
            let mut words: Vec<String> = vec!["replay".to_string(), "before".to_string()];
            words.extend(moving.iter().rev().map(|s| format!("after ${}$", s.name)));
            let at = (!self.playing).then(|| (0..=stages).find(|k| (self.morph * stages as f32 - *k as f32).abs() < 1e-3)).flatten();
            match cx.strip(f, &words, at.map(|k| k + 1)) {
                Some(0) => self.replay(),
                Some(k) => (self.morph, self.playing) = ((k - 1) as f32 / stages as f32, false),
                None => {}
            }
        }
    }

    /// The slider's chart, the tracks the arrow tips move along as it is moved, and the
    /// arrows of an outer product.
    fn draw_shift(&mut self, f: &mut Frame, cx: &mut Cx) {
        if !self.shift.on {
            return;
        }
        let (b, c) = (self.special(), self.shift.c);
        let base = self.m + b * c;
        // the tracks: the tip of column j is the base's tip less c times B's column j,
        // and an input lands at where the base sends it less c times where B does
        if cx.settled {
            let now = cx.now;
            let mut tips = vec![(base.x_axis, b.x_axis), (base.y_axis, b.y_axis), (base.z_axis, b.z_axis)];
            let shown = [self.show_v || self.by_inputs || theorems::needs_v(&self.theorems), self.second || self.by_inputs, self.by_inputs];
            tips.extend([self.v, self.w, self.u].into_iter().zip(shown).filter(|i| i.1).map(|(x, _)| (base * x, b * x)));
            for (tip, along) in tips {
                if along.length_squared() > 0.0 && tip.is_finite() {
                    // (as far as the slider goes either way, and no further than is in sight)
                    if let Some((from, to)) = near(tip - along * (shift::RANGE + c), tip + along * (shift::RANGE - c), 7.0) {
                        now.dashed(f, from, to, 1.1, shift::SHIFT.a(0.55));
                    }
                    now.dot(f, tip, 5.0, shift::SHIFT.a(0.8));
                }
            }
        }
        if self.shift.of != shift::Of::Special {
            self.draw_outer(f, cx, base);
        }
        let narrow = f.view_size().x < 700.0;
        if narrow && cx.split {
            return;
        }
        let Some(rect) = cx.chart(f, "shift", Vec2::new(300.0, if narrow { 200.0 } else { 226.0 })) else { return };
        let (base, b) = (base.as_dmat3(), b.as_dmat3());
        let det = |x: f64| (base - b * x).determinant();
        let flat = shift::roots(&det, -shift::RANGE as f64, shift::RANGE as f64);
        // (the dot can be dragged while the picture shows the map itself)
        let handle = (cx.settled && !self.shift.moving()).then_some(63);
        if let Some(to) = shift::chart(f, rect, &det, c as f64, &flat, &self.shift.titles(), handle) {
            self.retake(shift::State { c: to as f32, ..self.shift });
        }
    }

    /// The arrows of an outer product taken off: `p`, along which what lands is moved,
    /// in space after the map; the arrow that reads the input (`q`, or `p` again) in
    /// space before it, with the inputs it reads as 0 (a disc of the plane at right
    /// angles to it); and where those land, which is the same for every `c`. `base` is
    /// the matrix at `c = 0`.
    fn draw_outer(&mut self, f: &mut Frame, cx: &mut Cx, base: Mat3) {
        let (was, now, split) = (cx.was, cx.now, cx.split);
        let pair = self.shift.of == shift::Of::Pair;
        let (p, reads) = (self.shift.p, self.shift.reads());
        let (lime, pale) = (shift::SHIFT, shift::READS);
        if let Some(n) = reads.try_normalize() {
            // two arrows across it, the first as nearly to the right of the picture as
            // can be (so that it does not swing about as the arrow is dragged)
            let right = [f.cam.right, f.cam.up, f.cam.fwd].into_iter().map(|d| d - n * n.dot(d)).find(|d| d.length() > 0.3).unwrap_or(n.any_orthonormal_vector());
            let (e1, e2) = (right.normalize() * 1.25, n.cross(right.normalize()) * 1.25);
            if split || self.look.before {
                was.disc(f, e1, e2, pale, true);
            }
            if cx.settled {
                let (l1, l2) = (base * e1, base * e2);
                now.disc(f, l1, l2, pale, false);
                // (named at the point of its rim furthest from p's side)
                let t = (-p.dot(l2)).atan2(-p.dot(l1));
                let far = l1 * t.cos() + l2 * t.sin();
                if far.length() > 0.2 {
                    cx.name("kept", now, far, "the same for every $c$", 12.0, pale);
                }
            }
        }
        let live = cx.settled && !self.shift.moving();
        // the arrow that reads, in space before the map: q, or (in a space of its own)
        // p a second time
        if pair || split {
            let name = if pair { "$q$" } else { "$p$" };
            cx.arrow(f, was, reads, 2.4, pale);
            let mut at = reads;
            if live {
                if was.drag(f, 65, &mut at, pale) && at.is_finite() {
                    self.drag_arrow(pair as usize, at);
                }
            } else {
                was.dot(f, at, 7.0, pale);
            }
            cx.name("reads", was, reads, name, 15.0, pale);
        }
        cx.arrow(f, now, p, 2.8, lime);
        let mut at = p;
        if live {
            if now.drag(f, 64, &mut at, lime) && at.is_finite() {
                self.drag_arrow(0, at);
            }
        } else {
            now.dot(f, at, 7.0, lime);
        }
        cx.name("outer", now, p, "$p$", 15.0, lime);
    }

    /// The solid before the map and after it, and the volume it has then.
    fn draw_shape(&mut self, f: &mut Frame, cx: &mut Cx) {
        let (a, was, now) = (cx.a, cx.was, cx.now);
        let det = a.determinant();
        let body = if det >= 0.0 { SOLID } else { INSIDE_OUT };
        let cube = |f: &mut Frame, space: Space, m: Mat3, w: f32, c: Color| {
            for (p, q) in CUBE_EDGES {
                space.line(f, m * Vec3::from(p), m * Vec3::from(q), w, c);
            }
        };
        match self.shape {
            Shape::Cube => {
                if cx.split || self.look.before {
                    cube(f, was, Mat3::IDENTITY, 1.0, pal::DIM.a(if cx.split { 0.8 } else { 0.5 }));
                }
                shaded_solid(f, now.at(Vec3::ZERO), a.x_axis, a.y_axis, a.z_axis, body, self.look.solid);
                cube(f, now, a, 1.6, pal::WHITE.a(0.85));
                for (p, q) in CUBE_EDGES {
                    cx.busy(f, now, a * Vec3::from(p), a * Vec3::from(q));
                }
            }
            Shape::Ball => {
                // the ball of radius 1 as three circles, and the stretched ball they land on
                for (p, q) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
                    if cx.split || self.look.before {
                        was.path(f, ring(p, q), 1.0, pal::DIM.a(if cx.split { 0.8 } else { 0.5 }));
                    }
                    now.path(f, ring(p, q).into_iter().map(|x| a * x), 1.8, body);
                }
            }
            Shape::Dots => {
                for (p, c) in lattice() {
                    if cx.split {
                        was.ball(f, p, 0.06, c);
                    }
                    now.ball(f, a * p, 0.085, c);
                }
            }
        }
        if let Some(volume) = self.shape.volume() {
            let centre = if self.shape == Shape::Cube { a * Vec3::splat(0.5) } else { Vec3::ZERO };
            cx.name("volume", now, centre, format!("volume ${}$", fmt(volume * det)), 13.0, pal::WHITE);
        }
    }

    /// The basis arrows and where they land: the columns of the matrix, to be dragged.
    fn draw_columns(&mut self, f: &mut Frame, cx: &mut Cx) {
        let (was, now) = (cx.was, cx.now);
        let cols = columns(cx.a);
        for k in 0..3 {
            // the arrow as it was: one step along its axis
            let mut e = Vec3::ZERO;
            e[k] = 1.0;
            if cx.split {
                cx.arrow(f, was, e, 2.6, COLUMNS[k]);
                cx.name(("basis", k), was, e, format!("$e_{}$", k + 1), 15.0, COLUMNS[k]);
            } else if self.look.before {
                was.arrow(f, Vec3::ZERO, e, 1.3, COLUMNS[k].a(0.45));
            }
            if self.look.depth {
                now.shadow(f, cols[k], COLUMNS[k]);
            }
            cx.arrow(f, now, cols[k], 3.4, COLUMNS[k]);
            let mut p = cols[k];
            if cx.settled && !self.by_inputs && !self.moves.on {
                if now.drag(f, 10 + k as u32, &mut p, COLUMNS[k]) {
                    self.drag_column(k, p);
                }
            } else {
                now.dot(f, p, 7.0, COLUMNS[k]);
            }
            cx.name(("column", k), now, cols[k], format!("$Ae_{}$", k + 1), 16.0, COLUMNS[k]);
        }
    }

    /// The inputs and where they land; their sum; the map applied again and again.
    fn draw_inputs(&mut self, f: &mut Frame, cx: &mut Cx) {
        let (a, was, now) = (cx.a, cx.was, cx.now);
        // (while the map is set by where u, v and w land, all three are shown)
        let shown = [self.show_v || self.by_inputs || theorems::needs_v(&self.theorems), self.second || self.by_inputs, self.by_inputs];
        if self.second && shown[0] {
            let (v, w) = (self.v, self.w);
            for (from, to) in [(v, v + w), (w, v + w)] {
                was.dashed(f, from, to, 1.0, pal::DIM.a(0.6));
                now.dashed(f, a * from, a * to, 1.1, pal::DIM.a(0.8));
            }
            cx.arrow(f, now, a * (v + w), 2.0, pal::DIM);
            cx.name("sum landed", now, a * (v + w), "$A(v + w) = Av + Aw$", 13.0, pal::DIM);
        }
        if self.show_repeat && shown[0] {
            let mut p = a * self.v;
            for k in 2u32..=24 {
                let next = a * p;
                if !next.is_finite() || next.length() > 1e4 {
                    break;
                }
                let fade = 1.0 - k as f32 / 30.0;
                now.line(f, p, next, 1.0, INPUT.a(0.35 * fade));
                now.dot(f, next, 6.5 - 0.12 * k as f32, INPUT.a(0.85 * fade));
                if k <= 3 {
                    cx.name(("power", k), now, next, format!("$A^{k}v$"), 12.0, INPUT.a(0.8));
                }
                p = next;
            }
        }
        let inputs: Vec<(usize, Vec3, Color, &str, &str)> = [(0, self.v, INPUT, "$v$", "$Av$"), (1, self.w, OTHER, "$w$", "$Aw$"), (2, self.u, THIRD, "$u$", "$Au$")].into_iter().filter(|i| shown[i.0]).collect();
        for (k, p, color, name, landed) in inputs {
            if cx.split {
                was.arrow(f, Vec3::ZERO, p, 2.2, color);
            } else {
                was.dashed(f, Vec3::ZERO, p, 1.5, color.a(0.6));
            }
            cx.busy(f, was, Vec3::ZERO, p);
            if self.look.depth {
                was.shadow(f, p, color);
                now.shadow(f, a * p, color);
            }
            cx.arrow(f, now, a * p, 2.6, color);
            let mut q = p;
            if was.drag(f, 20 + k as u32, &mut q, color) {
                if self.by_inputs {
                    self.drag_input(k, q);
                } else {
                    *self.input_mut(k) = q;
                }
            }
            if self.by_inputs && cx.settled {
                let mut q = a * p;
                if now.drag(f, 23 + k as u32, &mut q, color) {
                    self.drag_landing(k, q);
                }
            }
            cx.name(("input", k), was, p, name, 15.0, color);
            cx.name(("landed", k), now, a * p, landed, 15.0, color);
        }
    }

    /// What the picture answers the pointer with, for what it rests on in the panel
    /// or over the picture: an entry of the matrix as a coordinate of the arrow it
    /// belongs to; a kind as where the basis arrows would land under the nearest map
    /// of that kind; the solid's edges, brighter; an input, with the angle from it to
    /// where it lands. (A layer looked at is drawn as the layer it is.)
    fn draw_lit(&mut self, f: &mut Frame, cx: &mut Cx, lit: Option<Lit>) {
        let Some(lit) = lit else { return };
        let (a, was, now) = (cx.a, cx.was, cx.now);
        match lit {
            Lit::Entry(i, j) if i < 3 && j < 3 => {
                let (tip, color) = (columns(a)[j], COLUMNS[j]);
                // (entry i of column j: how far the tip of arrow j is along axis i,
                // drawn to the tip from the point with that coordinate 0)
                let mut foot = tip;
                foot[i] = 0.0;
                now.dot(f, tip, 26.0, color.a(0.28));
                now.dashed(f, foot, tip, 1.8, pal::WHITE.a(0.9));
                now.dot(f, foot, 5.0, pal::WHITE.a(0.9));
                if let Some(px) = on_screen(f, now.at((foot + tip) * 0.5)) {
                    bench::tip(f, px, Vec2::new(1.0, 0.0), &format!("${}$", num(tip[i] as f64, 2)), pal::WHITE);
                }
            }
            Lit::Kind(k) => {
                let facts = Facts3::of(self.m.as_dmat3());
                let Some(kind) = KINDS3.get(k).filter(|kind| !facts.is(**kind) && cx.settled) else { return };
                let ghost = kind.nearest(facts.m).as_mat3();
                if !ghost.is_finite() {
                    return;
                }
                for j in 0..3 {
                    let (tip, to, color) = (columns(a)[j], columns(ghost)[j], COLUMNS[j].mix(pal::WHITE, 0.25));
                    now.dashed(f, Vec3::ZERO, to, 2.4, color);
                    now.line(f, tip, to, 1.0, pal::WHITE.a(0.55));
                    now.dot(f, to, 9.0, color);
                }
                if let (Some(px), Some(from)) = (on_screen(f, now.at(ghost.x_axis)), on_screen(f, now.at(a.x_axis))) {
                    bench::tip(f, px, px - from, &format!("the nearest: {}", words::name(*kind)), pal::TEXT);
                }
            }
            Lit::Shape if self.shape == Shape::Cube => {
                for (p, q) in CUBE_EDGES {
                    now.line(f, a * Vec3::from(p), a * Vec3::from(q), 3.0, pal::WHITE);
                }
            }
            Lit::Input(k) if k < 3 => {
                let x = self.inputs()[k];
                let y = a * x;
                was.dot(f, x, 24.0, INPUT.a(0.25));
                now.dot(f, y, 24.0, INPUT.a(0.25));
                let angle = x.angle_between(y);
                if x.length() > 1e-4 && y.length() > 1e-4 && angle > 1e-3 && angle < PI - 1e-3 {
                    // the angle from the input to where it lands, as an arc about 0 in
                    // the plane of the two
                    let (from, to) = (x.normalize(), y.normalize());
                    let r = (0.45 * x.length().min(y.length())).max(0.3);
                    let along = |t: f32| (from * ((1.0 - t) * angle).sin() + to * (t * angle).sin()) / angle.sin() * r;
                    now.path(f, (0..=32).map(|t| along(t as f32 / 32.0)), 1.8, pal::WHITE.a(0.85));
                    if let (Some(px), Some(o)) = (on_screen(f, now.at(along(0.5))), on_screen(f, now.at(Vec3::ZERO))) {
                        bench::tip(f, px, px - o, &format!("{:.1}°", angle.to_degrees()), pal::WHITE);
                    }
                }
            }
            _ => {}
        }
    }

    /// The probe: the point of the floor (of space before the map) under the pointer,
    /// and where the map, as it is on the picture now, sends it, with a faint drop
    /// from there to the floor. Only while the floor's grid is shown; not while
    /// something is held, or the pointer is on a handle or on what lies over the
    /// picture; and no further out than the grid is worth reading.
    fn draw_probe(&self, f: &mut Frame, cx: &Cx) {
        if !(self.look.probe && self.look.floor_on) || f.ptr.down || f.handles.on_handle() || f.handles.captured() {
            return;
        }
        let (a, was, now) = (cx.a, cx.was, cx.now);
        let Some(px) = crate::scenes::stats::plot::pointer(f) else { return };
        let Some(x) = f.ptr.pos.and_then(|p| f.cam.pick_plane(p, was.at(Vec3::ZERO), Vec3::Z)).map(|hit| hit - was.shift) else { return };
        if !x.is_finite() || x.length() > 6.0 {
            return;
        }
        let x = Vec3::new(x.x, x.y, 0.0);
        let y = a * x;
        was.dot(f, x, 6.0, PROBE.a(0.9));
        if !cx.split {
            now.arrow(f, x, y, 1.4, PROBE.a(0.85));
        }
        now.dashed(f, y, Vec3::new(y.x, y.y, 0.0), 1.0, PROBE.a(0.45));
        now.dot(f, y, 7.0, PROBE);
        let says = format!(r"${} \to {}$", tuple(&[x.x, x.y, 0.0], 2), tuple(&[y.x, y.y, y.z], 2));
        let at = on_screen(f, now.at(y)).unwrap_or(px);
        bench::tip(f, at, if at == px { Vec2::new(1.0, 1.0) } else { at - px }, &says, PROBE);
    }

    /// Where the two spaces lie on the picture: on top of each other, or side by side
    /// (one above the other in an upright window, below what is written over the
    /// picture's top, which ends at `top` logical pixels).
    fn spaces(&self, f: &Frame, top: f32) -> (Space, Space) {
        let fade = self.look.depth;
        if !self.split {
            return (Space { shift: Vec3::ZERO, fade }, Space { shift: Vec3::ZERO, fade });
        }
        let view = f.view_size();
        let wpp = f.cam.world_per_px(f.cam.target()) * f.px;
        if view.y > view.x * 1.15 {
            // the middles of the upper and the lower half of what is left under the writing
            let left = (view.y - top).max(view.y * 0.5);
            let up = |px: f32| Space { shift: f.cam.up * (wpp * (view.y * 0.5 - px)), fade };
            (up(top + left * 0.25), up(top + left * 0.75))
        } else {
            let d = f.cam.right * (wpp * view.x * 0.25);
            (Space { shift: -d, fade }, Space { shift: d, fade })
        }
    }
}

impl Scene for LinearMap3 {
    fn view(&self) -> View {
        self.fitting_view()
    }

    fn take_view(&mut self) -> Option<View> {
        self.wanted.take()
    }

    fn link(&self) -> Option<String> {
        (self.linked != self.opened).then(|| self.linked.clone())
    }

    fn open_link(&mut self, state: &str) {
        self.take_state(state);
        self.linked = self.state();
    }

    fn animated(&self) -> bool {
        self.playing || self.glide.is_some() || self.shift.moving()
    }

    fn settings(&self, s: &mut ViewSettings) {
        s.grid_alpha = 0.10;
    }

    fn grid_strength(&self) -> f32 {
        if self.look.floor_on {
            self.look.floor
        } else {
            0.0
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        // The controls first, each saying what it does on being hovered over; then what
        // the scene has found out about the map; and at the foot, everything there is
        // to read: what this is, what the controls do, the key and the words.
        // (what the pointer rests on here that the picture answers: found afresh)
        self.lit = None;
        ui::section(ui, "Matrix");
        let mut entries = self.m.transpose().to_cols_array_2d();
        let (changed, over) = bench::matrix_edit(ui, &mut entries, COLUMNS, ENTRY_MAX);
        if changed {
            (self.m, self.glide) = (Mat3::from_cols_array_2d(&entries).transpose(), None);
        }
        if let Some((i, j)) = over {
            self.lit = Some(Lit::Entry(i, j));
        }
        if let Some(numbers) = bench::matrix_line(ui, &mut self.typed, &mut self.typed_wrong, 3) {
            let to = Mat3::from_cols_slice(&numbers).transpose();
            if to.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
                self.go_to(to);
            } else {
                self.typed_wrong = Some(format!("No entry may be beyond {ENTRY_MAX}."));
            }
        }
        match ui::buttons(ui, &["the identity", "a random matrix"]) {
            Some(0) => self.go_to(Mat3::IDENTITY),
            Some(1) => {
                let m = self.roll();
                self.go_to(m);
            }
            _ => {}
        }
        // a matrix worth knowing, from a list; and things to do to the matrix as it stands
        let named: Vec<(&str, Vec<&str>)> = gallery::groups().iter().map(|(heading, entries)| (*heading, entries.iter().map(|e| e.name).collect())).collect();
        let shown = gallery::name_of(self.m.as_dmat3()).unwrap_or("a matrix worth knowing ...");
        if let Some((g, e)) = bench::dropdown(ui, "gallery", shown, &named) {
            self.go_to(gallery::groups()[g].1[e].m.as_mat3());
        }
        let operations: Vec<&str> = OPERATIONS.iter().map(|o| o.0).collect();
        if let Some((_, k)) = bench::dropdown(ui, "operations", "do to the matrix ...", &[("make it", operations)]) {
            if let Some(to) = OPERATIONS[k].1(self.m.as_dmat3()).map(|m| m.as_mat3()) {
                self.go_to(to);
            }
        }
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.done.is_empty(), egui::Button::new(ui::label_text(ui, "undo", 12.5, None, false))).clicked() {
                self.step_history(true);
            }
            if ui.add_enabled(!self.undone.is_empty(), egui::Button::new(ui::label_text(ui, "redo", 12.5, None, false))).clicked() {
                self.step_history(false);
            }
        });

        ui::section(ui, "You drag");
        let mut by = if self.by_inputs {
            1
        } else if self.moves.on {
            2
        } else {
            0
        };
        if bench::choice(ui, &DRAGS, &mut by) {
            (self.by_inputs, self.moves.on) = (by == 1, by == 2);
        }
        let locks = LOCKS.map(|l| (l.name(), l.note()));
        let kinds = moves::KINDS.map(moves::Kind::control);
        if self.moves.on && !self.by_inputs {
            ui::section(ui, "Move it by");
            let mut k = moves::KINDS.iter().position(|kind| *kind == self.moves.kind).unwrap_or(0);
            if bench::choice(ui, &kinds, &mut k) {
                self.moves.kind = moves::KINDS[k];
            }
            let mut side = !self.moves.after as usize;
            if bench::choice(ui, &moves::SIDES, &mut side) {
                self.moves.after = side == 0;
            }
            if let Some(by) = moves::steps(&mut self.moves, ui) {
                self.go_by(by);
            }
            bench::option(ui, &mut self.snap, OPT_SNAP);
        } else if !self.by_inputs {
            ui::section(ui, "While dragging, keep");
            let mut k = LOCKS.iter().position(|l| *l == self.lock).unwrap_or(0);
            if bench::choice(ui, &locks, &mut k) {
                self.lock = LOCKS[k];
                self.go_to(fit_for(self.lock, self.m));
            }
            bench::option(ui, &mut self.snap, OPT_SNAP);
        }

        // (what several parts of the panel below go by)
        let facts = Facts3::of(self.m.as_dmat3());
        let shown = [self.show_v || self.by_inputs, self.second || self.by_inputs, self.by_inputs];
        let [e1, e2, e3] = [0, 1, 2].map(|k| tint(pal::AXIS[k], &format!("e_{}", k + 1)));
        if bench::fold(ui, "Take a multiple of a matrix off", false, if self.shift.on { "on" } else { "" }) {
        bench::option(ui, &mut self.shift.on, shift::OPT_SHIFT);
        if self.shift.on {
            let names: Vec<&str> = shift::SPECIAL3.iter().map(|s| s.0).collect();
            let outers: Vec<&str> = shift::OUTERS.iter().map(|o| o.0).collect();
            let chosen = match self.shift.of {
                shift::Of::Special => shift::SPECIAL3[self.shift.b.min(shift::SPECIAL3.len() - 1)].0,
                of => shift::OUTERS.iter().find(|o| o.1 == of).map_or("", |o| o.0),
            };
            if let Some((g, k)) = bench::dropdown(ui, "special", chosen, &[("an outer product: drag its arrows", outers), ("a special matrix", names)]) {
                // (from here: the matrix as it stands is the one at c = 0)
                let (of, b) = if g == 1 { (shift::Of::Special, k) } else { (shift::OUTERS[k].1, self.shift.b) };
                self.shift = shift::State { on: true, of, b, c: 0.0, to: None, arrows: None, ..self.shift };
            }
            let outer = self.shift.of != shift::Of::Special;
            if outer {
                if let Some((p, q)) = shift::arrows_edit(&self.shift, ui, 3) {
                    self.glide = None;
                    self.retake(shift::State { p, q, arrows: None, ..self.shift });
                }
            }
            let mut c = self.shift.c;
            ui::slider(ui, "$c$", &mut c, -shift::RANGE..=shift::RANGE);
            if c != self.shift.c {
                self.glide = None;
                self.retake(shift::State { c, to: None, ..self.shift });
            }
            // A, the matrix at c = 0, and where A − cB is flat
            let b = self.special();
            let base = (self.m + b * self.shift.c).as_dmat3();
            ui::equation(ui, &format!("A = {}", bmatrix(&[base.row(0).to_array(), base.row(1).to_array(), base.row(2).to_array()], 2)));
            if outer {
                let b = b.as_dmat3();
                ui::equation(ui, &format!("{} = {}", self.shift.tex(), bmatrix(&[b.row(0).to_array(), b.row(1).to_array(), b.row(2).to_array()], 2)));
            }
            let flat = shift::roots(&|x| (base - b.as_dmat3() * x).determinant(), -shift::RANGE as f64, shift::RANGE as f64);
            let mut labels = vec!["back to $c = 0$".to_string(), "call this $c = 0$".to_string()];
            labels.extend(flat.iter().take(3).map(|r| format!("flat at $c = {}$", num(*r, 2))));
            let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
            match ui::buttons(ui, &labels) {
                Some(0) => self.shift.send(0.0),
                Some(1) => (self.shift.c, self.shift.to) = (0.0, None),
                Some(k) => {
                    if let Some(r) = flat.get(k - 2) {
                        self.shift.send(*r as f32);
                    }
                }
                None => {}
            }
            if outer {
                // the arrows made 1 long, and p laid along an eigenvector of A
                let lines: Vec<(f64, DVec3)> = Facts3::of(base).eigen.real.iter().filter_map(|r| r.along.first().map(|d| (r.l, *d))).collect();
                let mut labels = vec![if self.shift.of == shift::Of::Pair { "make $p$ and $q$ 1 long".to_string() } else { "make $p$ 1 long".to_string() }];
                labels.extend(lines.iter().map(|(l, _)| format!(r"$p$ onto the eigenvector for $\lambda = {}$", num(*l, 2))));
                let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
                let (p, q) = (self.shift.p, self.shift.q);
                match ui::buttons(ui, &labels) {
                    Some(0) => self.shift.send_arrows(p.try_normalize().unwrap_or(p), q.try_normalize().unwrap_or(q)),
                    Some(k) => {
                        if let Some((_, v)) = lines.get(k - 1) {
                            // (the way p points already, of the two ways along the line)
                            let v = v.as_vec3().normalize_or_zero();
                            self.shift.send_arrows(if v.dot(p) < 0.0 { -v } else { v }, q);
                        }
                    }
                    None => {}
                }
                shift::numbers(&self.shift, &self.outer_numbers(), ui);
            }
        }

        // every thing on the picture, each with a switch of its own
        }
        if bench::fold(ui, "On the picture", true, "") {
        bench::fade(ui, &mut self.look.floor_on, &mut self.look.floor, OPT_FLOOR);
        bench::fade(ui, &mut self.show_volume, &mut self.look.solid, OPT_VOLUME);
        if self.show_volume {
            let mut k = SHAPES.iter().position(|s| *s == self.shape).unwrap_or(0);
            if ui::choice(ui, &SHAPES.map(Shape::name), &mut k) {
                self.shape = SHAPES[k];
            }
        }
        bench::option(ui, &mut self.look.names, OPT_NAMES);
        bench::option(ui, &mut self.look.before, OPT_BEFORE);
        bench::option(ui, &mut self.look.tags, OPT_TAGS);
        bench::option(ui, &mut self.look.matrix, OPT_MATRIX);
        bench::option(ui, &mut self.look.probe, OPT_PROBE);
        bench::option(ui, &mut self.look.depth, OPT_DEPTH);
        let mut split = self.split;
        bench::option(ui, &mut split, OPT_SPLIT);
        self.set_split(split);
        // (while the map is set by where u, v and w land, all three are shown)
        let (mut v, mut second) = (shown[0], shown[1]);
        bench::option(ui, &mut v, OPT_INPUT);
        bench::option(ui, &mut second, OPT_SECOND);
        if !self.by_inputs {
            (self.show_v, self.second) = (v, second);
        }
        bench::option(ui, &mut self.show_repeat, OPT_REPEAT);
        match ui::buttons(ui, &["everything", "a bare picture"]) {
            Some(0) => {
                self.look = Look::FULL;
                self.show_v = true;
            }
            Some(1) => {
                // (the map's own arrows and nothing else: v goes too, unless it is a handle)
                self.look = Look::BARE;
                (self.show_v, self.second, self.show_repeat, self.show_volume) = (false, false, false, false);
            }
            _ => {}
        }

        }
        let layers: Vec<&str> =
            [(self.show_stretch, "stretch"), (self.show_eigen, "eigenvectors"), (self.show_undo, "undo"), (self.show_flow, "flow"), (self.show_parts, "parts")].into_iter().filter_map(|(on, name)| on.then_some(name)).collect();
        if bench::fold(ui, "Layers", false, &layers.join(", ")) {
        bench::option(ui, &mut self.show_stretch, OPT_STRETCH);
        if self.show_stretch {
            stretch::controls(&mut self.stretch, ui);
        }
        bench::option(ui, &mut self.show_eigen, OPT_EIGEN);
        if self.show_eigen {
            eigen::controls(&mut self.eigen, ui);
        }
        bench::option(ui, &mut self.show_undo, OPT_UNDO);
        if self.show_undo {
            undo::controls(&mut self.undo, ui);
        }
        bench::option(ui, &mut self.show_flow, flow::OPT_FLOW);
        bench::option(ui, &mut self.show_parts, OPT_PARTS);

        }
        if bench::fold(ui, "Theorems", false, if self.theorems.which.is_some() { "one shown" } else { "" }) {
        theorems::controls(&mut self.theorems, ui);

        // the map taken apart into simpler maps, and put together again a factor at a time
        }
        if bench::fold(ui, "Take it apart", false, if self.route == Route::Straight { "" } else { "in steps" }) {
        let groups: Vec<(&str, Vec<&str>)> = steps::GROUPS.iter().map(|(heading, routes)| (*heading, routes.iter().map(|r| r.name()).collect())).collect();
        if let Some((g, e)) = bench::dropdown(ui, "routes", self.route.name(), &groups) {
            self.route = steps::GROUPS[g].1[e];
            self.replay();
        }
        ui.horizontal(|ui| {
            if ui.button("replay").clicked() {
                self.replay();
            }
            // one button a step: to the picture as it is after that many
            let stages = steps::moving(self.route, self.m.as_dmat3()).len();
            if stages > 1 {
                for k in 0..=stages {
                    let at = (self.morph * stages as f32 - k as f32).abs() < 1e-3 && !self.playing;
                    if ui.selectable_label(at, ui::label_text(ui, &k.to_string(), 12.5, None, false)).on_hover_text("the picture after this many of the steps").clicked() {
                        (self.morph, self.playing) = (k as f32 / stages as f32, false);
                    }
                }
            }
        });
        ui::slider(ui, "progress", &mut self.morph, 0.0..=1.0);
        match steps::steps(self.route, self.m.as_dmat3()) {
            Ok(factors) if self.route != Route::Straight => {
                ui::equation(ui, self.route.formula());
                // (in the order they are applied: the factor written last comes first)
                for (k, factor) in factors.iter().rev().enumerate() {
                    let lead = if k == 0 {
                        "First"
                    } else if k + 1 == factors.len() {
                        "Last"
                    } else {
                        "Then"
                    };
                    let detail = steps::detail(factor.m);
                    ui::equation(ui, &format!("{} = {}", factor.name, factor.tex));
                    if factor.idle {
                        ui::note(ui, &format!("{lead}: nothing to do, it is the identity."));
                    } else {
                        ui::note(ui, &format!("{lead}: {}{}{}.", factor.what, if detail.is_empty() { "" } else { ", " }, detail));
                    }
                }
            }
            Ok(_) => {}
            Err(why) => {
                ui::note(ui, &format!("{why} The picture goes straight there instead."));
                if let Some((label, to)) = steps::remedy(self.route, self.m.as_dmat3()) {
                    if ui.button(label).clicked() {
                        self.go_to(to.as_mat3());
                    }
                }
            }
        }

        }
        if bench::fold(ui, "What kind of map it is", false, "") {
        ui::note(ui, &words::describe(&facts).text);
        let offs: Vec<f64> = KINDS3.iter().map(|k| k.off(facts.m)).collect();
        let rows: Vec<(&str, &str, bool, f64)> = KINDS3.iter().enumerate().map(|(i, k)| (words::name(*k), words::means(*k), facts.is(*k), offs[i])).collect();
        let (go, over) = bench::kinds_list(ui, &rows, 3);
        if let Some(kind) = go {
            self.go_to(KINDS3[kind].nearest(facts.m).as_mat3());
        }
        if let Some(kind) = over {
            self.lit = Some(Lit::Kind(kind));
        }

        }
        if bench::fold(ui, "Numbers", false, "") {
        if bench::readout(ui, r"$\det A$ (volume scale)", format!("${}$", num(facts.det, 3))) {
            self.lit = Some(Lit::Shape);
        }
        ui::readout(ui, r"$\tr A$", format!("${}$", num(facts.trace, 3)));
        ui::readout(ui, r"$\rank A$", format!("${}$", facts.rank));
        ui::readout(
            ui,
            "space is",
            match (facts.rank, facts.flip > 0.0) {
                (3, true) => "the right way out",
                (3, false) => "turned inside out",
                (2, _) => "squashed onto a plane",
                (1, _) => "squashed onto a line",
                _ => "squashed onto a point",
            },
        );
        // (an input's rows: the picture answers the pointer on any of them)
        let landing = |ui: &mut egui::Ui, name: &str, p: DVec3| {
            let q = facts.m * p;
            let mut over = bench::readout(ui, &format!("${name}$"), format!("${}$", tuple(&[p.x, p.y, p.z], 2)));
            over |= bench::readout(ui, &format!("$A{name}$"), format!("${}$", tuple(&[q.x, q.y, q.z], 2)));
            if p.length() > 1e-9 {
                over |= bench::readout(ui, &format!("$|A{name}| / |{name}|$ (stretch)"), format!("${}$", num(q.length() / p.length(), 3)));
                if q.length() > 1e-9 {
                    over |= bench::readout(ui, &format!("angle from ${name}$ to $A{name}$"), format!("{:.1}°", p.angle_between(q).to_degrees()));
                }
            }
            over
        };
        if shown[0] && landing(ui, "v", self.v.as_dvec3()) {
            self.lit = Some(Lit::Input(0));
        }
        if shown[1] && landing(ui, "w", self.w.as_dvec3()) {
            self.lit = Some(Lit::Input(1));
        }
        if shown[0] && shown[1] {
            let (v, w) = (self.v.as_dvec3(), self.w.as_dvec3());
            let (av, aw) = (facts.m * v, facts.m * w);
            let between = |p: DVec3, q: DVec3| if p.length() * q.length() > 1e-12 { format!("{:.1}°", p.angle_between(q).to_degrees()) } else { "none".to_string() };
            ui::readout(ui, "angle between $v$ and $w$: before, after", format!("{}, {}", between(v, w), between(av, aw)));
            ui::readout(ui, r"$v \cdot w$, $Av \cdot Aw$", format!("${}, {}$", num(v.dot(w), 3), num(av.dot(aw), 3)));
        }
        if self.by_inputs {
            let basis = DMat3::from_cols(self.u.as_dvec3(), self.v.as_dvec3(), self.w.as_dvec3());
            if basis.determinant().abs() > 1e-6 {
                let b = basis.inverse() * facts.m * basis;
                ui::note(ui, "With $u$, $v$ and $w$ as the basis (every arrow written as so much of each), the same map has the matrix");
                ui::equation(ui, &format!(r"\begin{{bmatrix}} u & v & w \end{{bmatrix}}^{{-1}} A \begin{{bmatrix}} u & v & w \end{{bmatrix}} = {}", bmatrix(&[[b.x_axis.x, b.y_axis.x, b.z_axis.x], [b.x_axis.y, b.y_axis.y, b.z_axis.y], [b.x_axis.z, b.y_axis.z, b.z_axis.z]], 2)));
                ui::note(ui, "Its entries are others, and so are its singular values and whether it is symmetric. Its determinant, trace, eigenvalues and rank are the same: those belong to the map, not to the basis it is written in.");
            }
        }
        if self.show_volume {
            if let Some(volume) = self.shape.volume() {
                if bench::readout(ui, "the solid's volume: before, after", format!("${}, {}$", num(volume as f64, 3), num(volume as f64 * facts.det, 3))) {
                    self.lit = Some(Lit::Shape);
                }
            }
        }
        if self.show_stretch {
            stretch::numbers(&self.stretch, ui, &facts);
        }
        if self.show_eigen {
            eigen::numbers(&self.eigen, ui, &facts);
        }
        if self.show_undo {
            undo::numbers(&self.undo, ui, &facts);
        }
        if self.show_flow {
            flow::numbers(ui, &facts);
        }
        if self.show_parts {
            let matrix = |m: DMat3| bmatrix(&[[m.x_axis.x, m.y_axis.x, m.z_axis.x], [m.x_axis.y, m.y_axis.y, m.z_axis.y], [m.x_axis.z, m.y_axis.z, m.z_axis.z]], 2);
            let (sym, skew) = facts.sym_skew();
            ui::note(ui, "The map taken apart, two ways. As a sum of a symmetric part (a scaling along three lines at right angles) and a skew-symmetric part (which sends every arrow to one at right angles to it):");
            ui::equation(ui, &format!(r"\tfrac{{1}}{{2}}(A + A^\top) = {}", matrix(sym)));
            ui::equation(ui, &format!(r"\tfrac{{1}}{{2}}(A - A^\top) = {}", matrix(skew)));
            let (q, s) = facts.polar();
            ui::note(ui, "As a product $A = QS$: a stretch with no turning ($S$, which is symmetric), then a map that keeps lengths ($Q$):");
            ui::equation(ui, &format!("S = {}", matrix(s)));
            ui::equation(ui, &format!("Q = {}", matrix(q)));
        }
        theorems::numbers(&self.theorems, ui, &facts, self.v.as_dvec3());

        }
        // ----- from here on, reading matter -----
        if bench::fold(ui, "About this scene", false, "") {
        ui::note(ui, &format!(r"A $3 \times 3$ matrix $A$ moves every point of space. Its three columns say where: they are where the arrows ${e1}, {e2}, {e3}$ (one step along each axis) land, and every other point follows, since $(x, y, z) = x e_1 + y e_2 + z e_3$:"));
        ui::equation(ui, &format!(r"A \begin{{bmatrix}} x \\ y \\ z \end{{bmatrix}} = x \, A{e1} + y \, A{e2} + z \, A{e3}"));
        ui::note(ui, "This scene is a bench: set any map you like, and it says what kind of map you have made. The line over the picture says what the map does; the tags under it light up for each kind the map is, and show how far it is from the kinds nearest to it. Click such a tag to go to the nearest map of that kind. Drag the background to turn the view.");
        ui::note(ui, "In the list of kinds, \"away\" is how far the matrix is from the nearest matrix of that kind: the root of the summed squares of the nine differences. \"go\" takes it there.");

        }
        if bench::fold(ui, "What the controls do", false, "") {
        ui::note(ui, bench::ABOUT_FOLDS);
        ui::term(ui, "Charts:", bench::ABOUT_CHARTS[1]);
        ui::term(ui, "The matrix:", "each column is where one arrow lands: the first is $e_1$, the second $e_2$, the third $e_3$. Drag a number sideways, or click it and type. The buttons under it take the map to the identity and to a random matrix.");
        ui::term(ui, "The two lists:", "the first holds matrices worth knowing, by name: choose one and the map goes to it. The second holds things to do to the matrix as it stands (its transpose, its inverse, its square, and so on): choose one and the map goes to the result. Where there is no result (no inverse of a map that squashes space), nothing happens.");
        ui::term(ui, "Undo and redo:", "back to the map as it was before the last change, and on again.");
        bench::about(ui, &DRAGS);
        bench::about(ui, &kinds);
        ui::term(ui, "A move's buttons:", "the first row aims the move along an axis; the row under it makes the move by an exact amount, and shows it on its way.");
        bench::about(ui, &moves::SIDES);
        for lock in &locks[1..] {
            ui::term(ui, &format!("Keep {}:", lock.0), lock.1);
        }
        bench::about(ui, &[OPT_SNAP, OPT_INPUT, OPT_SECOND, OPT_REPEAT, OPT_VOLUME, OPT_SPLIT]);
        ui::term(ui, "Take it apart:", "the list holds ways of writing the map as a product of simpler maps. With one chosen, the picture goes from space as it was (progress 0) to space after the map (progress 1) a factor at a time, the factor written last first; the factors are listed in the order they are applied, and on the picture. \"Replay\" plays it from the start, the numbered buttons go to the picture after that many steps, and the slider goes anywhere between. The arrow tips can be dragged at progress 1. A matrix that has no factorisation of the kind chosen says why not.");
        for route in steps::routes() {
            ui::term(ui, &format!("{}:", route.name()), route.note());
        }
        bench::about(ui, &[OPT_STRETCH]);
        stretch::about(ui);
        bench::about(ui, &[OPT_EIGEN]);
        eigen::about(ui);
        bench::about(ui, &[OPT_UNDO]);
        undo::about(ui);
        bench::about(ui, &[flow::OPT_FLOW]);
        flow::about(ui);
        bench::about(ui, &[OPT_PARTS]);
        theorems::about(ui);
        bench::about(ui, &[shift::OPT_SHIFT]);
        ui::term(ui, "The slider's buttons:", "\"back to $c = 0$\" puts back all that was taken off; \"call this $c = 0$\" keeps the matrix as it stands and starts counting from it; and there is a button for each place where the map goes flat.");
        ui::term(ui, "Of the identity:", shift::OF_IDENTITY);
        ui::term(ui, "Of any other matrix:", shift::OF_ANOTHER);
        ui::term(ui, "Of an outer product:", shift::OF_OUTER);
        ui::term(ui, "An outer product and the eigenvalues:", shift::OF_OUTER_EIGEN);
        ui::term(ui, "An outer product off the identity:", shift::OF_OUTER_IDENTITY);
        ui::note(ui, shift::ARROW_BUTTONS);
        ui::term(ui, "On the picture:", "every thing drawn has a switch of its own; the grid on the floor and the solid have a slider beside theirs that makes them fainter. The button \"a bare picture\" leaves the map's own arrows and what the layers draw; \"everything\" brings the rest back.");
        bench::about(ui, &[OPT_FLOOR, OPT_BEFORE, OPT_MATRIX, OPT_PROBE, OPT_DEPTH]);
        ui::term(ui, "Pointing:", bench::ABOUT_POINTING);
        ui::term(ui, "A link to this picture:", bench::ABOUT_LINK);
        ui::term(ui, "The keyboard, and moving along one axis:", bench::ABOUT_KEYS[1]);

        }
        if bench::fold(ui, "Reading the picture", false, "") {
        let mut key: Vec<(Color, String)> =
            vec![(pal::AXIS[0], format!("$A{e1}, A{e2}, A{e3}$ (red, green, blue arrows): where one step along each axis lands, the columns of $A$; the faint arrows are $e_1$, $e_2$, $e_3$ themselves"))];
        if shown[0] {
            key.push((INPUT, "the white dot $v$, and the white arrow $Av$: where the map sends it".to_string()));
        }
        if shown[1] {
            key.push((OTHER, "the grey dot $w$ and the grey arrow $Aw$; dim, where the sum $v + w$ lands".to_string()));
        }
        if shown[2] {
            key.push((THIRD, "the sand-coloured dot $u$ and the arrow $Au$: a third input".to_string()));
        }
        if self.show_volume {
            key.push((SOLID, "blue: the solid after the map (faint wire: before), with its volume".to_string()));
            key.push((INSIDE_OUT, "pink instead: the map has turned space inside out, and the determinant is negative".to_string()));
        }
        if self.show_stretch {
            key.extend(stretch::key(&self.stretch));
        }
        if self.show_eigen {
            key.extend(eigen::key(&self.eigen));
        }
        if self.show_undo {
            key.extend(undo::key(&self.undo));
        }
        if self.show_flow {
            key.extend(flow::key());
        }
        key.extend(theorems::key(&self.theorems));
        if self.look.probe && self.look.floor_on {
            key.push((PROBE, "pale blue, following the pointer: a point of the floor, and where the map sends it".to_string()));
        }
        if self.shift.on {
            key.push((shift::SHIFT, shift::KEY_TRACKS.to_string()));
            if self.shift.of != shift::Of::Special {
                let pair = self.shift.of == shift::Of::Pair;
                key.push((shift::SHIFT, shift::KEY_P.to_string()));
                if pair {
                    key.push((shift::READS, shift::KEY_Q.to_string()));
                }
                key.push((shift::READS, shift::KEY_KEPT[pair as usize].to_string()));
            }
        }
        let entries: Vec<(Color, &str)> = key.iter().map(|(c, t)| (*c, t.as_str())).collect();
        ui::key(ui, &entries);

        }
        if bench::fold(ui, "Words", false, "") {
        ui::term(ui, "Determinant:", "the volume the unit cube lands with, counted negative if space is turned inside out (as a mirror does: a right hand comes out a left hand). Every volume is scaled by it.");
        ui::term(ui, "Rank:", "how many dimensions space keeps: 3, or 2 if it is squashed onto a plane, 1 if onto a line, 0 if onto a single point.");
        ui::term(ui, "A direction $(a, b, c)$:", "the arrow from $0$ to that point, here always of length 1; \"the line along\" it is the line through $0$ and that point.");
        if self.show_stretch {
            stretch::words(ui);
        }
        if self.show_eigen {
            eigen::words(ui);
        }
        if self.show_undo {
            undo::words(ui);
        }
        if self.show_flow {
            flow::words(ui);
        }
        theorems::words(&self.theorems, ui);
        }
        if self.lit != self.lit_drawn {
            ui.ctx().request_repaint();
        }
        ui::see_also(
            ui,
            &[
                ("linmap2", "the same in the plane, with more to see"),
                ("rotations", "the maps that only turn space"),
                ("subspaces", "what a matrix that squashes space ignores and reaches"),
                ("det", "the determinant as a volume"),
                ("fold", "what a network's layers do to space"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        self.advance(f.dt);
        // (the keys first: the picture drawn in this frame is the one they leave. X, Y
        // and Z choose the axis the arrow keys move the ringed handle along.)
        if !f.ctx.egui_wants_keyboard_input() && f.ctx.memory(|m| m.focused().is_none()) {
            let chosen = f.ctx.input(|i| [egui::Key::X, egui::Key::Y, egui::Key::Z].iter().position(|k| i.key_pressed(*k) && !i.modifiers.ctrl && !i.modifiers.command && !i.modifiers.alt));
            if let Some(axis) = chosen {
                self.axis = axis;
            }
        }
        if let Some((dir, step)) = bench::arrow_keys(f) {
            self.nudge(dir, step);
        }
        let (a, stage) = self.shown();
        let settled = self.morph >= 1.0 && self.glide.is_none();
        let mut room = Room::new(f);
        // what lies over the picture comes first: a click on a button is the button's
        let (under, over) = if self.look.tags { self.overlay(f, &mut room, stage) } else { (f.top_inset + 10.0, None) };
        // What the picture answers: what the pointer has rested on over it for a
        // moment, or what it rests on in the panel (which it cannot, while it is over
        // the picture).
        if over.is_none() {
            self.over = None;
        }
        if f.ptr.pos.is_some() {
            self.lit = None;
        }
        let lit = bench::dwelt(f, over, &mut self.over).or(self.lit);
        self.lit_drawn = self.lit;
        // (a layer that is off, looked at for as long as the pointer rests on its
        // button; the sentence speaks of the stretch)
        let glance = match lit {
            Some(Lit::Layer(k)) => Some(k),
            Some(Lit::Sentence) => Some(2),
            Some(Lit::Shape) if !self.show_volume => Some(1),
            _ => None,
        };
        let wpp = f.cam.world_per_px(Vec3::ZERO) * f.px;
        if wpp.is_finite() && wpp > 0.0 {
            self.wpp = wpp;
        }

        let (was, now) = self.spaces(f, under);
        if self.split {
            // which is which
            let view = f.view_size();
            let (before, after) = if view.y > view.x * 1.15 { (Vec2::new(14.0, under + 6.0), Vec2::new(14.0, (view.y + under) * 0.5 + 6.0)) } else { (Vec2::new(14.0, under + 6.0), Vec2::new(view.x * 0.5 + 12.0, under + 6.0)) };
            f.caption_px(before, "before: space as it was", 12.0, pal::DIM, Align2::LEFT_TOP);
            f.caption_px(after, "after: where the map sends it", 12.0, pal::DIM, Align2::LEFT_TOP);
        }
        // (the charts are the frame's while it is drawn, and the scene's again after; in
        // space they stand over the picture's corner, with the caption's line kept free)
        let mut charts = std::mem::take(&mut self.charts);
        charts.begin(f, false, false, 44.0);
        let mut cx = Cx { was, now, split: self.split, a, facts: Facts3::of(a.as_dmat3()), settled, v: self.v, w: self.second.then_some(self.w), wish: None, room: &mut room, asks: Vec::new(), glance: false, charts: &mut charts, feet: 0.0, names: self.look.names };
        // (the matrix first: it stands at the very foot, under what else is placed there)
        if self.look.matrix {
            let cols = columns(a);
            let rows: Vec<Vec<(String, Color)>> = (0..3).map(|i| (0..3).map(|j| (num(cols[j][i] as f64, 2), COLUMNS[j].mix(pal::WHITE, 0.2))).collect()).collect();
            let name = if self.shift.on { format!(r"$A - c\,{} =$", self.shift.tex()) } else { "$A =$".to_string() };
            cx.matrix(f, &name, &rows);
        }
        // (the route's buttons before the handles in space: a click on a button is the button's)
        self.draw_steps(f, &mut cx, stage);
        // each layer that is on, and the one only being looked at (which gets no chart)
        for (k, on) in [(6, self.show_flow), (1, self.show_volume), (2, self.show_stretch), (3, self.show_eigen), (4, self.show_undo)] {
            if !(on || glance == Some(k)) {
                continue;
            }
            cx.glance = !on;
            match k {
                6 => flow::draw(f, &mut cx),
                1 => self.draw_shape(f, &mut cx),
                2 => stretch::draw(&mut self.stretch, f, &mut cx),
                3 => eigen::draw(&mut self.eigen, f, &mut cx),
                _ => undo::draw(&mut self.undo, f, &mut cx),
            }
            cx.glance = false;
        }
        theorems::draw(&mut self.theorems, f, &mut cx);
        self.draw_shift(f, &mut cx);
        self.draw_columns(f, &mut cx);
        let repeat = self.show_repeat;
        self.show_repeat |= glance == Some(5);
        self.draw_inputs(f, &mut cx);
        self.show_repeat = repeat;
        self.draw_lit(f, &mut cx, lit);
        // the handle the keyboard moves: the last one taken hold of, with its grips
        // (a grip taken hold of leaves it the one, and chooses its axis)
        match f.handles.held() {
            Some(id @ 90..=92) => self.axis = id as usize - 90,
            Some(id) => self.picked = (matches!(id, 10..=12 | 20..=22 | 64 | 65)).then_some(id),
            None => {}
        }
        self.draw_grips(f, &cx);
        self.draw_probe(f, &cx);
        if self.moves.on && !self.by_inputs {
            match moves::draw(&mut self.moves, f, &mut cx, self.m, self.snap) {
                Some(moves::Asked::Set(m)) => cx.wish = Some(m),
                Some(moves::Asked::Go(by)) => self.go_by(by),
                None => {}
            }
        }
        cx.write(f);
        if let Some(m) = cx.wish.take() {
            self.set(m);
        }
        // (noted once the pointer is let go, wherever it was held: on the picture, or
        // on a slider or a number in the panel)
        self.record(!f.ptr.down && !f.ctx.input(|i| i.pointer.any_down()));
        self.linked = self.state();
        charts.finish();
        self.charts = charts;
        if self.look.names {
            let wire = self.show_volume && self.shape == Shape::Cube && (self.split || self.look.before);
            let mut said: Vec<&str> = Vec::new();
            if wire {
                said.push("faint wire cube: the unit cube before the map");
            }
            said.push("drag the background to turn the view");
            if self.picked_point().is_some() {
                said.push(["arrow keys: the ringed handle along $x$ (Y, Z: another axis)", "arrow keys: the ringed handle along $y$ (X, Z: another axis)", "arrow keys: the ringed handle along $z$ (X, Y: another axis)"][self.axis.min(2)]);
            }
            bottom_caption(f, &said, 12.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps3::apart;

    fn random(rng: &mut Rng) -> Mat3 {
        Mat3::from_cols_array(&std::array::from_fn(|_| rng.normal()))
    }

    /// However the slider is moved (to another `c`, an arrow of an outer product
    /// dragged, both sent somewhere by a button), the matrix at `c = 0` stays what it
    /// was, and the panel's numbers are those of the matrices. What the bench cannot
    /// hold is refused whole.
    #[test]
    fn the_matrix_at_c_0_stays_while_the_slider_and_the_arrows_move() {
        let mut rng = Rng::new(31);
        let ofs = [shift::Of::Special, shift::Of::Square, shift::Of::Pair];
        let arrow = |rng: &mut Rng| Vec3::new(rng.normal(), rng.normal(), rng.normal());
        for round in 0..300 {
            let mut scene = LinearMap3::create();
            scene.m = random(&mut rng);
            scene.shift = shift::State { on: true, of: ofs[round % 3], b: round % shift::SPECIAL3.len(), ..scene.shift };
            let base = scene.m.as_dmat3();
            let held = |scene: &LinearMap3| apart((scene.m + scene.special() * scene.shift.c).as_dmat3(), base) < 3e-4;
            assert!(scene.retake(shift::State { c: rng.range(-4.0, 4.0), ..scene.shift }) && held(&scene));
            let before = scene.shift;
            scene.drag_arrow(round % 2, arrow(&mut rng) * 1.2);
            assert!(held(&scene) && scene.shift.c == before.c && (scene.shift.p != before.p || scene.shift.q != before.q));
            assert!(scene.shift.p.length() <= shift::ARROW_MAX + 1e-5 && scene.shift.q.length() <= shift::ARROW_MAX + 1e-5);
            scene.shift.send(rng.range(-4.0, 4.0));
            scene.shift.send_arrows(arrow(&mut rng), arrow(&mut rng));
            let mut frames = 0;
            while scene.shift.moving() {
                scene.advance(1.0 / 60.0);
                assert!(held(&scene), "{round} {frames}");
                frames += 1;
                assert!(frames < 100);
            }
            if scene.shift.of != shift::Of::Special {
                let (o, c) = (scene.outer_numbers(), scene.shift.c as f64);
                let m = scene.m.as_dmat3();
                assert!((o.det[0] + c * (o.det[1] - o.det[0]) - m.determinant()).abs() < 2e-3 * (1.0 + maps3::size(m).powi(3)), "{round}");
                assert!((o.trace - (m.x_axis.x + m.y_axis.y + m.z_axis.z)).abs() < 1e-9 && (o.dot - scene.shift.reads().dot(scene.shift.p) as f64).abs() < 1e-9);
                assert!((o.trace - (base.x_axis.x + base.y_axis.y + base.z_axis.z - c * o.dot)).abs() < 2e-3);
                let (p, reads) = (scene.shift.p.as_dvec3(), scene.shift.reads().as_dvec3());
                assert!(apart(scene.special().as_dmat3(), DMat3::from_cols(p * reads.x, p * reads.y, p * reads.z)) < 1e-5);
            }
        }
        // p dragged close to an eigenvector line of A goes onto it, and the panel says so
        let mut scene = LinearMap3::create();
        scene.m = Mat3::from_cols(Vec3::new(2.0, 1.0, 0.0), Vec3::new(1.0, 2.0, 0.0), Vec3::new(0.0, 0.0, 0.5));
        scene.shift = shift::State { on: true, of: shift::Of::Square, ..scene.shift };
        assert!(scene.retake(shift::State { c: 0.7, ..scene.shift }));
        let before = (scene.m + scene.special() * 0.7).as_dmat3();
        scene.drag_arrow(0, Vec3::new(0.72, 0.69, 0.01));
        let unit = Vec3::new(0.5f32.sqrt(), 0.5f32.sqrt(), 0.0);
        assert!(scene.shift.p.distance(unit) < 1e-5, "{}", scene.shift.p);
        let o = scene.outer_numbers();
        assert!(o.symmetric && o.along.is_some_and(|l| (l - 3.0).abs() < 1e-4), "{o:?}");
        assert!(apart((scene.m + scene.special() * 0.7).as_dmat3(), before) < 1e-5);
        // (that eigenvalue is down by c |p|², the others where they were)
        let mut eigen: Vec<f64> = o.eigen[1].iter().map(|e| e.0).collect();
        eigen.sort_by(f64::total_cmp);
        assert!((eigen[0] - 0.5).abs() < 1e-4 && (eigen[1] - 1.0).abs() < 1e-4 && (eigen[2] - 2.3).abs() < 1e-4, "{eigen:?}");
        // a matrix the bench cannot hold: nothing changes
        scene.m = Mat3::from_diagonal(Vec3::new(ENTRY_MAX - 1.0, 1.0, 1.0));
        scene.shift = shift::State { on: true, ..Default::default() };
        let before = (scene.m, scene.shift);
        assert!(!scene.retake(shift::State { c: -3.0, ..scene.shift }));
        assert_eq!((scene.m, scene.shift), before);
        // (and on its way to one, the slider stops where the bench still can)
        scene.shift.send(-3.0);
        for _ in 0..60 {
            scene.advance(1.0 / 60.0);
        }
        assert!(!scene.shift.moving() && scene.shift.c < 0.0 && scene.shift.c > -1.01 && scene.m.x_axis.x <= ENTRY_MAX, "{:?}", scene.shift);
        assert!(apart((scene.m + scene.special() * scene.shift.c).as_dmat3(), before.0.as_dmat3()) < 1e-4);
        // a track is drawn only as far as is in sight
        let mut rng = Rng::new(32);
        for _ in 0..500 {
            let (a, b) = (arrow(&mut rng) * 6.0, arrow(&mut rng) * 6.0);
            match near(a, b, 7.0) {
                Some((from, to)) => {
                    assert!(from.length() <= 7.001 && to.length() <= 7.001 && (from - a).cross(b - a).length() < 1e-3 && (to - a).cross(b - a).length() < 1e-3);
                    assert!((a.length() > 7.0 || from == a) && (b.length() > 7.0 || to.distance(b) < 1e-4));
                }
                None => assert!(a.length() > 7.0 && b.length() > 7.0),
            }
        }
    }

    /// The scene opens on the map its list calls the one it opens with: of no special
    /// kind (the gallery's own test holds it to that), with three eigenvector lines
    /// (three real eigenvalues, well apart) and no complex pair; and with the
    /// eigenvector layer off. And the bars of charts folded away are set as they
    /// should be.
    #[test]
    fn the_scene_opens_on_a_plain_map_with_three_eigenvector_lines() {
        let scene = LinearMap3::create();
        assert_eq!(gallery::name_of(scene.m.as_dmat3()), Some("the map this scene opens with"));
        assert!(scene.m == OPENING && scene.recorded == scene.kept() && !scene.show_eigen && !scene.shift.on);
        let facts = Facts3::of(OPENING.as_dmat3());
        assert!(facts.eigen.pair.is_none() && facts.eigen.real.len() == 3 && KINDS3.iter().all(|k| !facts.is(*k)));
        let mut l: Vec<f64> = facts.eigen.real.iter().map(|r| r.l).collect();
        l.sort_by(|a, b| b.total_cmp(a));
        assert!((l[0] - 1.6548).abs() < 1e-3 && (l[1] - 1.2274).abs() < 1e-3 && (l[2] - 0.7179).abs() < 1e-3 && (facts.det - 1.458).abs() < 1e-6, "{l:?}");
        for (key, title) in CHARTS {
            assert!(crate::typeset::inspect(title).error.is_none() && crate::headless::mathlint::lint("linmap3", title).is_empty(), "{key}: {title}");
        }
        // what is written beside the pointer, and beside what the pointer rests on
        let lint = |text: &str| assert!(crate::typeset::inspect(text).error.is_none() && crate::headless::mathlint::lint("linmap3", text).is_empty(), "{text}");
        lint(&format!(r"${} \to {}$", tuple(&[1.8, -1.61, 0.0], 2), tuple(&[1.52, -1.07, -0.48], 2)));
        for kind in KINDS3 {
            lint(&format!("the nearest: {}", words::name(kind)));
        }
        lint(&format!(r"$A - c\,{} =$", shift::State { of: shift::Of::Square, ..Default::default() }.tex()));
    }

    /// The arrow keys move the handle last taken hold of, and no other, a step on
    /// along the chosen axis to a round number: a basis arrow's landing place, an
    /// input (the map staying as it is), an arrow of an outer product (the matrix at
    /// $c = 0$ staying as it is). With nothing picked, or the picked handle not on the
    /// picture, nothing moves.
    #[test]
    fn the_arrow_keys_move_the_handle_last_taken_hold_of() {
        let near = |a: Vec3, b: Vec3| (a - b).length() < 1e-5;
        let mut scene = LinearMap3::create();
        scene.morph = 1.0;
        scene.nudge(Vec2::X, 0.1);
        assert!(scene.m == OPENING && scene.picked_point().is_none());
        scene.picked = Some(11);
        scene.nudge(Vec2::X, 0.1);
        scene.axis = 2;
        scene.nudge(Vec2::new(0.0, -1.0), 0.01);
        scene.axis = 1;
        scene.nudge(Vec2::new(-1.0, 0.0), 0.1);
        assert!(near(scene.m.y_axis, Vec3::new(0.5, 0.9, 0.29)) && scene.m.x_axis == OPENING.x_axis && scene.m.z_axis == OPENING.z_axis, "{}", scene.m);
        // an input: the map stays
        let m = scene.m;
        scene.picked = Some(20);
        scene.axis = 2;
        scene.nudge(Vec2::Y, 0.1);
        assert!(near(scene.v, Vec3::new(1.0, 1.4, 0.9)) && scene.m == m);
        // an arrow of an outer product: the matrix at c = 0 stays
        scene.picked = Some(64);
        scene.nudge(Vec2::X, 0.1);
        assert!(scene.m == m && scene.picked_point().is_none());
        scene.shift = shift::State { on: true, of: shift::Of::Pair, ..scene.shift };
        assert!(scene.retake(shift::State { c: 0.5, ..scene.shift }));
        let base = scene.m + scene.special() * scene.shift.c;
        scene.axis = 0;
        scene.nudge(Vec2::X, 0.1);
        assert!(near(scene.shift.p, Vec3::new(0.5, 0.6, 0.64)) && (scene.m + scene.special() * scene.shift.c - base).to_cols_array().iter().all(|d| d.abs() < 1e-5), "{}", scene.shift.p);
        scene.picked = Some(65);
        scene.axis = 1;
        scene.nudge(Vec2::new(0.0, -1.0), 0.1);
        assert!(near(scene.shift.q, Vec3::new(0.8, 0.3, -0.48)) && (scene.m + scene.special() * scene.shift.c - base).to_cols_array().iter().all(|d| d.abs() < 1e-5), "{}", scene.shift.q);
    }

    /// A link leads back to the state it was made in. The scene as it opens needs
    /// none; any other state, written into a link and taken up by a scene just
    /// opened, is that state again (to the four decimals a link carries, and so
    /// exactly, once taken up); a link written by hand is read the same way; and one
    /// that cannot be read changes nothing but what a link always resets.
    #[test]
    fn a_link_leads_back_to_the_state_it_was_made_in() {
        let mut scene = LinearMap3::create();
        assert!(scene.link().is_none() && scene.state() == scene.opened);
        let routes: Vec<Route> = steps::routes().collect();
        let theorems: Vec<theorems::Which> = theorems::GROUPS.iter().flat_map(|g| g.1.iter()).map(|t| t.which).collect();
        let ofs = [shift::Of::Special, shift::Of::Square, shift::Of::Pair];
        let mut rng = Rng::new(77);
        for round in 0..200 {
            let mut scene = LinearMap3::create();
            scene.m = random(&mut rng);
            scene.v = Vec3::new(rng.normal(), rng.normal(), rng.normal());
            scene.w = Vec3::new(rng.normal(), rng.normal(), rng.normal());
            scene.u = Vec3::new(rng.normal(), rng.normal(), rng.normal());
            (scene.show_stretch, scene.show_eigen, scene.second, scene.look.probe, scene.look.floor_on) = (round % 2 == 0, round % 3 == 0, round % 5 == 0, round % 7 != 0, round % 4 != 0);
            scene.route = routes[round % routes.len()];
            scene.theorems.which = (round % 3 == 1).then(|| theorems[round % theorems.len()]);
            if round % 2 == 1 {
                scene.shift = shift::State { on: true, of: ofs[round % 3], b: round % shift::SPECIAL3.len(), c: rng.range(-3.0, 3.0), ..scene.shift };
                scene.shift.p = Vec3::new(rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1.5, 1.5));
                scene.shift.q = Vec3::new(rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), rng.range(-1.5, 1.5));
            }
            let link = scene.state();
            assert!(link.chars().all(|c| c.is_ascii_alphanumeric() || "-.,=&".contains(c)), "{link}");
            // (taken up once: the state to four decimals; and that state is a fixed point)
            let mut other = LinearMap3::create();
            other.open_link(&link);
            let again = other.state();
            assert_eq!(again, link);
            assert!((other.m - scene.m).to_cols_array().iter().all(|d| d.abs() < 6e-5) && (other.v - scene.v).length() < 1e-4);
            assert!(other.route == scene.route && other.theorems.which == scene.theorems.which && other.shift.on == scene.shift.on);
            assert!(!scene.shift.on || (other.shift.of == scene.shift.of && (other.shift.c - scene.shift.c).abs() < 6e-5));
            assert!(other.link().as_deref() == Some(link.as_str()) && other.done.is_empty() && other.morph == 1.0 && !other.playing);
            // back to the scene as it opens: nothing in the address but its name
            other.open_link(&LinearMap3::create().opened.clone());
            assert!(other.link().is_none(), "{:?}", other.link());
        }
        // one written by hand
        let mut scene = LinearMap3::create();
        scene.open_link("m=2,0,0,0,0.5,0,0,0,1&on=gax&sub=s1&c=0.5&by=qr&thm=gershgorin");
        assert!(scene.m == Mat3::from_diagonal(Vec3::new(2.0, 0.5, 1.0)) && scene.split && scene.show_volume && scene.look.floor_on && !scene.show_v);
        assert!(scene.shift.on && scene.shift.of == shift::Of::Special && scene.shift.b == 1 && scene.shift.c == 0.5);
        assert!(scene.route == Route::Qr && scene.theorems.which == Some(theorems::Which::Gershgorin));
        // one that cannot be read: the matrix and the inputs stay
        let before = (scene.m, scene.v, scene.w);
        scene.open_link("m=1,2,3&v=x,y&on=&sub=zz&c=99&p=1&by=nothing&thm=nothing&&=&m");
        assert!((scene.m, scene.v, scene.w) == before && !scene.shift.on && scene.route == Route::Straight && scene.theorems.which.is_none());
        assert!(scene.m.is_finite() && scene.state().len() > 10);
    }

    /// Undo goes back over what is taken off the map as well as over the matrix: an
    /// outer product chosen, its multiple slid, an arrow of it dragged are three
    /// changes, each undone and done again as a whole (the matrix gliding to where it
    /// was); and nothing is noted while something is still on its way.
    #[test]
    fn undo_puts_back_what_is_taken_off_as_well() {
        let mut scene = LinearMap3::create();
        scene.record(true);
        assert!(scene.done.is_empty());
        let opened = scene.kept();
        scene.shift = shift::State { on: true, of: shift::Of::Pair, ..scene.shift };
        scene.record(true);
        assert!(scene.retake(shift::State { c: 0.7, ..scene.shift }));
        scene.record(true);
        let slid = scene.kept();
        scene.drag_arrow(0, Vec3::new(1.3, -0.4, 0.6));
        scene.record(true);
        let dragged = scene.kept();
        assert!(scene.done.len() == 3 && dragged.0 != slid.0 && dragged.1.p != slid.1.p && slid.1.c == 0.7);
        scene.shift.send(0.0);
        scene.record(true);
        assert_eq!(scene.done.len(), 3);
        scene.shift.to = None;
        let settle = |scene: &mut LinearMap3| {
            for _ in 0..60 {
                scene.advance(1.0 / 60.0);
            }
            assert!(scene.glide.is_none());
        };
        // back by one: the arrow as it was at once, and the matrix once it has glided
        scene.step_history(true);
        assert_eq!(scene.shift, slid.1);
        settle(&mut scene);
        assert_eq!(scene.kept(), slid);
        scene.record(true);
        assert!(scene.done.len() == 2 && scene.undone.len() == 1);
        // back to how the scene opened, and forward again to the last change
        scene.step_history(true);
        scene.step_history(true);
        settle(&mut scene);
        assert!(scene.kept() == opened && scene.done.is_empty());
        for _ in 0..3 {
            scene.step_history(false);
        }
        settle(&mut scene);
        assert!(scene.kept() == dragged && scene.undone.is_empty());
    }

    /// The things to do to the matrix are what the list calls them, and the list's
    /// words are set as they should be.
    #[test]
    fn the_operations_do_what_the_list_says() {
        let m = LinearMap3::create().m.as_dmat3();
        let op = |name: &str| OPERATIONS.iter().find(|o| o.0.starts_with(name)).unwrap_or_else(|| panic!("no operation {name}")).1;
        let id = DMat3::IDENTITY;
        assert!(apart(op("its inverse")(m).unwrap() * m, id) < 1e-9 && op("its inverse")(maps3::outer(DVec3::X, DVec3::Y)).is_none());
        assert!(apart(op("its transpose")(m).unwrap(), m.transpose()) < 1e-12 && apart(op("its square")(m).unwrap(), m * m) < 1e-12);
        assert!(Kind3::Symmetric.is(op("its symmetric part")(m).unwrap()) && Kind3::Skew.is(op("its skew-symmetric part")(m).unwrap()));
        assert!(Kind3::Volumes.is(op("scaled to keep volumes")(m).unwrap()) && op("scaled to keep volumes")(DMat3::ZERO).is_none());
        // columns cycled: the second column comes first; rows cycled: the second row comes first
        let (cols, rows) = (op("its columns cycled")(m).unwrap(), op("its rows cycled")(m).unwrap());
        assert!(cols.x_axis == m.y_axis && cols.y_axis == m.z_axis && cols.z_axis == m.x_axis);
        assert!(rows.row(0) == m.row(1) && rows.row(1) == m.row(2) && rows.row(2) == m.row(0));
        let w = DVec3::new(0.2, -0.4, 0.3);
        let cross = maps3::rows([[0.0, -w.z, w.y], [w.z, 0.0, -w.x], [-w.y, w.x, 0.0]]);
        assert!(apart(op("its exponential")(cross).unwrap(), maps3::turn(w.normalize(), w.length())) < 1e-10);
        for (name, _) in OPERATIONS {
            assert!(crate::typeset::inspect(name).error.is_none() && crate::headless::mathlint::lint("linmap3", name).is_empty(), "{name}");
        }
    }

    /// Whatever is being kept is kept, wherever a column is dragged.
    #[test]
    fn a_lock_keeps_what_it_says() {
        let mut rng = Rng::new(71);
        for _ in 0..200 {
            let free = random(&mut rng);
            let p = Vec3::new(rng.normal(), rng.normal(), rng.normal()) * 1.4;
            for j in 0..3 {
                let others = |m: Mat3| [columns(m)[(j + 1) % 3], columns(m)[(j + 2) % 3]];
                // free: only the dragged column moves, and to where it is dragged
                let m = locked(Lock::Free, free, j, p);
                assert!(columns(m)[j] == p && others(m) == others(free));
                // the volume: the determinant stays, and the other columns
                let m = locked(Lock::Volume, free, j, p);
                assert!((m.determinant() - free.determinant()).abs() < 2e-4 * (1.0 + free.determinant().abs()) && others(m) == others(free), "{free} {p}");
                // right angles: from a map whose columns are at right angles, they stay so,
                // the dragged column where it is dragged, the others their lengths
                let brick = fit_for(Lock::RightAngles, free);
                let m = locked(Lock::RightAngles, brick, j, p);
                let c = columns(m);
                assert!(c[0].dot(c[1]).abs() < 1e-3 && c[1].dot(c[2]).abs() < 1e-3 && c[0].dot(c[2]).abs() < 1e-3 && c[j] == p, "{m}");
                assert!((others(m)[0].length() - others(brick)[0].length()).abs() < 1e-4 && m.determinant() * brick.determinant() >= 0.0);
                // shapes: from a map that keeps angles, it still does
                let m = locked(Lock::Shape, fit_for(Lock::Shape, free), j, p);
                assert!(columns(m)[j] == p && Kind3::Angles.off(m.as_dmat3()) < 1e-3 * (1.0 + p.length() as f64), "{m}");
                // lengths: from a map that keeps lengths, it still does, the dragged column towards the pointer
                let m = locked(Lock::Lengths, fit_for(Lock::Lengths, free), j, p);
                assert!(Kind3::Lengths.off(m.as_dmat3()) < 1e-4 && columns(m)[j].cross(p).length() < 1e-4 * p.length() && columns(m)[j].dot(p) > 0.0, "{m}");
                // symmetry: from a symmetric map, it stays symmetric
                let m = locked(Lock::Symmetric, fit_for(Lock::Symmetric, free), j, p);
                assert!(columns(m)[j] == p && Kind3::Symmetric.off(m.as_dmat3()) < 1e-6, "{m}");
            }
        }
        // a column dragged onto 0, or the zero matrix: the numbers stay finite under every lock
        for lock in LOCKS {
            for j in 0..3 {
                assert!(locked(lock, LinearMap3::create().m, j, Vec3::ZERO).is_finite(), "{lock:?}");
                assert!(locked(lock, Mat3::ZERO, j, Vec3::new(0.3, 0.2, 0.1)).is_finite(), "{lock:?}");
                assert!(fit_for(lock, Mat3::ZERO).is_finite());
            }
        }
    }

    /// Every route starts at space as it was, ends at the map, and has no jump on the way.
    #[test]
    fn every_route_leads_from_space_as_it_was_to_the_map() {
        let mut rng = Rng::new(72);
        let mut inside_out = 0;
        for _ in 0..60 {
            let m = random(&mut rng);
            inside_out += (m.determinant() < 0.0) as usize;
            // (the routes every map has, with one bound on their steps; the rest, each
            // with a bound of its own, are held in `steps`)
            for route in [Route::Straight, Route::StretchTurn, Route::TurnStretchTurn] {
                assert_eq!(on_the_way(route, m, 1.0).0, m);
                assert!((on_the_way(route, m, 0.0).0 - Mat3::IDENTITY).to_cols_array().iter().all(|e| e.abs() < 1e-5));
                let steps = 300;
                for i in 0..steps {
                    let (p, q) = (on_the_way(route, m, i as f32 / steps as f32).0, on_the_way(route, m, (i + 1) as f32 / steps as f32).0);
                    assert!(p.is_finite() && apart(p.as_dmat3(), q.as_dmat3()) < 0.1 * (1.0 + maps3::size(m.as_dmat3())), "{route:?} {m} at {i}");
                }
                // (just before the end it is nearly there: the last stage closes on the map)
                assert!(apart(on_the_way(route, m, 0.9999).0.as_dmat3(), m.as_dmat3()) < 0.01 * (1.0 + maps3::size(m.as_dmat3())), "{route:?} {m}");
            }
            // stretch, then turn: the first half has no turning in it
            assert!(Kind3::Symmetric.off(on_the_way(Route::StretchTurn, m, 0.3).0.as_dmat3()) < 1e-4);
            // turn, stretch, turn: a rotation first
            assert!(Kind3::Rotation.off(on_the_way(Route::TurnStretchTurn, m, 0.2).0.as_dmat3()) < 1e-4);
        }
        assert!(inside_out > 15);
    }

    /// A tip dragged close to a special place goes to it; a tag clicked takes the
    /// matrix to the nearest map of its kind.
    #[test]
    fn snapping_and_going_arrive() {
        let reach = 0.08;
        // the third column dragged nearly back to (0, 0, 1): the identity
        let q = magnet(Mat3::IDENTITY, 2, Vec3::new(0.02, -0.03, 1.02), reach);
        assert_eq!(q, Vec3::Z);
        // nearly into the plane of the other two: space squashed flat
        let m = LinearMap3::create().m;
        let flat = m.x_axis * 0.7 + m.y_axis * 0.4;
        let q = magnet(m, 2, flat + m.x_axis.cross(m.y_axis).normalize() * 0.03, reach);
        let mut cols = columns(m);
        cols[2] = q;
        assert!(Kind3::Singular.is(Mat3::from_cols(cols[0], cols[1], cols[2]).as_dmat3()) && (q - flat).length() < 0.05, "{q}");
        // nowhere near anything special: left alone
        let mut rng = Rng::new(73);
        let mut left = 0;
        for _ in 0..100 {
            let (m, p) = (random(&mut rng), Vec3::new(rng.normal(), rng.normal(), rng.normal()));
            let j = rng.below(3);
            let q = magnet(m, j, p, reach);
            assert!((q - p).length() <= reach + 1e-5);
            left += (q == p) as usize;
        }
        assert!(left > 40, "{left}");
        assert_eq!(magnet(Mat3::IDENTITY, 2, Vec3::new(0.02, -0.03, 1.02), 0.0), Vec3::new(0.02, -0.03, 1.02));
        for kind in KINDS3 {
            let mut scene = LinearMap3::create();
            scene.m = random(&mut rng);
            let to = kind.nearest(scene.m.as_dmat3()).as_mat3();
            scene.go_to(to);
            for _ in 0..400 {
                scene.advance(1.0 / 60.0);
            }
            assert!(scene.glide.is_none() && scene.m == to && !scene.animated());
        }
    }

    /// Setting the map by where three inputs land: the inputs land where they were put,
    /// and an input moved keeps all three landing places.
    #[test]
    fn three_inputs_and_where_they_land_settle_the_map() {
        let mut rng = Rng::new(74);
        let mut scene = LinearMap3::create();
        scene.by_inputs = true;
        let mut moved = 0;
        for _ in 0..300 {
            let (k, p) = (rng.below(3), Vec3::new(rng.normal(), rng.normal(), rng.normal()) * 1.4);
            let before = (scene.m, scene.inputs());
            let was = before.1.map(|x| before.0 * x);
            if rng.f32() < 0.5 {
                scene.drag_landing(k, p);
                // that input now lands there, the other two where they did
                for j in 0..3 {
                    let want = if j == k { p } else { was[j] };
                    assert!((scene.m * scene.inputs()[j] - want).length() < 5e-3 * (1.0 + want.length()), "{:?}", scene.m);
                }
            } else {
                scene.drag_input(k, p);
                if scene.inputs() != before.1 {
                    moved += 1;
                    for j in 0..3 {
                        assert!((scene.m * scene.inputs()[j] - was[j]).length() < 2e-2 * (1.0 + was[j].length()), "{:?}", scene.m);
                    }
                } else {
                    assert_eq!(scene.m, before.0);
                }
            }
            assert!(scene.m.is_finite() && scene.m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX));
        }
        assert!(moved > 60, "{moved}");
        // an input dragged into the plane of the other two is refused: no map would do
        let mut scene = LinearMap3::create();
        let before = (scene.m, scene.v);
        scene.drag_input(0, scene.w * 0.7 + scene.u * 0.4);
        assert_eq!((scene.m, scene.v), before);
    }

    /// A column dragged onto the origin, two columns on top of each other, all of
    /// them at the origin: every number drawn or read out is finite, and the rank and
    /// the sentence say what happened.
    #[test]
    fn degenerate_handles_leave_everything_finite() {
        let (a, b, c) = (Vec3::new(1.2, 0.3, 0.0), Vec3::new(-0.4, 1.0, 0.3), Vec3::new(0.2, 0.2, 1.4));
        let cases = [
            (Mat3::from_cols(Vec3::ZERO, b, c), 2),
            (Mat3::from_cols(a, b, Vec3::ZERO), 2),
            (Mat3::from_cols(a, a, c), 2),
            (Mat3::from_cols(a, -a * 2.0, Vec3::ZERO), 1),
            (Mat3::from_cols(Vec3::ZERO, Vec3::ZERO, c), 1),
            (Mat3::ZERO, 0),
        ];
        for (g, want) in cases {
            for route in steps::routes() {
                for morph in [0.0, 0.5, 1.0] {
                    let shown = on_the_way(route, g, morph).0;
                    assert!(shown.is_finite() && lattice().all(|(p, _)| (shown * p).is_finite()), "{g} {route:?}");
                    let facts = Facts3::of(shown.as_dmat3());
                    assert!(facts.u.is_finite() && facts.v.is_finite() && facts.sigma.iter().all(|s| s.is_finite()));
                    assert!(!words::describe(&facts).text.contains("NaN") && !words::describe(&facts).text.contains('?'));
                }
            }
            assert_eq!(Facts3::of(g.as_dmat3()).rank, want, "{g}");
        }
        assert!(ring(Vec3::X, Vec3::Y).iter().all(|p| (p.length() - 1.0).abs() < 1e-5 && p.z == 0.0));
    }
}
