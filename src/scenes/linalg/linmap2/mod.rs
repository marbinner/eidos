//! Linear maps of the plane: a bench for trying any map, and seeing what kind of map
//! it is.
//!
//! The visitor sets a map by dragging where the two basis arrows land (or where any
//! two arrows of their own land), and the scene says what that makes it: in a sentence,
//! in tags for the kinds of map it is (and nearly is), and layer by layer on the
//! picture: areas, stretches, eigenvectors, what it loses and how to undo it.
//!
//! The parts: [`pane`] is the plane before the map and the plane after it, on top of
//! each other or side by side; [`words`] the sentence and the names of the kinds;
//! [`stretch`], [`eigen`] and [`undo`] the layers, each with its drawing, its controls
//! and its numbers. The arithmetic is `crate::math::maps`.

use super::bench::{self, Lit, Overlay, Tag as Chip};
use super::shift;
use super::spectrum;
use super::*;
use crate::math::maps::{self, Eigen2, Facts2, Kind2, KINDS2};
use crate::scenes::stats::plot;
use glam::{DMat2, DVec2};

mod eigen;
mod flow;
mod gallery;
mod moves;
mod pane;
mod parts;
mod steps;
mod stretch;
mod theorems;
mod undo;
mod words;

use pane::{Layout, Pane};
use steps::{on_the_way, Route};

pub const DEF: SceneDef = SceneDef {
    id: "linmap2",
    title: "Linear maps",
    group: "Linear algebra: vectors and maps",
    blurb: "Drag where the basis arrows land, or any two arrows of your own, and see what kind of map that makes: what it keeps, what it stretches, which lines stay put, what it loses.",
    make: |g| Box::new(LinearMap2::new(g)),
};

// ----- the colours: one for each thing the picture shows --------------------------------

/// The square grid after the map.
const GRID: Color = pal::BLUE;
/// The two basis arrows, and where they land: the columns of the matrix.
const FIRST: Color = pal::PINK;
const SECOND: Color = pal::GREEN;
/// The shape and its area; and the same once the plane has been turned over.
const SHAPE: Color = pal::YELLOW;
const TURNED_OVER: Color = pal::RED;
/// The inputs: v, and the second one, w.
const INPUT: Color = pal::WHITE;
const OTHER: Color = Color::hex(0xA9B6D0);
/// The layers.
const EIGEN: Color = pal::ORANGE;
const STRETCH: Color = pal::PURPLE;
const UNDO: Color = pal::CYAN;
/// What follows the pointer: a point of the plane and where it lands.
const PROBE: Color = Color::hex(0xBFE3FF);

/// The largest entry dragging may give the matrix (typing allows the same).
const ENTRY_MAX: f32 = 100.0;

/// The scene's charts: the key each is asked for by, and what the bar of one folded
/// away says.
const CHARTS: [(&str, &str); 5] = [
    ("trdet", r"$A$ by $\tr A$ and $\det A$"),
    ("stretched", "how much each direction is stretched"),
    ("turned", "how far each direction is turned"),
    ("where", "where the eigenvalues can be"),
    ("shift", r"$\det(A - cB)$ against $c$"),
];

/// The map the scene opens with: of no special kind, and with two eigenvector lines
/// (it stretches along one by 1.8 and shrinks along the other to 0.8).
const OPENING: Mat2 = Mat2::from_cols(Vec2::new(1.2, 0.3), Vec2::new(0.8, 1.4));

// ----- what the visitor chooses ----------------------------------------------------------

/// The shape whose area the map is seen to scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Square,
    Circle,
    Letter,
    Triangle,
    Cloud,
}

const SHAPES: [Shape; 5] = [Shape::Square, Shape::Circle, Shape::Letter, Shape::Triangle, Shape::Cloud];

/// The letter F: it has no symmetry, so a turn, a mirror and a shear each show.
const LETTER: [Vec2; 10] = [
    Vec2::new(0.0, 0.0),
    Vec2::new(0.3, 0.0),
    Vec2::new(0.3, 0.55),
    Vec2::new(0.75, 0.55),
    Vec2::new(0.75, 0.85),
    Vec2::new(0.3, 0.85),
    Vec2::new(0.3, 1.1),
    Vec2::new(1.0, 1.1),
    Vec2::new(1.0, 1.4),
    Vec2::new(0.0, 1.4),
];
/// The same as three boxes (corner, opposite corner), for filling.
const LETTER_BOXES: [(Vec2, Vec2); 3] = [(Vec2::new(0.0, 0.0), Vec2::new(0.3, 1.4)), (Vec2::new(0.3, 1.1), Vec2::new(1.0, 1.4)), (Vec2::new(0.3, 0.55), Vec2::new(0.75, 0.85))];

/// How many corners the circle is drawn with.
const ROUND: usize = 96;

impl Shape {
    fn name(self) -> &'static str {
        match self {
            Shape::Square => "unit square",
            Shape::Circle => "unit disc",
            Shape::Letter => "letter F",
            Shape::Triangle => "your triangle",
            Shape::Cloud => "dots",
        }
    }
}

/// The signed area of a polygon, positive if its corners run anticlockwise.
fn polygon_area(corners: &[Vec2]) -> f32 {
    (0..corners.len()).map(|i| corners[i].perp_dot(corners[(i + 1) % corners.len()])).sum::<f32>() * 0.5
}

/// The dots of the cloud: a fixed scatter round (0.4, 0.3), the same in every visit.
fn cloud() -> Vec<Vec2> {
    let mut rng = Rng::new(5);
    (0..70).map(|_| Vec2::new(0.4 + 0.75 * rng.normal(), 0.3 + 0.55 * rng.normal())).collect()
}

/// What stays as it is while a column is dragged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lock {
    Free,
    Area,
    RightAngle,
    Shape,
    Lengths,
    Symmetric,
}

const LOCKS: [Lock; 6] = [Lock::Free, Lock::Area, Lock::RightAngle, Lock::Shape, Lock::Lengths, Lock::Symmetric];

impl Lock {
    fn name(self) -> &'static str {
        match self {
            Lock::Free => "nothing",
            Lock::Area => "the area",
            Lock::RightAngle => "a right angle",
            Lock::Shape => "shapes",
            Lock::Lengths => "lengths",
            Lock::Symmetric => "symmetry",
        }
    }

    /// What it does, for the note under the choice.
    fn note(self) -> &'static str {
        match self {
            Lock::Free => "Each arrow tip goes where you drag it.",
            Lock::Area => r"The tip you drag slides along the other arrow's direction, so the parallelogram keeps its area: $\det A$ stays what it is. Every such move is a shear.",
            Lock::RightAngle => "The other arrow turns with the one you drag, keeping its own length and a right angle to it: the grid stays a grid of rectangles.",
            Lock::Shape => r"The other arrow follows at a right angle and at the same length: $A$ stays a rotation (or a reflection) times a scaling, and every shape keeps its shape.",
            Lock::Lengths => "Both arrows keep length 1 and a right angle between them: $A$ stays a rotation (or a reflection).",
            Lock::Symmetric => r"The other arrow's tip moves so that $A$ stays equal to $A^\top$: the map stays a scaling along two lines at right angles.",
        }
    }
}

/// The matrix after column `j` has been dragged to `p`, with `lock` kept.
fn locked(lock: Lock, m: Mat2, j: usize, p: Vec2) -> Mat2 {
    let other = if j == 0 { m.y_axis } else { m.x_axis };
    let quarter = |v: Vec2| Vec2::new(-v.y, v.x);
    // (the other arrow goes a quarter turn from the dragged one, on the side it is on now)
    let side = if m.determinant() < 0.0 { -1.0 } else { 1.0 };
    let across = |p: Vec2| if j == 0 { quarter(p) * side } else { quarter(p) * -side };
    let (p, other) = match lock {
        Lock::Free => (p, other),
        Lock::Area => {
            // the determinant as a function of the dragged column has this slope: the
            // tip goes to the nearest point where the determinant is what it was
            let slope = if j == 0 { Vec2::new(other.y, -other.x) } else { Vec2::new(-other.y, other.x) };
            let now = if j == 0 { p.perp_dot(other) } else { other.perp_dot(p) };
            if slope.length_squared() < 1e-10 {
                (p, other)
            } else {
                (p + slope * ((m.determinant() - now) / slope.length_squared()), other)
            }
        }
        Lock::RightAngle => match p.try_normalize() {
            Some(unit) => (p, across(unit) * other.length()),
            None => (p, other),
        },
        Lock::Shape => (p, across(p)),
        Lock::Lengths => {
            let unit = p.try_normalize().unwrap_or(if j == 0 { Vec2::X } else { Vec2::Y });
            (unit, across(unit))
        }
        Lock::Symmetric => {
            if j == 0 {
                (p, Vec2::new(p.y, other.y))
            } else {
                (p, Vec2::new(other.x, p.x))
            }
        }
    };
    if j == 0 {
        Mat2::from_cols(p, other)
    } else {
        Mat2::from_cols(other, p)
    }
}

/// How near (in logical pixels) a dragged tip must come to a special place to be
/// drawn to it.
const SNAP_PIXELS: f32 = 7.0;

/// Where a tip dragged to `p` goes instead, if within `reach` of it there is a place
/// that makes the map of a kind it is not yet of (two kinds, if one place does for
/// both): a tip dragged nearly to where the map is a rotation, or symmetric, or keeps
/// areas, lands there exactly. Otherwise `p` itself.
///
/// `with` is the matrix when the tip is at a place, and `tip` where the tip is for a
/// matrix; `far` is how much the matrix can change for the tip moving `reach`.
fn magnet(with: &dyn Fn(Vec2) -> Mat2, tip: &dyn Fn(DMat2) -> Vec2, p: Vec2, reach: f32, far: f32) -> Vec2 {
    if reach <= 0.0 || !p.is_finite() {
        return p;
    }
    let here = with(p).as_dmat2();
    if !here.is_finite() {
        return p;
    }
    // The place for the tip that makes the map of all of `kinds`, if there is one
    // close by: the tip goes to where it would be in the nearest map of each kind in
    // turn, over and over (the rest of the map staying as dragging leaves it), which
    // closes in on a place that serves them all, where there is one.
    let pull = |kinds: &[Kind2], from: Vec2| -> Option<Vec2> {
        let mut q = from;
        for _ in 0..60 {
            let before = q;
            for kind in kinds {
                q = tip(kind.nearest(with(q).as_dmat2()));
            }
            if !q.is_finite() || (q - p).length() > 2.0 * reach {
                return None;
            }
            if (q - before).length() <= 1e-7 * (1.0 + q.length()) {
                break;
            }
        }
        let m = with(q).as_dmat2();
        let exact = 1e-5 * maps::size(m).max(1.0);
        (m.is_finite() && (q - p).length() <= reach && kinds.iter().all(|k| k.off(m) <= exact)).then_some(q)
    };
    // (only a kind the map is close to can have such a place close by)
    let close: Vec<Kind2> = KINDS2.into_iter().filter(|k| !k.is(here) && k.off(here) <= far as f64).collect();
    let nearest = |found: Vec<(Kind2, Vec2)>| found.into_iter().min_by(|a, b| (a.1 - p).length().total_cmp(&(b.1 - p).length()));
    let Some((first, at)) = nearest(close.iter().filter_map(|k| pull(&[*k], p).map(|q| (*k, q))).collect()) else { return p };
    // from there, a place that makes it of a second kind as well
    let both = nearest(close.iter().filter(|k| **k != first && !k.is(with(at).as_dmat2())).filter_map(|k| pull(&[first, *k], at).map(|q| (*k, q))).collect());
    // (to five decimals: the closing in stops a hair short, and 1.0000006 is 1)
    let q = both.map_or(at, |(_, q)| q);
    (q * 1e5).round() / 1e5
}

// ----- the controls: what each says, and what it does -------------------------------------
//
// (What a control does is not written under it: it comes up on hovering, and is
// written out with the rest at the foot of the panel. See `bench::Control`.)

const DRAGS: [bench::Control; 3] = [
    (r"where $\hat\imath$ and $\hat\jmath$ land", r"Drag the tips of $A\hat\imath$ and $A\hat\jmath$: they are the columns of the matrix."),
    (
        "where $v$ and $w$ land",
        "A linear map is settled by where any two arrows land, as long as they do not lie along one line. Drag the tips of $Av$ and $Aw$ to say where $v$ and $w$ land, or drag $v$ and $w$ themselves, their landing places staying put: the matrix follows.",
    ),
    ("the whole map", "A knob on the picture moves the map as a whole, by one simple move: a turn, a mirror, a scaling, a stretch or a shear. Both columns go together."),
];
const OPT_SNAP: bench::Control = (
    "snap to special places",
    "A tip dragged close to a place where the map becomes of a kind it was not (a rotation, symmetric, a shear, one that keeps areas, ...) goes to that place, and the tag of that kind lights up.",
);
const OPT_INPUT: bench::Control = ("an input $v$, and where it lands", "The white dot $v$ is an arrow to try the map on: drag it. The white arrow is $Av$, where the map sends it.");
const OPT_SECOND: bench::Control =
    ("a second input $w$, and the sum $v + w$", "A second arrow to try the map on, with the sum of the two and where the sum lands: at the sum of where the two land, as for every linear map.");
const OPT_REPEAT: bench::Control = ("repeat: $Av$, $A^2v$, $A^3v$, ...", "The map applied to $v$ again and again: each dot is where the map sends the one before it.");
const OPT_AREA: bench::Control = ("a shape and its area", r"A shape before the map (dashed) and after it, with the area it lands with: the area it had, times $\det A$.");
const OPT_SPLIT: bench::Control = (
    "before and after side by side",
    "The plane as it was on the left and where the map sends it on the right (one above the other in an upright window), instead of both on top of each other.",
);
const OPT_STRETCH: bench::Control =
    ("stretch: singular values", "How much the map lengthens each direction: the arrows of length 1 and the ellipse they land on, with its longest and its shortest half-axis.");
const OPT_EIGEN: bench::Control = (
    "eigenvectors: lines that stay put",
    "The lines through $0$ that the map sends onto themselves, and the factor it scales each by. A map with no such line turns every direction: the ellipse it carries round is drawn instead.",
);
const OPT_UNDO: bench::Control = (
    "undo: the inverse, and what is lost",
    r"Which inputs land where: the arrows that land on $\hat\imath$ and $\hat\jmath$, the input that lands on a target and, when the map squashes the plane, the inputs it can no longer tell apart.",
);
const OPT_PARTS: bench::Control = ("parts: the map as simpler maps", "Among the numbers further down: the map as a sum of a symmetric and a skew-symmetric part, and as a stretch followed by a turn.");
const OPT_PAPER: bench::Control = ("grid before the map", "The squared paper: the plane's own square grid, as it was before the map. The slider beside it makes it fainter.");
const OPT_GRID: bench::Control = ("grid after the map", "The blue grid: where the map sends the square grid. The slider beside it makes it fainter.");
const OPT_NUMBERS: bench::Control = ("the two axes and their numbers", "");
const OPT_NAMES: bench::Control = ("names of the arrows and points", "");
const OPT_BEFORE: bench::Control =
    ("faint marks of what was there before", r"With both planes on top of each other: the arrows $\hat\imath$ and $\hat\jmath$ and the shape as they were before the map, faint.");
const OPT_TAGS: bench::Control = ("the sentence and tags over the picture", "");
const OPT_MATRIX: bench::Control = ("the matrix, on the picture", "The matrix as it stands, at the foot of the picture: each column in the colour of the arrow whose landing place it is.");
const OPT_PROBE: bench::Control = (
    "a probe under the pointer",
    "Rest the pointer anywhere on the plane: a thin arrow goes from that point to where the map sends it, and both are written out. With the planes side by side, a point of the plane before the map is shown landing on the plane after it, and a point of the plane after it is traced back to the point that lands there.",
);

/// A thing to do to the matrix: what the list calls it, and what it does.
type Operation = (&'static str, fn(DMat2) -> Option<DMat2>);

/// Things to do to the matrix as it stands, each taking it to another: what the list
/// calls it, and what it does (nothing, where there is nothing to be had: no inverse of
/// a map that squashes the plane).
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
    ("scaled to keep areas", |m| (m.determinant().abs() > 1e-9).then(|| m * (1.0 / m.determinant().abs().sqrt()))),
    ("its columns swapped", |m| Some(DMat2::from_cols(m.y_axis, m.x_axis))),
    ("its rows swapped", |m| Some(DMat2::from_cols(DVec2::new(m.x_axis.y, m.x_axis.x), DVec2::new(m.y_axis.y, m.y_axis.x)))),
    ("its exponential, $e^A$", |m| Some(maps::exp(m))),
];

/// How much of the picture's furniture is drawn: for a visitor who wants a barer picture.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    /// The square grid after the map, and the squared paper under everything (the
    /// grid as it was before the map): whether each is drawn, and how strongly, from
    /// faint to 1.
    grid_on: bool,
    grid: f32,
    paper_on: bool,
    paper: f32,
    /// The two axes with the numbers along them; the names of the arrows and points;
    /// the faint marks of what was there before the map; the sentence and the tags
    /// over the picture.
    numbers: bool,
    names: bool,
    before: bool,
    tags: bool,
    /// The matrix at the foot of the picture; the probe that follows the pointer.
    matrix: bool,
    probe: bool,
}

impl Look {
    const FULL: Look = Look { grid_on: true, grid: 1.0, paper_on: true, paper: 1.0, numbers: true, names: true, before: true, tags: true, matrix: true, probe: true };
    /// The map's own marks and nothing else.
    const BARE: Look = Look { grid_on: false, grid: 1.0, paper_on: false, paper: 1.0, numbers: false, names: false, before: false, tags: false, matrix: false, probe: false };

    /// How strongly the grid after the map is drawn (0: not at all), and the squared paper.
    fn grid_strength(&self) -> f32 {
        if self.grid_on {
            self.grid
        } else {
            0.0
        }
    }

    fn paper_strength(&self) -> f32 {
        if self.paper_on {
            self.paper
        } else {
            0.0
        }
    }
}

/// An angle brought to between −π and π.
fn short_way(a: f64) -> f64 {
    (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

/// What the scene notes to go back to: the matrix, and what is taken off it.
type Kept = (Mat2, shift::State);

/// The matrix on its way to another, after a tag was clicked.
#[derive(Clone, Copy, Debug)]
struct Glide {
    from: Mat2,
    to: Mat2,
    t: f32,
    /// The move it goes by, if it goes by one (a turn turns on the way there; every
    /// other change goes straight).
    by: Option<moves::By>,
}

// ----- what a layer draws with -----------------------------------------------------------

/// Which of the two planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Plane {
    /// The plane before the map.
    In,
    /// The plane after it.
    Out,
}

/// A name asked for, to be written once everything is drawn and the room is known.
struct Ask {
    plane: Plane,
    tag: Tag,
    /// The point to be named; or several, of which the first with room is.
    at: Vec<Vec2>,
    text: String,
    size: f32,
    color: Color,
    towards: Vec2,
}

/// What a layer is given to draw with in a frame.
pub(super) struct Cx<'a> {
    pub lay: Layout,
    /// The map as it is on the picture now: on its way from the identity while the
    /// animation plays, the matrix itself otherwise. A layer draws this one.
    pub a: Mat2,
    /// Its facts.
    pub facts: Facts2,
    /// The picture shows the map itself (the animation is at its end): what is on the
    /// plane after the map can be dragged.
    pub settled: bool,
    /// The inputs.
    pub v: Vec2,
    pub w: Option<Vec2>,
    /// A layer whose own handle was dragged (the tip of an eigenvector's arrow, of a
    /// half-axis of the ellipse) says here what the map should become: the scene makes
    /// it so, if it is a matrix it can hold. Offer such handles only while `settled`.
    pub wish: Option<Mat2>,
    room: &'a mut Room,
    asks: Vec<Ask>,
    /// A layer is only being looked at (the pointer rests on its button): it gets no
    /// chart, which would push the plane aside for a glance.
    pub glance: bool,
    /// The charts, and the boxes they and the plaques lie in.
    charts: &'a mut bench::Charts,
    chart_boxes: Vec<(Vec2, Vec2)>,
    /// How much of the picture's left edge, from the bottom up, plaques have taken.
    feet: f32,
    /// Names are written at all (the visitor may have asked for none).
    names: bool,
}

impl Cx<'_> {
    pub fn pane(&self, plane: Plane) -> Pane {
        match plane {
            Plane::In => self.lay.inp,
            Plane::Out => self.lay.out,
        }
    }

    /// Ask for `text` beside the point `at` of a plane, on whichever side is clear,
    /// trying first the side `towards` (a direction of the plane). Names are written
    /// when everything is drawn, in the order asked.
    #[allow(clippy::too_many_arguments)]
    pub fn name(&mut self, plane: Plane, tag: impl Into<Tag>, at: Vec2, text: impl Into<String>, size: f32, color: Color, towards: Vec2) {
        self.asks.push(Ask { plane, tag: tag.into(), at: vec![at], text: text.into(), size, color, towards });
    }

    /// Ask for `text` on the first of several points of a plane that has room for it
    /// (on the point itself: for words that belong inside a shape).
    pub fn name_inside(&mut self, plane: Plane, tag: impl Into<Tag>, at: Vec<Vec2>, text: impl Into<String>, size: f32, color: Color) {
        self.asks.push(Ask { plane, tag: tag.into(), at, text: text.into(), size, color, towards: Vec2::ZERO });
    }

    /// Keep names off the segment from `a` to `b` of a plane.
    pub fn busy(&mut self, f: &Frame, plane: Plane, a: Vec2, b: Vec2) {
        self.pane(plane).busy(f, self.room, a, b);
    }

    /// An arrow from 0 to `tip` on a plane, which names keep clear of.
    pub fn arrow(&mut self, f: &mut Frame, plane: Plane, tip: Vec2, width: f32, color: Color) {
        self.pane(plane).arrow(f, Vec2::ZERO, tip, width, color);
        self.busy(f, plane, Vec2::ZERO, tip);
    }

    /// Room for the chart `key` (one of [`CHARTS`]), of up to `want` logical pixels
    /// across and down: its top-left and bottom-right corners, or nothing, when the
    /// chart is folded away or the picture cannot spare the room. Where it
    /// stands is [`bench::Charts`]'s business: in a strip beside the planes, or in the
    /// picture's lower right corner.
    pub fn chart(&mut self, f: &mut Frame, key: &'static str, want: Vec2) -> Option<plot::Rect> {
        if self.glance {
            return None;
        }
        let title = CHARTS.iter().find(|c| c.0 == key).map_or("a chart", |c| c.1);
        let rect = self.charts.room(f, self.room, key, title, want)?;
        self.chart_boxes.push(rect);
        Some(rect)
    }

    /// How wide what stands at the foot of the picture, on the left, may be: under
    /// half of what the planes have of the picture. Nothing, on a picture too small.
    fn foot_width(&self, f: &Frame) -> Option<f32> {
        let view = f.view_size();
        let width = ((view.x - self.lay.strip) * 0.45 - 28.0).min(440.0);
        (width >= 230.0 && view.y >= 420.0).then_some(width)
    }

    /// The matrix at the foot of the picture, on the left, under whatever else is
    /// placed there after it: its name and its entries, each in its colour.
    fn matrix(&mut self, f: &mut Frame, name: &str, rows: &[Vec<(String, Color)>]) {
        let view = f.view_size();
        if view.x < 230.0 || view.y < 320.0 {
            return;
        }
        let corner = Vec2::new(12.0, view.y - 44.0 - self.feet);
        let size = bench::matrix_plaque(f, self.room, corner, name, rows);
        self.chart_boxes.push((corner - Vec2::new(0.0, size.y), corner + Vec2::new(size.x, 0.0)));
        self.feet += size.y + 8.0;
    }

    /// A plaque at the foot of the picture, on the left, above any placed before it: a
    /// heading and a few lines under it, for a theorem's statement or the factors of a
    /// factorisation. Left out of a picture too small to spare the room (the panel
    /// says the same).
    pub fn plaque(&mut self, f: &mut Frame, heading: (&str, Color), lines: &[(&str, Color)]) {
        let view = f.view_size();
        let Some(width) = self.foot_width(f) else { return };
        let corner = Vec2::new(12.0, view.y - 44.0 - self.feet);
        let height = bench::plaque(f, self.room, corner, width, heading, lines);
        self.chart_boxes.push((corner - Vec2::new(0.0, height), corner + Vec2::new(width, 0.0)));
        self.feet += height + 8.0;
    }

    /// The same with rows of a formula and, beside it, what it is: for the factors of a
    /// factorisation.
    pub fn plaque_rows(&mut self, f: &mut Frame, heading: (&str, Color), rows: &[(&str, &str, Color)]) {
        let view = f.view_size();
        let Some(width) = self.foot_width(f) else { return };
        let corner = Vec2::new(12.0, view.y - 44.0 - self.feet);
        let height = bench::plaque_rows(f, self.room, corner, width, heading, rows);
        self.chart_boxes.push((corner - Vec2::new(0.0, height), corner + Vec2::new(width, 0.0)));
        self.feet += height + 8.0;
    }

    /// A row of buttons at the foot of the picture, on the left, above what was placed
    /// there before it; `lit` is the one drawn as chosen. Says which was clicked.
    pub fn strip(&mut self, f: &mut Frame, words: &[String], lit: Option<usize>) -> Option<usize> {
        let view = f.view_size();
        let width = self.foot_width(f)?;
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
        let (min, max) = (Vec2::new(12.0, lift), Vec2::new(12.0 + width, lift + bottom));
        self.room.wall(min, max);
        self.chart_boxes.push((min, max));
        self.feet += bottom + 8.0;
        clicked
    }

    /// Write the names asked for.
    fn write(&mut self, f: &mut Frame) {
        if !self.names {
            self.asks.clear();
        }
        for ask in std::mem::take(&mut self.asks) {
            let pane = self.pane(ask.plane);
            // (the side asked for is a direction of the plane, where y runs upwards)
            let towards = Vec2::new(ask.towards.x, -ask.towards.y);
            let points: Vec<Vec3> = ask.at.iter().filter(|p| pane.sees(**p)).map(|p| pane.at(*p)).collect();
            if !points.is_empty() {
                self.room.label_any(f, ask.tag, &points, &ask.text, ask.size, ask.color, towards, 9.0, false);
            }
        }
    }
}

// ----- the scene ---------------------------------------------------------------------------

pub struct LinearMap2 {
    m: Mat2,
    /// The inputs: v, and a second one, w, shown or not.
    v: Vec2,
    w: Vec2,
    second: bool,
    /// The map is set by where v and w land, not by where the basis arrows do.
    by_inputs: bool,
    lock: Lock,
    shape: Shape,
    /// The corners of the visitor's own triangle.
    corners: [Vec2; 3],
    /// The two planes side by side.
    split: bool,
    morph: f32,
    playing: bool,
    route: Route,
    glide: Option<Glide>,
    show_area: bool,
    show_stretch: bool,
    show_eigen: bool,
    show_undo: bool,
    /// The map applied again and again to v.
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
    /// A tip dragged close to a place that makes the map of some kind goes to it.
    snap: bool,
    /// The plane's units to a logical pixel in the last frame (for how close is close).
    wpp: f32,
    stretch: stretch::State,
    eigen: eigen::State,
    undo: undo::State,
    theorems: theorems::State,
    /// A multiple of a special matrix taken off the map, on a slider.
    shift: shift::State,
    /// How many random matrices have been asked for (each the next of one sequence).
    rolls: u64,
    /// A new view to glide to: asked for when the planes are set side by side or
    /// brought back together.
    wanted: Option<View>,
    /// The picture's size in the last frame (logical pixels), for choosing that view,
    /// and how much of its top the sentence and the tags took (the most so far).
    view_size: Vec2,
    written: f32,
    /// The view has been fitted to the picture's real size (the first frame does it).
    fitted: bool,
    /// The view is to be fitted again, once this frame has measured what is written.
    refit: bool,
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
    /// The handle the arrow keys move: the last one taken hold of (by its number).
    picked: Option<u32>,
}

impl LinearMap2 {
    pub fn new(_: &Gfx) -> Self {
        Self::create()
    }

    /// (Nothing here needs the graphics device, so the tests can make one too.)
    fn create() -> Self {
        let mut scene = LinearMap2 {
            m: OPENING,
            // (the inputs: clear of where the basis arrows land, and of each other)
            v: Vec2::new(-0.5, 1.5),
            w: Vec2::new(1.5, -0.5),
            second: false,
            by_inputs: false,
            lock: Lock::Free,
            shape: Shape::Square,
            corners: [Vec2::new(0.0, 0.0), Vec2::new(1.5, 0.0), Vec2::new(0.5, 1.2)],
            split: false,
            morph: 1.0,
            playing: false,
            route: Route::Straight,
            glide: None,
            show_area: true,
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
            snap: true,
            wpp: 0.0085,
            stretch: Default::default(),
            eigen: Default::default(),
            undo: Default::default(),
            theorems: Default::default(),
            shift: Default::default(),
            rolls: 0,
            wanted: None,
            view_size: Vec2::new(1000.0, 900.0),
            written: 150.0,
            fitted: false,
            refit: false,
            charts: Default::default(),
            lit: None,
            lit_drawn: None,
            over: None,
            typed: String::new(),
            typed_wrong: None,
            opened: String::new(),
            linked: String::new(),
            picked: None,
        };
        // (what an undo goes back to first: the scene as it opens)
        scene.recorded = scene.kept();
        scene.opened = scene.state();
        scene.linked = scene.opened.clone();
        scene
    }

    /// The matrix the slider takes multiples of off the map.
    fn special(&self) -> Mat2 {
        Self::taken(&self.shift)
    }

    /// The matrix a slider in that state takes multiples of: one of the special ones,
    /// or the outer product of its arrows.
    fn taken(shift: &shift::State) -> Mat2 {
        if shift.of != shift::Of::Special {
            return Mat2::from_mat3(shift.outer());
        }
        let rows = shift::SPECIAL2[shift.b.min(shift::SPECIAL2.len() - 1)].1;
        Mat2::from_cols(Vec2::new(rows[0][0], rows[1][0]), Vec2::new(rows[0][1], rows[1][1]))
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
    /// `A`, the other arrow's line and the line across it, length 1).
    fn drag_arrow(&mut self, which: usize, at: Vec2) {
        let base = self.m + self.special() * self.shift.c;
        let mut lines = vec![Vec3::X, Vec3::Y];
        // (p onto an eigenvector of A; q onto p's line or across it)
        if which == 0 {
            match Facts2::of(base.as_dmat2()).eigen {
                Eigen2::Two { v, .. } => lines.extend(v.map(|d| d.as_vec2().extend(0.0))),
                Eigen2::One { v, .. } => lines.push(v.as_vec2().extend(0.0)),
                _ => {}
            }
        } else {
            let p = self.shift.p.truncate();
            lines.extend([p.extend(0.0), p.perp().extend(0.0)]);
        }
        let to = shift::snap(at.extend(0.0), &lines, self.reach());
        let mut state = self.shift;
        *(if which == 0 { &mut state.p } else { &mut state.q }) = to;
        self.retake(state);
    }

    /// What the panel says of the outer product taken off.
    fn outer_numbers(&self) -> shift::Outer {
        let (b, c) = (self.special(), self.shift.c);
        let base = self.m + b * c;
        let (facts, now) = (Facts2::of(base.as_dmat2()), Facts2::of(self.m.as_dmat2()));
        let (p, reads) = (self.shift.p, self.shift.reads());
        shift::Outer {
            det: [facts.det, (base - b).as_dmat2().determinant()],
            trace: now.trace,
            eigen: [spectrum::Spectrum::of2(&facts).eigen, spectrum::Spectrum::of2(&now).eigen],
            symmetric: (base.x_axis.y - base.y_axis.x).abs() <= 1e-4 * maps::size(base.as_dmat2()).max(1.0) as f32,
            along: shift::eigenvalue_along(p, (base * p.truncate()).extend(0.0), maps::size(base.as_dmat2()) as f32),
            dot: reads.dot(p) as f64,
            reads_v: self.v_shown().then(|| reads.truncate().dot(self.v) as f64),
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
            let stages = steps::moving(self.route, self.m.as_dmat2()).len() as f32;
            self.morph += dt / (0.3 + 1.4 * stages);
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
                    None => Mat2::from_cols(g.from.x_axis.lerp(g.to.x_axis, s), g.from.y_axis.lerp(g.to.y_axis, s)),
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
            ('b', &mut self.look.paper_on),
            ('g', &mut self.look.grid_on),
            ('k', &mut self.look.numbers),
            ('n', &mut self.look.names),
            ('f', &mut self.look.before),
            ('t', &mut self.look.tags),
            ('m', &mut self.look.matrix),
            ('o', &mut self.look.probe),
            ('a', &mut self.show_area),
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
        let m = self.m;
        let entries = [m.x_axis.x, m.y_axis.x, m.x_axis.y, m.y_axis.y];
        let mut parts = vec![format!("m={}", bench::link_numbers(&entries))];
        for (name, x) in [("v", self.v), ("w", self.w)] {
            parts.push(format!("{name}={}", bench::link_numbers(&[x.x, x.y])));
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
                    parts.push(format!("{name}={}", bench::link_numbers(&[a.x, a.y])));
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
                    if let Some(n) = bench::linked_numbers(value, 4, ENTRY_MAX) {
                        self.m = Mat2::from_cols(Vec2::new(n[0], n[2]), Vec2::new(n[1], n[3]));
                    }
                }
                "v" | "w" => {
                    if let Some(n) = bench::linked_numbers(value, 2, 50.0) {
                        *(if key == "v" { &mut self.v } else { &mut self.w }) = Vec2::new(n[0], n[1]);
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
                        _ => value.strip_prefix('s').and_then(|k| k.parse::<usize>().ok()).filter(|k| *k < shift::SPECIAL2.len()).map(|k| (shift::Of::Special, k)),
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
                    if let Some(n) = bench::linked_numbers(value, 2, shift::ARROW_MAX) {
                        *(if key == "p" { &mut self.shift.p } else { &mut self.shift.q }) = Vec3::new(n[0], n[1], 0.0);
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
            self.refit = true;
        }
        self.recorded = self.kept();
        self.done.clear();
        self.undone.clear();
    }

    /// Where the handle the keyboard moves is, in its own plane (true: the plane
    /// after the map), if that handle is on the picture: the tip of a basis arrow's
    /// landing place (1, 2), an input (3, 4), an arrow of an outer product (64, 65).
    fn picked_point(&self) -> Option<(bool, Vec2)> {
        let outer = self.shift.on && self.shift.of != shift::Of::Special;
        match self.picked? {
            id @ (1 | 2) if !self.by_inputs && !self.moves.on && self.morph >= 1.0 && self.glide.is_none() => Some((true, if id == 1 { self.m.x_axis } else { self.m.y_axis })),
            3 if self.v_shown() => Some((false, self.v)),
            4 if self.second => Some((false, self.w)),
            64 if outer => Some((true, self.shift.p.truncate())),
            65 if outer && (self.shift.of == shift::Of::Pair || self.split) => Some((false, self.shift.reads().truncate())),
            _ => None,
        }
    }

    /// The handle the keyboard moves goes to `to`: as if dragged there, but exactly
    /// there (no special place close by draws it aside).
    fn move_picked(&mut self, to: Vec2) {
        if !to.is_finite() {
            return;
        }
        match self.picked {
            Some(id @ (1 | 2)) => self.set(locked(self.lock, self.m, id as usize - 1, to)),
            Some(id @ (3 | 4)) if self.by_inputs => self.drag_input(id as usize - 3, to),
            Some(3) => self.v = to,
            Some(4) => self.w = to,
            Some(id @ (64 | 65)) => {
                let mut state = self.shift;
                let arrow = if id == 65 && self.shift.of == shift::Of::Pair { &mut state.q } else { &mut state.p };
                *arrow = to.extend(0.0).clamp_length_max(shift::ARROW_MAX);
                self.retake(state);
            }
            _ => {}
        }
    }

    /// The arrow keys: the handle last taken hold of goes a step on, across or up, to
    /// a round number.
    fn nudge(&mut self, dir: Vec2, step: f32) {
        let Some((_, at)) = self.picked_point() else { return };
        let on = |x: f32, d: f32| if d == 0.0 { x } else { bench::stepped(x, d * step) };
        self.move_picked(Vec2::new(on(at.x, dir.x), on(at.y, dir.y)));
    }

    /// What an undo goes back to: the matrix, and what is taken off it (the multiple
    /// and the arrows of an outer product, as they stand: not where a button has sent
    /// them and they have yet to arrive).
    fn kept(&self) -> Kept {
        (self.m, shift::State { to: None, arrows: None, ..self.shift })
    }

    /// Go by a move, to be watched: a turn turning, a mirror flipping over.
    fn go_by(&mut self, by: moves::By) {
        let to = moves::moved(by, self.m, 1.0);
        if to.is_finite() && to.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
            self.glide = Some(Glide { from: self.m, to, t: 0.0, by: Some(by) });
        }
    }

    /// The matrix as drawn (on its way from the identity while the animation plays),
    /// and the stage of the route it is on.
    fn shown(&self) -> (Mat2, usize) {
        on_the_way(self.route, self.m, self.morph)
    }

    /// Glide to another matrix.
    fn go_to(&mut self, to: Mat2) {
        if to.is_finite() && to != self.m {
            self.glide = Some(Glide { from: self.m, to, t: 0.0, by: None });
        }
    }

    /// Play the animation from the plane as it was.
    fn replay(&mut self) {
        (self.morph, self.playing) = (0.0, true);
    }

    /// Give the matrix the value `m`, if it is one the scene can hold.
    fn set(&mut self, m: Mat2) {
        if m.is_finite() && m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
            self.m = m;
        }
    }

    /// The input v is on the picture: asked for, or needed (as a handle of the map, or
    /// by the theorem being shown).
    fn v_shown(&self) -> bool {
        self.show_v || self.by_inputs || theorems::needs_v(&self.theorems)
    }

    /// How far (in the plane's units) a dragged tip is pulled to a special place: a
    /// few pixels.
    fn reach(&self) -> f32 {
        if self.snap {
            SNAP_PIXELS * self.wpp
        } else {
            0.0
        }
    }

    /// Column `j` has been dragged to `p`.
    fn drag_column(&mut self, j: usize, p: Vec2) {
        let m = self.m;
        let with = |p: Vec2| if j == 0 { Mat2::from_cols(p, m.y_axis) } else { Mat2::from_cols(m.x_axis, p) };
        // (with something kept, the tip is where that puts it; free, it is drawn to
        // any special place close by. A column moved by so much is a matrix moved by
        // as much.)
        let p = if self.lock == Lock::Free { magnet(&with, &|n: DMat2| n.col(j).as_vec2(), p, self.reach(), self.reach()) } else { p };
        self.set(locked(self.lock, self.m, j, p));
    }

    /// An input (0 for v, 1 for w) has been dragged to `p` while the map is set by
    /// where the inputs land: its landing place stays, and the map changes. (Not onto
    /// the other input's line, where no map would do.)
    fn drag_input(&mut self, k: usize, p: Vec2) {
        let landed = Mat2::from_cols(self.m * self.v, self.m * self.w);
        let inputs = if k == 0 { Mat2::from_cols(p, self.w) } else { Mat2::from_cols(self.v, p) };
        if inputs.determinant().abs() < 0.05 * (inputs.x_axis.length() * inputs.y_axis.length()).max(0.05) {
            return;
        }
        let m = landed * inputs.inverse();
        if m.is_finite() && m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
            self.m = m;
            *(if k == 0 { &mut self.v } else { &mut self.w }) = p;
        }
    }

    /// Where an input lands (0 for v, 1 for w) has been dragged to `p`: the map changes
    /// so that it lands there, and the other input's landing place stays.
    fn drag_landing(&mut self, k: usize, p: Vec2) {
        let inputs = Mat2::from_cols(self.v, self.w);
        if inputs.determinant().abs() < 1e-4 {
            return;
        }
        let (back, m, v, w) = (inputs.inverse(), self.m, self.v, self.w);
        let with = |p: Vec2| (if k == 0 { Mat2::from_cols(p, m * w) } else { Mat2::from_cols(m * v, p) }) * back;
        let mine = if k == 0 { v } else { w };
        // (a landing place moved by so much moves the matrix by that times the length
        // of a row of the inputs' inverse)
        let row = Vec2::new(back.x_axis.x, back.y_axis.x).length().max(Vec2::new(back.x_axis.y, back.y_axis.y).length());
        let p = magnet(&with, &|n: DMat2| n.as_mat2() * mine, p, self.reach(), self.reach() * row.max(1.0));
        self.set(with(p));
    }

    /// The outline of the shape (before the map), and the boxes or the one polygon it
    /// is filled as.
    fn outline(&self) -> Vec<Vec2> {
        match self.shape {
            Shape::Square => vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y],
            Shape::Circle => (0..ROUND).map(|i| Vec2::from_angle(i as f32 / ROUND as f32 * TAU)).collect(),
            Shape::Letter => LETTER.to_vec(),
            Shape::Triangle => self.corners.to_vec(),
            Shape::Cloud => Vec::new(),
        }
    }

    /// The shape's area before the map (not negative), if it has one.
    fn area(&self) -> Option<f32> {
        match self.shape {
            Shape::Cloud => None,
            Shape::Circle => Some(PI),
            _ => Some(polygon_area(&self.outline()).abs()),
        }
    }

    /// The view that shows the planes well, for a picture of the size last seen with
    /// as much written over its top as was then.
    fn fitting_view(&self) -> View {
        let (w, h) = (self.view_size.x.max(1.0), self.view_size.y.max(1.0));
        if !self.split {
            // the origin a little below the middle: the top of the picture is written over
            let half_height = 4.2;
            let lower = if w < 560.0 { 0.5 * self.written } else { 0.25 * self.written };
            return View::Flat { center: Vec2::new(0.0, lower * 2.0 * half_height / h), half_height };
        }
        // each plane gets about 3 units either way along its shorter side
        let plane = if pane::upright(self.view_size) { Vec2::new(w, (h - self.written).max(h * 0.5) * 0.5) } else { Vec2::new(w * 0.5, h) };
        let half_height = 3.0 * h / plane.min_element().max(1.0);
        View::Flat { center: Vec2::ZERO, half_height }
    }

    fn set_split(&mut self, on: bool) {
        if self.split != on {
            self.split = on;
            // (how much is written over the top is measured afresh for the new layout)
            self.written = 0.0;
            self.refit = true;
        }
    }

    /// The next random matrix: entries of ordinary size, no two the same.
    fn roll(&mut self) -> Mat2 {
        self.rolls += 1;
        let mut rng = Rng::new(1000 + self.rolls);
        let entry = |rng: &mut Rng| (rng.normal() * 1.1 * 10.0).round() / 10.0;
        Mat2::from_cols(Vec2::new(entry(&mut rng), entry(&mut rng)), Vec2::new(entry(&mut rng), entry(&mut rng)))
    }
}

/// What the probe shows for the pointer at `world` (a point of the picture, in the
/// camera's coordinates): a point of the plane before the map, where `a` sends it,
/// and whether the pointer is on the point (not on where it lands). With the planes
/// on top of each other the pointer is on the point itself; side by side it is on
/// the point if it is over the plane before the map, and on where the point lands if
/// it is over the plane after it (nothing then, if the map squashes the plane: no
/// point, or a whole line of them, lands there). Nothing where no plane is.
fn probed(lay: &Layout, a: Mat2, world: Vec2) -> Option<(Vec2, Vec2, bool)> {
    if !world.is_finite() {
        return None;
    }
    let (at_in, at_out) = (world - lay.inp.shift, world - lay.out.shift);
    if lay.inp.sees(at_in) {
        Some((at_in, a * at_in, true))
    } else if lay.split && lay.out.sees(at_out) && a.determinant().abs() > 1e-4 {
        let x = a.inverse() * at_out;
        x.is_finite().then_some((x, at_out, false))
    } else {
        None
    }
}

/// The image of the integer grid under `m`, as much of it as the plane shows, at
/// `strength` (1 its usual self, 0 not at all).
fn warped_grid(f: &mut Frame, pane: &Pane, m: Mat2, color: Color, strength: f32) {
    if strength <= 0.0 {
        return;
    }
    // how far out the grid must go to cover what is in sight: the corners of the
    // plane, taken back through the map (9 lines either way at least, 40 at most)
    let far = if m.determinant().abs() > 1e-4 {
        let back = m.inverse();
        let corners = [pane.min, pane.max, Vec2::new(pane.min.x, pane.max.y), Vec2::new(pane.max.x, pane.min.y)];
        corners.iter().map(|c| (back * *c).abs().max_element()).fold(0.0f32, f32::max)
    } else {
        9.0
    };
    let n = if far.is_finite() { (far.ceil() as i32).clamp(9, 40) } else { 9 };
    let l = n as f32;
    for k in -n..=n {
        let kf = k as f32;
        let (w, a) = if k == 0 { (2.0, 0.95) } else { (1.1, 0.42) };
        pane.line(f, m * Vec2::new(kf, -l), m * Vec2::new(kf, l), w, color.a(a * strength));
        pane.line(f, m * Vec2::new(-l, kf), m * Vec2::new(l, kf), w, color.a(a * strength));
    }
}

impl LinearMap2 {
    /// What lies over the picture: the sentence on what the map does, the tags of what
    /// it keeps, the kinds it is of and the kinds nearest to it, and the buttons that
    /// show and hide the layers.
    /// Returns the bottom of what lies along the top (logical pixels), and the box
    /// all of it lies in.
    fn overlay(&mut self, f: &mut Frame, room: &mut Room, stage: usize, right: f32) -> (f32, (Vec2, Vec2), Option<Lit>) {
        let facts = Facts2::of(self.m.as_dmat2());
        // the sentence (while a staged animation plays: what this stage is)
        let moving = steps::moving(self.route, facts.m);
        let told = if self.playing && moving.len() > 1 {
            let now = &moving[moving.len() - 1 - stage.min(moving.len() - 1)];
            format!("Step ${}$ of ${}$, the factor ${}$: {}.", stage + 1, moving.len(), now.name, now.what)
        } else {
            words::describe(&facts).text
        };
        // what it keeps (and which side of the plane is up), the kinds it is of, and the
        // three kinds nearest to it that it is not of, each with how far off it is
        let mut keeps: Vec<Chip> = KINDS2[..3].iter().map(|k| Chip { kind: Some(k.index()), text: words::name(*k).to_string(), lit: facts.is(*k) }).collect();
        if facts.rank == 2 {
            keeps.push(Chip { kind: None, text: "which side is up".to_string(), lit: facts.flip > 0.0 });
        }
        let is: Vec<Chip> = KINDS2[3..].iter().filter(|k| facts.is(**k)).map(|k| Chip { kind: Some(k.index()), text: words::name(*k).to_string(), lit: true }).collect();
        let mut near: Vec<(Kind2, f64)> = KINDS2.iter().filter(|k| !facts.is(**k)).map(|k| (*k, k.off(facts.m))).collect();
        near.sort_by(|p, q| p.1.total_cmp(&q.1));
        let nearest: Vec<Chip> = near.iter().take(3).map(|(k, off)| Chip { kind: Some(k.index()), text: format!("{} ${}$", words::name(*k), bench::away(*off)), lit: false }).collect();
        let show = [
            ("grid before", self.look.paper_on),
            ("grid after", self.look.grid_on),
            ("area", self.show_area),
            ("stretch", self.show_stretch),
            ("eigenvectors", self.show_eigen),
            ("undo", self.show_undo),
            ("repeat", self.show_repeat),
            ("flow", self.show_flow),
            ("side by side", self.split),
        ];
        let clicked = bench::overlay(f, room, &Overlay { sentence: &told, keeps, is, nearest, show: &show }, right);
        if let Some(kind) = clicked.go {
            self.go_to(KINDS2[kind].nearest(facts.m).as_mat2());
        }
        match clicked.show {
            Some(0) => self.look.paper_on ^= true,
            Some(1) => self.look.grid_on ^= true,
            Some(2) => self.show_area ^= true,
            Some(3) => self.show_stretch ^= true,
            Some(4) => self.show_eigen ^= true,
            Some(5) => self.show_undo ^= true,
            Some(6) => self.show_repeat ^= true,
            Some(7) => self.show_flow ^= true,
            Some(8) => self.set_split(!self.split),
            _ => {}
        }
        // what the pointer rests on: a kind the map is not of, a layer that is off (a
        // button just clicked answers nothing until the pointer has left it), the sentence
        if let Some(k) = clicked.show {
            self.over = Some((Lit::Layer(k), f64::INFINITY));
        }
        let on = [self.look.paper_on, self.look.grid_on, self.show_area, self.show_stretch, self.show_eigen, self.show_undo, self.show_repeat, self.show_flow];
        let over = if let Some(kind) = clicked.over_kind {
            Some(Lit::Kind(kind))
        } else if let Some(k) = clicked.over_show.filter(|k| on.get(*k) == Some(&false)) {
            Some(Lit::Layer(k))
        } else {
            (clicked.over_sentence && !self.show_stretch).then_some(Lit::Sentence)
        };
        (clicked.bottom, clicked.taken, over)
    }

    /// The factors of the route on the picture, at its foot: each with its matrix and
    /// what it is, in the order they are applied, the one being applied lit; and over
    /// them a button a step, to go to the picture after that many.
    fn draw_steps(&mut self, f: &mut Frame, cx: &mut Cx, stage: usize) {
        if self.route == Route::Straight {
            return;
        }
        let m = self.m.as_dmat2();
        let heading = (self.route.name(), pal::TEXT);
        let factors = match steps::steps(self.route, m) {
            Ok(factors) => factors,
            Err(why) => {
                cx.plaque(f, heading, &[(&why, pal::YELLOW.mix(pal::TEXT, 0.4)), ("The picture goes straight there instead.", pal::DIM)]);
                if let Some((label, to)) = steps::remedy(self.route, m) {
                    if cx.strip(f, &[label.to_string()], None) == Some(0) {
                        self.go_to(to.as_mat2());
                    }
                }
                return;
            }
        };
        if self.route == Route::Powers {
            // the way each arrow's tip goes: where the powers from 0 to 1 send it
            let out = cx.lay.out;
            let mut tips = vec![(Vec2::X, FIRST), (Vec2::Y, SECOND)];
            tips.extend([(self.v, INPUT, self.v_shown()), (self.w, OTHER, self.second)].into_iter().filter(|t| t.2).map(|t| (t.0, t.1)));
            for (x, color) in tips {
                let way: Vec<Vec2> = (0..=40).filter_map(|k| maps::power(m, k as f64 / 40.0)).map(|p| (p * x.as_dvec2()).as_vec2()).collect();
                out.dashed_path(f, &way, 1.2, color.a(0.6));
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
            let out = cx.lay.out;
            let mut tips = vec![(base.x_axis, b.x_axis), (base.y_axis, b.y_axis)];
            tips.extend([(self.v, self.v_shown()), (self.w, self.second)].into_iter().filter(|i| i.1).map(|(x, _)| (base * x, b * x)));
            for (tip, along) in tips {
                if along.length_squared() > 0.0 {
                    out.through(f, tip, along, 1.1, shift::SHIFT.a(0.55), true);
                    out.dot(f, tip, 5.0, shift::SHIFT.a(0.8));
                }
            }
        }
        if self.shift.of != shift::Of::Special {
            self.draw_outer(f, cx, base);
        }
        let height = if f.view_size().x < 700.0 { 200.0 } else { 226.0 };
        let Some(rect) = cx.chart(f, "shift", Vec2::new(300.0, height)) else { return };
        let (base, b) = (base.as_dmat2(), b.as_dmat2());
        let det = |x: f64| (base - b * x).determinant();
        let flat = shift::roots(&det, -shift::RANGE as f64, shift::RANGE as f64);
        // (the dot can be dragged while the picture shows the map itself)
        let handle = (cx.settled && !self.shift.moving()).then_some(63);
        if let Some(to) = shift::chart(f, rect, &det, c as f64, &flat, &self.shift.titles(), handle) {
            self.retake(shift::State { c: to as f32, ..self.shift });
        }
    }

    /// The arrows of an outer product taken off: `p`, along which what lands is moved,
    /// on the plane after the map; the arrow that reads the input (`q`, or `p` again)
    /// on the plane before it, with the inputs it reads as 0; and where those land,
    /// which is the same for every `c`. `base` is the matrix at `c = 0`.
    fn draw_outer(&mut self, f: &mut Frame, cx: &mut Cx, base: Mat2) {
        let (inp, out, split) = (cx.lay.inp, cx.lay.out, cx.lay.split);
        let pair = self.shift.of == shift::Of::Pair;
        let (p, reads) = (self.shift.p.truncate(), self.shift.reads().truncate());
        let (lime, pale) = (shift::SHIFT, shift::READS);
        let across = reads.perp();
        if reads.length_squared() > 1e-8 {
            if split || self.look.before {
                inp.through(f, Vec2::ZERO, across, 1.1, pale.a(0.6), true);
            }
            let kept = base * across;
            if cx.settled && kept.length_squared() > 1e-8 {
                out.through(f, Vec2::ZERO, kept, 1.3, pale.a(0.75), false);
                // (named where it leaves the middle of the picture, on the side away from p)
                let far = kept.normalize() * (2.2 * if kept.dot(p) > 0.0 { -1.0 } else { 1.0 });
                cx.name(Plane::Out, "kept", far, "the same for every $c$", 12.0, pale, far.perp());
            }
        }
        let live = cx.settled && !self.shift.moving();
        // the arrow that reads, on the plane before the map: q, or (on a plane of its
        // own) p a second time
        if pair || split {
            let name = if pair { "$q$" } else { "$p$" };
            inp.arrow(f, Vec2::ZERO, reads, 2.4, pale);
            cx.busy(f, Plane::In, Vec2::ZERO, reads);
            let mut at = reads;
            if live {
                if inp.drag(f, 65, &mut at, pale) {
                    self.drag_arrow(pair as usize, at);
                }
            } else {
                inp.dot(f, at, 7.0, pale);
            }
            cx.name(Plane::In, "reads", reads, name, 15.0, pale, reads);
        }
        out.arrow(f, Vec2::ZERO, p, 2.8, lime);
        cx.busy(f, Plane::Out, Vec2::ZERO, p);
        let mut at = p;
        if live {
            if out.drag(f, 64, &mut at, lime) {
                self.drag_arrow(0, at);
            }
        } else {
            out.dot(f, at, 7.0, lime);
        }
        cx.name(Plane::Out, "outer", p, "$p$", 15.0, lime, p);
    }

    /// The shape before the map and after it, and the area it has then.
    fn draw_shape(&mut self, f: &mut Frame, cx: &mut Cx) {
        let (inp, out, a) = (cx.lay.inp, cx.lay.out, cx.a);
        let det = a.determinant();
        let color = if det >= 0.0 { SHAPE } else { TURNED_OVER };
        if self.shape == Shape::Cloud {
            for p in cloud() {
                if cx.lay.split || self.look.before {
                    inp.dot(f, p, 3.5, pal::DIM.a(0.7));
                }
                out.dot(f, a * p, 5.0, color);
            }
            return;
        }
        if self.shape == Shape::Triangle {
            for k in 0..3 {
                let mut p = self.corners[k];
                if inp.drag(f, 7 + k as u32, &mut p, SHAPE) {
                    self.corners[k] = p;
                }
            }
        }
        let before = self.outline();
        let after: Vec<Vec2> = before.iter().map(|p| a * *p).collect();
        // (the letter is filled box by box, the rest in one piece: each piece stays
        // convex under any linear map)
        let pieces: Vec<Vec<Vec2>> = match self.shape {
            Shape::Letter => LETTER_BOXES.iter().map(|(lo, hi)| vec![*lo, Vec2::new(hi.x, lo.y), *hi, Vec2::new(lo.x, hi.y)]).collect(),
            _ => vec![before.clone()],
        };
        for piece in &pieces {
            let landed: Vec<Vec2> = piece.iter().map(|p| a * *p).collect();
            out.fill(f, &landed, color.a(0.22));
        }
        // (the shape as it was: all there is of it on a plane of its own, a faint mark
        // on a shared one, and there the visitor's triangle is known by its corners)
        if cx.lay.split || self.look.before || self.shape == Shape::Triangle {
            inp.dashed_path(f, &before.iter().copied().chain(before.first().copied()).collect::<Vec<_>>(), 1.2, SHAPE.a(0.55));
        }
        out.path(f, &after, 1.5, color.a(0.8), true);
        for i in 0..after.len() {
            cx.busy(f, Plane::Out, after[i], after[(i + 1) % after.len()]);
        }
        if let Some(area) = self.area() {
            // in the middle of the shape, or failing that part of the way to one of its corners
            let middle = after.iter().copied().sum::<Vec2>() / after.len().max(1) as f32;
            let step = (after.len() / 8).max(1);
            let places: Vec<Vec2> = std::iter::once(middle).chain(after.iter().step_by(step).map(|p| middle.lerp(*p, 0.45))).collect();
            cx.name_inside(Plane::Out, "area", places, format!("area ${}$", fmt(area * det)), 13.0, color);
        }
    }

    /// The inputs and where they land; their sum; the map applied again and again.
    fn draw_inputs(&mut self, f: &mut Frame, cx: &mut Cx) {
        let (inp, out, a, split) = (cx.lay.inp, cx.lay.out, cx.a, cx.lay.split);
        let shown = [self.v_shown(), self.second];
        let inputs: Vec<(usize, Vec2, Color, &str, &str)> = [(0, self.v, INPUT, "$v$", "$Av$"), (1, self.w, OTHER, "$w$", "$Aw$")].into_iter().filter(|i| shown[i.0]).collect();
        // the sum, under the arrows it is the sum of
        if shown[0] && shown[1] {
            let (v, w) = (self.v, self.w);
            for (from, to) in [(v, v + w), (w, v + w)] {
                inp.dashed(f, from, to, 1.1, pal::DIM.a(0.7));
                out.dashed(f, a * from, a * to, 1.1, pal::DIM.a(0.8));
            }
            inp.dashed(f, Vec2::ZERO, v + w, 1.3, pal::DIM);
            cx.arrow(f, Plane::Out, a * (v + w), 2.0, pal::DIM);
            cx.name(Plane::In, "sum", v + w, "$v + w$", 13.0, pal::DIM, v + w);
            cx.name(Plane::Out, "sum landed", a * (v + w), "$A(v + w) = Av + Aw$", 13.0, pal::DIM, a * (v + w));
        }
        if self.show_repeat && shown[0] {
            // A v, A² v, A³ v, ... for as long as they stay in sight and apart
            let mut p = a * self.v;
            for k in 2u32..=24 {
                let next = a * p;
                if !next.is_finite() || next.length() > 1e4 {
                    break;
                }
                let fade = 1.0 - k as f32 / 30.0;
                out.line(f, p, next, 1.0, INPUT.a(0.35 * fade));
                out.dot(f, next, 6.5 - 0.12 * k as f32, INPUT.a(0.85 * fade));
                if k <= 3 {
                    cx.name(Plane::Out, ("power", k), next, format!("$A^{k}v$"), 12.0, INPUT.a(0.8), next - p);
                }
                p = next;
            }
        }
        for (k, p, color, name, landed) in inputs {
            if split {
                inp.arrow(f, Vec2::ZERO, p, 2.2, color);
            } else {
                inp.dashed(f, Vec2::ZERO, p, 1.5, color.a(0.6));
            }
            cx.busy(f, Plane::In, Vec2::ZERO, p);
            cx.arrow(f, Plane::Out, a * p, 2.6, color);
            let mut q = p;
            if inp.drag(f, 3 + k as u32, &mut q, color) {
                if self.by_inputs {
                    self.drag_input(k, q);
                } else if k == 0 {
                    self.v = q;
                } else {
                    self.w = q;
                }
            }
            if self.by_inputs && cx.settled {
                let mut q = a * p;
                if out.drag(f, 5 + k as u32, &mut q, color) {
                    self.drag_landing(k, q);
                }
            }
            cx.name(Plane::In, ("input", k), p, name, 15.0, color, p);
            cx.name(Plane::Out, ("landed", k), a * p, landed, 15.0, color, a * p);
        }
    }

    /// What the picture answers the pointer with, for what it rests on in the panel
    /// or over the picture: an entry of the matrix as a coordinate of the arrow it
    /// belongs to; a kind as where the basis arrows would land under the nearest map
    /// of that kind; the shape, brighter; an input, with the turn from it to where it
    /// lands. (A layer looked at is drawn as the layer it is.)
    fn draw_lit(&mut self, f: &mut Frame, cx: &mut Cx, lit: Option<Lit>) {
        let Some(lit) = lit else { return };
        let (inp, out, a) = (cx.lay.inp, cx.lay.out, cx.a);
        match lit {
            Lit::Entry(i, j) => {
                let (tip, color) = if j == 0 { (a.x_axis, FIRST) } else { (a.y_axis, SECOND) };
                // (entry i of column j: how far the tip of arrow j is along axis i,
                // drawn from the other axis to the tip)
                let foot = if i == 0 { Vec2::new(0.0, tip.y) } else { Vec2::new(tip.x, 0.0) };
                out.dot(f, tip, 26.0, color.a(0.28));
                out.dashed(f, foot, tip, 1.8, pal::WHITE.a(0.9));
                out.dot(f, foot, 5.0, pal::WHITE.a(0.9));
                if let Some(px) = on_screen(f, out.at((foot + tip) * 0.5)).filter(|_| out.sees((foot + tip) * 0.5)) {
                    bench::tip(f, px, if i == 0 { Vec2::new(0.0, -1.0) } else { Vec2::new(1.0, 0.0) }, &format!("${}$", num(tip[i] as f64, 2)), pal::WHITE);
                }
            }
            Lit::Kind(k) => {
                let facts = Facts2::of(self.m.as_dmat2());
                let Some(kind) = KINDS2.get(k).filter(|kind| !facts.is(**kind) && cx.settled) else { return };
                let ghost = kind.nearest(facts.m).as_mat2();
                if !ghost.is_finite() {
                    return;
                }
                for (tip, to, color) in [(a.x_axis, ghost.x_axis, FIRST), (a.y_axis, ghost.y_axis, SECOND)] {
                    out.dashed(f, Vec2::ZERO, to, 2.4, color.mix(pal::WHITE, 0.25));
                    out.line(f, tip, to, 1.0, pal::WHITE.a(0.55));
                    out.dot(f, to, 9.0, color.mix(pal::WHITE, 0.25));
                }
                if let Some(px) = on_screen(f, out.at(ghost.x_axis)).filter(|_| out.sees(ghost.x_axis)) {
                    let towards = Vec2::new(ghost.x_axis.x - a.x_axis.x, a.x_axis.y - ghost.x_axis.y);
                    bench::tip(f, px, towards, &format!("the nearest: {}", words::name(*kind)), pal::TEXT);
                }
            }
            Lit::Shape => {
                let after: Vec<Vec2> = self.outline().iter().map(|p| a * *p).collect();
                out.path(f, &after, 3.4, if a.determinant() >= 0.0 { SHAPE } else { TURNED_OVER }, true);
            }
            Lit::Input(k) => {
                let x = if k == 0 { self.v } else { self.w };
                let y = a * x;
                inp.dot(f, x, 24.0, INPUT.a(0.25));
                out.dot(f, y, 24.0, INPUT.a(0.25));
                if x.length() > 1e-4 && y.length() > 1e-4 {
                    // the turn from the input to where it lands, as an arc about 0
                    let from = x.y.atan2(x.x);
                    let turn = short_way((y.y.atan2(y.x) - from) as f64) as f32;
                    let r = (0.45 * x.length().min(y.length())).max(0.3);
                    let arc: Vec<Vec2> = (0..=32).map(|t| Vec2::from_angle(from + turn * t as f32 / 32.0) * r).collect();
                    out.path(f, &arc, 1.8, pal::WHITE.a(0.85), false);
                    let mid = Vec2::from_angle(from + turn * 0.5) * r;
                    if let Some(px) = on_screen(f, out.at(mid)).filter(|_| out.sees(mid)) {
                        bench::tip(f, px, Vec2::new(mid.x, -mid.y), &format!("{:.1}°", turn.to_degrees()), pal::WHITE);
                    }
                }
            }
            Lit::Layer(_) | Lit::Sentence => {}
        }
    }

    /// The probe: the point of the plane under the pointer, and where the map (as it
    /// is on the picture now) sends it. Side by side, a point of the plane before the
    /// map with where it lands on the plane after it, or a point of the plane after it
    /// with the point that lands there, if one alone does. Not while something is
    /// held, or the pointer is on a handle or on what lies over the picture (`taken`).
    fn draw_probe(&self, f: &mut Frame, lay: &Layout, a: Mat2, taken: &[(Vec2, Vec2)]) {
        if !self.look.probe || f.ptr.down || f.handles.on_handle() || f.handles.captured() {
            return;
        }
        let Some(px) = plot::pointer(f).filter(|px| !taken.iter().any(|b| plot::within(*px, *b, 4.0))) else { return };
        let Some(world) = f.ptr.pos.and_then(|p| f.cam.pick_ground(p)).map(|w| w.truncate()) else { return };
        let Some((x, y, on_input)) = probed(lay, a, world) else { return };
        let says = format!(r"${} \to {}$", tuple(&[x.x, x.y], 2), tuple(&[y.x, y.y], 2));
        lay.inp.dot(f, x, 6.0, PROBE.a(0.9));
        if !lay.split {
            lay.out.arrow(f, x, y, 1.4, PROBE.a(0.85));
        }
        lay.out.dot(f, y, 7.0, PROBE);
        // (written at the end the pointer is not on, if that is in sight)
        let other = if on_input { lay.out.sees(y).then(|| lay.out.at(y)) } else { lay.inp.sees(x).then(|| lay.inp.at(x)) };
        let at = other.and_then(|p| on_screen(f, p)).unwrap_or(px);
        bench::tip(f, at, if at == px { Vec2::new(1.0, 1.0) } else { at - px }, &says, PROBE);
    }

    /// The basis arrows and where they land: the columns of the matrix, to be dragged.
    fn draw_columns(&mut self, f: &mut Frame, cx: &mut Cx) {
        let (inp, out, a, split) = (cx.lay.inp, cx.lay.out, cx.a, cx.lay.split);
        // the arrows as they were: one step along each axis
        for (e, color, name) in [(Vec2::X, FIRST, r"$\hat\imath$"), (Vec2::Y, SECOND, r"$\hat\jmath$")] {
            if split {
                inp.arrow(f, Vec2::ZERO, e, 2.6, color);
                cx.busy(f, Plane::In, Vec2::ZERO, e);
                cx.name(Plane::In, ("basis", if e == Vec2::X { 0u32 } else { 1 }), e, name, 16.0, color, e);
            } else if self.look.before {
                inp.arrow(f, Vec2::ZERO, e, 1.4, color.a(0.45));
            }
        }
        let cols = [a.x_axis, a.y_axis];
        for (j, (color, name)) in [(FIRST, r"$A\hat\imath$"), (SECOND, r"$A\hat\jmath$")].into_iter().enumerate() {
            cx.arrow(f, Plane::Out, cols[j], 3.4, color);
            let mut p = cols[j];
            if cx.settled && !self.by_inputs && !self.moves.on {
                if out.drag(f, 1 + j as u32, &mut p, color) {
                    self.drag_column(j, p);
                }
            } else {
                out.dot(f, p, 7.0, color);
            }
            cx.name(Plane::Out, ("column", j), cols[j], name, 16.0, color, cols[j]);
        }
    }
}

impl Scene for LinearMap2 {
    fn view(&self) -> View {
        self.fitting_view()
    }

    fn settings(&self, s: &mut ViewSettings) {
        // (the scene draws its own squared paper: a plane may be only half the picture)
        s.grid = false;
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
        self.playing || self.glide.is_some() || self.shift.moving() || self.charts.moving()
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &Gfx) {
        // The controls first, each saying what it does on being hovered over; then what
        // the scene has found out about the map; and at the foot, everything there is
        // to read: what this is, what the controls do, the key and the words.
        // (what the pointer rests on here that the picture answers: found afresh)
        self.lit = None;
        ui::section(ui, "Matrix");
        let mut entries = [[self.m.x_axis.x, self.m.y_axis.x], [self.m.x_axis.y, self.m.y_axis.y]];
        let (changed, over) = bench::matrix_edit(ui, &mut entries, [FIRST, SECOND], ENTRY_MAX);
        if changed {
            (self.m, self.glide) = (Mat2::from_cols(Vec2::new(entries[0][0], entries[1][0]), Vec2::new(entries[0][1], entries[1][1])), None);
        }
        if let Some((i, j)) = over {
            self.lit = Some(Lit::Entry(i, j));
        }
        if let Some(numbers) = bench::matrix_line(ui, &mut self.typed, &mut self.typed_wrong, 2) {
            let to = Mat2::from_cols_slice(&numbers).transpose();
            if to.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX) {
                self.go_to(to);
            } else {
                self.typed_wrong = Some(format!("No entry may be beyond {ENTRY_MAX}."));
            }
        }
        match ui::buttons(ui, &["the identity", "a random matrix"]) {
            Some(0) => self.go_to(Mat2::IDENTITY),
            Some(1) => {
                let m = self.roll();
                self.go_to(m);
            }
            _ => {}
        }
        // a matrix worth knowing, from a list; and things to do to the matrix as it stands
        let named: Vec<(&str, Vec<&str>)> = gallery::groups().iter().map(|(heading, entries)| (*heading, entries.iter().map(|e| e.name).collect())).collect();
        let shown = gallery::name_of(self.m.as_dmat2()).unwrap_or("a matrix worth knowing ...");
        if let Some((g, e)) = bench::dropdown(ui, "gallery", shown, &named) {
            self.go_to(gallery::groups()[g].1[e].m.as_mat2());
        }
        let operations: Vec<&str> = OPERATIONS.iter().map(|o| o.0).collect();
        if let Some((_, k)) = bench::dropdown(ui, "operations", "do to the matrix ...", &[("make it", operations)]) {
            if let Some(to) = OPERATIONS[k].1(self.m.as_dmat2()).map(|m| m.as_mat2()).filter(|m| m.is_finite() && m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX)) {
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
            self.second |= self.by_inputs;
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
            if let Some(by) = moves::steps(&self.moves, ui) {
                self.go_by(by);
            }
        } else if !self.by_inputs {
            ui::section(ui, "While dragging, keep");
            let mut k = LOCKS.iter().position(|l| *l == self.lock).unwrap_or(0);
            if bench::choice(ui, &locks, &mut k) {
                self.lock = LOCKS[k];
                // (to a map that has what is to be kept: the nearest, or the one with
                // the first arrow where it is)
                let m = self.m.as_dmat2();
                let to = match self.lock {
                    Lock::Free | Lock::Area => self.m,
                    Lock::RightAngle => locked(Lock::RightAngle, self.m, 0, self.m.x_axis),
                    Lock::Shape => Kind2::Angles.nearest(m).as_mat2(),
                    Lock::Lengths => Kind2::Lengths.nearest(m).as_mat2(),
                    Lock::Symmetric => Kind2::Symmetric.nearest(m).as_mat2(),
                };
                self.go_to(to);
            }
        }
        bench::option(ui, &mut self.snap, OPT_SNAP);

        // (what several parts of the panel below go by)
        let facts = Facts2::of(self.m.as_dmat2());
        let (v, w) = (self.v.as_dvec2(), self.w.as_dvec2());
        let shown = [self.v_shown(), self.second];
        if bench::fold(ui, "Take a multiple of a matrix off", false, if self.shift.on { "on" } else { "" }) {
        bench::option(ui, &mut self.shift.on, shift::OPT_SHIFT);
        if self.shift.on {
            let names: Vec<&str> = shift::SPECIAL2.iter().map(|s| s.0).collect();
            let outers: Vec<&str> = shift::OUTERS.iter().map(|o| o.0).collect();
            let chosen = match self.shift.of {
                shift::Of::Special => shift::SPECIAL2[self.shift.b.min(shift::SPECIAL2.len() - 1)].0,
                of => shift::OUTERS.iter().find(|o| o.1 == of).map_or("", |o| o.0),
            };
            if let Some((g, k)) = bench::dropdown(ui, "special", chosen, &[("an outer product: drag its arrows", outers), ("a special matrix", names)]) {
                // (from here: the matrix as it stands is the one at c = 0)
                let (of, b) = if g == 1 { (shift::Of::Special, k) } else { (shift::OUTERS[k].1, self.shift.b) };
                self.shift = shift::State { on: true, of, b, c: 0.0, to: None, arrows: None, ..self.shift };
            }
            let outer = self.shift.of != shift::Of::Special;
            if outer {
                if let Some((p, q)) = shift::arrows_edit(&self.shift, ui, 2) {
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
            let base = (self.m + b * self.shift.c).as_dmat2();
            ui::equation(ui, &format!("A = {}", bmatrix(&[[base.x_axis.x, base.y_axis.x], [base.x_axis.y, base.y_axis.y]], 2)));
            if outer {
                ui::equation(ui, &format!("{} = {}", self.shift.tex(), bmatrix(&[[b.x_axis.x as f64, b.y_axis.x as f64], [b.x_axis.y as f64, b.y_axis.y as f64]], 2)));
            }
            let flat = shift::roots(&|x| (base - b.as_dmat2() * x).determinant(), -shift::RANGE as f64, shift::RANGE as f64);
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
                let lines: Vec<(f64, DVec2)> = match Facts2::of(base).eigen {
                    Eigen2::Two { l, v } => vec![(l[0], v[0]), (l[1], v[1])],
                    Eigen2::One { l, v } => vec![(l, v)],
                    _ => Vec::new(),
                };
                let mut labels = vec![if self.shift.of == shift::Of::Pair { "make $p$ and $q$ 1 long".to_string() } else { "make $p$ 1 long".to_string() }];
                labels.extend(lines.iter().map(|(l, _)| format!(r"$p$ onto the eigenvector for $\lambda = {}$", num(*l, 2))));
                let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
                let (p, q) = (self.shift.p, self.shift.q);
                match ui::buttons(ui, &labels) {
                    Some(0) => self.shift.send_arrows(p.try_normalize().unwrap_or(p), q.try_normalize().unwrap_or(q)),
                    Some(k) => {
                        if let Some((_, v)) = lines.get(k - 1) {
                            // (the way p points already, of the two ways along the line)
                            let v = v.as_vec2().extend(0.0);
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
        bench::fade(ui, &mut self.look.paper_on, &mut self.look.paper, OPT_PAPER);
        bench::fade(ui, &mut self.look.grid_on, &mut self.look.grid, OPT_GRID);
        bench::option(ui, &mut self.look.numbers, OPT_NUMBERS);
        bench::option(ui, &mut self.look.names, OPT_NAMES);
        bench::option(ui, &mut self.look.before, OPT_BEFORE);
        bench::option(ui, &mut self.look.tags, OPT_TAGS);
        bench::option(ui, &mut self.look.matrix, OPT_MATRIX);
        bench::option(ui, &mut self.look.probe, OPT_PROBE);
        let mut split = self.split;
        bench::option(ui, &mut split, OPT_SPLIT);
        self.set_split(split);
        // (while the map is set by where v and w land, both are shown)
        let mut v = self.show_v || self.by_inputs;
        bench::option(ui, &mut v, OPT_INPUT);
        let mut second = self.second;
        bench::option(ui, &mut second, OPT_SECOND);
        if !self.by_inputs {
            (self.show_v, self.second) = (v, second);
        }
        bench::option(ui, &mut self.show_repeat, OPT_REPEAT);
        bench::option(ui, &mut self.show_area, OPT_AREA);
        if self.show_area {
            let mut k = SHAPES.iter().position(|s| *s == self.shape).unwrap_or(0);
            if ui::choice(ui, &SHAPES.map(Shape::name), &mut k) {
                self.shape = SHAPES[k];
            }
        }
        match ui::buttons(ui, &["everything", "a bare picture"]) {
            Some(0) => {
                self.look = Look::FULL;
                self.show_v = true;
            }
            Some(1) => {
                // (the map's own arrows and nothing else: v goes too, unless it is a handle)
                self.look = Look::BARE;
                (self.show_v, self.second, self.show_repeat, self.show_area) = (false, self.by_inputs, false, false);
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
            let stages = steps::moving(self.route, self.m.as_dmat2()).len();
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
        match steps::steps(self.route, self.m.as_dmat2()) {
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
                if let Some((label, to)) = steps::remedy(self.route, self.m.as_dmat2()) {
                    if ui.button(label).clicked() {
                        self.go_to(to.as_mat2());
                    }
                }
            }
        }

        }
        if bench::fold(ui, "What kind of map it is", false, "") {
        ui::note(ui, &words::describe(&facts).text);
        let offs: Vec<f64> = KINDS2.iter().map(|k| k.off(facts.m)).collect();
        let rows: Vec<(&str, &str, bool, f64)> = KINDS2.iter().enumerate().map(|(i, k)| (words::name(*k), words::means(*k), facts.is(*k), offs[i])).collect();
        let (go, over) = bench::kinds_list(ui, &rows, 3);
        if let Some(kind) = go {
            self.go_to(KINDS2[kind].nearest(facts.m).as_mat2());
        }
        if let Some(kind) = over {
            self.lit = Some(Lit::Kind(kind));
        }

        }
        if bench::fold(ui, "Numbers", false, "") {
        if bench::readout(ui, r"$\det A$ (area scale)", format!("${}$", num(facts.det, 3))) {
            self.lit = Some(Lit::Shape);
        }
        ui::readout(ui, r"$\tr A$", format!("${}$", num(facts.trace, 3)));
        ui::readout(ui, r"$\rank A$", format!("${}$", facts.rank));
        ui::readout(
            ui,
            "the plane is",
            match (facts.rank, facts.flip > 0.0) {
                (2, true) => "its side up",
                (2, false) => "turned over",
                (1, _) => "squashed onto a line",
                _ => "squashed onto a point",
            },
        );
        // (an input's rows: the picture answers the pointer on any of them)
        let landing = |ui: &mut egui::Ui, name: &str, p: DVec2| {
            let q = facts.m * p;
            let mut over = bench::readout(ui, &format!("${name}$, $A{name}$"), format!("${}, {}$", tuple(&[p.x, p.y], 2), tuple(&[q.x, q.y], 2)));
            if p.length() > 1e-9 {
                over |= bench::readout(ui, &format!("$|A{name}| / |{name}|$ (stretch)"), format!("${}$", num(q.length() / p.length(), 3)));
                if q.length() > 1e-9 {
                    over |= bench::readout(ui, &format!("${name}$ is turned by"), format!("{:.1}°", p.perp_dot(q).atan2(p.dot(q)).to_degrees()));
                }
            }
            over
        };
        if shown[0] && landing(ui, "v", v) {
            self.lit = Some(Lit::Input(0));
        }
        if shown[1] && landing(ui, "w", w) {
            self.lit = Some(Lit::Input(1));
        }
        if shown[0] && shown[1] {
            let (av, aw) = (facts.m * v, facts.m * w);
            let between = |p: DVec2, q: DVec2| if p.length() * q.length() > 1e-12 { format!("{:.1}°", p.perp_dot(q).atan2(p.dot(q)).to_degrees()) } else { "none".to_string() };
            ui::readout(ui, "angle from $v$ to $w$: before, after", format!("{}, {}", between(v, w), between(av, aw)));
            ui::readout(ui, r"$v \cdot w$, $Av \cdot Aw$", format!("${}, {}$", num(v.dot(w), 3), num(av.dot(aw), 3)));
            ui::readout(ui, "area on $v$, $w$: before, after", format!("${}, {}$", num(v.perp_dot(w), 3), num(av.perp_dot(aw), 3)));
            let basis = DMat2::from_cols(v, w);
            if basis.determinant().abs() > 1e-6 {
                let b = basis.inverse() * facts.m * basis;
                ui::note(ui, "With $v$ and $w$ as the basis (every arrow written as so much of $v$ plus so much of $w$), the same map has the matrix");
                ui::equation(ui, &format!(r"\begin{{bmatrix}} v & w \end{{bmatrix}}^{{-1}} A \begin{{bmatrix}} v & w \end{{bmatrix}} = {}", bmatrix(&[[b.x_axis.x, b.y_axis.x], [b.x_axis.y, b.y_axis.y]], 2)));
                ui::note(ui, "Its entries are others, and so are its singular values and whether it is symmetric. Its determinant, trace, eigenvalues and rank are the same: those belong to the map, not to the basis it is written in.");
            }
        }
        if self.show_area {
            if let Some(area) = self.area() {
                if bench::readout(ui, "the shape's area: before, after", format!("${}, {}$", num(area as f64, 3), num(area as f64 * facts.det, 3))) {
                    self.lit = Some(Lit::Shape);
                }
            }
        }
        if self.show_stretch {
            stretch::numbers(&self.stretch, ui, &facts);
        }
        if self.show_eigen {
            eigen::numbers(&self.eigen, ui, &facts, v);
        }
        if self.show_undo {
            undo::numbers(&self.undo, ui, &facts);
        }
        if self.show_flow {
            flow::numbers(ui, &facts);
        }
        if self.show_parts {
            parts::numbers(ui, &facts);
        }
        theorems::numbers(&self.theorems, ui, &facts, v);

        // ----- from here on, reading matter -----
        }
        if bench::fold(ui, "About this scene", false, "") {
        ui::note(ui, r"A $2 \times 2$ matrix $A$ moves every point of the plane, and its two columns say where: the first is where the arrow $\textcolor{pink}{\hat\imath} = (1, 0)$ lands, the second where $\textcolor{green}{\hat\jmath} = (0, 1)$ lands. Every other point follows, since $(x, y) = x\hat\imath + y\hat\jmath$:");
        ui::equation(ui, r"A \begin{bmatrix} x \\ y \end{bmatrix} = x \, \textcolor{pink}{A\hat\imath} + y \, \textcolor{green}{A\hat\jmath}");
        ui::note(ui, "This scene is a bench: set any map you like, and it says what kind of map you have made. The line over the picture says what the map does; the tags under it light up for each kind the map is, and show how far it is from the kinds nearest to it. Click such a tag to go to the nearest map of that kind.");
        ui::note(ui, "In the list of kinds, \"away\" is how far the matrix is from the nearest matrix of that kind: the root of the summed squares of the four differences. \"go\" takes it there.");

        }
        if bench::fold(ui, "What the controls do", false, "") {
        ui::note(ui, bench::ABOUT_FOLDS);
        ui::term(ui, "Charts:", bench::ABOUT_CHARTS[0]);
        ui::term(ui, "The matrix:", r"its first column is where $\hat\imath$ lands, its second where $\hat\jmath$ lands. Drag a number sideways, or click it and type. The buttons under it take the map to the identity and to a random matrix.");
        ui::term(ui, "The two lists:", "the first holds matrices worth knowing, by name: choose one and the map goes to it. The second holds things to do to the matrix as it stands (its transpose, its inverse, its square, and so on): choose one and the map goes to the result. Where there is no result (no inverse of a map that squashes the plane), nothing happens.");
        ui::term(ui, "Undo and redo:", "back to the map as it was before the last change, and on again.");
        bench::about(ui, &DRAGS);
        bench::about(ui, &kinds);
        ui::term(ui, "A move's buttons:", "the row of buttons under the kinds of move makes that move by an exact amount, and shows it on its way.");
        bench::about(ui, &moves::SIDES);
        for lock in &locks[1..] {
            ui::term(ui, &format!("Keep {}:", lock.0), lock.1);
        }
        bench::about(ui, &[OPT_SNAP, OPT_INPUT, OPT_SECOND, OPT_REPEAT, OPT_AREA, OPT_SPLIT]);
        ui::term(ui, "Take it apart:", "the list holds ways of writing the map as a product of simpler maps. With one chosen, the picture goes from the plane as it was (progress 0) to the plane after the map (progress 1) a factor at a time, the factor written last first; the factors are listed in the order they are applied, and on the picture. \"Replay\" plays it from the start, the numbered buttons go to the picture after that many steps, and the slider goes anywhere between. What lands can be dragged at progress 1. A matrix that has no factorisation of the kind chosen says why not.");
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
        ui::term(ui, "On the picture:", "every thing drawn has a switch of its own, and the two grids a slider beside theirs that makes them fainter. The button \"a bare picture\" leaves the map's own arrows and what the layers draw; \"everything\" brings the rest back.");
        bench::about(ui, &[OPT_PAPER, OPT_GRID, OPT_BEFORE, OPT_MATRIX, OPT_PROBE]);
        ui::term(ui, "Pointing:", bench::ABOUT_POINTING);
        ui::term(ui, "A link to this picture:", bench::ABOUT_LINK);
        ui::term(ui, "The keyboard:", bench::ABOUT_KEYS[0]);

        }
        if bench::fold(ui, "Reading the picture", false, "") {
        let mut key: Vec<(Color, String)> = Vec::new();
        if self.look.grid_on {
            key.push((GRID, "blue grid: the square grid, after the map".to_string()));
        }
        key.push((FIRST, r"$A\hat\imath$: where $\hat\imath = (1, 0)$ lands, the first column of $A$ (the faint arrow is $\hat\imath$ itself)".to_string()));
        key.push((SECOND, r"$A\hat\jmath$: where $\hat\jmath = (0, 1)$ lands, the second column".to_string()));
        if shown[0] {
            key.push((INPUT, "the white dot $v$, and the white arrow $Av$: where the map sends it".to_string()));
        }
        if shown[1] {
            key.push((OTHER, "the grey dot $w$ and the grey arrow $Aw$; dim, the sum $v + w$ and where it lands".to_string()));
        }
        if self.show_area {
            key.push((SHAPE, "yellow: the shape after the map (dashed: before), with its area".to_string()));
            key.push((TURNED_OVER, "red instead: the map has turned the plane over, and the determinant is negative".to_string()));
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
        if self.look.probe {
            key.push((PROBE, "pale blue, following the pointer: a point of the plane, and where the map sends it".to_string()));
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
        ui::term(ui, "Linear map:", "a way of moving every point of the plane that keeps $0$ in place and sends a sum of arrows to the sum of where they land, and a multiple of an arrow to the same multiple of where it lands. Grid lines stay straight, parallel and evenly spaced.");
        ui::term(ui, "Determinant:", "the area the unit square lands with, counted negative if the plane is turned over. Every area is scaled by it.");
        ui::term(ui, "Trace:", r"the sum of the diagonal entries; also the sum of the eigenvalues, as the determinant is their product.");
        ui::term(ui, "Rank:", "how many dimensions the plane keeps: 2, or 1 if it is squashed onto a line, 0 if onto a single point.");
        ui::term(ui, "A line at 30°:", "the line through $0$ that makes that angle with the $x$ axis, measured anticlockwise.");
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
                ("linmap3", "the same in three dimensions"),
                ("compose", "one map after another: products and inverses"),
                ("special", "the kinds of matrix, one by one, and which contain which"),
                ("svd", "why the circle always becomes an ellipse"),
                ("eigen", "how eigenvalues are found"),
                ("basis", "the same map written in another basis"),
                ("symskew", "the symmetric and the skew-symmetric part of a matrix"),
                ("polar", "any map as a stretch and a turn"),
            ],
        );
    }

    fn frame(&mut self, f: &mut Frame) {
        self.advance(f.dt);
        // (the keys first: the picture drawn in this frame is the one they leave)
        if let Some((dir, step)) = bench::arrow_keys(f) {
            self.nudge(dir, step);
        }
        self.view_size = f.view_size();
        let (a, stage) = self.shown();
        let settled = self.morph >= 1.0 && self.glide.is_none();
        let mut room = Room::new(f);
        // (the strip of charts, if any are open: the planes are laid out beside it)
        let strip = self.charts.begin(f, true, self.split, 16.0);
        // what lies over the picture comes first: a click on a button is the button's
        let (under, written, over) = if self.look.tags {
            self.overlay(f, &mut room, stage, self.view_size.x - strip)
        } else {
            let top = f.top_inset + 10.0;
            (top, (Vec2::new(0.0, top), Vec2::new(0.0, top)), None)
        };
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
            Some(Lit::Sentence) => Some(3),
            Some(Lit::Shape) if !self.show_area => Some(2),
            _ => None,
        };
        // (the most so far: the planes are laid out under it, and must not hop each
        // time a row of tags comes or goes)
        self.written = if self.look.tags { self.written.max(under) } else { under };
        if !self.fitted {
            // a narrow picture (a phone) gets the view made for one; a desktop's is the
            // view the scene opened with
            self.fitted = true;
            self.refit |= self.view_size.x < 560.0;
        }
        if std::mem::take(&mut self.refit) {
            self.wanted = Some(self.fitting_view());
        }
        let lay = Layout::now(f, self.split, self.written, strip);
        if lay.wpp.is_finite() && lay.wpp > 0.0 {
            self.wpp = lay.wpp;
        }

        let paper = if glance == Some(0) { 1.0 } else { self.look.paper_strength() };
        lay.inp.graph_paper(f, lay.wpp, paper, self.look.numbers);
        if lay.split {
            lay.out.graph_paper(f, lay.wpp, paper, self.look.numbers);
            // the edge between the two planes, and which is which
            let (lo, hi) = f.cam.flat_bounds();
            // (side by side, the edge runs down the middle of what the strip leaves)
            let mid = (lo.x + hi.x - lay.strip * lay.wpp) * 0.5;
            let edge = lay.out.at(lay.out.max).y + 5.0 * lay.wpp;
            let (from, to) = if lay.tall { (Vec2::new(lo.x, edge), Vec2::new(hi.x, edge)) } else { (Vec2::new(mid, lo.y), Vec2::new(mid, hi.y)) };
            f.line(from, to, 1.5, pal::FAINT);
            let view = f.view_size();
            let (before, after) = if lay.tall { (Vec2::new(14.0, under + 6.0), Vec2::new(14.0, (view.y + self.written) * 0.5 + 10.0)) } else { (Vec2::new(14.0, under + 6.0), Vec2::new((view.x - lay.strip) * 0.5 + 12.0, under + 6.0)) };
            f.caption_px(before, "before: the plane as it was", 12.0, pal::DIM, Align2::LEFT_TOP);
            f.caption_px(after, "after: where the map sends it", 12.0, pal::DIM, Align2::LEFT_TOP);
        }
        warped_grid(f, &lay.out, a, GRID, if glance == Some(1) { 1.0 } else { self.look.grid_strength() });

        // (the charts are the frame's while it is drawn, and the scene's again after)
        let mut charts = std::mem::take(&mut self.charts);
        let mut cx = Cx { lay, a, facts: Facts2::of(a.as_dmat2()), settled, v: self.v, w: self.second.then_some(self.w), wish: None, room: &mut room, asks: Vec::new(), glance: false, charts: &mut charts, chart_boxes: Vec::new(), feet: 0.0, names: self.look.names };
        // (the matrix first: it stands at the very foot, under what else is placed there)
        if self.look.matrix {
            let ink = |c: Color| c.mix(pal::WHITE, 0.2);
            let rows: Vec<Vec<(String, Color)>> = (0..2).map(|i| vec![(num(a.x_axis[i] as f64, 2), ink(FIRST)), (num(a.y_axis[i] as f64, 2), ink(SECOND))]).collect();
            let name = if self.shift.on { format!(r"$A - c\,{} =$", self.shift.tex()) } else { "$A =$".to_string() };
            cx.matrix(f, &name, &rows);
        }
        // (the route's buttons before the planes' handles: a click on a button is the button's)
        self.draw_steps(f, &mut cx, stage);
        // each layer that is on, and the one only being looked at (which gets no chart)
        for (k, on) in [(7, self.show_flow), (2, self.show_area), (3, self.show_stretch), (4, self.show_eigen), (5, self.show_undo)] {
            if !(on || glance == Some(k)) {
                continue;
            }
            cx.glance = !on;
            match k {
                7 => flow::draw(f, &mut cx),
                2 => self.draw_shape(f, &mut cx),
                3 => stretch::draw(&mut self.stretch, f, &mut cx),
                4 => eigen::draw(&mut self.eigen, f, &mut cx),
                _ => undo::draw(&mut self.undo, f, &mut cx),
            }
            cx.glance = false;
        }
        theorems::draw(&mut self.theorems, f, &mut cx);
        self.draw_shift(f, &mut cx);
        self.draw_columns(f, &mut cx);
        let repeat = self.show_repeat;
        self.show_repeat |= glance == Some(6);
        self.draw_inputs(f, &mut cx);
        self.show_repeat = repeat;
        self.draw_lit(f, &mut cx, lit);
        // the handle the keyboard moves: the last one taken hold of, ringed
        if let Some(id) = f.handles.held() {
            self.picked = [1, 2, 3, 4, 64, 65].contains(&id).then_some(id);
        }
        if let Some((after, at)) = self.picked_point() {
            let pane = if after { cx.lay.out } else { cx.lay.inp };
            if let Some(px) = on_screen(f, pane.at(at)).filter(|_| pane.sees(at)) {
                bench::ring(f, px, 12.5, pal::WHITE.a(0.75));
            }
        }
        if self.moves.on && !self.by_inputs {
            match moves::draw(&mut self.moves, f, &mut cx, self.m, self.snap) {
                Some(moves::Asked::Set(m)) => cx.wish = Some(m),
                Some(moves::Asked::Go(by)) => self.go_by(by),
                None => {}
            }
        }
        cx.write(f);
        // the numbers along the axes, last: not where a chart or the tags lie over the picture
        let mut taken = std::mem::take(&mut cx.chart_boxes);
        taken.push(written);
        let lay = cx.lay;
        self.draw_probe(f, &lay, a, &taken);
        if self.look.numbers {
            lay.inp.graph_numbers(f, lay.wpp, &taken);
            if lay.split {
                lay.out.graph_numbers(f, lay.wpp, &taken);
            }
        }
        if let Some(m) = cx.wish.take() {
            self.set(m);
        }
        // (noted once the pointer is let go, wherever it was held: on the picture, or
        // on a slider or a number in the panel)
        self.record(!f.ptr.down && !f.ctx.input(|i| i.pointer.any_down()));
        self.linked = self.state();
        let mut said: Vec<&str> = Vec::new();
        if !lay.split && self.look.names && self.look.grid_on {
            said.push("blue grid: the square grid, after the map");
        }
        if self.picked_point().is_some() {
            said.push("the arrow keys move the ringed handle");
        }
        if !said.is_empty() {
            bottom_caption(f, &said, 12.0);
        }
        charts.finish();
        self.charts = charts;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::maps::{apart, rows};

    fn random(rng: &mut Rng) -> Mat2 {
        Mat2::from_cols(Vec2::new(rng.normal(), rng.normal()), Vec2::new(rng.normal(), rng.normal())) * 1.3
    }

    /// The scene opens on the map its list calls the one it opens with: of no special
    /// kind (the gallery's own test holds it to that), with two eigenvector lines,
    /// stretching along one by 1.8 and shrinking along the other to 0.8; with the
    /// eigenvector layer off; and with its inputs clear of where the basis arrows land.
    /// And the bars of charts folded away are set as they should be.
    #[test]
    fn the_scene_opens_on_a_plain_map_with_two_eigenvector_lines() {
        let scene = LinearMap2::create();
        assert_eq!(gallery::name_of(scene.m.as_dmat2()), Some("the map this scene opens with"));
        assert!(scene.m == OPENING && scene.recorded == scene.kept() && !scene.show_eigen && !scene.shift.on);
        let facts = Facts2::of(OPENING.as_dmat2());
        let Eigen2::Two { l, v } = facts.eigen else { panic!("{:?}", facts.eigen) };
        let (hi, lo) = (l[0].max(l[1]), l[0].min(l[1]));
        assert!((hi - 1.8).abs() < 1e-6 && (lo - 0.8).abs() < 1e-6 && (facts.det - 1.44).abs() < 1e-6 && (facts.trace - 2.6).abs() < 1e-6, "{l:?}");
        assert!(v[0].perp_dot(v[1]).abs() > 0.5 && KINDS2.iter().all(|k| !facts.is(*k)));
        // (the inputs: no nearer than a quarter turn of a sixth to a column's direction)
        for x in [scene.v, scene.w] {
            for column in [OPENING.x_axis, OPENING.y_axis] {
                assert!(x.angle_to(column).abs() > 0.25 && (OPENING * x).angle_to(column).abs() > 0.2, "{x} {column}");
            }
        }
        for (key, title) in CHARTS {
            assert!(crate::typeset::inspect(title).error.is_none() && crate::headless::mathlint::lint("linmap2", title).is_empty(), "{key}: {title}");
        }
    }

    /// The probe: with the planes on top of each other, the point under the pointer
    /// and where the map sends it; side by side, the same for a pointer over the
    /// plane before the map, and for one over the plane after it the point that
    /// lands under it, unless the map squashes the plane; nothing where no plane is
    /// (a strip of charts). And what follows the pointer is written as it should be.
    #[test]
    fn the_probe_shows_a_point_and_where_it_lands() {
        let a = OPENING;
        let (lo, hi, view) = (Vec2::new(-6.0, -4.0), Vec2::new(6.0, 4.0), Vec2::new(900.0, 600.0));
        let one = Layout::of(lo, hi, view, false, 0.0, 0.0);
        let p = Vec2::new(-0.6, -1.33);
        assert_eq!(probed(&one, a, p), Some((p, a * p, true)));
        assert!(probed(&one, a, Vec2::new(9.0, 0.0)).is_none() && probed(&one, a, Vec2::NAN).is_none());
        // beside a strip: the pointer in the strip is on no plane; elsewhere the point
        // is the plane's own, the strip's shift taken off
        let strip = Layout::of(lo, hi, view, false, 0.0, 300.0);
        assert!(probed(&strip, a, Vec2::new(4.0, 0.0)).is_none());
        let (x, y, on) = probed(&strip, a, Vec2::new(-2.0, 0.0)).unwrap();
        assert!(x.length() < 1e-5 && y.length() < 1e-5 && on);
        // side by side
        let two = Layout::of(lo, hi, view, true, 0.0, 0.0);
        let world = two.inp.at(p).truncate();
        let (x, y, on) = probed(&two, a, world).unwrap();
        assert!((x - p).length() < 1e-5 && (y - a * p).length() < 1e-5 && on);
        let landed = Vec2::new(1.1, -0.7);
        let (x, y, on) = probed(&two, a, two.out.at(landed).truncate()).unwrap();
        assert!((a * x - landed).length() < 1e-4 && (y - landed).length() < 1e-5 && !on);
        let flat = Mat2::from_cols(Vec2::new(1.0, 2.0), Vec2::new(2.0, 4.0));
        assert!(probed(&two, flat, two.out.at(landed).truncate()).is_none() && probed(&two, flat, world).is_some());
        // what is written beside the pointer, and beside what the pointer rests on
        let lint = |text: &str| assert!(crate::typeset::inspect(text).error.is_none() && crate::headless::mathlint::lint("linmap2", text).is_empty(), "{text}");
        lint(&format!(r"${} \to {}$", tuple(&[p.x, p.y], 2), tuple(&[(a * p).x, (a * p).y], 2)));
        lint(&format!("${}$", num(-0.3, 2)));
        for kind in KINDS2 {
            lint(&format!("the nearest: {}", words::name(kind)));
        }
        for name in ["$A =$".to_string(), format!(r"$A - c\,{} =$", shift::State { of: shift::Of::Pair, ..Default::default() }.tex()), format!(r"$A - c\,{} =$", shift::State::default().tex())] {
            lint(&name);
        }
    }

    /// The arrow keys move the handle last taken hold of, and no other, a step on to
    /// a round number: a basis arrow's landing place (with whatever is being kept,
    /// kept), an input (the map staying as it is), an arrow of an outer product (the
    /// matrix at $c = 0$ staying as it is). With nothing picked, or the picked handle
    /// not on the picture, nothing moves.
    #[test]
    fn the_arrow_keys_move_the_handle_last_taken_hold_of() {
        let near = |a: Vec2, b: Vec2| (a - b).length() < 1e-5;
        let mut scene = LinearMap2::create();
        scene.nudge(Vec2::X, 0.1);
        assert!(scene.m == OPENING && scene.picked_point().is_none());
        scene.picked = Some(1);
        scene.nudge(Vec2::X, 0.1);
        scene.nudge(Vec2::new(0.0, -1.0), 0.01);
        assert!(near(scene.m.x_axis, Vec2::new(1.3, 0.29)) && scene.m.y_axis == OPENING.y_axis, "{}", scene.m);
        scene.nudge(Vec2::new(-1.0, 1.0), 0.1);
        assert!(near(scene.m.x_axis, Vec2::new(1.2, 0.3)), "{}", scene.m);
        // the area kept: the second arrow's tip goes as near as that allows
        scene.lock = Lock::Area;
        scene.picked = Some(2);
        let det = scene.m.determinant();
        scene.nudge(Vec2::Y, 0.1);
        assert!((scene.m.determinant() - det).abs() < 1e-4 && scene.m.y_axis != OPENING.y_axis && scene.m.x_axis == Vec2::new(1.2, 0.3));
        scene.lock = Lock::Free;
        // an input: the map stays
        let m = scene.m;
        scene.picked = Some(3);
        scene.nudge(Vec2::Y, 0.1);
        scene.nudge(Vec2::X, 0.1);
        assert!(near(scene.v, Vec2::new(-0.4, 1.6)) && scene.m == m);
        // an arrow of an outer product: the matrix at c = 0 stays
        scene.picked = Some(64);
        scene.nudge(Vec2::X, 0.1);
        assert!(scene.m == m && scene.picked_point().is_none());
        scene.shift = shift::State { on: true, of: shift::Of::Pair, ..scene.shift };
        assert!(scene.retake(shift::State { c: 0.5, ..scene.shift }));
        let base = scene.m + scene.special() * scene.shift.c;
        scene.nudge(Vec2::X, 0.1);
        assert!(near(scene.shift.p.truncate(), Vec2::new(0.9, 0.6)) && (scene.m + scene.special() * scene.shift.c - base).to_cols_array().iter().all(|d| d.abs() < 1e-5));
        scene.picked = Some(65);
        scene.nudge(Vec2::new(0.0, -1.0), 0.1);
        assert!(near(scene.shift.q.truncate(), Vec2::new(0.28, 0.9)) && (scene.m + scene.special() * scene.shift.c - base).to_cols_array().iter().all(|d| d.abs() < 1e-5));
    }

    /// A link leads back to the state it was made in. The scene as it opens needs
    /// none; any other state, written into a link and taken up by a scene just
    /// opened, is that state again (to the four decimals a link carries, and so
    /// exactly, once taken up); a link written by hand is read the same way; and one
    /// that cannot be read changes nothing but what a link always resets.
    #[test]
    fn a_link_leads_back_to_the_state_it_was_made_in() {
        let mut scene = LinearMap2::create();
        assert!(scene.link().is_none() && scene.state() == scene.opened);
        let routes: Vec<Route> = steps::routes().collect();
        let theorems: Vec<theorems::Which> = theorems::GROUPS.iter().flat_map(|g| g.1.iter()).map(|t| t.which).collect();
        let ofs = [shift::Of::Special, shift::Of::Square, shift::Of::Pair];
        let mut rng = Rng::new(77);
        for round in 0..200 {
            let mut scene = LinearMap2::create();
            scene.m = random(&mut rng);
            scene.v = Vec2::new(rng.normal(), rng.normal());
            scene.w = Vec2::new(rng.normal(), rng.normal());
            (scene.show_stretch, scene.show_eigen, scene.second, scene.look.probe, scene.look.paper_on) = (round % 2 == 0, round % 3 == 0, round % 5 == 0, round % 7 != 0, round % 4 != 0);
            scene.route = routes[round % routes.len()];
            scene.theorems.which = (round % 3 == 1).then(|| theorems[round % theorems.len()]);
            if round % 2 == 1 {
                scene.shift = shift::State { on: true, of: ofs[round % 3], b: round % shift::SPECIAL2.len(), c: rng.range(-3.0, 3.0), ..scene.shift };
                scene.shift.p = Vec3::new(rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), 0.0);
                scene.shift.q = Vec3::new(rng.range(-1.5, 1.5), rng.range(-1.5, 1.5), 0.0);
            }
            let link = scene.state();
            assert!(link.chars().all(|c| c.is_ascii_alphanumeric() || "-.,=&".contains(c)), "{link}");
            // (taken up once: the state to four decimals; and that state is a fixed point)
            let mut other = LinearMap2::create();
            other.open_link(&link);
            let again = other.state();
            assert_eq!(again, link);
            assert!((other.m - scene.m).to_cols_array().iter().all(|d| d.abs() < 6e-5) && (other.v - scene.v).length() < 1e-4);
            assert!(other.route == scene.route && other.theorems.which == scene.theorems.which && other.shift.on == scene.shift.on);
            assert!(!scene.shift.on || (other.shift.of == scene.shift.of && (other.shift.c - scene.shift.c).abs() < 6e-5));
            assert!(other.link().as_deref() == Some(link.as_str()) && other.done.is_empty() && other.morph == 1.0 && !other.playing);
            // back to the scene as it opens: nothing in the address but its name
            other.open_link(&LinearMap2::create().opened.clone());
            assert!(other.link().is_none(), "{:?}", other.link());
        }
        // one written by hand
        let mut scene = LinearMap2::create();
        scene.open_link("m=2,0,0,0.5&on=gax&sub=s1&c=0.5&by=qr&thm=gershgorin");
        assert!(scene.m == Mat2::from_cols(Vec2::new(2.0, 0.0), Vec2::new(0.0, 0.5)) && scene.split && scene.show_area && scene.look.grid_on && !scene.look.paper_on && !scene.show_v);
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
        let mut scene = LinearMap2::create();
        scene.record(true);
        assert!(scene.done.is_empty());
        let opened = scene.kept();
        scene.shift = shift::State { on: true, of: shift::Of::Pair, ..scene.shift };
        scene.record(true);
        assert!(scene.retake(shift::State { c: 0.7, ..scene.shift }));
        scene.record(true);
        let slid = scene.kept();
        scene.drag_arrow(0, Vec2::new(1.3, -0.4));
        scene.record(true);
        let dragged = scene.kept();
        assert!(scene.done.len() == 3 && dragged.0 != slid.0 && dragged.1.p != slid.1.p && slid.1.c == 0.7);
        scene.shift.send(0.0);
        scene.record(true);
        assert_eq!(scene.done.len(), 3);
        scene.shift.to = None;
        let settle = |scene: &mut LinearMap2| {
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
        let m = rows(1.5, -0.5, 0.5, 1.2);
        let op = |name: &str| OPERATIONS.iter().find(|o| o.0.starts_with(name)).unwrap_or_else(|| panic!("no operation {name}")).1;
        let id = DMat2::IDENTITY;
        assert!(apart(op("its inverse")(m).unwrap() * m, id) < 1e-12 && op("its inverse")(rows(1.0, 2.0, 2.0, 4.0)).is_none());
        assert!(apart(op("its transpose")(m).unwrap(), rows(1.5, 0.5, -0.5, 1.2)) < 1e-12 && apart(op("its square")(m).unwrap(), m * m) < 1e-12);
        assert!(Kind2::Symmetric.is(op("its symmetric part")(m).unwrap()) && Kind2::Skew.is(op("its skew-symmetric part")(m).unwrap()));
        assert!(apart(op("its symmetric part")(m).unwrap() + op("its skew-symmetric part")(m).unwrap(), m) < 1e-12);
        assert!(Kind2::Areas.is(op("scaled to keep areas")(m).unwrap()) && op("scaled to keep areas")(DMat2::ZERO).is_none());
        assert!(apart(op("its columns swapped")(m).unwrap(), rows(-0.5, 1.5, 1.2, 0.5)) < 1e-12 && apart(op("its rows swapped")(m).unwrap(), rows(0.5, 1.2, 1.5, -0.5)) < 1e-12);
        assert!(apart(op("$A^\\top A$")(m).unwrap(), m.transpose() * m) < 1e-12 && apart(op("$AA^\\top$")(m).unwrap(), m * m.transpose()) < 1e-12);
        assert!(apart(op("its exponential")(maps::J * 0.5).unwrap(), maps::turn(0.5)) < 1e-10);
        for (name, _) in OPERATIONS {
            assert!(crate::typeset::inspect(name).error.is_none() && crate::headless::mathlint::lint("linmap2", name).is_empty(), "{name}");
        }
    }

    /// Whatever is being kept is kept, wherever a column is dragged; and the column
    /// dragged goes where it is dragged, or as near as what is kept allows.
    #[test]
    fn a_lock_keeps_what_it_says() {
        let mut rng = Rng::new(31);
        for _ in 0..300 {
            // (a map that has what is to be kept, as choosing the lock makes it)
            let free = random(&mut rng);
            let p = Vec2::new(rng.normal(), rng.normal()) * 1.5;
            for j in 0..2 {
                let other = |m: Mat2| if j == 0 { m.y_axis } else { m.x_axis };
                let dragged = |m: Mat2| if j == 0 { m.x_axis } else { m.y_axis };
                // free: only the dragged column moves, and to where it is dragged
                let m = locked(Lock::Free, free, j, p);
                assert!(dragged(m) == p && other(m) == other(free));
                // the area: the determinant stays, the other column too, and the tip is
                // the nearest point to the pointer that keeps it
                let m = locked(Lock::Area, free, j, p);
                assert!((m.determinant() - free.determinant()).abs() < 1e-4 && other(m) == other(free), "{free} {p}");
                assert!((dragged(m) - p).dot(other(free)).abs() < 1e-4 * other(free).length().max(1.0));
                // a right angle: the columns are at right angles, the other keeps its
                // length, and the plane is not turned over
                let m = locked(Lock::RightAngle, free, j, p);
                assert!(m.x_axis.dot(m.y_axis).abs() < 1e-4 && dragged(m) == p && (other(m).length() - other(free).length()).abs() < 1e-4);
                assert!(m.determinant() * free.determinant() >= 0.0);
                // shapes: the map keeps angles
                let m = locked(Lock::Shape, free, j, p);
                assert!(dragged(m) == p && Kind2::Angles.off(m.as_dmat2()) < 1e-5 && m.determinant() * free.determinant() >= 0.0, "{m}");
                // lengths: a rotation or a reflection, the dragged column towards the pointer
                let m = locked(Lock::Lengths, free, j, p);
                assert!(Kind2::Lengths.off(m.as_dmat2()) < 1e-5 && dragged(m).perp_dot(p).abs() < 1e-4 && dragged(m).dot(p) > 0.0);
                assert!(m.determinant() * free.determinant() >= 0.0);
                // symmetry: the matrix is symmetric, and the diagonal entry of the other column stays
                let m = locked(Lock::Symmetric, free, j, p);
                assert!(dragged(m) == p && m.x_axis.y == m.y_axis.x);
            }
        }
        // a column dragged onto 0 leaves the numbers finite under every lock
        for lock in LOCKS {
            for j in 0..2 {
                assert!(locked(lock, Mat2::from_cols(Vec2::new(1.5, 0.5), Vec2::new(-0.5, 1.2)), j, Vec2::ZERO).is_finite(), "{lock:?}");
                assert!(locked(lock, Mat2::ZERO, j, Vec2::new(0.3, 0.2)).is_finite(), "{lock:?}");
            }
        }
    }

    /// A tip dragged close to a special place goes to it, and the map is then of that
    /// kind exactly; a tip dragged nowhere near one stays where it is dragged.
    #[test]
    fn a_tip_dragged_close_to_a_special_place_lands_on_it() {
        let reach = 0.06;
        let column = |m: Mat2, j: usize, p: Vec2| {
            let with = move |p: Vec2| if j == 0 { Mat2::from_cols(p, m.y_axis) } else { Mat2::from_cols(m.x_axis, p) };
            let q = magnet(&with, &|n: DMat2| n.col(j).as_vec2(), p, reach, reach);
            (q, with(q).as_dmat2())
        };
        let id = Mat2::IDENTITY;
        // the second column dragged nearly back to (0, 1): the identity
        let (q, m) = column(id, 1, Vec2::new(0.02, 1.03));
        assert!(q == Vec2::Y && Kind2::Identity.is(m), "{q}");
        // nearly to (0.7, 1): onto the line y = 1, where the map is a shear and keeps areas
        let (q, m) = column(id, 1, Vec2::new(0.7, 1.04));
        assert!((q - Vec2::new(0.7, 1.0)).length() < 1e-5 && Kind2::Shear.is(m) && Kind2::Areas.is(m), "{q}");
        // the first column of a symmetric map dragged a little: back to symmetric, the
        // tip moving only as far as it must (straight up or down)
        let sym = Mat2::from_cols(Vec2::new(1.5, 0.5), Vec2::new(0.5, 0.8));
        let (q, m) = column(sym, 0, Vec2::new(1.31, 0.53));
        assert!((q - Vec2::new(1.31, 0.5)).length() < 1e-5 && Kind2::Symmetric.is(m), "{q}");
        // a place that serves two kinds at once: symmetric and keeping areas
        let (q, m) = column(Mat2::from_cols(Vec2::new(1.5, 0.5), Vec2::new(0.5, 0.84)), 1, Vec2::new(0.51, 0.82));
        assert!(Kind2::Symmetric.is(m) && Kind2::Areas.is(m) && (q - Vec2::new(0.5, 2.5 / 3.0)).length() < 1e-4, "{q}");
        // the second column of a quarter turn's first: to the quarter turn
        let (q, m) = column(Mat2::from_cols(Vec2::Y, Vec2::new(0.3, 0.3)), 1, Vec2::new(-0.97, 0.03));
        assert!((q - Vec2::NEG_X).length() < 1e-5 && Kind2::Rotation.is(m), "{q}");
        // nowhere near anything special: left alone; and never further than the reach
        let mut rng = Rng::new(35);
        let (mut moved, mut left) = (0, 0);
        for _ in 0..300 {
            let m = random(&mut rng);
            let (j, p) = (rng.below(2), Vec2::new(rng.normal(), rng.normal()) * 1.5);
            let (q, after) = column(m, j, p);
            assert!((q - p).length() <= reach + 1e-6);
            let before = if j == 0 { Mat2::from_cols(p, m.y_axis) } else { Mat2::from_cols(m.x_axis, p) }.as_dmat2();
            if q == p {
                left += 1;
            } else {
                moved += 1;
                // it is now of a kind it was not of
                assert!(KINDS2.iter().any(|k| k.is(after) && !k.is(before)), "{m} column {j} to {p}: moved to {q} for nothing");
            }
        }
        assert!(moved > 20 && left > 20, "{moved} moved, {left} left");
        // no reach, no pull
        let with = |p: Vec2| Mat2::from_cols(Vec2::X, p);
        assert_eq!(magnet(&with, &|n: DMat2| n.col(1).as_vec2(), Vec2::new(0.02, 1.03), 0.0, 0.0), Vec2::new(0.02, 1.03));
    }

    /// Every route ends at the map, starts at the plane as it was, and is made of
    /// what its name says.
    #[test]
    fn every_route_leads_from_the_plane_as_it_was_to_the_map() {
        let mut rng = Rng::new(32);
        let mut turned_over = 0;
        for _ in 0..200 {
            let m = random(&mut rng);
            turned_over += (m.determinant() < 0.0) as usize;
            // (the routes every map has, with one bound on their steps; the rest, each
            // with a bound of its own, are held in `steps`)
            for route in [Route::Straight, Route::StretchTurn, Route::TurnStretchTurn] {
                assert_eq!(on_the_way(route, m, 1.0).0, m);
                assert!((on_the_way(route, m, 0.0).0 - Mat2::IDENTITY).to_cols_array().iter().all(|e| e.abs() < 1e-6));
                // no jump on the way: neighbouring moments are neighbouring matrices
                let steps = 400;
                for i in 0..steps {
                    let (p, q) = (on_the_way(route, m, i as f32 / steps as f32).0, on_the_way(route, m, (i + 1) as f32 / steps as f32).0);
                    assert!(p.is_finite() && apart(p.as_dmat2(), q.as_dmat2()) < 0.06 * (1.0 + maps::size(m.as_dmat2())), "{route:?} {m} at {i}");
                }
            }
            // stretch, then turn: the first half is symmetric (no turning), and the
            // second keeps the lengths the first half ended with
            let half = on_the_way(Route::StretchTurn, m, 0.5).0.as_dmat2();
            let f = Facts2::of(m.as_dmat2());
            assert!(Kind2::Symmetric.off(on_the_way(Route::StretchTurn, m, 0.3).0.as_dmat2()) < 1e-5 && apart(half, f.polar().1) < 1e-5);
            if f.flip > 0.0 {
                let later = Facts2::of(on_the_way(Route::StretchTurn, m, 0.8).0.as_dmat2());
                assert!((later.sigma[0] - f.sigma[0]).abs() < 1e-5 && (later.sigma[1] - f.sigma[1]).abs() < 1e-5);
            }
            // turn, stretch, turn: a rotation first, then a diagonal stretch of it
            let first = on_the_way(Route::TurnStretchTurn, m, 0.2).0.as_dmat2();
            assert!(Kind2::Rotation.off(first) < 1e-5, "{first}");
            let third = on_the_way(Route::TurnStretchTurn, m, 2.0 / 3.0).0.as_dmat2();
            let turned_back = third * on_the_way(Route::TurnStretchTurn, m, 1.0 / 3.0).0.as_dmat2().transpose();
            assert!(Kind2::Diagonal.off(turned_back) < 1e-5, "{turned_back}");
        }
        assert!(turned_over > 50);
    }

    /// Setting the map by where two inputs land: the inputs land where they were put,
    /// and an input moved keeps both landing places.
    #[test]
    fn two_inputs_and_where_they_land_settle_the_map() {
        let mut rng = Rng::new(33);
        let mut scene = LinearMap2::create();
        // (with nothing drawing the tips aside: that is the next test's business)
        (scene.by_inputs, scene.second, scene.snap) = (true, true, false);
        let mut moved = 0;
        for _ in 0..400 {
            let (k, p) = ((rng.f32() < 0.5) as usize, Vec2::new(rng.normal(), rng.normal()) * 1.5);
            let before = (scene.m, scene.v, scene.w);
            if rng.f32() < 0.5 {
                // a landing place is dragged: that input now lands there, the other where it did
                scene.drag_landing(k, p);
                let (mine, other) = if k == 0 { (scene.v, scene.w) } else { (scene.w, scene.v) };
                assert!((scene.m * mine - p).length() < 2e-3 * (1.0 + p.length()) && (scene.m * other - before.0 * other).length() < 2e-3, "{:?}", scene.m);
            } else {
                // an input is dragged: both landing places stay (or the move is refused)
                scene.drag_input(k, p);
                let was = [before.0 * before.1, before.0 * before.2];
                if (scene.v, scene.w) != (before.1, before.2) {
                    moved += 1;
                    assert!((scene.m * scene.v - was[0]).length() < 5e-3 * (1.0 + was[0].length()) && (scene.m * scene.w - was[1]).length() < 5e-3 * (1.0 + was[1].length()));
                } else {
                    assert_eq!(scene.m, before.0);
                }
            }
            assert!(scene.m.is_finite() && scene.m.to_cols_array().iter().all(|e| e.abs() <= ENTRY_MAX));
        }
        assert!(moved > 100, "{moved}");
        // an input dragged onto the other's line is refused: no map would do
        let mut scene = LinearMap2::create();
        let before = (scene.m, scene.v);
        scene.drag_input(0, scene.w * 0.7);
        assert_eq!((scene.m, scene.v), before);
    }

    /// However the slider is moved (to another `c`, an arrow of an outer product
    /// dragged, both sent somewhere by a button), the matrix at `c = 0` stays what it
    /// was, and the panel's numbers are those of the matrices. What the bench cannot
    /// hold is refused whole.
    #[test]
    fn the_matrix_at_c_0_stays_while_the_slider_and_the_arrows_move() {
        let mut rng = Rng::new(31);
        let ofs = [shift::Of::Special, shift::Of::Square, shift::Of::Pair];
        for round in 0..300 {
            let mut scene = LinearMap2::create();
            scene.m = random(&mut rng);
            scene.shift = shift::State { on: true, of: ofs[round % 3], b: round % shift::SPECIAL2.len(), ..scene.shift };
            let base = scene.m.as_dmat2();
            let held = |scene: &LinearMap2| apart((scene.m + scene.special() * scene.shift.c).as_dmat2(), base) < 2e-4;
            assert!(scene.retake(shift::State { c: rng.range(-4.0, 4.0), ..scene.shift }) && held(&scene));
            let before = scene.shift;
            scene.drag_arrow(round % 2, Vec2::new(rng.normal(), rng.normal()) * 1.5);
            assert!(held(&scene) && scene.shift.c == before.c && (scene.shift.p != before.p || scene.shift.q != before.q));
            assert!(scene.shift.p.z == 0.0 && scene.shift.q.z == 0.0 && scene.shift.p.length() <= shift::ARROW_MAX + 1e-5);
            scene.shift.send(rng.range(-4.0, 4.0));
            scene.shift.send_arrows(Vec3::new(rng.normal(), rng.normal(), 0.0), Vec3::new(rng.normal(), rng.normal(), 0.0));
            let mut frames = 0;
            while scene.shift.moving() {
                scene.advance(1.0 / 60.0);
                assert!(held(&scene), "{round} {frames}");
                frames += 1;
                assert!(frames < 100);
            }
            if scene.shift.of != shift::Of::Special {
                // the panel's numbers: the determinant's line passes through the
                // bench's own, the trace is its own, and the arrows' product is theirs
                let (o, c) = (scene.outer_numbers(), scene.shift.c as f64);
                let m = scene.m.as_dmat2();
                assert!((o.det[0] + c * (o.det[1] - o.det[0]) - m.determinant()).abs() < 1e-3 * (1.0 + m.determinant().abs()), "{round}");
                assert!((o.trace - (m.x_axis.x + m.y_axis.y)).abs() < 1e-9 && (o.dot - scene.shift.reads().dot(scene.shift.p) as f64).abs() < 1e-9);
                assert!((o.trace - (base.x_axis.x + base.y_axis.y - c * o.dot)).abs() < 1e-3);
                assert_eq!(o.reads_v.is_some(), scene.v_shown());
                assert!(apart(scene.special().as_dmat2(), DMat2::from_cols(scene.shift.p.truncate().as_dvec2() * scene.shift.reads().x as f64, scene.shift.p.truncate().as_dvec2() * scene.shift.reads().y as f64)) < 1e-5);
            }
        }
        // p dragged close to an eigenvector line of A goes onto it, and the panel says so
        let mut scene = LinearMap2::create();
        scene.m = Mat2::from_cols(Vec2::new(2.0, 1.0), Vec2::new(1.0, 2.0));
        scene.shift = shift::State { on: true, of: shift::Of::Square, ..scene.shift };
        assert!(scene.retake(shift::State { c: 0.7, ..scene.shift }));
        let before = (scene.m + scene.special() * 0.7).as_dmat2();
        assert!(apart(before, rows(2.0, 1.0, 1.0, 2.0)) < 1e-6);
        scene.drag_arrow(0, Vec2::new(0.72, 0.69));
        let unit = Vec2::splat(0.5f32.sqrt());
        assert!(scene.shift.p.truncate().distance(unit) < 1e-5, "{}", scene.shift.p);
        let o = scene.outer_numbers();
        assert!(o.symmetric && o.along.is_some_and(|l| (l - 3.0).abs() < 1e-4), "{o:?}");
        assert!(apart((scene.m + scene.special() * 0.7).as_dmat2(), before) < 1e-5);
        // (that eigenvalue is down by c |p|², the other where it was)
        let eigen = &o.eigen[1];
        assert!((eigen[0].0 - 2.3).abs() < 1e-4 && (eigen[1].0 - 1.0).abs() < 1e-4, "{eigen:?}");
        // a matrix the bench cannot hold: nothing changes
        scene.m = Mat2::from_cols(Vec2::new(99.0, 0.0), Vec2::new(0.0, 1.0));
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
        assert!(apart((scene.m + scene.special() * scene.shift.c).as_dmat2(), before.0.as_dmat2()) < 1e-4);
    }

    /// The shapes have the areas the panel gives them, and the letter's boxes are the letter.
    #[test]
    fn the_shapes_have_their_areas() {
        let mut scene = LinearMap2::create();
        let areas = SHAPES.map(|shape| {
            scene.shape = shape;
            scene.area()
        });
        assert_eq!(areas[0], Some(1.0));
        assert!((areas[1].unwrap() - PI).abs() < 1e-6 && (areas[3].unwrap() - 0.9).abs() < 1e-6 && areas[4].is_none());
        let boxes: f32 = LETTER_BOXES.iter().map(|(lo, hi)| (hi.x - lo.x) * (hi.y - lo.y)).sum();
        assert!((areas[2].unwrap() - boxes).abs() < 1e-6 && (polygon_area(&LETTER) - boxes).abs() < 1e-6);
        // the circle drawn is near enough a circle: its polygon has the area of the disc to a part in a thousand
        scene.shape = Shape::Circle;
        assert!((polygon_area(&scene.outline()) - PI).abs() < 3e-3);
        // every matrix a random roll gives is one the scene can hold, and no two rolls are the same
        let (a, b) = (scene.roll(), scene.roll());
        assert!(a != b && a.is_finite() && rows(a.x_axis.x as f64, 0.0, 0.0, 0.0).is_finite());
    }

    /// A tag clicked takes the matrix to the nearest map of that kind, and it is then of the kind.
    #[test]
    fn going_to_a_kind_arrives_at_it() {
        let mut rng = Rng::new(34);
        for _ in 0..40 {
            for kind in KINDS2 {
                let mut scene = LinearMap2::create();
                scene.m = random(&mut rng);
                let to = kind.nearest(scene.m.as_dmat2()).as_mat2();
                scene.go_to(to);
                for _ in 0..200 {
                    scene.advance(1.0 / 60.0);
                }
                assert!(scene.glide.is_none() && scene.m == to && !scene.animated());
                // (in single precision now: still of the kind, to the tolerance of the tags;
                // but for the kinds that leave out a point, when that point is the nearest)
                let lone = matches!(kind, Kind2::Shear | Kind2::Defective | Kind2::Angles) && !kind.is(kind.nearest(scene.m.as_dmat2()));
                assert!(kind.is(scene.m.as_dmat2()) || lone, "{kind:?}: {}", scene.m);
            }
        }
    }
}
