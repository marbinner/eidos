//! What the statistics scenes draw with: charts that stay put on the screen, buttons on
//! the picture, marks that can be dragged along a chart, and numbers that glide.
//!
//! Everything here is in logical pixels from the top-left corner of the picture, y
//! downwards (see `kit.rs`, "screen space"), so a scene lays its charts out for the
//! window it is given: beside each other on a desktop, one under another on a phone.
//!
//! A chart is a [`Plot`]: a rectangle of the screen and the ranges of x and y shown in
//! it. It draws its own backing, axes and ticks, and curves, bars, shaded areas, dots
//! and lines given in the data's own units, kept inside its rectangle. Lines are drawn
//! in batches by kind ([`AXES`], [`CURVES`], ...; see [`apart`]): `eidos motion` follows
//! a batch's points by their places in it, so anything whose number of points changes
//! from frame to frame (a histogram that fills, a path that grows) goes in a kind of
//! its own, [`OWN`] and above.

// (a kit: a scene uses the parts it needs)
#![allow(dead_code)]

use crate::scenes::prelude::*;

/// A rectangle of the screen: its top-left and bottom-right corners.
pub type Rect = (Vec2, Vec2);

pub fn within(p: Vec2, (min, max): Rect, margin: f32) -> bool {
    p.x >= min.x - margin && p.x <= max.x + margin && p.y >= min.y - margin && p.y <= max.y + margin
}

/// Where the pointer is, in logical pixels of the picture.
pub fn pointer(f: &Frame) -> Option<Vec2> {
    f.ptr.pos.map(|p| p / f.px)
}

// ----- lines by kind -------------------------------------------------------------------

/// Axes, ticks and frames: the same number of points in every frame.
pub const AXES: u8 = 0;
/// Curves sampled at a fixed number of points. (A curve that crosses its chart's edge
/// is cut there, which adds points and breaks: one that moves across an edge from
/// frame to frame belongs in a kind of its own, `OWN` and up, like anything else whose
/// number of points changes. And a kind that is drawn in some frames and not in others
/// moves every later batch up a place: draw it in every frame, empty if need be.)
pub const CURVES: u8 = 1;
/// Marks that come and go singly (a threshold, a mean).
pub const MARKS: u8 = 2;
/// The outlines of buttons.
pub const BUTTONS: u8 = 3;
/// The first kind a scene may use for something of its own whose number of points
/// changes (`OWN`, `OWN + 1`, ... up to 31).
pub const OWN: u8 = 8;

/// The batch of lines, on top of everything, for one kind of line alone. (The fading
/// is for trails: in a line batch it only tells one batch from another.)
pub fn apart<'b>(f: &'b mut Frame<'_>, kind: u8, dashed: bool) -> &'b mut crate::gfx::draw::LineBatch {
    let fade_power = 60.0 + kind.min(31) as f32;
    let style = if dashed {
        LineStyle { dash: 7.0, duty: 0.55, depth_bias: 0.0, fade_power, ..Default::default() }
    } else {
        LineStyle { depth_bias: 0.0, fade_power, ..Default::default() }
    };
    f.dl.lines_with(LineKind::Overlay, style)
}

/// A line in screen space, in the batch of its kind.
pub fn line_of(f: &mut Frame, kind: u8, a: Vec2, b: Vec2, width: f32, color: Color) {
    if !(a.is_finite() && b.is_finite()) {
        return;
    }
    let (a, b) = (f.hud(a), f.hud(b));
    apart(f, kind, false).segment(a, b, width, color);
}

/// The same, dashed.
pub fn dashed_of(f: &mut Frame, kind: u8, a: Vec2, b: Vec2, width: f32, color: Color) {
    if !(a.is_finite() && b.is_finite()) {
        return;
    }
    let (a, b) = (f.hud(a), f.hud(b));
    apart(f, kind, true).segment(a, b, width, color);
}

/// A polyline in screen space, in the batch of its kind; a point that is not a number
/// breaks it.
pub fn path_of(f: &mut Frame, kind: u8, pts: &[Vec2], width: f32, color: Color) {
    for piece in pts.split(|p| !p.is_finite()).filter(|piece| piece.len() >= 2) {
        let points: Vec<Vec3> = piece.iter().map(|p| f.hud(*p)).collect();
        apart(f, kind, false).polyline(points, width, color);
    }
}

/// A translucent rectangle in screen space, over a panel's backing.
pub fn fill(f: &mut Frame, (min, max): Rect, color: Color) {
    if !(min.is_finite() && max.is_finite()) {
        return;
    }
    let c = [min, Vec2::new(max.x, min.y), max, Vec2::new(min.x, max.y)].map(|p| f.hud_at(1, p));
    f.dl.tris_alpha.quad(c[0], c[1], c[2], c[3], color);
}

/// A dot in screen space, on top of everything.
pub fn disc(f: &mut Frame, at: Vec2, size: f32, color: Color) {
    if at.is_finite() {
        let p = f.hud(at);
        f.dl.points_with(PointKind::Overlay, PointStyle { outline_px: 0.0, ..Default::default() }).push(p, size, color);
    }
}

// ----- charts --------------------------------------------------------------------------

/// Round values along an axis from `lo` to `hi` drawn over `pixels`: about one every
/// sixty pixels.
#[derive(Clone, Copy, Debug)]
pub struct Ticks {
    pub step: f64,
    first: i64,
    last: i64,
}

impl Ticks {
    pub fn of(lo: f64, hi: f64, pixels: f32) -> Ticks {
        let span = hi - lo;
        if !span.is_finite() || span <= 0.0 || pixels.is_nan() || pixels <= 0.0 {
            return Ticks { step: 1.0, first: 0, last: -1 };
        }
        let step = round_step(span / (pixels as f64 / 60.0).max(1.0));
        let first = (lo / step - 1e-9).ceil() as i64;
        let last = ((hi / step + 1e-9).floor() as i64).min(first + 60);
        Ticks { step, first, last }
    }

    pub fn values(&self) -> impl Iterator<Item = f64> + '_ {
        (self.first..=self.last).map(|k| k as f64 * self.step)
    }

    /// A tick's value written with just the digits its spacing needs.
    pub fn name(&self, v: f64) -> String {
        let decimals = (-(self.step * (1.0 + 1e-9)).log10().floor()).max(0.0).min(6.0) as usize;
        num(v, decimals)
    }

    /// The ticks a given `step` apart from `lo` to `hi` (at most 61 of them; none for a
    /// range or step that is not a positive number): what an axis that keeps its
    /// spacing ([`Axis`]) draws.
    ///
    /// ```ignore
    /// let t = Ticks::stepped(0.0, 60.0, 10.0);
    /// for v in t.values() { f.text_px(Vec2::new(p.px_x(v), y), t.label(v), 11.0, pal::DIM, Align2::CENTER_TOP); }
    /// ```
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn stepped(lo: f64, hi: f64, step: f64) -> Ticks {
        if !(lo.is_finite() && hi.is_finite() && hi >= lo && step.is_finite() && step > 0.0) {
            return Ticks { step: 1.0, first: 0, last: -1 };
        }
        let first = (lo / step - 1e-9).ceil() as i64;
        let last = ((hi / step + 1e-9).floor() as i64).min(first + 60);
        Ticks { step, first, last }
    }

    /// A tick's value as the newer axes write it: the digits its spacing needs, as
    /// [`Ticks::name`] has them (`0.5`, `1.0`, `25`), but with the thousands set apart
    /// (`1 500`), and as a power of ten in a formula, dollars and all, where the
    /// spacing is under a ten-thousandth or the value a million or more
    /// (`$6 \times 10^{-5}$`); `0` for the tick at zero.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn label(&self, v: f64) -> String {
        if !v.is_finite() {
            return "?".to_string();
        }
        if v.abs() < self.step * 1e-6 {
            return "0".to_string();
        }
        // (the digits from the leading one down to the step's)
        let (lead, last) = ((v.abs() * (1.0 + 1e-9)).log10().floor(), (self.step * (1.0 + 1e-9)).log10().floor());
        in_dollars(num_sig(v, (lead - last + 1.0).clamp(1.0, 17.0) as usize))
    }
}

/// A number's markup between dollars if it is a formula (a power of ten), else as it is.
fn in_dollars(text: String) -> String {
    if text.contains('\\') || text.contains('^') {
        format!("${text}$")
    } else {
        text
    }
}

/// The round number (1, 2 or 5 times a power of ten) at or above `x`. (Worked out in
/// f64: a step that went through f32 is a hair off, and 1 / 0.2 then counts 4 ticks.)
pub fn round_step(x: f64) -> f64 {
    let x = x.max(1e-300);
    let power = 10f64.powf(x.log10().floor());
    let lead = x / power;
    let round = if lead <= 1.0 + 1e-9 {
        1.0
    } else if lead <= 2.0 + 1e-9 {
        2.0
    } else if lead <= 5.0 + 1e-9 {
        5.0
    } else {
        10.0
    };
    round * power
}

/// A chart on the screen: the rectangle the data is drawn in (axis names and tick
/// numbers go outside it: leave about 34 pixels to its left and 30 below), and the
/// ranges of x and y that fill it.
#[derive(Clone, Copy, Debug)]
pub struct Plot {
    pub rect: Rect,
    pub x: [f64; 2],
    pub y: [f64; 2],
}

impl Plot {
    /// (Ranges that are empty or not numbers are widened to something drawable.)
    pub fn new(rect: Rect, x: [f64; 2], y: [f64; 2]) -> Plot {
        let range = |[a, b]: [f64; 2]| {
            if a.is_finite() && b.is_finite() && b > a {
                [a, b]
            } else if a.is_finite() {
                [a - 0.5, a + 0.5]
            } else {
                [0.0, 1.0]
            }
        };
        Plot { rect, x: range(x), y: range(y) }
    }

    pub fn width(&self) -> f32 {
        self.rect.1.x - self.rect.0.x
    }

    pub fn height(&self) -> f32 {
        self.rect.1.y - self.rect.0.y
    }

    /// Too small to draw anything in.
    pub fn tiny(&self) -> bool {
        !(self.width() >= 24.0 && self.height() >= 18.0)
    }

    /// Where the value x is across the screen (not kept inside the chart).
    pub fn px_x(&self, x: f64) -> f32 {
        self.rect.0.x + self.width() * ((x - self.x[0]) / (self.x[1] - self.x[0])) as f32
    }

    /// Where the value y is down the screen (not kept inside the chart).
    pub fn px_y(&self, y: f64) -> f32 {
        self.rect.1.y - self.height() * ((y - self.y[0]) / (self.y[1] - self.y[0])) as f32
    }

    pub fn at(&self, x: f64, y: f64) -> Vec2 {
        Vec2::new(self.px_x(x), self.px_y(y))
    }

    /// The value of x at a place across the screen.
    pub fn x_at(&self, px: f32) -> f64 {
        self.x[0] + (self.x[1] - self.x[0]) * ((px - self.rect.0.x) / self.width().max(1e-6)) as f64
    }

    /// The value of y at a place down the screen.
    pub fn y_at(&self, px: f32) -> f64 {
        self.y[0] + (self.y[1] - self.y[0]) * ((self.rect.1.y - px) / self.height().max(1e-6)) as f64
    }

    /// The values under the pointer, if it is over the chart.
    pub fn under_pointer(&self, f: &Frame) -> Option<(f64, f64)> {
        pointer(f).filter(|p| within(*p, self.rect, 0.0)).map(|p| (self.x_at(p.x), self.y_at(p.y)))
    }

    /// The dark backing behind the chart and what is written round it: `left`, `below`,
    /// `above` and `right` pixels beyond the rectangle.
    pub fn backing(&self, f: &mut Frame, left: f32, below: f32, above: f32, right: f32) {
        hud_panel(f, self.rect.0 - Vec2::new(left, above), self.rect.1 + Vec2::new(right, below));
    }

    /// The line along the bottom with its ticks and their numbers, and the axis's name
    /// under the middle (`""` for none).
    pub fn x_axis(&self, f: &mut Frame, name: &str, size: f32) {
        if self.tiny() {
            return;
        }
        let (min, max) = self.rect;
        line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
        let ticks = Ticks::of(self.x[0], self.x[1], self.width());
        for v in ticks.values() {
            let x = self.px_x(v);
            line_of(f, AXES, Vec2::new(x, max.y), Vec2::new(x, max.y + 4.0), 1.0, pal::DIM.a(0.8));
            f.text_px(Vec2::new(x, max.y + 6.0), ticks.name(v), size, pal::DIM, Align2::CENTER_TOP);
        }
        if !name.is_empty() {
            f.text_px(Vec2::new((min.x + max.x) * 0.5, max.y + 8.0 + size), name, size, pal::DIM, Align2::CENTER_TOP);
        }
    }

    /// The line up the left side with its ticks and their numbers, and the axis's name
    /// above its top (`""` for none).
    pub fn y_axis(&self, f: &mut Frame, name: &str, size: f32) {
        if self.tiny() {
            return;
        }
        let (min, max) = self.rect;
        line_of(f, AXES, min, Vec2::new(min.x, max.y), 1.0, pal::DIM.a(0.8));
        let ticks = Ticks::of(self.y[0], self.y[1], self.height() * 1.6);
        for v in ticks.values() {
            let y = self.px_y(v);
            line_of(f, AXES, Vec2::new(min.x - 4.0, y), Vec2::new(min.x, y), 1.0, pal::DIM.a(0.8));
            f.text_px(Vec2::new(min.x - 6.0, y), ticks.name(v), size, pal::DIM, Align2::RIGHT_CENTER);
        }
        if !name.is_empty() {
            f.text_px(Vec2::new(min.x - 30.0, min.y - 6.0), name, size, pal::DIM, Align2::LEFT_BOTTOM);
        }
    }

    /// What the chart shows, written above it: over the y axis's name, starting where
    /// the tick numbers start. (Leave about 44 pixels above the rectangle for the two.)
    pub fn title(&self, f: &mut Frame, text: &str, size: f32) {
        f.text_px(Vec2::new(self.rect.0.x - 30.0, self.rect.0.y - 24.0), text, size, pal::TEXT, Align2::LEFT_BOTTOM);
    }

    /// Words at (x, y) in the data's units, if that is inside the chart.
    #[allow(clippy::too_many_arguments)]
    pub fn text(&self, f: &mut Frame, x: f64, y: f64, offset: Vec2, text: &str, size: f32, color: Color, align: Align2) {
        let at = self.at(x, y);
        if at.is_finite() && within(at, self.rect, 0.5) {
            f.text_px(at + offset, text, size, color, align);
        }
    }

    /// Faint lines across the chart at the ticks of the y axis.
    pub fn y_grid(&self, f: &mut Frame) {
        if self.tiny() {
            return;
        }
        let (min, max) = self.rect;
        for v in Ticks::of(self.y[0], self.y[1], self.height() * 1.6).values() {
            let y = self.px_y(v);
            line_of(f, AXES, Vec2::new(min.x, y), Vec2::new(max.x, y), 1.0, pal::DIM.a(0.14));
        }
    }

    /// Points given in the data's units, as a polyline kept inside the chart: where it
    /// leaves the rectangle it is cut at the edge.
    pub fn path(&self, f: &mut Frame, kind: u8, points: impl IntoIterator<Item = (f64, f64)>, width: f32, color: Color) {
        let pts: Vec<Vec2> = points.into_iter().map(|(x, y)| self.at(x, y)).collect();
        path_of(f, kind, &clip(&pts, self.rect), width, color);
    }

    /// The curve y = g(x) across the whole chart, sampled at `n` points.
    pub fn curve(&self, f: &mut Frame, kind: u8, n: usize, width: f32, color: Color, g: impl Fn(f64) -> f64) {
        let n = n.max(2);
        let [a, b] = self.x;
        self.path(f, kind, (0..n).map(|i| a + (b - a) * i as f64 / (n - 1) as f64).map(|x| (x, g(x))), width, color);
    }

    /// The area between y = g(x) and y = `base`, for x from `from` to `to` (in either
    /// order), sampled at `n` points: a tail of a distribution, the probability of an
    /// interval.
    #[allow(clippy::too_many_arguments)]
    pub fn area(&self, f: &mut Frame, from: f64, to: f64, base: f64, n: usize, color: Color, g: impl Fn(f64) -> f64) {
        // (an end that is not a number shades nothing: `min` and `max` would quietly
        // take the chart's own edge in its place)
        if from.is_nan() || to.is_nan() {
            return;
        }
        let (a, b) = (from.min(to).max(self.x[0]), from.max(to).min(self.x[1]));
        if self.tiny() || b.is_nan() || a.is_nan() || b <= a {
            return;
        }
        let n = n.max(2);
        let (top, bottom) = (self.rect.0.y, self.rect.1.y);
        let floor = self.px_y(base).max(top).min(bottom);
        let column = |x: f64| {
            let y = g(x);
            (self.px_x(x), if y.is_finite() { self.px_y(y).max(top).min(bottom) } else { floor })
        };
        let mut last = column(a);
        for i in 1..n {
            let next = column(a + (b - a) * i as f64 / (n - 1) as f64);
            let c = [Vec2::new(last.0, floor), Vec2::new(last.0, last.1), Vec2::new(next.0, next.1), Vec2::new(next.0, floor)].map(|p| f.hud_at(1, p));
            f.dl.tris_alpha.quad(c[0], c[1], c[2], c[3], color);
            last = next;
        }
    }

    /// The band between y = lower(x) and y = upper(x), for x from `from` to `to`,
    /// sampled at `n` points: an interval round a fitted line, a range of curves.
    #[allow(clippy::too_many_arguments)]
    pub fn band(&self, f: &mut Frame, from: f64, to: f64, n: usize, color: Color, lower: impl Fn(f64) -> f64, upper: impl Fn(f64) -> f64) {
        if from.is_nan() || to.is_nan() {
            return;
        }
        let (a, b) = (from.min(to).max(self.x[0]), from.max(to).min(self.x[1]));
        if self.tiny() || b.is_nan() || a.is_nan() || b <= a {
            return;
        }
        let n = n.max(2);
        let (top, bottom) = (self.rect.0.y, self.rect.1.y);
        let column = |x: f64| {
            let (lo, hi) = (lower(x), upper(x));
            (lo.is_finite() && hi.is_finite()).then(|| (self.px_x(x), self.px_y(hi).max(top).min(bottom), self.px_y(lo).max(top).min(bottom)))
        };
        let mut last = column(a);
        for i in 1..n {
            let next = column(a + (b - a) * i as f64 / (n - 1) as f64);
            if let (Some(l), Some(r)) = (last, next) {
                let c = [Vec2::new(l.0, l.2), Vec2::new(l.0, l.1), Vec2::new(r.0, r.1), Vec2::new(r.0, r.2)].map(|p| f.hud_at(1, p));
                f.dl.tris_alpha.quad(c[0], c[1], c[2], c[3], color);
            }
            last = next;
        }
    }

    /// One bar from `x0` to `x1`, from y = `base` up (or down) to `y`, with `gap`
    /// pixels left free on each side.
    #[allow(clippy::too_many_arguments)]
    pub fn bar(&self, f: &mut Frame, x0: f64, x1: f64, base: f64, y: f64, gap: f32, color: Color) {
        if self.tiny() || !(x0.is_finite() && x1.is_finite() && y.is_finite() && base.is_finite()) {
            return;
        }
        let (min, max) = self.rect;
        let (a, b) = (self.px_x(x0.min(x1)).max(min.x), self.px_x(x0.max(x1)).min(max.x));
        let (a, b) = if b - a > 2.0 * gap + 1.0 { (a + gap, b - gap) } else { (a, b) };
        let (top, bottom) = (self.px_y(y.max(base)).max(min.y), self.px_y(y.min(base)).min(max.y));
        if b > a && bottom > top {
            fill(f, (Vec2::new(a, top), Vec2::new(b, bottom)), color);
        }
    }

    /// Bars side by side from `lo` on, each `width` wide (in the data's units), with
    /// these heights from y = 0: a histogram, or the probabilities of whole numbers
    /// (then `lo` is half a unit below the first of them and `width` is 1).
    pub fn bars(&self, f: &mut Frame, lo: f64, width: f64, heights: &[f64], gap: f32, color: Color) {
        for (i, h) in heights.iter().enumerate() {
            self.bar(f, lo + i as f64 * width, lo + (i + 1) as f64 * width, 0.0, *h, gap, color);
        }
    }

    /// A line up the whole chart at x (nothing if x is outside it).
    pub fn vline(&self, f: &mut Frame, kind: u8, x: f64, width: f32, color: Color, dashed: bool) {
        if !(x >= self.x[0] && x <= self.x[1]) {
            return;
        }
        let (a, b) = (Vec2::new(self.px_x(x), self.rect.0.y), Vec2::new(self.px_x(x), self.rect.1.y));
        if dashed {
            dashed_of(f, kind, a, b, width, color);
        } else {
            line_of(f, kind, a, b, width, color);
        }
    }

    /// A line across the whole chart at y (nothing if y is outside it).
    pub fn hline(&self, f: &mut Frame, kind: u8, y: f64, width: f32, color: Color, dashed: bool) {
        if !(y >= self.y[0] && y <= self.y[1]) {
            return;
        }
        let (a, b) = (Vec2::new(self.rect.0.x, self.px_y(y)), Vec2::new(self.rect.1.x, self.px_y(y)));
        if dashed {
            dashed_of(f, kind, a, b, width, color);
        } else {
            line_of(f, kind, a, b, width, color);
        }
    }

    /// A dot at (x, y), if that is inside the chart.
    pub fn dot(&self, f: &mut Frame, x: f64, y: f64, size: f32, color: Color) {
        let at = self.at(x, y);
        if at.is_finite() && within(at, self.rect, 0.5) {
            disc(f, at, size, color);
        }
    }

    /// A mark that can be dragged along the chart: a dot at (x, y) which the pointer
    /// can take hold of. Returns the values where the pointer has taken it while it is
    /// being dragged (kept inside the chart), `None` otherwise. `id` tells this handle
    /// from the scene's others.
    pub fn handle(&self, f: &mut Frame, id: u32, x: f64, y: f64, color: Color) -> Option<(f64, f64)> {
        let at = self.at(x, y);
        if self.tiny() || !at.is_finite() {
            return None;
        }
        let (min, max) = self.rect;
        let to = screen_handle(f, id, at.max(min).min(max), color)?;
        let to = to.max(min).min(max);
        Some((self.x_at(to.x), self.y_at(to.y)))
    }
}

/// A polyline kept inside a rectangle: each of its segments is cut to the part of it
/// that lies inside (a segment may cross the rectangle with both its ends outside),
/// and where the line leaves the rectangle it is broken (a point that is not a number).
pub fn clip(pts: &[Vec2], (min, max): Rect) -> Vec<Vec2> {
    // (half a pixel's grace, so that a line along the edge is not cut away)
    let (min, max) = (min - Vec2::splat(0.5), max + Vec2::splat(0.5));
    let mut out: Vec<Vec2> = Vec::with_capacity(pts.len() + 8);
    let mut open = false;
    for pair in pts.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let cut = if a.is_finite() && b.is_finite() { cut_segment(a, b, min, max) } else { None };
        match cut {
            Some((p, q)) => {
                // (the same point as the last one drawn: the line goes on)
                if !(open && out.last().is_some_and(|last| (*last - p).length_squared() < 1e-6)) {
                    if !out.is_empty() {
                        out.push(Vec2::NAN);
                    }
                    out.push(p);
                }
                out.push(q);
                // it goes on only if this segment ended inside, at its own end
                open = (q - b).length_squared() < 1e-6;
            }
            None => open = false,
        }
    }
    out
}

/// The part of the segment from `a` to `b` inside the rectangle, if any (Liang and
/// Barsky's way: the range of the segment's parameter inside each pair of edges).
fn cut_segment(a: Vec2, b: Vec2, min: Vec2, max: Vec2) -> Option<(Vec2, Vec2)> {
    let d = b - a;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [(-d.x, a.x - min.x), (d.x, max.x - a.x), (-d.y, a.y - min.y), (d.y, max.y - a.y)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
        }
    }
    (t0 <= t1).then(|| (a + d * t0, a + d * t1))
}

/// A draggable dot at a point of the screen: where the pointer has taken it, while it
/// is being dragged.
pub fn screen_handle(f: &mut Frame, id: u32, at: Vec2, color: Color) -> Option<Vec2> {
    let world = f.cam.pick_ground(at * f.px)?;
    let mut grip = world.truncate();
    if f.drag2(id, &mut grip, color) {
        on_screen(f, grip.extend(0.0))
    } else {
        None
    }
}

// ----- buttons on the picture ----------------------------------------------------------

/// A button on the picture: `on` draws it as the one chosen of several. Returns true in
/// the frame it is clicked. (The click is the button's: it does not also reach the
/// scene as a click on the picture, and a press on it does not move the view.)
pub fn button(f: &mut Frame, (min, max): Rect, text: &str, size: f32, on: bool) -> bool {
    if !(max.x - min.x >= 2.0 && max.y - min.y >= 2.0) {
        return false;
    }
    let over = pointer(f).is_some_and(|p| within(p, (min, max), 0.0));
    let backing = match (on, over) {
        (true, _) => Color::hex(0x2B3D66),
        (false, true) => Color::hex(0x2A3350),
        _ => Color::hex(0x161C2B),
    };
    hud_rect(f, min, max, backing);
    let edge = [min, Vec2::new(max.x, min.y), max, Vec2::new(min.x, max.y), min];
    path_of(
        f,
        BUTTONS,
        &edge,
        if on { 1.4 } else { 1.0 },
        pal::LINK.a(if on {
            0.95
        } else if over {
            0.7
        } else {
            0.35
        }),
    );
    f.text_px((min + max) * 0.5, text, size, if on { pal::WHITE } else { pal::TEXT.a(0.85) }, Align2::CENTER_CENTER);
    if over {
        f.handles.claim_clicks();
        f.handles.capture();
    }
    // (the click is used up: `Frame::clicked_canvas` is false for the rest of the frame.
    // A scene that acts on clicks on the picture draws its buttons first.)
    let clicked = over && f.ptr.clicked;
    if clicked {
        f.ptr.clicked = false;
    }
    clicked
}

/// Rectangles for buttons side by side from (x, y), each as wide as its words need,
/// `h` high, `gap` apart.
pub fn button_row(f: &Frame, words: &[&str], x: f32, y: f32, h: f32, size: f32, gap: f32) -> Vec<Rect> {
    let mut left = x;
    words
        .iter()
        .map(|w| {
            let width = f.text_size(w, size).x + 18.0;
            let r = (Vec2::new(left, y), Vec2::new(left + width, y + h));
            left += width + gap;
            r
        })
        .collect()
}

/// `k` rectangles of equal width filling x0 to x1, `h` high, `gap` apart.
pub fn even_row(k: usize, x0: f32, x1: f32, y: f32, h: f32, gap: f32) -> Vec<Rect> {
    let k = k.max(1);
    let width = ((x1 - x0 - gap * (k - 1) as f32) / k as f32).max(0.0);
    (0..k).map(|i| (Vec2::new(x0 + i as f32 * (width + gap), y), Vec2::new(x0 + i as f32 * (width + gap) + width, y + h))).collect()
}

// ----- numbers that glide --------------------------------------------------------------

/// Numbers shown gliding to where they have gone: what is drawn follows what was
/// computed through two short eases, so that a picture whose numbers arrive in steps
/// (a count, a new sample, a setting changed) moves in every frame and comes exactly
/// to rest. Keep the true numbers apart from these: captions and read-outs say the
/// true ones.
#[derive(Clone, Debug, Default)]
pub struct Glide {
    between: Vec<f32>,
    pub shown: Vec<f32>,
}

impl Glide {
    /// How long one of the two eases takes (seconds), and how near is there.
    const EASE: f32 = 0.07;
    const THERE: f32 = 1e-4;

    /// Bring the numbers `dt` seconds nearer to `to`. With `keep`, a list that has
    /// grown or shrunk keeps what it had in common; otherwise it starts where it is
    /// going. Says whether anything is still on its way (the scene is then animated).
    pub fn follow(&mut self, to: &[f32], dt: f32, keep: bool) -> bool {
        if self.shown.len() != to.len() {
            if keep && !self.shown.is_empty() {
                let n = self.shown.len().min(to.len());
                self.shown.truncate(n);
                self.between.truncate(n);
                self.shown.extend_from_slice(&to[n..]);
                self.between.extend_from_slice(&to[n..]);
            } else {
                self.snap(to);
            }
        }
        if self.shown == to {
            return false;
        }
        let k = 1.0 - (-dt.max(0.0) / Self::EASE).exp();
        // (how near is there, by the size of the numbers: a number in the thousands
        // cannot come within a ten-thousandth of another in f32, and would glide for ever)
        let (mut far, mut moved) = (false, false);
        for ((b, s), t) in self.between.iter_mut().zip(self.shown.iter_mut()).zip(to) {
            let (b0, s0) = (*b, *s);
            *b += (t - *b) * k;
            *s += (*b - *s) * k;
            moved |= *b != b0 || *s != s0;
            let near = Self::THERE * t.abs().max(1.0);
            far |= !((t - *s).abs() <= near && (t - *b).abs() <= near);
        }
        // (exactly there in the end, not nearly: the picture then stops changing; and
        // if a frame's step was too small to change anything, this is as near as it gets)
        if !far || !moved {
            self.snap(to);
            return false;
        }
        true
    }

    pub fn snap(&mut self, to: &[f32]) {
        self.shown = to.to_vec();
        self.between = to.to_vec();
    }

    /// The `i`th number as shown (0 beyond the list).
    pub fn get(&self, i: usize) -> f32 {
        self.shown.get(i).copied().unwrap_or(0.0)
    }
}

// ----- lines and dots that `eidos motion` can follow -----------------------------------
//
// `eidos motion` takes each point of a batch to be the point in its place in that batch
// the frame before. A line that gains or loses points (one cut where it leaves its chart,
// a path that grows, a mark that comes and goes) makes a frame in which its batch cannot
// be compared, and in which, if nothing else moved, the picture seems to stall; a batch
// left empty for a frame moves every later batch up a place. What follows keeps counts
// fixed: a line is always drawn with the same number of points, what should not be seen
// drawn transparent in its place, pressed against the chart's edge where it lies beyond.
// Which to use:
//
// - a curve, or any line given as points, that may cross the chart's edge or whose data
//   change length: `Plot::path_even` (resampled to a fixed count);
// - a line revealed as a film plays (a run drawn as far as it has got): `Plot::reveal`;
// - a series far longer than the chart is wide (a run of a million steps):
//   `Plot::envelope` (the least and the greatest of each column of pixels);
// - dots that may leave the chart: `Plot::dots`, in a batch of their own (`dot_batch`);
// - and first thing in every frame, `hold`, with every kind the scene draws in.
//
// A curve that stays inside its chart with the same number of points (a function
// sampled across it) is fine with `Plot::curve` as it is; and dots or lines whose number
// does change (a sample that grows) go in a kind of their own, which `eidos motion` then
// leaves out of the frames in which it changed, and only those.

/// The batch of dots of kind `k` (0 to 31): on top of everything, without an outline,
/// one batch for each `k`. Draw a set of dots whose number is fixed in a kind of its own
/// and `eidos motion` follows each dot from frame to frame ([`Plot::dots`],
/// [`Plot::strip`] and [`Plot::qq`] draw into one).
///
/// ```ignore
/// let p = f.hud(at);
/// plot::dot_batch(f, 2).push(p, 6.0, pal::CYAN);
/// ```
#[allow(dead_code)] // (for the scenes on distributions)
pub fn dot_batch<'b>(f: &'b mut Frame<'_>, k: u8) -> &'b mut crate::gfx::draw::PointBatch {
    f.dl.points_with(PointKind::Overlay, PointStyle { outline_px: 0.0, size_scale: 1.0 + 1e-4 * (k.min(31) as f32 + 1.0), ..Default::default() })
}

/// Every batch a scene draws in, made in every frame in the same order: call it first
/// thing in the frame with every kind of line the scene draws (`lines`; `dashed` for the
/// kinds it draws dashed) and every kind of dot (`dots`). A batch is made the first time
/// something is drawn in it, and one left empty for a frame is let go; when it is used
/// again it comes after all the others, and to `eidos motion` every batch it passed
/// seems to have jumped. (Each gets one invisible point, at the top-left corner of the
/// view, which never moves.) Costs nothing to speak of.
///
/// ```ignore
/// plot::hold(f, &[AXES, CURVES, MARKS, plot::BUTTONS, OWN, OWN + 1], &[MARKS], &[0, 1]);
/// ```
#[allow(dead_code)] // (for the scenes on distributions)
pub fn hold(f: &mut Frame, lines: &[u8], dashed: &[u8], dots: &[u8]) {
    let corner = f.hud(Vec2::ZERO);
    for &kind in lines {
        apart(f, kind, false).segment(corner, corner, 1.0, Color::CLEAR);
    }
    for &kind in dashed {
        apart(f, kind, true).segment(corner, corner, 1.0, Color::CLEAR);
    }
    for &k in dots {
        dot_batch(f, k).push(corner, 1.0, Color::CLEAR);
    }
}

/// A point of a line on the screen, with how much of it is seen: 0 not at all, 1 in its
/// full colour (and between two points, the share along the way from one to the other).
type Seen = (Vec2, f32);

/// `color`, `seen` times as opaque as it is.
fn faded(color: Color, seen: f32) -> Color {
    color.a(color.0[3] as f32 / 255.0 * seen.clamp(0.0, 1.0))
}

/// The range of t for which a + t (b − a) is inside the box, if any (Liang and Barsky).
fn inside_params(a: Vec2, b: Vec2, min: Vec2, max: Vec2) -> Option<(f32, f32)> {
    let d = b - a;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [(-d.x, a.x - min.x), (d.x, max.x - a.x), (-d.y, a.y - min.y), (d.y, max.y - a.y)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// One more point of a track (see `even`): where it is, how much it is seen, and how
/// long the stretch to it from the last is.
fn track_point(track: &mut Vec<(Vec2, f32, f32)>, p: Vec2, seen: f32) {
    let along = track.last().map_or(0.0, |q| (p - q.0).length());
    track.push((p, seen, along));
}

/// The line through `pts` (screen pixels, each with how much it is seen; a point that is
/// not a number leaves a gap) as exactly `n` points (at least 2) spread evenly along it,
/// from its first point to its last: what lies inside `rect` where it is, what lies
/// beyond pressed against the edge and unseen (the line is cut where it crosses the
/// edge, to within one spacing of its points, over which it fades), a gap bridged
/// unseen. Every stretch counts by its length as it lies pressed into the rectangle,
/// seen or not, so that the unseen points slide along at the pace of the line and not
/// faster (`eidos motion` sees them move too). With no length to it (or no point that
/// is a number), `n` unseen points.
fn even(pts: &[Seen], rect: Rect, n: usize) -> Vec<Seen> {
    let n = n.max(2);
    let (lo, hi) = (rect.0 - Vec2::splat(0.5), rect.1 + Vec2::splat(0.5));
    let press = |p: Vec2| p.max(lo).min(hi);
    let inside = |p: Vec2| p.cmpge(lo).all() && p.cmple(hi).all();
    // the track: the line with its crossings of the edge put in, and beyond them pressed
    // against it, each point with how much it is seen and how long the stretch to it is
    let mut track: Vec<(Vec2, f32, f32)> = Vec::with_capacity(pts.len() + 8);
    let mut before: Option<Seen> = None;
    let mut gap = false;
    for &(b, sb) in pts {
        if !b.is_finite() {
            gap = before.is_some();
            continue;
        }
        let sb = if sb.is_finite() { sb.clamp(0.0, 1.0) } else { 0.0 };
        match before {
            None => track_point(&mut track, press(b), if inside(b) { sb } else { 0.0 }),
            Some(_) if gap => {
                // across the gap unseen, from where the line stopped to where it goes on
                let end = track.last().map_or(b, |q| q.0);
                track_point(&mut track, end, 0.0);
                track_point(&mut track, press(b), 0.0);
                if inside(b) {
                    track_point(&mut track, b, sb);
                }
            }
            Some((a, sa)) => match inside_params(a, b, lo, hi) {
                Some((t0, t1)) => {
                    if t0 > 0.0 {
                        // in from beyond the edge
                        let p = a + (b - a) * t0;
                        track_point(&mut track, p, 0.0);
                        track_point(&mut track, p, sa + (sb - sa) * t0);
                    }
                    let q = if t1 >= 1.0 { b } else { a + (b - a) * t1 };
                    track_point(&mut track, q, sa + (sb - sa) * t1);
                    if t1 < 1.0 {
                        // and out again
                        track_point(&mut track, q, 0.0);
                        track_point(&mut track, press(b), 0.0);
                    }
                }
                None => track_point(&mut track, press(b), 0.0),
            },
        }
        before = Some((b, sb));
        gap = false;
    }
    let total: f32 = track.iter().map(|t| t.2).sum();
    if total.is_nan() || total <= 1e-4 || track.len() < 2 {
        return vec![(track.first().map_or(rect.0, |t| t.0), 0.0); n];
    }
    let mut out = Vec::with_capacity(n);
    // (stretch j runs from track[j] to track[j + 1]; `done` is the length up to track[j])
    let (mut j, mut done) = (0usize, 0.0f32);
    for k in 0..n {
        let s = total * k as f32 / (n - 1) as f32;
        while j + 2 < track.len() && done + track[j + 1].2 < s {
            done += track[j + 1].2;
            j += 1;
        }
        let (a, b) = (track[j], track[j + 1]);
        let t = if b.2 > 0.0 { ((s - done) / b.2).clamp(0.0, 1.0) } else { 1.0 };
        out.push((a.0.lerp(b.0, t), a.1 + (b.1 - a.1) * t));
    }
    // (the ends exactly where the line's are)
    if let (Some(last), Some(end)) = (out.last_mut(), track.last()) {
        *last = (end.0, end.1);
    }
    out
}

/// The points of a line (screen pixels) as far as place `upto` in the list (2.5: half
/// way from the third point to the fourth), the rest unseen in its place: with `fade`,
/// the stretch being crossed fades in as a whole; without, the line ends exactly at
/// the place reached (a point is put in there).
fn revealed(pts: &[Vec2], upto: f64, fade: bool) -> Vec<Seen> {
    let Some(last) = pts.len().checked_sub(1) else { return Vec::new() };
    if upto >= last as f64 {
        return pts.iter().map(|p| (*p, 1.0)).collect();
    }
    if upto.is_nan() || upto < 0.0 {
        return pts.iter().map(|p| (*p, 0.0)).collect();
    }
    let i = (upto.floor() as usize).min(last - 1);
    let share = (upto - i as f64) as f32;
    let mut out: Vec<Seen> = Vec::with_capacity(pts.len() + 3);
    out.extend(pts[..=i].iter().map(|p| (*p, 1.0)));
    if fade {
        out.extend([(pts[i + 1], share), (pts[i + 1], 0.0)]);
    } else {
        let tip = pts[i].lerp(pts[i + 1], share);
        out.extend([(tip, 1.0), (tip, 0.0), (pts[i + 1], 0.0)]);
    }
    out.extend(pts[i + 2..].iter().map(|p| (*p, 0.0)));
    out
}

/// A line of points with how much each is seen, in screen space, in the batch of `kind`.
fn line_seen(f: &mut Frame, kind: u8, pts: &[Seen], width: f32, color: Color) {
    let placed: Vec<(Vec3, Color)> = pts.iter().map(|(p, s)| (f.hud(*p), faded(color, *s))).collect();
    let batch = apart(f, kind, false);
    batch.brk();
    for (p, c) in placed {
        batch.push(p, width, c);
    }
    batch.brk();
}

/// A small filled disc on the screen, over the charts (triangles, which `eidos motion`
/// does not follow: for what comes and goes many at a time).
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

/// The least and the greatest of `values` in each column of pixels of a chart, as two
/// points a column in the order they came, and whether each is seen (see
/// [`Plot::envelope`]).
fn envelope_points(p: &Plot, values: &[f64], x: impl Fn(usize) -> f64, upto: f64) -> Vec<Seen> {
    let columns = (p.width().max(1.0).ceil() as usize).min(8192);
    let (left, top, bottom) = (p.rect.0.x, p.rect.0.y, p.rect.1.y);
    let len = values.len();
    let shown = |i: usize| i as f64 <= upto;
    let column = |i: usize| p.px_x(x(i)) - left;
    // each column's two heights on the screen, and whether it is shown
    let mut cells: Vec<Option<(f32, f32, bool)>> = Vec::with_capacity(columns);
    let mut i = 0usize;
    for c in 0..columns {
        let (c0, c1) = (c as f32, (c + 1) as f32);
        // (before this column, or with no place: not a number)
        while i < len && column(i).partial_cmp(&c0).is_none_or(|o| o.is_lt()) {
            i += 1;
        }
        let start = i;
        while i < len && column(i) < c1 {
            i += 1;
        }
        let cell = if start < i {
            // (each the place it came at, and its value)
            let (mut least, mut most) = (None::<(usize, f64)>, None::<(usize, f64)>);
            for (k, &v) in values.iter().enumerate().take(i).skip(start) {
                if v.is_finite() {
                    if least.is_none_or(|l| v < l.1) {
                        least = Some((k, v));
                    }
                    if most.is_none_or(|m| v > m.1) {
                        most = Some((k, v));
                    }
                }
            }
            match (least, most) {
                (Some(l), Some(m)) => {
                    let (a, b) = if l.0 <= m.0 { (l.1, m.1) } else { (m.1, l.1) };
                    Some((p.px_y(a), p.px_y(b), shown(i - 1)))
                }
                _ => None,
            }
        } else if start > 0 && start < len {
            // no value in this column: on the straight line between those either side
            let (x0, x1) = (x(start - 1), x(start));
            let t = (p.x_at(left + c as f32 + 0.5) - x0) / (x1 - x0);
            let v = values[start - 1] + (values[start] - values[start - 1]) * t;
            v.is_finite().then(|| (p.px_y(v), p.px_y(v), shown(start)))
        } else {
            None
        };
        cells.push(cell);
    }
    // a column with nothing in it waits, unseen, at the height of the one before (or,
    // before the first, the first's), so that nothing jumps when it comes into sight
    let first = cells.iter().flatten().next().map_or(bottom, |c| c.0.max(top).min(bottom));
    let mut height = first;
    let mut out = Vec::with_capacity(2 * columns);
    for (c, cell) in cells.into_iter().enumerate() {
        let cx = left + c as f32 + 0.5;
        match cell {
            Some((a, b, seen)) => {
                for y in [a, b] {
                    let inside = y >= top - 0.5 && y <= bottom + 0.5;
                    height = y.max(top).min(bottom);
                    out.push((Vec2::new(cx, height), if seen && inside { 1.0 } else { 0.0 }));
                }
            }
            None => out.extend([(Vec2::new(cx, height), 0.0), (Vec2::new(cx, height), 0.0)]),
        }
    }
    out
}

/// For a row of dots `size` pixels across at these places across the screen, the level
/// each stands on (0 on the ground, 1 on top of one, ...): the lowest at which it touches
/// no dot further left, the dots taken from left to right (in the order given where
/// they coincide). What [`Plot::strip`] stacks by; a place that is not a number is 0.
/// Costs a sort and, for each dot, a look along the levels.
///
/// ```ignore
/// let levels = plot::stack_levels(&[10.0, 10.0, 30.0], 6.0);   // [0, 1, 0]
/// ```
#[allow(dead_code)] // (for the scenes on distributions)
pub fn stack_levels(xs: &[f32], size: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..xs.len()).filter(|&i| xs[i].is_finite()).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]).then(a.cmp(&b)));
    let mut levels = vec![0usize; xs.len()];
    // where the last dot on each level stands
    let mut ends: Vec<f32> = Vec::new();
    for i in order {
        let level = ends.iter().position(|&end| xs[i] - end >= size).unwrap_or(ends.len());
        if level == ends.len() {
            ends.push(xs[i]);
        } else {
            ends[level] = xs[i];
        }
        levels[i] = level;
    }
    levels
}

/// The points of a quantile-against-quantile plot of a sample against a distribution:
/// for the sample's values sorted, the i-th of n (from 0) against the distribution's
/// quantile at (i + 0.5)/n (Hazen's plotting positions), as (theoretical, sample).
/// Values that are not numbers are left out. Costs a sort and n quantiles.
///
/// ```ignore
/// let pts = plot::qq_points(&sample, |p| law.quantile(p));
/// ```
#[allow(dead_code)] // (for the scenes on distributions)
pub fn qq_points(values: &[f64], quantile: impl Fn(f64) -> f64) -> Vec<(f64, f64)> {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len() as f64;
    sorted.iter().enumerate().map(|(i, &v)| (quantile((i as f64 + 0.5) / n), v)).collect()
}

/// The reference line of a quantile plot, as (intercept, slope): the line through its
/// two quartiles, the points a quarter and three quarters of the way along (taken
/// between the two nearest where they fall between), as R's `qqline` draws it. A sample
/// from the distribution itself lies along y = x, and this line is near it; one from
/// another location and scale lies along this line; curvature away from it is a
/// difference of shape. None with fewer than two points, or no spread across.
///
/// ```ignore
/// if let Some((a, b)) = plot::qq_line(&pts) { caption = format!("$y = {} + {}x$", num_sig(a, 2), num_sig(b, 2)); }
/// ```
#[allow(dead_code)] // (for the scenes on distributions)
pub fn qq_line(points: &[(f64, f64)]) -> Option<(f64, f64)> {
    let n = points.len();
    if n < 2 {
        return None;
    }
    // (the plotting position of point i is (i + 0.5)/n: share p is at i = n p − 0.5)
    let at = |share: f64| {
        let h = (n as f64 * share - 0.5).max(0.0).min((n - 1) as f64);
        let (i, t) = (h.floor() as usize, h - h.floor());
        let (a, b) = (points[i], points[(i + 1).min(n - 1)]);
        (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
    };
    let (q1, q3) = (at(0.25), at(0.75));
    let slope = (q3.1 - q1.1) / (q3.0 - q1.0);
    (slope.is_finite() && q3.0 != q1.0).then_some((q1.1 - slope * q1.0, slope))
}

/// F(k) = P(X ≤ k) for k from `first`, as the corners of a staircase on the screen,
/// with whether each is seen (see [`Plot::staircase`]): four for each k, and two for
/// the flat before the first.
fn stairs(p: &Plot, first: i64, cdf: &[f64]) -> Vec<Seen> {
    let (min, max) = p.rect;
    let mut out: Vec<Seen> = Vec::with_capacity(4 * cdf.len() + 2);
    // a flat from x0 to x1 at y (pixels), its ends kept to the chart's width: unseen
    // above or below the chart, or wholly beside it
    let flat = |out: &mut Vec<Seen>, x0: f32, x1: f32, y: f32| {
        let seen = if y >= min.y - 0.5 && y <= max.y + 0.5 && x1 >= min.x - 0.5 && x0 <= max.x + 0.5 { 1.0 } else { 0.0 };
        let y = y.max(min.y).min(max.y);
        out.extend([(Vec2::new(x0.max(min.x).min(max.x), y), seen), (Vec2::new(x1.max(min.x).min(max.x), y), seen)]);
    };
    // a riser at x from y0 to y1, kept to the chart's height: unseen beside the chart
    let riser = |out: &mut Vec<Seen>, x: f32, y0: f32, y1: f32| {
        let seen = if x >= min.x - 0.5 && x <= max.x + 0.5 { 1.0 } else { 0.0 };
        let x = x.max(min.x).min(max.x);
        out.extend([(Vec2::new(x, y0.max(min.y).min(max.y)), seen), (Vec2::new(x, y1.max(min.y).min(max.y)), seen)]);
    };
    flat(&mut out, min.x, p.px_x(first as f64), p.px_y(0.0));
    let mut below = 0.0;
    for (i, &v) in cdf.iter().enumerate() {
        let k = (first + i as i64) as f64;
        riser(&mut out, p.px_x(k), p.px_y(below), p.px_y(v));
        let to = if i + 1 == cdf.len() { max.x } else { p.px_x(k + 1.0) };
        flat(&mut out, p.px_x(k), to, p.px_y(v));
        below = v;
    }
    out
}

impl Plot {
    /// Where (x, y) is on the screen, with a place far beyond the chart (or at an
    /// infinity) brought to within a million pixels of it: a density that is infinite at
    /// a point runs off the top instead of leaving a gap.
    fn at_far(&self, x: f64, y: f64) -> Vec2 {
        let sx = self.rect.0.x as f64 + self.width() as f64 * (x - self.x[0]) / (self.x[1] - self.x[0]);
        let sy = self.rect.1.y as f64 - self.height() as f64 * (y - self.y[0]) / (self.y[1] - self.y[0]);
        let keep = |v: f64| if v.is_nan() { f32::NAN } else { v.clamp(-1e6, 1e6) as f32 };
        Vec2::new(keep(sx), keep(sy))
    }

    /// The line through `points` (the chart's units) drawn with exactly `n` points spread
    /// evenly along its length on the screen, however many points are given and wherever
    /// they lie, in the batch of `kind`: so that `eidos motion` can follow it from frame
    /// to frame. It passes through the first and the last point given. What lies beyond
    /// the chart is drawn unseen against its edge (the line stops at the edge, fading
    /// over one spacing of its points); a point that is not a number leaves a gap; a
    /// value at an infinity runs off the chart. Use it for any line that crosses the
    /// chart's edge, whose data change length, or that glides; for `n`, about one point
    /// every two or three pixels of its length (200 to 400 across a chart: a corner
    /// sharper than the spacing is rounded by it). Costs a pass over the points and `n`.
    ///
    /// ```ignore
    /// let pts = (0..=400).map(|i| { let x = 8.0 * i as f64 / 400.0; (x, law.density(x)) });
    /// p.path_even(f, OWN, pts, 300, 2.0, TRUTH);
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn path_even(&self, f: &mut Frame, kind: u8, points: impl IntoIterator<Item = (f64, f64)>, n: usize, width: f32, color: Color) {
        let pts: Vec<Seen> = points.into_iter().map(|(x, y)| (self.at_far(x, y), 1.0)).collect();
        line_seen(f, kind, &even(&pts, self.rect, n), width, color);
    }

    /// The line through `points` (the chart's units) shown as far as place `upto` in the
    /// list (2.5 is half way from the third point to the fourth: what [`Film::at`]
    /// gives), the rest drawn unseen in its place, in the batch of `kind`: a run, a
    /// sample path, revealed as a film plays. Every point is drawn in every frame,
    /// resampled to exactly `n` as [`Plot::path_even`] does, and none of them moves as
    /// the reveal goes on (only how much each is seen changes), so nothing races and
    /// `eidos motion` sees no jump. With `fade` false the line ends exactly at the place
    /// reached, the tip of a path; with `fade` true the stretch to the next point fades
    /// in as a whole instead, better where one step is a long jump that a tip would race
    /// along. Below 0 (or not a number) nothing is shown; from the last point on, all of
    /// it. Costs as `path_even`.
    ///
    /// ```ignore
    /// p.reveal(f, OWN + 1, &walk, self.film.at(), false, 400, 1.8, DATA);
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn reveal(&self, f: &mut Frame, kind: u8, points: &[(f64, f64)], upto: f64, fade: bool, n: usize, width: f32, color: Color) {
        let screen: Vec<Vec2> = points.iter().map(|&(x, y)| self.at_far(x, y)).collect();
        line_seen(f, kind, &even(&revealed(&screen, upto, fade), self.rect, n), width, color);
    }

    /// A series far longer than the chart is wide (a run of a million steps) as the least
    /// and the greatest of its values in each column of pixels across the chart, in the
    /// order they came, in the batch of `kind`: a value that swings from step to step
    /// shows as the band it fills, and the line has two points for every column whatever
    /// the series' length, so `eidos motion` can follow it. `values[i]` is at x = `x(i)`
    /// in the chart's units (`x` must grow with i: `|i| i as f64` for steps, `|i| ((i + 1)
    /// as f64).log10()` on a logarithmic axis). Only values up to place `upto` are shown
    /// (`f64::INFINITY` for all), and a column only once all its values are: the line
    /// grows a column at a time and what it has drawn never moves. Where the values are
    /// further apart than a column, the line runs straight from one to the next; columns
    /// with nothing to show and values beyond the chart's top or bottom are unseen. Costs
    /// one pass over the values (a millisecond or two for a million) and the width.
    ///
    /// ```ignore
    /// p.envelope(f, OWN + 2, &run.losses, |i| i as f64, self.film.at(), 1.4, ESTIMATE);
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn envelope(&self, f: &mut Frame, kind: u8, values: &[f64], x: impl Fn(usize) -> f64, upto: f64, width: f32, color: Color) {
        if self.tiny() {
            return;
        }
        line_seen(f, kind, &envelope_points(self, values, x, upto), width, color);
    }

    /// Dots at `pts` (the chart's units), `size` pixels across, in dot batch `k` (see
    /// [`dot_batch`]): one for each point in every frame, one beyond the chart (or not a
    /// number) unseen against its edge, so that the batch keeps its count as dots come and
    /// go across the edge and `eidos motion` follows each. Give the points in the same
    /// order from frame to frame.
    ///
    /// ```ignore
    /// p.dots(f, 1, &sample.iter().map(|&x| (x, 0.0)).collect::<Vec<_>>(), 5.0, DATA);
    /// ```
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn dots(&self, f: &mut Frame, k: u8, pts: &[(f64, f64)], size: f32, color: Color) {
        let (lo, hi) = self.rect;
        let placed: Vec<(Vec3, Color)> = pts
            .iter()
            .map(|&(x, y)| {
                let at = self.at_far(x, y);
                let seen = at.is_finite() && within(at, self.rect, 0.5);
                let at = if at.is_finite() { at.max(lo).min(hi) } else { lo };
                (f.hud(at), if seen { color } else { faded(color, 0.0) })
            })
            .collect();
        let batch = dot_batch(f, k);
        for (p, c) in placed {
            batch.push(p, size, c);
        }
    }

    /// A small sample as a row of dots along y = `base` (the chart's units: its axis,
    /// say), one for each value, `size` pixels across, in dot batch `k`, stacked upwards
    /// where they would touch: values that coincide (a count's) stand in a column, a
    /// level every `size + 1` pixels ([`stack_levels`]). A value beyond the chart, or a
    /// dot above its top, is unseen against its edge, so the batch keeps its count.
    /// Returns the height of the tallest stack, in pixels. Give the values in the same
    /// order from frame to frame; when two come within a dot of each other the one to
    /// the right steps up a level at once (a jump of `size + 1` pixels).
    ///
    /// ```ignore
    /// let tall = p.strip(f, 0, &sample, 0.0, 6.0, DATA);
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn strip(&self, f: &mut Frame, k: u8, values: &[f64], base: f64, size: f32, color: Color) -> f32 {
        let xs: Vec<f32> = values.iter().map(|&v| self.at_far(v, base).x).collect();
        let levels = stack_levels(&xs, size);
        let ground = self.at_far(self.x[0], base).y;
        let (lo, hi) = self.rect;
        let step = size + 1.0;
        let placed: Vec<(Vec3, Color)> = xs
            .iter()
            .zip(&levels)
            .map(|(&x, &level)| {
                let at = Vec2::new(x, ground - 0.5 * size - 1.0 - level as f32 * step);
                let seen = at.is_finite() && within(at, self.rect, 0.5);
                let at = if at.is_finite() { at.max(lo).min(hi) } else { lo };
                (f.hud(at), if seen { color } else { faded(color, 0.0) })
            })
            .collect();
        let batch = dot_batch(f, k);
        for (p, c) in placed {
            batch.push(p, size, c);
        }
        levels.iter().max().map_or(0.0, |&l| (l + 1) as f32 * step)
    }

    /// A quantile-against-quantile plot: the sample's values sorted, each against the
    /// distribution's quantile at its plotting position ([`qq_points`]: x the
    /// distribution's, y the sample's), as dots `size` pixels across in dot batch `k`, and
    /// its reference line through the quartiles ([`qq_line`]) across the chart in the batch
    /// of `kind` (always one segment, unseen where it misses the chart, so the batch keeps
    /// its count). `quantile` takes a probability in (0, 1). Returns the line as
    /// (intercept, slope), for a caption. Lay the chart out with the same range on both
    /// axes when the sample is compared with the distribution itself.
    ///
    /// ```ignore
    /// let line = p.qq(f, 0, OWN, &sample, |q| law.quantile(q), 5.0, DATA, TRUTH);
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn qq(
        &self,
        f: &mut Frame,
        k: u8,
        kind: u8,
        values: &[f64],
        quantile: impl Fn(f64) -> f64,
        size: f32,
        color: Color,
        line: Color,
    ) -> Option<(f64, f64)> {
        let pts = qq_points(values, quantile);
        let fit = qq_line(&pts);
        let across = fit.and_then(|(a, b)| {
            let [x0, x1] = self.x;
            match clip(&[self.at_far(x0, a + b * x0), self.at_far(x1, a + b * x1)], self.rect)[..] {
                [p, q] if p.is_finite() && q.is_finite() => Some((p, q)),
                _ => None,
            }
        });
        let (p, q, seen) = across.map_or((self.rect.0, self.rect.0, 0.0), |(p, q)| (p, q, 1.0));
        line_seen(f, kind, &[(p, seen), (q, seen)], 1.4, line);
        self.dots(f, k, &pts, size, color);
        fit
    }

    /// The bars of a count's probabilities: P(X = k) = `probs[i]` for k = `first + i`, each
    /// a bar from k − 1/2 to k + 1/2 standing on 0 (a pixel apart where they are wide
    /// enough), in `lit_color` where `lit(k)` (a tail, an interval: the set a probability
    /// is asked of) and in `color` elsewhere. For heights that glide when a parameter
    /// changes, give it [`Bars::heights`]. Filled shapes, which `eidos motion` does not
    /// follow; one call per bar, those beyond the chart cost next to nothing.
    ///
    /// ```ignore
    /// p.pmf(f, bars.first(), &bars.heights(), |k| k >= 7, TRUTH.a(0.55), ALARM.a(0.9));
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn pmf(&self, f: &mut Frame, first: i64, probs: &[f64], lit: impl Fn(i64) -> bool, color: Color, lit_color: Color) {
        let wide = self.width() / (self.x[1] - self.x[0]).max(1e-9) as f32;
        let gap = if wide >= 6.0 { 1.0 } else { 0.0 };
        for (i, &h) in probs.iter().enumerate() {
            let k = first + i as i64;
            self.bar(f, k as f64 - 0.5, k as f64 + 0.5, 0.0, h, gap, if lit(k) { lit_color } else { color });
        }
    }

    /// A count's cumulative curve, F(k) = P(X ≤ k) = `cdf[i]` for k = `first + i`, as a
    /// staircase in the batch of `kind`: 0 from the chart's left edge up to the first k,
    /// a riser at each k, flat at F(k) from k to k + 1, and flat at the last value to
    /// the chart's right edge. Its line always has 4 points for each k and 2 more
    /// (`eidos motion` can follow it while the support keeps its length); what lies beyond
    /// the chart is cut exactly at its edge and drawn unseen. To glide with the bars,
    /// give it [`Bars::cumulative`].
    ///
    /// ```ignore
    /// p.staircase(f, OWN, 0, &cdf, 2.0, TRUTH);
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn staircase(&self, f: &mut Frame, kind: u8, first: i64, cdf: &[f64], width: f32, color: Color) {
        line_seen(f, kind, &stairs(self, first, cdf), width, color);
    }

    /// A density y = `pdf(x)` across the whole chart, as a line of a fixed number of
    /// points (one every two pixels or so, by [`Plot::path_even`]) in the batch of
    /// `kind`; with `between` = [a, b], the area under it from a to b shaded in `shade`
    /// (a probability: a tail, an interval) and a mark at each of the two, a line from
    /// the axis up to the curve in `shade` made opaque. The marks are drawn either way
    /// (unseen with `None`, or beyond the chart), so the batch keeps its count. A density
    /// that is infinite at a point (a gamma of shape under 1 at 0) runs off the top.
    /// Costs about one evaluation of `pdf` per pixel of the chart's width.
    ///
    /// ```ignore
    /// p.density(f, OWN, |x| law.density(x), Some([lo, hi]), 2.0, TRUTH, ALARM.a(0.35));
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn density(&self, f: &mut Frame, kind: u8, pdf: impl Fn(f64) -> f64, between: Option<[f64; 2]>, width: f32, color: Color, shade: Color) {
        let n = ((self.width() * 0.5) as usize).clamp(48, 480);
        let m = 2 * n;
        let [a, b] = self.x;
        let pts: Vec<Seen> = (0..=m)
            .map(|i| {
                let x = a + (b - a) * i as f64 / m as f64;
                (self.at_far(x, pdf(x)), 1.0)
            })
            .collect();
        if let Some([u, v]) = between {
            let share = ((u - v).abs() / (b - a)).min(1.0);
            self.area(f, u, v, 0.0, ((share * m as f64).ceil() as usize + 2).min(m), shade, &pdf);
        }
        line_seen(f, kind, &even(&pts, self.rect, n), width, color);
        let (min, max) = self.rect;
        for k in 0..2 {
            let mark = between.map(|m| m[k]).filter(|x| *x >= a && *x <= b);
            let (from, to, seen) = match mark {
                Some(x) => {
                    let (foot, head) = (self.at_far(x, 0.0), self.at_far(x, pdf(x)));
                    let keep = |p: Vec2| if p.is_finite() { p.max(min).min(max) } else { Vec2::new(foot.x, max.y) };
                    (keep(foot), keep(head), 1.0)
                }
                None => (min, min, 0.0),
            };
            line_seen(f, kind, &[(from, seen), (to, seen)], 1.4, shade.a(0.9));
        }
    }

    /// A histogram: bins of `width` (the chart's units) from `lo`, with these heights (the
    /// chart's units: for a density drawn over it, each bin's count over the sample's
    /// size times `width`; [`Bars::heights`] to have them glide), as bars a pixel apart
    /// where they are wide enough; and the true `counts` written over the bars when every
    /// count fits over its bar (the nonzero ones, in `size`). Returns whether they did fit:
    /// where they do not, draw [`Plot::count_scale`] beside the chart, so that the count
    /// in each bin can still be read. Filled shapes, which `eidos motion` does not follow
    /// (and the numbers change their count as bins fill).
    ///
    /// ```ignore
    /// let per = 1.0 / (n as f64 * w);
    /// if !p.histogram(f, lo, w, &bars.heights(), &counts, DATA.a(0.45), 10.5) {
    ///     p.count_scale(f, OWN + 3, per, 10.5);
    /// }
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn histogram(&self, f: &mut Frame, lo: f64, width: f64, heights: &[f64], counts: &[u64], color: Color, size: f32) -> bool {
        if self.tiny() || !(width > 0.0 && width.is_finite()) {
            return false;
        }
        let wide = self.width() * (width / (self.x[1] - self.x[0])) as f32;
        let gap = if wide >= 6.0 { 1.0 } else { 0.0 };
        for (i, &h) in heights.iter().enumerate() {
            self.bar(f, lo + i as f64 * width, lo + (i + 1) as f64 * width, 0.0, h, gap, color);
        }
        let most = counts.iter().copied().max().unwrap_or(0);
        if wide < text_width(&num_count(most), size) + 4.0 {
            return false;
        }
        let (min, max) = self.rect;
        for (i, &c) in counts.iter().enumerate().filter(|(_, c)| **c > 0) {
            let at = self.px_x(lo + (i as f64 + 0.5) * width);
            let h = heights.get(i).copied().filter(|h| h.is_finite()).unwrap_or(0.0).max(self.y[0]).min(self.y[1]);
            if at >= min.x && at <= max.x {
                let y = (self.px_y(h) - 2.0).max(min.y + size + 2.0);
                f.text_px(Vec2::new(at, y), num_count(c), size, pal::DIM.mix(pal::TEXT, 0.35), Align2::CENTER_BOTTOM);
            }
        }
        true
    }

    /// A scale of counts up the right-hand side of a histogram's chart, in the batch of
    /// `kind` (a kind of its own: its ticks come and go as the sample grows): whole counts
    /// at the heights they stand for, `per_count` being the height one point adds to a
    /// bar (1 / (n × bin width) for a density, 1 for bars of counts), with "count" at the
    /// top. For a sample that grows, take n with the point landing counted in part
    /// ([`Rain::landing`]), so that the ticks move down smoothly as it grows rather than
    /// by whole points as they happen to fall into frames. (While the sample is a handful
    /// of points the scale changes fast: the tick for one point halves its height as
    /// the sample goes from 5 to 10.) Leave about 34 pixels to the right of the chart.
    ///
    /// ```ignore
    /// p.count_scale(f, OWN + 3, 1.0 / (self.rain.landing().max(1.0) * bin_width), 10.5);
    /// ```
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn count_scale(&self, f: &mut Frame, kind: u8, per_count: f64, size: f32) {
        if self.tiny() || !(per_count > 0.0 && per_count.is_finite()) {
            return;
        }
        let (min, max) = self.rect;
        let (bottom, top) = (self.y[0].max(0.0) / per_count, self.y[1] / per_count);
        let step = Ticks::of(bottom, top, self.height() * 1.6).step.max(1.0);
        let ticks = Ticks::stepped(bottom, top, step);
        line_of(f, kind, Vec2::new(max.x, min.y), max, 1.0, pal::DIM.a(0.5));
        spacing_mark(f, kind, rung_of(step));
        for c in ticks.values() {
            let y = self.px_y(c * per_count);
            line_of(f, kind, Vec2::new(max.x, y), Vec2::new(max.x + 4.0, y), 1.0, pal::DIM.a(0.8));
            f.text_px(Vec2::new(max.x + 6.0, y), ticks.label(c), size, pal::DIM, Align2::LEFT_CENTER);
        }
        f.text_px(Vec2::new(max.x + 34.0, min.y - 6.0), "count", size, pal::DIM, Align2::RIGHT_BOTTOM);
    }
}

// ----- bars that glide, and points that fall into them ----------------------------------

/// Heights indexed by whole numbers (a count's probabilities, a histogram's bins),
/// gliding to new ones when a parameter changes, each bar to its own new height: bars
/// are matched by k, not by place in the list, so when the support moves (a binomial's
/// n grows, a hypergeometric's lowest count rises) a bar new to it grows from the axis
/// and one that has left it shrinks into the axis and is then let go. Through two short
/// eases, as [`Glide`] does it, coming exactly to rest. What is drawn from it is
/// [`Bars::heights`] from k = [`Bars::first`]; captions say the true numbers.
///
/// ```ignore
/// self.moving |= self.bars.follow(0, &probs, f.real_dt);   // (each frame)
/// p.pmf(f, self.bars.first(), &self.bars.heights(), |k| k <= x, TRUTH.a(0.55), ALARM.a(0.9));
/// ```
#[derive(Clone, Debug, Default)]
#[allow(dead_code)] // (for the scenes on distributions)
pub struct Bars {
    first: i64,
    glide: Glide,
}

impl Bars {
    /// Bring the bars `dt` seconds nearer to heights[i] for k = `first + i` (anything
    /// not a number counts as 0). The first call (or one after [`Bars::snap`] with
    /// nothing) puts them there at once. Says whether any is still on its way (the scene
    /// is then animated). Pass `f.real_dt`, so that they glide while the scene's time is
    /// paused too.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn follow(&mut self, first: i64, heights: &[f64], dt: f32) -> bool {
        let (was, count) = (self.first, self.glide.shown.len() as i64);
        let (lo, hi) = (was.min(first), (was + count).max(first + heights.len() as i64));
        // (a support that has jumped right away is put in place at once)
        if count == 0 || hi - lo > 100_000 {
            self.snap(first, heights);
            return false;
        }
        let span = (hi - lo) as usize;
        // what is shown so far, in its places on the range of both (new places at 0)
        let shift = (was - lo) as usize;
        let spread = |v: &[f32]| {
            let mut out = vec![0.0f32; span];
            out[shift..shift + v.len()].copy_from_slice(v);
            out
        };
        self.glide.shown = spread(&self.glide.shown);
        self.glide.between = spread(&self.glide.between);
        self.first = lo;
        let mut goal = vec![0.0f32; span];
        let at = (first - lo) as usize;
        for (g, h) in goal[at..at + heights.len()].iter_mut().zip(heights) {
            *g = if h.is_finite() { *h as f32 } else { 0.0 };
        }
        let moving = self.glide.follow(&goal, dt, false);
        // the bars beyond the new support go once they are down
        let down = |i: usize| self.glide.shown[i] == 0.0 && self.glide.between[i] == 0.0;
        let mut from = 0;
        while from < at && down(from) {
            from += 1;
        }
        let mut to = span;
        while to > at + heights.len() && down(to - 1) {
            to -= 1;
        }
        self.glide.shown = self.glide.shown[from..to].to_vec();
        self.glide.between = self.glide.between[from..to].to_vec();
        self.first = lo + from as i64;
        moving
    }

    /// The bars at these heights at once (a new run, a new window).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn snap(&mut self, first: i64, heights: &[f64]) {
        self.first = first;
        self.glide.snap(&heights.iter().map(|h| if h.is_finite() { *h as f32 } else { 0.0 }).collect::<Vec<_>>());
    }

    /// The k of the first bar shown.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn first(&self) -> i64 {
        self.first
    }

    /// The heights as shown, from k = `first()` (to draw, never to say).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn heights(&self) -> Vec<f64> {
        self.glide.shown.iter().map(|h| *h as f64).collect()
    }

    /// Their running sums as shown, from k = `first()`: the staircase that goes with the
    /// bars of a count's probabilities ([`Plot::staircase`]), gliding with them.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn cumulative(&self) -> Vec<f64> {
        self.glide
            .shown
            .iter()
            .scan(0.0f64, |sum, h| {
                *sum += *h as f64;
                Some(*sum)
            })
            .collect()
    }
}

/// New sample points falling into a histogram at a rate per second of the scene's time:
/// the clock of it, and the drawing of the points on their way. Draw i is made at
/// i / `rate` seconds, falls from the top of the chart for `flight` seconds, and then
/// counts in its bar over the next 1 / `rate` seconds ([`Rain::landing`] counts it in
/// part, so that the bars change in every frame rather than by whole points as they
/// happen to fall into frames); up to `most` draws. All of it by the scene's clock, so
/// it moves evenly at any frame rate and stops while the scene is paused.
///
/// The scene keeps the sample: in each frame, after [`Rain::advance`], it makes draws
/// until it has [`Rain::made`], counts in the histogram those up to [`Rain::landed`]
/// (and the next, in part), and draws the rest with [`Rain::draw`]. `animated()` while
/// [`Rain::busy`].
///
/// ```ignore
/// self.rain.advance(f.dt);
/// while self.sample.len() < self.rain.made() { self.sample.push(law.sample(&mut self.rng)); }
/// // ... the histogram of sample[..rain.landed()], the bars following it ...
/// self.rain.draw(f, &p, &self.sample, |x| bar_top(x), 6.0, DATA);
/// ```
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // (for the scenes on distributions)
pub struct Rain {
    clock: f64,
    rate: f64,
    flight: f64,
    most: usize,
}

impl Default for Rain {
    fn default() -> Self {
        Rain::new(20.0, 0.6, 0)
    }
}

impl Rain {
    /// `rate` draws a second (more than 0), each falling for `flight` seconds, `most`
    /// in all; the clock at 0, where the first draw is made.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn new(rate: f64, flight: f64, most: usize) -> Rain {
        let rate = if rate.is_finite() && rate > 0.0 { rate } else { 1.0 };
        Rain { clock: 0.0, rate, flight: if flight.is_finite() { flight.max(0.0) } else { 0.0 }, most }
    }

    /// The clock `dt` seconds of the scene's time on (`f.dt`), while there is anything
    /// left to make or to land. Says whether there still is.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn advance(&mut self, dt: f32) -> bool {
        if self.busy() && dt.is_finite() {
            self.clock += dt.max(0.0) as f64;
        }
        self.busy()
    }

    /// How many draws should have been made by now.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn made(&self) -> usize {
        ((self.clock * self.rate + 1e-9).floor().max(0.0) as usize).saturating_add(1).min(self.most)
    }

    /// How many have landed, the one landing now counted in part (from 0 to `made()`).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn landing(&self) -> f64 {
        ((self.clock - self.flight) * self.rate).max(0.0).min(self.made() as f64)
    }

    /// How many have landed whole: count `sample[..landed()]` in the histogram (and
    /// `sample[landed()]` in part, by the fraction of `landing()`, for bars that change
    /// smoothly).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn landed(&self) -> usize {
        self.landing().floor() as usize
    }

    /// Still making or landing.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn busy(&self) -> bool {
        self.landing() < self.most as f64
    }

    /// How far draw i has fallen: 0 as it is made, 1 once it has landed.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn fall(&self, i: usize) -> f64 {
        let age = self.clock - i as f64 / self.rate;
        if self.flight > 0.0 {
            (age / self.flight).clamp(0.0, 1.0)
        } else if age >= 0.0 {
            1.0
        } else {
            0.0
        }
    }

    /// From the start again: nothing made yet (the scene clears its sample).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn restart(&mut self) {
        self.clock = 0.0;
    }

    /// A new rate, keeping the count of draws made (those on their way jump to where the
    /// new rate puts them).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn set_rate(&mut self, rate: f64) {
        if rate.is_finite() && rate > 0.0 {
            self.clock *= self.rate / rate;
            self.rate = rate;
        }
    }

    /// A new number of draws in all (more, to go on; fewer, to stop sooner).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn set_most(&mut self, most: usize) {
        self.most = most;
    }

    /// The draws on their way, `values[i]` the value of draw i: each falling at its own x
    /// from the chart's top to the height `land(x)` (the top of its bar; the chart's
    /// units), faster as it goes, as a filled disc `size` pixels across (filled, because
    /// many come and go in a frame: a dot batch would take each for another). At most 60
    /// at a time: at a high rate, one in so many of them.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn draw(&self, f: &mut Frame, p: &Plot, values: &[f64], land: impl Fn(f64) -> f64, size: f32, color: Color) {
        let made = self.made().min(values.len());
        if made == 0 || p.tiny() {
            return;
        }
        let stride = ((self.rate / 60.0).ceil() as usize).max(1);
        let from = (((self.clock - self.flight) * self.rate).floor() + 1.0).max(0.0) as usize;
        let mut i = (made - 1) / stride * stride;
        let mut shown = 0;
        while i >= from && shown < 60 {
            let (x, fall) = (values[i], self.fall(i));
            if fall < 1.0 && x >= p.x[0] && x <= p.x[1] {
                let ground = land(x);
                let ground = if ground.is_finite() { ground.max(p.y[0]).min(p.y[1]) } else { p.y[0] };
                blob(f, p.at(x, p.y[1] + (ground - p.y[1]) * fall * fall), size * 0.5, color);
                shown += 1;
            }
            match i.checked_sub(stride) {
                Some(next) => i = next,
                None => break,
            }
        }
    }
}

// ----- a film clock ----------------------------------------------------------------------

/// The clock of a run played as a film: the place shown (a step, an index into the run:
/// what [`Plot::reveal`] and [`Plot::envelope`] take) goes from 0 to `end` over `seconds`
/// of the scene's time. On a linear clock evenly; on a logarithmic one ([`Film::log`])
/// the place shown is (end + 1)^(t / seconds) − 1, so that the first steps come one by
/// one and each decade of steps takes the same time. It plays, pauses, starts again and
/// comes to rest at the end: `animated()` returns `film.playing` (or'd with whatever else
/// moves), and the scene is redrawn only on demand once it has ended.
///
/// ```ignore
/// let mut film = Film::log(steps as f64, 8.0);
/// film.play();
/// // in the frame:
/// film.advance(f.dt);
/// if plot::button(f, rect, film.word(), 12.0, false) { film.click(); }
/// p.reveal(f, OWN, &run, film.at(), false, 400, 1.8, DATA);
/// ```
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // (for the scenes on distributions)
pub struct Film {
    /// Seconds of the film played, from 0 to its length.
    clock: f64,
    seconds: f64,
    end: f64,
    log: bool,
    /// Playing (else paused, or ended).
    pub playing: bool,
}

impl Default for Film {
    fn default() -> Self {
        Film::new(1.0, 1.0)
    }
}

impl Film {
    /// A film of the places from 0 to `end` over `seconds` on a linear clock, at its
    /// start and not playing. (An `end` or a length that is not a positive number is a
    /// film that is over at once.)
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn new(end: f64, seconds: f64) -> Film {
        let positive = |v: f64| if v.is_finite() && v > 0.0 { v } else { 0.0 };
        Film { clock: 0.0, seconds: positive(seconds), end: positive(end), log: false, playing: false }
    }

    /// The same on a logarithmic clock: each decade of places takes the same time.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn log(end: f64, seconds: f64) -> Film {
        Film { log: true, ..Film::new(end, seconds) }
    }

    /// The clock `dt` seconds of the scene's time on (`f.dt`) while it plays, stopping
    /// at the end. Says whether it still plays.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn advance(&mut self, dt: f32) -> bool {
        if self.playing && dt.is_finite() {
            self.clock = (self.clock + dt.max(0.0) as f64).min(self.seconds);
        }
        if self.ended() {
            self.playing = false;
        }
        self.playing
    }

    /// The place shown, from 0 to `end` (fractional: the picture goes smoothly between
    /// whole steps).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn at(&self) -> f64 {
        if self.seconds <= 0.0 || self.end <= 0.0 {
            return self.end;
        }
        let share = (self.clock / self.seconds).clamp(0.0, 1.0);
        let at = if self.log { (self.end + 1.0).powf(share) - 1.0 } else { self.end * share };
        at.max(0.0).min(self.end)
    }

    /// The share of the film's time gone, from 0 to 1.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn share(&self) -> f64 {
        if self.seconds > 0.0 {
            (self.clock / self.seconds).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// The last place.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn end(&self) -> f64 {
        self.end
    }

    /// Show place `at` (a hand on a slider): the clock goes to where it shows it.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn seek(&mut self, at: f64) {
        if self.end <= 0.0 || self.seconds <= 0.0 || at.is_nan() {
            return;
        }
        let at = at.max(0.0).min(self.end);
        let share = if self.log { (at + 1.0).ln() / (self.end + 1.0).ln() } else { at / self.end };
        self.clock = self.seconds * share.clamp(0.0, 1.0);
    }

    /// A run of a new length, the place shown kept where it can be.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn set_end(&mut self, end: f64) {
        let at = self.at();
        self.end = if end.is_finite() && end > 0.0 { end } else { 0.0 };
        self.seek(at);
    }

    /// Play on from where it is; from the start if it has ended.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn play(&mut self) {
        if self.ended() {
            self.clock = 0.0;
        }
        self.playing = !self.ended();
    }

    /// Stop where it is.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn pause(&mut self) {
        self.playing = false;
    }

    /// Back to the start, playing.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn restart(&mut self) {
        self.clock = 0.0;
        self.playing = !self.ended();
    }

    /// What its button does: pause it while it plays, else play it (from the start
    /// again once it has ended).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn click(&mut self) {
        if self.playing {
            self.pause();
        } else {
            self.play();
        }
    }

    /// What its button says: "❚❚ pause", "▶ again" or "▶ play".
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn word(&self) -> &'static str {
        if self.playing {
            "❚❚ pause"
        } else if self.ended() {
            "▶ again"
        } else {
            "▶ play"
        }
    }

    /// At the end (a film of no length always is).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn ended(&self) -> bool {
        self.end <= 0.0 || self.clock >= self.seconds
    }

    /// Not playing (paused or ended): then it asks for no more frames.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn at_rest(&self) -> bool {
        !self.playing
    }
}

// ----- labels that find room -----------------------------------------------------------

/// The plate a label is drawn on reaches this far beyond its text (as `caption_px` draws it).
const PLATE: Vec2 = Vec2::new(7.0, 3.0);
/// The least room between two plates (pixels).
const LABEL_GAP: f32 = 2.0;
/// How much more room than that a label's own place must have to take it back from the
/// place it was kept in (so that it does not go to and fro between the two).
const ROOMY: f32 = 4.0;
/// The time each of a label's two eases takes (seconds), as `Glide`'s.
const LABEL_EASE: f32 = 0.07;

/// A label of a chart, for [`Labels::place`]: its words (formulas and all) at the
/// screen point `at` with alignment `align`, as `f.text_px` would put them, on a dark
/// plate, in `color`. Add a second place to try with [`Label::or`] (the other side of
/// its point), what it is known by from frame to frame with [`Label::key`], and a thin
/// line to the point it names, drawn when it has had to move away, with
/// [`Label::leader`].
///
/// ```ignore
/// let end = p.at(x_last, y_last);
/// Label::new(end + Vec2::new(-4.0, -4.0), Align2::RIGHT_BOTTOM, "the sample's mean", ESTIMATE)
///     .or(end + Vec2::new(-4.0, 4.0), Align2::RIGHT_TOP)
///     .leader(end)
/// ```
#[derive(Clone, Debug)]
#[allow(dead_code)] // (for the scenes on distributions)
pub struct Label {
    at: Vec2,
    align: Align2,
    text: String,
    color: Color,
    or: Option<(Vec2, Align2)>,
    key: Option<Tag>,
    leader: Option<Vec2>,
}

impl Label {
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn new(at: Vec2, align: Align2, text: impl Into<String>, color: Color) -> Label {
        Label { at, align, text: text.into(), color, or: None, key: None, leader: None }
    }

    /// Another place to try, at the same heights as the first (above and below it), when
    /// there is no room near the first.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn or(mut self, at: Vec2, align: Align2) -> Label {
        self.or = Some((at, align));
        self
    }

    /// What the label is known by from frame to frame (a word, or a word and a number:
    /// `"mean"`, `("tail", 2)`). Without one it is known by its words with the numbers
    /// taken out, so a label whose number changes keeps its place; give a key to labels
    /// whose words change.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn key(mut self, key: impl Into<Tag>) -> Label {
        self.key = Some(key.into());
        self
    }

    /// A thin line from the screen point `to` (what the label names) to the label, seen
    /// when the label has had to move away from it (fading in from 8 pixels away). It is
    /// drawn in every frame, unseen while the label is near, in the batch of the kind
    /// given to `place`, so that the batch keeps its count.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn leader(mut self, to: Vec2) -> Label {
        self.leader = Some(to);
        self
    }
}

/// What a label asks for, measured: its point and alignment, the other place to try,
/// the size of its plate, and what it is known by.
struct Ask {
    at: Vec2,
    align: Align2,
    or: Option<(Vec2, Align2)>,
    plate: Vec2,
    key: String,
}

/// Where a label was put: which of its places (the other one?) and slot (up or down by
/// its heights), its two eases' offsets from its point, and the size of its plate as its
/// leader takes it (which glides too, as the label's number gains or loses a digit).
#[derive(Clone, Debug)]
struct Kept {
    key: String,
    place: (bool, i32),
    between: Vec2,
    drawn: Vec2,
    plate: [Vec2; 2],
}

/// The labels of a chart, each finding room near its point, kept from frame to frame:
/// keep one in the scene for each chart (or for each set of labels that must keep clear
/// of one another). See [`Labels::place`].
#[derive(Clone, Debug, Default)]
#[allow(dead_code)] // (for the scenes on distributions)
pub struct Labels {
    kept: Vec<Kept>,
    rect: Option<Rect>,
    walls: Vec<Rect>,
    gliding: bool,
}

/// How far apart two boxes are: the larger of the gaps across and down, and less than
/// nothing (by the lesser overlap) where they overlap.
fn box_gap(a: Rect, b: Rect) -> f32 {
    let across = (b.0.x - a.1.x).max(a.0.x - b.1.x);
    let down = (b.0.y - a.1.y).max(a.0.y - b.1.y);
    across.max(down)
}

/// A label's words with its numbers taken out (as `eidos motion` compares labels).
fn words_only(text: &str) -> String {
    text.chars().filter(|c| !c.is_ascii_digit() && !matches!(c, '.' | '-' | '−' | '+' | ' ' | '\u{2009}')).collect()
}

impl Labels {
    /// Keep this frame's labels out of a box on the screen too (a key, a button, a mark's
    /// number): call it before `place`, each frame.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn avoid(&mut self, r: Rect) {
        self.walls.push(r);
    }

    /// Whether a label is still gliding to a new place (as `place` last said).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn gliding(&self) -> bool {
        self.gliding
    }

    /// Draw the labels, in `size`, each on a plate inside `within` (the chart's rectangle,
    /// say), clear of one another and of the boxes given to `avoid`, in the order given:
    /// the first have the first choice, so put the most important first. Each takes its
    /// own place when that has room, and moves with its point; failing that, the place it
    /// had last frame, for as long as that has room; failing that, the nearest with room
    /// of its own place and its other ([`Label::or`]), up and down by its height (six
    /// steps each way); failing all, the least crowded of those. Where its place changes
    /// it glides there (two short eases), and so does a label pressed back inside the
    /// chart at its edge, so `eidos motion` sees no hop; and it never flickers between
    /// two places, since it leaves the place it has only for one with clearly more room.
    /// Every label is drawn in every frame (one whose point is not a number unseen, at the
    /// chart's corner), in the order given, so the count `eidos motion` compares stays.
    /// Leaders go in the batch of `kind` (one of its own, or any whose count is fixed:
    /// there is one leader for each label that asks for one, in every frame). Returns
    /// whether a label is still gliding (the
    /// scene is then animated). When the size of `within` changes (a new window), all
    /// are put in their places at once. Costs a measurement of each label (kept by the
    /// frame from one frame to the next) and a few dozen box tests each.
    ///
    /// ```ignore
    /// let labels = vec![
    ///     Label::new(p.at(mean, top) + Vec2::new(4.0, -4.0), Align2::LEFT_BOTTOM, format!("mean ${}$", num_sig(mean, 3)), ESTIMATE),
    ///     Label::new(p.at(x, 0.0) + Vec2::new(0.0, -6.0), Align2::CENTER_BOTTOM, "the tail", ALARM).leader(p.at(x, 0.0)),
    /// ];
    /// self.moving |= self.labels.place(f, p.rect, 11.0, OWN + 4, labels);
    /// ```
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn place(&mut self, f: &mut Frame, within: Rect, size: f32, kind: u8, labels: Vec<Label>) -> bool {
        let mut counted: Vec<(String, usize)> = Vec::new();
        let asks: Vec<Ask> = labels
            .iter()
            .map(|l| {
                let key = match l.key {
                    Some(Tag(name, number)) => format!("\u{1}{name}\u{1}{number}"),
                    None => {
                        let words = words_only(&l.text);
                        let seen = match counted.iter_mut().find(|c| c.0 == words) {
                            Some(c) => {
                                c.1 += 1;
                                c.1
                            }
                            None => {
                                counted.push((words.clone(), 0));
                                0
                            }
                        };
                        format!("{words}\u{1}{seen}")
                    }
                };
                let at = if l.at.is_finite() { l.at } else { within.0 };
                Ask { at, align: l.align, or: l.or.filter(|o| o.0.is_finite()), plate: f.text_size(&l.text, size) + 2.0 * PLATE, key }
            })
            .collect();
        let placed = self.arrange(&asks, within, f.real_dt);
        for (l, (min, plate)) in labels.into_iter().zip(placed) {
            let seen = if l.at.is_finite() { 1.0 } else { 0.0 };
            if let Some(to) = l.leader {
                let line = if to.is_finite() {
                    // from 3 pixels off the point to 1 short of the plate, its ends moving
                    // smoothly however near the plate comes (and meeting at the point)
                    let near = to.max(min).min(min + plate);
                    let away = (near - to).length();
                    let s = ((away - 8.0) / 10.0).clamp(0.0, 1.0) * seen;
                    let (from, end) = if away > 1e-3 { ((3.0 / away).min(0.5), 1.0 - (1.0 / away).min(0.5)) } else { (0.0, 0.0) };
                    [(to.lerp(near, from), s), (to.lerp(near, end), s)]
                } else {
                    [(within.0, 0.0), (within.0, 0.0)]
                };
                line_seen(f, kind, &line, 1.0, faded(l.color, 0.6));
            }
            f.caption_px(min + PLATE, l.text, size, faded(l.color, seen), Align2::LEFT_TOP);
        }
        self.gliding
    }

    /// Where each label's plate goes (its top-left corner) this frame, and the glides
    /// there, `dt` seconds on, with the plate's size as the leader takes it: the choosing
    /// of `place`, without a frame.
    fn arrange(&mut self, asks: &[Ask], within: Rect, dt: f32) -> Vec<(Vec2, Vec2)> {
        let snap = self.rect.is_none_or(|r| ((r.1 - r.0) - (within.1 - within.0)).abs().max_element() > 0.5);
        self.rect = Some(within);
        let ease = 1.0 - (-dt.max(0.0) / LABEL_EASE).exp();
        let (lo, hi) = (within.0 + Vec2::ONE, within.1 - Vec2::ONE);
        let mut taken: Vec<Rect> = std::mem::take(&mut self.walls);
        let mut now: Vec<Kept> = Vec::with_capacity(asks.len());
        let mut out = Vec::with_capacity(asks.len());
        let mut gliding = false;
        for ask in asks {
            // the plate in a place (its own or the other, a slot up or down), pressed inside
            let spot = |(other, slot): (bool, i32)| -> Rect {
                let (at, align) = if other { ask.or.unwrap_or((ask.at, ask.align)) } else { (ask.at, ask.align) };
                let share = |a: egui::Align| match a {
                    egui::Align::Min => 0.0,
                    egui::Align::Center => 0.5,
                    egui::Align::Max => 1.0,
                };
                let text = ask.plate - 2.0 * PLATE;
                let mut min = at - Vec2::new(share(align.x()) * text.x, share(align.y()) * text.y) - PLATE;
                min.y += slot as f32 * (ask.plate.y + LABEL_GAP);
                let fit = |v: f32, lo: f32, hi: f32| if hi >= lo { v.max(lo).min(hi) } else { lo };
                let min = Vec2::new(fit(min.x, lo.x, hi.x - ask.plate.x), fit(min.y, lo.y, hi.y - ask.plate.y));
                (min, min + ask.plate)
            };
            let room = |place: (bool, i32)| taken.iter().map(|t| box_gap(spot(place), *t)).fold(f32::INFINITY, f32::min);
            let kept = if snap { None } else { self.kept.iter().find(|k| k.key == ask.key) };
            let home = (false, 0);
            let mut order = Vec::with_capacity(26);
            for i in 0..13 {
                let slot = if i % 2 == 1 { (i + 1) / 2 } else { -(i / 2) };
                order.push((false, slot));
                if ask.or.is_some() {
                    order.push((true, slot));
                }
            }
            let had = kept.map(|k| if k.place.0 && ask.or.is_none() { (false, k.place.1) } else { k.place });
            let choice = if room(home) >= LABEL_GAP + ROOMY {
                home
            } else if let Some(place) = had.filter(|p| room(*p) >= LABEL_GAP) {
                place
            } else if let Some(place) = order.iter().copied().find(|p| room(*p) >= LABEL_GAP) {
                place
            } else {
                order.iter().copied().fold((home, f32::NEG_INFINITY), |best, p| if room(p) > best.1 { (p, room(p)) } else { best }).0
            };
            let r = spot(choice);
            taken.push(r);
            let goal = r.0 - ask.at;
            // two eases one after the other; exactly there in the end (half a pixel is
            // nothing to glide)
            let mut glide = |was: Option<[Vec2; 2]>, goal: Vec2| match was {
                Some([between, drawn]) if between.is_finite() && drawn.is_finite() => {
                    let between = between + (goal - between) * ease;
                    let drawn = drawn + (between - drawn) * ease;
                    if (goal - between).length() < 0.5 && (goal - drawn).length() < 0.5 {
                        [goal, goal]
                    } else {
                        gliding = true;
                        [between, drawn]
                    }
                }
                _ => [goal, goal],
            };
            let [between, drawn] = glide(kept.map(|k| [k.between, k.drawn]), goal);
            let plate = glide(kept.map(|k| k.plate), ask.plate);
            now.push(Kept { key: ask.key.clone(), place: choice, between, drawn, plate });
            out.push((ask.at + drawn, plate[1]));
        }
        self.kept = now;
        self.gliding = gliding;
        out
    }
}

// ----- axes whose ranges glide, and logarithmic axes ----------------------------------

/// The ticks of an axis whose range moves, kept from frame to frame: keep one in the
/// scene for each such axis (a `Default` one draws a still axis just as well). The ticks
/// are those of `goal`, the range the axis is gliding to (pass the chart's own range for
/// one that is still), so that they stay the same through the glide and move with it
/// instead of being chosen afresh in every frame, which makes them jump. Those of the
/// goal beyond the range shown wait unseen at the axis's end (fading as they reach it),
/// so the batch of axes keeps its count and `eidos motion` sees neither a jump nor a
/// stall. And their spacing holds while it stays between about two thirds and three
/// times what a fresh choice would give: a range dragged back and forth across the
/// point where the spacing would change does not flicker between two spacings. With
/// `grid` ([`Axis::with_grid`]), faint lines across the chart at the named ticks.
///
/// Linear axes ([`Axis::x`], [`Axis::y`]) are named with [`Ticks::label`];
/// logarithmic ones ([`Axis::log_x`], [`Axis::log_y`]), for a chart whose range is in
/// log₁₀ of the values, at the powers of ten, with 2 and 5 between when there is room
/// ([`log_ticks`], named by [`log_name`]). Where things go, as [`Plot::x_axis`] and
/// [`Plot::y_axis`] put them.
///
/// ```ignore
/// // in the scene: `axis: [Axis; 2]`; in the frame, with p's range gliding to goal's:
/// self.axis[0].x(f, &p, goal.x, "k", 11.0);
/// self.axis[1].log_y(f, &p, goal.y, r"$P(X \ge k)$", 11.0);
/// ```
#[derive(Clone, Copy, Debug, Default)]
#[allow(dead_code)] // (for the scenes on distributions)
pub struct Axis {
    /// The spacing of a linear axis's ticks, and every how many decades a logarithmic
    /// one names, as last chosen.
    step: f64,
    every: i32,
    /// Faint lines across the chart at the named ticks.
    pub grid: bool,
}

/// A tick of a logarithmic axis: where (log₁₀ of the value) and whether it is named.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)] // (for the scenes on distributions)
pub struct LogTick {
    pub at: f64,
    pub named: bool,
}

/// log₁₀ 2: how far apart 1 and 2 (and 5 and 10) are on a logarithmic axis.
const LOG_TWO: f64 = std::f64::consts::LOG10_2;
/// log₁₀ (10/9): how far apart 9 and 10 are, the closest of 1 to 10.
const LOG_NINE: f64 = 0.045_757_490_560_675_13;
/// Every how many decades a logarithmic axis may name.
const EVERY: [i32; 13] = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000];

/// Whether a logarithmic axis from 10^lo to 10^hi names its ticks as powers of ten
/// (`10^{-6}`) rather than as numbers (`0.001`, `1 000`): when it reaches below a
/// thousandth or above ten thousand.
fn log_powers(lo: f64, hi: f64) -> bool {
    lo < -3.05 || hi > 4.05
}

/// The first of `EVERY` (or beyond it, a round number) that names decades at least
/// `apart` pixels apart, `per` pixels to a decade.
fn every_for(per: f32, apart: f32) -> i32 {
    EVERY.into_iter().find(|&k| k as f32 * per >= apart).unwrap_or_else(|| round_step((apart / per.max(1e-9)) as f64).min(1e9) as i32)
}

/// The ticks of a logarithmic axis from 10^lo to 10^hi drawn `pixels` long (`per`
/// pixels to a decade), naming every `every`-th decade, the named ones at least `apart`
/// pixels apart (see [`log_ticks`]).
fn log_ticks_with(lo: f64, hi: f64, pixels: f32, apart: f32, every: i32) -> Vec<LogTick> {
    let mut out = Vec::new();
    let per = pixels / (hi - lo) as f32;
    if !(lo.is_finite() && hi.is_finite() && hi > lo && hi - lo <= 1e5 && per.is_finite() && per > 0.0) {
        return out;
    }
    let every = every.max(1);
    // (named twos and fives as powers of ten are long: they need twice the room)
    let apart_leads = if log_powers(lo, hi) { 2.0 * apart } else { apart } as f64;
    let per64 = per as f64;
    const ALL: [f64; 9] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    // the leads named (beyond 1) and the leads only marked, by how much room there is
    let (named, marks): (&[f64], &[f64]) = if every > 1 {
        (&[], &[])
    } else if per64 * LOG_NINE >= apart_leads {
        (&ALL[1..], &[])
    } else if per64 * LOG_TWO >= apart_leads {
        (&[2.0, 5.0], if per64 * LOG_NINE >= 3.5 { &[3.0, 4.0, 6.0, 7.0, 8.0, 9.0] } else { &[] })
    } else if per64 * LOG_NINE >= 3.5 {
        (&[], &ALL[1..])
    } else if per64 * LOG_TWO >= 5.0 {
        (&[], &[2.0, 5.0])
    } else {
        (&[], &[])
    };
    // the decades not named still get a mark where there is room for one
    let decade_marks = every > 1 && per >= 4.0;
    let step = if every == 1 || decade_marks { 1 } else { every as i64 };
    let (first, last) = (lo.floor() as i64, hi.ceil() as i64);
    let mut d = first.div_euclid(step) * step;
    while d <= last && out.len() < 600 {
        let mut leads: Vec<(f64, bool)> = Vec::with_capacity(10);
        if d.rem_euclid(every as i64) == 0 {
            leads.push((1.0, true));
        } else if decade_marks {
            leads.push((1.0, false));
        }
        leads.extend(named.iter().map(|l| (*l, true)));
        leads.extend(marks.iter().map(|l| (*l, false)));
        leads.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (lead, is_named) in leads {
            let at = d as f64 + lead.log10();
            if at >= lo - 1e-9 && at <= hi + 1e-9 {
                out.push(LogTick { at, named: is_named });
            }
        }
        d += step;
    }
    // a range under a decade with fewer than two named ticks in it: round numbers of the
    // values themselves, at least `apart` pixels apart where they are closest (at the top)
    if hi - lo < 1.0 && out.iter().filter(|t| t.named).count() < 2 {
        let (bottom, top) = (10f64.powf(lo), 10f64.powf(hi));
        let t = Ticks::stepped(bottom, top, round_step(top * (10f64.powf(apart as f64 / per64) - 1.0)));
        out = t.values().filter(|v| *v > 0.0).map(|v| LogTick { at: v.log10(), named: true }).collect();
    }
    out
}

/// The ticks of a logarithmic axis from 10^`lo` to 10^`hi` (the range in log₁₀ of the
/// values, as the chart has it), drawn `pixels` long, the named ones at least `apart`
/// pixels apart (46 across, the text's size and 9 up suit most labels): each power of
/// ten, named; where there is room, 2 and 5 between, named, or failing that marked
/// (and every one of 2 to 9 marked where there is room for that); where the decades are
/// too close to name each, every 2nd, 3rd, 5th, 10th, ... named and the rest marked;
/// and over a range under a decade with too few of those in it, round numbers of the
/// values themselves. In order, at most 600. Name them with [`log_name`].
///
/// ```ignore
/// for t in plot::log_ticks(p.y[0], p.y[1], p.height(), 20.0) { /* t.at, t.named */ }
/// ```
#[allow(dead_code)] // (for the scenes on distributions)
pub fn log_ticks(lo: f64, hi: f64, pixels: f32, apart: f32) -> Vec<LogTick> {
    log_ticks_with(lo, hi, pixels, apart, every_for(pixels / (hi - lo) as f32, apart))
}

/// A tick of a logarithmic axis at log₁₀ value `at`, as it is written: with `powers`, a
/// power of ten in a formula (`$10^{-6}$`, `$10^{0}$`); without, the number (`0.001`,
/// `1`, `1 000`); and a tick between the powers (2, 5, a round number of a short range)
/// as its number, in a formula where that is a power of ten (`$2 \times 10^{-6}$`). An
/// axis decides `powers` once for all its ticks: [`Axis`] writes powers when its range
/// reaches below a thousandth or beyond ten thousand.
///
/// ```ignore
/// f.text_px(at, plot::log_name(t.at, true), 11.0, pal::DIM, Align2::RIGHT_CENTER);   // $10^{-6}$
/// ```
#[allow(dead_code)] // (for the scenes on distributions)
pub fn log_name(at: f64, powers: bool) -> String {
    if !at.is_finite() {
        return "?".to_string();
    }
    let d = at.round();
    if powers && (at - d).abs() < 1e-9 {
        return format!("$10^{{{}}}$", d as i64);
    }
    in_dollars(num_short(10f64.powf(at), 6))
}

impl Axis {
    /// An axis with faint lines across the chart at its named ticks (`Axis::default()`
    /// has none).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn with_grid() -> Axis {
        Axis { grid: true, ..Default::default() }
    }

    /// The axis along the bottom of `p`: its line, the ticks of the x range `goal` and
    /// their numbers, and its name under the middle (`""` for none).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn x(&mut self, f: &mut Frame, p: &Plot, goal: [f64; 2], name: &str, size: f32) {
        if p.tiny() {
            return;
        }
        let [lo, hi] = range_or(goal, p.x);
        let ticks = self.held(lo, hi, p.width());
        let list = ticks.values().map(|v| (v, Some(ticks.label(v)))).collect();
        self.draw(f, p, true, list, name, size);
    }

    /// The axis up the left of `p`, with the ticks of the y range `goal`, and its name
    /// above its top (`""` for none).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn y(&mut self, f: &mut Frame, p: &Plot, goal: [f64; 2], name: &str, size: f32) {
        if p.tiny() {
            return;
        }
        let [lo, hi] = range_or(goal, p.y);
        let ticks = self.held(lo, hi, p.height() * 1.6);
        let list = ticks.values().map(|v| (v, Some(ticks.label(v)))).collect();
        self.draw(f, p, false, list, name, size);
    }

    /// The axis along the bottom of `p`, whose x range is in log₁₀ of the values, with
    /// the ticks of `goal` (log₁₀ too).
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn log_x(&mut self, f: &mut Frame, p: &Plot, goal: [f64; 2], name: &str, size: f32) {
        if p.tiny() {
            return;
        }
        let [lo, hi] = range_or(goal, p.x);
        let list = self.held_log(lo, hi, p.width(), 46.0);
        self.draw(f, p, true, list, name, size);
    }

    /// The axis up the left of `p`, whose y range is in log₁₀ of the values, with the
    /// ticks of `goal` (log₁₀ too): a survival function down to 10⁻¹², say.
    #[allow(dead_code)] // (for the scenes on distributions)
    pub fn log_y(&mut self, f: &mut Frame, p: &Plot, goal: [f64; 2], name: &str, size: f32) {
        if p.tiny() {
            return;
        }
        let [lo, hi] = range_or(goal, p.y);
        let list = self.held_log(lo, hi, p.height(), size + 9.0);
        self.draw(f, p, false, list, name, size);
    }

    /// The ticks of a linear range, their spacing held while it stays fit (the spacing
    /// in the pixels `Ticks::of` counts: about 60 to a tick).
    fn held(&mut self, lo: f64, hi: f64, pixels: f32) -> Ticks {
        let apart = |step: f64| pixels * (step / (hi - lo)) as f32;
        if !(self.step > 0.0 && (42.0..=168.0).contains(&apart(self.step))) {
            self.step = round_step((hi - lo) / (pixels as f64 / 60.0).max(1.0));
        }
        Ticks::stepped(lo, hi, self.step)
    }

    /// The ticks of a logarithmic range and their names, every how many decades are
    /// named held while that stays fit.
    fn held_log(&mut self, lo: f64, hi: f64, pixels: f32, apart: f32) -> Vec<(f64, Option<String>)> {
        let per = pixels / (hi - lo) as f32;
        let fits = |k: i32| k >= 1 && k as f32 * per >= 0.9 * apart && (k == 1 || k as f32 * per <= 4.2 * apart);
        if !fits(self.every) {
            self.every = every_for(per, apart);
        }
        let powers = log_powers(lo, hi);
        log_ticks_with(lo, hi, pixels, apart, self.every).into_iter().map(|t| (t.at, t.named.then(|| log_name(t.at, powers)))).collect()
    }

    /// An axis's line, ticks (named or only marked), grid and name; the ticks beyond the
    /// range shown unseen at its end.
    fn draw(&self, f: &mut Frame, p: &Plot, across: bool, ticks: Vec<(f64, Option<String>)>, name: &str, size: f32) {
        let (min, max) = p.rect;
        if across {
            line_of(f, AXES, Vec2::new(min.x, max.y), max, 1.0, pal::DIM.a(0.8));
        } else {
            line_of(f, AXES, min, Vec2::new(min.x, max.y), 1.0, pal::DIM.a(0.8));
        }
        // (a logarithmic axis by its place among the decades it may name every so many of)
        let rung = if self.every > 0 { EVERY.iter().position(|&k| k == self.every).map_or(self.every as i64, |i| i as i64) } else { rung_of(self.step) };
        spacing_mark(f, AXES, rung);
        // where the last number written ends, so that the next does not run into it
        let mut clear = if across { f32::NEG_INFINITY } else { f32::INFINITY };
        for (v, text) in ticks {
            let (along, lo, hi) = if across { (p.px_x(v), min.x, max.x) } else { (p.px_y(v), min.y, max.y) };
            let beyond = (lo - along).max(along - hi).max(0.0);
            let seen = if along.is_finite() { (1.0 - beyond / 6.0).clamp(0.0, 1.0) } else { 0.0 };
            let at = if along.is_finite() { along.max(lo).min(hi) } else { lo };
            let long = if text.is_some() { 4.0 } else { 2.0 };
            let (mark, line, label) = if across {
                ((Vec2::new(at, max.y), Vec2::new(at, max.y + long)), (Vec2::new(at, min.y), Vec2::new(at, max.y)), Vec2::new(at, max.y + 6.0))
            } else {
                ((Vec2::new(min.x - long, at), Vec2::new(min.x, at)), (Vec2::new(min.x, at), Vec2::new(max.x, at)), Vec2::new(min.x - 6.0, at))
            };
            line_of(f, AXES, mark.0, mark.1, 1.0, pal::DIM.a(0.8 * seen));
            if self.grid && text.is_some() {
                line_of(f, AXES, line.0, line.1, 1.0, pal::DIM.a(0.12 * seen));
            }
            if let Some(text) = text {
                let fits = if across {
                    let half = 0.5 * f.text_size(&text, size).x;
                    let fits = at - half >= clear + 4.0;
                    if fits && seen > 0.0 {
                        clear = at + half;
                    }
                    fits
                } else {
                    let fits = at <= clear - (size + 2.0);
                    if fits && seen > 0.0 {
                        clear = at;
                    }
                    fits
                };
                let alpha = if fits { seen } else { 0.0 };
                let align = if across { Align2::CENTER_TOP } else { Align2::RIGHT_CENTER };
                f.text_px(label, text, size, pal::DIM.a(alpha), align);
            }
        }
        if !name.is_empty() {
            if across {
                f.text_px(Vec2::new((min.x + max.x) * 0.5, max.y + 8.0 + size), name, size, pal::DIM, Align2::CENTER_TOP);
            } else {
                f.text_px(Vec2::new(min.x - 30.0, min.y - 6.0), name, size, pal::DIM, Align2::LEFT_BOTTOM);
            }
        }
    }
}

/// A round spacing's place on the ladder 1, 2, 5, 10, 20, ... (0, 1, 2, 3, 4, ...).
fn rung_of(step: f64) -> i64 {
    if step > 0.0 && step.is_finite() {
        (step.log10() * 3.0).round() as i64
    } else {
        0
    }
}

/// One unseen point more in the batch of `kind` for every other rung of spacing (at the
/// top-left corner of the view): a change of spacing then changes the batch's count, and
/// `eidos motion` does not take the tick that now stands for 20 for the one that stood
/// for 10 and jumped (which it would where both spacings give as many ticks).
fn spacing_mark(f: &mut Frame, kind: u8, rung: i64) {
    if rung.rem_euclid(2) == 1 {
        let corner = f.hud(Vec2::ZERO);
        apart(f, kind, false).segment(corner, corner, 1.0, Color::CLEAR);
    }
}

/// `goal` in order, or `own` where it is not a range.
fn range_or(goal: [f64; 2], own: [f64; 2]) -> [f64; 2] {
    let [a, b] = goal;
    if a.is_finite() && b.is_finite() && a != b {
        [a.min(b), a.max(b)]
    } else {
        own
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_round_and_inside() {
        let t = Ticks::of(-0.3, 2.2, 300.0);
        let v: Vec<f64> = t.values().collect();
        assert_eq!(t.step, 0.5);
        assert_eq!(v, vec![0.0, 0.5, 1.0, 1.5, 2.0]);
        assert_eq!(t.name(1.5), "1.5");
        assert_eq!(Ticks::of(0.0, 100.0, 240.0).name(50.0), "50");
        // a range that ends on a tick keeps it, and a step of a tenth is written with one decimal
        let unit = Ticks::of(0.0, 1.0, 300.0);
        assert_eq!(unit.values().map(|v| unit.name(v)).collect::<Vec<_>>(), vec!["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"]);
        let tenths = Ticks::of(0.0, 0.5, 300.0);
        assert_eq!(tenths.values().map(|v| tenths.name(v)).collect::<Vec<_>>(), vec!["0.0", "0.1", "0.2", "0.3", "0.4", "0.5"]);
        assert_eq!(Ticks::of(1.0, 1.0, 240.0).values().count(), 0);
        assert_eq!(Ticks::of(0.0, f64::NAN, 240.0).values().count(), 0);
    }

    #[test]
    fn a_plot_puts_values_where_its_ranges_say() {
        let p = Plot::new((Vec2::new(100.0, 50.0), Vec2::new(300.0, 150.0)), [0.0, 4.0], [0.0, 1.0]);
        assert_eq!(p.at(0.0, 0.0), Vec2::new(100.0, 150.0));
        assert_eq!(p.at(4.0, 1.0), Vec2::new(300.0, 50.0));
        assert!((p.x_at(200.0) - 2.0).abs() < 1e-9 && (p.y_at(100.0) - 0.5).abs() < 1e-9);
        // a range that is no range is still drawable
        let q = Plot::new(p.rect, [2.0, 2.0], [f64::NAN, 1.0]);
        assert!(q.at(2.0, 0.5).is_finite());
    }

    #[test]
    fn a_line_is_cut_at_the_edge_of_its_chart() {
        let r = (Vec2::new(0.0, 0.0), Vec2::new(10.0, 10.0));
        let near = |a: Vec2, b: Vec2| (a - b).length() < 0.6;
        // up and out through the top, and back in: two pieces
        let cut = clip(&[Vec2::new(0.0, 5.0), Vec2::new(4.0, -5.0), Vec2::new(8.0, 5.0)], r);
        assert_eq!(cut.len(), 5, "{cut:?}");
        assert_eq!(cut[0], Vec2::new(0.0, 5.0));
        assert!(near(cut[1], Vec2::new(2.0, 0.0)) && cut[2].is_nan() && near(cut[3], Vec2::new(6.0, 0.0)), "{cut:?}");
        assert_eq!(cut[4], Vec2::new(8.0, 5.0));
        // wholly outside: nothing to draw
        assert!(clip(&[Vec2::new(-5.0, -5.0), Vec2::new(-1.0, -9.0)], r).is_empty());
        // both ends outside and the middle inside: the part inside is kept
        let across = clip(&[Vec2::new(-10.0, 5.0), Vec2::new(20.0, 5.0)], r);
        assert_eq!(across.len(), 2, "{across:?}");
        assert!(near(across[0], Vec2::new(0.0, 5.0)) && near(across[1], Vec2::new(10.0, 5.0)), "{across:?}");
        // a line wholly inside comes through as it is, with no breaks
        let inside = [Vec2::new(1.0, 1.0), Vec2::new(5.0, 9.0), Vec2::new(9.0, 2.0)];
        assert_eq!(clip(&inside, r), inside.to_vec());
        // a break in the line stays a break
        let broken = clip(&[Vec2::new(1.0, 1.0), Vec2::new(2.0, 2.0), Vec2::NAN, Vec2::new(3.0, 3.0), Vec2::new(4.0, 4.0)], r);
        assert_eq!(broken.iter().filter(|p| p.is_nan()).count(), 1, "{broken:?}");
        assert_eq!(broken.len(), 5);
    }

    #[test]
    fn a_glide_arrives_exactly_and_then_rests() {
        let mut g = Glide::default();
        assert!(!g.follow(&[1.0, 2.0], 0.016, false));
        assert_eq!(g.shown, vec![1.0, 2.0]);
        let mut frames = 0;
        while g.follow(&[3.0, 2.0], 1.0 / 60.0, false) {
            frames += 1;
            assert!(g.get(0) > 1.0 && g.get(0) < 3.0);
            assert!(frames < 200);
        }
        assert!(frames > 5);
        assert_eq!(g.shown, vec![3.0, 2.0]);
        // a longer list keeps what it had
        g.follow(&[3.0, 2.0, 7.0], 0.016, true);
        assert_eq!(g.shown, vec![3.0, 2.0, 7.0]);
        // large numbers arrive too, at every display rate (they once stalled a few
        // steps of f32 short and kept the scene moving for ever)
        for hz in [60.0, 75.0, 120.0, 144.0, 240.0] {
            for (from, to) in [(900.0, 1000.0), (200.0, 260.0), (0.0, 123_456.0), (1e6, 1.0)] {
                let mut g = Glide::default();
                g.snap(&[from]);
                let mut frames = 0;
                while g.follow(&[to], 1.0 / hz, false) {
                    frames += 1;
                    assert!(frames < 5000, "{from} to {to} at {hz} Hz never arrives");
                }
                assert_eq!(g.shown, vec![to]);
            }
        }
    }

    /// The newer axes' numbers: the digits the spacing needs, thousands apart, powers of
    /// ten in a formula where the spacing is tiny or the value huge.
    #[test]
    fn tick_labels_say_what_their_spacing_needs() {
        // (a space between two digits is a thin one)
        let thin = |s: &str| {
            let c: Vec<char> = s.chars().collect();
            (0..c.len())
                .map(|i| if c[i] == ' ' && i > 0 && c[i - 1].is_ascii_digit() && c.get(i + 1).is_some_and(|d| d.is_ascii_digit()) { '\u{2009}' } else { c[i] })
                .collect::<String>()
        };
        let cases = [
            (0.5, 0.1, "0.5"),
            (1.0, 0.2, "1.0"),
            (0.1 * 3.0, 0.1, "0.3"),
            (0.25, 0.05, "0.25"),
            (40.0, 20.0, "40"),
            (1500.0, 500.0, "1 500"),
            (-2.0, 0.5, "−2.0"),
            (1e-17, 0.1, "0"),
            (6e-5, 2e-5, r"$6 \times 10^{-5}$"),
            (1e-4, 5e-5, r"$1.0 \times 10^{-4}$"),
            (2e6, 1e6, r"$2 \times 10^{6}$"),
        ];
        for (v, step, want) in cases {
            assert_eq!(Ticks::stepped(0.0, 1.0, step).label(v), thin(want), "{v} with ticks {step} apart");
        }
        let t = Ticks::stepped(-0.3, 2.2, 0.5);
        assert_eq!(t.values().collect::<Vec<_>>(), vec![0.0, 0.5, 1.0, 1.5, 2.0]);
        assert_eq!(Ticks::stepped(0.0, 1.0, 0.0).values().count(), 0);
        assert_eq!(Ticks::stepped(0.0, 1e9, 1.0).values().count(), 61);
    }

    /// Logarithmic ticks for a table of ranges, from under a decade to over thirty: in
    /// order, inside the range, the named ones far enough apart, the powers of ten where
    /// there is room for them, and something named in every range.
    #[test]
    fn logarithmic_ticks_fit_their_range() {
        let named = |t: &[LogTick]| t.iter().filter(|t| t.named).map(|t| t.at).collect::<Vec<_>>();
        let close = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9);
        // three decades over 300 pixels: each decade named, 2 to 9 marked
        let t = log_ticks(0.0, 3.0, 300.0, 46.0);
        assert!(close(&named(&t), &[0.0, 1.0, 2.0, 3.0]), "{t:?}");
        assert_eq!(t.len(), 4 + 3 * 8);
        // with room for them, 2 and 5 named too
        let t = log_ticks(0.0, 1.0, 400.0, 46.0);
        assert!(close(&named(&t), &[0.0, LOG_TWO, 5f64.log10(), 1.0]), "{t:?}");
        // under a decade, between 2 and 6: 2 and 5 named
        let t = log_ticks(0.2, 0.8, 300.0, 46.0);
        assert!(close(&named(&t), &[LOG_TWO, 5f64.log10()]), "{t:?}");
        // a sliver of a decade, 2.51 to 2.82: round numbers of the values themselves
        let t = log_ticks(0.4, 0.45, 300.0, 46.0);
        let values: Vec<f64> = named(&t).iter().map(|a| 10f64.powf(*a)).collect();
        assert!(values.len() >= 3 && values.iter().all(|v| (v * 20.0 - (v * 20.0).round()).abs() < 1e-6), "{values:?}");
        // thirty-two decades over 300 pixels: every fifth named, each marked
        let t = log_ticks(-30.0, 2.0, 300.0, 46.0);
        assert!(close(&named(&t), &[-30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0]), "{t:?}");
        assert_eq!(t.len(), 33);
        // six hundred decades: every hundredth, nothing else
        let t = log_ticks(-300.0, 300.0, 300.0, 46.0);
        assert!(close(&named(&t), &[-300.0, -200.0, -100.0, 0.0, 100.0, 200.0, 300.0]), "{t:?}");
        // survival down to 10^-12 up a short axis: named at least `apart` apart
        for (lo, hi, pixels) in [(-12.0, 0.0, 180.0), (-6.3, 0.2, 240.0), (-1.0, 4.5, 90.0), (0.0, 0.3, 500.0), (-3.0, 3.0, 60.0)] {
            let t = log_ticks(lo, hi, pixels, 20.0);
            let at = named(&t);
            assert!(!at.is_empty(), "{lo}..{hi}: {t:?}");
            assert!(t.windows(2).all(|w| w[0].at < w[1].at) && t.iter().all(|t| t.at >= lo - 1e-9 && t.at <= hi + 1e-9), "{lo}..{hi}: {t:?}");
            let per = pixels as f64 / (hi - lo);
            assert!(at.windows(2).all(|w| (w[1] - w[0]) * per >= 20.0 - 1e-6), "{lo}..{hi}: {at:?}");
        }
        for (lo, hi) in [(1.0, 1.0), (2.0, 1.0), (f64::NAN, 1.0), (0.0, f64::INFINITY), (-1e9, 1e9)] {
            assert!(log_ticks(lo, hi, 300.0, 46.0).is_empty(), "{lo}..{hi}");
        }
        // their names
        // (a space between two digits is a thin one)
        let thin = |s: &str| {
            let c: Vec<char> = s.chars().collect();
            (0..c.len())
                .map(|i| if c[i] == ' ' && i > 0 && c[i - 1].is_ascii_digit() && c.get(i + 1).is_some_and(|d| d.is_ascii_digit()) { '\u{2009}' } else { c[i] })
                .collect::<String>()
        };
        assert_eq!(log_name(0.0, false), "1");
        assert_eq!(log_name(3.0, false), thin("1 000"));
        assert_eq!(log_name(-2.0, false), "0.01");
        assert_eq!(log_name(LOG_TWO, false), "2");
        assert_eq!(log_name(5f64.log10() - 2.0, false), "0.05");
        assert_eq!(log_name(-3.0, true), "$10^{-3}$");
        assert_eq!(log_name(0.0, true), "$10^{0}$");
        assert_eq!(log_name(LOG_TWO - 6.0, true), r"$2 \times 10^{-6}$");
        assert!(!log_powers(-3.0, 4.0) && log_powers(-12.0, 0.0) && log_powers(0.0, 6.0));
    }

    /// An axis holds its spacing while its range is dragged back and forth across the
    /// point where a fresh choice would change it, and changes it once it is clearly
    /// too close or too far.
    #[test]
    fn an_axis_keeps_its_spacing() {
        let mut axis = Axis::default();
        let first = axis.held(0.0, 10.0, 300.0).step;
        assert_eq!(first, 2.0);
        // a fresh choice for any of these would be 5 apart; held, they stay 2 apart
        for hi in [12.0, 12.6, 13.0, 12.4, 12.7, 13.5] {
            assert_eq!(axis.held(0.0, hi, 300.0).step, 2.0, "0 to {hi}");
            assert_eq!(Ticks::of(0.0, hi, 300.0).step, 5.0);
        }
        // far too close at 0 to 40 (15 pixels apart): a new spacing
        assert!(axis.held(0.0, 40.0, 300.0).step > 2.0);
        // and the same for the decades a logarithmic one names
        let mut log = Axis::default();
        let names = |list: &[(f64, Option<String>)]| list.iter().filter(|t| t.1.is_some()).count();
        let a = log.held_log(-30.0, 0.0, 300.0, 46.0);
        assert_eq!((log.every, names(&a)), (5, 7));
        assert_eq!(log.held_log(-33.0, 0.0, 300.0, 46.0).len(), log_ticks_with(-33.0, 0.0, 300.0, 46.0, 5).len());
        assert_eq!(log.every, 5);
    }

    /// The label placer: labels all wanting the same place end up apart, all inside the
    /// chart; a label whose point moves a little moves with it, keeping its place; one
    /// pushed out of its place glides to the new one and arrives; and none goes back
    /// and forth while the picture holds still.
    #[test]
    fn labels_find_room_and_keep_it() {
        let within = (Vec2::new(100.0, 50.0), Vec2::new(500.0, 350.0));
        let ask = |at: Vec2, key: &str| Ask {
            at,
            align: Align2::LEFT_BOTTOM,
            or: Some((at + Vec2::new(0.0, 8.0), Align2::LEFT_TOP)),
            plate: Vec2::new(90.0, 20.0),
            key: key.to_string(),
        };
        let boxes = |mins: &[Vec2]| mins.iter().map(|m| (*m, *m + Vec2::new(90.0, 20.0))).collect::<Vec<Rect>>();
        let clear_and_inside = |rects: &[Rect]| {
            for (i, a) in rects.iter().enumerate() {
                assert!(a.0.x >= within.0.x && a.0.y >= within.0.y && a.1.x <= within.1.x && a.1.y <= within.1.y, "{a:?} leaves the chart");
                for b in &rects[..i] {
                    assert!(box_gap(*a, *b) >= LABEL_GAP - 1e-3, "{a:?} and {b:?} overlap");
                }
            }
        };
        let mut labels = Labels::default();
        let crowd: Vec<Ask> = (0..6).map(|k| ask(Vec2::new(300.0, 200.0), ["a", "b", "c", "d", "e", "f"][k])).collect();
        let corners = |placed: Vec<(Vec2, Vec2)>| placed.into_iter().map(|p| p.0).collect::<Vec<Vec2>>();
        let first = corners(labels.arrange(&crowd, within, 1.0 / 60.0));
        clear_and_inside(&boxes(&first));
        // the first has its own place
        assert_eq!(first[0], Vec2::new(300.0 - 7.0, 200.0 - 20.0 + 3.0));
        // near the corner too: pressed inside, still apart
        let corner: Vec<Ask> = (0..4).map(|k| ask(Vec2::new(495.0, 52.0), ["a", "b", "c", "d"][k])).collect();
        let mut fresh = Labels::default();
        clear_and_inside(&boxes(&corners(fresh.arrange(&corner, within, 1.0 / 60.0))));
        // their points move a little, all alike: each keeps its place, carried along
        let moved: Vec<Ask> = crowd.iter().map(|a| ask(a.at + Vec2::new(3.0, -2.0), &a.key)).collect();
        let again = corners(labels.arrange(&moved, within, 1.0 / 60.0));
        for (a, b) in first.iter().zip(&again) {
            assert!((*b - *a - Vec2::new(3.0, -2.0)).length() < 1e-4, "{a} went to {b}");
        }
        assert!(!labels.gliding);
        // a label kept away from its place by another: when the other leaves, it glides
        // home (no hop: never more than a fifth of the way in a frame) and arrives
        let mut two = Labels::default();
        let p = Vec2::new(300.0, 200.0);
        let pair = |q: Vec2| vec![ask(q, "first"), ask(p, "second")];
        let start = two.arrange(&pair(p), within, 1.0 / 60.0)[1].0;
        let home = two.arrange(&[ask(p, "second")], within, 1.0 / 60.0)[0].0;
        assert!(two.gliding && (home - start).length() < 0.25 * (Vec2::new(293.0, 183.0) - start).length() + 1e-3);
        let mut last = home;
        let mut frames = 0;
        loop {
            let now = two.arrange(&[ask(p, "second")], within, 1.0 / 60.0)[0].0;
            assert!((now - last).length() < 6.0, "a hop from {last} to {now}");
            last = now;
            frames += 1;
            if !two.gliding {
                break;
            }
            assert!(frames < 120);
        }
        assert_eq!(last, Vec2::new(293.0, 183.0));
        // holding still, nothing changes from frame to frame
        let mut still = Labels::default();
        let many: Vec<Ask> = (0..5).map(|k| ask(Vec2::new(150.0 + 40.0 * k as f32, 200.0 + 3.0 * k as f32), ["v", "w", "x", "y", "z"][k])).collect();
        let mut was = corners(still.arrange(&many, within, 1.0 / 60.0));
        for _ in 0..30 {
            let now = corners(still.arrange(&many, within, 1.0 / 60.0));
            if !still.gliding {
                assert_eq!(now, was);
            }
            was = now;
        }
        assert!(!still.gliding);
        // a new window: everything put in place at once
        let wide = (Vec2::new(100.0, 50.0), Vec2::new(700.0, 350.0));
        still.arrange(&many, wide, 1.0 / 60.0);
        assert!(!still.gliding);
        assert_eq!(words_only("floor 0.0129"), words_only("floor 0.130"));
        assert_ne!(words_only("$x_1$"), words_only("$y_1$"));
    }

    /// The fixed-count lines: as many points as asked whatever the data, through the
    /// data's ends, the parts beyond the chart unseen against its edge, a gap unseen.
    #[test]
    fn fixed_count_lines_keep_their_count() {
        let rect = (Vec2::new(0.0, 0.0), Vec2::new(100.0, 100.0));
        let line = |pts: &[Vec2]| pts.iter().map(|p| (*p, 1.0)).collect::<Vec<Seen>>();
        let on_edge = |p: Vec2| p.x >= -0.5 && p.y >= -0.5 && p.x <= 100.5 && p.y <= 100.5;
        for n in [2, 3, 50, 301] {
            // a short line, a long one, one that leaves and comes back, one wholly outside
            let inside = even(&line(&[Vec2::new(10.0, 10.0), Vec2::new(90.0, 80.0)]), rect, n);
            assert_eq!(inside.len(), n);
            assert_eq!((inside[0].0, inside[n - 1].0), (Vec2::new(10.0, 10.0), Vec2::new(90.0, 80.0)));
            assert!(inside.iter().all(|p| p.1 == 1.0));
            let many: Vec<Vec2> = (0..=1000).map(|i| Vec2::new(i as f32 * 0.1, 50.0 + 30.0 * (i as f32 * 0.05).sin())).collect();
            let long = even(&line(&many), rect, n);
            assert_eq!(long.len(), n);
            assert_eq!((long[0].0, long[n - 1].0), (many[0], many[1000]));
            let out_and_back = even(&line(&[Vec2::new(10.0, 50.0), Vec2::new(50.0, -200.0), Vec2::new(90.0, 50.0)]), rect, n);
            assert_eq!(out_and_back.len(), n);
            assert!(out_and_back.iter().all(|p| on_edge(p.0)));
            // (along the top edge, unseen but for a point at either crossing)
            assert!(out_and_back.iter().filter(|p| p.0.y < -0.49 && p.1 > 0.0).count() <= 2);
            assert!(out_and_back.iter().filter(|p| p.0.y < -0.49).count() >= n / 3, "{out_and_back:?}");
            let outside = even(&line(&[Vec2::new(-50.0, -50.0), Vec2::new(-10.0, -80.0)]), rect, n);
            assert!(outside.len() == n && outside.iter().all(|p| p.1 == 0.0 && on_edge(p.0)));
            let gap = even(&line(&[Vec2::new(10.0, 10.0), Vec2::new(40.0, 10.0), Vec2::NAN, Vec2::new(60.0, 10.0), Vec2::new(90.0, 10.0)]), rect, n);
            assert!(gap.len() == n && gap.iter().filter(|p| p.0.x > 41.0 && p.0.x < 59.0).all(|p| p.1 == 0.0));
            assert_eq!(even(&[], rect, n).len(), n);
            assert_eq!(even(&line(&[Vec2::NAN]), rect, n).len(), n);
        }
        // a line that slides across the edge keeps its count, and its points move smoothly
        let mut before: Option<Vec<Seen>> = None;
        for k in 0..200 {
            let dx = k as f32 * 0.5;
            let pts: Vec<Vec2> = (0..=60).map(|i| Vec2::new(i as f32 * 2.0 + dx, 50.0 + 20.0 * (i as f32 * 0.3).sin())).collect();
            let now = even(&line(&pts), rect, 200);
            assert_eq!(now.len(), 200);
            if let Some(was) = &before {
                let most = was.iter().zip(&now).map(|(a, b)| (b.0 - a.0).length()).fold(0.0, f32::max);
                assert!(most < 4.0, "a point went {most} pixels at step {k}");
            }
            before = Some(now);
        }
        // revealed: the same count and the same places whatever is shown, and only
        // what has been reached is seen
        let walk: Vec<Vec2> = (0..40).map(|i| Vec2::new(5.0 + i as f32 * 2.0, 50.0 + if i % 2 == 0 { 20.0 } else { -20.0 })).collect();
        let at = |upto: f64, fade: bool| even(&revealed(&walk, upto, fade), rect, 300);
        let all = at(100.0, false);
        for fade in [false, true] {
            for k in 0..=80 {
                let upto = k as f64 * 0.5 - 0.5;
                let now = at(upto, fade);
                assert_eq!(now.len(), 300);
                assert!(now.iter().zip(&all).all(|(a, b)| (a.0 - b.0).length() < 1e-3), "the points moved at {upto}");
                // beyond the place reached (and the stretch fading in), nothing is seen
                let reach = walk[((upto.max(0.0).floor() as usize) + 1).min(39)].x;
                assert!(now.iter().filter(|p| p.0.x > reach + 0.01).all(|p| p.1 == 0.0), "{upto}, fade {fade}");
            }
        }
        assert!(at(-1.0, false).iter().all(|p| p.1 == 0.0) && all.iter().all(|p| p.1 == 1.0));
        assert!(at(f64::NAN, true).iter().all(|p| p.1 == 0.0));
    }

    /// The envelope: two points a column whatever the series' length or how much is
    /// shown, the least and the greatest of each column, columns shown only when whole.
    #[test]
    fn an_envelope_has_two_points_a_column() {
        let p = Plot::new((Vec2::new(0.0, 0.0), Vec2::new(100.0, 100.0)), [0.0, 1000.0], [-2.0, 2.0]);
        // a series that swings: the least and the greatest of each column of ten steps
        let swing: Vec<f64> = (0..1000).map(|i| if i % 2 == 0 { 1.0 + i as f64 * 1e-4 } else { -1.0 }).collect();
        // (each value in the middle of its tenth of a column)
        let x = |i: usize| i as f64 + 0.5;
        for upto in [-1.0, 0.0, 9.0, 10.0, 499.5, 999.0, f64::INFINITY] {
            let pts = envelope_points(&p, &swing, x, upto);
            assert_eq!(pts.len(), 200, "upto {upto}");
            let seen = pts.iter().filter(|q| q.1 > 0.0).count();
            assert_eq!(seen, 2 * ((upto.max(-1.0) + 1.0) / 10.0).floor().min(100.0) as usize, "upto {upto}");
        }
        let pts = envelope_points(&p, &swing, x, f64::INFINITY);
        for c in 0..100 {
            // (the least came first: step 10c + 1, before the greatest, 10c + 8)
            let ys = [p.y_at(pts[2 * c].0.y), p.y_at(pts[2 * c + 1].0.y)];
            let hi = 1.0 + (10 * c + 8) as f64 * 1e-4;
            assert!((ys[0] + 1.0).abs() < 1e-3 && (ys[1] - hi).abs() < 1e-3, "column {c}: {ys:?}");
        }
        // fewer values than columns: on the straight line between them
        let sparse = envelope_points(&p, &[0.0, 1.0], |i| i as f64 * 1000.0, f64::INFINITY);
        assert_eq!(sparse.len(), 200);
        assert!((p.y_at(sparse[100].0.y) - 0.505).abs() < 0.02 && sparse.iter().all(|q| q.1 == 1.0));
        assert_eq!(envelope_points(&p, &[], |i| i as f64, 0.0).len(), 200);
    }

    /// The film clock: from 0 to its end in its time, on either clock; at rest at the
    /// end and when paused; its button plays it again; seeking puts it where asked.
    #[test]
    fn a_film_plays_to_its_end_and_rests() {
        for mut film in [Film::new(500.0, 4.0), Film::log(500.0, 4.0)] {
            assert_eq!((film.at(), film.playing, film.word()), (0.0, false, "▶ play"));
            film.click();
            assert!(film.playing && film.word() == "❚❚ pause");
            let mut frames = 0;
            let mut last = 0.0;
            while film.advance(1.0 / 60.0) {
                assert!(film.at() >= last);
                last = film.at();
                frames += 1;
                assert!(frames < 1000);
            }
            assert!((239..=241).contains(&frames), "{frames} frames");
            assert_eq!((film.at(), film.ended(), film.at_rest(), film.word()), (500.0, true, true, "▶ again"));
            // more time changes nothing; its button plays it again from the start
            assert!(!film.advance(1.0) && film.at() == 500.0);
            film.click();
            assert!(film.playing && film.at() == 0.0);
            film.advance(1.0);
            film.pause();
            let at = film.at();
            assert!(!film.advance(1.0) && film.at() == at && film.at_rest());
            film.seek(250.0);
            assert!((film.at() - 250.0).abs() < 1e-6);
            film.set_end(1000.0);
            assert!((film.at() - 250.0).abs() < 1e-6 && film.end() == 1000.0);
        }
        // a logarithmic clock: the first ten steps take as long as the next ninety
        let mut log = Film::log(999.0, 3.0);
        log.play();
        log.advance(1.0);
        assert!((log.at() - 9.0).abs() < 1e-6, "{}", log.at());
        let mut nothing = Film::new(0.0, 5.0);
        nothing.play();
        assert!(!nothing.playing && nothing.ended() && nothing.at() == 0.0);
        assert!(Film::new(10.0, f64::NAN).ended());
    }

    /// Bars glide bar by bar, matched by k: when the support moves, the bars it has left
    /// go down to the axis and are let go, and new ones come up from it.
    #[test]
    fn bars_glide_by_their_counts() {
        let close = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        let mut bars = Bars::default();
        assert!(!bars.follow(0, &[0.5, 0.3, 0.2], 1.0 / 60.0));
        assert!(bars.first() == 0 && close(&bars.heights(), &[0.5, 0.3, 0.2]));
        // the support moves up by two: k = 2 is in both
        let goal = [0.6, 0.3, 0.1];
        let mut frames = 0;
        while bars.follow(2, &goal, 1.0 / 60.0) {
            frames += 1;
            assert!(frames < 300);
            let h = bars.heights();
            assert_eq!(bars.first(), 0);
            assert!(h.len() == 5 && h[0] > 0.0 && h[0] < 0.5 && h[2] > 0.2 && h[2] < 0.6 && h[4] > 0.0 && h[4] < 0.1, "{h:?}");
        }
        assert!(frames > 5);
        assert!(bars.first() == 2 && close(&bars.heights(), &goal), "{:?}", bars.heights());
        let sums = bars.cumulative();
        assert!((sums[2] - 1.0).abs() < 1e-6);
        // nothing to show: all go down, and then there are none
        while bars.follow(2, &[], 1.0 / 60.0) {}
        assert!(bars.heights().is_empty());
        bars.snap(-3, &[f64::NAN, 1.0]);
        assert!(bars.first() == -3 && close(&bars.heights(), &[0.0, 1.0]));
    }

    /// Falling points: made at their rate, each landing after its flight, counted in
    /// part while it lands, and the clock at rest when all have landed.
    #[test]
    fn points_fall_at_their_rate() {
        let mut rain = Rain::new(10.0, 0.5, 20);
        assert_eq!((rain.made(), rain.landed(), rain.landing()), (1, 0, 0.0));
        for _ in 0..60 {
            rain.advance(1.0 / 60.0);
        }
        // one second: 11 made (at 0, 0.1, ... 1.0), five landed (each 0.5 s after it was made)
        assert_eq!(rain.made(), 11);
        assert!((rain.landing() - 5.0).abs() < 1e-5 && rain.landed() == 5, "{}", rain.landing());
        assert!(rain.fall(10) < 0.01 && (rain.fall(8) - 0.4).abs() < 1e-5 && rain.fall(0) == 1.0);
        let mut frames = 0;
        while rain.advance(1.0 / 60.0) {
            frames += 1;
            assert!(rain.landed() <= rain.made() && rain.made() <= 20);
            assert!(frames < 1000);
        }
        assert!(!rain.busy() && rain.landed() == 20 && rain.made() == 20);
        assert!(!rain.advance(1.0) && rain.landed() == 20);
        rain.set_rate(20.0);
        assert_eq!(rain.made(), 20);
        rain.restart();
        assert_eq!(rain.made(), 1);
        assert_eq!(Rain::new(f64::NAN, -1.0, 0).made(), 0);
    }

    /// Dots stack where they would touch: coinciding values in a column, others on the
    /// ground; and the quantile plot's points and line.
    #[test]
    fn dots_stack_and_quantiles_line_up() {
        assert_eq!(stack_levels(&[10.0, 10.0, 10.0, 30.0, 12.0], 6.0), vec![0, 1, 2, 0, 3]);
        assert_eq!(stack_levels(&[0.0, 6.0, 12.0], 6.0), vec![0, 0, 0]);
        assert_eq!(stack_levels(&[5.0, f32::NAN, 5.0], 6.0), vec![0, 0, 1]);
        // a sample that is exactly its distribution's quantiles lies on y = x
        let quantile = |p: f64| 2.0 * p - 1.0;
        let sample: Vec<f64> = (0..20).rev().map(|i| quantile((i as f64 + 0.5) / 20.0)).collect();
        let pts = qq_points(&sample, quantile);
        assert!(pts.iter().all(|(x, y)| (x - y).abs() < 1e-12) && pts.windows(2).all(|w| w[0].1 <= w[1].1));
        let (a, b) = qq_line(&pts).unwrap();
        assert!(a.abs() < 1e-9 && (b - 1.0).abs() < 1e-9);
        // shifted and scaled, the line says so
        let moved: Vec<f64> = sample.iter().map(|v| 3.0 + 2.0 * v).collect();
        let (a, b) = qq_line(&qq_points(&moved, quantile)).unwrap();
        assert!((a - 3.0).abs() < 1e-9 && (b - 2.0).abs() < 1e-9);
        assert!(qq_line(&qq_points(&[1.0], quantile)).is_none() && qq_points(&[f64::NAN], quantile).is_empty());
    }

    /// A staircase has four corners for each count and two more, whatever part of it
    /// the chart shows, and what lies beside or above the chart is unseen.
    #[test]
    fn a_staircase_keeps_its_corners() {
        let cdf = [0.1, 0.4, 0.8, 1.0];
        for x in [[-1.0, 5.0], [1.5, 2.5], [10.0, 20.0], [-20.0, -10.0]] {
            let p = Plot::new((Vec2::new(0.0, 0.0), Vec2::new(200.0, 100.0)), x, [0.0, 1.05]);
            let pts = stairs(&p, 0, &cdf);
            assert_eq!(pts.len(), 4 * cdf.len() + 2);
            assert!(pts.iter().all(|q| within(q.0, p.rect, 0.01)));
        }
        let p = Plot::new((Vec2::new(0.0, 0.0), Vec2::new(200.0, 100.0)), [1.5, 2.5], [0.0, 1.05]);
        let pts = stairs(&p, 0, &cdf);
        // seen: the flat at F(1) up to 2, the riser at 2, the flat at F(2) from 2 on
        let seen: Vec<usize> = (0..pts.len()).filter(|&i| pts[i].1 > 0.0).collect();
        assert_eq!(seen, vec![8, 9, 10, 11, 12, 13]);
    }
}
