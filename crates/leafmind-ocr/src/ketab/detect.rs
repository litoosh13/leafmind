//! The line finder's pre- and post-processing: PaddleOCR's PP-OCRv5 mobile detector (DBNet), as Ketab runs it
//! (PaddleX 3.8 `DetResizeForTest`, `NormalizeImage`, `DBPostProcess`). Text regions are the pixels above 0.3;
//! each gets its minimum-area rectangle, is kept when the mean probability inside is 0.6 or more, and is grown back
//! ("unclip", ratio 1.5) to the full line.

use super::image::{Grey, regions, resize, round_even};
use std::collections::BTreeMap;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const LONG_SIDE: usize = 960;
const THRESHOLD: f32 = 0.3;
const BOX_THRESHOLD: f32 = 0.6;
const UNCLIP: f32 = 1.5;
const MAX_CANDIDATES: usize = 1000;
const MIN_SIZE: f32 = 3.0;

/// The detector input (1 × 3 × h × w, ImageNet-normalised): long side at most 960, both sides multiples of 32.
pub(crate) fn input(page: &Grey) -> (Vec<f32>, usize, usize) {
    let long = page.w.max(page.h);
    let ratio = if long > LONG_SIDE {
        LONG_SIDE as f64 / long as f64
    } else {
        1.0
    };
    let side = |v: usize| (round_even((v as f64 * ratio).floor() / 32.0) * 32).max(32);
    let (h, w) = (side(page.h), side(page.w));
    let small = resize(page, w, h, false);
    let plane = w * h;
    let mut x = vec![0f32; 3 * plane];
    for c in 0..3 {
        for (i, &p) in small.px.iter().enumerate() {
            x[c * plane + i] = (p as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }
    (x, h, w)
}

/// A rotated rectangle: centre, unit axes `u` and `v`, half extents along them.
#[derive(Clone, Copy, Debug)]
struct Rect {
    c: [f32; 2],
    u: [f32; 2],
    v: [f32; 2],
    a: f32,
    b: f32,
}

impl Rect {
    fn corners(&self) -> [[f32; 2]; 4] {
        let p = |s: f32, t: f32| {
            [
                self.c[0] + s * self.a * self.u[0] + t * self.b * self.v[0],
                self.c[1] + s * self.a * self.u[1] + t * self.b * self.v[1],
            ]
        };
        [p(-1.0, -1.0), p(1.0, -1.0), p(1.0, 1.0), p(-1.0, 1.0)]
    }

    fn short_side(&self) -> f32 {
        2.0 * self.a.min(self.b)
    }

    fn contains(&self, x: f32, y: f32) -> bool {
        let (dx, dy) = (x - self.c[0], y - self.c[1]);
        (dx * self.u[0] + dy * self.u[1]).abs() <= self.a + 1e-3
            && (dx * self.v[0] + dy * self.v[1]).abs() <= self.b + 1e-3
    }
}

fn cross(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Convex hull (monotone chain) of points sorted by x, then y.
fn hull(p: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if p.len() < 3 {
        return p.to_vec();
    }
    let mut h: Vec<[f32; 2]> = vec![];
    for pass in [p.to_vec(), p.iter().rev().copied().collect()] {
        let start = h.len();
        for q in pass {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    h
}

/// OpenCV's minAreaRect: the smallest rectangle around the points, one side along a hull edge.
fn min_area_rect(points: &[[f32; 2]]) -> Rect {
    let h = hull(points);
    let mut best: Option<(f32, Rect)> = None;
    for k in 0..h.len().max(1) {
        let (p, q) = (h[k], h[(k + 1) % h.len()]);
        let len = ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
        let u = if len > 0.0 {
            [(q[0] - p[0]) / len, (q[1] - p[1]) / len]
        } else {
            [1.0, 0.0]
        };
        let v = [-u[1], u[0]];
        let (mut lu, mut hu, mut lv, mut hv) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for r in &h {
            let (su, sv) = (r[0] * u[0] + r[1] * u[1], r[0] * v[0] + r[1] * v[1]);
            (lu, hu, lv, hv) = (lu.min(su), hu.max(su), lv.min(sv), hv.max(sv));
        }
        let area = (hu - lu) * (hv - lv);
        if best.is_none_or(|(a, _)| area < a) {
            let (mu, mv) = ((lu + hu) / 2.0, (lv + hv) / 2.0);
            let c = [mu * u[0] + mv * v[0], mu * u[1] + mv * v[1]];
            let rect = Rect {
                c,
                u,
                v,
                a: (hu - lu) / 2.0,
                b: (hv - lv) / 2.0,
            };
            best = Some((area, rect));
        }
    }
    best.unwrap().1
}

/// Mean probability over the map pixels inside `r`.
fn mean_score(prob: &[f32], w: usize, h: usize, r: &Rect) -> f32 {
    let cs = r.corners();
    let lim = |v: f32, n: usize| (v.max(0.0) as usize).min(n - 1);
    let x0 = lim(cs.iter().map(|c| c[0]).fold(f32::MAX, f32::min).floor(), w);
    let x1 = lim(cs.iter().map(|c| c[0]).fold(f32::MIN, f32::max).ceil(), w);
    let y0 = lim(cs.iter().map(|c| c[1]).fold(f32::MAX, f32::min).floor(), h);
    let y1 = lim(cs.iter().map(|c| c[1]).fold(f32::MIN, f32::max).ceil(), h);
    let (mut sum, mut n) = (0.0, 0);
    for y in y0..=y1 {
        for x in x0..=x1 {
            if r.contains(x as f32, y as f32) {
                sum += prob[y * w + x];
                n += 1;
            }
        }
    }
    if n == 0 { 0.0 } else { sum / n as f32 }
}

/// Line boxes [x0, y0, x1, y1] in page pixels from the detector's probability map (`w` × `h`).
pub(crate) fn boxes(prob: &[f32], w: usize, h: usize, page: &Grey) -> Vec<[f32; 4]> {
    let mask: Vec<bool> = prob.iter().map(|&p| p > THRESHOLD).collect();
    let (sx, sy) = (page.w as f32 / w as f32, page.h as f32 / h as f32);
    let mut out = vec![];
    for region in regions(&mask, w).into_iter().take(MAX_CANDIDATES) {
        // Only each row's outermost pixels can be on the hull.
        let mut rows: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for &i in &region {
            let (x, y) = (i % w, i / w);
            let e = rows.entry(y).or_insert((x, x));
            *e = (e.0.min(x), e.1.max(x));
        }
        let mut points: Vec<[f32; 2]> = rows
            .iter()
            .flat_map(|(&y, &(l, r))| [[l as f32, y as f32], [r as f32, y as f32]])
            .collect();
        points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
        points.dedup();
        let rect = min_area_rect(&points);
        if rect.short_side() < MIN_SIZE || mean_score(prob, w, h, &rect) < BOX_THRESHOLD {
            continue;
        }
        // Unclip: grown by area × ratio / perimeter on every side.
        let d = 4.0 * rect.a * rect.b * UNCLIP / (4.0 * (rect.a + rect.b));
        let grown = Rect {
            a: rect.a + d,
            b: rect.b + d,
            ..rect
        };
        if grown.short_side() < MIN_SIZE + 2.0 {
            continue;
        }
        let cs = grown.corners();
        let px = |v: f32, s: f32, n: usize| (v * s).round_ties_even().clamp(0.0, n as f32);
        let xs = cs.map(|c| px(c[0], sx, page.w));
        let ys = cs.map(|c| px(c[1], sy, page.h));
        out.push([
            xs.iter().copied().fold(f32::MAX, f32::min),
            ys.iter().copied().fold(f32::MAX, f32::min),
            xs.iter().copied().fold(f32::MIN, f32::max),
            ys.iter().copied().fold(f32::MIN, f32::max),
        ]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tilted_bar_gets_a_tight_rectangle() {
        // A 40 × 4 bar turned about 5°: its own rectangle, not the axis box around it.
        let mut points = vec![];
        for i in 0..40 {
            for j in 0..4 {
                let (x, y) = (i as f32, j as f32 + i as f32 * 0.0875);
                points.push([x, y.round()]);
            }
        }
        points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
        points.dedup();
        let r = min_area_rect(&points);
        assert!(r.short_side() < 5.0 && 2.0 * r.a.max(r.b) > 38.0, "{r:?}");
    }

    #[test]
    fn map_regions_become_page_boxes() {
        // A 40 × 12 map with one confident line 5 pixels tall, on a page twice the size.
        let (w, h) = (40, 12);
        let mut prob = vec![0f32; w * h];
        for y in 3..8 {
            for x in 5..35 {
                prob[y * w + x] = 0.9;
            }
        }
        let page = Grey {
            w: 80,
            h: 24,
            px: vec![255; 80 * 24],
        };
        let found = boxes(&prob, w, h, &page);
        assert_eq!(found.len(), 1);
        let b = found[0];
        // Rows 3–7 (4 apart) grown by 29 × 4 × 1.5 / 66 ≈ 2.6 each side, doubled.
        assert!(
            b[0] < 10.0 && b[2] > 68.0 && b[1] < 2.0 && b[3] > 18.0,
            "{b:?}"
        );
    }
}
