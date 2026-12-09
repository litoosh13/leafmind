//! The image steps Ketab's Python pipeline does with OpenCV: area and linear resizing, crops and connected
//! regions, on one grey byte per pixel.

/// A grey image, one byte per pixel, row by row.
#[derive(Clone)]
pub(crate) struct Grey {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl Grey {
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.px[y * self.w + x]
    }

    /// Columns `x0..x1`, rows `y0..y1`.
    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Grey {
        let (w, h) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        let mut px = Vec::with_capacity(w * h);
        for y in y0..y0 + h {
            px.extend_from_slice(&self.px[y * self.w + x0..y * self.w + x0 + w]);
        }
        Grey { w, h, px }
    }
}

/// Python's `round` (half to even), used wherever Ketab rounds a size.
pub(crate) fn round_even(v: f64) -> usize {
    v.round_ties_even().max(0.0) as usize
}

/// Per output pixel, the source pixels and their weights.
type Taps = Vec<Vec<(usize, f32)>>;

/// OpenCV's INTER_AREA: each output pixel averages the source pixels it covers, by covered share.
fn area_taps(src: usize, dst: usize) -> Taps {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let (a, b) = (d as f64 * scale, (d + 1) as f64 * scale);
            (a.floor() as usize..(b.ceil() as usize).min(src))
                .filter_map(|s| {
                    let cover = b.min(s as f64 + 1.0) - a.max(s as f64);
                    (cover > 1e-9).then_some((s, (cover / scale) as f32))
                })
                .collect()
        })
        .collect()
}

/// OpenCV's INTER_LINEAR: pixel centres aligned, edges repeated.
fn linear_taps(src: usize, dst: usize) -> Taps {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5).max(0.0);
            let s = (f.floor() as usize).min(src - 1);
            let t = (f - s as f64) as f32;
            let s1 = (s + 1).min(src - 1);
            if t <= 0.0 || s1 == s {
                vec![(s, 1.0)]
            } else {
                vec![(s, 1.0 - t), (s1, t)]
            }
        })
        .collect()
}

/// `img` resized to `w` × `h`: by area when `area`, else linearly.
pub(crate) fn resize(img: &Grey, w: usize, h: usize, area: bool) -> Grey {
    if (w, h) == (img.w, img.h) {
        return img.clone();
    }
    let taps = |src, dst| {
        if area && dst < src {
            area_taps(src, dst)
        } else {
            linear_taps(src, dst)
        }
    };
    let (tx, ty) = (taps(img.w, w), taps(img.h, h));
    let mut rows = vec![0f32; img.h * w];
    for y in 0..img.h {
        let src = &img.px[y * img.w..(y + 1) * img.w];
        for (x, t) in tx.iter().enumerate() {
            rows[y * w + x] = t.iter().map(|&(s, k)| src[s] as f32 * k).sum();
        }
    }
    let mut px = vec![0u8; w * h];
    for (y, t) in ty.iter().enumerate() {
        for x in 0..w {
            let v: f32 = t.iter().map(|&(s, k)| rows[s * w + x] * k).sum();
            px[y * w + x] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    Grey { w, h, px }
}

/// The 4-connected regions of `mask` (`w` wide), in raster order of their first pixel: each region's pixel
/// indices.
pub(crate) fn regions(mask: &[bool], w: usize) -> Vec<Vec<usize>> {
    let mut seen = vec![false; mask.len()];
    let mut out = vec![];
    for start in 0..mask.len() {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let (mut region, mut stack) = (vec![], vec![start]);
        while let Some(i) = stack.pop() {
            region.push(i);
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if mask[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if i + w < mask.len() {
                visit(i + w);
            }
        }
        out.push(region);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_and_crop_keep_the_picture() {
        let img = Grey {
            w: 4,
            h: 2,
            px: vec![0, 0, 255, 255, 0, 0, 255, 255],
        };
        // Halving by area averages pairs.
        assert_eq!(resize(&img, 2, 1, true).px, vec![0, 255]);
        // A crop keeps the pixels it covers.
        assert_eq!(img.crop(1, 0, 3, 2).px, vec![0, 255, 0, 255]);
    }

    #[test]
    fn regions_are_four_connected() {
        // 1 . 1
        // 1 . .
        // . 1 1   (diagonal neighbours do not connect)
        let mask = [true, false, true, true, false, false, false, true, true];
        let mut found = regions(&mask, 3);
        found.iter_mut().for_each(|r| r.sort());
        assert_eq!(found, vec![vec![0, 3], vec![2], vec![7, 8]]);
    }
}
