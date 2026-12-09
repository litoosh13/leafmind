//! Reading order by recursive XY-cut and paragraphs by line spacing (from leafmind's earlier engine).

pub(crate) fn median(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Rows top to bottom (centres within half a line height share a row), left to right.
fn top_down(boxes: &[[f32; 4]], ids: &[usize]) -> Vec<usize> {
    let h = median(ids.iter().map(|&i| boxes[i][3] - boxes[i][1]).collect());
    let row =
        |i: usize| (((boxes[i][1] + boxes[i][3]) / 2.0) / (h * 0.5).max(1e-3)).round_ties_even();
    let mut out = ids.to_vec();
    out.sort_by(|&a, &b| {
        row(a)
            .total_cmp(&row(b))
            .then(boxes[a][0].total_cmp(&boxes[b][0]))
    });
    out
}

/// Recursive XY-cut: split at the widest white gap on either axis, the upper or left part first; without a gap,
/// top-down order.
pub(crate) fn xycut(boxes: &[[f32; 4]]) -> Vec<usize> {
    fn best_cut(boxes: &[[f32; 4]], ids: &[usize], axis: usize) -> (f32, usize, Vec<usize>) {
        let (lo, hi) = (axis, axis + 2);
        let mut o = ids.to_vec();
        o.sort_by(|&a, &b| boxes[a][lo].total_cmp(&boxes[b][lo]));
        let mut end = boxes[o[0]][hi];
        let (mut best_gap, mut best_k) = (0.0, 0);
        for k in 1..o.len() {
            let gap = boxes[o[k]][lo] - end;
            if gap > best_gap {
                (best_gap, best_k) = (gap, k);
            }
            end = end.max(boxes[o[k]][hi]);
        }
        (best_gap, best_k, o)
    }
    fn rec(boxes: &[[f32; 4]], ids: Vec<usize>) -> Vec<usize> {
        if ids.len() <= 1 {
            return ids;
        }
        let (gy, ky, oy) = best_cut(boxes, &ids, 1);
        let (gx, kx, ox) = best_cut(boxes, &ids, 0);
        if ky == 0 && kx == 0 {
            return top_down(boxes, &ids);
        }
        let (k, o) = if gy >= gx { (ky, oy) } else { (kx, ox) };
        let mut out = rec(boxes, o[..k].to_vec());
        out.extend(rec(boxes, o[k..].to_vec()));
        out
    }
    rec(boxes, (0..boxes.len()).collect())
}

/// Lines in reading order into paragraphs: a new one where the gap to the line before is over `gap` median line
/// heights, or the two do not overlap across.
pub(crate) fn paragraphs(lines: &[[f32; 4]], gap: f32) -> Vec<Vec<usize>> {
    let med = median(lines.iter().map(|b| b[3] - b[1]).collect());
    let mut out: Vec<Vec<usize>> = vec![];
    for (i, &b) in lines.iter().enumerate() {
        let new = match i.checked_sub(1).map(|p| lines[p]) {
            None => true,
            Some(p) => b[1] - p[3] > gap * med || b[2].min(p[2]) < b[0].max(p[0]),
        };
        if new {
            out.push(vec![]);
        }
        out.last_mut().unwrap().push(i);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xycut_reads_columns_before_rows_below() {
        // Two columns, then a full-width line under both.
        let boxes = [
            [0.0, 0.0, 40.0, 10.0],
            [60.0, 0.0, 100.0, 10.0],
            [0.0, 12.0, 40.0, 22.0],
            [60.0, 12.0, 100.0, 22.0],
            [0.0, 40.0, 100.0, 50.0],
        ];
        assert_eq!(xycut(&boxes), vec![0, 2, 1, 3, 4]);
    }

    #[test]
    fn paragraphs_break_at_wide_gaps() {
        let lines = [
            [0.0, 0.0, 100.0, 10.0],
            [0.0, 12.0, 100.0, 22.0],
            [0.0, 40.0, 100.0, 50.0],
        ];
        assert_eq!(paragraphs(&lines, 0.8), vec![vec![0, 1], vec![2]]);
    }
}
