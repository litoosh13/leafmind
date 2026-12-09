//! Reading order for mixed right-to-left / left-to-right lines (Ketab's bidi.py). The reader reads a line left to
//! right, so its text comes out in visual order; `logical_from_visual` tries three ways of turning it round and
//! keeps the first that the Unicode bidi rules (UAX #9, the subset Ketab implements) display as the line was read.

use unicode_bidi::{BidiClass, bidi_class};

/// Bidi classes, named as in UAX #9.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(clippy::upper_case_acronyms, clippy::enum_variant_names)]
enum T {
    L,
    R,
    AL,
    EN,
    ES,
    ET,
    AN,
    CS,
    NSM,
    BN,
    B,
    S,
    WS,
    ON,
}

fn class(c: char) -> T {
    use BidiClass as C;
    match bidi_class(c) {
        C::L => T::L,
        C::R => T::R,
        C::AL => T::AL,
        C::EN => T::EN,
        C::ES => T::ES,
        C::ET => T::ET,
        C::AN => T::AN,
        C::CS => T::CS,
        C::NSM => T::NSM,
        C::BN => T::BN,
        C::B => T::B,
        C::S => T::S,
        C::WS => T::WS,
        _ => T::ON,
    }
}

fn mirror(c: char) -> char {
    match c {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        '«' => '»',
        '»' => '«',
        '‹' => '›',
        '›' => '‹',
        c => c,
    }
}

/// Visual (left-to-right) text to logical reading order.
pub(crate) fn logical_from_visual(visual: &str) -> String {
    let v: Vec<char> = visual.chars().collect();
    if !v.iter().any(|&c| matches!(class(c), T::R | T::AL)) {
        return visual.to_string();
    }
    let candidates = [islands(&v, true), reverse_runs(&v), islands(&v, false)];
    for base in [1, 0] {
        for c in &candidates {
            if visual_label(c, base) == v {
                return c.iter().collect();
            }
        }
    }
    candidates[0].iter().collect()
}

/// Logical text to the left-to-right order it is displayed in (base 1: a right-to-left paragraph).
fn visual_label(text: &[char], base: u8) -> Vec<char> {
    let levels = bidi_levels(text, base);
    visual_order(&levels)
        .into_iter()
        .map(|i| {
            if levels[i] % 2 == 1 {
                mirror(text[i])
            } else {
                text[i]
            }
        })
        .collect()
}

/// (start, end) of each maximal stretch of items passing `test`.
fn runs<X>(items: &[X], test: impl Fn(&X) -> bool) -> Vec<(usize, usize)> {
    let (mut out, mut start) = (vec![], None);
    for (k, item) in items.iter().enumerate() {
        match (test(item), start) {
            (true, None) => start = Some(k),
            (false, Some(s)) => {
                out.push((s, k));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, items.len()));
    }
    out
}

fn strong(x: T) -> Option<T> {
    match x {
        T::R | T::EN | T::AN => Some(T::R),
        T::L => Some(T::L),
        _ => None,
    }
}

/// Numbers count as right-to-left (N1).
fn as_strong(x: T) -> T {
    strong(x).filter(|&s| s == T::R).unwrap_or(x)
}

/// Embedding level per character.
fn bidi_levels(text: &[char], base: u8) -> Vec<u8> {
    let n = text.len();
    let types: Vec<T> = text.iter().map(|&c| class(c)).collect();
    // X9: boundary neutrals (e.g. ZWNJ) are skipped.
    let real: Vec<usize> = (0..n).filter(|&i| types[i] != T::BN).collect();
    let mut t: Vec<T> = real.iter().map(|&i| types[i]).collect();
    let sos = if base % 2 == 1 { T::R } else { T::L };
    let embedding = sos;
    for k in 0..t.len() {
        // W1
        if t[k] == T::NSM {
            t[k] = if k > 0 { t[k - 1] } else { sos };
        }
    }
    let mut last = sos;
    for x in t.iter_mut() {
        // W2
        match *x {
            T::R | T::L | T::AL => last = *x,
            T::EN if last == T::AL => *x = T::AN,
            _ => {}
        }
    }
    for x in t.iter_mut() {
        // W3
        if *x == T::AL {
            *x = T::R;
        }
    }
    for k in 1..t.len().saturating_sub(1) {
        // W4
        if t[k] == T::ES && t[k - 1] == T::EN && t[k + 1] == T::EN {
            t[k] = T::EN;
        } else if t[k] == T::CS && t[k - 1] == t[k + 1] && matches!(t[k - 1], T::EN | T::AN) {
            t[k] = t[k - 1];
        }
    }
    for (s, e) in runs(&t, |x| *x == T::ET) {
        // W5
        if (s > 0 && t[s - 1] == T::EN) || (e < t.len() && t[e] == T::EN) {
            t[s..e].fill(T::EN);
        }
    }
    for x in t.iter_mut() {
        // W6
        if matches!(*x, T::ES | T::ET | T::CS) {
            *x = T::ON;
        }
    }
    last = sos;
    for x in t.iter_mut() {
        // W7
        match *x {
            T::R | T::L => last = *x,
            T::EN if last == T::L => *x = T::L,
            _ => {}
        }
    }
    // N0: a bracket pair takes the direction of the text inside it.
    let chars: Vec<char> = real.iter().map(|&i| text[i]).collect();
    let mut pairs = bracket_pairs(&chars, &t);
    pairs.sort_unstable();
    for (open, close) in pairs {
        let inside: Vec<T> = t[open + 1..close]
            .iter()
            .filter_map(|&x| strong(x))
            .collect();
        if inside.is_empty() {
            continue;
        }
        let dir = if inside.contains(&embedding) {
            embedding
        } else {
            (0..open).rev().find_map(|q| strong(t[q])).unwrap_or(sos)
        };
        t[open] = dir;
        t[close] = dir;
    }
    for (s, e) in runs(&t, |x| matches!(x, T::B | T::S | T::WS | T::ON)) {
        // N1, N2
        let before = if s > 0 { as_strong(t[s - 1]) } else { sos };
        let after = if e < t.len() { as_strong(t[e]) } else { sos };
        t[s..e].fill(if before == after { before } else { embedding });
    }
    let mut levels = vec![base; n];
    for (&i, &x) in real.iter().zip(&t) {
        // I1, I2
        levels[i] = base
            + if base.is_multiple_of(2) {
                match x {
                    T::R => 1,
                    T::AN | T::EN => 2,
                    _ => 0,
                }
            } else {
                u8::from(matches!(x, T::L | T::EN | T::AN))
            };
    }
    for i in 0..n {
        // Boundary neutrals take their neighbour's level.
        if types[i] == T::BN {
            levels[i] = if i > 0 {
                levels[i - 1]
            } else if i + 1 < n {
                levels[i + 1]
            } else {
                base
            };
        }
    }
    // L1: trailing white space goes to the base level.
    for i in (0..n).rev() {
        if !matches!(types[i], T::WS | T::BN) {
            break;
        }
        levels[i] = base;
    }
    levels
}

/// L2: character indices in left-to-right display order.
fn visual_order(levels: &[u8]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..levels.len()).collect();
    let Some(&lowest_odd) = levels.iter().filter(|&&l| l % 2 == 1).min() else {
        return order;
    };
    let highest = *levels.iter().max().unwrap();
    for level in (lowest_odd..=highest).rev() {
        for (s, e) in runs(&order, |&i| levels[i] >= level) {
            order[s..e].reverse();
        }
    }
    order
}

fn bracket_pairs(chars: &[char], types: &[T]) -> Vec<(usize, usize)> {
    let (mut stack, mut pairs): (Vec<(char, usize)>, _) = (vec![], vec![]);
    for (k, &ch) in chars.iter().enumerate() {
        if types[k] != T::ON {
            continue;
        }
        let close = match ch {
            '(' => Some(')'),
            '[' => Some(']'),
            '{' => Some('}'),
            _ => None,
        };
        if let Some(close) = close {
            if stack.len() < 63 {
                stack.push((close, k));
            }
        } else if matches!(ch, ')' | ']' | '}')
            && let Some(d) = stack.iter().rposition(|s| s.0 == ch)
        {
            pairs.push((stack[d].1, k));
            stack.truncate(d);
        }
    }
    pairs
}

/// Candidate: reverse the whole line, then restore the order of its left-to-right runs.
fn reverse_runs(visual: &[char]) -> Vec<char> {
    let rev: Vec<char> = visual.iter().rev().map(|&c| mirror(c)).collect();
    let levels = bidi_levels(&rev, 1);
    let (mut out, mut i) = (vec![], 0);
    while i < rev.len() {
        if levels[i].is_multiple_of(2) {
            let mut j = i;
            while j < rev.len() && levels[j].is_multiple_of(2) {
                j += 1;
            }
            out.extend(rev[i..j].iter().rev().map(|&c| mirror(c)));
            i = j;
        } else {
            out.push(rev[i]);
            i += 1;
        }
    }
    out
}

/// Candidate: reverse the line but keep each left-to-right stretch (Latin words, numbers and the punctuation
/// between them) together and in its own order.
fn islands(visual: &[char], digits_join: bool) -> Vec<char> {
    #[derive(Clone, Copy, PartialEq)]
    enum K {
        Ltr,
        Rtl,
        Digit,
        Neutral,
    }
    let kinds: Vec<K> = visual
        .iter()
        .map(|&c| match class(c) {
            T::L => K::Ltr,
            T::EN | T::AN if digits_join => K::Ltr,
            T::R | T::AL => K::Rtl,
            T::EN | T::AN => K::Digit,
            _ => K::Neutral,
        })
        .collect();
    let ltr_or_digit = |k: K| matches!(k, K::Ltr | K::Digit);
    let (mut tokens, mut i): (Vec<Vec<char>>, _) = (vec![], 0);
    while i < visual.len() {
        if ltr_or_digit(kinds[i]) {
            let (k, mut j, mut last) = (kinds[i], i, i);
            while j < visual.len()
                && kinds[j] != K::Rtl
                && !(ltr_or_digit(kinds[j]) && kinds[j] != k)
            {
                if kinds[j] == k {
                    last = j;
                }
                j += 1;
            }
            // A stretch that opens a bracket also takes its closing bracket.
            while last + 1 < visual.len()
                && ")]}".contains(visual[last + 1])
                && open_brackets(&visual[i..=last]) > 0
            {
                last += 1;
            }
            tokens.push(visual[i..=last].to_vec());
            i = last + 1;
        } else {
            tokens.push(vec![mirror(visual[i])]);
            i += 1;
        }
    }
    tokens.into_iter().rev().flatten().collect()
}

fn open_brackets(s: &[char]) -> i32 {
    s.iter()
        .map(|c| match c {
            '(' | '[' | '{' => 1,
            ')' | ']' | '}' => -1,
            _ => 0,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visual_lines_come_back_in_reading_order() {
        for logical in [
            "شماره ۴۴۷۱ است",
            "کد LN-4471 (فعال)",
            "Reference: LN-4471",
            "تاریخ 2024/05/01 و ساعت ۱۰:۳۰",
        ] {
            let chars: Vec<char> = logical.chars().collect();
            let visual: String = visual_label(&chars, 1).into_iter().collect();
            assert_eq!(logical_from_visual(&visual), logical, "{visual}");
        }
    }
}
