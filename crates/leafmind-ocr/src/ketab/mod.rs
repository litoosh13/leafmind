//! Ketab OCR on ONNX Runtime, as an optional engine next to Tesseract (feature `ketab`): reads Persian, and
//! English inside Persian pages, much better than Tesseract (on leafmind's scan set 0.2 % character errors instead
//! of 3.9 %). Arabic and German pages read better with Tesseract; see [`crate::OcrEngine::detect_language`].
//!
//! A port of Ketab OCR 1.3.0 (Apache-2.0, code and models, github.com/iw4p/ketab-ocr): text lines found by
//! PaddleOCR's PP-OCRv5 mobile detector (`lines.onnx`), each line read by Ketab's reader (`v8.onnx`, a CNN and
//! transformer with CTC, left to right, then put in reading order), and lines that read as mostly Latin read
//! again by PaddleOCR's English PP-OCRv5 reader (`english.onnx`), keeping the surer reading. Left out: Ketab's
//! book-layout model and its book rules (headers, footnotes, couplets); reading order is by XY-cut, right
//! column first on a right-to-left page, paragraphs by line spacing.

mod bidi;
mod detect;
mod image;
mod order;

use crate::{Error, OcrPage, OcrWord, grey};
use image::{Grey, resize, round_even};
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Where the app keeps ONNX Runtime and Ketab's model folder.
#[derive(Clone, Debug)]
pub struct KetabModels {
    /// The ONNX Runtime library (the same one leafmind-qa uses).
    pub onnxruntime: PathBuf,
    /// Folder with `lines.onnx` and `v8.onnx` and, optionally, `english.onnx`
    /// (`scripts/fetch-qa-models.sh <dir> ketab`).
    pub models: PathBuf,
}

/// The reader's input height when the model does not say.
const LINE_HEIGHT: usize = 48;
/// Longer lines are squeezed to this width.
const MAX_WIDTH: usize = 1600;
/// Lines of similar width are read together, at most this many pixels wide in total.
const BATCH_PIXELS: usize = 64 * 1024;
/// Blank columns after each line, as the reader saw in training.
const PAD_RIGHT: usize = 16;
/// A new paragraph after a gap of this many median line heights.
const PARAGRAPH_GAP: f32 = 0.8;

/// One ONNX model; running it needs `&mut`, hence the lock.
struct Net(Mutex<Session>);

fn model_error(e: impl std::fmt::Display) -> Error {
    Error::Model(e.to_string())
}

impl Net {
    fn load(path: &Path, threads: usize) -> Result<Net, Error> {
        let session = Session::builder()
            .map_err(model_error)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(model_error)?
            .with_intra_threads(threads)
            .map_err(model_error)?
            .with_inter_threads(1)
            .map_err(model_error)?
            // Line batches change shape on every call: a memory pattern or arena only grows.
            .with_memory_pattern(false)
            .map_err(model_error)?
            .commit_from_file(path)
            .map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        Ok(Net(Mutex::new(session)))
    }

    /// A JSON list of strings in the model's metadata.
    fn list(&self, key: &str) -> Result<Vec<String>, Error> {
        let session = self.0.lock().unwrap();
        let meta = session.metadata().map_err(model_error)?;
        let json = meta
            .custom(key)
            .ok_or_else(|| Error::Model(format!("no {key} in the model")))?;
        serde_json::from_str(&json).map_err(model_error)
    }
}

/// Loaded Ketab models. Can be shared between threads (each model runs one call at a time).
pub struct KetabEngine {
    lines: Net,
    reader: Net,
    /// Class k + 1 is `alphabet[k]`; class 0 is the CTC blank.
    alphabet: Vec<String>,
    line_height: usize,
    /// PaddleOCR's English reader and its classes (blank first, space last).
    english: Option<(Net, Vec<String>)>,
}

/// One line read: logical text, left-to-right text, confidence.
struct Reading {
    text: String,
    visual: String,
    conf: f32,
}

impl KetabEngine {
    /// Loads ONNX Runtime (once per process) and the models. `threads`: per model call; 0 = half the cores.
    pub fn load(models: &KetabModels, threads: usize) -> Result<Self, Error> {
        ort::init_from(&models.onnxruntime)
            .map_err(model_error)?
            .commit();
        let threads = match threads {
            0 => std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).max(1)),
            n => n,
        };
        let dir = &models.models;
        let reader = Net::load(&dir.join("v8.onnx"), threads)?;
        let alphabet = reader.list("alphabet")?;
        let line_height = {
            let session = reader.0.lock().unwrap();
            let meta = session.metadata().map_err(model_error)?;
            meta.custom("line_height")
                .and_then(|h| h.parse().ok())
                .unwrap_or(LINE_HEIGHT)
        };
        let english_path = dir.join("english.onnx");
        let english = if english_path.exists() {
            let net = Net::load(&english_path, threads)?;
            let mut chars = vec![String::new()];
            chars.extend(net.list("characters")?);
            chars.push(" ".into());
            Some((net, chars))
        } else {
            None
        };
        Ok(KetabEngine {
            lines: Net::load(&dir.join("lines.onnx"), threads)?,
            reader,
            alphabet,
            line_height,
            english,
        })
    }

    /// Reads a page image (RGBA). Boxes are in pixels of this image. `OcrPage::text` has one paragraph per block
    /// of lines, a blank line between; words carry their line's confidence.
    pub fn read(&self, rgba: &[u8], width: u32, height: u32) -> Result<OcrPage, Error> {
        let page = Grey {
            w: width as usize,
            h: height as usize,
            px: grey(rgba, width, height)?,
        };
        let boxes = self.detect(&page)?;
        let crops: Vec<Grey> = boxes.iter().map(|b| line_crop(&page, b)).collect();
        let mut reads = self.recognize(&crops)?;
        if let Some((net, chars)) = &self.english {
            for (r, crop) in reads.iter_mut().zip(&crops) {
                if looks_english(&r.visual) {
                    let (text, conf) = read_english(net, chars, crop)?;
                    if !text.is_empty() && conf > r.conf {
                        *r = Reading {
                            visual: text.clone(),
                            text,
                            conf,
                        };
                    }
                }
            }
        }
        Ok(page_text(&page, boxes, reads))
    }

    fn detect(&self, page: &Grey) -> Result<Vec<[f32; 4]>, Error> {
        if page.w == 0 || page.h == 0 {
            return Ok(vec![]);
        }
        let (x, h, w) = detect::input(page);
        let mut session = self.lines.0.lock().unwrap();
        let out = session
            .run(ort::inputs![
                Tensor::from_array(([1, 3, h, w], x)).map_err(model_error)?
            ])
            .map_err(model_error)?;
        let (shape, prob) = out[0].try_extract_tensor::<f32>().map_err(model_error)?;
        let (oh, ow) = (shape[2] as usize, shape[3] as usize);
        Ok(detect::boxes(&prob[..oh * ow], ow, oh, page))
    }

    /// Each line read left to right, lines of similar width batched; text put in reading order.
    fn recognize(&self, crops: &[Grey]) -> Result<Vec<Reading>, Error> {
        let inputs: Vec<Grey> = crops
            .iter()
            .map(|c| reader_input(c, self.line_height))
            .collect();
        let mut out: Vec<Reading> = (0..inputs.len())
            .map(|_| Reading {
                text: String::new(),
                visual: String::new(),
                conf: 0.0,
            })
            .collect();
        let lh = self.line_height;
        for batch in batches(&inputs.iter().map(|g| g.w).collect::<Vec<_>>()) {
            let width =
                (batch.iter().map(|&i| inputs[i].w).max().unwrap() + PAD_RIGHT).div_ceil(4) * 4;
            let mut x = vec![0f32; batch.len() * lh * width];
            for (row, &i) in batch.iter().enumerate() {
                let g = &inputs[i];
                for y in 0..lh {
                    for xx in 0..g.w {
                        x[(row * lh + y) * width + xx] = 1.0 - g.at(xx, y) as f32 / 255.0;
                    }
                }
            }
            let widths: Vec<i64> = batch.iter().map(|&i| inputs[i].w as i64).collect();
            let mut session = self.reader.0.lock().unwrap();
            let res = session
                .run(ort::inputs![
                    "image" => Tensor::from_array(([batch.len(), 1, lh, width], x)).map_err(model_error)?,
                    "widths" => Tensor::from_array(([batch.len()], widths)).map_err(model_error)?,
                ])
                .map_err(model_error)?;
            let (shape, logprobs) = res[0].try_extract_tensor::<f32>().map_err(model_error)?;
            let (_, lengths) = res[1].try_extract_tensor::<i64>().map_err(model_error)?;
            let (steps, classes) = (shape[1] as usize, shape[2] as usize);
            for (row, &i) in batch.iter().enumerate() {
                let n = (lengths[row].max(0) as usize).min(steps);
                let frames = &logprobs[row * steps * classes..][..n * classes];
                let (visual, confs) = ctc(frames, classes, |k| self.alphabet[k - 1].as_str());
                let visual = visual.trim().to_string();
                out[i] = Reading {
                    text: bidi::logical_from_visual(&visual).trim().to_string(),
                    visual,
                    conf: if confs.is_empty() {
                        0.0
                    } else {
                        confs.iter().sum::<f32>() / confs.len() as f32
                    },
                };
            }
        }
        Ok(out)
    }
}

/// Greedy CTC decoding (class 0 is the blank) of `frames` (log-probabilities, `classes` wide): the text, and each
/// letter's peak probability.
fn ctc<'a>(frames: &[f32], classes: usize, token: impl Fn(usize) -> &'a str) -> (String, Vec<f32>) {
    let (mut text, mut confs, mut prev) = (String::new(), vec![], 0);
    for f in frames.chunks(classes) {
        let (k, &best) = f
            .iter()
            .enumerate()
            .fold((0, &f32::MIN), |a, b| if *b.1 > *a.1 { b } else { a });
        let p = best.exp();
        if k != 0 && k != prev {
            text.push_str(token(k));
            confs.push(p);
        } else if k != 0 {
            let last = confs.last_mut().unwrap();
            *last = last.max(p);
        }
        prev = k;
    }
    (text, confs)
}

/// The line with a margin: 0.3 line heights left and right, 0.1 above and below.
fn line_crop(page: &Grey, b: &[f32; 4]) -> Grey {
    let h = (b[3] - b[1]).max(4.0);
    let x0 = (b[0] - 0.3 * h).max(0.0) as usize;
    let x1 = ((b[2] + 0.3 * h).min(page.w as f32) as usize).max(x0);
    let y0 = (b[1] - 0.1 * h).max(0.0) as usize;
    let y1 = ((b[3] + 0.1 * h).min(page.h as f32) as usize).max(y0);
    page.crop(x0, y0, x1, y1)
}

/// Blank margins over 0.6 (above, below) or 1.5 (left, right) text heights cut: the reader was trained on lines
/// cropped close to the text.
fn trim_margins(g: &Grey) -> Grey {
    let (lo, hi) =
        g.px.iter()
            .fold((255u8, 0u8), |(l, h), &v| (l.min(v), h.max(v)));
    if (hi as i32 - lo as i32) < 40 {
        return g.clone();
    }
    let mid = (lo as f32 + hi as f32) / 2.0;
    let ink = |x: usize, y: usize| (g.at(x, y) as f32) < mid;
    let rows: Vec<usize> = (0..g.h).filter(|&y| (0..g.w).any(|x| ink(x, y))).collect();
    let cols: Vec<usize> = (0..g.w).filter(|&x| (0..g.h).any(|y| ink(x, y))).collect();
    let (top, bottom) = (rows[0], rows[rows.len() - 1] + 1);
    let (left, right) = (cols[0], cols[cols.len() - 1] + 1);
    let text_h = (bottom - top) as f64;
    let pad_v = round_even(0.6 * text_h).max(2);
    let pad_h = round_even(1.5 * text_h).max(2);
    g.crop(
        left.saturating_sub(pad_h),
        top.saturating_sub(pad_v),
        (right + pad_h).min(g.w),
        (bottom + pad_v).min(g.h),
    )
}

/// The reader's input for a line crop: margins trimmed, scaled to the line height (grey; ink is dark).
fn reader_input(crop: &Grey, line_height: usize) -> Grey {
    let g = trim_margins(crop);
    if g.w == 0 || g.h == 0 {
        return Grey {
            w: 8,
            h: line_height,
            px: vec![255; 8 * line_height],
        };
    }
    let w = round_even(g.w as f64 * line_height as f64 / g.h as f64).clamp(8, MAX_WIDTH);
    resize(&g, w, line_height, true)
}

/// Indices grouped by similar width, each group at most `BATCH_PIXELS` wide in total.
fn batches(widths: &[usize]) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..widths.len()).collect();
    order.sort_by_key(|&i| widths[i]);
    let (mut out, mut start) = (vec![], 0);
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && (end - start + 1) * widths[order[end]] <= BATCH_PIXELS {
            end += 1;
        }
        out.push(order[start..end].to_vec());
        start = end;
    }
    out
}

fn is_persian_letter(c: char) -> bool {
    ('ء'..='ي').contains(&c) || "پچژکگی".contains(c)
}

/// At least 3 Latin letters, Latin is at least 70 % of the letters, and no Persian word (3 Persian letters in a
/// row).
fn looks_english(text: &str) -> bool {
    let latin = text.chars().filter(|c| c.is_ascii_alphabetic()).count();
    let persian = text.chars().filter(|&c| is_persian_letter(c)).count();
    let chars: Vec<char> = text.chars().collect();
    let word = chars
        .windows(3)
        .any(|w| w.iter().all(|&c| is_persian_letter(c)));
    latin >= 3 && latin as f32 >= 0.7 * (latin + persian) as f32 && !word
}

/// PaddleOCR's English reader on a line crop: the text and the mean probability of its characters.
fn read_english(net: &Net, chars: &[String], crop: &Grey) -> Result<(String, f32), Error> {
    const H: usize = 48;
    if crop.w == 0 || crop.h == 0 {
        return Ok((String::new(), 0.0));
    }
    let ratio = H as f64 * crop.w as f64 / crop.h as f64;
    let width = (ratio as usize).clamp(320, 3200);
    let rw = width.min(ratio.ceil() as usize).max(1);
    let small = resize(crop, rw, H, false);
    let plane = H * width;
    let mut x = vec![0f32; 3 * plane];
    for c in 0..3 {
        for y in 0..H {
            for xx in 0..rw {
                x[c * plane + y * width + xx] = (small.at(xx, y) as f32 / 255.0 - 0.5) / 0.5;
            }
        }
    }
    let mut session = net.0.lock().unwrap();
    let out = session
        .run(ort::inputs![
            Tensor::from_array(([1, 3, H, width], x)).map_err(model_error)?
        ])
        .map_err(model_error)?;
    let (shape, probs) = out[0].try_extract_tensor::<f32>().map_err(model_error)?;
    let classes = shape[2] as usize;
    // Probabilities; a character counts with its first frame (PaddleOCR's mean).
    let (mut text, mut confs, mut prev) = (String::new(), vec![], 0);
    for f in probs.chunks(classes) {
        let (k, &p) = f
            .iter()
            .enumerate()
            .fold((0, &f32::MIN), |a, b| if *b.1 > *a.1 { b } else { a });
        if k != 0 && k != prev {
            text.push_str(chars.get(k).map_or("", |s| s.as_str()));
            confs.push(p);
        }
        prev = k;
    }
    let conf = if confs.is_empty() {
        0.0
    } else {
        confs.iter().sum::<f32>() / confs.len() as f32
    };
    Ok((text.trim().to_string(), conf))
}

/// The page's text (paragraphs by line spacing), median line confidence and words, in reading order: XY-cut,
/// mirrored on a right-to-left page so its right column comes first.
fn page_text(page: &Grey, boxes: Vec<[f32; 4]>, reads: Vec<Reading>) -> OcrPage {
    let lines: Vec<([f32; 4], Reading)> = boxes
        .into_iter()
        .zip(reads)
        .filter(|(_, r)| !r.text.is_empty())
        .collect();
    let (mut rtl, mut ltr) = (0, 0);
    for c in lines.iter().flat_map(|l| l.1.text.chars()) {
        if is_persian_letter(c) || ('\u{0590}'..='\u{08FF}').contains(&c) && c.is_alphabetic() {
            rtl += 1;
        } else if c.is_alphabetic() {
            ltr += 1;
        }
    }
    let w = page.w as f32;
    let geo: Vec<[f32; 4]> = lines
        .iter()
        .map(|(b, _)| {
            if rtl > ltr {
                [w - b[2], b[1], w - b[0], b[3]]
            } else {
                *b
            }
        })
        .collect();
    let ordered: Vec<&([f32; 4], Reading)> =
        order::xycut(&geo).into_iter().map(|i| &lines[i]).collect();
    let bounds: Vec<[f32; 4]> = ordered.iter().map(|l| l.0).collect();
    let text = order::paragraphs(&bounds, PARAGRAPH_GAP)
        .iter()
        .map(|p| {
            p.iter()
                .map(|&i| ordered[i].1.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut words = vec![];
    for (n, (b, r)) in ordered.iter().enumerate() {
        // ponytail: word boxes spread evenly over the line (right to left on right-to-left lines); place them by
        // the reader's frame positions if an app needs exact word boxes.
        let line_rtl = r.text != r.visual;
        let texts: Vec<&str> = r.text.split_whitespace().collect();
        let total = texts
            .iter()
            .map(|t| t.chars().count() + 1)
            .sum::<usize>()
            .max(1) as f32;
        let span = b[2] - b[0];
        let mut at = 0usize;
        for t in texts {
            let len = t.chars().count();
            let (s, e) = (at as f32 / total, (at + len) as f32 / total);
            at += len + 1;
            let (s, e) = if line_rtl { (1.0 - e, 1.0 - s) } else { (s, e) };
            words.push(OcrWord {
                text: t.to_string(),
                bounds: [b[0] + s * span, b[1], b[0] + e * span, b[3]],
                confidence: r.conf,
                line: n as u32,
            });
        }
    }
    OcrPage {
        text,
        confidence: order::median(ordered.iter().map(|l| l.1.conf).collect()),
        words,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_merges_repeats_and_drops_blanks() {
        // Classes: blank, a, b. Frames: a a blank a b b.
        let p = |k: usize| {
            let mut f = [0.01f32.ln(); 3];
            f[k] = 0.9f32.ln();
            f
        };
        let frames: Vec<f32> = [1, 1, 0, 1, 2, 2].iter().flat_map(|&k| p(k)).collect();
        let (text, confs) = ctc(&frames, 3, |k| ["a", "b"][k - 1]);
        assert_eq!(text, "aab");
        assert_eq!(confs.len(), 3);
    }

    #[test]
    fn english_lines_are_recognised() {
        assert!(looks_english("Reference: LN-4471"));
        assert!(!looks_english("شماره LN-4471"));
        assert!(!looks_english("12 34"));
    }

    #[test]
    fn batches_group_similar_widths() {
        assert_eq!(batches(&[100, 2000, 120]), vec![vec![0, 2, 1]]);
        assert_eq!(batches(&[40_000, 40_000]), vec![vec![0], vec![1]]);
    }

    #[test]
    fn margins_are_cut_to_the_text() {
        // A 4-pixel-high stroke in a wide blank crop.
        let mut g = Grey {
            w: 200,
            h: 40,
            px: vec![255; 200 * 40],
        };
        for y in 18..22 {
            for x in 90..110 {
                g.px[y * 200 + x] = 0;
            }
        }
        let t = trim_margins(&g);
        // 1.5 × 4 = 6 left and right, max(2, 0.6 × 4) = 2 above and below.
        assert_eq!((t.w, t.h), (32, 8));
    }
}
