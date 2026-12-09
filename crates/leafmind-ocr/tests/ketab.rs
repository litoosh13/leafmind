//! With the real Ketab models, on invented pages: an English/Persian notice (tests/data/make_testdata.py) and the
//! library-card form of leafmind-fields' tests.
//! Run: LEAFMIND_ORT=<onnxruntime library> LEAFMIND_KETAB=<Ketab model folder>
//! cargo test -p leafmind-ocr --features ketab -- --ignored

#![cfg(feature = "ketab")]

use leafmind_ocr::{KetabEngine, KetabModels};
use std::sync::OnceLock;

fn engine() -> &'static KetabEngine {
    static ENGINE: OnceLock<KetabEngine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        KetabEngine::load(
            &KetabModels {
                onnxruntime: std::env::var("LEAFMIND_ORT").expect("LEAFMIND_ORT").into(),
                models: std::env::var("LEAFMIND_KETAB")
                    .expect("LEAFMIND_KETAB")
                    .into(),
            },
            4,
        )
        .unwrap()
    })
}

fn image(path: &str) -> image::RgbaImage {
    image::open(format!("{}/{path}", env!("CARGO_MANIFEST_DIR")))
        .unwrap()
        .to_rgba8()
}

#[test]
#[ignore = "needs ONNX Runtime and the Ketab models (LEAFMIND_ORT, LEAFMIND_KETAB)"]
fn reads_english_and_persian_on_one_page() {
    let img = image("tests/data/bilingual-notice.png");
    let (w, h) = img.dimensions();
    let page = engine().read(img.as_raw(), w, h).unwrap();
    for expected in [
        "Equipment Loan Notice",
        "Reference: LN-4471",
        "public holidays",
        // Persian in logical order, digits as the page writes them.
        "امانت تجهیزات",
        "۴۴۷۱",
        "تعطیل",
    ] {
        assert!(
            page.text.contains(expected),
            "{expected:?} not in {:?}",
            page.text
        );
    }
    assert!(page.confidence > 0.8, "{}", page.confidence);
}

#[test]
#[ignore = "needs ONNX Runtime and the Ketab models (LEAFMIND_ORT, LEAFMIND_KETAB)"]
fn reads_a_form() {
    let img = image("../leafmind-fields/tests/data/library-card.png");
    let (w, h) = img.dimensions();
    let page = engine().read(img.as_raw(), w, h).unwrap();
    assert!(
        page.text.contains("Library card application"),
        "{}",
        page.text
    );
    assert!(page.text.contains("Date of birth"), "{}", page.text);
    // The word "Library" where make_testdata.py drew it: x 56, baseline 70, 16 pt, at 1.5 pixels per point.
    let word = page.words.iter().find(|w| w.text == "Library").unwrap();
    assert!((word.bounds[0] - 84.0).abs() < 12.0, "{:?}", word.bounds);
    assert!(
        word.bounds[1] < 105.0 && word.bounds[3] > 100.0,
        "{:?}",
        word.bounds
    );
}
