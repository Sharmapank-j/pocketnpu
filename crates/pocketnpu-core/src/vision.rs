//! Offline ImageNet object recognition using the TorchVision SqueezeNet 1.1 checkpoint.
use crate::kernels::f16_to_f32;
use serde::Serialize;
use std::sync::OnceLock;

pub const IMAGE_SIDE: usize = 224;
const PARAMETERS: &[u8; 2 * 1_235_496] = include_bytes!("../assets/squeezenet11.f16");
const LABELS: &str = include_str!("../assets/imagenet-labels.txt");
static WEIGHTS: OnceLock<Vec<f32>> = OnceLock::new();

#[derive(Debug, Serialize)]
pub struct Prediction {
    pub label: &'static str,
    pub probability: f32,
}

struct Map {
    side: usize,
    values: Vec<f32>, // CHW, square feature planes
}

impl Map {
    fn max_pool(self) -> Self {
        let n = self.side;
        let side = (n - 3).div_ceil(2) + 1;
        let mut values = Vec::with_capacity(self.values.len() / (n * n) * side * side);
        for input in self.values.chunks_exact(n * n) {
            for y in 0..side {
                for x in 0..side {
                    let mut max = f32::NEG_INFINITY;
                    for row in 2 * y..(2 * y + 3).min(n) {
                        for col in 2 * x..(2 * x + 3).min(n) {
                            max = max.max(input[row * n + col]);
                        }
                    }
                    values.push(max);
                }
            }
        }
        Self { side, values }
    }
}

struct Network<'a> {
    weights: &'a [f32],
}

impl Network<'_> {
    fn conv(
        &mut self,
        input: &Map,
        outputs: usize,
        kernel: usize,
        stride: usize,
        pad: usize,
    ) -> Map {
        let n = input.side;
        let channels = input.values.len() / (n * n);
        let width = n + 2 * pad;
        let side = (width - kernel) / stride + 1;
        let (weights, rest) = self.weights.split_at(outputs * channels * kernel * kernel);
        let (bias, next) = rest.split_at(outputs);
        self.weights = next;
        let mut result = vec![0.; outputs * side * side];
        let mut padded = Vec::new();
        let planes = if pad == 0 {
            &input.values[..]
        } else {
            padded.resize(channels * width * width, 0.);
            for (src, dst) in input
                .values
                .chunks_exact(n * n)
                .zip(padded.chunks_exact_mut(width * width))
            {
                for y in 0..n {
                    let start = (y + pad) * width + pad;
                    dst[start..start + n].copy_from_slice(&src[y * n..(y + 1) * n]);
                }
            }
            &padded
        };
        for (o, dest) in result.chunks_exact_mut(side * side).enumerate() {
            dest.fill(bias[o]);
            for (c, src) in planes.chunks_exact(width * width).enumerate() {
                let base = (o * channels + c) * kernel * kernel;
                if kernel == 1 {
                    let w = weights[base];
                    for (d, &v) in dest.iter_mut().zip(src) {
                        *d += v * w;
                    }
                    continue;
                }
                for ky in 0..kernel {
                    for kx in 0..kernel {
                        let w = weights[base + ky * kernel + kx];
                        for (y, row) in dest.chunks_exact_mut(side).enumerate() {
                            let offset = (y * stride + ky) * width + kx;
                            let span = &src[offset..offset + (side - 1) * stride + 1];
                            if stride == 1 {
                                for (d, &v) in row.iter_mut().zip(span) {
                                    *d += v * w;
                                }
                            } else {
                                for (d, &v) in row.iter_mut().zip(span.iter().step_by(stride)) {
                                    *d += v * w;
                                }
                            }
                        }
                    }
                }
            }
            for v in dest {
                *v = v.max(0.);
            }
        }
        Map {
            side,
            values: result,
        }
    }

    fn fire(&mut self, input: &Map, squeeze: usize, expand: usize) -> Map {
        let small = self.conv(input, squeeze, 1, 1, 0);
        let mut output = self.conv(&small, expand, 1, 1, 0);
        output
            .values
            .extend(self.conv(&small, expand, 3, 1, 1).values);
        output
    }
}

/// Input is a center-cropped 224 x 224 interleaved sRGB image, without an alpha channel.
pub fn classify_rgb(rgb: &[u8]) -> Result<Vec<Prediction>, &'static str> {
    let pixels = IMAGE_SIDE * IMAGE_SIDE;
    if rgb.len() != 3 * pixels {
        return Err("Expected 224 x 224 RGB pixels.");
    }
    let weights = WEIGHTS.get_or_init(|| {
        PARAMETERS
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| f16_to_f32(u16::from_le_bytes([x[0], x[1]])))
            .collect()
    });
    let mut input = Map {
        side: IMAGE_SIDE,
        values: vec![0.; 3 * pixels],
    };
    for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            input.values[c * pixels + i] =
                (p[c] as f32 / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
        }
    }
    let mut net = Network { weights };
    let mut x = net.conv(&input, 64, 3, 2, 0).max_pool();
    for (i, (squeeze, expand)) in [
        (16, 64),
        (16, 64),
        (32, 128),
        (32, 128),
        (48, 192),
        (48, 192),
        (64, 256),
        (64, 256),
    ]
    .into_iter()
    .enumerate()
    {
        x = net.fire(&x, squeeze, expand);
        if i == 1 || i == 3 {
            x = x.max_pool();
        }
    }
    let x = net.conv(&x, 1000, 1, 1, 0);
    debug_assert!(net.weights.is_empty());
    let area = x.side * x.side;
    let mut scores: Vec<_> = LABELS
        .lines()
        .zip(x.values.chunks_exact(area))
        .map(|(label, p)| Prediction {
            label,
            probability: p.iter().sum::<f32>() / area as f32,
        })
        .collect();
    scores.sort_unstable_by(|a, b| b.probability.total_cmp(&a.probability));
    let max = scores[0].probability;
    let mut sum = 0.;
    for s in &mut scores {
        s.probability = (s.probability - max).exp();
        sum += s.probability;
    }
    scores.truncate(3);
    for s in &mut scores {
        s.probability /= sum;
    }
    Ok(scores)
}

/// Format image evidence for a small text model. Low-ranked labels often act as
/// distractors, so retain alternatives only when they are within 4x of the best score.
fn describe(predictions: &[Prediction]) -> String {
    let best = &predictions[0];
    let mut text = format!(
        "Photo (center crop). Top object match: {}. Classifier score: {:.1}%.",
        best.label,
        best.probability * 100.0
    );
    let alternatives: Vec<_> = predictions[1..]
        .iter()
        .filter(|p| p.probability * 4.0 >= best.probability)
        .map(|p| format!("{} ({:.1}%)", p.label, p.probability * 100.0))
        .collect();
    if !alternatives.is_empty() {
        text.push_str(" Other plausible labels: ");
        text.push_str(&alternatives.join(", "));
        text.push('.');
    }
    text.push_str(" Only object labels were inferred.");
    text
}

pub fn image_context(rgb: &[u8]) -> Result<String, &'static str> {
    Ok(describe(&classify_rgb(rgb)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn context_preserves_competing_labels_and_omits_weak_distractors() {
        let evidence = describe(&[
            Prediction {
                label: "cat",
                probability: 0.52,
            },
            Prediction {
                label: "lynx",
                probability: 0.31,
            },
            Prediction {
                label: "tiger",
                probability: 0.02,
            },
        ]);
        assert!(evidence.contains("Top object match: cat."));
        assert!(evidence.contains("lynx"));
        assert!(!evidence.contains("tiger"));
    }
}
