//! Token sampling primitives (greedy, repetition penalty, top-k, top-p nucleus, SplitMix64 PRNG).

use serde::Serialize;

/// Sampling configuration controlling logit filtering and deterministic pseudo-random draws.
#[derive(Debug, Clone, Serialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 0,
        }
    }
}

/// Deterministic zero-dependency SplitMix64 PRNG.
#[derive(Debug, Clone)]
pub struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Sample uniformly in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        let top24 = (self.next_u64() >> 40) as u32;
        (top24 as f32) / ((1u32 << 24) as f32)
    }
}

fn greedy_finite(logits: &mut [f32]) -> usize {
    let (groups, tail) = logits.as_chunks_mut::<8>();
    let mut values = [f32::NEG_INFINITY; 8];
    let mut indexes = [0usize; 8];
    for (block, group) in groups.iter_mut().enumerate() {
        for lane in 0..8 {
            if !group[lane].is_finite() {
                group[lane] = f32::NEG_INFINITY;
            }
            if group[lane] > values[lane] {
                values[lane] = group[lane];
                indexes[lane] = block * 8 + lane;
            }
        }
    }
    let mut best_id = 0;
    let mut best = f32::NEG_INFINITY;
    for (id, v) in indexes.into_iter().zip(values) {
        if v > best || (v == best && id < best_id) {
            best = v;
            best_id = id;
        }
    }
    for (i, v) in tail.iter_mut().enumerate() {
        if !v.is_finite() {
            *v = f32::NEG_INFINITY;
        }
        if *v > best {
            best = *v;
            best_id = groups.len() * 8 + i;
        }
    }
    best_id
}

/// Select the next token ID from mutable `logits` given recent tokens and sampling settings.
pub fn sample_next_token(
    logits: &mut [f32],
    recent_tokens: &[usize],
    params: &SamplingParams,
    rng: &mut SimpleRng,
) -> usize {
    if logits.is_empty() {
        return 0;
    }

    // No probability buffer is needed for greedy sampling. Keep a small
    // bank of independent maxima to break the serial comparison chain.
    if (params.temperature <= 0.0 || params.top_k == 1)
        && (params.repeat_penalty <= 1.0 || params.repeat_last_n == 0 || recent_tokens.is_empty())
    {
        return greedy_finite(logits);
    }
    // Sanitize NaNs/Infs first so ordering and softmax remain finite.
    for v in logits.iter_mut() {
        if !v.is_finite() {
            *v = f32::NEG_INFINITY;
        }
    }

    if params.repeat_penalty > 1.0 && params.repeat_last_n > 0 && !recent_tokens.is_empty() {
        let start = recent_tokens.len().saturating_sub(params.repeat_last_n);
        let penalty = params.repeat_penalty;
        // Deduplicate applied indices cleanly over small repeat windows.
        for (i, &tok) in recent_tokens[start..].iter().enumerate() {
            if tok >= logits.len() {
                continue;
            }
            if recent_tokens[start..start + i].contains(&tok) {
                continue;
            }
            if logits[tok] > 0.0 {
                logits[tok] /= penalty;
            } else if logits[tok].is_finite() {
                logits[tok] *= penalty;
            }
        }
    }

    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (id, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_id = id;
            }
        }
        return best_id;
    }

    let inv_temp = 1.0f32 / params.temperature;
    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &val)| (id, val * inv_temp))
        .collect();

    if params.top_k > 0 && candidates.len() > params.top_k {
        candidates.select_nth_unstable_by(params.top_k - 1, |a, b| b.1.total_cmp(&a.1));
        candidates.truncate(params.top_k);
    }
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_logit = candidates[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(candidates.len());
    let mut sum = 0.0f32;
    for (id, val) in candidates {
        let p = (val - max_logit).exp();
        if p > 0.0 && p.is_finite() {
            sum += p;
            probs.push((id, p));
        }
    }
    if sum <= 0.0 || probs.is_empty() {
        return 0;
    }
    for (_, p) in probs.iter_mut() {
        *p /= sum;
    }

    if params.top_p > 0.0 && params.top_p < 1.0 && probs.len() > 1 {
        let mut cum = 0.0f32;
        let mut keep = probs.len();
        for (idx, (_, p)) in probs.iter().enumerate() {
            cum += *p;
            if cum >= params.top_p {
                keep = idx + 1;
                break;
            }
        }
        probs.truncate(keep.max(1));
        let sub_sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if sub_sum > 0.0 {
            for (_, p) in probs.iter_mut() {
                *p /= sub_sum;
            }
        }
    }

    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if u < acc {
            return id;
        }
    }
    probs.last().map(|&(id, _)| id).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_matches_first_finite_maximum_for_tails_ties_and_invalid_scores() {
        for n in 1..=33 {
            let mut data: Vec<_> = (0..n)
                .map(|i| match i % 11 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    7 | 8 => 4.0,
                    _ => -1.0,
                })
                .collect();
            let mut reference = data.clone();
            let mut best = 0;
            for i in 0..n {
                if !reference[i].is_finite() {
                    reference[i] = f32::NEG_INFINITY;
                }
                if reference[i] > reference[best] {
                    best = i;
                }
            }
            assert_eq!(greedy_finite(&mut data), best);
            assert_eq!(data, reference);
        }
    }

    #[test]
    fn greedy_and_top_k_nucleus_sampling_work_deterministically() {
        let mut logits = vec![-1.0, 2.5, 4.0, 1.0];
        let mut rng = SimpleRng::new(123);
        let best = sample_next_token(&mut logits, &[], &SamplingParams::greedy(), &mut rng);
        assert_eq!(best, 2);

        // Repeat penalty suppresses token 2 strongly when applied repeatedly.
        let params = SamplingParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 3.0,
            repeat_last_n: 8,
            seed: 1,
        };
        let next = sample_next_token(&mut logits, &[2], &params, &mut rng);
        assert_eq!(next, 1);

        // Warm stochastic draw is deterministic across identical seeds.
        let sto = SamplingParams {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 99,
        };
        let mut l1 = vec![0.1, 1.0, 1.2, 0.9];
        let mut l2 = l1.clone();
        let mut r1 = SimpleRng::new(sto.seed);
        let mut r2 = SimpleRng::new(sto.seed);
        assert_eq!(
            sample_next_token(&mut l1, &[], &sto, &mut r1),
            sample_next_token(&mut l2, &[], &sto, &mut r2)
        );
    }
}
