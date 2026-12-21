//! Greedy prompt lookup. Only target-model selections may advance the live cache.
const MAX_DRAFT: usize = 3;
const MIN_MATCH: usize = 4;
const WINDOW: usize = 2048;
const MAX_EXTRA_FLOATS: usize = 1024 * 1024;

#[derive(Default)]
pub(super) struct Lookup {
    pub tokens: [usize; MAX_DRAFT + 1],
    pub row: usize,
    end: usize,
    width: usize,
    cooldown: usize,
    pub drafted: usize,
    pub accepted: usize,
}

impl Lookup {
    pub fn new(requested: usize, batch: usize, vocab: usize) -> Self {
        let width = requested
            .min(MAX_DRAFT)
            .min(batch.saturating_sub(1))
            .min(MAX_EXTRA_FLOATS / vocab.max(1));
        Self {
            width,
            ..Self::default()
        }
    }

    // Called only after sampling and streaming a real token. A mismatch
    // invalidates the entire remaining suffix and suppresses immediate retries.
    pub fn accept(&mut self, token: usize) -> bool {
        if self.row < self.end {
            if self.tokens[self.row + 1] == token {
                self.row += 1;
                self.accepted += 1;
                return true;
            }
            self.cooldown = if self.row == 0 { 12 } else { 4 };
        }
        self.row = 0;
        self.end = 0;
        false
    }

    pub fn propose(
        &mut self,
        history: &[usize],
        remaining: usize,
        conserve: bool,
        is_stop: impl Fn(usize) -> bool,
    ) -> usize {
        let limit = self.width.min(remaining);
        // When workers park early (e.g. a reduced CPU ceiling), only
        // speculate on long repeats. Thermal pacing disables drafts entirely.
        let min_match = if conserve { 12 } else { MIN_MATCH };
        if limit == 0 || history.len() <= min_match {
            return 0;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        let h = &history[history.len().saturating_sub(WINDOW)..];
        let n = h.len();
        let mut best = min_match - 1;
        let mut start = n;
        for i in (min_match..n).rev() {
            if h[i - 1] != h[n - 1] {
                continue;
            }
            let mut matched = 1;
            while matched < i.min(32) && h[i - matched - 1] == h[n - matched - 1] {
                matched += 1;
            }
            if matched > best {
                best = matched;
                start = i;
                if best == 32 {
                    break;
                }
            }
        }
        if start == n {
            return 0;
        }
        self.tokens[0] = h[n - 1];
        // Overlap is valid for a periodic suffix, including one repeated token.
        for j in 0..limit {
            let next = h[start + j % (n - start)];
            if is_stop(next) {
                break;
            }
            self.tokens[j + 1] = next;
            self.end += 1;
        }
        self.drafted += self.end;
        self.end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mismatch_drops_the_suffix_and_backs_off() {
        let mut state = Lookup::new(3, 4, 64);
        let h = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4];
        assert_eq!(state.propose(&h, 3, false, |_| false), 3);
        assert_eq!(state.tokens, [4, 5, 6, 7]);
        assert!(state.accept(5));
        assert_eq!(state.row, 1);
        assert!(!state.accept(7));
        assert_eq!(state.row, 0);
        assert!(!state.accept(6));
        assert_eq!(state.propose(&h, 3, false, |_| false), 0);
        assert_eq!((state.accepted, state.drafted), (1, 3));
    }

    #[test]
    fn reduced_ceiling_requires_longer_repeats() {
        let mut state = Lookup::new(3, 4, 64);
        assert_eq!(state.propose(&[1; 12], 3, true, |_| false), 0);
        assert_eq!(state.propose(&[1; 13], 3, true, |_| false), 3);
    }

    #[test]
    fn bounds_overlap_stop_and_longest_match() {
        let h = [1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5];
        let mut state = Lookup::new(7, 5, 64);
        assert_eq!(state.propose(&h, 4, false, |id| id == 8), 2);
        assert!(state.accept(6));
        assert!(state.accept(7));
        assert!(!state.accept(8));
        for (width, batch, vocab, left, expected) in [
            (3, 4, 64, 8, 3),
            (3, 2, 64, 8, 1),
            (3, 1, 64, 8, 0),
            (3, 4, 64, 1, 1),
            (3, 4, MAX_EXTRA_FLOATS + 1, 5, 0),
            (0, 4, 64, 8, 0),
            (3, 4, 64, 0, 0),
        ] {
            let mut state = Lookup::new(width, batch, vocab);
            assert_eq!(state.propose(&[1; 8], left, false, |_| false), expected);
            for _ in 0..expected {
                assert!(state.accept(1));
            }
            assert!(!state.accept(1));
        }
    }
}
