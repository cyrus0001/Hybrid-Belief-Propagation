use belief_propagation::{BPResult, Msg};
use rustfft::{num_complex::Complex, Fft};
use std::fmt::Debug;
use std::sync::Arc;

const EPS: f64 = 1e-15;

#[derive(Copy, Clone, Debug)]
pub struct CheckMsg<const ETA: usize> {
    pub data: [f64; ETA],
}

impl<const ETA: usize> CheckMsg<ETA> {
    pub fn new() -> Self {
        Self { data: [0.0; ETA] }
    }

    pub fn from_data(data: [f64; ETA]) -> Self {
        Self { data }
    }

    #[inline(always)]
    fn low() -> i16 {
        -(ETA as i16) / 2
    }

    #[inline(always)]
    fn high() -> i16 {
        Self::low() + ETA as i16 - 1
    }

    #[inline(always)]
    fn idx(index: i16) -> usize {
        let low = Self::low();
        let high = Self::high();

        if index < low || index > high {
            panic!(
                "CheckMsg index out of bounds: {} valid=[{}, {}] ETA={}",
                index,
                low,
                high,
                ETA
            );
        }

        (index - low) as usize
    }

    pub fn get(&self, index: i16) -> Option<f64> {
        if index < Self::low() || index > Self::high() {
            return None;
        }

        Some(self.data[Self::idx(index)])
    }

    pub fn get_mut(&mut self, index: i16) -> Option<&mut f64> {
        if index < Self::low() || index > Self::high() {
            return None;
        }

        let idx = Self::idx(index);
        Some(&mut self.data[idx])
    }

    pub fn set_fixed_value(&mut self, value: i16) {
        self.data.fill(0.0);
        let idx = Self::idx(value);
        self.data[idx] = 1.0;
    }

    pub fn mult_and_transform(
        self,
        scalar: i16,
        size: usize,
        fft: &Arc<dyn Fft<f64>>,
    ) -> Vec<Complex<f64>> {
        let mut indata = vec![
            Complex {
                re: 0.0,
                im: 0.0,
            };
            size
        ];

        for (v, p) in self {
            if !p.is_finite() || p.abs() < EPS {
                continue;
            }

            let idx =
                ((scalar * v) % size as i16 + size as i16) % size as i16;

            indata[idx as usize].re += p;
        }

        fft.process(&mut indata);

        for c in &mut indata {
            if !c.re.is_finite() {
                c.re = 0.0;
            }

            if !c.im.is_finite() {
                c.im = 0.0;
            }
        }

        indata
    }

    pub fn to_probabilities(&mut self) {
        for p in &mut self.data {
            if !p.is_finite() || *p < 0.0 {
                *p = 0.0;
            }
        }

        let sum: f64 = self.data.iter().sum();

        if sum < EPS {
            let uniform = 1.0 / ETA as f64;
            self.data.fill(uniform);
            return;
        }

        let inv_sum = 1.0 / sum;

        for p in &mut self.data {
            *p *= inv_sum;
        }
    }

    pub fn len(&self) -> usize {
        ETA
    }

    #[inline(always)]
    pub fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += *b;

            if !a.is_finite() {
                *a = -690.7755278982137;
            }
        }
    }

    #[inline(always)]
    pub fn sub_assign(&mut self, other: &Self) {
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a -= *b;

            if !a.is_finite() {
                *a = -690.7755278982137;
            }
        }
    }

    #[inline(always)]
    pub fn l1_distance(&self, other: &Self) -> f64 {
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum()
    }
}

impl<const ETA: usize> Msg<i16> for CheckMsg<ETA> {
    fn new() -> Self {
        Self::new()
    }

    fn get(&self, value: i16) -> Option<f64> {
        self.get(value)
    }

    fn get_mut(&mut self, value: i16) -> Option<&mut f64> {
        self.get_mut(value)
    }

    fn insert(&mut self, value: i16, prob: f64) {
        let idx = Self::idx(value);

        self.data[idx] = if prob.is_finite() {
            prob.max(0.0)
        } else {
            0.0
        };
    }

    fn normalize(&mut self) -> BPResult<()> {
        for p in &mut self.data {
            if !p.is_finite() || *p < 0.0 {
                *p = 0.0;
            }
        }

        let max = self
            .data
            .iter()
            .copied()
            .fold(0.0f64, f64::max);

        if max < EPS {
            let uniform = 1.0 / ETA as f64;
            self.data.fill(uniform);
            return Ok(());
        }

        for p in &mut self.data {
            *p /= max;
        }

        Ok(())
    }

    fn is_valid(&self) -> bool {
        self.data
            .iter()
            .all(|p| p.is_finite() && *p >= 0.0)
    }

    fn mult_msg(&mut self, other: &Self) {
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a *= *b;

            if !a.is_finite() {
                *a = 0.0;
            }
        }

        self.normalize().ok();
    }
}

impl<const ETA: usize> std::ops::Index<i16> for CheckMsg<ETA> {
    type Output = f64;

    fn index(&self, val: i16) -> &Self::Output {
        &self.data[Self::idx(val)]
    }
}

impl<const ETA: usize> std::ops::IndexMut<i16> for CheckMsg<ETA> {
    fn index_mut(&mut self, val: i16) -> &mut Self::Output {
        let idx = Self::idx(val);
        &mut self.data[idx]
    }
}

impl<const ETA: usize> IntoIterator for CheckMsg<ETA> {
    type Item = (i16, f64);
    type IntoIter = CheckMsgIntoIterator<ETA>;

    fn into_iter(self) -> Self::IntoIter {
        Self::IntoIter {
            msg: self,
            index: Self::low(),
        }
    }
}

impl<'a, const ETA: usize> IntoIterator for &'a CheckMsg<ETA> {
    type Item = (i16, f64);
    type IntoIter = CheckMsgIterator<'a, ETA>;

    fn into_iter(self) -> Self::IntoIter {
        Self::IntoIter {
            msg: self,
            index: CheckMsg::<ETA>::low(),
        }
    }
}

pub struct CheckMsgIterator<'a, const ETA: usize> {
    msg: &'a CheckMsg<ETA>,
    index: i16,
}

impl<'a, const ETA: usize> Iterator for CheckMsgIterator<'a, ETA> {
    type Item = (i16, f64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.index > CheckMsg::<ETA>::high() {
            return None;
        }

        let idx = self.index;
        let val = self.msg.get(idx)?;

        self.index += 1;

        Some((idx, val))
    }
}

pub struct CheckMsgIntoIterator<const ETA: usize> {
    msg: CheckMsg<ETA>,
    index: i16,
}

impl<const ETA: usize> Iterator for CheckMsgIntoIterator<ETA> {
    type Item = (i16, f64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.index > CheckMsg::<ETA>::high() {
            return None;
        }

        let idx = self.index;
        let val = self.msg.get(idx)?;

        self.index += 1;

        Some((idx, val))
    }
}