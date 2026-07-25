//use belief_propagation::Msg;
use rustfft::{num_complex::Complex, Fft};

use std::sync::Arc;

use crate::check_msg::CheckMsg;

pub mod prob_check_node;
pub mod check_node;

pub use check_node::*;
pub use prob_check_node::*;

const EPS: f64 = 1e-15;

#[derive(Clone, Copy)]
pub enum CmpOperator {
    SmallerEq,
    GreaterEq,
}


#[inline]
fn centered_index(len: usize, value: i16) -> Option<usize> {
    let idx = value + (len as i16 / 2);

    if idx < 0 || idx >= len as i16 {
        None
    } else {
        Some(idx as usize)
    }
}

fn pdf_le(data: &[f64], value: i16) -> f64 {
    match centered_index(data.len(), value) {
        Some(idx) => data[..=idx].iter().sum(),
        None => {
            if value < -(data.len() as i16 / 2) {
                0.0
            } else {
                1.0
            }
        }
    }
}

fn pdf_ge(data: &[f64], value: i16) -> f64 {
    match centered_index(data.len(), value) {
        Some(idx) => data[idx..].iter().sum(),
        None => {
            if value < -(data.len() as i16 / 2) {
                1.0
            } else {
                0.0
            }
        }
    }
}

pub fn multiply_pointwise(
    op0: &Vec<Complex<f64>>,
    op1: &Vec<Complex<f64>>,
) -> Vec<Complex<f64>> {
    debug_assert_eq!(op0.len(), op1.len());

    let mut prod: Vec<Complex<f64>> = op0
        .iter()
        .zip(op1.iter())
        .map(|(a, b)| *a * *b)
        .collect();

    let max_norm = prod
        .iter()
        .map(|c| c.norm())
        .fold(0.0_f64, f64::max);

    if !max_norm.is_finite() || max_norm <= 1e-300 {
        return vec![Complex { re: 1.0, im: 0.0 }; prod.len()];
    }

    for p in &mut prod {
        *p /= max_norm;

        if !p.re.is_finite() {
            p.re = 0.0;
        }

        if !p.im.is_finite() {
            p.im = 0.0;
        }
    }

    prod
}

pub fn ifft(
    mut data: Vec<Complex<f64>>,
    ifft: &Arc<dyn Fft<f64>>,
) -> Vec<f64> {

    ifft.process(&mut data);

    let n = data.len();
    let half = n / 2;

    let temp: Vec<f64> = data
        .iter()
        .map(|c| c.re / n as f64)
        .collect();

    let mut result = vec![0.0; n];

    for i in 0..half {
        result[i] = temp[i + half];
        result[i + half] = temp[i];
    }

    to_probabilities(&mut result);

    result
}

pub fn to_probabilities(data: &mut Vec<f64>) {
    for p in data.iter_mut() {

        if !p.is_finite() || *p < 0.0 {
            *p = 0.0;
        }
    }

    let sum: f64 = data.iter().sum();
    if sum < EPS {

        let uniform = 1.0 / data.len() as f64;

        for p in data.iter_mut() {
            *p = uniform;
        }

        return;
    }
    let inv_sum = 1.0 / sum;

    for p in data.iter_mut() {
        *p *= inv_sum;
    }
}

fn derive_from_inequality_greater<const ETA: usize>(
    dist_sum: Vec<f64>,
    value: i16,
    coeff: i16,
) -> CheckMsg<ETA> {

    let mut result = CheckMsg::new();
    let low = -(ETA as i16) / 2;
    let high = low + ETA as i16 - 1;

    for v in low..=high {

        let shifted = value - coeff * v;

        result[v] = pdf_ge(&dist_sum, shifted);
    }

    result.to_probabilities();

    result
}

fn derive_from_inequality_smaller<const ETA: usize>(
    dist_sum: Vec<f64>,
    value: i16,
    coeff: i16,
) -> CheckMsg<ETA> {

    let mut result = CheckMsg::new();

    let low = -(ETA as i16) / 2;
    let high = low + ETA as i16 - 1;

    for v in low..=high {

        let shifted = value - coeff * v;

        result[v] = pdf_le(&dist_sum, shifted);
    }

    result.to_probabilities();

    result
}

fn derive_from_inequality_greater_prob<const ETA: usize>(
    dist_sum: Vec<f64>,
    value: i16,
    coeff: i16,
    prob_correct: f64,
) -> CheckMsg<ETA> {

    let mut result = CheckMsg::new();

    let p_good = prob_correct.clamp(0.0, 1.0);
    let p_bad = 1.0 - p_good;

    let low = -(ETA as i16) / 2;
    let high = low + ETA as i16 - 1;

    for v in low..=high {

        let shifted = value - coeff * v;

        let p_ge = pdf_ge(&dist_sum, shifted);
        let p_le = pdf_le(&dist_sum, shifted);

        result[v] =
            p_good * p_ge +
            p_bad * p_le;
    }

    result.to_probabilities();

    result
}

fn derive_from_inequality_smaller_prob<const ETA: usize>(
    dist_sum: Vec<f64>,
    value: i16,
    coeff: i16,
    prob_correct: f64,
) -> CheckMsg<ETA> {

    let mut result = CheckMsg::new();

    let p_good = prob_correct.clamp(0.0, 1.0);
    let p_bad = 1.0 - p_good;

    let low = -(ETA as i16) / 2;
    let high = low + ETA as i16 - 1;

    for v in low..=high {

        let shifted = value - coeff * v;

        let p_le = pdf_le(&dist_sum, shifted);
        let p_ge = pdf_ge(&dist_sum, shifted);

        result[v] =
            p_good * p_le +
            p_bad * p_ge;
    }

    result.to_probabilities();

    result
}
