use crate::bin_tree::BinMultTree;
use crate::bin_var_node::{BinVariableNode, CtrlMsg, CtrlMsgA};
use crate::check_msg::CheckMsg;
use crate::check_nodes::{multiply_pointwise, ifft, CmpOperator, ProbCheckNode};
use std::collections::HashMap;

use belief_propagation::{
    BPError,
    BPGraph,
    BPResult,
    Msg,
    Probability,
};

use crossbeam;
use pyo3::prelude::*;
use pyo3::{create_exception, PyResult};

use rustfft::{
    num_complex::Complex,
    FftPlanner,
};

use std::convert::TryInto;

#[cfg(not(feature = "frodo640"))]
const N: usize = 1024;

#[cfg(feature = "frodo640")]
const N: usize = 4096;

#[cfg(feature = "kyber1024")]
const K: usize = 2048;

#[cfg(feature = "kyber768")]
const K: usize = 1536;

#[cfg(feature = "kyber512")]
const K: usize = 1024;

#[cfg(feature = "frodo640")]
const K: usize = 1280;

#[cfg(feature = "kyber1024")]
const ETA: usize = 5;

#[cfg(feature = "kyber768")]
const ETA: usize = 5;

#[cfg(feature = "kyber512")]
const ETA: usize = 7;

#[cfg(feature = "frodo640")]
const ETA: usize = 25;

const EPS: f64 = 1e-100;

create_exception!(
    check_bp,
    PyCheckGraphError,
    pyo3::exceptions::PyException
);

#[derive(Debug)]
pub struct CheckGraphError {
    desc: String,
}

impl CheckGraphError {
    pub fn new(desc: String) -> Self {
        Self { desc }
    }

    pub fn from_bp(err: BPError) -> Self {
        Self {
            desc: err.to_string(),
        }
    }
}

impl std::fmt::Display for CheckGraphError {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        write!(
            f,
            "An error occured in belief_propagation: {}",
            self.desc
        )
    }
}

impl std::error::Error for CheckGraphError {}

impl From<BPError> for CheckGraphError {
    fn from(err: BPError) -> Self {
        Self::from_bp(err)
    }
}

impl From<CheckGraphError> for PyErr {
    fn from(err: CheckGraphError) -> Self {
        PyCheckGraphError::new_err(err.to_string())
    }
}

#[derive(Clone)]
struct ManualCheck<const K: usize> {
    coeffs: [i16; K],
    value: i16,
    op: CmpOperator,
    prob_correct: f64,
    connections: Vec<usize>,
}

#[pyclass]
pub struct CheckGraph {
    // Original BPGraph is kept for SBP / old propagation.
    g: BPGraph<i16, CheckMsg<ETA>, CtrlMsg, CtrlMsgA>,
    var_nodes: usize,

    // Explicit state for manual HBP.
    // beliefs_log[j] stores Q_j in log-domain.
    // r_msgs_log[m][j] stores log R_{m,j}. Neutral message is zero log-vector.
    priors: Vec<CheckMsg<ETA>>,
    beliefs_log: Vec<CheckMsg<ETA>>,
    r_msgs_log: Vec<Vec<CheckMsg<ETA>>>,
    manual_checks: Vec<ManualCheck<K>>,
    use_manual_results: bool,
}

#[pymethods]
impl CheckGraph {
    #[new]
    fn new() -> Self {
        let mut g = BPGraph::new();

        g.set_normalize(false);

        Self {
            g,
            var_nodes: 0,
            priors: Vec::new(),
            beliefs_log: Vec::new(),
            r_msgs_log: Vec::new(),
            manual_checks: Vec::new(),
            use_manual_results: false,
        }
    }

    fn add_var_nodes(
        &mut self,
        prior: HashMap<i16, f64>,
    ) -> PyResult<()> {
        let mut prior_msg = CheckMsg::new();

        for (v, p) in prior {
            prior_msg[v] = p;
        }

        prior_msg.normalize()
            .map_err(CheckGraphError::from_bp)?;

        for i in 0..K {
            let mut node = BinVariableNode::new();

            node.set_prior(&prior_msg)
                .map_err(CheckGraphError::from_bp)?;

            self.g.add_node(i.to_string(), Box::new(node));

            self.priors.push(prior_msg);
            self.beliefs_log.push(to_log_msg(&prior_msg));
            self.var_nodes += 1;
        }

        Ok(())
    }

    fn add_inequality_prob(
        &mut self,
        name: String,
        coefficients: Vec<i16>,
        value: i16,
        is_smaller: bool,
        prob_correct: f64,
    ) -> PyResult<usize> {

        if self.var_nodes != K {
            return Err(PyErr::from(
                CheckGraphError::new(
                    format!(
                        "Wrong number of variables. Expected {}, got {}",
                        K,
                        self.var_nodes
                    )
                )
            ));
        }

        if coefficients.len() != self.var_nodes {
            return Err(PyErr::from(
                CheckGraphError::new(
                    format!(
                        "Wrong number of coefficients. Expected {}, got {}",
                        self.var_nodes,
                        coefficients.len()
                    )
                )
            ));
        }

        let op = if is_smaller {
            CmpOperator::SmallerEq
        } else {
            CmpOperator::GreaterEq
        };

        let coeff_array: [i16; K] =
            coefficients.clone()
                .try_into()
                .unwrap();

        let connections: Vec<usize> = coefficients
            .iter()
            .enumerate()
            .filter_map(|(idx, &c)| if c != 0 { Some(idx) } else { None })
            .collect();

        self.manual_checks.push(ManualCheck {
            coeffs: coeff_array,
            value,
            op,
            prob_correct: prob_correct.clamp(0.0, 1.0),
            connections,
        });

        // Adding a new check invalidates the old manual-HBP R state until ini() is called again.
        self.use_manual_results = false;

        let check_node: ProbCheckNode<K, ETA> =
            ProbCheckNode::new(
                coeff_array,
                value,
                op,
                N,
                prob_correct,
            );

        let idx = self.g.add_node(
            name,
            Box::new(check_node),
        );

        for (n, &c) in coefficients.iter().enumerate() {
            if c != 0 {
                self.g
                    .add_edge(n, idx)
                    .map_err(CheckGraphError::from_bp)?;
            }
        }

        Ok(idx)
    }


    fn add_inequality(
        &mut self,
        name: String,
        coefficients: Vec<i16>,
        value: i16,
        is_smaller: bool,
    ) -> PyResult<usize> {
        self.add_inequality_prob(name, coefficients, value, is_smaller, 1.0)
    }


    fn ini(&mut self) -> PyResult<()> {
        self.g
            .initialize()
            .map_err(CheckGraphError::from_bp)?;

        // Manual HBP initialization.
        // R messages are neutral in log-domain: all zeros. Since Q is normalized
        // after each group, adding/subtracting a constant log-vector is unnecessary.
        self.beliefs_log = self.priors
            .iter()
            .map(to_log_msg)
            .collect();

        let neutral_r = zero_log_msg::<ETA>();
        self.r_msgs_log = vec![
            vec![neutral_r; self.var_nodes];
            self.manual_checks.len()
        ];

        self.use_manual_results = false;

        Ok(())
    }

    fn propagate(
        &mut self,
        steps: usize,
        threads: u32,
    ) -> PyResult<()> {

        // Standard SBP/CABP path uses BPGraph results, not manual HBP results.
        self.use_manual_results = false;

        if threads == 0 {
            return Err(PyErr::from(
                CheckGraphError::new(
                    "threads must be > 0".into()
                )
            ));
        }

        if threads == 1 {
            self.g
                .propagate(steps)
                .map_err(CheckGraphError::from_bp)?;
        } else {
            self.g
                .propagate_threaded(
                    steps,
                    threads,
                )
                .map_err(CheckGraphError::from_bp)?;
        }

        Ok(())
    }

    fn propagate_hybrid(
        &mut self,
        steps: usize,
        group_size: usize,
    ) -> PyResult<()> {
        self.propagate_grouped_hybrid(steps, group_size, group_size as u32)
    }

    fn propagate_grouped_hybrid(
        &mut self,
        steps: usize,
        group_size: usize,
        threads: u32,
    ) -> PyResult<()> {
        if group_size == 0 {
            return Err(PyErr::from(CheckGraphError::new(
                "group_size must be > 0".into(),
            )));
        }

        if threads == 0 {
            return Err(PyErr::from(CheckGraphError::new(
                "threads must be > 0".into(),
            )));
        }

        if self.manual_checks.is_empty() {
            return Ok(());
        }

        if self.beliefs_log.len() != self.var_nodes
            || self.r_msgs_log.len() != self.manual_checks.len()
        {
            return Err(PyErr::from(CheckGraphError::new(
                "Manual HBP state is not initialized. Call ini() before propagate_hybrid().".into(),
            )));
        }

        let m = self.manual_checks.len();
        let worker_count = std::cmp::max(1, threads as usize);

        for _ in 0..steps {
            for group_start in (0..m).step_by(group_size) {
                let group_end = std::cmp::min(group_start + group_size, m);

                // 1. old_sum[j] = sum_{check in group} log R_old[check][j]
                let mut old_sum = vec![zero_log_msg::<ETA>(); self.var_nodes];

                for check_id in group_start..group_end {
                    for &j in &self.manual_checks[check_id].connections {
                        old_sum[j].add_assign(&self.r_msgs_log[check_id][j]);
                    }
                }

                // Snapshot Q before this group. Every check in the group must use
                // this same pre-group Q. This is the SBP-inside-group condition.
                let q_snapshot = self.beliefs_log.clone();

                // 2. For every check in the group, compute q_mj = exp(Q_j - log R_old[m][j])
                //    and then compute R_new[m][j]. Checks are independent here, so this part
                //    is parallelized like SBP.
                let new_group_messages = compute_group_updates_parallel(
                    &self.manual_checks,
                    &self.r_msgs_log,
                    &q_snapshot,
                    group_start,
                    group_end,
                    worker_count,
                )?;

                // 3. Store new R and compute new_sum[j] = sum_{check in group} log R_new[check][j]
                let mut new_sum = vec![zero_log_msg::<ETA>(); self.var_nodes];

                for (check_id, messages) in new_group_messages {
                    for (j, r_prob) in messages {
                        let r_log = to_log_msg(&r_prob);
                        self.r_msgs_log[check_id][j] = r_log;
                        new_sum[j].add_assign(&r_log);
                    }
                }

                // 4. One CABP-style belief refresh after the whole group finishes:
                //    Q[j] = Q[j] - old_sum[j] + new_sum[j]
                // No Q update happens inside the group.
                for j in 0..self.var_nodes {
                    self.beliefs_log[j].sub_assign(&old_sum[j]);
                    self.beliefs_log[j].add_assign(&new_sum[j]);
                    normalize_log_msg(&mut self.beliefs_log[j]);
                }
            }
        }

        self.use_manual_results = true;
        Ok(())
    }

    fn get_result(
        &self,
        node: usize,
    ) -> PyResult<HashMap<i16, f64>> {

        if self.use_manual_results {
            if node >= self.var_nodes {
                return Err(PyErr::from(CheckGraphError::new(
                    format!("Variable node index {} out of bounds", node),
                )));
            }

            return Ok(log_msg_to_hashmap(&self.beliefs_log[node]));
        }

        let mut res =
            self.g
                .get_result(node)
                .map_err(CheckGraphError::from_bp)?
                .ok_or(
                    CheckGraphError::new(
                        "Node did not return result".into()
                    )
                )?;

        sanitize_distribution(&mut res);

        Ok(res)
    }

    fn get_results(
        &self,
        thread_count: usize,
    ) -> PyResult<
        HashMap<
            usize,
            Option<(HashMap<i16, Probability>, f64)>
        >
    > {

        if self.use_manual_results {
            let mut results = HashMap::new();
            for node in 0..self.var_nodes {
                let probs = log_msg_to_hashmap(&self.beliefs_log[node]);
                let ent = calc_entropy(&probs);
                results.insert(node, Some((probs, ent)));
            }
            return Ok(results);
        }

        Ok(fetch_results_parallel(
            &self.g,
            (0..self.var_nodes).collect(),
            thread_count,
        )
        .map_err(CheckGraphError::from_bp)?)
    }
}


#[inline(always)]
fn zero_log_msg<const ETA: usize>() -> CheckMsg<ETA> {
    CheckMsg::from_data([0.0; ETA])
}

fn to_log_msg<const ETA: usize>(msg: &CheckMsg<ETA>) -> CheckMsg<ETA> {
    let mut out = *msg;
    for v in &mut out.data {
        *v = v.max(EPS).ln();
    }
    normalize_log_msg(&mut out);
    out
}

fn exp_normalize_msg<const ETA: usize>(msg: &CheckMsg<ETA>) -> CheckMsg<ETA> {
    let max_v = msg
        .data
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    if !max_v.is_finite() {
        return CheckMsg::from_data([1.0 / ETA as f64; ETA]);
    }

    let mut out = CheckMsg::new();
    let mut sum = 0.0;

    for i in 0..ETA {
        out.data[i] = (msg.data[i] - max_v).exp();
        sum += out.data[i];
    }

    if !sum.is_finite() || sum <= EPS {
        out.data.fill(1.0 / ETA as f64);
    } else {
        let inv_sum = 1.0 / sum;
        for v in &mut out.data {
            *v *= inv_sum;
        }
    }

    out
}

fn normalize_log_msg<const ETA: usize>(msg: &mut CheckMsg<ETA>) {
    let max_v = msg
        .data
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    if !max_v.is_finite() {
        msg.data.fill(0.0);
        return;
    }

    for v in &mut msg.data {
        *v -= max_v;
        if !v.is_finite() {
            *v = -690.7755278982137;
        }
    }
}

fn log_msg_to_hashmap<const ETA: usize>(msg: &CheckMsg<ETA>) -> HashMap<i16, f64> {
    let prob = exp_normalize_msg(msg);
    let mut res = HashMap::new();
    let low = -(ETA as i16) / 2;

    for i in 0..ETA {
        res.insert(low + i as i16, prob.data[i]);
    }

    res
}

fn compute_group_updates_parallel(
    checks: &[ManualCheck<K>],
    r_msgs_log: &[Vec<CheckMsg<ETA>>],
    q_snapshot: &[CheckMsg<ETA>],
    group_start: usize,
    group_end: usize,
    worker_count: usize,
) -> PyResult<Vec<(usize, Vec<(usize, CheckMsg<ETA>)>)>> {
    let ids: Vec<usize> = (group_start..group_end).collect();
    let chunk_size = std::cmp::max(1, (ids.len() + worker_count - 1) / worker_count);

    crossbeam::scope(|scope| {
        let mut handles = Vec::new();

        for chunk in ids.chunks(chunk_size) {
            handles.push(scope.spawn(move |_| {
                let mut local = Vec::new();

                for &check_id in chunk {
                    let check = &checks[check_id];
                    let mut q_msgs = Vec::with_capacity(check.connections.len());

                    for &j in &check.connections {
                        let mut q_log = q_snapshot[j];
                        q_log.sub_assign(&r_msgs_log[check_id][j]);
                        let q_prob = exp_normalize_msg(&q_log);
                        q_msgs.push((j, q_prob));
                    }

                    let new_r = manual_check_update(check, q_msgs)
                        .map_err(CheckGraphError::from_bp)?;
                    local.push((check_id, new_r));
                }

                Ok::<_, CheckGraphError>(local)
            }));
        }

        let mut combined = Vec::new();

        for handle in handles {
            let local = handle
                .join()
                .map_err(|_| CheckGraphError::new("HBP worker thread panicked".into()))??;
            combined.extend(local);
        }

        Ok::<_, CheckGraphError>(combined)
    })
    .map_err(|_| PyErr::from(CheckGraphError::new("HBP scoped threading failed".into())))?
    .map_err(PyErr::from)
}

fn manual_check_update(
    check: &ManualCheck<K>,
    q_msgs: Vec<(usize, CheckMsg<ETA>)>,
) -> BPResult<Vec<(usize, CheckMsg<ETA>)>> {
    if q_msgs.is_empty() {
        return Ok(Vec::new());
    }

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(N);
    let ifft_plan = planner.plan_fft_inverse(N);

    let leafs: Vec<Vec<Complex<f64>>> = q_msgs
        .iter()
        .map(|(node_idx, msg)| {
            msg.mult_and_transform(check.coeffs[*node_idx], N, &fft)
        })
        .collect();

    let products = BinMultTree::new(leafs, multiply_pointwise).calculate();

    let partials: Vec<Vec<f64>> = products
        .into_iter()
        .map(|prd| ifft(prd, &ifft_plan))
        .collect();

    let mut out = Vec::with_capacity(q_msgs.len());

    for (dist_sum, (node_idx, _)) in partials.into_iter().zip(q_msgs.into_iter()) {
        let coeff = check.coeffs[node_idx];
        let msg = match check.op {
            CmpOperator::GreaterEq => derive_manual_greater_prob(
                dist_sum,
                check.value,
                coeff,
                check.prob_correct,
            ),
            CmpOperator::SmallerEq => derive_manual_smaller_prob(
                dist_sum,
                check.value,
                coeff,
                check.prob_correct,
            ),
        };
        out.push((node_idx, msg));
    }

    Ok(out)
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

fn pdf_le_manual(data: &[f64], value: i16) -> f64 {
    match centered_index(data.len(), value) {
        Some(idx) => data[..=idx].iter().sum(),
        None => {
            if value < -(data.len() as i16 / 2) { 0.0 } else { 1.0 }
        }
    }
}

fn pdf_ge_manual(data: &[f64], value: i16) -> f64 {
    match centered_index(data.len(), value) {
        Some(idx) => data[idx..].iter().sum(),
        None => {
            if value < -(data.len() as i16 / 2) { 1.0 } else { 0.0 }
        }
    }
}

fn derive_manual_greater_prob<const ETA: usize>(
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
        let p_ge = pdf_ge_manual(&dist_sum, shifted);
        let p_le = pdf_le_manual(&dist_sum, shifted);
        result[v] = p_good * p_ge + p_bad * p_le;
    }

    result.to_probabilities();
    result
}

fn derive_manual_smaller_prob<const ETA: usize>(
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
        let p_le = pdf_le_manual(&dist_sum, shifted);
        let p_ge = pdf_ge_manual(&dist_sum, shifted);
        result[v] = p_good * p_le + p_bad * p_ge;
    }

    result.to_probabilities();
    result
}

fn fetch_results_parallel(
    g: &BPGraph<
        i16,
        CheckMsg<ETA>,
        CtrlMsg,
        CtrlMsgA,
    >,
    nodes: Vec<usize>,
    thread_count: usize,
) -> BPResult<
    HashMap<
        usize,
        Option<(HashMap<i16, Probability>, f64)>
    >
> {

    crossbeam::scope(|scope| {

        let chunk_size =
            std::cmp::max(
                1,
                nodes.len() / thread_count.max(1),
            );

        let mut handles = Vec::new();

        for chunk in nodes.chunks(chunk_size) {

            handles.push(scope.spawn(move |_| {

                let mut local = Vec::new();

                for node in chunk {

                    let res = g.get_result(*node)
                        .map(|r| {

                            r.map(|mut probs| {

                                sanitize_distribution(
                                    &mut probs
                                );

                                let ent =
                                    calc_entropy(&probs);

                                (probs, ent)
                            })
                        });

                    local.push((*node, res));
                }

                local
            }));
        }

        let mut results = HashMap::new();

        for h in handles {

            let local =
                h.join()
                    .expect("Thread join failed");

            for (node, res) in local {
                results.insert(node, res?);
            }
        }

        Ok(results)

    }).expect("Scoped threading failed")
}

fn sanitize_distribution(
    probs: &mut HashMap<i16, f64>
) {

    for (_, p) in probs.iter_mut() {

        if !p.is_finite() || *p < 0.0 {
            *p = 0.0;
        }
    }

    let sum: f64 = probs.values().sum();

    if sum < EPS {

        let uniform =
            1.0 / probs.len() as f64;

        for (_, p) in probs.iter_mut() {
            *p = uniform;
        }

        return;
    }

    for (_, p) in probs.iter_mut() {
        *p /= sum;
    }
}

fn calc_entropy(
    probs: &HashMap<i16, Probability>
) -> f64 {

    let mut ent = 0.0;

    for (_, p) in probs {

        if *p > EPS {
            ent -= p * p.log2();
        }
    }

    ent
}


#[pyfunction]
pub fn test_fft_2(
    op0: Vec<f64>,
    op1: Vec<f64>,
) -> (Vec<f64>, Vec<f64>) {

    let mut res_conv =
        vec![0.0; op0.len() + op1.len()];

    for (v0, p0) in op0.iter().enumerate() {
        for (v1, p1) in op1.iter().enumerate() {
            res_conv[v0 + v1] += p0 * p1;
        }
    }

    let n = op0.len() + op1.len();

    let mut planner = FftPlanner::new();

    let fft = planner.plan_fft_forward(n);
    let ifft = planner.plan_fft_inverse(n);

    let mut op0_fft =
        vec![Complex { re: 0.0, im: 0.0 }; n];

    let mut op1_fft =
        vec![Complex { re: 0.0, im: 0.0 }; n];

    for i in 0..op0.len() {

        op0_fft[i].re = op0[i];
        op1_fft[i].re = op1[i];
    }

    fft.process(&mut op0_fft);
    fft.process(&mut op1_fft);

    let mut res_fft: Vec<Complex<f64>> =
        op0_fft
            .iter()
            .zip(op1_fft.iter())
            .map(|(a, b)| a * b)
            .collect();

    ifft.process(&mut res_fft);

    let res: Vec<f64> =
        res_fft
            .iter()
            .map(|c| c.re / n as f64)
            .collect();

    (res_conv, res)
}

#[pyfunction]
pub fn test_fft_3(op0: Vec<f64>, op1: Vec<f64>, op2: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    let mut res_conv = vec![0.0; op0.len() + op1.len() + op2.len()];
    let mut res_temp = vec![0.0; op0.len() + op1.len()];
    for (v0, p0) in op0.iter().enumerate() {
        for (v1, p1) in op1.iter().enumerate() {
            res_temp[v0 + v1] += p0 * p1;
        }
    }
    for (vp, pp) in res_temp.iter().enumerate() {
        for (v2, p2) in op2.iter().enumerate() {
            res_conv[vp + v2] += pp * p2;
        }
    }
    let n = 3 * op0.len();
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n);
    let ifft = planner.plan_fft_inverse(n);
    let mut op0_fft_in = vec![Complex { re: 0.0, im: 0.0 }; n];
    let mut op1_fft_in = vec![Complex { re: 0.0, im: 0.0 }; n];
    let mut op2_fft_in = vec![Complex { re: 0.0, im: 0.0 }; n];
    for i in 0..op0.len() {
        let idx = if i < op0.len() / 2 {
            n + (i - op0.len() / 2)
        } else {
            i - op0.len() / 2
        };
        op0_fft_in[idx] = Complex {
            re: op0[i],
            im: 0.0,
        };
        op1_fft_in[idx] = Complex {
            re: op1[i],
            im: 0.0,
        };
        op2_fft_in[idx] = Complex {
            re: op2[i],
            im: 0.0,
        };
    }
    fft.process(&mut op0_fft_in);
    fft.process(&mut op1_fft_in);
    let res_fft: Vec<Complex<f64>> = op0_fft_in
        .iter()
        .zip(op1_fft_in.iter())
        .map(|(p0, p1)| p0 * p1)
        .collect();
    //ifft.process(&mut res_fft);

    //println!("{:?}\n", res_fft.iter().map(|p| p.re).collect::<Vec<f64>>());
    //println!("{:?}\n", op2_fft_in);
    //println!("{:?}\n\n", res_temp);
    //fft.process(&mut res_fft);
    //println!("FFT: {:?}\n\n", res_fft);
    //res_fft.iter_mut().for_each(|p| *p/=n as f64);
    fft.process(&mut op2_fft_in);
    //println!("FFT: {:?}\n\n", op2_fft_in);
    //op2_fft_in.iter_mut().for_each(|p| *p/=(n as f64).sqrt());

    let mut res_fft2: Vec<Complex<f64>> = res_fft
        .iter()
        .zip(op2_fft_in.iter())
        .map(|(p0, p1)| p0 * p1)
        .collect();

    //println!("FFT mult: {:?}\n\n", res_fft2);
    ifft.process(&mut res_fft2);
    //println!("IFFT mult: {:?}\n\n", res_fft2);

    let res_temp: Vec<f64> = res_fft2.iter().map(|c| c.re).collect();
    let mut res: Vec<f64> = vec![0.0; res_temp.len()];
    for (i, p) in res_temp[..n / 2].into_iter().enumerate() {
        res[i + n / 2] = *p / n as f64;
    }
    for (i, p) in res_temp[n / 2..].into_iter().enumerate() {
        res[i] = *p / n as f64;
    }
    (res_conv, res)
}