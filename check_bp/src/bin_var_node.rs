
use crate::check_msg::CheckMsg;
use belief_propagation::{BPError, BPResult, Msg, NodeFunction, NodeIndex};

use std::collections::HashMap;

#[derive(Clone)]
pub enum CtrlMsg {
    Enable,
    Disable,
    ResetMessages,
    SetFixed(i16),
    GetFixed,
}

#[derive(Clone)]
pub enum CtrlMsgA {
    None,
    Fixed(bool),
}

impl Default for CtrlMsgA {
    fn default() -> Self {
        Self::None
    }
}

const EPS: f64 = 1e-8;
const DAMPING: f64 = 1.0;

#[inline(always)]
fn to_log<const ETA: usize>(msg: &mut CheckMsg<ETA>) {
    for p in &mut msg.data {
        *p = p.max(EPS).ln();
    }
}

#[inline(always)]
fn normalize_log<const ETA: usize>(msg: &mut CheckMsg<ETA>) {
    let max = msg
        .data
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    if !max.is_finite() {
        msg.data.fill(0.0);
        return;
    }

    for v in &mut msg.data {
        *v -= max;
    }
}

#[inline(always)]
fn to_exp_normalized<const ETA: usize>(msg: &mut CheckMsg<ETA>) {
    let max = msg
        .data
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    if !max.is_finite() {
        msg.data.fill(1.0 / ETA as f64);
        return;
    }

    let mut sum = 0.0;

    for v in &mut msg.data {
        *v = (*v - max).exp();
        sum += *v;
    }

    if !sum.is_finite() || sum <= EPS {
        msg.data.fill(1.0 / ETA as f64);
        return;
    }

    let inv_sum = 1.0 / sum;

    for v in &mut msg.data {
        *v *= inv_sum;
    }
}

#[inline(always)]
fn zero_log<const ETA: usize>() -> CheckMsg<ETA> {
    CheckMsg::from_data([0.0; ETA])
}

#[derive(Clone)]
pub struct BinVariableNode<const ETA: usize> {
    connections: Option<Vec<NodeIndex>>,
    prior: Option<CheckMsg<ETA>>,
    log_q: Option<CheckMsg<ETA>>,
    incoming: HashMap<NodeIndex, CheckMsg<ETA>>,
    is_fixed: Option<i16>,
    enabled: bool,
    last_residual: f64,
}

impl<const ETA: usize> BinVariableNode<ETA> {
    pub fn new() -> Self {
        Self {
            connections: None,
            prior: None,
            log_q: None,
            incoming: HashMap::new(),
            is_fixed: None,
            enabled: true,
            last_residual: 0.0,
        }
    }

    pub fn residual(&self) -> f64 {
        self.last_residual
    }

    pub fn set_fixed(&mut self, value: Option<i16>) {
        self.is_fixed = value;
    }

    pub fn set_prior(&mut self, prior: &CheckMsg<ETA>) -> BPResult<()> {
        if self.prior.is_some() {
            return Err(BPError::new(
                "BinVariableNode::set_prior".into(),
                "Prior already set".into(),
            ));
        }

        self.prior = Some(*prior);

        Ok(())
    }
}

impl<const ETA: usize> NodeFunction<i16, CheckMsg<ETA>, CtrlMsg, CtrlMsgA>
    for BinVariableNode<ETA>
{
    fn get_prior(&self) -> Option<CheckMsg<ETA>> {
        self.prior
    }

    fn initialize(&mut self, connections: Vec<NodeIndex>) -> BPResult<()> {
        let prior = self.prior.ok_or_else(|| {
            BPError::new(
                "BinVariableNode".into(),
                "Missing prior".into(),
            )
        })?;

        self.connections = Some(connections.clone());

        let mut log_prior = prior;

        to_log(&mut log_prior);

        normalize_log(&mut log_prior);

        self.log_q = Some(log_prior);

        self.incoming.clear();

        for c in connections {
            self.incoming.insert(c, zero_log::<ETA>());
        }

        Ok(())
    }

    fn node_function(
        &mut self,
        inbox: Vec<(NodeIndex, CheckMsg<ETA>)>,
    ) -> BPResult<Vec<(NodeIndex, CheckMsg<ETA>)>> {

        if !self.enabled {
            return Ok(Vec::new());
        }
        if let Some(v) = self.is_fixed {

            let connections = self.connections.as_ref().ok_or_else(|| {
                BPError::new(
                    "BinVariableNode".into(),
                    "Not initialized".into(),
                )
            })?;

            let mut msg = CheckMsg::new();

            msg.set_fixed_value(v);

            return Ok(
                connections
                    .iter()
                    .map(|&c| (c, msg))
                    .collect()
            );
        }

        let log_q = self.log_q.as_mut().ok_or_else(|| {
            BPError::new(
                "BinVariableNode".into(),
                "log_q not initialized".into(),
            )
        })?;

        let old_q = *log_q;
        for (src, mut new_msg) in inbox {

            if !new_msg.is_valid() {
                continue;
            }

            to_log(&mut new_msg);

            let old_msg = self
                .incoming
                .get(&src)
                .copied()
                .unwrap_or_else(|| zero_log::<ETA>());

            // Q_j = Q_j - old log(r_mj) + new log(r_mj)
            log_q.sub_assign(&old_msg);
            log_q.add_assign(&new_msg);
            self.incoming.insert(src, new_msg);
        }
        for i in 0..ETA {
            log_q.data[i] =
                DAMPING * log_q.data[i]
                + (1.0 - DAMPING) * old_q.data[i];
        }

        normalize_log(log_q);
        self.last_residual = log_q.l1_distance(&old_q);
        let connections = self.connections.as_ref().ok_or_else(|| {
            BPError::new(
                "BinVariableNode".into(),
                "Not initialized".into(),
            )
        })?;

        let mut out = Vec::with_capacity(connections.len());

        for &dst in connections {

            let mut msg = *log_q;

            let incoming_msg = self.incoming.get(&dst).ok_or_else(|| {
                BPError::new(
                    "BinVariableNode".into(),
                    "Missing incoming message".into(),
                )
            })?;

            // q_ij = Q_j - r_ij

            msg.sub_assign(incoming_msg);

            normalize_log(&mut msg);

            to_exp_normalized(&mut msg);

            out.push((dst, msg));
        }

        Ok(out)
    }

    fn reset(&mut self) -> BPResult<()> {

        self.last_residual = 0.0;

        self.incoming.clear();

        if let Some(connections) = &self.connections {

            for &c in connections {
                self.incoming.insert(c, zero_log::<ETA>());
            }
        }

        if let Some(prior) = self.prior {

            let mut log_prior = prior;

            to_log(&mut log_prior);

            normalize_log(&mut log_prior);

            self.log_q = Some(log_prior);
        }

        Ok(())
    }

    fn is_factor(&self) -> bool {
        false
    }

    fn number_inputs(&self) -> Option<usize> {
        self.connections.as_ref().map(|c| c.len())
    }

    fn send_control_message(
        &mut self,
        ctrl_msg: CtrlMsg,
    ) -> BPResult<CtrlMsgA> {

        match ctrl_msg {

            CtrlMsg::Enable => {
                self.enabled = true;
                Ok(CtrlMsgA::None)
            }

            CtrlMsg::Disable => {
                self.enabled = false;
                Ok(CtrlMsgA::None)
            }

            CtrlMsg::SetFixed(v) => {
                self.is_fixed = Some(v);
                Ok(CtrlMsgA::None)
            }

            CtrlMsg::GetFixed => {
                Ok(CtrlMsgA::Fixed(self.is_fixed.is_some()))
            }

            CtrlMsg::ResetMessages => {
                self.reset()?;
                Ok(CtrlMsgA::None)
            }
        }
    }
    fn is_ready(
        &self,
        recv_from: &Vec<(NodeIndex, CheckMsg<ETA>)>,
        current_step: usize,
    ) -> BPResult<bool> {
        Ok(current_step == 0 || !recv_from.is_empty())
    }
}