use super::*;
use crate::bin_tree::BinMultTree;
use crate::bin_var_node::{CtrlMsg, CtrlMsgA};
use crate::check_msg::CheckMsg;
use belief_propagation::{BPError, BPResult, NodeFunction, NodeIndex};
use rustfft::{num_complex::Complex, Fft};
use std::sync::Arc;

pub struct CheckNode<const K: usize, const ETA: usize> {
    n: usize,
    coeffs: [i16; K],
    value: i16,
    op: CmpOperator,
    fft: Arc<dyn Fft<f64>>,
    ifft: Arc<dyn Fft<f64>>,
    connections: Vec<NodeIndex>,
    enabled: bool,
}

impl<const K: usize, const ETA: usize> CheckNode<K, ETA> {
    pub fn new(
        coeffs: [i16; K],
        value: i16,
        op: CmpOperator,
        n: usize,
    ) -> Self {
        let mut planner = rustfft::FftPlanner::new();
        let fft = planner.plan_fft_forward(n);
        let ifft = planner.plan_fft_inverse(n);

        Self {
            n,
            coeffs,
            value,
            op,
            fft,
            ifft,
            connections: Vec::with_capacity(K),
            enabled: true,
        }
    }
    fn node_function_normal(
        &self,
        inbox: Vec<(NodeIndex, CheckMsg<ETA>)>,
    ) -> BPResult<Vec<(NodeIndex, CheckMsg<ETA>)>> {
        if inbox.is_empty() {
            return Ok(Vec::new());
        }

        let mut inbox_map = std::collections::HashMap::with_capacity(inbox.len());
        for (node_idx, msg) in inbox {
            inbox_map.insert(node_idx, msg);
        }
        let ordered_inbox: Vec<(NodeIndex, CheckMsg<ETA>)> = self
            .connections
            .iter()
            .filter_map(|&node_idx| inbox_map.remove(&node_idx).map(|msg| (node_idx, msg)))
            .collect();

        if ordered_inbox.len() != self.connections.len() {
            return Err(BPError::new(
                "CheckNode::node_function_normal".to_owned(),
                format!(
                    "Missing incoming messages: got {}, expected {}",
                    ordered_inbox.len(),
                    self.connections.len()
                ),
            ));
        }

        let leafs: Vec<Vec<Complex<f64>>> = ordered_inbox
            .iter()
            .map(|(node_idx, msg)| {
                msg.mult_and_transform(self.coeffs[*node_idx], self.n, &self.fft)
            })
            .collect();

        let products = BinMultTree::new(leafs, multiply_pointwise).calculate();
        let partials: Vec<Vec<f64>> = products
            .into_iter()
            .map(|prd| ifft(prd, &self.ifft))
            .collect();

        let res = match self.op {
            CmpOperator::GreaterEq => partials
                .into_iter()
                .zip(ordered_inbox.into_iter())
                .map(|(dist_sum, (node_idx, _))| {
                    (
                        node_idx,
                        derive_from_inequality_greater(
                            dist_sum,
                            self.value,
                            self.coeffs[node_idx],
                        ),
                    )
                })
                .collect(),
            CmpOperator::SmallerEq => partials
                .into_iter()
                .zip(ordered_inbox.into_iter())
                .map(|(dist_sum, (node_idx, _))| {
                    (
                        node_idx,
                        derive_from_inequality_smaller(
                            dist_sum,
                            self.value,
                            self.coeffs[node_idx],
                        ),
                    )
                })
                .collect(),
        };

        Ok(res)
    }

}

impl<const K: usize, const ETA: usize> NodeFunction<i16, CheckMsg<ETA>, CtrlMsg, CtrlMsgA>
    for CheckNode<K, ETA>
{
    fn node_function(
        &mut self,
        inbox: Vec<(NodeIndex, CheckMsg<ETA>)>,
    ) -> BPResult<Vec<(NodeIndex, CheckMsg<ETA>)>> {

        if !self.enabled {
            return Ok(Vec::new());
        }

        self.node_function_normal(inbox)
    }

    fn number_inputs(&self) -> Option<usize> {
        Some(self.coeffs.iter().filter(|&&c| c != 0).count())
    }

    fn is_factor(&self) -> bool {
        true
    }

    fn get_prior(&self) -> Option<CheckMsg<ETA>> {
        None
    }
    fn initialize(&mut self, connections: Vec<NodeIndex>) -> BPResult<()> {
        let expected = self.coeffs.iter().filter(|&&c| c != 0).count();

        if connections.len() != expected {
            return Err(BPError::new(
                "CheckNode::initialize".to_string(),
                format!("Expected {}, got {}", expected, connections.len()),
            ));
        }

        self.connections = connections;
        Ok(())
    }

    fn reset(&mut self) -> BPResult<()> {
        Ok(())
    }

    fn is_ready(
        &self,
        recv_from: &Vec<(NodeIndex, CheckMsg<ETA>)>,
        _step: usize,
    ) -> BPResult<bool> {
        Ok(recv_from.len() == self.connections.len())
    }

    fn send_control_message(&mut self, ctrl_msg: CtrlMsg) -> BPResult<CtrlMsgA> {
        match ctrl_msg {
            CtrlMsg::Enable => self.enabled = true,
            CtrlMsg::Disable => self.enabled = false,
            _ => {}
        }
        Ok(CtrlMsgA::None)
    }
}