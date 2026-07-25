use super::*;
use crate::bin_tree::BinMultTree;
use crate::bin_var_node::{CtrlMsg, CtrlMsgA};
use crate::check_msg::CheckMsg;
use crate::check_nodes::CmpOperator;
use belief_propagation::{BPError, BPResult, NodeFunction, NodeIndex};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::sync::Arc;

pub struct ProbCheckNode<const K: usize, const ETA: usize> {
    n: usize,
    coeffs: [i16; K],
    value: i16,
    op: CmpOperator,
    fft: Arc<dyn Fft<f64>>,
    ifft: Arc<dyn Fft<f64>>,
    connections: Vec<NodeIndex>,
    prob_correct: f64,
    enabled: bool,
}

impl<const K: usize, const ETA: usize> ProbCheckNode<K, ETA> {
    pub fn new(
        coeffs: [i16; K],
        value: i16,
        op: CmpOperator,
        n: usize,
        prob_correct: f64,
    ) -> Self {
        let mut planner = FftPlanner::new();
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
            prob_correct: prob_correct.clamp(0.0, 1.0),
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

        // BPGraph does not guarantee that inbox order is the same as the stored
        // connection order. The binary tree returns products in leaf order, so we
        // force a deterministic order before zipping partial products back to nodes.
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
                "ProbCheckNode::node_function_normal".to_owned(),
                format!(
                    "Missing incoming messages: got {}, expected {}",
                    ordered_inbox.len(),
                    self.connections.len()
                ),
            ));
        }

        let leafs: Vec<Vec<Complex<f64>>> = ordered_inbox
            .iter()
            .map(|(node_index, msg)| {
                // Forward FFT is unnormalized in rustfft. Do not divide here;
                // the inverse transform is scaled once in ifft().
                msg.mult_and_transform(self.coeffs[*node_index], self.n, &self.fft)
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
                        derive_from_inequality_greater_prob(
                            dist_sum,
                            self.value,
                            self.coeffs[node_idx],
                            self.prob_correct,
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
                        derive_from_inequality_smaller_prob(
                            dist_sum,
                            self.value,
                            self.coeffs[node_idx],
                            self.prob_correct,
                        ),
                    )
                })
                .collect(),
        };

        Ok(res)
    }

    // fn node_function_normal(
    //     &self,
    //     inbox: Vec<(NodeIndex, CheckMsg<ETA>)>,
    // ) -> BPResult<Vec<(NodeIndex, CheckMsg<ETA>)>> {
    //     if inbox.is_empty() {
    //         return Ok(Vec::new());
    //     }
    //     let leafs: Vec<Vec<Complex<f64>>> = inbox
    //         .iter()
    //         .map(|(node_index, msg)| {
    //             msg.mult_and_transform(self.coeffs[*node_index], self.n, &self.fft)
    //                 .into_iter()
    //                 .map(|p| p / self.n as f64)
    //                 .collect()
    //         })
    //         .collect();

    //     let products = BinMultTree::new(leafs, multiply_pointwise).calculate();

    //     let partials: Vec<Vec<f64>> = products
    //         .into_iter()
    //         .map(|prd| ifft(prd, &self.ifft))
    //         .collect();

    //     let res = match self.op {
    //         CmpOperator::GreaterEq => partials
    //             .into_iter()
    //             .zip(inbox.into_iter())
    //             .map(|(dist_sum, ib)| {
    //                 (
    //                     ib.0,
    //                     derive_from_inequality_greater_prob(
    //                         dist_sum,
    //                         self.value,
    //                         self.coeffs[ib.0],
    //                         self.prob_correct,
    //                     ),
    //                 )
    //             })
    //             .collect(),

    //         CmpOperator::SmallerEq => partials
    //             .into_iter()
    //             .zip(inbox.into_iter())
    //             .map(|(dist_sum, ib)| {
    //                 (
    //                     ib.0,
    //                     derive_from_inequality_smaller_prob(
    //                         dist_sum,
    //                         self.value,
    //                         self.coeffs[ib.0],
    //                         self.prob_correct,
    //                     ),
    //                 )
    //             })
    //             .collect(),
    //     };

    //     Ok(res)
    // }
}

impl<const K: usize, const ETA: usize> NodeFunction<i16, CheckMsg<ETA>, CtrlMsg, CtrlMsgA>
    for ProbCheckNode<K, ETA>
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
            Err(BPError::new(
                "ProbCheckNode::initialize".to_owned(),
                format!(
                    "Wrong number ({}) of connections given; expected {} nonzero coefficients.",
                    connections.len(),
                    expected
                ),
            ))
        } else {
            self.connections = connections;
            Ok(())
        }
    }

    fn reset(&mut self) -> BPResult<()> {
        Ok(())
    }

    fn is_ready(
        &self,
        recv_from: &Vec<(NodeIndex, CheckMsg<ETA>)>,
        _current_step: usize,
    ) -> BPResult<bool> {
        Ok(recv_from.len() == self.connections.len())
    }

    fn send_control_message(&mut self, ctrl: CtrlMsg) -> BPResult<CtrlMsgA> {
        match ctrl {
            CtrlMsg::Enable => self.enabled = true,
            CtrlMsg::Disable => self.enabled = false,
            _ => {}
        }

        Ok(CtrlMsgA::None)
    }
}