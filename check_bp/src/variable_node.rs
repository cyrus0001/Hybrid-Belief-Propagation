use belief_propagation::{BPError, BPResult, Msg, NodeFunction, NodeIndex};
use crate::bin_var_node::{CtrlMsg, CtrlMsgA};
use std::collections::{HashMap, HashSet};

#[derive(Clone)]
pub struct VariableNode<T, MsgT: Msg<T>> {
    connections: Option<Vec<NodeIndex>>,
    prior: Option<MsgT>,
    incoming: HashMap<NodeIndex, MsgT>,
    outgoing: HashMap<NodeIndex, MsgT>,
    active_neighbors: HashSet<NodeIndex>,
    phantom: std::marker::PhantomData<T>,
}

impl<T, MsgT: Msg<T>> VariableNode<T, MsgT>
where
    MsgT: Clone,
{
    pub fn new() -> Self {
        Self {
            connections: None,
            prior: None,
            incoming: HashMap::new(),
            outgoing: HashMap::new(),
            active_neighbors: HashSet::new(),
            phantom: std::marker::PhantomData,
        }
    }

    pub fn set_prior(&mut self, prior: &MsgT) -> BPResult<()> {
        if self.prior.is_some() {
            return Err(BPError::new(
                "VariableNode::set_prior".into(),
                "Prior already set".into(),
            ));
        }

        self.prior = Some(prior.clone());
        Ok(())
    }
}

impl<T, MsgT> NodeFunction<T, MsgT, CtrlMsg, CtrlMsgA>
    for VariableNode<T, MsgT>
where
    MsgT: Msg<T> + Clone,
{
    fn is_ready(
        &self,
        recv_from: &Vec<(NodeIndex, MsgT)>,
        step: usize,
    ) -> BPResult<bool> {
        Ok(step == 0 || !recv_from.is_empty())
    }

    fn get_prior(&self) -> Option<MsgT> {
        self.prior.clone()
    }

    fn initialize(
        &mut self,
        connections: Vec<NodeIndex>,
    ) -> BPResult<()> {
        self.connections = Some(connections.clone());
        self.active_neighbors = connections.iter().cloned().collect();

        for idx in &connections {
            let mut msg = MsgT::new();
            msg.normalize()?;

            self.incoming.insert(*idx, msg.clone());
            self.outgoing.insert(*idx, msg);
        }

        Ok(())
    }

    fn node_function(
        &mut self,
        inbox: Vec<(NodeIndex, MsgT)>,
    ) -> BPResult<Vec<(NodeIndex, MsgT)>> {
        let connections = self.connections.as_ref().ok_or_else(|| {
            BPError::new(
                "VariableNode".into(),
                "Not initialized".into(),
            )
        })?;

        let prior = self.prior.as_ref().ok_or_else(|| {
            BPError::new(
                "VariableNode".into(),
                "No prior".into(),
            )
        })?;

        for (src, msg) in inbox {
            self.incoming.insert(src, msg);
        }

        let mut outputs = Vec::with_capacity(connections.len());

        for &dst in connections {
            if !self.active_neighbors.is_empty()
                && !self.active_neighbors.contains(&dst)
            {
                continue;
            }

            let mut msg = prior.clone();

            for (src, incoming_msg) in &self.incoming {
                if *src != dst {
                    msg.mult_msg(incoming_msg);
                }
            }

            msg.normalize()?;

            self.outgoing.insert(dst, msg.clone());
            outputs.push((dst, msg));
        }

        Ok(outputs)
    }

    fn reset(&mut self) -> BPResult<()> {
        self.incoming.clear();
        self.outgoing.clear();

        if let Some(conns) = &self.connections {
            self.active_neighbors = conns.iter().cloned().collect();

            for &idx in conns {
                let mut msg = MsgT::new();
                msg.normalize()?;

                self.incoming.insert(idx, msg.clone());
                self.outgoing.insert(idx, msg);
            }
        } else {
            self.active_neighbors.clear();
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
                if let Some(conns) = &self.connections {
                    self.active_neighbors =
                        conns.iter().cloned().collect();
                }
            }

            CtrlMsg::Disable => {
                self.active_neighbors.clear();
            }

            CtrlMsg::ResetMessages => {
                self.reset()?;
            }

            _ => {}
        }
        Ok(CtrlMsgA::None)
    }
}