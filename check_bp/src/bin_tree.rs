use pyo3::prelude::*;

pub struct BinMultTree<T: Clone> {
    downward_tree: Vec<Vec<T>>,
    upward_tree: Option<Vec<Vec<T>>>,
    layer_down: usize,
    layer_up: usize,
    mult: fn(&T, &T) -> T,
}

/// Point-wise multiplication used for FFT-domain convolution products.
///
/// Important for BP:
/// - Do not panic on underflow; return a neutral FFT message instead.
/// - Normalize only to avoid numerical overflow/underflow. The later IFFT
///   and probability normalization remove this arbitrary scale.
pub fn pointwise_mult(op0: &Vec<f64>, op1: &Vec<f64>) -> Vec<f64> {
    let mut res: Vec<f64> = op0
        .iter()
        .zip(op1.iter())
        .map(|(x0, x1)| x0 * x1)
        .collect();

    let max_val = res
        .iter()
        .copied()
        .fold(0.0_f64, |a, b| a.max(b.abs()));

    if !max_val.is_finite() || max_val <= 1e-300 {
        // Neutral element in frequency domain: multiplying by this does not
        // introduce artificial preference among coefficients.
        return vec![1.0; res.len()];
    }

    for p in &mut res {
        *p /= max_val;
        if !p.is_finite() {
            *p = 0.0;
        }
    }

    res
}

impl<T: Clone> BinMultTree<T> {
    pub fn new(leaves: Vec<T>, mult: fn(&T, &T) -> T) -> Self {
        assert!(!leaves.is_empty());

        Self {
            downward_tree: vec![leaves],
            upward_tree: None,
            layer_down: 0,
            layer_up: 0,
            mult,
        }
    }

    fn next_downward_layer(&mut self) {
        assert!(self.upward_tree.is_none());

        let already_calc_layer = self.layer_down;
        let to_calc_layer = self.layer_down + 1;
        let down_tree = &mut self.downward_tree;

        down_tree.push(Vec::with_capacity(
            (down_tree[already_calc_layer].len() + 1) / 2,
        ));

        let mut last = down_tree[already_calc_layer].len();
        let pad = last % 2 != 0;

        if pad {
            last -= 1;
        }

        for i in (0..last).step_by(2) {
            let prod = (self.mult)(
                &down_tree[already_calc_layer][i],
                &down_tree[already_calc_layer][i + 1],
            );
            down_tree[to_calc_layer].push(prod);
        }

        if pad {
            let last_elem = down_tree[already_calc_layer][last].clone();
            down_tree[to_calc_layer].push(last_elem);
        }

        self.layer_down += 1;
    }

    fn next_upward_layer(&mut self) {
        let down_tree = &mut self.downward_tree;
        let up_tree = self.upward_tree.as_mut().expect("Upward tree is none.");

        assert_eq!(up_tree.len(), self.layer_up + 1);
        assert!(self.layer_down > self.layer_up);

        let already_calc_layer = self.layer_up;
        let to_calc_layer = self.layer_up + 1;

        let down = down_tree.pop().expect("Downtree empty.");

        let mut len = down.len();
        let pad = len % 2 != 0;

        up_tree.push(Vec::with_capacity(down.len()));

        if pad {
            len -= 1;
        }

        for i in (0..len).step_by(2) {
            let op_down_0 = &down[i];
            let op_down_1 = &down[i + 1];
            let op_up = &up_tree[already_calc_layer][i / 2];

            let prod0 = (self.mult)(op_down_0, op_up);
            let prod1 = (self.mult)(op_down_1, op_up);

            // Reverse order is intentional: each output excludes the
            // corresponding sibling subtree.
            up_tree[to_calc_layer].push(prod1);
            up_tree[to_calc_layer].push(prod0);
        }

        if pad {
            let last_elem = up_tree[already_calc_layer][len / 2].clone();
            up_tree[to_calc_layer].push(last_elem);
        }

        self.layer_up += 1;
    }

    fn calculate_down(&mut self, prior: Option<&T>) {
        while self.downward_tree[self.layer_down].len() > 2 {
            self.next_downward_layer();
        }

        let mut last_down = self.downward_tree.pop().expect("No downward tree.");

        if last_down.len() == 1 {
            let only = last_down.pop().unwrap();
            self.upward_tree = match prior {
                Some(prior) => Some(vec![vec![(self.mult)(&only, prior)]]),
                None => Some(vec![vec![only]]),
            };
            return;
        }

        assert_eq!(last_down.len(), 2);

        let last_down1 = last_down.pop().unwrap();
        let last_down0 = last_down.pop().unwrap();

        self.upward_tree = match prior {
            Some(prior) => Some(vec![vec![
                (self.mult)(&last_down1, prior),
                (self.mult)(&last_down0, prior),
            ]]),
            None => Some(vec![vec![last_down1, last_down0]]),
        };
    }

    fn calculate_up(&mut self) {
        while self.layer_up < self.layer_down {
            self.next_upward_layer();
        }
    }

    pub fn calculate(mut self) -> Vec<T> {
        self.calculate_down(None);
        self.calculate_up();

        self.upward_tree
            .expect("No upward tree.")
            .remove(self.layer_up)
    }

    #[allow(dead_code)]
    pub fn calculate_with_prior(mut self, prior: &T) -> Vec<T> {
        self.calculate_down(Some(prior));
        self.calculate_up();

        self.upward_tree
            .expect("No upward tree.")
            .remove(self.layer_up)
    }
}

#[pyclass]
pub struct PyBinMultTreeList {
    tree: Option<BinMultTree<Vec<f64>>>,
}

#[pymethods]
impl PyBinMultTreeList {
    #[new]
    pub fn new(leaves: Vec<Vec<f64>>) -> Self {
        Self {
            tree: Some(BinMultTree::new(leaves, pointwise_mult)),
        }
    }

    pub fn calculate(&mut self) -> Vec<Vec<f64>> {
        let t = std::mem::replace(&mut self.tree, None).expect("Tree not valid.");
        t.calculate()
    }
}

fn mult_int(op0: &i32, op1: &i32) -> i32 {
    op0 * op1
}

#[pyclass]
pub struct PyBinMultTreeInt {
    tree: Option<BinMultTree<i32>>,
}

#[pymethods]
impl PyBinMultTreeInt {
    #[new]
    pub fn new(leaves: Vec<i32>) -> Self {
        Self {
            tree: Some(BinMultTree::new(leaves, mult_int)),
        }
    }

    pub fn calculate(&mut self) -> Vec<i32> {
        let t = std::mem::replace(&mut self.tree, None).expect("Tree not valid.");
        t.calculate()
    }
}