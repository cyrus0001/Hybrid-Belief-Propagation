# An Improved Belief-Propagation Framework for Cryptanalysis of Lattice-Based Cryptography

## Acknowledgements

We would like to thank [Julius Hermelink](https://github.com/juliusjh) for making the original implementation publicly available in the repository [improved_decryption_error_recovery](https://github.com/juliusjh/improved_decryption_error_recovery).

Our work builds upon and extends this implementation of belief-propagation-based decryption error recovery. We gratefully acknowledge the original authors for sharing their code, which provided a valuable starting point for our research.

## Installation and Setup (Linux)

### Prerequisites

Ensure that the following are installed on your system:

- Python 3.10.20
- A recent version of Rust
- `virtualenv` (if using the automated setup script)

### Option 1: Automated Installation

Run the following command:

```bash
source setup.sh
```

This script automatically creates and activates the virtual environment, compiles the modified PQClean and Rust packages, and installs the required Python dependencies.

### Option 2: Manual Installation

**Step 1: Create and activate a virtual environment**

```bash
python3 -m venv Lattice
source Lattice/bin/activate
```

**Step 2: Install the required Python dependencies**

```bash
pip3 install -r requirements.txt
```

**Step 3: Install Maturin**

```bash
pip3 install maturin
```

**Step 4: Build and install `rust_python_kyber`**

```bash
cd rust_python_kyber
maturin develop --release
cd ..
```

**Step 5: Build and install `check_bp`**

```bash
cd check_bp
chmod +x setup.sh
./setup.sh
cd ..
```

## Running the Attack

After completing the installation, activate the virtual environment and execute the appropriate command using `recover.py`.

**1. Secret recovery using all inequalities as certainly correct**

Consider all inequalities to be correct with probability \(p=1\). For example, to generate and process 10,000 inequalities:

```bash
python3 recover.py new 10000
```

**2. Secret recovery with ciphertext filtering**

Consider all inequalities as certainly correct and apply ciphertext filtering with a maximum delta value of 10:

```bash
python3 recover.py new --max-detla-v 10 5000
```

**3. Secret recovery with probabilistically correct inequalities**

Consider a sample of 12,000 inequalities, where 4,000 inequalities are certainly correct (\(p=1\)), while the remaining inequalities are correct with probability \(p=0.8\):

```bash
python3 recover.py new --p-correct 0.8 --certain-correct 4000 12000
```

**4. Secret recovery with inequalities of the same type**

Consider a sample where all inequalities have the same direction (`ge` or `le`). For example, to consider all inequalities as `ge`:

```bash
python3 recover.py --ineq-always-correct ge 10000
```

Alternatively, use:

```bash
python3 recover.py new --ineq-always-correct ge 10000
```

**5. Secret recovery with different probabilities for inequality types**

Consider a sample where one type of inequality (e.g., `ge`) is always correct with probability \(p=1\), while the other type (e.g., `le`) is correct with probability \(p=0.8\):

```bash
python3 recover.py new --ineq-always-correct ge --p-le 0.8 16000
```

**6. Security analysis with noisy inequalities**

To evaluate the security and secret-recovery performance under noisy inequalities, run the automated script:

```bash
source run_automate.sh
```

This experiment considers two groups of inequalities:
- **Half of the inequalities** are certainly correct \(p=1\).
- **The remaining half** are noisy, with correctness probabilities p = 0.6, 0.7, 0.8, 0.9.

The script automatically runs the experiments for each probability setting to analyze the impact of noise on secret recovery and the overall performance of the belief-propagation framework.



