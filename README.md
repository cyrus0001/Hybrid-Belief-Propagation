# An Improved Belief-Propagation Framework for Cryptanalysis of Lattice-Based Cryptography

# For Linux 
1) To install ensure that recent rust and python3.10.20 versions are installed.
2) Then use "source setup.sh" to create the virtual environment (virtualenv needs to be installed), source it, compile the modified PQClean and the rust packages, and install python packages.

OR Manually 
step 1 : First Create a virtual environment by use this command 
python3 -m venv Lattice 
source Lattice/bin/activate

Step 2 : Install the requirements library 
pip3 install -r requirements.txt

Step 3: Install maturin 
pip3 install maturin

Step 4: Rust Building 
echo "Building and installing rust_python_kyber..."
cd rust_python_kyber
maturin develop --release
cd ..

Step 5: Building Check_bp
echo "Building and installing check_bp..."
cd check_bp
chmod +x setup.sh
./setup.sh
cd ..

Step 6 : (a) To start a recovery secret when all the inequalities are considered as certainly correct with probabilities p = 1 by the command "python3 recover.py new 10000".

(b) To recover a secret where inequalities are certain correct and apply ciphertext filtering 10 -> "python3 recover.py new --max-detla-v 10 5000".

(c) Consider a sample inequalities (lets say 12000) and give options such that some of the inequalities are correct with p = 1 (lets say 4000) and the rest are correct with lets say some p=0.8 . This can be executed using the command : "python3 recover.py new --p-correct 0.8 --certain-correct 4000 12000".

(d) We consider a sample where all the inequalities are same sign (ge or le), in this case use this command : "python3 recover.py --ineq-always-correct ge 10000" or "python3 recover.py new --ineq-always-correct ge 10000"

(e) Consider a sample of inequalities where one type of inequalities (like ge) is always correct with probability p = 1 and the other type of inequalities (like le) is of probability p < 1. Use this command : "python3 recover.py new --ineq-always-correct ge --p-le 0.8 16000".





