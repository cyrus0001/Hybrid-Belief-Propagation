# Instructions for running

# For Linux -> In terminal 
1) To install ensure that recent rust and python3 versions are installed.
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
cd rust_python_kyber || exit
maturin develop --release
cd ..

Step 5: Building Check_bp
echo "Building and installing check_bp..."
cd check_bp || exit
chmod +x setup.sh
./setup.sh
cd ..

Step 6 : Analysis the security for noisy inequalities where half of the inequality centain correct and other half are probabilities 0.6, 0.7, 0.8, 0.9 
source run_automate.sh 





