
set -e

DIR_ENV="lattice"

if [ ! -d "$DIR_ENV" ]; then
    echo "Creating virtual environment ${DIR_ENV}..."
    python3 -m venv "$DIR_ENV"
fi

echo "Activating virtual environment..."
source "$DIR_ENV/bin/activate"

echo "Upgrading pip..."
python3 -m pip install --upgrade pip

echo "Installing requirements..."
pip3 install -r requirements.txt

# Ensure maturin is installed
pip3 install maturin

# check_bp uses its own setup script (NOT Rust)
echo "Building and installing check_bp..."
cd check_bp || exit
chmod +x setup.sh
./setup.sh
cd ..

# rust_python_kyber is Rust → use maturin
echo "Building and installing rust_python_kyber..."
cd rust_python_kyber || exit
maturin develop --release
cd ..

echo "Setup completed successfully "
