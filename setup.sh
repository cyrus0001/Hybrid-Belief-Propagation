# #!/bin/sh

# DIR_ENV=".env/"
# if [ ! -d "$DIR_ENV" ]; then
#     echo "Creating virtual enviroment ${DIR_ENV}..."
#     python3 -m venv .env
# fi

# echo "Sourcing virtual enviroment.."
# source ".env/bin/activate"

# echo "Installing requirements.."
# pip install -r requirements.txt

# echo "Building and installing check_bp.."
# cd check_bp && ./setup.sh
# cd ..

# echo "Building and installing rust_python_kyber.."
# cd rust_python_kyber && ./setup.sh
# cd ..

#!/bin/bash

# DIR_ENV=".env"

# if [ ! -d "$DIR_ENV" ]; then
#     echo "Creating virtual environment ${DIR_ENV}..."
#     python3 -m venv "$DIR_ENV"
# fi

# echo "Activating virtual environment..."
# source "$DIR_ENV/bin/activate"

# echo "Installing requirements..."
# pip install -r requirements.txt

# echo "Building and installing check_bp..."
# cd check_bp || exit
# ./setup.sh
# cd ..

# echo "Building and installing rust_python_kyber..."
# cd rust_python_kyber || exit
# ./setup.sh
# cd ..

#!/bin/bash

set -e

DIR_ENV=".env"

if [ ! -d "$DIR_ENV" ]; then
    echo "Creating virtual environment ${DIR_ENV}..."
    python3 -m venv "$DIR_ENV"
fi

echo "Activating virtual environment..."
source "$DIR_ENV/bin/activate"

echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing requirements..."
pip install -r requirements.txt

# Ensure maturin is installed
pip install maturin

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
