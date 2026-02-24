## Welcome - Here we domainstrate a proof of concept for a neurosymbolic linked gradient learning
# Create the environment named 'nesy_poc'
conda create -n nesy_poc python=3.10 -y

# Activate the environment
conda activate nesy_poc

# Install PyTorch (The "Neural Bit")
# For CPU only (Standard for a PoC):
conda install pytorch torchvision torchaudio cpuonly -c pytorch

## Install Scallop (The "Reasoning Bit")
# First, install the build tool 'maturin'
pip install maturin

# Clone the repository
git clone https://github.com/scallop-lang/scallop.git
cd scallop

# Build and install the Python binding
make install-scallopy

