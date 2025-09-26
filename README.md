# NetworkDynamics: Network-based Seizure Dynamics Modeling

**NetworkDynamics** is a comprehensive Python framework for simulating and analyzing networks of coupled oscillators with applications to seizure dynamics research. The project provides tools for studying synchronization, applying stimulation protocols, and understanding network-level brain dynamics.

## 🎯 **Project Goals**

- **Network Modeling**: Simulate networks of coupled neural oscillators (Kuramoto, Wilson-Cowan, Epileptor)
- **Seizure Dynamics**: Study synchronization patterns and seizure propagation in neural networks
- **Stimulation Protocols**: Implement and test various stimulation strategies (pulse, square wave, sinusoidal)
- **Machine Learning**: Apply Neural ODEs to learn network dynamics from simulation data
- **Clinical Translation**: Bridge theoretical models with real seizure data analysis

## 🏗️ **Project Structure**

```
NetworkDynamics/
├── systems/                    # Network models and dynamics
│   ├── individual/            # Single oscillator implementations
│   │   ├── kuramoto.py       # Kuramoto phase oscillators
│   │   ├── wilson_cowan.py   # Wilson-Cowan neural populations
│   │   └── epileptor.py      # Epileptor seizure model
│   ├── networks/             # Network architecture tools
│   ├── stimulation/          # Stimulation protocols
│   └── network_base.py       # Base network system class
├── models/                    # Neural networks for learning dynamics
├── experiments/               # Experiment runner and configurations
├── visualization/             # Network visualization tools
├── evaluation/                # Synchronization and connectivity analysis
├── literature/                # Research papers and references
├── docs/                      # Documentation
├── tests/                     # Test suite
├── results/                   # Experiment outputs
└── main.py                    # Command-line interface
```

## 🚀 **Quick Start**

### Installation

```bash
# Clone the repository
git clone <repository_url>
cd NetworkDynamics

# Install dependencies
pip install -r requirements.txt

# Test installation
python test_installation.py
```

### Basic Usage

```bash
# List available networks
python main.py --list-networks

# Run a basic Kuramoto network
python main.py --network kuramoto_ring --nodes 10 --coupling 0.5

# Add stimulation
python main.py --network kuramoto_ring --nodes 8 --stimulation pulse --stim_time 5.0

# Wilson-Cowan seizure network
python main.py --network wilson_cowan_seizure --nodes 6 --coupling 0.2

# Epileptor network with complex stimulation
python main.py --network epileptor --stimulation square_wave --stim_freq 10 --stim_duration 3.0
```

## 📊 **Available Models**

### **Individual Oscillators**
- **Kuramoto Oscillators**: Classic phase oscillators for synchronization studies
- **Wilson-Cowan Units**: Excitatory-inhibitory neural population dynamics
- **Epileptor Nodes**: Phenomenological seizure dynamics model

### **Network Topologies**
- **Ring**: Simple nearest-neighbor coupling
- **Small-World**: Local clustering with long-range connections
- **Scale-Free**: Hub-based networks with power-law degree distribution
- **Complete**: All-to-all coupling

### **Stimulation Protocols**
- **Single Pulse**: Brief stimulus at specified time
- **Square Wave**: Periodic on/off stimulation
- **Sinusoidal**: Smooth periodic stimulation
- **Chirp**: Frequency sweep stimulation (coming soon)

## 🧪 **Key Features**

### **Network Dynamics**
- Configurable network size and topology
- Heterogeneous node parameters
- Multiple coupling mechanisms
- Real-time synchronization analysis

### **Stimulation Capabilities**
- Multi-site stimulation protocols
- Configurable timing, amplitude, and frequency
- Target-specific stimulation (select which nodes to stimulate)
- Stimulation response analysis

### **Analysis Tools**
- **Synchronization Metrics**: Order parameters, correlation analysis
- **Connectivity Analysis**: Functional vs structural connectivity
- **Phase Space Analysis**: Individual node and network-level dynamics
- **Stimulation Response**: Before/during/after comparison

### **Visualization**
- **Network Topology Plots**: Interactive network structure visualization
- **Synchronization Heatmaps**: Real-time synchronization analysis
- **Stimulation Response**: Comparative analysis plots
- **Animations**: Dynamic network state evolution
- **Phase Space Plots**: Multi-dimensional dynamics visualization

## 📚 **Scientific Background**

### **Kuramoto Model**
The Kuramoto model is the canonical model for studying synchronization in networks of coupled oscillators. It captures the essential dynamics of phase synchronization and is widely used in neuroscience.

**Dynamics**: `dθᵢ/dt = ωᵢ + K∑ⱼ sin(θⱼ - θᵢ)`

### **Wilson-Cowan Model**
The Wilson-Cowan model describes the dynamics of excitatory and inhibitory neural populations. It's fundamental for understanding neural network dynamics and seizure generation mechanisms.

**Applications**: Neural population dynamics, seizure modeling, network oscillations

### **Epileptor Model**
The Epileptor is a phenomenological model specifically designed for seizure dynamics. It captures the essential features of seizure onset, propagation, and termination.

**Applications**: Seizure onset modeling, network seizure propagation, intervention studies

## 🔬 **Example Workflows**

### **Synchronization Study**
```bash
# Study synchronization in different network topologies
python main.py --network kuramoto_ring --nodes 20 --coupling 0.3
python main.py --network kuramoto_small_world --nodes 20 --coupling 0.3  
python main.py --network kuramoto_complete --nodes 20 --coupling 0.3
```

### **Stimulation Response**
```bash
# Test different stimulation protocols
python main.py --network wilson_cowan --stimulation pulse --stim_amplitude 1.0
python main.py --network wilson_cowan --stimulation square_wave --stim_freq 10
python main.py --network wilson_cowan --stimulation sinusoidal --stim_freq 5
```

### **Seizure Network Analysis**
```bash
# Study seizure propagation and intervention
python main.py --network epileptor_seizure --nodes 6 --coupling 0.1
python main.py --network epileptor_seizure --stimulation pulse --stim_time 10.0 --stim_amplitude 2.0
```

## 🛠️ **Dependencies**

- **Core**: `numpy`, `scipy`, `matplotlib`
- **Networks**: `networkx`
- **Neural Models**: `torch`, `torchdiffeq` 
- **Visualization**: `seaborn`, `plotly` (optional)
- **Data**: `pandas`, `h5py`

## 📖 **Documentation**

- `docs/project_documentation.md` - Comprehensive project documentation
- `docs/network_architectures.md` - Network topology and coupling details
- `docs/stimulation_protocols.md` - Stimulation protocol specifications
- `literature/` - Research papers and references

## 🧪 **Testing**

```bash
# Run all tests
python -m pytest tests/

# Test specific components
python test_installation.py
python tests/test_networks.py
python tests/test_stimulation.py
```

## 📈 **Future Developments**

- **Advanced Stimulation**: Closed-loop control, optimized protocols
- **Clinical Integration**: Bridge with real seizure data analysis
- **Machine Learning**: Neural ODEs for network dynamics learning
- **High-Performance Computing**: Parallel simulation of large networks
- **Interactive Visualization**: Real-time network dynamics exploration

## 🤝 **Contributing**

This is a scientific research project. Contributions are welcome in the form of:
- New oscillator models
- Novel network topologies
- Advanced stimulation protocols
- Improved visualization tools
- Bug fixes and optimizations

## 📄 **License**

[To be determined - typically MIT or academic license]

## 📞 **Contact**

[Research group/contact information]

---

**NetworkDynamics** - *Understanding seizure networks through computational modeling*