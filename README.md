# Parameter Fitting Tool for DAMASK Plastic Models

This tool provides parameter fitting capabilities for DAMASK plastic material models using various optimization algorithms.

## Configuration

The fitting procedure is configured via YAML files. Two example configuration files are provided:

- `fit_settings.yaml`: Complete configuration with all available options (most commented out)
- `fit_settings_quick.yaml`: Minimal configuration with only required options

### Required Settings

- `geometry_file`: Path to the geometry file (e.g., "g.vti")
- `phase_name`: Name of the phase in the material definition (e.g., "Aluminum")
- `material_base_file`: Path to the base material configuration file (e.g., "material_base.yaml")
- `load_cases`: Dictionary mapping load case names to [load_yaml_file, reference_data_file] pairs
- `param_names`: List of parameter names to optimize (must match keys in material_base.yaml)
- `optimizer`: Optimization algorithm ("Nelder-Mead", "Powell", "L-BFGS-B", "differential_evolution")
- `DAMASK_grid` should be available in your terminal for fitting

### Optional Settings

- `debug`: Enable debug mode with minimal iterations for testing (default: false)
- `bounds`: Parameter bounds as [[min1, max1], [min2, max2], ...] (default: [0.2, 1.8] for each parameter)
- `simulation_settings`: Simulation parameters (eps_max, scaling)
- `optimizer_options`: Fine-tune optimizer-specific parameters
- `output`: Control plotting and saving behavior

### Usage

```bash
# Show help and usage information
python fit_main.py --help

# Run with default settings file
python fit_main.py

# Run with custom settings file
python fit_main.py fit_settings_custom.yaml
```

## Features

- Multiple optimization algorithms: Nelder-Mead, Powell, L-BFGS-B, Differential Evolution
- Debug mode for quick testing of fitting procedures
- Automatic parameter bounds and scaling
- Reference data cleaning and interpolation
- Plotting of raw and fitted stress-strain curves

