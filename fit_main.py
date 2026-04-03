#!/usr/bin/env python3
# author: Yi
"""Parameter fitting helper for DAMASK plastic models.

Purpose:
- Define PlasticParamFit to optimize DAMASK plastic parameters against reference stress-strain.
- Manage per-parameter substitution in config and run DAMASK runs.
- Provide optimizer selection including Nelder-Mead, Powell, L-BFGS-B, differential_evolution.

Usage:
- Create PlasticParamFit(..., param_names=[...])
- fitter.load_and_clean_ref_stress_strain_data(); fitter.plot_raw_and_interpolated()
- result = fitter.fit(optimizer='Powell')

Limitations:
- Objective uses full DAMASK simulation per eval (heavy) so use debug options first.
- Needs matching param_names/config paths; unmatched keys are skipped.
- No robust constraint support beyond bounds; dE and L-BFGS-B use finite differencing.
"""

from pathlib import Path
import tempfile
from datetime import datetime
import yaml
import sys
import argparse

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline, Akima1DInterpolator
from scipy import optimize

import damask

from fit_util import clean_tensile_stress_strain


def _get_load_index_ij(load_cases_d):
    """Get the load index ij, !limitation: index corresponding to dot_F=0.001!"""
    d = {}
    for load, (fn_l, _) in load_cases_d.items():
        l = damask.LoadcaseGrid.load(fn_l)
        dot_F = l['loadstep'][-1]['boundary_conditions']['mechanical']['dot_F']
        dot_F = np.array(dot_F)
        id_ij = np.where(dot_F == '0.001')
        d[load] = (id_ij[0][0], id_ij[1][0])

    return d

class PlasticParamFit:
    def __init__(self, load_cases_d, geom_path, mat_base_path, phase_name, param_names,
                 setting_d={'eps_max':0.32, 'scaling':1e6}):
        """
            load_cases_d (dict): Dictionary mapping load case names to tuples of
                               (l_yaml, fn_stress_strain_ref) where l_yaml is the
                               load case YAML configuration and fn_stress_strain_ref
                               is the reference stress-strain data file path.
                               fn_ref should have "strain stress" as header
            geom_path (str): Path to the geometry file (e.g., 'g.vti').
            mat_base_path (str): Path to the base material definition file (e.g., 'material_base.yaml').
            phase_name (str): Name of the phase in the material definition.
            param_names (list, optional): list of plastic param names for optimization.
                                      e.g. ['a_sl', 'h_0_sl-sl', 'xi_0_sl', 'xi_inf_sl'].
            setting_d (dict, optional): Dictionary containing simulation settings.
                                      Defaults to {'eps_max':0.32, 'scaling':1e6}.
        """
        self.load_cases_d = load_cases_d
        self.load_index_ij_d = _get_load_index_ij(self.load_cases_d)
        self.geom_path = geom_path
        self.mat_base_path = mat_base_path
        self.phase_name = phase_name
        self.param_names = param_names
        self.reference_data = {}
        self.setting_d = setting_d

    def load_and_clean_ref_stress_strain_data(self):
        """Load and clean stress/strain data for each load case."""
        for load, (_, fn_ref) in self.load_cases_d.items():
            t = damask.Table.load(fn_ref)
            epsilon, sigma = t.get('strain').flatten(), t.get('stress').flatten() * self.setting_d['scaling']
            sigma_clean, epsilon_clean = clean_tensile_stress_strain(sigma, epsilon)
            self.reference_data[load] = Akima1DInterpolator(epsilon_clean, sigma_clean)
            self.reference_data[load + '_inv'] = Akima1DInterpolator(sigma_clean, epsilon_clean)

    def plot_raw_and_interpolated(self, fn_save='raw+interpolated.png'):
        """Plot raw and interpolated data."""
        plt.figure()
        for i, (load, (_, fn_ref)) in enumerate(self.load_cases_d.items()):
            t = damask.Table.load(fn_ref)
            epsilon, sigma = t.get('strain').flatten(), t.get('stress').flatten() * self.setting_d['scaling']
            sigma_clean, epsilon_clean = clean_tensile_stress_strain(sigma, epsilon)
            x = np.linspace(0, self.setting_d['eps_max'], 100)
            plt.plot(x, self.reference_data[load](x), f'C{i}' + '-', label=f'{load} (interpolated)')
            plt.plot(epsilon_clean, sigma_clean, f'C{i}' + '.', label=f'{load} (cleaned)')
        plt.xlabel('strain')
        plt.ylabel('stress')
        plt.legend()
        plt.savefig(fn_save)
        plt.close()

    def run_simulation(self, config, fn_l, work_dir, temp_dir):
        """Run a single DAMASK simulation for given load and config."""
        f_m = Path('material.yaml')
        config.save(f_m)
        damask.util.run(f'DAMASK_grid -l {work_dir/fn_l} -g {work_dir/self.geom_path} -m {work_dir/f_m} -w {temp_dir}')
        r = damask.Result(Path(temp_dir) / f'{self.geom_path.stem}_{Path(fn_l).stem}_{f_m.stem}.hdf5')
        r.add_strain()
        r.add_stress_Cauchy()
        return r

    def get_eps_sigma(self, result, load):
        """Extract epsilon and sigma from simulation result."""
        i,j = self.load_index_ij_d[load]
        sigma = np.array([np.average(s[:, i, j]) for s in result.place('sigma').values()])
        eps = np.array([np.average(e[:, i, j]) for e in result.place('epsilon_V^0.0(F)').values()])
        lb = np.argmin(sigma < 8e7) + 1 # fitting starts from here, for initial yield
        return eps[lb:], sigma[lb:]

    def substitute_params(self, config_plastic, params, param_names):
        """Substitute parameters into the plastic config.
        
        This method intelligently handles parameters that can be single values or lists,
        automatically determining how many values to take from the params array for each parameter.
        
        Parameters
        ----------
        config_plastic : dict
            The plastic material configuration section to modify
        params : array-like
            Flattened array of parameter multipliers (e.g., [1.2, 0.8, 1.1, 0.9, ...])
        param_names : list of str
            List of parameter names to substitute in order
            
        Returns
        -------
        dict
            Modified config_plastic with substituted parameters
            
        Examples
        --------
        If config_plastic has:
        - 'xi_0_sl': [1.0, 2.0, 3.0]  # 3 values
        - 'a_sl': 0.5                  # 1 value
        
        And params = [1.2, 0.8, 1.1, 0.9], param_names = ['xi_0_sl', 'a_sl']
        
        Then result will be:
        - 'xi_0_sl': [1.2, 1.6, 3.3]  # [1.0*1.2, 2.0*0.8, 3.0*1.1]
        - 'a_sl': 0.45                 # 0.5 * 0.9
        """
        config_plastic = config_plastic.copy()
        param_idx = 0
        
        for p in param_names:
            if p not in config_plastic:
                continue
                
            current_val = config_plastic[p]
            if isinstance(current_val, list):
                # Parameter is a list - take multiple values from params
                num_vals = len(current_val)
                if param_idx + num_vals > len(params):
                    raise ValueError(f"Not enough parameters for {p}: need {num_vals}, "
                                   f"but only {len(params) - param_idx} remaining in params")
                param_slice = params[param_idx:param_idx + num_vals]
                config_plastic[p] = [float(v) * float(r) for v, r in zip(current_val, param_slice)]
            else:
                # Parameter is a single value - take one value from params
                if param_idx >= len(params):
                    raise ValueError(f"Not enough parameters: ran out at parameter {p}")
                num_vals = 1
                r = params[param_idx]
                config_plastic[p] = float(current_val) * float(r)
                
            param_idx += num_vals
            
        return config_plastic

    def evaluate_parameters(self, params, config_base, plot=True, save_dir=None):
        """Evaluate loss for given parameters, optionally plot and save."""
        loss = 0.0
        config = config_base.copy()
        config_plastic = config['phase'][self.phase_name]['mechanical']['plastic']

        # Substitute parameters using the configured parameter names
        config['phase'][self.phase_name]['mechanical']['plastic'] = self.substitute_params(
            config_plastic, params, self.param_names)

        if plot:
            plt.figure()

        work_dir = Path.cwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            for i, (load, (fn_l, _)) in enumerate(self.load_cases_d.items()):
                result = self.run_simulation(config, fn_l, work_dir, temp_dir)
                eps, sigma = self.get_eps_sigma(result, load)

                if plot:
                    plt.plot(eps, sigma, f'C{i}' + ':', label=f'{load} (sim)')

                eps_shift = self.reference_data[load + '_inv'](sigma[0]) - eps[0]
                target_sigma = self.reference_data[load](eps + eps_shift)

                if sigma.size == 0 or target_sigma.size == 0:
                    return 1e18
                if not np.all(np.isfinite(sigma)) or not np.all(np.isfinite(target_sigma)):
                    return 1e18

                loss += np.linalg.norm(sigma - target_sigma)

                if plot:
                    plt.plot(eps, target_sigma, f'C{i}' + '-', label=f'{load} (target)')

        if not save_dir:
            save_dir = work_dir
        timestamp = datetime.now().strftime('%s')
        config.save(save_dir / f'{timestamp}.yaml')
       
        if plot:
            plt.legend()
            plt.savefig(save_dir / f'{timestamp}.png')
            plt.close()

        return loss

    def get_parameter_structure(self, config_base):
        """Get the parameter structure (names, counts, bounds) from config."""
        config_plastic = config_base['phase'][self.phase_name]['mechanical']['plastic']
        param_names = self.param_names
        
        total_params = 0
        param_info = []
        
        for p in param_names:
            if p not in config_plastic:
                continue
                
            current_val = config_plastic[p]
            if isinstance(current_val, list):
                num_vals = len(current_val)
                param_info.append((p, num_vals, current_val))
            else:
                num_vals = 1
                param_info.append((p, num_vals, [current_val]))
            
            total_params += num_vals
            
        return param_info, total_params

    def fit(self, optimizer='Nelder-Mead', bounds=None, options=None, debug=False):
        """Perform parameter fitting using selected optimizer.
        
        Parameters
        ----------
        optimizer : str, optional
            Optimizer to use. Options: 'Nelder-Mead', 'L-BFGS-B', 'Powell', 'differential_evolution'
        bounds : list, optional
            Bounds for parameters. If None, defaults to [(0.2, 1.8)] for each parameter value
        options : dict or None
            Optimizer-specific options. If None, provides debug defaults when debug=True, production defaults when debug=False.
        debug : bool, optional
            If True, uses minimal iterations for testing fitting method correctness.
        """
        config_base = damask.ConfigMaterial.load(self.mat_base_path)
        
        # Get parameter structure from config
        param_info, total_params = self.get_parameter_structure(config_base)
        initial_params = np.ones(total_params)

        if bounds is None:
            bounds = [(0.2, 1.8)] * total_params

        # Provide optimizer-specific debug defaults when options is None
        if options is None:
            if optimizer == 'Nelder-Mead':
                options = {
                    'maxiter': 2 if debug else 200,
                    'maxfev': 2 if debug else 800,
                    'xatol': 1e-2,
                    'fatol': 1e-3,
                    'adaptive': True,
                    'disp': True,
                }
            elif optimizer == 'Powell':
                options = {
                    'maxiter': 2 if debug else 100,
                    'maxfev': 2 if debug else 600,
                    'xtol': 1e-2,
                    'ftol': 1e-3,
                    'disp': True,
                }
            elif optimizer == 'L-BFGS-B':
                options = {
                    'maxiter': 3 if debug else 100,
                    'maxfun': 3 if debug else 400,
                    'ftol': 1e-6,
                    'gtol': 1e-4,
                    'eps': 1e-2,   # larger finite-diff step to reduce noise sensitivity
                    'disp': True,
                }
            elif optimizer == 'differential_evolution':
                options = {
                    'maxiter': 1 if debug else 30,
                    'popsize': 3 if debug else 8,
                    'tol': 1e-2,
                    'atol': 1e-3,
                    'polish': False if debug else True,
                    'disp': True,
                    'seed': 42,
                }
            else:
                raise ValueError(f"Unsupported optimizer: {optimizer}")

        def objective(params):
            return self.evaluate_parameters(params, config_base)

        if optimizer == 'Nelder-Mead':
            result = optimize.minimize(objective, initial_params, method='Nelder-Mead',
                                     bounds=bounds, options=options)
        elif optimizer == 'Powell':
            # Powell method; bounds not directly supported, so we use unbounded version
            result = optimize.minimize(objective, initial_params, method='Powell',
                                     options=options)
        elif optimizer == 'L-BFGS-B':
            result = optimize.minimize(objective, initial_params, method='L-BFGS-B',
                                     bounds=bounds, options=options)
        elif optimizer == 'differential_evolution':
            # differential_evolution has different signature; pass options as kwargs
            result = optimize.differential_evolution(objective, bounds=bounds, **options)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer}")

        return result


def main(settings_file='fit_settings.yaml'):
    """Main function to run parameter fitting with settings from YAML file."""
    # Load settings from YAML
    with open(settings_file, 'r') as f:
        settings = yaml.safe_load(f)
    
    # Extract required settings
    fn_geom = settings['geometry_file']
    phase_name = settings['phase_name']
    fn_mat_base = settings['material_base_file']
    load_cases_d = {k: tuple(v) for k, v in settings['load_cases'].items()}
    param_names = settings['param_names']
    optimizer = settings['optimizer']
    
    # Extract optional settings with defaults
    debug = settings.get('debug', False)
    bounds = settings.get('bounds', None)
    optimizer_options = settings.get('optimizer_options', None)
    simulation_settings = settings.get('simulation_settings', {'eps_max': 0.32, 'scaling': 1e6})
    output_settings = settings.get('output', {'plot_raw_data': True, 'save_plots': True, 'save_configs': True})
    
    # Create fitter instance
    fitter = PlasticParamFit(load_cases_d, Path(fn_geom), Path(fn_mat_base), 
                             phase_name, param_names, simulation_settings)
    
    # Step 1: Clean and prepare data
    if output_settings['plot_raw_data']:
        fitter.load_and_clean_ref_stress_strain_data()
        fitter.plot_raw_and_interpolated()
    else:
        fitter.load_and_clean_ref_stress_strain_data()
    
    # Step 2: Perform fitting
    result = fitter.fit(optimizer=optimizer, bounds=bounds, options=optimizer_options, debug=debug)
    print(result)


def cli():
    """Command-line interface for the parameter fitting tool."""
    parser = argparse.ArgumentParser(
        prog='param_fit',
        description='Parameter fitting tool for DAMASK plastic models',
        epilog="""
Examples:
  %(prog)s fit_settings.yaml                    # Use specific settings file
  %(prog)s --help                               # Show this help message

The tool optimizes DAMASK plastic material parameters against reference stress-strain data
using various optimization algorithms (Nelder-Mead, Powell, L-BFGS-B, differential_evolution).

Input: YAML configuration file containing:
- Geometry file path
- Material base configuration
- Load cases with reference data
- Parameters to optimize
- Optimization settings

Output: Optimized parameter values and fitting results.
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        'settings_file',
        nargs='?',
        default='fit_settings.yaml',
        help='Path to YAML settings file (default: fit_settings.yaml)'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='%(prog)s 0.1.0'
    )
    
    args = parser.parse_args()
    main(args.settings_file)


if __name__ == "__main__":
    cli()
