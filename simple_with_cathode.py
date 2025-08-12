## IMPORTS ##
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def get_template_config(template_type: str, **kwargs):
    """
    Get configuration dictionary for different template types
    """
    # Base configurations for different simulation types
    templates = {
        "basic": {  # Fallback with reasonable defaults
            'xmax': [0, 1000], 
            'ymax': [-10, 10],
            'rqm': 100,
            "num_par_x": [3, 3],
            'n_p': 2, # Density of the piston in n0
            'B0': .04, # Background magnetic field in osiris units
            'vthe_p': 0.001, # Thermal velocity of the piston electrons in c
            'v_p': 0.01, # Velocity of the piston in c
            'dx': 0.35, # c/wpe / n_cells
            "nx_p": [None, None],
            "ndump": None,
            "dt": None,
            "tmax": None,
            "tile_number": [None, None],
            'vthi_p': None,
        }
    }
    defaults = {
        "node_number": [2, 1],
        "emf_boundary_x2": ["open", "open"],
        "part_boundary_x2": ["thermal", "thermal"],
        "reports": '"charge"',
        "rep_udist": '', # I believe that this is broken for the gpu version as well
        "ps_pmin": [-0.15, -0.15, -0.15],
        "ps_pmax": [0.15, 0.15, 0.15],
        "ps_np": [128, 1024, 128],
        "ps_nx": [256, 1024],
        "emf_reports": '"e1", "e2", "e3", "b1", "b2", "b3"',
        "n_threads": 1,
    }

    config['vthi_p'] = config['vthe_p'] / np.sqrt(config['rqm']) # Thermal velocity of the piston ions in c
    config['nx_p'] = [int((config['xmax'][1]- config['xmax'][0]) / config['dx']), int((config['ymax'][1] - config['ymax'][0]) / config['dx'])]
    
    # Get base config and override with kwargs
    config = templates.get(template_type, templates["basic"]).copy()
    config.update(kwargs)
    config.update(defaults)
    
    return config


def write_input_file(lineout: Ray, template_type: str, **kwargs):
    """
    Write OSIRIS input file with different template configurations
    
    Parameters:
    - lineout: Ray object with fitted data
    - template_type: "basic", etc.
    - **kwargs: Override any default values
    """
    # Default configuration
    config = get_template_config(lineout = lineout, template_type=template_type, **kwargs)

    return f'''
!----------global simulation parameters----------
simulation
\u007b
 algorithm = "cuda",
\u007d


!--------the node configuration for this simulation--------
node_conf 
\u007b
 node_number = {config["node_number"][0]}, {config["node_number"][1]}, ! number of GPUs you are using
 n_threads = {config["n_threads"]}, ! number of threads per GPU
 tile_number = {config["tile_number"][0]}, {config["tile_number"][1]}, ! n_tiles_tot should be greater than n_cells_tot / 1024 and be a power of two. Refer to osiris cuda documentation
 if_periodic(1:2) = .true., .false.,
\u007d


!----------spatial grid----------
grid
\u007b
 nx_p = {config["nx_p"][0]}, {config["nx_p"][1]}, ! number of cells 
\u007d


!----------time step and global data dump timestep number----------
time_step
\u007b
 dt     = {config["dt"]}, ! time step in wpe^-1
 ndump  = {config["ndump"]}, ! number of time steps between data dumps,
\u007d


!----------restart information----------
restart
\u007b
! It seems like restart is broken on the GPU version
!  ndump_fac = -1,
!  ndump_time = 3590, !once/hour
!  if_restart = .false.,
!  if_remold = .true.,
\u007d


!----------spatial limits ----------
space
\u007b
 xmin(1:2) = {config['xmax'][0]}, {config['ymax'][0]}, ! x and y min
 xmax(1:2) = {config['xmax'][1]}, {config['ymax'][1]}, ! x and y max
\u007d


!----------time limits ----------
time
\u007b
 tmin = 0.0,
 tmax = {config["tmax"]}, ! Just to make your life easier, your upstream gyrotime for an rqm of {config["rqm"]} is {config["upstream_gyrotime"]}
\u007d

!----------field solver set up----------
el_mag_fld
\u007b
  type_init_b(1:3) = "math func", "math func", "math func",
  init_b_mfunc(1) = "{config['B0']}",
  init_b_mfunc(2) = "0.0",
  init_b_mfunc(3) = "0.0",
\u007d

!----------boundary conditions for em-fields ----------
emf_bound
\u007b
 type(1:2,2) = "{config["emf_boundary_x2"][0]}", "{config["emf_boundary_x2"][1]}", ! boundaries for x2
\u007d

!----------- electro-magnetic field diagnostics ---------
diag_emf
\u007b
 ndump_fac = 1,
 reports = 
   "b1", "b2", "b3",
   "e1", "e2", "e3",
\u007d

!----------number of particle species----------
particles
\u007b
  interpolation = "quadratic",
  num_species = 2,
  num_cathode = 2,
\u007d

!----------information for background electrons----------
species
\u007b
 name = "background_electrons",
 rqm=-1.0,
 num_par_x(1:2) = {config["num_par_x"][0]}, {config["num_par_x"][1]}, ! number of particles per cell in x and y directions
\u007d

!----------inital proper velocities - background electrons-----------------
udist
\u007b
  TODO
\u007d

!----------density profile for background electrons----------
profile
\u007b
\u007d

!----------boundary conditions for background electrons----------
spe_bound
\u007b
 type(1:2,2) = "{config["part_boundary_x2"][0]}","{config["part_boundary_x2"][1]}",
 uth_bnd(1:3,1,2) = {config['tele']},{config['tele']},{config['tele']},
 uth_bnd(1:3,2,2) = {config['tele']},{config['tele']},{config['tele']},
\u007d

!----------diagnostic for background electrons----------
diag_species
\u007b
 ndump_fac = 1,
 reports = {config["reports"]},
 ndump_fac_pha = 1,
 ps_pmin(1:3) = {config["ps_pmin"][0]}, {config["ps_pmin"][1]}, {config["ps_pmin"][2]},
 ps_pmax(1:3) = {config["ps_pmax"][0]}, {config["ps_pmax"][1]}, {config["ps_pmax"][2]},
 ps_xmin(1:2) = {config['xmax'][0]}, {config['ymax'][0]}, ! phase space covers the entire domain. change as needed
 ps_xmax(1:2) = {config['xmax'][1]}, {config['ymax'][1]}, ! phase space covers the entire domain. change as needed
 ps_np(1:3) = {config["ps_np"][0]}, {config["ps_np"][1]}, {config["ps_np"][2]},
 ps_nx(1:2) = {config["ps_nx"][0]}, {config["ps_nx"][1]},
 phasespaces = "p1x1", "p1x2", "p2x1", "p2x2",
\u007d
   
!----------information for background ions----------
species
\u007b
 name = "background_ions",
 rqm = {config["rqm"]},
 num_par_x(1:2) = {config["num_par_x"][0]}, {config["num_par_x"][1]}, ! number of particles per cell in x and y directions
\u007d

!----------inital proper velocities background ions-----------------
udist
\u007b
 TODO
\u007d

!----------density profile for background ions----------
profile
\u007b

\u007d

!----------boundary conditions for background ions----------
spe_bound
\u007b
 type(1:2,2) = "thermal", "thermal",
 uth_bnd(1:3,1,2) = {config['tion']},{config['tion']},{config['tion']},
 uth_bnd(1:3,2,2) = {config['tion']},{config['tion']},{config['tion']},
\u007d

!----------diagnostic for background ions----------
diag_species
\u007b
 ndump_fac = 1,
 reports = {config["reports"]},
 ndump_fac_pha = 1,
 ps_pmin(1:3) = {config["ps_pmin"][0]}, {config["ps_pmin"][1]}, {config["ps_pmin"][2]}, 
 ps_pmax(1:3) = {config["ps_pmax"][0]}, {config["ps_pmax"][1]}, {config["ps_pmax"][2]},
 ps_xmin(1:2) = {config['xmax'][0]}, {config['ymax'][0]},
 ps_xmax(1:2) = {config['xmax'][1]}, {config['ymax'][1]},
 ps_np(1:3) = {config["ps_np"][0]}, {config["ps_np"][1]}, {config["ps_np"][2]},
 ps_nx(1:2) = {config["ps_nx"][0]}, {config["ps_nx"][1]},
 phasespaces = "p1x1", "p1x2", "p2x1", "p2x2",
\u007d

cathode
\u007b
 dir = 2,  ! direction to inject particles
 wall = 1, ! wall to inject particles from
 
 ! time profile information
 t_start = 0,
 t_rise = 3.0,
 t_flat = 1.0d9,
 t_fall = 3.0,
 density = {config['n_p']}, ! density of the piston in n0
\u007d

!----------information for piston ions ----------
species
\u007b
  name = "piston_electrons",
  rqm = -1,
  num_par_x = {config["num_par_x"][0]}, {config["num_par_x"][1]}, ! number of particles per cell in x and y directions
\u007d

!----------information for piston ions ----------

udist
\u007b
  uth(1:3) = {config['vthe_p']}, {config['vthe_p']}, {config['vthe_p']}, 
  ufl(1:3) = 0.00, {config['v_p']}, 0.00,
\u007d

!----------boundary conditions for IONS ----------

spe_bound
\u007b
 type(1:2,2) = "{config["part_boundary_x2"][0]}","{config["part_boundary_x2"][1]}",
 uth_bnd(1:3,1,2) = {config['vthe_p']},{config['vthe_p']},{config['vthe_p']},
 uth_bnd(1:3,2,2) = {config['vthe_p']},{config['vthe_p']},{config['vthe_p']},
 ufl_bnd(1:3,1,2) = 0.0, {config['v_p']}, 0.0,
\u007d

diag_species
\u007b
 ndump_fac = 1,
 reports = {config["reports"]},
 ndump_fac_pha = 1,
 ps_pmin(1:3) = {config["ps_pmin"][0]}, {config["ps_pmin"][1]}, {config["ps_pmin"][2]}, 
 ps_pmax(1:3) = {config["ps_pmax"][0]}, {config["ps_pmax"][1]}, {config["ps_pmax"][2]},
 ps_xmin(1:2) = {config['xmax'][0]}, {config['ymax'][0]},
 ps_xmax(1:2) = {config['xmax'][1]}, {config['ymax'][1]},
 ps_np(1:3) = {config["ps_np"][0]}, {config["ps_np"][1]}, {config["ps_np"][2]},
 ps_nx(1:2) = {config["ps_nx"][0]}, {config["ps_nx"][1]},
 phasespaces = "p1x1", "p1x2", "p2x1", "p2x2",
\u007d

cathode
\u007b
 dir = 2,  ! direction to inject particles
 wall = 1, ! wall to inject particles from
 density = {config['n_p']}, ! density of the piston in n0ß
 
 ! time profile information
 t_start = 0,
 t_rise = 3.0,
 t_flat = 1.0d9,
 t_fall = 3.0,
\u007d

!----------information for piston ions ----------
species
\u007b
  name = "piston_ions",
  rqm= {config["rqm"]},
  num_par_x = {config["num_par_x"][0]}, {config["num_par_x"][1]}, ! number of particles per cell in x and y directions
\u007d

!----------information for piston ions ----------

udist
\u007b
  uth(1:3) = {config['vthi_p']}, {config['vthi_p']}, {config['vthi_p']}, 
  ufl(1:3) = 0.00, {config['v_p']}, 0.00,
\u007d

!----------boundary conditions for IONS ----------

spe_bound
\u007b
 type(1:2,2) = "{config["part_boundary_x2"][0]}","{config["part_boundary_x2"][1]}",
 uth_bnd(1:3,1,2) = {config['vthi_p']},{config['vthi_p']},{config['vthi_p']},
 uth_bnd(1:3,2,2) = {config['vthi_p']},{config['vthi_p']},{config['vthi_p']},
 ufl_bnd(1:3,1,2) = 0.0, {config['v_p']}, 0.0,

diag_species
\u007b
 ndump_fac = 1,
 reports = {config["reports"]},
 ndump_fac_pha = 1,
 ps_pmin(1:3) = {config["ps_pmin"][0]}, {config["ps_pmin"][1]}, {config["ps_pmin"][2]}, 
 ps_pmax(1:3) = {config["ps_pmax"][0]}, {config["ps_pmax"][1]}, {config["ps_pmax"][2]},
 ps_xmin(1:2) = {config['xmax'][0]}, {config['ymax'][0]},
 ps_xmax(1:2) = {config['xmax'][1]}, {config['ymax'][1]},
 ps_np(1:3) = {config["ps_np"][0]}, {config["ps_np"][1]}, {config["ps_np"][2]},
 ps_nx(1:2) = {config["ps_nx"][0]}, {config["ps_nx"][1]},
 phasespaces = "p1x1", "p1x2", "p2x1", "p2x2",
\u007d
'''

def main(inputfile_name, template_type, **kwargs):
    """
    Parameters:
    - inputfile_name: Name for the input file to be generated
    - rqm_factor: RQM factor to normalize by
    - template_type: Type of template configuration to use
    - **kwargs: Additional keyword arguments for configuration
    """
  

    # Write the input file for OSIRIS
    input_file_content = write_input_file(template_type=template_type, **kwargs)
    with open(inputfile_name, 'w') as f:
        f.write(input_file_content)


if __name__ == "__main__":
  import argparse
  parser = argparse.ArgumentParser(description="Run simplified MagShockZ analysis and generate OSIRIS input file.")
  parser.add_argument('-i', '--inputfile_name', type=str, default="testing_writeout.txt", help="Name of the output input file for OSIRIS")
  parser.add_argument('-t', '--template_type', type=str, default="basic", help="Type of template configuration to use")
  args = parser.parse_args()
  print(args)

  print(f"Running MagShockZ analysis with data path: {args.data_path},\n start point: {args.start_point},\n end point: {args.end_point},\n input file name: {args.inputfile_name},\n rqm factor: {args.rqm_factor},\n template type: {args.template_type}\n")
  main(FLASH_data = args.data_path, start_point = args.start_point, end_point = args.end_point, inputfile_name = args.inputfile_name, rqm_factor=args.rqm_factor, template_type=args.template_type)