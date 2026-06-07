"""
2D OSIRIS Shock Simulation Class

This module provides a comprehensive interface for setting up 2D shock simulations
using the OSIRIS PIC code with the shock_2d.jinja2 template.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Dict, Union
from dataclasses import dataclass
from jinja2 import Environment, FileSystemLoader, Template
import json
import astropy.constants as const
import astropy.units as u


@dataclass
class SimulationConfig:
    """Data class to hold all simulation configuration parameters."""
    # Algorithm and grid parameters
    algorithm: str
    node_number_x: int
    node_number_y: int
    nx_p: int
    ny_p: int

    # Time parameters
    dt: float
    tmax: float
    ndump: int

    # Spatial parameters
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    # Physical parameters — B decomposed along/perp to shock normal (x1)
    B_par: float   # B * cos(theta_Bn), along x1
    B_perp: float  # B * sin(theta_Bn), along x2
    vth_e: float
    vth_i: float
    ufl: float

    # Particle parameters
    PPC: int
    RQM: float
    interpolation: str

    @property
    def B(self) -> float:
        return np.sqrt(self.B_par**2 + self.B_perp**2)

    @property
    def theta(self) -> float:
        return np.arctan2(self.B_perp, self.B_par)


class Simulation:
    """
    A class to manage 2D shock simulations in OSIRIS.
    
    Supports initialization from:
    - Dimensionless parameters (Mach number, beta, mass ratio)
    - OSIRIS simulation units
    - Real physical units
    
    Attributes:
        config (SimulationConfig): The simulation configuration
        dimensionless_params (dict): Dimensionless physical parameters
        real_params (dict): Parameters in real physical units
    """
    
    # Physical constants (SI units)
    
    def __init__(self, config: SimulationConfig):
        """
        Initialize simulation with a complete configuration.
        
        Args:
            config: SimulationConfig object with all parameters
        """
        self.config = config
        self.dimensionless_params = {}
        self.real_params = {}
        self._calculate_derived_params()
    
    @classmethod
    def from_dimensionless(cls,
                          Alfven_Mach_number: float,
                          beta_e_upstream: float,
                          v_A_over_c: float,
                          theta_rad: float,
                          temp_ratio: float,
                          mass_ratio: float,
                          dx: float,
                          xmax_ion: float,
                          ymax_ion: float,
                          ppc: int,
                          total_time_wci: float,
                          algorithm: str = "cpu",
                          n_dumps_total = 256,
                          node_number_x: int = 4,
                          node_number_y: int = 4,
                          interpolation: str = "quadratic") -> 'Simulation':
        """
        Create a simulation from dimensionless parameters.
        
        Args:
            Alfven_Mach_number: Ratio of flow velocity to Alfven speed (Ma = u/vA)
            beta_e_upstream: Ratio of electron thermal to magnetic pressure (β_e = 2μ₀n_e kT_e/B²)
            v_A_over_c: Ratio of Alfven speed to speed of light (v_A/c)
            theta_rad: Magnetic field angle in radians
            temp_ratio: Ion to electron temperature ratio (Ti/Te)
            mass_ratio: Ion to electron mass ratio (mi/me)
            ppc: Particles per cell in each direction
            xmax_ion: Maximum x coordinate in c/ωpi
            ymax_ion: Maximum y coordinate in c/ωpi
            total_time_wci: Total simulation time in 1/ωci
            algorithm: "cpu" or "cuda"
            interpolation: "linear", "quadratic", or "cubic"
            
        Returns:
            Simulation object configured with the specified parameters
        """
        
        # OSIRIS normalization: time in 1/omega_pe, lengths in c/omega_pe, velocities in c.
        # B normalized to m_e c omega_pe / e  =>  omega_ce = B_osiris.
        #
        # Derivations:
        #   B_osiris = v_A/c * sqrt(mi/me)
        #       [from v_A/c = omega_ce / (omega_pe * sqrt(mi/me))]
        #
        #   beta_e = 2 vth_e^2 / B_osiris^2  (standard: 2 mu_0 n kTe / B^2 in OSIRIS units)
        #       => vth_e = sqrt(beta_e / 2) * B_osiris
        #
        #   vth_i = vth_e * sqrt(Ti/Te) / sqrt(mi/me)
        #         = sqrt(beta_e * Ti/Te / 2) * v_A/c
        #
        #   ufl = M_A * v_A/c
        #       (injection speed = upstream speed in shock frame, strong-shock limit V_shock << ufl)

        B = v_A_over_c * np.sqrt(mass_ratio)          # B_osiris = omega_ce / omega_pe
        B_parallel = B * np.cos(theta_rad)
        B_perp     = B * np.sin(theta_rad)
        vthe_e = np.sqrt(beta_e_upstream / 2.0) * B   # beta_e = 2 vth_e^2 / B_osiris^2
        vthe_i = np.sqrt(temp_ratio * beta_e_upstream / 2.0) * v_A_over_c
        ufl_magnitude = Alfven_Mach_number * v_A_over_c  # ufl = M_A * v_A

        adiabatic_index = 5.0 / 3.0  # 2D
        sound_speed = np.sqrt(adiabatic_index * beta_e_upstream / 2.0 * (1 + temp_ratio)) * v_A_over_c
        magnetosonic_speed = np.sqrt(sound_speed**2 + v_A_over_c**2)
        magnetosonic_Mach_number = ufl_magnitude / magnetosonic_speed
        beta_i = 2.0 * vthe_i**2 / v_A_over_c**2

        nx_p = int(xmax_ion * np.sqrt(mass_ratio) / dx)
        ny_p = int(ymax_ion * np.sqrt(mass_ratio) / dx)

        xmax = xmax_ion * np.sqrt(mass_ratio)
        ymax = ymax_ion * np.sqrt(mass_ratio)

        # Courant condition
        dt = 0.95 * dx / np.sqrt(2)

        tmax = total_time_wci * v_A_over_c / np.sqrt(mass_ratio)  # Convert from 1/ωci to 1/ωpe
        ndump = max(1, int(tmax / (dt * n_dumps_total)))
        
        config = SimulationConfig(
            algorithm=algorithm,
            node_number_x=node_number_x,
            node_number_y=node_number_y,
            nx_p=nx_p,
            ny_p=ny_p,
            dt=dt,
            tmax=tmax,
            ndump=ndump,
            xmin=0.0,
            xmax=xmax,
            ymin=0.0,
            ymax=ymax,
            B_par=B_parallel,
            B_perp=B_perp,
            vth_e=vthe_e,
            vth_i=vthe_i,
            ufl=ufl_magnitude,
            PPC=ppc,
            RQM=mass_ratio,
            interpolation=interpolation
        )
        
        sim = cls(config)
        sim.dimensionless_params = {
            'M_A': Alfven_Mach_number,
            'M_MS': magnetosonic_Mach_number,
            'beta_electron': beta_e_upstream,
            'beta_ion': beta_i,
            'beta_upstream': beta_e_upstream + beta_i,
            'mass_ratio': mass_ratio,
            'theta_deg': np.rad2deg(theta_rad),
            'temp_ratio': temp_ratio,
            'v_alfven': v_A_over_c
        }
        
        return sim
    
    @classmethod
    def from_osiris_units(cls,
                         ufl: float,
                         B: float,
                         theta_rad: float,
                         vth_e: float,
                         vth_i: float,
                         mass_ratio: float,
                         dx: float,
                         ppc: int,
                         xmax: float,
                         ymax: float,
                         tmax: float,
                         ndump: int = 256,
                         node_number_x: int = 4,
                         node_number_y: int = 4,
                         algorithm: str = "cpu",
                         interpolation: str = "quadratic") -> 'Simulation':
        """
        Create a simulation from OSIRIS normalized units.
        
        All velocities in units of c, lengths in c/ωpe, times in 1/ωpe.
        
        Args:
            ufl: Flow velocity (units of c)
            B: Magnetic field strength (normalized)
            theta_rad: Magnetic field angle in radians
            vth_e: Electron thermal velocity (units of c)
            vth_i: Ion thermal velocity (units of c)
            mass_ratio: Ion to electron mass ratio
            nx_p: Number of grid points in x
            ny_p: Number of grid points in y
            node_number_x: Number of parallel nodes in x
            node_number_y: Number of parallel nodes in y
            ppc: Particles per cell
            xmax: Maximum x coordinate
            ymax: Maximum y coordinate
            total_time: Total simulation time
            ndump: Number of timesteps between dumps
            algorithm: "cpu" or "cuda"
            interpolation: "linear", "quadratic", or "cubic"
            
        Returns:
            Simulation object configured with the specified parameters
        """
        nx_p = int(xmax / dx)
        ny_p = int(ymax / dx)
        dt = 0.95 * dx / np.sqrt(2)

        config = SimulationConfig(
            algorithm=algorithm,
            node_number_x=node_number_x,
            node_number_y=node_number_y,
            nx_p=nx_p,
            ny_p=ny_p,
            dt=dt,
            tmax=tmax,
            ndump=ndump,
            xmin=0.0,
            xmax=xmax,
            ymin=0.0,
            ymax=ymax,
            B_par=B * np.cos(theta_rad),
            B_perp=B * np.sin(theta_rad),
            vth_e=vth_e,
            vth_i=vth_i,
            ufl=ufl,
            PPC=ppc,
            RQM=mass_ratio,
            interpolation=interpolation
        )
        
        sim = cls(config)
        sim._calculate_dimensionless_params()
        
        return sim
    
    @classmethod
    def from_real_units(cls,
                        density_cc: float,
                        Te_eV: float,
                        Ti_eV: float,
                        B_Gauss: float,
                        velocity_cms: float,
                        tmax_s: float,
                        box_length_cm: float,
                        box_height_cm: float,
                        theta_rad: float,

                        mass_ratio: float,
                        ppc: int,
                        dx_osiris: float,
                        node_number_x: int = 4,
                        node_number_y: int = 4,
                        ndump: int = 256,
                        algorithm: str = "cpu",
                        interpolation: str = "quadratic") -> 'Simulation':
        """
        Create a simulation from real physical units.
        
        Args:
            density_si: Electron density (m^-3)
            temperature_ev: Electron temperature (eV)
            B_tesla: Magnetic field strength (Tesla)
            velocity_ms: Flow velocity (m/s)
            theta_deg: Magnetic field angle in degrees
            mass_ratio: Ion to electron mass ratio
            temp_ratio: Ion to electron temperature ratio
            box_length_m: Simulation box length (m)
            box_height_m: Simulation box height (m)
            nx_p: Number of grid points in x
            ny_p: Number of grid points in y
            node_number_x: Number of parallel nodes in x
            node_number_y: Number of parallel nodes in y
            ppc: Particles per cell
            total_time_s: Total simulation time (seconds)
            ndump: Number of timesteps between dumps
            algorithm: "cpu" or "cuda"
            interpolation: "linear", "quadratic", or "cubic"
            
        Returns:
            Simulation object configured with the specified parameters
        """
        omega_pe = np.sqrt(density_cc * const.e**2 / (const.epsilon_0 * const.m_e))
        
        c_omega_pe = const.c / omega_pe
        xmax = (box_length_cm / c_omega_pe).to(u.dimensionless_unscaled).value
        ymax = (box_height_cm / c_omega_pe).to(u.dimensionless_unscaled).value
        
        total_time = (tmax_s * omega_pe).to(u.dimensionless_unscaled).value
        
        ufl = (velocity_cms / const.c).to(u.dimensionless_unscaled).value
        
        vth_e = (np.sqrt(Te_eV / (const.m_e * const.c**2))).to(u.dimensionless_unscaled).value
        vth_i = (np.sqrt(Ti_eV / (const.m_e * const.c**2)) / np.sqrt(mass_ratio)).to(u.dimensionless_unscaled).value
        
        B = (B_Gauss / (omega_pe * const.electron_mass * const.speed_of_light / const.elementary_charge * const.e / (const.m_e * omega_pe))).to(u.dimensionless_unscaled).value
        B_parallel = B * np.cos(theta_rad)
        B_perp = B * np.sin(theta_rad)
        
        nx_p = int(xmax / dx_osiris)
        ny_p = int(ymax / dx_osiris)
        dt = 0.95 * dx_osiris / np.sqrt(2)

        config = SimulationConfig(
            algorithm=algorithm,
            node_number_x=node_number_x,
            node_number_y=node_number_y,
            nx_p=nx_p,
            ny_p=ny_p,
            dt=dt,
            tmax=total_time,
            ndump=ndump,
            xmin=0.0,
            xmax=xmax,
            ymin=0.0,
            ymax=ymax,
            B_par=B_parallel,
            B_perp=B_perp,
            vth_e=vth_e,
            vth_i=vth_i,
            ufl=ufl,
            PPC=ppc,
            RQM=mass_ratio,
            interpolation=interpolation
        )
        
        sim = cls(config)
        sim.real_params = {
            'density_cc': density_cc,
            'Te_eV': Te_eV,
            'Ti_eV': Ti_eV,
            'B_Gauss': B_Gauss,
            'velocity_cms': velocity_cms,
            'omega_pe': omega_pe,
            'c_omega_pe': c_omega_pe
        }
        sim._calculate_dimensionless_params()
        
        return sim
    
    def _calculate_derived_params(self):
        """Calculate derived parameters after initialization."""
        self._calculate_dimensionless_params()
    
    def _calculate_dimensionless_params(self):
        """Calculate dimensionless parameters from OSIRIS units."""
        B        = self.config.B                          # = sqrt(B_par^2 + B_perp^2)
        v_alfven = B / np.sqrt(self.config.RQM)          # v_A/c = B_osiris / sqrt(mi/me)

        mach_number = self.config.ufl / v_alfven          # M_A = ufl / v_A

        # beta_e = 2 vth_e^2 / B_osiris^2  (physical electron beta)
        beta_e = 2.0 * self.config.vth_e**2 / B**2
        # beta_i = 2 vth_i^2 * (mi/me) / B_osiris^2
        beta_i = 2.0 * self.config.vth_i**2 * self.config.RQM / B**2
        beta_total = beta_e + beta_i

        temp_ratio = beta_i / beta_e  # Ti/Te

        self.dimensionless_params = {
            'mach_number': mach_number,
            'beta_upstream': beta_total,
            'beta_electron': beta_e,
            'beta_ion': beta_i,
            'mass_ratio': self.config.RQM,
            'theta_deg': np.rad2deg(self.config.theta),
            'temp_ratio': temp_ratio,
            'v_alfven': v_alfven,
        }
    
    def print_parameters(self, verbose: bool = True):
        """
        Print all simulation parameters in a formatted way.
        
        Args:
            verbose: If True, print detailed information
        """
        print("=" * 70)
        print("OSIRIS 2D SHOCK SIMULATION PARAMETERS")
        print("=" * 70)
        
        print("\n--- DIMENSIONLESS PARAMETERS ---")
        if self.dimensionless_params:
            print(f"  Mach Number (M_A):        {self.dimensionless_params['mach_number']:.3f}")
            print(f"  Upstream Beta (β):       {self.dimensionless_params['beta_upstream']:.3f}")
            print(f"    - Electron Beta (βe):  {self.dimensionless_params['beta_electron']:.3f}")
            print(f"    - Ion Beta (βi):       {self.dimensionless_params['beta_ion']:.3f}")
            print(f"  Mass Ratio (mi/me):      {self.dimensionless_params['mass_ratio']:.1f}")
            print(f"  Temperature Ratio:       {self.dimensionless_params['temp_ratio']:.3f}")
            print(f"  Magnetic Angle (θ):      {self.dimensionless_params['theta_deg']:.1f}°")
            print(f"  Alfvén Velocity:         {self.dimensionless_params['v_alfven']:.4f} c")
        
        print("\n--- OSIRIS NORMALIZED PARAMETERS ---")
        print(f"  Flow Velocity (ufl):     {self.config.ufl:.4f} c")
        print(f"  Magnetic Field |B|:      {self.config.B:.4f}  (omega_ce/omega_pe)")
        print(f"  B_par  (x1):             {self.config.B_par:.4f}")
        print(f"  B_perp (x2):             {self.config.B_perp:.4f}")
        print(f"  Electron Thermal v:      {self.config.vth_e:.4f} c")
        print(f"  Ion Thermal v:           {self.config.vth_i:.4f} c")
        
        print("\n--- GRID PARAMETERS ---")
        print(f"  Grid Size:               {self.config.nx_p} × {self.config.ny_p}")
        print(f"  Box Size:                {self.config.xmax:.2f} × {self.config.ymax:.2f} c/ωpe")
        print(f"  Cell Size:               Δx = {self.config.xmax/self.config.nx_p:.4f}, "
              f"Δy = {self.config.ymax/self.config.ny_p:.4f} c/ωpe")
        print(f"  Parallel Nodes:          {self.config.node_number_x} × {self.config.node_number_y}")
        print(f"  Particles per Cell:      {self.config.PPC}")
        print(f"  Total Particles:         {2 * self.config.nx_p * self.config.ny_p * self.config.PPC:,}")
        
        print("\n--- TIME PARAMETERS ---")
        print(f"  Time Step (dt):          {self.config.dt:.4f} 1/ωpe")
        print(f"  Total Time:              {self.config.tmax:.2f} 1/ωpe")
        print(f"  Total Steps:             {int(self.config.tmax / self.config.dt):,}")
        print(f"  Dump Interval:           {self.config.ndump} steps")
        print(f"  Number of Dumps:         {int(self.config.tmax / (self.config.dt * self.config.ndump))}")
        
        print("\n--- COMPUTATIONAL PARAMETERS ---")
        print(f"  Algorithm:               {self.config.algorithm}")
        print(f"  Interpolation:           {self.config.interpolation}")
        
        if verbose and self.real_params:
            print("\n--- REAL UNITS (IF APPLICABLE) ---")
            print(f"  Density:                 {self.real_params['density_si']:.2e} m⁻³")
            print(f"  Temperature:             {self.real_params['temperature_ev']:.2f} eV")
            print(f"  Magnetic Field:          {self.real_params['B_tesla']:.4f} T")
            print(f"  Flow Velocity:           {self.real_params['velocity_ms']:.2e} m/s")
            print(f"  Plasma Frequency:        {self.real_params['omega_pe']:.2e} rad/s")
            print(f"  Skin Depth (c/ωpe):      {self.real_params['c_omega_pe']:.4e} m")
        
        # Physical checks
        print("\n--- PHYSICAL CHECKS ---")
        self._print_physical_checks()
        
        print("=" * 70)
    
    def _print_physical_checks(self):
        """Print warnings about potential physical issues."""
        warnings = []
        
        # Check for relativistic effects
        if self.config.ufl > 0.3:
            warnings.append(f"⚠ Flow velocity ({self.config.ufl:.2f}c) approaching relativistic regime")
        if self.config.vth_e > 0.1:
            warnings.append(f"⚠ Electron thermal velocity ({self.config.vth_e:.2f}c) may require relativistic treatment")
        
        # Check CFL condition
        dx = self.config.xmax / self.config.nx_p
        dy = self.config.ymax / self.config.ny_p
        cfl_x = self.config.dt / dx
        cfl_y = self.config.dt / dy
        if cfl_x > 1.0 or cfl_y > 1.0:
            warnings.append(f"⚠ CFL condition violated! (CFL_x={cfl_x:.2f}, CFL_y={cfl_y:.2f})")
        
        # In normalized units lambda_D = vth_e (omega_pe/omega_pe = 1, so lambda_D = vth_e/omega_pe * omega_pe = vth_e)
        debye_e = self.config.vth_e
        cells_per_debye_x = debye_e / dx
        cells_per_debye_y = debye_e / dy
        if cells_per_debye_x < 1.0 or cells_per_debye_y < 1.0:
            warnings.append(f"⚠ Debye length under-resolved (cells/λD: x={cells_per_debye_x:.1f}, y={cells_per_debye_y:.1f})")
        
        # Check particles per Debye sphere
        ppd = self.config.PPC * (cells_per_debye_x * cells_per_debye_y)
        if ppd < 10:
            warnings.append(f"⚠ Low particles per Debye sphere ({ppd:.1f}), may have numerical heating")
        
        if warnings:
            for warning in warnings:
                print(f"  {warning}")
        else:
            print("  ✓ All checks passed")
    
    def write_input_deck(self, filepath: Union[str, Path], template_path: Optional[Union[str, Path]] = None):
        """
        Write the OSIRIS input deck using the jinja2 template.
        
        Args:
            filepath: Path where the input deck should be written
            template_path: Path to the jinja2 template file. If None, looks for
                          shock_2d.jinja2 in the same directory as this script.
        """
        filepath = Path(filepath)
        
        # Find template
        if template_path is None:
            template_path = Path(__file__).parent / "shock_2d.jinja2"
        else:
            template_path = Path(template_path)
        
        if not template_path.exists():
            raise FileNotFoundError(f"Template file not found: {template_path}")
        
        # Prepare config dictionary for jinja2
        config_dict = {
            'algorithm': self.config.algorithm,
            'node_number_x': self.config.node_number_x,
            'node_number_y': self.config.node_number_y,
            'nx_p': self.config.nx_p,
            'ny_p': self.config.ny_p,
            'dt': self.config.dt,
            'tmax': self.config.tmax,
            'ndump': self.config.ndump,
            'xmin': self.config.xmin,
            'xmax': self.config.xmax,
            'ymin': self.config.ymin,
            'ymax': self.config.ymax,
            'B_parallel': self.config.B_par,
            'B_perp': self.config.B_perp,
            'vth_e': self.config.vth_e,
            'vth_i': self.config.vth_i,
            'ufl': self.config.ufl,
            'PPC': self.config.PPC,
            'RQM': self.config.RQM,
            'interpolation': self.config.interpolation
        }
        
        # Load and render template
        env = Environment(loader=FileSystemLoader(template_path.parent))
        # Add math functions to jinja2 environment
        import math
        env.globals.update({
            'cos': math.cos,
            'sin': math.sin,
            'sqrt': math.sqrt,
            'abs': abs,
            'min': min,
            'max': max
        })
        template = env.get_template(template_path.name)
        rendered = template.render(config=config_dict)
        
        # Write to file
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            f.write(rendered)
        
        print(f"Input deck written to: {filepath}")
    
    def to_dict(self) -> Dict:
        """Export simulation parameters to a dictionary."""
        return {
            'config': {
                'algorithm': self.config.algorithm,
                'node_number_x': self.config.node_number_x,
                'node_number_y': self.config.node_number_y,
                'nx_p': self.config.nx_p,
                'ny_p': self.config.ny_p,
                'dt': self.config.dt,
                'tmax': self.config.tmax,
                'ndump': self.config.ndump,
                'xmin': self.config.xmin,
                'xmax': self.config.xmax,
                'ymin': self.config.ymin,
                'ymax': self.config.ymax,
                'B_par': self.config.B_par,
                'B_perp': self.config.B_perp,
                'vth_e': self.config.vth_e,
                'vth_i': self.config.vth_i,
                'ufl': self.config.ufl,
                'PPC': self.config.PPC,
                'RQM': self.config.RQM,
                'interpolation': self.config.interpolation
            },
            'dimensionless_params': self.dimensionless_params,
            'real_params': self.real_params
        }
    
    def save_json(self, filepath: Union[str, Path]):
        """Save simulation parameters to a JSON file."""
        filepath = Path(filepath)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Parameters saved to: {filepath}")
    
    @classmethod
    def from_json(cls, filepath: Union[str, Path]) -> 'Simulation':
        """Load simulation parameters from a JSON file."""
        filepath = Path(filepath)
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        config = SimulationConfig(**data['config'])
        sim = cls(config)
        sim.dimensionless_params = data.get('dimensionless_params', {})
        sim.real_params = data.get('real_params', {})
        
        return sim


# ============================================================================
# Testing Functions
# ============================================================================

def test_dimensionless_initialization():
    """Test creating a simulation from dimensionless parameters."""
    print("\n" + "="*70)
    print("TEST: Dimensionless Initialization")
    print("="*70)
    
    sim = Simulation.from_dimensionless(
        mach_number=5.0,
        beta_upstream=0.5,
        mass_ratio=25.0,
        theta_deg=45.0,
        temp_ratio=1.0
    )
    
    sim.print_parameters(verbose=False)
    
    # Assertions
    assert abs(sim.dimensionless_params['mach_number'] - 5.0) < 0.01, "Mach number mismatch"
    assert abs(sim.dimensionless_params['beta_upstream'] - 0.5) < 0.01, "Beta mismatch"
    assert sim.config.RQM == 25.0, "Mass ratio mismatch"
    
    print("\n✓ Test passed!")
    return sim


def test_osiris_units_initialization():
    """Test creating a simulation from OSIRIS units."""
    print("\n" + "="*70)
    print("TEST: OSIRIS Units Initialization")
    print("="*70)
    
    sim = Simulation.from_osiris_units(
        ufl=0.1,
        B=0.5,
        theta_deg=0.0,
        vth_e=0.05,
        vth_i=0.01,
        mass_ratio=25.0
    )
    
    sim.print_parameters(verbose=False)
    
    # Check that dimensionless params were calculated
    assert 'mach_number' in sim.dimensionless_params, "Dimensionless params not calculated"
    assert sim.config.ufl == 0.1, "Flow velocity mismatch"
    
    print("\n✓ Test passed!")
    return sim


def test_real_units_initialization():
    """Test creating a simulation from real physical units."""
    print("\n" + "="*70)
    print("TEST: Real Units Initialization")
    print("="*70)
    
    # Typical solar wind parameters
    sim = Simulation.from_real_units(
        density_si=5e6,           # 5 cm^-3
        temperature_ev=10.0,       # 10 eV
        B_tesla=5e-9,             # 5 nT
        velocity_ms=400e3,         # 400 km/s
        theta_deg=90.0,
        mass_ratio=1836.0,
        box_length_m=1e-3,
        box_height_m=5e-4,
        total_time_s=1e-9
    )
    
    sim.print_parameters(verbose=True)
    
    assert 'density_si' in sim.real_params, "Real params not stored"
    
    print("\n✓ Test passed!")
    return sim


def test_template_rendering():
    """Test rendering the jinja2 template."""
    print("\n" + "="*70)
    print("TEST: Template Rendering")
    print("="*70)
    
    sim = Simulation.from_dimensionless(
        mach_number=3.0,
        beta_upstream=1.0,
        mass_ratio=25.0,
        nx_p=512,
        ny_p=256
    )
    
    # Try to write an input deck
    test_output = Path("/tmp/test_input_deck.txt")
    
    try:
        sim.write_input_deck(test_output)
        
        # Verify file was created
        assert test_output.exists(), "Input deck file not created"
        
        # Read and check content
        with open(test_output, 'r') as f:
            content = f.read()
        
        assert 'simulation' in content, "Missing simulation block"
        assert 'node_conf' in content, "Missing node_conf block"
        assert 'grid' in content, "Missing grid block"
        assert f"nx_p(1:2) = {sim.config.nx_p}, {sim.config.ny_p}" in content, "Grid parameters incorrect"
        
        print(f"\n✓ Template rendered successfully to {test_output}")
        print(f"✓ File contains {len(content)} characters")
        
    except FileNotFoundError as e:
        print(f"\n⚠ Template file not found: {e}")
        print("  (This is expected if shock_2d.jinja2 is not in the same directory)")
    
    return sim


def test_json_serialization():
    """Test saving and loading from JSON."""
    print("\n" + "="*70)
    print("TEST: JSON Serialization")
    print("="*70)
    
    sim1 = Simulation.from_dimensionless(
        mach_number=4.0,
        beta_upstream=0.8,
        mass_ratio=100.0
    )
    
    # Save to JSON
    json_path = Path("/tmp/test_simulation.json")
    sim1.save_json(json_path)
    
    # Load from JSON
    sim2 = Simulation.from_json(json_path)
    
    # Verify parameters match
    assert sim2.config.RQM == 100.0, "Mass ratio not preserved"
    assert abs(sim2.dimensionless_params['mach_number'] - 4.0) < 0.01, "Mach number not preserved"
    
    print("\n✓ JSON serialization test passed!")
    return sim2


def run_all_tests():
    """Run all test functions."""
    print("\n" + "█"*70)
    print("RUNNING ALL TESTS")
    print("█"*70)
    
    tests = [
        test_dimensionless_initialization,
        test_osiris_units_initialization,
        test_real_units_initialization,
        test_template_rendering,
        test_json_serialization
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"\n✗ Test {test.__name__} failed: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "█"*70)
    print(f"TEST SUMMARY: {passed} passed, {failed} failed")
    print("█"*70)


def main():
    """Main function with example usage."""
    print("OSIRIS 2D Shock Simulation Setup")
    print("=" * 70)
    
    # Example 1: Create a high Mach number perpendicular shock
    print("\nExample 1: High Mach number perpendicular shock")
    print("-" * 70)
    sim1 = Simulation.from_dimensionless(
        mach_number=10.0,
        beta_upstream=0.5,
        mass_ratio=25.0,
        theta_deg=90.0,
        temp_ratio=1.0,
        nx_p=4096,
        ny_p=2048
    )
    sim1.print_parameters()
    
    # Example 2: Create from OSIRIS units
    print("\n\nExample 2: Oblique shock from OSIRIS units")
    print("-" * 70)
    sim2 = Simulation.from_osiris_units(
        ufl=0.1,
        B=0.5,
        theta_deg=45.0,
        vth_e=0.05,
        vth_i=0.01,
        mass_ratio=25.0
    )
    sim2.print_parameters()
    
    # Write input deck
    output_path = Path("./test_simulation_input.txt")
    try:
        sim1.write_input_deck(output_path)
    except FileNotFoundError as e:
        print(f"\nNote: Could not write input deck: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        run_all_tests()
    else:
        main()