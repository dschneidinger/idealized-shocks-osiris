#!/bin/bash

set -e  # Exit immediately if a command exits with a non-zero status

# Use rm -i directly in the script to avoid unexpected deletions 

NUM_NODES=16 # Default value for chablis
DIMENSIONS=2
RQM=625
PPC=4
PARTICLEINTERPOLATION='quadratic'
# dx=0.4

interactive='false'
OSIRISPATH="/home/${USER}/osiris"
PATHTOPROJECT="/home/${USER}/shock_reformation"

print_usage() {
  printf "Usage: %s [-i ION_THERMAL_VELOCITY] [-e ELECTRON_THERMAL_VELOCITY] [-f UPSTREAM_MAGNETIC_FIELD] [-v UPSTREAM_FLOW_VELOCITY]\n" "$(basename "$0")"
  printf "  -i thermal velocity of upstream ions in OSIRIS units\n"
  printf "  -e thermal velocity of upstream electrons in units of c\n"
  printf "  -b strength of upstream field in units of e (c/w_p) / (m_e*c^2) \n"
  printf "  -v flow velocity of upstream plasma in units of c\n"
  printf "  -m ion mass ratio (default: 25)\n"
}

while getopts 'i:e:b:v:m:' flag; do
    case "${flag}" in
        i) v_i="${OPTARG}" ;;
        e) v_e="${OPTARG}" ;;
        b) B_perp="${OPTARG}" ;;
        v) ufl="${OPTARG}" ;;
        m) RQM="${OPTARG}" ;;
        *) print_usage
             exit 1 ;;
    esac
done

# Check if all required arguments are provided
if [ -z "${v_i}" ] || [ -z "${v_e}" ] || [ -z "${B_perp}" ] || [ -z "${ufl}" ]; then
    echo "Error: Missing required arguments."
    print_usage
    exit 1
fi

INPUTFILENAME=B_${B_perp}_ufl_${ufl}_vi_${v_i}_ve_${v_e}.${DIMENSIONS}d

# Use math to derive some variables from given inputs
ion_gyrotime=$(echo "$RQM/$B_perp" | bc)
tmax=$(echo "scale=0 ; $ion_gyrotime * 20" | bc)
xmax=$(echo "$tmax*$ufl" | bc)
ymax=$(echo "sqrt($RQM)*6 "| bc) # get 6 ion intertial lengths in y direction
dx=$(echo "scale=5; $v_e / .14" | bc) # resolve the electron debye length
dt=$(echo "scale=4; $dx*98/100 / sqrt($DIMENSIONS)" | bc)
ndump=$(echo "scale=0; $tmax / (400 * $dt)" | bc)

echo "xmax = ${xmax}"
echo "ion_gyrotime = ${ion_gyrotime}"
### This is where you make and edit the input file




cat > $PATHTOPROJECT/$INPUTFILENAME <<EOF
!----------global simulation parameters----------
simulation 
{
  ! cuda algorithm breaks cathode
  ! algorithm = "cuda",
  ! algorithm = "tiles", 
}

!--------the node configuration for this simulation--------
node_conf 
{
 node_number(1:2) = $((NUM_NODES/4)), $((NUM_NODES/4)),
 if_periodic(1:2) = .false., .true.,
 n_threads = $((32/$NUM_NODES)),
 !tile_number = $(for i in {0..20}; do
  power=$((2**i))
  limit=$(echo "scale=0 ; sqrt(($xmax) / $dx / 1024)" | bc)
  if [ $power -ge $limit ]; then
    echo "$power, $power"
    break
  fi done),
}

!----------spatial grid----------
grid
{
  nx_p(1:2) = $(echo "scale=0 ; $xmax / $dx" | bc), $(echo "scale=0 ; $ymax / $dx" | bc),
  coordinates = "cartesian",
}

!----------time step and global data dump timestep number----------
time_step 
{
  dt     = $dt,
  ndump  =  $ndump, 
}

!----------spatial limits of the simulations----------
space 
{
  xmin(1:2) =  0.0, 0.0,
  xmax(1:2) =  ${xmax}, ${ymax},
}

!----------time limits ----------
time 
{
  tmin = 0.0d0, tmax  = $tmax,
}

!----------field solver set up----------

el_mag_fld 
{
  ext_fld = "static",
  type_ext_b(1:3) = "uniform", "uniform", "uniform",
  ext_b0(1:3) = 0.0, ${B_perp}, 0.0,
  
  type_ext_e(1:3) = "uniform", "uniform", "uniform",
  ext_e0(1:3) = 0.0, 0.0, $(echo "scale=7 ; $B_perp*$ufl" | bc),
}


!----------boundary conditions for em-fields ----------
emf_bound 
{
  type(1:2,1) = "reflecting", "open",
}

!----------em-field diagnostics---------------
diag_emf
{
  ndump_fac = 1,
  ndump_fac_ene_int = 1,
  reports = "part_e1", "part_e3", "part_b2",
}

!----------number of particle species----------
particles
{ 
  num_cathode = 2,
  num_species = 0,
  interpolation = "$PARTICLEINTERPOLATION",
}

cathode
{
 dir = 1,  ! direction to inject particles
 wall = 2, ! wall to inject particles from
 
 ! time profile information
 t_start = -$(echo "$xmax / $ufl" | bc),
 t_rise = 3.0, 
 t_flat = 1.0d9, 
 t_fall = 3.0,
 
 ! transverse profile information
 density = 1.0,
}

!----------information for ELECTRONS ----------
species
{
  name = "electrons",
  num_par_max = 6000000,
  rqm=-1.0,
  num_par_x(1:2) = $(echo "sqrt($PPC)" | bc), $(echo "sqrt($PPC)" | bc),
}



!----------information for ELECTRONS ----------

udist
{
  uth(1:3) = $v_e, $v_e, $v_e,
  ufl(1:3) = -$ufl, 0.00, 0.00,
}


!----------boundary conditions for ELECTRONS----------

spe_bound
{
  type(1:2,1) = "reflecting", "thermal",
  uth_bnd(1:3,2,1) = $v_e, $v_e, $v_e,
  !ufl_bnd(1:3,2,1) = -$ufl, 0, 0,
}

diag_species
{
 ndump_fac = 1, 
 reports = "charge",
 rep_udist = "ufl1",
 ndump_fac_ene = 1,
 ndump_fac_pha = 1, 
 ndump_fac_raw = 0,

 ps_xmin(1:2) =  ${xmin}, ${xmax}
 ps_xmax(1:2) =  ${xmax}, ${ymax}
 ps_nx(1:2)   =  2048, 2048,
 ps_pmin(1:3) = $(echo "scale=4 ; -$ufl-$v_e" | bc), $(echo "scale=4 ; -$ufl-$v_e" | bc), $(echo "scale=4 ; -$v_e" | bc),
 ps_np(1:3)   = 2048,  1024,  256,
 ps_pmax(1:3) = $(echo "scale=4 ; $ufl+$v_e" | bc), $(echo "scale=4 ; $ufl+$v_e" | bc), $(echo "scale=4 ; $v_e" | bc),
 if_ps_p_auto(1:3) = .false., .false., .false., 

 ps_gammamin = 1.0, 
 ps_gammamax = 1.001,
 ps_ngamma = 1024,
 if_ps_gamma_auto = .true.,

 phasespaces = "p1x1", "p2x1", "p2x2", "p1x2",

 raw_gamma_limit = 0.0,
 raw_fraction = 1.0,
 raw_math_expr = "1.0",

}

cathode
{
 dir = 1,  ! direction to inject particles
 wall = 2, ! wall to inject particles from
 
 ! time profile information
 t_start = -$(echo "$xmax / $ufl" | bc),
 t_rise = 3.0,
 t_flat = 1.0d9,
 t_fall = 3.0,
 
 ! transverse profile information
 density = 1.0,
}

!----------information for IONS ----------
species
{
  name = "ions",
  num_par_max = 6000000,
  rqm=$RQM,
  num_par_x(1:2) = $(echo "sqrt($PPC)" | bc), $(echo "sqrt($PPC)" | bc),
}


!----------information for species IONS ----------

udist
{
  uth(1:3) = $v_i, $v_i, $v_i,
  ufl(1:3) = -$ufl, 0.00, 0.00,
}

!----------boundary conditions for IONS ----------

spe_bound
{
  type(1:2,1) =   "reflecting", "thermal",
  uth_bnd(1:3,2,1) = $v_i, $v_i, $v_i,
  !ufl_bnd(1:3,2,1) = -$ufl, 0, 0,
}



!----------diagnostic for IONS ----------

diag_species
{
 ndump_fac = 1, 
 reports = "charge",
 rep_udist = "ufl1",
 ndump_fac_ene = 1,
 ndump_fac_pha = 1, 
 ndump_fac_raw = 0,

 ps_xmin(1:2) =  ${xmin}, ${xmax}
 ps_xmax(1:2) =  ${xmax}, ${ymax}
 ps_nx(1:2)   =  2048, 2048,
 ps_pmin(1:3) = $(echo "scale=4 ; -$ufl-$v_i" | bc), $(echo "scale=4 ; -$ufl-$v_i" | bc), $(echo "scale=4 ; -$v_i" | bc),
 ps_np(1:3)   = 2048,  1024,  256,
 ps_pmax(1:3) = $(echo "scale=4 ; $ufl+$v_i" | bc), $(echo "scale=4 ; $ufl+$v_i" | bc), $(echo "scale=4 ; $v_i" | bc),
 if_ps_p_auto(1:3) = .false., .false., .false., 
 ps_gammamin = 1.0, 
 ps_gammamax = 1.001,
 ps_ngamma = 1024,
 if_ps_gamma_auto = .true.,

 phasespaces = "p1x1", "p2x1", "p2x2", "p1x2",

 raw_gamma_limit = 0.0,
 raw_fraction = 1.0,
 raw_math_expr = "1.0",

}
EOF

# Check if the input file was created successfully
if [ ! -f "$PATHTOPROJECT/$INPUTFILENAME" ]; then
    echo "Error: Failed to create input file."
    exit 1
fi




OUTPUTDIR="${PATHTOPROJECT}/raw_data/${INPUTFILENAME}"

if [ -d "${OUTPUTDIR}" ]; then
        rm -i -rf "${OUTPUTDIR}"/* || { echo "Failed to empty existing output directory"; exit 1; }
    else
        mkdir -p "${OUTPUTDIR}" || { echo "Failed to create output directory"; exit 1; }
fi
copy_files() {
    mv "${PATHTOPROJECT}/${INPUTFILENAME}" "${OUTPUTDIR}/." || { echo "Failed to copy input file"; exit 1; }
}

copy_files
echo "Copying input file ${INPUTFILENAME}"

cd "${OUTPUTDIR}" || { echo "Failed to change directory to OUTPUTDIR"; exit 1; }
if [ "$interactive" = 'true' ]; then
    echo "Running simulation"
    mpirun -n ${NUM_NODES} ${OSIRISPATH}/bin/osiris-${DIMENSIONS}D.e ${INPUTFILENAME} || { echo "Osiris simulation failed"; exit 1; }
else
    echo "Running simulation"
    nohup mpirun -n ${NUM_NODES} ${OSIRISPATH}/bin/osiris-${DIMENSIONS}D.e ${INPUTFILENAME} > osiris_output.log 2>&1 || { echo "Osiris simulation failed"; exit 1; } &
fi


