#!/bin/bash

set -e  # Exit immediately if a command exits with a non-zero status

# Use rm -i directly in the script to avoid unexpected deletions 

NUM_NODES=16 # Default value for chablis
DIMENSIONS=2 
RQM=25
PPC=1
PARTICLEINTERPOLATION='quadratic'
Ti_over_Te=8.0 # Pick a value for downstream ion/electron temperature ratio
heat_capacity=1.66666667 
dx=0.1

interactive='true'
OSIRISPATH="/home/${USER}/osiris"
PATHTOPROJECT="/home/${USER}/shock_reformation"

print_usage() {
  printf "Usage: %s [-i ION_THERMAL_VELOCITY] [-e ELECTRON_THERMAL_VELOCITY] [-f UPSTREAM_MAGNETIC_FIELD] [-v UPSTREAM_FLOW_VELOCITY]\n" "$(basename "$0")"
  printf "  -i thermal velocity of upstream ions in OSIRIS units\n"
  printf "  -e thermal velocity of upstream electrons in units of c\n"
  printf "  -b strength of upstream field in units of e (c/w_p) / (m_e*c^2) \n"
  printf "  -v flow velocity of upstream plasma in units of c\n"
  printf "  -m mass ratio of ions to electrons (default: %d)\n" "$RQM"
}

while getopts 'i:e:b:v:' flag; do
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

INPUTFILENAME="SF_B_${B_perp}_ufl_${ufl}_vi_${v_i}_ve_${v_e}.${DIMENSIONS}d"
PRECISION=12
# Use math to derive some variables from given inputs
v_A=$(echo "scale=${PRECISION} ; $B_perp / sqrt($RQM)" | bc) # Alfvén speed
M_A=$(echo "scale=${PRECISION} ; $ufl / $B_perp * sqrt($RQM)" | bc) # Alfvénic Mach number

beta_i=$(echo "scale=${PRECISION} ; 2*$RQM*$v_i^2/$B_perp^2" | bc) # upstream ion beta
beta_e=$(echo "scale=${PRECISION} ; 2*$v_e^2/$B_perp^2" | bc) # upstream electron beta
beta_tot=$(echo "scale=${PRECISION} ; 2*$RQM*$v_i^2/$B_perp^2 + 2*$v_e^2/$B_perp^2" | bc) # upstream total beta

ufl=$(echo "scale=${PRECISION} ; $ufl * -1" | bc) # flip the sign of ufl because we are injecting particles from the left boundary
r=$(echo "scale=${PRECISION} ; -($M_A^2 + 5/2 * ($beta_tot + 1)) + sqrt(($M_A^2 + 5/2 * ($beta_tot + 1))^2 + 8*$M_A^2)" | bc) # compression ratio
B_d=$(echo "scale=${PRECISION} ; $B_perp * $r" | bc) # downstream magnetic field
v_d=$(echo "scale=${PRECISION} ; $ufl / $r" | bc) # downstream flow speed
vth_d_squared=$(echo "scale=${PRECISION} ; $ufl^2/(2*$r) * ($beta_tot / $M_A^2 + 2*($r - 1) / $r + 1 / $M_A^2 * (1 - ($B_d/$B_perp)^2))" | bc) # downstream thermal speed squared
# vth_d_squared=$(echo "scale=${PRECISION} ; (1 + $heat_capacity * $M_A^2 *(1 - 1/$r) + 1 / $beta_tot * (1 - $r^2))*$vth_u_squared"| bc)

vth_u_squared=$(echo "scale=${PRECISION} ; $v_i^2 + ($v_e^2)/$RQM" | bc) # upstream thermal speed squared

v_id=$(echo "scale=${PRECISION} ; sqrt($vth_d_squared / (1 + 1 / $Ti_over_Te))" | bc) # downstream ion thermal speed
v_ed=$(echo "scale=${PRECISION} ; sqrt($vth_d_squared * $RQM / ($Ti_over_Te + 1))" | bc) # downstream electron thermal speed



echo "ufl = ${ufl}"
echo "v_d = ${v_d}"

echo "v_A = ${v_A}"
echo "verify vth_d limit $(echo "scale=${PRECISION} ; sqrt($vth_d_squared)" | bc)"
echo "verify vth_d limit $(echo "scale=${PRECISION} ; sqrt(3)/4 * $ufl" | bc)"
echo "temperature upstream: $(echo "scale=${PRECISION} ; $v_i^2 + (1/$RQM)*$v_e^2" | bc)"
echo "temperature downstream: $(echo "scale=${PRECISION} ; $v_id^2 + (1/$RQM)*$v_ed^2" | bc)"
echo "temperature downstream: $(echo "$vth_d_squared" | bc)"
echo "T_d/T_u = $(echo "scale=${PRECISION} ; $vth_d_squared/($v_i^2 + (1/$RQM)*$v_e^2)" | bc)"

ion_gyrotime=$(echo "$RQM/$B_perp" | bc) # ion gyroperiod in OSIRIS units
tmax=$(echo "scale=0 ; $ion_gyrotime * 20" | bc) # simulate enough ion gyroperiods in observe reformation

# need to play with this yourself to make sure that you are capturing enough of the upstream and downstream so that boundary effects don't mess with shock
xmax=$(echo "scale=0 ; -3 * $ion_gyrotime * $ufl" | bc) 
xmin=$(echo "scale=0 ; 5 * $ion_gyrotime * $v_d" | bc)

# get enough spatial extent in y to capture whistler waves
ymin=$(echo "scale=0 ; -5 * $RQM" | bc)
ymax=$(echo "scale=0 ; 5 * $RQM" | bc)

dx=$v_e # resolve the electron debye length
dt=$(echo "scale=6; $dx*99/100/sqrt(2)" | bc) # maximize time step
ndump=$(echo "scale=0; $tmax / (200 * $dt)" | bc) # full simulation should have 200 dumps
transition_width=1 # pick how sharp you want the transition to be


### This is where you make and edit the input file

cat > $PATHTOPROJECT/$INPUTFILENAME <<EOF
!----------global simulation parameters----------
simulation 
{
  ! cuda algorithm breaks cathode, commented out for now
  ! algorithm = "cuda",

  ! all of these things are commented to your input file for posterity, don't worry about them
  ! M_A = $M_A,
  ! beta_i = $beta_i
  ! beta_e = $beta_e,
  ! beta_tot = $beta_tot,
  ! r = $r,
  ! B_d = $B_d,
  ! v_d = $v_d,
  ! v_ed = $v_ed,
  ! v_id = $v_id,
}

!--------the node configuration for this simulation--------
node_conf 
{
 if_periodic(1:2) = .false., .true.,
 node_number(1:2) = $(echo "sqrt($NUM_NODES)" | bc), $(echo "sqrt($NUM_NODES)" | bc),
 n_threads = $((32/$NUM_NODES)),
}

!----------spatial grid----------
grid
{
  nx_p(1:2) = $(echo "scale=0 ; ($xmax - $xmin) / $dx" | bc), $(echo "scale=0 ; ($ymax - $ymin) / $dx" | bc),
}

!----------time step and global data dump timestep number----------
time_step 
{
  !dx    = $dx,
  dt     = $dt,
  ndump  = $ndump, 
}

!----------spatial limits of the simulations----------
space 
{
  xmin(1:2) =  ${xmin}, ${ymin},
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
  ext_b0(2) = $B_perp,

  
  type_ext_e(1:3) = "uniform","uniform","uniform",
  ext_e0(3) = $(echo "-1* $B_perp * $ufl" | bc),

  type_init_b(1:3) = "math func","math func","math func",
  init_b_mfunc(1) = "0.0",
  init_b_mfunc(2) = "$(echo "$B_d * 0.5" | bc) * (1.0 + tanh((-x1 - 0.0) / $transition_width))",
  init_b_mfunc(3) = "0.0",
  
  type_init_e(1:3) = "math func","math func","math func",
  init_e_mfunc(1) = "0.0",
  init_e_mfunc(2) = "0.0",
  init_e_mfunc(3) = "$(echo "-1.0 * $B_d * $v_d * 0.5" | bc) * (1.0 + tanh((-x1 - 0.0) / $transition_width))",
}

!----------boundary conditions for em-fields ----------
emf_bound 
{
  type(1:2,1) = "open", "open",
}

!----------em-field diagnostics---------------
diag_emf
{
  ndump_fac = 1,
  ndump_fac_ene_int = 1,
  reports = "e1", "e3", "b2",
}

!----------number of particle species----------
particles
{ 
  num_cathode = 2,
  num_species = 2,
  interpolation = "$PARTICLEINTERPOLATION",
}


!----------information for ELECTRONS DOWN ----------
species
{
  name = "electrons_dn",
  num_par_max = $(echo "scale=0 ; $PPC * ($xmax - $xmin)/$dx * ($ymax - $ymin)/$dx" | bc),
  rqm=-1.0,
  num_par_x(1:2) = $(echo "scale=0 ; sqrt($PPC)" | bc), $(echo "scale=0 ; sqrt($PPC)" | bc),
  free_stream = .false.,
  !q_real = -1.0,
  !if_collide = .true.,
  !if_like_collide = .true.,
}



!----------information for ELECTRONS DOWN ----------

udist
{
  uth(1:3) = $v_ed, $v_ed, $v_ed,
  ufl(1:3) = $v_d, 0.00, 0.00,
  
}

!----------density profile for ELECTRONS DOWN----------
profile 
{
  profile_type = "math func",
  math_func_expr = "$r * 0.5 * (1.0 + tanh((-x1 - 0.0) / $transition_width))",
}

!----------boundary conditions for ELECTRONS DOWN----------

spe_bound
{
  type(1:2,1) = "open", "open",
}

diag_species
{
 ndump_fac = 1, 
 reports = "charge",
 rep_udist = "ufl1", "ufl2","ufl3",
 ndump_fac_ene = 1,
 ndump_fac_pha = 1, 
 ndump_fac_raw = 0,

 ps_xmin(1:1) =  0,
 ps_xmax(1:1) =  1875,
 ps_nx(1:1)   =  1024,
 ps_pmin(1:3) = -.5, -.5, -.5,
 ps_pmax(1:3) = .5,  .5,  .5,
 ps_np(1:3)   = 1024,  1024,  1024,
 if_ps_p_auto(1:3) = .false., .false., .false., 

 ps_gammamin = 1.0, 
 ps_gammamax = 1.001,
 ps_ngamma = 1024,
 if_ps_gamma_auto = .true.,

 !phasespaces = "p1x1", "p2x1",

 raw_gamma_limit = 0.0,
 raw_fraction = 1.0,
 raw_math_expr = "1.0",

}
!----------information for IONS DOWN ----------
species
{
  name = "ions_dn",
  num_par_max = $(echo "scale=0 ; $PPC * ($xmax - $xmin)/$dx * ($ymax - $ymin)/$dx" | bc),
  rqm=$RQM,
  num_par_x(1:2) = $(echo "scale=0 ; sqrt($PPC)" | bc), $(echo "scale=0 ; sqrt($PPC)" | bc),
}

!----------information for species IONS DOWN ----------

udist
{
  uth(1:3) = $v_id, $v_id, $v_id,
  ufl(1:3) = $v_d, 0.00, 0.00,
}

!----------density profile for IONS DOWN----------
profile 
{
  profile_type = "math func",
  math_func_expr = "$r * 0.5 * (1.0 + tanh((-x1 - 0.0) / $transition_width))",
}
!----------boundary conditions for IONS DOWN ----------

spe_bound
{
  type(1:2,1) = "open", "open",
}

!----------diagnostic for IONS DOWN ----------

diag_species
{
 ndump_fac = 1, 
 reports = "charge",
 rep_udist = "ufl1","ufl2","ufl3",
 ndump_fac_ene = 1,
 ndump_fac_pha = 1, 
 ndump_fac_raw = 0,

 ps_xmin(1:1) =  0,
 ps_xmax(1:1) =  1875,
 ps_nx(1:1)   =  1024,
 ps_pmin(1:3) = -.5, -.5, -.5,
 ps_pmax(1:3) = .5,  .5,  .5,
 ps_np(1:3)   = 1024,  1024,  256,
 if_ps_p_auto(1:3) = .false., .false., .false., 

 ps_gammamin = 1.0, 
 ps_gammamax = 1.001,
 ps_ngamma = 1024,
 if_ps_gamma_auto = .true.,

 !phasespaces = "p1x1", "p2x1",

 raw_gamma_limit = 0.0,
 raw_fraction = 1.0,
 raw_math_expr = "1.0",

}

cathode
{
 dir = 1,  ! direction to inject particles
 wall = 2, ! wall to inject particles from

 
 ! time profile information
 t_start = $(echo "$xmax / $ufl" | bc),
 t_rise = 10.0, 
 t_flat = 1.0d9,
 t_fall = 3.0,
 }

!----------information for ELECTRONS UP ----------
species
{
  name = "electrons_up",
  num_par_max = $(echo "scale=0 ; $PPC * ($xmax - $xmin)/$dx * ($ymax - $ymin)/$dx" | bc),
  rqm=-1.0,
  num_par_x(1:2) = $(echo "scale=0 ; sqrt($PPC)" | bc), $(echo "scale=0 ; sqrt($PPC)" | bc),
  free_stream = .false.,
  !q_real = -1.0,
  !if_collide = .true.,
  !if_like_collide = .true.,
}



!----------information for ELECTRONS UP ----------

udist
{
  uth(1:3) = $v_e, $v_e, $v_e,
  ufl(1:3) = $ufl, 0.00, 0.00,
}


!----------boundary conditions for ELECTRONS UP----------

spe_bound
{
  type(1:2,1) =   "open", "thermal",
  uth_bnd(1:3,2,1) = $v_e, $v_e, $v_e,
  ufl_bnd(1:3,2,1) = $ufl, 0.00, 0.00,
}

diag_species
{
 ndump_fac = 1, 
 reports = "charge",
 rep_udist = "ufl1", "ufl2","ufl3",
 ndump_fac_ene = 1,
 ndump_fac_pha = 1, 
 ndump_fac_raw = 0,

 ps_xmin(1:1) =  0,
 ps_xmax(1:1) =  1875,
 ps_nx(1:1)   =  1024,
 ps_pmin(1:3) = -.5, -.5, -.5,
 ps_pmax(1:3) = .5,  .5,  .5,
 ps_np(1:3)   = 1024,  1024,  1024,
 if_ps_p_auto(1:3) = .false., .false., .false., 

 ps_gammamin = 1.0, 
 ps_gammamax = 1.001,
 ps_ngamma = 1024,
 if_ps_gamma_auto = .true.,

 !phasespaces = "p1x1", "p2x1",

 raw_gamma_limit = 0.0,
 raw_fraction = 1.0,
 raw_math_expr = "1.0",

}

cathode
{
 dir = 1,  ! direction to inject particles
 wall = 2, ! wall to inject particles from

 
 ! time profile information
 t_start = $(echo "$xmax / $ufl" | bc),
 t_rise = 10.0,
 t_flat = 1.0d9,
 t_fall = 3.0,
}

!----------information for IONS UP ----------
species
{
  name = "ions_up",
  num_par_max = $(echo "scale=0 ; $PPC * ($xmax - $xmin)/$dx * ($ymax - $ymin)/$dx" | bc),
  rqm=$RQM,
  num_par_x(1:2) = $(echo "scale=0 ; sqrt($PPC)" | bc), $(echo "scale=0 ; sqrt($PPC)" | bc),
}

!----------information for species IONS UP ----------

udist
{
  uth(1:3) = $v_i, $v_i, $v_i,
  ufl(1:3) = $ufl, 0.00, 0.00,
}

!----------boundary conditions for IONS UP ----------

spe_bound
{
  type(1:2,1) =   "open", "thermal",
  uth_bnd(1:3,2,1) = $v_i, $v_i, $v_i,
  ufl_bnd(1:3,2,1) = $ufl, 0.00, 0.00,
}

!----------diagnostic for IONS UP ----------

diag_species
{
 ndump_fac = 1, 
 reports = "charge",
 rep_udist = "ufl1","ufl2","ufl3",
 ndump_fac_ene = 1,
 ndump_fac_pha = 1, 
 ndump_fac_raw = 0,

 ps_xmin(1:1) =  0,
 ps_xmax(1:1) =  1875,
 ps_nx(1:1)   =  1024,
 ps_pmin(1:3) = -.5, -.5, -.5,
 ps_pmax(1:3) = .5,  .5,  .5,
 ps_np(1:3)   = 1024,  1024,  256,
 if_ps_p_auto(1:3) = .false., .false., .false., 

 ps_gammamin = 1.0, 
 ps_gammamax = 1.001,
 ps_ngamma = 1024,
 if_ps_gamma_auto = .true.,

 !phasespaces = "p1x1", "p2x1",

 raw_gamma_limit = 0.0,
 raw_fraction = 1.0,
 raw_math_expr = "1.0",

}

!----------smoothing for currents----------
! smooth
! {
!   type(1:2) = "5pass",
! }

EOF

#Check if the input file was created successfully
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


