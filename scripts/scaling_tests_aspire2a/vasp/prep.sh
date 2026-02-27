#!/bin/bash

## Documentation
# Modify **"User inputs"** below accordingly and load the appropriate modules
# by modifying the line **"module load ..."** below.
#
# Parallelisation flags in INCAR may need to be modified to achieve the best
# performance. See VASP wiki for more tips
# https://vasp.at/wiki/Optimizing_the_parallelization#Tips_to_parallelize_electronic_minimization
#
# To perform strong scaling tests, it is recommended to run just one ionic step
# (no geometry relaxation, NSW = 0) and fix the number of electronic steps (NELM)
# as the number of electronic steps needed for convergence may vary when a different
# amount of compute resource is requested. It is good to fix NELM to a small number
# (~5-10), which is sufficient to understand the scaling.
#
# After placing the input files in the same directory, run the script:
#
#   chmod +x prep.sh
#   ./prep.sh
#
# This creates multiple directories that can be individually submitted to test
# the strong scaling of your dataset. The job submission process can be automated 
# by using a bash script to loop through the directories.
#
# It is assumed that Cray MPICH is used.
##

## Default values
reps=3
##

## Helper function to output the PBS resource selection request 
quo() {
    mul=$1
    quo=$(($n % $mul))
    if [ "$quo" -eq 0 ]; then
      nodes=$(($n / $mul))
      echo "select=$nodes:ngpus=$mul:mpiprocs=$mul:ompthreads=16"
    fi
}

Help()
{  
   # Display Help
   echo "Syntax: ./analyse.sh -P project-id -l list_of_nodes -r reps -t testtype -e envfile [-h]"
   echo "options:"
   echo "h     Print this Help."
   echo "P     Project ID."
   echo "l     List of CPU nodes/GPU cards (e.g. "1 2 4 8 16")"
   echo "r     Number of repeated experiments (default: 3)."
   echo "t     test type (either "cpu" or "gpu")."
   echo "e     environment file."
   echo
}

while getopts "hP:l:r:t:e:" option; do
   case $option in
      h) 
         Help
         exit;;
      P)
         projID=$OPTARG;;
      l)
         list=$OPTARG;;         
      r)
         reps=$OPTARG;;         
      t) 
         testtype=$OPTARG;;
      e)
         envfile=$OPTARG;;
      \?) 
         echo "Error: Invalid option"
         exit;;
   esac
done

# Error checks.
if [ -z "$projID" ]; then
  echo "Error: Missing Project ID."
  echo "       Specify with -P project-id."
  exit
fi

if [ -z "$list" ]; then
  echo "Error: Missing list of compute resources."
  echo "       Specify e.g. -l "1 2 4 8 16"."
  exit
fi

if [ -z "$testtype" ]; then
  echo "Error: Missing testtype. Please specify cpu or gpu, e.g."
  echo "./prep.sh -t cpu"
  echo "./prep.sh -t gpu"
  exit
fi

if [ "$testtype" == "cpu" ]; then
  unit="nodes"
elif [ "$testtype" == "gpu" ]; then
  unit="cards"
else
  echo "ERROR: invalid test type."
  exit 1
fi

# Print out reminder to modify modules loaded to user.
if [ -z "$envfile" ]; then
  echo "  \033[33mWARNING:\033[0m Environment set-up file was not specified. The modules loaded in"
  echo "  the job script will be given a generic placeholder"
  echo " "
  echo "      module load ..." 
  echo " "
  echo "  Add the flag --env-file /path/to/env_file to specify file that loads up the"
  echo "  appropriate software environment."
  echo " "
  echo "  An example environment file can be found in tutorial/vasp/1_grir443/env.txt"
  echo " "
fi

for n in $list
do
  if [ "$testtype" == "cpu" ]; then

    # Assume increment in units of CPU nodes.
    sel="select=$n:ncpus=128:mpiprocs=128:ompthreads=1:mem=440gb"

  elif [ "$testtype" == "gpu" ]; then

    if [ "$n" -le 4 ]; then
      sel="select=1:ngpus=$n:mpiprocs=$n:ompthreads=16"
    else # only cover cases with powers of 2 and possible three cards per node.
      sel=`quo 4` 
      if [[ -z "$sel" ]]; then
        sel=`quo 3`
        if [[ -z "$sel" ]]; then
          echo "ERROR: Currently only cover following cases for GPU scaling tests:"
          echo "  1. powers of 2"
          echo "  2. multiples of 3"
          exit 1
        fi
      fi
    fi

  fi

  for r in `seq 1 1 $reps` 
  do
    dir="${n}${unit}_rep${r}"
    mkdir -p $dir
    cp INCAR KPOINTS POTCAR POSCAR $dir

    cat > $dir/vasp.pbs <<!
#!/bin/sh
#PBS -N vasp 
#PBS -P $projID 
#PBS -l $sel
#PBS -l walltime=3:00:00
#PBS -j oe
cd \$PBS_O_WORKDIR
!

    if [ "$testtype" == "cpu" ]; then

      cat >> $dir/vasp.pbs <<!
export OMP_NUM_THREADS=1
!

    elif [ "$testtype" == "gpu" ]; then

      cat >> $dir/vasp.pbs <<!
export OMP_NUM_THREADS=16
unset CUDA_VISIBLE_DEVICES
export MPICH_GPU_SUPPORT_ENABLED=1
!

    fi

    if [ -e "$envfile" ]; then
      cat $envfile >> $dir/vasp.pbs
    else
      cat >> $dir/vasp.pbs <<! 
module load ...
!
    fi

    cat >> $dir/vasp.pbs <<!

np=\`cat \$PBS_NODEFILE | wc -l\`
mpirun -np \$np --cpu-bind depth -d \$OMP_NUM_THREADS vasp_std
!
  done
done