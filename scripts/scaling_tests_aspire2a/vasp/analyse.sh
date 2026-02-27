#!/bin/bash

## Documentation
# This script parses the output files after all the calculations generated from
# the prep scripts are completed. It shows the strong scaling by calculating the
# parallel efficiency, using the smallest number of compute resource provided as the 
# baseline.
#
# A good rule-of-thumb is to use the amount of compute resource that gives ~80%
# parallel efficiency, using 1 CPU node or 1 GPU card as the baseline. This allows
# for a good compromise between optimal time-to-solution and calculation cost.
#
# Usage:
# chmod analyse.sh
# ./analyse.sh -t cpu # for CPU jobs
# ./analyse.sh -t gpu # for GPU jobs
#
# Sample output:
# CPU nodes    | LOOP+ avg(s) | stdev        | Eff(%)     | Elap avg(s)  | stdev        | Eff(%)    
# -------------------------------------------------------------------------------------------------
# 1            | 151.1        | 20.5         | 100.0      | 268.7        | 88.0         | 100.0     
# 2            | 75.1         | 6.4          | 100.6      | 196.0        | 140.8        | 68.5      
# 4            | 72.0         | 24.7         | 52.5       | 268.8        | 45.7         | 25.0
##

## Default values
reps=3
##

Help()
{  
   # Display Help
   echo "Syntax: ./analyse.sh -l list_of_nodes -r reps -t testtype [-h]"
   echo "options:"
   echo "h     Print this Help."
   echo "l     List of CPU nodes/GPU cards (e.g. "1 2 4 8 16")"
   echo "r     Number of repeated experiments (default: 3)."
   echo "t     test type (cpu / gpu)."
   echo
}

while getopts "hl:r:t:" option; do
   case $option in
      h) # display Help
         Help
         exit;;
      l)
         list=$OPTARG;;   
      r)
         reps=$OPTARG;;
      t) # input name
         testtype=$OPTARG;;
      \?) # Invalid option
         echo "Error: Invalid option"
         exit;;
   esac
done

if [ -z "$list" ]; then
  echo "Error: Missing list of compute resources."
  echo "       Specify e.g. -l "1 2 4 8 16"."
  exit
fi

if [ -z "$testtype" ]; then
  echo "Error: Missing testtype. Please specify cpu or gpu, e.g."
  echo "./analyse.sh -t cpu"
  echo "./analyse.sh -t gpu"
  exit
fi

if [ "$testtype" == "cpu" ]; then
  printf "%-12s | %-12s | %-12s | %-10s | %-12s | %-12s | %-10s\n" "CPU nodes" "LOOP+ avg(s)" "stdev" "Eff(%)" "Elap avg(s)" "stdev" "Eff(%)"
  unit="nodes"
elif [ "$testtype" == "gpu" ]; then
  printf "%-12s | %-12s | %-12s | %-10s | %-12s | %-12s | %-10s\n" "A100 cards" "LOOP+ avg(s)" "stdev" "Eff(%)" "Elap avg(s)" "stdev" "Eff(%)"
  unit="cards"
else
  echo "ERROR: invalid test type."
  exit 1
fi

printf "%s\n" "-------------------------------------------------------------------------------------------------"

temp_data=$(mktemp)

for n in $list; do
  for r in `seq 1 1 $reps`; do
    f="${n}${unit}_rep${r}/OUTCAR"

    loop_time=$(grep "LOOP+" "$f" | tail -1 | awk -F "real time" '{print $2}' | awk '{print $1}')
    elapsed_time=$(grep "Elapsed time" "$f" | awk '{print $4}')

    if [ ! -z "$loop_time" ]; then
        echo "$n $loop_time $elapsed_time" >> $temp_data
    fi
  done
done

# Sort by number of CPU nodes/GPU cards (column 1), then awk  
sort -n -k1 $temp_data | awk '
    BEGIN {
        # Define ANSI Colors
        GREEN = "\033[32m"
        YELLOW = "\033[33m" 
        RESET = "\033[0m"

        # Format for output lines
        fmt = "%-12d | %-12.1f | %-12.1f | %-10.1f | %-12.1f | %-12.1f | %-10.1f\n"
    }
    {
        nodes = $1
        loop_t = $2
        elap_t = $3
        
        count[nodes]++
        sum_loop_t[nodes] += loop_t
        sum_sq_loop_t[nodes] += (loop_t * loop_t)
        sum_elap_t[nodes] += elap_t
        sum_sq_elap_t[nodes] += (elap_t * elap_t)
        
        # Keep track of unique node counts in order
        if (!seen[nodes]++) {
            node_list[idx++] = nodes
        }
    } END {
        # First, calculate stats for the Baseline (smallest node count)
        base_nodes = node_list[0]
        base_n = count[base_nodes]
        base_avg_loop = sum_loop_t[base_nodes] / base_n
        base_avg_elap = sum_elap_t[base_nodes] / base_n
        
        for (i = 0; i < idx; i++) {
            n = node_list[i]
            N = count[n] # Number of runs for this node count
            
            avg_loop = sum_loop_t[n] / N
            avg_elap = sum_elap_t[n] / N
            
            if (N > 1) {
                var_loop = (sum_sq_loop_t[n] - (sum_loop_t[n]^2 / N)) / (N - 1)
                std_dev_loop = sqrt(var_loop)
                var_elap = (sum_sq_elap_t[n] - (sum_elap_t[n]^2 / N)) / (N - 1)
                std_dev_elap = sqrt(var_elap)
            } else {
                std_dev_loop = 0.0
                std_dev_elap = 0.0
            }
            
            if (n == base_nodes) {
                speedup_loop = 1.0
                speedup_elap = 1.0
                eff_loop = 100.0
                eff_elap = 100.0
            } else {
                speedup_loop = base_avg_loop / avg_loop
                eff_loop = (base_avg_loop * base_nodes) / (avg_loop * n) * 100
                speedup_elap = base_avg_elap / avg_elap
                eff_elap = (base_avg_elap * base_nodes) / (avg_elap * n) * 100
            }

            if (eff_loop > 80.0) {
                color = GREEN
            } else {
                color = YELLOW
            }
            
            printf "%s", color
            printf fmt, n, avg_loop, std_dev_loop, eff_loop, avg_elap, std_dev_elap, eff_elap
            printf "%s", RESET
      }
    }
'

rm $temp_data