#!/bin/bash

# Define the simulation parameters

# Loop through input files
for input_file in rqm25_M25_theta10.2d rqm25_M25_theta45.2d
do
    echo -e "\e[1mStarting simulation with $input_file\e[0m"
    
    # Run the simulation with input file
    ~/shock_reformation/simulation_run.sh -f ~/shock_reformation/input_decks/${input_file} -n 16 -d 2
    
    # Check if simulation completed successfully
    if [ $? -eq 0 ]; then
        echo "Simulation with $input_file completed successfully"
    else
        echo "Error: Simulation with $input_file failed"
        exit 1
    fi
    
    # Optional: add a small delay between simulations
    sleep 1
done

echo "All simulations completed"