# Python script to generate SLURM scripts

import os
import itertools
import time
import platform
import sys
import itertools
import pickle

# Define your parameters
imaze_dims = [5,10,20]
i_n_robot_modules_list = [1,5,25,50,100,200,300]
i_select_rules = ['min']
i_mazesolver_modes = ['wall_follower','bfs','random']
i_seeds = range(0, 20)

comments = "global_uncord case, fixed implementation "

# Generate all combinations of parameters
args_list = [(imaze_dim, i_n_robot_modules, i_select_rule, i_mazesolver_mode, i_seed)
             for imaze_dim in imaze_dims
             for i_n_robot_modules in i_n_robot_modules_list
             for i_select_rule in i_select_rules
             for i_mazesolver_mode in i_mazesolver_modes
             for i_seed in i_seeds]

# Template for the SLURM script
slurm_template = """#!/bin/bash
#SBATCH --job-name=t22025_newkg
#SBATCH --time=23:50:00
#SBATCH --mem=10G
#SBATCH --output=output.%j.test.out
#SBATCH --error=error.%j.test.err

export SLURM_EXPORT_ENV=ALL
module load Anaconda3/2022.05
source activate crowd

srun python ./../config_trial.py --maze_dim {0} --num_robots {1} --select_rule {2} --mazesolver_mode {3} --seed {4} --output v20250129results
"""


# Load the parameters that have already been submitted
try:
    with open('list_submitted_parameters.pkl', 'rb') as f:
        contents = pickle.load(f)

    # Check if contents is a tuple with two items
    if isinstance(contents, tuple) and len(contents) == 2:
        list_submitted_parameters, directory = contents
    else:
        # If contents is not a tuple with two items, assume it's just list_submitted_parameters
        list_submitted_parameters = contents
        # Generate a new directory
        current_seconds = time.time()
        time_struct = time.localtime(current_seconds)
        directory = '/mnt/parscratch/users/cop21jaa/%d-%.2d-%.2d_%.2d-%.2d' % (time_struct.tm_year, time_struct.tm_mon, time_struct.tm_mday,
                                                            time_struct.tm_hour, time_struct.tm_min)
        #directory = './batchresults/%d-%.2d-%.2d_%.2d-%.2d' % (time_struct.tm_year, time_struct.tm_mon, time_struct.tm_mday,
        #                                                    time_struct.tm_hour, time_struct.tm_min)
except FileNotFoundError:
    # If the file doesn't exist, initialize an empty list of submitted parameters
    list_submitted_parameters = []

    # Generate a new directory
    current_seconds = time.time()
    time_struct = time.localtime(current_seconds)
    directory = '/mnt/parscratch/users/cop21jaa/%d-%.2d-%.2d_%.2d-%.2d' % (time_struct.tm_year, time_struct.tm_mon, time_struct.tm_mday,
                                                    time_struct.tm_hour, time_struct.tm_min)
    # directory = './batchresults/%d-%.2d-%.2d_%.2d-%.2d' % (time_struct.tm_year, time_struct.tm_mon, time_struct.tm_mday,
    #                                                         time_struct.tm_hour, time_struct.tm_min)

    # Create the directory
    os.makedirs(directory, exist_ok=True)

    # Save the empty list of submitted parameters and the directory
    with open('list_submitted_parameters.pkl', 'wb') as f:
        pickle.dump((list_submitted_parameters, directory), f)

    # Create a log file in the directory
    with open(os.path.join(directory, 'log.txt'), 'w') as log_file:
        # Write the parameters to the log file
        log_file.write(f'Comments: {comments}\n')
        log_file.write(f'Seeds: {i_seeds}\n')
        log_file.write(f'Number of robots: {i_n_robot_modules_list}\n')
        log_file.write(f'Maze dimensions: {imaze_dims}\n')
        log_file.write(f'Select rules: {i_select_rules}\n')
        log_file.write(f'Maze solver modes: {i_mazesolver_modes}\n')


        # Log Python version
        log_file.write(f'Python version: {sys.version}\n')

        # Log system specs
        log_file.write(f'System: {platform.system()}\n')
        log_file.write(f'Release: {platform.release()}\n')
        log_file.write(f'Machine: {platform.machine()}\n')
        log_file.write(f'Processor: {platform.processor()}\n')

# Generate a SLURM script for each set of parameters
for i, params in enumerate(args_list):
    # If these parameters have already been submitted, skip them
    if params in list_submitted_parameters:
        continue

    slurm_script = slurm_template.format(*params, directory)
    slurm_file = f'trial_{i}.slurm'
    with open(slurm_file, 'w') as f:
        f.write(slurm_script)

    # Submit the job to SLURM
    os.system(f'sbatch {slurm_file}')

    # Delete the .slurm file
    os.remove(slurm_file)

    # Add these parameters to the list of submitted parameters
    list_submitted_parameters.append(params)

    # Save the submitted parameters
    with open('list_submitted_parameters.pkl', 'wb') as f:
        pickle.dump((list_submitted_parameters, directory), f)
  
    # Calculate the number of jobs in the queue
    jobs_in_queue = int(os.popen('squeue -u $USER | tail -n +2 | wc -l').read())

    if jobs_in_queue > 990: # If we've submitted 990 jobs, wait until they finish before submitting more
        while jobs_in_queue > 800:
            jobs_in_queue = int(os.popen('squeue -u $USER | tail -n +2 | wc -l').read())
            print('Waiting for jobs to finish..., still', jobs_in_queue, 'jobs running, the number of jobs left to submit are', len(args_list) - i)
            time.sleep(60)
        print('Jobs finished, submitting more jobs')

    print(f'Submitted job {i + 1} of {len(args_list)}')
print('All jobs submitted')