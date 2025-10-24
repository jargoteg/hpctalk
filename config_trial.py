from configuration import Configuration
import argparse
import os
import sys
import pandas as pd

# Create the parser
parser = argparse.ArgumentParser(description="Run a trial with specified parameters.")

# Add the arguments
parser.add_argument("--maze_dim", type=int, required=True, help="The dimension of the maze.")
parser.add_argument("--num_robots", type=int, required=True, help="The number of robots for the trial.")
parser.add_argument("--select_rule", type=str, required=True, help="The selection rule for the trial.")
parser.add_argument("--mazesolver_mode", type=str, required=True, help="The maze solver mode for the trial.")
parser.add_argument("--seed", type=int, required=True, help="The seed for the trial.")
parser.add_argument("--output", type=str, help="The directory to save the results to.")
# Parse the arguments
args = parser.parse_args()

# Now you can access the arguments as follows:
maze_dim = args.maze_dim
num_robots = args.num_robots
select_rule = args.select_rule
mazesolver_mode = args.mazesolver_mode
seed = args.seed
output = args.output

#print python version

print(sys.version)

os.makedirs(output, exist_ok=True)

import sys
class SuppressPrint:
    
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

def generate_filename(args, output_dir):
    imaze_dim, i_n_robot_modules, i_select_rule, i_mazesolver_mode, i_seed = args
    # Change the extension to .pkl for pickle format
    return os.path.join(output_dir, f"results_{imaze_dim}_{i_n_robot_modules}_{i_select_rule}_{i_mazesolver_mode}_{i_seed}.pkl")

def save_results(df, filename):
    # Save the DataFrame as a pickle file
    df.to_pickle(filename)

def load_results(filename):
    # Load the DataFrame from a pickle file
    return pd.read_pickle(filename)


def calculate_displacement(args):
    try:
        with SuppressPrint():
            imaze_dim, i_n_robot_modules, i_select_rule, i_mazesolver_mode, i_seed = args
            configuration = Configuration(imaze_dim, imaze_dim, n_robot_modules=i_n_robot_modules,seed=i_seed, select_rule=i_select_rule, mazesolver_mode=i_mazesolver_mode, com_mode='swarm')
            configuration.solve_configuration()

            robot_displacements, avg_disp_per_robot,min_disp,max_disp = configuration.avg_displacement_per_robot()

            # Normalize the average displacement using the minimum displacement
            normalized_avg_disp = avg_disp_per_robot / min_disp if min_disp > 0 else avg_disp_per_robot

            time_frst,totaltime = configuration.get_frst_and_total_time()

            robot_times,avg_time_per_robot = configuration.avg_time_per_robot()

            connected = configuration.connected
            broke_connection = configuration.connection_broke
            dead_end_length_sum = configuration.get_dead_end_lengths()

            max_dead_end_length = max(configuration.dead_ends.values()) if len(configuration.dead_ends) > 0 else 0

            min_dead_end_length = min(configuration.dead_ends.values()) if len(configuration.dead_ends) > 0 else 0

            #delete the configuration
            del configuration

            return {
                'maze_dim': imaze_dim,
                'n_robots': i_n_robot_modules,
                'seed': i_seed,
                'select_rule': i_select_rule,
                'mazesolver_mode': i_mazesolver_mode,
                'all_displacements': robot_displacements,
                'avg_disp': avg_disp_per_robot,
                'time_first': time_frst,
                'total_time': totaltime,
                'all_times': robot_times,
                'avg_time_per_robot': avg_time_per_robot,
                'min_disp': min_disp,
                'max_disp': max_disp,
                'dead_end_length_sum': dead_end_length_sum,
                'max_dead_end_length': max_dead_end_length,
                'min_dead_end_length': min_dead_end_length,
                'connected': connected,
                'broke_connection': broke_connection
            }
        
    except Exception as e:
        # Print the error and relevant information
        print(f"Error: {e}")
        print(f"Seed number: {i_seed}")
        print(f"Number of robots: {i_n_robot_modules}")
        print(f"Maze dimensions: {imaze_dim}")
        print(f"Maze solver mode: {i_mazesolver_mode}")
        print(f"Select rule: {i_select_rule}")
        print(f"Error occurred at line: {e.__traceback__.tb_lineno}")

        return None

# Ensure the results folder exists

args = (maze_dim, num_robots, select_rule, mazesolver_mode, seed)
filename = generate_filename(args, output)
run_simulation = False
if os.path.exists(filename):
    existing_df = load_results(filename)
    # Convert each row to a tuple for comparison
    existing_configs = set(existing_df.apply(lambda row: (row['maze_dim'], row['n_robots'], row['select_rule'], row['mazesolver_mode'], row['seed']), axis=1))
    # Convert args to a tuple for comparison
    args = (args[0], args[1], args[2], args[3], args[4])
    if args not in existing_configs:
        # Calculate the displacement
        result = calculate_displacement(args)
        if result is not None:
            run_simulation = True
else:
    run_simulation  = True

if run_simulation:
    # Create a configuration object
    result = calculate_displacement(args)
    filename = generate_filename((result['maze_dim'], result['n_robots'], result['select_rule'], result['mazesolver_mode'], result['seed']), output)
    df = pd.DataFrame([result])
    save_results(df, filename)