from module import Robot_Module
from module import Wall_Module
import matplotlib.pyplot as P
import multiprocessing as mp
import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib.colors import ListedColormap as lcm
from matplotlib.widgets import Button, Slider
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib import colormaps
import copy
import time
import os
#from skimage import morphology
from mazerandom import Maze
from tqdm import tqdm
import matplotlib.animation as animation
import matplotlib.patheffects as path_effects
from functools import wraps
from collections import defaultdict
from matplotlib import cm
from matplotlib.colors import Normalize

# Set parameters for all plots
#P.style.use('seaborn-pastel')
# P.rcParams.update({
#     'xtick.bottom': False,
#     'xtick.labelbottom': False,
#     'xtick.top': False,
#     'xtick.labeltop': False,
#     'ytick.left': False,
#     'ytick.labelleft': False,
#     'ytick.right': False,
#     'ytick.labelright': False})
cmap = lcm(['white', *[sns.cubehelix_palette(8)[x] + [1, ] for x in [5, 3, 0]]])
cmap = lcm(['white','#A3A3A3', '#B2DF8A', 'purple', '#33A02C', '#33A02C','orange', 'blue'])
start_color = '#7f7fff' # Light blue
goal_color = '#FFD27F' # Light red
#sns.cubehelix_palette(8)[3] + [1, ] purple
manhattan_neighbourhood = ['south', 'west', 'north', 'east']
manhattan_coord_modifiers = [(0, -1), (-1, 0), (0, 1), (1, 0)]
moore_neighbourhood = ['south', 'south-west', 'west', 'north-west', 'north', 'north-east', 'east', 'south-east']

timeout = 10000
debug = False

def timeit(func):
    @wraps(func)
    def timeit_wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        total_time = end_time - start_time
        if debug: print(f'Function {func.__name__}{args} {kwargs} Took {total_time*1000:.4f} ms')
        return result
    return timeit_wrapper


class Configuration(object): # Obstacle map
    """Create a configuration of modules, of specified width and height"""

    def __init__(self, __width, __height, n_robot_modules=1, gaps=None, seed=1, select_rule='min', mazesolver_mode='wall_follower', com_mode='swarmng'):
        self.__width = __width
        self.__height = __height
        self.modules = []
        self.robotmodules = []
        self.wallmodules = []
        self.temp_robotmodules = []
        self.__goal_coords = []
        self.__module_removal_order = []
        self.__reconfiguration_sequence = [] # List used to save every step of the reconfiguration
        self.__n_robot_modules = n_robot_modules
        self.__select_rule = select_rule
        self.__mazesolver_mode = mazesolver_mode
        self.__com_mode = com_mode
        wall_module_coords = []
        robot_module_coords = []
        self.sync_frames = 1#self.get_n_robot_modules()
        self.deadcounter = 0
        self.connected = 0
        self.connection_broke = False
        self.dead_ends = {}

        # If gaps are specified, remove them from the wall module list
        if gaps != None:
            for i_gap in gaps:
                wall_module_coords.remove((i_gap[0], i_gap[1]))

        else: # Randomly create maze
            print("Creating Maze object...")
            self._mazeobj = Maze(self.__width, self.__height, n_robots=self.get_n_robot_modules(),seed=seed)
            #self._mazeobj.printMaze()
            # Initialise with all module coordinates as wall and none gap or robot
            #self._mazeobj.figure_maze()
            self._mazeobj.save_maze_in_dict()
            self.path_space = {}
            for x in range(0, self._mazeobj.get_final_width()):
                for z in range(0, self.__height):
                    if self._mazeobj._maze[z][x] == 'w': # If wall, add to wall_module_coords
                        wall_module_coords.append((x, z))
                    elif self._mazeobj._maze[z][x] == 'r': # If robot, add to robot_module_coords
                        robot_module_coords.append((x, z))
                    elif self._mazeobj._maze[z][x] == 'g': # If goal, set as goal coords
                        self.set_goal_coords((x, z))
                    elif self._mazeobj._maze[z][x] == 'e': # If entrance, set as entrance coords
                        self.entrance = (x, z)
                        print (f"xEntrance: {self.entrance}")

                    if self._mazeobj._maze[z][x] != 'w':
                        # Add an entry to path_space for each coordinate that is not a wall
                        self.path_space[(x, z)] = {
                            'north': 0 if z < self.__height - 1 and self._mazeobj._maze[z + 1][x] != 'w' else None,
                            'east': 0 if x < self._mazeobj.get_final_width() - 1 and self._mazeobj._maze[z][x + 1] != 'w' else None,
                            'south': 0 if z > 0  and self._mazeobj._maze[z - 1][x] != 'w' else None,
                            'west': 0 if x > 0 and self._mazeobj._maze[z][x - 1] != 'w' else None
                        }

            #self.entrance = (3+self.get_n_robot_modules(),3)#(self.get_n_robot_modules()+1, 1)
            if robot_module_coords == []:
                for _ in range(n_robot_modules):
                    robot_module_coords.append((self.entrance[0], self.entrance[1]))


        # Create list of modules with properties given by user/determined randomly
        for i_robot_modules in robot_module_coords:
            self.modules.append(Robot_Module(
                coords=i_robot_modules,
                com_mode=self.get_com_mode(),
                select_rule=self.get_select_rule(),
                mazesolver_mode=self.get_mazesolver_mode(),
                entrance=self.entrance,
                goal = self.get_goal_coords(),
                central_map = self._mazeobj.maze_dict
            ))
        for i_wall_modules in wall_module_coords:
            self.modules.append(Wall_Module(i_wall_modules))
            
        # Initialize robot modules array
        for i_module in self.modules:
            if i_module.get_type() == 1:
                self.robotmodules.append(i_module)

        # Initialize wall modules array
        for i_module in self.modules:
            if i_module.get_type() == 0:
                self.wallmodules.append(i_module)

        for i_module in self.robotmodules: # Move all robots to the entrance
            i_module.initialize_entrance_robots(self)

        # Initialize platoon of robots
        # ids = [x.get_identifier() for x in (self.robotmodules)]
        # for enum,i_module in enumerate(self.robotmodules): # Sense and plan actions for each module #TODO:comment out
        #     if enum == 0:
        #         print(f"Robot {i_module.get_identifier()} has the token")
        #         i_module._color = 'green'
        #         i_module._leader_id = None
        #         i_module.set_token(i_module.get_identifier())
        #     else:
        #         i_module._leader_id = None
            # elif enum == len(self.robotmodules)-1:
            #     i_module._color = 'yellow'
            #     i_module._leader_id = ids[enum-1]
            #     i_module._follower_id = None
            #     i_module.set_token(False)
            # else:
            #     i_module._color = 'yellow'
            #     i_module._leader_id = ids[enum-1]
            #     i_module._follower_id = ids[enum+1]
            #     i_module.set_token(False)
                
            #i_module.initiliaze_platoon(self)
        

        #Select as entrance position one to the right of robot green
        # for i_module in self.robotmodules:
        #     if i_module.get_type() == 1 and i_module.get_color() == 'green':
        #         self.entrance = (i_module.get_coordinates()[0]+1, i_module.get_coordinates()[1])
        #         print(f"Entrancexx: {self.entrance}")
        #         break
        print(f"Entrance: {self.entrance}")

    
    def partial_deepcopy(self):
        self.temp_robotmodules = copy.deepcopy(self.robotmodules)
        return 
    
    def get_n_robot_modules(self):
        return self.__n_robot_modules
      
    def get_intersection_path_marks(self, coordinate):
        # get from the path_space dictionary the value for the given coordinate
        return self.path_space[coordinate]

    def update_intersection_path_marks(self, coordinate, last_direction_index, next_direction_index):
        # set a mark in the path_space dictionary for the given coordinate in the oposite direction of the last direction and the next direction
        direction_order = ['south', 'west', 'north', 'east']
        opposite_direction_index = (last_direction_index + 2) % 4
        opposite_direction = direction_order[opposite_direction_index]
        self.path_space[coordinate][opposite_direction] += 1
        next_direction = direction_order[next_direction_index]
        self.path_space[coordinate][next_direction] += 1

        print (f"Updated path space for {coordinate}: came from {opposite_direction}, going to {next_direction}")
        print (self.path_space[coordinate])
 
    def get_valid_directions(self, coordinate):
        # Define the four cardinal directions
        directions = {'north': (0, 1), 'east': (1, 0), 'south': (0, -1), 'west': (-1, 0)}

        # Initialize the count of valid directions
        valid_directions = 0

        # For each direction, check if the corresponding coordinate is in path_space
        for delta_x, delta_y in directions.values():
            new_coordinate = (coordinate[0] + delta_x, coordinate[1] + delta_y)
            if new_coordinate in self.path_space:
                valid_directions += 1

        return valid_directions
 
    def get_select_rule(self):
        return self.__select_rule
    def get_mazesolver_mode(self):
        return self.__mazesolver_mode
    def get_com_mode(self):
        return self.__com_mode
    
    def module_at_coord(self, coordinates):
        for module in self.robotmodules:
            if module.get_coordinates() == coordinates: 
                return module
        
        for module in self.wallmodules:
            if module.get_coordinates() == coordinates: # Only check for wall and robot modules (not at goal)
                return module
        return None
    
    def com_blocker_module_at_coord(self, coordinates): # Check for robot modules (not at goal)
        for module in self.robotmodules:
            if module.get_coordinates() == coordinates and module.get_coordinates() != self.get_goal_coords(): #module.get_coordinates() != self.entrance
                return module
        
        for module in self.wallmodules:
            if module.get_coordinates() == coordinates: # Only check for wall modules
                return module
        return None
    
    def wall_module_at_coord(self, coordinates):
        for module in self.wallmodules:
            if module.get_coordinates() == coordinates: # Only check for wall and robot modules (not at goal)
                return module
            
        for module in self.temp_robotmodules:
            if module.get_coordinates() == coordinates and module.get_color() == 'red':# only check for red robots
                return module
        return None
           
    def module_with_identifier(self, module_id):
        for module in self.robotmodules:
            if module.get_identifier() == module_id:
                return module
        return None
    
    def module_with_leader_identifier(self, leader_id):
        for module in self.temp_robotmodules:
            if module.get_leader_id() == leader_id:
                return module
        return None
    
    def module_with_follower_identifier(self, follower_id):
        for module in self.temp_robotmodules:
            if module.get_follower_id() == follower_id:
                return module
        return None
    
    def set_goal_coords(self, goal_coords):
        if self.__goal_coords == []:
            self.__goal_coords = goal_coords
        else:
            self.__goal_coords.extend(goal_coords)

    def get_goal_coords(self):
        return self.__goal_coords
    

    def check_connection(self):
        for i_module in self.robotmodules:
            #find the head (L =nil)
            if i_module._leader_id == None:
                head = i_module
                break
        
        set_of_agents = set() #set all agents
        #set all agents
        for i_module in self.robotmodules:
            set_of_agents.add(i_module.get_identifier())

        #check if all agents are connected
        connected_agents = set()
        connected_agents.add(head.get_identifier())
        self.check_connection_recursive(head, connected_agents)
        if connected_agents == set_of_agents:
            self.connected += 1
        else:
            #self.connected = 0
            self.connection_broke = True
            print(f"Connection broke at time {self.current_time}")
            print(f"Connected agents {connected_agents}")
            print(f"Set of agents {set_of_agents}")
            print(f"Head {head.get_identifier()}")

    def check_connection_recursive(self, head, connected_agents):
        for i_module in self.robotmodules:
            if i_module.get_identifier() == head.get_identifier():
                continue
            if i_module.get_leader_id() == head.get_identifier() and head.get_identifier() in i_module.communication_data:

                connected_agents.add(i_module.get_identifier())
                self.check_connection_recursive(i_module, connected_agents)


        

    def solve_configuration(self):
        if self.get_mazesolver_mode() == 'global_uncord':
            self.timeout_adjuster = len(self.robotmodules)
        else:
            self.timeout_adjuster = 1
        pbar = tqdm(total=timeout*self.timeout_adjuster, position=1)

        # Save current configuration to __reconfiguration_sequence
        module_matrix, colori_matrix, follower_matrix = self.configuration_to_matrix()
        self.__reconfiguration_sequence.append((module_matrix, colori_matrix, follower_matrix,len(self.robotmodules),0))
        # While loop to check if all robots have reached the goal
        all_robots_at_goal = False
        self.current_time = 0
        for i_module in self.robotmodules:
            self.update_sensor_info(i_module)

        if self.get_mazesolver_mode() != 'global_uncord':
            for i_module in self.robotmodules:
                i_module._leader_id = None
                candidates = list(i_module.communication_data.keys())
                candidates.append(i_module.get_identifier())
                selected_head = i_module.select_condition(candidates)
                if selected_head == i_module.get_identifier():
                    i_module._leader_id = None
                    i_module.set_token(i_module.get_identifier())
                else:
                    i_module._leader_id = selected_head

        for i_module in self.robotmodules:
            self.update_sensor_info(i_module)

            #print(f"Robot module {i_module.get_identifier()} has leader {i_module.get_leader_id()}")


        while not all_robots_at_goal and self.current_time < timeout*self.timeout_adjuster and not self.check_collision():
            print("--------------------")
            print(f"Time: {self.current_time}")
            all_robots_at_goal = all([x.at_goal for x in self.robotmodules])
            #all_robots_at_goal = True
            robots_at_start_counter = 0
            robots_at_goal_counter = 0
            for i_module in self.robotmodules:

                ####Env variables
                #all_robots_at_goal = False
                if i_module.at_goal and i_module.deactivation_time == None:
                    i_module.deactivation_time = self.current_time

                if i_module.get_coordinates() != self.entrance and i_module.activation_time == None:
                    i_module.activation_time = self.current_time
                ################
                #Coordination Step
                i_module.set_old_coordinates()
                if i_module.get_coordinates() != self.get_goal_coords() or self.get_mazesolver_mode() == 'global_uncord':
                    if self.get_mazesolver_mode() == 'astar':
                        i_module._leader_id = None
                        i_module._color = 'green'
                        i_module.astar_move()
                    elif self.get_mazesolver_mode() == 'uncord':
                        i_module._leader_id = None
                        i_module._color = 'green'
                        i_module.uncoordinated_move()
                    elif self.get_mazesolver_mode() == 'global_uncord':
                        #print(f"Robot module {i_module.get_identifier()} has leader {i_module.get_leader_id()}")
                        if i_module.get_coordinates() != self.get_goal_coords():
                            i_module._leader_id = None
                            i_module._color = 'green'
                            self.update_sensor_info(i_module)
                            i_module.global_uncoordinated_move()
                            innerrobots_at_start_counter = 0
                            innerrobots_at_goal_counter = 0
                            for mmodule in self.robotmodules:
                                if mmodule.get_coordinates() == self.entrance:
                                    innerrobots_at_start_counter += 1
                                if mmodule.get_coordinates() == self.get_goal_coords():
                                    innerrobots_at_goal_counter += 1
                        module_matrix, colori_matrix, follower_matrix = self.configuration_to_matrix() #TODO: checking if this is correct
                        self.__reconfiguration_sequence.append((module_matrix, colori_matrix, follower_matrix,innerrobots_at_start_counter, innerrobots_at_goal_counter))
                        self.current_time = self.current_time + 1
                        #pbar.update(1)
                    else: #our method
                        i_module.new_head = i_module._leader_id
                        i_module.followers_decide()
                        i_module.move() # Move robot

                if i_module.get_coordinates() == self.entrance:
                    robots_at_start_counter += 1
                if i_module.get_coordinates() == self.get_goal_coords():
                    robots_at_goal_counter += 1
            
            #Communication Step
            for i_module in self.robotmodules:
                self.update_sensor_info(i_module)

            #Heal leadership graph
            for i_module in self.robotmodules:
                if i_module._leader_id != None and i_module._leader_id not in i_module.communication_data:
                    print(f"HEAL!Robot module {i_module.get_identifier()} has lost leader {i_module._leader_id}")
                    agents  = []
                    for id, attributes in i_module.communication_data.items():
                        if attributes["direction"] == i_module.leader_direction:
                            agents.append(id)
                    i_module._leader_id = i_module.select_condition(agents)
                    print(f"*HEALED!Robot module {i_module.get_identifier()} has new leader {i_module._leader_id}")


            for i_module in self.robotmodules:
                if i_module._leader_id == None and i_module.new_head != i_module._leader_id:
                    print(f"Robot module {i_module.get_identifier()} has no leader, new_head {i_module.new_head}")
                    i_module._leader_id = i_module.new_head
                    i_module.set_token(i_module._leader_id)
                    print(f"Robot module {i_module.get_identifier()} sending token to leader {i_module._leader_id}")
                    i_module._color = 'yellow'
                elif i_module.received_token() != False:
                    senders_id = i_module.received_token()
                    i_module.set_token(i_module.get_identifier()) 
                    i_module._leader_id = None
                    senders_last_direction = i_module.communication_data[senders_id]["last_direction"] #TODO maybe move this 2 lines to get solver vars
                    i_module.set_last_direction(senders_last_direction)
                    i_module.get_solver_variables(senders_id)
                    i_module._color = 'green'

                    print(f"Robot module {i_module.get_identifier()} has received token, follower {i_module._follower_id} and leader {i_module._leader_id}")

            self.check_connection()
            print(f"Connected: {self.connected}")
            print(f"Connection broke: {self.connection_broke}")

            if self.get_mazesolver_mode() != 'global_uncord':
                module_matrix, colori_matrix, follower_matrix = self.configuration_to_matrix() #TODO: checking if this is correct
                self.__reconfiguration_sequence.append((module_matrix, colori_matrix, follower_matrix, robots_at_start_counter, robots_at_goal_counter))
                #unication Step
                # for i_module in self.robotmodules:
                #     self.update_sensor_info(i_module)

                self.current_time = self.current_time + 1
            pbar.update(1)
        all_robot_coordinates = [x.get_coordinates() for x in self.robotmodules]
        all_entrance_flag = [x.left_entrance for x in self.robotmodules]
        all_active_flag = [x.active for x in self.robotmodules]
        print(all_robot_coordinates)
        print(all_entrance_flag)
        print(f"active{all_active_flag}")
        print(f"Connection broke: {self.connection_broke}")
        print(f"Connected: {self.connected} timesteps out of {self.current_time}")
        #print all robots leader follower info
        for i_module in self.robotmodules:
            print(f"Robot {i_module.get_identifier()} coordinates {i_module.get_coordinates()}")
            print(f"Robot {i_module.get_identifier()} has leader {i_module.get_leader_id()} and follower {i_module.get_follower_id()},color {i_module.get_color()}")

        
        pbar.close()

    #@timeit 
    def update_sensor_info(self,i_module):

        i_module.set_coordinates(i_module.get_coordinates())
        # Reset sensed_data
        i_module.sensed_data = {
            "north": {"id": None, "type": None, "color": None, "leader_id": None, "follower_id": None, "at_goal": None},
            "east": {"id": None, "type": None, "color": None, "leader_id": None, "follower_id": None, "at_goal": None},
            "south": {"id": None, "type": None, "color": None, "leader_id": None, "follower_id": None, "at_goal": None},
            "west": {"id": None, "type": None, "color": None, "leader_id": None, "follower_id": None, "at_goal": None}
        }
        # Reset communication data
        i_module.communication_data = {}

        for direction, coords in i_module.neighbour_coordinates.items():
            module = self.module_at_coord(coords)  # Assuming this method returns a module object or None
            entrance = self.entrance
            # if coords == entrance:
            #     i_module.sensed_data[direction] = {
            #         "id": None,
            #         "type": 0,
            #         "color": None,
            #         "leader_id": None,
            #         "follower_id": None,
            #         "at_goal": None
            #     }
            #     continue
            if module:
                # Initialize default values for color and is_leader
                color = None
                follower_id = None
                at_goal = None
                leader_id = None


                # Check if module type is not 0 before accessing certain attributes
                if module.get_type() != 0:# and module.active:
                    color = module.get_color()
                    follower_id = module.get_follower_id()
                    at_goal = module.at_goal
                    leader_id = module.get_leader_id()

                # Update sensed_data with the available information
                i_module.sensed_data[direction] = {
                    "id": module.get_identifier(),
                    "type": module.get_type(),
                    "color": color,
                    "leader_id": leader_id,
                    "follower_id": follower_id,
                    "at_goal": at_goal
                }
        
        self.update_communication_info(i_module)

    @timeit
    def update_communication_info(self, i_module):
        for j_robot in self.robotmodules:
            if j_robot.get_identifier() != i_module.get_identifier():

                distance = i_module.get_manhattan_distance(j_robot.get_coordinates())
                relative_position = i_module.get_relative_position(j_robot.get_coordinates())
                leader_id = j_robot.get_leader_id()
                follower_id = j_robot.get_follower_id()
                at_goal = j_robot.at_goal
                left_entrance = j_robot.left_entrance
                at_start = j_robot.get_coordinates() == self.entrance
                active = j_robot.active
                token = j_robot.get_token()
                packed_state = j_robot.pack_to_others() if self.get_mazesolver_mode() == 'global_uncord' else j_robot.pack_state()
                direction = self.has_uninterrupted_path(i_module, j_robot)
                ready = j_robot.ready

                if direction != "no_com" or self.__mazesolver_mode == 'global_uncord':

                    distance_copy = copy.deepcopy(distance)
                    direction_copy = copy.deepcopy(direction)
                    color_copy = copy.deepcopy(j_robot.get_color())
                    relative_position_copy = copy.deepcopy(relative_position)
                    last_direction_copy = copy.deepcopy(j_robot.get_last_direction())
                    leader_id_copy = copy.deepcopy(leader_id)
                    follower_id_copy = copy.deepcopy(follower_id)
                    at_goal_copy = copy.deepcopy(at_goal)
                    active_copy = copy.deepcopy(active)
                    left_entrance_copy = copy.deepcopy(left_entrance)
                    packed_state_copy = copy.deepcopy(packed_state)
                    token_copy = copy.deepcopy(token)
                    ready_copy = copy.deepcopy(ready)
                    at_start_copy = copy.deepcopy(at_start)

                    i_module.communication_data[j_robot.get_identifier()] = {
                        "distance": distance_copy,
                        "direction": direction_copy,
                        "color": color_copy,
                        "relative_position": relative_position_copy,
                        "last_direction": last_direction_copy,
                        "leader_id": leader_id_copy,
                        "follower_id": follower_id_copy,
                        "at_goal": at_goal_copy,
                        "active": active_copy,
                        "ready": ready_copy,
                        "left_entrance": left_entrance_copy,
                        "at_start": at_start_copy,
                        "packed_state": packed_state_copy,
                        "token": token_copy
                    }

    #@timeit       
    def has_uninterrupted_path(self, i_module, j_robot):
        movement_list = [(0, -1), (-1, 0), (0, 1), (1, 0)]
        direction_order = ['south', 'west', 'north', 'east']
        distance = i_module.get_manhattan_distance(j_robot.get_coordinates())
        relative_position = i_module.get_relative_position(j_robot.get_coordinates())
        #if jrobot at entrance, return no_com if not the lowest id
        # if j_robot.get_coordinates() == self.entrance and j_robot.get_identifier() != min([x.get_identifier() for x in self.robotmodules]):
        #     return "no_com"
        if distance == 0:
            return None
        if distance == 1:
            direction = movement_list.index(relative_position)
            return direction
        elif distance == 2:
            #print(f"Robot module {i_module.get_identifier()} has distance {distance} and relative position {relative_position} to leader")
            if relative_position[0] == 0:
                direction = movement_list.index((0, np.sign(relative_position[1])))
                neighbor_coord = (i_module.get_coordinates()[0], i_module.get_coordinates()[1] + np.sign(relative_position[1]))
                if self.com_blocker_module_at_coord(neighbor_coord) is None:
                    return direction
                else:
                    return "no_com"
            elif relative_position[1] == 0:
                direction = movement_list.index((np.sign(relative_position[0]), 0))
                neighbor_coord = (i_module.get_coordinates()[0] + np.sign(relative_position[0]), i_module.get_coordinates()[1])
                if self.com_blocker_module_at_coord(neighbor_coord) is None:
                    return direction
                else:
                    return "no_com"
            else:
                dir_1 = movement_list.index((0, np.sign(relative_position[1])))
                dir_2 = movement_list.index((np.sign(relative_position[0]), 0))
                #check obstacle module at direction
                if self.com_blocker_module_at_coord(i_module.neighbour_coordinates[direction_order[dir_1]]) == None:
                    return dir_1
                elif self.com_blocker_module_at_coord(i_module.neighbour_coordinates[direction_order[dir_2]]) == None:
                    return dir_2
                else:
                    return "no_com"

        #print(f"Robot module {i_module.get_identifier()} has distance {distance} to agent")
        return "no_com"


    def check_collision(self):

        all_walls = [x.get_coordinates() for x in self.wallmodules]
        all_robot_coordinates = [x.get_coordinates() for x in self.robotmodules]
        all_old_robot_coordinates = [x.get_old_coordinates() for x in self.robotmodules]

        collision = False
        collision_details = []
        # Check that robots are not overlapping walls
        for i_robot in all_robot_coordinates:
            if i_robot in all_walls:
                collision = True
                collision_details.append(f"Env conflict: Robot at {i_robot} collided with a wall.")
            
        # Check that robots are not overlapping each other. Robots can overlap at the start and goal coords
        for i_robot in all_robot_coordinates:
            if all_robot_coordinates.count(i_robot) > 1 and i_robot not in [self.entrance, self.get_goal_coords()]:
                collision = True
                collision_details.append(f"Vertex conflict: Robots collided at {i_robot}.")

        for i_robot in all_robot_coordinates:
            if all_old_robot_coordinates.count(i_robot) > 1 and i_robot not in [self.entrance, self.get_goal_coords()]:
                collision = True
                collision_details.append(f"Following conflict: Robot at {i_robot} moved to the previous position of another robot.")
            
        # Check that robots did not swap positions. Based on old coordinates
        for i, i_robot in enumerate(all_robot_coordinates):
            for j, j_robot in enumerate(all_robot_coordinates):
                if (
                    i != j and 
                    i_robot == all_old_robot_coordinates[j] and 
                    j_robot == all_old_robot_coordinates[i] and 
                    not (i_robot == self.entrance and j_robot == self.entrance) and 
                    not (i_robot == self.get_goal_coords() and j_robot == self.get_goal_coords())
                ):
                    collision = True
                    collision_details.append(f"Swap conflict: Robots at {i_robot} and {j_robot} swapped positions.")

        
        # # Get coordinates of all modules except those of type 1 at goal or entrance
        # all_coordinates = [
        #     x.get_coordinates() for x in self.modules 
        #     if not (x.get_type() == 1 and (x.get_coordinates() == self.get_goal_coords() or x.get_coordinates() == self.entrance))
        # ]
        
        # # Check for collisions
        # collision = len(all_coordinates) != len(set(all_coordinates))
        
        if collision:
            print("Collision detected!")
            for detail in collision_details:
                print(detail)
            all_robot_coordinates = [x.get_coordinates() for x in self.robotmodules]
            all_entrance_flag = [x.left_entrance for x in self.robotmodules]
            print("Robot coordinates:", all_robot_coordinates)
            print("Entrance flags:", all_entrance_flag)
        
        return collision
    
    def get_frst_and_total_time(self):
        # Save in variable time to goal
        time_to_goal = (len(self.__reconfiguration_sequence) - 1)/self.sync_frames
        time_first_robot_at_goal = None
        for i_time_step, i_configuration in enumerate(self.__reconfiguration_sequence):
            module_matrix, orderi_matrix,_,_,_ = i_configuration
            for i_z, row in enumerate(orderi_matrix):
                for i_x, value in enumerate(row):
                    # if module_matrix[i_z, i_x] == 1:
                    #     print(f"Time step {i_time_step}")
                    #     print(f"Robot at {i_x, i_z}")
                    #     print(f"Goal at {self.get_goal_coords()}")
                    if module_matrix[i_z, i_x] == 1 and (i_x-1, i_z) == self.get_goal_coords() and time_first_robot_at_goal == None:
                        time_first_robot_at_goal = i_time_step/self.sync_frames
                        print(f"Time first robot at goal: {time_first_robot_at_goal}")
                        break
        if time_first_robot_at_goal == None:
            time_first_robot_at_goal = -10
        
        return time_first_robot_at_goal, time_to_goal
    
    def avg_time_per_robot(self):
        # Save in variable number of robots at goal
        n_robots = len(self.robotmodules)
        robot_times = []  # List to store the time each robot takes to reach the goal
        for i_module in self.robotmodules:
            i_module_activation_time = i_module.activation_time
            i_module_deactivation_time = i_module.deactivation_time
            i_module_time = i_module_deactivation_time - i_module_activation_time if i_module_deactivation_time != None else None
            robot_times.append(i_module_time)
        
        print(f"Time per robot: {robot_times}")
        print(f"activation time per robot: {[x.activation_time for x in self.robotmodules]}")
        print(f"deactivation time per robot: {[x.deactivation_time for x in self.robotmodules]}")
        
        try:
            avg_time = sum(robot_times) / n_robots if n_robots > 0 else None
        except TypeError as e:
            print(f"TypeError: {e}")
            print(f"Seed number: {self._mazeobj.seed}")
            print(f"Num robots: {n_robots}")
            print(f"Maze dimensions: {self._mazeobj.get_final_width()} x {self.__height}")
        
        #change the None is robot_times to -5
        robot_times = [-5 if x == None else x for x in robot_times]
        avg_time = sum(robot_times) / n_robots if n_robots > 0 else None
        # min_robot_time = min(robot_times)
        # max_robot_time = max(robot_times)
        print(f"Time per robot: {robot_times}")
        print(f"Average time per robot: {avg_time}")
        # print(f"Min time per robot: {min_robot_time}")
        # print(f"Max time per robot: {max_robot_time}")
        return robot_times,avg_time

        
    def avg_displacement_per_robot(self):
        # Save in variable number of robots at goal
        n_robots_at_goal = 0
        robot_displacements = []  # List to store the displacement of each robot

        for i_module in self.robotmodules:
            i_displacement = i_module.distance_traveled
            robot_displacements.append(i_displacement)
            n_robots_at_goal += 1

        avg_displacement = sum(robot_displacements) / n_robots_at_goal if n_robots_at_goal > 0 else None
        min_robot_displacement = min(robot_displacements)
        max_robot_displacement = max(robot_displacements)
        print(f"Displacement per robot: {robot_displacements}")
        print(f"Average displacement per robot: {avg_displacement}")
        print(f"Min displacement per robot: {min_robot_displacement}")
        print(f"Max displacement per robot: {max_robot_displacement}")
        return robot_displacements, avg_displacement, min_robot_displacement, max_robot_displacement


    def configuration_to_matrix(self):
        module_matrix = np.ndarray((self._mazeobj.get_final_width()+2, self.__height+1), dtype=int)
        module_matrix.fill(-1)
        colori_matrix = np.ndarray((self._mazeobj.get_final_width()+2, self.__height+1), dtype=int)
        colori_matrix.fill(-1)
        follower_matrix = np.ndarray((self._mazeobj.get_final_width() + 2, self.__height + 1), dtype=object)
        follower_matrix.fill(None)
        color_to_number = {'red': 4, 'green': 1, 'purple': 2, 'yellow': 3, 'orange': 5, 'blue': 6}
        for i_module in reversed(self.modules):
            coords = i_module.get_coordinates()
            if isinstance(i_module, Robot_Module) and not i_module.active:
                continue
            module_matrix[coords[0]+1, coords[1]] = i_module.get_type()
            if isinstance(i_module, Robot_Module):
                colori_matrix[coords[0]+1, coords[1]] = color_to_number[i_module.get_color()]

        for i_module in self.robotmodules:
            coords = i_module.get_coordinates()
            coords = (coords[0]+1, coords[1])
            # Get follower information
            follower_ids = i_module._follower_id if isinstance(i_module._follower_id, list) else [i_module._follower_id]
            follower_coords_list = []
            for follower_id in follower_ids:
                if follower_id is not None:
                    follower_module = self.module_with_identifier(follower_id)
                    follower_coords = follower_module.get_coordinates()
                    adjusted_follower_coords = (follower_coords[0] + 1, follower_coords[1])
                    follower_coords_list.append(adjusted_follower_coords)

            # Check if there is already an entry in the follower_matrix at the current coordinates
            if follower_matrix[coords[0], coords[1]] is None:
                follower_matrix[coords[0], coords[1]] = follower_coords_list
            else:
                follower_matrix[coords[0], coords[1]].extend(follower_coords_list)
            # # Get leader information
            leader_coords_list = []
            leader_id = i_module._leader_id  # Assuming _leader_id attribute exists
            if leader_id is not None:
                leader_module = self.module_with_identifier(leader_id)
                leader_coords = leader_module.get_coordinates()
                adjusted_leader_coords = (leader_coords[0] + 1, leader_coords[1])
                #if adjusted_leader_coords not in follower_coords_list:
                leader_coords_list.append(adjusted_leader_coords)

            # Check if there is already an entry in the follower_matrix at the leader coordinates
            for adjleader_coords in leader_coords_list:
                if follower_matrix[adjleader_coords[0], adjleader_coords[1]] is None:
                    follower_matrix[adjleader_coords[0], adjleader_coords[1]] = [coords]
                else:
                    follower_matrix[adjleader_coords[0], adjleader_coords[1]].append(coords)
                          

        # Add goal to matrix
        #module_matrix[self.get_goal_coords()[0]+1, self.get_goal_coords()[1]] = 6 #TODO: removed goal from matrix
        return module_matrix.T, colori_matrix.T, follower_matrix.T

    def get_width(self):
        return self.__width

    def get_height(self):
        return self.__height
    
    def dead_end_counter(self):

        if not hasattr(self, 'last_time') or self.current_time != self.last_time:
            # A new dead end has been encountered
            self.deadcounter += 1
            self.dead_ends[self.current_time] = 1  # Start a new dead end with length 1
        else:
            # We're still in the same dead end, increment its length
            # The last_time is used as the key for the current dead end
            self.dead_ends[self.last_time] += 1

        # Update last_time to the current time
        self.last_time = self.current_time

    def get_total_dead_ends(self):
        return self.deadcounter
    
    def get_dead_end_lengths(self):
        # sum the lengths of all dead ends
        return sum(self.dead_ends.values())

    def get_max_dead_end_length(self):
        # return the length of the longest dead end
        return max(self.dead_ends.values())
    
    def get_min_dead_end_length(self):
        # return the length of the shortest dead end
        return min(self.dead_ends.values())
    
    def get_avg_dead_end_length(self):
        # return the average length of dead ends
        return sum(self.dead_ends.values()) / len(self.dead_ends)

    def visualise_current(self, show_labels=True):
        fig, ax = P.subplots(figsize=(5, 5))
        module_matrix, orderi_matrix, _ = self.configuration_to_matrix()
        if show_labels:
            for i_z, row in enumerate(orderi_matrix):
                for i_x, value in enumerate(row):
                    if value != -1 and module_matrix[i_z, i_x] != 6:
                        # edit module_matrix and replace with corresponding orderi_matrix value
                        module_matrix[i_z, i_x] = value
                        # ax.text(i_x+0.5, i_z+0.5, value, va='center', ha='center')
                        print(f"Robot {value} is at {i_x, i_z}")
                        print(module_matrix)
        #replace 1 with 0 in module_matrix
        module_matrix[module_matrix == 1] = -1
        #crop the left column, right columnand bottom row
        #module_matrix = module_matrix[:,self.get_n_robot_modules()+2:] 
        module_matrix = module_matrix[:-1,1:-1]
        ax.pcolor(module_matrix, cmap=cmap, edgecolors='w', linewidths=2, vmin=-1, vmax=6)
        # Add color to the entrance cell
        entrance_x, entrance_y = self.entrance
        import matplotlib.patches as patches
        ax.add_patch(patches.Rectangle((entrance_x, entrance_y), 1, 1, color='blue', alpha=0.5))
        #ax.text(entrance_x + 0.5, entrance_y + 0.5, 's', va='center', ha='center', fontsize = 10)

        # Add color to the goal cell
        goal_x, goal_y = self.get_goal_coords()
        ax.add_patch(patches.Rectangle((goal_x, goal_y), 1, 1, color='orange', alpha=0.5))
        #ax.text(goal_x + 0.5, goal_y + 0.5, 'g', va='center', ha='center', fontsize = 10)
        ax.set_aspect('equal')
        ax.axis('off')  # Remove all axes
        P.tight_layout(pad=0)
        P.show()

    def visualise_sequence(self, show_labels=True):
        current_seconds = time.time()
        time_struct = time.localtime(current_seconds)
        current_time = '%d-%.2d-%.2d_%.2d-%.2d' % (time_struct.tm_year, time_struct.tm_mon, time_struct.tm_mday,
                                                   time_struct.tm_hour, time_struct.tm_min)
        fig, ax = P.subplots()

        module_matrix, orderi_matrix, follower_matrix,rs,rg = self.__reconfiguration_sequence[0]
        if show_labels:
            for i_z, row in enumerate(orderi_matrix):
                for i_x, value in enumerate(row):
                    if value != -1 and module_matrix[i_z, i_x] != 6:
                        # edit module_matrix and replace with corresponding orderi_matrix value
                        module_matrix[i_z, i_x] = value
                        #ax.text(i_x+0.5, i_z+0.5, value, va='center', ha='center')
        # dont show where the robots start from
        module_matrix = module_matrix[:-1,1:-1]   
        ax.pcolor(module_matrix, cmap=cmap, edgecolors='w', linewidths=2, vmin=-1, vmax=6)
        
        entrance_val = module_matrix[self.entrance[1], self.entrance[0]]
        goal_val = module_matrix[self.get_goal_coords()[1], self.get_goal_coords()[0]]

        start_color = self.get_text_color_by_index(entrance_val)
        goal_color = self.get_text_color_by_index(goal_val)
        # Add E at entrance and G at goal
        ax.text(self.entrance[0]+0.5, self.entrance[1]+0.5, rs, va='center', ha='center', 
                fontsize = 10, color=start_color, 
                path_effects=[path_effects.withStroke(linewidth=0, foreground=start_color)])

        # And do the same for the other text:
        ax.text(self.get_goal_coords()[0]+0.5, self.get_goal_coords()[1]+0.5, rg, va='center', ha='center', 
                fontsize = 10, color=goal_color, 
                path_effects=[path_effects.withStroke(linewidth=0, foreground=goal_color)])
        # Draw arrows from followers to leaders
        for i_z, row in enumerate(follower_matrix):
            for i_x, followers in enumerate(row):
                if followers is not None:
                    leader_coords = (i_x, i_z)
                    for follower_coords in followers:
                        if follower_coords:
                            ax.annotate('', xy=(leader_coords[0] + 0.5, leader_coords[1] + 0.5), 
                                xytext=(follower_coords[0] + 0.5, follower_coords[1] + 0.5),
                                arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5))
        
        
        
        ax.set_aspect('equal')
        ax.axis('off')  # Remove all axes
        # Add path_space to the visualization
        # for coord, directions in self.path_space.items():
        #     for direction, value in directions.items():
        #         if value is not None:
        #             if direction == 'north':
        #                 ax.text(1+coord[0]+0.5, coord[1]+0.75, str(value), va='center', ha='center', color='blue')
        #             elif direction == 'east':
        #                 ax.text(1+coord[0]+0.75, coord[1]+0.5, str(value), va='center', ha='center', color='blue')
        #             elif direction == 'south':
        #                 ax.text(1+coord[0]+0.5, coord[1]+0.25, str(value), va='center', ha='center', color='blue')
        #             elif direction == 'west':
        #                 ax.text(1+coord[0]+0.25, coord[1]+0.5, str(value), va='center', ha='center', color='blue')

        ax.set_title(f"Time step: 0.00")
        close_axis = P.axes([0.92, 0.11, 0.06, 0.05])
        close_button = Button(close_axis, 'Close', color='red', hovercolor='0.975')

        def close(event):
            P.close()

        close_button.on_clicked(close)

        save_axis = P.axes([0.92, 0.18, 0.06, 0.05])
        save_button = Button(save_axis, 'Save', color='lightgreen', hovercolor='0.975')

        def save(event):
            P.close()
            self.save_visualisation()

        save_button.on_clicked(save)

        save_current_axis = P.axes([0.92, 0.25, 0.06, 0.05])
        save_current_button = Button(save_current_axis, 'Save\nCurrent', color='lightgreen', hovercolor='0.975')

        def save_current(event):
            #remove title
            ax.set_title('')
            directory = './snapshots/'+current_time
            if not os.path.exists(directory):
                os.makedirs(directory)
            print('Saving frame %d to ' % int(slider_values.val)+directory)
            filename = (directory + '/frame-%.4d.png' % slider_values.val)
            configonly = ax.get_tightbbox(fig.canvas.renderer).transformed(fig.dpi_scale_trans.inverted())
            fig.savefig(filename, dpi=1000, bbox_inches=configonly)

        save_current_button.on_clicked(save_current)

        slider_axis = P.axes([0.34, 0.02, 0.40, 0.05], facecolor='white')
        slider_values = Slider(slider_axis, 'Step', valmin=0, valmax=len(self.__reconfiguration_sequence)-1, valstep=1, valfmt='%d')

        def update(val):
            slider_reading = int(slider_values.val)
            module_matrix, orderi_matrix, follower_matrix,rs,rg = self.__reconfiguration_sequence[slider_reading]
            if show_labels:
                for text in ax.texts:
                    text.set_visible(False)
                for text in ax.texts:
                    text.remove()
                for i_z, row in enumerate(orderi_matrix):
                    for i_x, value in enumerate(row):
                        if value != -1 and module_matrix[i_z, i_x] != 6:
                            # edit module_matrix and replace with corresponding orderi_matrix value
                            module_matrix[i_z, i_x] = value
                            #ax.text(i_x+0.5, i_z+0.5, value, va='center', ha='center')
            
                    # Draw arrows from followers to leaders
            for i_z, row in enumerate(follower_matrix):
                for i_x, followers in enumerate(row):
                    if followers is not None:
                        leader_coords = (i_x, i_z)
                        for follower_coords in followers:
                            if follower_coords:
                                #print(f"Drawing arrow from {follower_coords} to {leader_coords}")
                                ax.annotate('', xy=(leader_coords[0]-1 + 0.5, leader_coords[1] + 0.5), 
                                    xytext=(follower_coords[0]-1 + 0.5, follower_coords[1] + 0.5),
                                    arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5))
            
            module_matrix = module_matrix[:-1,1:-1]
            ax.pcolor(module_matrix, cmap=cmap, edgecolors='w', linewidths=2, vmin=-1, vmax=6)
            
            entrance_val = module_matrix[self.entrance[1], self.entrance[0]]
            goal_val = module_matrix[self.get_goal_coords()[1], self.get_goal_coords()[0]]
            #print(f"Entrance value: {entrance_val}, Goal value: {goal_val}")
            start_color = self.get_text_color_by_index(entrance_val)
            goal_color = self.get_text_color_by_index(goal_val)
            
            # Add this import at the top of your file with the other imports
            # Then change the line with the error to: #fontsize 18 or 10 dpending on 10x10 or 20x20 maze
            ax.text(self.entrance[0]+0.5, self.entrance[1]+0.5, rs, va='center', ha='center', 
                    fontsize = 10, color=start_color, 
                    path_effects=[path_effects.withStroke(linewidth=0, foreground=start_color)])

            # And do the same for the other text:
            ax.text(self.get_goal_coords()[0]+0.5, self.get_goal_coords()[1]+0.5, rg, va='center', ha='center', 
                    fontsize = 10, color=goal_color, 
                    path_effects=[path_effects.withStroke(linewidth=0, foreground=goal_color)])
            #show as a title the current time step
            ax.set_title(f"Time step: {slider_reading/self.sync_frames:.2f}")
            ax.axis('off')
            fig.canvas.draw_idle()

        slider_values.on_changed(update)

        def press(event):
            if event.key == 'right':
                # Calculate the next multiple of sync_frames
                next_multiple_of_sync_frames = ((int(slider_values.val) // self.timeout_adjuster) + 1) * self.timeout_adjuster
                # Ensure the next multiple does not exceed valmax
                if next_multiple_of_sync_frames <= slider_values.valmax:
                    slider_values.set_val(next_multiple_of_sync_frames)
                else:
                    slider_values.set_val(slider_values.valmax)
            elif event.key == 'left':
                # Adjust calculation for previous multiple of sync_frames
                # If val is not exactly a multiple of sync_frames, find the nearest lower multiple of sync_frames
                if slider_values.val % self.timeout_adjuster != 0:
                    previous_multiple_of_sync_frames = (int(slider_values.val) // self.timeout_adjuster) * self.timeout_adjuster
                else:
                    # If val is exactly a multiple of sync_frames, subtract sync_frames
                    previous_multiple_of_sync_frames = int(slider_values.val) - self.timeout_adjuster
                # Ensure the previous multiple does not go below 0
                if previous_multiple_of_sync_frames >= 0:
                    slider_values.set_val(previous_multiple_of_sync_frames)
                else:
                    slider_values.set_val(0)
            elif event.key == 'up':
                # Increment by 1, ensuring it does not exceed valmax
                if slider_values.val < slider_values.valmax:
                    slider_values.set_val(slider_values.val + 1)
            elif event.key == 'down':
                # Decrement by 1, ensuring it does not go below 0
                if slider_values.val > 0:
                    slider_values.set_val(slider_values.val - 1)

        fig.canvas.mpl_connect('key_press_event', press)

        P.show()

    def animate_sequence(self, show_labels=True):
        fig, ax = P.subplots()
        ax.set_position([0, 0, 1, 1])  # left, bottom, width, height

        module_matrix, orderi_matrix = self.__reconfiguration_sequence[0]
        if show_labels:
            for i_z, row in enumerate(orderi_matrix):
                for i_x, value in enumerate(row):
                    if value != -1 and module_matrix[i_z, i_x] != 6:
                        # edit module_matrix and replace with corresponding orderi_matrix value
                        module_matrix[i_z, i_x] = value
                        ax.text(i_x+0.5, i_z+0.5, value, va='center', ha='center')
        # dont show where the robots start from
        module_matrix = module_matrix[:,self.get_n_robot_modules()+2:] 
        ax.pcolor(module_matrix, cmap=cmap, edgecolors='w', linewidths=2, vmin=-1, vmax=6)
        ax.set_aspect('equal')
        ax.axis('off')

        def animate(i):
            module_matrix, orderi_matrix = self.__reconfiguration_sequence[i]
            if show_labels:
                for text in ax.texts:
                    text.set_visible(False)
                for text in ax.texts:
                    text.remove()
                for i_z, row in enumerate(orderi_matrix):
                    for i_x, value in enumerate(row):
                        if value != -1 and module_matrix[i_z, i_x] != 6:
                            # edit module_matrix and replace with corresponding orderi_matrix value
                            module_matrix[i_z, i_x] = value
                            #ax.text(i_x+0.5, i_z+0.5, value, va='center', ha='center')
            # dont show where the robots start from
            #module_matrix = module_matrix[:,self.get_n_robot_modules()+2:]
            module_matrix = module_matrix[:-1,1:-1] 
            ax.pcolor(module_matrix, cmap=cmap, edgecolors='w', linewidths=2, vmin=-1, vmax=6)

        anim = animation.FuncAnimation(fig, animate, frames=len(self.__reconfiguration_sequence), interval=50, blit=False)
        P.show()

    def get_text_color_by_index(self,val):
        if val in [0, 1,5]:  # white or light green
            return 'black'
        elif val in [3,4, 5,1]:  # dark green
            return 'white'
        else:
            return 'black'  # fallback (safe default)
        
    def is_robot_here(self, val):
        # Check if the value corresponds to a robot module
        return val in [1, 2, 3, 4, 5, 6]
    
    def save_visualisation(self, directory=None, show_labels=False,show_ghost_trails=False):
        if directory is None:
            current_seconds = time.time()
            time_struct = time.localtime(current_seconds)
            directory = './reconfigurations/%d-%.2d-%.2d_%.2d-%.2d' % (time_struct.tm_year, time_struct.tm_mon, time_struct.tm_mday,
                                                                    time_struct.tm_hour, time_struct.tm_min)
        while os.path.exists(directory):
            directory = directory + '(2)'
        os.makedirs(directory)
        print('Saving reconfiguration to ' + directory)

        fig, ax = P.subplots()
        ax.set_position([0, 0, 1, 1])  # left, bottom, width, height

        ghost_counts = defaultdict(int)        # ← lives outside update(), persists
        prev_positions = set()              # robots’ positions at t‑1
        disc_cmap = colormaps['tab10']          # ListedColormap with 10 distinct colours
        boundaries = range(1, 12)                     # 1‑10; last bucket is “≥11”
        norm = BoundaryNorm(boundaries, disc_cmap.N)  # integer → colour bin
            
        # We’ll render the maze background once with imshow and just mutate it.
        first_trimmed = self.__reconfiguration_sequence[0][0][:-1, 1:-1]
        im = ax.imshow(first_trimmed, vmin=-1, vmax=6,
                    cmap=cmap, interpolation='nearest')   # fast!

        # One scatter artist reused for the whole run
        trail_scatter = ax.scatter([], [], marker='s', alpha=0.8,
                                cmap=disc_cmap, norm=norm,
                                edgecolors='none')

        # Add grid lines once (optional)
        ax.set_xticks(np.arange(first_trimmed.shape[1] + 1) - .5, minor=True)
        ax.set_yticks(np.arange(first_trimmed.shape[0] + 1) - .5, minor=True)
        ax.grid(which='minor', color='w', linewidth=2)
        ax.tick_params(which='both', bottom=False, left=False,
                    labelbottom=False, labelleft=False)

        total_frames = len(self.__reconfiguration_sequence)
        pbar = tqdm(total=total_frames, desc='Animating', unit='frame')

        n_robot_types = self.get_n_robot_modules()          # e.g. 0…N‑1
        robot_type_mask = np.arange(-1, 7) < n_robot_types  # length 7 bool array

        def update(i):
            nonlocal prev_positions
            nonlocal pbar                                       # <-- access outer pbar
            ax.clear()
            module_matrix, orderi_matrix, follower_matrix,rs,rg = self.__reconfiguration_sequence[i]
            module_matrix = module_matrix.copy()      # <-- new line
            if show_labels:
                mask = (orderi_matrix != -1) & (module_matrix != 6)
                module_matrix[mask] = orderi_matrix[mask]

            # Draw arrows from followers to leaders
            for i_z, row in enumerate(follower_matrix):
                for i_x, followers in enumerate(row):
                    if followers is not None:
                        leader_coords = (i_x, i_z)
                        for follower_coords in followers:
                            if follower_coords:
                                #print(f"Drawing arrow from {follower_coords} to {leader_coords}")
                                ax.annotate('', xy=(leader_coords[0]-1 + 0.5, leader_coords[1] + 0.5), 
                                    xytext=(follower_coords[0]-1 + 0.5, follower_coords[1] + 0.5),
                                    arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.5))
            
            trimmed = module_matrix[:-1, 1:-1]
            im.set_data(trimmed)

            # ---------- GHOST‑TRAIL logic ----------
                    # ---------- GHOST TRAIL ----------
            if show_ghost_trails:
                # Fast robot mask using the pre‑computed LUT above
                robot_mask = robot_type_mask[trimmed]   # vectorised fancy indexing
                ys, xs = np.where(robot_mask)           # indices where mask is True
                current_positions = set(zip(xs, ys))    # (x,z)

                # Increment only new squares
                for pos in current_positions - prev_positions:
                    ghost_counts[pos] += 1
                prev_positions = current_positions

                if ghost_counts:
                    positions, counts = zip(*ghost_counts.items())
                    offsets = np.array([[x + .5, z + .5] for (x, z) in positions])
                    trail_scatter.set_offsets(offsets)
                    trail_scatter.set_array(np.asarray(counts))

                    # scale marker area once (when first offsets arrive)
                    if trail_scatter.get_sizes().size == 0:
                        max_dim   = max(trimmed.shape)
                        marker_s  = max(180.0 * (10.0 / max_dim) ** 2, 6)
                        trail_scatter.set_sizes(np.full(len(offsets), marker_s))

            # ---- entrance/goal text (reuse Text objects) ----
            if i == 0:
                txt_start = ax.text(0, 0, '', ha='center', va='center',
                                    fontsize=10, color='k')
                txt_goal  = ax.text(0, 0, '', ha='center', va='center',
                                    fontsize=10, color='k')

            
            
            txt_start.set_position((self.entrance[0]+.5, self.entrance[1]+.5))
            txt_start.set_text(rs)

            txt_goal.set_position((self.get_goal_coords()[0]+.5,
                                self.get_goal_coords()[1]+.5))
            txt_goal.set_text(rg)

            pbar.update(1)
            if i == total_frames - 1:
                pbar.close()

            # Return artists for blitting
            artists = [im, trail_scatter, txt_start, txt_goal]
            return artists

        anim = animation.FuncAnimation(fig, update, frames=total_frames,
                            init_func=lambda: update(0),
                            blit=True, repeat=False)
        
        duration_in_seconds = 50
        frames = len(self.__reconfiguration_sequence)
        fps = 20#*self.timeout_adjuster#int(frames / duration_in_seconds)
        writervideo = animation.FFMpegWriter(fps=fps)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        mazesolver_mode = self.get_mazesolver_mode()
        maze_size = f"{self.get_width()}x{self.get_height()}"

        anim.save(f"{directory}/animation_{mazesolver_mode}_{maze_size}_fps{fps}.mp4", writer=writervideo, dpi=300)

        # Save in the directory a file with the configuration info
        self.log_info(directory)
        # with open(directory + '/_configuration.pkl', 'wb') as output:
        #     pickle.dump(self, output, pickle.HIGHEST_PROTOCOL)

    def log_info(self,directory):
        # Save in the directory a file with the configuration info
        with open(directory + '/_configuration_info.txt', 'w') as output:
            output.write(f"Configuration with {self.get_n_robot_modules()} robots and {len(self.modules)-self.get_n_robot_modules()} walls\n")
            output.write(f"Goal coordinates: {self.get_goal_coords()}\n")
            output.write(f"Reconfiguration sequence:\n")
            output.write(f"Seed: {self._mazeobj.seed}\n")
            output.write(f"Maze dimensions: {self.get_width()}x{self.get_height()}\n")

            output.write(f"Time first robot to goal: {self.get_frst_and_total_time()[0]}\n")#time for first robot to reach goal
            output.write(f"Total time to goal: {self.get_frst_and_total_time()[1]}\n") #includes time for last agent to deactivate
            output.write(f"Collision: {self.check_collision()}\n")
            #output.write(f"Control mode: {self.get_control_mode()}\n")
            output.write(f"Maze solver mode: {self.get_mazesolver_mode()}\n")
            output.write(f"COM mode: {self.get_com_mode()}\n")

    def has_failed(self):
        return self.check_collision() or self.get_frst_and_total_time()[1] < self.get_n_robot_modules()
    
    

if __name__ == '__main__':
    i_seed = 54002
    i_n_robot_modules = 1
    config = Configuration(10, 10, n_robot_modules=i_n_robot_modules,seed=i_seed, select_rule='min', mazesolver_mode='wall_follower', com_mode='swarm')
    #headfirst example #entrance problem
    # i_n_robot_modules = 1549*2
    # i_seed = 12
    # config = Configuration(10, 10, n_robot_modules=i_n_robot_modules,seed=i_seed, control_mode='tailpriority', mazesolver_mode='wall_follower', com_mode='swarm')
    # 5x5 maze seed 12: entranec breaks graph case; 10x10 same
    #config.visualise_current()
    #interesting seeds for a 8x8 maze
    #6: entrance at leaf, goal not leaf
    #1: entrance next to goal but long road is taken to return to entrance and then goal
    #2 goal next to entrance, next to deaden
    #111: normal map

    #good seeds
    #4: con, not many branches
    #6: very good: goal is leaf
    #7: perfect! used for MRS paper

  
    config.solve_configuration() 
    print(f"Time first robot to goal: {config.get_frst_and_total_time()[0]}")
    print(f"Total time to goal: {config.get_frst_and_total_time()[1]}")
    print(f"time difference: {config.get_frst_and_total_time()[1]-config.get_frst_and_total_time()[0]}")

    # print(f"deadcounter: {config.deadcounter}")
    # print(f"dead ends: {config.dead_ends}")
    # print(f"Total dead ends: {config.get_total_dead_ends()}")
    # print(f"Dead end lengths: {config.get_dead_end_lengths()}")
    max_dead_end_length = max(config.dead_ends.values()) if len(config.dead_ends) > 0 else 0
    #print(f"Max dead end length: {max_dead_end_length}")
    robot_displacements, avg_disp_per_robot,min_disp,max_disp = config.avg_displacement_per_robot()
    print(f"Mindisplacement: {min_disp}")
    print(f"Average displacement per robot: {avg_disp_per_robot}")
    robot_times,avg_time_per_robot = config.avg_time_per_robot()
    print(f"Average time per robot: {avg_time_per_robot}")

    config.visualise_sequence()
    #config.save_visualisation()
    exit()

    # config.save_visualisation()

    P.rcParams.update({
    'xtick.bottom': True,
    'xtick.labelbottom': True,
    'xtick.top': False,
    'xtick.labeltop': False,
    'ytick.left': True,
    'ytick.labelleft': True,
    'ytick.right': False,
    'ytick.labelright': False})
    # Create configuration
    # Create a DataFrame to store the results
    import sys
    class SuppressPrint:
        
        def __enter__(self):
            self._original_stdout = sys.stdout
            sys.stdout = open(os.devnull, 'w')

        def __exit__(self, exc_type, exc_val, exc_tb):
            sys.stdout.close()
            sys.stdout = self._original_stdout

    
    def generate_filename(args):
        imaze_dim, i_n_robot_modules, i_select_rule, i_mazesolver_mode, i_seed = args
        # Change the extension to .pkl for pickle format
        return f"v20250112results/results_{imaze_dim}_{i_n_robot_modules}_{i_select_rule}_{i_mazesolver_mode}_{i_seed}.pkl"
    #resultshpcnoadj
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
    os.makedirs('v20250112results', exist_ok=True)
    
    scalability_test = True    
    if scalability_test:
        # # Create a list of arguments for each configuration - SCALABILITY TEST
        args_list = [(imaze_dim, i_n_robot_modules, i_select_rule, i_mazesolver_mode, i_seed)
                    #for imaze_dim in [5,10,20,30]
                    for imaze_dim in [20]
                    for i_n_robot_modules in [1,5,25,50,100,200,300]
                    for i_select_rule in ['min']
                    for i_mazesolver_mode in ['wall_follower', 'astar','uncord','global_uncord']
                    #for i_mazesolver_mode in ['wall_follower','bfs','random','astar']#,'uncord']#'wall_follower',
                    for i_seed in range(0, 20)]
    else: #['wall_follower','bfs','random','astar']
        #Create a list of arguments for each configuration - SELECTOR TEST
        args_list = [(imaze_dim, i_n_robot_modules, i_select_rule, i_mazesolver_mode, i_seed)
                    for imaze_dim in [30] 
                    for i_n_robot_modules in [5,25,50,100]
                    for i_select_rule in ['min','rornot']
                    for i_mazesolver_mode in ['wall_follower']
                    for i_seed in range(0, 20)]
    
    # Filter out already processed configurations
    remaining_args_list = []
    skipped_results = []
    for args in args_list:
        filename = generate_filename(args)
        if os.path.exists(filename):
            existing_df = load_results(filename)
            # Convert each row to a tuple for comparison
            existing_configs = set(existing_df.apply(lambda row: (row['maze_dim'], row['n_robots'], row['select_rule'], row['mazesolver_mode'], row['seed']), axis=1))
            # Convert args to a tuple for comparison
            args_tuple = (args[0], args[1], args[2], args[3], args[4])
            if args_tuple not in existing_configs:
                print(f"Adding configuration to remaining list: {args}")
                #remaining_args_list.append(args)
            else:
                print(f"Skipping already processed configuration: {args}")
                skipped_results.append(existing_df)
        else:
            remaining_args_list.append(args)
    results = []
    #Create a pool of processes
    with mp.Pool(mp.cpu_count()) as pool:
        # Use imap_unordered to get an iterator over the results as they are completed
        results = []
        for result in tqdm(pool.imap_unordered(calculate_displacement, remaining_args_list), total=len(remaining_args_list), desc='Processing configurations', position=0):
            if result is not None:
                results.append(result)
                # Save the results to a CSV file
                filename = generate_filename((result['maze_dim'], result['n_robots'], result['select_rule'], result['mazesolver_mode'], result['seed']))
                df = pd.DataFrame([result])
                save_results(df, filename)




    # Add the results to the DataFrame
    fontsize1 = 22 #20 for fig 6
    P.rcParams['font.size'] = fontsize1
    P.rcParams['font.weight'] = 'normal'
    P.rcParams['pdf.fonttype'] = 42   # embed TrueType; avoids Type-3 warnings
    P.rcParams['ps.fonttype']  = 42
    import matplotlib.colors as mcolors

    def darken_color(color, amount=0.3):
        """
        Darken a given color by a specified amount.
        """
        try:
            c = mcolors.cnames[color]
        except:
            c = color
        c = mcolors.to_rgb(c)
        return mcolors.to_hex([max(0, min(1, c[i] * (1 - amount))) for i in range(3)])

    # Original colors
    custom_palette = ["#89ACD4", "#F3A963", "#BC79B0", "#CCFFCC"]
    custom_palette = ["#1F78B4", "#FB9A99", "#CAB2D6", "#B15928"]
    custom_palette = [
        "#B3CDE3",  # pastel blue
        "#FBB4AE",  # pastel pink
        "#FED9A6",  # pastel peach
        "#D9D9D9"   # light neutral grey
    ]

    # Darken the colors
    darkened_colors = [darken_color(color, amount=0.3) for color in custom_palette]

    # Create the custom palette
    custom_palette_dark = sns.color_palette(darkened_colors)


    # Filter out None results
    results = [result for result in results if result is not None]

    # Combine results from skipped configurations and newly processed configurations
    if skipped_results:
        skipped_df = pd.concat(skipped_results, ignore_index=True)
        if results:
            results_df = pd.DataFrame(results)
            combined_df = pd.concat([skipped_df, results_df], ignore_index=True)
        else:
            combined_df = skipped_df
    else:
        combined_df = pd.DataFrame(results) if results else pd.DataFrame()

    df = combined_df
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    # Calculate the difference between total_time and time_first
    df['time_difference'] = df['total_time'] - df['time_first']
    df['total_time'] = df['total_time'] -1
    selected_columns = df.loc[:, ['seed', 'maze_dim', 'total_time','time_difference','avg_disp', 'mazesolver_mode', 'n_robots']]
    #sort by number of robots
    selected_columns = selected_columns.sort_values(by=['n_robots','time_difference'])
    print(selected_columns)
    # Save the DataFrame to a CSV file
    # Explode the 'all_displacements' column into individual rows
    df_exploded = df.explode('all_displacements')

    # Rename the exploded column for clarity
    df_exploded = df_exploded.rename(columns={'all_displacements': 'displacement'})

    df_exploded['displacement'] = pd.to_numeric(df_exploded['displacement'], errors='coerce')

    # Add an index column to identify the position within the array
    df_exploded['index'] = df_exploded.groupby(['seed', 'select_rule', 'mazesolver_mode','n_robots']).cumcount()


    #filter and only keep  connected  broke_connection  and total_time
    dfx = df[['maze_dim','n_robots','seed','connected','broke_connection','total_time']]
    #print(dfx)
    #check if any broke_connection is True
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    # Sort the DataFrame by the 'seed' column
    sorted_dfx = dfx.sort_values(by=['maze_dim','seed','n_robots'])

    # Print the rows where 'total_time' is equal to 10000
    #print(sorted_dfx[sorted_dfx['total_time'] == 12000])

    if 'uncord' in df['mazesolver_mode'].unique():
        captime = 1000000
    else:
        captime = 10000 - 1
    df = df[df['total_time'] < captime]
    print(df)
    print(f"df shape: {df.shape}")
    print(f"mazesolver modes: {df['mazesolver_mode'].unique()}")
    #exit()
    if scalability_test == False:
        # Create the boxplot
        fig, ax = P.subplots(figsize=(10, 5))
        custom_palette = sns.color_palette("Set2")[3:]
        #sns.boxplot(x='select_rule', y='displacement', data=df_exploded, color='none', linewidth=1.5, zorder=3, ax=ax)
        # Add lines to connect corresponding points
        # Add lines to connect corresponding points
        # custom_palette = sns.color_palette("Set2")[:2]
        # for seed in df_exploded['seed'].unique():
        #     for index in df_exploded['index'].unique():
        #         for select_rule, color in zip(['min', 'max'], custom_palette):
        #             subset = df_exploded[(df_exploded['seed'] == seed) & (df_exploded['index'] == index) & (df_exploded['select_rule'] == select_rule)]
        #             if len(subset) > 1:
        #                 ax.plot(subset['n_robots'], subset['displacement'], color=color, alpha=0.10, linestyle='--', zorder=10)

        #sns.violinplot(x='select_rule', y='displacement', data=df_exploded, zorder=2, cut=0, palette='Set2', ax=ax, inner_kws=dict(box_width=15, whis_width=2))
        sns.violinplot(x='n_robots', y='displacement', hue='select_rule', data=df_exploded, split=True, zorder=2, cut=0, palette=custom_palette, ax=ax, inner="quart", linewidth=1.5, width=1, gap=0.1)

        # Remove top and right borders
        sns.despine()
        ax.set_ylabel('Individual flowtime')
        #ax.set_xlabel('Selector')
        ax.set_xlabel('Number of agents')
        #ax.set_title('Distance for an Agent by Selector and Maze Solver Mode')
        P.ylim(0, max(df['max_disp']) + 0.1*max(df['max_disp']))
        # Set legend title and position
        #replace the legend name with BFS and Wall Follower
        handles, labels = ax.get_legend_handles_labels()
        #ax.legend(handles=handles, labels=['Wall Follower'], title='Maze Solver Mode', loc='upper right')
        #ax.legend(title='Maze Solver Mode', loc='upper right')
        ax.legend().remove()
        # Adjust layout
        P.tight_layout()

        # Show plot
        P.show()


        # Explode the 'all_times' column into individual rows
        df_exploded_times = df.explode('all_times')

        # Rename the exploded column for clarity
        df_exploded_times = df_exploded_times.rename(columns={'all_times': 'time'})

        # Convert the 'time' column to numeric, coercing errors to NaN
        df_exploded_times['time'] = pd.to_numeric(df_exploded_times['time'], errors='coerce')


        # Debugging: Check for NaN values in the 'time' column
        print("Checking for NaN values in 'time' column:")
        print(df_exploded_times['time'].isna().sum())

        # Debugging: Print rows with NaN values in the 'time' column
        print("Rows with NaN values in 'time' column:")
        print(df_exploded_times[df_exploded_times['time'].isna()])

        # Debugging: Print data types of columns
        print("Data types of columns:")
        print(df_exploded_times.dtypes)

        # Add an index column to identify the position within the array
        df_exploded_times['index'] = df_exploded_times.groupby(['seed', 'select_rule', 'mazesolver_mode']).cumcount()

        # Create the boxplot
        fig, ax = P.subplots(figsize=(10, 5))
        #ax = sns.boxplot(x='select_rule', y='time', data=df_exploded_times, palette='Set2', zorder=3)
        # Add lines to connect corresponding points
        # for seed in df_exploded_times['seed'].unique():
        #     for index in df_exploded_times['index'].unique():
        #         subset = df_exploded_times[(df_exploded_times['seed'] == seed) & (df_exploded_times['index'] == index)]
        #         if len(subset) > 1:
        #             ax.plot(subset['select_rule'], subset['time'], color='gray', alpha=0.10, linestyle='--', zorder=10)

        # Add scatter plot on top of the boxplot
        #sns.violinplot(x='select_rule', y='time', data=df_exploded_times, zorder=2, cut=0, palette='Set2', ax=ax, inner_kws=dict(box_width=15, whis_width=2))
        sns.violinplot(x='n_robots', y='time', hue='select_rule', data=df_exploded_times, split=True, zorder=2, cut=0, palette=custom_palette, ax=ax, inner="quart", linewidth=1.5, width=1, gap=0.1)


        # Remove top and right borders
        sns.despine()
        ax.set_ylabel('Individual makespan')
        #ax.set_yscale('log')
        #ax.set_xlabel('Selector')
        ax.set_xlabel('Number of agents')
        # ax.set_title('Time for an Agent by Selector and Maze Solver Mode')
        P.ylim(0, 1.1* max(df['total_time']))
        # Set legend title and position
        #handles, labels = ax.get_legend_handles_labels()
        #ax.legend(handles=handles[:2], labels=['BFS', 'Wall Follower'], title='Maze Solver Mode', loc='upper right')
        ax.legend().remove()
        # Adjust layout
        P.tight_layout()

        # Show plot
        P.show()


    #do a loop with only astart, another with all others
    for i in range(2):
        
        if i == 0 and "astar" in df['mazesolver_mode'].unique():
            custom_palette = sns.color_palette("Set2")[3:]
            idf = df[df['mazesolver_mode'] == 'astar'].copy()
            astart_df = idf.copy()
            print(f"maze solver mode: {idf['mazesolver_mode'].unique()}")
            print("Astar")
            print(f"maze solver mode: {idf['mazesolver_mode'].unique()}")
        elif i == 1:
            custom_palette = sns.color_palette("Set2")[:3]
            idf = df[df['mazesolver_mode'] != 'astar'].copy()
            other_df = idf.copy()
            print(f"maze solver mode: {idf['mazesolver_mode'].unique()}")
            print("All others")
            print(f"maze solver mode: {idf['mazesolver_mode'].unique()}")
        continue
        # Create the boxplot for time_difference
        P.figure(figsize=(10, 5))
        ax = sns.boxplot(x='n_robots', y='time_difference', data=idf, hue='maze_dim', dodge=True, palette=custom_palette[:3])
        # Add dotted horizontal line at n_robots/2 for each number of agents x value
        # Now add dotted lines at y = n_robots/2 for each category
        unique_vals = sorted(idf['n_robots'].unique())
        #print(unique_vals)
        # If your categories are numeric, these become positions 0,1,2,...
        for x_pos, n_robots in enumerate(unique_vals):
            # Where to draw the horizontal line:
            y_val = float(n_robots-1)
            print(f"Number of Agents: {n_robots}, Time Difference: {y_val}")
            
            # How wide you want the line to span across that group of boxes
            # (If you have multiple hue levels, you might want a slightly larger or smaller span.)
            line_left  = x_pos - 0.3
            line_right = x_pos + 0.3
            
            ax.plot([line_left, line_right], [y_val, y_val],
                    color='gray', linestyle='--', linewidth=1.5)

        # Remove top and right borders
        sns.despine()
        ax.set_ylabel('Time difference (t_f - t_i)')
        ax.set_xlabel('Number of agents')
        ax.legend().remove()
        #ax.set_title('Time Difference Across Maze Dimensions and Number of Agents')

        # Set legend title and position
        #ax.legend(title='Maze Dimension', loc='upper right')

        # Adjust layout
        P.tight_layout()

        # Show plot
        P.show()


    #if uncord, then use mazesolver_mode as hue
    if "uncord" in df['mazesolver_mode'].unique():
        from itertools import cycle
        custom_palette = [sns.color_palette("Paired")[2], sns.color_palette("Paired")[3], sns.color_palette("Paired")[4], sns.color_palette("Paired")[5]]
        custom_palette = ['#a6dba0','#008837','#c2a5cf','#7b3294']
        # Explicitly define the order of hues
        hue_order = ['wall_follower', 'uncord', 'global_uncord', 'astar']
        hatches = ['', '//', '..', 'xx']  # Assign hatches to match hue_order
        
        # Filter data
        df_filtered = df[df['mazesolver_mode'].isin(hue_order)]
        df_filtered = df_filtered[df_filtered['maze_dim'] == 20]

        import matplotlib.pyplot as plt
        from matplotlib import gridspec
        import seaborn as sns
        import matplotlib.patches as mpatches

        # ------------------------------------------------------------
        # palette / hatches / order  (same as in your snippet)
        #custom_palette = [sns.color_palette("Paired")[i] for i in (2, 3, 4, 5)]
        #custom_palette = ['#a6dba0','#008837','#c2a5cf','#7b3294']
        # light-green , dark-green , light-purple , dark-purple
        custom_palette = ["#d9f0d3", "#7fbf7b", "#e7d4e8", "#af8dc3"]

        hue_order      = ['wall_follower', 'uncord', 'global_uncord', 'astar']
        hatches        = ['', '//', '..', 'xx']
        # ------------------------------------------------------------

        # ──────────────────────── 1. figure & layout ─────────────────────────
        fig = plt.figure(figsize=(12.0, 5))          # overall size (width, height)
        gs  = gridspec.GridSpec(
                2, 2,                   # 2 rows, 2 columns
                height_ratios=[0.20, 1],# top row for legend only
                width_ratios=[1 , 1],# right column a bit wider
                wspace=0.35, hspace=0.28 #space between columns and rows
            )

        ax_legend   = fig.add_subplot(gs[0, 1])
        ax_flowtime = fig.add_subplot(gs[1, 1])
        ax_makespan = fig.add_subplot(gs[:, 0])        # span both rows


        # ── helper “dummy” axis that covers only the second row, full width ──
        ax_dummy = fig.add_subplot(gs[1, :])
        ax_dummy.set_visible(False)           # completely invisible

        # mid-point in figure coordinates of the dummy axis = mid of row-2
        x0, y0, w, h = ax_dummy.get_position().bounds
        y_center = y0 + h/2                   # exact centre of the flow-time row

        # ──────────────────────── 2. legend (top-left) ───────────────────────
        ax_legend.axis('off')

        handles = [mpatches.Patch(facecolor=c, edgecolor='#5D5D5D', lw=1) 
                for c in custom_palette]
        labels  = ['Ours', 'Naive', 'Global comm.', 'Full knowledge']

        ax_legend.legend(handles, labels, ncol=2, loc='center',
                        frameon=False, handlelength=1.2)
        # ──────────────────────── 3. Average-flowtime plot ───────────────────
        sns.boxplot(
            ax=ax_flowtime,
            x='n_robots', y='avg_disp', data=df_filtered,
            hue='mazesolver_mode', hue_order=hue_order,
            dodge=True, palette=custom_palette, patch_artist=True
        )

        for i, patch in enumerate(ax_flowtime.artists):
            patch.set_hatch(hatches[i % len(hue_order)])
            patch.set_edgecolor('k')

        ax_flowtime.set_yscale('log')
        ax_flowtime.set_ylim(1, 1e4)
        #reorient y axis tick labels to vertical
        ax_flowtime.xaxis.set_tick_params(rotation=45)
        ax_flowtime.set_xlabel('Number of agents')
        ax_flowtime.set_ylabel('Avg. sum-of-fuel (steps)')
        ax_flowtime.get_legend().remove()
        sns.despine(ax=ax_flowtime)

        #print the percentage decrees of ours from 1 robot compared to 300 (both wall_follower)
        ours_1_robot = df_filtered[(df_filtered['n_robots'] == 1) & (df_filtered['mazesolver_mode'] == 'wall_follower')]['avg_disp'].mean()
        ours_300_robots = df_filtered[(df_filtered['n_robots'] == 300) & (df_filtered['mazesolver_mode'] == 'wall_follower')]['avg_disp'].mean()
        print(f"Average flowtime for 1 robot (wall_follower): {ours_1_robot:.2f}")
        print(f"Average flowtime for 300 robots (wall_follower): {ours_300_robots:.2f}")
        percentage_decrease = (ours_1_robot - ours_300_robots) / ours_1_robot * 100
        print(f"Percentage decrease of our method from 1 robot to 300 robots (wall_follower): {percentage_decrease:.2f}%")

        # ← (a) label in the upper-left corner of this subplot
        # ax_flowtime.text(0.05, 1.05, '(a)',
        #          transform=ax_flowtime.transAxes,
        #          fontsize=fontsize1, va='top', ha='left')

        # ──────────────────────── 4. Makespan plot (spans rows) ──────────────
        sns.boxplot(
            ax=ax_makespan,
            x='n_robots', y='total_time', data=df_filtered,
            hue='mazesolver_mode', hue_order=hue_order,
            dodge=True, palette=custom_palette, patch_artist=True
        )

        for i, patch in enumerate(ax_makespan.artists):
            patch.set_hatch(hatches[i % len(hue_order)])
            patch.set_edgecolor('k')

        ax_makespan.set_yscale('log')
        ax_makespan.set_ylim(1, 3e5)     # lower limit matches left plot
        #reorient y axis tick labels to vertical
        ax_makespan.xaxis.set_tick_params(rotation=45)
        ax_makespan.set_xlabel('Number of agents')
        ax_makespan.set_ylabel('Makespan (time steps)')

        #ax_makespan.yaxis.set_label_coords(-0.17, y_center-0.05)       # x-offset (-0.17), y-offset
        #ax_makespan.yaxis.set_label_coords(-0.10, 0.583)  # x-offset, y-offset in axes-coords
        ax_makespan.get_legend().remove()
        sns.despine(ax=ax_makespan)

        # ← (b) label in the upper-left corner of this (wider) subplot
        # ax_makespan.text(0.05, 1.05, '(b)',
        #          transform=ax_makespan.transAxes,
        #          fontsize=fontsize1, va='top', ha='left')

        # ──────────────────────── 5. tighten & export ────────────────────────
        plt.tight_layout()
        plt.savefig('pdfs/flowtime_makespan_grid.pdf', dpi=300, bbox_inches='tight')
        plt.show()






    if False and "uncord" in df['mazesolver_mode'].unique():
        # Create plot
        P.figure(figsize=(6, 4)) 
        ax = sns.boxplot(
            x='n_robots', 
            y='avg_disp', 
            data=df_filtered, 
            hue='mazesolver_mode', 
            dodge=True, 
            palette=custom_palette, 
            hue_order=hue_order,  # <-- Critical: enforce order
            patch_artist=True
        )
        
        # Apply hatches based on hue position
        for i, patch in enumerate(ax.artists):
            hue_idx = i % len(hue_order)  # Cycle through 0,1,2,3 for each x-group
            patch.set_hatch(hatches[hue_idx])
            patch.set_edgecolor('k')  # Make hatches visible with edge color
        

        avg_50 = df_filtered[df_filtered['n_robots'] == 50].groupby('mazesolver_mode')['avg_disp'].mean()
        avg_100 = df_filtered[df_filtered['n_robots'] == 100].groupby('mazesolver_mode')['avg_disp'].mean()

        for mode in hue_order:
            val_50 = avg_50.get(mode, float('nan'))
            val_100 = avg_100.get(mode, float('nan'))
            print(f"Maze solver mode: {mode}, n_robots=50 => {val_50:.2f}, n_robots=100 => {val_100:.2f}")

        # Rest of your styling code...
        ax.set_yscale('log')
        ax.legend().remove()
        sns.despine()
        ax.set_ylabel('Average flowtime')
        ax.set_xlabel('Number of agents')
        ax.set_ylim(1, 10000)
        P.tight_layout()
        P.show()



        # Create the boxplots for total time
        P.figure(figsize=(6, 5))
        ax = sns.boxplot(x='n_robots', y='total_time',hue='mazesolver_mode', data=df_filtered,palette=custom_palette, dodge=True)
        
        # unique_vals = sorted(df_filtered['n_robots'].unique())
        # for x_pos, n_robots in enumerate(unique_vals):
        #     median_total_times = astart_df[astart_df['n_robots'] == n_robots].groupby('maze_dim')['total_time'].median()
        #     for maze_dim, avg_total_time in median_total_times.items():
        #         line_left = x_pos - 0.3
        #         line_right = x_pos + 0.3
        #         ax.plot([line_left, line_right], [avg_total_time, avg_total_time],
        #                 color=custom_palette_dark[df['maze_dim'].unique().tolist().index(maze_dim)], linestyle='--', linewidth=1.5, label=f'Mean Total Time for {maze_dim}x{maze_dim}')
        avg_50 = df_filtered[df_filtered['n_robots'] == 50].groupby('mazesolver_mode')['total_time'].mean()
        avg_100 = df_filtered[df_filtered['n_robots'] == 100].groupby('mazesolver_mode')['total_time'].mean()

        for mode in hue_order:
            val_50 = avg_50.get(mode, float('nan'))
            val_100 = avg_100.get(mode, float('nan'))
            print(f"Maze solver mode: {mode}, n_robots=50 => {val_50:.2f}, n_robots=100 => {val_100:.2f}")
        
        ax.set_yscale('log')
        sns.despine()
        #P.ylabel('Total mission time')
        P.ylabel('Makespan')
        P.xlabel('Number of agents')
        ax.legend().remove()
        P.ylim(1, 300000)
        #P.title('Total Time vs Number of Robots')
        P.tight_layout()
        P.show()

    if False:
        custom_palette = ["#89ACD4", "#F3A963", "#BC79B0", "#CCFFCC"]
        # Create separate plots for each mazesolver_mode
        df = other_df
        for mazesolver_mode in df['mazesolver_mode'].unique():
            df_filtered = df[df['mazesolver_mode'] == mazesolver_mode]
            #filterout all data that has total_time > 10000
            df_filtered = df_filtered[df_filtered['total_time'] < captime]
            df = df[df['total_time'] < captime]

            
            # Create the boxplots
            P.figure(figsize=(8, 4)) 
            ax = sns.boxplot(x='n_robots', y='avg_disp', data=df_filtered, hue='maze_dim', dodge=True, palette=custom_palette)
            
            # Calculate the minimum displacement for the highest number of agents for each maze dimension
            highest_n_robots = df_filtered['n_robots'].max()
            #second_highest_n_robots = df_filtered['n_robots'].sort_values(ascending=False).unique()[1]
            #min_displacements = df_filtered[df_filtered['n_robots'] == highest_n_robots].groupby('maze_dim')['avg_disp'].min()
            #median_displacements = df_filtered[df_filtered['n_robots'] == highest_n_robots].groupby('maze_dim')['min_disp'].median()
            #median_displacements = astart_df[astart_df['n_robots'] == highest_n_robots].groupby('maze_dim')['min_disp'].median()
            #minimum_displacements = df_filtered[df_filtered['n_robots'] == highest_n_robots].groupby('maze_dim')['min_disp'].min()
            #minimum_displacements = astart_df[astart_df['n_robots'] == highest_n_robots].groupby('maze_dim')['min_disp'].min()

            median_displacements = astart_df[astart_df['n_robots'] == highest_n_robots].groupby('maze_dim')['min_disp'].median()
            # Add horizontal lines for each maze dimension
            for maze_dim, min_disp in median_displacements.items():
                ax.axhline(y=min_disp, color=custom_palette_dark[df['maze_dim'].unique().tolist().index(maze_dim)], linestyle='--', linewidth=1.5, label=f'Min Disp for {maze_dim}x{maze_dim}')

            # #add the minimum line as a solid line
            # for maze_dim, min_disp in minimum_displacements.items():
            #     ax.axhline(y=min_disp, color=custom_palette_dark[df['maze_dim'].unique().tolist().index(maze_dim)], linestyle='-', linewidth=1.5, label=f'Min Disp for {maze_dim}x{maze_dim}')
    
            # Print the amount of data points for each separate boxplot
            data_points = df_filtered.groupby(['maze_dim','n_robots']).size().reset_index(name='counts')
            for _, row in data_points.iterrows():
                print(f"Maze Solver Mode: {mazesolver_mode}, Maze Dimension: {row['maze_dim']}, Data Points: {row['counts']}, Number of Agents: {row['n_robots']}")

            data_points = df_filtered.groupby(['maze_dim']).size().reset_index(name='counts')
            for _, row in data_points.iterrows():
                print(f"Maze Solver Mode: {mazesolver_mode}, Maze Dimension: {row['maze_dim']}, Data Points: {row['counts']}")
    
            # Remove top and right borders
            ax.set_yscale('log')
            sns.despine()
            ax.set_ylabel('Average flowtime')
            ax.set_xlabel('Number of agents')
            #ax.set_title(f'Maze Solver Mode: {mazesolver_mode}')
            print(f'Maze Solver Mode: {mazesolver_mode}')
            print(f"max disp: {max(df_filtered['avg_disp'])}")

            # Set legend title and position
            #ax.legend(title='Maze Dimension', loc='upper right')
            ax.legend().remove()
            # Set y-axis limit
            #ax.set_ylim(0.9*min(df['avg_disp']), 1.1 * max(df['avg_disp']))
            ax.set_ylim(1, 1.1 * max(df['avg_disp']))
            
            # Adjust layout
            P.tight_layout()
            
            # Show plot
            P.show()


        print(f"unique maze solver modes: {df['mazesolver_mode'].unique()}")
        print(f"unique astarmaze solver modes: {astart_df['mazesolver_mode'].unique()}")
        for mazesolver_mode in df['mazesolver_mode'].unique():
            df_filtered = df[df['mazesolver_mode'] == mazesolver_mode]
            #filterout all data that has total_time > 10000
            df_filtered = df_filtered[df_filtered['total_time'] < captime]
            df = df[df['total_time'] < captime]
            # Create the boxplots for total time
            P.figure(figsize=(8, 4))
            ax = sns.boxplot(x='n_robots', y='total_time',hue='maze_dim', data=df_filtered,palette=custom_palette, dodge=True)
            
            # #add baselines using astar_df
            # mean_total_times = astart_df[astart_df['n_robots'] == highest_n_robots].groupby('maze_dim')['total_time'].mean()
            # for maze_dim, avg_total_time in mean_total_times.items():
            #     ax.axhline(y=avg_total_time, color=custom_palette_dark[df['maze_dim'].unique().tolist().index(maze_dim)], linestyle='--', linewidth=1.5, label=f'Mean Total Time for {maze_dim}x{maze_dim}')

            # # Add baselines using astart_df
            # unique_vals = sorted(df_filtered['n_robots'].unique())
            # for x_pos, n_robots in enumerate(unique_vals):
            #     mean_total_times = astart_df[astart_df['n_robots'] == n_robots].groupby('maze_dim')['total_time'].mean()
            #     for maze_dim, avg_total_time in mean_total_times.items():
            #         line_left = x_pos - 0.3
            #         line_right = x_pos + 0.3
            #         ax.plot([line_left, line_right], [avg_total_time, avg_total_time],
            #                 color=custom_palette_dark[df['maze_dim'].unique().tolist().index(maze_dim)], linestyle='--', linewidth=1.5, label=f'Mean Total Time for {maze_dim}x{maze_dim}')

            # Add baselines using astart_df
            unique_vals = sorted(df_filtered['n_robots'].unique())
            for x_pos, n_robots in enumerate(unique_vals):
                median_total_times = astart_df[astart_df['n_robots'] == n_robots].groupby('maze_dim')['total_time'].median()
                for maze_dim, avg_total_time in median_total_times.items():
                    line_left = x_pos - 0.3
                    line_right = x_pos + 0.3
                    ax.plot([line_left, line_right], [avg_total_time, avg_total_time],
                            color=custom_palette_dark[df['maze_dim'].unique().tolist().index(maze_dim)], linestyle='--', linewidth=1.5, label=f'Mean Total Time for {maze_dim}x{maze_dim}')



            sns.despine()
            ax.set_yscale('log')
            #P.ylabel('Total mission time')
            P.ylabel('Makespan')
            P.xlabel('Number of agents')
            print(f'Maze Solver Mode: {mazesolver_mode}')
            print(f"total_time: {max(df_filtered['total_time'])}")
            ax.legend().remove()
            #P.ylim(0.9*min(df['total_time']), 1.1* max(df['total_time']))
            P.ylim(1, 10000)
            #P.title('Total Time vs Number of Robots')
            P.tight_layout()
            P.show()
    #colors from Paste1 set
    custom_palette = [
        "#B3CDE3",  # pastel blue
        "#FBB4AE",  # pastel pink
        "#ffffcc",  # light yellow
        "#f2f2f2"   # light gray
    ]

    # Darken the colors
    darkened_colors = [darken_color(color, amount=0.3) for color in custom_palette]

    # Create the custom palette
    custom_palette_dark = sns.color_palette(darkened_colors)
    #custom_palette = ["#89ACD4", "#F3A963", "#BC79B0", "#CCFFCC"]
    #custom_palette_dark = ["#3B679E", "#D56D1F", "#90427F", "#66CC66"]
    mazesolver_modes = ['wall_follower', 'bfs', 'random']
    solver_title = ['DFS', 'BFS', 'Random walk']
    metrics = ['avg_disp', 'total_time']
    titles = ['Average Flowtime', 'Makespan']

    fig, axes = P.subplots(2, 3, figsize=(24, 8), sharey='row') #OG 8,4 (width, height)
    for col_idx, mazesolver_mode in enumerate(mazesolver_modes):
        df_filtered = df[df['mazesolver_mode'] == mazesolver_mode]
        df_filtered = df_filtered[df_filtered['total_time'] < captime]
        highest_n_robots = df_filtered['n_robots'].max()

        # ── TOP ROW  (Makespan) ──────────────────────────────────────────
        ax = axes[0, col_idx]          # ← row 0 now shows MAKESPAN
        sns.boxplot(x='n_robots', y='total_time', data=df_filtered,
                    hue='maze_dim', dodge=True, palette=custom_palette, ax=ax)

        # baselines
        unique_vals = sorted(df_filtered['n_robots'].unique())
        for x_pos, n_robots in enumerate(unique_vals):
            medians = (astart_df[astart_df['n_robots'] == n_robots]
                    .groupby('maze_dim')['total_time'].median())
            for maze_dim, val in medians.items():
                idx = df['maze_dim'].unique().tolist().index(maze_dim)
                ax.plot([x_pos-0.3, x_pos+0.3], [val, val],
                        color=custom_palette_dark[idx], linestyle='--', linewidth=1.5)

        ax.set_yscale('log')
        ax.set_xlabel('')
        ax.set_xticklabels([])                       # hide x-tick labels on top row
        ax.set_title(solver_title[col_idx], fontsize=fontsize1)
        if col_idx == 0:
            ax.set_ylabel('Makespan\n(time steps)')
        else:
            ax.set_ylabel('')
        ax.legend().remove()

        # ── BOTTOM ROW  (Average Flowtime) ───────────────────────────────
        ax = axes[1, col_idx]          # ← row 1 now shows FLOWTIME
        sns.boxplot(x='n_robots', y='avg_disp', data=df_filtered,
                    hue='maze_dim', dodge=True, palette=custom_palette, ax=ax)

        # baselines for flowtime (use highest_n_robots only)
        medians = (astart_df[astart_df['n_robots'] == highest_n_robots]
                .groupby('maze_dim')['min_disp'].median())
        for maze_dim, val in medians.items():
            idx = df['maze_dim'].unique().tolist().index(maze_dim)
            ax.axhline(y=val, color=custom_palette_dark[idx],
                    linestyle='--', linewidth=1.5)

        ax.set_yscale('log')
        ax.set_xlabel('Number of agents')
        if col_idx == 0:
            ax.set_ylabel('Avg.\nsum-of-fuel (steps)')
        else:
            ax.set_ylabel('')
        ax.legend().remove()

    # keep common y-limits and formatting
    for ax in axes.flatten():
        ax.set_ylim(1, 10000)

    sns.despine()
    P.tight_layout()
    P.savefig("pdfs/all_mazes_sims.pdf", bbox_inches='tight')
    #P.show()


    # # Define colors for the two datasets
    # color_avg_disp = "royalblue"
    # color_total_time = "seagreen"

    # # Create a figure and a set of subplots
    # fig, ax1 = P.subplots(figsize=(10, 6))

    # # Plot the average displacement on the primary y-axis
    # sns.boxplot(ax=ax1, x='n_robots', y='avg_disp', data=df, color=color_avg_disp)
    # ax1.set_ylabel('Average Distance per Robot', color=color_avg_disp)
    # ax1.set_xlabel('Number of Robots')
    # ax1.set_ylim(0, max(df['avg_disp']) + 1)
    # sns.despine(ax=ax1, right=False)

    # # Annotate the boxplot with median values for average displacement
    # medians_avg_disp = df.groupby(['n_robots'])['avg_disp'].median().values
    # for xtick in ax1.get_xticks():
    #     ax1.text(xtick, medians_avg_disp[xtick] + 0.1, f'{medians_avg_disp[xtick]:.2f}', 
    #             horizontalalignment='center', size='small', color='black', weight='semibold')

    # # Create a secondary y-axis
    # ax2 = ax1.twinx()

    # # Plot the total time on the secondary y-axis
    # sns.boxplot(ax=ax2, x='n_robots', y='total_time', data=df, color=color_total_time)
    # ax2.set_ylabel('Rounds taken by all robots to reach goal', color=color_total_time)
    # ax2.set_ylim(0, max(df['total_time']) + 1)
    # sns.despine(ax=ax2, left=False)

    # # Annotate the boxplot with median values for total time
    # medians_total_time = df.groupby(['n_robots'])['total_time'].median().values
    # for xtick in ax2.get_xticks():
    #     ax2.text(xtick, medians_total_time[xtick] + 0.1, f'{medians_total_time[xtick]:.2f}', 
    #             horizontalalignment='center', size='small', color='black', weight='semibold')

    # # Show the combined figure
    # P.tight_layout()
    # P.show()




    # # Create the boxplots for time first
    # P.figure(figsize=(10, 6))
    # sns.boxplot(x='n_robots', y='time_first', data=df,color=color)
    # sns.despine()
    # P.ylabel('Rounds taken by first robot to reach goal')
    # P.xlabel('Number of Robots')
    # P.ylim(0, max(df['time_first']) + 1)
    # #P.title('Time First at Goal vs Number of Robots')
    # P.show()




    # print(f"Average displacement per robot: {avg_disp_per_robot}")

    # time_frst,totaltime = configuration.get_frst_and_total_time()
    # print(f"Time first robot entrance to goal: {time_frst}")
    # print("Total time to goal: ", totaltime)
    # configuration.visualise_sequence()

    # all left, 58
    # double deadend, 5811
    # 15*13


    #longdeadend, 5811


