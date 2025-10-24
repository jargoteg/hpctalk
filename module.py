import numpy as np
import copy
import random
from collections import deque
import heapq
import time
from functools import wraps
import statistics


direction_order = ['south', 'west', 'north', 'east']
direction_dict = {'south': 0, 'west': 1, 'north': 2, 'east': 3}
movement_list = [(0, -1), (-1, 0), (0, 1), (1, 0)]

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

class Module(object):
    """Class for all types of Module"""

    global_identifier = 1

    def __init__(self, coordinates):
        self.identifier = Module.global_identifier
        Module.global_identifier = Module.global_identifier + 1
        self._coordinates = coordinates
        self._type = None
        self.set_neighbour_coordinates()

    def set_neighbour_coordinates(self):
        self.neighbour_coordinates = {}
        self.neighbour_coordinates['south'] = (self._coordinates[0], self._coordinates[1]-1)
        self.neighbour_coordinates['west'] = (self._coordinates[0]-1, self._coordinates[1])
        self.neighbour_coordinates['north'] = (self._coordinates[0], self._coordinates[1]+1)
        self.neighbour_coordinates['east'] = (self._coordinates[0]+1, self._coordinates[1])
        #self.neighbour_coordinates['north-west'] = (self._coordinates[0]-1, self._coordinates[1]+1)
        #self.neighbour_coordinates['north-east'] = (self._coordinates[0]+1, self._coordinates[1]+1)
        #self.neighbour_coordinates['south-west'] = (self._coordinates[0]-1, self._coordinates[1]-1)
        #self.neighbour_coordinates['south-east'] = (self._coordinates[0]+1, self._coordinates[1]-1)

    def get_x_coord(self):
        return self._coordinates[0]

    def get_z_coord(self):
        return self._coordinates[1]

    def get_coordinates(self):
        return self._coordinates

    def set_coordinates(self, coordinates):
        self._coordinates = coordinates
        self.set_neighbour_coordinates()

    def get_type(self):
        return self._type

    def get_neighbour_coordinates(self):
        return self.neighbour_coordinates
    
    def get_manhattan_distance(self, coordinates):
        return abs(self._coordinates[0] - coordinates[0]) + abs(self._coordinates[1] - coordinates[1])
    
    def get_relative_position(self, coordinates):
        return (coordinates[0] - self._coordinates[0], coordinates[1] - self._coordinates[1])
    
    def get_communication_node(self,coordinates):
        return self._coordinates


class Wall_Module(Module):
    """Modules that are stationary in the structure"""

    def __init__(self, coordinates):
        super(Wall_Module, self).__init__(coordinates)
        self._type = 0
        self._center = None

    def get_identifier(self):
        return None
    
    def get_color(self):
        return None
    
    def set_center(self, center):
        self._center = center

    def get_center(self):
        return self._center


class Robot_Module(Module):
    """Modules to be removed"""

    def __init__(self, coords, com_mode, select_rule, mazesolver_mode, entrance, goal, central_map={}):
        super(Robot_Module, self).__init__(coords)
        self._type = 1 
        self.__last_direction = 3
        self._color = 'red'
        self._leader_prev_color = None
        self._leader_id = None
        self.oldLeader = None
        self.leader_direction = None
        self._follower_id = None
        self.distance_traveled = 0
        self.at_goal = False
        self.at_start = True
        self.active = True
        self.ready = False
        self.left_entrance = False
        self.desired_movement = None
        self.new_square = False
        self.activation_time = None
        self.deactivation_time = None
        self.__token = False
        self._old_coordinates = coords
        self.new_head = None
        self.select_rule = select_rule
        self.passed_head = False

        self.target_queue = deque()
        self.visited = set()
        self.map = {}  # Map of the maze, storing accessible directions for each node
        self.junctions = []  # Stack to remember junctions and unexplored directions
        self.visited.add((0, 0))
        self.current_position = (0, 0)
        self.target_position = (0, 0)

        self.central_map = central_map

        #Initialize sensed data
        # Initialize sensed data with leader information
        self.sensed_data = {
            "north": {"id": None, "type": None, "color": None, "leader_id": None, "follower_id": None, "at_goal": None},
            "east": {"id": None, "type": None, "color": None, "leader_id": None, "follower_id": None, "at_goal": None},
            "south": {"id": None, "type": None, "color": None, "leader_id": None, "follower_id": None, "at_goal": None},
            "west": {"id": None, "type": None, "color": None, "leader_id": None, "follower_id": None, "at_goal": None}
        }

        self.communication_data = {}

        #Hard coded behaviour set for a given experiment
        self.com_mode = com_mode # swarm or central or swarmngat_entrance
        self.select_rule = select_rule # headpriority or tailpriority
        self.maze_solver_mode = mazesolver_mode # wall_follow or tremaux
        self.entrance = entrance
        self.goal = goal

    def get_old_coordinates(self):
        return self._old_coordinates
    
    def set_old_coordinates(self):
        self._old_coordinates = self.get_coordinates()
    
    def get_args(self):
        return (self.com_mode, self.select_rule, self.maze_solver_mode, self.entrance, self.goal)
    
    def unactive_at_goal(self):
        if self.at_goal and self.active == False:
            return True
        return False
    
    def get_sensed_data(self):
        return self.sensed_data
    
    def get_token(self):
        return self.__token       
    
    def get_communication_data(self):
        return self.communication_data
    
    
    # def get_comm_leader_id(self):
    #     for id, attributes in self.communication_data.items():
    #         follower_stack = attributes["follower_id"]
    #         if follower_stack is None or follower_stack == []:
    #             print(f"Robot module {self.get_identifier()} has no follower stack")
    #             continue

    #         if attributes["follower_id"] == self.get_identifier():
    #             print(f"Robot module {self.get_identifier()} has leader {id}")
    #             return id

    #         ####Inherit
    #         # Check if the current module is part of the follower stack
    #         if isinstance(follower_stack, list) and self.get_identifier() in follower_stack:
    #             direction_to_leader = attributes["direction"]
    #             same_direction_agents = []
    #             is_top_of_stack = False
    #             for stack_agents in self.select_condition(follower_stack):
    #                 if stack_agents == self.get_identifier() and same_direction_agents == []:
    #                     is_top_of_stack = True
    #                 if stack_agents != self.get_identifier() and stack_agents in self.communication_data and self.communication_data[stack_agents].get("direction") == direction_to_leader:
    #                     same_direction_agents.append(stack_agents)

    #             if is_top_of_stack:
    #                 print(f"Robot module {self.get_identifier()} is on the top of the stack of agent {id}")
    #                 for same_direction_agent in same_direction_agents:
    #                     # Add them at the bottom of the stack
    #                     if self._follower_id is None:
    #                         self._follower_id = same_direction_agent
    #                     elif isinstance(self._follower_id, list):
    #                         self._follower_id.insert(0, same_direction_agent)
    #                     else:
    #                         self._follower_id = [same_direction_agent, self._follower_id]
    #                 print(f"Robot module {self.get_identifier()} added follower {same_direction_agents} to the stack")
    #                 return id
    #         ####Inherit
                
    #     print(f"Robot modulxe {self.get_identifier()} has no leader, follower stack {follower_stack}")
    #     return None


    # def get_comm_leader_id(self):
    #     for id, attributes in self.communication_data.items():
    #         follower_stack = attributes["follower_id"]
    #         if follower_stack is None or follower_stack == []:
    #             print(f"Robot module {self.get_identifier()} has no follower stack")
    #             continue

    #         if attributes["follower_id"] == self.get_identifier():
    #             print(f"Robot module {self.get_identifier()} has leader {id}")
    #             return id

    #         ####Inherit
    #         # Check if the current module is part of the follower stack
    #         if isinstance(follower_stack, list) and self.get_identifier() in follower_stack:
    #             direction_to_leader = attributes["direction"]
    #             same_direction_agents = []
    #             is_top_of_stack = False
    #             for stack_agents in self.select_condition(follower_stack):
    #                 if stack_agents == self.get_identifier() and same_direction_agents == []:
    #                     is_top_of_stack = True
    #                 if stack_agents != self.get_identifier() and stack_agents in self.communication_data and self.communication_data[stack_agents].get("direction") == direction_to_leader:
    #                     same_direction_agents.append(stack_agents)

    #             if is_top_of_stack:
    #                 print(f"Robot module {self.get_identifier()} is on the top of the stack of agent {id}")
    #                 for same_direction_agent in same_direction_agents:
    #                     # Add them at the bottom of the stack
    #                     if self._follower_id is None:
    #                         self._follower_id = same_direction_agent
    #                     elif isinstance(self._follower_id, list):
    #                         self._follower_id.insert(0, same_direction_agent)
    #                     else:
    #                         self._follower_id = [same_direction_agent, self._follower_id]
    #                 print(f"Robot module {self.get_identifier()} added follower {same_direction_agents} to the stack")
    #                 return id
    #         ####Inherit
                
    #     print(f"Robot modulxe {self.get_identifier()} has no leader, follower stack {follower_stack}")
    #     return None

    
    def append_follower(self, follower_id):
        print(f"Robot module {self.get_identifier()} appending follower {follower_id}")
        if self._follower_id is None:
            self._follower_id = follower_id
        elif isinstance(self._follower_id, list):
            self._follower_id.append(follower_id)
        else:
            self._follower_id = [self._follower_id, follower_id]

    def remove_follower(self, follower_id):
        print(f"Robot xmodule {self.get_identifier()} removing follower {follower_id}")
        if isinstance(self._follower_id, list):
            self._follower_id.remove(follower_id)
            if len(self._follower_id) == 1:
                self._follower_id = self._follower_id[0]
            elif len(self._follower_id) == 0:
                self._follower_id = None
        else:
            self._follower_id = None

    def keep_top_of_stack(self):
        print(f"Robot module {self.get_identifier()} keeping top of stack")
        if isinstance(self._follower_id, list) and self._follower_id: 
            self._follower_id = self._follower_id[-1]
            print(f"Robot modulex {self.get_identifier()} has follower {self._follower_id}")
    
    def received_token(self):
        for id, attributes in self.communication_data.items():
            if attributes["token"] == self.get_identifier():
                return id
        return False

    def adjacent_agents_at_direction(self, direction):
        if direction == "None":
            return erre
        agents = []
        for id, attributes in self.communication_data.items():
            if attributes["direction"] == direction_dict[direction] and attributes["distance"] == 1:
                agents.append(id)
        return agents
    
    def any_at_start(self,agents):
        for agent in agents:
            if self.communication_data[agent].get("at_start") == True:
                return True
        return False
    
    def adjacent_agents(self):
        agents = []
        for id, attributes in self.communication_data.items():
            if attributes["distance"] == 1:
                agents.append(id)
        return agents
    
    #def is_leader_dir_blocked_by_start_robots(self):
    
    def detect_head(self):
        # From communication data, identify if the head or "to be" head are in communication range.
        # If the head is in communication range, return the head's ID
        # If the head is not in communication range, return False
        for module_id, attribute in self.communication_data.items():
            # Head being passed
            #I just passed the token to another robot, I would be adjacent to it. So adjacent leader is head.
            if self.passed_head != False and self.passed_head != None:
                print(f"Robot {self.get_identifier()} just passed head to {self.passed_head}")
                return self.passed_head

            #another agent passed it
            if attribute.get("token") != False and attribute.get("token") != module_id:
                print(f"nnRobot {self.get_identifier()} sees that Robot module {module_id} passes token to {attribute.get('token')}")
                return attribute.get("token")
            
        # Get the head
#        for id, attributes in self.communication_data.items():
            if attribute.get("leader_id") is None:
                print(f"nnRobot {self.get_identifier()} sees that Robot module {module_id} is the head")
                return id
        return False


    
    def is_adjacent_to_head(self): #False if head is at goal
        leader_direction = self.communication_data[self._leader_id].get("direction")
        leader_at_start = self.communication_data[self._leader_id]["at_start"]
        modules_at_direction = self.adjacent_agents_at_direction(direction_order[leader_direction])
        head_neighbour = self.detect_head()
        adjacent_agents = self.adjacent_agents()

        if head_neighbour in adjacent_agents:
            print(f"oooRobot {self.get_identifier()} sees head robot {head_neighbour} at direction {leader_direction}")
            if self.communication_data[head_neighbour].get("at_goal") == True:
                print(f"Robot {self.get_identifier()} sees head robot {head_neighbour} at goal")
                return False
            return True

       
        # for module_id in self.communication_data:        
        # #check if there is a headship being passed
        #     if self.communication_data[module_id].get("token") != False and self.communication_data[module_id].get("token") != module_id:
        #         print(f"Robot {self.get_identifier()} sees that Robot module {module_id} passes token to {self.communication_data[module_id].get('token')}")
        #         new_hedad = self.communication_data[module_id].get("token")
        #         if new_hdead in modules_at_direction: #if the new head is in direction to leader
        #             print(f"++No move: Robot {self.get_identifier()} sees newhead robot {new_heasd} at direction {leader_direction}")
        #             return True
        # for module_id in modules_at_direction:
        #     if self.communication_data[module_id].get("token") != False and self.communication_data[module_id].get("token") != module_id:
        #         print(f"*-*-*-*-*- Robot {self.get_identifier()} saw that Robot module {module_id} passes token to {self.communication_data[module_id].get('token')}")
        #         return True

        #Checks for head that is not at goal
        # for module_id in modules_at_direction:
        #     if self.communication_data[module_id].get("leader_id") == None and self.communication_data[module_id].get("at_goal") == False:
        #         print(f"+++No move: +++++++Robot module {self.get_identifier()} sees head robot {module_id} not at goal")
        #         return True
        
        # if self._leader_id in modules_at_direction and leader_at_start == True:
        #     print(f"+++No move: Robot module {self.get_identifier()} has leader adjacent at start")
        #     return True
        print(f"Robot {self.get_identifier()} sees no head robot at direction {leader_direction}")
        return False
        for module_id in modules_at_direction:
            if self.communication_data[module_id].get("at_start") == True:
                print(f"Robot module {self.get_identifier()} has leader direction blocked by start robots")
                return True
        return False
        #check if there is a module at direction that is at start
        return False
    def is_leader_adjacent_at_start(self):
        leader_direction = self.communication_data[self._leader_id].get("direction")
        modules_at_direction = self.adjacent_agents_at_direction(direction_order[leader_direction])
        leader_at_start = self.communication_data[self._leader_id]["at_start"]
        #check if there is a module at direction that is at start
        

        # if self._leader_id in modules_at_direction:
        #     print(f"Robot module {self.get_identifier()} has leader adjacent at start")
        #     return True
        # return False
    
    def get_obstacle_module_at_direction(self, direction): #return the type of collidable objects at direction

        if self.sensed_data[direction]['type'] == 0: #If there is a wall
            return self.sensed_data[direction]['type']
        
        modules_at_direction = self.adjacent_agents_at_direction(direction)
        if len(modules_at_direction) == 0:
            return None
        
        if len(modules_at_direction) == 1:
            if self.communication_data[modules_at_direction[0]].get('at_goal') == True:# or self.communication_data[modules_at_direction[0]].get('at_start') == True:
                print(f"Robot module {self.get_identifier()} has a module at goal at direction {direction}")
                return None
            return self.sensed_data[direction]['type']
        
        if len(modules_at_direction) > 1:
            if self.communication_data[modules_at_direction[0]].get('at_goal') == True:
                print(f"Robot module {self.get_identifier()} has more than one module at goal at direction {direction}")
                return None
            return self.sensed_data[direction]['type']
    
    def get_module_at_direction(self, direction): #returns the type of the module at direction
        if self.sensed_data[direction]['at_goal']: #Module at goal is not considered an obstacle
            return None
        return self.sensed_data[direction]['type']
    
    def get_wall_module_at_direction(self, direction): #return the type of maze walls at direction (always 0)
        if self.sensed_data[direction]['type'] == 0:
            return self.sensed_data[direction]['type']
        return None
   

    def initialize_entrance_robots (self, configuration):
        seed = configuration._mazeobj.seed
        random.seed(seed)
        #move all robots to entrance
        if self.get_coordinates() != self.entrance:
            self.set_coordinates(self.entrance)
            self.set_old_coordinates()


    def unactive_agents_at_entrance(self):
        # Check all robots in communication data with distance 0, return a list of unactive agents at entrance
        unactive_agents = []
        for id, attributes in self.communication_data.items():
            if attributes["distance"] == 0 and attributes["left_entrance"] == False:
                unactive_agents.append(id)
        return unactive_agents
    
    
    # def recruit_follower(self):
    #     #print(f"Robot module {self.get_identifier()} recruiting!!!!!! follower")
    #     unactive_agents = self.unactive_agents_at_entrance()
    #     follower_ids = self._follower_id if isinstance(self._follower_id, list) else [self._follower_id]
    #     if unactive_agents and min(unactive_agents) not in follower_ids:
    #         print(f"recruit followerxx {min(unactive_agents)}")
    #         self.append_follower(min(unactive_agents))
    #         #remove any other agent in my follower list that is in that same direction
    #         if self._follower_id != None and isinstance(self._follower_id, list):
    #             for follower_i in self._follower_id:
    #                 if self.communication_data[follower_i].get("direction") == self.communication_data[min(unactive_agents)].get("direction"):
    #                     #self.remove_follower(follower_i)
    #                     print(f"Robot module unun {self.get_identifier()} removed follower {follower_i}")
    #         return
    #     if self._follower_id == None:
    #         red_robot_ids = []
    #         for direction in direction_order[self.__last_direction:] + direction_order[:self.__last_direction]:
    #             red_robot_id = self.get_red_robot_id_at_direction(direction)
    #             if red_robot_id is not None and red_robot_id != self._leader_id:
    #                 red_robot_ids.append(red_robot_id)
    #         if red_robot_ids:
    #             self._follower_id = min(red_robot_ids)

    # def find_matching_agents(self, desired_direction):
    #     matching_agents = []


    #     for agent_j, data in self.communication_data.items(): 
    #         follower_of_j = data.get("follower_id")
    #         leader_of_j = data.get("leader_id")
    #         if leader_of_j == self.get_identifier():
    #             direction_to_agent = self.communication_data[agent_j].get('direction')
    #             if direction_to_agent == desired_direction:
    #                 # Perform the necessary actions here
    #                 print(f"Agent {self.get_identifier()}: Agent exfollower {agent_j} matches the desired direction {desired_direction}")
    #                 matching_agents.append(agent_j)
            
    #         if follower_of_j:
    #             direction_to_agent = self.communication_data[agent_j].get('direction')
    #             if follower_of_j in self.communication_data:
    #                 direction_to_agent_follower = self.communication_data[follower_of_j].get('direction')
    #             else:
    #                 direction_to_agent_follower = None

    #             # Check if my follower's follower is active
    #             at_entrance_j = self.communication_data[agent_j].get('left_entrance', False) == False

    #             if follower_of_j in self.communication_data:
    #                 at_entrance_leader_j = self.communication_data[follower_of_j].get('left_entrance', False) == False

    #                 # If both at entrance, continue
    #                 if at_entrance_j and at_entrance_leader_j:
    #                     continue
             
    #             if (direction_to_agent == desired_direction and direction_to_agent_follower == desired_direction):
    #                 # Perform the necessary actions here
    #                 print(f"Agent {self.get_identifier()}: Agent {agent_j} and its follower {follower_of_j} match the desired direction {desired_direction}")
    #                 matching_agents.append(follower_of_j)
        
    #     return matching_agents


    # def recruit_follower(self):
    #     #print(f"Robot module {self.get_identifier()} recruiting!!!!!! follower")
    #     unactive_agents = self.unactive_agents_at_entrance()
    #     follower_ids = self._follower_id if isinstance(self._follower_id, list) else [self._follower_id]
    #     if unactive_agents and min(unactive_agents) not in follower_ids:
    #         print(f"recruit followerxx {min(unactive_agents)}")
    #         self.append_follower(min(unactive_agents))
    #         #remove any other agent in my follower list that is in that same direction
    #         if self._follower_id != None and isinstance(self._follower_id, list):
    #             for follower_i in self._follower_id:
    #                 if self.communication_data[follower_i].get("direction") == self.communication_data[min(unactive_agents)].get("direction"):
    #                     #self.remove_follower(follower_i)
    #                     print(f"Robot module unun {self.get_identifier()} removed follower {follower_i}")
    #         return
    #     if self._follower_id == None:
    #         red_robot_ids = []
    #         for direction in direction_order[self.__last_direction:] + direction_order[:self.__last_direction]:
    #             red_robot_id = self.get_red_robot_id_at_direction(direction)
    #             if red_robot_id is not None and red_robot_id != self._leader_id:
    #                 red_robot_ids.append(red_robot_id)
    #         if red_robot_ids:
    #             self._follower_id = min(red_robot_ids)

    # def find_matching_agents(self, desired_direction):
    #     matching_agents = []


    #     for agent_j, data in self.communication_data.items(): 
    #         follower_of_j = data.get("follower_id")
    #         leader_of_j = data.get("leader_id")
    #         if leader_of_j == self.get_identifier():
    #             direction_to_agent = self.communication_data[agent_j].get('direction')
    #             if direction_to_agent == desired_direction:
    #                 # Perform the necessary actions here
    #                 print(f"Agent {self.get_identifier()}: Agent exfollower {agent_j} matches the desired direction {desired_direction}")
    #                 matching_agents.append(agent_j)
            
    #         if follower_of_j:
    #             direction_to_agent = self.communication_data[agent_j].get('direction')
    #             if follower_of_j in self.communication_data:
    #                 direction_to_agent_follower = self.communication_data[follower_of_j].get('direction')
    #             else:
    #                 direction_to_agent_follower = None

    #             # Check if my follower's follower is active
    #             at_entrance_j = self.communication_data[agent_j].get('left_entrance', False) == False

    #             if follower_of_j in self.communication_data:
    #                 at_entrance_leader_j = self.communication_data[follower_of_j].get('left_entrance', False) == False

    #                 # If both at entrance, continue
    #                 if at_entrance_j and at_entrance_leader_j:
    #                     continue
             
    #             if (direction_to_agent == desired_direction and direction_to_agent_follower == desired_direction):
    #                 # Perform the necessary actions here
    #                 print(f"Agent {self.get_identifier()}: Agent {agent_j} and its follower {follower_of_j} match the desired direction {desired_direction}")
    #                 matching_agents.append(follower_of_j)
        
    #     return matching_agents
   
    def unactive_agents_at_entrance(self):
        # Check all robots in communication data with distance 0, return a list of unactive agents at entrance
        unactive_agents = []
        for id, attributes in self.communication_data.items():
            if attributes["distance"] == 0 and attributes["left_entrance"] == False:
                unactive_agents.append(id)
        return unactive_agents
    
    
    # def recruit_follower(self):
    #     #print(f"Robot module {self.get_identifier()} recruiting!!!!!! follower")
    #     unactive_agents = self.unactive_agents_at_entrance()
    #     follower_ids = self._follower_id if isinstance(self._follower_id, list) else [self._follower_id]
    #     if unactive_agents and min(unactive_agents) not in follower_ids:
    #         print(f"recruit followerxx {min(unactive_agents)}")
    #         self.append_follower(min(unactive_agents))
    #         #remove any other agent in my follower list that is in that same direction
    #         if self._follower_id != None and isinstance(self._follower_id, list):
    #             for follower_i in self._follower_id:
    #                 if self.communication_data[follower_i].get("direction") == self.communication_data[min(unactive_agents)].get("direction"):
    #                     #self.remove_follower(follower_i)
    #                     print(f"Robot module unun {self.get_identifier()} removed follower {follower_i}")
    #         return
    #     if self._follower_id == None:
    #         red_robot_ids = []
    #         for direction in direction_order[self.__last_direction:] + direction_order[:self.__last_direction]:
    #             red_robot_id = self.get_red_robot_id_at_direction(direction)
    #             if red_robot_id is not None and red_robot_id != self._leader_id:
    #                 red_robot_ids.append(red_robot_id)
    #         if red_robot_ids:
    #             self._follower_id = min(red_robot_ids)

    # def find_matching_agents(self, desired_direction):
    #     matching_agents = []


    #     for agent_j, data in self.communication_data.items(): 
    #         follower_of_j = data.get("follower_id")
    #         leader_of_j = data.get("leader_id")
    #         if leader_of_j == self.get_identifier():
    #             direction_to_agent = self.communication_data[agent_j].get('direction')
    #             if direction_to_agent == desired_direction:
    #                 # Perform the necessary actions here
    #                 print(f"Agent {self.get_identifier()}: Agent exfollower {agent_j} matches the desired direction {desired_direction}")
    #                 matching_agents.append(agent_j)
            
    #         if follower_of_j:
    #             direction_to_agent = self.communication_data[agent_j].get('direction')
    #             if follower_of_j in self.communication_data:
    #                 direction_to_agent_follower = self.communication_data[follower_of_j].get('direction')
    #             else:
    #                 direction_to_agent_follower = None

    #             # Check if my follower's follower is active
    #             at_entrance_j = self.communication_data[agent_j].get('left_entrance', False) == False

    #             if follower_of_j in self.communication_data:
    #                 at_entrance_leader_j = self.communication_data[follower_of_j].get('left_entrance', False) == False

    #                 # If both at entrance, continue
    #                 if at_entrance_j and at_entrance_leader_j:
    #                     continue
             
    #             if (direction_to_agent == desired_direction and direction_to_agent_follower == desired_direction):
    #                 # Perform the necessary actions here
    #                 print(f"Agent {self.get_identifier()}: Agent {agent_j} and its follower {follower_of_j} match the desired direction {desired_direction}")
    #                 matching_agents.append(follower_of_j)
        
    #     return matching_agents


    # def recruit_follower(self):
    #     #print(f"Robot module {self.get_identifier()} recruiting!!!!!! follower")
    #     unactive_agents = self.unactive_agents_at_entrance()
    #     follower_ids = self._follower_id if isinstance(self._follower_id, list) else [self._follower_id]
    #     if unactive_agents and min(unactive_agents) not in follower_ids:
    #         print(f"recruit followerxx {min(unactive_agents)}")
    #         self.append_follower(min(unactive_agents))
    #         #remove any other agent in my follower list that is in that same direction
    #         if self._follower_id != None and isinstance(self._follower_id, list):
    #             for follower_i in self._follower_id:
    #                 if self.communication_data[follower_i].get("direction") == self.communication_data[min(unactive_agents)].get("direction"):
    #                     #self.remove_follower(follower_i)
    #                     print(f"Robot module unun {self.get_identifier()} removed follower {follower_i}")
    #         return
    #     if self._follower_id == None:
    #         red_robot_ids = []
    #         for direction in direction_order[self.__last_direction:] + direction_order[:self.__last_direction]:
    #             red_robot_id = self.get_red_robot_id_at_direction(direction)
    #             if red_robot_id is not None and red_robot_id != self._leader_id:
    #                 red_robot_ids.append(red_robot_id)
    #         if red_robot_ids:
    #             self._follower_id = min(red_robot_ids)

    # def find_matching_agents(self, desired_direction):
    #     matching_agents = []


    #     for agent_j, data in self.communication_data.items(): 
    #         follower_of_j = data.get("follower_id")
    #         leader_of_j = data.get("leader_id")
    #         if leader_of_j == self.get_identifier():
    #             direction_to_agent = self.communication_data[agent_j].get('direction')
    #             if direction_to_agent == desired_direction:
    #                 # Perform the necessary actions here
    #                 print(f"Agent {self.get_identifier()}: Agent exfollower {agent_j} matches the desired direction {desired_direction}")
    #                 matching_agents.append(agent_j)
            
    #         if follower_of_j:
    #             direction_to_agent = self.communication_data[agent_j].get('direction')
    #             if follower_of_j in self.communication_data:
    #                 direction_to_agent_follower = self.communication_data[follower_of_j].get('direction')
    #             else:
    #                 direction_to_agent_follower = None

    #             # Check if my follower's follower is active
    #             at_entrance_j = self.communication_data[agent_j].get('left_entrance', False) == False

    #             if follower_of_j in self.communication_data:
    #                 at_entrance_leader_j = self.communication_data[follower_of_j].get('left_entrance', False) == False

    #                 # If both at entrance, continue
    #                 if at_entrance_j and at_entrance_leader_j:
    #                     continue
             
    #             if (direction_to_agent == desired_direction and direction_to_agent_follower == desired_direction):
    #                 # Perform the necessary actions here
    #                 print(f"Agent {self.get_identifier()}: Agent {agent_j} and its follower {follower_of_j} match the desired direction {desired_direction}")
    #                 matching_agents.append(follower_of_j)
        
    #     return matching_agents

    def select_condition(self, candidates):
        if self.select_rule == 'min':
            return min(candidates)
        elif self.select_rule == 'max':
            return max(candidates)
        elif self.select_rule == 'median':
            return statistics.median_low(candidates)
        # elif self.select_rule == 'energy':

        elif self.select_rule == 'rornot':
            # Step 1: Identify agents in the current node (i.e., direction is None)
            candidates_in_same_node = [self.get_identifier()] + [
            agent_id for agent_id, attributes in self.communication_data.items()
            if attributes["direction"] is None
            ]

            # Step 2: Find the agent with the smallest ID among those in the current node
            if candidates_in_same_node:
                smallest = min(candidates_in_same_node)
                
                # Step 3: Set the agent with the smallest ID as ready
                if smallest == self.get_identifier():
                    self.ready = True
                    print(f"Robot module {self.get_identifier()} is ready")
            
            # Step 4: Filter the agents who are either ready or have the smallest ID
            ready_candidates = [
                id for id in candidates
                if (id == self.get_identifier() and self.ready) or 
                (id in self.communication_data and self.communication_data[id]["ready"] is True) or 
                smallest == id
            ]
            if ready_candidates:
                print(f"Robot module {self.get_identifier()} has ready candidates {ready_candidates}")
                return max(ready_candidates)
            return self._leader_id

    
    def select_solver(self):
        if self.maze_solver_mode == 'wall_follower':
            return self.empty_maze_wall_follow()
        elif self.maze_solver_mode == 'bfs':
            return self.bfs_maze_solver()
        elif self.maze_solver_mode == 'random':
            return self.random_maze_solver()
        elif self.maze_solver_mode == 'tremaux':
            return self.tremaux_maze_solver()
        
    def get_solver_variables(self,senders_id):
        if self.maze_solver_mode == 'bfs':
            state = self.communication_data[senders_id].get("packed_state")
            return self.unpack_state(state)

    @timeit
    def followers_decide(self): #new variant
        if self._leader_id == None:
            print(f"*************Robot module {self.get_identifier()} at {self.get_coordinates()} is the head, has no leader")
            desired_direction = self.select_solver()
            self.set_last_direction(desired_direction)
            head_candidates = self.competing_agents(desired_direction)
            #remove ones with direction None
            #head_candidates = [agent_id for agent_id in head_candidates if self.communication_data[agent_id].get("direction") != None]
            if head_candidates == []:
                self.mustmove = True
                print(f"Robot module {self.get_identifier()} has no head candidates")
            else:
                print(f"Robot module {self.get_identifier()} has head candidates {head_candidates}")
                self.new_head = self.select_condition(head_candidates)
                self.set_token(self.new_head)
                self.mustmove = False
                
                print(f"Robot module {self.get_identifier()} will pass head to follower {self.new_head} - {self._leader_id}")

        else:
            # if self.get_token() != False:
            #     self.passed_head = copy.deepcopy(self.get_token())
            # else:
            #     self.passed_head = False
            self.set_token(False)
            self.clear_bfs_state()
            self.oldLeader = copy.copy(self._leader_id)
            self.resolve_leader_conflicts()

    def resolve_leader_conflicts(self):
        direction_to_leader = self.communication_data[self._leader_id].get("direction")
        competing_agents = self.competing_agents(direction_to_leader)
        # if direction_to_leader == None:
        #     return
        if direction_to_leader != None:
            adjacent_agents_to_dir = self.adjacent_agents_at_direction(direction_order[direction_to_leader])
        else:
            adjacent_agents_to_dir = []
        #check if leader is at start node
        leader_at_start = self.communication_data[self._leader_id].get("at_start")

        if leader_at_start == False and self.any_at_start(adjacent_agents_to_dir):
            self._leader_id = self.select_condition(competing_agents)
            return

        competing_agents.append(self.get_identifier())
        print(f"Robot module {self.get_identifier()} with leader {self._leader_id} competing agents {competing_agents}")
        if self.select_condition(competing_agents) == self.get_identifier():
            self._leader_id = self._leader_id
            print(f"Robot module {self.get_identifier()} kept leader {self._leader_id}")
        else:
            self._leader_id = self.select_condition(competing_agents)
            print(f"Robot module {self.get_identifier()} changed leader to {self._leader_id}")
    

    def competing_agents(self, direction):
        #check if adjacent agent is at start.
        # if direction != None:
        #     adjacent_agents_to_dir = self.adjacent_agents_at_direction(direction_order[direction])
        # else:
        #     adjacent_agents_to_dir = []
        agents = []
        # if self.any_at_start(adjacent_agents_to_dir):
        #     for id, attributes in self.communication_data.items():
        #         if id != self._leader_id and attributes["at_start"] == True:
        #             agents.append(id)
        # else:
        for id, attributes in self.communication_data.items():
            leader_of_id = attributes.get("leader_id")
            if leader_of_id == self.get_identifier() and self.at_start == True:
                leader_at_start = True
            elif leader_of_id in self.communication_data:
                leader_at_start = self.communication_data[leader_of_id].get("at_start")
            else:
                leader_at_start = False
            if (attributes["at_start"] != True or leader_at_start != True) and (id != self._leader_id or attributes["direction"] == None) and (attributes["direction"] == direction or attributes["direction"] == None) and attributes["at_goal"] == False:
                agents.append(id)    
        return agents


    def activate(self):
        print(f"Robot module {self.get_identifier()} is activated")
        self.active = True

    def deactivate(self):
        print(f"xxxxxxRobot module {self.get_identifier()} is deactivated")
        self.active = False

    def reached_goal(self):
        self.at_goal = True
        #self._leader_id = None
        #self._follower_id = None

    def set_token(self,token):
        self.__token = token
    
    def set_last_direction(self, last_direction):
        self.__last_direction = last_direction

    def get_last_direction(self):
        return self.__last_direction
    
    def get_identifier(self):
        return self.identifier
    
    def set_identifier(self, identifier):
        self.identifier = identifier

    def get_follower_id(self):
        return self._follower_id
    
    def get_leader_id(self):
        return self._leader_id
    
    def get_color(self):
        return self._color
    
    def move(self):
        print(f"Robot ID: {self.get_identifier()}, leader_id {self._leader_id}")
        # Update colors
        # Color dependant movement
        if self._leader_id == None:
            self._color = 'green'
            must_move = False
            if self.mustmove == True:
                must_move = True
        elif self._leader_id != None:
            must_move = self.follower_move()
            self._color = 'yellow'
        elif self._leader_id != None:
            must_move = False
            self._color = 'yellow'
        else:
            must_move = False
            self._color = 'red'
        
        # if self.at_goal:
        #     self.deactivate()
        #follower_close_enough = self.check_follower_distance(configuration) #TODO: make sure this is correct.
        if must_move and not self.at_goal and self.active:
            self.desired_movement = movement_list[self.__last_direction]
            new_x_coord = self._coordinates[0] + movement_list[self.__last_direction][0]
            new_z_coord = self._coordinates[1] + movement_list[self.__last_direction][1]

            if self.get_coordinates() != (new_x_coord, new_z_coord):
                self.distance_traveled += 1
            self.set_coordinates((new_x_coord, new_z_coord))
            if self.get_coordinates() == self.entrance:
                self.at_start = True
            else:
                self.at_start = False
            if self.get_coordinates() != self.entrance:
                self.left_entrance = True
            if self.get_coordinates() == self.goal:
                self.reached_goal()
                return True
            return False

    def log_leader_color(self, configuration):
        if self._leader_id != None:
            self._leader_prev_color = configuration.module_with_identifier(self._leader_id).get_color()
        else:
            self._leader_prev_color = None


    def empty_maze_wall_follow(self):
        side = 1 # 1 for left, -1 for right

        if self.get_wall_module_at_direction(direction_order[(self.__last_direction-1*side) % 4]) == None: 
            #if there is no module in the direction to the left of the last direction
            desired_direction = ((self.__last_direction - 1*side) % 4)
            return desired_direction

        # if there is not a module to the front
        elif self.get_wall_module_at_direction(direction_order[self.__last_direction]) == None:
            # if there is no module in the last direction, continue in the same direction
            desired_direction = self.__last_direction
            return desired_direction
     
        # if there is no module to the right of the last dir
        elif self.get_wall_module_at_direction(direction_order[(self.__last_direction+1*side) % 4]) == None:
            # if there is no module in the direction to the right of the last direction, change direction to the right
            desired_direction = ((self.__last_direction + 1*side) % 4)
            return desired_direction
        
        elif self.get_wall_module_at_direction(direction_order[(self.__last_direction+2*side) % 4]) == None:
            # if there is no module in the direction opposite of the last direction, change direction to the opposite
            desired_direction = ((self.__last_direction + 2*side) % 4)
            return desired_direction

        return False
    

    def astar_move(self):
        if not hasattr(self, 'astar_path'):
            self.current_position = self.get_coordinates()
            self.target_coord = self.goal
            self.map = self.central_map
            print(f"Robot module {self.get_identifier()}, is currently at {self.current_position} and has target {self.target_coord}")
            print(f"Robot module {self.get_identifier()} has map {self.map}")
            self.astar_path = self.a_star_search(self.current_position, self.target_coord)
            print(f"Robot module {self.get_identifier()} has astar path {self.astar_path}")
 
        communication_data = self.get_communication_data()

        nongoal_agents = {
            agent_id: attributes
            for agent_id, attributes in communication_data.items()
            if not attributes["at_goal"] and attributes["distance"] == 1 #id there is no id priority, deadlocks were happening
        } 
        
        
        stacked_agents = [
            agent_id for agent_id, attributes in communication_data.items()
            if attributes["direction"] == None
        ]

        if stacked_agents: #decides which agent leave start node first
            #check if there is one with a lower id
            if min(stacked_agents) > self.get_identifier():
                must_move = True
            else:
                must_move = False
                return False
        else:
            must_move = True

        if self.astar_path and len(self.astar_path) > 1 and must_move:
            next_position = self.astar_path[1]
            print(f"Robot module {self.get_identifier()} want to move to {next_position}, its current position is {self.current_position}")
            for i, direction in enumerate(direction_order):
                if (self.current_position[0] + movement_list[i][0], self.current_position[1] + movement_list[i][1]) == next_position:
                    #check if there is a module in the direction of the next position
                    # if any(attributes["direction"] == direction for attributes in nongoal_agents.values()):
                    #     must_move = False

                    if self.get_module_at_direction(direction) != None:
                        must_move = False
                    else:
                        self.current_position = next_position
                        #print(f"Moved towards node at {target_position}, Current Position: {self.current_position}")
                        desired_direction =  direction_dict[direction]
                        #pop the first element of the path
                        self.astar_path.pop(0)
                        self.set_last_direction(desired_direction)
                        print(f"Robot module {self.get_identifier()} want to move to {next_position} in direction {desired_direction}")
                
        if self.at_goal:
            self.deactivate()
        
        if must_move and not self.at_goal and self.active:
            self.desired_movement = movement_list[self.__last_direction]
            new_x_coord = self._coordinates[0] + movement_list[self.__last_direction][0]
            new_z_coord = self._coordinates[1] + movement_list[self.__last_direction][1]

            if self.get_coordinates() != (new_x_coord, new_z_coord):
                self.distance_traveled += 1
            self.set_coordinates((new_x_coord, new_z_coord))
            if self.get_coordinates() != self.entrance:
                self.left_entrance = True
            if self.get_coordinates() == self.goal:
                self.reached_goal()
                return True
            return False

    @timeit
    def global_uncoordinated_move(self):
        last_direction = self.get_last_direction()
        # Initialize the local map
        if not hasattr(self, 'personal_map'):
            self.personal_map = {}  # Map of the maze, storing accessible directions for each node
            self.global_map = {} # update from self and others movements
            self.map = {}
            self.agentcurrent_position = (0, 0)
            self.visited_set = set()
            self.goal_position = None
            self.goal_found: bool = False
            last_direction = None
            #self.init_position()

        self.init_position()
        #self.sync_global_map()
        self.visited_set.add(self.agentcurrent_position) #add current position to visited_set
        #print(f"Robot module {self.get_identifier()} has visited_set {self.visited_set}, current position {self.agentcurrent_position}")
        #check if goal found
        for agent_id, attributes in self.communication_data.items():
            state = self.communication_data[agent_id].get("packed_state")
            at_goal = self.communication_data[agent_id].get("at_goal")

            if state == False: #only relevant at k=0
                continue
            self.unpack_from_others(state) #unpack data to update global map, also goal_found

            if at_goal:
                print(f"Robot module {self.get_identifier()} has goal found")
                self.goal_found = True
                for key, value in self.personal_map.items():
                    for jkey, jvalue in value.items():
                        if jvalue[0] == None:
                            if key not in self.map:
                                self.map[key] = [jkey]
                            else:
                                self.map[key].append(jkey)
                for key, value in self.others_personal_map.items():
                    for jkey, jvalue in value.items():
                        if jvalue[0] == None:
                            if key not in self.map:
                                self.map[key] = [jkey]
                            else:
                                if jkey not in self.map[key]:
                                    self.map[key].append(jkey)
                self.goal_position = self.others_current_position
                # if self.goal_position not in self.map:
                #     print(f"Robot module {self.get_identifier()} has goal position {self.goal_position} not in map")
                #     #change goal position to an adjacent node that is in the map
                #     for direction in direction_order:
                #         new_position = (self.goal_position[0] + movement_list[direction_dict[direction]][0], self.goal_position[1] + movement_list[direction_dict[direction]][1])
                #         if new_position in self.map:
                #             self.goal_position = new_position
                #             break
                    
                desired_direction = self.get_direction_to_move_toward(self.goal_position, self.agentcurrent_position)
                self.set_last_direction(desired_direction)
                break
            #Get dead end data from other agents
            others_prev_possition = (self.others_current_position[0] - movement_list[self.others_desired_direction][0], self.others_current_position[1] - movement_list[self.others_desired_direction][1])
            for positions in self.others_personal_map:
                if positions not in self.others_personal_map:
                    continue
                if positions not in self.global_map:
                    self.global_map[positions] = {}
                for key, value in self.others_personal_map[positions].items():
                    if key not in self.global_map[positions]:
                        self.global_map[positions][key] = value

                    if value[0] == None and value[1] == 0:
                        self.global_map[positions][key][1] = 0
                    elif value[0] == None and value[1] == 0.5:
                        self.global_map[positions][key][1] = 0.5
                        #print(f"Got info! Robot module {self.get_identifier()} has visited_set {positions}, setting value to {self.global_map[positions][key][1]}")

        # # Initialize the map entry for the current position if it doesn't exist
        # if self.agentcurrent_position not in self.personal_map:
        #     print(f"Robot module {self.get_identifier()} first time at {self.agentcurrent_position}")
        #     self.personal_map[self.agentcurrent_position] = {
        #         "north": [self.get_wall_module_at_direction("north"),1],
        #         "east": [self.get_wall_module_at_direction("east"),1],
        #         "south": [self.get_wall_module_at_direction("south"),1],
        #         "west": [self.get_wall_module_at_direction("west"),1]
        #     } # None if there is no wall, 0 if there is a wall. Second value is always initially 1

        #check if any of those directions are in visited_set
        #print(f"Robot module {self.get_identifier()} has personal map {self.personal_map[self.agentcurrent_position]}")
        for direction in self.personal_map[self.agentcurrent_position]:
            if self.personal_map[self.agentcurrent_position][direction][0] == None: #if there is no wall

                new_position = (self.agentcurrent_position[0] + movement_list[direction_dict[direction]][0], self.agentcurrent_position[1] + movement_list[direction_dict[direction]][1])
                #print(f"Robot module {self.get_identifier()} could want to move to {new_position} from current position {self.agentcurrent_position}, direction {direction}")
                if new_position in self.visited_set and self.personal_map[self.agentcurrent_position][direction][1] != 0 and self.global_map[self.agentcurrent_position][direction][1] != 0:
                    #print(f"Robot module {self.get_identifier()} hasdd visited_set {self.personal_map[self.agentcurrent_position][direction][1]}")
                    self.personal_map[self.agentcurrent_position][direction][1] = min(0.5, self.personal_map[self.agentcurrent_position][direction][1])
                    print(f"eeRobot module {self.get_identifier()} at {self.agentcurrent_position} has visited_set {new_position}, setting value to {self.personal_map[self.agentcurrent_position][direction][1]}")

        must_move = True
        if self.goal_found != True:
            #decide where to move
            desired_direction = self.check_path()
   
        #check if moving to somewhere I have been
        if desired_direction != None:
            new_position = (self.agentcurrent_position[0] + movement_list[desired_direction][0], self.agentcurrent_position[1] + movement_list[desired_direction][1])
            if new_position in self.visited_set:
                direction = direction_order[(desired_direction+2)%4]
                self.personal_map[new_position][direction][1] = 0
                #print(f"Robot module {self.get_identifier()} has visited_set {new_position}, setting value to {self.personal_map[self.agentcurrent_position][direction][1]}")

            for agent_id, attributes in self.communication_data.items():
                if self.communication_data[agent_id].get("direction") == desired_direction and self.communication_data[agent_id].get("distance") == 1 and self.communication_data[agent_id].get("at_goal") == False:
                    must_move = False
                    #print(f"Robot module {self.get_identifier()} has to wait for agent {agent_id}")
                    break

            if must_move:
                #update the global for the direction in the current position
                #print(f"Robot module {self.get_identifier()} will move to {new_position}, from {self.agentcurrent_position}")
                #print(f"Robot module {self.get_identifier()} has global map at {self.agentcurrent_position}; {self.global_map[self.agentcurrent_position]}")
                if self.personal_map[self.agentcurrent_position][direction_order[desired_direction]][1] == 1:
                    self.personal_map[self.agentcurrent_position][direction_order[desired_direction]][1] = 0.5
                    #print(f"Robot module {self.get_identifier()} will move in dir from {self.agentcurrent_position}, setting value to {self.global_map[self.agentcurrent_position][direction_order[desired_direction]][1]}")
                #print(f"Robot module {self.get_identifier()} at {self.agentcurrent_position} has global map {self.global_map[self.agentcurrent_position]}")
            if self.goal_found != True:
                self.set_last_direction(desired_direction)
            
            #check if will collide with other agents


        
        if self.at_goal:
            self.deactivate()

        
        if must_move and not self.at_goal and self.active:
            self.desired_movement = movement_list[self.__last_direction]
            new_x_coord = self._coordinates[0] + movement_list[self.__last_direction][0]
            new_z_coord = self._coordinates[1] + movement_list[self.__last_direction][1]
            if self.get_coordinates() != (new_x_coord, new_z_coord):
                self.distance_traveled += 1

            #print(f"Robot module {self.get_identifier()} will move to {new_x_coord, new_z_coord}, from {self.get_coordinates()}")
            self.set_coordinates((new_x_coord, new_z_coord))
            #calculate the current position with respect to the entrance node
            self.agentcurrent_position = (new_x_coord - self.entrance[0], new_z_coord - self.entrance[1])
            if self.get_coordinates() != self.entrance:
                self.left_entrance = True
            if self.get_coordinates() == self.goal:
                #add to personal map the goal position
                self.personal_map[self.agentcurrent_position] = {direction_order[(self.__last_direction+2)%4]: [None, 1]}
                self.reached_goal()
                return True
            return False


        # # Update the global map
        # self.global_map[self.agentcurrent_position] = self.sensed_data

    def init_position(self):
        if self.agentcurrent_position not in self.personal_map:
            #print(f"Robot module {self.get_identifier()} first time at {self.agentcurrent_position}")
            self.personal_map[self.agentcurrent_position] = {
                "north": [self.get_wall_module_at_direction("north"),1],
                "east": [self.get_wall_module_at_direction("east"),1],
                "south": [self.get_wall_module_at_direction("south"),1],
                "west": [self.get_wall_module_at_direction("west"),1]
            } # None if there is no wall, 0 if there is a wall. Second value is always initially 1
            self.map_to_pass = self.personal_map[self.agentcurrent_position]
            #add to global map
            if self.agentcurrent_position not in self.global_map:
                self.global_map[self.agentcurrent_position] = copy.deepcopy(self.personal_map[self.agentcurrent_position])

    def sync_global_map(self):
        #add all data from personal map not in global map
        for key, value in self.personal_map.items():
            if key in self.global_map:
                self.global_map[key] = value

    
    def check_path(self):
        #make an array with the keys where the value is None, and organize by the higher second value.
        #if there is a tie, choose the one with the highest value in the personal map
        direction_options = []
        print(f"Robot module {self.get_identifier()} at {self.agentcurrent_position} has personal map {self.personal_map[self.agentcurrent_position]}")
        print(f"Robot module {self.get_identifier()} has global map {self.global_map[self.agentcurrent_position]}")
        print(f"visited_set {self.visited_set}")
        for key, value in self.personal_map[self.agentcurrent_position].items():
            if self.global_map[self.agentcurrent_position][key][0] == None and self.global_map[self.agentcurrent_position][key][1] == 0: #deadend
                direction_options.append((key, 0))
                continue


            if value[0] == None: #if there is no wall
                print(f"Robot module {self.get_identifier()} has value {value} at {key}")
                #print(f"Robot module {self.get_identifier()} has global map {self.global_map[self.agentcurrent_position]}")
                #direction_options.append((key, value[1]))
                if value[1] == 1 and self.global_map[self.agentcurrent_position][key][1] == 1:# Noone been to this node
                    direction_options.append((key, 1))
                elif value[1] == 1 and self.global_map[self.agentcurrent_position][key][1] == 0.5: #someone has been. not me
                    direction_options.append((key, 0.6))
                elif value[1] == 0: #I have been to this node, and it is a deadend
                    direction_options.append((key, 0))
                else:
                    direction_options.append((key, value[1]))
                    
                print(f"Robot module {self.get_identifier()} has direction options {direction_options}")

        if direction_options:

            # direction_options.sort(key=lambda x: x[1], reverse=True)
            # print(f"Robot module {self.get_identifier()} has direction options {direction_options}, desired direction {direction_options[0][0]}")
            # print(f"Robot module {self.get_identifier()} has personal map {self.personal_map[self.agentcurrent_position]}")
            # return direction_dict[direction_options[0][0]]
            direction_options.sort(key=lambda x: x[1], reverse=True)
            max_value = direction_options[0][1]
            max_directions = [direction for direction, value in direction_options if value == max_value]
            selected_direction = random.choice(max_directions)
            #print(f"Robot module {self.get_identifier()} has direction options {direction_options}, selected direction {selected_direction}")
            #print(f"Robot module {self.get_identifier()} has personal map {self.personal_map[self.agentcurrent_position]}")
            return direction_dict[selected_direction]


    def uncoordinated_move(self):
        communication_data = self.get_communication_data()
        nongoal_nonsuperior_agents = {
            agent_id: attributes
            for agent_id, attributes in communication_data.items()
            if not attributes["at_goal"] and (agent_id > self.get_identifier() or attributes["distance"] == 1) #id there is no id priority, deadlocks were happening
        }
        stacked_agents = [
            agent_id for agent_id, attributes in communication_data.items()
            if attributes["direction"] == None
        ]

        if stacked_agents: #decides which agent leave start node first
            #check if there is one with a lower id
            if min(stacked_agents) > self.get_identifier():
                must_move = True
            else:
                must_move = False
                return False
        else:
            must_move = True

        side = 1 # 1 for left, -1 for right

        if self.get_wall_module_at_direction(direction_order[(self.__last_direction-1*side) % 4]) == None and not any(attributes["direction"] == (self.__last_direction-1*side) % 4 for attributes in nongoal_nonsuperior_agents.values()):
            #if there is no module in the direction to the left of the last direction
            desired_direction = ((self.__last_direction - 1*side) % 4)
            #return desired_direction

        # if there is not a module to the front
        elif self.get_wall_module_at_direction(direction_order[self.__last_direction]) == None and not any(attributes["direction"] == self.__last_direction for attributes in nongoal_nonsuperior_agents.values()):
            # if there is no module in the last direction, continue in the same direction
            desired_direction = self.__last_direction
            #return desired_direction
     
        # if there is no module to the right of the last dir
        elif self.get_wall_module_at_direction(direction_order[(self.__last_direction+1*side) % 4]) == None and not any(attributes["direction"] == (self.__last_direction+1*side) % 4 for attributes in nongoal_nonsuperior_agents.values()):
            # if there is no module in the direction to the right of the last direction, change direction to the right
            desired_direction = ((self.__last_direction + 1*side) % 4)
            #return desired_direction
        
        elif self.get_wall_module_at_direction(direction_order[(self.__last_direction+2*side) % 4]) == None and not any(attributes["direction"] == (self.__last_direction+2*side) % 4 for attributes in nongoal_nonsuperior_agents.values()):
            # if there is no module in the direction opposite of the last direction, change direction to the opposite
            desired_direction = ((self.__last_direction + 2*side) % 4)

        else:
            desired_direction = self.__last_direction #if blocked from all sides, do not move
            must_move = False

        self.set_last_direction(desired_direction)
        if self.at_goal:
            self.deactivate()

        if must_move and not self.at_goal and self.active:
            self.desired_movement = movement_list[self.__last_direction]
            new_x_coord = self._coordinates[0] + movement_list[self.__last_direction][0]
            new_z_coord = self._coordinates[1] + movement_list[self.__last_direction][1]

            if self.get_coordinates() != (new_x_coord, new_z_coord):
                self.distance_traveled += 1
            self.set_coordinates((new_x_coord, new_z_coord))

            if self.get_coordinates() != self.entrance:
                self.left_entrance = True
            if self.get_coordinates() == self.goal:
                self.reached_goal()
                return True
            return False

    
    def random_maze_solver(self):
        available_directions = []
        for direction in range(4):
            if self.get_wall_module_at_direction(direction_order[direction]) is None:
                
                available_directions.append(direction)

        if available_directions:
            desired_direction = random.choice(available_directions)
            return desired_direction

        return False
    
    def pack_state(self):
        state = {
            'target_queue': list(self.target_queue),
            'visited': list(self.visited),
            'map': self.map,
            'junctions': self.junctions,
            'current_position': self.current_position,
            'target_position': self.target_position
        }
        return state
    
    def pack_to_others(self):
        if not hasattr(self, 'personal_map'):
            return False
        state = {
            'map_updates': self.map_to_pass,
            'goal_found': self.goal_found,
            'current_position': self.agentcurrent_position,
            'personal_map': self.personal_map,
            'desired_direction': self.__last_direction
        }
        return state

    def unpack_state(self, state):
        self.target_queue = deque(state['target_queue'])
        self.visited = set(state['visited'])
        self.map = state['map']
        self.junctions = state['junctions']
        self.current_position = state['current_position']
        self.target_position = state['target_position']

    def unpack_from_others(self, state):
        if state is False:
            return
        self.others_new_map_data = state['map_updates']
        self.goal_found = state['goal_found']
        self.others_current_position = state['current_position']
        self.others_desired_direction = state['desired_direction']
        self.others_personal_map = state['personal_map']
        
    def clear_bfs_state(self):
        self.target_queue = deque()
        self.visited = set()
        self.map = {}  # Map of the maze, storing accessible directions for each node
        self.junctions = []  # Stack to remember junctions and unexplored directions
        self.visited.add((0, 0))
        self.current_position = (0, 0)
        self.target_position = (0, 0)

    def bfs_maze_solver(self):

        # direction_order = ['south', 'west', 'north', 'east']
        # direction_dict = {'south': 0, 'west': 1, 'north': 2, 'east': 3}
        # movement_list = [(0, -1), (-1, 0), (0, 1), (1, 0)]

        # Initialize the BFS queue and visited set if they haven't been initialized yet
        if not hasattr(self, 'target_queue'):
            self.target_queue = deque()
            self.visited = set()
            self.map = {}  # Map of the maze, storing accessible directions for each node
            self.junctions = []  # Stack to remember junctions and unexplored directions
            self.visited.add((0, 0))
            self.current_position = (0, 0)
            self.target_position = (0, 0)
        #print (f"Current Position: {self.current_position}, queue: {self.target_queue}, visited: {self.visited}")
        if self.target_position == self.current_position and len(self.target_queue) == 0:
            valid_positions = self.add_valid_directions()

            if len(valid_positions) > 1:
                #select one as target, the rest add to target_queue
                self.target_position = valid_positions[0]
                for new_position in valid_positions[1:]:
                    self.target_queue.append(new_position)
                    #print(f"Adding {new_position} to queue")

            elif len(valid_positions) == 1:
                self.target_position = valid_positions[0]

            #move towards target
            #print(f"Moving towards target {self.target_position}, Current Position: {self.current_position}")
            return self.get_direction_to_move_toward(self.target_position, self.current_position)

        elif self.target_position != self.current_position:
            # Continue moving towards the target
            #print(f"Moving towards target {self.target_position}, Current Position: {self.current_position}")
            return self.get_direction_to_move_toward(self.target_position, self.current_position)
        elif len(self.target_queue) > 0:
            #get the next target from the queue
            self.target_position = self.target_queue.popleft()
            valid_positions = self.add_valid_directions()
            if len(valid_positions) > 0:
                for new_position in valid_positions:
                    self.target_queue.append(new_position)
                    #print(f"Adding {new_position} to queue")

            #print(f"got form queue: Moving towards target {self.target_position}, Current Position: {self.current_position}")
            return self.get_direction_to_move_toward(self.target_position, self.current_position)

    def add_valid_directions(self):
        #print(f"Target Position reached: {self.target_position}")
        valid_positions = []
        
        # Initialize the map entry for the current position if it doesn't exist
        if self.current_position not in self.map:
            self.map[self.current_position] = []
        
        for i, direction in enumerate(direction_order):
            wall_check = self.get_wall_module_at_direction(direction)
            #print(f"Checking direction {direction}: {'No wall' if wall_check is None else 'Wall'}")

            # Check if there's no wall in the given direction
            if wall_check is None:
                # Calculate the new position based on the movement_list
                new_position = (self.current_position[0] + movement_list[i][0], self.current_position[1] + movement_list[i][1])

                #print(f"New Position for {direction}: {new_position}")

                # Only consider the new position if it hasn't been visited yet
                if new_position not in self.visited:
                    valid_positions.append(new_position)
                    self.map[self.current_position].append(direction)  # Add accessible direction to the map

                    # Ensure that the new position is initialized in the map
                    if new_position not in self.map:
                        self.map[new_position] = []

                    # Since we know how to reach `new_position`, update its map to reflect the reverse direction
                    reverse_direction = direction_order[(i + 2) % 4]  # Get reverse direction (e.g., if east, reverse is west)
                    if reverse_direction not in self.map[new_position]:
                        self.map[new_position].append(reverse_direction)
                        #print(f"Updated map for {new_position}: added reverse direction {reverse_direction}")
        
        from pprint import pprint
        #pprint(f"map: {self.map}")

        #print(f"Valid directions from {self.current_position}: {valid_positions}")
        return valid_positions

    def get_direction_to_move_toward(self, target_position, current_position):
        # Use A* algorithm to find the path to the target position
        path = self.a_star_search(current_position, target_position)

        if path and len(path) > 1:
            next_position = path[1]
            for i, direction in enumerate(direction_order):
                if (current_position[0] + movement_list[i][0], current_position[1] + movement_list[i][1]) == next_position:
                    self.current_position = next_position
                    #print(f"Moved towards node at {target_position}, Current Position: {self.current_position}")
                    self.visited.add(self.current_position)
                    return direction_dict[direction]

        print(a)
        #return self.basic_get_direction_to_move_toward(target_position, current_position)
    
    def heuristic(self,a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def a_star_search(self, start, goal):
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}

        #print(f"Starting A* from {start} to {goal}")

        while open_set:
            _, current = heapq.heappop(open_set)
            #print(f"Current node: {current}")

            if current == goal:
                #print(f"Goal {goal} reached, reconstructing path.")
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)  # Include the start position in the path
                path.reverse()
                #print(f"Path found: {path}")
                return path

            for neighbor in self.get_neighbors(current):
                #print(f"Evaluating neighbor {neighbor}")
                tentative_g_score = g_score[current] + 1  # Assume cost between neighbors is 1
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
                    #print(f"Updating neighbor {neighbor}: g_score={g_score[neighbor]}, f_score={f_score[neighbor]}")

        #print(f"No path found from {start} to {goal}")
        return None  # No path found

    def get_neighbors(self, position):
        neighbors = []
        #print(f"Retrieving neighbors for {position}")
        
        # Check if position exists in the map
        if position in self.map:
            for direction in self.map[position]:
                # Get the movement corresponding to the direction
                i = direction_dict[direction]
                new_position = (position[0] + movement_list[i][0], position[1] + movement_list[i][1])
                neighbors.append(new_position)
                #print(f"Neighbor found at {new_position} via {direction}")
        #else:
            #print(f"No neighbors found in the map for position {position}")

        return neighbors

    def tremaux_maze_solver(self):
        """
        Tremaux maze-solving algorithm.

        - Each undirected edge ([current  node] ↔ [neighbour node]) is stored in
        self.tmx_edges with a mark count: 0 (unvisited), 1 (visited once),
        2 (visited twice).
        - At an intersection the robot
            1. picks an adjacent edge with 0 marks (never visited) if available;
            2. otherwise picks an edge marked once;
            3. if all adjacent edges are marked twice, it back-tracks by popping
            the previous node from self.tmx_stack.
        - The chosen direction is returned as an **index** into
        direction_order / movement_list, exactly like your other solvers.
        """

        # ── Initialise the Tremaux bookkeeping the first time we’re called ──────────
        if not hasattr(self, "tmx_edges"):
            self.tmx_edges: dict[frozenset, int] = {}   # edge → mark count
            self.tmx_stack: list[tuple[int, int]] = []  # DFS stack of nodes

        # Current node, expressed relative to the entrance so (0, 0) is the start
        cur_pos = (self._coordinates[0] - self.entrance[0],
                self._coordinates[1] - self.entrance[1])

        # Convenience: build an undirected edge key
        def edge(a, b):
            return frozenset((a, b))

        # ── Look at every accessible neighbour and record its edge mark ────────────
        neighbours: list[tuple[int, tuple[int, int], int]] = []   # (dir_idx, node, mark)
        for dir_idx, dir_name in enumerate(direction_order):
            if self.get_wall_module_at_direction(dir_name) is None:          # no wall
                nxt = (cur_pos[0] + movement_list[dir_idx][0],
                    cur_pos[1] + movement_list[dir_idx][1])
                mark = self.tmx_edges.get(edge(cur_pos, nxt), 0)
                neighbours.append((dir_idx, nxt, mark))

        # ── Step 1 & 2: choose an edge with 0 marks, else 1 mark (random tiebreak) ─
        for wanted_mark in (0, 1):
            candidates = [n for n in neighbours if n[2] == wanted_mark]
            if candidates:
                dir_idx, nxt, _ = random.choice(candidates)

                # Mark the edge for this traversal
                self.tmx_edges[edge(cur_pos, nxt)] = self.tmx_edges.get(edge(cur_pos, nxt), 0) + 1
                # Push the current node for possible back‑tracking
                self.tmx_stack.append(cur_pos)

                self.set_last_direction(dir_idx)
                return dir_idx

        # ── Step 3: all adjacent edges visited twice → back‑track ──────────────────
        if self.tmx_stack:
            prev = self.tmx_stack.pop()          # node we last came from

            # Find direction that leads back to *prev*
            for dir_idx, dir_name in enumerate(direction_order):
                if (cur_pos[0] + movement_list[dir_idx][0],
                    cur_pos[1] + movement_list[dir_idx][1]) == prev:

                    # Second pass over this edge
                    self.tmx_edges[edge(cur_pos, prev)] = self.tmx_edges.get(edge(cur_pos, prev), 0) + 1

                    self.set_last_direction(dir_idx)
                    return dir_idx

        # Nothing left to explore or back‑track to
        return False


        
       
    def follower_move(self): #todo: Check for collisions before moving. Check logic         

        leader_direction = self.communication_data[self._leader_id]["direction"]
        self.leader_direction = leader_direction
        leader_at_goal = self.communication_data[self._leader_id]["at_goal"]
        leader_at_start = self.communication_data[self._leader_id]["at_start"]

        print(f"Follower move: Robot {self.get_identifier()} at {self.get_coordinates()}: leader id: {self._leader_id}, leader direction: {leader_direction}, leader at goal: {leader_at_goal}, leader at start: {leader_at_start}, leader's leader id: {self.communication_data[self._leader_id].get('leader_id')}")

        if leader_direction == None:
            return False
        # if self.is_adjacent_to_head():
        #     return False
        direction_occupied = self.get_obstacle_module_at_direction(direction_order[leader_direction]) != None

        #direction to leaders leader
        leader_of_leader_id = self.communication_data[self._leader_id].get("leader_id")
        if leader_of_leader_id in self.communication_data:
            leader_of_leader_direction = self.communication_data[leader_of_leader_id].get("direction")
        else:
            leader_of_leader_direction = None

        if self.oldLeader == self._leader_id:
            keptLeader = True
        else:
            keptLeader = False

        print(f"leader at goal{leader_at_goal}, at entrance{leader_at_start}")
        print(f"direction occupied{direction_occupied}, leader direction{leader_direction}, leader of leader direction{leader_of_leader_direction}")
        if keptLeader and (leader_at_goal or not direction_occupied):
        #if leader_at_goal or (not direction_occupied and leader_direction != leader_of_leader_direction):
        #if leader_at_goal or ((not direction_occupied or leader_at_start) and leader_direction != leader_of_leader_direction):
            self.set_last_direction(leader_direction)
            return True
        print(f"Robot {self.get_identifier()} at {self.get_coordinates()} is not moving")
        return False
