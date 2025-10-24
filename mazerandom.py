# Maze generator -- Randomized Prim Algorithm
# https://medium.com/swlh/fun-with-python-1-maze-generator-931639b4fb7e
# https://github.com/OrWestSide/python-scripts/blob/master/maze.py
# @article{prim1957shortest,
#   title={Shortest connection networks and some generalizations},
#   author={Prim, Robert Clay},
#   journal={The Bell System Technical Journal},
#   volume={36},
#   number={6},
#   pages={1389--1401},
#   year={1957},
#   publisher={Nokia Bell Labs}
# }

## Imports
import random
import math
import time
import matplotlib.pyplot as P
import seaborn as sns
from matplotlib.colors import ListedColormap as lcm

# Set parameters for all plots
#P.style.use('seaborn-pastel')
P.rcParams.update({
    'xtick.bottom': False,
    'xtick.labelbottom': False,
    'xtick.top': False,
    'xtick.labeltop': False,
    'ytick.left': False,
    'ytick.labelleft': False,
    'ytick.right': False,
    'ytick.labelright': False})


cmap = lcm(['white', 'gray', *[sns.cubehelix_palette(8)[x] + [1, ] for x in [5, 3, 0]]])

start_goal_zone = False
robot_entrance = False
random_entrance_exit = True

class Maze:
	def __init__(self, width=2, height=2,n_robots=5,seed=0, allow_loops=False):
		self.width = width
		self.height = height
		self.__goal = [self.height-1, self.width-1]
		self.seed = seed
		self.n_robots = n_robots
		self.allow_loops = allow_loops
		self._maze = []
		self.binary_maze = []
		self.visited = []
		self.stack = []
		self.path = []
		self.wall = 'w'
		self.cell = 'c'
		self.unvisited = 'u'
		self.entrance_position = None
		print(f"Generating maze of size {self.width}x{self.height} with {self.n_robots} robots")
		self.create_maze()

	## Functions
	def printMaze(self):
		for i in range(self.height-1, -1, -1):
			for j in range(0, self.final_width):
				if (self._maze[i][j] == 'u'):
					print(str(self._maze[i][j]), end=" ")
				elif (self._maze[i][j] == 'c'):
					print(str(self._maze[i][j]), end=" ")
				else:
					print(str(self._maze[i][j]), end=" ")
				
			print('\n')

	# Find number of surrounding cells
	def surroundingCells(self,rand_wall):
		s_cells = 0
		if (self._maze[rand_wall[0]-1][rand_wall[1]] == 'c'):
			s_cells += 1
		if (self._maze[rand_wall[0]+1][rand_wall[1]] == 'c'):
			s_cells += 1
		if (self._maze[rand_wall[0]][rand_wall[1]-1] == 'c'):
			s_cells +=1
		if (self._maze[rand_wall[0]][rand_wall[1]+1] == 'c'):
			s_cells += 1

		return s_cells

	def add_loops(self, maze, width, height, reevaluate_walls = True):
		def is_valid_wall(x, y):
			# Check if the wall can be removed without creating passages wider than 1
			if maze[y][x] != 'w':
				return False
			if (maze[y+1][x] == 'c' and maze[y-1][x] == 'c') or (maze[y][x+1] == 'c' and maze[y][x-1] == 'c'):
				if not ((maze[y][x-1] == 'c' and maze[y][x+1] == 'c' and (maze[y-1][x] == 'c' or maze[y+1][x] == 'c')) or
						(maze[y-1][x] == 'c' and maze[y+1][x] == 'c' and (maze[y][x-1] == 'c' or maze[y][x+1] == 'c'))):
					return True
			return False

		# List to store all the possible walls that can be removed to form loops
		walls = []

		# Traverse through the maze and find potential walls to remove
		for x in range(1, width-1):
			for y in range(1, height-1):
				if is_valid_wall(x, y):
					walls.append((x, y))

		# Randomly remove walls to introduce loops
		loops_added = 0
		while walls:
			wall = random.choice(walls)
			x, y = wall
			maze[y][x] = 'c'  # Remove the wall to create a loop
			walls.remove(wall)
			loops_added += 1
			print(f"Added loop at ({x}, {y})")

			# Re-evaluate the remaining walls
			if reevaluate_walls:
				walls = [wall for wall in walls if is_valid_wall(wall[0], wall[1])]


		# Check if there is at least one leaf node
		has_leaf = False
		for x in range(1, width-1):
			for y in range(1, height-1):
				if self.is_leaf_node(maze, x, y):
					has_leaf = True
					break
			if has_leaf:
				break

		# If no leaf node is found, create one by adding a wall
		if not has_leaf:
			for x in range(1, width-1):
				for y in range(1, height-1):
					if maze[y][x] == 'c':
						# Check if adding a wall here would create a leaf node
						if (maze[y+1][x] == 'c' and maze[y-1][x] == 'c') or (maze[y][x+1] == 'c' and maze[y][x-1] == 'c'):
							maze[y][x] = 'w'
							print(f"Added wall to create leaf node at ({x}, {y})")
							break
				if maze[y][x] == 'w':
					break


		return maze
	
	def create_zones(self,maze, start_pos, goal_pos, zone_size):
		"""Create a zone in the maze starting from start_pos with the given zone_size."""
		start_zone_cells = [start_pos]
		goal_zone_cells = [goal_pos]
		maze[start_pos[0]][start_pos[1]] = 'e'
		maze[goal_pos[0]][goal_pos[1]] = 'g'
		directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
		
		while len(start_zone_cells) < zone_size or len(goal_zone_cells) < zone_size:
			new_goal_node = False
			new_start_node = False
			candidate = False
			print(f"startlen{len(start_zone_cells)}")
			print(f"goallen{len(goal_zone_cells)}")
			if len(start_zone_cells) < zone_size:
				random.shuffle(start_zone_cells)
				for current_cell in start_zone_cells:
					if new_start_node:
						break
					random.shuffle(directions)
					for direction in directions:
						new_cell = (current_cell[0] + direction[0], current_cell[1] + direction[1])
						if 1 <= new_cell[0] < len(maze) - 1 and 1 <= new_cell[1] < len(maze[0]) - 1:
							if	maze[new_cell[0]][new_cell[1]] == 'c':
								maze[new_cell[0]][new_cell[1]] = 'e'
								start_zone_cells.append(new_cell)
								new_start_node = True
								#print("owh")
								break
							elif maze[new_cell[0]][new_cell[1]] == 'g':
								start_option = new_cell
								candidate = True
								#print("oh")
						

				if new_start_node == False and candidate:
					maze[start_option[0]][start_option[1]] = 'e'
					start_zone_cells.append(new_cell)
					if start_option in goal_zone_cells:
						goal_zone_cells.remove(start_option)
						break
			

			candidate = False

			if len(goal_zone_cells) < zone_size:
				random.shuffle(goal_zone_cells)
				for current_cell in goal_zone_cells:
					if new_goal_node:
						break
					random.shuffle(directions)
					for direction in directions:
						new_cell = (current_cell[0] + direction[0], current_cell[1] + direction[1])
						if 1 <= new_cell[0] < len(maze) - 1 and 1 <= new_cell[1] < len(maze[0]) - 1:
							if maze[new_cell[0]][new_cell[1]] == 'c':
								maze[new_cell[0]][new_cell[1]] = 'g'
								goal_zone_cells.append(new_cell)
								new_goal_node = True
								break
							elif maze[new_cell[0]][new_cell[1]] == 'e':
								goal_option = new_cell
								candidate = True

				if new_goal_node == False and candidate:
					maze[goal_option[0]][goal_option[1]] = 'g'
					goal_zone_cells.append(goal_option)
					if goal_option in start_zone_cells:
						start_zone_cells.remove(goal_option)

		for start_cell in start_zone_cells:
			self._maze[start_cell[0]][start_cell[1]] = 'e'
			
		for goal_cell in goal_zone_cells:
			self._maze[goal_cell[0]][goal_cell[1]] = 'g'
		
		print(f"start{start_zone_cells}, len{len(start_zone_cells)}")
		print(f"goal{goal_zone_cells}, len{len(goal_zone_cells)}")
		return start_zone_cells, goal_zone_cells

	
	def create_maze(self):

		# Use seed
		random.seed(self.seed)
		print("Seed: ", self.seed)
		# Denote all cells as unvisited
		for i in range(0, self.height):
			line = []
			for j in range(0, self.width):
				line.append(self.unvisited)
			self._maze.append(line)
		#print(self._maze)
		# Randomize starting point and set it a cell
		starting_height = int(random.random()*self.height)
		starting_width = int(random.random()*self.width)
		if (starting_height == 0):
			starting_height += 1
		if (starting_height == self.height-1):
			starting_height -= 1
		if (starting_width == 0):
			starting_width += 1
		if (starting_width == self.width-1):
			starting_width -= 1

		# Mark it as cell and add surrounding walls to the list
		self._maze[starting_height][starting_width] = self.cell
		walls = []
		walls.append([starting_height - 1, starting_width])
		walls.append([starting_height, starting_width - 1])
		walls.append([starting_height, starting_width + 1])
		walls.append([starting_height + 1, starting_width])

		# Denote walls in maze
		self._maze[starting_height-1][starting_width] = 'w'
		self._maze[starting_height][starting_width - 1] = 'w'
		self._maze[starting_height][starting_width + 1] = 'w'
		self._maze[starting_height + 1][starting_width] = 'w'

		while (walls):
			# Pick a random wall
			rand_wall = walls[int(random.random()*len(walls))-1]

			# Check if it is a left wall
			if (rand_wall[1] != 0):
				if (self._maze[rand_wall[0]][rand_wall[1]-1] == 'u' and self._maze[rand_wall[0]][rand_wall[1]+1] == 'c'):
					# Find the number of surrounding cells
					s_cells = self.surroundingCells(rand_wall)

					if (s_cells < 2):
						# Denote the new path
						self._maze[rand_wall[0]][rand_wall[1]] = 'c'

						# Mark the new walls
						# Upper cell
						if (rand_wall[0] != 0):
							if (self._maze[rand_wall[0]-1][rand_wall[1]] != 'c'):
								self._maze[rand_wall[0]-1][rand_wall[1]] = 'w'
							if ([rand_wall[0]-1, rand_wall[1]] not in walls):
								walls.append([rand_wall[0]-1, rand_wall[1]])


						# Bottom cell
						if (rand_wall[0] != self.height-1):
							if (self._maze[rand_wall[0]+1][rand_wall[1]] != 'c'):
								self._maze[rand_wall[0]+1][rand_wall[1]] = 'w'
							if ([rand_wall[0]+1, rand_wall[1]] not in walls):
								walls.append([rand_wall[0]+1, rand_wall[1]])

						# Leftmost cell
						if (rand_wall[1] != 0):	
							if (self._maze[rand_wall[0]][rand_wall[1]-1] != 'c'):
								self._maze[rand_wall[0]][rand_wall[1]-1] = 'w'
							if ([rand_wall[0], rand_wall[1]-1] not in walls):
								walls.append([rand_wall[0], rand_wall[1]-1])
					

					# Delete wall
					for wall in walls:
						if (wall[0] == rand_wall[0] and wall[1] == rand_wall[1]):
							walls.remove(wall)

					continue

			# Check if it is an upper wall
			if (rand_wall[0] != 0):
				if (self._maze[rand_wall[0]-1][rand_wall[1]] == 'u' and self._maze[rand_wall[0]+1][rand_wall[1]] == 'c'):

					s_cells = self.surroundingCells(rand_wall)
					if (s_cells < 2):
						# Denote the new path
						self._maze[rand_wall[0]][rand_wall[1]] = 'c'

						# Mark the new walls
						# Upper cell
						if (rand_wall[0] != 0):
							if (self._maze[rand_wall[0]-1][rand_wall[1]] != 'c'):
								self._maze[rand_wall[0]-1][rand_wall[1]] = 'w'
							if ([rand_wall[0]-1, rand_wall[1]] not in walls):
								walls.append([rand_wall[0]-1, rand_wall[1]])

						# Leftmost cell
						if (rand_wall[1] != 0):
							if (self._maze[rand_wall[0]][rand_wall[1]-1] != 'c'):
								self._maze[rand_wall[0]][rand_wall[1]-1] = 'w'
							if ([rand_wall[0], rand_wall[1]-1] not in walls):
								walls.append([rand_wall[0], rand_wall[1]-1])

						# Rightmost cell
						if (rand_wall[1] != self.width-1):
							if (self._maze[rand_wall[0]][rand_wall[1]+1] != 'c'):
								self._maze[rand_wall[0]][rand_wall[1]+1] = 'w'
							if ([rand_wall[0], rand_wall[1]+1] not in walls):
								walls.append([rand_wall[0], rand_wall[1]+1])

					# Delete wall
					for wall in walls:
						if (wall[0] == rand_wall[0] and wall[1] == rand_wall[1]):
							walls.remove(wall)

					continue

			# Check the bottom wall
			if (rand_wall[0] != self.height-1):
				if (self._maze[rand_wall[0]+1][rand_wall[1]] == 'u' and self._maze[rand_wall[0]-1][rand_wall[1]] == 'c'):

					s_cells = self.surroundingCells(rand_wall)
					if (s_cells < 2):
						# Denote the new path
						self._maze[rand_wall[0]][rand_wall[1]] = 'c'

						# Mark the new walls
						if (rand_wall[0] != self.height-1):
							if (self._maze[rand_wall[0]+1][rand_wall[1]] != 'c'):
								self._maze[rand_wall[0]+1][rand_wall[1]] = 'w'
							if ([rand_wall[0]+1, rand_wall[1]] not in walls):
								walls.append([rand_wall[0]+1, rand_wall[1]])
						if (rand_wall[1] != 0):
							if (self._maze[rand_wall[0]][rand_wall[1]-1] != 'c'):
								self._maze[rand_wall[0]][rand_wall[1]-1] = 'w'
							if ([rand_wall[0], rand_wall[1]-1] not in walls):
								walls.append([rand_wall[0], rand_wall[1]-1])
						if (rand_wall[1] != self.width-1):
							if (self._maze[rand_wall[0]][rand_wall[1]+1] != 'c'):
								self._maze[rand_wall[0]][rand_wall[1]+1] = 'w'
							if ([rand_wall[0], rand_wall[1]+1] not in walls):
								walls.append([rand_wall[0], rand_wall[1]+1])

					# Delete wall
					for wall in walls:
						if (wall[0] == rand_wall[0] and wall[1] == rand_wall[1]):
							walls.remove(wall)
					continue

			# Check the right wall
			if (rand_wall[1] != self.width-1):
				if (self._maze[rand_wall[0]][rand_wall[1]+1] == 'u' and self._maze[rand_wall[0]][rand_wall[1]-1] == 'c'):

					s_cells = self.surroundingCells(rand_wall)
					if (s_cells < 2):
						# Denote the new path
						self._maze[rand_wall[0]][rand_wall[1]] = 'c'

						# Mark the new walls
						if (rand_wall[1] != self.width-1):
							if (self._maze[rand_wall[0]][rand_wall[1]+1] != 'c'):
								self._maze[rand_wall[0]][rand_wall[1]+1] = 'w'
							if ([rand_wall[0], rand_wall[1]+1] not in walls):
								walls.append([rand_wall[0], rand_wall[1]+1])
						if (rand_wall[0] != self.height-1):
							if (self._maze[rand_wall[0]+1][rand_wall[1]] != 'c'):
								self._maze[rand_wall[0]+1][rand_wall[1]] = 'w'
							if ([rand_wall[0]+1, rand_wall[1]] not in walls):
								walls.append([rand_wall[0]+1, rand_wall[1]])
						if (rand_wall[0] != 0):	
							if (self._maze[rand_wall[0]-1][rand_wall[1]] != 'c'):
								self._maze[rand_wall[0]-1][rand_wall[1]] = 'w'
							if ([rand_wall[0]-1, rand_wall[1]] not in walls):
								walls.append([rand_wall[0]-1, rand_wall[1]])

					# Delete wall
					for wall in walls:
						if (wall[0] == rand_wall[0] and wall[1] == rand_wall[1]):
							walls.remove(wall)

					continue

			# Delete the wall from the list anyway
			for wall in walls:
				if (wall[0] == rand_wall[0] and wall[1] == rand_wall[1]):
					walls.remove(wall)
			

		# Mark the remaining unvisited cells as walls
		for i in range(0, self.height):
			for j in range(0, self.width):
				if (self._maze[i][j] == 'u'):
					self._maze[i][j] = 'w'

				
		#add loops
		if self.allow_loops:
			self._maze = self.add_loops(self._maze, self.width, self.height)
		
		# Set entrance and goal

		if random_entrance_exit:
			#select from all the cells that are not walls
			selectable = []
			for i in range(0, self.height):
				for j in range(0, self.width):
					if (self._maze[i][j] == 'c'):
						selectable.append([i,j])
			if start_goal_zone:
				zone_size = math.ceil(self.n_robots)
				entrance_index, goal_index = random.sample(selectable, 2)
				# Create start zone
				self.create_zones(self._maze, entrance_index,goal_index, zone_size)
				self.entrance_position = (entrance_index[0], entrance_index[1])

			
			else:
				
				# Select two random cells
				entrance_index, goal_index = random.sample(selectable, 2)
				# Set entrance
				self._maze[entrance_index[0]][entrance_index[1]] = 'e'
				self.entrance_position = (entrance_index[0], entrance_index[1])

				# Set goal
				self._maze[goal_index[0]][goal_index[1]] = 'g'


		else:
			placed_entrance = False	
			# Prioritize the entrance on the left side from bottom to top
			for j in range(self.width):
				if placed_entrance:
					break
				for i in range(self.height):
					if self._maze[i][j] == 'c' and self.is_leaf_node(self._maze, i, j):
						self._maze[i][j] = 'e'
						placed_entrance = True
						self.entrance_position = (i, j)
						print(f"Entrance at ({i}, {j})")
						break

			if not placed_entrance:
				print("No leaf nodes available for entrance placement.")

			        # Define adjacent positions
			def get_adjacent_positions(pos):
				i, j = pos
				return [(i-1, j), (i+1, j), (i, j-1), (i, j+1)]

			# Exclude adjacent cells to the entrance from possible goal positions
			adjacent_positions = set(get_adjacent_positions(self.entrance_position))

			placed_goal = False
			# Prioritize the goal on the right side from top to bottom
			for j in range(self.width - 1, -1, -1):
				if placed_goal:
					break
				for i in range(self.height - 1, -1, -1):
					if self._maze[i][j] == 'c' and self.is_leaf_node(self._maze, i, j) and (i, j) not in adjacent_positions:
						self._maze[i][j] = 'g'
						self.__goal = [i, j]
						print(f"Goal at ({i}, {j})")
						placed_goal = True
						break



			# # Place entrance randomly
			# possible_positions = [(i, j) for i in range(self.height) for j in range(self.width)]
			# random.shuffle(possible_positions)
			# placed_entrance = False
			# for i, j in possible_positions:
			# 	if self._maze[i][j] == 'c' and self.is_leaf_node(self._maze, i, j):
			# 		self._maze[i][j] = 'e'
			# 		placed_entrance = True
			# 		entrance_position = (i, j)
			# 		print(f"Entrance at ({i}, {j})")
			# 		break
			# 	# if self._maze[1][i] == 'c' and self.is_leaf_node(self._maze, 1, i):
			# 	# 	self._maze[i][1] = 'e'
			# 	# 	start_index = i
			# 	# 	break
			# if not placed_entrance:
			# 	print("No leaf nodes available for entrance placement.")

			#         # Define adjacent positions
			# def get_adjacent_positions(pos):
			# 	i, j = pos
			# 	return [(i-1, j), (i+1, j), (i, j-1), (i, j+1)]

			# # Exclude adjacent cells to the entrance from possible goal positions
			# adjacent_positions = set(get_adjacent_positions(entrance_position))
			
			# empty_cells = [(i, j) for i in range(self.height) for j in range(self.width) if self._maze[i][j] == 'c' and (i, j) not in adjacent_positions]
			# if empty_cells:
			# 	goal = random.choice(empty_cells)
			# 	self._maze[goal[0]][goal[1]] = 'g'
			# 	self.__goal = [goal[0], goal[1]]
			# 	print(f"Goal at ({goal[0]}, {goal[1]})")
			# else:
			# 	print("No empty cells available for goal placement.")

		# Add columns for robots
		for _ in range(0, self.n_robots):
			if robot_entrance:
				start_index = self.entrance_position[0]
				for i, row in enumerate(self._maze):
					if abs(i - start_index) == 1:  # The row just above the robots
						row.insert(0, 'w')
					else:
						row.insert(0, 'c')

		# Add positions for robots
		for e in range(0, self.n_robots):
			if robot_entrance:
				self._maze[start_index][e] = 'r'

		# Add rows in both sides
		for i, row in enumerate(self._maze):
			if robot_entrance:
				if i <= start_index+1:
					row.insert(0, 'w')
				else:
					row.insert(0, 'c')

		if robot_entrance:
			self.final_width = self.width + self.n_robots + 1
		else:
			self.final_width = self.width


		# Create binary maze
		for i in range(0, self.height):
			line = []
			for j in range(0, self.final_width):
				if (self._maze[i][j] == 'w'):
					line.append(1)
				elif (self._maze[i][j] == 'r'):
					line.append(2)
				elif (self._maze[i][j] == 'g'):
					line.append(3)
				elif (self._maze[i][j] == 'e'):
					line.append(4)
				else:
					line.append(0)
			self.binary_maze.append(line)

	def is_leaf_node(self,maze, x, y):
		connections = 0
		if x > 0 and maze[x-1][y] == 'c':  # Check above
			connections += 1
		if x < len(maze) - 1 and maze[x+1][y] == 'c':  # Check below
			connections += 1
		if y > 0 and maze[x][y-1] == 'c':  # Check left
			connections += 1
		if y < len(maze[0]) - 1 and maze[x][y+1] == 'c':  # Check right
			connections += 1
		return connections == 1  # A leaf node has exactly one connection
	
	
	# def save_maze_in_dict(self):
	# 	# Make a dictionary with the maze, where the start node is (0,0)
	# 	self.maze_dict = {}
	# 	# Start node coordinates
	# 	entrance_i, entrance_j = self.entrance_position
	# 	direction_order = ['south', 'west', 'north', 'east']
	# 	movement_list = [(0, -1), (-1, 0), (0, 1), (1, 0)]

	# 	# Initialize the stack with the entrance position
	# 	stack = [(entrance_i, entrance_j, 0, 0)]

	# 	while stack:
	# 		i, j, mapped_i, mapped_j = stack.pop()
	# 		current_coords = (mapped_j, mapped_i)
	# 		if current_coords not in self.maze_dict:
	# 			self.maze_dict[current_coords] = []

	# 		# Loop through all cardinal directions
	# 		for k, direction in enumerate(direction_order):
	# 			ni, nj = i + movement_list[k][0], j + movement_list[k][1]
	# 			# Check if the direction is valid
	# 			if 0 <= ni < self.height and 0 <= nj < self.final_width:
	# 				# Check if the direction is a path
	# 				if self._maze[ni][nj] == 'c':
	# 					next_coords = (mapped_j + movement_list[k][1], mapped_i + movement_list[k][0])
	# 					# Add the direction to the dictionary
	# 					if direction not in self.maze_dict[current_coords]:
	# 						self.maze_dict[current_coords].append(direction)
	# 					# Add the next position to the stack
	# 					stack.append((ni, nj, mapped_i + movement_list[k][0], mapped_j + movement_list[k][1]))

	def save_maze_in_dict(self):
		# Make a dictionary with the maze, where the start node is (0,0)
		self.maze_dict = {}
		direction_order = ['south', 'west', 'north', 'east']
		movement_list = [(-1, 0), (0, -1), (1, 0), (0, 1)]

		entrance_i, entrance_j = self.entrance_position
		# Loop through the entire maze
		for i in range(self.height):
			for j in range(self.final_width):
				if self._maze[i][j] != 'w':
					mapped_i = i
					mapped_j = j
					current_coords = (mapped_j, mapped_i)
					if current_coords not in self.maze_dict:
						self.maze_dict[current_coords] = []

					# Loop through all cardinal directions
					for k, direction in enumerate(direction_order):
						ni, nj = i + movement_list[k][0], j + movement_list[k][1]
						# Check if the direction is valid
						if 0 <= ni < self.height and 0 <= nj < self.final_width:
							# Check if the direction is a path
							if self._maze[ni][nj] != 'w':
								if direction not in self.maze_dict[current_coords]:
									self.maze_dict[current_coords].append(direction)

		print(self.maze_dict)



	
	def figure_maze(self):

		#plot array
		# Initialise plot
		fig, ax = P.subplots()
		data = ax.matshow(self.binary_maze, origin='lower', cmap=cmap, vmin=0, vmax=4)
		x_ticks = [i - 0.5 for i in range(self.final_width)]
		z_ticks = [i - 0.5 for i in range(self.height)]
		P.xticks(x_ticks, [])
		P.yticks(z_ticks, [])
		ax.tick_params(bottom=False, top=False, left=False, right=False)
		#ax.grid(b=True, which='both', color='w', linestyle='-', linewidth=0.5)

		#show
		P.show()

	def get_final_width(self):
		return self.final_width
	
	def get_goal(self):
		return self.__goal

if __name__ == '__main__':
	maze = Maze(27, 22,39,1)
	#maze.save_maze_in_dict()
	#maze.printMaze()
	maze.figure_maze()
	