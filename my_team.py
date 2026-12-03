# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

#our team has 2 agents, one attacker and one defender. every turn each agent does 3 things:
#first it decides where it wants to go (food, home, a capsule, an invader...), then it uses A* to find
#a safe path there, and at last it gives a score to every legal move with a weighted sum of features
#and takes the best one. the heuristic for A* is the maze distance ignoring the enemies, so its admissible

import random

import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Directions, Actions
from contest.util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveAgent', second='DefensiveAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --red_opts and --blue_opts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    agent_classes = {'OffensiveAgent': OffensiveAgent, 'DefensiveAgent': DefensiveAgent}
    return [agent_classes[first](first_index), agent_classes[second](second_index)]


#constants we can tune after watching some games
DANGER_RADIUS = 5       #a ghost closer than this means we are in danger
SAFETY_RADIUS = 3       #A* never passes this close to a ghost
CARRY_LIMIT = 5         #after eating this much food we go back home to score it
TIME_MARGIN = 6         #extra moves we keep when going home at the end of the game
SCARED_SAFE_TIME = 5    #if a ghost is scared for longer than this we ignore it
HUNT_RADIUS = 4         #the attacker chases invaders this close while its at home
GHOST_MEMORY = 10       #turns we remember a ghost we stopped seeing
SIGHT_RANGE = 5         #we always see enemies within 5 squares (manhattan)
INFINITY = float('inf')
DEBUG = False           #put True to see the errors instead of hiding them


##########
# Agents #
##########

#base class with everything both agents share: the map info, A* and the scoring of the moves
#each agent then only has to define decide(), get_weights() and is_shelter()
class PlannerAgent(CaptureAgent):

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.plan = []          #last plan A* gave us
        self.mode = ''          #what the agent is doing right now, useful for debugging

    #we have 15 seconds at the start so we compute here everything that doesnt change during the game
    def register_initial_state(self, game_state):
        #the parent call also computes all the maze distances
        super().register_initial_state(game_state)

        self.start = game_state.get_agent_position(self.index)
        self.walls = game_state.get_walls()
        self.width = self.walls.width
        self.height = self.walls.height

        #red has the left half of the map and blue the right half
        middle = self.width // 2
        home_column = middle - 1 if self.red else middle

        #all the cells without walls, and the ones that are on our side
        self.free_cells = [(x, y) for x in range(self.width) for y in range(self.height)
                           if not self.walls[x][y]]
        self.home_cells = [c for c in self.free_cells if self.is_home_side(c)]

        #the border is the last column of our side, reaching it means we are home
        self.border = [(home_column, y) for y in range(self.height)
                       if not self.walls[home_column][y]]

        #we save the neighbours of every cell so A* doesnt have to compute them every time
        self.neighbours = {}
        for (x, y) in self.free_cells:
            self.neighbours[(x, y)] = []
            for action in [Directions.NORTH, Directions.SOUTH, Directions.EAST, Directions.WEST]:
                dx, dy = Actions.direction_to_vector(action)
                nx, ny = int(x + dx), int(y + dy)
                if not self.walls[nx][ny]:
                    self.neighbours[(x, y)].append((action, (nx, ny)))

    #small helper functions
    def is_home_side(self, cell):
        return cell[0] < self.width // 2 if self.red else cell[0] >= self.width // 2

    def my_position(self, game_state):
        return nearest_point(game_state.get_agent_position(self.index))

    def distance(self, a, b):
        return self.get_maze_distance(a, b)

    #enemies we can see right now (5 squares from us or our teammate), we return their state and position
    def visible_enemies(self, game_state):
        enemies = []
        for i in self.get_opponents(game_state):
            state = game_state.get_agent_state(i)
            pos = state.get_position()
            if pos is not None:
                enemies.append((state, nearest_point(pos)))
        return enemies

    #same as in the template, gives the state after we take the action
    def get_successor(self, game_state, action):
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    #A* search like in class. states are cells, actions are the 4 directions and every step costs 1
    #we stop when we expand any cell of goals and return the list of actions to get there
    #it returns [] if we are already on a goal and None if there is no safe path
    def a_star(self, start, goals, threats=(), allowed=None):
        goals = set(goals)
        if not goals:
            return None
        if start in goals:
            return []

        #the heuristic is the maze distance to the closest goal without taking the ghosts into account
        #since its the real cost of the problem without ghosts it never overestimates, so its admissible and consistent
        def heuristic(cell):
            return min(self.distance(cell, goal) for goal in goals)

        frontier = util.PriorityQueue()        #ordered by f = g + h
        frontier.push(start, heuristic(start))
        best_g = {start: 0}                    #best cost found to reach each cell
        parent = {start: None}                 #to rebuild the path at the end
        closed = set()                         #cells we already expanded

        while not frontier.is_empty():
            cell = frontier.pop()
            if cell in closed:
                continue                       #old copy of a cell we already expanded
            closed.add(cell)

            #we check the goal when we expand and not when we add it, otherwise the path might not be optimal
            if cell in goals:
                return self._reconstruct_path(parent, cell)

            #we skip walls, cells we are not allowed to go to and cells too close to a ghost
            for action, next_cell in self.neighbours[cell]:
                if allowed is not None and not allowed(next_cell):
                    continue
                new_g = best_g[cell] + 1
                if self.is_unsafe(next_cell, new_g, threats):
                    continue
                if new_g < best_g.get(next_cell, INFINITY):
                    best_g[next_cell] = new_g
                    parent[next_cell] = (cell, action)
                    frontier.push(next_cell, new_g + heuristic(next_cell))

        return None                            #no safe path

    #we go back from the goal using the parents and save the actions in order
    @staticmethod
    def _reconstruct_path(parent, cell):
        actions = []
        while parent[cell] is not None:
            previous, action = parent[cell]
            actions.append(action)
            cell = previous
        actions.reverse()
        return actions

    #a cell is unsafe if a ghost is closer to it than min(steps, SAFETY_RADIUS)
    #for close cells we check if the ghost can get there before us, for far cells we just stay 3 squares away
    #if we used only the steps, a ghost in the middle of the map would block almost every path.
    #we plan again every turn so if the ghost chases us the plan changes anyway
    def is_unsafe(self, cell, steps, threats):
        if self.is_shelter(cell):
            return False
        limit = min(steps, SAFETY_RADIUS)
        return any(self.distance(t, cell) <= limit for t in threats)

    #cells where the enemies cant hurt us, each agent changes this
    def is_shelter(self, cell):
        return False

    #the framework calls this every turn and we have 1 second to answer
    #if anything crashes we would lose the game, so in that case we just do a random legal move
    def choose_action(self, game_state):
        if DEBUG:
            return self.choose_best_action(game_state)
        try:
            return self.choose_best_action(game_state)
        except Exception:
            return random.choice(game_state.get_legal_actions(self.index))

    #first decide() picks the goals and runs A*, then we give every legal move a score
    #with Q(s,a) = sum of weight * feature, like the linear approximation of Q-learning, and take the best one
    def choose_best_action(self, game_state):
        goals, threats, self.plan = self.decide(game_state)

        actions = game_state.get_legal_actions(self.index)
        weights = self.get_weights()
        best_value, best_actions = -INFINITY, []
        for action in actions:
            features = self.get_features(game_state, action, goals, threats)
            value = sum(weights.get(name, 0) * f for name, f in features.items())
            if value > best_value:
                best_value, best_actions = value, [action]
            elif value == best_value:
                best_actions.append(action)
        return random.choice(best_actions)  #if there is a tie we pick one at random

    #the features describe what happens if we take the action. both agents use the same ones
    #but with different weights
    def get_features(self, game_state, action, goals, threats):
        features = util.Counter()
        my_pos = self.my_position(game_state)
        successor = self.get_successor(game_state, action)
        new_pos = self.my_position(successor)

        #the most important one, if the action is the first step of the A* plan
        features['on_plan'] = 1 if self.plan and action == self.plan[0] else 0

        #distance to the closest goal after moving, useful when A* found no plan
        if goals:
            features['goal_distance'] = min(self.distance(new_pos, g) for g in goals)

        #if we get eaten we go back to the start, so if we suddenly are at the start we died
        if new_pos == self.start and self.distance(my_pos, self.start) > 1:
            features['died'] = 1

        #how close the ghosts are after moving (not counted if we are in a safe cell)
        if threats and not self.is_shelter(new_pos):
            dists = [self.distance(new_pos, t) for t in threats]
            features['threat_adjacent'] = 1 if min(dists) <= 1 else 0
            features['threat_proximity'] = sum(max(0, DANGER_RADIUS - d) for d in dists)

        #if we leave our side, only matters for the defender
        features['leaves_home'] = 0 if self.is_home_side(new_pos) else 1

        #we dont want to stop or turn around for no reason
        features['stop'] = 1 if action == Directions.STOP else 0
        current_direction = game_state.get_agent_state(self.index).configuration.direction
        features['reverse'] = 1 if action == Directions.REVERSE[current_direction] else 0

        return features

    #each agent implements these
    def decide(self, game_state):
        raise NotImplementedError

    def get_weights(self):
        raise NotImplementedError


#the attacker goes to the enemy side, eats food and brings it back home
#in decide() we make a list of possible goals in order of priority and we keep the first one A* finds a safe path to
class OffensiveAgent(PlannerAgent):

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        #enemy index -> (last position we saw it, turns since we saw it)
        self.ghost_memory = {}

    #ghosts cant come into our side as ghosts, so at home we are always safe
    def is_shelter(self, cell):
        return self.is_home_side(cell)

    #returns the ghosts that can still eat us, the ones we see and the ones we saw recently
    #we need the memory because a ghost waiting at the border disappears when we move 6 squares away,
    #and without it we would just walk back into it instead of looking for another way in
    def dangerous_ghosts(self, game_state):
        my_pos = self.my_position(game_state)
        for i in self.get_opponents(game_state):
            state = game_state.get_agent_state(i)
            pos = state.get_position()
            harmless = state.is_pacman or state.scared_timer > SCARED_SAFE_TIME
            if pos is not None:                        #we can see it
                if harmless:
                    self.ghost_memory.pop(i, None)
                else:
                    self.ghost_memory[i] = (nearest_point(pos), 0)
            elif i in self.ghost_memory:               #we cant see it but we remember it
                old_pos, age = self.ghost_memory[i]
                #we forget it if its been too long, if it became a pacman, or if we should see
                #its old cell and its not there anymore
                if (age + 1 > GHOST_MEMORY or harmless or
                        util.manhattan_distance(my_pos, old_pos) <= SIGHT_RANGE):
                    del self.ghost_memory[i]
                else:
                    self.ghost_memory[i] = (old_pos, age + 1)
        return [pos for pos, age in self.ghost_memory.values()]

    def decide(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = self.my_position(game_state)
        carrying = my_state.num_carrying
        food = self.get_food(game_state).as_list()
        capsules = self.get_capsules(game_state)
        ghosts = self.dangerous_ghosts(game_state)

        #timeleft counts the moves of the 4 agents, so we divide by 4 to get our moves
        moves_left = game_state.data.timeleft // 4
        dist_home = min(self.distance(my_pos, b) for b in self.border)
        nearest_ghost = min([self.distance(my_pos, g) for g in ghosts], default=INFINITY)
        in_danger = nearest_ghost <= DANGER_RADIUS

        #invaders close to us, we only use this when we are a ghost at home
        invaders = [pos for state, pos in self.visible_enemies(game_state)
                    if state.is_pacman and self.distance(my_pos, pos) <= HUNT_RADIUS]

        #list of (name, goal cells, where we are allowed to go) in order of priority
        candidates = []
        must_go_home = len(food) <= 2 or (carrying > 0 and moves_left <= dist_home + TIME_MARGIN)

        if must_go_home:
            candidates.append(('go home (end)', self.border, None))
        else:
            if not my_state.is_pacman and invaders and my_state.scared_timer == 0:
                candidates.append(('hunt invader', invaders, self.is_home_side))
            if in_danger and capsules:
                candidates.append(('capsule (escape)', capsules, None))
            if carrying >= CARRY_LIMIT or (in_danger and carrying > 0):
                candidates.append(('bank food', self.border, None))
            candidates.append(('eat food', food, None))
            if capsules:
                candidates.append(('capsule', capsules, None))
            if carrying > 0:
                candidates.append(('go home', self.border, None))

        #if a ghost blocks the food we move away from it inside our side (but never stay in the same cell)
        #so next turn A* can try to get in through another corridor
        far_cells = [c for c in self.home_cells if c != my_pos and
                     all(self.distance(c, g) > DANGER_RADIUS for g in ghosts)]
        candidates.append(('regroup', far_cells or self.border, self.is_home_side))
        candidates.append(('go home', self.border, None))

        #we keep the first goal that A* can reach safely
        for mode, goals, allowed in candidates:
            plan = self.a_star(my_pos, goals, ghosts, allowed)
            if plan is not None:
                self.mode = mode
                return goals, ghosts, plan

        #no safe path at all, the features about the ghosts will make us run away
        self.mode = 'escape'
        return self.border, ghosts, None

    def get_weights(self):
        return {
            'on_plan': 100,           #follow the A* plan
            'goal_distance': -2,      #if not, get closer to the goal
            'died': -10000,           #never walk into a ghost
            'threat_adjacent': -1000, #never end next to a ghost
            'threat_proximity': -10,  #better to keep some distance
            'leaves_home': 0,         #the attacker has to leave home
            'stop': -5,
            'reverse': -1,
        }


#the defender stays on our side and protects our food
#if it sees an invader it chases it (or keeps distance 2 if we are scared), if some food disappears
#it goes to check there, and if nothing happens it waits at the border close to the food most at risk
class DefensiveAgent(PlannerAgent):

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.suspect_cells = []   #where we think there is an invader we cant see

    def is_shelter(self, cell):
        return False              #when we are scared invaders can eat us anywhere

    #our food that was eaten since last turn, an invader we cant see must be there
    def eaten_food(self, game_state):
        previous = self.get_previous_observation()
        if previous is None:
            return []
        before = set(self.get_food_you_are_defending(previous).as_list())
        now = set(self.get_food_you_are_defending(game_state).as_list())
        return list(before - now)

    #we look for our food that is closest to the border and wait at the border cell closest to it
    def patrol_point(self, game_state):
        food = self.get_food_you_are_defending(game_state).as_list()
        if not food:
            return random.choice(self.border)
        exposed = min(food, key=lambda f: min(self.distance(f, b) for b in self.border))
        return min(self.border, key=lambda b: self.distance(b, exposed))

    def decide(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = self.my_position(game_state)
        scared = my_state.scared_timer > 0
        invaders = [pos for state, pos in self.visible_enemies(game_state) if state.is_pacman]

        threats = []
        if invaders:
            self.suspect_cells = []
            if scared:
                #if we are scared and touch a pacman we die, so we follow the closest invader
                #at distance 2 and wait for the timer to end
                target = min(invaders, key=lambda p: self.distance(my_pos, p))
                goals = [c for c in self.home_cells if self.distance(c, target) == 2]
                threats = invaders
                self.mode = 'shadow invader (scared)'
            else:
                goals = invaders
                self.mode = 'chase invader'
        else:
            eaten = self.eaten_food(game_state)
            if eaten:
                self.suspect_cells = eaten
            if my_pos in self.suspect_cells:
                self.suspect_cells = []        #we got there and nobody is here anymore
            if self.suspect_cells:
                goals = self.suspect_cells
                self.mode = 'investigate eaten food'
            else:
                goals = [self.patrol_point(game_state)]
                self.mode = 'patrol'

        #the defender is only allowed to move inside our side
        plan = self.a_star(my_pos, goals, threats, allowed=self.is_home_side)
        return goals, threats, plan

    def get_weights(self):
        return {
            'on_plan': 100,
            'goal_distance': -2,
            'died': -10000,
            'threat_adjacent': -1000,
            'threat_proximity': -10,
            'leaves_home': -1000,     #the defender has to stay on our side
            'stop': -1,               #its fine to stand still at the border
            'reverse': -1,
        }
