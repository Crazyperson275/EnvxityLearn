import numpy as np

from rlbot.agents.base_agent import BaseAgent, SimpleControllerState
from rlbot.utils.structures.game_data_struct import GameTickPacket

from util.game_state import GameState

from agent import Agent as Agent_Base
from obs import AdvancedObs

TICK_SKIP = 8  # Game ticks per action


class ExampleBot(BaseAgent): # Skidded from LittleThing so sorry
    def __init__(self, name, team, index):
        super().__init__(name, team, index)

        self.base_agent = Agent_Base()
        self.base_obs_builder = AdvancedObs()

        self.game_state: GameState = None
        self.controls = SimpleControllerState()
        self.action = None
        self.update_action = True
        self.ticks = 0
        self.prev_time = 0

    def is_hot_reload_enabled(self):
        return True

    def initialize_agent(self, field_info=None):
        if field_info is None:
            field_info = type('FieldInfo', (), {'num_boosts': 34})()
        self.field_info = field_info
        self.game_state = GameState(self.field_info)
        self.update_action = True
        self.ticks = TICK_SKIP
        self.controls = SimpleControllerState()
        self.action = np.zeros(8)

    def get_output(self, packet: GameTickPacket) -> SimpleControllerState:
        cur_time = packet.game_info.seconds_elapsed
        delta = cur_time - self.prev_time
        self.prev_time = cur_time

        ticks_elapsed = round(delta * 120)
        self.ticks += ticks_elapsed
        self.game_state.decode(packet, ticks_elapsed)

        # action update logic
        if self.update_action and len(self.game_state.players) > self.index:
            self.update_action = False
            player = self.game_state.players[self.index]
            teammates = [p for p in self.game_state.players if p.team_num == self.team and p != player]
            opponents = [p for p in self.game_state.players if p.team_num != self.team]
            self.game_state.players = [player] + teammates + opponents

            obs = self.base_obs_builder.build_obs(player, self.game_state, self.action)
            self.action = self.base_agent.act(obs, self.base_agent.action_parser.get_mask(player))

        if self.ticks >= TICK_SKIP - 1:
            self.update_controls(self.action)

        if self.ticks >= TICK_SKIP:
            self.ticks = 0
            self.update_action = True


        return self.controls

    def update_controls(self, action):
        self.controls.throttle = action[0]
        self.controls.steer = action[1]
        self.controls.pitch = action[2]
        self.controls.yaw = action[3]
        self.controls.roll = action[4]
        self.controls.jump = action[5] > 0
        self.controls.boost = action[6] > 0
        self.controls.handbrake = action[7] > 0
