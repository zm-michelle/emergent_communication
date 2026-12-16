from abc import ABC, abstractmethod
# Probably Outdated: was considering testing more models
class Agent(ABC):

    @abstractmethod
    def act(self, observations):
        """
        observations: {agent_name: obs}
        returns: { agent_name: action number}
        """

    def reset(self):
        """
        """

class LearningAgent(Agent):

    @abstractmethod
    def update(self, batch):
        """

        """

    @abstractmethod
    def save(self, path):
        """
        """


    @abstractmethod
    def load(self, path):
        """
        """

    def act_batch(self, obs, state):
        """
        Vector-env for HPC
        
        """
    @abstractmethod
    def update(self, buffer):
        """
        """

     
