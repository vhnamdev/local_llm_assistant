import torch
import torch.nn as nn
from torch.distributions import Normal

# SAC ACTOR

class Actor(nn.Module):

    """
    Stochastic Actor for Soft Actor-Critic

    Input:
        state/observation

        Shape:
            (state_dim,)
            or
            (batch_size, state_dim)
    
    Output:
        normalized action in [-1, 1]

        Shape:
            (action_dim,)
            or
            (batch_size,action_dim)
    """

    def __init__(self,state_dim,action_dim,hidden_dim=256):

        super().__init__()

        # FIRST HIDDEN LAYER
        self.fc1 = nn.Linear(
            state_dim,
            hidden_dim
        )

        # SECOND HIDDEN LAYER
        self.fc2 = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        # MEAN OF GAUSSIAN ACTION DISTRIBUTION
        self.mean_layer = nn.Linear(
            hidden_dim,
            action_dim
        )

        # LOG STANDARD DEVIATION OF GAUSSIAN ACTION DISTRIBUTION
        self.log_std_layer = nn.Linear(
            hidden_dim,
            action_dim
        )

    def forward(self,state):

        """
        Calculate mean and log standard deviation of the action distribution
        """

        x = torch.relu(self.fc1(state))

        x = torch.relu(self.fc2(x))

        mean = self.mean_layer(x)

        log_std = self.log_std_layer(x)

        # PREVENT EXTREMELY SMALL OR LARGE STANDARD DEVIATION VALUES
        log_std = torch.clamp(
            log_std,
            min=-20.0,
            max=2.0
        )

        return mean,log_std

    def sample(self,state):
        """
        Sample a stochastic SAC action

        Returns:
            action
            log_probability
            deterministic_action
        """

        mean,log_std = self.forward(state=state)

        # CONVERT LOG STANDARD DEVIATION INTO STANDARD DEVIATION
        std = log_std.exp()

        # GAUSSIAN ACTION DISTRIBUTION
        distribution = Normal(mean,std)

        # REPARAMETERIZED SAMPLING
        pre_tanh_action = (distribution.rsample())

        # BOUND ACTION INTO [-1, 1]
        action = torch.tanh(pre_tanh_action)

        # CALCULATE PROBABILITY OF THE SAMPLED ACTION
        log_probability = (distribution.log_prob(pre_tanh_action))

        # CORRECTION REQUIRED BECAUSE TANH CHANGES THE PROBABILITY DENSITY
        log_probability -= torch.log(1.0 - action.pow(2) + 1e-6)

        # COMBINE PROBABILITY FROM ALL ACTION DIMENSIONS
        log_probability = (log_probability.sum(dim=-1,keepdim=True))

        # DETERMINISTIC ACTION IS USED DURING EVALUATION
        deterministic_action = (torch.tanh(mean))

        return (action,log_probability,deterministic_action)


# SAC CRITIC

class Critic(nn.Module):

    """
    Q-network for Soft Actor-Critic

    Input:
        state
        action
    
    Output:
        Q-value
    """

    def __init__(self,state_dim,action_dim,hidden_dim=256):
        super().__init__()

        # CRITIC RECEIVES BOTH STATE AND ACTION
        input_dim = (state_dim + action_dim)

        # FIRST HIDDEN LAYER
        self.fc1 = nn.Linear(
            input_dim,
            hidden_dim
        )

        # SECOND HIDDEN LAYER
        self.fc2 = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        # ONE SCALAR Q-VALUE
        self.q_layer = nn.Linear(
            hidden_dim,
            1
        )

    def forward(self,state,action):

        """
        Estimate Q(state,action)
        """

        # COMBINE OBSERVATION AND ACTION
        x = torch.cat([state,action],dim=-1)

        x = torch.relu(self.fc1(x))

        x = torch.relu(self.fc2(x))

        q_value = self.q_layer(x)

        return q_value


