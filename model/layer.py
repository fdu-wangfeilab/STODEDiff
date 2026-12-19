import torch.nn as nn
import torch
import math

# ===========================================
# Dictionary of activation functions
ACT_FUNC_MAP = {
    "none": nn.Identity(),
    "sigmoid": nn.Sigmoid(),
    "tanh": nn.Tanh(),
    "softplus": nn.Softplus(),
    "relu": nn.ReLU(),
    "leakyrelu": nn.LeakyReLU(),
}

# ===========================================

class LinearNet(nn.Module):
    '''
    Fully-connected neural network.
    '''
    def __init__(self, input_dim, latent_size_list, output_dim, act_name):
        '''
        Initialize the neural network.
        :param input_dim (int): Input layer size.
        :param latent_size_list (None or list): Either None indicates no hidden layers or a list of integers
                                 representing size of every hidden layers.
        :param output_dim (int): Output layer size.
        :param act_name (str): The name of activation function, should be one of "none" (identity transformation),
                         "sigmoid", "tanh", "softplus", and "relu".
        '''
        super(LinearNet, self).__init__()
        layer_list = []
        if act_name not in ACT_FUNC_MAP:
            raise ValueError("The activation function should be one of {}.".format(ACT_FUNC_MAP.keys()))
        act_func = ACT_FUNC_MAP[act_name]
        if latent_size_list is not None:
            layer_list.extend([nn.Linear(input_dim, latent_size_list[0]), act_func])
            for i in range(len(latent_size_list) - 1):
                layer_list.extend([nn.Linear(latent_size_list[i], latent_size_list[i + 1]), act_func])
            layer_list.extend([nn.Linear(latent_size_list[-1], output_dim), act_func])
        else:
            layer_list.extend([nn.Linear(input_dim, output_dim)])
        self.net = nn.Sequential(*layer_list)
        self.input_dim = input_dim
        self.output_dim = output_dim


    def forward(self, t, data):
        out = self.net(data)
        return out


    def forwardWithTime(self, t, data):
        '''
        This is equivalent to `forward` and is used for `differential equation solver.
        :param t: Placeholder.
        :param data (torch.FloatTensor): Neural network input matrix with the shape of (# cells, # genes).
        :return: Neural network output.
        '''
        out = self.net(data)
        return out

class AdaLN(nn.Module):
    def __init__(self, hidden_dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2)
        )
        self.condEmbd = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2)
        )

    def forward(self, x, cond):
        """
        x: (B, T, D) or (B, D)
        cond: (B, cond_dim), [x, y] or [x, y, t]
        """
        x_norm = self.norm(x)
        cond_out = self.cond_mlp(cond)
        gamma, beta = cond_out.chunk(2, dim=-1)
        # broadcast to the shape of x
        while len(gamma.shape) < len(x.shape):
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return gamma * x_norm + beta

class LinearNetSP(nn.Module):
    '''
    Fully-connected neural network with optional coordinate conditioning (x, y, t).
    '''
    def __init__(self, input_dim, latent_size_list, output_dim, act_name, threeD=False):
        '''
        Initialize the neural network.
        :param input_dim (int): Input feature size (excluding coordinates).
        :param latent_size_list (list or None): Hidden layer sizes.
        :param output_dim (int): Output size.
        :param act_name (str): Activation function name.
        :param coord_dim (int): Coordinate dimension, default is 3 (x, y, t).
        '''
        super(LinearNetSP, self).__init__()
        coord_dim = 3 if threeD else 2
        self.coord_dim = coord_dim
        self.input_dim = input_dim + self.coord_dim  # Adjust input_dim to include coordinates

        if act_name not in ACT_FUNC_MAP:
            raise ValueError("The activation function should be one of {}.".format(ACT_FUNC_MAP.keys()))
        act_func = ACT_FUNC_MAP[act_name]

        layer_list = []
        if latent_size_list is not None and len(latent_size_list) > 0:
            layer_list.extend([nn.Linear(self.input_dim, latent_size_list[0]), act_func])
            for i in range(len(latent_size_list) - 1):
                layer_list.extend([nn.Linear(latent_size_list[i], latent_size_list[i + 1]), act_func])
            layer_list.extend([nn.Linear(latent_size_list[-1], output_dim)])
        else:
            layer_list.extend([nn.Linear(self.input_dim, output_dim)])

        self.net = nn.Sequential(*layer_list)
        self.output_dim = output_dim

    def forward(self, data, coords):
        '''
        Forward pass with coordinate input.
        :param data (Tensor): Input features, shape [N, input_dim]
        :param coords (Tensor): Coordinates, shape [N, coord_dim]
        :return: Output of the network.
        '''
        full_input = torch.cat([data, coords], dim=-1)
        return self.net(full_input)

    def forwardWithTime(self, t, data, coords):
        '''
        Forward pass used for ODE solvers; t is provided separately.
        :param t: Time (scalar or tensor) — can be ignored or matched into coords
        :param data (Tensor): Input features, shape [N, input_dim]
        :param coords (Tensor): Coordinates (x, y, t), shape [N, coord_dim]
        '''
        return self.forward(data, coords)

class LinearVAENetSPCond(nn.Module):
    '''
    Fully-connected neural network used for variational autoencoder (VAE) encoder.
    '''
    def __init__(self, input_dim, latent_size_list, output_dim, act_name, threeD=False):
        '''
        Initialize the neural network.
        :param input_dim (int): Input layer size.
        :param latent_size_list (None or list): Either None indicates no hidden layers or a list of integers
                                                representing size of every hidden layers.
        :param output_dim (int): Output layer size.
        :param act_name (str): The name of activation function, should be one of "none" (identity transformation),
                               "sigmoid", "tanh", "softplus", and "relu".
        '''
        super(LinearVAENetSPCond, self).__init__()
        layer_list = []
        if act_name not in ACT_FUNC_MAP:
            raise ValueError("The activation function should be one of {}.".format(ACT_FUNC_MAP.keys()))
        act_func = ACT_FUNC_MAP[act_name]
        input_dim += 2 # spatial coordinates
        if threeD:
            input_dim += 1
        if latent_size_list is not None:
            layer_list.extend([nn.Linear(input_dim, latent_size_list[0]), act_func])
            for i in range(len(latent_size_list) - 1):
                layer_list.extend([nn.Linear(latent_size_list[i], latent_size_list[i + 1]), act_func])
            layer_list.extend([nn.Linear(latent_size_list[-1], output_dim), act_func])
        else:
            layer_list.extend([nn.Linear(input_dim, output_dim)])
        self.net = nn.Sequential(*layer_list)
        self.mu_layer = nn.Linear(output_dim, output_dim)
        self.var_layer = nn.Linear(output_dim, output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim


    def forward(self, data, coord):
        x = torch.cat([data, coord], dim = 1)
        out = self.net(x)
        mu = self.mu_layer(out)
        std = torch.abs(self.var_layer(out)) # avoid incompatible std values
        return mu, std

