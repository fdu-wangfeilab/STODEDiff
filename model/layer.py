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

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    time emb to frequency_embedding_size dim, then to hidden_size
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class LinearNetwithT(nn.Module):
    def __init__(self, input_dim, latent_size_list, output_dim, act_name, 
                 time_embed_dim=128, hidden_size=64):
        super().__init__()
        self.original_input_dim = input_dim
        
        # time encoder
        self.timestep_embedder = TimestepEmbedder(
            hidden_size=hidden_size,
            frequency_embedding_size=time_embed_dim
        )
        
        # main network: input dimension = number of genes + hidden size of the time encoding
        layer_list = []
        act_func = ACT_FUNC_MAP[act_name]
        
        if latent_size_list is not None:
            layer_list.extend([
                nn.Linear(input_dim + hidden_size, latent_size_list[0]), 
                act_func
            ])
            for i in range(len(latent_size_list) - 1):
                layer_list.extend([
                    nn.Linear(latent_size_list[i], latent_size_list[i + 1]), 
                    act_func
                ])
            layer_list.extend([
                nn.Linear(latent_size_list[-1], output_dim), 
                act_func
            ])
        else:
            layer_list.extend([
                nn.Linear(input_dim + hidden_size, output_dim)
            ])
        
        self.net = nn.Sequential(*layer_list)
    
    def forwardWithTime(self, t, data):
        batch_size = data.shape[0]
        
        # make sure t has the right shape
        if not isinstance(t, torch.Tensor):
            t = torch.tensor([t], device=data.device)
        elif t.dim() == 0:
            t = t.unsqueeze(0)
        
        # expand t if all cells share the same time
        if t.numel() == 1:
            t = t.expand(batch_size)
        
        # time encoding
        t_emb = self.timestep_embedder(t)  # shape: (batch_size, hidden_size)
        
        # concatenate data and time encoding
        combined = torch.cat([data, t_emb], dim=1)
        
        return self.net(combined)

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
        # cond_out = self.condEmbd(cond)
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

class LinearVAENet(nn.Module):
    '''
    Fully-connected neural network used for variational autoencoder (VAE) encoder.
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
        super(LinearVAENet, self).__init__()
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
        self.mu_layer = nn.Linear(output_dim, output_dim)
        self.var_layer = nn.Linear(output_dim, output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim


    def forward(self, data):
        out = self.net(data)
        mu = self.mu_layer(out)
        std = torch.abs(self.var_layer(out)) # avoid incompatible std values
        return mu, std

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

