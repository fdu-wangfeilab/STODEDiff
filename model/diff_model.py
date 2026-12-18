import torch
import torch.nn as nn
import numpy as np
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
import torch.nn.functional as F
from model.layer import *
import torch.distributions as dist
from model.layer import *
import itertools

def linear(*args, **kwargs):
    """
    Create a linear module.
    """
    return nn.Linear(*args, **kwargs)

# ----------------- Helpers -----------------
def timestep_embedding(timesteps, dim):
    """
    sinusoidal timestep embedding, matching the legacy guided_diffusion order.
    timesteps: (B,) long tensor
    returns (B, dim)
    """
    assert len(timesteps.shape) == 1
    half = dim // 2
    freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(0, half, dtype=torch.float32) / half).to(timesteps.device)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0,1))
    return emb


# ----------------- FiLM -----------------
class FiLM(nn.Module):
    def __init__(self, cond_dim, model_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, model_dim*2),
            nn.SiLU(),
            nn.Linear(model_dim*2, model_dim*2)
        )
    def forward(self, x, cond):
        # x: (B, L, D), cond: (B, cond_dim)
        gamma_beta = self.net(cond)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(1)
        beta  = beta.unsqueeze(1)
        return x * (1 + gamma) + beta


# ----------------- Condition -> tokens -----------------
class ConditionToTokens(nn.Module):
    def __init__(self, cond_dim, n_tokens, token_dim):
        super().__init__()
        self.n_tokens = n_tokens
        self.proj = nn.Sequential(
            nn.Linear(cond_dim, token_dim * n_tokens),
            nn.SiLU(),
            nn.Linear(token_dim * n_tokens, token_dim * n_tokens)
        )
    def forward(self, cond):
        B = cond.shape[0]
        out = self.proj(cond).view(B, self.n_tokens, -1)
        return out



ACT_FUNC_MAP = {
    'relu': nn.ReLU(),
    'tanh': nn.Tanh(),
    'sigmoid': nn.Sigmoid(),
    'softplus': nn.Softplus(),
    'none': nn.Identity()
}


class VAE_SPCond(nn.Module):
    '''
    vae model.
    '''
    def __init__(self, input_dim, latent_dim, output_dim, latent_encoder, obs_decoder):
        '''
        Initialize scNODE model.
        :param input_dim (int): Input space size.
        :param latent_dim (int): Latent space size.
        :param output_dim (int): Output space size.
        :param latent_encoder (LinearVAENet): VAE encoder.
        :param diffeq_decoder (ODE): Differential equation solver.
        :param obs_decoder (LinearNet): VAE decoder.
        '''
        super(VAE_SPCond, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        # -----
        assert isinstance(latent_encoder, LinearVAENetSPCond)
        self.encoder = latent_encoder
        self.decoder = obs_decoder

    def forward(self, data, sp_cond=None):
        '''
        Compute latent variables corresponding to a list of expression matrices.
        :param data (list of torch.FloatTensor): A list of cell-by-gene expression matrices at every timepoint.
        :return:
            (list of np.ndarray) A list of latent variables obtained from VAE encoding.
            (list of np.ndarray) A list of VAE reconstructed data.
        '''
        latent_list = []
        recons_list = []
        for t, t_data in enumerate(data):
            latent_mean, latent_std = self.encoder(torch.FloatTensor(t_data))
            latent_sample = self._sampleGaussian(latent_mean, latent_std)
            recon_obs = self.decoder(latent_sample)
            latent_list.append(latent_sample)
            recons_list.append(recon_obs)
        return latent_list, recons_list


    def _sampleGaussian(self, mean, std):
        '''
        Sampling with the re-parametric trick.
        '''
        d = dist.normal.Normal(torch.Tensor([0.]), torch.Tensor([1.]))
        r = d.sample(mean.size()).squeeze(-1).to(mean.device)
        x = r * std.float() + mean.float()
        return x
    def encode(self, data, coord):
        latent_mean, latent_std = self.encoder(data, coord)
        z = self._sampleGaussian(latent_mean, latent_std)
        return z
    def decode(self, data):
        recon_obs = self.decoder(data)
        return recon_obs
    
        
    def encodeBatch(
            self, 
            dataloader, 
            device='cuda', 
            out='latent', 
            batch_id=None,
            return_idx=False, 
            eval=False
        ):
        """
        Inference
        
        Parameters
        ----------
        dataloader
            An iterable over the given dataset for inference.
        device
            'cuda' or 'cpu' for . Default: 'cuda'.
        out
            The inference layer for output. If 'latent', output latent feature z. If 'impute', output imputed gene expression matrix. Default: 'latent'. 
        batch_id
            If None, use batch 0 decoder to infer for all samples. Else, use the corresponding decoder according to the sample batch id to infer for each sample.
        return_idx
            Whether return the dataloader sample index. Default: False.
        eval
            If True, set the model to evaluation mode. If False, set the model to train mode. Default: False.
        
        Returns
        -------
        Inference layer and sample index (if return_idx=True).
        """
        if eval:
            self.eval()
        else:
            self.train()
        # indices = np.zeros(dataloader.dataset.shape[0])
        indices = np.zeros(len(dataloader.dataset))
        if out == 'latent':
            output = np.zeros((len(dataloader.dataset), self.latent_dim))
            start_idx = 0
            for x,y in dataloader:
                x = x.float()
                
                latent_mean, latent_std = self.encoder(x, y)
                z = self._sampleGaussian(latent_mean, latent_std)
                batch_size = x.shape[0]
                end_idx = start_idx + batch_size
                output[start_idx:end_idx] = z.detach().cpu().numpy()
                indices[start_idx:end_idx] = np.arange(start_idx, end_idx)
                start_idx = end_idx
                # z = torch.clamp(z, -1, 1)
                # idx = idx.detach().cpu().numpy()
                # output[idx] = z.detach().cpu().numpy()
                # indices[idx] = idx

        if return_idx:
            return output, indices
        else:
            return output


class TimeEmbedding(nn.Module):  
    def __init__(self, hidden_dim):  
        super(TimeEmbedding, self).__init__()  
        self.time_embed = nn.Sequential(  
            nn.Linear(hidden_dim, hidden_dim),  
            nn.SiLU(),  
            nn.Linear(hidden_dim, hidden_dim),  
        )  
        self.hidden_dim = hidden_dim
  
    def forward(self, t):  
        return self.time_embed(timestep_embedding(t, self.hidden_dim).squeeze(1))  

class ResidualBlock(nn.Module):  
    def __init__(self, in_features, out_features, time_features):  
        super(ResidualBlock, self).__init__()  
        self.fc = nn.Linear(in_features, out_features)  
        self.norm = nn.LayerNorm(out_features) 
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            linear(
                time_features,
                out_features,
            ),
        ) 
        self.act = nn.SiLU()  
        self.drop = nn.Dropout(0)  
  
    def forward(self, x, emb):  
        h = self.fc(x)  
        h = h + self.emb_layer(emb)  
        h = self.norm(h)  
        h = self.act(h)  
        h = self.drop(h)  
        return h  

class FourierFeatureEmbedding(nn.Module):
    def __init__(self, input_dim=2, num_frequencies=6):  # L=6
        super().__init__()
        self.num_frequencies = num_frequencies
        self.freq_bands = 2.0 ** torch.arange(num_frequencies) * torch.pi  # [L]

    def forward(self, x):  # x: [B, 2]
        x = x.unsqueeze(-1)  # [B, 2, 1]
        x_proj = x * self.freq_bands.to(x.device)  # [B, 2, L]
        x_sin = torch.sin(x_proj)  # [B, 2, L]
        x_cos = torch.cos(x_proj)  # [B, 2, L]
        return torch.cat([x_sin, x_cos], dim=-1).view(x.size(0), -1)  # [B, 2 * L * 2]

def positional_encoding(x, B=10):
    freqs = 2.0 ** torch.arange(B).float().to(x.device) * np.pi
    x_proj = x[..., None] * freqs  # (B, 3, F)
    return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1).view(x.shape[0], -1)

def maybe_drop_cond(y, drop_prob=0.4):
    t = torch.rand(1).item()
    if t < drop_prob:
        return None
    return y

# Self-Attention block
class SelfAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        attn = self.softmax((q @ k.T) / (C ** 0.5))  # [B, B]
        out = attn @ v  # [B, C]
        return self.proj(out) 

# SE block (channel attention)
class SEBlock(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )
    def forward(self, x):
        y = self.fc(x.mean(dim=0, keepdim=True))
        return x * y
    

class Cell_Unet_SP(nn.Module):  
    def __init__(self, input_dim=2, latent_dim = 128, hidden_num=[2000,1000,500,500], dropout=0.1, device = 'cuda:3', num_classes=11):  
        super(Cell_Unet_SP, self).__init__()  
        self.hidden_num = hidden_num  
    
        self.time_embedding = TimeEmbedding(hidden_num[0])  
        self.cond_embed = nn.Linear(latent_dim, hidden_num[0])
        self.class_embed = nn.Embedding(num_classes, hidden_num[0])
        self.fourier = FourierFeatureEmbedding(input_dim=2, num_frequencies=6)
        
        # coordinate embedding
        self.xyz_embed = nn.Sequential(
            nn.Linear(3, hidden_num[0]),   # hidden size matches the time embedding
            nn.SiLU(),
            nn.LayerNorm(hidden_num[0])
        )
        self.cond_dim = 512
        # self.cond_dim = 6144#2048
        self.xy_embed = nn.Sequential(
            # nn.Linear(40, hidden_num[0]),  # positional encoding -> hidden_num[0]
            nn.Linear(60, hidden_num[0]),  # positional encoding -> hidden_num[0]
            # nn.Linear(2, hidden_num[0]),   # hidden size matches the time embedding
            nn.SiLU(),
            nn.LayerNorm(hidden_num[0])
        )
        self.pos_emb = nn.Sequential(
            nn.Linear(2, input_dim),  # output dimension equals that of z
            # nn.SiLU()
        )
        self.final_cond_map = nn.Sequential(
            nn.Linear(hidden_num[0] * 3, hidden_num[0]),
            nn.SiLU(),
            nn.LayerNorm(hidden_num[0])
        )
        # Create layers dynamically  
        self.layers = nn.ModuleList()  
        self.attn_blocks = nn.ModuleList()  # attention blocks
        self.se_blocks = nn.ModuleList()    # SE blocks
        self.adalns = nn.ModuleList()  # AdaLN blocks
        self.cond_layers = nn.ModuleList()  # conditioning layer

        self.layers.append(ResidualBlock(input_dim, hidden_num[0], hidden_num[0]))
        self.attn_blocks.append(SelfAttention(hidden_num[0]))
        self.se_blocks.append(SEBlock(hidden_num[0]))
        # self.adalns.append(AdaLN(hidden_dim=hidden_num[0], cond_dim=3))  # AdaLN for input layer
        # self.adalns.append(AdaLN(hidden_dim=hidden_num[0], cond_dim=2))  # AdaLN for input layer
        self.adalns.append(AdaLN(hidden_dim=hidden_num[0], cond_dim=self.cond_dim))  # AdaLN for input layer
        # self.adalns.append(AdaLN(hidden_dim=hidden_num[0], cond_dim=40))  # AdaLN for input layer
        # self.adalns.append(AdaLN(hidden_dim=hidden_num[0], cond_dim=latent_dim))  # AdaLN for input layer
        self.cond_layers.append(nn.Linear(hidden_num[0], hidden_num[0]))  # conditioning layer


        for i in range(len(hidden_num)-1):  
            self.layers.append(ResidualBlock(hidden_num[i], hidden_num[i+1], hidden_num[0]))  
            self.attn_blocks.append(SelfAttention(hidden_num[i+1]))
            self.se_blocks.append(SEBlock(hidden_num[i+1]))
            # self.adalns.append(AdaLN(hidden_dim=hidden_num[i+1], cond_dim=3))  # AdaLN for middle layers
            # self.adalns.append(AdaLN(hidden_dim=hidden_num[i+1], cond_dim=2))  # AdaLN for middle layers
            self.adalns.append(AdaLN(hidden_dim=hidden_num[i+1], cond_dim=self.cond_dim))  # AdaLN for middle layers
            # self.adalns.append(AdaLN(hidden_dim=hidden_num[i+1], cond_dim=40))  # AdaLN for middle layers
            # self.adalns.append(AdaLN(hidden_dim=hidden_num[i+1], cond_dim=latent_dim))  # AdaLN for middle layers
            self.cond_layers.append(nn.Linear(hidden_num[0], hidden_num[i+1]))  # conditioning layer
  
        self.reverse_layers = nn.ModuleList()  
        self.reverse_attn = nn.ModuleList()
        self.reverse_se = nn.ModuleList()
        self.reverse_adalns = nn.ModuleList()
        self.reverse_cond_layers = nn.ModuleList()  # conditioning layer

        for i in reversed(range(len(hidden_num)-1)):  
            self.reverse_layers.append(ResidualBlock(hidden_num[i+1], hidden_num[i], hidden_num[0]))  
            self.reverse_attn.append(SelfAttention(hidden_num[i]))
            self.reverse_se.append(SEBlock(hidden_num[i]))
            # self.reverse_adalns.append(AdaLN(hidden_dim=hidden_num[i], cond_dim=3))  # AdaLN for reverse layers
            # self.reverse_adalns.append(AdaLN(hidden_dim=hidden_num[i], cond_dim=2))  # AdaLN for reverse layers
            self.reverse_adalns.append(AdaLN(hidden_dim=hidden_num[i], cond_dim=self.cond_dim))  # AdaLN for reverse layers
            # self.reverse_adalns.append(AdaLN(hidden_dim=hidden_num[i], cond_dim=40))  # AdaLN for reverse layers
            # self.reverse_adalns.append(AdaLN(hidden_dim=hidden_num[i], cond_dim=latent_dim))  # AdaLN for reverse layers
            self.reverse_cond_layers.append(nn.Linear(hidden_num[0], hidden_num[i]))
  
        self.out1 = nn.Linear(hidden_num[0], int(hidden_num[1]*2))  
        self.norm_out = nn.LayerNorm(int(hidden_num[1]*2))
        self.out2 = nn.Linear(int(hidden_num[1]*2), input_dim, bias=True)

        self.act = nn.SiLU()  
        self.drop = nn.Dropout(dropout)
        self.device = device  
    def positional_encoding(x, B=10):
        freqs = 2.0 ** torch.arange(B).float().to(x.device) * np.pi
        x_proj = x[..., None] * freqs  # (B, 3, F)
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1).view(x.shape[0], -1)

    def forward(self, x_input, t, y=None, y2 = None,condi_flag = None, p1=None, **kwargs):  
        t = t.to(self.device)
        x_input = x_input.to(self.device)
        emb = self.time_embedding(t)  
        
        if y is not None:
            y = y.to(self.device).float()
            y_emb = self.cond_embed(y)  # [B, hidden_dim]
            emb = emb + y_emb  # condition added to the time embedding
        if condi_flag == None and y2 != None:
            y2 = maybe_drop_cond(y2, drop_prob=p1)
        if y2 is not None:
            y2 = y2.to(self.device).float()
            # y2 = self.fourier(y2)
            y2 = positional_encoding(y2, B=10)
            y2_emb = self.xy_embed(y2)
            # y2 = y2.to(self.device).int() # using
            # y2_emb = self.class_embed(y2) # using
            # emb = emb + y2_emb  # condition added to the time embedding
        else :
            y2_emb = torch.zeros((x_input.shape[0], self.hidden_num[0]), device=self.device)
            # y2_emb = torch.zeros((x_input.shape[0], 40), device=self.device)
        x = x_input.float()  
        # x += self.pos_emb(y2)
  
        # Forward pass with history saving  
        history = []  
        # for layer in self.layers:  
        #     x = layer(x, emb)  
        #     history.append(x)  
        for layer, attn, se, adaln in zip(self.layers, self.attn_blocks, self.se_blocks, self.adalns):
        # for layer, attn, se in zip(self.layers, self.attn_blocks, self.se_blocks):
            x = layer(x, emb)
            # x = attn(x)
            # x = se(x)
            # x = adaln(x, y2)
            x = adaln(x, y2_emb)
            # x = adaln(x, y)
            history.append(x)
        
        history.pop()
  
        # Reverse pass with skip connections  
        # for layer in self.reverse_layers:  
        #     x = layer(x, emb)  
        #     x = x + history.pop()  # Skip connection  
        for layer, attn, se ,adaln in zip(self.reverse_layers, self.reverse_attn, self.reverse_se, self.reverse_adalns):
        # for layer, attn, se  in zip(self.reverse_layers, self.reverse_attn, self.reverse_se):
            x = layer(x, emb)
            # x = attn(x)
            # x = se(x)
            # x = adaln(x, y2)
            x = adaln(x, y2_emb)
            # x = adaln(x, y)
            x = x + history.pop()
  
        x = self.out1(x)  
        x = self.norm_out(x)
        x = self.act(x)  
        x = self.out2(x)  
        return x  
    def forward2(self, x_input, t, y=None, y2 = None,condi_flag = None, **kwargs):  
        t = t.to(self.device)
        x_input = x_input.to(self.device)
        emb = self.time_embedding(t)  
        if y is not None:
            y = y.to(self.device).float()
            y_emb = self.cond_embed(y)  # [B, hidden_dim]
            emb = emb + y_emb  # condition added to the time embedding
        if y2 is not None:
        #     # y2 = y2.to(self.device).float()
            y2 = y2.to(self.device).int()
        #     y2_emb = self.class_embed(y2)
        #     emb = emb + y2_emb  # condition added to the time embedding
        x = x_input.float()  
  
        # Forward pass with history saving  
        history = []  
        # for layer in self.layers:  
        #     x = layer(x, emb)  
        #     history.append(x)  
        for layer, attn, se, adaln, cond_layer in zip(self.layers, self.attn_blocks, self.se_blocks, self.adalns, self.cond_layers):
            x = layer(x, emb)
            # x = attn(x)
            # x = se(x)
            # x = adaln(x, y2)
            tmp_cond = self.class_embed(y2)
            tmp_cond = cond_layer(tmp_cond)
            x = adaln(x, tmp_cond)
            history.append(x)
        
        history.pop()
  
        # Reverse pass with skip connections  
        # for layer in self.reverse_layers:  
        #     x = layer(x, emb)  
        #     x = x + history.pop()  # Skip connection  
        for layer, attn, se ,adaln, cond_layer in zip(self.reverse_layers, self.reverse_attn, self.reverse_se, self.reverse_adalns, self.reverse_cond_layers):
            x = layer(x, emb)
            # x = attn(x)
            # x = se(x)
            # x = adaln(x, y2)
            tmp_cond = self.class_embed(y2)
            tmp_cond = cond_layer(tmp_cond)
            x = adaln(x, tmp_cond)
            x = x + history.pop()
  
        x = self.out1(x)  
        x = self.norm_out(x)
        x = self.act(x)  
        x = self.out2(x)  
        return x  

    def forward3(self, x_input, t, y=None, y2 = None,condi_flag = None, **kwargs):  
        t = t.to(self.device)
        x_input = x_input.to(self.device)
        t_emb = self.time_embedding(t)  
        if y is not None:
            y = y.to(self.device).float()
            y_emb = self.cond_embed(y)  # [B, hidden_dim]
            # emb = emb + y_emb  # condition added to the time embedding
        if y2 is not None:
            y2 = y2.to(self.device).float()
            y2_emb = self.xy_embed(y2)
            # emb = emb + y2_emb  # condition added to the time embedding
        emb_concat = torch.cat([t_emb, y_emb, y2_emb], dim=-1) 
        emb = self.final_cond_map(emb_concat)
        x = x_input.float()  
  
        # Forward pass with history saving  
        history = []  
        # for layer in self.layers:  
        #     x = layer(x, emb)  
        #     history.append(x)  
        for layer, attn, se in zip(self.layers, self.attn_blocks, self.se_blocks):
            x = layer(x, emb)
            # x = attn(x)
            # x = se(x)
            history.append(x)
        
        history.pop()
  
        # Reverse pass with skip connections  
        # for layer in self.reverse_layers:  
        #     x = layer(x, emb)  
        #     x = x + history.pop()  # Skip connection  
        for layer, attn, se in zip(self.reverse_layers, self.reverse_attn, self.reverse_se):
            x = layer(x, emb)
            # x = attn(x)
            # x = se(x)
            x = x + history.pop()
  
        x = self.out1(x)  
        x = self.norm_out(x)
        x = self.act(x)  
        x = self.out2(x)  
        return x  
