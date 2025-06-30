import torch

from torch import nn
from torch.nn import functional as F

from vector_quantize_pytorch import VectorQuantize, Sequential

class DoubleConv(nn.Module):
    """(conv+BN+ReLU+conv+BN+ReLU)(x) + x"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1, bias=True),
            # nn.BatchNorm2d(mid_channels),
            nn.GELU(),
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1, bias=True),
            # nn.BatchNorm2d(out_channels),
            # nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return F.gelu(self.double_conv(x) + x)

class Encoder(nn.Module):
    def __init__(
        self,
        in_channels,
        num_hiddens,
        num_downsampling_layers,
    ):
        super().__init__()

        model = nn.Sequential()
        
        model.add_module("init", nn.Conv1d(in_channels=in_channels, out_channels=num_hiddens, kernel_size=3, padding=1))
        
        for i in range(num_downsampling_layers):
            model.add_module(f"conv_{i}", DoubleConv(num_hiddens, num_hiddens))
            model.add_module(f"maxp_{i}", nn.MaxPool1d(2))
                         
        model.add_module("final",  DoubleConv(num_hiddens, num_hiddens))

        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out
    

class Decoder(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_hiddens,
        num_upsampling_layers,
        final_channels
    ):
        super().__init__()

        model = nn.Sequential()
        
        model.add_module("init", nn.Conv1d(in_channels=embedding_dim, out_channels=num_hiddens, kernel_size=1))
        
        for i in range(num_upsampling_layers):
            model.add_module(f"upsa_{i}", nn.Upsample(scale_factor=2, mode='linear', align_corners=True))
            model.add_module(f"conv_{i}", DoubleConv(num_hiddens, num_hiddens))            
                         
        model.add_module("final", nn.Conv1d(in_channels=num_hiddens, out_channels=final_channels, kernel_size=1))

        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out


class VQVAE(nn.Module):
    def __init__(
        self,
        in_channels,
        num_hiddens,
        num_downsampling_layers,        
        embedding_dim,
        num_embeddings,
        vq_kwargs,
    ):
        super().__init__()
        self.encoder = Encoder(
            in_channels,
            num_hiddens,
            num_downsampling_layers
        )

        self.pre_vq_conv = nn.Conv1d(
            in_channels=num_hiddens, out_channels=embedding_dim, kernel_size=1
        )
        
        self.vq = VectorQuantize(dim=embedding_dim,
                                  codebook_size=num_embeddings,                                   
                                  **vq_kwargs,
                                  )
        
        self.decoder = Decoder(
            embedding_dim,
            num_hiddens,
            num_downsampling_layers,
            in_channels
        )
        
    def forward(self, x):
        enc = self.encoder(x)
        enc_proj = self.pre_vq_conv(enc)
        
        quantize, encoding_indices, commitment_loss = self.vq(enc_proj)

        x_recon = self.decoder(quantize)
                
        return {            
            "commitment_loss": commitment_loss,
            "x_recon": x_recon,            
            "encoding_indices": encoding_indices,
        }
    
    def encode(self, x):
        enc = self.encoder(x)
        enc_proj = self.pre_vq_conv(enc)
        
        quantize, encoding_indices, commitment_loss = self.vq(enc_proj)
                
        return encoding_indices
    
if __name__ == '__main__':

    model_args = {
            "in_channels": 1,
            "num_hiddens": 64,
            "num_downsampling_layers": 3,
            "embedding_dim": 64,
            "num_embeddings": 256,
            "vq_kwargs": {                
                "decay": 0.8,
                "rotation_trick": True,
                "straight_through": False,
                "kmeans_init": False,
                "channel_last": False,
            },
            # "num_residual_layers": 2,
            # "num_residual_hiddens": 32,
        }
    
    model = VQVAE(**model_args)

    x = torch.randn(32, 1, 112)
    out = model(x)

    # print(x.shape)
    # print(out['x_recon'].shape)