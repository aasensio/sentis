import torch

from torch import nn
from torch.nn import functional as F

from vector_quantize_pytorch import VectorQuantize, Sequential
from einops import rearrange

class Encoder(nn.Module):
    def __init__(
        self,
        num_input,
        num_hiddens,
        num_layers,
        num_output,
    ):
        super().__init__()

        model = nn.Sequential()
        
        model.add_module("init", nn.Linear(num_input, num_hiddens))
        model.add_module("init_gelu", nn.GELU())
        
        for i in range(num_layers):
            model.add_module(f"mlp_{i}", nn.Linear(num_hiddens, num_hiddens))
            model.add_module(f"gelu_{i}", nn.GELU())
                         
        model.add_module("final", nn.Linear(num_hiddens, num_output))

        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out
    

class Decoder(nn.Module):
    def __init__(
        self,
        num_input,
        num_hiddens,
        num_layers,
        num_output
    ):
        super().__init__()

        model = nn.Sequential()
        
        model.add_module("init", nn.Linear(num_input, num_hiddens))
        model.add_module("init_gelu", nn.GELU())
        
        for i in range(num_layers):
            model.add_module(f"mlp_{i}", nn.Linear(num_hiddens, num_hiddens))
            model.add_module(f"gelu_{i}", nn.GELU())
                         
        model.add_module("final", nn.Linear(num_hiddens, num_output))

        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out


class VQVAE(nn.Module):
    def __init__(
        self,
        num_input,
        num_hiddens,
        num_layers,
        num_vectors,
        embedding_dim,
        num_embeddings,
        vq_kwargs,
    ):
        super().__init__()
        self.encoder = Encoder(
            num_input=num_input,
            num_hiddens=num_hiddens,
            num_layers=num_layers,
            num_output=num_vectors * embedding_dim,
        )
        
        self.vq = VectorQuantize(dim=embedding_dim,
                                  codebook_size=num_embeddings,
                                  **vq_kwargs,
                                  )
        
        self.decoder = Decoder(
            num_input=num_vectors * embedding_dim,
            num_hiddens=num_hiddens,
            num_layers=num_layers,
            num_output=num_input
        )
        
    def forward(self, x):
        enc = self.encoder(x)

        enc = rearrange(enc, 'b (v d) -> b v d', v=self.vq.dim)
        
        quantize, encoding_indices, commitment_loss = self.vq(enc)

        quantize = rearrange(quantize, 'b v d -> b (v d)')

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
            "num_input": 7,
            "num_hiddens": 64,
            "num_layers": 3,
            "num_vectors": 3,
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

    x = torch.randn(32, 7)
    out = model(x)

    # print(x.shape)
    # print(out['x_recon'].shape)