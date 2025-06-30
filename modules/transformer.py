import torch
import torch.nn as nn
import numpy as np
import math
from torch.distributions.categorical import Categorical
from einops import rearrange
from tqdm import tqdm

# https://medium.com/@h.nossraty/a-comprehensive-guide-to-pytorchs-nn-transformer-module-a-morse-code-translation-example-8b033f866b18

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):        
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class TransformerModel(nn.Module):
    def __init__(self, 
                 input_vocab_size, 
                 target_vocab_size, 
                 d_model=512, 
                 nhead=8, 
                 num_encoder_layers=3, 
                 num_decoder_layers=3,
                 dim_feedforward=2048,
                 dropout=0.1):
        super(TransformerModel, self).__init__()
        
        self.d_model = d_model

        # Embedding layers
        self.input_embedding = nn.Embedding(input_vocab_size, d_model)
        self.target_embedding = nn.Embedding(target_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model, 
            nhead=nhead, 
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers, 
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
            norm_first=True
        )

        # Output layer
        self.fc_out = nn.Linear(d_model, target_vocab_size)

    def generate_square_subsequent_mask(self, sz):
        mask = torch.triu(torch.ones(sz, sz) * float('-inf'), diagonal=1)
        return mask
    
    def forward(self, src, tgt):
        """
        Performs a forward pass through the Transformer encoding the source sequence to obtain the memory.
        Args:
            src (torch.Tensor): Source sequence tensor of shape (batch_size, src_seq_len).
            tgt (torch.Tensor): Target sequence tensor of shape (batch_size, tgt_seq_len).            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - Output logits from the decoder (batch_size, tgt_seq_len, vocab_size).                
        """

        src_mask = None
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(src.device)

        # Embedding of the source sequence
        src_emb = self.input_embedding(src) * np.sqrt(self.d_model)

        # Apply positional encoding
        src_emb_encoding = self.positional_encoding(src_emb)

        # Embedding of the target sequence
        tgt_emb = self.target_embedding(tgt) * np.sqrt(self.d_model)

        # Apply positional encoding
        tgt_emb_encoding = self.positional_encoding(tgt_emb)
        
        output = self.transformer(src_emb_encoding, tgt_emb_encoding, src_mask=src_mask, tgt_mask=tgt_mask)
        
        return self.fc_out(output)
    
    def forward_with_cache(self, src, tgt, memory):
        """
        Performs a forward pass through the Transformer model with optional encoder output caching.
        If `memory` (encoder output) is provided, skips the encoding step and uses the cached memory.
        Otherwise, encodes the source sequence to obtain the memory.
        Args:
            src (torch.Tensor): Source sequence tensor of shape (batch_size, src_seq_len).
            tgt (torch.Tensor): Target sequence tensor of shape (batch_size, tgt_seq_len).
            memory (torch.Tensor or None): Cached encoder output. If None, the encoder is run on `src`.
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - Output logits from the decoder (batch_size, tgt_seq_len, vocab_size).
                - Encoder memory tensor for potential reuse.
        """

        
        # If memory is provided, we assume it is the output of the encoder
        # and we skip the encoding step for the source sequence.
        if memory is None:
            
            src_mask = None            

            # Embedding of the source sequence
            src_emb = self.input_embedding(src) * np.sqrt(self.d_model)

            # Apply positional encoding
            src_emb_encoding = self.positional_encoding(src_emb)

            # Memmory from the encoder
            memory = self.transformer.encoder(src_emb_encoding, mask=src_mask)

        # Generate target mask
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(src.device)

        # Embedding of the target sequence
        tgt_emb = self.target_embedding(tgt) * np.sqrt(self.d_model)

        # Apply positional encoding
        tgt_emb_encoding = self.positional_encoding(tgt_emb)
        
        output = self.transformer.decoder(tgt_emb_encoding, memory, tgt_mask=tgt_mask)
        
        return self.fc_out(output), memory
    
    def forward_with_cache_montecarlo(self, src, tgt, memory):
        """
        Performs a forward pass through the Transformer model with optional encoder output caching.
        If `memory` (encoder output) is provided, skips the encoding step and uses the cached memory.
        Otherwise, encodes the source sequence to obtain the memory.
        Args:
            src (torch.Tensor): Source sequence tensor of shape (batch_size, src_seq_len).
            tgt (torch.Tensor): Target sequence tensor of shape (batch_size, tgt_seq_len).
            memory (torch.Tensor or None): Cached encoder output. If None, the encoder is run on `src`.
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - Output logits from the decoder (batch_size, tgt_seq_len, vocab_size).
                - Encoder memory tensor for potential reuse.
        """

        n_montecarlo = tgt.shape[1]

        # If memory is provided, we assume it is the output of the encoder
        # and we skip the encoding step for the source sequence.
        if memory is None:
            
            src_mask = None            

            # Embedding of the source sequence
            src_emb = self.input_embedding(src) * np.sqrt(self.d_model)

            # Apply positional encoding
            src_emb_encoding = self.positional_encoding(src_emb)

            # Memmory from the encoder
            memory = self.transformer.encoder(src_emb_encoding, mask=src_mask)

            # Repeat memory for each montecarlo sample and rearrange
            memory = memory.unsqueeze(1).repeat(1, n_montecarlo, 1, 1) 
            memory = rearrange(memory, 'b m s d -> (b m) s d')

        # Reshape tgt to (batch_size, n_montecarlo, tgt_seq_len)
        tgt = rearrange(tgt, 'b m t -> (b m) t')
        
        # Generate target mask
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(src.device)

        # Embedding of the target sequence
        tgt_emb = self.target_embedding(tgt) * np.sqrt(self.d_model)

        # Apply positional encoding
        tgt_emb_encoding = self.positional_encoding(tgt_emb)
        
        output = self.transformer.decoder(tgt_emb_encoding, memory, tgt_mask=tgt_mask)

        output = rearrange(output, '(b m) t d -> b m t d', b=src.shape[0], m=n_montecarlo)
        
        return self.fc_out(output), memory
    
    def predict(self, src, SOS_token=2, EOS_token=3, max_length=15, mode='argmax', montecarlo=1):
        """
        Generates predictions from the model
        Args:
            src (torch.Tensor): Source input tensor of shape (batch_size, ...), typically token indices.
            SOS_token (int, optional): Start-of-sequence token index. Defaults to 2.
            EOS_token (int, optional): End-of-sequence token index. Defaults to 3.
            max_length (int, optional): Maximum length of the generated sequence. Defaults to 15.
            mode (str, optional): Decoding mode, either 'argmax' for greedy decoding or 'sample' for stochastic sampling. Defaults to 'argmax'.
            montecarlo (int, optional): Number of Monte Carlo samples to generate per input. Defaults to 1.
        Returns:
            torch.Tensor: Tensor of shape (batch_size, montecarlo, sequence_length) containing the generated token indices for each sample.
        """
        
        nb = src.shape[0]

        out = []

        for loop in range(montecarlo):
            y_input = torch.full((nb, 1), SOS_token).to(src.device) # (batch_size, 1)

            for _ in range(max_length):
                
                pred = self.forward(src, y_input)                

                if mode == 'argmax':
                    next_item = pred[:, -1, :].topk(1)[1].view(-1).unsqueeze(-1)

                elif mode == 'sample':
                    # Sample from the distribution                    
                    next_item = Categorical(logits=pred[:, -1, :]).sample().unsqueeze(-1)
                                    
                # Concatenate previous input with predicted best word
                y_input = torch.cat((y_input, next_item), dim=1)

            out.append(y_input[:, None, :])

        # Concatenate all montecarlo samples
        y_input = torch.cat(out, dim=1)
            
        return y_input
    
    def predict_with_cache(self, src, SOS_token=2, EOS_token=3, max_length=15, mode='argmax', montecarlo=1):
        """
        Generates predictions from the model using memory caching for efficient decoding.
        Args:
            src (torch.Tensor): Source input tensor of shape (batch_size, ...), typically token indices.
            SOS_token (int, optional): Start-of-sequence token index. Defaults to 2.
            EOS_token (int, optional): End-of-sequence token index. Defaults to 3.
            max_length (int, optional): Maximum length of the generated sequence. Defaults to 15.
            mode (str, optional): Decoding mode, either 'argmax' for greedy decoding or 'sample' for stochastic sampling. Defaults to 'argmax'.
            montecarlo (int, optional): Number of Monte Carlo samples to generate per input. Defaults to 1.
        Returns:
            torch.Tensor: Tensor of shape (batch_size, montecarlo, sequence_length) containing the generated token indices for each sample.
        """        
        
        nb = src.shape[0]

        out = []

        memory = None

        # Loop over the number of montecarlo samples
        for loop in range(montecarlo):

            # Start with SOS token for each batch and montecarlo sample
            y_input = torch.full((nb, 1), SOS_token).to(src.device) # (batch_size, 1)

            # Loop over the maximum length of the sequence
            for _ in range(max_length):
                
                # Predict the next item using the model with cached memory
                pred, memory = self.forward_with_cache(src, y_input, memory)                
                
                # If the mode is 'argmax', take the index of the maximum value in the last dimension
                if mode == 'argmax':
                    next_item = pred[:, -1, :].topk(1)[1].view(-1).unsqueeze(-1)

                # If the mode is 'sample', sample from the distribution
                elif mode == 'sample':
                    # Sample from the distribution                    
                    next_item = Categorical(logits=pred[:, -1, :]).sample().unsqueeze(-1)
                                    
                # Concatenate previous input with predicted best word
                y_input = torch.cat((y_input, next_item), dim=1)

            # Append the generated sequence for this montecarlo sample
            out.append(y_input[:, None, :])

        # Concatenate all montecarlo samples
        y_input = torch.cat(out, dim=1)
            
        return y_input
    
    def predict_with_cache_montecarlo(self, src, SOS_token=2, EOS_token=3, max_length=15, mode='argmax', montecarlo=1):
        """
        Generates predictions from the model using memory caching for efficient decoding and
        supports Monte Carlo sampling for generating multiple sequences per input in parallel
        by merging batches and montecarlo samples. 
        Args:
            src (torch.Tensor): Source input tensor of shape (batch_size, ...), typically token indices.
            SOS_token (int, optional): Start-of-sequence token index. Defaults to 2.
            EOS_token (int, optional): End-of-sequence token index. Defaults to 3.
            max_length (int, optional): Maximum length of the generated sequence. Defaults to 15.
            mode (str, optional): Decoding mode, either 'argmax' for greedy decoding or 'sample' for stochastic sampling. Defaults to 'argmax'.
            montecarlo (int, optional): Number of Monte Carlo samples to generate per input. Defaults to 1.
        Returns:
            torch.Tensor: Tensor of shape (batch_size, montecarlo, sequence_length) containing the generated token indices for each sample.
        """        
        
        nb = src.shape[0]

        memory = None
        
        # Start with SOS token for each batch and montecarlo sample
        y_input = torch.full((nb, montecarlo, 1), SOS_token).to(src.device) # (batch_size, 1)

        # Loop over the maximum length of the sequence
        for _ in tqdm(range(max_length), leave=False):
            
            # Predict the next item using the model with cached memory for all montecarlo samples
            pred, memory = self.forward_with_cache_montecarlo(src, y_input, memory)
            
            # If the mode is 'argmax', take the index of the maximum value in the last dimension
            if mode == 'argmax':
                next_item = pred[:, -1, :].topk(1)[1].view(-1).unsqueeze(-1)

            # If the mode is 'sample', sample from the distribution
            elif mode == 'sample':
                # Sample from the distribution                    
                next_item = Categorical(logits=pred[:, :, -1, :]).sample().unsqueeze(-1)
                                
            # Concatenate previous input with predicted token
            y_input = torch.cat((y_input, next_item), dim=2)
                            
        return y_input
    

model = TransformerModel(
    input_vocab_size=10,
    target_vocab_size=10,
    d_model=256,  # Reduced for faster training
    nhead=8,
    num_encoder_layers=3,
    num_decoder_layers=3,
    dim_feedforward=512,  # Reduced for simplicity
    dropout=0.1
)

# Generate some dummy input and target sequences
src = torch.randint(0, 10, (32, 20))  # (sequence_length, batch_size)
tgt = torch.randint(0, 10, (32, 10)) # (target_sequence_length, batch_size)

out = model(src, tgt)

out = model.predict(src, SOS_token=0)

# # Create dummy masks (you'll need to generate these based on padding in your actual data)
# src_mask = torch.zeros((32, 10)).type(torch.bool) # (batch_size, sequence_length)
# tgt_mask = model.generate_square_subsequent_mask(15).to(tgt.device) # (target_sequence_length, target_sequence_length)
# memory_mask = torch.zeros((15, 10)).type(torch.bool).to(tgt.device) # (target_sequence_length, sequence_length)

# output = model(src, tgt, src_mask, tgt_mask, memory_mask)
# print(output.shape) # Output shape: (target_sequence_length, batch_size, ntoken_tgt)