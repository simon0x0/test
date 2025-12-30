#!/usr/bin/env python
# coding: utf-8

# # Transformer
# 
# In this assignment, you’ll explore the Transformer architecture, a neural network that leverages parallel processing to significantly accelerate training.
#
# **After this assignment you'll be able to**:
# 
# * Create positional encodings to capture sequential relationships in data
# * Calculate scaled dot-product self-attention with word embeddings
# * Implement masked multi-head attention
# * Build and train a Transformer model
# 
# 
# <a name='0'></a>
# Run the following cell to load the packages you'll need.

# In[ ]:
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import time
import numpy as np
import matplotlib.pyplot as plt
import math

# tqdm is purely for progress bars, keeping it
from tqdm import tqdm_notebook as tqdm


# <a name='1'></a>
# ## 1 - Positional Encoding
# 
# In sequence‑to‑sequence tasks, the order of data is crucial to meaning. RNNs process inputs sequentially, so positional information is naturally preserved. Transformers, by contrast, use multi‑head attention and process all inputs simultaneously, which speeds up training but discards order information. Positional encoding solves this by explicitly representing input positions with sine and cosine functions, allowing the model to capture sequence order.
#     
# $$
# PE_{(pos, 2i)}= sin\left(\frac{pos}{{10000}^{\frac{2i}{d}}}\right)
# \tag{1}$$
# <br>
# $$
# PE_{(pos, 2i+1)}= cos\left(\frac{pos}{{10000}^{\frac{2i}{d}}}\right)
# \tag{2}$$
# 
# * $d$ is the dimension of the word embedding and positional encoding
# * $pos$ is the position of the word.
# * $i$ refers to each of the different dimensions of the positional encoding.
# 
# To develop some intuition about positional encodings, you can think of them broadly as a feature that contains the information about the relative positions of words. The sum of the positional encoding and word embedding is ultimately what is fed into the model. If you just hard code the positions in, say by adding a matrix of 1's or whole numbers to the word embedding, the semantic meaning is distorted. Conversely, the values of the sine and cosine equations are small enough (between -1 and 1) that when you add the positional encoding to a word embedding, the word embedding is not significantly distorted, and is instead enriched with positional information. Using a combination of these two equations helps your Transformer network attend to the relative positions of your input data.  
# 
# **Note:** In the lectures KC uses vertical vectors, but in this assignment all vectors are horizontal. All matrix multiplications should be adjusted accordingly.
# 
# <a name='1-1'></a>
# ### 1.1 - Sine and Cosine Angles
# 
# Notice that even though the sine and cosine positional encoding equations take in different arguments (`2i` versus `2i+1`, or even versus odd numbers) the inner terms for both equations are the same: $$\theta(pos, i, d) = \frac{pos}{10000^{\frac{2i}{d}}} \tag{3}$$
# 
# Consider the inner term as you calculate the positional encoding for a word in a sequence.<br> 
# $PE_{(pos, 0)}= sin\left(\frac{pos}{{10000}^{\frac{0}{d}}}\right)$, since solving `2i = 0` gives `i = 0` <br>
# $PE_{(pos, 1)}= cos\left(\frac{pos}{{10000}^{\frac{0}{d}}}\right)$, since solving `2i + 1 = 1` gives `i = 0`
# 
# The angle is the same for both! The angles for $PE_{(pos, 2)}$ and $PE_{(pos, 3)}$ are the same as well, since for both, `i = 1` and therefore the inner term is $\left(\frac{pos}{{10000}^{\frac{1}{d}}}\right)$. This relationship holds true for all paired sine and cosine curves:
# 
# |      k         | <code>       0      </code>|<code>       1      </code>|<code>       2      </code>|<code>       3      </code>| <code> ... </code> |<code>      d - 2     </code>|<code>      d - 1     </code>| 
# | ---------------- | :------: | ----------------- | ----------------- | ----------------- | ----- | ----------------- | ----------------- |
# | encoding(0) = |[$sin(\theta(0, 0, d))$| $cos(\theta(0, 0, d))$| $sin(\theta(0, 1, d))$| $cos(\theta(0, 1, d))$|... |$sin(\theta(0, d//2, d))$| $cos(\theta(0, d//2, d))$]|
# | encoding(1) = | [$sin(\theta(1, 0, d))$| $cos(\theta(1, 0, d))$| $sin(\theta(1, 1, d))$| $cos(\theta(1, 1, d))$|... |$sin(\theta(1, d//2, d))$| $cos(\theta(1, d//2, d))$]|
# ...
# | encoding(pos) = | [$sin(\theta(pos, 0, d))$| $cos(\theta(pos, 0, d))$| $sin(\theta(pos, 1, d))$| $cos(\theta(pos, 1, d))$|... |$sin(\theta(pos, d//2, d))$| $cos(\theta(pos, d//2, d))]$|
# 
# 
# <a name='ex-1'></a>
# ### Exercise 1 - get_angles
# 
# Implement the function `get_angles()` to calculate the possible angles for the sine and cosine positional encodings
# 
# **Hints**
# 
# - If `k = [0, 1, 2, 3, 4, 5]`, then, `i` must be `i = [0, 0, 1, 1, 2, 2]`
# - `i = k//2`

# In[ ]:

# UNQ_C1 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)
# FUNCTION get_angles
def get_angles(pos, k, d):
    """
    Get the angles for the positional encoding
    
    Arguments:
        pos -- Column vector containing the positions [[0], [1], ...,[N-1]]
        k --   Row vector containing the dimension span [[0, 1, 2, ..., d-1]]
        d(integer) -- Encoding size
    
    Returns:
        angles -- (pos, d) numpy array 
    """
    
    # START CODE HERE


    # END CODE HERE    
    return angles


# In[ ]:

# Example (No public_tests file provided, so running manual check)
position = 4
d_model = 8
pos_m = np.arange(position)[:, np.newaxis]
dims = np.arange(d_model)[np.newaxis, :]
print(get_angles(pos_m, dims, d_model))


# <a name='1-2'></a>
# ### 1.2 - Sine and Cosine Positional Encodings
# 
# Now you can use the angles you computed to calculate the sine and cosine positional encodings.
#
# <a name='ex-2'></a>
# ### Exercise 2 - positional_encoding
# 
# Implement the function `positional_encoding()` to calculate the sine and cosine  positional encodings
# 
# **Reminder:** Use the sine equation when $i$ is an even number and the cosine equation when $i$ is an odd number.
# 
# #### Additional Hints
# * You may find 
# [np.newaxis](https://numpy.org/doc/stable/reference/arrays.indexing.html) useful depending on the implementation you choose. 

# In[ ]:


# UNQ_C2 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)
# FUNCTION positional_encoding
def positional_encoding(positions, d):
    """
    Precomputes a matrix with all the positional encodings 
    
    Arguments:
        positions (int) -- Maximum number of positions to be encoded 
        d (int) -- Encoding size 
    
    Returns:
        pos_encoding -- (1, position, d_model) A matrix with the positional encodings
    """
    # START CODE HERE
    # initialize a matrix angle_rads of all the angles
  
    # apply sin to even indices in the array; 2i
  
    # apply cos to odd indices in the array; 2i+1

    # END CODE HERE
    
    pos_encoding = angle_rads[np.newaxis, ...]
    
    return torch.tensor(pos_encoding, dtype=torch.float32)


# In[ ]:

# Nice work calculating the positional encodings! Now you can visualize them.
# In[ ]:

pos_encoding = positional_encoding(50, 512)

print (pos_encoding.shape)

plt.pcolormesh(pos_encoding[0], cmap='RdBu')
plt.xlabel('d')
plt.xlim((0, 512))
plt.ylabel('Position')
plt.colorbar()
plt.show()


# Each row represents a positional encoding - notice how none of the rows are identical! You have created a unique positional encoding for each of the words.

# <a name='2'></a>
# ## 2 - Masking
# 
# There are two types of masks that are useful when building your Transformer network: the *padding mask* and the *look-ahead mask*. Both help the softmax computation give the appropriate weights to the words in your input sentence. 
# 
# <a name='2-1'></a>
# ### 2.1 - Padding Mask
# 
# Oftentimes your input sequence will exceed the maximum length of a sequence your network can process. Let's say the maximum length of your model is five, it is fed the following sequences:
# 
#     [["Do", "you", "know", "when", "Jane", "is", "going", "to", "visit", "Africa"], 
#      ["Jane", "visits", "Africa", "in", "September" ],
#      ["Exciting", "!"]
#     ]
# 
# which might get vectorized as:
# 
#     [[ 71, 121, 4, 56, 99, 2344, 345, 1284, 15],
#      [ 56, 1285, 15, 181, 545],
#      [ 87, 600]
#     ]
#     
# When passing sequences into a transformer model, it is important that they are of uniform length. You can achieve this by padding the sequence with zeros, and truncating sentences that exceed the maximum length of your model:
# 
#     [[ 71, 121, 4, 56, 99],
#      [ 2344, 345, 1284, 15, 0],
#      [ 56, 1285, 15, 181, 545],
#      [ 87, 600, 0, 0, 0],
#     ]
#     
# Sequences longer than the maximum length of five will be truncated, and zeros will be added to the truncated sequence to achieve uniform length. Similarly, for sequences shorter than the maximum length, they zeros will also be added for padding. However, these zeros will affect the softmax calculation - this is when a padding mask comes in handy! You will need to define a boolean mask that specifies which elements you must attend(1) and which elements you must ignore(0). Later you will use that mask to set all the zeros in the sequence to a value close to negative infinity (-1e9). We'll implement this for you so you can get to the fun of building the Transformer network! Just make sure you go through the code so you can correctly implement padding when building your model. 
# 
# After masking, your input should go from `[87, 600, 0, 0, 0]` to `[87, 600, -1e9, -1e9, -1e9]`, so that when you take the softmax, the zeros don't affect the score.
# 
# The [MultiheadAttention](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) layer implementation often uses this masking logic.

# In[ ]:
def create_padding_mask(decoder_token_ids):
    """
    Creates a matrix mask for the padding cells
    
    Arguments:
        decoder_token_ids -- (n, m) matrix
    
    Returns:
        mask -- (n, 1, 1, m) binary tensor
    """    
    # In PyTorch, we often check equality and cast.
    seq = 1 - (decoder_token_ids == 0).float()
  
    # add extra dimensions to add the padding
    # to the attention logits.
    return seq[:, None, None, :] 


# In[ ]:


x = torch.tensor([[7., 6., 0., 0., 1.], [1., 2., 3., 0., 0.], [0., 0., 0., 4., 5.]])
print(create_padding_mask(x))


# If we multiply (1 - mask) by -1e9 and add it to the sample input sequences, the zeros are essentially set to negative infinity. Notice the difference when taking the softmax of the original sequence and the masked sequence:

# In[ ]:


print(F.softmax(x, dim=-1))
print(F.softmax(x + (1 - create_padding_mask(x).squeeze()) * -1.0e9, dim=-1))


# <a name='2-2'></a>
# ### 2.2 - Look-ahead Mask
# 
# The look-ahead mask follows similar intuition. In training, you will have access to the complete correct output of your training example. The look-ahead mask helps your model pretend that it correctly predicted a part of the output and see if, *without looking ahead*, it can correctly predict the next output. 
# 
# For example, if the expected correct output is `[1, 2, 3]` and you wanted to see if given that the model correctly predicted the first value it could predict the second value, you would mask out the second and third values. So you would input the masked sequence `[1, -1e9, -1e9]` and see if it could generate `[1, 2, -1e9]`.
# 
# Just because you've worked so hard, we'll also implement this mask for you 😇😇. Again, take a close look at the code so you can effictively implement it later.

# In[ ]:


def create_look_ahead_mask(sequence_length):
    """
    Returns an upper triangular matrix filled with ones
    
    Arguments:
        sequence_length -- matrix size
    
    Returns:
        mask -- (size, size) tensor
    """
    # torch.tril creates a lower triangular matrix, which acts as the mask
    # 1s where we can attend, 0s where we cannot (future tokens).
    # This is equivalent to the band_part logic in TF for causality
    mask = torch.tril(torch.ones(sequence_length, sequence_length))
    return mask 


# In[ ]:


x = torch.rand((1, 3))
temp = create_look_ahead_mask(x.shape[1])
temp


# <a name='3'></a>
# ## 3 - Self-Attention
# 
# <a name='ex-3'></a>
# ### Exercise 3 - scaled_dot_product_attention 
# 
#     Implement the function `scaled_dot_product_attention()` to create attention-based representations
# **Reminder**: The boolean mask parameter can be passed in as `none` or as either padding or look-ahead. 
#     
#     Multiply (1. - mask) by -1e9 before applying the softmax. 
# 
# **Additional Hints**
# * You may find [torch.matmul](https://pytorch.org/docs/stable/generated/torch.matmul.html) useful for matrix multiplication.

# In[ ]:


# UNQ_C3 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)
# FUNCTION scaled_dot_product_attention
def scaled_dot_product_attention(q, k, v, mask=None):
    """
    Calculate the attention weights.
      q, k, v must have matching leading dimensions.
      k, v must have matching penultimate dimension, i.e.: seq_len_k = seq_len_v.
      The mask has different shapes depending on its type(padding or look ahead) 
      but it must be broadcastable for addition.

    Arguments:
        q -- query shape == (..., seq_len_q, depth)
        k -- key shape == (..., seq_len_k, depth)
        v -- value shape == (..., seq_len_v, depth_v)
        mask: Float tensor with shape broadcastable 
              to (..., seq_len_q, seq_len_k). Defaults to None.

    Returns:
        output -- attention_weights
    """
   # START CODE HERE
    
    # scale matmul_qk
    

    # add the mask to the scaled tensor.
    if mask is not None: 
        scaled_attention_logits += ((1 - mask) * -1e9)

    # softmax is normalized on the last axis (seq_len_k) so that the scores
    # add up to 1.

    # END CODE HERE
    return output, attention_weights


# In[ ]:
# PyTorch test equivalent would go here


# <a name='4'></a>
# ## 4 - Encoder
# 
# In[ ]:

def FullyConnected(embedding_dim, fully_connected_dim):
    return nn.Sequential(
        nn.Linear(embedding_dim, fully_connected_dim),  # (batch_size, seq_len, dff)
        nn.ReLU(),
        nn.Linear(fully_connected_dim, embedding_dim)  # (batch_size, seq_len, d_model)
    )


# <a name='4-1'></a>
# ### 4.1 Encoder Layer
# 
# You’ll now combine multi-head attention and a feed-forward neural network in the encoder layer, along with residual connections and layer normalization to accelerate training
# 
# <a name='ex-4'></a>
# ### Exercise 4 - EncoderLayer
# 
# Implement `EncoderLayer()` using the `forward()` method
# 
# In this exercise, you will implement one encoder block (Figure 2) using the `forward()` method. The function should perform the following steps: 
# 1. You will pass the Q, V, K matrices and a boolean mask to a multi-head attention layer. Remember that to compute *self*-attention Q, V and K should be the same. 
# 2. Now add a skip connection by adding your original input `x` and the output of the your multi-head attention layer. 
# 3. After adding the skip connection, pass the output through the first normalization layer.
# 4. Finally, repeat steps 1-3 but with the feed forward neural network with a dropout layer instead of the multi-head attention layer. 
# 
# <details>
#   <summary><font size="2" color="darkgreen"><b>Additional Hints (Click to expand)</b></font></summary>
#     
# * The `__init__` method creates all the layers that will be accesed by the the `forward` method. Wherever you want to use a layer defined inside  the `__init__`  method you will have to use the syntax `self.[insert layer name]`. 
# * You will find the documentation of [MultiheadAttention](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) helpful. *Note that if query, key and value are the same, then this function performs self-attention.*
# * Note: PyTorch's MultiheadAttention expects input in shape (seq_len, batch, dim) by default, or you can use `batch_first=True`. We will use `batch_first=True` to match Keras shape.

# In[ ]:


# UNQ_C4 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)
# FUNCTION EncoderLayer
class EncoderLayer(nn.Module):
    """
    The encoder layer is composed by a multi-head self-attention mechanism,
    followed by a simple, positionwise fully connected feed-forward network. 
    This archirecture includes a residual connection around each of the two 
    sub-layers, followed by layer normalization.
    """
    def __init__(self, embedding_dim, num_heads, fully_connected_dim,
                 dropout_rate=0.1, layernorm_eps=1e-6):
        super(EncoderLayer, self).__init__()

        self.mha = nn.MultiheadAttention(embed_dim=embedding_dim, 
                                         num_heads=num_heads, 
                                         dropout=dropout_rate,
                                         batch_first=True)

        self.ffn = FullyConnected(embedding_dim=embedding_dim,
                                  fully_connected_dim=fully_connected_dim)

        self.layernorm1 = nn.LayerNorm(embedding_dim, eps=layernorm_eps)
        self.layernorm2 = nn.LayerNorm(embedding_dim, eps=layernorm_eps)

        self.dropout_ffn = nn.Dropout(dropout_rate)
        # We need a dropout for the MHA output residual connection to match typical implementations
        self.dropout1 = nn.Dropout(dropout_rate) 
    
    def forward(self, x, training, mask):
        """
        Forward pass for the Encoder Layer
        
        Arguments:
            x -- Tensor of shape (batch_size, input_seq_len, fully_connected_dim)
            training -- Boolean, set to true to activate
                        the training mode for dropout layers
            mask -- Boolean mask to ensure that the padding is not 
                    treated as part of the input
        Returns:
            encoder_layer_out -- Tensor of shape (batch_size, input_seq_len, fully_connected_dim)
        """
        # Note: PyTorch MultiheadAttention mask handling is slightly different.
        # It expects a boolean mask where True indicates elements to ignore (padding).
        # The provided 'mask' from create_padding_mask is usually (B, 1, 1, S).
        # We need to reshape/adapt it for PyTorch's MHA if using key_padding_mask or attn_mask.
        # For simplicity in this direct translation, we often manually compute attention or
        # adapt the mask. However, since the assignment implies building blocks, 
        # using the built-in MHA is standard.
        
        # Adaptation of the mask for PyTorch MultiheadAttention:
        # If mask is (B, 1, 1, S), we can squeeze dimensions. 
        # attn_mask expects (Batch, Target_Seq, Source_Seq) or (Target_Seq, Source_Seq).
        # If using key_padding_mask, it expects (Batch, Source_Seq).
        
        # Assuming `mask` passed here is the standard padding mask (B, 1, 1, S) where 1 is keep, 0 is pad (based on previous cells).
        # PyTorch MHA `key_padding_mask` expects True for PAD, False for KEEP.
        # So we invert the mask if it comes in as 1=Keep.
        
        attn_mask = None
        if mask is not None:
             # If mask shape is (B, 1, 1, S), we want (B, 1, S) -> broadcast to heads
             # PyTorch attn_mask (float) with -inf for pad works best for general masks.
             attn_mask = (1.0 - mask).squeeze(1).squeeze(1) # (B, S)
             # If using attn_mask (additive), it should be 0 for keep, -inf for mask
             # But PyTorch MHA `key_padding_mask` is simpler: (B, S) boolean.
             # If input mask is 1 for real, 0 for pad:
             key_padding_mask = (attn_mask == 1) # True where mask was 0 (pad)
        else:
             key_padding_mask = None


        # START CODE HERE
        # calculate self-attention using mha(~1 line). Dropout will be applied during training
        # mha returns (attn_output, attn_output_weights)
        
        # In PyTorch, we explicitly apply dropout to the residual connection usually

        # apply layer normalization on sum of the input and the attention output to get the  
        # output of the multi-head attention layer (~1 line)

        # pass the output of the multi-head attention layer through a ffn (~1 line)
        # (batch_size, input_seq_len, fully_connected_dim)

        # apply dropout layer to ffn output during training (~1 line)
        
        # apply layer normalization on sum of the output from multi-head attention and ffn output to get the
        # output of the encoder layer (~1 line)
        # (batch_size, input_seq_len, fully_connected_dim)

        # END CODE HERE
        
        return encoder_layer_out
    


# In[ ]:

# Unit test placeholder


# <a name='4-2'></a>
# ### 4.2 - Full Encoder
#
# Great work! You’ve implemented positional encoding, self-attention, and an encoder layer. Next, you’ll build the full Transformer Encoder (Figure 2b): embed the input, add positional encodings, and pass the resulting embeddings through a stack of encoder layers. 
# 
# <a name='ex-5'></a>
# ### Exercise 5 - Encoder
# 
# Complete the `Encoder()` function using the `forward()` method to embed your input, add positional encoding, and implement multiple encoder layers 
# 
# In this exercise, you will initialize your Encoder with an Embedding layer, positional encoding, and multiple EncoderLayers. Your `forward()` method will perform the following steps: 
# 1. Pass your input through the Embedding layer.
# 2. Scale your embedding by multiplying it by the square root of your embedding dimension. Remember to cast the embedding dimension to data type `float` before computing the square root.
# 3. Add the position encoding: self.pos_encoding `[:, :seq_len, :]` to your embedding.
# 4. Pass the encoded embedding through a dropout layer, remembering to use the `training` parameter to set the model training mode. 
# 5. Pass the output of the dropout layer through the stack of encoding layers using a for loop.

# In[ ]:


# UNQ_C5 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)
# FUNCTION
class Encoder(nn.Module):
   """
   The entire Encoder starts by passing the input to an embedding layer 
   and using positional encoding to then pass the output through a stack of
   encoder Layers
       
   """  
   def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, input_vocab_size,
              maximum_position_encoding, dropout_rate=0.1, layernorm_eps=1e-6):
       super(Encoder, self).__init__()

       self.embedding_dim = embedding_dim
       self.num_layers = num_layers

       self.embedding = nn.Embedding(input_vocab_size, self.embedding_dim)
       self.pos_encoding = positional_encoding(maximum_position_encoding, 
                                               self.embedding_dim)


       self.enc_layers = nn.ModuleList([EncoderLayer(embedding_dim=self.embedding_dim,
                                       num_heads=num_heads,
                                       fully_connected_dim=fully_connected_dim,
                                       dropout_rate=dropout_rate,
                                       layernorm_eps=layernorm_eps) 
                          for _ in range(self.num_layers)])

       self.dropout = nn.Dropout(dropout_rate)
       
   def forward(self, x, training, mask):
       """
       Forward pass for the Encoder
       
       Arguments:
           x -- Tensor of shape (batch_size, input_seq_len)
           training -- Boolean, set to true to activate
                       the training mode for dropout layers
           mask -- Boolean mask to ensure that the padding is not 
                   treated as part of the input
       Returns:
           out2 -- Tensor of shape (batch_size, input_seq_len, fully_connected_dim)
       """
       #mask = create_padding_mask(x)
       seq_len = x.shape[1]
       
       # START CODE HERE
       # Pass input through the Embedding layer
       # (batch_size, input_seq_len, fully_connected_dim)
      
       # Scale embedding by multiplying it by the square root of the embedding dimension
       
       # Add the position encoding to embedding
       # Ensure pos_encoding is on the same device as x
       
       # Pass the encoded embedding through a dropout layer
       
       # Pass the output through the stack of encoding layers 
       
       # END CODE HERE
       return x  # (batch_size, input_seq_len, fully_connected_dim)


# In[ ]:

# Unit test placeholder

# <a name='5'></a>
# ## 5 - Decoder
#
# <a name='5-1'></a>    
# ### 5.1 - Decoder Layer
# Again, you'll pair multi-head attention with a feed forward neural network, but this time you'll implement two multi-head attention layers. You will also use residual connections and layer normalization to help speed up training (Figure 3a).
# 
# <a name='ex-6'></a>    
# ### Exercise 6 - DecoderLayer
#     
# Implement `DecoderLayer()` using the `forward()` method
#     
# 1. Block 1 is a multi-head attention layer with a residual connection, and look-ahead mask. Like in the `EncoderLayer`, Dropout is defined within the multi-head attention layer.
# 2. Block 2 will take into account the output of the Encoder, so the multi-head attention layer will receive K and V from the encoder, and Q from the Block 1. You will then apply a normalization layer and a residual connection, just like you did before with the `EncoderLayer`.
# 3. Finally, Block 3 is a feed forward neural network with dropout and normalization layers and a residual connection.
#     
# **Additional Hints:**
# * The first two blocks are fairly similar to the EncoderLayer except you will return `attention_scores` when computing self-attention

# In[ ]:


# UNQ_C6 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)
# FUNCTION DecoderLayer
class DecoderLayer(nn.Module):
    """
    The decoder layer is composed by two multi-head attention blocks, 
    one that takes the new input and uses self-attention, and the other 
    one that combines it with the output of the encoder, followed by a
    fully connected block. 
    """
    def __init__(self, embedding_dim, num_heads, fully_connected_dim, dropout_rate=0.1, layernorm_eps=1e-6):
        super(DecoderLayer, self).__init__()

        self.mha1 = nn.MultiheadAttention(embed_dim=embedding_dim, 
                                          num_heads=num_heads, 
                                          dropout=dropout_rate,
                                          batch_first=True)

        self.mha2 = nn.MultiheadAttention(embed_dim=embedding_dim, 
                                          num_heads=num_heads, 
                                          dropout=dropout_rate,
                                          batch_first=True)

        self.ffn = FullyConnected(embedding_dim=embedding_dim,
                                  fully_connected_dim=fully_connected_dim)

        self.layernorm1 = nn.LayerNorm(embedding_dim, eps=layernorm_eps)
        self.layernorm2 = nn.LayerNorm(embedding_dim, eps=layernorm_eps)
        self.layernorm3 = nn.LayerNorm(embedding_dim, eps=layernorm_eps)

        self.dropout_ffn = nn.Dropout(dropout_rate)
        
        # Additional dropouts for residuals
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)
    
    def forward(self, x, enc_output, training, look_ahead_mask, padding_mask):
        """
        Forward pass for the Decoder Layer
        
        Arguments:
            x -- Tensor of shape (batch_size, target_seq_len, fully_connected_dim)
            enc_output --  Tensor of shape(batch_size, input_seq_len, fully_connected_dim)
            training -- Boolean, set to true to activate
                        the training mode for dropout layers
            look_ahead_mask -- Boolean mask for the target_input
            padding_mask -- Boolean mask for the second multihead attention layer
        Returns:
            out3 -- Tensor of shape (batch_size, target_seq_len, fully_connected_dim)
            attn_weights_block1 -- Tensor of shape(batch_size, num_heads, target_seq_len, input_seq_len)
            attn_weights_block2 -- Tensor of shape(batch_size, num_heads, target_seq_len, input_seq_len)
        """
        
        # START CODE HERE
        # enc_output.shape == (batch_size, input_seq_len, fully_connected_dim)
        
        # Adapting masks for PyTorch MHA
        # look_ahead_mask shape (1, T, T) or (B, 1, T, T).
        # PyTorch `attn_mask` should be (T, T) or (B*NumHeads, T, T).
        # We assume look_ahead_mask is 1 for allowed, 0 for blocked (based on previous cells).
        # PyTorch attn_mask needs 0 for allowed, -inf for blocked (additive) OR boolean True for blocked.
        # Often easier to use additive mask (float).
        
      

        # BLOCK 1
        # calculate self-attention and return attention scores as attn_weights_block1.
        # Dropout will be applied during training (~1 line).
        # (batch_size, target_seq_len, d_model)
        # Note: We use attn_mask here because look_ahead is square (T, T)
        
        # apply layer normalization (layernorm1) to the sum of the attention output and the input (~1 line)
        
        # BLOCK 2
        # calculate self-attention using the Q from the first block and K and V from the encoder output. 
        # Dropout will be applied during training
        # Return attention scores as attn_weights_block2 (~1 line) 
        # Note: We use key_padding_mask here because it's about ignoring encoder padding positions
        
        # apply layer normalization (layernorm2) to the sum of the attention output and the output of the first block (~1 line)
        # (batch_size, target_seq_len, fully_connected_dim)
                
        #BLOCK 3
        # pass the output of the second block through a ffn
         # (batch_size, target_seq_len, fully_connected_dim)
        
        # apply a dropout layer to the ffn output
        
        # apply layer normalization (layernorm3) to the sum of the ffn output and the output of the second block
        # (batch_size, target_seq_len, fully_connected_dim)
        

        # END CODE HERE

        return out3, attn_weights_block1, attn_weights_block2
    


# In[ ]:

# Unit test placeholder


# <a name='5-2'></a> 
# ### 5.2 - Full Decoder
# 
# <a name='ex-7'></a>     
# ### Exercise 7 - Decoder
# 
# Implement `Decoder()` using the `forward()` method to embed your output, add positional encoding, and implement multiple decoder layers
#  
# In this exercise, you will initialize your Decoder with an Embedding layer, positional encoding, and multiple DecoderLayers. Your `forward()` method will perform the following steps: 
# 1. Pass your generated output through the Embedding layer.
# 2. Scale your embedding by multiplying it by the square root of your embedding dimension. Remember to cast the embedding dimension to data type `float` before computing the square root.
# 3. Add the position encoding: self.pos_encoding `[:, :seq_len, :]` to your embedding.
# 4. Pass the encoded embedding through a dropout layer, remembering to use the `training` parameter to set the model training mode. 
# 5. Pass the output of the dropout layer through the stack of Decoding layers using a for loop.

# In[ ]:


# UNQ_C7 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)
# FUNCTION Decoder
class Decoder(nn.Module):
    """
    The entire Encoder is starts by passing the target input to an embedding layer 
    and using positional encoding to then pass the output through a stack of
    decoder Layers
        
    """ 
    def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, target_vocab_size,
               maximum_position_encoding, dropout_rate=0.1, layernorm_eps=1e-6):
        super(Decoder, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(target_vocab_size, self.embedding_dim)
        self.pos_encoding = positional_encoding(maximum_position_encoding, self.embedding_dim)

        self.dec_layers = nn.ModuleList([DecoderLayer(embedding_dim=self.embedding_dim,
                                        num_heads=num_heads,
                                        fully_connected_dim=fully_connected_dim,
                                        dropout_rate=dropout_rate,
                                        layernorm_eps=layernorm_eps) 
                           for _ in range(self.num_layers)])
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x, enc_output, training, 
           look_ahead_mask, padding_mask):
        """
        Forward  pass for the Decoder
        
        Arguments:
            x -- Tensor of shape (batch_size, target_seq_len, fully_connected_dim)
            enc_output --  Tensor of shape(batch_size, input_seq_len, fully_connected_dim)
            training -- Boolean, set to true to activate
                        the training mode for dropout layers
            look_ahead_mask -- Boolean mask for the target_input
            padding_mask -- Boolean mask for the second multihead attention layer
        Returns:
            x -- Tensor of shape (batch_size, target_seq_len, fully_connected_dim)
            attention_weights - Dictionary of tensors containing all the attention weights
                                each of shape Tensor of shape (batch_size, num_heads, target_seq_len, input_seq_len)
        """

        seq_len = x.shape[1]
        attention_weights = {}
        
         # START CODE HERE
        # create word embeddings 
        
        # scale embeddings by multiplying by the square root of their dimension
                
        # calculate positional encodings and add to word embedding
        
        # apply a dropout layer to x
        
        # use a for loop to pass x through a stack of decoder layers and update attention_weights (~4 lines total)
        for i in range(self.num_layers):
            # pass x and the encoder output through a stack of decoder layers and save the attention weights
            # of block 1 and 2 (~1 line)
            
            #update attention_weights dictionary with the attention weights of block 1 and block 2
            

        # END CODE HERE
        
        # x.shape == (batch_size, target_seq_len, fully_connected_dim)
        return x, attention_weights


# In[ ]:

# Unit test placeholder


# <a name='6'></a> 
# ## 6 - Transformer
#     
# The flow of data through the Transformer Architecture is as follows:
# * First your input passes through an Encoder, which is just repeated Encoder layers that you implemented:
#     - embedding and positional encoding of your input
#     - multi-head attention on your input
#     - feed forward neural network to help detect features
# * Then the predicted output passes through a Decoder, consisting of the decoder layers that you implemented:
#     - embedding and positional encoding of the output
#     - multi-head attention on your generated output
#     - multi-head attention with the Q from the first multi-head attention layer and the K and V from the Encoder
#     - a feed forward neural network to help detect features
# * Finally, after the Nth Decoder layer, two dense layers and a softmax are applied to generate prediction for the next output in your sequence.
# 
# <a name='ex-8'></a> 
# ### Exercise 8 - Transformer
# 
# Implement `Transformer()` using the `forward()` method
# 1. Pass the input through the Encoder with the appropiate mask.
# 2. Pass the encoder output and the target through the Decoder with the appropiate mask.
# 3. Apply a linear transformation and a softmax to get a prediction.

# In[ ]:


# UNQ_C8 (UNIQUE CELL IDENTIFIER, DO NOT EDIT)
# FUNCTION Transformer
class Transformer(nn.Module):
    """
    Complete transformer with an Encoder and a Decoder
    """
    def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, input_vocab_size, 
               target_vocab_size, max_positional_encoding_input,
               max_positional_encoding_target, dropout_rate=0.1, layernorm_eps=1e-6):
        super(Transformer, self).__init__()

        self.encoder = Encoder(num_layers=num_layers,
                               embedding_dim=embedding_dim,
                               num_heads=num_heads,
                               fully_connected_dim=fully_connected_dim,
                               input_vocab_size=input_vocab_size,
                               maximum_position_encoding=max_positional_encoding_input,
                               dropout_rate=dropout_rate,
                               layernorm_eps=layernorm_eps)

        self.decoder = Decoder(num_layers=num_layers, 
                               embedding_dim=embedding_dim,
                               num_heads=num_heads,
                               fully_connected_dim=fully_connected_dim,
                               target_vocab_size=target_vocab_size, 
                               maximum_position_encoding=max_positional_encoding_target,
                               dropout_rate=dropout_rate,
                               layernorm_eps=layernorm_eps)

        self.final_layer = nn.Linear(embedding_dim, target_vocab_size)
    
    def forward(self, input_sentence, output_sentence, training, enc_padding_mask, look_ahead_mask, dec_padding_mask):
        """
        Forward pass for the entire Transformer
        Arguments:
            input_sentence -- Tensor of shape (batch_size, input_seq_len, fully_connected_dim)
                              An array of the indexes of the words in the input sentence
            output_sentence -- Tensor of shape (batch_size, target_seq_len, fully_connected_dim)
                              An array of the indexes of the words in the output sentence
            training -- Boolean, set to true to activate
                        the training mode for dropout layers
            enc_padding_mask -- Boolean mask to ensure that the padding is not 
                    treated as part of the input
            look_ahead_mask -- Boolean mask for the target_input
            dec_padding_mask -- Boolean mask for the second multihead attention layer
        Returns:
            final_output -- Describe me
            attention_weights - Dictionary of tensors containing all the attention weights for the decoder
                                each of shape Tensor of shape (batch_size, num_heads, target_seq_len, input_seq_len)
        
        """
        # START CODE HERE
        # call self.encoder with the appropriate arguments to get the encoder output
        # (batch_size, inp_seq_len, fully_connected_dim)
                
        # call self.decoder with the appropriate arguments to get the decoder output
        # dec_output.shape == (batch_size, tar_seq_len, fully_connected_dim)
        
        # pass decoder output through a linear layer and softmax (~2 lines)
        # (batch_size, tar_seq_len, target_vocab_size)
        # Note: In PyTorch, nn.CrossEntropyLoss expects raw logits, so we often do not apply softmax here.
        # However, to match the assignment instruction "Apply... softmax", we can do it, 
        # but usually `final_layer` is just Linear and loss function handles softmax.
        # The TF assignment had `activation='softmax'`, so we should output probabilities.




        # In[ ]:

# Unit test placeholder


# ## Conclusion
# 
# You've come to the end of the graded portion of the assignment. By now, you've: 
# 
# * Create positional encodings to capture sequential relationships in data
# * Calculate scaled dot-product self-attention with word embeddings
# * Implement masked multi-head attention
# * Build and train a Transformer model
#
#     What you should remember:
# 
# - The combination of self-attention and convolutional network layers allows of parallization of training and *faster training*.
# - Self-attention is calculated using the generated query Q, key K, and value V matrices.
# - Adding positional encoding to word embeddings is an effective way of include sequence information in self-attention calculations. 
# - Multi-head attention can help detect multiple features in your sentence.
# - Masking stops the model from 'looking ahead' during training, or weighting zeroes too much when processing cropped sentences. 

# 
# # Congratulations on finishing the Deep Learning Specialization!!!!!! 🎉🎉🎉🎉🎉
# 
# <a name='7'></a> 
# ## 7 - References
# The Transformer algorithm was due to Vaswani et al. (2017). 
# - Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 

# In[ ]:
