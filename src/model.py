import torch
import torch.nn as nn
import math

class PatchEmbedding(nn.Module):
    """
    Patch Embedding Layer.
    Converts time series into patches and projects them to latent dimension.
    """
    def __init__(self, patch_len, stride, d_model, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.projection = nn.Linear(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (Batch, Input_Len) (Single Channel)
        # Create patches
        # Unfold: (Batch, N_Patches, Patch_Len)
        # N_Patches = (Input_Len - Patch_Len) / Stride + 1
        x_unfolded = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        
        # Project
        x_emb = self.projection(x_unfolded) # (Batch, N_Patches, d_model)
        return self.dropout(x_emb)

class PatchTSTBackbone(nn.Module):
    """
    PatchTST Encoder with Channel Independence.
    """
    def __init__(self, c_in, context_window, patch_len, stride, 
                 d_model=128, n_heads=4, n_layers=2, d_ff=512, dropout=0.1,
                 head_dropout=0.1):
        super().__init__()
        self.c_in = c_in
        self.context_window = context_window
        self.patch_len = patch_len
        self.stride = stride
        
        # Valid patch check
        self.n_patches = (context_window - patch_len) // stride + 1
        
        # Shared Embedding and Encoder for all channels
        self.patch_embedding = PatchEmbedding(patch_len, stride, d_model, dropout)
        
        # Positional Encoding (Learnable)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.n_patches, d_model))
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers)
        
        # Flattening Head (optional, here we might return the sequence or pooled)
        self.head_dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        """
        x: (Batch, Context_Window, C_in)
        Returns: (Batch, C_in, N_Patches * d_model) -> Flattened representation per channel
        """
        B, L, C = x.shape
        
        # Channel Independence: Reshape to (B*C, L, 1) -> (B*C, L)
        x = x.permute(0, 2, 1).contiguous().view(B*C, L)
        
        # Embedding
        x_emb = self.patch_embedding(x) # (B*C, N_Patches, d_model)
        
        # Add Positional Embedding
        x_emb = x_emb + self.pos_embedding
        
        # Transformer
        x_enc = self.encoder(x_emb) # (B*C, N_Patches, d_model)
        
        # Flatten patches output for downstream head
        x_flat = x_enc.reshape(B*C, -1) # (B*C, N_Patches * d_model)
        
        # Reshape back to separate channels
        # (B, C, Features)
        x_out = x_flat.view(B, C, -1)
        
        return self.head_dropout(x_out)




class GatedLinearUnit(nn.Module):
    """
    Gated Linear Unit (GLU).
    """
    def __init__(self, input_size, hidden_size=None, dropout=0.1):
        super().__init__()
        if hidden_size is None:
            hidden_size = input_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(input_size, hidden_size)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        sig = self.sigmoid(self.fc1(x))
        x = self.fc2(x)
        return self.dropout(torch.mul(x, sig))

class GatedResidualNetwork(nn.Module):
    """
    Gated Residual Network (GRN).
    Applied to intermediate layers to provide adaptive depth and non-linearity.
    """
    def __init__(self, input_size, hidden_size, output_size, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        self.gate = GatedLinearUnit(output_size, dropout=dropout)
        self.ln = nn.LayerNorm(output_size)
        
        if input_size != output_size:
            self.res_proj = nn.Linear(input_size, output_size)
        else:
            self.res_proj = None

    def forward(self, x):
        residual = x
        x = self.fc1(x)
        x = self.elu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        x = self.gate(x)
        
        if self.res_proj:
            residual = self.res_proj(residual)
            
        return self.ln(residual + x)

class VariableSelectionNetwork(nn.Module):
    """
    Variable Selection Network (VSN).
    Weighs the contribution of each channel representation.
    """
    def __init__(self, input_size, num_inputs, hidden_size, dropout=0.1):
        super().__init__()
        self.num_inputs = num_inputs
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Grns for each input (sharing weights? No, usually independent or shared)
        # Original TFT uses independent GRNs for each variable
        self.single_variable_grns = nn.ModuleList([
            GatedResidualNetwork(input_size, hidden_size, hidden_size, dropout)
            for _ in range(num_inputs)
        ])
        
        # Flattened input vector to weights
        # We need a mechanism to compute weights. 
        # Usually contextual input -> weighting vector.
        # Here we use the flattened inputs themselves? 
        # Simplified VSN: Transformation of flattened inputs -> weights
        self.weight_network = GatedResidualNetwork(input_size * num_inputs, hidden_size, num_inputs, dropout)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        x: (Batch, Num_Inputs, Input_Size)
        """
        B, N, D = x.shape
        # Flash inputs for weight calculation
        flat_x = x.reshape(B, -1)
        weights = self.weight_network(flat_x) # (B, N)
        weights = self.softmax(weights).unsqueeze(2) # (B, N, 1)
        
        # Apply GRN to each input
        processed_inputs = []
        for i in range(self.num_inputs):
            processed_inputs.append(self.single_variable_grns[i](x[:, i, :]))
        
        processed_tensor = torch.stack(processed_inputs, dim=1) # (B, N, Hidden)
        
        # Weighted sum
        weighted_sum = torch.sum(weights * processed_tensor, dim=1) # (B, Hidden)
        
        return weighted_sum, weights

class QuantileHead(nn.Module):
    """
    Predicts quantiles (10, 50, 90).
    """
    def __init__(self, input_size, quantiles=[0.1, 0.5, 0.9]):
        super().__init__()
        self.quantiles = quantiles
        self.projections = nn.ModuleList([
             nn.Linear(input_size, 1) for _ in quantiles
        ])

    def forward(self, x):
        # x: (Batch, Hidden)
        outputs = []
        for proj in self.projections:
            outputs.append(proj(x))
        
        # Concatenate: (Batch, N_Quantiles)
        return torch.cat(outputs, dim=1)





class HybridModel(nn.Module):
    """
    Hybrid Model: PatchTST Backbone + VSN + Quantile Head.
    Input Channels: Structural Features + Semantic Features.
    """
    def __init__(self, 
                 num_channels, 
                 context_window, 
                 patch_len=16, 
                 stride=8, 
                 d_model=128, 
                 n_heads=4, 
                 n_layers=2, 
                 tft_hidden=128,
                 dropout=0.1):
        super().__init__()
        
        # 1. PatchTST Backbone
        # Output per channel: N_Patches * d_model
        self.backbone = PatchTSTBackbone(
            c_in=num_channels, 
            context_window=context_window, 
            patch_len=patch_len, 
            stride=stride, 
            d_model=d_model, 
            n_heads=n_heads, 
            n_layers=n_layers, 
            dropout=dropout
        )
        
        # Calculate backbone output dimension per channel
        n_patches = self.backbone.n_patches
        backbone_out_dim = n_patches * d_model
        
        # 2. Variable Selection Network (Late Fusion)
        # We project the backbone output to a common fused dimension first?
        # Or let VSN handle the large input?
        # VSN expects (Batch, Num_Inputs, Input_Size)
        # Here Input_Size = backbone_out_dim
        
        # To save params, let's project each channel rep to tft_hidden first
        self.channel_projectors = nn.Linear(backbone_out_dim, tft_hidden)
        
        self.vsn = VariableSelectionNetwork(
            input_size=tft_hidden, 
            num_inputs=num_channels, 
            hidden_size=tft_hidden, 
            dropout=dropout
        )
        
        # 3. Decoder / Post-Fusion Processing
        self.grn_decoder = GatedResidualNetwork(tft_hidden, tft_hidden, tft_hidden, dropout)
        
        # 4. Quantile Head
        self.head = QuantileHead(input_size=tft_hidden, quantiles=[0.1, 0.5, 0.9])

    def forward(self, x):
        """
        x: (Batch, Context_Window, C_in)
        """
        # Backbone -> (Batch, C_in, Backbone_Feature_Dim)
        channel_reps = self.backbone(x)
        
        # Project dimension -> (Batch, C_in, TFT_Hidden)
        x_proj = self.channel_projectors(channel_reps)
        
        # VSN Fusion -> (Batch, TFT_Hidden)
        x_fused, weights = self.vsn(x_proj)
        
        # GRN Processing
        x_final = self.grn_decoder(x_fused)
        
        # Quantile Output -> (Batch, 3)
        out = self.head(x_final)
        
        return out, weights
