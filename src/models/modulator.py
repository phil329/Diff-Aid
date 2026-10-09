import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleBackbone(nn.Module):
    def __init__(self, embed_dim=768, num_layers=4, num_heads=8):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim,
            activation='gelu',
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x, src_key_padding_mask=None):
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)  # (B, L, D)

# ------------------------------
# Block-wise MLP alpha/beta modules
# ------------------------------
class BlockWiseMLPModulatorSimple(nn.Module):
    def __init__(
        self, 
        embed_dim=768, 
        block_num=58, 
        mlp_hidden=1024, 
        backbone_layers=4, 
        num_heads=4,
        **kwargs
        ):
        super().__init__()
        self.embed_dim = embed_dim
        self.block_num = block_num

        # Transformer backbone
        self.backbone = SimpleBackbone(embed_dim, backbone_layers, num_heads)

        # Lightweight MLP for each block
        self.block_mlps = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, mlp_hidden),
                nn.GELU(),
                nn.Linear(mlp_hidden, 2)  # α, β
            )
            for _ in range(block_num)
        ])
        

        # Initialize alpha near 1 and beta near 0
        for mlp in self.block_mlps:
            nn.init.zeros_(mlp[-1].weight)
            mlp[-1].bias.data = torch.tensor([0.0, 0.0])

    def forward(self, text_embeds, src_key_padding_mask=None):
        """
        Args:
            text_embeds: (B, L, D)
        Returns:
            alphas_betas: (B, 2, block_num, L)
        """
        B, L, D = text_embeds.shape
        backbone_out = self.backbone(text_embeds, src_key_padding_mask)  # (B,L,D)
        
        alphas_betas = []
        for mlp in self.block_mlps:
            out = mlp(backbone_out)  # (B,L,2)
            out = out.permute(0,2,1)  # (B,2,L)
            alphas_betas.append(out)

        alphas_betas = torch.stack(alphas_betas, dim=2)  # (B,2,block_num,L)
        alphas_betas[:,0,:,:] = 1.0 + alphas_betas[:,0,:,:]  # Initialize alpha near 1
        return alphas_betas
    
    

class ModulatorMLP(torch.nn.Module):
    ''' A lightweight modulator to produce alpha and beta for each transformer block '''
    def __init__(self, 
                 embed_dim: int, 
                 mlp_hidden_dim: int = 768,
                 **kwargs):
        super().__init__()
        
        # Two-layer MLP for α/β
        
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 2*mlp_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(2*mlp_hidden_dim),
            nn.Linear(2*mlp_hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, 2)  # α, β
        )
        
        # Initialize α≈1, β≈0
        nn.init.zeros_(self.mlp[-1].weight)
        self.mlp[-1].bias.data = torch.tensor([0.0, 0.0])
        
    def forward(self, encoder_hidden_states: torch.Tensor):
        '''
        Args:
            encoder_hidden_states: (B, L, D) (B,512,768)
        Returns:
            alpha_beta: (B, L, 2)
        '''
        B, L, D = encoder_hidden_states.shape
        alpha_beta = self.mlp(encoder_hidden_states)  # (B, L, 2)
        
        alpha_beta[:, :, 0] += 1.0  # initialize α close to 1
        
        beta = alpha_beta[:, :, 1].clip(-0.5, 0.5)
        alpha = alpha_beta[:, :, 0].clip(0.8, 2.0)
        
        return torch.stack([alpha, beta], dim=-1)
    

class ModulatorMLP_sigmoid(torch.nn.Module):
    ''' A lightweight modulator to produce alpha and beta for each transformer block '''
    def __init__(self, 
                 embed_dim: int, 
                 mlp_hidden_dim: int = 768,
                 alpha_min: float = 0.8,
                 alpha_max: float = 2.0,
                 beta_min: float = -0.2,
                 beta_max: float = 0.2,
                 **kwargs
                 ):
        super().__init__()
        
        # Two-layer MLP for α/β
        
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 2*mlp_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(2*mlp_hidden_dim),
            nn.Linear(2*mlp_hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, 2)  # α, β
        )
        
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.beta_min = beta_min
        self.beta_max = beta_max
        
        # ---- Initialization so that initial alpha ≈ 1, beta ≈ 0 ----
        with torch.no_grad():
            # Compute target probability for sigmoid
            # alpha_target = 1
            p_alpha = (1.0 - alpha_min) / (alpha_max - alpha_min)  # = 1/6 approx
            p_alpha = float(torch.clamp(torch.tensor(p_alpha), 1e-6, 1-1e-6))
            b_alpha = torch.log(torch.tensor(p_alpha / (1.0 - p_alpha)))  # logit
            
            # beta_target = 0
            p_beta = (0.0 - beta_min) / (beta_max - beta_min)
            p_beta = float(torch.clamp(torch.tensor(p_beta), 1e-6, 1-1e-6))
            b_beta = torch.log(torch.tensor(p_beta / (1.0 - p_beta)))  # logit
            
            # Correctly set last layer weights & biases
            nn.init.zeros_(self.mlp[-1].weight)  # start from neutral
            self.mlp[-1].bias.data = torch.tensor([b_alpha, b_beta], dtype=torch.float32)

        
    def forward(self, encoder_hidden_states: torch.Tensor):
        '''
        Args:
            encoder_hidden_states: (B, L, D) (B,512,768)
        Returns:
            alpha_beta: (B, L, 2)
        '''
        B, L, D = encoder_hidden_states.shape
        
        alpha_beta = self.mlp(encoder_hidden_states)  # (B, L, 2)
        
        # Split channels
        raw_alpha = alpha_beta[..., 0]  # (B, L)
        raw_beta  = alpha_beta[..., 1]  # (B, L)
        
        # Apply bounded mapping
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(raw_alpha)
        beta  = self.beta_min  + (self.beta_max  - self.beta_min ) * torch.sigmoid(raw_beta)
        
        # cache for loss usage
        self.cached_alpha = alpha
        self.cached_beta = beta
        
        return torch.stack([alpha, beta], dim=-1)

class Modulator_Alpha(nn.Module):
    """
    A lightweight modulator that produces only alpha for each transformer block.
    Originally: ModulatorMLP_sigmoid (produced alpha & beta)
    Now: Only alpha, no beta.
    """
    def __init__(self, 
                 embed_dim: int, 
                 mlp_hidden_dim: int = 2048,
                 alpha_min: float = 0.8,
                 alpha_max: float = 2.0,
                 **kwargs
                 ):
        super().__init__()
        
        # Two-layer MLP but output = 1 (alpha only)
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 2*mlp_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(2*mlp_hidden_dim),
            nn.Linear(2*mlp_hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, 1)  # only α
        )
        
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        
        # ---- Initialization so that initial alpha ≈ 1 ----
        with torch.no_grad():
            # Compute target probability for sigmoid
            p_alpha = (1.0 - alpha_min) / (alpha_max - alpha_min)
            p_alpha = float(torch.clamp(torch.tensor(p_alpha), 1e-6, 1-1e-6))
            b_alpha = torch.log(torch.tensor(p_alpha / (1.0 - p_alpha)))  # logit
            
            # Init last layer
            nn.init.zeros_(self.mlp[-1].weight)
            self.mlp[-1].bias.data = torch.tensor([b_alpha], dtype=torch.float32)

    def forward(self, encoder_hidden_states: torch.Tensor):
        """
        Args:
            encoder_hidden_states: (B, L, D)
        Returns:
            alpha: (B, L, 1)
        """
        raw_alpha = self.mlp(encoder_hidden_states)[..., 0]  # (B, L)
        
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(raw_alpha)

        # cache for use outside
        self.cached_alpha = alpha
        self.cached_beta = torch.zeros_like(alpha)

        return alpha.unsqueeze(-1)

class Modulator_AlphaGated(nn.Module):
    """
    A lightweight modulator that produces only alpha for each transformer block.
    Add alpha gated mlp
    """
    def __init__(self,
                 embed_dim: int,
                 mlp_hidden_dim: int = 2048,
                 gated_mode: str = 'token-wise',
                 alpha_min: float = 0.8,
                 alpha_max: float = 1.0,
                 dropout_prob: float = 0.0,
                 use_lightweight: bool = False,
                 **kwargs
                 ):
        super().__init__()

        assert gated_mode in ['token-wise', 'element-wise', 'token-mean'], "gated_mode must be 'token-wise', 'element-wise', or 'token-mean'"

        self.gated_mode = gated_mode
        self.use_lightweight = use_lightweight
        output_dim = 1 if gated_mode in ('token-wise', 'token-mean') else embed_dim

        self.dropout_prob = dropout_prob
        self.training = False

        # Build gated_mlp based on lightweight mode
        if use_lightweight:
            # Lightweight: single layer
            lightweight_hidden = mlp_hidden_dim // 4
            self.gated_mlp = nn.Sequential(
                nn.Linear(embed_dim, lightweight_hidden),
                nn.GELU(),
                nn.Linear(lightweight_hidden, output_dim),
            )
        else:
            # Original: two layers
            self.gated_mlp = nn.Sequential(
                nn.Linear(embed_dim, embed_dim//2),
                nn.GELU(),
                nn.Linear(embed_dim//2, output_dim),
            )

        # Build main mlp based on lightweight mode
        if use_lightweight:
            # Lightweight: two layers with reduced hidden dim
            lightweight_hidden = mlp_hidden_dim // 4
            self.mlp = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, lightweight_hidden),
                nn.GELU(),
                nn.Linear(lightweight_hidden, output_dim)
            )
        else:
            # Original: six layers
            self.mlp = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, 2*mlp_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(2*mlp_hidden_dim),
                nn.Linear(2*mlp_hidden_dim, mlp_hidden_dim),
                nn.GELU(),
                nn.Linear(mlp_hidden_dim, output_dim)
            )

        self.alpha_min = alpha_min
        self.alpha_max = alpha_max

        # ---- Initialization so that initial alpha ≈ 1 ----
        with torch.no_grad():
            # Init last layer
            if use_lightweight:
                nn.init.zeros_(self.mlp[-1].weight)
                nn.init.zeros_(self.mlp[-1].bias)
            else:
                nn.init.zeros_(self.mlp[-1].weight)
                nn.init.zeros_(self.mlp[-1].bias)


    def forward(self, encoder_hidden_states: torch.Tensor):
        """
        Args:
            encoder_hidden_states: (B, L, D)
        Returns:
            alpha: (B, L, 1)
        """

        gate_score = self.gated_mlp(encoder_hidden_states)  # (B, L, output_dim)
        alpha = self.mlp(encoder_hidden_states)  # (B, L, output_dim)

        if self.gated_mode == 'token-mean':
            # Mean over token dimension, then expand back to (B, L, output_dim)
            gate_score = gate_score.mean(dim=1, keepdim=True).expand_as(gate_score)
            alpha = alpha.mean(dim=1, keepdim=True).expand_as(alpha)

        s = torch.sigmoid(alpha)
        alpha = torch.where(
            s <= 0.5,
            self.alpha_min + (1.0 - self.alpha_min) * (s * 2.0),
            1.0 + (self.alpha_max - 1.0) * ((s - 0.5) * 2.0)
            )

        # Scale alpha by gate score
        alpha = (alpha - 1.0) * torch.sigmoid(gate_score)  # (B, L, output_dim)

        # cache for use outside
        self.cached_alpha = alpha
        self.cached_beta = torch.zeros_like(alpha)

        return alpha

class Modulator_GatedTanh(nn.Module):
    """
    A lightweight modulator that produces only alpha for each transformer block.
    Add alpha gated mlp
    """
    def __init__(self,
                 embed_dim: int,
                 mlp_hidden_dim: int = 2048,
                 gated_mode: str = 'token-wise',
                 dropout_prob: float = 0.0,
                 use_lightweight: bool = False,
                 **kwargs
                 ):
        super().__init__()

        assert gated_mode in ['token-wise', 'element-wise', 'token-mean'], "gated_mode must be 'token-wise', 'element-wise', or 'token-mean'"

        self.gated_mode = gated_mode
        self.use_lightweight = use_lightweight
        self.output_dim = 1 if gated_mode in ('token-wise', 'token-mean') else embed_dim

        self.dropout_prob = dropout_prob

        # Build gated_mlp based on lightweight mode
        if use_lightweight:
            # Lightweight: single layer
            lightweight_hidden = mlp_hidden_dim // 4
            self.gated_mlp = nn.Sequential(
                nn.Linear(embed_dim, lightweight_hidden),
                nn.GELU(),
                nn.Linear(lightweight_hidden, self.output_dim),
            )
        else:
            # Original: two layers
            self.gated_mlp = nn.Sequential(
                nn.Linear(embed_dim, embed_dim//2),
                nn.GELU(),
                nn.Linear(embed_dim//2, self.output_dim),
            )

        # Build main mlp based on lightweight mode
        if use_lightweight:
            # Lightweight: two layers with reduced hidden dim
            lightweight_hidden = mlp_hidden_dim // 4
            self.mlp = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, lightweight_hidden),
                nn.GELU(),
                nn.Linear(lightweight_hidden, self.output_dim)
            )
        else:
            # Original: six layers
            self.mlp = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, 2*mlp_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(2*mlp_hidden_dim),
                nn.Linear(2*mlp_hidden_dim, mlp_hidden_dim),
                nn.GELU(),
                nn.Linear(mlp_hidden_dim, self.output_dim)
            )

        # ---- Initialization so that initial alpha ≈ 1 ----
        with torch.no_grad():
            # Init last layer
            if use_lightweight:
                nn.init.zeros_(self.mlp[-1].weight)
                nn.init.zeros_(self.mlp[-1].bias)
            else:
                nn.init.zeros_(self.mlp[-1].weight)
                nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, encoder_hidden_states: torch.Tensor):
        """
        Args:
            encoder_hidden_states: (B, L, D)
        Returns:
            alpha: (B, L, 1)
        """
        
        gate_score = self.gated_mlp(encoder_hidden_states)  # (B, L, 1)
        alpha = self.mlp(encoder_hidden_states)  # (B, L, 1)
        
        if self.gated_mode == 'token-mean':
            # Mean over token dimension, then expand back to (B, L, output_dim)
            gate_score = gate_score.mean(dim=1, keepdim=True).expand_as(gate_score)
            alpha = alpha.mean(dim=1, keepdim=True).expand_as(alpha)
        
        alpha = torch.tanh(alpha) * torch.sigmoid(gate_score)
        
        # cache for use outside
        self.cached_alpha = alpha
        self.cached_beta = torch.zeros_like(alpha)

        return alpha

    
class ModulatorTransformer(nn.Module):
    '''A more powerful modulator based on Transformer encoder'''
    def __init__(self, 
                 embed_dim: int,
                 mlp_hidden_dim: int = 768,
                 num_layers: int = 2,
                 num_heads: int = 4,
                 ff_ratio: float = 2.0,
                 dropout: float = 0.0,
                 **kwargs
                 ):
        super().__init__()
        
        # -------------- Transformer Encoder --------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * ff_ratio),
            activation='gelu',
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # -------------- MLP for α/β --------------
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, 2)  # α, β
        )
        # Initialize α≈1, β≈0
        nn.init.zeros_(self.mlp[-1].weight)
        self.mlp[-1].bias.data = torch.tensor([0.0, 0.0])
        
    def forward(self, encoder_hidden_states: torch.Tensor):
        '''
        Args:
            encoder_hidden_states: (B, L, D) (B,512,768)
        Returns:
            alpha_beta: (B, L, 2)
        '''
        
        alpha_beta = self.mlp(self.encoder(encoder_hidden_states))  # (B, L, 2)
        
        alpha_beta[:, :, 0] += 1.0  # initialize α close to 1
       
        return alpha_beta
    

    
# ---------------------------
# Demo / unit test
# ---------------------------
if __name__ == "__main__":
    
    sequence_length = 512
    embeddings_dim = 4096
    block_num = 58

    device = torch.device("cuda")

    model = BlockWiseMLPModulatorSimple(
        embed_dim=embeddings_dim,
        block_num=block_num,
        mlp_hidden=768,
        backbone_layers=4,
        num_heads=8,
    ).to(device)
    
    print('model initialized!')
    

    parameters_count = sum(p.numel() for p in model.parameters())
    
    print(f"Total model parameters: {parameters_count / 1e6:.2f} M")

    origin = torch.randn(4, sequence_length, embeddings_dim, device=device)
    mask = None  # For a padding mask, pass a boolean tensor with shape (B, L)
    
    alphas_betas = model(origin, src_key_padding_mask=mask)
    print("alphas_betas.shape:", alphas_betas.shape)         # (B, 2, block_num, L)

    alphas = alphas_betas[:, 0, :, :]
    betas  = alphas_betas[:, 1, :, :]
    print("alpha mean:", alphas.mean().item())
    print("beta mean:", betas.mean().item())
    # The initial alpha mean should be near 1.0 and the beta mean near 0.0
