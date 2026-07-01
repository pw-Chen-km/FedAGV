"""
model.py
定義 FoundationModel (用於 Pre-training) 和兩種 Fine-tuning 架構：
1. AGVNavigator_EncoderOnly (僅使用 Encoder)
2. AGVNavigator_EncoderDecoder (使用 Encoder-Decoder)
"""
import torch
import torch.nn as nn
import math
import numpy as np

class PositionalEncoding(nn.Module):
    """為序列添加位置資訊，讓模型理解時間順序"""
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.transpose(0, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class FoundationModel(nn.Module):
    """
    基礎模型 (Foundation Model) - 使用 Masked Motion Modeling (MMM) 進行預訓練

    Architecture: Encoder-only Transformer
    Task: 預測被遮罩的運動狀態向量
    Input: 7維狀態向量 [Δt, speed_L, speed_R, speed, heading, power, current]
    """
    def __init__(self, input_dim: int = 7, model_dim: int = 256, nhead: int = 8,
                 num_encoder_layers: int = 6, dropout: float = 0.1, mask_ratio: float = 0.15):
        super().__init__()
        self.input_dim = input_dim
        self.model_dim = model_dim
        self.mask_ratio = mask_ratio

        # Input projection layer
        self.input_projector = nn.Linear(input_dim, model_dim)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(model_dim, dropout)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Output layer for motion prediction
        self.motion_predictor = nn.Linear(model_dim, input_dim)

        # Special token for masked positions
        self.mask_token = nn.Parameter(torch.randn(1, 1, model_dim))

    def create_random_mask(self, batch_size: int, seq_len: int, device: torch.device):
        """
        創建隨機遮罩，用於 Masked Motion Modeling

        Args:
            batch_size: 批次大小
            seq_len: 序列長度
            device: 設備

        Returns:
            mask: [batch_size, seq_len] 布林遮罩，True表示被遮罩的位置
        """
        num_masked = int(seq_len * self.mask_ratio)
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)

        for i in range(batch_size):
            # 隨機選擇要遮罩的位置
            masked_indices = torch.randperm(seq_len)[:num_masked]
            mask[i, masked_indices] = True

        return mask

    def apply_mask(self, src: torch.Tensor, mask: torch.Tensor):
        """
        對輸入序列應用遮罩

        Args:
            src: [batch_size, seq_len, model_dim] 投影後的特徵
            mask: [batch_size, seq_len] 布林遮罩

        Returns:
            masked_src: 應用遮罩後的特徵
        """
        batch_size, seq_len, model_dim = src.shape
        masked_src = src.clone()

        # 將遮罩位置替換為 mask_token
        mask_expanded = mask.unsqueeze(-1).expand(-1, -1, model_dim)
        mask_tokens = self.mask_token.expand(batch_size, seq_len, -1)
        masked_src = torch.where(mask_expanded, mask_tokens, masked_src)

        return masked_src

    def forward(self, src: torch.Tensor, mask: torch.Tensor = None, return_all_tokens: bool = False):
        """
        前向傳播

        Args:
            src: [batch_size, seq_len, input_dim] 原始輸入序列
            mask: [batch_size, seq_len] 可選的遮罩，如果為None則自動生成
            return_all_tokens: 是否返回所有位置的預測（用於Fine-tuning）

        Returns:
            如果是預訓練模式：
                predictions: [batch_size, seq_len, input_dim] 所有位置的運動預測
                mask: [batch_size, seq_len] 使用的遮罩
            如果是特徵提取模式：
                features: [batch_size, seq_len, model_dim] 編碼後的特徵
        """
        batch_size, seq_len, _ = src.shape
        device = src.device

        # 特徵投影
        projected_features = self.input_projector(src) * math.sqrt(self.model_dim)

        # 如果沒有提供遮罩，則為預訓練模式，自動生成遮罩
        if mask is None:
            mask = self.create_random_mask(batch_size, seq_len, device)
            is_pretraining = True
        else:
            is_pretraining = False

        # 應用遮罩
        if is_pretraining or mask.any():
            masked_features = self.apply_mask(projected_features, mask)
        else:
            masked_features = projected_features

        # 位置編碼
        pos_encoded = self.pos_encoder(masked_features)

        # Transformer編碼
        encoded_features = self.transformer_encoder(pos_encoded)

        # 如果是特徵提取模式（Fine-tuning），直接返回特徵
        if return_all_tokens:
            return encoded_features

        # 預訓練模式：預測所有位置的運動狀態
        motion_predictions = self.motion_predictor(encoded_features)

        if is_pretraining:
            return motion_predictions, mask
        else:
            return motion_predictions

    def extract_features(self, src: torch.Tensor) -> torch.Tensor:
        """
        提取特徵，供 Fine-tuning 模型使用（不使用遮罩）

        Args:
            src: [batch_size, seq_len, input_dim] 輸入序列

        Returns:
            features: [batch_size, seq_len, model_dim] 編碼特徵
        """
        # 創建無遮罩的mask（全False）
        batch_size, seq_len, _ = src.shape
        no_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=src.device)

        return self.forward(src, mask=no_mask, return_all_tokens=True)

# =============================================================================
# Masked Motion Modeling Loss Function
# =============================================================================
class MaskedMotionModelingLoss(nn.Module):
    """
    Masked Motion Modeling 的損失函數
    只計算被遮罩位置的重建損失
    """
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss(reduction='none')

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor):
        """
        計算MMM損失

        Args:
            predictions: [batch_size, seq_len, input_dim] 模型預測
            targets: [batch_size, seq_len, input_dim] 真實目標
            mask: [batch_size, seq_len] 遮罩，True表示被遮罩的位置

        Returns:
            loss: 標量損失值
        """
        # 計算所有位置的MSE損失
        loss_per_token = self.mse_loss(predictions, targets).mean(dim=-1)  # [batch_size, seq_len]

        # 只保留被遮罩位置的損失
        masked_loss = loss_per_token * mask.float()

        # 計算平均損失（避免除零）
        num_masked_tokens = mask.sum()
        if num_masked_tokens > 0:
            loss = masked_loss.sum() / num_masked_tokens
        else:
            loss = torch.tensor(0.0, device=predictions.device, requires_grad=True)

        return loss

# =============================================================================
# Fine-tuning 架構 1: 僅使用 Encoder (已更新以支援 EOT)
# =============================================================================
class AGVNavigator_EncoderOnly(nn.Module):
    """
    導航模型 (僅 Encoder 架構)，現在可以預測 (X, Y, delta_t, EOT_logit)
    """
    def __init__(self, foundation_model: FoundationModel, num_segments: int, trajectory_dim: int = 4):
        super().__init__()
        self.foundation_model = foundation_model
        model_dim = self.foundation_model.model_dim
        self.segment_embedder = nn.Embedding(num_embeddings=num_segments, embedding_dim=model_dim)
        self.trajectory_projector = nn.Linear(trajectory_dim, model_dim)
        self.output_head = nn.Linear(model_dim, trajectory_dim)

    def forward(self, initial_state: torch.Tensor, segment_id: torch.Tensor,
                max_len: int = 100, target_trajectory: torch.Tensor = None):
        memory = self.foundation_model.extract_features(initial_state)
        batch_size = initial_state.size(0)
        device = initial_state.device
        last_point = torch.zeros((batch_size, 1, 4), device=device)
        condition = self.segment_embedder(segment_id).unsqueeze(1)
        outputs = []
        for t in range(max_len):
            point_embedding = self.trajectory_projector(last_point)
            decoder_input = condition + point_embedding
            input_sequence = torch.cat([memory, decoder_input], dim=1)
            output_sequence = self.foundation_model.transformer_encoder(input_sequence)
            prediction_feature = output_sequence[:, -1, :]
            predicted_point = self.output_head(prediction_feature)
            outputs.append(predicted_point)

            if target_trajectory is not None and t < target_trajectory.size(1):
                last_point = target_trajectory[:, t, :].unsqueeze(1)
            else:
                last_point = predicted_point.unsqueeze(1).detach()
                # 在推論時，檢查 EOT 標記
                if torch.sigmoid(last_point[:, :, 3]) > 0.5:
                    break # 提早停止生成

        return torch.stack(outputs, dim=1)

# =============================================================================
# Fine-tuning 架構 2: Encoder-Decoder (已更新以支援 EOT)
# =============================================================================
class AGVNavigator_EncoderDecoder(nn.Module):
    """
    導航模型 (Encoder-Decoder 架構)，現在可以預測 (X, Y, delta_t, EOT_logit)
    """
    def __init__(self, foundation_model: FoundationModel, num_segments: int,
                 num_decoder_layers: int, nhead: int, trajectory_dim: int = 4, dropout: float = 0.1):
        super().__init__()
        self.encoder = foundation_model
        model_dim = self.encoder.model_dim

        self.destination_embedder = nn.Embedding(num_segments, model_dim)
        self.decoder_input_projector = nn.Linear(2, model_dim)  # 只投影 (x,y) 座標
        self.pos_encoder_decoder = PositionalEncoding(model_dim, dropout)

        decoder_layer = nn.TransformerDecoderLayer(d_model=model_dim, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.output_head = nn.Linear(model_dim, trajectory_dim)

    def forward(self, motion_history: torch.Tensor, destination_id: torch.Tensor,
                max_len: int = 100, target_trajectory: torch.Tensor = None):
        """
        Encoder-Decoder 前向傳播，符合技術規格要求

        Args:
            motion_history: (batch_size, hist_len, 7) 7維運動特徵歷史
            destination_id: (batch_size,) 目標地點ID
            target_trajectory: (batch_size, future_len, 4) [x, y, Δt, is_eos] 僅訓練時使用
        """
        batch_size = motion_history.size(0)
        device = motion_history.device

        # === 編碼器：條件注入使用序列拼接 ===
        # 1. 目標嵌入
        dest_token = self.destination_embedder(destination_id).unsqueeze(1)  # (batch_size, 1, d_model)

        # 2. 歷史投影 (使用編碼器的 input_projector)
        projected_history = self.encoder.input_projector(motion_history)  # (batch_size, hist_len, d_model)

        # 3. 序列拼接：將目標嵌入添加到序列前面
        encoder_input = torch.cat([dest_token, projected_history], dim=1)  # (batch_size, hist_len+1, d_model)

        # 4. 生成 memory (上下文)
        memory = self.encoder.transformer_encoder(self.encoder.pos_encoder(encoder_input))

        # === 解碼器：自迴歸生成 ===
        # 初始化：SOS token (起始座標為 0,0)
        generated_sequence = torch.zeros((batch_size, 1, 2), device=device)  # 只保存 (x,y)
        all_outputs = []

        for t in range(max_len):
            # 投影當前已生成的座標序列
            projected_coords = self.decoder_input_projector(generated_sequence) * math.sqrt(self.encoder.model_dim)
            pos_encoded_coords = self.pos_encoder_decoder(projected_coords)

            # Decoder 解碼
            decoder_output = self.transformer_decoder(tgt=pos_encoded_coords, memory=memory)

            # 輸出頭：生成 4 維預測 [x̂, ŷ, Δt̂, λ_EOS]
            prediction_feature = decoder_output[:, -1, :]  # 取最後一個時間步
            predicted_point_4d = self.output_head(prediction_feature)  # (batch_size, 4)
            all_outputs.append(predicted_point_4d)

            # Teacher Forcing 或自迴歸
            if target_trajectory is not None and t < target_trajectory.size(1):
                # 訓練時：使用真實座標
                next_coords = target_trajectory[:, t, :2].unsqueeze(1)  # 只取 (x,y)
            else:
                # 推論時：使用預測座標
                next_coords = predicted_point_4d[:, :2].unsqueeze(1).detach()

                # 檢查 EOS 停止條件
                eos_prob = torch.sigmoid(predicted_point_4d[:, 3])
                if (eos_prob > 0.5).any():
                    break

            # 更新生成序列（只保存座標用於下一步輸入）
            generated_sequence = torch.cat([generated_sequence, next_coords], dim=1)

        # 返回所有 4 維輸出 [x̂, ŷ, Δt̂, λ_EOS]
        return torch.stack(all_outputs, dim=1)  # (batch_size, seq_len, 4)
