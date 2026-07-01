import torch
import torch.nn as nn
from .foundation_model import FoundationModel

class AGVNavigator(nn.Module):
    def __init__(self, foundation_model: FoundationModel, num_segments: int, segment_embedding_dim: int, trajectory_dim: int = 3):
        super().__init__()
        self.foundation_model = foundation_model
        model_dim = self.foundation_model.model_dim
        self.segment_embedder = nn.Embedding(num_embeddings=num_segments, embedding_dim=segment_embedding_dim)
        self.trajectory_projector = nn.Linear(trajectory_dim, model_dim - segment_embedding_dim)
        self.output_head = nn.Linear(model_dim, trajectory_dim)

    def forward(self, segment_id, initial_state_sequence, target_trajectory_sequence=None, max_len=200, eos_token=-1):
        physics_embedding = self.foundation_model(initial_state_sequence)
        condition_embedding = self.segment_embedder(segment_id).unsqueeze(1)
        outputs = []
        last_predicted_point = torch.zeros((initial_state_sequence.size(0), 1, 3), device=initial_state_sequence.device)
        for i in range(max_len):
            projected_point = self.trajectory_projector(last_predicted_point)
            decoder_input = torch.cat([condition_embedding, projected_point], dim=-1)
            new_input_sequence = torch.cat([physics_embedding, decoder_input], dim=1)
            full_output_sequence = self.foundation_model.transformer_encoder(new_input_sequence)
            next_step_feature = full_output_sequence[:, -1, :]
            predicted_point = self.output_head(next_step_feature)
            outputs.append(predicted_point)
            if target_trajectory_sequence is not None and i < target_trajectory_sequence.size(1):
                last_predicted_point = target_trajectory_sequence[:, i, :].unsqueeze(1)
            else:
                last_predicted_point = predicted_point.unsqueeze(1)
        return torch.stack(outputs, dim=1)
