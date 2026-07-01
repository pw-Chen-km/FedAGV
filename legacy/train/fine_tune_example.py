import torch
from models.foundation_model import FoundationModel
from models.agv_navigator import AGVNavigator

if __name__ == '__main__':
    BATCH_SIZE = 4
    PHYSICS_INPUT_DIM = 7
    TRAJECTORY_DIM = 3
    MODEL_DIM = 128
    N_HEAD = 8
    NUM_ENCODER_LAYERS = 4
    NUM_SEGMENTS = 50
    SEGMENT_EMBEDDING_DIM = 32

    print("建立 FoundationModel ...")
    foundation_model = FoundationModel(
        input_dim=PHYSICS_INPUT_DIM,
        model_dim=MODEL_DIM,
        nhead=N_HEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS
    )
    foundation_model.eval()

    print("建立 AGVNavigator ...")
    navigator = AGVNavigator(
        foundation_model=foundation_model,
        num_segments=NUM_SEGMENTS,
        segment_embedding_dim=SEGMENT_EMBEDDING_DIM,
        trajectory_dim=TRAJECTORY_DIM
    )

    print("凍結/解凍參數 ...")
    for param in navigator.parameters():
        param.requires_grad = False
    for param in navigator.segment_embedder.parameters():
        param.requires_grad = True
    for param in navigator.trajectory_projector.parameters():
        param.requires_grad = True
    for param in navigator.output_head.parameters():
        param.requires_grad = True
    for param in navigator.foundation_model.transformer_encoder.layers[-1].parameters():
        param.requires_grad = True
    print("可訓練參數:")
    for name, param in navigator.named_parameters():
        if param.requires_grad:
            print(f"  - {name}")

    print("推理測試 ...")
    segment_ids = torch.tensor([10, 25, 3, 42], dtype=torch.long)
    initial_physics = torch.rand(BATCH_SIZE, 5, PHYSICS_INPUT_DIM)
    navigator.eval()
    with torch.no_grad():
        generated_trajectory = navigator(
            segment_id=segment_ids,
            initial_state_sequence=initial_physics,
            max_len=150
        )
    print(f"生成軌跡形狀: {generated_trajectory.shape}")
