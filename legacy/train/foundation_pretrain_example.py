import torch
from models.foundation_model import FoundationModel

if __name__ == '__main__':
    BATCH_SIZE = 4
    PHYSICS_INPUT_DIM = 7
    MODEL_DIM = 128
    N_HEAD = 8
    NUM_ENCODER_LAYERS = 4

    print("建立 FoundationModel 並執行推理...")
    model = FoundationModel(
        input_dim=PHYSICS_INPUT_DIM,
        model_dim=MODEL_DIM,
        nhead=N_HEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS
    )
    model.eval()
    # 假資料: 4筆batch, 5個時間步, 7維特徵
    x = torch.rand(BATCH_SIZE, 5, PHYSICS_INPUT_DIM)
    with torch.no_grad():
        out = model(x)
    print(f"輸出形狀: {out.shape}")
