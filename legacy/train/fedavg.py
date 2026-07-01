import copy
import torch
from torch import nn
from typing import List

def get_model_parameters(model: nn.Module):
    """取得模型參數的 state_dict（只取 tensor）"""
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}

def set_model_parameters(model: nn.Module, params):
    """將參數 state_dict 設定回模型"""
    model.load_state_dict(params)

def average_weights(param_list: List[dict]):
    """對多個 state_dict 做平均"""
    avg_params = copy.deepcopy(param_list[0])
    for key in avg_params.keys():
        for i in range(1, len(param_list)):
            avg_params[key] += param_list[i][key]
        avg_params[key] = avg_params[key] / len(param_list)
    return avg_params

class FedAvgServer:
    def __init__(self, global_model: nn.Module, num_clients: int):
        self.global_model = global_model
        self.num_clients = num_clients
        self.client_models = [copy.deepcopy(global_model) for _ in range(num_clients)]

    def distribute(self):
        """將全局模型參數分發給所有 client"""
        global_params = get_model_parameters(self.global_model)
        for client_model in self.client_models:
            set_model_parameters(client_model, global_params)

    def aggregate(self, client_param_list: List[dict]):
        """聚合所有 client 的參數"""
        avg_params = average_weights(client_param_list)
        set_model_parameters(self.global_model, avg_params)

    def get_client_models(self):
        return self.client_models

# =======================
# 使用範例
# =======================
if __name__ == '__main__':
    from models.foundation_model import FoundationModel

    # 模型參數
    PHYSICS_INPUT_DIM = 7
    MODEL_DIM = 128
    N_HEAD = 8
    NUM_ENCODER_LAYERS = 4

    NUM_CLIENTS = 3
    LOCAL_EPOCHS = 2

    # 初始化全局模型
    global_model = FoundationModel(
        input_dim=PHYSICS_INPUT_DIM,
        model_dim=MODEL_DIM,
        nhead=N_HEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS
    )

    # 建立FedAvg伺服器
    server = FedAvgServer(global_model, num_clients=NUM_CLIENTS)

    # 模擬多輪聯邦學習
    for round in range(3):
        print(f'--- FedAvg 第 {round+1} 輪 ---')
        server.distribute()
        client_param_list = []
        for i, client_model in enumerate(server.get_client_models()):
            # 模擬本地訓練（這裡用隨機梯度下降）
            optimizer = torch.optim.SGD(client_model.parameters(), lr=0.01)
            client_model.train()
            for epoch in range(LOCAL_EPOCHS):
                # 假資料：batch=4, seq=5, dim=7
                x = torch.rand(4, 5, PHYSICS_INPUT_DIM)
                y = torch.rand(4, 5, MODEL_DIM)  # 假設目標是預測下一步的特徵
                optimizer.zero_grad()
                out = client_model(x)
                loss = ((out - y) ** 2).mean()
                loss.backward()
                optimizer.step()
                print(f'  Client {i+1} Epoch {epoch+1} Loss: {loss.item():.4f}')
            # 收集本地訓練後的參數
            client_param_list.append(get_model_parameters(client_model))
        # 聚合
        server.aggregate(client_param_list)
        print('  全局模型已聚合\n')
