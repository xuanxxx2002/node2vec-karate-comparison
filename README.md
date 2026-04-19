# node2vec-karate-comparison

比較 Node2Vec 隨機遊走偏向參數 **p** 與 **q** 對 Zachary 空手道俱樂部圖的影響，透過 t-SNE 視覺化並以 Silhouette Score 量化評估。

## 背景

Node2Vec 透過模擬帶偏向的隨機遊走來學習節點的低維嵌入向量：

| 參數 | 效果 | 遊走風格 |
|------|------|----------|
| 低 `q` | 偏向探索遠端節點 | DFS — 捕捉**同質性（homophily）** |
| 高 `q` | 偏向探索鄰近節點 | BFS — 捕捉**結構角色（structural roles）** |

本專案並排執行兩組實驗，並量化哪組設定能更有效地區分空手道俱樂部的兩個派系。

## 專案結構

```
node2vec-karate-comparison/
├── main.py              # 入口點
├── config.yaml          # 所有超參數與實驗設定
├── requirements.txt
├── src/
│   ├── train.py         # Node2Vec 訓練
│   ├── visualize.py     # t-SNE + Plotly 視覺化
│   └── evaluate.py      # Silhouette Score 評估
└── outputs/             # 產生的 HTML 圖表（自動建立）
```

## 快速開始

```bash
# 1. 安裝相依套件
pip install -r requirements.txt

# 2. 使用預設設定執行
python main.py

# 3. 使用自訂設定檔執行
python main.py --config my_config.yaml
```

> **注意：** `torch-geometric` 需要與 PyTorch 版本對應的安裝方式。  
> 請參閱[官方安裝指南](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)。

## 設定說明

所有實驗參數集中在 `config.yaml`，修改實驗無需更動程式碼。

```yaml
node2vec:
  embedding_dim: 64
  walk_length: 20
  num_epochs: 100
  lr: 0.01

experiments:
  - name: "DFS-biased"
    p: 1.0
    q: 0.5
  - name: "BFS-biased"
    p: 0.5
    q: 2.0
```

## 執行結果

訓練完成後，程式會輸出：
- 互動式並排 t-SNE 圖表（儲存至 `outputs/node2vec_comparison.html`）
- 各實驗的 Silhouette Score，反映社群分離的品質

## 資料集

[Zachary 空手道俱樂部](https://en.wikipedia.org/wiki/Zachary%27s_karate_club) — 34 個節點、78 條邊、4 個社群標籤（評估時簡化為兩大派系）。

## 環境需求

- Python 3.8+
- PyTorch 2.0+
- PyTorch Geometric 2.3+
