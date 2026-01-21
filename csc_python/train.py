# 中文拼写纠错（CSC）模型训练脚本
# 使用 BERT 预训练模型进行微调，用于中文拼写错误检测和纠正

import torch  # 导入 PyTorch 深度学习框架
from torch.utils.data import DataLoader  # 导入数据加载器，用于批量加载训练数据
from transformers import BertTokenizerFast, BertForMaskedLM  # 导入 BERT 分词器和掩码语言模型
from torch.optim import AdamW  # 导入 AdamW 优化器，适用于 Transformer 模型
from dataset import CSCDataset  # 导入自定义的中文拼写纠错数据集类
from tqdm import tqdm  # 导入进度条库，用于显示训练进度

MODEL_NAME = "bert-base-chinese"  # 预训练模型名称：中文 BERT 基础版

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    dataset = CSCDataset("train.txt", tokenizer)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    model = BertForMaskedLM.from_pretrained(MODEL_NAME).to(device)
    optimizer = AdamW(model.parameters(), lr=5e-5)
    
    model.train()
    for epoch in range(5):
        total_loss = 0
        num_batches = 0  # 新增：记录 batch 数量
        
        for batch in tqdm(loader, desc=f"Epoch {epoch+1}"):
            optimizer.zero_grad()
            
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            loss = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            ).loss
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        
        # 改进：打印总损失和平均损失
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1} - Total Loss: {total_loss:.4f}, Avg Loss: {avg_loss:.4f}")
        
        # 可选：如果平均损失已经很小，可以提前停止
        if avg_loss < 0.5:
            print(f"Training converged at epoch {epoch+1}")
            break
    
    model.save_pretrained("csc_model")
    tokenizer.save_pretrained("csc_model")

# 程序入口点
if __name__ == "__main__":
    main()  # 调用主函数开始训练
