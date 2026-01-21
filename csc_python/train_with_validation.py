# 中文拼写纠错（CSC）模型训练脚本 - 带验证集版本
# 使用 BERT 预训练模型进行微调，包含验证集评估功能

import torch
from torch.utils.data import DataLoader, random_split
from transformers import BertTokenizerFast, BertForMaskedLM
from torch.optim import AdamW
from dataset import CSCDataset
from tqdm import tqdm

MODEL_NAME = "bert-base-chinese"


def evaluate(model, data_loader, device):
    """
    在验证集上评估模型
    
    参数:
        model: 训练中的模型
        data_loader: 验证集的 DataLoader
        device: 运行设备（cuda/cpu）
    
    返回:
        平均损失值
    """
    model.eval()  # 切换到评估模式（关闭 Dropout 等）
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():  # 评估时不需要计算梯度，节省内存
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            # 只做前向传播，不做反向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            total_loss += outputs.loss.item()
            num_batches += 1
    
    model.train()  # 切回训练模式
    return total_loss / num_batches  # 返回平均损失


def main():
    """
    主训练函数：包含训练集和验证集的完整训练流程
    """
    # ========== 1. 基础设置 ==========
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # ========== 2. 加载分词器和数据 ==========
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)
    
    # 加载完整数据集
    full_dataset = CSCDataset("train.txt", tokenizer)
    print(f"总数据量: {len(full_dataset)} 条")
    
    # ========== 3. 划分训练集和验证集 ==========
    # 通常比例：80% 训练，20% 验证
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    # random_split 会随机划分数据
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 设置随机种子，保证可复现
    )
    
    print(f"训练集: {len(train_dataset)} 条")
    print(f"验证集: {len(val_dataset)} 条")
    
    # 创建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)  # 验证集不需要打乱
    
    # ========== 4. 初始化模型和优化器 ==========
    model = BertForMaskedLM.from_pretrained(MODEL_NAME).to(device)
    optimizer = AdamW(model.parameters(), lr=5e-5)
    
    # ========== 5. 训练循环 ==========
    model.train()
    best_val_loss = float('inf')  # 记录最佳验证损失
    patience = 2  # 早停耐心值：连续2个epoch验证损失不下降就停止
    patience_counter = 0
    
    print("\n开始训练...")
    print("=" * 60)
    
    for epoch in range(10):  # 最多训练10个epoch
        # ----- 训练阶段 -----
        total_train_loss = 0
        num_train_batches = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} [训练]"):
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
            
            total_train_loss += loss.item()
            num_train_batches += 1
        
        avg_train_loss = total_train_loss / num_train_batches
        
        # ----- 验证阶段 -----
        avg_val_loss = evaluate(model, val_loader, device)
        
        # ----- 打印结果 -----
        print(f"\nEpoch {epoch+1}:")
        print(f"  训练集 Loss: {avg_train_loss:.4f}")
        print(f"  验证集 Loss: {avg_val_loss:.4f}")
        
        # ----- 判断是否过拟合 -----
        if avg_val_loss < best_val_loss:
            # 验证损失下降，保存最佳模型
            best_val_loss = avg_val_loss
            patience_counter = 0
            
            # 保存当前最佳模型
            model.save_pretrained("csc_model_best")
            tokenizer.save_pretrained("csc_model_best")
            print(f"  ✓ 验证损失下降，保存最佳模型")
        else:
            # 验证损失没有下降
            patience_counter += 1
            print(f"  ✗ 验证损失未下降 ({patience_counter}/{patience})")
            
            if patience_counter >= patience:
                print(f"\n早停：验证损失连续 {patience} 个 epoch 未下降")
                break
        
        print("-" * 60)
    
    # ========== 6. 训练完成 ==========
    print("\n训练完成！")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    print(f"最佳模型已保存到: csc_model_best/")


if __name__ == "__main__":
    main()
