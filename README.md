# LLM · 从零预训练与算力倍增实验

[进入工程分支 pretrain/cm-3090](https://github.com/czp3200-code/LLM/tree/pretrain/cm-3090)

这个项目以随机初始化、可重放的训练和等能力成本比较为验收标准。目标设备为 Ryzen 7 5700X、64 GB 内存和单张 RTX 3090。

```bash
git clone --branch pretrain/cm-3090 --single-branch https://github.com/czp3200-code/LLM.git
cd LLM
```

工程分支提供 PyTorch 训练器、中文技术方案、单节点验收命令、实验原始读数和复算工具。CPU 结果只覆盖文中限定的测试，正式 GPU 预算仍需实机校验。仓库不收录训练语料全文、私有数据、训练权重或检索索引。
