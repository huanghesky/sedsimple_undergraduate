# SedSimple Facies Diffusion Workflow

本仓库整理了一个从地层正演模拟、数据后处理、多属性剖面构建，到条件扩散模型训练、评价和可视化的研究代码流程。代码按功能分成五个部分：

```text
data_initialization/   SedSimple 输入初始化与正演样本生成
data_postprocessing/   正演结果后处理、多属性体/剖面/稀疏井条件构建
model_training/        条件扩散模型训练代码
model_evaluation/      模型评价、外部数据转换与划分代码
visualization/         输入、目标、预测、loss 和论文图件可视化代码
demo/                     单样本端到端 demo
input/                    SedSimple KVL/KVLP 模板输入
docs/                     补充说明
```

## Workflow

1. **数据初始化**  
   `data_initialization/generate_sedsimple_kvl_dataset.py` 基于 `input/` 中的 SedSimple 模板生成多组初始地形、海平面、扩散曲线和构造图等输入文件。  
   `data_initialization/run_sedsimple_samples.py` 可对已有样本目录批量运行 SedSimple。

2. **数据后处理**  
   `data_postprocessing/build_rgt_litho_poro_seismic.py` 将 SedSimple 输出重建为 RGT、岩相、沉积相、孔隙度、渗透率等三维属性体。  
   `data_postprocessing/build_section_training_dataset.py` 进一步准备 Java FSM 输入、调用外部 Java FSM 生成合成地震体，并导出二维多属性剖面和稀疏井条件。  
   `data_postprocessing/build_facies_mask_dataset.py` 将多属性剖面整理为条件扩散模型需要的训练样本。

3. **模型训练**  
   `model_training/train_facies_diffusion.py` 训练条件扩散模型。输入条件包括地震剖面、稀疏岩相/沉积相条件及其 mask；目标张量包括岩相、沉积相和 RGT 等通道。  
   训练会保存 step 级日志 `train_log.csv` 和 epoch 级日志 `epoch_log.csv`，后者包含训练/验证的总 loss、x0 loss 和辅助项 loss。

4. **模型评价**  
   `model_evaluation/eval_facies_diffusion.py` 基于 checkpoint 对验证集或外部数据进行采样和指标统计。  
   `model_evaluation/convert_public_facies_dataset.py` 用于将公开 F3/Parihaka 数据整理为相同输入格式。

5. **可视化**  
   `visualization/visualize_facies_masks.py` 可视化输入条件、mask、真值和预测结果。  
   `visualization/plot_training_curves.py` 绘制总 loss 和各辅助项 loss 的训练/验证对比。  
   其他脚本用于绘制条件张量、目标张量、加噪过程、预测过程和论文图件。

## Java FSM source

本仓库不包含 Java FSM 合成地震建模源码。该部分来自：

[huigcig/The-Geologically-informed-AI-workflow](https://github.com/huigcig/The-Geologically-informed-AI-workflow)

在本流程中，Python 代码只负责准备 Java FSM 输入、调用外部 Java 程序，并读取其输出的合成地震体。使用 demo 中的 Java FSM 步骤前，请先自行获取并编译上述仓库中的 FSM 模块，然后通过 `FSM_DIR` 指向编译后的目录。

## Quick Start

安装 Python 依赖：

```bash
pip install -r requirements.txt
```

运行单样本 demo：

```bash
bash demo/run_demo.sh
```

如果 SedSimple 可执行程序或 Java FSM 不在默认路径，需要显式指定：

```bash
SED_SIMPLE_BIN=/path/to/Simple \
JAVA_BIN=/path/to/java \
FSM_DIR=/path/to/The-Geologically-informed-AI-workflow/3-GFM/fsm \
bash demo/run_demo.sh
```

demo 输出默认写入：

```text
demo_runs/single_sample/
```

## Training Example

构建条件扩散训练集：

```bash
python data_postprocessing/build_facies_mask_dataset.py \
  --source-root output/training_dataset_raw_java_sections_x6_16_masked_v2 \
  --out-root data/facies_mask_dataset \
  --sample-count 3000 \
  --overwrite
```

训练：

```bash
cd model_training
python train_facies_diffusion.py \
  --data-root ../data/facies_mask_dataset \
  --out-dir ../runs/facies_mask_diffusion \
  --sample-count 3000 \
  --batch-size 4 \
  --epochs 120 \
  --prediction-type x0 \
  --schedule cosine \
  --amp
```

评价：

```bash
cd model_evaluation
python eval_facies_diffusion.py \
  --checkpoint ../runs/facies_mask_diffusion/best.pt \
  --data-root ../data/facies_mask_dataset \
  --out-dir ../runs/facies_mask_diffusion/eval \
  --ddim-steps 50
```

绘制 loss：

```bash
python visualization/plot_training_curves.py \
  --run-dir runs/facies_mask_diffusion
```
