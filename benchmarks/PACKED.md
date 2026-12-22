# ICRA 连续数组与 C++/SIMD 优化评估

## 实验条件

对照版本为提交 `5de7dd645828956fb8d7f3ea9bf27802135ccb9b`，即已经具备 Cython 覆盖率内核、内存直连和样本并行的优化版。两组均在 Linux 容器的 4 vCPU、16 GiB 内存、相同 uv Python 3.10.19 环境中运行，Bowtie2 2.5.0、Samtools 1.16.1、NumPy 1.26.0、Cython 3.0.2。使用相同固定种子随机参考基因组和 8 个样本，每样本 24,000 对 150 bp 双端 reads，共 192,000 对。两组均采用四路样本并行、每样本一个比对线程、直接 BAM 模式、仅 SMP 和丰度输出。

## 端到端计算

| 指标 | 上一版 | 连续数组版 | 变化 |
|---|---:|---:|---:|
| 总耗时（两次平均） | 29.42 s | 23.41 s | **下降 20.5%** |
| CPU 总耗时 | 112.82 s | 89.08 s | 下降 21.0% |
| 进程树峰值 RSS | 993.23 MiB | 974.75 MiB | 下降 1.9% |
| 总体加速比 | 1.00× | **1.26×** | |
| `.smp` 最大绝对误差 | 0 | 0 | 完全一致 |

四次运行的 VSGV 矩阵均为 8×7、DSGV 矩阵均为 8×1，行列标签和数值通过一致性验证。原始记录见 [packed-results.json](packed-results.json)。

## ICRA 核心内核对照

随机生成 50,000 条模糊 reads，共 353,277 个候选映射，覆盖重复映射、三种概率阈值、theta 开关以及菌种剔除。对比旧 Cython 字典权重计算加逐映射覆盖率更新与连续数组批量内核。

| 指标 | 字典模式 | 连续数组 + C++/AVX2 | 变化 |
|---|---:|---:|---:|
| 权重重分配和覆盖率累积中位耗时 | 109.44 ms | 3.65 ms | **29.94×** |
| 候选映射结构内存（估计） | 61.29 MiB | 13.25 MiB | **减少 78.4%** |
| 概率/覆盖率最大绝对误差 | 0 | 0 | 完全一致 |

CSR 一次性转换用时 30.69 ms，随后的迭代复用连续数组。C++ 权重求值在支持 AVX2 的 x86 CPU 上每次处理四个双精度值，并保留标量回退。单独比较 packed SIMD 与 packed scalar 的混合内核耗时，两者中位数基本相同（0.997×），因此这里的主要实测加速来自连续数组和 C++ 批量覆盖率更新。跨映射的归一化求和顺序保持原样。原始细节见 [packed-kernel-results.json](packed-kernel-results.json)。

初始 read 解析以及 unique reads 仍沿用现有存储，迭代中遇到菌种剔除时临时解包并重建 CSR，以保留原有剔除语义，因此端到端峰值 RSS 的改善小于候选映射结构的改善。该测试规模未覆盖 11 TB 数据和生产参考索引。

## Linux 自动运行与恢复

UV 隔离构建和安装成功。使用同一批随机数据执行 `run-sgvfinder.sh`，脚本自动识别到 4 vCPU，并从 16 GiB 内存限制内确定约 12.16 GiB 可用任务预算。完成最大样本的实测校准后，以 SIGTERM 中断，退出码为 130；使用同一命令恢复。以下四种候选配置使用相同 4 个样本的 12,000 对 reads 前缀。

| 样本并发数 | 每样本 Bowtie2 线程 | 试跑耗时 |
|---:|---:|---:|
| 1 | 4 | 8.04 s |
| 2 | 2 | 7.45 s |
| 3 | 1 | 11.66 s |
| **4** | **1** | **6.86 s** |

自动选择四路并发。重新启动保留了已完成样本的 SMP 修改时间，完成全部 8 个样本并输出最终矩阵；与旧版覆盖率的最大误差为 0。完成后的再次运行保留最终矩阵修改时间。原始记录见 [autorun-results.json](autorun-results.json)。

另以同一数据的两个真实测试样本执行自动运行，在监控记录确认 `processing` 子进程处于 `running` 状态时发送 SIGTERM，确认退出码 130、处理状态为 `interrupted`。随后重新执行同一命令，仅处理尚未完成的一个样本，两个 SMP 数组与上一版结果完全一致，并生成最终队列矩阵。

## 复现

按照 [第一轮测试说明](README.md) 准备相同 uv 环境，并分别构建 `5de7dd6` 和本次源码。运行下列命令，`--workdir` 使用不存在的临时目录。

```bash
PYTHONPATH=/path/to/packed python benchmarks/packed_benchmark.py kernel --reads 50000
python benchmarks/packed_benchmark.py end-to-end --baseline /path/to/previous \
  --packed /path/to/packed --workdir /tmp/packed-data --pairs 24000 --repeats 2 \
  --report /tmp/packed-results.json
python benchmarks/verify_autorun.py --data /tmp/packed-data --output /tmp/autorun-check \
  --report /tmp/autorun-results.json
```
