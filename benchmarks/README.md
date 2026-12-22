# SGVFinder2 性能测试报告

## 实验条件

- 原版提交 `b0cf5c84dd2095baddd6279fa99d766e8610e67f`。
- Linux Docker 容器，CPU affinity 0–3，CPU quota 4 vCPU，内存上限 16 GiB，禁用额外 swap。宿主 CPU 为 Intel Core i7-13700K。
- 独立 uv 0.9.30 环境，CPython 3.10.19，Bowtie2 2.5.0，Samtools 1.16.1，NumPy 1.26.0，SciPy 1.11.2，Pysam 0.21.0，Cython 3.0.2。
- 固定随机种子，4 个参考基因组，每个 132 kb，共享 72 kb 序列。8 个样本，每个 12,000 个双端 read pairs，合计 96,000 对、192,000 条 reads，150 bp/read。压缩 FASTQ 共 11,438,788 bytes。
- 每项端到端配置重复 2 次，从 FASTQ 到最终 VSGV、DSGV 矩阵。原版和优化版使用相同输入、参考索引、比对灵敏度、20 个候选比对上限及 ICRA 参数。

## 端到端结果

下表为两次实测平均值。CPU 利用率按容器四核总容量计算；峰值 RSS 为每 100 ms 采样的整个进程树 RSS 总和，可能重复计入共享页。产出大小包括所有阶段文件与最终矩阵。

| 版本及运行模式 | 样本并发 | Bowtie2 / Samtools 额外线程 | 耗时 (s) | 加速比 | CPU 利用率 | 峰值 RSS (MiB) | 产出 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版串行 | 1 | 4 / 3 | 55.23 | 1.00× | 37.6% | 251.0 | 27.85 |
| 原版并行 | 2 | 2 / 1 | 33.36 | 1.66× | 62.8% | 600.1 | 27.84 |
| 原版并行 | 4 | 1 / 0 | 22.78 | 2.42× | 95.0% | 976.1 | 27.84 |
| 最终版磁盘 PMP | 4 | 1 / 0 | 16.66 | 3.31× | 92.8% | 971.2 | 31.13 |
| **最终版直接 BAM，保留 JSDEL** | **4** | **1 / 0** | **15.71** | **3.52×** | **93.2%** | **963.3** | **16.32** |
| 最终版仅 SMP | 1 | 4 / 3 | 27.20 | 2.03× | 50.2% | 249.1 | 14.47 |
| 最终版仅 SMP | 2 | 2 / 1 | 19.46 | 2.84× | 71.9% | 593.8 | 14.46 |
| 最终版仅 SMP | 3 | 1 / 0 | 21.49 | 2.57× | 66.2% | 759.0 | 14.46 |
| **最终版仅 SMP** | **4** | **1 / 0** | **15.71** | **3.51×** | **92.6%** | **959.9** | **14.46** |

相同四路并发下，优化版直接 BAM 路径从 22.78 秒降到 15.71 秒，耗时下降 31.0%，CPU 总耗时从 86.55 秒降到 58.52 秒，下降 32.4%。与原版串行相比，整体达到 3.52 倍加速。仅 SMP 模式与完整直接模式在本实验中耗时基本相同，产出大小分别比原版减少约 48.1% 和 41.4%。

原版四路并行已达到约 95% CPU 利用率，因此相同并发下获得的收益来自程序计算及序列化路径改变。优化后内存峰值约 0.94 GiB，这个小型数据集仍由 CPU 主导。较大的真实样本会增加 ReadContainer 和中间结果的工作集。

## 源码变更与等价性验证

| 改动 | 实测或验证 |
|---|---|
| Cython 原生覆盖率计算 | 108,054 次更新，重复 3 次，中位数加速 7.63 倍，绝对误差 0 |
| Cython 多重比对概率重分配，原地归一化 | 25,000 条模糊 reads，6 种阈值及 theta 组合，数值完全相同。混合用例中位加速 1.19 倍，部分组合变慢 |
| BAM 直接生成 ICRA ReadContainer | ICRA 不再写入或读取 PMP 压缩 JSON，保留 BAM 断点 |
| ICRA 内部计算样本覆盖率 | 复用内存中的概率映射，避免重新解压和解析 JSDEL。仅 SMP 模式可以跳过 JSDEL 序列化 |
| 跨样本多进程、索引 mmap 共享、线程独立控制 | 四样本并发是这组数据中最优配置，mmap 独立收益未在小索引上测量 |
| 中间 gzip 级别可调、原子检查点写入 | 性能与磁盘空间可以取舍，正确处理比对失败和已完成任务 |

所有 26 次端到端运行（含中间方案）均比较了 8 个 `.smp` 的菌种集合、数组形状和数值，以及最终 VSGV 与 DSGV 的行列标签、形状和数值。VSGV 为 8×4，DSGV 为 8×1，最大覆盖率绝对误差为 1.42e-13，通过 `atol=1e-9, rtol=1e-10` 的检查。最终四路直接路径最大覆盖率误差为 7.11e-15。

另外通过 uv 隔离构建安装了最终软件包，调用已安装的 batch CLI 对一个随机样本重新计算，并与原版覆盖率比较。完整直接模式生成的 JSDEL 可以重新读取并产生等价覆盖率，仅 SMP 模式没有生成 PMP 或 JSDEL，已完成的八个样本均可以被 batch 跳过。单样本重跑保留了原 JSDEL 的修改时间，模拟缺失索引导致的 Bowtie2 失败也没有留下 BAM 完成检查点。

## 实际运行建议

对于只需最终结构变异矩阵的任务，使用 `--sample-map-only`。需要保留 read-level JSDEL 时省略该选项。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m SGVFinder2.batch --manifest samples.tsv --db /path/ref \
  --outfol /path/results --workers 4 --threads 1 --samtools-threads 0 \
  --pmp-mode direct --sample-map-only
```

96 核生产环境应以真实样本的峰值 RSS 估计内存预算，再对 48、64、96 路样本并行进行吞吐量实测。并发数上限可先按 `floor(0.8 × 可用物理内存 / 单样本实测 P95 峰值 RSS)` 保守估计，并结合 I/O 吞吐量和索引规模调整。共享 mmap 索引允许多个 Bowtie2 进程复用文件缓存。切勿将同一个生物样本简单拆分后分别执行 ICRA 以替代其全样本概率重分配，它依赖样本整体覆盖率。实验未测量 11 TB 真实队列、生产磁盘系统或大队列聚类的运行时间。

## 复现实验

在具有四核 CPU 和 16 GiB 内存限制的 Linux 容器内准备两个源码目录，并安装 Bowtie2 和 Samtools。以下命令在优化版仓库根目录运行，容器内的数据目录必须尚未存在。

```bash
uv venv --python 3.10 /tmp/sgv-uv
uv pip install --python /tmp/sgv-uv/bin/python numpy==1.26.0 pandas==2.1.0 \
  Cython==3.0.2 ujson==5.8.0 pysam==0.21.0 scipy==1.11.2 bokeh==3.2.2 \
  biopython==1.81 setuptools==68.2.2 wheel psutil
mkdir /tmp/sgv-baseline
git archive b0cf5c8 | tar -x -C /tmp/sgv-baseline
(cd /tmp/sgv-baseline && /tmp/sgv-uv/bin/python setup.py build_ext --inplace)
OPT=$PWD
/tmp/sgv-uv/bin/python setup.py build_ext --inplace
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/sgv-uv/bin/python \
  benchmarks/synthetic_benchmark.py benchmark --workdir /tmp/sgv-data \
  --baseline /tmp/sgv-baseline --optimized-source "$OPT" --samples 8 --pairs 12000 --repeats 2 \
  --only upstream-serial,upstream-parallel,upstream-4,final-disk-4,final-direct-4,final-smp-1,final-smp-2x2,final-smp-3,final-smp-4 \
  --report /tmp/sgv-results.json
PYTHONPATH="$OPT" /tmp/sgv-uv/bin/python benchmarks/verify_coverage_kernel.py
```

原始记录见 [results.json](results.json) 和 [kernel-results.json](kernel-results.json)。`optimized-*` 记录属于开发中间方案（覆盖率 Cython、压缩、并发），最终性能表采用 `upstream-*` 和 `final-*` 记录。随机 FASTQ、索引、各轮输出、编译产物及 uv 环境均在临时容器内，仓库仅保留源码和测量记录。
