# ECE 685D Final Project · Energy-Based Models

本项目在同一套数据上比较 **Gaussian–Bernoulli RBM（CD-1 / CD-5）**、**CNN persistent CD**、**implicit EqM** 和 **explicit EqM（EqM-E）**。实验关注三件事：怎样训练能量或向量场、同等采样预算下能生成多好的图像，以及学到的分数能否区分分布内外样本。

课程截止时间为 **2026-12-07 23:59 美东时间**。每组在 Canvas 提交一次，包含报告 PDF 与代码仓库链接或 ZIP。

## 进度清单

- [x] 统一数据预处理、训练接口、固定随机种子和可续跑 checkpoint。
- [x] 实现四种模型。RBM 支持 CD-1 和 CD-5，CNN 支持 replay buffer 和 Langevin，EqM/EqM-E 支持梯度下降、Nesterov、自适应停止与加噪。
- [x] 实现二维混合诊断、MNIST 特征分类器、FID–NFE、耗时、训练稳定性与两个 OOD 数据对的评测。
- [x] 实现八配置 CNN-CD 筛选及续训、三种衰减函数、加噪和类别条件向量场组合的实验入口。
- [x] 搭好英文报告，写入背景、推导、实验协议、真实能量控制实验，以及自动读取图表的结果小节。
- [x] 真能量参考链在三个种子下恢复约 80/20 的模式比例。普通 Langevin 的有限步结果也保留。
- [x] 跑完三个种子的完整二维训练。检查学得的 CD、EqM、EqM-E 是否覆盖双峰，并记录中心场范数。
- [x] 训练并确认共享的 MNIST 特征分类器达到 **99.12% 测试准确率**。
- [x] 汇总 RBM CD-1 和 CD-5 的三个种子及两组 OOD 结果。
- [x] 汇总全模型三个种子的最终 FID、FID–NFE、训练稳定性和两组 OOD AUROC。耗时按各自的 GPU 型号报告。
- [x] 完成完整 CNN-CD 调参、前两组续训和失败样本的人工核查。
- [x] 汇总 EqM 和 EqM-E 的正式 MNIST 指标、样本和消融。三组种子各训练 40 轮。 [EqM](runs/full/headline/eqm) · [EqM-E](runs/full/headline/eqme) · [消融](runs/full/ablations) · [指标汇总](runs/full/member4_summary.json) · [组员 4 独立报告](reports/member4/report.pdf)
- [ ] 核对作者姓名、结果图表与结论，编译最终 PDF 并提交 Canvas。

## 分工

组员 2–4 用职责标识，合稿时填入姓名。所有成员使用同一份分类器 checkpoint，并保留各自的配置、JSON 和样本图。

| 负责人 | 任务 | 交接产物 |
| --- | --- | --- |
| **Julian（组长）** | 训练共享分类器，固定数据和评测协议，汇总两组 OOD、总体计时、图表和 LaTeX | `classifier.pt`、`classifier.json`、`figures/`、最终报告 |
| **组员 2 · CNN-CD** | 负责主 CNN-CD 的三个种子、纯噪声与 replay 起点、八配置筛选及前两组续训。查阅样本图确认失败类型，比较第 10 与第 40 epoch 的排序 | `headline/cnn_cd/`、`sweep/results.json`、筛选和续训网格，撰写稳定性分析 |
| **组员 3 · RBM 与二维诊断** | 负责 CD-1/CD-5 的三个种子、Gibbs 预算、样本、OOD 和成本。协调三个种子的二维诊断，核对峰覆盖和中心场范数 | `headline/rbm_cd1/`、`headline/rbm_cd5/`、`toy/`，撰写 RBM 和二维结果 |
| **组员 4 · EqM / EqM-E** | 负责两个 EqM 版本的三个种子、三种衰减、Nesterov、自适应停止、加噪和两个类别场相加。比较生成质量、OOD 与显式梯度的代价 | `headline/eqm/`、`headline/eqme/`、`ablations/`，撰写 EqM 结果与消融 |

## 安装与验证

项目要求 Python 3.10 或更新版本。以下命令从仓库根目录运行，新建环境的示例使用 Python 3.12。只做 CPU 联调时按 CPU 步骤安装。CUDA 版 PyTorch 同时支持 `--device cpu` 和 `--device cuda`，需要跑 GPU 实验的组员可以使用同一个 GPU 环境完成联调和正式训练。

### CPU 联调

```bash
python3.12 -m venv .venv-cpu &&
source .venv-cpu/bin/activate &&
python -m pip install --upgrade pip &&
python -m pip install 'torch>=2.3,<3' 'torchvision>=0.18,<1' --index-url https://download.pytorch.org/whl/cpu &&
python -m pip install -r requirements.txt &&
python -m pip check
```

如果系统没有 `python3.12`，可以先运行 `conda create -n ece685d-cpu python=3.12 pip` 和 `conda activate ece685d-cpu`，然后从上面的 pip 安装命令开始。已有可用的 CPU 环境可直接激活后验证。

```bash
python project.py check &&
python project.py run all --reduced --device cpu --seeds 11 --download --out runs/smoke &&
python project.py figures --runs runs/smoke --out runs/smoke/figures
```

`check` 在 CPU 上验证真实能量的混合比例。参考链使用经接受率校正的 Langevin、温度交换和最高温层的对称反射。普通 Langevin 在有限步数内很少跨越两个峰。`--reduced` 只用于联调，正式训练使用独立输出目录。`--download` 会下载 MNIST、FashionMNIST、KMNIST。离线时将这三个 torchvision 数据目录置于同一个 `--data` 路径下并去掉该参数。

### NVIDIA GPU 训练

已有 CUDA 环境的组员可以激活该环境，直接运行下方的验证命令。如果终端已激活其他 venv，先运行 `deactivate`，再切换环境。

如果需要新建环境，下面是 Linux x86-64 上的 CUDA 12.4 安装示例，需有兼容的 NVIDIA 驱动。其他驱动或 GPU 型号可按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 选择对应的 PyTorch 和 torchvision。

```bash
python3.12 -m venv .venv-gpu &&
source .venv-gpu/bin/activate &&
python -m pip install --upgrade pip &&
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 &&
python -m pip install -r requirements.txt &&
python -m pip check
```

如果系统没有 `python3.12`，可以先运行 `conda create -n ece685d-gpu python=3.12 pip` 和 `conda activate ece685d-gpu`，然后从上面的 pip 安装命令开始。

在 GPU 环境中先确认解释器和 CUDA 可用，再运行一个缩减版分类器以验证训练。

```bash
python -c 'import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda); sys.exit(0 if torch.cuda.is_available() else "CUDA unavailable in this environment")' &&
python project.py run classifier --reduced --device cuda --download --out runs/smoke-gpu
```

验证通过后，保持 GPU 环境激活并运行下文正式实验。`--device cuda` 和 `--device cuda:N` 在 CUDA 不可用时会立即报错并给出检查提示。省略 `--device` 时，程序会自动选择可用设备。

### 编译报告

使用 TeX Live 的 pdfLaTeX 编译报告，复现 `iclr2024_conference.tex` 的字体和版式。需要 `latexmk`、`pdflatex`、`bibtex` 以及模板依赖的宏包和 Times 字体包（PSNFSS）。TeX Live 的安装方式参见 [CTAN 的 TeX Live 页面](https://ctan.org/pkg/texlive)。

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
```

报告沿用模板的默认审稿模式，PDF 会显示匿名作者。作者信息保存在 `report.tex` 中。如果课程要求在 PDF 中显示署名，可启用模板自带的 `\iclrfinalcopy`。

报告从根目录的 `figures/` 读取图表；`runs/smoke/figures/` 用于检查流水线，不会自动替换正式结果。正式实验完成后使用后文命令生成 `figures/`。

## 复现实验

先训练共享分类器，再由各组员运行对应命令。分开运行时，将 `classifier.pt` 和 `classifier.json` 复制到各自的 `runs/full/`，最后合并各组员的结果子目录。请在相同型号的 GPU 上收集正式耗时。

```bash
# Julian：共享评测特征提取器
python project.py run classifier --device cuda --download --out runs/full

# 组员 2：CNN-CD 主结果和调参
python project.py run sweep --device cuda --download --out runs/full
python project.py run headline --models cnn_cd --device cuda --download --out runs/full

# 组员 3：两个 RBM 和二维诊断
python project.py run headline --models rbm_cd1 rbm_cd5 --device cuda --download --out runs/full
python project.py run toy --device cpu --out runs/full

# 组员 4：EqM/EqM-E 主结果和消融
python project.py run headline --models eqm eqme --device cuda --download --out runs/full
python project.py run ablations --digits 3 8 --device cuda --download --out runs/full

# Julian：合并产物后生成正式图表，再按上文「编译报告」编译
python project.py figures --runs runs/full --out figures
```

也可以运行 `python project.py run all --device cuda --download --out runs/full` 串行执行全部阶段。使用 `--seeds 11` 等参数可以拆分主实验。训练在每轮保存 `latest.pt`，并保留每十轮和最后一轮的独立 checkpoint。相同配置重新运行会从上一轮继续。单独训练可用 `python project.py train --help`。

## 实验口径

- **主对比**采用种子 11、22、33 和第 40 epoch，FID 用 2,000 张生成图和固定的 5,000 张 MNIST 测试图。生成图统一裁剪后提取特征。FID 使用自训练的 MNIST 特征，数值用于项目内比较。
- **采样预算**中，Gibbs 的一轮包含两个条件计算，计两次 NFE。Langevin 和单场 EqM 每步各一次网络前向。显式能量还要计算输入梯度，因此另报实际耗时。采样图同时展示各方法原生初始化和统一均匀初始化的 FID 曲线。
- **CNN-CD 筛选**使用种子 41，前 10 轮做初筛，前两组续至 40 轮。FID 用 500 张生成图对 5,000 张 MNIST 留出图，并另看图片。代码标记非有限结果，以及分类器只为至多两个数字各分配至少 1% 样本的配置。
- **OOD**包含 MNIST/FashionMNIST 和 MNIST/KMNIST，每边 5,000 张图。implicit EqM 用场范数，其余三类用标量能量或自由能。
- `runs/full/` 保存 checkpoint、JSON、初步样本和耗时。生成图、LaTeX 表、报告 PDF 和数据均为本地构建产物。提交前确认 README 中的状态、正式结果和报告正文一致。
