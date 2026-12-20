# RunPod 多卡自适应（H200 / B300 / A100 / 5090 / 4090）MiniMax-H3 双盘部署手册

本手册基于你选定的 **「全局卷（存 136GB+ 模型与角色归档）+ 50GB 网络卷（跑高频工作区与断点）」** 架构，并支持 **开机自动识别显卡显存**（H200/B300/A100 跑满血 BF16，5090/L40S 自动切剪枝 FP8，4090 自动切剪枝 W6A8）。

---

## 第一步：创建并推送 Docker 镜像（两种方式，任选其一）

> 检测到你当前 Windows 电脑未安装 Docker Desktop。对国内网络来说，**方式 A（GitHub Actions 云端构建）最省事且零上传带宽瓶颈**；如果你愿意装 Docker Desktop，也可走**方式 B（本地构建 + 阿里云 ACR）**。

### 方式 A：GitHub Actions 云端自动构建（无需本地装 Docker，国内最省心）
项目已内置自动构建工作流：`.github/workflows/build_runpod_h200_image.yml`（`.dockerignore` 已自动排除本地 33GB 模型、虚拟环境和视频）。
1. 在 GitHub 建一个仓库（公开或私有均可），把本项目代码（排除 `models/`、`envs/`、`cache/`、`projects/`）推送上去；
2. 打开 GitHub 仓库 → **Actions** → 选择 **Build and Push RunPod Multi-GPU MiniMax-H3 Docker Image** → 点 **Run workflow**；
3. 等待约 6–8 分钟构建完成，镜像会自动推送到：`ghcr.io/<你的GitHub用户名>/noveltovideo-h200:latest`；
4. 若为公开镜像，RunPod 直接填镜像地址即可拉取；若为私有镜像，在 GitHub 生成带 `read:packages` 权限的 PAT Token，填进 RunPod 的 **Container Registry Credentials** 即可。

### 方式 B：本地安装 Docker Desktop 构建并推送
1. 在 Windows 安装并启动 [Docker Desktop](https://www.docker.com/products/docker-desktop/)（启用 WSL2 后端）；
2. 在项目根目录 `F:\Agent项目\ComfyUI` 打开 PowerShell：
   - **推荐推阿里云容器镜像服务 ACR（个人版免费，国内推送满速，设为公开后 RunPod 全球机房均可直拉）**：
     ```powershell
     docker login --username=<你的阿里云账号> registry.cn-hongkong.aliyuncs.com
     docker build -f deploy/runpod_h200/Dockerfile -t registry.cn-hongkong.aliyuncs.com/<命名空间>/noveltovideo-h200:latest .
     docker push registry.cn-hongkong.aliyuncs.com/<命名空间>/noveltovideo-h200:latest
     ```
   - **或推 Docker Hub**：
     ```powershell
     docker login
     docker build -f deploy/runpod_h200/Dockerfile -t <你的DockerHub用户名>/noveltovideo-h200:latest .
     docker push <你的DockerHub用户名>/noveltovideo-h200:latest
     ```

---

## 第二步：在 RunPod 建好「全局卷 + 50GB 网络卷」与 Template

### 1. 创建两块持久化卷（只建一次，永久复用）
1. **Global Volume（全局卷）**：
   - RunPod 左侧 **Storage → Global Volumes → New Global Volume**（命名如 `ntv-global-models`）；
   - 用来放 **MiniMax-H3 满血权重、RealVisXL、TTS、CodeFormer、角色 LoRA 库与成片归档**（前 100GB 免费，弹性扩容，全球任意机房随租随挂）。
2. **50GB Network Volume（小容量网络卷）**：
   - RunPod 左侧 **Storage → Network Volumes → New Network Volume**（大小填 **`50 GB`**，约 \$3.5/月）；
   - 选一个 **H200 + A100 + 5090 库存都充足的主力机房**；用来跑高频小文件读写、逐镜拆帧、LoRA 训练与 `pipeline_state.json` 断点。

### 2. 创建 RunPod Template（只建一次，以后换任意卡都复用它）
进入 **Templates → New Template**：
- **Container Image**：填第一步得到的镜像地址（如 `ghcr.io/<你的用户名>/noveltovideo-h200:latest`）
- **Container Disk**：`40 GB`
- **Volume Mount Path**：`/workspace`
- **Expose HTTP Ports**：`17860, 8888, 18188`
- **Expose TCP Ports**：`22`
- **Environment Variables**：
  - `DEEPSEEK_API_KEY` = `你的 DeepSeek Key`（启动后也会自动支持 `/workspace-global/.env_ntv` 持久化）
  - `JUPYTER_PASSWORD` = `自设密码`
  - *(注：`NTV_H3_TIER`、`NTV_VIDEO_ENGINE`、`NTV_COMFY_VRAM_MODE` **无需手填**，开机脚本会自动读取 `nvidia-smi` 按显存匹配最优档位！)*

---

## 第三步：部署 Pod、拉模型、传角色资产

### 1. 租卡并挂双盘启动
- 在 RunPod **Pods → Deploy** 选 **H200 (141GB)**（选 50GB 网络卷所在的机房）；
- 选中你刚建的 **Template**；
- 在存储栏**同时挂载**你的 **50GB Network Volume**（挂到 `/workspace`）与 **Global Volume**（RunPod 自动挂到 `/workspace-global`）；
- 点 **Deploy**，约 30 秒后镜像自动完成代码同步与显卡识别。

> **日后如果想跨机房换别的卡（比如去另一个机房租 5090 / A100）**：只需**只挂 Global Volume**，在 Template 里加一个环境变量 `NTV_GLOBAL_ONLY=1` 即可——镜像会自动把高频临时计算放到新 Pod 的高速容器盘，模型与角色依然直读 Global Volume！

### 2. 首次拉取模型到全局卷（只需跑一次，永久共享给所有显卡）
打开 RunPod Terminal（或 Jupyter `:8888` 终端）：
```bash
tmux new -s dl
# 自动按当前显卡拉取（H200 拉满血 BF16 ~117GB + 辅助模型 ~18GB 到 /workspace-global/models/）
/opt/venv_comfyui/bin/python /workspace/ntv_project/deploy/runpod_h200/download_h200_models.py --groups auto
```
*(若以后想同时在 5090/4090 上免下载切换，可顺手追加 `--groups gpu_32g` 多存一份 19.5GB 剪枝 FP8 + 14.6GB NVFP4 文本编码器在全局卷里。)*

### 3. 从国内上传本地轻量角色资产（< 200 MB）
1. 在本地 Windows 打包个人资产：
   ```powershell
   & "F:\Agent项目\ComfyUI\deploy\runpod_h200\pack_local_assets.ps1"
   ```
2. 通过 **Cloudflare R2 / 阿里云 OSS + `rclone`**、**`runpodctl send`**、**`rsync` SSH** 或 **JupyterLab `:8888` 网页拖拽**，把 `ntv_personal_assets.tar.gz` 传到 `/workspace-global/`；
3. 在 RunPod 终端解压到全局卷并同步到工作区：
   ```bash
   tar -xzf /workspace-global/ntv_personal_assets.tar.gz -C /workspace-global/
   rsync -av /workspace-global/assets/characters/ /workspace/ntv_project/assets/characters/
   rsync -av /workspace-global/models/loras/characters/ /workspace/ntv_project/models/loras/characters/
   ```

---

## 第四步：日常使用与退租前归档

1. **打开 Web UI**：在 RunPod 控制台点 **Connect → HTTP Service [Port 17860]**，即可看到已自动切好 **MiniMax-H3 满血 BF16（`1344×768`）** 的中文工作台；
2. **退租 H200 前一键归档到全局卷**（可选，把新成片和新练的角色 LoRA 同步到全局卷，确保跨机房也能随时拿到）：
   ```bash
   /workspace/ntv_project/deploy/runpod_h200/sync_to_global.sh
   ```
3. **直接 Terminate Pod 停止 GPU 计费**：所有大模型与归档都在全局卷，当前项目与断点都在 50GB 网络卷，下次随时开任意新卡都能无缝接续。
