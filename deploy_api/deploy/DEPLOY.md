# 部署步骤（4090）

> 代码目录 `deploy_api/`，推理环境 `python=/root/miniconda3/envs/uly/bin/python`。
>
> **权重位置**（当前未解包 tar，直接指向真实源路径）：
> - base：`/root/models/sam3/sam3.pt`
> - λ 混合：`/root/runs/sam3ft-muntrungca_lora_r6/final/current_r6_ep14/model_only_r6_ep14.pth`
>
> 也可解包 `/root/weights_bundle/sam3ft_weights_r6_ep14.tar` 后用 `--base/--model-only` 指向 `/root/weights_bundle/`。

## 1. 上传代码

```bash
# 本地
scp -r deploy_api 4090:/root/weights_bundle/
```

## 2. 安装 HTTP 依赖（一次性）

```bash
ssh 4090 '/root/miniconda3/envs/uly/bin/pip install fastapi "uvicorn[standard]" python-multipart'
```

## 3. 配置密钥

```bash
ssh 4090 'cat > /root/weights_bundle/deploy_api/.env <<EOF
DEPLOY_API_KEY=<换成真实密钥>
EOF
chmod 600 /root/weights_bundle/deploy_api/.env'
```

`.env` 已 `.gitignore` 忽略，绝不提交真实密钥。

## 4. 冒烟（先手动跑，验证模型能加载）

```bash
ssh -t 4090 'cd /root/weights_bundle && DEPLOY_API_KEY=smoke /root/miniconda3/envs/uly/bin/python -m deploy_api.serve --host 127.0.0.1 --port 8000'
```

另开终端：

```bash
ssh 4090 'curl -s http://127.0.0.1:8000/healthz'
ssh 4090 'curl -s -H "X-API-Key: smoke" -F "prompt=blackheads" -F "file=@/path/to/skin.jpg" http://127.0.0.1:8000/segment'
ssh 4090 'curl -s -H "X-API-Key: smoke" -F "prompt=acne" -F "file=@/path/to/skin.jpg" http://127.0.0.1:8000/segment'   # λ=0.1 分支
```

## 5. systemd 常驻

```bash
ssh 4090 'cp /root/weights_bundle/deploy_api/deploy/sam3ft-segment.service /etc/systemd/system/ &&
systemctl daemon-reload &&
systemctl enable --now sam3ft-segment &&
systemctl status sam3ft-segment'
```

## 6. nginx 反代（如需公网，终结 HTTPS + 保留 X-API-Key）

```nginx
location /segment/ {
    proxy_pass http://127.0.0.1:8000;
    proxy_set_header X-API-Key $http_x_api_key;
    proxy_read_timeout 120s;
}
```
