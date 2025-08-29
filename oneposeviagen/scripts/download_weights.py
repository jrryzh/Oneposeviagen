# from huggingface_hub import snapshot_download
# import urllib.request
# import os

# def download_model_from_hf(repo_id, out_dir):
#     print(f"✅ Download {repo_id} to {out_dir}")
#     snapshot_download(
#         repo_id=repo_id,
#         repo_type="model",
#         local_dir=out_dir,
#         local_dir_use_symlinks=False,
#         endpoint="https://hf-mirror.com/"
#     )

# def download_file_from_google(url, filename):
#     """Download a file from a given URL and save it as filename."""
#     print(f"Downloading {filename}...")
#     try:
#         urllib.request.urlretrieve(url, filename)
#         print(f"Saved to {filename}")
#     except Exception as e:
#         raise RuntimeError(f"Failed to download checkpoint from {url}") from e
    
# # 模型仓库ID
# repo_id_OnePoseViaGen = "ZhengGeng/OnePoseViaGen"

# # output_dir
# hf_model_dict = {
#     repo_id_OnePoseViaGen : "checkpoints/OnePoseViaGen"
# }

# for key,value in hf_model_dict.items():
#     download_model_from_hf(key, value)

import os
import time
from typing import List, Optional
from huggingface_hub import snapshot_download, hf_hub_download
from requests.exceptions import ChunkedEncodingError, ReadTimeout, ConnectionError as ReqConnectionError
from urllib3.exceptions import ProtocolError
from http.client import IncompleteRead

# ——可选：开启 Rust 加速下载器（强烈推荐）——
# 如果你的环境没装 hf_transfer，不会报错，忽略即可
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

def robust_snapshot_download(
    repo_id: str,
    out_dir: str,
    repo_type: str = "model",
    allow_patterns: Optional[List[str]] = None,
    max_workers: int = 2,
    attempts: int = 6,
    endpoints: Optional[List[str]] = None,
    token: Optional[str] = None,
):
    """
    稳健下载：
    - 断点续传
    - 并发限流
    - 指定文件白名单（建议只拉 *.safetensors 等必需文件）
    - 多端点（镜像 -> 官方）自动切换
    - 指数回退重试
    """
    if endpoints is None:
        # 镜像优先，失败再回退官方；你可按需要调整顺序或只留一个
        endpoints = ["https://hf-mirror.com", "https://huggingface.co"]

    os.makedirs(out_dir, exist_ok=True)
    print(f"✅ Download {repo_id} → {out_dir}")

    last_err = None
    for endpoint in endpoints:
        print(f"→ Try endpoint: {endpoint}")
        for i in range(attempts):
            backoff = min(60, 5 * (i + 1))  # 5,10,15,... capped at 60s
            try:
                snapshot_download(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    local_dir=out_dir,
                    local_dir_use_symlinks=False,   # 避免网络盘symlink问题
                    resume_download=True,           # 断点续传
                    allow_patterns=allow_patterns,  # 仅拉必要文件；需要全量可传None
                    max_workers=max_workers,        # 代理/弱网时 1-3 更稳
                    endpoint=endpoint,
                    token=token,                    # 或者依赖环境变量 HF_TOKEN
                )
                print(f"✅ Done: {repo_id} @ {endpoint}")
                return
            except (ChunkedEncodingError, ProtocolError, IncompleteRead, ReadTimeout, ReqConnectionError, OSError) as e:
                last_err = e
                print(f"[WARN] {type(e).__name__} on attempt {i+1}/{attempts} @ {endpoint}. Retry in {backoff}s … {e}")
                time.sleep(backoff)
            except Exception as e:
                last_err = e
                # 某些错误（权限/私有库等）没必要多试，直接跳到下个端点
                print(f"[WARN] Non-retryable? {type(e).__name__}: {e}")
                break
        print(f"[INFO] Switch endpoint, previous failed @ {endpoint}")

    raise RuntimeError(f"Download failed for {repo_id}. Last error: {last_err}")

def download_file_from_google(url: str, filename: str):
    """
    兜底的小文件直链下载。
    对于大文件/易断流，不建议用 urllib，推荐 rclone/aria2c 或 gdown(仅Google Drive真实ID)。
    """
    import urllib.request
    print(f"Downloading {filename}…")
    try:
        os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
        urllib.request.urlretrieve(url, filename)
        print(f"Saved to {filename}")
    except Exception as e:
        raise RuntimeError(f"Failed to download checkpoint from {url}") from e

if __name__ == "__main__":
    # ——按需：只拉必须文件，网络不稳时更容易成功——
    # 需要全量就设为 None
    allow = ["*.safetensors", "*.json", "*.bin", "*.pt"]

    # 可从环境读取私有仓库token（如果需要）
    hf_token = os.environ.get("HF_TOKEN", None)

    # 你的模型仓库与输出目录
    repo_id_OnePoseViaGen = "ZhengGeng/OnePoseViaGen"
    hf_model_dict = {
        repo_id_OnePoseViaGen: "checkpoints/OnePoseViaGen"
    }

    for repo_id, out_dir in hf_model_dict.items():
        robust_snapshot_download(
            repo_id=repo_id,
            out_dir=out_dir,
            repo_type="model",
            allow_patterns=allow,     # 全量下载改为 None
            max_workers=2,            # 代理环境建议 1~2
            attempts=6,               # 自动重试次数
            endpoints=[
                "https://hf-mirror.com",   # 镜像
                "https://huggingface.co",  # 官方
            ],
            token=hf_token,
        )
