"""
download_model.py

python src/download_model.py --model-id Qwen/Qwen2.5-1.5B --output-dir ./models/Qwen2.5-1.5B
"""

import os
import argparse
import logging
from pathlib import Path
from typing import Optional

try:
    from huggingface_hub import snapshot_download, hf_hub_download
except ImportError:
    raise ImportError("Please install huggingface_hub: pip install huggingface_hub")

from utils import setup_logging, ensure_dir_exists, format_bytes


def download_model(
    model_id: str,
    output_dir: str,
    cache_dir: Optional[str] = None,
    resume_download: bool = True,
    max_workers: int = 4,
    token: Optional[str] = None,
) -> bool:
    """
    download model from Hugging Face
    
    Args:
        model_id: ID (Qwen/Qwen2.5-1.5B)
        output_dir
        cache_dir
        resume_download
        max_workers
        token: Hugging Face API Token
    
    Returns:
        bool: if download successful
    """
    logger = logging.getLogger(__name__)
    
    logger.info(f"start downloading model: {model_id}")
    logger.info(f"output directory: {output_dir}")
    
    ensure_dir_exists(output_dir)
    
    try:
        # download model using snapshot_download
        # Transformers
        local_dir = snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            resume_download=resume_download,
            max_workers=max_workers,
            token=token,
            local_dir=output_dir,
            local_dir_use_symlinks=False, 
        )
        
        logger.info(f"complete: {local_dir}")
        

        required_files = ["config.json"]
        for filename in required_files:
            filepath = os.path.join(local_dir, filename)
            if not os.path.isfile(filepath):
                logger.error(f"needed file not found: {filename}")
                return False
        
        logger.info("successfully downloaded model files:")
        return True
        
    except Exception as e:
        logger.error(f"download failed: {e}")
        return False


def download_with_cli(
    model_id: str,
    output_dir: str,
) -> bool:
    """
    HF CLI
    
    pip install huggingface-hub
    
    command:
        huggingface-cli download Qwen/Qwen2.5-1.5B --local-dir ./models/Qwen2.5-1.5B
    
    Args:
        model_id: ID
        output_dir: output directory
    
    Returns:
        bool: if download successful
    """
    logger = logging.getLogger(__name__)
    
    import subprocess
    
    logger.info(f"using HF CLI to download: {model_id}")
    
    try:
        cmd = [
            "huggingface-cli",
            "download",
            model_id,
            "--local-dir",
            output_dir,
        ]
        
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(result.stdout)
        return True
        
    except FileNotFoundError:
        logger.error("huggingface-cli not found, please install first: pip install huggingface-hub")
        return False
    except subprocess.CalledProcessError as e:
        logger.error(f"CLI download failed: {e.stderr}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download model from Hugging Face to local directory"
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2.5-1.5B",
        help="ID (default: Qwen/Qwen2.5-1.5B)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./models/Qwen2.5-1.5B",
        help="output directory (default: ./models/Qwen2.5-1.5B)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="cache directory (optional)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="maximum number of concurrent downloads (default: 4)",
    )
    parser.add_argument(
        "--use-cli",
        action="store_true",
        help="use huggingface-cli to download (instead of snapshot_download API)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face API Token (optional, needed for private models or to avoid rate limits)",
    )
    
    args = parser.parse_args()
    

    logger = setup_logging("INFO")
    
    if args.use_cli:
        success = download_with_cli(args.model_id, args.output_dir)
    else:
        success = download_model(
            model_id=args.model_id,
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            max_workers=args.max_workers,
            token=args.token,
        )
    
    if success:
        logger.info("✓ Model download completed")
        exit(0)
    else:
        logger.error("✗ Model download failed")
        exit(1)


if __name__ == "__main__":
    main()
