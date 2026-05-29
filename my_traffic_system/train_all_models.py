"""
批量训练所有交通预测模型的脚本。

按顺序训练 AGCRN、DCRNN、STGCN、GWNet 四个模型，
并将训练好的权重导出到 my_traffic_system/weights/ 目录。

用法:
    python -m my_traffic_system.train_all_models [--max_epoch N] [--gpu true/false]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_traffic_system.train_flow_model import (
    apply_numpy_compat_patches,
    install_ray_stub_if_needed,
    build_parser,
    run_training,
)

# 模型配置：(模型名, 权重导出文件名)
MODEL_CONFIGS = [
    ("AGCRN", "agcrn_pemsd4_latest.m"),
    ("DCRNN", "dcrnn_pemsd4_latest.m"),
    ("STGCN", "stgcn_pemsd4_latest.m"),
    ("GWNet", "gwnet_pemsd4_latest.m"),
]

WEIGHTS_DIR = PROJECT_ROOT / "my_traffic_system" / "weights"


def main() -> None:
    apply_numpy_compat_patches()
    install_ray_stub_if_needed()

    base_parser = build_parser()
    # 添加批量训练专用参数
    base_parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="要训练的模型列表，默认训练全部四个模型。例如: --models AGCRN DCRNN",
    )
    args = base_parser.parse_args()

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # 确定要训练的模型列表
    if args.models:
        targets = [
            (name, fname) for name, fname in MODEL_CONFIGS
            if name.upper() in {m.upper() for m in args.models}
        ]
    else:
        targets = MODEL_CONFIGS

    print(f"=" * 60)
    print(f"批量训练 {len(targets)} 个模型")
    print(f"数据集: PEMSD4 | 最大轮次: {args.max_epoch}")
    print(f"GPU: {args.gpu} | 权重目录: {WEIGHTS_DIR}")
    print(f"=" * 60)

    results = {}
    total_start = time.time()

    for model_name, weight_filename in targets:
        weights_path = WEIGHTS_DIR / weight_filename
        print(f"\n{'─' * 60}")
        print(f"开始训练: {model_name}")
        print(f"权重导出: {weights_path}")
        print(f"{'─' * 60}")

        # 构建该模型的参数
        model_args = base_parser.parse_args([
            "--model", model_name,
            "--dataset", "PEMSD4",
            "--export_weights_path", str(weights_path),
            "--max_epoch", str(args.max_epoch),
            "--batch_size", str(args.batch_size),
            "--learning_rate", str(args.learning_rate) if args.learning_rate else "0.003",
            "--gpu", str(args.gpu).lower(),
            "--gpu_id", str(args.gpu_id),
            "--input_window", str(args.input_window),
            "--output_window", str(args.output_window),
        ])

        model_start = time.time()
        try:
            result = run_training(model_args)
            elapsed = time.time() - model_start
            results[model_name] = {
                "status": "success",
                "elapsed_seconds": round(elapsed, 1),
                "weights_path": str(weights_path),
                "test_result": str(result.get("test_result", ""))[:200],
            }
            print(f"\n{model_name} 训练完成 (耗时 {elapsed:.1f}s)")
        except Exception as e:
            elapsed = time.time() - model_start
            results[model_name] = {
                "status": "failed",
                "error": str(e)[:200],
                "elapsed_seconds": round(elapsed, 1),
            }
            print(f"\n{model_name} 训练失败: {e}")

    total_elapsed = time.time() - total_start

    print(f"\n{'=' * 60}")
    print(f"批量训练完成 (总耗时 {total_elapsed:.1f}s)")
    print(f"{'=' * 60}")

    # 汇总报告
    for model_name, result in results.items():
        status = result["status"]
        elapsed = result["elapsed_seconds"]
        if status == "success":
            print(f"  [OK] {model_name}: {elapsed}s -> {result['weights_path']}")
        else:
            print(f"  [FAIL] {model_name}: {elapsed}s - {result.get('error', 'unknown')}")

    # 保存训练报告
    report_path = WEIGHTS_DIR / "training_report.json"
    report_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n训练报告已保存: {report_path}")


if __name__ == "__main__":
    main()
