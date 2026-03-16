#!/usr/bin/env python3
"""
极简版 - 只下载 Salman2020Do_R18 权重文件
"""

from robustbench import load_model

if __name__ == "__main__":
    print("正在下载 Salman2020Do_R18...")

    try:
        # 直接下载模型
        model = load_model(
            model_name="Salman2020Do_R18",
            dataset="imagenet",
            threat_model="Linf"
        )
        print("✅ 下载完成！")

    except Exception as e:
        print(f"❌ 下载失败: {e}")