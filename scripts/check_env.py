"""環境確認スクリプト：Pythonと主要ライブラリの版、HDBSCAN・UMAPの動作を確認する。"""
import importlib
import sys

EXPECTED_PYTHON = "3.14.8"
EXPECTED_PINNED = {
    "torch": "2.9.0",
    "torchvision": "0.24.0",
    "numba": "0.63.1",
    "llvmlite": "0.46.0",
    "umap": "0.6.0",
    "pynndescent": "0.8.0",
}
OTHER_MODULES = ["numpy", "pandas", "openpyxl", "pyarrow", "scipy", "sklearn",
                 "matplotlib", "seaborn", "tqdm", "PIL", "ipykernel"]
# 無くても動くもの（hdbscan は scikit-learn の HDBSCAN で代わりになる）
OPTIONAL_MODULES = ["hdbscan"]


def main() -> int:
    problems = []
    python_version = sys.version.split()[0]
    print(f"Python {python_version}  ({sys.executable})")
    if python_version != EXPECTED_PYTHON:
        problems.append(f"Python が {EXPECTED_PYTHON} ではありません")

    for name, expected in EXPECTED_PINNED.items():
        version = importlib.import_module(name).__version__.split("+")[0]
        mark = "OK" if version == expected else "NG"
        print(f"[{mark}] {name} {version} (期待値 {expected})")
        if mark == "NG":
            problems.append(f"{name} の版が違います")

    for name in OTHER_MODULES:
        try:
            module = importlib.import_module(name)
            print(f"[OK] {name} {getattr(module, '__version__', '?')}")
        except Exception as error:  # 読み込めない理由をそのまま表示する
            problems.append(f"{name} を読み込めません: {error}")

    for name in OPTIONAL_MODULES:
        try:
            importlib.import_module(name)
            print(f"[OK] {name}（任意）")
        except Exception:
            print(f"[--] {name} はありません（任意。scikit-learn の HDBSCAN を使うので問題なし）")

    # 小さなデータで UMAP（numbaのコンパイルを含む）と HDBSCAN を実際に動かす
    import numpy as np
    import umap
    from sklearn.cluster import HDBSCAN
    points = np.random.default_rng(0).normal(size=(200, 16)).astype("float32")
    embedding = umap.UMAP(n_neighbors=10, random_state=0).fit_transform(points)
    labels = HDBSCAN(min_cluster_size=10).fit_predict(embedding)
    print(f"[OK] UMAP {embedding.shape} / sklearn HDBSCAN クラスタ数 {labels.max() + 1}")

    import torch
    print(f"torch デバイス: CUDA={torch.cuda.is_available()} "
          f"MPS={getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()}")

    if problems:
        print("\n問題:\n- " + "\n- ".join(problems))
        return 1
    print("\nすべて確認できました")
    return 0


if __name__ == "__main__":
    sys.exit(main())
