import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import cg
import time

print("--- XANES計算用 RSCG法ベーステスト ---")

# 1. 巨大行列の代わりに、1万×1万のダミー行列(A)を作る
N = 10000
A = eye(N).tocsr() * 2.0  # メモリを節約する「疎行列」形式
print(f"{N} x {N} の疎行列を作成しました。")

# 2. 右辺ベクトル(b)を作成
b = np.ones(N)

# 3. CG法（共役勾配法）で方程式 Ax = b を解く時間を計測
start_time = time.time()
x, info = cg(A, b)
end_time = time.time()

# 4. 結果の表示
if info == 0:
    print("計算成功！")
    print(f"計算時間: {end_time - start_time:.4f} 秒")
    print("解の最初の3つ:", x[:3])