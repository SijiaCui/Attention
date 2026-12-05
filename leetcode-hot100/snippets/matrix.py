# @@ 73
class Solution:
    def setZeroes(self, matrix: List[List[int]]) -> None:
        m, n = len(matrix), len(matrix[0])
        row0 = any(matrix[0][j] == 0 for j in range(n))   # 第一行、第一列本身是否有 0
        col0 = any(matrix[i][0] == 0 for i in range(m))
        for i in range(1, m):                  # 用第一行、第一列当标记数组
            for j in range(1, n):
                if matrix[i][j] == 0:
                    matrix[i][0] = matrix[0][j] = 0
        for i in range(1, m):
            for j in range(1, n):
                if matrix[i][0] == 0 or matrix[0][j] == 0:
                    matrix[i][j] = 0
        if row0:                               # 最后再处理第一行、第一列
            for j in range(n):
                matrix[0][j] = 0
        if col0:
            for i in range(m):
                matrix[i][0] = 0

# @@ 54
class Solution:
    def spiralOrder(self, matrix: List[List[int]]) -> List[int]:
        top, bottom, left, right = 0, len(matrix) - 1, 0, len(matrix[0]) - 1
        res = []
        while top <= bottom and left <= right:
            for j in range(left, right + 1):               # 上边：左 → 右
                res.append(matrix[top][j])
            for i in range(top + 1, bottom + 1):           # 右边：上 → 下
                res.append(matrix[i][right])
            if top < bottom and left < right:              # 只剩一行或一列时不再往回走
                for j in range(right - 1, left - 1, -1):   # 下边：右 → 左
                    res.append(matrix[bottom][j])
                for i in range(bottom - 1, top, -1):       # 左边：下 → 上
                    res.append(matrix[i][left])
            top, bottom, left, right = top + 1, bottom - 1, left + 1, right - 1
        return res

# @@ 48
class Solution:
    def rotate(self, matrix: List[List[int]]) -> None:
        n = len(matrix)
        for i in range(n):                     # 先沿主对角线转置
            for j in range(i + 1, n):
                matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]
        for row in matrix:                     # 再把每一行左右翻转 = 顺时针旋转 90°
            row.reverse()

# @@ 240
class Solution:
    def searchMatrix(self, matrix: List[List[int]], target: int) -> bool:
        i, j = 0, len(matrix[0]) - 1           # 从右上角出发
        while i < len(matrix) and j >= 0:
            if matrix[i][j] == target:
                return True
            if matrix[i][j] > target:
                j -= 1                         # 这一列往下都更大，整列排除
            else:
                i += 1                         # 这一行往左都更小，整行排除
        return False
