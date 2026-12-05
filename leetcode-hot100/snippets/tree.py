# @@ 94
class Solution:
    def inorderTraversal(self, root: Optional[TreeNode]) -> List[int]:
        res, stack, cur = [], [], root
        while cur or stack:
            while cur:                         # 一路向左压栈
                stack.append(cur)
                cur = cur.left
            cur = stack.pop()
            res.append(cur.val)                # 左子树处理完，访问根
            cur = cur.right                    # 再转向右子树
        return res

# @@ 104
class Solution:
    def maxDepth(self, root: Optional[TreeNode]) -> int:
        if not root:
            return 0
        return 1 + max(self.maxDepth(root.left), self.maxDepth(root.right))

# @@ 226
class Solution:
    def invertTree(self, root: Optional[TreeNode]) -> Optional[TreeNode]:
        if root:
            root.left, root.right = self.invertTree(root.right), self.invertTree(root.left)
        return root

# @@ 101
class Solution:
    def isSymmetric(self, root: Optional[TreeNode]) -> bool:
        def mirror(a, b):                      # a、b 两棵树是否互为镜像
            if not a or not b:
                return a is b                  # 都为空才对称
            return a.val == b.val and mirror(a.left, b.right) and mirror(a.right, b.left)

        return mirror(root.left, root.right)

# @@ 543
class Solution:
    def diameterOfBinaryTree(self, root: Optional[TreeNode]) -> int:
        self.best = 0

        def depth(node):                       # 返回从 node 往下最长链的节点数
            if not node:
                return 0
            l, r = depth(node.left), depth(node.right)
            self.best = max(self.best, l + r)  # 经过 node 的最长路径的边数
            return 1 + max(l, r)

        depth(root)
        return self.best

# @@ 102
from collections import deque


class Solution:
    def levelOrder(self, root: Optional[TreeNode]) -> List[List[int]]:
        if not root:
            return []
        res, q = [], deque([root])
        while q:
            level = []
            for _ in range(len(q)):            # 此刻队列长度就是这一层的节点数
                node = q.popleft()
                level.append(node.val)
                if node.left:
                    q.append(node.left)
                if node.right:
                    q.append(node.right)
            res.append(level)
        return res

# @@ 108
class Solution:
    def sortedArrayToBST(self, nums: List[int]) -> Optional[TreeNode]:
        def build(lo, hi):                     # 用 nums[lo..hi] 建树
            if lo > hi:
                return None
            mid = (lo + hi) // 2               # 中点当根，左右子树节点数最多差 1
            return TreeNode(nums[mid], build(lo, mid - 1), build(mid + 1, hi))

        return build(0, len(nums) - 1)

# @@ 98
class Solution:
    def isValidBST(self, root: Optional[TreeNode]) -> bool:
        def ok(node, lo, hi):                  # node 的值必须落在开区间 (lo, hi)
            if not node:
                return True
            if not lo < node.val < hi:
                return False
            return ok(node.left, lo, node.val) and ok(node.right, node.val, hi)

        return ok(root, float("-inf"), float("inf"))

# @@ 230
class Solution:
    def kthSmallest(self, root: Optional[TreeNode], k: int) -> int:
        stack, cur = [], root
        while cur or stack:                    # BST 的中序遍历是升序，第 k 个出栈的就是答案
            while cur:
                stack.append(cur)
                cur = cur.left
            cur = stack.pop()
            k -= 1
            if k == 0:
                return cur.val
            cur = cur.right

# @@ 199
class Solution:
    def rightSideView(self, root: Optional[TreeNode]) -> List[int]:
        res = []

        def dfs(node, depth):                  # 先右后左：每层第一个到达的就是最右边的
            if not node:
                return
            if depth == len(res):
                res.append(node.val)
            dfs(node.right, depth + 1)
            dfs(node.left, depth + 1)

        dfs(root, 0)
        return res

# @@ 114
class Solution:
    def flatten(self, root: Optional[TreeNode]) -> None:
        cur = root
        while cur:
            if cur.left:
                pre = cur.left                 # 找左子树的最右节点
                while pre.right:
                    pre = pre.right
                pre.right = cur.right          # 把右子树接到它后面
                cur.right, cur.left = cur.left, None   # 左子树整体挪到右边
            cur = cur.right

# @@ 105
class Solution:
    def buildTree(self, preorder: List[int], inorder: List[int]) -> Optional[TreeNode]:
        pos = {v: i for i, v in enumerate(inorder)}    # 值 -> 中序下标，O(1) 找到根
        self.p = 0                                     # 前序数组中下一个根的位置

        def build(lo, hi):                             # 用 inorder[lo..hi] 建子树
            if lo > hi:
                return None
            root = TreeNode(preorder[self.p])
            self.p += 1
            mid = pos[root.val]
            root.left = build(lo, mid - 1)             # 必须先建左子树，和前序顺序一致
            root.right = build(mid + 1, hi)
            return root

        return build(0, len(inorder) - 1)

# @@ 437
from collections import defaultdict


class Solution:
    def pathSum(self, root: Optional[TreeNode], targetSum: int) -> int:
        cnt = defaultdict(int)                 # 根到当前路径上，各前缀和出现的次数
        cnt[0] = 1

        def dfs(node, pre):
            if not node:
                return 0
            pre += node.val
            res = cnt[pre - targetSum]         # 560 题的前缀和，搬到树上
            cnt[pre] += 1
            res += dfs(node.left, pre) + dfs(node.right, pre)
            cnt[pre] -= 1                      # 回溯：离开节点时撤销
            return res

        return dfs(root, 0)

# @@ 236
class Solution:
    def lowestCommonAncestor(self, root: "TreeNode", p: "TreeNode", q: "TreeNode") -> "TreeNode":
        if not root or root is p or root is q:
            return root
        left = self.lowestCommonAncestor(root.left, p, q)
        right = self.lowestCommonAncestor(root.right, p, q)
        if left and right:                     # p、q 分在两侧，root 就是最近公共祖先
            return root
        return left or right                   # 都在同一侧，答案从那一侧传上来

# @@ 124
class Solution:
    def maxPathSum(self, root: Optional[TreeNode]) -> int:
        self.best = float("-inf")

        def gain(node):                        # 从 node 往下走的最大单边路径和
            if not node:
                return 0
            l = max(gain(node.left), 0)        # 负贡献直接不要
            r = max(gain(node.right), 0)
            self.best = max(self.best, node.val + l + r)   # 以 node 为最高点的路径
            return node.val + max(l, r)        # 往上只能带一边

        gain(root)
        return self.best
