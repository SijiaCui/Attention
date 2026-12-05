# @@ 912
import random


class Solution:
    def sortArray(self, nums: List[int]) -> List[int]:
        self.quick_sort(nums, 0, len(nums) - 1)
        return nums

    # 快速排序：随机主元 + 三路划分，有序数组、大量重复元素都不会退化
    def quick_sort(self, a, lo, hi):
        if lo >= hi:
            return
        pivot = a[random.randint(lo, hi)]
        lt, i, gt = lo, lo, hi                 # [lo,lt) < pivot，[lt,i) == pivot，(gt,hi] > pivot
        while i <= gt:
            if a[i] < pivot:
                a[lt], a[i] = a[i], a[lt]
                lt, i = lt + 1, i + 1
            elif a[i] > pivot:
                a[gt], a[i] = a[i], a[gt]
                gt -= 1
            else:
                i += 1
        self.quick_sort(a, lo, lt - 1)
        self.quick_sort(a, gt + 1, hi)

    # 归并排序：稳定，O(n log n)，额外 O(n) 空间
    def merge_sort(self, a):
        if len(a) <= 1:
            return a
        mid = len(a) // 2
        left, right = self.merge_sort(a[:mid]), self.merge_sort(a[mid:])
        res, i, j = [], 0, 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:            # 用 <= 才能保证稳定
                res.append(left[i])
                i += 1
            else:
                res.append(right[j])
                j += 1
        return res + left[i:] + right[j:]

    # 堆排序：原地，O(n log n)，不稳定
    def heap_sort(self, a):
        n = len(a)

        def sift_down(i, size):                # 大顶堆的下沉
            while 2 * i + 1 < size:
                c = 2 * i + 1
                if c + 1 < size and a[c + 1] > a[c]:
                    c += 1                     # 选较大的孩子
                if a[i] >= a[c]:
                    break
                a[i], a[c] = a[c], a[i]
                i = c

        for i in range(n // 2 - 1, -1, -1):    # 自底向上建堆，O(n)
            sift_down(i, n)
        for end in range(n - 1, 0, -1):        # 堆顶的最大值换到末尾，再调整
            a[0], a[end] = a[end], a[0]
            sift_down(0, end)
        return a

# @@ 88
class Solution:
    def merge(self, nums1: List[int], m: int, nums2: List[int], n: int) -> None:
        i, j, k = m - 1, n - 1, m + n - 1      # 从后往前填，不会覆盖还没用到的 nums1 元素
        while j >= 0:                          # nums2 放完就结束，nums1 剩下的本来就在原位
            if i >= 0 and nums1[i] > nums2[j]:
                nums1[k] = nums1[i]
                i -= 1
            else:
                nums1[k] = nums2[j]
                j -= 1
            k -= 1

# @@ 92
class Solution:
    def reverseBetween(self, head: Optional[ListNode], left: int, right: int) -> Optional[ListNode]:
        dummy = ListNode(0, head)
        pre = dummy
        for _ in range(left - 1):              # pre 停在第 left 个节点的前一个
            pre = pre.next
        cur = pre.next
        for _ in range(right - left):          # 头插法：把 cur 后面的节点逐个挪到 pre 后面
            nxt = cur.next
            cur.next = nxt.next
            nxt.next = pre.next
            pre.next = nxt
        return dummy.next

# @@ 143
class Solution:
    def reorderList(self, head: Optional[ListNode]) -> None:
        slow = fast = head                     # 1. 找中点
        while fast and fast.next:
            slow, fast = slow.next, fast.next.next
        prev, cur = None, slow.next            # 2. 断开并反转后半段
        slow.next = None
        while cur:
            nxt = cur.next
            cur.next = prev
            prev, cur = cur, nxt
        first, second = head, prev             # 3. 两段交替合并
        while second:
            n1, n2 = first.next, second.next
            first.next = second
            second.next = n1
            first, second = n1, n2

# @@ 82
class Solution:
    def deleteDuplicates(self, head: Optional[ListNode]) -> Optional[ListNode]:
        dummy = ListNode(0, head)
        pre = dummy                            # pre 及之前的节点都确定保留
        while pre.next:
            cur = pre.next
            if cur.next and cur.next.val == cur.val:
                while cur.next and cur.next.val == cur.val:
                    cur = cur.next             # 跳过整段重复值
                pre.next = cur.next            # 一个都不留
            else:
                pre = cur
        return dummy.next

# @@ 103
from collections import deque


class Solution:
    def zigzagLevelOrder(self, root: Optional[TreeNode]) -> List[List[int]]:
        if not root:
            return []
        res, q = [], deque([root])
        while q:
            level = []
            for _ in range(len(q)):
                node = q.popleft()
                level.append(node.val)
                if node.left:
                    q.append(node.left)
                if node.right:
                    q.append(node.right)
            res.append(level[::-1] if len(res) % 2 else level)    # 第 1、3、5… 层反转
        return res

# @@ 415
class Solution:
    def addStrings(self, num1: str, num2: str) -> str:
        i, j, carry = len(num1) - 1, len(num2) - 1, 0
        res = []
        while i >= 0 or j >= 0 or carry:
            s = carry
            if i >= 0:
                s += ord(num1[i]) - 48         # 题目要求模拟，不能直接 int(num1)
                i -= 1
            if j >= 0:
                s += ord(num2[j]) - 48
                j -= 1
            carry, d = divmod(s, 10)
            res.append(str(d))
        return "".join(reversed(res))

# @@ 69
class Solution:
    def mySqrt(self, x: int) -> int:
        lo, hi = 0, x                          # 找最大的 k，使 k² <= x
        while lo < hi:
            mid = (lo + hi + 1) // 2           # 向上取整，否则 lo = mid 会死循环
            if mid * mid <= x:
                lo = mid
            else:
                hi = mid - 1
        return lo

# @@ 232
class MyQueue:
    def __init__(self):
        self.inbox, self.outbox = [], []

    def push(self, x: int) -> None:
        self.inbox.append(x)

    def _move(self):
        if not self.outbox:                    # 只有 outbox 空了才倒过去，顺序才不会乱
            while self.inbox:
                self.outbox.append(self.inbox.pop())

    def pop(self) -> int:
        self._move()
        return self.outbox.pop()

    def peek(self) -> int:
        self._move()
        return self.outbox[-1]

    def empty(self) -> bool:
        return not self.inbox and not self.outbox

# @@ 93
class Solution:
    def restoreIpAddresses(self, s: str) -> List[str]:
        res, path = [], []

        def dfs(i):
            if len(path) == 4:
                if i == len(s):
                    res.append(".".join(path))
                return
            for j in range(i + 1, min(i + 3, len(s)) + 1):     # 每段 1 ~ 3 位
                seg = s[i:j]
                if (seg[0] == "0" and len(seg) > 1) or int(seg) > 255:
                    break                      # 有前导 0 或超过 255，更长的也不合法
                path.append(seg)
                dfs(j)
                path.pop()

        dfs(0)
        return res

# @@ 718
class Solution:
    def findLength(self, nums1: List[int], nums2: List[int]) -> int:
        m, n = len(nums1), len(nums2)
        dp = [0] * (n + 1)                     # dp[j]：以 nums1[i-1]、nums2[j-1] 结尾的公共子数组长度
        best = 0
        for i in range(1, m + 1):
            for j in range(n, 0, -1):          # 倒序，dp[j-1] 还是上一行的值
                dp[j] = dp[j - 1] + 1 if nums1[i - 1] == nums2[j - 1] else 0
                best = max(best, dp[j])
        return best

# @@ 470
class Solution:
    def rand10(self) -> int:
        while True:
            x = (rand7() - 1) * 7 + rand7()    # 均匀生成 1 ~ 49
            if x <= 40:                        # 只用前 40 个，其余重来（拒绝采样）
                return (x - 1) % 10 + 1
