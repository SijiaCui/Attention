# @@ 160
class Solution:
    def getIntersectionNode(self, headA: ListNode, headB: ListNode) -> Optional[ListNode]:
        a, b = headA, headB
        while a is not b:      # 两人都走 lenA + lenB 步：有交点在交点相遇，没有则同时到 None
            a = a.next if a else headB
            b = b.next if b else headA
        return a

# @@ 206
class Solution:
    def reverseList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        prev, cur = None, head
        while cur:
            nxt = cur.next                     # 先保存下一个节点
            cur.next = prev
            prev, cur = cur, nxt
        return prev

    def reverseListRecursive(self, head):      # 递归写法，面试常一起问
        if not head or not head.next:
            return head
        new_head = self.reverseListRecursive(head.next)
        head.next.next = head                  # 让后一个节点指回自己
        head.next = None
        return new_head

# @@ 234
class Solution:
    def isPalindrome(self, head: Optional[ListNode]) -> bool:
        slow = fast = head                     # 1. 快慢指针找中点
        while fast and fast.next:
            slow, fast = slow.next, fast.next.next
        prev = None                            # 2. 反转后半段
        while slow:
            nxt = slow.next
            slow.next = prev
            prev, slow = slow, nxt
        while prev:                            # 3. 前后两半逐个比较
            if prev.val != head.val:
                return False
            prev, head = prev.next, head.next
        return True

# @@ 141
class Solution:
    def hasCycle(self, head: Optional[ListNode]) -> bool:
        slow = fast = head
        while fast and fast.next:
            slow, fast = slow.next, fast.next.next
            if slow is fast:                   # 有环时快指针一定会追上慢指针
                return True
        return False

# @@ 142
class Solution:
    def detectCycle(self, head: Optional[ListNode]) -> Optional[ListNode]:
        slow = fast = head
        while fast and fast.next:
            slow, fast = slow.next, fast.next.next
            if slow is fast:                   # 相遇后，一个指针回到头部，两者同速前进
                p = head
                while p is not slow:
                    p, slow = p.next, slow.next
                return p                       # 再次相遇的位置就是入环点
        return None

# @@ 21
class Solution:
    def mergeTwoLists(self, list1: Optional[ListNode], list2: Optional[ListNode]) -> Optional[ListNode]:
        dummy = tail = ListNode()              # 哨兵节点，省去头节点的特判
        while list1 and list2:
            if list1.val <= list2.val:
                tail.next, list1 = list1, list1.next
            else:
                tail.next, list2 = list2, list2.next
            tail = tail.next
        tail.next = list1 or list2             # 接上剩下的一段
        return dummy.next

# @@ 2
class Solution:
    def addTwoNumbers(self, l1: Optional[ListNode], l2: Optional[ListNode]) -> Optional[ListNode]:
        dummy = tail = ListNode()
        carry = 0
        while l1 or l2 or carry:               # 别漏了最后的进位
            s = carry + (l1.val if l1 else 0) + (l2.val if l2 else 0)
            carry, digit = divmod(s, 10)
            tail.next = ListNode(digit)
            tail = tail.next
            l1 = l1.next if l1 else None
            l2 = l2.next if l2 else None
        return dummy.next

# @@ 19
class Solution:
    def removeNthFromEnd(self, head: Optional[ListNode], n: int) -> Optional[ListNode]:
        dummy = ListNode(0, head)              # 哨兵：删除的是头节点时也不用特判
        fast = slow = dummy
        for _ in range(n + 1):                 # fast 先走 n+1 步
            fast = fast.next
        while fast:                            # 一起走；fast 到头时 slow 在待删节点的前一个
            slow, fast = slow.next, fast.next
        slow.next = slow.next.next
        return dummy.next

# @@ 24
class Solution:
    def swapPairs(self, head: Optional[ListNode]) -> Optional[ListNode]:
        dummy = prev = ListNode(0, head)
        while prev.next and prev.next.next:
            a, b = prev.next, prev.next.next
            prev.next, a.next, b.next = b, b.next, a   # prev -> b -> a -> 后面的部分
            prev = a
        return dummy.next

# @@ 25
class Solution:
    def reverseKGroup(self, head: Optional[ListNode], k: int) -> Optional[ListNode]:
        dummy = ListNode(0, head)
        group_prev = dummy
        while True:
            kth = group_prev                   # 找到这一组的第 k 个节点
            for _ in range(k):
                kth = kth.next
                if not kth:
                    return dummy.next          # 不足 k 个，保持原样
            group_next = kth.next
            prev, cur = group_next, group_prev.next    # 反转本组，组尾直接接上下一组
            while cur is not group_next:
                nxt = cur.next
                cur.next = prev
                prev, cur = cur, nxt
            first = group_prev.next            # 反转前的组头，反转后成了组尾
            group_prev.next = kth
            group_prev = first

# @@ 138
class Solution:
    def copyRandomList(self, head: "Optional[Node]") -> "Optional[Node]":
        old2new = {None: None}
        cur = head
        while cur:                             # 第一遍：只复制节点
            old2new[cur] = Node(cur.val)
            cur = cur.next
        cur = head
        while cur:                             # 第二遍：连上 next 和 random
            old2new[cur].next = old2new[cur.next]
            old2new[cur].random = old2new[cur.random]
            cur = cur.next
        return old2new[head]

# @@ 148
class Solution:
    def sortList(self, head: Optional[ListNode]) -> Optional[ListNode]:
        if not head or not head.next:
            return head
        slow, fast = head, head.next           # fast 从 head.next 出发，slow 停在前半段末尾
        while fast and fast.next:
            slow, fast = slow.next, fast.next.next
        mid, slow.next = slow.next, None       # 从中间断开
        left, right = self.sortList(head), self.sortList(mid)
        dummy = tail = ListNode()              # 归并两个有序链表（同 21 题）
        while left and right:
            if left.val <= right.val:
                tail.next, left = left, left.next
            else:
                tail.next, right = right, right.next
            tail = tail.next
        tail.next = left or right
        return dummy.next

# @@ 23
import heapq


class Solution:
    def mergeKLists(self, lists: List[Optional[ListNode]]) -> Optional[ListNode]:
        # 堆里放 (值, 链表编号, 节点)；编号用来打破平局，因为 ListNode 不能比较大小
        heap = [(node.val, i, node) for i, node in enumerate(lists) if node]
        heapq.heapify(heap)
        dummy = tail = ListNode()
        while heap:
            _, i, node = heapq.heappop(heap)
            tail.next = node
            tail = node
            if node.next:
                heapq.heappush(heap, (node.next.val, i, node.next))
        return dummy.next

# @@ 146
class DNode:
    def __init__(self, key=0, val=0):
        self.key, self.val = key, val
        self.prev = self.next = None


class LRUCache:
    def __init__(self, capacity: int):
        self.cap = capacity
        self.map = {}                          # key -> 链表节点
        self.head, self.tail = DNode(), DNode()    # 两个哨兵；靠近 head 的是最近用过的
        self.head.next, self.tail.prev = self.tail, self.head

    def _remove(self, node):
        node.prev.next, node.next.prev = node.next, node.prev

    def _add_front(self, node):
        node.prev, node.next = self.head, self.head.next
        self.head.next.prev = node
        self.head.next = node

    def get(self, key: int) -> int:
        if key not in self.map:
            return -1
        node = self.map[key]
        self._remove(node)                     # 访问过就挪到最前面
        self._add_front(node)
        return node.val

    def put(self, key: int, value: int) -> None:
        if key in self.map:
            self._remove(self.map[key])
        node = DNode(key, value)
        self.map[key] = node
        self._add_front(node)
        if len(self.map) > self.cap:           # 超出容量：删掉最久没用的（tail 前一个）
            lru = self.tail.prev
            self._remove(lru)
            del self.map[lru.key]              # 节点里存 key 就是为了这一步
