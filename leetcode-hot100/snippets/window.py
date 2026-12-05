# @@ 3
class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        last = {}                              # 字符 -> 最近一次出现的下标
        left = best = 0
        for right, ch in enumerate(s):
            if ch in last and last[ch] >= left:
                left = last[ch] + 1            # 左边界直接跳到重复字符的下一位
            last[ch] = right
            best = max(best, right - left + 1)
        return best

# @@ 438
class Solution:
    def findAnagrams(self, s: str, p: str) -> List[int]:
        m = len(p)
        if len(s) < m:
            return []
        need, win = [0] * 26, [0] * 26
        for ch in p:
            need[ord(ch) - 97] += 1
        res = []
        for i, ch in enumerate(s):
            win[ord(ch) - 97] += 1             # 右端进窗口
            if i >= m:
                win[ord(s[i - m]) - 97] -= 1   # 定长窗口：左端出窗口
            if i >= m - 1 and win == need:
                res.append(i - m + 1)
        return res
