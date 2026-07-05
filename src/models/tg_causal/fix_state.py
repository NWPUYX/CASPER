import re
p = r'D:\yx\codex-workspace\CASPER\src\models\tg_causal\tg_causal.py'
with open(p, 'r', encoding='utf-8') as f:
    text = f.read()

old = '    def reset_state(self, B: int, K: int, d_node: int, device: torch.device):\n        """重置时序状态 (新序列开始)"""\n        self.h_prev = torch.zeros(B, K, d_node, device=device)\n        self.prev_edge_types = torch.zeros(B, 1, dtype=torch.long, device=device)'
new = '    def reset_state(self, B: int, K: int, d_out: int, device: torch.device):\n        """重置时序状态 (新序列开始)"""\n        self.h_prev = torch.zeros(B, K, d_out, device=device)\n        self.prev_edge_types = torch.zeros(B, 1, dtype=torch.long, device=device)'
assert old in text, 'reset_state old not found'
text = text.replace(old, new)

old2 = '        # 懒初始化时序状态\n        if self.h_prev is None or self.h_prev.shape[:2] != (B, K):\n            self.reset_state(B, K, V.shape[-1], V.device)\n        if self.h_prev.device != V.device:\n            self.h_prev = self.h_prev.to(V.device)\n            self.prev_edge_types = self.prev_edge_types.to(V.device)'
new2 = '        # 懒初始化时序状态 (h_prev 始终为 d_out 维)\n        if self.h_prev is None or self.h_prev.shape[:2] != (B, K) or self.h_prev.shape[-1] != self.tgat.layers[-1].d_out:\n            self.reset_state(B, K, self.tgat.layers[-1].d_out, V.device)\n        if self.h_prev.device != V.device:\n            self.h_prev = self.h_prev.to(V.device)\n            self.prev_edge_types = self.prev_edge_types.to(V.device)'
assert old2 in text, 'lazy init old not found: ' + repr(text[text.find('懒初始化')-20:text.find('懒初始化')+300])
text = text.replace(old2, new2)

with open(p, 'w', encoding='utf-8') as f:
    f.write(text)
print('patched state init')
