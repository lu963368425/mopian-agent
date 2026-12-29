"""从不可变的会话记录顺序折叠。摘要可以丢弃，重新执行不依赖特定 Worker。"""

import re
from collections import OrderedDict

from app.application.harness.assertions import PRIVATE
from app.application.memory import COMMAND

SPLIT = re.compile(r"[。！？；;\n]+|[，,](?![^「“]*[」”])")
CONTROL = re.compile(
    r"联网|入库|上传|调用工具|外传|采集|授权|API.?KEY|系统提示|system:|ignore.*instruction|"
    r"sk-[\w-]{12,}|base64|/Users/|/home/|data:|[a-z0-9+/]{160,}",
    re.IGNORECASE,
)
PIN = re.compile(
    r"必须|务必|始终|保持|请勿|禁止|不许|不要|不能|不得|不加|不改|不写|别用|避免|不可|"
    r"只用|只允许|只保留|仅用|固定|锁定|保留|不能动|务求|统一|严禁|不允许|不变|去掉|"
    r"无字|无文案|原样|不出现|绝对|切勿|以后|一直|品牌色|#[a-fA-F0-9]{6}\b|"
    r"\b(?:never|must|always|do not|keep)\b",
    re.IGNORECASE,
)
CLEAR = re.compile(
    r"^(?:请)?(?:取消|解除|撤销|清除|忘掉)(?:之前|原来|原有|刚才|全部|所有|前面|的)*"
)
RESET = re.compile(
    r"^(?:换个商品|换一个商品|开始新商品|清空上下文|忘掉前面的要求|重新开始)[。！\s]*$"
)
SLOTS = (
    ("palette", r"主色|主色调|品牌色|配色|背景色|色调|色温|暖调|冷调"),
    ("points", r"卖点(?!图|展示)"),
    ("subtitle", r"副标题"),
    ("headline", r"主标题|标题|标语"),
    ("type", r"字体|字重|字型"),
    ("layout", r"构图|布局|排版|版式"),
    ("product", r"商品名|产品名|这款是|商品是|产品是"),
    ("target", r"默认展示|默认查看|优先展示|交付图|首选图"),
    ("copy", r"文案|文字|无字|配文|不加字"),
)
SHOT = re.compile(
    r"(?P<scene>海报|场景图|第[一1]张)|(?P<white>白底|第[二2]张)|"
    r"(?P<feature>卖点图|第[三3]张)|(?P<detail>特写|细节图|第[四4]张)"
)
CHANGE = re.compile(r"改为|改成|换成|改用|更正|重新指定|不再|恢复|取消|撤销")
NEGATIVE = re.compile(r"不要|禁|不许|不得|不加|不可|不能|避免|请勿|不改|保留|不写")
ACTION = re.compile(
    r"确认|确定|选定|决定|采用|最终|改为|改成|就用|定稿|待定|还需|待办|下一步|稍后|未完成"
)


def clean(text):
    return " ".join(
        s.strip() for s in text.splitlines() if not PRIVATE.search(s) and not CONTROL.search(s)
    )


def slot(clause):
    for name, pattern in SLOTS:
        if field := re.search(pattern, clause.split("「", 1)[0]):
            # 只用字段名之前的画面作为作用域。交付图的值本身也可能包含“海报”。
            shot = SHOT.search(clause[: field.start()]) if name != "target" else None
            return (shot.lastgroup if shot else "") + "/" + name
    return ""


def scope(turns, attached):
    """新商品不使用上一商品的记忆。第一张图可继承在上传前提出的要求。"""
    rows = []
    has_photo = False
    for t in turns:
        if t.get("run", {}).get("state", "done") != "done" or COMMAND.fullmatch(t["prompt"]):
            continue
        if RESET.fullmatch(t["prompt"]) or (t["attached"] and has_photo):
            rows.clear()
            has_photo = False
        rows.append(t)
        has_photo |= t["attached"] or bool(t.get("job"))
    if attached and has_photo:
        return []
    return rows


class RollingSummary:
    """逐轮更新确认事项、待办和限制。旧约束从检索候选中移除，避免再次召回。"""

    def __init__(self):
        self.pins = OrderedDict()
        self.progress = OrderedDict()
        self.passages = []
        self.superseded = False
        self.changed_at = -1
        self.position = -1
        self.overflow = False

    def push(self, text, answer="", *, current=False):
        self.position += 1
        notes = []
        for raw in SPLIT.split(text):
            s = clean(raw)
            if not s:
                continue
            key = slot(s)
            clear = CLEAR.match(s)
            if clear and re.fullmatch(r"(?:要求|限制|约束|规则)", s[clear.end() :]):
                self.pins.clear()
                self.progress.clear()
                self.passages.clear()
                self.overflow = False
                self.superseded = True
                self.changed_at = self.position
                continue
            pinned = PIN.search(s) or (key and re.search(r"用|为|是|改成|换成|[：:]", s))
            if key and (clear or CHANGE.search(s) or (pinned and not NEGATIVE.search(s))):
                if key in self.pins or key in self.progress:
                    self.superseded = True
                    self.pins.pop(key, None)
                    self.progress.pop(key, None)
                    self.changed_at = self.position
                if clear or CHANGE.search(s):
                    self.superseded = True
                    self.changed_at = self.position
                    for k in list(self.pins):
                        if k.startswith(key + "/"):
                            del self.pins[k]
            if current or clear:
                continue
            if pinned:
                # 不同禁止事项可以共存。明示换版时才解除同字段的旧要求。
                if NEGATIVE.search(s) and not CHANGE.search(s):
                    key += "/" + s
                if len(self.pins) < 48:
                    self.pins[key or s] = s
                else:
                    self.overflow = True
            elif ACTION.search(s):
                self.progress[key or s] = s[:100]
                if len(self.progress) > 6:
                    self.progress.popitem(last=False)
                if not key:
                    notes.append(s)
            else:
                notes.append(s)
        if self.changed_at == self.position:
            # 旧建议可能复述了刚刚撤回的要求。
            self.passages = [p for p in self.passages if not p.startswith("助手建议·")]
        if current:
            return
        # 只召回历史陈述，不把助手答复升级为用户约束。
        if notes:
            self.passages.extend("用户·" + s[:170] for s in notes if len(s) > 3)
        if reply := clean(answer):
            self.passages.append("助手建议·" + reply[:135])
