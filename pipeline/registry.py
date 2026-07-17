"""猫咪档案库：开放集个体识别。

为什么必须是「开放集」：院子里有几只常驻猫，但随时可能来野猫/串门猫。
如果训练一个固定的 N 分类器，它会把每只没见过的猫**强行**塞进已知类别里，
永远说不出「这是只新猫」——那是闭集分类器的根本缺陷。

本模块的做法是「原型 + 拒识」：
  - 档案库里存每只已知猫的若干外观原型（毛色描述子）
  - 新 track 来了，跟所有原型比对：
      最近距离 < accept_dist        → 判为该猫
      最近距离 >= accept_dist       → 判为「未知猫N」，等人工命名
  - 人工在纠错界面命名后，用 register() 把新猫连同原型入库，下次就认得了

档案库是普通 JSON（cats.json），可以直接看、直接改。
注意：外观描述子基于毛色，**夜视红外灰度下不可用**（见 appearance.is_grayscale）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CatRegistry:
    path: str
    # {猫名: [原型向量, ...]}  一只猫存多个原型，覆盖不同姿态/光照
    cats: dict[str, list[list[float]]] = field(default_factory=dict)
    accept_dist: float = 0.25      # 余弦距离小于此判为同一只猫
    max_prototypes: int = 12       # 每只猫最多存多少原型，防止无限膨胀

    @classmethod
    def load(cls, path: str, accept_dist: float = 0.25) -> "CatRegistry":
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            return cls(path=path, cats=d.get("cats", {}),
                       accept_dist=d.get("accept_dist", accept_dist))
        return cls(path=path, accept_dist=accept_dist)

    def save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"accept_dist": self.accept_dist, "cats": self.cats},
                      f, ensure_ascii=False, indent=2)

    def identify(self, desc: np.ndarray) -> tuple[str | None, float]:
        """比对档案库。返回 (猫名, 距离)；不像任何已知猫时猫名为 None。"""
        best_name, best_d = None, 1e9
        for name, protos in self.cats.items():
            for p in protos:
                d = float(1.0 - np.dot(desc, np.asarray(p)))
                if d < best_d:
                    best_name, best_d = name, d
        if best_name is not None and best_d < self.accept_dist:
            return best_name, best_d
        return None, best_d

    def register(self, name: str, desc: np.ndarray) -> None:
        """把一个外观原型登记到某只猫名下（人工确认后调用）。"""
        protos = self.cats.setdefault(name, [])
        # 跟已有原型太像就不重复存，保持原型多样性
        for p in protos:
            if float(1.0 - np.dot(desc, np.asarray(p))) < 0.05:
                return
        protos.append([float(x) for x in desc])
        if len(protos) > self.max_prototypes:
            del protos[0]

    @property
    def known_names(self) -> list[str]:
        return sorted(self.cats)
