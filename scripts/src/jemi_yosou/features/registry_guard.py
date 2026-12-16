"""直交分離アーキテクチャの重複ゼロ強制ガード（feature_registry.yaml 検証エンジン）。

すべての特徴量・評価変数に「排他的レイヤー所有権（Single Layer Ownership）」を強制し、
以下の構造的違反を実行時およびCIテスト時に例外で即座に遮断する：
1. 同一特徴量の複数レイヤー登録
2. Layer 3（LightGBM）への L4変数（枠順・脚質・展開・詰まり）やオッズ（EV_ONLY）の混入
3. Layer 4（1,000回MC試走）への L1/L2 生特徴量の再投入（二重カウント）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


class OrthogonalityViolationError(RuntimeError):
    """直交分離アーキテクチャ違反（重複カウント・レイヤー越境）を検知した際の例外。"""


# Layer 3 -> Layer 4 へ渡すことが許可された唯一のインターフェース列
ALLOWED_L3_TO_L4_OUTPUTS: frozenset[str] = frozenset(
    {
        "l3_latent_ability",
        "l3_base_win_prob",
        "l3_base_place_prob",
    }
)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    owner_layer: str
    category: str
    description: str


class FeatureRegistryGuard:
    """feature_registry.yaml を読み込み、各レイヤーの入出力を厳密に検証する。"""

    def __init__(self, registry_path: Path) -> None:
        self.registry_path = Path(registry_path)
        raw = yaml.safe_load(self.registry_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise OrthogonalityViolationError(f"不正なレジストリ形式です: {registry_path}")

        self.allowed_layers: frozenset[str] = frozenset(raw.get("allowed_layers", []))
        self._specs: dict[str, FeatureSpec] = {}

        for item in raw.get("features", []):
            name = str(item["name"]).strip()
            layer = str(item["owner_layer"]).strip()
            if layer not in self.allowed_layers:
                raise OrthogonalityViolationError(f"特徴量 '{name}' に未定義レイヤー '{layer}' が指定されています。")
            if name in self._specs:
                raise OrthogonalityViolationError(
                    f"重複登録違反：特徴量 '{name}' が複数回登録されています"
                    f"（{self._specs[name].owner_layer} vs {layer}）。"
                )
            self._specs[name] = FeatureSpec(
                name=name,
                owner_layer=layer,
                category=str(item.get("category", "")),
                description=str(item.get("description", "")),
            )

    @property
    def specs(self) -> dict[str, FeatureSpec]:
        return dict(self._specs)

    def features_by_layer(self, layer: str) -> list[str]:
        return [s.name for s in self._specs.values() if s.owner_layer == layer]

    def owner_of(self, feature_name: str) -> str:
        if feature_name not in self._specs:
            raise OrthogonalityViolationError(
                f"未登録特徴量 '{feature_name}' は使用できません。"
                "必ず config/feature_registry.yaml へ排他的レイヤーを登録してください。"
            )
        return self._specs[feature_name].owner_layer

    def validate_layer3_inputs(self, columns: Iterable[str]) -> None:
        """Layer 3（ML基礎モデル）の入力特徴量が L1 と L2 のみで構成されているか厳密検証する。"""
        cols = list(columns)
        if len(cols) != len(set(cols)):
            raise OrthogonalityViolationError("Layer 3 入力に重複カラム名が存在します。")

        violations: list[str] = []
        for col in cols:
            if col not in self._specs:
                violations.append(f"{col} (未登録)")
                continue
            owner = self._specs[col].owner_layer
            if owner not in {"L1", "L2"}:
                violations.append(f"{col} (所属={owner}: Layer 3への投入禁止)")

        if violations:
            raise OrthogonalityViolationError("Layer 3 入力に直交分離違反を検知しました: " + ", ".join(violations))

    def validate_layer4_inputs(self, columns: Iterable[str]) -> None:
        """Layer 4（1,000回MC試走）の入力が L4 専用変数＋L3出力のみで構成されているか厳密検証する。"""
        cols = list(columns)
        if len(cols) != len(set(cols)):
            raise OrthogonalityViolationError("Layer 4 入力に重複カラム名が存在します。")

        violations: list[str] = []
        for col in cols:
            if col in ALLOWED_L3_TO_L4_OUTPUTS:
                continue
            if col not in self._specs:
                violations.append(f"{col} (未登録)")
                continue
            owner = self._specs[col].owner_layer
            if owner != "L4":
                violations.append(f"{col} (所属={owner}: Layer 4での再評価・二重カウント禁止)")

        if violations:
            raise OrthogonalityViolationError("Layer 4 入力に直交分離違反を検知しました: " + ", ".join(violations))

    def audit_zero_overlap(self) -> dict[str, object]:
        """全レイヤー間の交差集合が完全に空であることを監査レポートとして返す。"""
        by_layer: dict[str, set[str]] = {layer: set(self.features_by_layer(layer)) for layer in self.allowed_layers}
        overlaps: list[str] = []
        layers = sorted(by_layer.keys())
        for i in range(len(layers)):
            for j in range(i + 1, len(layers)):
                inter = by_layer[layers[i]] & by_layer[layers[j]]
                if inter:
                    overlaps.append(f"{layers[i]}∩{layers[j]}={sorted(inter)}")

        return {
            "passed": len(overlaps) == 0,
            "counts": {k: len(v) for k, v in sorted(by_layer.items())},
            "overlaps": overlaps,
        }
