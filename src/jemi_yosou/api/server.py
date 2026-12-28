"""ローカルWebダッシュボード＆Layer 2映像定性メモ管理用 FastAPI サーバー。

※ セキュリティ制約厳守：即PAT認証情報・投票処理は一切扱いません。
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jemi_yosou.config import load_settings
from jemi_yosou.export.weekend_pipeline import refresh_live_odds_and_recompute
from jemi_yosou.features.layer2_visual import (
    VisualNoteEntry,
    VisualTargetConditions,
    compute_time_decay_weight,
)


class VisualNoteCreateRequest(BaseModel):
    horse_id: str = Field(min_length=1)
    horse_name: str = ""
    note_date: str  # YYYY-MM-DD
    race_id: Optional[str] = None
    trouble_score: float = Field(default=0.0, ge=0.0, le=3.0)
    wide_loss_score: float = Field(default=0.0, ge=0.0, le=3.0)
    spare_energy_score: float = Field(default=0.0, ge=0.0, le=3.0)
    bias_against_score: float = Field(default=0.0, ge=0.0, le=3.0)
    negative_flag_score: float = Field(default=0.0, ge=0.0, le=3.0)
    memo: str = ""
    target_conditions: VisualTargetConditions = Field(default_factory=VisualTargetConditions)


class RefreshOddsRequest(BaseModel):
    box_ev_threshold: float = 1.10
    form12_ev_threshold: float = 1.15
    wide_ev_threshold: float = 1.20
    upset_ev_threshold: float = 1.50
    skip_network: bool = False
    reinfer_raceday: bool = False


def create_app() -> FastAPI:
    settings = load_settings()
    app = FastAPI(
        title="ジェミ予想3（Jemi Yosou Next）Dashboard API",
        version="3.0.0",
        description="直交分離アーキテクチャ採用 JRA競馬予想・検証・映像メモ管理API（投票処理なし）",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    docs_dir = settings.docs_dir_path

    def _read_json(path: Path) -> Any:
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"ファイルが未生成です: {path.name}")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": "3.0.0", "docs_dir": str(docs_dir)}

    @app.get("/api/predictions")
    def get_predictions() -> Any:
        return _read_json(docs_dir / "predictions.json")

    @app.get("/api/win5")
    def get_win5() -> Any:
        return _read_json(docs_dir / "win5.json")

    @app.get("/api/backtest")
    def get_backtest() -> Any:
        return _read_json(docs_dir / "backtest_report.json")

    @app.get("/api/performance")
    def get_performance() -> Any:
        return _read_json(docs_dir / "performance_history.json")

    @app.get("/api/results")
    def get_results() -> Any:
        return _read_json(docs_dir / "race_results.json")

    @app.get("/api/visual-notes")
    def list_visual_notes(reference_date: Optional[str] = None) -> dict[str, Any]:
        ref = reference_date or date.today().isoformat()
        vf_path = settings.visual_features_file
        if not vf_path.exists():
            return {"reference_date": ref, "entries": []}
        raw = json.loads(vf_path.read_text(encoding="utf-8"))
        entries = raw.get("entries", [])
        enriched = []
        for idx, item in enumerate(entries):
            w = compute_time_decay_weight(item["note_date"], ref, settings.layer2_visual)
            enriched.append({**item, "index": idx, "current_decay_weight": w})
        enriched.sort(key=lambda x: x["note_date"], reverse=True)
        return {"reference_date": ref, "entries": enriched}

    @app.post("/api/visual-notes")
    def add_visual_note(req: VisualNoteCreateRequest) -> dict[str, Any]:
        entry = VisualNoteEntry(**req.model_dump())
        vf_path = settings.visual_features_file
        if vf_path.exists():
            raw = json.loads(vf_path.read_text(encoding="utf-8"))
        else:
            raw = {"schema_version": "3.0", "entries": []}
        raw.setdefault("entries", []).append(entry.model_dump())
        vf_path.parent.mkdir(parents=True, exist_ok=True)
        vf_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"status": "created", "entry": entry.model_dump()}

    @app.delete("/api/visual-notes/{note_index}")
    def delete_visual_note(note_index: int) -> dict[str, Any]:
        vf_path = settings.visual_features_file
        if not vf_path.exists():
            raise HTTPException(status_code=404, detail="horse_features.json が存在しません")
        raw = json.loads(vf_path.read_text(encoding="utf-8"))
        entries = raw.get("entries", [])
        if note_index < 0 or note_index >= len(entries):
            raise HTTPException(status_code=404, detail="対象インデックスが見つかりません")
        removed = entries.pop(note_index)
        vf_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"status": "deleted", "removed": removed}

    @app.post("/api/refresh-odds")
    def api_refresh_odds(req: RefreshOddsRequest) -> dict[str, Any]:
        try:
            return refresh_live_odds_and_recompute(
                settings=settings,
                box_ev_threshold=req.box_ev_threshold,
                form12_ev_threshold=req.form12_ev_threshold,
                wide_ev_threshold=req.wide_ev_threshold,
                upset_ev_threshold=req.upset_ev_threshold,
                skip_network=req.skip_network,
                reinfer_raceday=req.reinfer_raceday,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # 静的ビルド済みWebダッシュボード（docs/）を配信
    assets_dir = docs_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/")
    def index_page() -> Any:
        index_file = docs_dir / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {"message": "Web UI未ビルドです。web/ で `npm run build` を実行してください。"}

    return app


app = create_app()
