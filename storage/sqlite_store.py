from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

from ingestion.models import role_label, utc_now
from ingestion.models import Champion, ChampionSnapshot, DocumentChunk, Matchup, normalize_role
from retrieval.entity_aliases import ChampionAliasResolver, EntityAlias, DEFAULT_CHAMPION_ALIAS_OVERLAY

INTERNAL_CHAMPION_ID_ALIASES = {
    "jarvaniv": "JarvanIV",
    "kaisa": "Kaisa",
    "khazix": "Khazix",
    "leesin": "LeeSin",
    "missfortune": "MissFortune",
}


class SQLiteStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS champions (
                    id TEXT PRIMARY KEY,
                    key TEXT NOT NULL,
                    name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    blurb TEXT NOT NULL,
                    patch TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS champion_snapshots (
                    patch TEXT NOT NULL,
                    champion_id TEXT,
                    champion TEXT NOT NULL,
                    role TEXT NOT NULL,
                    region TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    source TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    stats_json TEXT,
                    builds_json TEXT NOT NULL,
                    runes_json TEXT NOT NULL,
                    skills_json TEXT,
                    matchups_json TEXT NOT NULL,
                    PRIMARY KEY (patch, champion, role, region, tier)
                );
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS graph_edges (
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    patch TEXT NOT NULL,
                    role TEXT,
                    weight REAL NOT NULL DEFAULT 1.0,
                    PRIMARY KEY (source_type, source_id, relation, target_type, target_id, patch, role)
                );
                CREATE TABLE IF NOT EXISTS refresh_attempts (
                    source TEXT NOT NULL,
                    champion TEXT NOT NULL,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    patch TEXT,
                    message TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (source, champion, role)
                );
                CREATE TABLE IF NOT EXISTS entity_aliases (
                    entity_type TEXT NOT NULL,
                    alias TEXT NOT NULL,
                    canonical_id TEXT NOT NULL,
                    locale TEXT NOT NULL,
                    source TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (entity_type, alias, locale, source)
                );
                """
            )
            self._ensure_schema(conn)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def upsert_champions(self, champions: list[Champion]) -> None:
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO champions (id, key, name, title, tags_json, blurb, patch)
                VALUES (:id, :key, :name, :title, :tags_json, :blurb, :patch)
                ON CONFLICT(id) DO UPDATE SET
                    key=excluded.key,
                    name=excluded.name,
                    title=excluded.title,
                    tags_json=excluded.tags_json,
                    blurb=excluded.blurb,
                    patch=excluded.patch
                """,
                [
                    {
                        "id": champion.id,
                        "key": champion.key,
                        "name": champion.name,
                        "title": champion.title,
                        "tags_json": json.dumps(champion.tags),
                        "blurb": champion.blurb,
                        "patch": champion.patch,
                    }
                    for champion in champions
                ],
            )

    def list_champions(self) -> list[Champion]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM champions ORDER BY name").fetchall()
        return [
            Champion(
                id=row["id"],
                key=row["key"],
                name=row["name"],
                title=row["title"],
                tags=json.loads(row["tags_json"]),
                blurb=row["blurb"],
                patch=row["patch"],
            )
            for row in rows
        ]

    def upsert_entity_aliases(self, aliases: list[EntityAlias]) -> None:
        aliases = [alias for alias in aliases if alias.locale == "zh_CN" and _contains_cjk(alias.alias)]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO entity_aliases (entity_type, alias, canonical_id, locale, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_type, alias, locale, source) DO UPDATE SET
                    canonical_id=excluded.canonical_id,
                    updated_at=excluded.updated_at
                """,
                [
                    (
                        alias.entity_type,
                        alias.alias,
                        alias.canonical_id,
                        alias.locale,
                        alias.source,
                        utc_now().isoformat(),
                    )
                    for alias in aliases
                ],
            )

    def list_entity_aliases(self, entity_type: str = "champion") -> list[EntityAlias]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT entity_type, alias, canonical_id, locale, source
                FROM entity_aliases
                WHERE entity_type = ?
                ORDER BY alias
                """,
                (entity_type,),
            ).fetchall()
        return [
            EntityAlias(
                entity_type=row["entity_type"],
                alias=row["alias"],
                canonical_id=row["canonical_id"],
                locale=row["locale"],
                source=row["source"],
            )
            for row in rows
        ]

    def champion_alias_resolver(self) -> ChampionAliasResolver:
        overlay = dict(DEFAULT_CHAMPION_ALIAS_OVERLAY)
        for alias in self.list_entity_aliases("champion"):
            overlay[alias.alias] = alias.canonical_id
        return ChampionAliasResolver.from_overlay(overlay)

    def champion_display_name(self, champion_id: str) -> str | None:
        champion_id = self.canonical_champion_id(champion_id)
        return self._official_champion_display_name(champion_id) or self.champion_alias_resolver().display_name(champion_id)

    def canonical_champion_id(self, value: str) -> str:
        resolved = self.champion_alias_resolver().resolve(value) or value
        normalized = _normalize_entity_key(resolved)
        with self.connect() as conn:
            rows = conn.execute("SELECT id FROM champions").fetchall()
        ids_by_normalized = {_normalize_entity_key(row["id"]): row["id"] for row in rows}
        return ids_by_normalized.get(normalized) or INTERNAL_CHAMPION_ID_ALIASES.get(normalized) or resolved

    def _official_champion_display_name(self, champion_id: str) -> str | None:
        with self.connect() as conn:
            champion = conn.execute("SELECT name FROM champions WHERE id = ?", (champion_id,)).fetchone()
            if champion and _contains_cjk(champion["name"]):
                return champion["name"]
            alias = conn.execute(
                """
                SELECT alias
                FROM entity_aliases
                WHERE entity_type = 'champion'
                  AND canonical_id = ?
                  AND locale = 'zh_CN'
                  AND source = 'datadragon'
                ORDER BY length(alias) ASC, alias ASC
                LIMIT 1
                """,
                (champion_id,),
            ).fetchone()
        return alias["alias"] if alias else None

    def canonicalize_snapshot(self, snapshot: ChampionSnapshot) -> ChampionSnapshot:
        resolver = self.champion_alias_resolver()
        champion_id = self.canonical_champion_id(snapshot.champion)
        matchups = [self._localize_matchup(matchup, resolver) for matchup in snapshot.matchups]
        return replace(snapshot, champion=champion_id, matchups=matchups)

    def _localize_matchup(self, matchup: Matchup, resolver: ChampionAliasResolver | None = None) -> Matchup:
        resolver = resolver or self.champion_alias_resolver()
        opponent_id = self.canonical_champion_id(matchup.opponent_id or matchup.opponent)
        opponent_display = self.champion_display_name(opponent_id) or (matchup.opponent if _contains_cjk(matchup.opponent) else opponent_id)
        return replace(matchup, opponent=opponent_display, opponent_id=opponent_id)

    def upsert_snapshot(self, snapshot: ChampionSnapshot) -> None:
        snapshot = self.canonicalize_snapshot(snapshot)
        champion_id = snapshot.champion
        champion_display = self.champion_display_name(champion_id) or champion_id
        role = normalize_role(snapshot.role) or snapshot.role
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO champion_snapshots (
                    patch, champion_id, champion, role, region, tier, source, fetched_at,
                    stats_json, builds_json, runes_json, skills_json, matchups_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(patch, champion, role, region, tier) DO UPDATE SET
                    champion_id=excluded.champion_id,
                    source=excluded.source,
                    fetched_at=excluded.fetched_at,
                    stats_json=excluded.stats_json,
                    builds_json=excluded.builds_json,
                    runes_json=excluded.runes_json,
                    skills_json=excluded.skills_json,
                    matchups_json=excluded.matchups_json
                """,
                (
                    snapshot.patch,
                    champion_id,
                    champion_display,
                    role,
                    snapshot.region,
                    snapshot.tier,
                    snapshot.source,
                    snapshot.freshness(),
                    json.dumps(snapshot.stats.to_dict()) if snapshot.stats else None,
                    json.dumps([build.to_dict() for build in snapshot.builds]),
                    json.dumps([rune.to_dict() for rune in snapshot.runes]),
                    json.dumps(snapshot.skills.to_dict()) if snapshot.skills else None,
                    json.dumps([matchup.to_dict() for matchup in snapshot.matchups]),
                ),
            )
            self._upsert_edges(conn, snapshot)

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO document_chunks (id, text, metadata_json)
                VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET text=excluded.text, metadata_json=excluded.metadata_json
                """,
                [(chunk.id, chunk.text, json.dumps(chunk.metadata)) for chunk in chunks],
            )

    def replace_chunks(self, chunks: list[DocumentChunk]) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM document_chunks")
            conn.executemany(
                """
                INSERT INTO document_chunks (id, text, metadata_json)
                VALUES (?, ?, ?)
                """,
                [(chunk.id, chunk.text, json.dumps(chunk.metadata)) for chunk in chunks],
            )

    def latest_snapshot(self, champion: str | None = None, role: str | None = None, patch: str | None = None) -> dict[str, Any] | None:
        clauses: list[str] = []
        args: list[Any] = []
        if champion:
            champion_id = self.canonical_champion_id(champion)
            clauses.append("(lower(champion_id) = lower(?) OR lower(champion) = lower(?))")
            args.extend([champion_id, champion_id])
        if role:
            clauses.append("role = ?")
            args.append(normalize_role(role))
        if patch:
            clauses.append("patch = ?")
            args.append(patch)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM champion_snapshots
                {where}
                ORDER BY patch DESC, fetched_at DESC
                LIMIT 1
                """,
                args,
            ).fetchone()
        return self._snapshot_row_to_dict(row) if row else None

    def list_snapshots(self, limit: int = 100000) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM champion_snapshots
                ORDER BY patch DESC, fetched_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._snapshot_row_to_dict(row) for row in rows]

    def get_matchup(self, champion: str, opponent: str, role: str, patch: str | None = None) -> dict[str, Any] | None:
        matchups = self.find_matchups(champion=champion, opponent=opponent, role=role, patch=patch, limit=1)
        return matchups[0] if matchups else None

    def find_matchups(
        self,
        champion: str,
        opponent: str,
        role: str | None = None,
        patch: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        champion_id = self.canonical_champion_id(champion)
        opponent_id = self.canonical_champion_id(opponent)
        results = self._find_direct_matchups(champion_id, opponent_id, role=role, patch=patch, limit=limit)
        if results:
            return results
        return self._find_reverse_matchups(champion, opponent, role=role, patch=patch, limit=limit)

    def _find_direct_matchups(
        self,
        champion_id: str,
        opponent_id: str,
        role: str | None = None,
        patch: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        clauses = ["(lower(champion_id) = lower(?) OR lower(champion) = lower(?))"]
        args: list[Any] = [champion_id, champion_id]
        if role:
            clauses.append("role = ?")
            args.append(normalize_role(role))
        if patch:
            clauses.append("patch = ?")
            args.append(patch)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM champion_snapshots
                WHERE {' AND '.join(clauses)}
                ORDER BY patch DESC, fetched_at DESC
                LIMIT ?
                """,
                [*args, limit],
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            snapshot = self._snapshot_row_to_dict(row)
            for matchup in snapshot["matchups"]:
                matchup_opponent_id = matchup.get("opponent_id") or matchup["opponent"]
                if matchup_opponent_id.lower() != opponent_id.lower():
                    continue
                results.append(
                    {
                        **snapshot_metadata(snapshot),
                        "champion": snapshot["champion"],
                        "champion_id": snapshot["champion_id"],
                        "opponent": matchup["opponent"],
                        "opponent_id": matchup_opponent_id,
                        "opponent_label": matchup["opponent"],
                        "role": snapshot["role"],
                        "role_label": role_label(snapshot["role"]),
                        "matchup": matchup,
                    }
                )
                break
        return results

    def _find_reverse_matchups(
        self,
        champion: str,
        opponent: str,
        role: str | None = None,
        patch: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        champion_id = self.canonical_champion_id(champion)
        opponent_id = self.canonical_champion_id(opponent)
        reverse_rows = self._find_direct_matchups(opponent_id, champion_id, role=role, patch=patch, limit=limit)
        champion_display = self.champion_display_name(champion_id) or champion_id
        opponent_display = self.champion_display_name(opponent_id) or opponent_id
        results: list[dict[str, Any]] = []
        for reverse in reverse_rows:
            reverse_matchup = dict(reverse["matchup"])
            reverse_rate = float(reverse_matchup["win_rate"])
            matchup = {
                **reverse_matchup,
                "opponent": opponent_display,
                "opponent_id": opponent_id,
                "win_rate": 1.0 - reverse_rate,
                "inferred_from_reverse": True,
                "source_champion": reverse["champion"],
                "source_champion_id": reverse["champion_id"],
                "source_opponent": reverse["opponent"],
                "source_opponent_id": reverse["opponent_id"],
            }
            results.append(
                {
                    **snapshot_metadata(reverse),
                    "champion": champion_display,
                    "champion_id": champion_id,
                    "opponent": opponent_display,
                    "opponent_id": opponent_id,
                    "opponent_label": opponent_display,
                    "role": reverse["role"],
                    "role_label": role_label(reverse["role"]),
                    "matchup": matchup,
                    "inferred_from_reverse": True,
                }
            )
        return results

    def search_chunks(self, filters: dict[str, str] | None = None, limit: int = 20) -> list[DocumentChunk]:
        filters = filters or {}
        with self.connect() as conn:
            rows = conn.execute("SELECT id, text, metadata_json FROM document_chunks").fetchall()
        chunks: list[DocumentChunk] = []
        for row in rows:
            metadata = json.loads(row["metadata_json"])
            if all(str(metadata.get(key)) == str(value) for key, value in filters.items()):
                chunks.append(DocumentChunk(id=row["id"], text=row["text"], metadata=metadata))
        return chunks[:limit]

    def record_refresh_attempt(
        self,
        source: str,
        champion: str,
        role: str,
        status: str,
        patch: str | None = None,
        message: str = "",
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO refresh_attempts (source, champion, role, status, patch, message, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, champion, role) DO UPDATE SET
                    status=excluded.status,
                    patch=excluded.patch,
                    message=excluded.message,
                    updated_at=excluded.updated_at
                """,
                (
                    source,
                    champion,
                    normalize_role(role) or role,
                    status,
                    patch,
                    message,
                    utc_now().isoformat(),
                ),
            )

    def refresh_status(self, source: str = "opgg", limit: int = 100) -> dict[str, Any]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM refresh_attempts
                WHERE source = ?
                ORDER BY updated_at ASC
                LIMIT ?
                """,
                (source, limit),
            ).fetchall()
        attempts = [dict(row) for row in rows]
        summary: dict[str, int] = {}
        for attempt in attempts:
            summary[attempt["status"]] = summary.get(attempt["status"], 0) + 1
        return {"summary": summary, "attempts": attempts}

    def graph_neighbors(self, source_type: str, source_id: str, relation: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        clauses = ["source_type = ?", "lower(source_id) = lower(?)"]
        args: list[Any] = [source_type, source_id]
        if relation:
            clauses.append("relation = ?")
            args.append(relation)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM graph_edges
                WHERE {' AND '.join(clauses)}
                ORDER BY weight DESC
                LIMIT ?
                """,
                [*args, limit],
            ).fetchall()
        return [dict(row) for row in rows]

    def list_top_champions(self, role: str | None = None, patch: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        clauses: list[str] = ["stats_json IS NOT NULL"]
        args: list[Any] = []
        if role:
            clauses.append("role = ?")
            args.append(normalize_role(role))
        if patch:
            clauses.append("patch = ?")
            args.append(patch)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM champion_snapshots
                WHERE {' AND '.join(clauses)}
                ORDER BY json_extract(stats_json, '$.win_rate') DESC
                LIMIT ?
                """,
                [*args, limit],
            ).fetchall()
        return [self._snapshot_row_to_dict(row) for row in rows]

    def _upsert_edges(self, conn: sqlite3.Connection, snapshot: ChampionSnapshot) -> None:
        edges: list[tuple[Any, ...]] = []
        for build in snapshot.builds:
            for item in build.items:
                edges.append(("champion", snapshot.champion, "build", "item", item, snapshot.patch, snapshot.role, build.pick_rate))
        for rune in snapshot.runes:
            edges.append(("champion", snapshot.champion, "rune", "rune", rune.keystone, snapshot.patch, snapshot.role, rune.pick_rate))
        for matchup in snapshot.matchups:
            relation = "counters" if matchup.win_rate < 0.5 else "beats"
            weight = abs(matchup.win_rate - 0.5)
            edges.append(("champion", snapshot.champion, relation, "champion", matchup.opponent_id or matchup.opponent, snapshot.patch, snapshot.role, weight))
        conn.executemany(
            """
            INSERT INTO graph_edges (source_type, source_id, relation, target_type, target_id, patch, role, weight)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_type, source_id, relation, target_type, target_id, patch, role)
            DO UPDATE SET weight=excluded.weight
            """,
            edges,
        )

    def _snapshot_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        keys = row.keys()
        matchups = json.loads(row["matchups_json"])
        return {
            "patch": row["patch"],
            "champion_id": row["champion_id"] if "champion_id" in keys and row["champion_id"] else row["champion"],
            "champion": row["champion"],
            "role": row["role"],
            "role_label": role_label(row["role"]),
            "region": row["region"],
            "tier": row["tier"],
            "source": row["source"],
            "freshness": row["fetched_at"],
            "stats": json.loads(row["stats_json"]) if row["stats_json"] else None,
            "builds": json.loads(row["builds_json"]),
            "runes": json.loads(row["runes_json"]),
            "skills": json.loads(row["skills_json"]) if row["skills_json"] else None,
            "matchups": self._localized_matchup_dicts(matchups),
        }

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        snapshot_columns = {row["name"] for row in conn.execute("PRAGMA table_info(champion_snapshots)").fetchall()}
        if "champion_id" not in snapshot_columns:
            conn.execute("ALTER TABLE champion_snapshots ADD COLUMN champion_id TEXT")
        conn.execute("UPDATE champion_snapshots SET champion_id = champion WHERE champion_id IS NULL OR champion_id = ''")
        self._purge_non_chinese_entity_aliases(conn)
        self._backfill_snapshot_display_names(conn)
        self._backfill_snapshot_matchups(conn)

    def _purge_non_chinese_entity_aliases(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("SELECT rowid, alias, locale FROM entity_aliases WHERE entity_type = 'champion'").fetchall()
        for row in rows:
            if row["locale"] != "zh_CN" or not _contains_cjk(row["alias"]):
                conn.execute("DELETE FROM entity_aliases WHERE rowid = ?", (row["rowid"],))

    def _backfill_snapshot_display_names(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("SELECT rowid, * FROM champion_snapshots").fetchall()
        for row in rows:
            champion_id = self.canonical_champion_id(row["champion_id"] or row["champion"])
            champion_display = self.champion_display_name(champion_id) or row["champion"]
            if champion_id != row["champion_id"] or champion_display != row["champion"]:
                conflict = conn.execute(
                    """
                    SELECT rowid, *
                    FROM champion_snapshots
                    WHERE patch = ?
                      AND champion = ?
                      AND role = ?
                      AND region = ?
                      AND tier = ?
                      AND rowid != ?
                    LIMIT 1
                    """,
                    (row["patch"], champion_display, row["role"], row["region"], row["tier"], row["rowid"]),
                ).fetchone()
                if conflict:
                    self._merge_snapshot_rows(conn, source=row, target=conflict, champion_id=champion_id, champion_display=champion_display)
                else:
                    conn.execute(
                        "UPDATE champion_snapshots SET champion_id = ?, champion = ? WHERE rowid = ?",
                        (champion_id, champion_display, row["rowid"]),
                    )

    def _merge_snapshot_rows(
        self,
        conn: sqlite3.Connection,
        source: sqlite3.Row,
        target: sqlite3.Row,
        champion_id: str,
        champion_display: str,
    ) -> None:
        if source["fetched_at"] >= target["fetched_at"]:
            conn.execute(
                """
                UPDATE champion_snapshots
                SET champion_id = ?,
                    champion = ?,
                    source = ?,
                    fetched_at = ?,
                    stats_json = ?,
                    builds_json = ?,
                    runes_json = ?,
                    skills_json = ?,
                    matchups_json = ?
                WHERE rowid = ?
                """,
                (
                    champion_id,
                    champion_display,
                    source["source"],
                    source["fetched_at"],
                    source["stats_json"],
                    source["builds_json"],
                    source["runes_json"],
                    source["skills_json"],
                    source["matchups_json"],
                    target["rowid"],
                ),
            )
        conn.execute("DELETE FROM champion_snapshots WHERE rowid = ?", (source["rowid"],))

    def _backfill_snapshot_matchups(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("SELECT rowid, matchups_json FROM champion_snapshots").fetchall()
        for row in rows:
            raw_matchups = json.loads(row["matchups_json"])
            localized_matchups = self._localized_matchup_dicts(raw_matchups)
            if localized_matchups != raw_matchups:
                conn.execute(
                    "UPDATE champion_snapshots SET matchups_json = ? WHERE rowid = ?",
                    (json.dumps(localized_matchups), row["rowid"]),
                )

    def _localized_matchup_dicts(self, matchups: list[dict[str, Any]]) -> list[dict[str, Any]]:
        localized: list[dict[str, Any]] = []
        for raw in matchups:
            matchup = Matchup(
                opponent=str(raw["opponent"]),
                opponent_id=raw.get("opponent_id"),
                win_rate=float(raw["win_rate"]),
                games=int(raw["games"]),
            )
            localized.append(self._localize_matchup(matchup).to_dict())
        return localized


def snapshot_metadata(snapshot: dict[str, Any]) -> dict[str, str]:
    return {
        "patch": snapshot["patch"],
        "champion_id": snapshot.get("champion_id", snapshot.get("champion", "")),
        "role_label": role_label(snapshot.get("role")) or snapshot.get("role", ""),
        "region": snapshot["region"],
        "tier": snapshot["tier"],
        "source": snapshot["source"],
        "freshness": snapshot["freshness"],
    }


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)


def _normalize_entity_key(value: str) -> str:
    return re.sub(r"[\s_\-'.]+", "", value.casefold())
