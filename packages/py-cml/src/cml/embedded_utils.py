"""Export/import utilities for embedded mode migration."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from cml.async_client import AsyncCognitiveMemoryLayer
from cml.client import CognitiveMemoryLayer
from cml.embedded import EmbeddedCognitiveMemoryLayer


async def export_memories_async(
    source: EmbeddedCognitiveMemoryLayer,
    output_path: str,
    format: Literal["json", "jsonl"] = "jsonl",
) -> int:
    """Export all memories and portable tombstones from an embedded instance to a file."""
    import json

    if not isinstance(source, EmbeddedCognitiveMemoryLayer):
        raise TypeError("source must be EmbeddedCognitiveMemoryLayer")
    source._ensure_initialized()
    store = source._orchestrator.hippocampal.store
    records = await store.scan(
        tenant_id=source._config.tenant_id,
        limit=100_000,
        offset=0,
    )
    items: list[dict[str, Any]] = []
    exported_hashes: set[str] = set()
    for rec in records:
        d = rec.model_dump(mode="json")
        items.append(d)
        c_hash = d.get("content_hash")
        if c_hash:
            exported_hashes.add(str(c_hash))
        if hasattr(store, "_hash_content") and rec.text:
            exported_hashes.add(store._hash_content(rec.text, rec.tenant_id))

    retired_map = getattr(store, "_retired_hashes", None)
    if isinstance(retired_map, dict):
        for (t_id, c_hash), (ret_id, ret_status) in retired_map.items():
            if t_id == source._config.tenant_id and c_hash and str(c_hash) not in exported_hashes:
                exported_hashes.add(str(c_hash))
                items.append(
                    {
                        "_record_kind": "tombstone",
                        "id": str(ret_id),
                        "tenant_id": str(t_id),
                        "content_hash": str(c_hash),
                        "status": str(ret_status or "deleted"),
                    }
                )

    if format == "jsonl":
        with open(output_path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, default=str) + "\n")
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2, default=str)
    return len(items)


def export_memories(
    source: EmbeddedCognitiveMemoryLayer,
    output_path: str,
    format: Literal["json", "jsonl"] = "jsonl",
) -> int:
    """Synchronous wrapper for export_memories_async."""
    return asyncio.run(export_memories_async(source, output_path, format))


async def import_memories_async(
    target: CognitiveMemoryLayer | AsyncCognitiveMemoryLayer | EmbeddedCognitiveMemoryLayer,
    input_path: str,
) -> int:
    """Import memories from a JSONL or JSON file with 2-pass tombstone reconciliation."""
    import json
    from datetime import datetime
    from uuid import UUID

    from cml.embedded import EmbeddedCognitiveMemoryLayer

    with open(input_path, encoding="utf-8") as f:
        content = f.read()
    if content.strip().startswith("["):
        raw_items = json.loads(content)
        items: list[dict[str, Any]] = [obj for obj in raw_items if isinstance(obj, dict)]
    else:
        items = [json.loads(line.strip()) for line in content.split("\n") if line.strip()]

    tombstone_items: list[dict[str, Any]] = []
    active_items: list[dict[str, Any]] = []
    for obj in items:
        status_str = str(obj.get("status") or "active").strip().lower()
        meta_obj = obj.get("metadata")
        is_tomb_hidden = isinstance(meta_obj, dict) and meta_obj.get("tombstone_hidden") is True
        if (
            obj.get("_record_kind") == "tombstone"
            or status_str in {"deleted", "archived"}
            or is_tomb_hidden
        ):
            tombstone_items.append(obj)
        else:
            active_items.append(obj)

    tombstoned_ids: set[str] = set()
    tombstoned_hashes: set[str] = set()
    tombstoned_norm_texts: set[str] = set()
    src_tenants: set[str] = set()
    id_to_action: dict[str, str] = {}
    hash_to_action: dict[str, str] = {}
    text_to_action: dict[str, str] = {}

    for t_obj in tombstone_items:
        ret_status = str(t_obj.get("status") or "deleted").strip().lower()
        t_action = "archive" if ret_status == "archived" else "delete"
        if t_obj.get("id"):
            tid = str(t_obj["id"])
            tombstoned_ids.add(tid)
            id_to_action[tid] = t_action
        if t_obj.get("content_hash"):
            ch = str(t_obj["content_hash"])
            tombstoned_hashes.add(ch)
            hash_to_action[ch] = t_action
        if t_obj.get("tenant_id"):
            src_tenants.add(str(t_obj["tenant_id"]))
        if t_obj.get("text"):
            nt = str(t_obj["text"]).strip().lower()
            if nt:
                tombstoned_norm_texts.add(nt)
                text_to_action[nt] = t_action

    # Pass 1: Apply tombstones first so deleted/archived items are never resurrected
    t_store: Any = None
    dst_tenant = ""
    if isinstance(target, EmbeddedCognitiveMemoryLayer) and tombstone_items:
        target._ensure_initialized()
        t_store = target._orchestrator.hippocampal.store
        dst_tenant = target._config.tenant_id
        for t_obj in tombstone_items:
            ret_id = str(t_obj.get("id") or "")
            ret_status = str(t_obj.get("status") or "deleted").strip().lower()
            t_action = "archive" if ret_status == "archived" else "delete"
            c_hash = str(t_obj.get("content_hash") or "")
            if c_hash and hasattr(t_store, "_record_retired_hash"):
                t_store._record_retired_hash(dst_tenant, c_hash, ret_id, ret_status)
            if t_obj.get("text") and hasattr(t_store, "_hash_content"):
                dst_hash = t_store._hash_content(str(t_obj["text"]), dst_tenant)
                tombstoned_hashes.add(dst_hash)
                hash_to_action.setdefault(dst_hash, t_action)
                if hasattr(t_store, "_record_retired_hash"):
                    t_store._record_retired_hash(dst_tenant, dst_hash, ret_id, ret_status)

        existing_active = await t_store.scan(
            tenant_id=dst_tenant,
            filters={"status": "active"},
            limit=100_000,
            offset=0,
        )
        delete_ids: list[UUID] = []
        archive_ids: list[UUID] = []
        matched_texts: set[str] = set()
        for rec in existing_active:
            rec_id_str = str(rec.id)
            rec_norm = (rec.text or "").strip().lower()
            rec_ch = str(getattr(rec, "content_hash", "") or "")
            matched_act: str | None = None
            if rec_id_str in tombstoned_ids:
                matched_act = id_to_action.get(rec_id_str, "delete")
            elif rec_norm and rec_norm in tombstoned_norm_texts:
                matched_act = text_to_action.get(rec_norm, "delete")
            elif rec_ch and rec_ch in tombstoned_hashes:
                matched_act = hash_to_action.get(rec_ch, "delete")
            elif hasattr(t_store, "_hash_content") and rec.text:
                h_dst = t_store._hash_content(rec.text, dst_tenant)
                if h_dst in tombstoned_hashes:
                    matched_act = hash_to_action.get(h_dst, "delete")
                else:
                    for st in src_tenants:
                        h_src = t_store._hash_content(rec.text, st)
                        if h_src in tombstoned_hashes:
                            matched_act = hash_to_action.get(h_src, "delete")
                            break
            if matched_act is not None:
                if rec_norm:
                    matched_texts.add(rec_norm)
                if matched_act == "archive":
                    archive_ids.append(rec.id)
                else:
                    delete_ids.append(rec.id)

        for act, m_ids in (("archive", archive_ids), ("delete", delete_ids)):
            if m_ids:
                await target._orchestrator.forget(dst_tenant, memory_ids=m_ids, action=act)

        wm = getattr(target._orchestrator, "working_memory", None)
        evict_ids = [str(mid) for mid in (archive_ids + delete_ids)] + list(tombstoned_ids)
        evict_texts = tombstoned_norm_texts | matched_texts
        if wm is not None and hasattr(wm, "evict_records") and (evict_ids or evict_texts):
            await wm.evict_records(dst_tenant, evict_ids, texts=evict_texts)
    elif tombstone_items and hasattr(target, "forget"):
        forget_uuids: list[UUID] = []
        for tid in tombstoned_ids:
            try:
                forget_uuids.append(UUID(tid))
            except (ValueError, TypeError):
                pass
        if forget_uuids:
            try:
                if isinstance(target, AsyncCognitiveMemoryLayer):
                    await target.forget(memory_ids=forget_uuids)
                elif isinstance(target, CognitiveMemoryLayer):
                    target.forget(memory_ids=forget_uuids)
            except Exception:
                pass

    # Pass 2: Import remaining active items while skipping tombstoned matches
    count = 0
    for obj in active_items:
        obj_id = str(obj.get("id") or "")
        obj_ch = str(obj.get("content_hash") or "")
        text = obj.get("text", "")
        text_norm = str(text or "").strip().lower()
        if (
            (obj_id and obj_id in tombstoned_ids)
            or (obj_ch and obj_ch in tombstoned_hashes)
            or (text_norm and text_norm in tombstoned_norm_texts)
            or (
                t_store is not None
                and hasattr(t_store, "_hash_content")
                and text
                and t_store._hash_content(str(text), dst_tenant) in tombstoned_hashes
            )
        ):
            continue

        meta = obj.get("metadata", {})
        write_kwargs: dict[str, Any] = {"metadata": meta}

        mem_type = obj.get("type")
        if mem_type:
            write_kwargs["memory_type"] = mem_type

        ts = obj.get("timestamp")
        if ts:
            try:
                write_kwargs["timestamp"] = datetime.fromisoformat(str(ts))
            except (ValueError, TypeError):
                pass

        ctx_tags = obj.get("context_tags")
        if ctx_tags and isinstance(ctx_tags, list):
            write_kwargs["context_tags"] = ctx_tags

        ns = obj.get("namespace")
        if ns:
            write_kwargs["namespace"] = ns

        session_id = obj.get("source_session_id")
        if session_id:
            write_kwargs["session_id"] = session_id

        confidence = obj.get("confidence")
        if confidence is not None:
            meta.setdefault("_imported_confidence", confidence)

        if isinstance(target, (AsyncCognitiveMemoryLayer, EmbeddedCognitiveMemoryLayer)):
            await target.write(text, **write_kwargs)
        else:
            target.write(text, **write_kwargs)
        count += 1
    return count


def import_memories(
    target: CognitiveMemoryLayer | AsyncCognitiveMemoryLayer | EmbeddedCognitiveMemoryLayer,
    input_path: str,
) -> int:
    """Synchronous wrapper for import_memories_async."""
    return asyncio.run(import_memories_async(target, input_path))
